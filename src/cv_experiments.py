"""
cv_experiments.py - cross-validation and leave-one-hospital-out experiments (experiment 2).

Paste this WHOLE file into ONE Kaggle notebook cell (GPU on), set MODE below, and run.
Nothing here changes the original model, splits or results (experiment 1 stays as reported).

MODE = "single": repeats experiment 1 exactly (original TBX11K train/val split, tested on the original
    internal test set, Shenzhen and Montgomery). Use it with BACKBONE = "cxr" to change ONLY the pre-training.

BACKBONE = "cxr": DenseNet121 pre-trained on large chest X-ray datasets (torchxrayvision,
    weights "densenet121-res224-all": NIH, CheXpert, MIMIC-CXR, PadChest, RSNA and others), instead of
    ImageNet photos. Same architecture, same fine-tuning; only the starting weights and the input
    scaling (1 channel, -1024..1024, as that model expects) change.

SAVE_MODEL = True (with MODE = "single"): also saves the trained model and the raw scores for
    val / internal_test / shenzhen / montgomery to /kaggle/working/cv_results/final_model/ and zips it
    as final_model.zip, so calibration and the decision rule can be refitted for the app.

MODE = "kfold": k-fold (N_FOLDS) stratified cross-validation on TBX11K (all 8,399 labelled images).
    Each fold: train on 4/5 (15% of that kept aside for early stopping), test on the held-out 1/5.
    Every fold's model is ALSO tested on Shenzhen and Montgomery, so the external results get a
    mean and spread too.

MODE = "lodo": leave-one-hospital-out.
    Train on all datasets except one, test on the one left out (never seen, never tuned on).
    Early stopping uses 15% held out from the TRAINING datasets only.
    Default folds: test on Shenzhen, then test on Montgomery. Add "tbx11k" to LODO_TEST_SITES
    for the third fold (trains on only ~800 images, expect it to be weak).

USE_CLAHE = True adds contrast-limited adaptive histogram equalisation after the 0-1 rescaling,
    to reduce brightness/contrast differences between hospitals. Run it as a SEPARATE experiment
    (change one thing at a time), and only if GPU time is left.

Outputs (in /kaggle/working/cv_results/):
    results_<mode>[_clahe].csv   one row per fold and test set: images, TB, AUROC and 95% CI
    summary_<mode>[_clahe].txt   the table to put in the report
    logits_<mode>_<fold>_<testset>.csv   raw scores, in case you need them later
"""

import glob
import os
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# ============================== SETTINGS ==============================
MODE = "kfold"                     # "single", "kfold" or "lodo"
BACKBONE = "imagenet"              # "imagenet" (as in experiment 1) or "cxr" (pre-trained on chest X-rays)
USE_CLAHE = False                  # True = separate CLAHE experiment
SAVE_MODEL = False                 # "single" mode only: save the model + all score files for the app
LODO_TEST_SITES = ["shenzhen", "montgomery"]   # add "tbx11k" for the third fold
N_FOLDS = 3                        # 3 folds to save GPU time (5 if time allows)
MAX_EPOCHS = 6                     # original run peaked at epoch 6
PATIENCE = 2
LR = 1e-4
BATCH = 32
SEED = 42
SPLITS_DIR = None                  # folder with train.csv, val.csv, ... (None = search /kaggle/input)
ROOTS = {                          # same dataset locations as the original data.py
    "tbx11k": "/kaggle/input/datasets/vbookshelf/tbx11k-simplified/tbx11k-simplified",
    "shenzhen": "/kaggle/input/datasets/kmader/pulmonary-chest-xray-abnormalities",
    "montgomery": "/kaggle/input/datasets/kmader/pulmonary-chest-xray-abnormalities",
}
OUT = "/kaggle/working/cv_results"
INPUT = "/kaggle/input"            # where Kaggle puts the attached datasets
# =====================================================================

cv2.setNumThreads(0)
IMG = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_tag():
    return MODE + ("_cxr" if BACKBONE == "cxr" else "") + ("_clahe" if USE_CLAHE else "")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def find_splits_dir():
    if SPLITS_DIR:
        return SPLITS_DIR
    hits = [os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/train.csv", recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), "montgomery.csv"))]
    if not hits:
        raise FileNotFoundError("Set SPLITS_DIR to the folder with train.csv, val.csv, internal_test.csv, "
                                "shenzhen.csv and montgomery.csv")
    return hits[0]


def load_all():
    """All labelled images: TBX11K (train + val + internal_test), Shenzhen, Montgomery."""
    d = find_splits_dir()
    parts = {s: pd.read_csv(os.path.join(d, f"{s}.csv")) for s in ["train", "val", "internal_test"]}
    for s, df in parts.items():
        df["orig_split"] = s
    tbx = pd.concat(parts.values(), ignore_index=True)
    sites = {"tbx11k": tbx,
             "shenzhen": pd.read_csv(os.path.join(d, "shenzhen.csv")),
             "montgomery": pd.read_csv(os.path.join(d, "montgomery.csv"))}
    for name, df in sites.items():
        find_root(name, df)
        assert df["fname"].is_unique, f"duplicate file names in {name}"
        print(f"{name:11s} {len(df):5d} images, {int(df.label.sum()):4d} TB")
    return sites


def find_root(site, df):
    """Use ROOTS[site] if the images are there; otherwise search the attached datasets for them."""
    rel = df["relpath"].iloc[0]
    if os.path.exists(os.path.join(ROOTS.get(site, ""), rel)):
        return
    hits = glob.glob(os.path.join(INPUT, "**", rel), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find the {site} images (looked for {rel} under {INPUT}). "
                                "Is that dataset attached to the notebook?")
    ROOTS[site] = hits[0][: -len(rel)].rstrip("/")
    print(f"found {site} images in {ROOTS[site]}")


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def load_xray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = img.mean(axis=2)
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
    if USE_CLAHE:
        img = _clahe.apply((img * 255).astype(np.uint8)).astype(np.float32) / 255.0
    return img


train_aug = T.Compose([T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                       T.ColorJitter(brightness=0.1, contrast=0.1)])
normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class Xrays(Dataset):
    def __init__(self, df, train):
        self.df, self.train = df.reset_index(drop=True), train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = torch.from_numpy(load_xray(os.path.join(ROOTS[r["dataset"]], r["relpath"])))[None]
        if self.train:
            x = train_aug(x)
        if BACKBONE == "cxr":
            x = x.clamp(0, 1) * 2048 - 1024          # torchxrayvision input: 1 channel, -1024..1024
        else:
            x = normalize(x.repeat(3, 1, 1))         # ImageNet input: 3 channels, ImageNet statistics
        return x, torch.tensor(r["label"], dtype=torch.float32)


def loader(df, train):
    return DataLoader(Xrays(df, train), batch_size=BATCH if train else 64, shuffle=train,
                      num_workers=4, pin_memory=True, persistent_workers=False)


class CxrDenseNet(nn.Module):
    """torchxrayvision DenseNet121 (chest X-ray pre-trained) features + a new single TB output."""

    def __init__(self):
        super().__init__()
        try:
            import torchxrayvision as xrv
        except ImportError:
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchxrayvision"], check=True)
            import torchxrayvision as xrv
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.features = base.features
        self.classifier = nn.Linear(1024, 1)

    def forward(self, x):
        f = torch.relu(self.features(x))
        return self.classifier(torch.flatten(nn.functional.adaptive_avg_pool2d(f, 1), 1))


def build_model():
    if BACKBONE == "cxr":
        return CxrDenseNet().to(DEVICE)
    m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    return m.to(DEVICE)


@torch.no_grad()
def predict(model, dl):
    model.eval()
    out, ys = [], []
    for x, y in dl:
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            out.append(model(x.to(DEVICE)).squeeze(1).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def auroc_ci(y, s, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, s)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    return auc, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def train_model(train_df, val_df, tag):
    """Fine-tune DenseNet121 (all layers) with the original settings; keep the best epoch by val AUROC."""
    set_seed(SEED)
    model = build_model()
    pos_weight = torch.tensor([(train_df.label == 0).sum() / (train_df.label == 1).sum()], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    dl_tr, dl_va = loader(train_df, True), loader(val_df, False)
    best, best_state, bad = -1, None, 0
    print(f"[{tag}] train {len(train_df)} ({int(train_df.label.sum())} TB), val {len(val_df)}, "
          f"pos_weight {pos_weight.item():.2f}")
    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        for x, y in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                loss = crit(model(x).squeeze(1).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        s, y = predict(model, dl_va)
        auc = roc_auc_score(y, s)
        print(f"[{tag}] epoch {ep:2d}  val AUROC {auc:.4f}  ({time.time() - t0:.0f}s)")
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[{tag}] early stop, best val AUROC {best:.4f}")
                break
    model.load_state_dict(best_state)
    return model


def test_and_log(model, df, fold, test_name, rows):
    s, y = predict(model, loader(df, False))
    auc, lo, hi = auroc_ci(y, s)
    rows.append({"mode": run_tag(), "fold": fold, "test_set": test_name,
                 "images": len(y), "TB": int(y.sum()), "AUROC": round(auc, 4),
                 "CI_low": round(lo, 4), "CI_high": round(hi, 4)})
    pd.DataFrame({"fname": df.fname.values, "dataset": df.dataset.values, "label": y, "logit": s}).to_csv(
        os.path.join(OUT, f"logits_{rows[-1]['mode']}_{fold}_{test_name}.csv"), index=False)
    print(f"    -> {test_name:12s} AUROC {auc:.4f} (95% CI {lo:.3f}-{hi:.3f})  n={len(y)}")


def save_final(model, sets):
    """Model weights (torchvision DenseNet121 key names) + raw scores in the format results/ uses."""
    import json, shutil
    d = os.path.join(OUT, "final_model")
    os.makedirs(d, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(d, "best_model.pt"))
    for name, df in sets.items():
        s, y = predict(model, loader(df, False))
        pd.DataFrame({"fname": df.fname.values, "dataset": df.dataset.values, "label": y.astype(int),
                      "logit": s}).to_csv(os.path.join(d, f"{name}_logits.csv"), index=False)
    info = {"backbone": BACKBONE, "input": "1ch_-1024_1024" if BACKBONE == "cxr" else "3ch_imagenet",
            "pretrained_weights": "torchxrayvision densenet121-res224-all" if BACKBONE == "cxr" else "ImageNet",
            "clahe": USE_CLAHE, "max_epochs": MAX_EPOCHS, "seed": SEED, "trained_on": "TBX11K original train split"}
    with open(os.path.join(d, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    shutil.make_archive(os.path.join(OUT, "final_model"), "zip", d)
    print(f"Saved model and scores to {d} and {d}.zip")


def run():
    os.makedirs(OUT, exist_ok=True)
    print("Device:", DEVICE, "| mode:", MODE, "| backbone:", BACKBONE, "| CLAHE:", USE_CLAHE)
    sites = load_all()
    rows = []
    if MODE == "single":
        tbx = sites["tbx11k"]
        tr, va, te = (tbx[tbx.orig_split == s] for s in ["train", "val", "internal_test"])
        model = train_model(tr, va, "original split")
        for name, df in [("internal_test", te), ("shenzhen", sites["shenzhen"]),
                         ("montgomery", sites["montgomery"])]:
            test_and_log(model, df, "original_split", name, rows)
        if SAVE_MODEL:
            save_final(model, {"val": va, "internal_test": te, "shenzhen": sites["shenzhen"],
                               "montgomery": sites["montgomery"]})
        del model; torch.cuda.empty_cache()
    elif MODE == "kfold":
        tbx = sites["tbx11k"]
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for k, (tr_idx, te_idx) in enumerate(skf.split(tbx, tbx.label), 1):
            rest, test = tbx.iloc[tr_idx], tbx.iloc[te_idx]
            tr, va = train_test_split(rest, test_size=0.15, stratify=rest.label, random_state=SEED)
            model = train_model(tr, va, f"fold {k}")
            for name, df in [("tbx11k_fold", test), ("shenzhen", sites["shenzhen"]),
                             ("montgomery", sites["montgomery"])]:
                test_and_log(model, df, k, name, rows)
            del model; torch.cuda.empty_cache()
    elif MODE == "lodo":
        for held in LODO_TEST_SITES:
            train_sites = [s for s in sites if s != held]
            pool = pd.concat([sites[s] for s in train_sites], ignore_index=True)
            strat = pool.dataset + "_" + pool.label.astype(str)        # keep each site's TB ratio in val
            tr, va = train_test_split(pool, test_size=0.15, stratify=strat, random_state=SEED)
            model = train_model(tr, va, f"train on {'+'.join(train_sites)}")
            test_and_log(model, sites[held], f"held_out_{held}", held, rows)
            del model; torch.cuda.empty_cache()
    else:
        raise ValueError("MODE must be 'single', 'kfold' or 'lodo'")

    res = pd.DataFrame(rows)
    tag = run_tag()
    res.to_csv(os.path.join(OUT, f"results_{tag}.csv"), index=False)
    lines = [f"Results ({tag})", res.to_string(index=False), ""]
    if MODE == "kfold":
        summ = res.groupby("test_set").AUROC.agg(["mean", "std", "min", "max"]).round(4)
        lines += ["AUROC across folds (mean, std, min, max):", summ.to_string()]
    lines += ["", "Original single-split results (experiment 1): internal 0.9996, Shenzhen 0.557, Montgomery 0.622"]
    text = "\n".join(lines)
    with open(os.path.join(OUT, f"summary_{tag}.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


run()
