# Experiment 2: cross-validation and improving external generalisation

Experiment 1 (the original model) reached AUROC 0.9996 internally but only 0.557 (Shenzhen) and
0.622 (Montgomery) on hospitals not seen in training. Experiment 2 asked whether the internal result is
stable and whether external performance can be improved without tuning on the external datasets.

Code: `src/cv_experiments.py` (run on a Kaggle GPU). All numbers: `experiment2_results.csv`.
Experiment 1 results are unchanged.

## Setup
- DenseNet121, single TB output, all layers fine-tuned; BCEWithLogitsLoss with pos_weight = non-TB / TB;
  AdamW (lr 1e-4, weight decay 1e-4); batch 32; at most 6 epochs; early stopping on validation AUROC
  (patience 2); same augmentation as Experiment 1; seed 42.
- Early stopping always used validation data drawn from the training data only. Held-out datasets were
  used once, for testing. AUROC 95% CIs from 1,000 bootstrap resamples.
- The experiments were fixed in advance and each was run once; all results are reported.

## Results (held-out AUROC, 95% CI)

| Setting | Internal (TBX11K) | Shenzhen | Montgomery |
|---|---|---|---|
| Exp. 1: ImageNet, TBX11K | 0.9996 | 0.557 (0.51-0.60) | 0.622 (0.52-0.71) |
| 2a: ImageNet, 3-fold CV (mean ± SD) | 0.994 ± 0.004 | 0.568 ± 0.114 | 0.618 ± 0.085 |
| 2b: ImageNet, two hospitals | - | 0.623 (0.578-0.663) | 0.587 (0.488-0.682) |
| **2c: chest X-ray pre-trained, TBX11K** | 0.992 (0.986-0.997) | **0.754 (0.714-0.789)** | **0.829 (0.759-0.886)** |
| **2d: chest X-ray pre-trained, two hospitals** | - | **0.765 (0.727-0.799)** | **0.829 (0.752-0.891)** |

2b and 2d: train on the other two datasets, test on the named one (never seen in training).
Chest X-ray pre-training: torchxrayvision `densenet121-res224-all` (NIH, PadChest, CheXpert, MIMIC-CXR,
Google, OpenI, RSNA/Kaggle pneumonia; to our knowledge not Shenzhen or Montgomery).

## Findings
- Cross-validation confirms the internal result is stable (0.994 ± 0.004) and that the external failure
  of Experiment 1 was not caused by an unlucky split.
- External AUROC varied widely between folds (Shenzhen 0.47-0.69) while internal AUROC did not:
  internal validation does not predict performance at a new hospital.
- Adding one extra hospital to training (ImageNet initialisation) did not meaningfully help.
- Chest X-ray-specific pre-training substantially improved external AUROC (Shenzhen 0.557 -> 0.754,
  Montgomery 0.622 -> 0.829), with confidence intervals that do not overlap Experiment 1 or the matched
  ImageNet runs. Internal AUROC changed only slightly (0.9996 -> 0.992).

## Limitations
- One run per setting (fixed seed); at most 6 epochs; 3 folds; Montgomery has only 138 images.
- Calibration and the conformal thresholds were not refitted for the chest X-ray pre-trained model, so
  the 5% per-class error guarantee is not claimed for it.
- No patient IDs in the data, so one patient could appear in two folds.
- The conformal guarantee still breaks at Montgomery for the deployed model (see below).

## Deployed model (Experiment 2c, recalibrated)
The 2c model (chest X-ray pre-training, original TBX11K split) was retrained with the same seed, saved, and
put through the same frozen pipeline as Experiment 1: Platt scaling and class-conditional conformal thresholds
(5% per class) fitted on the TBX11K validation set only, then applied unchanged to the test sets.
The retrained model reproduced the 2c AUROCs exactly (0.9919 / 0.7539 / 0.8291).

- Platt: a = 1.172, b = -2.060. Thresholds: TB plausible if p >= 3.68%, not-TB plausible if p <= 8.86%.
  The two overlap, so 3.7-8.9% (both classes plausible) is "refer"; below is "TB unlikely", above "TB likely".
- Files: `results/cxr_model/` (model, calibration.json, decision_rule.json, final_results.csv, figures).
  The Experiment 1 files in `results/` are unchanged.

| | Internal test | Shenzhen | Montgomery |
|---|---|---|---|
| AUROC (95% CI) | 0.992 (0.986-0.996) | 0.754 (0.716-0.792) | 0.829 (0.760-0.893) |
| Missed TB | 2/90 = 2.2% (held) | 16/336 = 4.8% (held) | 19/58 = 32.8% (**broken**) |
| Healthy correctly cleared | 91.2% | 21.2% | 70.0% |
| False alarms (healthy called TB likely) | 60 | 222 | 11 |
| Referred to a human | 2.1% | 7.9% | 13.0% |
| ECE | 0.019 | 0.146 | 0.271 |

Compared with the Experiment 1 model (internal / Shenzhen / Montgomery):
- AUROC 0.9996 / 0.557 / 0.622 -> 0.992 / 0.754 / 0.829: much better ranking at the unseen hospitals.
- Missed TB 0% / 0.9% / 38% -> 2.2% / 4.8% / 32.8%; healthy cleared 94.9% / 6.4% / 58.8% -> 91.2% / 21.2% / 70.0%;
  ECE 0.010 / 0.369 / 0.308 -> 0.019 / 0.146 / 0.271.
- Externally the decisions improved on both sites (Shenzhen clears more healthy people, Montgomery misses
  fewer TB cases and clears more healthy people) and calibration improved, but the 5% missed-TB guarantee
  still fails at Montgomery and Shenzhen still has many false alarms. Internally the new model is slightly
  worse (more false alarms: 60 vs 14).
