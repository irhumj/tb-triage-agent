"""
Streamlit version of the TB chest X-ray triage app (same agent, model and WHO search as app/main.py).

Run locally (from the project folder):
    streamlit run webapp_streamlit/streamlit_app.py

Deploy on Streamlit Community Cloud: main file path = webapp_streamlit/streamlit_app.py,
Python 3.12, and put GROQ_API_KEY (and LLM_MODEL) in the app's Secrets. Never in the code.
"""

import asyncio
import os
import shutil
import sys
import tempfile
import threading
import uuid

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)                                    # the agent and model use paths relative to the project
sys.path.insert(0, os.path.join(ROOT, "agent"))

# API keys come from Streamlit secrets (cloud) or the environment (local); never from code.
try:
    for key in ("GROQ_API_KEY", "LLM_MODEL", "LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except Exception:                                 # no secrets file (e.g. local run): use the environment
    pass
os.environ.setdefault("LLM_MODEL", "openai/gpt-oss-120b")

from agent import DEFAULT_QUESTION, llm_available, model_name, provider, triage   # noqa: E402

SAMPLES = {
    "TB case (TBX11K)": "tbx11k_tb.png",
    "Healthy (TBX11K)": "tbx11k_healthy.png",
    "TB case, unseen hospital (Shenzhen)": "shenzhen_tb.png",
}
QUESTIONS = ["Who should be screened for TB?", "What should happen after a positive screening result?",
             "Can chest X-ray be used to screen for TB?", "Should people living with HIV be screened?"]
COLOURS = {"TB likely": ("#b3261e", "#fbeaea"), "refer": ("#9a5b00", "#fdf1e2"),
           "TB unlikely": ("#2e7d4f", "#e8f4ec")}
LABELS = {"TB likely": "TB likely", "refer": "Refer to a reader", "TB unlikely": "TB unlikely"}
MAX_MB = 25


@st.cache_resource
def one_at_a_time():
    """Each request starts a model process (~1 GB); run one at a time so the free server has enough memory."""
    return threading.Lock()


def run_triage(image_path, question, use_llm):
    with one_at_a_time():
        return asyncio.run(triage(image_path, question, use_llm))


def scale_html(p, lo, hi):
    """Three-zone bar (TB unlikely / refer / TB likely) with a marker at the probability."""
    w1, w2 = 33.3, 33.4                           # equal-width zones; the marker is placed within its zone
    if p <= lo:
        pos = w1 * p / lo
    elif p < hi:
        pos = w1 + w2 * (p - lo) / (hi - lo)
    else:
        pos = w1 + w2 + (100 - w1 - w2) * (p - hi) / (1 - hi)
    return f"""
<div style="position:relative;height:14px;border-radius:7px;overflow:hidden;display:flex;margin:6px 0 4px">
  <div style="width:{w1}%;background:#a8d5b9"></div><div style="width:{w2}%;background:#f2cf9a"></div>
  <div style="flex:1;background:#e8a5a0"></div>
  <div style="position:absolute;left:calc({pos:.1f}% - 2px);top:-3px;width:4px;height:20px;background:#1b1b1b;border-radius:2px"></div>
</div>
<div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#555">
  <span><b>TB unlikely</b><br>up to {lo:.1%}</span><span style="text-align:center"><b>Refer</b><br>{lo:.1%} to {hi:.1%}</span>
  <span style="text-align:right"><b>TB likely</b><br>{hi:.1%} and above</span>
</div>"""


def show_passages_and_trace(r):
    cites = r.get("citations")
    if cites:
        if cites["grounded"]:
            st.success("Citation check passed: every page the AI cited was in the retrieved WHO passages.")
        else:
            st.warning("Citation check failed for: " + ", ".join(cites["unsupported_citations"]))
    passages = r.get("passages") or []
    with st.expander(f"WHO guidance used ({len(passages)} passages)"):
        for h in passages:
            st.markdown(f"**{h.get('source_short', 'WHO')}, {h.get('section', '')} (p. {h.get('pdf_page')})**")
            st.caption(h.get("text", ""))
    calls = [f"{t['tool']} ({'code' if t.get('by') else 'LLM'})" for t in r.get("trace", []) if not t.get("skipped")]
    if calls:
        st.caption("Tool calls: " + " → ".join(calls))


def show_result(r, image_bytes, gradcam_bytes):
    if r.get("error"):
        st.error(r["error"])
        return
    s = r.get("screen")
    if s:
        fg, bg = COLOURS[s["decision"]]
        lo, hi = s["thresholds"]["tb_unlikely_if_p_at_most"], s["thresholds"]["tb_likely_if_p_at_least"]
        st.markdown(f"""
<div style="background:{bg};border-radius:14px;padding:18px 22px;margin-bottom:12px">
  <div style="color:#555;font-size:0.9rem">Decision from the screening model</div>
  <div style="color:{fg};font-size:2.2rem;font-weight:800;line-height:1.2">{LABELS[s['decision']]}</div>
  <div style="margin:4px 0 10px">{s['next_step']}</div>
  {scale_html(s['tb_probability'], lo, hi)}
  <div style="margin-top:10px">Calibrated TB probability: <b>{s['tb_probability']:.1%}</b></div>
</div>""", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.image(image_bytes, caption="Your X-ray", width="stretch")
        if gradcam_bytes:
            c2.image(gradcam_bytes, width="stretch",
                     caption="Where the model looked. Warm colours pushed the score towards TB. "
                             "This is not a map of lesions.")
    st.subheader("Explanation" if s else "Answer")
    if r.get("answer"):
        st.write(r["answer"])
    else:
        st.info("The language model was not available, so there is no written explanation."
                + (f" ({r['llm_error']})" if r.get("llm_error") else "")
                + " The decision and the WHO passages below are still valid.")
    show_passages_and_trace(r)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="TB chest X-ray triage", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1200px}
.stButton>button[kind="primary"]{background:#b3261e;border-color:#b3261e}
</style>""", unsafe_allow_html=True)
st.markdown("""
<div style="background:#b3261e;color:white;border-radius:14px;padding:18px 24px;margin-bottom:18px">
  <div style="font-size:1.7rem;font-weight:800">TB chest X-ray triage</div>
  <div>Screen a frontal chest X-ray, or ask a TB question. Answers cite WHO guidelines.</div>
  <div style="margin-top:6px;font-size:0.85rem;opacity:0.9">Research prototype, not for diagnosis.</div>
</div>""", unsafe_allow_html=True)

left, right = st.columns([5, 7], gap="large")
with left:
    st.markdown("#### Add an X-ray, ask a TB question, or both")
    upload = st.file_uploader(f"Chest X-ray (PNG or JPG, front view, max {MAX_MB} MB). Deleted after screening.",
                              type=["png", "jpg", "jpeg"])
    sample = st.radio("No X-ray at hand? Use a sample from the public research datasets:",
                      ["None"] + list(SAMPLES), index=0, disabled=upload is not None)
    if "question" not in st.session_state:
        st.session_state.question = ""
    st.markdown("**Your TB question** (optional)")
    qcols = st.columns(2)
    for i, q in enumerate(QUESTIONS):
        if qcols[i % 2].button(q, key=f"q{i}", width="stretch"):
            st.session_state.question = q
    question = st.text_area("Question", key="question", max_chars=500, label_visibility="collapsed",
                            placeholder="e.g. What should happen after a positive screening result?")
    use_llm = st.toggle("Write an explanation with the AI (Groq)", value=llm_available(),
                        disabled=not llm_available(),
                        help=None if llm_available() else "No API key configured: screening and WHO "
                                                          "passages still work.")
    has_image = upload is not None or sample != "None"
    go = st.button("Screen this X-ray" if has_image else "Ask the question", type="primary",
                   width="stretch", disabled=not (has_image or question.strip()))

with right:
    if not go:
        st.info("Results appear here. Try a sample X-ray, or ask a question without an image.")
    else:
        tmp, gradcam_path = tempfile.mkdtemp(), None
        try:
            image_path, image_bytes = None, None
            if upload is not None:
                if upload.size > MAX_MB * 1024 * 1024:
                    st.error(f"The file is larger than {MAX_MB} MB.")
                    st.stop()
                ext = os.path.splitext(upload.name)[1].lower()
                image_path = os.path.join(tmp, f"{uuid.uuid4().hex}{ext}")   # random name, not the user's
                image_bytes = upload.getvalue()
                with open(image_path, "wb") as f:
                    f.write(image_bytes)
            elif sample != "None":
                image_path = os.path.join(ROOT, "app", "samples", SAMPLES[sample])
                with open(image_path, "rb") as f:
                    image_bytes = f.read()
            q = question.strip() or (DEFAULT_QUESTION if image_path else "")
            with st.spinner("Screening and searching the WHO guidelines... (the first run after a pause "
                            "can take up to a minute)"):
                result = run_triage(image_path, q, use_llm)
            gradcam_bytes = None
            gradcam_path = (result.get("screen") or {}).get("gradcam_png")
            if gradcam_path and os.path.exists(gradcam_path):
                with open(gradcam_path, "rb") as f:
                    gradcam_bytes = f.read()
            show_result(result, image_bytes, gradcam_bytes)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)                         # delete the uploaded image
            if gradcam_path and os.path.exists(gradcam_path):
                os.remove(gradcam_path)                                    # and its heatmap

# ---------------------------------------------------------------- about the model that is running
MODEL_DIR = os.path.join(ROOT, "results", "cxr_model")
if not os.path.exists(os.path.join(MODEL_DIR, "decision_rule.json")):
    MODEL_DIR = os.path.join(ROOT, "results")              # same rule as mcp_server/server.py
is_cxr = os.path.exists(os.path.join(MODEL_DIR, "model_info.json"))
with st.expander("About this model and its validation"):
    lines = [("- **Screening model:** DenseNet121 pre-trained on **chest X-rays** (torchxrayvision), fine-tuned on "
              "TBX11K (Experiment 2)" if is_cxr else
              "- **Screening model:** DenseNet121 pre-trained on ImageNet, fine-tuned on TBX11K (Experiment 1)")
             + ", Platt-calibrated, with a conformal three-way decision rule (TB unlikely / refer / TB likely, "
               "5% error target per class)."]
    try:
        import pandas as pd
        t = pd.read_csv(os.path.join(MODEL_DIR, "final_results.csv")).set_index("site")
        lines.append(f"- **AUROC:** {t.loc['internal_test', 'AUROC']:.4f} on the TBX11K internal test set; on hospitals "
                     f"not seen in training **{t.loc['shenzhen', 'AUROC']:.2f} (Shenzhen)** and "
                     f"**{t.loc['montgomery', 'AUROC']:.2f} (Montgomery)**.")
        lines.append(f"- **Missed TB cases** (sent to 'TB unlikely'): {100 * t.loc['internal_test', 'missed_TB_rate']:.0f}% "
                     f"internally, {100 * t.loc['shenzhen', 'missed_TB_rate']:.0f}% at Shenzhen, "
                     f"{100 * t.loc['montgomery', 'missed_TB_rate']:.0f}% at Montgomery. The 5% error target is only "
                     "guaranteed for images like the calibration data (TBX11K).")
    except Exception:
        lines.append("- Validation results not found.")
    lines.append("- **The AI never makes the decision:** it calls the model and the WHO guideline search as tools "
                 "(MCP), explains with page citations, and code checks every citation.")
    lines.append(f"- LLM: {model_name(provider()) if llm_available() else 'not configured'}.")
    st.markdown("\n".join(lines))
