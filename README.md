# tb-triage-agent
Uncertainty-aware TB chest X-ray screening with calibration, external validation, and an MCP-based LLM agent.
**Research prototype, not for diagnosis.**

A calibrated DenseNet121 screens a frontal chest X-ray and a conformal rule returns one of three decisions:
**TB likely**, **refer** (the model is not confident; a human must review) or **TB unlikely**.
An LLM agent calls the model and a search over WHO TB guidelines through MCP tools, then explains the result
with page citations. The decision is printed by code, never by the LLM, and every citation is checked
against the passages that were actually retrieved.

## Run it locally

### 1. Requirements
- Python 3.12 (3.10 or newer should work)
- Git
- About 2 GB of free RAM and 2 GB of disk space
- Optional: a free [Groq](https://console.groq.com) API key for the LLM explanations.
  Without one, the app still screens X-rays and shows the WHO passages.

### 2. Get the code and the model
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/tb-triage-agent.git
cd tb-triage-agent
```
The trained model (`best_model.pt`, 28 MB) is not stored in Git. Download it from the
[Releases page](https://github.com/YOUR_GITHUB_USERNAME/tb-triage-agent/releases/latest)
and put it in the `results/` folder, so the path is `results/best_model.pt`.

### 3. Install
Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
```
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
```
(On macOS, if the first `pip install torch` line fails, use plain `pip install torch torchvision`.)

### 4. Set the API key (optional)
Never put the key in a file in this project.

Windows (PowerShell):
```powershell
$env:GROQ_API_KEY = "your-key"
$env:LLM_MODEL = "openai/gpt-oss-120b"
```
macOS / Linux:
```bash
export GROQ_API_KEY="your-key"
export LLM_MODEL="openai/gpt-oss-120b"
```

### 5. Start the web app
```bash
uvicorn app.main:app --port 7860
```
Open http://localhost:7860, click one of the sample X-rays (or upload your own PNG/JPG), or type a TB question.
Stop the app with Ctrl + C.

### Command-line version
```bash
python agent/agent.py app/samples/tbx11k_tb.png                 # screen an X-ray with the LLM explanation
python agent/agent.py app/samples/tbx11k_tb.png --no-llm        # no API key needed
python agent/agent.py --ask "Who should be screened for TB?"   # a TB question, no X-ray
```

## Limitations (read before using)
- Internal test AUROC was 0.99, but on two unseen hospital datasets (Shenzhen, Montgomery) it fell to
  0.56 and 0.62, and the conformal guarantee did not hold. The model does not generalise to new hospitals.
- Results on images from other sources (phone photos, internet images) cannot be trusted.
- Answers come only from the indexed WHO guideline (Module 2: screening); other topics are reported as not covered.
- Not a medical device. Do not use it for diagnosis or treatment decisions.

## Project structure
| Folder | What it contains |
|---|---|
| `src/` | data loading, training, calibration, conformal decision rule, evaluation, inference |
| `mcp_server/` | MCP server exposing `screen_xray` and `search_guidelines` |
| `rag/` | WHO guideline index (BM25) |
| `agent/` | the LLM agent loop (Groq or Gemini) |
| `app/` | FastAPI web app |
| `eval/` | agent evaluation harness |
| `results/` | model, decision rule, validation results and figures |

Training needs the TBX11K, Shenzhen and Montgomery datasets (not included). The app does not.

## Team
Course project for CS471 Machine Learning, NUST SEECS (with a teammate).

## License
See [LICENSE](LICENSE). The model was trained on public research datasets; research use only.
