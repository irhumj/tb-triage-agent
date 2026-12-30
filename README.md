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

### 2. Get the code (the trained model is included)
```bash
git clone https://github.com/irhumj/tb-triage-agent.git
cd tb-triage-agent
```
Or download the ZIP from the green **Code** button on GitHub and unzip it.
The trained model is already in `results/best_model.pt` (28 MB); nothing else needs to be downloaded.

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

## Results
The app runs the **Experiment 2 model** (DenseNet121 pre-trained on chest X-rays, fine-tuned on TBX11K).

| AUROC | Internal (TBX11K) | Shenzhen | Montgomery |
|---|---|---|---|
| Experiment 1 model (ImageNet pre-training) | 0.9996 | 0.557 | 0.622 |
| **Deployed model (chest X-ray pre-training)** | 0.992 | **0.754** | **0.829** |

| Missed TB (sent to "TB unlikely") | Internal | Shenzhen | Montgomery |
|---|---|---|---|
| Experiment 1 model | 0/90 (0%) | 3/336 (0.9%) | 22/58 (38%) |
| Deployed model | 2/90 (2.2%) | 16/336 (4.8%) | 19/58 (33%) |

Shenzhen and Montgomery were never used for training or tuning. 3-fold cross-validation confirmed the
internal result (0.994 ± 0.004). Calibration and the conformal thresholds of the deployed model were refitted
on the TBX11K validation set (TB unlikely up to 3.7%, TB likely from 8.9%). Details:
[results/experiment2/EXPERIMENT2.md](results/experiment2/EXPERIMENT2.md).

## Limitations (read before using)
- On hospitals not seen in training the deployed model reaches AUROC 0.75 (Shenzhen) and 0.83 (Montgomery),
  well below its internal 0.99. At Montgomery 33% of TB cases were still sent to "TB unlikely", so the 5%
  missed-TB guarantee does not hold outside TBX11K-like images. At Shenzhen only 21% of healthy people
  were cleared (many false alarms).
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
