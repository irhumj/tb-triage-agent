"""
app/main.py - the web app: upload a chest X-ray, get the agent's triage result.

Endpoints:
    GET  /                  the web page (app/static/index.html)
    POST /api/triage        an X-ray (+ optional question), or a TB question alone -> JSON result
    GET  /samples/<name>    example X-rays from the public datasets
    GET  /health            "ok" (used by the host to check the app is alive)

Privacy: the uploaded image and its Grad-CAM are written to a temporary folder,
read back, and deleted before the response is sent. Nothing is stored.

Run locally (from the project folder):
    uvicorn app.main:app --port 7860
then open http://localhost:7860
"""

import asyncio
import base64
import os
import shutil
import sys
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agent"))
from agent import DEFAULT_QUESTION, llm_available, model_name, provider, triage  # noqa: E402

STATIC = os.path.join(ROOT, "app", "static")
SAMPLES = os.path.join(ROOT, "app", "samples")
ALLOWED = (".png", ".jpg", ".jpeg")
MAX_MB = 15

app = FastAPI(title="TB X-ray Triage Agent (research prototype)")


def run_triage_blocking(image_path, question, use_llm):
    """Run the async agent in its own event loop.

    The agent starts the MCP server as a subprocess; on Windows that needs a Proactor loop,
    which the web server's own loop may not be. A fresh loop in a worker thread avoids that.
    """
    loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(triage(image_path, question, use_llm))
    finally:
        loop.close()


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


@app.get("/", response_class=HTMLResponse)
def page():
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": llm_available(), "provider": provider(), "model": model_name()}


@app.get("/samples/{name}")
def sample(name: str):
    path = os.path.join(SAMPLES, os.path.basename(name))       # basename: no ../ tricks
    if not (os.path.isfile(path) and path.lower().endswith(ALLOWED)):
        raise HTTPException(404, "Sample not found")
    return FileResponse(path)


@app.post("/api/triage")
async def api_triage(file: UploadFile | None = File(None), question: str = Form("")):
    question = question.strip()
    if file is None or not file.filename:                         # a TB question without an X-ray
        if not question:
            raise HTTPException(400, "Add an X-ray, type a TB question, or both.")
        result = await run_in_threadpool(run_triage_blocking, None, question, llm_available())
        return result

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "Please upload a PNG or JPG chest X-ray.")
    data = await file.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(400, f"File larger than {MAX_MB} MB.")

    tmp = tempfile.mkdtemp()
    image_path = os.path.join(tmp, f"{uuid.uuid4().hex}{ext}")     # random name: no clashes, no PII
    gradcam_path = None
    try:
        with open(image_path, "wb") as f:
            f.write(data)
        result = await run_in_threadpool(run_triage_blocking, image_path,
                                         question or DEFAULT_QUESTION, llm_available())
        if "error" in result:
            raise HTTPException(422, result["error"])
        gradcam_path = result["screen"].get("gradcam_png")
        if gradcam_path and os.path.exists(gradcam_path):
            result["gradcam_b64"] = b64(gradcam_path)
        result["screen"]["gradcam_png"] = None                         # don't expose server paths
        result["screen"]["file"] = file.filename
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)                         # delete the upload
        if gradcam_path and os.path.exists(gradcam_path):
            os.remove(gradcam_path)                                    # delete its heatmap
