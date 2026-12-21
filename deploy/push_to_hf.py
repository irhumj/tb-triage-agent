"""
deploy/push_to_hf.py - publish the app as a Hugging Face Space (Docker).

What it does:
  1. Creates the Space <your-username>/tb-triage-agent if it does not exist yet.
  2. Uploads ONLY the files the app needs (no raw datasets, no .venv, no notebooks).
  3. Stores GROQ_API_KEY / GEMINI_API_KEY as Space *secrets* (encrypted, never in the code) and
     LLM_PROVIDER / LLM_MODEL as Space variables, if they are set in your terminal.
Hugging Face then builds the Docker image and starts the app (first build: ~5-10 minutes).

Run from the project folder, with a Hugging Face WRITE token in HF_TOKEN:
    python deploy/push_to_hf.py
"""

import os
import sys

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE_NAME = "tb-triage-agent"

FILES = [                                    # everything the running app imports or reads
    "Dockerfile", "requirements-app.txt",
    "app/main.py", "app/static/index.html",
    "app/samples/tbx11k_tb.png", "app/samples/tbx11k_healthy.png", "app/samples/shenzhen_tb.png",
    "agent/agent.py",
    "mcp_server/server.py",
    "src/predict.py", "src/data.py",
    "rag/search.py", "rag/chunks.json",
    "results/best_model.pt", "results/decision_rule.json", "results/final_results.csv",
]


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN first: a Hugging Face token with WRITE access.")
    missing = [f for f in FILES if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        sys.exit(f"Missing files: {missing}")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    print("Space:", repo_id)

    for f in FILES:                          # best_model.pt (28 MB) is handled as a large file automatically
        api.upload_file(path_or_fileobj=os.path.join(ROOT, f), path_in_repo=f,
                        repo_id=repo_id, repo_type="space", commit_message=f"Upload {f}")
        print("  uploaded", f)
    api.upload_file(path_or_fileobj=os.path.join(ROOT, "deploy", "SPACE_README.md"), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="space", commit_message="Space description")

    for secret in ("GROQ_API_KEY", "GEMINI_API_KEY"):          # encrypted on the Space, never in code
        if os.environ.get(secret):
            api.add_space_secret(repo_id, secret, os.environ[secret])
            print("  set secret", secret)
    for var in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_MODEL"):   # plain settings
        if os.environ.get(var):
            api.add_space_variable(repo_id, var, os.environ[var])
            print(f"  set variable {var} = {os.environ[var]}")

    print(f"\nDone. Build progress and the live app: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
