# Container for the web app: runs on Google Cloud Run, Hugging Face Spaces or any Docker host.
# API keys are NEVER written here. They are given to the running container as secrets / env vars.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# Run as a normal user, not root
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (no GPU needed)
COPY requirements-app.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-app.txt

COPY --chown=user . .
USER user

# Cloud Run tells the app which port to use in $PORT; 7860 is the default elsewhere
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
