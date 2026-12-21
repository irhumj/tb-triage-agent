# Deploying the TB Triage web app on Google Cloud Run (free tier)

Cloud Run builds the Docker image in Google's cloud (no Docker needed on your laptop),
runs it only while someone is using it, and scales to zero when idle.

All commands: PowerShell, inside D:\tb-triage-agent.
Replace YOUR_PROJECT_ID with your project ID (step 2).

## 1. One-time account setup (in the browser)
1. Go to https://console.cloud.google.com and sign in with your PERSONAL Google account.
2. Create a project (e.g. name "tb-triage"). Note its Project ID.
3. Billing -> link a billing account (needs a card; the free tier covers a small demo).
4. Billing -> Budgets & alerts -> Create budget: amount 1 USD, alerts at 50% / 90% / 100%.
   Do this BEFORE deploying.

## 2. Install the Google Cloud CLI
Download the Windows installer from https://cloud.google.com/sdk/docs/install
(you can choose a folder on D: during installation). Then open a NEW PowerShell window:

    gcloud init                      # sign in, pick your project
    gcloud config set project YOUR_PROJECT_ID
    gcloud config set run/region us-central1
    gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com

## 3. Store the Groq key as a secret (never in code, never in the Dockerfile)
Use a NEW key from console.groq.com (delete the old ones). The key goes into a temporary file
WITHOUT a newline, is uploaded, then the file is deleted:

    Set-Content -Path key.tmp -Value "PASTE-NEW-GROQ-KEY" -NoNewline
    gcloud secrets create groq-api-key --data-file=key.tmp
    Remove-Item key.tmp

Let Cloud Run read it (the number comes from the first command):

    gcloud projects describe YOUR_PROJECT_ID --format="value(projectNumber)"
    gcloud secrets add-iam-policy-binding groq-api-key --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/secretmanager.secretAccessor"

## 4. Deploy (builds in the cloud; first build takes ~10 minutes)

    gcloud run deploy tb-triage --source . --port 7860 --memory 2Gi --cpu 2 --timeout 300 --concurrency 2 --min-instances 0 --max-instances 1 --allow-unauthenticated --set-env-vars "LLM_PROVIDER=groq,LLM_MODEL=openai/gpt-oss-120b" --set-secrets "GROQ_API_KEY=groq-api-key:latest"

If it asks to create an Artifact Registry repository, answer Y.
At the end it prints the Service URL: that is your live demo link.

What the flags do:
- --memory 2Gi --cpu 2      PyTorch + model + the MCP server process need ~1.5 GB
- --max-instances 1         caps cost: never more than one copy running
- --min-instances 0         sleeps when idle (free); first visit after a break takes ~30-60 s
- --concurrency 2           at most 2 requests at once per copy, so memory is not exceeded
- --set-secrets             the Groq key is injected at runtime from Secret Manager

## 5. Check it
- Open the Service URL, try a sample X-ray and a TB question.
- Logs if something fails:   gcloud run services logs read tb-triage --limit 50
- Health check:              <Service URL>/health   (should show llm_configured: true)

## 6. Update after changing code
Run the same deploy command again.

## Costs to know
- Requests, CPU and memory: within the monthly free tier for a demo.
- The built image is stored in Artifact Registry; beyond the free storage this can cost a few cents
  per month. Delete old images in Artifact Registry if the budget alert fires.
- Public visitors use YOUR Groq free quota (200k tokens/day for gpt-oss-120b).
