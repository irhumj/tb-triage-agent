# Deploying on Streamlit Community Cloud (free, no card)

1. Push these files to GitHub: webapp_streamlit/streamlit_app.py, webapp_streamlit/requirements.txt,
   .streamlit/config.toml and the updated agent/agent.py.
2. Go to https://share.streamlit.io and sign in with GitHub (account irhumj).
3. Create app -> "Deploy a public app from GitHub":
   - Repository: irhumj/tb-triage-agent
   - Branch: main
   - Main file path: webapp_streamlit/streamlit_app.py
   - App URL: choose a name, e.g. tb-triage-agent
4. Advanced settings:
   - Python version: 3.12
   - Secrets (TOML format), with a NEW Groq key:
         GROQ_API_KEY = "your-groq-key"
         LLM_MODEL = "openai/gpt-oss-120b"
5. Deploy. The first build installs PyTorch and takes several minutes.

Notes
- The app sleeps after 12 hours without visitors; the first visit after that wakes it (about a minute).
- Visitors use your Groq free quota. If it runs out, screening and WHO passages still work.
- Logs: "Manage app" (bottom right of the app) -> logs.
- Run locally: streamlit run webapp_streamlit/streamlit_app.py
