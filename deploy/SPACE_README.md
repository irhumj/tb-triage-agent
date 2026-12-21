---
title: TB X-ray Triage Agent
emoji: 🫁
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Calibrated TB chest X-ray triage with an MCP agent
---

# TB Chest X-ray Triage Agent (research prototype)

**Not for diagnosis.** Upload a frontal chest X-ray and the app returns one of three triage decisions
(TB likely / refer to a human reader / TB unlikely) from a frozen, calibrated DenseNet121, plus a Grad-CAM
heatmap and an explanation from a Gemini agent that cites WHO TB screening guidance.

- The decision comes from the model and frozen thresholds; the language model only explains it.
- Tools are served through the Model Context Protocol (MCP): `screen_xray` and `search_guidelines`.
- External validation: AUROC 0.9996 on TBX11K, but 0.56 (Shenzhen) and 0.62 (Montgomery) on hospitals
  not seen in training. The app shows this warning with every result.

Code: see the project's GitHub repository.
