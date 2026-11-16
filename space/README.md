---
title: Fact Checker FEVER
emoji: 🔎
colorFrom: green
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Fact checker (FEVER)

Type a claim; the app finds evidence on Wikipedia and classifies the claim as
SUPPORTS / REFUTES / NOT ENOUGH INFO.

1. Wikipedia search API -> pages about the claim's main entity + pages for the whole claim;
   their lead sections are fetched in one request (FEVER claims were written from lead sections)
2. sentences ranked against the claim with TF-IDF cosine similarity
3. DeBERTa-v3-base (MNLI start) fine-tuned on FEVER-NLI (208k pairs) scores the best sentences
4. the strongest piece of evidence decides the verdict

JSON API (used by the browser extension): `POST /api/verify` with `{"text": "..."}`.
