"""Fact checker demo: claim -> evidence from Wikipedia -> verdict from a model fine-tuned on FEVER-NLI.

Pipeline for every claim:
  1. Wikipedia search API -> top pages
  2. split pages into sentences, rank them against the claim with TF-IDF cosine similarity
  3. our NLI model (DeBERTa-v3-base, fine-tuned on FEVER-NLI) on the best sentences
  4. verdict: SUPPORTS / REFUTES / NOT ENOUGH INFO + the evidence sentences and links

Runs as a Gradio page (for people) and a JSON endpoint "verify" in Gradio's REST API (for the browser extension).
Works on plain CPU and on Hugging Face ZeroGPU hardware.
"""
import os
import re
import time
from functools import lru_cache

try:  # Hugging Face ZeroGPU hardware: `spaces` must be imported before torch touches CUDA
    import spaces
except ImportError:  # local run / plain CPU
    spaces = None

import gradio as gr
import numpy as np
import requests
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "marzhani/fever-claim-verifier")
WIKI_API = "https://en.wikipedia.org/w/api.php"
PROJECT_URL = os.environ.get("PROJECT_URL", "https://huggingface.co/spaces/marzhani/fever-fact-checker")
# Wikimedia asks API clients to identify themselves with a link; anonymous clients are rate-limited harder.
HEADERS = {"User-Agent": f"FeverClaimVerifier/1.0 ({PROJECT_URL}; university NLP course project)"}
N_PAGES, N_SENTENCES, MAX_CLAIMS = 3, 5, 5

# The model's head may use NLI names or FEVER names; map both to FEVER labels.
NAME_TO_LABEL = {"entailment": "SUPPORTS", "supports": "SUPPORTS",
                 "neutral": "NOT ENOUGH INFO", "not enough info": "NOT ENOUGH INFO",
                 "contradiction": "REFUTES", "refutes": "REFUTES"}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
HEAD_LABELS = [NAME_TO_LABEL[str(model.config.id2label[i]).lower()] for i in range(model.config.num_labels)]


# ---------- 1. retrieval ----------
def wiki_get(params, attempts=3):
    """Wikipedia API call; on 429 (too many requests) waits as long as the Retry-After header asks, then retries."""
    for _ in range(attempts):
        r = requests.get(WIKI_API, params={**params, "format": "json"}, headers=HEADERS, timeout=15)
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r.json()
        time.sleep(min(float(r.headers.get("retry-after", 2)), 15) + 0.5)
    r.raise_for_status()


@lru_cache(maxsize=256)
def search_titles(query, limit):
    data = wiki_get({"action": "query", "list": "search", "srsearch": query, "srlimit": limit})
    return tuple(hit["title"] for hit in data["query"]["search"])


@lru_cache(maxsize=256)
def lead_sections(titles):
    """Introductory sections of several pages in ONE request. FEVER claims were written from these lead
    sections, and fetching only them keeps us well under Wikipedia's rate limits."""
    data = wiki_get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max",
                     "redirects": 1, "titles": "|".join(titles)})
    pages = {p["title"]: p.get("extract", "") for p in data["query"]["pages"].values()}
    return tuple((t, pages[t]) for t in titles if pages.get(t))


def main_entity(claim):
    """First run of capitalised words, e.g. 'The Eiffel Tower is in Berlin' -> 'Eiffel Tower'."""
    words = re.findall(r"[\w'\-]+", claim)
    run = []
    for i, w in enumerate(words):
        if w[0].isupper() and not (i == 0 and w.lower() in {"the", "a", "an", "in", "on", "it"}):
            run.append(w)
        elif run:
            break
    return " ".join(run)


def candidate_titles(claim):
    """Like FEVER systems: pages about the claim's main entity first, then a search on the whole claim.
    Returns (titles, entity_titles)."""
    entity = main_entity(claim)
    entity_titles = list(search_titles(entity, 2)) if entity else []
    titles = list(entity_titles)
    for t in search_titles(claim, N_PAGES):
        if t not in titles:
            titles.append(t)
    return titles[:N_PAGES + 1], set(entity_titles)


ENTITY_BOOST = 0.25   # evidence should be about the claim's subject, not just share words with it
LEAD_BOOST = 0.15     # the first sentences of the subject's article hold its key facts (place, dates, type)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if 25 <= len(p.strip()) <= 400 and not p.strip().startswith("=")]


def retrieve(claim):
    candidates, boosts = [], []                     # (title, sentence), extra score
    titles, entity_titles = candidate_titles(claim)
    for title, text in lead_sections(tuple(titles)):
        for k, s in enumerate(split_sentences(text)):
            candidates.append((title, s))
            is_entity_page = title in entity_titles
            boosts.append(ENTITY_BOOST * is_entity_page + LEAD_BOOST * (is_entity_page and k < 3))
    if not candidates:
        return []
    texts = [claim] + [f"{t}. {s}" for t, s in candidates]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(texts)
    sims = cosine_similarity(tfidf[0], tfidf[1:]).ravel() + np.array(boosts)
    best = np.argsort(-sims)[:N_SENTENCES]
    return [dict(title=candidates[i][0], sentence=candidates[i][1], similarity=float(sims[i])) for i in best]


# ---------- 2. verification ----------
@torch.no_grad()
def _probs(evidences, claim, device):
    enc = tokenizer(evidences, [claim] * len(evidences), truncation=True, max_length=256,
                    padding=True, return_tensors="pt").to(device)
    return torch.softmax(model.to(device)(**enc).logits, dim=-1).float().cpu().numpy()


if spaces is not None:
    # On ZeroGPU a GPU is attached only while a function marked @spaces.GPU runs (in a separate process,
    # so the model in the main process stays on the CPU and can be used as a fallback).
    @spaces.GPU(duration=20)
    def _probs_gpu(evidences, claim):
        return _probs(evidences, claim, "cuda")


def nli_probs(evidences, claim):
    probs = None
    if spaces is not None and torch.cuda.is_available():
        try:
            probs = _probs_gpu(evidences, claim)
        except Exception as e:  # GPU quota used up / no GPU free right now -> CPU
            print("GPU call failed, using CPU:", repr(e)[:200])
    if probs is None:
        probs = _probs(evidences, claim, "cpu")
    return [{HEAD_LABELS[j]: float(p[j]) for j in range(len(HEAD_LABELS))} for p in probs]


def verify_claim(claim):
    try:
        evidence = retrieve(claim)
    except requests.RequestException:
        return dict(claim=claim, label="NOT ENOUGH INFO", confidence=0.0, evidence=[],
                    note="Wikipedia is not answering right now (rate limit). Try again in a few seconds.")
    if not evidence:
        return dict(claim=claim, label="NOT ENOUGH INFO", confidence=1.0, evidence=[],
                    note="No Wikipedia pages found for this claim.")
    passage = " ".join(f"{e['title']}. {e['sentence']}" for e in evidence[:3])
    singles = [f"{e['title']}. {e['sentence']}" for e in evidence]
    probs = nli_probs([passage] + singles, claim)
    for e, p in zip(evidence, probs[1:]):
        e["probs"] = p
    # The strongest piece of evidence decides: the combined passage or any single sentence.
    s = max(p["SUPPORTS"] for p in probs)
    r = max(p["REFUTES"] for p in probs)
    if max(s, r) >= 0.5:
        label, conf = ("SUPPORTS", s) if s >= r else ("REFUTES", r)
    else:
        label, conf = "NOT ENOUGH INFO", probs[0]["NOT ENOUGH INFO"]
    return dict(claim=claim, label=label, confidence=round(conf, 3), passage_probs=probs[0], evidence=evidence)


def split_claims(text):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 3]
    return sents[:MAX_CLAIMS]


def verify_text(text):
    return [verify_claim(c) for c in split_claims(text)]


# ---------- 3. Gradio page ----------
COLORS = {"SUPPORTS": "#1b7f3b", "REFUTES": "#b42318", "NOT ENOUGH INFO": "#8a6d1d"}


def render(results):
    if not results:
        return "<p>Enter a claim.</p>"
    html = []
    for r in results:
        color = COLORS[r["label"]]
        items = "".join(
            f"<li><a href='https://en.wikipedia.org/wiki/{e['title'].replace(' ', '_')}' target='_blank'>{e['title']}</a>: "
            f"{e['sentence']}</li>" for e in r["evidence"][:3])
        html.append(
            f"<div style='border-left:5px solid {color};padding:8px 12px;margin:10px 0'>"
            f"<div style='font-size:1.05em'><b>{r['claim']}</b></div>"
            f"<div style='color:{color};font-weight:600;margin:4px 0'>{r['label']} "
            f"({r['confidence']:.0%})</div>"
            f"<div style='font-size:0.9em'>Evidence from Wikipedia:<ul>{items or '<li>none found</li>'}</ul>"
            f"{'<i>' + r['note'] + '</i>' if r.get('note') else ''}</div></div>")
    return "".join(html)


with gr.Blocks(title="Fact checker (FEVER)") as demo:
    gr.Markdown("## Fact checker\nType a claim (or paste a short text). Each sentence is checked against "
                "Wikipedia with a DeBERTa-v3 model fine-tuned on FEVER.")
    inp = gr.Textbox(lines=4, label="Claim or text",
                     placeholder="Christian Gottlob Neefe died in 1789.")
    btn = gr.Button("Check", variant="primary")
    out = gr.HTML()
    gr.Examples(["Christian Gottlob Neefe died in 1798.", "Christian Gottlob Neefe died in 1789.",
                 "The Eiffel Tower is located in Berlin.", "Barack Obama was born in Hawaii."], inputs=inp)
    btn.click(lambda t: render(verify_text(t)), inp, out)
    inp.submit(lambda t: render(verify_text(t)), inp, out)

    # ---------- 4. JSON API for the browser extension ----------
    # Gradio's own REST API (works on ZeroGPU, goes through the request queue):
    #   POST /gradio_api/call/verify {"data": ["<text>"]} -> {"event_id": ...}
    #   GET  /gradio_api/call/verify/<event_id>           -> "event: complete\ndata: [{"results": [...]}]"
    api_btn = gr.Button(visible=False)
    api_out = gr.JSON(visible=False)
    api_btn.click(lambda t: {"results": verify_text(t)}, inp, api_out, api_name="verify")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
