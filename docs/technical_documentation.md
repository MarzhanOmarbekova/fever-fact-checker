# Technical Documentation — Fact Checker (FEVER)

This document explains how to run, reproduce and use every part of the project. The results themselves and their
discussion are in [project_report.md](project_report.md).

## 1. Components

```
FEVER-NLI (HF Hub) ──► 01 data + split ──► 02 baselines
                              │
                              └──────────► 03 training ──► models/final_model ──► 04 evaluation
                                                                   │
                                                                   └──► 05 model card + upload ──► HF model repo
                                                                                                       │
                     Chrome extension ──REST──► HF Space (Gradio app, Wikipedia retrieval + model) ◄──┘
```

| Component | Location | Runs on |
|---|---|---|
| Notebooks 01–05 | `notebooks/` | Google Colab (01, 02, 05: CPU; 03, 04: T4 GPU) or locally |
| Notebook outputs | `reports/<notebook>/` | written by the notebooks |
| Trained model | `MyDrive/fever-fact-checker/models/final_model` (not in git, 704 MB) and https://huggingface.co/marzhani/fever-claim-verifier | — |
| Demo web app | `space/app.py` → https://huggingface.co/spaces/marzhani/fever-fact-checker | HF Spaces, ZeroGPU |
| Browser extension | `extension/` | Chrome (Manifest V3) |
| Earlier course steps | `course_steps/` (TF-IDF, Word2Vec, BiLSTM/ESIM) | Colab |

## 2. Environment

* Python 3.13; package versions are pinned in [`requirements.txt`](../requirements.txt).
* Each notebook installs what Colab lacks in its first cell and saves the exact versions and hardware to
  `reports/<notebook>/environment.json`.
* Final runs: Google Colab, NVIDIA Tesla T4 (16 GB), torch 2.14.1, transformers 5.22.1, datasets 4.8.5.
* No secrets are stored in the repository. Uploading to the Hub (notebook 05) reads a write token from Colab
  Secrets under the name `HF_TOKEN`; the dataset is public and needs no token.

**transformers 5 notes** (the code already handles these): `TrainingArguments` has no `warmup_ratio` (we pass
`warmup_steps=0.06`, a fraction of total steps), and `Trainer` takes no `tokenizer=` argument (we pass only a
`DataCollatorWithPadding(tokenizer)`). The original `MoritzLaurer/DeBERTa-v3-base-mnli` tokenizer files need
`tiktoken` under transformers ≥ 5.2; notebook 01 therefore loads the identical tokenizer saved with our model
(`marzhani/fever-claim-verifier`, which includes `tokenizer.json`).

## 3. Running the notebooks

1. Upload the repository folder to Google Drive as `MyDrive/fever-fact-checker`.
2. Open a notebook with Google Colaboratory. For 03 and 04: *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. Allow Drive access when asked. Changing the runtime type restarts the session — run all cells
   again from the top.
4. Order: 01 → 02 → 03 → 04 → 05. 02 needs the split from 01; 04 needs the model from 03 and the baseline predictions
   from 02; 05 needs the outputs of 03 and 04.

Run outside Colab, the notebooks use the repository folder as root and write to `reports/`. Setting the environment
variable `SMOKE=1` runs a tiny version of every notebook (small samples, batch size 4) to check that the code works
end-to-end on a CPU.

| Notebook | Time (Colab) | Main outputs in `reports/` |
|---|---|---|
| 01 dataset & preprocessing | ~5 min CPU | `01_dataset/dataset_summary.json`, `split_cids.json`, length/class figures |
| 02 baselines | ~25 min CPU | `02_baselines/metrics.json`, `test_predictions.csv`, confusion matrix, top TF-IDF weights |
| 03 training | ~75 min T4 | `03_training/training_config.json`, `log_history.csv`, `learning_curves.png`, `experiment_record.json`, `screening_results.csv`; model → `models/final_model/` |
| 04 evaluation | ~3 min T4 | `04_evaluation/metrics.json`, `results_table.csv`, `test_predictions.csv`, confusion matrix, calibration, examples |
| 05 publish | ~3 min CPU | `05_publish/README.md` (model card); upload to the Hub |

## 4. Data pipeline (notebook 01)

* Loaded with `datasets.load_dataset("pietrolesci/nli_fever")`. Fields used: `cid` (claim id), `fid`, `premise` (the
  **claim**), `hypothesis` (the **evidence**), `label` (0 SUPPORTS, 1 NEI, 2 REFUTES).
* **Split:** unique dev claim ids are sorted and shuffled with `np.random.default_rng(42)`; the first half becomes
  validation, the second test. Saved to `split_cids.json`; notebooks 02–04 read this file, so all models use exactly
  the same pairs.
* **Leakage check:** `overlap()` compares splits by claim id, exact claim text, normalised claim text, (claim, evidence)
  pair and evidence text.
* **No text cleaning** is applied (see the report, §2.5). Tokenization happens in 03/04.

## 5. Baselines (notebook 02)

* `features()` builds the TF-IDF representation: two `TfidfVectorizer`s (claim, evidence; 1–2-grams, max 200k features,
  `sublinear_tf=True`), the element-wise product claim × evidence, cosine similarity, word-overlap ratio and a negation
  flag → 600,003 sparse features.
* `fit_select()` trains `LogisticRegression(class_weight="balanced", solver="lbfgs")` for C ∈ {0.1, 1, 10} and keeps
  the C with the best **validation** macro F1 (C = 1). The table also records iterations used and convergence (C = 1
  converges in 267 L-BFGS iterations; C = 10 needs 563 and is slightly worse when fully converged, so the choice does not
  depend on the iteration limit).
* The claim-only variant uses only the claim features.
* Test predictions are saved with `cid` so notebook 04 can run a paired bootstrap on exactly the same pairs.

## 6. Model and training (notebook 03)

### 6.1 Input format
```
tokenizer(evidence, claim, truncation="longest_first", max_length=256)
→ [CLS] evidence tokens [SEP] claim tokens [SEP]
→ input_ids, token_type_ids, attention_mask
```
Padding is added per batch by `DataCollatorWithPadding`.

### 6.2 Label mapping
The base model's head is `{0: entailment, 1: neutral, 2: contradiction}`. `load_model()` reads `config.id2label` and
maps names to our label ids (`entailment/supports → 0`, `neutral/not enough info → 1`, `contradiction/refutes → 2`).
The same mapping is used in notebook 04, notebook 05 and the demo, so any head order is handled correctly.

### 6.3 Loss
`WeightedTrainer.compute_loss` applies `CrossEntropyLoss(weight=class_weights)` **only while training**
(`model.training == True`); evaluation uses the plain cross-entropy so validation and train-sample losses are
comparable. Weights: w_c = N / (3 · N_c) → SUPPORTS 0.562, NEI 1.949, REFUTES 1.414.

### 6.4 Configuration
The full configuration is the `CONFIG` dict in notebook 03, saved as `reports/03_training/training_config.json` and
uploaded to the Hub:

```json
{
 "model": "MoritzLaurer/DeBERTa-v3-base-mnli", "train_pairs": 208346, "max_seq_length": 256,
 "optimizer": "AdamW (betas 0.9/0.999, eps 1e-8)", "learning_rate": 2e-05, "weight_decay": 0.01,
 "lr_scheduler": "linear decay", "warmup": "6% of steps", "batch_size": 32, "epochs": 1,
 "loss": "cross-entropy with class weights", "regularisation": "dropout 0.1, weight decay 0.01",
 "precision": "fp16 mixed precision", "padding": "dynamic", "truncation": "longest_first at 256",
 "seed": 42, "eval_every_steps": 650, "hardware": "Tesla T4"
}
```

### 6.5 Model selection
`RUN_SCREENING = False` shows the recorded comparison (40k training pairs, 1 epoch each, scored on validation);
`True` re-runs it (~2 h on a T4). Candidates: `microsoft/deberta-v3-base`, `MoritzLaurer/DeBERTa-v3-base-mnli`,
`microsoft/deberta-v3-large` with LoRA (r = 16 on query/key/value projections, via `peft`), `answerdotai/ModernBERT-base`,
a claim-only control, and the off-the-shelf reference `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`.

### 6.6 Checkpoint and experiment record
* Checkpoint rule (fixed in advance): the model after one full epoch. The test set is not used anywhere in notebook 03.
* Saved with `save_pretrained()` (model and tokenizer) to `models/final_model/`.
* `experiment_record.json` stores the finish time, steps (6,511), runtime (74.4 min), peak GPU memory (11.4 GB),
  parameter count (184,424,451), validation metrics, configuration and environment.

## 7. Evaluation (notebook 04)

* `predict_proba()` sorts pairs by length (less padding), runs batches of 64 under fp16 autocast and reorders the head's
  columns to SUPPORTS / NEI / REFUTES.
* `scores()` returns accuracy, macro and weighted precision / recall / F1 and per-class metrics (scikit-learn).
* Bootstrap: 1,000 resamples of the test pairs → 95% CI. Paired bootstrap: the same resamples applied to our model's and
  a baseline's predictions (aligned by `cid`, checked with an assertion) → CI of the difference.
* Also computed: robustness subsets, error groups (numbers, negation, evidence length, word overlap), calibration bins
  and ECE, correct/incorrect examples, latency (single pair) and throughput (batch 64).

## 8. Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("marzhani/fever-claim-verifier")
model = AutoModelForSequenceClassification.from_pretrained("marzhani/fever-claim-verifier").eval()

evidence = "Christian Gottlob Neefe (5 February 1748 - 28 January 1798) was a German opera composer."
claim = "Christian Gottlob Neefe died in 1789."
enc = tok(evidence, claim, truncation=True, max_length=256, return_tensors="pt")   # evidence first!
with torch.inference_mode():
    probs = torch.softmax(model(**enc).logits, -1)[0]
print({model.config.id2label[i]: round(float(p), 3) for i, p in enumerate(probs)})
# entailment = SUPPORTS, neutral = NOT ENOUGH INFO, contradiction = REFUTES
```

Notebook 05 (§5.1, `explain()`) prints every intermediate step: tokens, ids, logits, softmax probabilities and label.

## 9. Demo web app (`space/app.py`)

Deployed as a Gradio Space on ZeroGPU hardware (a GPU is attached only while the `@spaces.GPU` function runs; the app
falls back to CPU if no GPU is available). The model id can be changed with the `MODEL_ID` environment variable.

For each sentence of the input (up to 5 claims):
1. `candidate_titles()` — searches Wikipedia for the claim's main entity (first run of capitalised words) and for the
   whole claim.
2. `lead_sections()` — downloads the introductory sections of those pages in one API request (cached, with retries on
   HTTP 429).
3. `retrieve()` — splits them into sentences and ranks them by TF-IDF cosine similarity to the claim, plus +0.25 for the
   entity's own page and +0.15 for its first three sentences; keeps the top 5.
4. `nli_probs()` — runs the model on the top-3 sentences joined together and on each of the 5 sentences alone.
5. `verify_claim()` — the strongest evidence decides: if the highest SUPPORTS or REFUTES probability is ≥ 0.5, that
   label wins; otherwise NOT ENOUGH INFO.

**REST API** (used by the extension):
```
POST https://marzhani-fever-fact-checker.hf.space/gradio_api/call/verify   body: {"data": ["<text>"]}
→ {"event_id": "..."}
GET  https://marzhani-fever-fact-checker.hf.space/gradio_api/call/verify/<event_id>
→ server-sent events; the "complete" event holds a list of
  {claim, label, confidence, passage_probs, evidence: [{title, sentence, similarity, probs}]}
```

**Updating the Space:** upload `space/app.py`, `space/requirements.txt` and `space/README.md` to the Space repository.
After a new model upload, restart the Space (*Settings → Restart this Space*) so it downloads the new weights.

## 10. Chrome extension (`extension/`)

* `manifest.json` — Manifest V3; permissions `activeTab`, `scripting`, `contextMenus`, `storage`; host permission
  `https://*.hf.space/*` (the Space API only).
* `background.js` — adds the *Check facts* context-menu item for selected text.
* `popup.html` / `popup.js` — takes the selected text (or typed text), calls the Space API (`callSpace()`) and renders a
  colored card per claim with the verdict, confidence and evidence links.

**Install:** `chrome://extensions` → enable *Developer mode* → *Load unpacked* → select the `extension/` folder.
The extension contains no model; if the Space is asleep, the first request takes up to a minute while it starts.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `NameError` after changing the runtime type | the session was restarted — *Run all* from the top |
| Evaluation cell runs for many minutes | runtime is on CPU; switch to T4 (disconnect other GPU sessions first) |
| `ConvergenceWarning` in 02 | only with `max_iter=300` for C = 10; does not change the selected C (see §5) |
| CUDA out of memory in 03 | lower `batch` in `FINAL` to 16 (keep the learning rate) |
| Demo answers NOT ENOUGH INFO with a Wikipedia note | Wikipedia rate limit; retry after a few seconds |
| Demo is slow on the first request | the Space was sleeping or ZeroGPU quota is used up (falls back to CPU) |
