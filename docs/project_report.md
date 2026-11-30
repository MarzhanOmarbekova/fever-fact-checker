# Project Report — Fact Checker: Claim Verification on FEVER

**Course:** Introduction to NLP (CSCI1407), KBTU · **Author:** Marzhan Omarbekova
**Model:** https://huggingface.co/marzhani/fever-claim-verifier · **Demo:** https://huggingface.co/spaces/marzhani/fever-fact-checker

---

## 1. Problem

False and misleading claims spread faster than people can check them. Our system takes a short factual **claim** and an
**evidence** passage from Wikipedia and decides whether the evidence **SUPPORTS** the claim, **REFUTES** it, or gives
**NOT ENOUGH INFO** (NEI).

* **Task type:** sentence-pair classification (natural language inference), 3 classes.
* **Input:** `[CLS] evidence [SEP] claim [SEP]`, up to 256 subword tokens.
* **Output:** a probability for each class; the label is the class with the highest probability, and that probability is
  shown as the confidence.
* **Users:** readers, students and journalists who want a quick, explainable first check of a sentence. The tool is an
  assistant that shows evidence and confidence, not an automatic judge of truth.
* **Success criterion:** macro F1 on a held-out test set that never took part in any decision, clearly above simple
  baselines on the same split.

## 2. Dataset and preprocessing (notebook 01)

### 2.1 Source
FEVER (Thorne et al., 2018): annotators wrote claims from Wikipedia sentences and labelled them against Wikipedia. We use
**FEVER-NLI** (`pietrolesci/nli_fever` on the Hugging Face Hub), where each claim is paired with its evidence text.
Label ids: 0 = entailment = SUPPORTS, 1 = neutral = NEI, 2 = contradiction = REFUTES.

### 2.2 Splits

| Split | Pairs | Unique claims | SUPPORTS | NEI | REFUTES |
|---|---|---|---|---|---|
| train | 208,346 | 145,449 | 59.3% | 17.1% | 23.6% |
| validation (half of dev) | 9,999 | 9,999 | ≈ 1/3 | ≈ 1/3 | ≈ 1/3 |
| test (other half of dev) | 9,999 | 9,999 | 3,331 | 3,302 | 3,366 |

The official FEVER test set (19,998 pairs) has no labels, so we split the labelled dev set in half **by claim id**
(seed 42): the first half is validation (used for all decisions), the second is test (scored once at the end). The split
is saved in `reports/01_dataset/split_cids.json`.

### 2.3 Data quality findings
* **Empty evidence:** 5,194 training pairs (all NEI); 1,789 dev pairs, of which 676 are labelled SUPPORTS or REFUTES —
  these cannot be decided from the given text (label noise).
* **Duplicates:** 12,040 duplicate pairs in train, 496 of them with conflicting labels.
* **Formatting artifacts:** Wikipedia text is tokenised PTB-style (`word ,`), 97.5% of evidence has a space before
  punctuation; 15.6% contains non-ASCII characters (names, diacritics).
* **Length:** median 67 tokens per pair (train), 95th percentile 168–175; only 0.39% / 0.30% / 0.27% of
  train / val / test pairs are longer than 256 tokens and get truncated.

### 2.4 Leakage checks
We compared claim ids, exact and normalised claim text, (claim, evidence) pairs and evidence between splits:
only **2 test claims** and 1 validation claim also appear in train. 188 test pairs (1.9%) also occur in validation,
which the model never trained on. Notebook 04 reports the score both with and without these pairs (no change: 0.781).

### 2.5 Preprocessing decisions
| Decision | Why |
|---|---|
| No lower-casing, no stop-word removal, no stemming | the transformer was pretrained on cased raw text; words like *not*, *only*, *never* decide the label |
| Keep empty-evidence and duplicate pairs in train | they are part of the real data distribution; removing them would make the test unrepresentative |
| SentencePiece subword tokenizer (128k vocab) | handles rare names by splitting them into pieces; [UNK] rate 1.95% |
| Truncation `longest_first` at 256 | covers >99.6% of pairs completely; cuts the longer of the two texts first |
| Dynamic padding per batch | pads to the longest sequence in the batch, not to 256: faster, same result |

## 3. Baselines (notebook 02)

All baselines use exactly the same train / validation / test split.

* **Majority class:** always predicts SUPPORTS.
* **TF-IDF + logistic regression:** TF-IDF (word 1–2-grams, 200k features, sublinear tf) of claim and of evidence,
  their element-wise product, cosine similarity, word overlap and a negation flag (600,003 features); multinomial
  logistic regression with balanced class weights; C ∈ {0.1, 1, 10} chosen on validation (C = 1, val macro F1 0.593).
* **Claim-only TF-IDF + LR:** the same model that sees **only the claim**. It measures how much the claim wording alone
  reveals the label (annotation artifacts).

## 4. Proposed model and model selection (notebook 03)

### 4.1 Architecture
**DeBERTa-v3-base cross-encoder** (`MoritzLaurer/DeBERTa-v3-base-mnli`, already fine-tuned on MultiNLI):
embedding layer (128k vocab × 768) → 12 transformer layers (12-head self-attention with disentangled content /
relative-position attention, feed-forward 3072) → pooler on [CLS] → linear layer to 3 classes → softmax.
**184.4M parameters**, all fine-tuned. A cross-encoder reads evidence and claim together, so every claim token can
attend to every evidence token (e.g. *1789* in the claim vs *1798* in the evidence).

### 4.2 Model selection on validation
Each candidate was fine-tuned on the same 40,000 training pairs for one epoch and compared by **validation** macro F1:

| Candidate | Params (trainable) | Val macro F1 |
|---|---|---|
| DeBERTa-v3-base | 184M (184M) | 0.762 |
| **DeBERTa-v3-base-MNLI (selected)** | 184M (184M) | **0.776** |
| DeBERTa-v3-large + LoRA (r = 16) | 435M (3.4M) | 0.777 |
| ModernBERT-base | 150M (150M) | 0.733 |
| Claim-only DeBERTa (control) | 184M | 0.650 |
| Off-the-shelf large NLI model (reference, no training) | 435M (0) | 0.784 |

The MNLI-pretrained base model was selected: it is as good as the large model with LoRA (difference 0.001, within noise)
while being 2.4× smaller and faster. The claim-only control (0.650) shows the data has shortcuts, so the main model must
clearly beat it to show it uses the evidence.

## 5. Training (notebook 03)

| Setting | Value |
|---|---|
| Training data | all 208,346 training pairs, 1 epoch = 6,511 steps |
| Loss | cross-entropy with class weights w_c = N / (3·N_c): SUPPORTS 0.562, NEI 1.949, REFUTES 1.414 |
| Optimizer | AdamW (β 0.9 / 0.999, ε 1e-8), learning rate 2e-5, weight decay 0.01 |
| Schedule | linear warm-up over 6% of steps, then linear decay to 0 |
| Batch size / max length | 32 / 256 tokens, dynamic padding |
| Regularisation | dropout 0.1, weight decay 0.01, single epoch |
| Precision | fp16 mixed precision |
| Seed / hardware | 42 / Google Colab NVIDIA T4 (16 GB), peak memory 11.4 GB |
| Time | 74.4 min including 10 evaluations for the curves |
| Checkpoint rule | model after the full epoch (fixed in advance) |

Every 650 steps the model was evaluated (without class weights) on the validation set and on a 5,000-pair sample of the
training set; see `reports/03_training/learning_curves.png` and `log_history.csv`.

| Step | Val loss | Val macro F1 | Train-sample loss | Train-sample macro F1 |
|---|---|---|---|---|
| 650 | 0.691 | 0.763 | 0.293 | 0.846 |
| 1,300 | 0.679 | 0.773 | 0.269 | 0.873 |
| 3,250 | 0.742 | 0.779 | 0.243 | 0.884 |
| 6,511 | 0.768 | **0.784** | 0.205 | 0.904 |

**Reading the curves.** Training loss falls quickly in the first 500 steps (the model already knows NLI from MNLI) and
then flattens. Validation macro F1 rises from 0.763 to 0.784 and **plateaus after ~4,500 steps**, so the model has
converged. Validation loss rises slightly (0.68 → 0.77) while F1 rises: the model becomes more confident, and
cross-entropy heavily penalises its remaining confident mistakes. This is mild overfitting in *confidence* rather than in
*decisions*, confirmed by the calibration analysis (ECE 0.11) — and a reason not to train a second epoch. The
train/validation gap already exists at step 650, after only 10% of the data was seen, so it mostly reflects the
difference between the FEVER train and dev distributions rather than memorisation.

## 6. Evaluation (notebook 04)

### 6.1 Main results (test set, n = 9,999, same split for all models)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test n |
|---|---|---|---|---|---|
| Majority class | 0.333 | 0.111 | 0.333 | 0.167 | 9,999 |
| Claim-only TF-IDF + LR | 0.552 | 0.565 | 0.552 | 0.555 | 9,999 |
| TF-IDF + LR | 0.606 | 0.613 | 0.605 | 0.601 | 9,999 |
| **DeBERTa-v3-base-MNLI (ours)** | **0.781** | **0.782** | **0.781** | **0.781** | 9,999 |

* **95% bootstrap CI** (1,000 resamples): macro F1 0.773–0.789.
* **Paired bootstrap vs TF-IDF + LR:** +0.180 macro F1 (95% CI 0.170–0.190); vs claim-only: +0.227 (0.215–0.237).
  The improvement is far beyond test-sample noise.
* **Validation vs test:** 0.784 vs 0.781 — the test score matches validation, no sign of overfitting to validation.

Per-class results on test:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| SUPPORTS | 0.842 | 0.856 | 0.849 |
| NOT ENOUGH INFO | 0.690 | 0.722 | 0.706 |
| REFUTES | 0.815 | 0.764 | 0.789 |

### 6.2 Confusion matrix (rows = true, columns = predicted)

| | SUPPORTS | NEI | REFUTES |
|---|---|---|---|
| SUPPORTS | **2,851** | 387 | 93 |
| NEI | 427 | **2,385** | 490 |
| REFUTES | 107 | 687 | **2,572** |

SUPPORTS and REFUTES are confused in only ~3% of cases; almost all errors involve NEI. The most frequent error is
REFUTES predicted as NEI (687): the model sees that the evidence does not support the claim but is unsure it contradicts
it.

### 6.3 Robustness

| Test subset | n | Macro F1 |
|---|---|---|
| full test | 9,999 | 0.781 |
| without claims also seen in train/validation | 9,783 | 0.781 |
| without empty evidence | 9,124 | 0.791 |
| without both | 8,927 | 0.791 |

### 6.4 Error analysis
* **Label noise.** Many of the most confident "errors" are wrong labels, e.g. *"L. Ron Hubbard was born in 1986"* is
  labelled SUPPORTS while the evidence says 1911 — the model's REFUTES is correct.
* **Empty evidence.** 875 test pairs have no evidence text; when such a pair is labelled SUPPORTS/REFUTES the model
  answers NEI, which is logically right. Removing them raises macro F1 to 0.791.
* **Negation shortcut.** 85% of test claims with *not / never / only* are REFUTES. On them accuracy is 0.857 but macro F1
  only 0.612: the model almost always says REFUTES and misses rarer SUPPORTS/NEI claims with negation.
* **Paraphrase is the main weakness.** When claim and evidence share < 30% of words (1,130 pairs), accuracy drops to
  0.63 (macro F1 0.45); with ≥ 70% overlap accuracy is 0.82.
* **Numbers and dates are not a weakness:** macro F1 0.782 with a number in the claim vs 0.780 without.

Correct and incorrect examples with probabilities are listed in `reports/04_evaluation/` (notebook 04, §4.7).

### 6.5 Calibration and speed
* **ECE = 0.11.** The model is over-confident: at confidence 0.90–0.99 it is right in 87% of cases, at ≥ 0.99 in 81%.
  Temperature scaling on validation would fix most of this.
* **Speed (T4):** median latency 25.7 ms per pair (p95 33.7 ms); throughput 391 pairs/s at batch size 64. Weights 704 MB
  (fp32).

### 6.6 What the metrics do not measure
Evidence retrieval (the demo searches Wikipedia itself, which can fail), the full FEVER score (correct label *and* correct
evidence), robustness to paraphrases and non-Wikipedia text, and run-to-run variance (one seed).

## 7. Demo and deployment
* **Model repository** on the Hugging Face Hub: weights, tokenizer, model card with the results above, metric files and
  figures.
* **Web demo** (Gradio on Hugging Face Spaces, ZeroGPU): splits the user's text into claims, retrieves evidence from
  Wikipedia (search API → lead sections → TF-IDF sentence ranking), runs the model on the top sentences and shows a
  verdict, confidence and the evidence with links.
* **Chrome extension** (Manifest V3): select text on any page → *Check facts* → the extension calls the Space's REST
  API and shows the result cards. No model runs in the browser.
* **Notebook 05** shows the inference pipeline step by step: text → tokens → ids → logits → softmax → label.

## 8. Conclusion, limitations and future work
A fine-tuned DeBERTa-v3-base cross-encoder reaches **0.781 macro F1** on a held-out FEVER test set, **+0.18** over a
strong TF-IDF baseline on the same split, at ~26 ms per pair on a T4.

**Limitations:** English Wikipedia-style claims only; one claim against one evidence text; label noise and annotation
shortcuts in FEVER; one training seed; over-confident probabilities; in the demo, TF-IDF evidence retrieval is the weakest
component.

**Future work:** dense retrieval and a reranker for evidence search, temperature scaling, training on more NLI data
(ANLI, WANLI), cleaning noisy labels, several seeds, multilingual models (mDeBERTa, XLM-R).

## References
* Thorne et al. (2018). *FEVER: a large-scale dataset for Fact Extraction and VERification.* NAACL.
* He et al. (2021/2023). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention* / *DeBERTaV3.* ICLR.
* Williams et al. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference (MultiNLI).* NAACL.
* Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
* Gururangan et al. (2018). *Annotation Artifacts in Natural Language Inference Data.* NAACL.
* Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization (AdamW).* ICLR.
