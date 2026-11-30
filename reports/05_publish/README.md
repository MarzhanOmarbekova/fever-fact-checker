---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: MoritzLaurer/DeBERTa-v3-base-mnli
datasets:
- pietrolesci/nli_fever
tags:
- fact-checking
- natural-language-inference
- fever
---

# FEVER claim verifier (DeBERTa-v3-base)

Given an **evidence** passage and a **claim**, predicts whether the evidence **SUPPORTS** the claim, **REFUTES** it, or
gives **NOT ENOUGH INFO**. Course project for *Introduction to NLP* (CSCI1407). Demo:
https://huggingface.co/spaces/marzhani/fever-fact-checker

## How to use

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
tok = AutoTokenizer.from_pretrained("marzhani/fever-claim-verifier")
model = AutoModelForSequenceClassification.from_pretrained("marzhani/fever-claim-verifier")
enc = tok("He died in 1798.", "Neefe died in 1789.", return_tensors="pt", truncation=True, max_length=256)
probs = torch.softmax(model(**enc).logits, -1)[0]
print({model.config.id2label[i]: float(p) for i, p in enumerate(probs)})
# entailment = SUPPORTS, neutral = NOT ENOUGH INFO, contradiction = REFUTES
```

Input order: **evidence first, claim second** (`[CLS] evidence [SEP] claim [SEP]`), max 256 tokens.

## Training

Fine-tuned from `MoritzLaurer/DeBERTa-v3-base-mnli` on all 208,346 FEVER-NLI training pairs:
{
 "model": "MoritzLaurer/DeBERTa-v3-base-mnli",
 "train_pairs": 208346,
 "max_seq_length": 256,
 "optimizer": "AdamW (betas 0.9/0.999, eps 1e-8)",
 "learning_rate": 2e-05,
 "weight_decay": 0.01,
 "lr_scheduler": "linear decay",
 "warmup": "6% of steps",
 "batch_size": 32,
 "epochs": 1,
 "loss": "cross-entropy with class weights {'SUPPORTS': 0.562, 'NOT ENOUGH INFO': 1.949, 'REFUTES': 1.414}",
 "regularisation": "dropout 0.1 (model default), weight decay 0.01",
 "early_stopping": "none (single epoch; curves checked for overfitting)",
 "precision": "fp16 mixed precision",
 "padding": "dynamic (DataCollatorWithPadding)",
 "truncation": "longest_first at 256 tokens",
 "seed": 42,
 "eval_every_steps": 650,
 "hardware": "Tesla T4"
}

## Evaluation

The labelled FEVER-NLI dev set was split in half by claim id: validation (model selection) and test (scored once).

| Split | macro F1 | accuracy |
|---|---|---|
| validation | 0.783 | 0.783 |
| **test** (n = 9999) | **0.781** (95% CI 0.773–0.789) | 0.781 |

Per-class F1 on test: SUPPORTS 0.849, NOT ENOUGH INFO 0.706, REFUTES 0.789.

| Model (test set) | Acc | Prec (macro) | Rec (macro) | F1 (macro) | Test n |
|---|---|---|---|---|---|
| DeBERTa-v3-base-MNLI (final) | 0.781 | 0.782 | 0.781 | 0.781 | 9,999 |
| Majority class | 0.333 | 0.111 | 0.333 | 0.167 | 9,999 |
| TF-IDF + LogReg | 0.606 | 0.613 | 0.605 | 0.601 | 9,999 |
| Claim-only TF-IDF + LogReg | 0.552 | 0.565 | 0.552 | 0.555 | 9,999 |

## Limitations

* English Wikipedia-style claims only; one claim checked against one evidence text. It does not search for evidence by itself.
* FEVER labels contain noise (duplicate pairs with conflicting labels; empty evidence labelled SUPPORTS/REFUTES).
* Claim wording alone carries signal (a claim-only model reaches about 0.65 macro F1 on validation), e.g. negations
  usually mean REFUTES; the model may partly rely on such cues.
* One training run (seed 42); run-to-run variation was not measured.
* Intended as an assistant that shows evidence and confidence, not as an automatic judge of truth.
