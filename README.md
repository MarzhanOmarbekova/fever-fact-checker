# Fact Checker: claim verification on FEVER

Given a **claim** and an **evidence** passage from Wikipedia, the model predicts whether the evidence
**SUPPORTS** the claim, **REFUTES** it, or gives **NOT ENOUGH INFO**.

> Course project · Introduction to NLP (CSCI1407) · Marzhan Omarbekova

| | |
|---|---|
| Task | sentence-pair classification (natural language inference), 3 classes |
| Data | FEVER-NLI (`pietrolesci/nli_fever`), English Wikipedia, 208k training pairs |
| Model | DeBERTa-v3-base (pretrained on MNLI), fine-tuned as a cross-encoder |
| Main metric | macro F1 on a held-out test set (also accuracy, per-class precision / recall / F1) |
| Demo | https://huggingface.co/spaces/marzhani/fever-fact-checker |
| Model | https://huggingface.co/marzhani/fever-claim-verifier |

## Results (held-out test set, n = 9,999, same split for all models)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test n |
|---|---|---|---|---|---|
| Majority class | 0.333 | 0.111 | 0.333 | 0.167 | 9,999 |
| Claim-only TF-IDF + LogReg | 0.552 | 0.565 | 0.552 | 0.555 | 9,999 |
| TF-IDF + LogReg | 0.606 | 0.613 | 0.605 | 0.601 | 9,999 |
| **DeBERTa-v3-base-MNLI, fine-tuned (ours)** | **0.781** | **0.782** | **0.781** | **0.781** | 9,999 |

* Macro F1 95% bootstrap CI: 0.773–0.789; gain over TF-IDF + LogReg: +0.180 (paired bootstrap CI 0.170–0.190).
* Validation macro F1 0.784 (the checkpoint after one epoch, rule fixed in advance; the test set was scored once).
* Per-class F1: SUPPORTS 0.849 · NOT ENOUGH INFO 0.706 · REFUTES 0.789.
* Training: 1 epoch on 208k pairs, 74 min on a Colab T4. Inference: ~26 ms per pair on a T4.

Learning curves, confusion matrix, error analysis and calibration: [docs/project_report.md](docs/project_report.md).
How to run and use everything: [docs/technical_documentation.md](docs/technical_documentation.md).

## Repository structure

```
notebooks/
  01_dataset_and_preprocessing.ipynb    data, classes, quality, split, leakage checks, tokenizer      (CPU)
  02_baselines.ipynb                    majority class and TF-IDF + logistic regression, same split     (CPU)
  03_training_and_model_selection.ipynb model comparison on validation + final training with curves    (GPU)
  04_evaluation_and_error_analysis.ipynb held-out test metrics, confusion matrix, errors               (GPU or CPU)
  05_publish_to_huggingface.ipynb       model card and upload to the Hugging Face Hub
reports/       outputs of the notebooks: metrics, figures, predictions (one folder per notebook)
space/         demo web app (Gradio) running on Hugging Face Spaces
extension/     Chrome extension that checks selected text through the demo's API
docs/          project proposal, report, technical documentation
course_steps/  earlier course steps 1-3 (TF-IDF, Word2Vec, BiLSTM/ESIM)
```

## How to run the notebooks (Google Colab)

1. Upload this whole folder to Google Drive as **`MyDrive/fever-fact-checker`**.
2. In Drive, open a notebook from `notebooks/` → *Open with* → **Google Colaboratory**.
3. For notebooks 03 and 04 choose *Runtime → Change runtime type → T4 GPU*; 01 and 02 run on CPU.
4. *Runtime → Run all*. The first cell asks for access to Google Drive; every notebook writes its outputs to
   `MyDrive/fever-fact-checker/reports/<notebook>/`, so results survive the end of the Colab session.
5. The notebooks are independent except that 04 and 05 need the model trained in 03.

Run locally, the notebooks write to `reports/` of the repository instead.

## Reproducibility

* Fixed seed `42` for the data split, shuffling and training.
* The validation/test split (dev set split in half by claim id) is defined in notebook 01 and saved to
  `reports/01_dataset/split_cids.json`.
* Library versions are pinned in `requirements.txt` and saved by each notebook to `reports/<notebook>/environment.json`.
* The trained model is not stored in git (704 MB); it is on the Hugging Face Hub and is re-created by notebook 03.
