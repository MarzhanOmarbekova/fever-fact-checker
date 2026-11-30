# Fact Verification and Hallucination Detection

### A four-stage NLP project (CSCI1407, Fall 2026)

## Motivation

Large language models are now routinely used to answer questions, summarize documents, and generate reports — but they frequently produce statements that sound confident and fluent while being factually wrong or unsupported by any source. This failure mode, commonly called hallucination, is one of the main reasons organizations hesitate to deploy LLMs in settings where accuracy matters (healthcare, law, journalism, internal reporting).

This is also one of the fastest-moving areas in current NLP research. At ACL 2026, the category covering LLM reasoning, agents, and tool use grew from 142 to 366 accepted papers year over year — by far the largest increase of any research theme — reflecting a broader shift toward systems that must verify and act on information reliably rather than simply generate fluent text. Hallucination detection and factual-consistency checking sit directly inside this shift: as LLMs are given more autonomy (tool use, multi-step reasoning, retrieval-augmented generation), the cost of an unchecked wrong statement grows, and the ability to verify a claim against a source becomes a core building block rather than a niche safety feature.

This project treats fact verification as a machine learning task and builds a working solution across four stages of increasing sophistication, mirroring the course's own progression from classical NLP to generative models.

## Problem statement

**Task:** given a short claim and an evidence passage, classify the relationship between them into one of three classes:

- **SUPPORTS** — the evidence confirms the claim
- **REFUTES** — the evidence contradicts the claim
- **NOT ENOUGH INFO** — the evidence is insufficient to judge the claim

This is the same underlying formulation used by production-style fact-checking and retrieval-augmented generation (RAG) evaluation systems: given a model-generated answer and the document it was supposedly grounded in, decide whether the answer is actually supported.

## Dataset

**FEVER-NLI** (`pietrolesci/nli_fever` on Hugging Face) — a reformatting of the FEVER (Fact Extraction and VERification) dataset into claim/evidence pairs suitable for direct classification, comprising roughly 248,000 examples across train, dev, and test splits, each labeled SUPPORTS, REFUTES, or NOT ENOUGH INFO with human-annotated evidence sentences from Wikipedia.

Using one fixed dataset across all four stages is a deliberate design choice: it means every stage's result is directly comparable to the last, and the project tells a single, coherent story of improvement rather than four disconnected exercises.

## Methodology

| Stage | Course week | Approach | What changes |
|---|---|---|---|
| 1 | Week 3 | TF-IDF vectorization of claim and evidence separately, plus cosine similarity and lexical-overlap features, fed into logistic regression | Model relies purely on word overlap; no understanding of word order or meaning |
| 2 | Week 6 | LSTM over the claim/evidence pair using word embeddings | Model captures word order and local context within each text |
| 3 | Week 11 | Fine-tuned transformer (BERT) on the same three-way classification task | Model builds bidirectional contextual representations of both texts jointly, typically the largest quality jump |
| 4 | Week 14 | Large language model in a few-shot / zero-shot setting on the same test examples, plus a small retrieval-augmented generation (RAG) demo where an LLM answers a question from a document and the Stage-3 classifier checks the answer for hallucination | Compares a fine-tuned specialist model against a general-purpose LLM, and produces a working hallucination-detection demo rather than just a classification score |

## Evaluation

Each stage is evaluated on the same held-out dev set using accuracy and macro-averaged F1 (to account for class imbalance), with a confusion matrix to track which class each method struggles with. The NOT ENOUGH INFO class is expected to be the hardest for the earlier, lexical-overlap-based stages, since it cannot be distinguished from REFUTES by word overlap alone — this is a useful diagnostic for showing exactly what each additional layer of modeling contributes.

## Expected outcome

By the end of the semester, the project produces:

- Four working models solving the same task, with a clear, quantified progression in accuracy and per-class performance
- A working RAG-based hallucination-detection demo built on top of the Stage-3 classifier
- A concrete answer to a real, current question in NLP: how much does model sophistication actually buy you on a fact-verification task, and where does a general-purpose LLM still fall short of a model trained specifically for it

This gives a portfolio piece that demonstrates the full modeling toolkit covered in the course, applied to a problem that is directly relevant to current industry needs around LLM reliability and RAG evaluation.
