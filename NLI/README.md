# Feature 3 — Natural Language Inference

Takes a (premise, hypothesis) pair and classifies it as one of:

| id | label         |
|----|---------------|
| 0  | entailment    |
| 1  | neutral       |
| 2  | contradiction |

## Files

- `data.py` — loads and normalizes MNLI / ANLI / SNLI / FEVER into one shared format
- `baseline.py` — quick TF-IDF + Logistic Regression baseline
- `model.py` — the cross-encoder wrapper
- `train.py` — fine-tuning script
- `evaluate.py` — accuracy / macro-F1 / confusion matrix per dataset
- `error_analysis.py` — per-genre accuracy and example mistakes
- `inference.py` — the predictor class used by `predict.py`
- `save_final_model.py` / `push_to_hub.py` — ship a trained checkpoint out through resource_manager, or Hugging Face Hub if it's too big for git

## Setup

```bash
pip install -e .
```

## Training

```bash
python -m NLI.train --source mnli+anli+fever --model microsoft/deberta-v3-base --output-dir checkpoints/nli_deberta_fever
```

`--source` also takes `mnli`, `anli`, or `mnli+anli`. `--max-train` caps the training set for a quick test run.

## Evaluating

```bash
python -m NLI.evaluate checkpoints/nli_deberta_fever/best --out results/nli_metrics.json
```

Checks MNLI matched/mismatched, all 3 ANLI rounds, and FEVER dev/test.

## Using it in the pipeline

```python
from predict import func_part3

relationships = func_part3(claim, evidence)
# each one has .relation (SUPPORTS / NOT ENOUGH INFO / REFUTES), .evidence, .score
```

The model loads automatically through `resource_manager`, or straight from the Hugging Face Hub if the checkpoint's too big for git (that's the case for DeBERTa).

## Best model so far

DeBERTa-v3-base trained on mnli+anli+fever — 90.75% MNLI-matched accuracy, 88.37% FEVER test accuracy. MiniLM is the lighter, faster fallback (79.66% MNLI-matched).
