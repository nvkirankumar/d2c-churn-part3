# Part 3 — Churn Prediction Model

This folder contains the Part 3 deliverables for the D2C churn project.

## What is included

- `churn_model.ipynb` — model analysis and evaluation notebook
- `train_model.py` — model training and artifact generation script
- `model_card.md` — model documentation
- `error_analysis.md` — error analysis summary
- `metrics.json` — evaluation metrics
- `model.pkl` — trained LightGBM model artifact
- `charts/` — model performance visualizations

## Requirements

Install dependencies:

```bash
pip install -r part3/requirements.txt
```

## How to run

From the project root:

```bash
python part3/train_model.py
```

This script trains the churn prediction model and saves artifacts in `part3/`.

## Notes

- The script reads `data/rfm_modeling_snapshot.csv`.
- It uses `part3/segments.csv` if present; otherwise it falls back to `part2/segments.csv`.
- It produces model metrics, a serialized model artifact, and report files.
