# Does a Sepsis Early-Warning Model Survive a Change of Hospital?

**External validation of machine-learning sepsis prediction across two ICUs (PhysioNet/CinC Challenge 2019)**

> ⚠️ Research and learning project only. Not a medical device; not for clinical decision-making.

## Research question
How much does a sepsis early-warning model trained in one hospital degrade when evaluated in another — in discrimination, the challenge utility score, calibration and alert burden — and which inexpensive fixes recover the loss?

## Key findings
_To be filled after experiments (with 95% bootstrap CIs)._

## Data
PhysioNet/Computing in Cardiology Challenge 2019 — hourly ICU data, 40,336 patients from two hospitals (A: 20,336; B: 20,000), 40 clinical variables. Open access (CC BY 4.0). See [`docs/data.md`](docs/data.md).

## Methods (summary)
- Past-only feature engineering (forward-fill, missingness indicators, trailing windows)
- Patient-level splits; 2×2 internal/external validation matrix
- Models: clinical rule baseline, logistic regression, gradient boosting
- Metrics: AUROC, AUPRC, normalized utility, calibration, alert burden, patient-level bootstrap CIs
- SHAP and ablations (missingness features, vitals-only, recalibration, pooled training)

Details: [`docs/project-brief.md`](docs/project-brief.md), [`docs/evaluation.md`](docs/evaluation.md).

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh
python -m src.load
pytest -q
```

## Limitations
Two US hospitals only; algorithmically derived Sepsis-3 labels; retrospective evaluation.

## Author
Dung C. (Tony) Le — Data Science, Truman State University · [GitHub](https://github.com/DungLe-304) · [LinkedIn](https://www.linkedin.com/in/dung-le430/)
