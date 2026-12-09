# health-risk-model-demo

An educational demo of a health risk classification workflow in Python. It generates **synthetic** patient-like data, trains an interpretable model and reports ROC AUC and the effect of each feature.

> **Disclaimer:** This project is for learning only. It uses synthetic data, not real patient data, and must not be used for diagnosis, treatment or any clinical decision.

## What it shows

- Generating a reproducible synthetic dataset (age, BMI, systolic blood pressure, glucose, smoking status)
- Stratified train/test split
- `StandardScaler` + `LogisticRegression` pipeline
- ROC AUC and a classification report
- Reading model coefficients to see which features push risk up
- Unit tests with `pytest`

## Quick start

```bash
git clone https://github.com/drmuhammadluqman1-crypto/health-risk-model-demo.git
cd health-risk-model-demo
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py
pytest
```

## Options

```bash
python train.py --n-samples 5000 --seed 7
```

## Why synthetic data?

Real health data is sensitive and protected by privacy rules. Synthetic data lets anyone practise the modelling workflow safely. The relationships between features and risk in this repo are made up for demonstration.

## Ideas to extend

- Add calibration curves
- Compare with gradient boosting
- Add fairness checks across age groups
- Explain predictions with SHAP

## License

MIT
