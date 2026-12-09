"""Train an interpretable health risk model on synthetic data (educational only)."""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "bmi", "systolic_bp", "glucose", "smoker"]


def make_synthetic_data(n_samples: int = 2000, seed: int = 42):
    """Create a reproducible synthetic dataset. The relationships are invented."""
    rng = np.random.default_rng(seed)
    age = rng.normal(50, 12, n_samples).clip(18, 90)
    bmi = rng.normal(27, 4, n_samples).clip(15, 50)
    systolic_bp = rng.normal(125, 15, n_samples).clip(80, 200)
    glucose = rng.normal(100, 20, n_samples).clip(60, 250)
    smoker = rng.binomial(1, 0.2, n_samples)

    logit = (
        -9.0
        + 0.04 * age
        + 0.08 * bmi
        + 0.02 * systolic_bp
        + 0.015 * glucose
        + 0.8 * smoker
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)

    X = np.column_stack([age, bmi, systolic_bp, glucose, smoker])
    return X, y


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y = make_synthetic_data(args.n_samples, args.seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    model = build_pipeline().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    print(f"ROC AUC: {roc_auc_score(y_test, proba):.3f}\n")
    print(classification_report(y_test, preds, target_names=["low risk", "high risk"]))

    print("Standardized coefficients (larger = stronger push toward high risk):")
    coefs = model.named_steps["clf"].coef_[0]
    for name, coef in sorted(zip(FEATURES, coefs), key=lambda p: -abs(p[1])):
        print(f"  {name:<12} {coef:+.3f}")

    print("\nReminder: synthetic data, educational use only. Not medical advice.")


if __name__ == "__main__":
    main()
