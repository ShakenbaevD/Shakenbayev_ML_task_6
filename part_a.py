"""Part A: reproducible churn ranking for student S24073246.

Run from Git Bash: ./.venv/Scripts/python.exe part_a.py
The source CSV files are read only. Validation never uses churn_test labels.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STUDENT_ID = "S24073246"
SEED = int(STUDENT_ID[1:])
VARIANT = SEED % 4
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / f"variant_{VARIANT}"

CATEGORICAL = ["city", "plan", "contract"]
NUMERIC = [
    "age",
    "tenure_months",
    "monthly_fee_tg",
    "data_used_gb",
    "support_calls_90d",
    "late_payments_12m",
    "outages_90d",
]
FEATURES = CATEGORICAL + NUMERIC


def precision_at_10(y_true, scores) -> float:
    """Actual churners among exactly the highest-scoring 10%."""
    y = np.asarray(y_true)
    values = np.asarray(scores)
    k = max(1, math.ceil(0.10 * len(y)))
    top = np.argsort(-values, kind="stable")[:k]
    return float(y[top].mean())


def candidate_models() -> dict[str, Pipeline]:
    # Each fold fits its own encoders/scaler on that fold's training rows.
    preprocessing = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("numeric", StandardScaler(), NUMERIC),
        ]
    )
    estimators = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=2000),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=7,
            min_samples_leaf=40,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=15,
            max_features=0.8,
            n_jobs=2,
            random_state=SEED,
        ),
    }
    return {
        name: Pipeline([("preprocess", clone(preprocessing)), ("model", model)])
        for name, model in estimators.items()
    }


def update_report(selected_name: str, cv_score: float, holdout_score: float,
                  holdout_rows: int, holdout_top: int, true_churners: int) -> None:
    report_path = ROOT / "REPORT.md"
    text = report_path.read_text(encoding="utf-8")
    start = text.index("## Part A")
    end = text.index("## Part B", start)
    lines = [
        "## Part A — Who will leave?",
        "",
        "1. Used: " + ", ".join(FEATURES) + ".",
        "   Excluded customer_id (identifier); days_since_last_login (measured at the later export date in training, causing future-information leakage); churned is the target, never a predictor.",
        f"2. Selected {selected_name} by mean precision@10% in 3-fold stratified CV on the 80% development set ({cv_score:.4f}); all preprocessing was fitted inside each fold.",
        f"   Untouched 20% holdout: precision@10% = {holdout_score:.4f} ({true_churners}/{holdout_top} in the top 10% of {holdout_rows} rows). Split/CV seed: {SEED}; holdout was evaluated only after model selection.",
        "3. Limit: this random-split estimate cannot measure future changes in customer behaviour between the June training snapshot and September scoring snapshot.",
        "",
    ]
    report_path.write_text(text[:start] + "\n".join(lines) + "\n" + text[end:], encoding="utf-8", newline="\n")


def main() -> None:
    train = pd.read_csv(DATA / "churn_train.csv")
    test = pd.read_csv(DATA / "churn_test.csv")
    if len(train) != 6000 or len(test) != 4000:
        raise ValueError("Unexpected number of customers for this assignment.")
    for name, frame in [("train", train), ("test", test)]:
        if frame.customer_id.isna().any() or not frame.customer_id.is_unique:
            raise ValueError(f"Invalid customer IDs in {name}.")
        if frame[FEATURES].isna().any().any():
            raise ValueError(f"Missing predictors in {name}; inspect data before fitting.")
    if not set(train.churned.unique()) <= {0, 1}:
        raise ValueError("churned must be binary.")

    x = train[FEATURES]
    y = train.churned.astype(int)
    x_dev, x_holdout, y_dev, y_holdout = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    folds = list(StratifiedKFold(
        n_splits=3, shuffle=True, random_state=SEED
    ).split(x_dev, y_dev))
    models = candidate_models()
    results = {}

    for name, pipeline in models.items():
        fold_scores = []
        for train_indices, valid_indices in folds:
            model = clone(pipeline)
            model.fit(x_dev.iloc[train_indices], y_dev.iloc[train_indices])
            probabilities = model.predict_proba(x_dev.iloc[valid_indices])[:, 1]
            fold_scores.append(precision_at_10(y_dev.iloc[valid_indices], probabilities))
        results[name] = {
            "fold_precision_at_10": fold_scores,
            "mean_precision_at_10": float(np.mean(fold_scores)),
            "std_precision_at_10": float(np.std(fold_scores, ddof=1)),
        }
        print(f"{name}: CV precision@10% = {np.mean(fold_scores):.4f}", flush=True)

    selected = max(results, key=lambda name: results[name]["mean_precision_at_10"])
    evaluation_model = clone(models[selected])
    evaluation_model.fit(x_dev, y_dev)
    holdout_probabilities = evaluation_model.predict_proba(x_holdout)[:, 1]
    holdout_precision = precision_at_10(y_holdout, holdout_probabilities)
    holdout_top = math.ceil(0.10 * len(y_holdout))
    top_indices = np.argsort(-holdout_probabilities, kind="stable")[:holdout_top]
    true_churners = int(y_holdout.to_numpy()[top_indices].sum())
    print(
        f"Selected: {selected}; untouched holdout precision@10% = "
        f"{holdout_precision:.4f} ({true_churners}/{holdout_top})",
        flush=True,
    )

    final_model = clone(models[selected])
    final_model.fit(x, y)
    test_scores = final_model.predict_proba(test[FEATURES])[:, 1]
    if not np.isfinite(test_scores).all() or not ((0 <= test_scores) & (test_scores <= 1)).all():
        raise ValueError("Scores must be finite probabilities.")
    submission = pd.DataFrame({"customer_id": test.customer_id, "score": test_scores})
    submission.to_csv(ROOT / "churn_scores.csv", index=False, float_format="%.12f", lineterminator="\n")
    saved = pd.read_csv(ROOT / "churn_scores.csv")
    if list(saved.columns) != ["customer_id", "score"] or len(saved) != 4000:
        raise ValueError("Invalid churn_scores.csv format.")
    if not saved.customer_id.equals(test.customer_id):
        raise ValueError("Submission IDs/order differ from churn_test.csv.")

    metrics = {
        "student_id": STUDENT_ID,
        "variant": VARIANT,
        "seed": SEED,
        "features": FEATURES,
        "excluded": {
            "customer_id": "Identifier.",
            "days_since_last_login": "Later training export date introduces post-snapshot information.",
            "churned": "Target, not a predictor.",
        },
        "selection": {
            "development_rows": len(x_dev),
            "folds": 3,
            "metric": "precision_at_10",
            "candidates": results,
            "selected_model": selected,
        },
        "holdout": {
            "rows": len(x_holdout),
            "top_rows": holdout_top,
            "true_churners_in_top": true_churners,
            "precision_at_10": holdout_precision,
            "churn_prevalence": float(y_holdout.mean()),
        },
        "final_training_rows": len(train),
        "submission_rows": len(saved),
    }
    (ROOT / "metrics_part_a.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    update_report(
        selected, results[selected]["mean_precision_at_10"],
        holdout_precision, len(y_holdout), holdout_top, true_churners
    )
    print("Saved churn_scores.csv, metrics_part_a.json and Part A of REPORT.md.", flush=True)


if __name__ == "__main__":
    main()
