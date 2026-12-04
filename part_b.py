"""Part B: customer segments and 40 records for manual review.

Run in Git Bash: ./.venv/Scripts/python.exe part_b.py
No source CSV is modified; no hidden customer types or error labels are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import MinCovDet
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

STUDENT_ID = "S24073246"
SEED = int(STUDENT_ID[1:])
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / f"variant_{SEED % 4}"
FEATURES = [
    "monthly_spend_tg",
    "data_gb",
    "voice_min",
    "roaming_days",
    "topups_per_month",
]
REVIEW_COUNT = 40


def describe_profiles(profiles: pd.DataFrame) -> list[str]:
    descriptions = []
    for _, profile in profiles.iterrows():
        if profile.monthly_spend_tg == profiles.monthly_spend_tg.min():
            descriptions.append("low usage and low spend")
        elif profile.data_gb == profiles.data_gb.max():
            descriptions.append("data-heavy customers")
        elif profile.voice_min == profiles.voice_min.max():
            descriptions.append("voice-heavy customers")
        elif profile.roaming_days == profiles.roaming_days.max():
            descriptions.append("frequent roaming")
        else:
            descriptions.append("mixed usage")
    return descriptions


def update_report(profiles: pd.DataFrame, selected_k: int, silhouette: float) -> None:
    path = ROOT / "REPORT.md"
    text = path.read_text(encoding="utf-8")
    start, end = text.index("## Part B"), text.index("## Part C")
    lines = [
        "## Part B — Customer types, and records to check",
        "",
        "1. Used monthly_spend_tg, data_gb, voice_min, roaming_days and topups_per_month; StandardScaler put them on comparable scales. Excluded customer_id (output key) and account_number (billing identifier, not behaviour).",
        f"2. Chose {selected_k} groups by the highest silhouette ({silhouette:.4f}) among KMeans solutions with k=2..8, 30 initialisations each, seed {SEED}.",
    ]
    for _, p in profiles.iterrows():
        lines.append(
            f"   Segment {int(p.segment)} (n={int(p['count'])}): {p.profile}; medians "
            f"{p.monthly_spend_tg:.0f} KZT, {p.data_gb:.1f} GB, "
            f"{p.voice_min:.0f} min, {p.roaming_days:.0f} roaming days, "
            f"{p.topups_per_month:.0f} top-ups."
        )
    lines.extend([
        "3. Ranked the minimum robust Mahalanobis distance to any group (MinCovDet, support_fraction=0.85); selected exactly 40 largest distances. This detects inconsistent combinations without treating a whole valid customer type as anomalous.",
        "",
    ])
    path.write_text(text[:start] + "\n".join(lines) + "\n" + text[end:], encoding="utf-8", newline="\n")


def main() -> None:
    usage = pd.read_csv(DATA / "usage.csv")
    if len(usage) != 2000 or not usage.customer_id.is_unique or usage.customer_id.isna().any():
        raise ValueError("Expected 2,000 unique customer IDs.")
    if usage[FEATURES].isna().any().any() or not np.isfinite(usage[FEATURES].to_numpy()).all():
        raise ValueError("Usage predictors must be present and finite.")

    scaler = StandardScaler()
    x = scaler.fit_transform(usage[FEATURES])
    candidates = {}
    models = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(x)
        silhouette = float(silhouette_score(x, model.labels_))
        candidates[k] = silhouette
        models[k] = model
        print(f"k={k}: silhouette={silhouette:.4f}", flush=True)

    selected_k = max(candidates, key=candidates.get)
    initial_labels = models[selected_k].labels_

    # Number groups in ascending order of median spend for readable reports.
    medians = usage.assign(segment=initial_labels).groupby("segment")[FEATURES].median()
    order = medians.sort_values(
        ["monthly_spend_tg", "data_gb", "voice_min"], kind="stable"
    ).index.tolist()
    label_map = {old: new for new, old in enumerate(order)}
    labels = np.array([label_map[label] for label in initial_labels], dtype=int)
    profiles = usage.assign(segment=labels).groupby("segment")[FEATURES].median()
    profiles.insert(0, "count", pd.Series(labels).value_counts().sort_index())
    profiles = profiles.reset_index()
    profiles.insert(2, "profile", describe_profiles(profiles))
    print("\nSelected segment profiles:", flush=True)
    print(profiles.to_string(index=False), flush=True)

    # Robust covariance reduces the influence of the few corrupted records.
    # Taking the minimum across groups avoids penalising a valid rare type.
    component_distances = []
    for segment in range(selected_k):
        robust = MinCovDet(support_fraction=0.85, random_state=SEED).fit(x[labels == segment])
        component_distances.append(robust.mahalanobis(x))
    anomaly_scores = np.column_stack(component_distances).min(axis=1)
    if not np.isfinite(anomaly_scores).all():
        raise ValueError("Anomaly distances must be finite.")
    review_indices = np.argsort(-anomaly_scores, kind="stable")[:REVIEW_COUNT]

    # Independent diagnostic: compare charges with a robust prediction from
    # usage. Agreement is a consistency check, not accuracy against error labels.
    behaviour = StandardScaler().fit_transform(usage[FEATURES[1:]])
    charge_model = HuberRegressor(max_iter=1000).fit(behaviour, usage.monthly_spend_tg)
    charge_residuals = np.abs(usage.monthly_spend_tg.to_numpy() - charge_model.predict(behaviour))
    residual_indices = np.argsort(-charge_residuals, kind="stable")[:REVIEW_COUNT]
    agreement = len(set(review_indices) & set(residual_indices))

    segments = pd.DataFrame({"customer_id": usage.customer_id, "segment": labels})
    unusual = usage.iloc[review_indices][["customer_id"]].reset_index(drop=True)
    segments.to_csv(ROOT / "segments.csv", index=False, lineterminator="\n")
    unusual.to_csv(ROOT / "unusual.csv", index=False, lineterminator="\n")
    profiles.to_csv(ROOT / "segment_profiles.csv", index=False, lineterminator="\n")

    saved_segments = pd.read_csv(ROOT / "segments.csv")
    saved_unusual = pd.read_csv(ROOT / "unusual.csv")
    if list(saved_segments.columns) != ["customer_id", "segment"]:
        raise ValueError("Wrong segments.csv columns.")
    if len(saved_segments) != 2000 or not saved_segments.customer_id.equals(usage.customer_id):
        raise ValueError("segments.csv must cover every input customer exactly once.")
    if not 2 <= saved_segments.segment.nunique() <= 8 or saved_segments.segment.isna().any():
        raise ValueError("Expected 2 to 8 nonempty segments.")
    if list(saved_unusual.columns) != ["customer_id"] or len(saved_unusual) != REVIEW_COUNT:
        raise ValueError("unusual.csv needs one column and exactly 40 rows.")
    if not saved_unusual.customer_id.is_unique or not saved_unusual.customer_id.isin(usage.customer_id).all():
        raise ValueError("Suspicious IDs must be unique and present in usage.csv.")

    sorted_scores = np.sort(anomaly_scores)[::-1]
    metrics = {
        "student_id": STUDENT_ID,
        "variant": SEED % 4,
        "seed": SEED,
        "features": FEATURES,
        "excluded": {"customer_id": "Output identifier.", "account_number": "Billing identifier."},
        "preprocessing": "StandardScaler on the five behavioural/spend features.",
        "clustering": {
            "method": "KMeans",
            "n_init": 30,
            "silhouette_by_k": candidates,
            "selected_k": selected_k,
            "selected_silhouette": candidates[selected_k],
            "profiles": profiles.to_dict(orient="records"),
            "true_type_ARI": None,
            "note": "True customer types are hidden; silhouette is an internal separation metric.",
        },
        "anomalies": {
            "method": "Minimum squared Mahalanobis distance to cluster-specific MinCovDet fits.",
            "support_fraction": 0.85,
            "review_count": REVIEW_COUNT,
            "lowest_selected_distance": float(sorted_scores[REVIEW_COUNT - 1]),
            "highest_unselected_distance": float(sorted_scores[REVIEW_COUNT]),
            "huber_top40_agreement": agreement,
            "smallest_selected_charge_residual_tg": float(charge_residuals[review_indices].min()),
            "largest_unselected_charge_residual_tg": float(np.delete(charge_residuals, review_indices).max()),
            "true_error_count_in_top40": None,
            "note": "Error labels are hidden; agreement and the score gap do not establish true accuracy.",
        },
    }
    (ROOT / "metrics_part_b.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    update_report(profiles, selected_k, candidates[selected_k])
    print(
        f"\nSaved 2,000 segments and 40 suspicious IDs. "
        f"Robust-distance/charge-residual top-40 agreement: {agreement}/40.",
        flush=True,
    )
    print(
        f"Distance at rank 40: {sorted_scores[39]:.2f}; rank 41: {sorted_scores[40]:.2f}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
