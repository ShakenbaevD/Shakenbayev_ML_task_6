"""Part C: classify support messages using their content.

Run in Git Bash: ./.venv/Scripts/python.exe part_c.py
Helpdesk reference lines are removed; duplicate cleaned texts stay together
during validation. The final model is refitted on all 1,600 labelled messages.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

STUDENT_ID = "S24073246"
SEED = int(STUDENT_ID[1:])
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / f"variant_{SEED % 4}"
TOPICS = ["account", "billing", "device", "network"]
REFERENCE = re.compile(r"\s*\bRef\s+KZ-[^\r\n]*$", re.IGNORECASE)
GREETING = re.compile(
    r"^(?:dear support[,!.]?|good afternoon[,.!]?|hello[,!.]?|"
    r"hi team[,!.]?|please help[,.!]?)\s*",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    return GREETING.sub("", REFERENCE.sub("", text).strip()).strip()


def opening_sentences(texts) -> list[str]:
    return [re.split(r"(?<=[.!?])\s+", text)[0] for text in texts]


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def linear_svc() -> LinearSVC:
    return LinearSVC(C=1, class_weight="balanced", random_state=SEED, max_iter=5000)


def candidate_models() -> dict[str, Pipeline]:
    return {
        "word_svc": Pipeline([("features", word_vectorizer()), ("model", linear_svc())]),
        "word_logistic": Pipeline([
            ("features", word_vectorizer()),
            ("model", LogisticRegression(C=4, class_weight="balanced", max_iter=2000)),
        ]),
        "word_and_opening_svc": Pipeline([
            ("features", FeatureUnion([
                ("full", word_vectorizer()),
                ("opening", Pipeline([
                    ("extract", FunctionTransformer(opening_sentences, validate=False)),
                    ("tfidf", word_vectorizer()),
                ])),
            ], transformer_weights={"full": 1, "opening": 1})),
            ("model", linear_svc()),
        ]),
        "word_and_char_svc": Pipeline([
            ("features", FeatureUnion([
                ("word", word_vectorizer()),
                ("char", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                )),
            ], transformer_weights={"word": 1, "char": 0.5})),
            ("model", linear_svc()),
        ]),
    }


def strongest_words(pipeline: Pipeline, count: int = 6) -> pd.DataFrame:
    features = pipeline.named_steps["features"]
    classifier = pipeline.named_steps["model"]
    blocks = []
    if isinstance(features, TfidfVectorizer):
        blocks.append((features, 1.0))
    else:
        for name, transformer in features.transformer_list:
            vectorizer = transformer.named_steps["tfidf"] if isinstance(transformer, Pipeline) else transformer
            blocks.append((vectorizer, features.transformer_weights.get(name, 1.0)))

    rows = []
    for class_index, topic in enumerate(classifier.classes_):
        coefficients = defaultdict(float)
        offset = 0
        for vectorizer, weight in blocks:
            names = vectorizer.get_feature_names_out()
            if vectorizer.analyzer == "word":
                for i, word in enumerate(names):
                    if " " not in word:
                        coefficients[word] += float(classifier.coef_[class_index, offset + i]) * weight
            offset += len(names)
        for rank, (word, coefficient) in enumerate(
            sorted(coefficients.items(), key=lambda pair: pair[1], reverse=True)[:count], 1
        ):
            rows.append({"topic": topic, "rank": rank, "word": word, "coefficient": coefficient})
    result = pd.DataFrame(rows)
    if result.word.isin(["kz", "k4", "m2", "r7", "t9", "desk", "ref"]).any():
        raise ValueError("A helpdesk reference token survived cleaning.")
    return result


def update_report(name: str, cv_f1: float, holdout_f1: float,
                  development_rows: int, holdout_rows: int, words: pd.DataFrame) -> None:
    path = ROOT / "REPORT.md"
    text = path.read_text(encoding="utf-8")
    start = text.index("## Part C")
    lines = [
        "## Part C — Support messages",
        "",
        f"1. Removed helpdesk Ref/desk lines and greetings; used {name} with TF-IDF features. message_id is an output key, not a predictor.",
        f"   Identical cleaned texts were grouped: 3-fold stratified group CV on {development_rows} development rows selected the model (macro-F1 {cv_f1:.4f}); untouched holdout of {holdout_rows} rows gave macro-F1 {holdout_f1:.4f}, with zero shared text groups; seed {SEED}.",
    ]
    for i, topic in enumerate(TOPICS):
        prefix = "2." if i == 0 else "  "
        top = ", ".join(words.loc[words.topic == topic, "word"].tolist())
        lines.append(f"{prefix} Highest positive word coefficients for {topic}: {top}.")
    lines.append(
        "   Topic words capture access, charges, equipment and connectivity; high-ranked function words (to, my, was, of) also show dependence on phrasing templates. Ref/desk codes were removed; generic or multi-topic requests remain difficult."
    )
    path.write_text(text[:start] + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    train = pd.read_csv(DATA / "messages_train.csv")
    test = pd.read_csv(DATA / "messages_test.csv")
    if len(train) != 1600 or len(test) != 1200:
        raise ValueError("Unexpected number of support messages.")
    for name, frame in [("train", train), ("test", test)]:
        if frame[["message_id", "text"]].isna().any().any() or not frame.message_id.is_unique:
            raise ValueError(f"Missing text/IDs or duplicate message IDs in {name}.")
    if set(train.topic) != set(TOPICS):
        raise ValueError("Unexpected training topics.")

    reference_counts = {
        "train": int(train.text.str.contains(REFERENCE).sum()),
        "test": int(test.text.str.contains(REFERENCE).sum()),
    }
    x = train.text.map(clean_text).to_numpy()
    x_test = test.text.map(clean_text).to_numpy()
    if any(not text for text in np.concatenate([x, x_test])):
        raise ValueError("Cleaning produced an empty support message.")
    y = train.topic.to_numpy()
    groups = np.array([" ".join(text.lower().split()) for text in x])

    development, holdout = next(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y, groups)
    )
    group_overlap = set(groups[development]) & set(groups[holdout])
    if group_overlap:
        raise ValueError("Identical cleaned messages crossed the holdout boundary.")
    folds = list(StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=SEED
    ).split(x[development], y[development], groups[development]))

    models = candidate_models()
    results = {}
    for name, pipeline in models.items():
        scores = []
        for fit_indices, valid_indices in folds:
            if set(groups[development][fit_indices]) & set(groups[development][valid_indices]):
                raise ValueError("Duplicate text crossed a CV fold boundary.")
            model = clone(pipeline).fit(x[development][fit_indices], y[development][fit_indices])
            predicted = model.predict(x[development][valid_indices])
            scores.append(float(f1_score(
                y[development][valid_indices], predicted, labels=TOPICS,
                average="macro", zero_division=0
            )))
        results[name] = {
            "fold_macro_f1": scores,
            "mean_macro_f1": float(np.mean(scores)),
            "std_macro_f1": float(np.std(scores, ddof=1)),
        }
        print(f"{name}: development CV macro-F1 = {np.mean(scores):.4f}", flush=True)

    selected = max(results, key=lambda name: results[name]["mean_macro_f1"])
    evaluation_model = clone(models[selected]).fit(x[development], y[development])
    holdout_predictions = evaluation_model.predict(x[holdout])
    holdout_f1 = float(f1_score(
        y[holdout], holdout_predictions, labels=TOPICS, average="macro", zero_division=0
    ))
    print(f"Selected {selected}; untouched holdout macro-F1 = {holdout_f1:.4f}", flush=True)

    final_model = clone(models[selected]).fit(x, y)
    predictions = final_model.predict(x_test)
    topics = pd.DataFrame({"message_id": test.message_id, "topic": predictions})
    topics.to_csv(ROOT / "topics.csv", index=False, lineterminator="\n")
    saved = pd.read_csv(ROOT / "topics.csv")
    if list(saved.columns) != ["message_id", "topic"] or len(saved) != 1200:
        raise ValueError("Invalid topics.csv format.")
    if not saved.message_id.equals(test.message_id) or not set(saved.topic) <= set(TOPICS):
        raise ValueError("Invalid message IDs or predicted topics.")

    words = strongest_words(final_model)
    words.to_csv(ROOT / "topic_words.csv", index=False, lineterminator="\n")
    reference_table = pd.crosstab(
        train.text.str.extract(r"Ref KZ-([A-Z0-9]+)", expand=False), train.topic
    )
    metrics = {
        "student_id": STUDENT_ID,
        "variant": SEED % 4,
        "seed": SEED,
        "cleaning": {
            "reference_lines_removed": reference_counts,
            "greetings_removed": True,
            "unique_cleaned_text_groups": int(len(set(groups))),
            "training_reference_majority_agreement": float(reference_table.max(axis=1).sum() / len(train)),
        },
        "selection": {
            "development_rows": len(development),
            "folds": 3,
            "split": "StratifiedGroupKFold; groups are identical normalised cleaned messages.",
            "candidates": results,
            "selected_model": selected,
        },
        "holdout": {
            "rows": len(holdout),
            "shared_cleaned_text_groups": len(group_overlap),
            "macro_f1": holdout_f1,
            "classification_report": classification_report(
                y[holdout], holdout_predictions, labels=TOPICS, output_dict=True, zero_division=0
            ),
            "confusion_matrix_topic_order": TOPICS,
            "confusion_matrix": confusion_matrix(y[holdout], holdout_predictions, labels=TOPICS).tolist(),
        },
        "top_positive_words": words.to_dict(orient="records"),
        "final_training_rows": len(train),
        "submission_rows": len(saved),
    }
    (ROOT / "metrics_part_c.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    update_report(
        selected, results[selected]["mean_macro_f1"], holdout_f1,
        len(development), len(holdout), words
    )
    print(words.groupby("topic").word.apply(list).to_string(), flush=True)
    print("Saved topics.csv, topic_words.csv, metrics_part_c.json and Part C of REPORT.md.", flush=True)


if __name__ == "__main__":
    main()
