"""Validate the complete Task 6 submission before committing or submitting.

Run in Git Bash: ./.venv/Scripts/python.exe validate_submission.py
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "variant_2"
SOURCE_BLOBS = {
    "churn_train.csv": "abcd010f47721886bc6cdf441b7334fae4129491",
    "churn_test.csv": "404f9c62e4b3232a156799f64c2a207293e11ee4",
    "usage.csv": "5bc40b335b070a6853be01324acf557513659a33",
    "messages_train.csv": "75e464e831d5621d243ea2c3b5d01b026ceef5bf",
    "messages_test.csv": "3cf8d2d1ba36e01b2246d022f977a0f74622b381",
}
TOPICS = {"billing", "network", "device", "account"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def require_ids(output: pd.DataFrame, source: pd.DataFrame, key: str) -> None:
    require(output[key].notna().all() and output[key].is_unique, f"Invalid/duplicate {key}.")
    require(set(output[key]) == set(source[key]), f"Incomplete or extra {key} values.")


def main() -> None:
    for name, expected in SOURCE_BLOBS.items():
        raw = (DATA / name).read_bytes()
        actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        require(actual == expected, f"Source data changed: {name}.")
    print("PASS: all five source files match the original starter bytes.")

    churn_test = pd.read_csv(DATA / "churn_test.csv")
    usage = pd.read_csv(DATA / "usage.csv")
    message_test = pd.read_csv(DATA / "messages_test.csv")
    scores = pd.read_csv(ROOT / "churn_scores.csv")
    segments = pd.read_csv(ROOT / "segments.csv")
    unusual = pd.read_csv(ROOT / "unusual.csv")
    topics = pd.read_csv(ROOT / "topics.csv")

    require(list(scores.columns) == ["customer_id", "score"] and len(scores) == 4000,
            "churn_scores.csv must have customer_id,score and 4,000 rows.")
    require_ids(scores, churn_test, "customer_id")
    numeric_scores = pd.to_numeric(scores.score, errors="coerce").to_numpy()
    require(np.isfinite(numeric_scores).all(), "Churn scores must be finite numbers.")
    print("PASS: churn_scores.csv (4,000 unique customer scores).")

    require(list(segments.columns) == ["customer_id", "segment"] and len(segments) == 2000,
            "segments.csv must have customer_id,segment and 2,000 rows.")
    require_ids(segments, usage, "customer_id")
    require(segments.segment.notna().all() and 2 <= segments.segment.nunique() <= 8,
            "Segments must contain 2 to 8 nonempty groups.")
    print(f"PASS: segments.csv (2,000 customers, {segments.segment.nunique()} groups).")

    require(list(unusual.columns) == ["customer_id"] and len(unusual) == 40,
            "unusual.csv must contain one column and exactly 40 rows.")
    require(unusual.customer_id.notna().all() and unusual.customer_id.is_unique,
            "Suspicious customer IDs must be present and unique.")
    require(unusual.customer_id.isin(usage.customer_id).all(), "Unknown suspicious customer ID.")
    print("PASS: unusual.csv (40 unique IDs from usage.csv).")

    require(list(topics.columns) == ["message_id", "topic"] and len(topics) == 1200,
            "topics.csv must have message_id,topic and 1,200 rows.")
    require_ids(topics, message_test, "message_id")
    require(topics.topic.notna().all() and set(topics.topic) <= TOPICS,
            "Predicted topics must be billing/network/device/account.")
    print("PASS: topics.csv (1,200 messages with valid topics).")

    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    require(re.search(r"^Student ID:\s*S24073246\s*$", report, re.MULTILINE) is not None,
            "Missing or incorrect Student ID.")
    require(re.search(r"^Variant:\s*2\s*$", report, re.MULTILINE) is not None,
            "Missing or incorrect variant.")
    sections = re.split(r"^## Part [ABC][^\n]*\n", report, flags=re.MULTILINE)[1:]
    require(len(sections) == 3, "REPORT.md must contain Parts A, B and C.")
    for letter, section in zip("ABC", sections):
        lines = [line for line in section.splitlines() if line.strip()]
        require(1 <= len(lines) <= 8, f"Part {letter} must contain at most 8 nonempty body lines.")
        require(not any(line.rstrip().endswith(":") for line in lines),
                f"Unfilled template prompt in Part {letter}.")
        print(f"PASS: report Part {letter} ({len(lines)} nonempty body lines).")

    for name in ["part_a.py", "part_b.py", "part_c.py", "requirements.txt"]:
        require((ROOT / name).is_file(), f"Required reproducibility file is missing: {name}.")
    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True, encoding="utf-8"
    ).splitlines()
    require(not any(
        name.startswith(".venv/") or "/__pycache__/" in name or name.endswith(".pyc")
        for name in tracked
    ), "Environment or Python cache files were committed.")
    print("PASS: source code is present and no environment/cache files are tracked.")
    print("SUBMISSION VALIDATION PASSED.")


if __name__ == "__main__":
    main()
