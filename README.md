# Shakenbayev ML Task 6

Student ID: S24073246

Variant: 2 (`24073246 % 4`)

Starter data for the Machine Learning endterm practical task. Only `data/variant_2` is used; source CSV files are unchanged.

## Setup in VS Code

Use Python 3.11, 3.12, 3.13 or 3.14.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In VS Code, run **Python: Select Interpreter** and select `.venv\Scripts\python.exe`.

In Git Bash, use forward slashes:

```bash
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe part_a.py
```

`part_a.py` compares three models by development cross-validation, evaluates the selected model on an untouched holdout, then refits on all training rows and creates `churn_scores.csv`. It also updates Part A of `REPORT.md` and writes the validation details to `metrics_part_a.json`.

## Planned deliverables

- `churn_scores.csv`: 4,000 customer scores (Part A).
- `segments.csv`: 2,000 customer segments (Part B).
- `unusual.csv`: 40 suspicious customer IDs (Part B).
- `topics.csv`: 1,200 message topics (Part C).
- `REPORT.md`: methods and validation results.
- Python code that reproduces all outputs.

The final submission is the final GitHub commit URL. The lecturer has permitted this repository to remain public. Grant `unreal-kz` collaborator access as requested in the assignment. Do not commit `.venv`.

Starter source: https://github.com/unreal-kz/task-06-ML-course
