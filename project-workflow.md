# Project Workflow

A short log of each step completed in this project, in order.

## Step 1 – Project Setup

- Started from the course template: README, project description, PR checklist, and `pyproject.toml` / `uv.lock`.
- Added the supplied data in three separate layers:
  - `data/knowledge_base/`: 6 Markdown policy sources
  - `data/training/instruction_examples.jsonl`: 16 LoRA training examples
  - `data/evaluation/cases.json`: 14 held-out evaluation cases

**Tools:** Git

## Step 2 – Python Environment

- Ran `uv sync` to create `.venv/` with Python 3.13.18 and the exact package versions from `uv.lock`.
- Checked that the main libraries import correctly and that PyTorch can use the Mac GPU (MPS).

**Tools:** uv
**Libraries:** torch, transformers, peft, sentence-transformers, qdrant-client, pydantic, click, python-dotenv, numpy; dev: pytest, ipykernel

## Step 3 – Data Inspection

- Reviewed the structure of all three datasets.
- Training records have 5 fields: `id`, `reference_ids`, `context`, `question`, `answer`.
- Evaluation cases have 6 fields: `id`, `question`, `expected_sources`, `required_terms`, `forbidden_terms`, `should_abstain`.
- Kept the training file in JSONL format (one example per line), because training loaders read it line by line.

## Step 4 – Data Validation (`src/validate_data.py`)

Added a script that checks all three datasets before training:

| Rule | Check |
|---|---|
| Required fields | Every record has all expected fields. |
| Data types | `str`, `list[str]`, `bool`. |
| Empty values | No empty strings, lists, or list items. |
| Duplicate IDs | IDs are unique in each dataset. |
| Source validity | Every source ID exists in the knowledge base. |
| Citations | Answers cite only the sources given in their context; required terms appear in the expected source. |
| Data leakage | No shared IDs, copied questions, or near-copied questions between training and evaluation. |

Run: `uv run python -m src.validate_data` (add `--strict` to fail on warnings as well).
Result: 0 errors, 0 warnings.

**Libraries:** Python standard library (`json`, `re`, `difflib`), click

## Step 5 – Tests (`tests/test_validate_data.py`)

- 18 tests: one test runs the validator on the real data, and 17 tests break a copy of the data to confirm each rule catches its error.

Run: `uv run pytest`

**Libraries:** pytest

## Step 6 – Automatic Checks (CI)

- Added `.github/workflows/data-validation.yml`, which runs the validator and the tests on every push and pull request.

**Tools:** GitHub Actions, `astral-sh/setup-uv`

## Step 7 – Git and GitHub

- Did the work on the `data-validation` branch, not on `main`.
- Connected the remote over SSH and pushed `main` and `data-validation` to GitHub.

**Tools:** Git, GitHub, SSH
