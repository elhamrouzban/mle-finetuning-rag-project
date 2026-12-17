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

## Step 8 – Document Ingestion and Chunking (`src/ingestion.py`)

Branch: `ingestion-chunking`

- **Settings (`src/config.py`, `.env.example`):** embedding model `all-MiniLM-L6-v2` pinned to a fixed revision; `MAX_CHUNK_TOKENS=128`; `CHUNK_OVERLAP_TOKENS=32`; `EXCLUDED_SOURCES=response-style`.
- **Loading:** runs data validation first and stops on errors. For each Markdown file it keeps `source_id` (the file name), `title` (the `# Title` line), and paragraphs (wrapped lines joined).
- **Chunking:**
  - One paragraph = one chunk when `title: text` fits the token limit.
  - Tokens are counted with the embedding model's own tokenizer. The limit is `min(MAX_CHUNK_TOKENS, model max_seq_length)`.
  - A paragraph that is too long is split at sentences, and a sentence that is too long is split at words. No text is truncated.
  - Overlap: each split part starts with the last 1–2 sentences (or last words) of the previous part. The overlap counts toward the limit and is used only inside one paragraph.
- **Chunk metadata:** `chunk_id` (e.g. `refunds#p2.1`), `source_id`, `title`, `section`, `source_path`, `chunk_index`, `paragraph_index`, `part_index`, `part_count`, `text`, `char_start`, `char_end`, `has_overlap`, `overlap_chars`, `overlap_from_chunk_id`, `prev_chunk_id`, `next_chunk_id`, `token_count`. Only `title` and `text` are embedded; everything else is stored as payload.
- **`response-style.md`** is kept out of the index and will be used in the prompt, so it cannot become the nearest match for unsupported questions.
- **Result:** 13 chunks from 5 sources (largest: 48 tokens); no current paragraph needed splitting.
- **Tests (`tests/test_ingestion.py`):** 12 tests. They cover loading, the token limit, overlap, metadata links, rebuilding the original text with nothing lost, and the real tokenizer. Total: 30 tests passing.

Run: `uv run python -m src.ingestion` (add `--json` to print all metadata).

**Libraries:** sentence-transformers (tokenizer), pydantic (`Chunk` model), python-dotenv, click

## Step 9 – Automatic Merge (`.github/workflows/auto-merge.yml`)

Branch: `auto-merge`

- Every pull request into `main` gets GitHub auto-merge turned on. It merges itself (as a merge commit) only after the required `validate` check passes. If a check fails, nothing is merged.
- Security: the workflow runs with `pull_request_target`, so its definition always comes from `main` and no pull-request code is run. It skips forks and draft pull requests.
- One-time repository settings:
  - **Allow auto-merge**
  - A ruleset on `main` that requires a pull request and the `validate` check
  - Actions permission to create and approve pull requests
- The workflow becomes active only after this branch is merged into `main`, so the first merge is done by hand.

**Tools:** GitHub Actions, GitHub auto-merge, GitHub CLI (`gh`, preinstalled on runners)

## Step 10 – Embedding and Indexing (`src/retrieval.py`)

Branch: `embedding-indexing`

- **Settings (`src/config.py`):** `TOP_K=3`, `MIN_SCORE=0.30`, `VECTOR_STORAGE_PATH` (empty = in memory).
- **Embedding:** pinned `all-MiniLM-L6-v2` (384 dimensions). Chunks are embedded as `title: text`, questions as plain text, and vectors are normalized.
- **Index:** Qdrant local mode with cosine distance. The collection is rebuilt on every run from the current knowledge base. Point IDs are UUIDs derived from `chunk_id`, and every chunk field is stored as payload.
- **Search:** returns the top-k chunks. Only hits with score ≥ `MIN_SCORE` count as evidence; if none is left, the system abstains. Retrieved parts of a split paragraph are merged without repeating the overlap.
- **Threshold evidence** (`uv run python -m src.retrieval --cases`):
  - Supported cases: top-1 source correct 10/10; lowest top-1 score 0.516.
  - Off-topic questions (cafeteria, bicycle): 0.131 / 0.209, so they abstain.
  - In-domain unsupported questions (bank chargeback, shipping compensation): 0.653 / 0.545. These are higher than a supported case, so no threshold can separate them. Decision accuracy: 12/14.
  - Decision: keep `MIN_SCORE=0.30`, which rejects off-topic questions with margin. In-domain unsupported questions must be caught at generation (the evidence does not contain the answer).
- **Tests (`tests/test_retrieval.py`):** 20 tests. They cover chunk count and vector size, metadata surviving storage, rebuild without duplicates, on-disk storage, ranking and top-k, the expected source for each supported case, abstention, the threshold, `response-style` not being retrievable, and overlap merge. Total: 50 tests passing.

Run: `uv run python -m src.retrieval "question"` or `--cases`.

**Libraries:** sentence-transformers, qdrant-client

## Step 11 – Data Pipeline (`src/pipeline.py`)

Branch: `pipeline`

- **One file per stage:**
  - `validate_data.py` → validation
  - `ingestion.py` → load and chunk
  - `embeddings.py` → embedding strategy: model, revision, text format, normalization
  - `indexing.py` → Qdrant index on disk
  - `retrieval.py` → search only: opens the existing index and refuses one built with other embedding settings
- **Stages:** `validate → load → chunk → embed → index → check`. Each stage saves its output and a `manifest.json` under `artifacts/pipeline/<stage>/`. The index is stored in `storage/qdrant`.
- **Change detection:** the manifest stores hashes of the stage's inputs, settings, and code. A stage runs only if one of them changed, and later stages run only if its output changed.

| What changed | Stages that run |
|---|---|
| Knowledge base | all |
| Training data only | validate |
| Evaluation cases only | validate, check |
| Chunking settings or code | chunk → embed → index → check (stops early if the chunks are identical) |
| Embedding model | chunk (tokenizer) → embed → index → check |
| Retrieval settings | check |

- **`check` stage:** runs every evaluation case against the new index, saves `report.json`, and warns if results got worse than the previous run.
- **Commands:** `uv run python -m src.pipeline` (add `--status`, `--from <stage>`, or `--force`). CI also runs the pipeline.
- **Tests (`tests/test_pipeline.py`):** 12 tests, one for each change scenario above, plus forced runs, missing output, status mode, and invalid data. Total: 65 tests passing.

**Libraries:** Python standard library (`hashlib`, `json`), numpy, qdrant-client, sentence-transformers
