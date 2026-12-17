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

## Step 10 – Embedding and Indexing (`src/embeddings.py`, `src/indexing.py`)

Branch: `embedding-indexing` (files split in Step 11)

- **Embedding:** pinned `all-MiniLM-L6-v2` (384 dimensions). Chunks are embedded as `title: text`, questions as plain text, and vectors are normalized.
- **Index:** Qdrant local mode on disk (`storage/qdrant`, set by `VECTOR_STORAGE_PATH`) with cosine distance. The collection is rebuilt from the current chunks. Point IDs are UUIDs derived from `chunk_id`, and every chunk field is stored as payload. An info file next to the index records the embedding settings it was built with.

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

## Step 12 – Retrieval (`src/retrieval.py`)

Branch: `retrieval-evaluation`

- **Settings (`src/config.py`):** `TOP_K=3`, `MIN_SCORE=0.30`.
- **Search only:** opens the index built by the pipeline and refuses an index built with different embedding settings. The question is embedded the same way as the chunks, and the top-k chunks are returned with their metadata.
- **Threshold:** only hits with score ≥ `MIN_SCORE` count as evidence. With no hit left, the question is unsupported and the system abstains. The allowed citations are the source IDs of the hits.
- **Split paragraphs:** retrieved parts of the same paragraph are merged in order without repeating the overlap.
- **Tests (`tests/test_retrieval.py`):** on-disk index, missing index, embedding mismatch, ranking and top-k, expected source for each supported case, abstention, threshold, `response-style` not retrievable, overlap merge.

Run: `uv run python -m src.retrieval "question"`

**Libraries:** qdrant-client, sentence-transformers

## Step 13 – Retrieval Evaluation (`src/retrieval_eval.py`)

Branch: `retrieval-evaluation`

- **Relevance:** a retrieved chunk is relevant when its source is in the case's `expected_sources`.
- **Metrics (supported cases, k = 1, 3, 5):** hit@k, recall@k, precision@k, MRR, and terms@k (share of `required_terms` found in the retrieved text).
- **Abstention (all cases):** decision accuracy at `MIN_SCORE`, false abstain and false answer lists, and a threshold sweep from 0.00 to 0.70.
- **Results:**
  - hit@1, recall@3, MRR, and terms@3 are all 1.00. precision@3 is 0.67 and precision@5 is 0.50, because each source has only 2–3 chunks.
  - Decision accuracy is 12/14. The false answers are bank chargeback and shipping compensation, which are in-domain but unsupported. The best any threshold reaches is 12/14 (0.25–0.60), so `MIN_SCORE=0.30` stays.
- **Pipeline:** the `check` stage now runs this evaluation, saves `report.json`, and warns if hit@1, recall@3, MRR, terms@3, or decision accuracy drops.
- **Changes:** `run_cases` and `--cases` were removed from `retrieval.py`, which now only searches.
- **Tests (`tests/test_retrieval_eval.py`):** 6 tests covering the metrics computed by hand, decision accuracy, and the report on the real data. Total: 70 tests passing.

Run: `uv run python -m src.retrieval_eval` (add `--json` for the full report).

**Libraries:** Python standard library, qdrant-client, sentence-transformers

## Step 14 – Retrieval Report (`reports/`)

Branch: `retrieval-report`

- **Report:** `uv run python -m src.retrieval_eval --save` writes `reports/retrieval_evaluation.md` (readable) and `reports/retrieval_metrics.json` (machine-readable). Both are committed so metric changes show up in Git diffs.
- **New in the evaluation:**
  - **Similarity:** cosine scores for relevant and irrelevant chunks, and for supported and should-abstain questions. Mean top-3 score is 0.57 for relevant chunks and 0.34 for irrelevant ones.
  - **Threshold sweep:** correct answers, false abstains, and false answers for each threshold from 0.00 to 0.70.
  - **Separating gap:** off-topic questions score up to 0.21 and the weakest supported question scores 0.52 (midpoint 0.36).
- **Threshold decision:** keep `MIN_SCORE=0.30`. It is one of the best thresholds (12/14 correct, 0.25–0.60) and lies inside the gap. Bank chargeback and shipping compensation cannot be separated by any threshold and must be caught at generation.
- **Tests:** 2 new tests for the similarity statistics, the gap, and the saved report. Total: 72 tests passing.

**Libraries:** Python standard library
