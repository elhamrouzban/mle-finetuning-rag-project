# Fine-Tuning + RAG Project — Elham Rouzban

Use this repository as a **template** for your hybrid language-model
project. Build an assistant for the fictional Northstar customer-support team
that retrieves current policy evidence and uses a locally trained LoRA adapter to produce concise,
evidence-aware replies. Create pull requests in your own copy even if you are
working alone, and use them to track your progress.

This assignment combines the earlier work on
retrieval-augmented generation (RAG),
vector search, and parameter-efficient fine-tuning.
It follows the earlier strategy lesson by turning the selected hybrid pattern
into an assessed implementation with a real local fine-tuning run and a
measured comparison against a baseline RAG system.

## Learning Objectives

By the end of this repository, you should be able to:

- Build a hybrid RAG + LoRA system with a real, locally trained adapter.
- Benchmark the hybrid system against a baseline RAG pipeline on the same
  held-out cases.
- Separate retrieval quality from answer relevance, faithfulness, response
  style, and abstention behavior.
- Decide whether adaptation adds enough value to justify its training,
  deployment, and maintenance cost.

## Learning Path

```mermaid
flowchart LR
    A["Policy sources"] --> B["Chunk, embed, and index"]
    C["Training examples"] --> D["Train LoRA adapter"]
    Q["Held-out question"] --> E["Retrieve current evidence"]
    B --> E
    E --> F["Baseline RAG"]
    E --> G["Hybrid RAG + LoRA"]
    D --> G
    F --> H["Shared evaluation"]
    G --> H
    H --> I["Decision report"]
```

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Scenario, milestones, deliverables, and acceptance checklist. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**data/knowledge_base**](data/knowledge_base/) | Approved support policies the assistant may cite. |
| [**data/training**](data/training/) | Example support replies for training the LoRA adapter. |
| [**data/evaluation**](data/evaluation/) | Labeled questions for benchmarking both systems. |
| [**.env.example**](.env.example) | Local model and retrieval configuration template. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd elham-rouzban-finetuning-rag-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The first training and evaluation runs download the configured public models from the [Hugging Face Hub](https://huggingface.co/docs/hub/index). The project uses local Sentence Transformers embeddings, Qdrant local mode, and SmolLM2 with PEFT. The default base and embedding model revisions are pinned. Set `BASE_MODEL_REVISION` or `EMBEDDING_REVISION` explicitly when changing models. No hosted service or API key is required. Keep generated adapters, vector storage, and evaluation traces out of Git.

---

### 5. Set Up Environment Variables

Copy the default local model and retrieval settings:

```bash
cp .env.example .env
```

The project runs locally without a hosted API key. Keep the default settings for your first run; `.env` lets you change them later.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Select the Python interpreter in `.venv/` created by `uv sync`.

---

### 7. Build the Index

```bash
uv run python -m src.pipeline
```

The first run downloads the embedding model and builds the vector index in
`storage/qdrant`. See [Data Pipeline](#data-pipeline) below.

## Data Pipeline

One command prepares everything retrieval needs. Each stage has its own module:

```mermaid
flowchart LR
    V["validate<br/>validate_data.py"] --> L["load<br/>ingestion.py"]
    L --> C["chunk<br/>ingestion.py"]
    C --> E["embed<br/>embeddings.py"]
    E --> I["index<br/>indexing.py"]
    I --> K["check<br/>retrieval_eval.py"]
```

| Stage | What it does | Output |
|---|---|---|
| `validate` | Checks the knowledge base, training, and evaluation data: fields, types, duplicate IDs, sources, citations, leakage. | `artifacts/pipeline/validate/` |
| `load` | Reads the Markdown policies into documents and paragraphs. | `artifacts/pipeline/load/` |
| `chunk` | One paragraph per chunk; long paragraphs are split with overlap, measured with the embedding tokenizer. | `artifacts/pipeline/chunk/chunks.jsonl` |
| `embed` | Embeds every chunk with the pinned Sentence Transformers model. | `artifacts/pipeline/embed/` |
| `index` | Writes the vectors and chunk metadata to Qdrant (local mode). | `storage/qdrant` |
| `check` | Retrieval evaluation on the labeled cases (see [Retrieval Evaluation](#retrieval-evaluation)); warns if a metric got worse. | `artifacts/pipeline/check/report.json` |

### Which Pipeline Runs When

You do not pick a pipeline by hand. Each stage records a hash of its inputs,
settings, and code, and the command reruns only the stages that are out of date:

| You changed | Stages that run |
|---|---|
| Knowledge base (`data/knowledge_base/`) | all stages |
| Training data only | `validate` |
| Evaluation cases only | `validate`, `check` |
| Chunking settings or chunking code | `chunk` → `embed` → `index` → `check` |
| Embedding model or revision | `chunk` → `embed` → `index` → `check` (chunk sizes use the model's tokenizer) |
| `TOP_K` or `MIN_SCORE` | `check` |

If a stage reruns but produces the same output, the stages after it are skipped.

### Commands

```bash
uv run python -m src.pipeline                 # run only what is out of date
uv run python -m src.pipeline --status        # show what would run, change nothing
uv run python -m src.pipeline --from embed    # force a stage and everything after it
uv run python -m src.pipeline --force         # rebuild everything
```

Single steps, for inspecting results:

```bash
uv run python -m src.validate_data [--strict]   # data checks only
uv run python -m src.ingestion [--json]         # show the chunks and their metadata
uv run python -m src.retrieval "How do I get a refund?"
uv run python -m src.retrieval_eval [--json]   # retrieval metrics per case
uv run pytest                                   # all tests
```

Settings live in `.env` (see [`.env.example`](.env.example)). CI runs the
validator, the pipeline, and the tests on every push and pull request.

### Code Layout

| Module | Responsibility |
|---|---|
| [`src/config.py`](src/config.py) | Paths and settings for each stage, read from `.env`. |
| [`src/validate_data.py`](src/validate_data.py) | Data contracts for all three datasets. |
| [`src/ingestion.py`](src/ingestion.py) | Markdown parsing and chunking. |
| [`src/embeddings.py`](src/embeddings.py) | Embedding model, text formats, and tokenizer. |
| [`src/indexing.py`](src/indexing.py) | Builds the Qdrant collection. |
| [`src/retrieval.py`](src/retrieval.py) | Searches the index; refuses an index built with a different embedding setup. |
| [`src/retrieval_eval.py`](src/retrieval_eval.py) | Retrieval metrics, similarity scores, the threshold sweep, and the saved report. |
| [`reports/`](reports/) | Saved evaluation reports. |
| [`src/pipeline.py`](src/pipeline.py) | Runs the stages and tracks what changed. |
| [`project-workflow.md`](project-workflow.md) | Step-by-step log of the project. |

## Retrieval Evaluation

`uv run python -m src.retrieval_eval` scores the evidence before any answer is
generated. A chunk is relevant when its source is one of the case's
`expected_sources`.

```bash
uv run python -m src.retrieval_eval          # print the report (Markdown)
uv run python -m src.retrieval_eval --save   # also write it to reports/
uv run python -m src.retrieval_eval --json   # full report as JSON
```

The saved results are versioned in Git, so every change to data, chunking, or
the embedding model shows up as a diff in the metrics:

- [`reports/retrieval_evaluation.md`](reports/retrieval_evaluation.md): metrics, similarity scores, per-case results, threshold sweep, and threshold decision.
- [`reports/retrieval_metrics.json`](reports/retrieval_metrics.json): the same numbers, machine-readable.

Rerun `--save` and commit the reports after a change that affects retrieval.

| Metric | Meaning |
|---|---|
| hit@k | A relevant chunk is in the top k. |
| recall@k | Share of the expected sources found in the top k. |
| precision@k | Share of the top k chunks that are relevant. |
| MRR | 1 / rank of the first relevant chunk. |
| terms@k | Share of the case's `required_terms` found in the top k chunk texts. |
| similarity | Cosine scores of relevant vs. irrelevant chunks, supported vs. should-abstain questions. |
| decision accuracy | Answer when top-1 score ≥ `MIN_SCORE`, otherwise abstain; swept over thresholds 0.00–0.70. |

Current results (10 supported, 4 unsupported cases):

| | @1 | @3 | @5 |
|---|---|---|---|
| hit | 1.00 | 1.00 | 1.00 |
| recall | 1.00 | 1.00 | 1.00 |
| precision | 1.00 | 0.67 | 0.50 |
| terms | 1.00 | 1.00 | 1.00 |

- MRR is 1.00. Precision drops at k=3 and k=5 because each source has only two or three chunks.
- Mean cosine score: relevant chunks 0.57, irrelevant chunks 0.34 (top 3); top-1 of supported questions 0.52–0.89.
- Decision accuracy at `MIN_SCORE=0.30` is 12/14. The two off-topic questions abstain (top-1 scores 0.13 and 0.21).
- The two in-domain unsupported questions are answered: bank chargeback (0.65) and shipping compensation (0.55). They score higher than the weakest supported case (0.52), so no threshold separates them; 12/14 is the best any threshold reaches (0.25–0.60). The answer step must catch them.
- Threshold decision: keep `MIN_SCORE=0.30`. It is among the best thresholds and sits in the gap between off-topic questions (≤ 0.21) and the weakest supported question (0.52); the midpoint 0.36 would leave equal margin on both sides.

## Required Deliverables

Your repository must include:

- reproducible policy ingestion, chunking, embedding, indexing, and retrieval,
- a real local LoRA training command and saved adapter configuration,
- baseline RAG and hybrid RAG + LoRA answer paths using the same retriever,
- citation validation and abstention when evidence is unsupported,
- evaluation code that reports retrieval quality separately from answer
  relevance, faithfulness, style compliance, and decision accuracy,
- `reports/evaluation_report.md` with a per-case comparison, failure analysis,
  threshold decision, and prioritized next experiments,
- tests covering data contracts, retrieval metadata, unsupported questions,
  citations, and report generation,
- a concise README explaining architecture, commands, and conclusions.

## References & Further Reading

- [Hugging Face Causal Language Modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas Metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
