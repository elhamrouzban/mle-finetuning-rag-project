"""Retrieval evaluation: how good is the evidence, before any answer is generated.

Every case in data/evaluation/cases.json is searched against the pipeline's
index. A retrieved chunk is relevant when its source is one of the case's
expected sources. Ranking metrics use the supported cases only (cases that
should abstain have no relevant source):

- hit@k        1 if at least one relevant chunk is in the top k
- recall@k     share of the expected sources found in the top k
- precision@k  share of the top k chunks that are relevant
- mrr          1 / rank of the first relevant chunk (0 if none in the top max-k)
- terms@k      share of the case's required terms found in the top k chunk texts
               (does the evidence contain what the answer must say?)

Similarity: the cosine scores of the retrieved chunks, for relevant and
irrelevant chunks and for supported and unsupported questions.

Abstention uses every case: the system answers when the top-1 score reaches
MIN_SCORE. The report sweeps the threshold to show which values make the best
answer/abstain decisions and where MIN_SCORE sits between the score groups.

Run:
    uv run python -m src.retrieval_eval           # summary + per-case table
    uv run python -m src.retrieval_eval --json    # full report as JSON
    uv run python -m src.retrieval_eval --save    # write reports/retrieval_evaluation.md and reports/retrieval_metrics.json
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import click

from src.config import DATA_DIR, PROJECT_ROOT, load_retrieval_settings
from src.retrieval import IndexMismatchError, IndexNotFoundError, PolicyRetriever

K_VALUES = (1, 3, 5)
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(15))  # 0.00 .. 0.70
RANKING_METRICS = ("hit", "recall", "precision", "terms")
DEFAULT_CASES_PATH = DATA_DIR / "evaluation" / "cases.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def ranking_metrics(
    expected_sources: list[str],
    required_terms: list[str],
    ranked_sources: list[str],
    ranked_texts: list[str],
    ks: tuple[int, ...] = K_VALUES,
) -> dict[str, float]:
    """Ranking metrics for one supported case. Lists are in rank order."""
    expected = set(expected_sources)
    relevant = [source in expected for source in ranked_sources]
    metrics: dict[str, float] = {}
    for k in ks:
        top_sources, top_text = ranked_sources[:k], " ".join(ranked_texts[:k]).lower()
        metrics[f"hit@{k}"] = float(any(relevant[:k]))
        metrics[f"recall@{k}"] = len(expected & set(top_sources)) / len(expected)
        metrics[f"precision@{k}"] = sum(relevant[:k]) / k
        metrics[f"terms@{k}"] = (
            sum(term.lower() in top_text for term in required_terms) / len(required_terms) if required_terms else 1.0
        )
    first = next((rank for rank, is_relevant in enumerate(relevant, start=1) if is_relevant), None)
    metrics["mrr"] = 1 / first if first else 0.0
    return metrics


def decision_accuracy(top1_scores: list[float], should_abstain: list[bool], threshold: float) -> int:
    """Number of cases with the right answer/abstain decision at this threshold."""
    return sum((score >= threshold) != abstain for score, abstain in zip(top1_scores, should_abstain))


def threshold_row(top1_scores: list[float], should_abstain: list[bool], threshold: float) -> dict[str, int]:
    """Decisions at one threshold: correct, supported cases that abstain, unsupported cases that answer."""
    pairs = list(zip(top1_scores, should_abstain))
    return {
        "correct": decision_accuracy(top1_scores, should_abstain, threshold),
        "false_abstain": sum(score < threshold and not abstain for score, abstain in pairs),
        "false_answer": sum(score >= threshold and abstain for score, abstain in pairs),
    }


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"min": round(min(values), 4), "mean": round(sum(values) / len(values), 4), "max": round(max(values), 4)}


def evaluate(retriever: PolicyRetriever, cases_path: Path = DEFAULT_CASES_PATH, ks: tuple[int, ...] = K_VALUES) -> dict:
    """Search every case and return per-case results plus the summary."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    min_score = retriever.settings.min_score
    depth = max(*ks, retriever.settings.top_k)
    rows = []
    for case in cases:
        candidates = retriever.search(case["question"], top_k=depth).candidates
        top1 = candidates[0].score
        row = {
            "id": case["id"],
            "should_abstain": case["should_abstain"],
            "expected_sources": case["expected_sources"],
            "ranked_chunks": [c.chunk.chunk_id for c in candidates],
            "top1_source": candidates[0].chunk.source_id,
            "top1_score": round(top1, 4),
            "scores": [round(c.score, 4) for c in candidates],
            "relevant": [c.chunk.source_id in case["expected_sources"] for c in candidates],
            "decision": "answer" if top1 >= min_score else "abstain",
        }
        row["decision_correct"] = (row["decision"] == "answer") != case["should_abstain"]
        if not case["should_abstain"]:
            metrics = ranking_metrics(
                case["expected_sources"],
                case["required_terms"],
                [c.chunk.source_id for c in candidates],
                [c.chunk.text for c in candidates],
                ks,
            )
            row["metrics"] = {name: round(value, 4) for name, value in metrics.items()}
        rows.append(row)
    settings = {
        "embedding_model": retriever.index_info["embedding"]["model"],
        "embedding_revision": retriever.index_info["embedding"]["revision"],
        "indexed_chunks": retriever.index_info["points"],
        "top_k": retriever.settings.top_k,
        "min_score": min_score,
        "k_values": list(ks),
    }
    return {"settings": settings, "summary": summarize(rows, ks, min_score, retriever.settings.top_k), "cases": rows}


def summarize(rows: list[dict], ks: tuple[int, ...], min_score: float, top_k: int = 3) -> dict:
    supported = [r for r in rows if not r["should_abstain"]]
    unsupported = [r for r in rows if r["should_abstain"]]
    ranking = {}
    for name in [f"{m}@{k}" for m in RANKING_METRICS for k in ks] + ["mrr"]:
        values = [r["metrics"][name] for r in supported]
        ranking[name] = round(sum(values) / len(values), 4) if values else None

    scores = [r["top1_score"] for r in rows]
    abstain = [r["should_abstain"] for r in rows]
    sweep = {f"{t:.2f}": threshold_row(scores, abstain, t) for t in THRESHOLDS}
    best = max(row["correct"] for row in sweep.values())

    lowest_supported = min((r["top1_score"] for r in supported), default=None)
    below = [r["top1_score"] for r in unsupported if lowest_supported is None or r["top1_score"] < lowest_supported]
    gap = None
    if below and lowest_supported is not None:
        low, high = max(below), lowest_supported
        gap = {"from": low, "to": high, "midpoint": round((low + high) / 2, 4), "min_score_inside": low < min_score <= high}

    in_top_k = [(score, rel) for r in supported for score, rel in zip(r["scores"][:top_k], r["relevant"][:top_k])]
    similarity = {
        "supported_top1": _stats([r["top1_score"] for r in supported]),
        "unsupported_top1": _stats([r["top1_score"] for r in unsupported]),
        f"relevant_chunks_top{top_k}": _stats([score for score, rel in in_top_k if rel]),
        f"irrelevant_chunks_top{top_k}": _stats([score for score, rel in in_top_k if not rel]),
    }
    return {
        "supported_cases": len(supported),
        "unsupported_cases": len(unsupported),
        "ranking": ranking,
        "similarity": similarity,
        "abstention": {
            "min_score": min_score,
            "decision_correct": sum(r["decision_correct"] for r in rows),
            "total_cases": len(rows),
            "false_abstain": [r["id"] for r in supported if r["decision"] == "abstain"],
            "false_answer": [r["id"] for r in unsupported if r["decision"] == "answer"],
            "lowest_supported_top1": lowest_supported,
            "highest_unsupported_top1": max((r["top1_score"] for r in unsupported), default=None),
            "threshold_sweep": sweep,
            "best_thresholds": [t for t, row in sweep.items() if row["correct"] == best],
            "best_decision_correct": best,
            "separating_gap": gap,
        },
    }


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def markdown_report(report: dict) -> str:
    """The report as Markdown: printed by the CLI and saved by --save."""
    settings, summary = report["settings"], report["summary"]
    ks, top_k = settings["k_values"], settings["top_k"]
    ranking, similarity, abstention = summary["ranking"], summary["similarity"], summary["abstention"]
    lines = [
        "# Retrieval Evaluation",
        "",
        "Generated by `uv run python -m src.retrieval_eval --save`. Do not edit by hand.",
        "",
        "## Setup",
        "",
        f"- Embedding model: `{settings['embedding_model']}` (revision `{settings['embedding_revision'][:12]}`)",
        f"- Indexed chunks: {settings['indexed_chunks']}",
        f"- `TOP_K={top_k}`, `MIN_SCORE={settings['min_score']}`",
        f"- Cases: {summary['supported_cases']} supported, {summary['unsupported_cases']} should abstain",
        "- A retrieved chunk is relevant when its source is one of the case's `expected_sources`.",
        "",
        f"## Ranking Quality ({summary['supported_cases']} supported cases)",
        "",
        "| Metric | " + " | ".join(f"@{k}" for k in ks) + " |",
        "|---|" + "---|" * len(ks),
    ]
    for name in RANKING_METRICS:
        lines.append(f"| {name} | " + " | ".join(_fmt(ranking[f"{name}@{k}"]) for k in ks) + " |")
    lines += [
        f"| mrr | {_fmt(ranking['mrr'])} |" + " |" * (len(ks) - 1),
        "",
        "- **hit@k**: a relevant chunk is in the top k.",
        "- **recall@k**: share of the expected sources found in the top k.",
        "- **precision@k**: share of the top k chunks that are relevant (capped by the 2–3 chunks each source has).",
        "- **terms@k**: share of the case's `required_terms` found in the top k chunk texts.",
        "- **mrr**: 1 / rank of the first relevant chunk.",
        "",
        "## Similarity Scores (cosine)",
        "",
        "| Group | min | mean | max |",
        "|---|---|---|---|",
    ]
    labels = {
        "supported_top1": "Top-1, supported questions",
        "unsupported_top1": "Top-1, questions that should abstain",
        f"relevant_chunks_top{top_k}": f"Relevant chunks in top {top_k}",
        f"irrelevant_chunks_top{top_k}": f"Irrelevant chunks in top {top_k}",
    }
    for key, label in labels.items():
        stats = similarity.get(key) or {}
        lines.append(f"| {label} | {_fmt(stats.get('min'))} | {_fmt(stats.get('mean'))} | {_fmt(stats.get('max'))} |")
    lines += [
        "",
        "## Per Case",
        "",
        f"| Case | Expected | Top-1 source | Scores (top {top_k}) | mrr | terms@{top_k} | Decision |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["cases"]:
        m = r.get("metrics")
        decision = r["decision"] + ("" if r["decision_correct"] else " ❌")
        lines.append(
            f"| {r['id']} | {', '.join(r['expected_sources']) or '(abstain)'} | {r['top1_source']} | "
            f"{' / '.join(f'{x:.3f}' for x in r['scores'][:top_k])} | {_fmt(m['mrr']) if m else '-'} | "
            f"{_fmt(m.get(f'terms@{top_k}')) if m else '-'} | {decision} |"
        )
    lines += [
        "",
        f"## Threshold (`MIN_SCORE={abstention['min_score']}`)",
        "",
        "The system answers when the top-1 score is at least the threshold.",
        "",
        f"- Decision accuracy: **{abstention['decision_correct']}/{abstention['total_cases']}**",
        f"- False abstain (supported, but abstains): {', '.join(abstention['false_abstain']) or 'none'}",
        f"- False answer (should abstain, but answers): {', '.join(abstention['false_answer']) or 'none'}",
        f"- Lowest supported top-1: {_fmt(abstention['lowest_supported_top1'])}; "
        f"highest should-abstain top-1: {_fmt(abstention['highest_unsupported_top1'])}",
        "",
        "| Threshold | Correct | False abstain | False answer |",
        "|---|---|---|---|",
    ]
    for threshold, row in abstention["threshold_sweep"].items():
        mark = " ← MIN_SCORE" if float(threshold) == abstention["min_score"] else ""
        lines.append(f"| {threshold}{mark} | {row['correct']} | {row['false_abstain']} | {row['false_answer']} |")

    best = abstention["best_thresholds"]
    gap = abstention["separating_gap"]
    lines += ["", "### Threshold Decision", ""]
    lines.append(
        f"- Best accuracy: {abstention['best_decision_correct']}/{abstention['total_cases']}, "
        f"reached by thresholds {best[0]}–{best[-1]}. "
        f"`MIN_SCORE={abstention['min_score']}` is {'one of them' if f'{abstention['min_score']:.2f}' in best else 'NOT one of them'}."
    )
    if gap:
        lines.append(
            f"- Questions that should abstain and score below every supported question top out at {_fmt(gap['from'])}; "
            f"the weakest supported question scores {_fmt(gap['to'])}. Any threshold in between separates them; "
            f"the midpoint {_fmt(gap['midpoint'])} keeps the widest margin on both sides. "
            f"`MIN_SCORE` is {'inside' if gap['min_score_inside'] else 'outside'} this gap."
        )
    if abstention["false_answer"]:
        lines.append(
            f"- {', '.join(abstention['false_answer'])} score as high as supported questions, so no threshold "
            "can make them abstain. They must be caught at generation (the evidence does not contain the answer)."
        )
    return "\n".join(lines) + "\n"


def save_report(report: dict, reports_dir: Path = REPORTS_DIR) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    markdown = reports_dir / "retrieval_evaluation.md"
    metrics = reports_dir / "retrieval_metrics.json"
    markdown.write_text(markdown_report(report), encoding="utf-8")
    metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return markdown, metrics


@click.command()
@click.option("--json", "as_json", is_flag=True, help="Print the full report as JSON.")
@click.option("--save", is_flag=True, help="Write reports/retrieval_evaluation.md and reports/retrieval_metrics.json.")
@click.option("--top-k", type=int, default=None, help="Override TOP_K.")
def main(as_json: bool, save: bool, top_k: int | None) -> None:
    """Evaluate retrieval on the evaluation cases, using the pipeline's index."""
    settings = load_retrieval_settings()
    if top_k:
        settings = replace(settings, top_k=top_k)
    try:
        retriever = PolicyRetriever.open(settings)
    except (IndexNotFoundError, IndexMismatchError) as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        report = evaluate(retriever)
    finally:
        retriever.close()
    click.echo(json.dumps(report, indent=2) if as_json else markdown_report(report))
    if save:
        for path in save_report(report):
            click.echo(f"Saved {path.relative_to(PROJECT_ROOT)}", err=True)


if __name__ == "__main__":
    main()
