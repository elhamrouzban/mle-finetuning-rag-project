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

Abstention uses every case: the system answers when the top-1 score reaches
MIN_SCORE. The report also sweeps the threshold to show which values would
make the best answer/abstain decisions.

Run:
    uv run python -m src.retrieval_eval           # summary + per-case table
    uv run python -m src.retrieval_eval --json    # full report as JSON
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import click

from src.config import DATA_DIR, load_retrieval_settings
from src.retrieval import IndexMismatchError, IndexNotFoundError, PolicyRetriever

K_VALUES = (1, 3, 5)
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(15))  # 0.00 .. 0.70
RANKING_METRICS = ("hit", "recall", "precision", "terms")
DEFAULT_CASES_PATH = DATA_DIR / "evaluation" / "cases.json"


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
    return {"settings": {"top_k": retriever.settings.top_k, "min_score": min_score, "k_values": list(ks)},
            "summary": summarize(rows, ks, min_score), "cases": rows}


def summarize(rows: list[dict], ks: tuple[int, ...], min_score: float) -> dict:
    supported = [r for r in rows if not r["should_abstain"]]
    unsupported = [r for r in rows if r["should_abstain"]]
    ranking = {}
    for name in [f"{m}@{k}" for m in RANKING_METRICS for k in ks] + ["mrr"]:
        values = [r["metrics"][name] for r in supported]
        ranking[name] = round(sum(values) / len(values), 4) if values else None

    scores = [r["top1_score"] for r in rows]
    abstain = [r["should_abstain"] for r in rows]
    sweep = {f"{t:.2f}": decision_accuracy(scores, abstain, t) for t in THRESHOLDS}
    best = max(sweep.values())
    return {
        "supported_cases": len(supported),
        "unsupported_cases": len(unsupported),
        "ranking": ranking,
        "abstention": {
            "min_score": min_score,
            "decision_correct": sum(r["decision_correct"] for r in rows),
            "total_cases": len(rows),
            "false_abstain": [r["id"] for r in supported if r["decision"] == "abstain"],
            "false_answer": [r["id"] for r in unsupported if r["decision"] == "answer"],
            "lowest_supported_top1": min((r["top1_score"] for r in supported), default=None),
            "highest_unsupported_top1": max((r["top1_score"] for r in unsupported), default=None),
            "threshold_sweep": sweep,
            "best_thresholds": [t for t, correct in sweep.items() if correct == best],
            "best_decision_correct": best,
        },
    }


def print_report(report: dict) -> None:
    summary, ks = report["summary"], report["settings"]["k_values"]
    ranking, abstention = summary["ranking"], summary["abstention"]

    click.echo(f"Ranking quality ({summary['supported_cases']} supported cases)")
    click.echo(f"  {'metric':<11}" + "".join(f"{'@' + str(k):>8}" for k in ks))
    for name in RANKING_METRICS:
        click.echo(f"  {name:<11}" + "".join(f"{ranking[f'{name}@{k}']:>8.3f}" for k in ks))
    click.echo(f"  {'mrr':<11}{ranking['mrr']:>8.3f}")

    top_k = report["settings"]["top_k"]
    click.echo(f"\nPer case (terms@{top_k})")
    click.echo(f"  {'case':<28}{'top-1':>7}  {'top-1 source':<18}{'expected':<18}{'mrr':>5}  {'terms':>5}  decision")
    for r in report["cases"]:
        expected = ",".join(r["expected_sources"]) or "(abstain)"
        m = r.get("metrics")
        mrr = f"{m['mrr']:.2f}" if m else "-"
        terms = f"{m[f'terms@{top_k}']:.2f}" if m and f"terms@{top_k}" in m else "-"
        ok = "" if r["decision_correct"] else "  WRONG"
        click.echo(
            f"  {r['id']:<28}{r['top1_score']:>7.3f}  {r['top1_source']:<18}{expected:<18}{mrr:>5}  {terms:>5}  {r['decision']}{ok}"
        )

    click.echo(f"\nAbstention at MIN_SCORE={abstention['min_score']}")
    click.echo(f"  decision accuracy:  {abstention['decision_correct']}/{abstention['total_cases']}")
    click.echo(f"  false abstain:      {', '.join(abstention['false_abstain']) or '-'}")
    click.echo(f"  false answer:       {', '.join(abstention['false_answer']) or '-'}")
    click.echo(f"  lowest supported top-1:    {abstention['lowest_supported_top1']:.3f}")
    click.echo(f"  highest unsupported top-1: {abstention['highest_unsupported_top1']:.3f}")
    click.echo(
        f"  best thresholds: {', '.join(abstention['best_thresholds'])} "
        f"({abstention['best_decision_correct']}/{abstention['total_cases']} correct)"
    )


@click.command()
@click.option("--json", "as_json", is_flag=True, help="Print the full report as JSON.")
@click.option("--top-k", type=int, default=None, help="Override TOP_K.")
def main(as_json: bool, top_k: int | None) -> None:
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
    if as_json:
        click.echo(json.dumps(report, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
