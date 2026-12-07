"""Tables and figures for the report: Markdown results table, F1-latency trade-off, heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from extqa.evaluation.evaluator import EvalResult


def _fmt(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def results_table_markdown(results: Sequence[EvalResult]) -> str:
    """One row per (dataset, strategy) with quality, coverage and cost columns."""
    header = (
        "| Dataset | Strategy | N | EM | F1 | F1 95% CI | HasAns F1 | NoAns F1 | Coverage | "
        "R@1 | R@3 | R@5 | Chunks read | P50 ms | P95 ms | Q/s | VRAM GB |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for result in results:
        m, r, lat = result.metrics, result.retrieval, result.latency
        rows.append(
            "| {dataset} | {strategy} | {n} | {em} | {f1} | [{lo}, {hi}] | {has} | {no} | {cov} | "
            "{r1} | {r3} | {r5} | {chunks} | {p50} | {p95} | {qps} | {vram} |".format(
                dataset=result.dataset,
                strategy=result.strategy,
                n=result.n_examples,
                em=_fmt(m.get("exact_match")),
                f1=_fmt(m.get("f1")),
                lo=_fmt(result.f1_ci.get("low")),
                hi=_fmt(result.f1_ci.get("high")),
                has=_fmt(m.get("has_ans_f1")),
                no=_fmt(m.get("no_ans_f1")),
                cov=_fmt(r.get("answer_coverage")),
                r1=_fmt(r.get("recall@1")),
                r3=_fmt(r.get("recall@3")),
                r5=_fmt(r.get("recall@5")),
                chunks=_fmt(r.get("chunks_read_per_question"), 1),
                p50=_fmt(lat.get("p50_ms"), 1),
                p95=_fmt(lat.get("p95_ms"), 1),
                qps=_fmt(lat.get("questions_per_s"), 1),
                vram=_fmt(result.peak_vram_gb),
            )
        )
    return header + "\n".join(rows) + "\n"


def breakdown_table_markdown(
    result: EvalResult, row_key: str, column_key: str, metric: str = "f1"
) -> str:
    """Pivot a two-key breakdown into a Markdown table.

    Needs both keys to be listed in ``options.breakdown_by`` *and* a combined key; the
    evaluation script stores combined breakdowns as ``"<row>|<column>"`` (see scripts/evaluate.py).
    """
    combined = result.breakdown.get(f"{row_key}|{column_key}")
    if not combined:
        return ""
    rows = sorted({label.split("|")[0] for label in combined}, key=_natural)
    columns = sorted({label.split("|")[1] for label in combined}, key=_natural)

    lines = [
        f"| {row_key} \\ {column_key} | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for row in rows:
        cells = [_fmt(combined.get(f"{row}|{column}", {}).get(metric), 1) for column in columns]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _natural(text: str):
    try:
        return (0, float(text), "")
    except ValueError:
        return (1, 0.0, text)


def plot_tradeoff(results: Sequence[EvalResult], path: Path, title: str = "F1 vs latency") -> None:
    """Scatter of F1 against P50 latency (one point per strategy)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for result in results:
        x = result.latency.get("p50_ms", 0.0)
        y = result.metrics.get("f1", 0.0)
        axis.scatter(x, y, s=50)
        axis.annotate(
            result.strategy, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8
        )
    axis.set_xlabel("P50 latency per question (ms)")
    axis.set_ylabel("F1")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
