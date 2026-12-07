#!/usr/bin/env python
"""Summarise finished training runs for the report: dev/test scores, train time, VRAM, mean +- std.

Examples
--------
    python scripts/summarize_runs.py runs/2026*-b_viquad_xlmr_base          # one or several run folders
    python scripts/summarize_runs.py runs/*-b_viquad_xlmr_base --plot       # also save curves.png in each run

Runs with the same ``run.name`` (e.g. three seeds) are grouped and reported as mean +- std.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def summarize_run(run_dir: Path) -> dict:
    """Collect the numbers of one run folder into a flat dict."""
    run = read_json(run_dir / "run.json")
    summary = read_json(run_dir / "train_summary.json")
    tests = read_json(run_dir / "test_metrics.json")
    records = read_jsonl(run_dir / "metrics.jsonl")

    train_records = [r for r in records if r["split"] == "train"]
    dev_records = [r for r in records if r["split"] == "dev"]

    row = {
        "run": run_dir.name,
        "name": run.get("name", run_dir.name),
        "seed": None,
        "status": run.get("status"),
        "gpu": (run.get("gpu") or {}).get("name"),
        "commit": (run.get("git_commit") or "")[:8],
        "best_dev_f1": summary.get("best_metric"),
        "best_epoch": summary.get("best_epoch"),
        "train_minutes": (summary.get("train_seconds") or 0) / 60,
        "peak_vram_gb": max((r.get("vram_peak_gb", 0.0) for r in train_records), default=0.0),
        "samples_per_s": statistics.mean([r["samples_per_s"] for r in train_records])
        if train_records
        else None,
        "final_loss": train_records[-1]["loss"] if train_records else None,
        "dev_f1_by_epoch": [round(r["f1"], 2) for r in dev_records if "f1" in r],
    }
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        import yaml

        row["seed"] = (
            (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
            .get("run", {})
            .get("seed")
        )
    for dataset, result in tests.items():
        row[f"test[{dataset}] EM"] = result["metrics"].get("exact_match")
        row[f"test[{dataset}] F1"] = result["metrics"].get("f1")
    return row


def format_value(values: list[float]) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} +- {statistics.stdev(values):.2f}"


def plot_curves(run_dir: Path) -> None:
    """Loss and dev F1 curves from metrics.jsonl (saved as curves.png in the run folder)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = read_jsonl(run_dir / "metrics.jsonl")
    train = [r for r in records if r["split"] == "train"]
    dev = [r for r in records if r["split"] == "dev"]
    figure, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(10, 3.8))
    loss_axis.plot([r["step"] for r in train], [r["loss"] for r in train])
    loss_axis.set(xlabel="optimizer step", ylabel="training loss", title="Training loss")
    if dev:
        f1_axis.plot([r["step"] for r in dev], [r["f1"] for r in dev], marker="o")
    f1_axis.set(xlabel="optimizer step", ylabel="dev F1", title="Validation F1")
    for axis in (loss_axis, f1_axis):
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(run_dir / "curves.png", dpi=150)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run folders (training runs)")
    parser.add_argument(
        "--plot", action="store_true", help="write curves.png into every run folder"
    )
    args = parser.parse_args()

    rows = [summarize_run(path) for path in args.runs if (path / "run.json").exists()]
    if not rows:
        sys.exit("No run folders with run.json found")
    if args.plot:
        for path in args.runs:
            plot_curves(path)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row)

    test_columns = sorted({key for row in rows for key in row if key.startswith("test[")})
    header = [
        "name",
        "runs",
        "seeds",
        "best dev F1",
        "train min",
        "peak VRAM GB",
        "samples/s",
        "GPU",
        *test_columns,
    ]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for name, group in groups.items():
        cells = [
            name,
            str(len(group)),
            ",".join(str(r["seed"]) for r in group),
            format_value([r["best_dev_f1"] for r in group]),
            format_value([r["train_minutes"] for r in group]),
            format_value([r["peak_vram_gb"] for r in group]),
            format_value([r["samples_per_s"] for r in group]),
            str(group[0]["gpu"]),
            *[format_value([r.get(column) for r in group]) for column in test_columns],
        ]
        print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
