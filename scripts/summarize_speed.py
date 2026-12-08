#!/usr/bin/env python
"""Put the speed benchmark results of several GPUs side by side (Markdown).

Example
-------
    python scripts/summarize_speed.py \
        --run L4=runs/20261209-...-speed_all_l4 --run L4=runs/20261209-...-speed_viquad_long_l4 \
        --run T4=runs/20261209-...-speed_all_t4 --run T4=runs/20261209-...-speed_viquad_long_t4 \
        --out speed_report.md

``--run LABEL=DIR`` may be given several times for the same label: the cells of all its folders are merged
(for example the vlogqa/viquad2 run and the ViQuAD-Long run of one GPU).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from extqa.evaluation.speed_bench import compare_table_markdown, load_cells, pyvi_table_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=DIR", required=True)
    parser.add_argument("--out", type=Path, help="write the Markdown here (default: print)")
    args = parser.parse_args(argv)

    cells_by_label: dict[str, list[dict]] = {}
    hardware: dict[str, dict] = {}
    for item in args.run:
        label, _, folder = item.partition("=")
        if not folder:
            parser.error(f"--run expects LABEL=DIR, got {item!r}")
        cells_by_label.setdefault(label, []).extend(load_cells(Path(folder)))
        results = Path(folder) / "results.json"
        if results.exists():
            hardware.setdefault(label, json.loads(results.read_text(encoding="utf-8")).get("hardware", {}))

    sections = ["# Inference speed: same questions, same protocol, several GPUs\n"]
    for label, info in hardware.items():
        sections.append(
            f"* {label}: {info.get('gpu')} | {info.get('precision')} | {info.get('cpu_count')} CPU threads | "
            f"torch {info.get('torch')} | transformers {info.get('transformers')}"
        )
    datasets = list(dict.fromkeys(c["dataset"] for cells in cells_by_label.values() for c in cells))
    for dataset in datasets:
        sections.append(f"\n## {dataset}\n\n{compare_table_markdown(cells_by_label, dataset)}")
        pyvi = pyvi_table_markdown(cells_by_label, dataset)
        if pyvi.count("\n") > 2:
            sections.append(f"\nPyVi word segmentation (PhoBERT models), {dataset}:\n\n{pyvi}")
    text = "\n".join(sections)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
