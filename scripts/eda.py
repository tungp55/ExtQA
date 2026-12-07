#!/usr/bin/env python
"""Dataset analysis (Lab 1): lengths per tokenizer, answer positions, impossible ratio, offsets.

Example
-------
    python scripts/eda.py --config configs/eda.yaml

Writes ``eda_report.json``, ``eda_report.md`` and ``figures/*.png`` into a timestamped run folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from extqa.config import EdaConfig, load_config, resolve_data_root, resolve_output_root
from extqa.data.analysis import basic_stats, bucket_labels, split_overlap, token_stats
from extqa.data.datasets import load_examples
from extqa.data.window_encoder import build_window_encoder
from extqa.training.run_logger import RunLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output-root")
    parser.add_argument("--data-root")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config: EdaConfig = load_config(args.config, EdaConfig, args.overrides)
    output_root = resolve_output_root(args.output_root, config.run.output_root)
    data_root = resolve_data_root(args.data_root or config.data_root)

    run_logger = RunLogger(
        output_root,
        config.run.name,
        config=config,
        kind="eda",
        use_tensorboard=False,
        install_signal_handlers=True,
    )
    try:
        run(config, run_logger, data_root)
    except BaseException as error:  # noqa: BLE001
        run_logger.info("Run failed: %r", error)
        run_logger.finish(status="failed")
        raise
    run_logger.finish()
    return 0


def run(config: EdaConfig, run_logger: RunLogger, data_root: Path) -> None:
    splits = {}
    for source in config.datasets:
        splits[source.display_name] = load_examples(source, data_root, repair_offsets=False)

    report: dict = {"splits": {}, "overlaps": {}}
    for name, examples in splits.items():
        run_logger.info("--- %s: basic statistics ---", name)
        report["splits"][name] = {"basic": basic_stats(examples), "tokenizers": {}}

    for tokenizer_config in config.tokenizers:
        run_logger.info("=== tokenizer %s ===", tokenizer_config.name)
        encoder = build_window_encoder(tokenizer_config)
        slow = tokenizer_config.type == "phobert" or "phobert" in tokenizer_config.name.lower()
        for name, examples in splits.items():
            run_logger.info("%s with %s", name, tokenizer_config.name)
            stats = token_stats(
                examples,
                encoder,
                config.length_buckets,
                config.window_sizes,
                config.stride,
                max_unique_contexts=config.max_unique_contexts_slow_tokenizer if slow else None,
            )
            report["splits"][name]["tokenizers"][tokenizer_config.name] = stats
            run_logger.info(
                "  context tokens mean=%.0f p95=%.0f max=%.0f | tokens/word=%.2f | histogram=%s",
                stats["context_tokens"]["mean"],
                stats["context_tokens"]["p95"],
                stats["context_tokens"]["max"],
                stats["tokens_per_word"],
                stats["context_length_histogram"],
            )

    by_dataset: dict[str, list[str]] = {}
    for name in splits:
        by_dataset.setdefault(name.split(":")[0], []).append(name)
    for names in by_dataset.values():
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                report["overlaps"][f"{first} vs {second}"] = split_overlap(
                    splits[first], splits[second]
                )
    for pair, overlap in report["overlaps"].items():
        run_logger.info("overlap %s: %s", pair, overlap)

    run_logger.write_json("eda_report.json", report)
    (run_logger.run_dir / "eda_report.md").write_text(to_markdown(report, config), encoding="utf-8")
    make_figures(report, config, run_logger.run_dir / "figures")
    run_logger.info("EDA report written to %s", run_logger.run_dir)


def to_markdown(report: dict, config: EdaConfig) -> str:
    lines = ["# Dataset analysis\n"]
    lines.append(
        "| Split | Examples | Contexts | Impossible % | Q/context | Mean ctx words | Answer start (rel.) | Offsets exact / total |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, entry in report["splits"].items():
        b = entry["basic"]
        mean_position = b["answer_position"]["mean"]
        lines.append(
            f"| {name} | {b['examples']} | {b['unique_contexts']} | {100 * b['impossible_ratio']:.1f} | "
            f"{b['questions_per_context']:.1f} | {b['context_words'].get('mean', 0):.0f} | "
            f"{'-' if mean_position is None else f'{mean_position:.2f}'} | "
            f"{b['offset_check']['exact']} / {b['offset_check']['answers']} |"
        )

    labels = bucket_labels(config.length_buckets)
    for tokenizer in config.tokenizers:
        lines.append(f"\n## Context length in tokens: {tokenizer.name}\n")
        lines.append(
            "| Split | mean | median | p95 | max | tokens/word | " + " | ".join(labels) + " |"
        )
        lines.append("|---|---|---|---|---|---|" + "---|" * len(labels))
        for name, entry in report["splits"].items():
            stats = entry["tokenizers"][tokenizer.name]
            c = stats["context_tokens"]
            histogram = " | ".join(
                str(stats["context_length_histogram"][label]) for label in labels
            )
            lines.append(
                f"| {name} | {c['mean']:.0f} | {c['median']:.0f} | {c['p95']:.0f} | {c['max']:.0f} | "
                f"{stats['tokens_per_word']:.2f} | {histogram} |"
            )
        lines.append(f"\nTruncation coverage and mean windows (stride {config.stride}):\n")
        lines.append(
            "| Split | "
            + " | ".join(f"W={w}: coverage % / windows" for w in config.window_sizes)
            + " |"
        )
        lines.append("|---|" + "---|" * len(config.window_sizes))
        for name, entry in report["splits"].items():
            cells = []
            for w in config.window_sizes:
                info = entry["tokenizers"][tokenizer.name]["window_sizes"][str(w)]
                cells.append(
                    f"{info['truncation_answer_coverage_pct']:.1f} / {info['mean_windows_with_stride']:.1f}"
                )
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.append("\n## Question types\n")
    for name, entry in report["splits"].items():
        lines.append(f"- **{name}**: {entry['basic']['question_types']}")
    lines.append("\n## Overlap between splits of the same dataset (leakage check)\n")
    for pair, overlap in report["overlaps"].items():
        lines.append(f"- {pair}: {overlap}")
    return "\n".join(lines) + "\n"


def make_figures(report: dict, config: EdaConfig, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    labels = bucket_labels(config.length_buckets)
    names = list(report["splits"])

    for tokenizer in config.tokenizers:
        figure, axis = plt.subplots(figsize=(9, 4.5))
        width = 0.8 / max(1, len(names))
        for index, name in enumerate(names):
            histogram = report["splits"][name]["tokenizers"][tokenizer.name][
                "context_length_histogram"
            ]
            counts = np.asarray([histogram[label] for label in labels], dtype=float)
            axis.bar(
                np.arange(len(labels)) + index * width,
                100 * counts / max(1, counts.sum()),
                width,
                label=name,
            )
        axis.set_xticks(np.arange(len(labels)) + 0.4 - width / 2)
        axis.set_xticklabels(labels)
        axis.set_xlabel(f"context length ({tokenizer.name} tokens)")
        axis.set_ylabel("% of contexts")
        axis.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(folder / f"context_length_{tokenizer.name.replace('/', '_')}.png", dpi=150)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    for name in names:
        position = report["splits"][name]["basic"]["answer_position"]
        if position["count"]:
            histogram = np.asarray(position["histogram"], dtype=float)
            axis.plot(
                np.linspace(0.05, 0.95, len(histogram)),
                100 * histogram / histogram.sum(),
                marker="o",
                label=name,
            )
    axis.set_xlabel("relative position of the answer start in the context")
    axis.set_ylabel("% of answers")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(folder / "answer_position.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    sys.exit(main())
