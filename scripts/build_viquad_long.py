#!/usr/bin/env python
"""Build the ViQuAD-Long benchmark (controlled long contexts) from ViQuAD paragraphs.

Example
-------
    python scripts/build_viquad_long.py --config configs/build_viquad_long.yaml

Writes ``<output_dir>/viquad_long_<split>.jsonl`` and ``manifest_<split>.json`` (settings, counts,
sha256, offset verification, and ``diagnostics``: questions, titles and questions per title).
Fully deterministic for a given seed.

``max_questions`` draws a sample stratified by article title (seeded), not the first N rows: the
source files are sorted by title, so the first rows cover only a few articles. The build stops
(or warns, ``fail_on_few_titles: false``) when the result covers fewer than ``min_titles`` titles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from extqa.config import (
    DataSourceConfig,
    LongBuildConfig,
    TokenizerConfig,
    config_to_dict,
    load_config,
    resolve_data_root,
)
from extqa.data.datasets import check_answer_offsets, load_examples, save_examples_jsonl
from extqa.data.long_context import ViQuADLongBuilder, title_diagnostics
from extqa.data.window_encoder import build_window_encoder
from extqa.utils.runtime import setup_console_logging


logger = logging.getLogger("build_viquad_long")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir", type=Path, help="override output_dir from the config")
    return parser.parse_args()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    setup_console_logging()
    args = parse_args()
    config: LongBuildConfig = load_config(args.config, LongBuildConfig, args.overrides)
    data_root = resolve_data_root(args.data_root or config.data_root)
    output_dir = args.output_dir or Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = data_root / output_dir

    # Source questions are the answerable ones; distractors come from ALL paragraphs of the same
    # split, so no paragraph of another split (e.g. training articles) leaks into a test benchmark.
    pool_source = DataSourceConfig(
        **{
            **config.source.__dict__,
            "answerable_only": False,
            "max_examples": None,
            "max_questions": None,
        }
    )
    pool = load_examples(pool_source, data_root)
    questions = [e for e in load_examples(config.source, data_root) if not e.is_impossible]
    source_stats = title_diagnostics(questions)
    print(
        f"{len(questions)} answerable source questions in {source_stats['n_titles']} titles, "
        f"{len(pool)} pool examples"
    )

    encoder = build_window_encoder(TokenizerConfig(name=config.length_tokenizer))
    builder = ViQuADLongBuilder(
        encoder.count_tokens,
        target_tokens=config.target_tokens,
        positions=config.positions,
        distractor_mode=config.distractor_mode,
        max_gold_tokens=config.max_gold_tokens,
        seed=config.seed,
        max_questions=config.max_questions,
        sample_allocation=config.sample_allocation,
    )
    built = builder.build(questions, pool=pool)

    # Coverage of what was actually built (counted from the output, not from the plan).
    diagnostics = title_diagnostics(built)
    diagnostics["titles_in_source"] = source_stats["n_titles"]
    diagnostics["min_titles"] = config.min_titles
    diagnostics["min_titles_ok"] = config.min_titles is None or (
        diagnostics["n_titles"] >= config.min_titles
    )
    diagnostics["sampling"] = {
        "method": "stratified_by_title" if config.max_questions is not None else "all_eligible",
        "max_questions": config.max_questions,
        "allocation": config.sample_allocation,
        "seed": config.seed,
    }
    print_diagnostics(diagnostics)
    if not diagnostics["min_titles_ok"]:
        message = (
            f"ViQuAD-Long covers only {diagnostics['n_titles']} titles "
            f"(min_titles={config.min_titles}, {source_stats['n_titles']} in the source): "
            "title-level bootstrap CIs would be degenerate"
        )
        if config.fail_on_few_titles:
            raise SystemExit(f"ERROR: {message}. Nothing was written.")
        logger.warning("%s", message)

    # Independent verification of every offset (the builder also asserts while assembling).
    bad = sum(
        check_answer_offsets(example, repair=False)[1].exact != len(example.answers)
        for example in built
    )
    if bad:
        raise SystemExit(f"{bad} examples have invalid answer offsets")

    split = config.source.split
    output_dir.mkdir(parents=True, exist_ok=True)
    data_file = output_dir / f"viquad_long_{split}.jsonl"
    count = save_examples_jsonl(built, data_file)

    by_setting = Counter((e.extra["target_tokens"], e.extra["answer_position"]) for e in built)
    manifest = {
        "name": f"viquad_long_{split}",
        "file": data_file.name,
        "sha256": sha256_of(data_file),
        "examples": count,
        "source_questions_used": builder.report.used_examples,
        "diagnostics": diagnostics,
        "settings": config_to_dict(config),
        "report": builder.report.__dict__,
        "per_setting": {
            f"{length}|{position}": n for (length, position), n in sorted(by_setting.items())
        },
        "offsets_verified": True,
    }
    (output_dir / f"manifest_{split}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {count} examples to {data_file}")
    print(json.dumps(manifest["report"], indent=2))
    return 0


def print_diagnostics(diagnostics: dict) -> None:
    stats = diagnostics["questions_per_title"]
    print(
        f"ViQuAD-Long: {diagnostics['n_questions']} questions, {diagnostics['n_titles']} titles "
        f"(of {diagnostics['titles_in_source']} in the source), {diagnostics['n_contexts']} contexts; "
        f"questions per title min {stats['min']} / median {stats['median']} / "
        f"mean {stats['mean']} / max {stats['max']}; "
        f"largest title = {100 * diagnostics['largest_title_share']:.1f}% of the questions"
    )


if __name__ == "__main__":
    sys.exit(main())
