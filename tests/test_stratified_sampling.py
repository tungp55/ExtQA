"""Sampling questions across titles (the fix for "ViQuAD-Long covers only 3 titles")."""

import logging
import random
from collections import Counter

import numpy as np
import pytest

from extqa.config import DataSourceConfig
from extqa.data.datasets import Answer, QAExample, load_examples, save_examples_jsonl
from extqa.data.splits import allocate_quotas, stratified_sample_units
from extqa.evaluation.bootstrap import bootstrap_ci


def sorted_corpus(sizes):
    """Rows sorted by title, like the real ViQuAD files (the first rows cover few titles)."""
    return [(f"title{t:02d}", f"q{t:02d}-{i}") for t, size in enumerate(sizes) for i in range(size)]


SIZES = [500, 460, 380, 350, 320, 300, 290, 200, 180, 160, 140, 130, 60, 60, 55, 50, 50, 50, 40]


def test_first_n_rows_would_cover_few_titles_but_the_sample_covers_all():
    rows = sorted_corpus(SIZES)
    first = rows[:600]
    assert len({title for title, _ in first}) == 2  # the bug: file order = 2 titles

    sample = stratified_sample_units(rows, 600, seed=1, stratum_key=lambda r: r[0])
    assert len(sample) == 600
    assert len({title for title, _ in sample}) == len(SIZES)  # every title is present


def test_proportional_allocation_keeps_the_source_distribution_with_a_floor_of_one():
    rows = sorted_corpus(SIZES)
    sample = stratified_sample_units(rows, 600, seed=1, stratum_key=lambda r: r[0])
    counts = Counter(title for title, _ in sample)
    total = len(rows)
    for t, size in enumerate(SIZES):
        ideal = 600 * size / total
        assert counts[f"title{t:02d}"] >= 1
        assert abs(counts[f"title{t:02d}"] - ideal) <= 1.5  # within rounding
    # a tiny budget still touches the smallest title when n >= number of titles
    small = stratified_sample_units(rows, len(SIZES), seed=1, stratum_key=lambda r: r[0])
    assert len({title for title, _ in small}) == len(SIZES)


def test_equal_allocation_balances_titles_and_redistributes_from_small_ones():
    rows = sorted_corpus([100, 100, 100, 5])
    sample = stratified_sample_units(
        rows, 60, seed=1, stratum_key=lambda r: r[0], allocation="equal"
    )
    counts = Counter(title for title, _ in sample)
    assert counts["title03"] == 5  # the small title gives all it has
    assert {counts["title00"], counts["title01"], counts["title02"]} <= {18, 19}
    assert sum(counts.values()) == 60


def test_quotas_never_exceed_the_stratum_size_and_sum_to_n():
    rng = random.Random(0)
    for _ in range(50):
        sizes = {f"s{i}": rng.randint(1, 40) for i in range(rng.randint(1, 12))}
        n = rng.randint(0, sum(sizes.values()) + 5)
        for allocation in ("proportional", "equal"):
            quota = allocate_quotas(sizes, n, allocation=allocation, seed=3)
            assert sum(quota.values()) == min(n, sum(sizes.values()))
            assert all(0 <= quota[s] <= sizes[s] for s in sizes)


def test_budget_below_the_number_of_titles_picks_titles_with_the_seed():
    sizes = {f"s{i}": 10 for i in range(8)}
    quota = allocate_quotas(sizes, 3, seed=5)
    assert sum(quota.values()) == 3 and max(quota.values()) == 1
    assert allocate_quotas(sizes, 3, seed=5) == quota  # deterministic
    assert any(allocate_quotas(sizes, 3, seed=s) != quota for s in range(6, 20))  # seed matters


def test_sampling_is_deterministic_independent_of_row_order_and_seed_sensitive():
    rows = sorted_corpus(SIZES)
    key = lambda r: r[0]  # noqa: E731
    first = stratified_sample_units(rows, 300, seed=7, stratum_key=key, unit_key=lambda r: r[1])
    again = stratified_sample_units(rows, 300, seed=7, stratum_key=key, unit_key=lambda r: r[1])
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    permuted = stratified_sample_units(
        shuffled, 300, seed=7, stratum_key=key, unit_key=lambda r: r[1]
    )
    other = stratified_sample_units(rows, 300, seed=8, stratum_key=key, unit_key=lambda r: r[1])
    assert first == again
    assert set(first) == set(permuted)
    assert set(first) != set(other)


def test_whole_units_stay_together_and_prefixes_are_spread_over_titles():
    # 12 variants per question, rows sorted by title like the real file
    rows = [
        (f"title{t:02d}", f"q{t:02d}-{i}", variant)
        for t, size in enumerate([40, 30, 20, 10])
        for i in range(size)
        for variant in range(12)
    ]
    sample = stratified_sample_units(
        rows, 20, seed=2, stratum_key=lambda r: r[0], unit_key=lambda r: r[1]
    )
    by_question = Counter(question for _, question, _ in sample)
    assert len(by_question) == 20 and set(by_question.values()) == {12}
    assert len({title for title, _, _ in sample}) == 4
    first_sixty = {title for title, _, _ in sample[: 5 * 12]}  # first 5 questions
    assert len(first_sixty) >= 2  # seeded shuffle: not "all of title00 first"


def test_taking_everything_returns_all_items_and_validates_arguments():
    rows = sorted_corpus([3, 2])
    assert sorted(stratified_sample_units(rows, 99, seed=0, stratum_key=lambda r: r[0])) == rows
    assert stratified_sample_units(rows, 0, seed=0, stratum_key=lambda r: r[0]) == []
    with pytest.raises(ValueError):
        allocate_quotas({"a": 3}, 2, allocation="bogus")


# ---------------------------------------------------------------------- load_examples / config


def long_variants(n_titles=6, per_title=4):
    """A tiny ViQuAD-Long-like jsonl: every question has 3 variants sharing ``source_id``."""
    examples = []
    for t in range(n_titles):
        for i in range(per_title):
            for position in ("start", "middle", "end"):
                source = f"q-{t}-{i}"
                examples.append(
                    QAExample(
                        id=f"{source}__L512__{position}",
                        title=f"title{t}",
                        context="ngữ cảnh",
                        question="gì?",
                        answers=[Answer("ngữ", 0)],
                        extra={"source_id": source, "answer_position": position},
                    )
                )
    return examples


def test_load_examples_max_questions_keeps_all_variants_across_titles(tmp_path):
    save_examples_jsonl(long_variants(), tmp_path / "long.jsonl")
    source = DataSourceConfig(dataset="jsonl", path="long.jsonl", max_questions=9, sample_seed=4)
    examples = load_examples(source, tmp_path)

    per_question = Counter(e.question_key for e in examples)
    assert len(per_question) == 9 and set(per_question.values()) == {3}
    assert len({e.title for e in examples}) == 6  # all titles of the file
    assert [e.id for e in load_examples(source, tmp_path)] == [e.id for e in examples]

    first_rows = load_examples(
        DataSourceConfig(dataset="jsonl", path="long.jsonl", max_examples=27), tmp_path
    )
    assert len({e.title for e in first_rows}) == 3  # the biased alternative: 27 rows = 3 titles


def test_max_examples_warns_when_it_keeps_very_few_titles(tmp_path, caplog):
    save_examples_jsonl(long_variants(n_titles=10, per_title=4), tmp_path / "long.jsonl")
    with caplog.at_level(logging.WARNING, logger="extqa.data.datasets"):
        load_examples(
            DataSourceConfig(dataset="jsonl", path="long.jsonl", max_examples=10), tmp_path
        )
    assert any("max_questions" in record.getMessage() for record in caplog.records)


def test_group_bootstrap_warns_with_few_groups(caplog):
    values = np.arange(30, dtype=float) % 2
    with caplog.at_level(logging.WARNING, logger="extqa.evaluation.bootstrap"):
        bootstrap_ci(values, n_resamples=20, groups=np.repeat(np.arange(3), 10))
    assert any("only 3 group" in record.getMessage() for record in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="extqa.evaluation.bootstrap"):
        bootstrap_ci(values, n_resamples=20, groups=np.repeat(np.arange(15), 2))
    assert not caplog.records
