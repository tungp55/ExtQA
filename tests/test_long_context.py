"""ViQuADLongBuilder: controlled, deterministic and offset-safe."""

import re

import pytest

from extqa.data.datasets import Answer, QAExample
from extqa.data.long_context import ViQuADLongBuilder, title_diagnostics


def word_counter(text: str) -> int:
    return len(text.split())


def make_pool(n_articles=12, paragraphs_per_article=3, words=70):
    """Synthetic corpus: each paragraph has a unique key phrase and a unique answer."""
    examples = []
    for article in range(n_articles):
        for paragraph in range(paragraphs_per_article):
            topic = f"chủ đề{article}"
            filler = " ".join(f"từ{(article * 7 + paragraph * 3 + k) % 40}" for k in range(words))
            answer = f"đáp án số {article}{paragraph}"
            context = f"Bài viết về {topic} đoạn {paragraph}. {filler}. Kết quả là {answer} theo tài liệu."
            examples.append(
                QAExample(
                    id=f"q-{article}-{paragraph}",
                    title=f"bài {article}",
                    context=context,
                    question=f"Kết quả của {topic} đoạn {paragraph} là gì?",
                    answers=[Answer(answer, context.index(answer))],
                )
            )
    return examples


@pytest.fixture()
def pool():
    return make_pool()


def build(pool, **kwargs):
    settings = dict(target_tokens=(150, 300, 600), max_gold_tokens=120, seed=3)
    settings.update(kwargs)
    builder = ViQuADLongBuilder(word_counter, **settings)
    return builder, builder.build(pool)


def test_every_offset_is_valid(pool):
    _, built = build(pool)
    assert built
    for example in built:
        for answer in example.answers:
            assert example.context[answer.start : answer.end] == answer.text


def test_grid_is_complete_and_questions_are_shared_across_settings(pool):
    builder, built = build(pool)
    assert len(built) == len(pool) * 3 * 3  # questions x lengths x positions
    assert len({e.id for e in built}) == len(built)  # ids are unique

    by_setting = {}
    for example in built:
        key = (example.extra["target_tokens"], example.extra["answer_position"])
        by_setting.setdefault(key, set()).add(example.extra["source_id"])
    assert len(by_setting) == 9
    assert len({frozenset(ids) for ids in by_setting.values()}) == 1  # same question set everywhere


def test_lengths_are_close_to_the_target(pool):
    _, built = build(pool)
    for example in built:
        target = example.extra["target_tokens"]
        actual = word_counter(example.context)
        assert target * 0.9 <= actual <= target * 1.02, (target, actual)
    longer = [word_counter(e.context) for e in built if e.extra["target_tokens"] == 600]
    shorter = [word_counter(e.context) for e in built if e.extra["target_tokens"] == 150]
    assert min(longer) > max(shorter)


def test_gold_paragraph_position_start_middle_end(pool):
    _, built = build(pool)
    by_source = {}
    for example in built:
        if example.extra["target_tokens"] == 600:
            by_source.setdefault(example.extra["source_id"], {})[
                example.extra["answer_position"]
            ] = example

    for variants in by_source.values():
        start, middle, end = variants["start"], variants["middle"], variants["end"]
        assert start.extra["gold_paragraph_start"] == 0
        assert end.extra["gold_paragraph_end"] == len(end.context)
        assert (
            0
            < middle.extra["gold_paragraph_start"]
            < middle.extra["gold_paragraph_end"]
            < len(middle.context)
        )
        # relative answer position grows from start to end
        assert (
            start.extra["answer_relative_position"]
            < middle.extra["answer_relative_position"]
            < end.extra["answer_relative_position"]
        )
        # the gold paragraph text itself is unchanged
        for variant in (start, middle, end):
            gold = variant.context[
                variant.extra["gold_paragraph_start"] : variant.extra["gold_paragraph_end"]
            ]
            assert variant.answers[0].text in gold


def test_same_distractors_for_all_positions(pool):
    _, built = build(pool)
    group = [
        e for e in built if e.extra["source_id"] == "q-0-0" and e.extra["target_tokens"] == 600
    ]
    assert len(group) == 3
    bags = []
    for example in group:
        gold = example.context[
            example.extra["gold_paragraph_start"] : example.extra["gold_paragraph_end"]
        ]
        remainder = example.context.replace(gold, "")
        bags.append(sorted(remainder.split()))
    assert bags[0] == bags[1] == bags[2]  # only the position of the gold paragraph differs


def test_distractors_come_from_other_articles_and_never_contain_the_answer(pool):
    _, built = build(pool)
    titles_to_marker = {e.title: f"chủ đề{e.title.split()[-1]}" for e in pool}
    for example in built:
        gold = example.context[
            example.extra["gold_paragraph_start"] : example.extra["gold_paragraph_end"]
        ]
        distractors = example.context.replace(gold, "")
        for answer in example.answers:
            assert answer.text.lower() not in distractors.lower()
        marker = titles_to_marker[example.title]
        assert not re.search(marker + r"(?!\d)", distractors)  # same-article text is never reused


def test_build_is_deterministic_and_seed_sensitive(pool):
    _, first = build(pool)
    _, second = build(pool)
    _, other_seed = build(pool, seed=99)
    assert [e.context for e in first] == [e.context for e in second]
    assert [e.context for e in first] != [e.context for e in other_seed]


def test_hard_mode_prefers_topically_similar_paragraphs():
    pool = make_pool(n_articles=10)
    # make article 5 topically close to article 0's question by sharing its key phrase
    for example in pool:
        if example.title == "bài 5":
            example.context = example.context.replace("chủ đề5", "chủ đề0")
            example.answers = [
                Answer(example.answers[0].text, example.context.index(example.answers[0].text))
            ]

    hard = ViQuADLongBuilder(
        word_counter, (150, 300), distractor_mode="hard", max_gold_tokens=120, seed=1
    )
    rand = ViQuADLongBuilder(
        word_counter, (150, 300), distractor_mode="random", max_gold_tokens=120, seed=1
    )
    hard_built = [
        e
        for e in hard.build(pool)
        if e.extra["source_id"] == "q-0-0" and e.extra["target_tokens"] == 150
    ]
    rand_built = [
        e
        for e in rand.build(pool)
        if e.extra["source_id"] == "q-0-0" and e.extra["target_tokens"] == 150
    ]

    hard_hits = sum(e.context.count("chủ đề0") for e in hard_built)
    rand_hits = sum(e.context.count("chủ đề0") for e in rand_built)
    assert hard_hits > rand_hits


def test_skips_long_gold_paragraphs_and_unanswerable(pool):
    pool = list(pool)
    pool[0] = QAExample("long", "bài 0", "từ " * 300, "Gì?", [Answer("từ", 0)])
    pool.append(QAExample("imp", "bài 99", "Không có gì.", "Gì?", [], is_impossible=True))
    builder, built = build(pool)

    assert builder.report.skipped_gold_too_long == 1
    assert builder.report.skipped_not_answerable == 1
    assert "long" not in {e.extra["source_id"] for e in built}


def test_small_pool_is_reported_as_short(pool):
    tiny = pool[:4]  # not enough distractor material for 600 tokens
    builder, built = build(tiny, target_tokens=(150, 600))
    assert builder.report.short_contexts > 0
    assert all(word_counter(e.context) < 600 for e in built if e.extra["target_tokens"] == 600)


def test_invalid_settings():
    with pytest.raises(ValueError):
        ViQuADLongBuilder(word_counter, positions=("middle", "nowhere"))
    with pytest.raises(ValueError):
        ViQuADLongBuilder(word_counter, distractor_mode="weird")
    with pytest.raises(ValueError):
        ViQuADLongBuilder(word_counter, target_tokens=(256,), max_gold_tokens=300)


def test_works_with_a_real_tokenizer_counter(pool, bert_encoder):
    builder = ViQuADLongBuilder(bert_encoder.count_tokens, (256, 512), max_gold_tokens=200, seed=5)
    built = builder.build(pool)
    assert built
    for example in built:
        assert (
            example.context[example.answers[0].start : example.answers[0].end]
            == example.answers[0].text
        )
        target = example.extra["target_tokens"]
        assert 0.85 * target <= bert_encoder.count_tokens(example.context) <= 1.05 * target


# ---------------------------------------------------------------------- sampling across titles


def test_max_questions_is_stratified_by_title_not_the_first_rows():
    pool = make_pool(n_articles=12, paragraphs_per_article=3)  # sorted by title, like the real file
    first_rows = pool[:12]
    assert len({e.title for e in first_rows}) == 4  # what "the first 12 questions" would give

    builder, built = build(pool, max_questions=12)
    diagnostics = title_diagnostics(built)
    assert diagnostics["n_questions"] == 12
    assert diagnostics["n_titles"] == 12  # one question from every article
    assert diagnostics["n_contexts"] == len(built) == 12 * 3 * 3
    assert builder.report.eligible_questions == 36
    assert builder.report.used_examples == 12 and builder.report.dropped_by_sampling == 24

    # still a complete grid: every sampled question has all 3 lengths x 3 positions
    variants = {}
    for example in built:
        variants.setdefault(example.extra["source_id"], set()).add(
            (example.extra["target_tokens"], example.extra["answer_position"])
        )
    assert len(variants) == 12 and all(len(v) == 9 for v in variants.values())


def test_max_questions_counts_questions_that_pass_the_filters():
    pool = make_pool(n_articles=6, paragraphs_per_article=3)
    for example in pool[:6]:  # the first two articles get a gold paragraph that is too long
        example.context = "từ " * 300 + example.context
        example.answers = [Answer(example.answers[0].text, example.context.index("đáp án"))]
    builder, built = build(pool, max_questions=8)
    assert builder.report.skipped_gold_too_long == 6
    assert title_diagnostics(built)["n_questions"] == 8  # not 8 minus the skipped ones
    assert {e.title for e in built}.isdisjoint({"bài 0", "bài 1"})


def test_max_questions_is_deterministic_and_seed_sensitive():
    pool = make_pool(n_articles=12)
    _, first = build(pool, max_questions=10)
    _, second = build(pool, max_questions=10)
    _, other_seed = build(pool, max_questions=10, seed=99)
    assert [e.id for e in first] == [e.id for e in second]
    assert {e.extra["source_id"] for e in first} != {e.extra["source_id"] for e in other_seed}


def test_equal_allocation_option():
    pool = make_pool(n_articles=4, paragraphs_per_article=3)
    pool += make_pool(n_articles=1, paragraphs_per_article=3, words=70)[:1]  # extra for article 0
    pool[-1].id, pool[-1].title = "extra", "bài 0"
    _, built = build(pool, max_questions=8, sample_allocation="equal")
    per_title = title_diagnostics(built)["per_title"]
    assert len(per_title) == 4 and set(per_title.values()) == {2}


def test_no_max_questions_keeps_everything_in_file_order(pool):
    builder, built = build(pool)
    assert builder.report.dropped_by_sampling == 0
    assert [e.extra["source_id"] for e in built[::9]] == [e.id for e in pool]


def test_title_diagnostics_counts_questions_once():
    pool = make_pool(n_articles=5, paragraphs_per_article=2)
    _, built = build(pool)
    diagnostics = title_diagnostics(built)
    assert diagnostics["n_questions"] == 10 and diagnostics["n_titles"] == 5
    assert diagnostics["n_contexts"] == 10 * 9
    assert diagnostics["questions_per_title"] == {"min": 2, "max": 2, "mean": 2.0, "median": 2}
    assert diagnostics["largest_title_share"] == pytest.approx(0.2)
    assert sum(diagnostics["per_title"].values()) == 10

    # a source question set (no variants) works too
    assert title_diagnostics(pool)["n_questions"] == len(pool)
    empty = title_diagnostics([])
    assert empty["n_titles"] == 0 and empty["questions_per_title"]["max"] == 0


def test_invalid_sampling_settings():
    with pytest.raises(ValueError):
        ViQuADLongBuilder(word_counter, max_questions=0)
    with pytest.raises(ValueError):
        ViQuADLongBuilder(word_counter, sample_allocation="random")
