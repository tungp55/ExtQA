"""Loaders for the four dataset formats, using tiny synthetic fixtures on disk."""

import json  # noqa: F401

import pytest

from extqa.config import DataSourceConfig
from extqa.data.datasets import (
    Answer,
    QAExample,
    check_answer_offsets,
    find_files,
    load_examples,
    load_examples_jsonl,
    loader_key,
    parse_squad_json,
    repair_examples,
    save_examples_jsonl,
)
from extqa.data.splits import split_by_group
from tests.helpers import make_article, squad_json, write_viquad_parquet


def test_loader_key_normalisation():
    assert loader_key("viquad2-v1") == "viquad2"
    assert loader_key("xquad-vi-v1") == "xquad_vi"
    assert loader_key("mlqa-vi-v1") == "mlqa_vi"


def test_viquad2_splits_are_grouped_by_title(tmp_path):
    titles = [f"bài{i}" for i in range(20)]
    write_viquad_parquet(tmp_path, "train", titles)
    write_viquad_parquet(tmp_path, "validation", ["kiểm tra-1", "kiểm tra-2"])

    options = {"dev_fraction": 0.25, "seed": 7}
    train = load_examples(DataSourceConfig("viquad2-v1", "train", options=options), tmp_path)
    dev = load_examples(DataSourceConfig("viquad2-v1", "dev", options=options), tmp_path)
    test = load_examples(DataSourceConfig("viquad2-v1", "test"), tmp_path)

    assert {e.title for e in train}.isdisjoint({e.title for e in dev})  # no article overlap
    assert len(train) + len(dev) == 60
    assert 0.2 * 60 <= len(dev) <= 0.4 * 60
    assert {e.title for e in test} == {"kiểm tra-1", "kiểm tra-2"}  # official validation = our test
    assert any(e.is_impossible for e in train) and any(not e.is_impossible for e in train)
    assert all(e.answers == [] for e in train if e.is_impossible)

    # deterministic: same options, same dev set
    again = load_examples(DataSourceConfig("viquad2-v1", "dev", options=options), tmp_path)
    assert [e.id for e in again] == [e.id for e in dev]


def test_answerable_only_and_max_examples(tmp_path):
    write_viquad_parquet(tmp_path, "validation", ["a", "b"])
    answerable = load_examples(
        DataSourceConfig("viquad2-v1", "test", answerable_only=True), tmp_path
    )
    assert answerable and not any(e.is_impossible for e in answerable)
    limited = load_examples(DataSourceConfig("viquad2-v1", "test", max_examples=2), tmp_path)
    assert len(limited) == 2


@pytest.mark.parametrize(
    "dataset, split, relative_path",
    [
        ("vlogqa-v1", "train", "train.json"),
        ("vlogqa-v1", "dev", "nested/dev.json"),  # one folder level down is also found
        ("xquad-vi-v1", "test", "xquad.vi.json"),
        ("mlqa-vi-v1", "dev", "dev-context-vi-question-vi.json"),
        ("mlqa-vi-v1", "test", "test-context-vi-question-vi.json"),
    ],
)
def test_squad_style_loaders(tmp_path, dataset, split, relative_path):
    squad_json(tmp_path / dataset / relative_path, [make_article("A"), make_article("B")])
    examples = load_examples(DataSourceConfig(dataset, split), tmp_path)

    assert len(examples) == 8
    first = examples[0]
    assert first.title == "A" and not first.is_impossible
    assert first.context[first.answers[0].start : first.answers[0].end] == first.answers[0].text


def test_unknown_dataset_and_split(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_examples(DataSourceConfig("imaginary-v1", "test"), tmp_path)
    squad_json(tmp_path / "xquad-vi-v1" / "xquad.vi.json", [make_article("A")])
    with pytest.raises(ValueError, match="no split"):
        load_examples(DataSourceConfig("xquad-vi-v1", "train"), tmp_path)


def test_missing_folder_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data_vm"):
        find_files(tmp_path / "nowhere", "*.json")


def test_parse_squad_json_is_defensive():
    content = {
        "data": [
            {
                "paragraphs": [  # no article title
                    {
                        "context": "Hà Nội là thủ đô.",
                        "qas": [
                            {
                                "id": "1",
                                "question": "Gì?",
                                "answers": [{"text": "Hà Nội", "answer_start": 0}, {"text": "x"}],
                            },
                            {"id": "2", "question": "Không có đáp án?", "answers": []},
                            {"id": "3", "question": "Thiếu khóa?"},
                        ],
                    }
                ]
            }
        ]
    }
    examples = parse_squad_json(content, "test")
    assert [e.id for e in examples] == ["1", "2", "3"]
    assert examples[0].answers == [Answer("Hà Nội", 0)]  # the broken answer was skipped
    assert examples[1].is_impossible and examples[2].is_impossible
    assert examples[0].title.startswith("article-")
    assert parse_squad_json(content["data"], "bare list")  # bare list of articles also works


def test_offset_check_and_repair():
    context = "Hà Nội là thủ đô. Hà Nội đông dân."
    ok = QAExample("1", "t", context, "q", [Answer("thủ đô", context.index("thủ đô"))])
    shifted = QAExample(
        "2", "t", context, "q", [Answer("Hà Nội", 12)]
    )  # wrong start, text occurs twice
    missing = QAExample("3", "t", context, "q", [Answer("không có", 3)])

    _, report_ok = check_answer_offsets(ok)
    assert report_ok.exact == 1

    fixed, report_shifted = check_answer_offsets(shifted)
    assert report_shifted.repaired == 1
    assert fixed.answers[0].start == 18  # the occurrence closest to the declared start (12)
    assert context[fixed.answers[0].start : fixed.answers[0].end] == "Hà Nội"

    cleaned, report = repair_examples([ok, shifted, missing])
    assert [e.id for e in cleaned] == ["1", "2"]  # unfixable answerable example is dropped
    assert report.unfixable == 1 and report.dropped_examples == 1


def test_jsonl_round_trip_keeps_extra(tmp_path):
    examples = [
        QAExample(
            "1", "t", "ngữ cảnh", "câu hỏi", [Answer("ngữ", 0)], extra={"target_tokens": 512}
        ),
        QAExample("2", "t", "ngữ cảnh", "không trả lời", [], is_impossible=True),
    ]
    path = tmp_path / "x.jsonl"
    assert save_examples_jsonl(examples, path) == 2
    assert load_examples_jsonl(path) == examples

    from_config = load_examples(DataSourceConfig("jsonl", "test", path=str(path)), tmp_path)
    assert from_config == examples


def test_split_by_group_properties():
    items = [(f"g{i % 10}", i) for i in range(100)]
    rest, held = split_by_group(items, fraction=0.2, seed=1, key=lambda item: item[0])
    assert {g for g, _ in rest}.isdisjoint({g for g, _ in held})
    assert len(rest) + len(held) == 100 and len(held) >= 20
    assert split_by_group(items, 0.2, 1, lambda item: item[0]) == (rest, held)
    assert split_by_group(items, 0.2, 2, lambda item: item[0]) != (rest, held)
    with pytest.raises(ValueError):
        split_by_group(items, 1.5, 1, lambda item: item[0])
