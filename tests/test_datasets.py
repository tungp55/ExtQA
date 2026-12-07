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


# --------------------------------------------------------------------------- #
# Real on-disk layouts (as packaged in the data.tar files on Drive)
# --------------------------------------------------------------------------- #


def vlogqa_article(index, n_questions=2):
    """VlogQA style: no title, no question ids, answers with answer_start."""
    context = f"Video {index} nói về món ăn số {index}. Nguyên liệu chính là thịt bò."
    qas = []
    for _ in range(n_questions):
        qas.append(
            {
                "question": f"Nguyên liệu chính của video {index} là gì?",
                "answers": [{"text": "thịt bò", "answer_start": context.index("thịt bò")}],
            }
        )
    return {"paragraphs": [{"context": context, "qas": qas}]}


def test_vlogqa_top_level_list_without_ids_and_decoy_file(tmp_path):
    folder = tmp_path / "vlogqa-v1"
    folder.mkdir()
    for split, n_articles in (("train", 5), ("dev", 2), ("test", 3)):
        articles = [vlogqa_article(i) for i in range(n_articles)]
        (folder / f"{split}.json").write_text(
            json.dumps(articles, ensure_ascii=False), encoding="utf-8"
        )
    # all-v1-0.json holds every split together; it must never be read as a split
    everything = [vlogqa_article(i) for i in range(100, 130)]
    (folder / "all-v1-0.json").write_text(
        json.dumps(everything, ensure_ascii=False), encoding="utf-8"
    )
    (folder / "README.md").write_text("docs")

    for split, n_questions in (("train", 10), ("dev", 4), ("test", 6)):
        examples = load_examples(DataSourceConfig("vlogqa-v1", split), tmp_path)
        assert len(examples) == n_questions
        assert len({e.id for e in examples}) == n_questions  # ids were generated and are unique
        assert all(not e.is_impossible and e.answers[0].text == "thịt bò" for e in examples)
        assert max(int(e.context.split()[1]) for e in examples) < 100  # nothing from all-v1-0.json


def test_parse_accepts_list_and_data_dict_with_the_same_result():
    articles = [make_article("A"), make_article("B")]
    from_dict = parse_squad_json({"version": "1.1", "data": articles}, "x")
    from_list = parse_squad_json(articles, "x")
    assert from_dict == from_list and len(from_list) == 8
    with pytest.raises(ValueError, match="list of articles"):
        parse_squad_json({"no": "data"}, "x")


def test_missing_ids_are_generated_and_duplicate_ids_are_made_unique(caplog):
    paragraph = {
        "context": "Hà Nội là thủ đô.",
        "qas": [
            {"question": "Gì?", "answers": [{"text": "Hà Nội", "answer_start": 0}]},
            {"id": "same", "question": "Ai?", "answers": [{"text": "Hà Nội", "answer_start": 0}]},
        ],
    }
    generated = parse_squad_json([{"paragraphs": [paragraph]}], "vlogqa-v1:train")
    assert generated[0].id == "vlogqa-v1:train-a0-p0-q0"
    assert generated[1].id == "same"

    duplicated = [
        {"paragraphs": [{"context": "c", "qas": [{"id": "1", "question": "q", "answers": []}]}]},
        {"paragraphs": [{"context": "c", "qas": [{"id": "1", "question": "q", "answers": []}]}]},
    ]
    with caplog.at_level("WARNING"):
        examples = parse_squad_json(duplicated, "dup")
    assert [e.id for e in examples] == ["a0-p0-q0-1", "a1-p0-q0-1"]
    assert "duplicated" in caplog.text


def test_viquad2_discovery_ignores_other_files_in_the_tar(tmp_path):
    root = tmp_path / "viquad2-v1"
    write_viquad_parquet(tmp_path, "train", ["a", "b", "c", "d"])
    write_viquad_parquet(tmp_path, "validation", ["x"])
    write_viquad_parquet(tmp_path, "test", ["unlabelled"])  # official test parquet: never used
    for decoy in ("README.md", ".gitattributes", "process_viquad.py"):
        (root / decoy).write_text("# not data")

    test = load_examples(DataSourceConfig("viquad2-v1", "test"), tmp_path)
    assert {e.title for e in test} == {"x"}  # validation parquet, not the test parquet
    official = load_examples(
        DataSourceConfig("viquad2-v1", "dev", options={"dev_fraction": 0.3}), tmp_path
    )
    assert official and "x" not in {e.title for e in official}


def test_expected_counts_warn_on_mismatch_and_stay_silent_on_match(tmp_path, caplog):
    from extqa.data.datasets import ExpectedCounts, VlogQALoader, check_expected_counts

    folder = tmp_path / "vlogqa-v1"
    folder.mkdir()
    articles = [vlogqa_article(i) for i in range(3)]  # 3 articles, 6 questions
    (folder / "train.json").write_text(json.dumps(articles, ensure_ascii=False), encoding="utf-8")

    # documented sizes of the real VlogQA train (950 / 8386) do not match this toy file: warn, do not fail
    with caplog.at_level("WARNING"):
        examples = VlogQALoader(folder).load("train")
    assert len(examples) == 6
    assert "unexpected size" in caplog.text and "articles: expected 950, found 3" in caplog.text
    assert "questions: expected 8386, found 6" in caplog.text

    class ToyVlogQA(VlogQALoader):
        expected_counts = {"train": ExpectedCounts(articles=3, questions=6)}

    caplog.clear()
    with caplog.at_level("WARNING"):
        ToyVlogQA(folder).load("train")
    assert "unexpected size" not in caplog.text

    assert check_expected_counts("x", {"questions": 5}, None) == []
    assert check_expected_counts("x", {"questions": 5}, ExpectedCounts(questions=5)) == []
    assert (
        len(check_expected_counts("x", {"questions": 4}, ExpectedCounts(questions=5, titles=1)))
        == 2
    )


def test_documented_dataset_sizes_are_registered():
    from extqa.data.datasets import MLQAViLoader, ViQuAD2Loader, VlogQALoader, XQuADViLoader

    assert VlogQALoader.expected_counts["train"].questions == 8386
    assert VlogQALoader.expected_counts["dev"].articles == 120
    assert VlogQALoader.expected_counts["test"].questions == 1062
    assert XQuADViLoader.expected_counts["test"].questions == 1190
    assert MLQAViLoader.expected_counts["dev"].articles == 228
    assert MLQAViLoader.expected_counts["test"].questions == 5495
    assert ViQuAD2Loader.expected_counts["validation"].questions == 3814
    assert ViQuAD2Loader.expected_counts["validation"].impossible == 1161
    assert ViQuAD2Loader.expected_counts["train"].titles == 138


def test_viquad2_size_check_warns_on_the_synthetic_fixture(tmp_path, caplog):
    write_viquad_parquet(tmp_path, "validation", ["a", "b"])
    with caplog.at_level("WARNING"):
        load_examples(DataSourceConfig("viquad2-v1", "test"), tmp_path)
    assert "unexpected size" in caplog.text and "questions: expected 3814, found 6" in caplog.text


def test_same_id_reused_inside_one_paragraph_is_made_unique(caplog):
    """VlogQA: one paragraph per article, and several of its questions share one id."""
    context = "Kho cá ở lửa nhỏ nhất. Cá kho để được 23 ngày."
    shared = "uit_01__iRpYCRtl9BY_1_1"

    def qa(question, text, identifier=shared):
        return {
            "id": identifier,
            "question": question,
            "answers": [{"text": text, "answer_start": context.index(text)}],
        }

    article = {
        "paragraphs": [
            {
                "context": context,
                "qas": [
                    qa("Mức lửa nào?", "nhỏ nhất"),
                    qa("Cá để được bao lâu?", "23 ngày", identifier="uit_01__iRpYCRtl9BY_1_2"),
                    qa("Còn gì nữa?", "23 ngày"),
                ],
            }
        ]
    }
    with caplog.at_level("WARNING"):
        examples = parse_squad_json([article, {"paragraphs": []}], "vlogqa-v1:dev")

    ids = [example.id for example in examples]
    assert len(set(ids)) == 3
    assert ids == [
        "a0-p0-q0-uit_01__iRpYCRtl9BY_1_1",
        "a0-p0-q1-uit_01__iRpYCRtl9BY_1_2",
        "a0-p0-q2-uit_01__iRpYCRtl9BY_1_1",
    ]
    assert [e.extra["original_id"] for e in examples] == [shared, "uit_01__iRpYCRtl9BY_1_2", shared]
    assert [e.extra["qa_index"] for e in examples] == [0, 1, 2]
    assert "duplicated" in caplog.text
    # the answers still belong to their own question
    assert examples[0].answers[0].text == "nhỏ nhất" and examples[2].answers[0].text == "23 ngày"


def test_unique_ids_are_left_untouched():
    examples = parse_squad_json([make_article("A")], "x")
    assert [e.id for e in examples] == ["A-0-0", "A-0-1", "A-1-0", "A-1-1"]
    assert examples[0].extra["original_id"] == "A-0-0"


def test_ids_stay_unique_through_the_real_loader(tmp_path):
    folder = tmp_path / "vlogqa-v1"
    folder.mkdir()
    paragraph = {
        "context": "Nguyên liệu là thịt bò.",
        "qas": [
            {
                "id": "dup",
                "question": f"Câu {i}?",
                "answers": [{"text": "thịt bò", "answer_start": 14}],
            }
            for i in range(4)
        ],
    }
    (folder / "dev.json").write_text(
        json.dumps([{"paragraphs": [paragraph]}] * 3), encoding="utf-8"
    )
    examples = load_examples(DataSourceConfig("vlogqa-v1", "dev"), tmp_path)
    assert len(examples) == 12 and len({e.id for e in examples}) == 12
