"""Dataset loaders: every source is normalised to one record type, :class:`QAExample`.

Supported sources (all already stored on Drive and extracted to the VM disk):

========================  =====================================================
``viquad2-v1``            Hugging Face parquet files (``train`` / ``validation``).
                          ``train`` is carved into train + dev *by article title*;
                          the official validation split is our ``test`` split.
``vlogqa-v1``             SQuAD-v1 style ``{train,dev,test}.json``.
``xquad-vi-v1``           ``xquad.vi.json`` (test only).
``mlqa-vi-v1``            ``dev-/test-context-vi-question-vi.json``.
``jsonl``                 Our own format (used for the generated ViQuAD-Long).
========================  =====================================================
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, NamedTuple

from extqa.config import DataSourceConfig
from extqa.data.splits import ALLOCATIONS, split_by_group, stratified_sample_units

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Internal record type
# --------------------------------------------------------------------------- #


class Answer(NamedTuple):
    """A gold answer: its text and the character offset where it starts in the context."""

    text: str
    start: int

    @property
    def end(self) -> int:
        """Exclusive character end offset."""
        return self.start + len(self.text)


@dataclass
class QAExample:
    """One question about one context, independent of the source dataset."""

    id: str
    title: str
    context: str
    question: str
    answers: list[Answer] = field(default_factory=list)
    is_impossible: bool = False
    extra: dict[str, Any] = field(default_factory=dict)  # free-form metadata

    @property
    def answer_texts(self) -> list[str]:
        return [answer.text for answer in self.answers]

    @property
    def question_key(self) -> str:
        """Id of the underlying question: ViQuAD-Long variants share their ``source_id``."""
        return str(self.extra.get("source_id") or self.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "context": self.context,
            "question": self.question,
            "answers": [{"text": a.text, "answer_start": a.start} for a in self.answers],
            "is_impossible": self.is_impossible,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QAExample":
        answers = [Answer(a["text"], int(a["answer_start"])) for a in data.get("answers", [])]
        return cls(
            id=str(data["id"]),
            title=data.get("title", ""),
            context=data["context"],
            question=data["question"],
            answers=answers,
            is_impossible=bool(data.get("is_impossible", False)),
            extra=dict(data.get("extra", {})),
        )


# --------------------------------------------------------------------------- #
# Answer offset sanity checks
# --------------------------------------------------------------------------- #


@dataclass
class OffsetReport:
    """Result of checking that ``context[start:start+len(text)] == text``."""

    total_answers: int = 0
    exact: int = 0
    repaired: int = 0  # text found elsewhere in the context, start corrected
    unfixable: int = 0  # text not found in the context at all
    dropped_examples: int = 0

    def summary(self) -> str:
        return (
            f"answers={self.total_answers} exact={self.exact} repaired={self.repaired} "
            f"unfixable={self.unfixable} dropped_examples={self.dropped_examples}"
        )


def check_answer_offsets(example: QAExample, repair: bool = True) -> tuple[QAExample, OffsetReport]:
    """Verify (and optionally repair) the ``answer_start`` of every gold answer.

    A mismatching answer is moved to the occurrence of its text that is closest to the
    declared start. Answers whose text does not occur in the context are removed; if that
    empties an answerable example, the caller should drop the example.
    """
    report = OffsetReport(total_answers=len(example.answers))
    kept: list[Answer] = []

    for answer in example.answers:
        declared = example.context[answer.start : answer.end]
        if declared == answer.text:
            report.exact += 1
            kept.append(answer)
            continue

        if not repair:
            report.unfixable += 1
            continue

        occurrences = [m.start() for m in re.finditer(re.escape(answer.text), example.context)]
        if not occurrences:
            report.unfixable += 1
            continue

        closest = min(occurrences, key=lambda position: abs(position - answer.start))
        report.repaired += 1
        kept.append(Answer(answer.text, closest))

    fixed = QAExample(
        id=example.id,
        title=example.title,
        context=example.context,
        question=example.question,
        answers=kept,
        is_impossible=example.is_impossible,
        extra=example.extra,
    )
    return fixed, report


def repair_examples(examples: Iterable[QAExample]) -> tuple[list[QAExample], OffsetReport]:
    """Apply :func:`check_answer_offsets` to a whole split and aggregate the report."""
    total = OffsetReport()
    cleaned: list[QAExample] = []

    for example in examples:
        fixed, report = check_answer_offsets(example, repair=True)
        total.total_answers += report.total_answers
        total.exact += report.exact
        total.repaired += report.repaired
        total.unfixable += report.unfixable

        if not fixed.is_impossible and not fixed.answers:
            total.dropped_examples += 1
            continue
        cleaned.append(fixed)

    return cleaned, total


# --------------------------------------------------------------------------- #
# File discovery helpers
# --------------------------------------------------------------------------- #


def find_files(base: Path, pattern: str) -> list[Path]:
    """Find files matching ``pattern`` under ``base`` (root, one level down, then recursive).

    The exact folder layout inside ``data.tar`` is not fixed, so we look in the most likely
    places first and only fall back to a recursive search of the (small, local) dataset folder.
    """
    if not base.exists():
        raise FileNotFoundError(
            f"Dataset folder {base} does not exist. Run scripts/prepare_data_vm.sh first "
            f"or set --data-root / EXTQA_DATA_ROOT."
        )
    for search in (base.glob(pattern), base.glob(f"*/{pattern}"), base.rglob(pattern)):
        found = sorted(path for path in search if path.is_file())
        if found:
            return found

    top_level = sorted(path.name for path in base.iterdir())
    raise FileNotFoundError(f"No file matching {pattern!r} under {base}. Top level: {top_level}")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


class QADatasetLoader(ABC):
    """Reads one dataset folder and returns :class:`QAExample` lists per split."""

    splits: ClassVar[tuple[str, ...]] = ()

    def __init__(self, folder: Path, **options: Any) -> None:
        self.folder = folder
        self.options = options

    @abstractmethod
    def load(self, split: str) -> list[QAExample]:
        """Return all examples of ``split``."""

    def available_splits(self) -> tuple[str, ...]:
        """Names accepted by :meth:`load`."""
        return self.splits

    def _check_split(self, split: str) -> None:
        if split not in self.available_splits():
            raise ValueError(
                f"{type(self).__name__} has no split {split!r}; available: {self.available_splits()}"
            )


def _to_list(value: Any) -> list:
    """Normalise None / numpy array / list into a plain Python list."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def squad_articles(content: Any, dataset_name: str = "dataset") -> list[dict]:
    """The list of articles of a SQuAD-style JSON object.

    Two top-level shapes occur in our datasets: ``{"data": [article, ...]}`` (XQuAD, MLQA) and a
    bare ``[article, ...]`` list (VlogQA).
    """
    articles = content.get("data") if isinstance(content, dict) else content
    if not isinstance(articles, list):
        raise ValueError(f"{dataset_name}: expected a list of articles (top level or under 'data')")
    return articles


def parse_squad_json(content: Any, dataset_name: str) -> list[QAExample]:
    """Parse a SQuAD-v1 style JSON object defensively.

    An article is ``{"title"?, "paragraphs": [{"context", "qas": [...]}]}`` and a question is
    ``{"question", "answers": [{"text", "answer_start"}], "id"?}``. Rules:

    * A question without answers is treated as impossible.
    * Broken answers (missing text / start) are skipped.
    * A question without ``id`` gets ``<dataset>-a<article>-p<paragraph>-q<question>``.
    * Ids must be unique because evaluation maps ``id -> prediction``. VlogQA reuses an id for
      different questions of the same paragraph, so when any duplicate exists **every** id
      becomes ``a<article>-p<paragraph>-q<question>-<original id>`` (the position triple is
      unique by construction). The original id is kept in ``extra["original_id"]``.

    Raises:
        ValueError: if the ids are still not unique after this step (cannot happen unless the
            file itself is malformed beyond repair).
    """
    examples: list[QAExample] = []
    skipped_answers = 0

    for article_index, article in enumerate(squad_articles(content, dataset_name)):
        title = str(article.get("title") or f"article-{article_index}")
        for paragraph_index, paragraph in enumerate(article.get("paragraphs", [])):
            context = paragraph["context"]
            for qa_index, qa in enumerate(paragraph.get("qas", [])):
                answers: list[Answer] = []
                for raw in qa.get("answers", []) or []:
                    text, start = raw.get("text"), raw.get("answer_start")
                    if text is None or start is None:
                        skipped_answers += 1
                        continue
                    answers.append(Answer(str(text), int(start)))

                raw_id = qa.get("id")
                if raw_id is None:
                    raw_id = f"{dataset_name}-a{article_index}-p{paragraph_index}-q{qa_index}"

                is_impossible = bool(qa.get("is_impossible", len(answers) == 0))
                examples.append(
                    QAExample(
                        id=str(raw_id),
                        title=title,
                        context=context,
                        question=qa["question"],
                        answers=[] if is_impossible else answers,
                        is_impossible=is_impossible,
                        extra={
                            "article_index": article_index,
                            "paragraph_index": paragraph_index,
                            "qa_index": qa_index,
                            "original_id": str(raw_id),
                        },
                    )
                )

    if skipped_answers:
        logger.warning(
            "%s: skipped %d answers without text/answer_start", dataset_name, skipped_answers
        )

    if len({example.id for example in examples}) != len(examples):
        duplicates = len(examples) - len({example.id for example in examples})
        logger.info(
            "%s: %d question ids are duplicated; prefixing every id with its position",
            dataset_name,
            duplicates,
        )
        for example in examples:
            position = (
                f"a{example.extra['article_index']}"
                f"-p{example.extra['paragraph_index']}"
                f"-q{example.extra['qa_index']}"
            )
            example.id = f"{position}-{example.extra['original_id']}"

    distinct = len({example.id for example in examples})
    if distinct != len(examples):
        raise ValueError(
            f"{dataset_name}: ids are not unique ({distinct} distinct of {len(examples)})"
        )
    return examples


@dataclass(frozen=True)
class ExpectedCounts:
    """Known size of an official split, used as a sanity check after loading.

    A field left as ``None`` is not checked. ``articles`` counts articles of a SQuAD json file;
    ``titles`` counts distinct titles of a parquet file.
    """

    articles: int | None = None
    questions: int | None = None
    titles: int | None = None
    impossible: int | None = None


def check_expected_counts(
    label: str, actual: dict[str, int], expected: ExpectedCounts | None
) -> list[str]:
    """Warn (never fail) when a loaded split does not have the documented size.

    Returns the list of mismatch messages (empty when everything matches), which is also logged.
    """
    if expected is None:
        return []
    problems = []
    for name in ("articles", "questions", "titles", "impossible"):
        wanted = getattr(expected, name)
        if wanted is not None and actual.get(name) != wanted:
            problems.append(f"{name}: expected {wanted}, found {actual.get(name)}")
    for problem in problems:
        logger.warning(
            "%s: unexpected size (%s). Is this the intended dataset version?", label, problem
        )
    return problems


class SquadJsonLoader(QADatasetLoader):
    """Base class for datasets stored as SQuAD-style JSON files (one file per split)."""

    split_files: ClassVar[dict[str, str]] = {}  # split -> exact file name
    expected_counts: ClassVar[dict[str, ExpectedCounts]] = {}  # split -> documented size

    def available_splits(self) -> tuple[str, ...]:
        return tuple(self.split_files)

    def load(self, split: str) -> list[QAExample]:
        self._check_split(split)
        path = find_files(self.folder, self.split_files[split])[0]
        logger.info("Reading %s", path)
        with open(path, "r", encoding="utf-8") as handle:
            content = json.load(handle)
        label = f"{self.folder.name}:{split}"
        examples = parse_squad_json(content, dataset_name=label)
        actual = {"articles": len(squad_articles(content, label)), "questions": len(examples)}
        check_expected_counts(label, actual, self.expected_counts.get(split))
        return examples


class VlogQALoader(SquadJsonLoader):
    """VlogQA: long transcripts of cooking / travel videos.

    The top level of each file is a *list* of articles. The folder also holds ``all-v1-0.json``
    (all splits together); it is never read because only the exact split file names are looked up.
    """

    split_files = {"train": "train.json", "dev": "dev.json", "test": "test.json"}
    expected_counts = {
        "train": ExpectedCounts(articles=950, questions=8386),
        "dev": ExpectedCounts(articles=120, questions=999),
        "test": ExpectedCounts(articles=160, questions=1062),
    }


class XQuADViLoader(SquadJsonLoader):
    """XQuAD Vietnamese: 1190 questions, test only."""

    split_files = {"test": "xquad.vi.json"}
    expected_counts = {"test": ExpectedCounts(articles=48, questions=1190)}


class MLQAViLoader(SquadJsonLoader):
    """MLQA with Vietnamese context and Vietnamese questions."""

    split_files = {
        "dev": "dev-context-vi-question-vi.json",
        "test": "test-context-vi-question-vi.json",
    }
    expected_counts = {
        "dev": ExpectedCounts(articles=228, questions=511),
        "test": ExpectedCounts(articles=2454, questions=5495),
    }


class ViQuAD2Loader(QADatasetLoader):
    """UIT-ViQuAD 2.0 (answerable + unanswerable questions), Hugging Face parquet layout.

    * The official ``test`` parquet has no answers, so it is not used.
    * ``train`` and ``dev`` are carved from the official train parquet **grouped by
      article title**, so no article appears in both (``dev_fraction``, ``seed`` options).
    * ``test`` is the official validation parquet.
    * ``official_train`` returns the untouched official train parquet.
    """

    splits = ("train", "dev", "test", "official_train")
    # parquet name -> documented size (the carved train / dev parts are derived from "train")
    expected_counts: ClassVar[dict[str, ExpectedCounts]] = {
        "train": ExpectedCounts(questions=28454, titles=138, impossible=9216),
        "validation": ExpectedCounts(questions=3814, titles=19, impossible=1161),
    }

    def load(self, split: str) -> list[QAExample]:
        self._check_split(split)
        if split == "test":
            return self._read_parquet("validation")

        official_train = self._read_parquet("train")
        if split == "official_train":
            return official_train

        train, dev = split_by_group(
            official_train,
            fraction=float(self.options.get("dev_fraction", 0.1)),
            seed=int(self.options.get("seed", 42)),
            key=lambda example: example.title or example.id,
        )
        return train if split == "train" else dev

    def _read_parquet(self, name: str) -> list[QAExample]:
        import pandas as pd  # local import: only needed for this dataset

        files = find_files(self.folder, f"{name}-*.parquet")
        frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
        logger.info("Read %d rows from %s", len(frame), [path.name for path in files])

        examples: list[QAExample] = []
        for row in frame.to_dict(orient="records"):
            answers_cell = row.get("answers") or {}
            texts = _to_list(answers_cell.get("text"))
            starts = _to_list(answers_cell.get("answer_start"))
            is_impossible = bool(row.get("is_impossible", len(texts) == 0))
            answers = (
                [] if is_impossible else [Answer(str(t), int(s)) for t, s in zip(texts, starts)]
            )

            examples.append(
                QAExample(
                    id=str(row["id"]),
                    title=str(row.get("title") or ""),
                    context=row["context"],
                    question=row["question"],
                    answers=answers,
                    is_impossible=is_impossible,
                    extra={"uit_id": str(row.get("uit_id", ""))},
                )
            )

        actual = {
            "questions": len(examples),
            "titles": len({example.title for example in examples}),
            "impossible": sum(example.is_impossible for example in examples),
        }
        check_expected_counts(f"{self.folder.name}:{name}", actual, self.expected_counts.get(name))
        return examples


LOADERS: dict[str, type[QADatasetLoader]] = {
    "viquad2": ViQuAD2Loader,
    "vlogqa": VlogQALoader,
    "xquad_vi": XQuADViLoader,
    "mlqa_vi": MLQAViLoader,
}


def loader_key(dataset_name: str) -> str:
    """``viquad2-v1`` -> ``viquad2``; ``xquad-vi-v1`` -> ``xquad_vi``."""
    return re.sub(r"-v\d+$", "", dataset_name).replace("-", "_")


# --------------------------------------------------------------------------- #
# JSONL (our own format, used for generated benchmarks)
# --------------------------------------------------------------------------- #


def save_examples_jsonl(examples: Iterable[QAExample], path: Path) -> int:
    """Write examples as one JSON object per line. Returns the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_examples_jsonl(path: Path) -> list[QAExample]:
    """Read a file written by :func:`save_examples_jsonl`."""
    with open(path, "r", encoding="utf-8") as handle:
        return [QAExample.from_dict(json.loads(line)) for line in handle if line.strip()]


# --------------------------------------------------------------------------- #
# Entry point used by scripts
# --------------------------------------------------------------------------- #


def load_examples(
    source: DataSourceConfig, data_root: Path, repair_offsets: bool = True
) -> list[QAExample]:
    """Load one configured data source.

    Applies, in order: offset check/repair, ``answerable_only``, ``max_questions`` (stratified
    by title, whole questions with all their variants) and ``max_examples`` (first N rows).
    """
    if source.dataset == "jsonl":
        if not source.path:
            raise ValueError("dataset 'jsonl' needs a 'path'")
        path = Path(source.path)
        examples = load_examples_jsonl(path if path.is_absolute() else data_root / path)
    else:
        key = loader_key(source.dataset)
        if key not in LOADERS:
            raise ValueError(
                f"Unknown dataset {source.dataset!r}. Known: {sorted(LOADERS)} or 'jsonl'"
            )
        loader = LOADERS[key](data_root / source.dataset, **source.options)
        examples = loader.load(source.split)

    if repair_offsets:
        examples, report = repair_examples(examples)
        logger.info("%s offsets: %s", source.display_name, report.summary())

    if source.answerable_only:
        examples = [example for example in examples if not example.is_impossible]
    if source.max_questions is not None:
        if source.sample_allocation not in ALLOCATIONS:
            raise ValueError(f"sample_allocation must be one of {ALLOCATIONS}")
        examples = stratified_sample_units(
            examples,
            source.max_questions,
            seed=source.sample_seed,
            stratum_key=lambda example: example.title or "<no title>",
            unit_key=lambda example: example.question_key,
            allocation=source.sample_allocation,
        )
    if source.max_examples is not None:
        titles_before = len({example.title for example in examples})
        examples = examples[: source.max_examples]
        titles_after = len({example.title for example in examples})
        if titles_after < min(titles_before, 5):
            logger.warning(
                "%s: max_examples keeps the first %d rows, only %d of %d titles remain "
                "(use max_questions for a sample spread over titles)",
                source.display_name,
                source.max_examples,
                titles_after,
                titles_before,
            )

    logger.info("Loaded %d examples from %s", len(examples), source.display_name)
    return examples


def load_many(sources: list[DataSourceConfig], data_root: Path) -> list[QAExample]:
    """Concatenate several sources (used when training on more than one dataset)."""
    combined: list[QAExample] = []
    for source in sources:
        combined.extend(load_examples(source, data_root))
    return combined
