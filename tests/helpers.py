"""Helpers that write tiny datasets in the same formats as the real ones."""

import json

import pandas as pd


def squad_json(path, articles):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": "1.1", "data": articles}, ensure_ascii=False), encoding="utf-8"
    )


def make_article(title, n_paragraphs=2, n_questions=2):
    paragraphs = []
    for p in range(n_paragraphs):
        context = f"Đoạn {p} của bài {title}. Câu trả lời là từ khóa{p}."
        qas = []
        for q in range(n_questions):
            answer = f"từ khóa{p}"
            qas.append(
                {
                    "id": f"{title}-{p}-{q}",
                    "question": f"Câu trả lời của đoạn {p} là gì?",
                    "answers": [{"text": answer, "answer_start": context.index(answer)}],
                }
            )
        paragraphs.append({"context": context, "qas": qas})
    return {"title": title, "paragraphs": paragraphs}


def write_viquad_parquet(root, split, titles):
    rows = []
    for title in titles:
        for i in range(3):
            context = f"Bài {title} nói về {title}-{i}. Đáp án ở đây là ABC{i}."
            impossible = i == 2
            answer = f"ABC{i}"
            rows.append(
                {
                    "id": f"{split}-{title}-{i}",
                    "uit_id": f"u-{title}-{i}",
                    "title": title,
                    "context": context,
                    "question": f"Đáp án của {title} là gì?",
                    "answers": {
                        "text": [] if impossible else [answer],
                        "answer_start": [] if impossible else [context.index(answer)],
                    },
                    "is_impossible": impossible,
                    "plausible_answers": {"text": [], "answer_start": []},
                }
            )
    folder = root / "viquad2-v1" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(folder / f"{split}-00000-of-00001.parquet")
