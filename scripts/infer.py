#!/usr/bin/env python
"""Answer a question about a document with a trained checkpoint (laptop GPU or CPU).

Examples
--------
    python scripts/infer.py --ckpt export/xlmr_base --question "Thủ đô của Việt Nam là gì?" \
        --context-file document.txt --strategy sliding_window
    python scripts/infer.py --ckpt export/xlmr_base --question "..." --context "văn bản ngắn ..." --strategy truncation

Strategies: truncation | sliding_window | bm25_top_k | full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from extqa.inference.bundle import load_bundle
from extqa.inference.service import STRATEGIES, QAService
from extqa.utils.runtime import setup_console_logging


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="exported bundle folder")
    parser.add_argument("--question", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--context-file", type=Path, help="UTF-8 text file with the document")
    source.add_argument("--context", help="the document text")
    parser.add_argument("--strategy", default="sliding_window", choices=sorted(STRATEGIES))
    parser.add_argument(
        "--max-length", type=int, help="window size in tokens (default: value used in training)"
    )
    parser.add_argument(
        "--stride", type=int, help="overlap between windows in tokens (default: training value)"
    )
    parser.add_argument("--top-k", type=int, default=3, help="windows read by bm25_top_k")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--no-null", action="store_true", help="never answer 'no answer'")
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()

    setup_console_logging()
    context = (
        args.context if args.context is not None else args.context_file.read_text(encoding="utf-8")
    )

    service = QAService(load_bundle(args.ckpt, device=args.device))
    # One throw-away call so the reported latency is not dominated by CUDA start-up.
    service.answer(args.question, context[:500] or ".", strategy="truncation")
    result = service.answer(
        args.question,
        context,
        strategy=args.strategy,
        max_length=args.max_length,
        stride=args.stride,
        top_k=args.top_k,
        use_null_threshold=not args.no_null,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "answer": result.text,
                    "abstained": result.abstained,
                    "score": result.score,
                    "char_start": result.char_start,
                    "char_end": result.char_end,
                    "source": result.source_snippet,
                    "windows_read": result.windows_read,
                    "windows_total": result.windows_total,
                    "latency_ms": result.latency_ms,
                    "strategy": result.strategy,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"Câu hỏi : {args.question}")
    print(
        f"Trả lời : {result.text if result.text else '(không tìm thấy câu trả lời trong văn bản)'}"
    )
    if result.best_text:
        print(f"Vị trí  : ký tự {result.char_start}-{result.char_end} | điểm {result.score:.2f}")
        print(f"Đoạn nguồn: ...{result.source_snippet}...")
    print(
        f"Chiến lược: {result.strategy} | đọc {result.windows_read}/{result.windows_total} cửa sổ | {result.latency_ms:.0f} ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
