#!/usr/bin/env python
"""Web demo (Gradio): paste or upload a document, ask a question, see the answer and its source.

Example
-------
    pip install gradio
    python scripts/demo.py --ckpt export/xlmr_base --device auto
Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from extqa.inference.bundle import load_bundle
from extqa.inference.service import STRATEGIES, QAService
from extqa.utils.runtime import setup_console_logging

SAMPLE_CONTEXT = (
    "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam, nằm bên bờ sông Hồng. "
    "Thành phố Hồ Chí Minh là thành phố lớn nhất cả nước với dân số hơn tám triệu người. "
    "Vịnh Hạ Long được UNESCO công nhận là di sản thiên nhiên thế giới vào năm 1994. "
    "Nguyễn Du là tác giả của Truyện Kiều, một kiệt tác của văn học Việt Nam."
)
SAMPLE_QUESTION = "Vịnh Hạ Long được UNESCO công nhận vào năm nào?"


def build_interface(service: QAService):
    """Create the Gradio Blocks app around a :class:`QAService`."""
    import gradio as gr

    def answer(question, context_text, context_file, strategy, max_length, stride, top_k):
        context = (
            Path(context_file).read_text(encoding="utf-8") if context_file else (context_text or "")
        )
        if not question.strip() or not context.strip():
            return "Hãy nhập câu hỏi và văn bản.", [], ""

        result = service.answer(
            question,
            context,
            strategy=strategy,
            max_length=int(max_length) if max_length else None,
            stride=int(stride) if stride is not None else None,
            top_k=int(top_k),
        )
        answer_text = result.text or "(không tìm thấy câu trả lời trong văn bản)"

        snippet = result.source_snippet
        start, end = result.snippet_answer_start, result.snippet_answer_end
        highlighted = (
            [(snippet[:start], None), (snippet[start:end], "đáp án"), (snippet[end:], None)]
            if snippet
            else []
        )

        details = (
            f"Chiến lược: **{result.strategy}** | đọc **{result.windows_read}/{result.windows_total}** cửa sổ | "
            f"**{result.latency_ms:.0f} ms** | điểm span {result.score:.2f} | ký tự {result.char_start}-{result.char_end}"
        )
        return answer_text, highlighted, details

    meta = service.bundle.meta
    with gr.Blocks(title="Hỏi đáp trích xuất tiếng Việt") as demo:
        gr.Markdown(
            f"## Hỏi đáp trích xuất tiếng Việt\nMô hình: `{meta.base_model}` | thiết bị: `{service.bundle.device}`"
        )
        with gr.Row():
            with gr.Column():
                question = gr.Textbox(label="Câu hỏi", value=SAMPLE_QUESTION)
                context_text = gr.Textbox(label="Văn bản", value=SAMPLE_CONTEXT, lines=10)
                context_file = gr.File(
                    label="...hoặc tải lên tệp .txt", file_types=[".txt"], type="filepath"
                )
                strategy = gr.Dropdown(
                    sorted(STRATEGIES), value="sliding_window", label="Chiến lược xử lý văn bản dài"
                )
                with gr.Accordion("Tham số cửa sổ", open=False):
                    max_length = gr.Number(
                        value=meta.max_length, label="max_length (token)", precision=0
                    )
                    stride = gr.Number(
                        value=meta.stride, label="stride / overlap (token)", precision=0
                    )
                    top_k = gr.Slider(1, 10, value=3, step=1, label="top-k (chỉ cho bm25_top_k)")
                run = gr.Button("Trả lời", variant="primary")
            with gr.Column():
                answer_box = gr.Textbox(label="Câu trả lời", lines=2)
                source_box = gr.HighlightedText(
                    label="Đoạn nguồn", combine_adjacent=True, show_legend=False
                )
                info_box = gr.Markdown()

        inputs = [question, context_text, context_file, strategy, max_length, stride, top_k]
        run.click(answer, inputs, [answer_box, source_box, info_box])
        question.submit(answer, inputs, [answer_box, source_box, info_box])
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="exported bundle folder")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public gradio link")
    args = parser.parse_args()

    setup_console_logging()
    try:
        import gradio  # noqa: F401
    except ImportError:
        sys.exit("The demo needs gradio: pip install gradio")

    service = QAService(load_bundle(args.ckpt, device=args.device))
    build_interface(service).launch(server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
