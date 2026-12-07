"""A *bundle* is a folder with everything needed to run a trained model anywhere.

::

    <bundle>/
        config.json            encoder architecture (Hugging Face config)
        model.safetensors      encoder + QA head weights (fp32 for checkpoints, fp16 for export)
        extqa_model.json       head dropout / dtype
        tokenizer files        (tokenizer.json / sentencepiece.model / vocab.txt + bpe.codes ...)
        extqa_meta.json        how to tokenise and decode: window size, stride, no-answer threshold

The same layout is used for ``checkpoints/best`` during training and for the fp16 ``export``
copied to the laptop, so ``scripts/infer.py`` and ``scripts/demo.py`` load either one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from extqa.data.window_encoder import WindowEncoder, load_window_encoder
from extqa.models.span_qa import SpanQAModel
from extqa.utils.runtime import select_device

META_FILE = "extqa_meta.json"


@dataclass
class BundleMeta:
    """Inference-time settings stored next to the weights."""

    encoder: dict[str, Any]  # description of the window encoder (type, name, segmenter, ...)
    base_model: str = ""
    max_length: int = 512
    stride: int = 128
    max_answer_length: int = 64
    n_best: int = 20
    use_no_answer: bool = False  # trained with CLS as the "no answer" target
    null_threshold: float | None = None  # tuned on dev; answer only if null_diff <= threshold
    global_attention_on_question: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)  # dev metrics of this checkpoint

    def save(self, directory: Path) -> None:
        (Path(directory) / META_FILE).write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "BundleMeta":
        data = json.loads((Path(directory) / META_FILE).read_text(encoding="utf-8"))
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class Bundle:
    """A loaded model with its tokenizer wrapper and settings."""

    model: SpanQAModel
    encoder: WindowEncoder
    meta: BundleMeta
    device: torch.device
    autocast_dtype: torch.dtype | None = None  # set when the weights are still fp32 on a GPU


def save_bundle(
    model: SpanQAModel,
    encoder: WindowEncoder,
    meta: BundleMeta,
    directory: Path,
    dtype: torch.dtype | None = None,
) -> None:
    """Write model, tokenizer and metadata into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, dtype=dtype)
    encoder.save(directory)
    meta.save(directory)


def load_bundle(directory: str | Path, device: str = "auto", half_on_gpu: bool = True) -> Bundle:
    """Load a bundle for inference.

    On a CUDA device the weights are converted to fp16 (smaller and faster on an RTX 4060);
    on CPU they stay fp32. ``device`` is ``auto``, ``cpu``, ``cuda`` ...
    """
    directory = Path(directory)
    meta = BundleMeta.load(directory)
    encoder = load_window_encoder(directory, meta.encoder)

    model = SpanQAModel.from_pretrained(directory)
    torch_device = select_device(device)
    if torch_device.type == "cuda" and half_on_gpu:
        model = model.half()
    model = model.to(torch_device).eval()

    return Bundle(model=model, encoder=encoder, meta=meta, device=torch_device, autocast_dtype=None)
