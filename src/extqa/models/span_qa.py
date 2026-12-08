"""Extractive QA model: a pretrained Transformer encoder plus a span-prediction head.

Architecture (identical for every backbone)::

    input_ids ──> Encoder (BERT / XLM-R / PhoBERT / ModernBERT ...) ──> H  (batch, seq, hidden)
                                                                         │
                                                         QAHead: Linear(hidden -> 2)
                                                                         │
                                           start_logits (batch, seq)   end_logits (batch, seq)

For every token ``i`` the head computes ``z_start_i = W_s . h_i + b_s`` and
``z_end_i = W_e . h_i + b_e`` (one ``Linear(hidden, 2)`` holds both ``W_s`` and ``W_e``).
The loss is the mean of two cross-entropies over the sequence positions::

    loss = ( CE(z_start, start_label) + CE(z_end, end_label) ) / 2

The label is the index of the first / last answer token, or index 0 (the CLS token) when the
window contains no answer. That CLS convention is what turns the same model into a
"no answer" detector for ViQuAD 2.0.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, LongformerConfig, LongformerModel

from extqa.models.bigbird_patch import patch_bigbird_block_sparse, switch_attention_type

logger = logging.getLogger(__name__)

MASK_VALUE = -1.0e9  # logits of padding tokens: they can never win the softmax
WEIGHTS_FILE = "model.safetensors"
MODEL_META_FILE = "extqa_model.json"

# Model families whose HF class accepts ``add_pooling_layer`` (we do not need the pooler).
_MODELS_WITH_POOLER = {"bert", "roberta", "xlm-roberta", "longformer", "camembert", "big_bird"}
# RoBERTa-style models reserve two position ids for padding, so usable length is 2 smaller.
# (BigBird numbers its positions from 0, so all ``max_position_embeddings`` are usable.)
_PADDING_OFFSET_MODELS = {"roberta", "xlm-roberta", "longformer", "camembert"}


def _is_longformer_in_disguise(config: Any) -> bool:
    """True for Longformer checkpoints published with an ``xlm-roberta`` config.

    ``markussagen/xlm-roberta-longformer-base-4096`` was converted with the original Longformer
    scripts: its ``config.json`` says ``model_type: xlm-roberta`` (so ``AutoModel`` would build a
    plain *dense* XLM-R with 4098 positions) but it carries ``attention_window`` and the
    ``*_global`` projections of Longformer attention, stored under the prefix ``roberta.``.
    """
    return (
        config.model_type != "longformer" and getattr(config, "attention_window", None) is not None
    )


def _checkpoint_state_dict(name_or_path: str) -> dict[str, torch.Tensor]:
    """Load ``model.safetensors`` or ``pytorch_model.bin`` from a local folder or the Hub."""
    folder = Path(name_or_path)
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if folder.is_dir():
            path = folder / filename
            if not path.exists():
                continue
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError

            try:
                path = Path(hf_hub_download(name_or_path, filename))
            except EntryNotFoundError:
                continue
        if filename.endswith(".safetensors"):
            return load_file(str(path))
        return torch.load(path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No model.safetensors / pytorch_model.bin found for {name_or_path}")


def load_longformer_encoder(name_or_path: str) -> nn.Module:
    """Build a real ``LongformerModel`` and fill it from a "Longformer in disguise" checkpoint.

    The checkpoint keys start with ``roberta.`` (and include an ``lm_head``); both are
    removed. Any weight that stays un-initialised raises an error instead of being silently
    random.
    """
    source = AutoConfig.from_pretrained(name_or_path).to_dict()
    source.pop("model_type", None)
    source.pop("architectures", None)
    config = LongformerConfig.from_dict(source)
    encoder = LongformerModel(config, add_pooling_layer=False)

    state: dict[str, torch.Tensor] = {}
    for key, tensor in _checkpoint_state_dict(name_or_path).items():
        if key.startswith("lm_head.") or ".pooler." in key or key.startswith("pooler."):
            continue
        if key.endswith("position_ids"):
            continue  # re-creatable buffer; not every transformers version keeps it in the state dict
        for prefix in ("roberta.", "longformer."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        state[key] = tensor

    missing, unexpected = encoder.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(
            f"Longformer checkpoint does not match: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    logger.info(
        "Loaded Longformer encoder from %s (attention window %s)",
        name_or_path,
        config.attention_window[0],
    )
    return encoder


@dataclass
class QAOutput:
    """What :meth:`SpanQAModel.forward` returns."""

    start_logits: torch.Tensor  # (batch, seq)
    end_logits: torch.Tensor  # (batch, seq)
    loss: torch.Tensor | None = None


class QAHead(nn.Module):
    """Linear layer that turns every token vector into a (start, end) score pair."""

    def __init__(self, hidden_size: int, dropout: float = 0.1, init_std: float = 0.02) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_size, 2)
        nn.init.normal_(self.projection.weight, std=init_std)
        nn.init.zeros_(self.projection.bias)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(batch, seq, hidden)`` -> two tensors of shape ``(batch, seq)``."""
        logits = self.projection(self.dropout(hidden_states))  # (batch, seq, 2)
        start_logits, end_logits = logits.unbind(dim=-1)
        return start_logits, end_logits


class SpanQAModel(nn.Module):
    """Encoder + :class:`QAHead`, with the loss and save/load logic."""

    def __init__(self, encoder: nn.Module, head_dropout: float = 0.1) -> None:
        super().__init__()
        if getattr(encoder.config, "model_type", None) == "big_bird":
            patch_bigbird_block_sparse()  # no dense n x n matrix, works under autocast (see the module)
        self.encoder = encoder
        self.head_dropout = head_dropout
        self.head = QAHead(encoder.config.hidden_size, dropout=head_dropout)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        global_attention_mask: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
    ) -> QAOutput:
        encoder_inputs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            encoder_inputs["token_type_ids"] = token_type_ids
        if global_attention_mask is not None:
            self.require_global_attention()
            encoder_inputs["global_attention_mask"] = global_attention_mask

        if self.is_bigbird:
            self._sync_bigbird_attention(input_ids.shape[1])

        hidden_states = self.encoder(**encoder_inputs).last_hidden_state
        start_logits, end_logits = self.head(hidden_states)

        # Work in fp32 from here on (softmax over long sequences is unstable in fp16) and
        # forbid padding positions.
        padding = attention_mask == 0
        start_logits = start_logits.float().masked_fill(padding, MASK_VALUE)
        end_logits = end_logits.float().masked_fill(padding, MASK_VALUE)

        loss = None
        if start_positions is not None and end_positions is not None:
            loss = self.span_loss(start_logits, end_logits, start_positions, end_positions)
        return QAOutput(start_logits=start_logits, end_logits=end_logits, loss=loss)

    @staticmethod
    def span_loss(
        start_logits: torch.Tensor,
        end_logits: torch.Tensor,
        start_positions: torch.Tensor,
        end_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Average of the start and end cross-entropy (softmax over the sequence axis)."""
        start_loss = F.cross_entropy(start_logits, start_positions)
        end_loss = F.cross_entropy(end_logits, end_positions)
        return (start_loss + end_loss) / 2

    # ------------------------------------------------------------------ properties

    @property
    def max_sequence_length(self) -> int:
        """Longest input the encoder accepts (position embeddings minus padding offset)."""
        config = self.encoder.config
        offset = 2 if config.model_type in _PADDING_OFFSET_MODELS else 0
        return int(config.max_position_embeddings) - offset

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    # ------------------------------------------------------------------ sparse-attention encoders

    @property
    def is_longformer(self) -> bool:
        return self.encoder.config.model_type == "longformer"

    @property
    def is_bigbird(self) -> bool:
        return self.encoder.config.model_type == "big_bird"

    @property
    def length_multiple(self) -> int:
        """Inputs must have a length that is a multiple of this number.

        Longformer slides a window of ``attention_window`` tokens in chunks, so its input length has
        to be a multiple of the (largest) window; BigBird's block-sparse attention needs a multiple
        of ``block_size``. Both Hugging Face models pad internally when it is not, but then log a
        warning and add a copy of every batch, so the collator (:class:`extqa.data.features.QACollator`)
        pads to this multiple instead. Dense encoders return ``1``.
        """
        config = self.encoder.config
        if self.is_longformer:
            window = config.attention_window
            return int(max(window) if isinstance(window, (list, tuple)) else window)
        if self.is_bigbird:
            return int(config.block_size)
        return 1

    def require_global_attention(self) -> None:
        """Raise unless the encoder understands ``global_attention_mask`` (Longformer only)."""
        if not self.is_longformer:
            raise ValueError(
                f"global attention (model.global_attention_on_question) needs a Longformer encoder, "
                f"not {self.encoder.config.model_type!r}"
            )

    def _sync_bigbird_attention(self, seq_length: int) -> None:
        """Pick block-sparse or dense attention for *this* input length, and switch back later.

        BigBird cannot run block-sparse attention on inputs of at most
        ``(5 + 2 * num_random_blocks) * block_size`` tokens (704 for ``google/bigbird-roberta-base``),
        so Hugging Face silently changes the whole model to ``original_full`` when it sees such an
        input and **never changes it back**: one short window would turn every later 4096-token
        window into dense attention. Here the choice is made per call from the (padded) length.
        Short windows (for example the 512-token windows of a sliding-window baseline) therefore
        use dense attention and long ones use block-sparse attention, in any order.
        """
        config = self.encoder.config
        if config.attention_type != "block_sparse":
            return  # the user asked for dense attention everywhere
        threshold = (5 + 2 * config.num_random_blocks) * config.block_size
        wanted = "block_sparse" if seq_length > threshold else "original_full"
        switch_attention_type(self.encoder, wanted)  # no-op when it is already the wanted type

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_pretrained_encoder(
        cls,
        name_or_path: str,
        head_dropout: float = 0.1,
        attn_implementation: str | None = None,
    ) -> "SpanQAModel":
        """Download (or read from cache) a pretrained encoder and attach a fresh QA head."""
        config = AutoConfig.from_pretrained(name_or_path)
        if _is_longformer_in_disguise(config):
            return cls(load_longformer_encoder(name_or_path), head_dropout=head_dropout)

        kwargs: dict[str, Any] = {}
        if config.model_type in _MODELS_WITH_POOLER:
            kwargs["add_pooling_layer"] = False
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        encoder = AutoModel.from_pretrained(name_or_path, **kwargs)
        return cls(encoder, head_dropout=head_dropout)

    @classmethod
    def from_encoder_config(cls, config: Any, head_dropout: float = 0.1) -> "SpanQAModel":
        """Randomly initialised encoder from a config (tests, or before loading weights)."""
        kwargs: dict[str, Any] = {}
        if config.model_type in _MODELS_WITH_POOLER:
            kwargs["add_pooling_layer"] = False
        return cls(AutoModel.from_config(config, **kwargs), head_dropout=head_dropout)

    # ------------------------------------------------------------------ save / load

    def save_pretrained(self, directory: Path, dtype: torch.dtype | None = None) -> None:
        """Write ``config.json`` + ``model.safetensors`` (+ a small meta file).

        Args:
            directory: Target folder (created if needed).
            dtype: Cast floating-point weights before saving (``torch.float16`` for the
                compact export used on the laptop).
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(str(directory))
        if dtype is not None:
            self._stamp_dtype(directory / "config.json", dtype)

        state: dict[str, torch.Tensor] = {}
        for key, value in self.state_dict().items():
            tensor = value.detach().cpu()
            if dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype)
            state[key] = tensor.clone().contiguous()  # clone: safetensors rejects shared storage

        temporary = directory / (WEIGHTS_FILE + ".tmp")
        save_file(state, str(temporary))
        temporary.replace(directory / WEIGHTS_FILE)  # atomic: a crash never leaves a broken file

        meta = {
            "class": "SpanQAModel",
            "head_dropout": self.head_dropout,
            "dtype": str(dtype or "float32"),
        }
        (directory / MODEL_META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @staticmethod
    def _stamp_dtype(config_path: Path, dtype: torch.dtype) -> None:
        """Record the saved precision in ``config.json`` (``float16`` for the fp16 export).

        The encoder config says ``float32`` because the live model is fp32; without this the
        exported ``config.json`` would misdescribe the weights. Both key spellings are written
        (``torch_dtype`` in transformers 4, ``dtype`` in transformers 5).
        """
        name = str(dtype).replace("torch.", "")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["torch_dtype"] = name
        config["dtype"] = name
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, directory: Path, map_location: str = "cpu") -> "SpanQAModel":
        """Rebuild the architecture from ``config.json`` and load ``model.safetensors``.

        No download is needed: the encoder is created from its saved config, then filled with
        the saved weights (fp16 weights are converted to fp32 parameters).
        """
        directory = Path(directory)
        config = AutoConfig.from_pretrained(str(directory))
        meta_path = directory / MODEL_META_FILE
        head_dropout = (
            json.loads(meta_path.read_text())["head_dropout"] if meta_path.exists() else 0.1
        )

        model = cls.from_encoder_config(config, head_dropout=head_dropout)
        model = model.float()  # an fp16 config may have created fp16 parameters; work in fp32
        state = load_file(str(directory / WEIGHTS_FILE), device=map_location)
        missing, unexpected = model.load_state_dict(state, strict=False)
        # position_ids is a re-creatable buffer that some transformers versions do not persist.
        missing = [key for key in missing if not key.endswith("position_ids")]
        unexpected = [key for key in unexpected if not key.endswith("position_ids")]
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint mismatch. missing={missing[:5]} unexpected={unexpected[:5]}"
            )
        return model
