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
from transformers import AutoConfig, AutoModel

logger = logging.getLogger(__name__)

MASK_VALUE = -1.0e9  # logits of padding tokens: they can never win the softmax
WEIGHTS_FILE = "model.safetensors"
MODEL_META_FILE = "extqa_model.json"

# Model families whose HF class accepts ``add_pooling_layer`` (we do not need the pooler).
_MODELS_WITH_POOLER = {"bert", "roberta", "xlm-roberta", "longformer", "camembert"}
# RoBERTa-style models reserve two position ids for padding, so usable length is 2 smaller.
_PADDING_OFFSET_MODELS = {"roberta", "xlm-roberta", "longformer", "camembert"}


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
            encoder_inputs["global_attention_mask"] = global_attention_mask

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
