"""Two fixes for Hugging Face BigBird block-sparse attention (transformers 5.24 - 5.26).

``BigBirdBlockSparseAttention.bigbird_block_sparse_attention`` has two problems for our use:

1. **It always builds the full attention-probability matrix.** After the sparse computation (which
   needs only ``O(n)`` memory) the function scatters every block of weights into a dense
   ``(batch, heads, n, n)`` tensor, whether or not ``output_attentions`` is set. For a batch of 2
   windows of 4096 tokens that is 2 x 12 x 4096 x 4096 values (0.8 GB in bf16) written in every layer,
   and nobody reads it. The patch removes that tail: the returned context vectors are identical, the
   returned attention probabilities are ``None`` (we never ask for them).
2. **It breaks under ``torch.autocast`` on some devices.** The sparse core mixes tensors that autocast
   leaves in different dtypes (softmax outputs in fp32, matmul outputs in bf16) and ``scatter_``
   refuses mixed dtypes. The patch runs the core with autocast switched off and the query / key /
   value tensors in the autocast dtype, so every tensor in it has one dtype (the same situation as a
   model converted with ``.half()``).

The function source is rewritten at runtime (cut at the ``Reassemble the full`` comment) instead of
being copied, so a Hugging Face version that changes this code simply keeps its own implementation:
:func:`patch_bigbird_block_sparse` returns what it did and never raises.
"""

from __future__ import annotations

import functools
import inspect
import logging
import textwrap

import torch

logger = logging.getLogger(__name__)

_CUT_MARKER = "# Reassemble the full"
_RETURN_LINE = "return context_layer, attention_probs"


def _without_probability_matrix(function):
    """Rebuild ``function`` from its source without the dense probability matrix, or ``None``."""
    from transformers.models.big_bird import modeling_big_bird

    lines = textwrap.dedent(inspect.getsource(function)).splitlines()
    cut = next((i for i, line in enumerate(lines) if _CUT_MARKER in line), None)
    last = next(
        (i for i in range(len(lines) - 1, -1, -1) if lines[i].strip() == _RETURN_LINE), None
    )
    if cut is None or last is None or last < cut or lines[0].startswith("@"):
        return None

    indent = lines[last][: len(lines[last]) - len(lines[last].lstrip())]
    source = "\n".join([*lines[:cut], f"{indent}return context_layer, None"])
    namespace = dict(
        vars(modeling_big_bird)
    )  # same globals (math, np, torch, nn, ...), no pollution
    exec(
        compile(source, "<extqa: BigBird block-sparse without probability matrix>", "exec"),
        namespace,
    )  # noqa: S102
    return namespace[function.__name__]


def _autocast_safe(function):
    """Run ``function`` with autocast off and q/k/v in the autocast dtype (one dtype for the core)."""

    @functools.wraps(function)
    def wrapper(self, query_layer, key_layer, value_layer, *args, **kwargs):
        device_type = query_layer.device.type
        if not torch.is_autocast_enabled(device_type):
            return function(self, query_layer, key_layer, value_layer, *args, **kwargs)
        dtype = torch.get_autocast_dtype(device_type)
        with torch.autocast(device_type, enabled=False):
            return function(
                self,
                query_layer.to(dtype),
                key_layer.to(dtype),
                value_layer.to(dtype),
                *args,
                **kwargs,
            )

    return wrapper


def patch_bigbird_block_sparse() -> str:
    """Apply both fixes once. Returns ``already``, ``patched``, ``autocast_only`` or ``unavailable``."""
    try:
        from transformers.models.big_bird.modeling_big_bird import BigBirdBlockSparseAttention
    except Exception:  # noqa: BLE001 - BigBird missing from this transformers build
        return "unavailable"

    current = BigBirdBlockSparseAttention.bigbird_block_sparse_attention
    if getattr(current, "_extqa_patched", None):
        return "already"

    status = "autocast_only"
    function = current
    try:
        rewritten = _without_probability_matrix(current)
        if rewritten is not None:
            function, status = rewritten, "patched"
    except Exception as error:  # noqa: BLE001 - keep Hugging Face's own function
        logger.warning(
            "BigBird: could not remove the dense attention matrix (%r); using the original", error
        )

    wrapped = _autocast_safe(function)
    wrapped._extqa_patched = status  # type: ignore[attr-defined]
    wrapped._extqa_original = current  # type: ignore[attr-defined]
    BigBirdBlockSparseAttention.bigbird_block_sparse_attention = wrapped
    logger.info("BigBird block-sparse attention: %s", status)
    return status


def unpatch_bigbird_block_sparse() -> None:
    """Restore Hugging Face's own function (tests compare the two)."""
    from transformers.models.big_bird.modeling_big_bird import BigBirdBlockSparseAttention

    current = BigBirdBlockSparseAttention.bigbird_block_sparse_attention
    original = getattr(current, "_extqa_original", None)
    if original is not None:
        BigBirdBlockSparseAttention.bigbird_block_sparse_attention = original
