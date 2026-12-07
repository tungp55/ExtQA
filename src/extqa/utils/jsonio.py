"""Strict JSON output: ``inf`` / ``nan`` become ``null`` instead of the invalid ``Infinity``.

Python's ``json`` writes ``Infinity`` and ``NaN`` by default, which most JSON readers (browsers,
``jq``, pandas ``read_json`` in strict mode) reject. This happens in practice: with fp16 the
gradient norm is ``inf`` on a step that the loss scaler skips because of overflow.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def sanitize_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats by ``None`` and numpy values by plain Python."""
    if isinstance(value, dict):
        return {str(key): sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize_for_json(value.tolist())
    if isinstance(value, np.generic):
        return sanitize_for_json(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def dumps_strict(value: Any, **kwargs: Any) -> str:
    """``json.dumps`` that always produces valid JSON (no ``Infinity`` / ``NaN``)."""
    return json.dumps(sanitize_for_json(value), allow_nan=False, default=str, **kwargs)
