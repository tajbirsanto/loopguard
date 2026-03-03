"""Utility helpers for LoopGuard."""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from typing import Any


def deep_copy(obj: Any) -> Any:
    """Create a deep copy of an object, falling back to pickle round-trip."""
    try:
        return copy.deepcopy(obj)
    except Exception:
        return pickle.loads(pickle.dumps(obj))


def state_hash(state: Any, *, serializer: Any | None = None) -> str:
    """Produce a deterministic hash string for an arbitrary state object.

    Parameters:
        state: The state to hash.
        serializer: Optional callable that converts state to bytes.
            If not provided, the function tries JSON then pickle.

    Returns:
        A hex-digest string representing the state.
    """
    if serializer is not None:
        data = serializer(state)
    else:
        data = _serialize(state)
    return hashlib.sha256(data).hexdigest()


def _serialize(obj: Any) -> bytes:
    """Best-effort deterministic serialization."""
    try:
        return json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        return pickle.dumps(obj)


def truncate(text: str, max_length: int = 200) -> str:
    """Truncate text for display purposes."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
