"""Utility functions for model ID normalization."""

from typing import Optional


def normalize_model_id(model_id: Optional[str]) -> str:
    """Normalize model ID to a safe string."""
    if not model_id:
        return ""
    return (model_id or "").strip()


def ensure_model_id(model_id: Optional[str], default: str) -> str:
    """Ensure model ID is non-empty, using default if needed."""
    normalized = normalize_model_id(model_id)
    return normalized if normalized else default
