"""Shared H3 errors used across action and bundle boundaries."""

from __future__ import annotations

from typing import Any


class PreparationError(ValueError):
    """The request or its declared assets cannot be prepared safely."""


class CompilationError(ValueError):
    """A prepared request cannot be represented by the selected H3 graph."""

    # Attached by prepare_request when compilation blocks a prepared manifest.
    preparation: dict[str, Any]


__all__ = ["PreparationError", "CompilationError"]
