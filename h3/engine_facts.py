"""The engine-side facts this pack needs, installed by its host instead of imported.

Nothing in this pack imports Astrid; the donor ``cli.py`` harness was partitioned out (see docs/extraction-inventory.md). The host (the
comfyui engine for the ``vibecomfy.workflows`` hooks, or the CLI) calls
``install`` with an object carrying: ``comfy_commit()``, ``locked_models()``,
``bind_model_root(model_root)``, ``build_asset_manifest(...)``, ``read_archive(path)``,
``write_json_atomic(path, value)``, ``assert_no_unresolved_placeholders(bindings)``,
``measure_source_av(path)``, ``custom_node_sources()`` and ``hook_result(outputs=, evidence=, build_commitments=)``,
the host's public after_outputs result constructor.
The ``vibecomfy.workflows`` hooks bind them per invocation with ``bound`` and never leave them installed.
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any, Iterator

_INSTALLED: Any = None
_BOUND: ContextVar[Any] = ContextVar("steerable_motion_engine_facts", default=None)


def install(facts: Any) -> None:
    """Host-wide default facts (the CLI host installs once). Hook invocations use ``bound`` instead."""
    global _INSTALLED
    _INSTALLED = facts


@contextlib.contextmanager
def bound(facts: Any) -> Iterator[None]:
    """Make ``facts`` current for this invocation only; the previous binding returns on exit, failed or not."""
    token = _BOUND.set(facts)
    try:
        yield
    finally:
        _BOUND.reset(token)


def facts() -> Any:
    current = _BOUND.get()
    if current is None:
        current = _INSTALLED
    if current is None:
        raise RuntimeError("steerable_motion engine facts are not installed; the host must call shared.engine_facts.install")
    return current
