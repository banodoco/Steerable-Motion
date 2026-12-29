"""The engine-side facts this pack needs, installed by its host instead of imported.

Nothing in this pack imports Astrid; the donor ``cli.py`` harness was partitioned out (see docs/extraction-inventory.md). The host (the
comfyui engine for the ``vibecomfy.workflows`` hooks, or the CLI) calls
``install`` with an object carrying: ``comfy_commit()``, ``locked_models()``,
``bind_model_root(model_root)``, ``build_asset_manifest(...)``, ``read_archive(path)``,
``write_json_atomic(path, value)``, ``assert_no_unresolved_placeholders(bindings)``,
``measure_source_av(path)``, ``custom_node_sources()`` and ``hook_result(outputs=, evidence=, build_commitments=)``,
the host's public after_outputs result constructor.
"""
from __future__ import annotations

from typing import Any

_FACTS: Any = None


def install(facts: Any) -> None:
    global _FACTS
    _FACTS = facts


def facts() -> Any:
    if _FACTS is None:
        raise RuntimeError("steerable_motion engine facts are not installed; the host must call shared.engine_facts.install")
    return _FACTS
