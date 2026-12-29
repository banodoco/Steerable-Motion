"""The managed-assets archive compile writes beside its graph (the media a trio binds).

The request's own files arrive as a ``file_map`` input (``stages.materialize_file_map``);
there is no input bundle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from h3.engine_facts import facts
from .errors import CompilationError


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")



def _write_asset_bundle(
    path: Path,
    bindings: Mapping[str, Path],
    *,
    workflow_inputs: Mapping[str, Any] | None = None,
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        manifest = facts().build_asset_manifest(
            bindings,
            workflow_inputs=workflow_inputs,
            lineage=lineage,
        )
        # One writer for every managed-assets archive: the shared helper stores
        # equal payloads once (keeping each binding and its lineage) and refuses
        # changed bytes or a member collision before publication. The pack
        # recompiles in place, so clear any archive a previous pass left behind.
        Path(path).unlink(missing_ok=True)
        return facts().write_manifest_archive(manifest, bindings, path, deterministic=True)
    except ValueError as exc:
        raise CompilationError(str(exc)) from exc
