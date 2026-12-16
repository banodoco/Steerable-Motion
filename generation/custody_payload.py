"""Canonical H3 build proposals and independent reconstruction from real bytes.

Reconstructing a proposal establishes consistency, not authority. The lifecycle
must compare it with the commitment retained by the admitting host.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, TypedDict


class CustodyPayload(TypedDict):
    version: int
    public_request: dict[str, Any]
    request_relationship: dict[str, Any]
    resolved_job: dict[str, Any]
    contribution_snapshot: dict[str, Any]
    compilation: dict[str, Any]
    workflow_members: dict[str, Any]
    workflow_inputs: dict[str, Any]
    permission_assets: list[dict[str, Any]]
    mask_schedule: dict[str, Any]
    reference_identities: list[dict[str, Any]]
    resource_estimate: dict[str, Any]


# Locators are projected to byte identities before canonicalization. In
# particular a permission row needs its digest AND grant/occurrence/selector
# association, not only a digest set. Workflow member rows bind role to digest;
# workflow inputs replace media locators with those same content identities.
# request_relationship names original/prepared identity and conform transform.
# An ordered child binds its own request here; predecessor execution custody
# needs a separate authenticated relationship and is not established by reload.
# Task and attempt identity are host authority, not part of this admission
# digest: a retry uses the same admission and a distinct host attempt.
_SECTIONS = frozenset(CustodyPayload.__annotations__)
_LOCATOR_KEYS = frozenset({"path", "local_path", "job_dir", "build_dir", "out_dir", "bundle", "manifest_path"})


def canonical_bytes(document: Mapping[str, Any]) -> bytes:
    """Encode the complete version-one document without silently dropping fields.

    This is a serialization definition, not a projection of mutable state.
    Reject known locator fields rather than hashing a machine-specific path or
    stripping a field that might carry meaning. Projection must preserve every
    semantic field and bind file locators through authenticated byte identities.
    """
    if set(document) != _SECTIONS or type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("H3 custody payload requires exactly the version-one sections")
    for name in _SECTIONS - {"version", "permission_assets", "reference_identities"}:
        if not isinstance(document[name], Mapping):
            raise ValueError(f"H3 custody section {name} must be an object")
    for name in ("permission_assets", "reference_identities"):
        if not isinstance(document[name], list) or any(not isinstance(row, Mapping) for row in document[name]):
            raise ValueError(f"H3 custody section {name} must be an object list")

    def check(value: Any) -> None:
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("H3 custody keys must be strings")
            if _LOCATOR_KEYS.intersection(value):
                raise ValueError("H3 custody payload contains an unprojected locator")
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif value is None or type(value) in (str, bool, int):
            return
        elif type(value) is float and math.isfinite(value):
            return
        else:
            raise ValueError("H3 custody payload must contain finite JSON values")

    check(document)
    return json.dumps(document, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def payload_digest(document: Mapping[str, Any]) -> str:
    """Return the opaque digest the host will retain independently of scratch."""
    return "sha256:" + hashlib.sha256(canonical_bytes(document)).hexdigest()


def build_payload(state: Mapping[str, Any], compilation: Mapping[str, Any], *,
                  relationship: Mapping[str, Any] | None = None) -> CustodyPayload:
    """Project genuine H3 artifacts for the trusted admission/reload gate.

    This computes a candidate document only. Its digest must be compared with
    an independently retained host expectation before composition. Recomputing
    this document from coordinated worker edits never grants new authority.
    """
    from h3.engine_facts import facts
    from .prepare import validate_resolved_job
    from .request import normalize_request
    from .request_v2 import json_times

    preparation = state["preparation"]
    validate_resolved_job(preparation)
    request = normalize_request(state["request"])
    if (request.digest != state["request_digest"]
            or request.digest != preparation["intent_digest"]
            or json_times(request.value) != json_times(preparation["intent"])):
        raise ValueError("H3 outer request differs from admitted original intent")
    if state["plan"].get("compilation_digest") != compilation.get("compilation_digest"):
        raise ValueError("H3 saved compilation identity differs from manifest")
    digest = compilation.get("compilation_digest")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("H3 compilation identity is missing")

    def identity(path: Path) -> dict[str, Any]:
        hashed = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hashed.update(block)
        return {"sha256": hashed.hexdigest(), "bytes": path.stat().st_size}

    def verify_file(row: Mapping[str, Any]) -> None:
        try:
            path = Path(row["path"])
            actual = identity(path)
            expected = row["sha256"].removeprefix("sha256:")
            size = row.get("size", row.get("bytes"))
            if actual["sha256"] != expected or size is not None and actual["bytes"] != size:
                raise ValueError("H3 committed artifact bytes differ from their identity")
        except (OSError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError("H3 committed artifact is missing or malformed") from exc

    assets = preparation["assets"]
    for row in assets:
        if row.get("status") == "resolved":
            verify_file(row)
    for row in compilation["workflow"].values():
        verify_file(row)

    # Check the complete raw compilation before projecting packaging aliases.
    # Its hash remains a local consistency seal, while the host retains the
    # canonical semantic identity reconstructed below.
    raw = {key: value for key, value in compilation.items()
           if key not in {"workflow", "managed_assets", "compilation_digest", "manifest_path"}}
    raw["workflow"] = {name: {"sha256": row["sha256"]} for name, row in compilation["workflow"].items()}
    records: dict[str, Mapping[str, Any]] = {}
    if "managed_assets" in compilation:
        managed = compilation["managed_assets"]
        verify_file(managed)
        resolved = facts().read_archive(managed["path"])
        if resolved.manifest != managed["manifest"]:
            raise ValueError("H3 managed archive differs from its compilation manifest")
        records = {row["binding"]: row for row in resolved.manifest["assets"]}
        if len(records) != len(resolved.manifest["assets"]):
            raise ValueError("H3 managed binding is ambiguous")
        raw["managed_assets"] = {"sha256": managed["sha256"], "manifest": managed["manifest"]}
    raw_bytes = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(raw_bytes).hexdigest() != digest:
        raise ValueError("H3 compilation identity differs from its contents")

    # Never let a host filesystem locator determine the digest. Repository
    # member paths are semantic identities and are retained under a distinct
    # name. Absolute local paths are omitted only beside a content digest;
    # unknown locator shapes are refused instead of silently stripped.
    def project(value: Any) -> Any:
        if isinstance(value, Mapping):
            if set(value) == {"manifest_path", "compilation_digest"}:
                if (not isinstance(value["manifest_path"], str)
                        or value["compilation_digest"] != compilation["compilation_digest"]):
                    raise ValueError("H3 compilation locator differs from its semantic identity")
                return {"compilation_digest": semantic_digest}
            result = {}
            for key, item in value.items():
                if key == "path":
                    if not isinstance(item, str) or not isinstance(value.get("sha256"), str):
                        raise ValueError("H3 artifact locator lacks a byte identity")
                    if not Path(item).is_absolute():
                        if "member_path" in value:
                            raise ValueError("H3 artifact member path collides")
                        result["member_path"] = item
                elif key in _LOCATOR_KEYS:
                    raise ValueError("H3 payload projection encountered an unknown locator")
                else:
                    result[key] = project(item)
            return result
        if isinstance(value, (list, tuple)):
            return [project(item) for item in value]
        return json_times(value)

    def project_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
        projected = project(inputs)
        for binding, record in records.items():
            if binding not in inputs:
                continue
            if inputs[binding] != PurePosixPath(record["member"]).name:
                raise ValueError("H3 workflow input differs from its managed binding")
            projected[binding] = {"managed_binding": binding, "sha256": record["sha256"], "size": record["size"]}
        return projected

    inputs = project_inputs(compilation["workflow_inputs"])
    projected_compilation = project({key: value for key, value in compilation.items()
                                     if key not in {"manifest_path", "compilation_digest", "managed_assets"}})
    projected_compilation["workflow_inputs"] = inputs
    if records:
        # Member names, source basenames and zip metadata are transport details.
        # The archive reader has verified every member's bytes and association;
        # retain all semantic fields, including ordered binding/content pairs.
        managed_manifest = project(compilation["managed_assets"]["manifest"])
        managed_manifest["workflow_inputs"] = project_inputs(managed_manifest["workflow_inputs"])
        for row in managed_manifest["assets"]:
            del row["member"]
            lineage = row.get("lineage")
            if isinstance(lineage, dict) and lineage.get("kind") == "source_bytes":
                if lineage.get("sha256") != "sha256:" + row["sha256"]:
                    raise ValueError("H3 managed lineage differs from its actual bytes")
                lineage.pop("filename", None)
        projected_compilation["managed_assets"] = {"manifest": managed_manifest}
    semantic_digest = hashlib.sha256(json.dumps(
        projected_compilation, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    projected_compilation["compilation_digest"] = semantic_digest

    def project_permission(row: Mapping[str, Any]) -> dict[str, Any]:
        projected = project(row)
        binding = row["binding"]
        if binding not in records or row.get("member") != records[binding]["member"]:
            raise ValueError("H3 permission member differs from its compiled binding")
        projected.pop("member")
        projected["managed_binding"] = binding
        return projected

    permission_assets = [project_permission(row) for row in assets
                         if str(row.get("binding", "")).startswith("permission_mask_")]
    references = [project(row) for row in assets if not str(row.get("binding", "")).startswith("permission_mask_")]
    relation = {"original_request_digest": request.digest,
                "prepared_request_digest": preparation["request_digest"],
                "source_conform": project(preparation.get("source_conform")),
                "lineage": project(dict(relationship or {}))}
    # Bind the actual composition baseline, not an unchecked saved locator.
    if state.get("source") is not None:
        source = Path(state["source"])
        relation["source_identity"] = identity(source)
    managed_source = preparation.get("managed_source")
    if managed_source is not None:
        actual_source = relation.get("source_identity", {})
        if (not isinstance(managed_source, Mapping)
                or managed_source.get("digest") != "sha256:" + str(actual_source.get("sha256"))
                or managed_source.get("sha256") != actual_source.get("sha256")
                or "bytes" in managed_source and managed_source["bytes"] != actual_source.get("bytes")):
            raise ValueError("H3 managed source differs from the committed source bytes")
    # A CAS descriptor is a transport wrapper around the same source identity.
    # It may be added at controller publication or worker restoration; neither
    # its presence nor its filename may change the compilation's authority.
    prepared = {key: value for key, value in preparation.items() if key != "managed_source"}
    selected = preparation["job"]["contribution_snapshot"]["document"].get("asset_bindings", {})
    if any(receipt["kind"] == "library" for receipt in selected.values()):
        occurrences = {row["occurrence"]: row for row in preparation["occurrence_bindings"]}
        prepared_assets = {row["asset"]: row for row in assets if row.get("status") == "resolved"}
        measurements = []
        for measurement in prepared["conditioning_measurements"]:
            occurrence = occurrences.get(measurement["occurrence"])
            asset = prepared_assets.get(occurrence["prepared_asset"]) if occurrence else None
            if (asset is None or asset["sha256"] != occurrence["prepared_sha256"]
                    or measurement.get("bound_file") != asset["path"]):
                raise ValueError("H3 conditioning measurement differs from its admitted prepared file")
            # verify_file checked the bytes above. Preserve the occurrence's file identity
            # across controller and worker directories without sealing a machine-local path.
            measurements.append({**measurement, "bound_file": {
                key: asset[key] for key in ("asset", "sha256", "size")}})
        prepared["conditioning_measurements"] = measurements
    if "input_assets" in prepared:
        staged = []
        conform = preparation.get("source_conform") or {}
        origin, output = conform.get("source", {}), conform.get("output", {})
        source_assets = {row["asset"] for row in assets if row.get("sha256") == output.get("sha256")}
        for row in prepared["input_assets"]:
            verify_file(row)
            projected = project(row)
            if row.get("kind") != "file_map_member" or "member" not in row:
                raise ValueError("H3 staged input has no file-map identity")
            # The source handoff can stage the original or its exact admitted
            # conform. Both project to the original input identity; the conform
            # transform and actual prepared bytes are separately committed.
            if row["asset"] in source_assets:
                if row["sha256"] not in {origin.get("sha256"), output.get("sha256")}:
                    raise ValueError("H3 staged source differs from its conform relationship")
                projected.update(sha256=origin["sha256"], size=origin["original_size"])
            del projected["member"]
            staged.append(projected)
        prepared["input_assets"] = staged
    prepared = project(prepared)
    prepared["assets"] = [project_permission(row) if str(row.get("binding", "")).startswith("permission_mask_")
                          else project(row) for row in assets]
    saved_plan = project(state["plan"])
    saved_plan["compilation_digest"] = semantic_digest
    if "resolved_job_view" in saved_plan:
        view = saved_plan["resolved_job_view"]
        if not isinstance(view, dict) or view.get("compilation_digest") != digest:
            raise ValueError("H3 resolved-job view compilation identity differs from its manifest")
        # Preserve the complete view while projecting this verified copy of
        # the raw packaging seal to the same semantic compilation identity.
        view["compilation_digest"] = semantic_digest
    saved_plan["workflow_inputs_sha256"] = "sha256:" + hashlib.sha256(json.dumps(
        inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    reference_assets = {}
    for binding, row in state.get("reference_assets", {}).items():
        record = records.get(binding)
        if record is None or row.get("member") != record["member"] or row.get("sha256") != record["sha256"]:
            raise ValueError("H3 reference identity differs from its compiled binding")
        reference_assets[binding] = project({key: value for key, value in row.items() if key != "member"})
    payload: CustodyPayload = {
        "version": 1, "public_request": project(request.value),
        "request_relationship": relation,
        "resolved_job": {"preparation": prepared, "saved_plan": saved_plan,
                         "reference_assets": reference_assets},
        "contribution_snapshot": project(preparation["job"]["contribution_snapshot"]),
        "compilation": projected_compilation, "workflow_members": project(compilation["workflow"]),
        "workflow_inputs": inputs,
        "permission_assets": permission_assets, "mask_schedule": project(preparation["mask_schedule"]),
        "reference_identities": references, "resource_estimate": project(preparation["resource_estimate"]),
    }
    canonical_bytes(payload)
    return payload
