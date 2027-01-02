"""The CPU stages the ``vibecomfy.workflows`` build runs: prepare and compile from a file map.

``build`` runs these once; ``after_outputs`` reads what ``build`` saved and never calls them
(``save_build_state`` / ``load_build_state``). The module imports nothing from Astrid.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import PreparationError
from .request import H3Request, _asset_ids, normalize_request
from .request_v2 import json_times, read_prepared_request

STATE_NAME = "build-state.json"
_OUTPUT_CONTRACTS = {"muxed_av_full_timeline", "separate_av_full_timeline"}


class UnsupportedVHSFrameTopology(ValueError):
    """Pinned VHS may count raw frame bytes ambiguously for multiple video streams."""


def stable_digest(value: Any) -> str:
    payload = json.dumps(json_times(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _authoritative_source_asset_id(request: Any) -> str | None:
    """Return the source baseline asset without projecting v1 keys onto v2."""

    value = request.value
    if value.get("version") != 2:
        source = value["source"]
        return None if source is None else str(source["asset"])
    videos = [
        item
        for item in value["media"]
        if item["role"] == "timeline" and item.get("modality") == "video"
    ]
    return str(videos[0]["asset"]) if len(videos) == 1 else None


def _generation_intent(compilation: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the child publication declaration from the sealed compilation."""

    capabilities = compilation.get("capabilities")
    public = capabilities.get("public_generation") if isinstance(capabilities, Mapping) else None
    if not isinstance(public, Mapping):
        raise ValueError("sealed H3 compilation is missing public_generation")
    selectors = public.get("selectors")
    modality = public.get("modality", "video")
    if not isinstance(selectors, list) or not selectors:
        raise ValueError("sealed H3 compilation declares no public generation selectors")
    if not all(isinstance(selector, Mapping) for selector in selectors):
        raise ValueError("sealed H3 generation selectors must be objects")
    return {
        "version": 1,
        "modality": modality,
        "partial_success_policy": "reject",
        "groups": [{"group_key": "main", "selectors": [dict(selector) for selector in selectors]}],
        "metadata": {"compiled_generation_contract": True},
    }


def source_asset_lineage(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Retain the original identity on the graph's derived source binding."""
    conform = plan.get("source_conform")
    if not isinstance(conform, Mapping):
        return {}
    origin, output = conform.get("source"), conform.get("output")
    if not isinstance(origin, Mapping) or not isinstance(output, Mapping):
        raise ValueError("H3 source conform lineage is malformed")
    return {"source_video": {"kind": "h3_source_conform", "sha256": "sha256:" + str(output["sha256"]),
                             "source_sha256": "sha256:" + str(origin["sha256"]),
                             "source_range_seconds": list(origin["range_seconds"]),
                             "fit": output["fit"]}}


def _protected_spans(values: Sequence[float]) -> list[tuple[int, int]]:
    """Half-open spans of one fully protected run (``0.0``) in a per-frame mask."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(values):
        if value == 0.0 and start is None:
            start = index
        elif value != 0.0 and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(values)))
    return spans


def _latent_delivery_view(compilation: Mapping[str, Any], timing: Any,
                          capabilities: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sampler grid this compilation consumes, derived from the pinned projection.

    ``R`` sampled frames become ``Tv`` video latents on the canonical
    ``1,4,4,4,4`` grid and ``Ta = round(R * 40 / 24)`` audio ticks of 1,200
    samples at 48 kHz. The grid is derived here with the same functions the graph
    is built from, so the sealed plan, a dry run and a reload all state the grid
    the pinned consumers apply instead of restating it by hand. A compilation
    whose recorded transport or anchor disagrees with its own run is refused
    rather than published.
    """
    from h3.generation import (H3_AUDIO_SAMPLES_PER_FRAME, H3_AUDIO_SAMPLES_PER_TICK,
                               audio_tick_count)
    from h3.masks import project_latent_grid
    from h3.timing import is_h3_run, latent_frame_count

    raw = timing.get("raw_frames") if isinstance(timing, Mapping) else None
    if type(raw) is not int or not is_h3_run(raw):
        return None
    holds: list[dict[str, Any]] = []

    def hold(source: str, span: Any, strength: float, label: str) -> None:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or type(span[0]) is not int or type(span[1]) is not int
                or not 0 <= span[0] < span[1] <= raw):
            raise ValueError(f"H3 {label} {span!r} is outside the sampled run of {raw} frames")
        holds.append({"source": source, "frames": [span[0], span[1]], "strength": float(strength)})

    prefix = capabilities.get("prefix_context")
    if isinstance(prefix, Mapping):
        context = prefix.get("context_frames")
        hold("prefix_context", (0, context) if type(context) is int else None, 0.0, "prefix context")
        for row in prefix.get("anchors", ()):
            if isinstance(row, Mapping):
                hold(f"still:{row.get('id', row.get('occurrence'))}", row.get("sampled_chunk"), 0.0,
                     "still anchor")
    video_mask = capabilities.get("video_time_mask")
    if isinstance(video_mask, Mapping) and isinstance(video_mask.get("frame_values"), list):
        for start, stop in _protected_spans(video_mask["frame_values"]):
            hold("still_hold", (start, stop), 0.0, "still hold")
    assembly = compilation.get("socket_assembly")
    for claim in (assembly.get("mask_claims", ()) if isinstance(assembly, Mapping) else ()):
        if isinstance(claim, Mapping) and claim.get("stream") == "video":
            hold(f"provider:{claim.get('provider')}", claim.get("interval"), claim.get("strength", 1.0),
                 "video mask claim")
    projection = project_latent_grid(frames=raw, grants=[(0, raw, 1.0)],
        holds=[(row["frames"][0], row["frames"][1], row["strength"]) for row in holds])
    audio: dict[str, Any] = {"ticks": audio_tick_count(raw),
                             "samples_per_tick": H3_AUDIO_SAMPLES_PER_TICK}
    transport = capabilities.get("audio_time_mask")
    if isinstance(transport, Mapping):
        decoded = transport.get("decoded_tick_values")
        # The transport is the projection: one scalar per native tick, so any
        # other length is a different grid and is never published as this run's.
        if not isinstance(decoded, list) or len(decoded) != audio["ticks"]:
            raise ValueError(
                f"H3 audio mask transport carries {len(decoded) if isinstance(decoded, list) else None} ticks, "
                f"but a {raw}-frame run has {audio['ticks']}")
        audio["transport_ticks"] = len(decoded)
    if isinstance(prefix, Mapping) and type(prefix.get("context_frames")) is int:
        # Every admitted context (39 + 51k frames) is a whole number of ticks, so
        # its eight-tick audio feather lands exactly on the transported grid.
        audio["context_ticks"] = (prefix["context_frames"] * H3_AUDIO_SAMPLES_PER_FRAME
                                  // H3_AUDIO_SAMPLES_PER_TICK)
    return {
        "video": {
            "sampled_frames": raw,
            "latents": latent_frame_count(raw),
            "groups": "canonical 1,4,4,4,4 temporal coverage; Tv = 2 + 5k",
            "holds": holds,
            "protected_steps": [index for index, value in enumerate(projection.cells) if value == 0.0],
            "restricted_steps": [index for index, value in enumerate(projection.cells) if value < 1.0],
            "pooling": "grants pool by max and holds by min per latent cell, then broadcast across their group",
        },
        "audio": audio,
        "delivery": "composition restores source pixels and PCM after model-output mux",
    }


def _sealed_plan(compilation: Mapping[str, Any], *, preparation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    capabilities = compilation.get("capabilities", {})
    contract = capabilities.get("output_contract")
    if contract not in _OUTPUT_CONTRACTS:
        raise ValueError("unsupported H3 parent output mapping")
    intent = _generation_intent(compilation)
    if (intent["modality"] != "video" or len(intent["groups"]) != 1
            or len(intent["groups"][0]["selectors"]) != 1):
        raise ValueError("tracked H3 requires the sealed single video selector")
    digest = compilation.get("compilation_digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("H3 compilation has no sealed identity")
    plan = {"compilation_digest": digest, "output_contract": contract, "intent": intent,
            "workflow_members": {name: row["sha256"] for name, row in compilation["workflow"].items()},
            "workflow_inputs_sha256": stable_digest(compilation["workflow_inputs"])}
    if "size" in compilation:
        plan["size"] = dict(compilation["size"])
    if isinstance(preparation, Mapping):
        if "job" in preparation:
            from .prepare import validate_resolved_job
            validate_resolved_job(preparation)
            plan["job_digest"] = preparation["job_digest"]
            plan["resolved_job"] = preparation["job"]
            from providers.contributions import snapshot_from_job
            snapshot = snapshot_from_job(preparation['job'])
            if compilation.get('contribution_snapshot_digest') != snapshot.digest:
                raise ValueError('H3 compilation and preparation contribution snapshots differ')
            plan['contribution_snapshot_digest'] = snapshot.digest
            from providers.contributions import selected_provider_metadata
            plan['providers'] = selected_provider_metadata(snapshot)
            plan['provider_requirements'] = snapshot.as_dict()['node_requirements']
            plan['provider_model_requirements'] = snapshot.as_dict()['model_requirements']
            plan['resolved_job_view'] = _resolved_job_view(preparation, compilation)
        plan["warnings"] = [dict(row) for row in preparation.get("warnings", []) if isinstance(row, Mapping)]
        if isinstance(preparation.get("resource_estimate"), Mapping):
            plan["resource_estimate"] = dict(preparation["resource_estimate"])
    # The compiler's conditioning list is the single source of reference order,
    # tags and graph bindings. Keep this projection path-free for dry-run and
    # settled-result consumers; never copy it into compilation.json.
    conditioning = capabilities.get("conditioning") if isinstance(capabilities, Mapping) else None
    timing = compilation.get("generation_timing")
    if not isinstance(timing, Mapping) and isinstance(capabilities, Mapping):
        timing = capabilities.get("generation_timing")
    if isinstance(conditioning, list):
        measurements = {}
        if isinstance(preparation, Mapping):
            measurements = {row.get("occurrence"): row for row in preparation.get("conditioning_measurements", [])
                            if isinstance(row, Mapping) and isinstance(row.get("occurrence"), str)}
        refs = []
        conditioning_by_occurrence = {
            row.get("occurrence"): row for row in preparation.get("job", {}).get("conditioning", [])
            if isinstance(row, Mapping) and isinstance(row.get("occurrence"), str)
        } if isinstance(preparation, Mapping) else {}
        for row in conditioning:
            if not isinstance(row, Mapping):
                raise ValueError("H3 conditioning rows must be objects")
            reference = {key: row[key] for key in ("occurrence", "modality", "trim", "input_binding", "tag") if key in row}
            declared = conditioning_by_occurrence.get(row.get("occurrence"), {})
            reference["purpose"] = declared.get("use", "conditioning")
            reference["mechanism"] = "reference_slot"
            measurement = measurements.get(row.get("occurrence"), {})
            if row.get("modality") == "video":
                estimate = measurement.get("retained_picture_frames_estimate")
                if isinstance(estimate, Mapping):
                    reference["retained_picture_frames_estimate"] = {
                        "value": estimate.get("value"), "kind": "metadata_upper_bound", "observed": False,
                    }
            if isinstance(measurement.get("effective_size"), Mapping):
                reference["effective_size"] = dict(measurement["effective_size"])
            if "audio_duration_seconds" in measurement:
                reference["audio_duration_seconds"] = measurement["audio_duration_seconds"]
            if isinstance(measurement.get("resource_estimate"), Mapping):
                reference["resource_estimate"] = dict(measurement["resource_estimate"])
            refs.append(reference)
        view = {"references": refs}
        if isinstance(timing, Mapping) and type(timing.get("raw_frames")) is int:
            view["target_frame_cap"] = timing["raw_frames"]
        plan["reference_view"] = view
    audio_view = {}
    requested_audio_grants = capabilities.get("requested_audio_grants") if isinstance(capabilities, Mapping) else None
    audio_time_mask = capabilities.get("audio_time_mask") if isinstance(capabilities, Mapping) else None
    expected_audio_spans = capabilities.get("expected_delivered_audio_spans") if isinstance(capabilities, Mapping) else None
    if isinstance(requested_audio_grants, list):
        audio_view["requested_grants"] = [dict(row) for row in requested_audio_grants if isinstance(row, Mapping)]
    if isinstance(audio_time_mask, Mapping):
        # The transport already carries the model's own 40 Hz tick grid, so the
        # effective mask is the decoded tick mask itself: nothing is resampled
        # between the compiler's integration and the paired setter.
        decoded = list(audio_time_mask.get("decoded_tick_values", []))
        effective = audio_time_mask.get("effective_tick_values")
        audio_view["effective_40hz_mask"] = {
            "values": list(effective) if isinstance(effective, list) else decoded,
            "basis": "direct 40 Hz integration of the decoded tick mask",
            "precision": audio_time_mask.get("precision"),
        }
        audio_view["decoded_frame_mask"] = decoded
    if isinstance(expected_audio_spans, list):
        audio_view["expected_delivered_sample_spans"] = [dict(row) for row in expected_audio_spans if isinstance(row, Mapping)]
    latent_view = _latent_delivery_view(compilation, timing, capabilities)
    if audio_view or latent_view:
        view = plan.get("reference_view")
        if not isinstance(view, dict):
            view = {"references": []}
            plan["reference_view"] = view
        if audio_view:
            view["audio"] = audio_view
        if latent_view:
            view["latent_delivery"] = latent_view
    resolved_view = plan.get("resolved_job_view")
    if isinstance(resolved_view, dict):
        reference_projection = plan.get("reference_view")
        if isinstance(reference_projection, Mapping):
            projected = {row.get("occurrence"): row for row in reference_projection.get("references", [])
                         if isinstance(row, Mapping) and isinstance(row.get("occurrence"), str)}
            for reference in resolved_view.get("references", []):
                estimate = projected.get(reference.get("occurrence"), {})
                for key, value in estimate.items():
                    reference.setdefault(key, deepcopy(value))
            if "audio" in reference_projection:
                resolved_view["audio"] = deepcopy(reference_projection["audio"])
    return plan


def reference_projection(job: Mapping[str, Any], compilation: Mapping[str, Any]):
    """The compiler's one occurrence join: references, tag rows and the provider-neutral view.

    Shared by the settled job view and by ``compile_job``, so authored values
    resolve against exactly the rows a client later reads.
    """
    continuation = compilation.get("continuation_timing")
    compiled_references = compilation.get("capabilities", {}).get("conditioning", [])
    conditioning = {row["occurrence"]: row for row in job.get("conditioning", [])}
    references = []
    tag_bindings = []
    for reference in compiled_references:
        row = deepcopy(reference)
        declared = conditioning.get(row.get("occurrence"), {})
        row["purpose"] = declared.get("use", "conditioning")
        row["mechanism"] = "reference_slot"
        if "for" in declared:
            row["for"] = declared["for"]
        references.append(row)
        binding = row.get("input_binding")
        if not isinstance(binding, Mapping) or "tag" not in row:
            continue  # a compiled row without a bound input reports no tag binding
        tag_bindings.append({"tag": row["tag"], "occurrence": row["occurrence"],
                             "input_id": declared.get("id", row["occurrence"]),
                             "component": row["modality"],
                             "modality": row["modality"], "soundtrack": False,
                             "port": binding["port"], "for": declared.get("for")})
        if "soundtrack" in binding:
            soundtrack = binding["soundtrack"]
            tag_bindings.append({"tag": soundtrack["tag"], "occurrence": row["occurrence"],
                                 "input_id": declared.get("id", row["occurrence"]),
                                 "component": "soundtrack",
                                 "modality": "audio", "soundtrack": True,
                                 "port": soundtrack["port"], "for": declared.get("for")})
    # The captured continuation reference workflow has two image slots.
    # Its compiler binds both, duplicating the first when only one is supplied.
    # Unlike the native builder it does not emit a conditioning row list.
    workflow_inputs = compilation.get("workflow_inputs", {})
    if isinstance(continuation, Mapping) and "reference_0" in workflow_inputs and "reference_1" in workflow_inputs:
        images = [row for row in job["conditioning"] if row["modality"] == "image"]
        for index, declared in enumerate((images[0], images[-1])):
            tag_bindings.append({"tag": f"<Picture {index + 1}>", "occurrence": declared["occurrence"],
                                 "input_id": declared.get("id", declared["occurrence"]),
                                 "component": "image",
                                 "modality": "image", "soundtrack": False,
                                 "port": f"ref_images.ref_image_{index}", "for": declared.get("for")})
    # A job with declared branches encodes the same authored inputs once per
    # branch, reusing local port names. Every placement then names its branch so
    # the occurrence key is (branch, input, component), never input/component
    # alone. Without declared branches rows stay unqualified.
    branch_ids = [branch.get("id", f"branch-{index}")
                  for index, branch in enumerate(job.get("branches") or ())]
    if branch_ids:
        tag_bindings = [{**row, "branch": branch} for branch in branch_ids for row in tag_bindings]
    # Provider-neutral occurrence view: join the authored input identity and
    # component to the one verified port. Descriptive only; a label, index or
    # media ID never identifies a placement. Kept alongside tag_bindings so the
    # existing projection is extended, not rewritten.
    occurrence_bindings = sorted(
        ({**({"branch": row["branch"]} if branch_ids else {}),
          "input_id": row["input_id"], "component": row["component"],
          "occurrence": row["occurrence"], "port": row["port"], "slot": row["tag"],
          "for": row["for"]} for row in tag_bindings),
        key=lambda row: (row.get("branch", ""), row["input_id"], row["component"], row["port"]))
    return references, tag_bindings, occurrence_bindings


def _resolved_job_view(preparation: Mapping[str, Any], compilation: Mapping[str, Any]) -> dict[str, Any]:
    """Build the path-free requested/effective/delivered view from sealed job data."""
    from copy import deepcopy

    job = preparation["job"]
    timing = compilation.get("generation_timing") or compilation.get("capabilities", {}).get("generation_timing") or {}
    raw = timing.get("raw_frames")
    frames = timing.get("requested_frames", job["canvas"]["frames"])
    latent_origin = 0
    # Continuation samples a context-bearing extension, not the full output.
    # Project its latent chunks into the same output-frame clock as the grants.
    continuation = compilation.get("continuation_timing")
    if isinstance(continuation, Mapping):
        raw = continuation["raw_extension_frames"]
        frames = continuation["requested_output_frames"]
        latent_origin = continuation["source_frames"] - continuation["context_frames"]
    chunks = []
    if type(raw) is int:
        cursor = 0
        while cursor < raw:
            width = 1 if cursor % 17 == 0 else min(4, 17 - cursor % 17)
            chunks.append([latent_origin + cursor, latent_origin + min(raw, cursor + width)])
            cursor += width
    video_influence = []
    for grant in job["grants"]:
        if grant.get("stream") != "video" or grant.get("action") != "generate":
            continue
        first, last = grant["interval"]
        effective = [span for span in chunks if span[0] < last and first < span[1]]
        video_influence.append({"grant": grant["id"], "requested_frames": [first, last],
                                "effective_latent_spans": effective})

    def intervals(stream: str, field: str) -> list[list[int]]:
        schedule = preparation.get("mask_schedule", {}).get(stream, {})
        clock = 24 if stream == "video" else 48000
        return [[round(float(a) * clock), round(float(b) * clock)]
                for a, b in schedule.get(field, [])]

    references, tag_bindings, occurrence_bindings = reference_projection(job, compilation)
    from providers.contributions import selected_provider_metadata, snapshot_from_job
    snapshot = snapshot_from_job(job)
    requested_grants = []
    for grant in job["grants"]:
        row = deepcopy(grant)
        row["interval_units"] = "frames" if grant["stream"] == "video" else "samples"
        row["interval_semantics"] = "half_open"
        requested_grants.append(row)
    view = {
        "job": deepcopy(job),
        "requested_grants": requested_grants,
        "effective_video_latent_spans": video_influence,
        "delivered_ownership": {
            "video_frames": {"protected": intervals("video", "protected_intervals"),
                             "generated": intervals("video", "generated_intervals")},
            "audio_samples": {"protected": intervals("audio", "protected_intervals"),
                              "generated": intervals("audio", "generated_intervals")},
        },
        "canvas": {"width": job["canvas"]["width"], "height": job["canvas"]["height"]},
        "raw_sampled_frame_count": raw,
        "delivered_frame_count": frames,
        "references": deepcopy(references),
        "prompt": compilation.get("workflow_inputs", {}).get("prompt", job["prompt"]),
        "tag_bindings": tag_bindings,
        "occurrence_bindings": occurrence_bindings,
        "character_binding": {"status": "soft", "description": "Intended labels are reported from occurrence metadata; use prompt text, not routing."},
        "request_digest": preparation["intent_digest"],
        "job_digest": preparation["job_digest"],
        "compilation_digest": compilation["compilation_digest"],
        "contribution_snapshot_digest": job["contribution_snapshot"]["digest"],
        "providers": selected_provider_metadata(snapshot),
        "provider_requirements": snapshot.as_dict()["node_requirements"],
        "provider_model_requirements": snapshot.as_dict()["model_requirements"],
    }
    sealed_controls = compilation.get("reference_controls")
    if job.get("controls") or sealed_controls:
        from providers.reference_contract import (
            GRAPH_IDENTITY_FIELDS, ReferenceContractError, admit_controls, bind_controls)
        try:
            expected = bind_controls(admit_controls(snapshot, job.get("controls", ()), job["conditioning"],
                                                    job.get("branches", ())), tag_bindings)
        except ReferenceContractError as exc:
            raise ValueError(f"H3 reference controls no longer bind to the compiled job: {exc}") from exc
        if [{key: value for key, value in row.items() if key not in GRAPH_IDENTITY_FIELDS}
                for row in sealed_controls or ()] != expected:
            raise ValueError("H3 reference controls differ from the compiled projection")
        view["reference_controls"] = deepcopy(expected)
    if isinstance(job["prompt"], list):
        view["prompt_timing"] = {"status": "soft", "interval_units": "frames",
                                 "interval_semantics": "half_open", "fps": job["canvas"]["fps"],
                                 "segments": deepcopy(job["prompt"]),
                                 "description": "Shot starts are prompt text; end frames do not impose hard isolation."}
    if job.get("guides"):
        view["guides"] = deepcopy(job["guides"])
    stills = [deepcopy(row["still"]) for row in job["placed"] if "still" in row]
    if stills:
        view["stills"] = stills
    if isinstance(preparation.get("resource_estimate"), Mapping):
        view["resource_estimate"] = deepcopy(preparation["resource_estimate"])
    # Project the compiler's data-only labels, not a receipt or a new trust
    # decision. Older compilations without socket assembly retain their view.
    assembly = compilation.get("socket_assembly")
    if isinstance(assembly, Mapping):
        labels = assembly.get("receipt_labels")
        if labels is None:
            from h3.generation import contribution_receipt_labels
            labels = contribution_receipt_labels(snapshot)
        view["contribution_receipt_labels"] = deepcopy(labels)
        pair = assembly.get("pair")
        if pair is not None:
            # One report path: the admitted reducer's node and its one report output.
            view["pair_join"] = {"provider": pair["provider"], "lowering": pair["lowering"],
                                 "roles": {"A": pair["a"], "B": pair["b"]}, "node_id": pair["node_id"],
                                 "report": ({"node_id": pair["node_id"], "output": pair["report"]}
                                            if pair.get("report") else None)}
    return view


def load_compilation_manifest(directory: Path, *, expected_digest: str,
                              expected_request_digest: str,
                              preparation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load and authenticate the compilation inputs used to derive the settled view."""
    if preparation is not None:
        # Build retains this exact handoff independently of compile scratch.
        # Reconcile its seal before deriving the settled view from its bytes.
        manifest = _load_compilation(preparation)
    else:
        path = Path(directory) / "plan" / "compile" / "compilation.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("H3 compilation manifest is missing or unreadable") from exc
    if not isinstance(manifest, dict):
        raise ValueError("H3 compilation manifest is malformed")
    workflow = manifest.get("workflow")
    if not isinstance(workflow, Mapping) or not all(
        isinstance(row, Mapping) and isinstance(row.get("sha256"), str)
        for row in workflow.values()
    ):
        raise ValueError("H3 compilation workflow identity is malformed")
    digest_payload = {key: value for key, value in manifest.items()
                      if key not in {"workflow", "managed_assets", "compilation_digest", "manifest_path"}}
    digest_payload["workflow"] = {
        name: {"sha256": row["sha256"]} for name, row in workflow.items()
    }
    assets = manifest.get("managed_assets")
    if assets is not None:
        if not isinstance(assets, Mapping) or not isinstance(assets.get("sha256"), str):
            raise ValueError("H3 compilation managed assets identity is malformed")
        digest_payload["managed_assets"] = {"sha256": assets["sha256"], "manifest": assets.get("manifest")}
    from .managed_assets import _canonical_bytes
    digest = hashlib.sha256(_canonical_bytes(digest_payload)).hexdigest()
    if (manifest.get("compilation_digest") != expected_digest or digest != expected_digest
            or manifest.get("request_digest") != expected_request_digest):
        raise ValueError("H3 compilation manifest differs from its sealed build identity")
    return manifest


def materialize_file_map(request: H3Request, files: Mapping[str, Any], destination: Path, *,
                         frozen_source: Mapping[str, Any] | None = None,
                         ) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Copy exactly the request's declared assets from ``{id: path}`` into ``destination``."""
    prepared_asset = None
    prepared_basename = None
    if frozen_source is not None:
        prepared_asset = _authoritative_source_asset_id(request)
        if prepared_asset is None or frozen_source.get("asset") != prepared_asset:
            raise PreparationError("prepared source identity does not match the original request")
        conform = frozen_source.get("conform")
        output = conform.get("output") if isinstance(conform, Mapping) else None
        # The conformer publishes one canonical file, not the archive's numbered
        # transport locator or an arbitrary filename supplied by an envelope.
        if not isinstance(output, Mapping) or output.get("file") != "source.mp4":
            raise PreparationError("prepared source basename must be source.mp4")
        prepared_basename = output["file"]
    destination = destination.resolve()
    paths: dict[str, str] = {}
    identities: list[dict[str, Any]] = []
    asset_ids = list(_asset_ids(request))
    if request.value.get("version") == 2:
        for item in request.value["media"]:
            alias = f"h3-original:{item['occurrence_id']}"
            if item.get("role") == "timeline" and item.get("modality") == "video" and alias in files:
                asset_ids.append(alias)
    for asset_id in dict.fromkeys(asset_ids):
        value = files.get(asset_id)
        if not isinstance(value, str) or not value:
            raise PreparationError(f"asset {asset_id!r} needs a file in asset_map before task submission")
        source = Path(value).expanduser().resolve(strict=True)
        if not source.is_file():
            raise PreparationError(f"asset {asset_id!r} is not a regular file: {source}")
        basename = (prepared_basename if asset_id == prepared_asset
                    else f"{hashlib.sha256(asset_id.encode()).hexdigest()[:16]}{source.suffix}")
        member = f"assets/{basename}"
        target = (destination / member).resolve()
        if not target.is_relative_to(destination):
            raise PreparationError("asset member escapes its attempt directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        paths[asset_id] = str(target)
        identities.append({"asset": asset_id, "member": member, "sha256": digest, "size": target.stat().st_size,
                           "kind": "file_map_member", "status": "resolved", "path": str(target)})
    return paths, identities


def compile_stages(request: H3Request, files: Mapping[str, Any], destination: Path, *,
                   frozen_source: Mapping[str, Any] | None = None, publish_source: Any = None,
                   provider_inputs: Any = None):
    """Prepare and compile one request from its file map: CPU only. Returns (paths, preparation, compilation)."""
    from .compile import compile_preparation
    from .prepare import prepare_request

    # Check the supplied bytes before even a matching cached digest can
    # authorize temporary staging. Preparation rechecks the staged bytes.
    if request.pending_output_check:
        prepare_request(request, asset_map=files, out_dir=destination, frozen_source=frozen_source,
                        _output_check_only=True)

    # An existing conform belongs to the previously sealed request and input bytes.
    # Check custody before materialization can overwrite any staged asset.
    preparation_dir = destination
    if (destination.parent / STATE_NAME).exists() or (destination / "conformed-source").exists():
        try:
            previous = load_build_state(destination.parent)
            identities = previous["preparation"]["input_assets"]
            expected_ids = list(_asset_ids(request))
            if request.value.get("version") == 2:
                expected_ids.extend(f"h3-original:{item['occurrence_id']}" for item in request.value["media"]
                                    if item.get("role") == "timeline" and item.get("modality") == "video"
                                    and f"h3-original:{item['occurrence_id']}" in files)
            same_inputs = {row["asset"] for row in identities} == set(expected_ids) and all(
                isinstance(files.get(row["asset"]), str)
                and _file_sha256(Path(files[row["asset"]]).expanduser().resolve(strict=True)) == row["sha256"]
                for row in identities
            )
            if previous["request_digest"] != request.digest or not same_inputs:
                raise ValueError("different request or input bytes")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise PreparationError("output directory already exists for a different or unsealed build") from exc
        preparation_dir = Path(tempfile.mkdtemp(prefix="preparation-", dir=destination))
    paths, identities = materialize_file_map(request, files, destination / "assets",
                                             frozen_source=frozen_source)
    preparation = prepare_request(request, asset_map=paths, out_dir=preparation_dir, frozen_source=frozen_source,
                                  provider_inputs=provider_inputs)
    paths = {str(item["asset"]): str(item["path"]) for item in preparation["assets"]}
    preparation["input_assets"] = identities
    if publish_source is not None and frozen_source is not None:
        raise PreparationError("worker handoff cannot publish a prepared source again")
    if publish_source is not None and preparation.get("source_conform"):
        prepared_request = H3Request(value=preparation["request"], digest=preparation["request_digest"])
        source_id = _authoritative_source_asset_id(prepared_request)
        source = Path(paths[source_id])
        expected = preparation["source_conform"]["output"]["sha256"]
        published_path, descriptor = publish_source(source, expected)
        published_path = Path(published_path).resolve()
        if not published_path.is_file() or hashlib.sha256(published_path.read_bytes()).hexdigest() != expected:
            raise PreparationError("reopened managed H3 source digest mismatch")
        if not isinstance(descriptor, Mapping) or descriptor.get("digest") != "sha256:" + expected:
            raise PreparationError("managed H3 source descriptor digest mismatch")
        for record in preparation["assets"]:
            if record["asset"] == source_id:
                record["path"] = str(published_path)
                record["size"] = published_path.stat().st_size
        paths[source_id] = str(published_path)
        preparation["managed_source"] = dict(descriptor)
    compilation = compile_preparation(preparation, out_dir=destination / "compile")
    return paths, preparation, compilation


# The name the planner and the bundle-based transform used for the same stage.
_compile_stages = compile_stages


def save_build_state(directory: Path, *, request: H3Request, document: Mapping[str, Any], preparation: Mapping[str, Any],
                     source: str | None, plan: Mapping[str, Any],
                     reference_assets: Mapping[str, Mapping[str, Any]] | None = None) -> Path:
    """What ``after_outputs`` needs, written once by ``build`` into the shared job directory."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / STATE_NAME
    path.write_text(json.dumps(json_times({"request": document, "request_digest": request.digest,
                                "preparation": preparation, "source": source, "plan": plan,
                                "reference_assets": reference_assets or {}}),
                               sort_keys=True), encoding="utf-8")
    return path


def _load_compilation(preparation: Mapping[str, Any]) -> dict[str, Any]:
    """Read and reconcile a manifest; its locator never supplies authority."""
    from .compile import _canonical_bytes

    record = preparation.get("compiled")
    try:
        if not isinstance(record, Mapping) or set(record) != {"manifest_path", "compilation_digest"}:
            raise ValueError("H3 build has no compilation manifest handoff")
        manifest = json.loads(Path(record["manifest_path"]).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("H3 compilation manifest must be an object")
        payload = {key: value for key, value in manifest.items()
                   if key not in {"workflow", "managed_assets", "compilation_digest", "manifest_path"}}
        payload["workflow"] = {name: {"sha256": row["sha256"]}
                               for name, row in manifest["workflow"].items()}
        if "managed_assets" in manifest:
            managed = manifest["managed_assets"]
            payload["managed_assets"] = {"sha256": managed["sha256"], "manifest": managed["manifest"]}
        digest = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
        if digest != record["compilation_digest"] or digest != manifest.get("compilation_digest"):
            raise ValueError("H3 compilation manifest digest differs from its build handoff")
        return manifest
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("H3 compilation manifest is missing or malformed") from exc


def build_commitment_proposal(state: Mapping[str, Any], *,
                              compilation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compute a proposal, which becomes authority only at host admission."""
    from h3.engine_facts import facts

    from .custody_payload import build_payload, payload_digest

    manifest = compilation if compilation is not None else _load_compilation(state["preparation"])
    # The host resolves the selected deployment afresh. Verification recomputes
    # through this same path and never accepts a worker-supplied seal.
    bind_seal = getattr(facts(), "bind_deployment_seal", None)
    if not callable(bind_seal):
        raise ValueError("the engine cannot bind the deployment seal to this build")
    return bind_seal({"version": 1, "namespace": "steerable_motion.build.v1",
                      "digest": payload_digest(build_payload(state, manifest)),
                      "output_roles": ["vibecomfy_run:0"]})


def verify_build_execution_context(state: Mapping[str, Any], context: Mapping[str, Any], *,
                                   compilation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compare against the host's admitted context, never worker-saved fields."""
    keys = {"version", "namespace", "expected_digest", "task_id", "attempt_id", "output_role"}
    if (not isinstance(context, Mapping) or set(context) != keys
            or type(context.get("version")) is not int or context["version"] != 1
            or any(not isinstance(context.get(key), str) or not context[key]
                   for key in keys - {"version"})):
        raise ValueError("H3 requires a complete trusted build execution context")
    proposal = build_commitment_proposal(state, compilation=compilation)
    if (context["namespace"] != proposal["namespace"]
            or context["output_role"] not in proposal["output_roles"]
            or context["expected_digest"] != proposal["digest"]):
        raise ValueError("H3 worker build differs from the admitted build commitment")
    return {**{key: context[key] for key in keys - {"expected_digest"}},
            "computed_digest": proposal["digest"]}


def load_build_state(directory: Path, *, execution_context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(directory) / STATE_NAME
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"h3 build state is missing or unreadable ({path}); after_outputs runs after build "
                         "in the same job directory") from exc
    request = normalize_request(state["request"])
    if request.digest != state["request_digest"]:
        raise ValueError("h3 build state does not match its request digest; rebuild this request")
    preparation = state["preparation"]
    from .prepare import validate_prepared_permissions, validate_resolved_job
    validate_resolved_job(preparation)
    if (request.digest != preparation.get("intent_digest")
            or stable_digest(request.value) != stable_digest(preparation.get("intent"))):
        raise ValueError("H3 outer request differs from admitted original intent")
    plan = state.get('plan', {})
    compiled = ("compiled" in preparation or bool(plan) or execution_context is not None)
    if compiled:
        compilation = _load_compilation(preparation)
        validate_prepared_permissions(preparation, compilation=compilation)
        if (plan.get("compilation_digest") != compilation["compilation_digest"]
                or plan.get("workflow_members") != {name: row["sha256"] for name, row in compilation["workflow"].items()}
                or plan.get("workflow_inputs_sha256") != stable_digest(compilation["workflow_inputs"])):
            raise ValueError("H3 saved plan differs from its compilation manifest")
    if plan.get('compilation_digest'):
        from providers.contributions import selected_provider_metadata, snapshot_from_job
        snapshot = snapshot_from_job(preparation['job'])
        if (plan.get('contribution_snapshot_digest') != snapshot.digest
                or plan.get('providers') != selected_provider_metadata(snapshot)
                or plan.get('resolved_job') != preparation['job']
                or plan.get('provider_requirements') != snapshot.as_dict()['node_requirements']
                or plan.get('provider_model_requirements') != snapshot.as_dict()['model_requirements']):
            raise ValueError('H3 build state provider view differs from its admitted contribution snapshot')
    if compiled:
        # An uncompiled preparation can still be round-tripped by local
        # planning tools. An admitted context always requires compiled bytes.
        from .custody_payload import build_payload
        build_payload(state, compilation)
        for reference in state.get("reference_assets", {}).values():
            member = (Path(directory) / "managed" / reference["member"]).resolve()
            if (not member.is_relative_to((Path(directory) / "managed").resolve())
                    or _file_sha256(member) != reference["sha256"]):
                raise ValueError("H3 extracted reference bytes differ from their compiled identity")
        if execution_context is not None:
            state["verified_build_commitment"] = verify_build_execution_context(
                state, execution_context, compilation=compilation)
    if preparation["request"].get("version") == 2:
        preparation["request"] = read_prepared_request(
            preparation["request"], preparation["request_digest"], require_normalized_v2=True,
        ).value
    return {**state, "request_object": request}


def _vhs_frame_count(path: Path, *, start_time: float, frame_load_cap: int,
                     ffmpeg: str | None = None) -> int:
    """Count frames through the pinned VHS FFmpeg seek, fps and cap path.

    Mirrors ComfyUI-VideoHelperSuite ``ffmpeg_frame_generator`` at commit
    4ee72c065db22c9d96c2427954dc69e7b908444b: input seek plus four-second
    output seek for starts over 4s, otherwise output seek; ``fps=24`` and the
    optional ``frame_load_cap``. The framehash muxer counts decoded output
    frames without retaining temporary media bytes.
    """
    executable = ffmpeg or shutil.which("ffmpeg")
    if not executable:
        raise FileNotFoundError("ffmpeg is unavailable")
    args_input = ["-i", str(path)]
    # VHS probes first and forces libvpx-vp9 for VP9 streams, then probes again
    # with that decoder before building its timestamp/filter command.
    dummy = [executable, *args_input, "-c", "copy", "-frames:v", "1", "-f", "null", "-"]
    probe = subprocess.run(dummy, check=True, capture_output=True, text=False, timeout=30)
    lines = probe.stderr.decode("utf-8", errors="replace")
    input_report = lines.split("Output #", 1)[0]
    video_streams = re.findall(r"^\s*Stream #[^\n]*Video:", input_report, flags=re.MULTILINE)
    if len(video_streams) > 1:
        raise UnsupportedVHSFrameTopology("multiple_video_streams")
    if "Video: vp9 " in lines:
        args_input = ["-c:v", "libvpx-vp9", *args_input]
        dummy = [executable, *args_input, "-c", "copy", "-frames:v", "1", "-f", "null", "-"]
        probe = subprocess.run(dummy, check=True, capture_output=True, text=False, timeout=30)
        lines = probe.stderr.decode("utf-8", errors="replace")
        input_report = lines.split("Output #", 1)[0]
        video_streams = re.findall(r"^\s*Stream #[^\n]*Video:", input_report, flags=re.MULTILINE)
        if len(video_streams) > 1:
            raise UnsupportedVHSFrameTopology("multiple_video_streams")
    post_seek: list[str] = []
    if start_time > 0:
        if start_time > 4:
            args_input = ["-ss", str(start_time - 4), *args_input]
            post_seek = ["-ss", "4"]
        else:
            post_seek = ["-ss", str(start_time)]
    command = [executable, "-v", "error", "-an", *args_input, "-pix_fmt", "rgba64le", *post_seek,
               "-vf", "fps=fps=24"]
    if frame_load_cap > 0:
        command.extend(["-frames:v", str(frame_load_cap)])
    command.extend(["-f", "framehash", "-"])
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    return sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in result.stdout.splitlines())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _settled_reference_view(reference_view: Mapping[str, Any], *, reference_assets: Mapping[str, Mapping[str, Any]],
                            workdir: Path, ffmpeg: str | None = None,
                            composition: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the sealed view plus counts derived by re-decoding its bound bytes.

    Failed path, custody, hash, or decode checks stay explicitly unqualified;
    a dry-run metadata estimate is never promoted into a settled count.
    """
    from copy import deepcopy

    from .prepare import _retained_video_frames

    settled = deepcopy(dict(reference_view))
    audio_view = settled.get("audio")
    composition_audio = composition.get("exact_audio") if isinstance(composition, Mapping) else None
    actual_spans = composition_audio.get("delivered_spans") if isinstance(composition_audio, Mapping) else None
    if isinstance(audio_view, dict) and isinstance(actual_spans, list):
        audio_view["actual_delivered_sample_spans"] = deepcopy(actual_spans)
    target = settled.get("target_frame_cap")
    root = Path(workdir).resolve()
    managed_candidate = root / "managed"
    managed_root = None
    managed_root_reason = None
    if managed_candidate.is_symlink():
        managed_root_reason = "managed_reference_asset_root_symlink"
    else:
        try:
            resolved_root = managed_candidate.resolve(strict=True)
            if not resolved_root.is_dir() or not resolved_root.is_relative_to(root):
                managed_root_reason = "managed_reference_asset_root_outside_custody"
            else:
                managed_root = resolved_root
        except FileNotFoundError:
            managed_root_reason = "managed_reference_asset_root_missing"
    executable = ffmpeg or shutil.which("ffmpeg")
    for reference in settled.get("references", []):
        if not isinstance(reference, dict) or reference.get("modality") != "video":
            continue
        input_binding = reference.get("input_binding")
        input_binding = input_binding if isinstance(input_binding, Mapping) else {}
        binding = input_binding.get("binding")
        record = reference_assets.get(binding) if isinstance(binding, str) else None
        reason = managed_root_reason
        frame_count = None
        if reason is None and ("start_time" not in input_binding or "frame_load_cap" not in input_binding):
            reason = "vhs_binding_parameters_unavailable"
        if reason is None and not isinstance(record, Mapping):
            reason = "managed_reference_asset_unavailable"
        elif reason is None and (not isinstance(record.get("member"), str) or not isinstance(record.get("sha256"), str)):
            reason = "managed_reference_asset_unavailable"
        elif reason is None and (type(target) is not int or target < 1):
            reason = "h3_target_frame_cap_unavailable"
        elif reason is None and not executable:
            reason = "ffmpeg_unavailable"
        elif reason is None:
            candidate = managed_root / record["member"]
            try:
                member_path = Path(record["member"])
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError("managed reference member is not a relative custody path")
                cursor = managed_root
                for part in member_path.parts:
                    cursor = cursor / part
                    if cursor.is_symlink():
                        raise ValueError("managed reference member traverses a symlink")
                try:
                    path = candidate.resolve(strict=True)
                except FileNotFoundError:
                    reason = "managed_reference_asset_missing"
                    raise
                if not path.is_relative_to(managed_root) or candidate.is_symlink() or not path.is_file():
                    raise ValueError("managed reference asset is outside job custody")
                digest = _file_sha256(path)
                if digest != record.get("sha256"):
                    raise ValueError("managed reference asset hash differs from compilation manifest")
                start_time = input_binding["start_time"]
                frame_load_cap = input_binding["frame_load_cap"]
                if isinstance(start_time, bool) or not isinstance(start_time, (int, float)) or not math.isfinite(start_time) or start_time < 0:
                    raise ValueError("invalid VHS start_time")
                if type(frame_load_cap) is not int or frame_load_cap < 0:
                    raise ValueError("invalid VHS frame_load_cap")
                frame_count = _vhs_frame_count(path, start_time=float(start_time),
                                               frame_load_cap=frame_load_cap,
                                               ffmpeg=ffmpeg)
            except FileNotFoundError:
                if reason is None:
                    reason = "ffmpeg_unavailable"
            except subprocess.TimeoutExpired:
                reason = "ffmpeg_redecode_timeout"
            except subprocess.CalledProcessError:
                reason = "ffmpeg_redecode_failed"
            except UnsupportedVHSFrameTopology:
                reason = "multiple_video_streams_unqualified"
            except (OSError, ValueError, TypeError, subprocess.SubprocessError):
                # Do not persist command arguments or scratch locators in the
                # settled result; they can include the local bound-file path.
                reason = "bound_reference_redecode_unavailable"
        retained = _retained_video_frames(frame_count, target) if frame_count is not None else None
        if retained is None:
            reference["retained_picture_frames_derived"] = {
                "status": "unqualified", "reason": reason or "decoded_frames_below_h3_minimum",
                "kind": "derived_pinned_node_rule_unavailable",
            }
            continue
        reference["retained_picture_frames_derived"] = {
            "value": retained,
            "status": "derived",
            "kind": "derived_pinned_node_rule",
            "input_frame_count": frame_count,
            "input_sha256": record["sha256"],
            "basis": "CPU re-decode of the SHA-256 verified managed reference using pinned VHS seek, force_rate=24, and frame_load_cap semantics",
            "conformance": "not_conformed",
            "target_frame_cap": target,
            "alignment": "5 + 17k",
            "rule_source": "ComfyUI@6bfaacc67c2103481e5f0c84d75257cd0581d86a:comfy_extras/nodes_minimax_h3.py:324-332",
            "loader_source": "ComfyUI-VideoHelperSuite@4ee72c065db22c9d96c2427954dc69e7b908444b:videohelpersuite/load_video_nodes.py:216-246",
            "decoder_source": "ComfyUI-VideoHelperSuite@4ee72c065db22c9d96c2427954dc69e7b908444b:videohelpersuite/load_video_nodes.py:170-193",
        }
    return settled
