"""Compile honest H3 audiovisual requests into sealed VibeComfy bindings."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import asdict, is_dataclass, replace
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from h3.engine_facts import facts
from .errors import CompilationError
from .managed_assets import _canonical_bytes, _write_asset_bundle
from .request import H3Request, H3RequestError, normalize_request
from .request_v2 import (
    CHARACTER_SWAP_ID,
    _settings,
    json_times,
    read_prepared_request,
    v1_native_settings,
)
from h3.timing import plan_continuation, temporal_group_span

_PROFILE_ID = "steerable_motion.native.v2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pack_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolved_request(preparation: Mapping[str, Any]) -> H3Request:
    if preparation.get("kind") != "steerable_motion_preparation":
        raise CompilationError("preparation.kind must be steerable_motion_preparation")
    if preparation.get("status") != "prepared" or preparation.get("runtime_submission") != "eligible":
        raise CompilationError("preparation is not eligible for runtime submission")
    raw = preparation.get("request")
    if not isinstance(raw, Mapping):
        raise CompilationError("preparation is missing its normalized request")
    expected_digest = preparation.get("request_digest")
    if isinstance(raw, Mapping) and raw.get("version") == 2:
        try:
            request = read_prepared_request(raw, expected_digest, require_normalized_v2=True)
        except H3RequestError as exc:
            raise CompilationError(str(exc)) from exc
    else:
        request = normalize_request(raw)
        if request.digest != expected_digest:
            raise CompilationError("preparation request digest does not match its request")
    return request


def _asset_paths(preparation: Mapping[str, Any]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    records = preparation.get("assets")
    if not isinstance(records, list):
        raise CompilationError("preparation.assets must be an array")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or not isinstance(record.get("asset"), str):
            raise CompilationError(f"preparation.assets[{index}] is malformed")
        asset_id = str(record["asset"])
        if record.get("status") != "resolved" or not isinstance(record.get("path"), str):
            raise CompilationError(f"asset {asset_id!r} is unresolved")
        path = Path(record["path"]).expanduser().resolve()
        if path.is_symlink() or not path.is_file():
            raise CompilationError(f"asset {asset_id!r} is not a regular file")
        if record.get("sha256") != _sha256(path) or record.get("size") != path.stat().st_size:
            raise CompilationError(f"asset {asset_id!r} changed after preparation")
        previous = result.get(asset_id)
        if previous is not None and previous != path:
            raise CompilationError(f"asset {asset_id!r} resolves to multiple files")
        result[asset_id] = path
    return result


def _asset_member(binding: str, path: Path, digest: str) -> str:
    suffix = path.suffix.lower()
    safe = "".join(character if character.isalnum() or character in "._-" else "-" for character in path.stem).strip(".-")
    safe = safe or binding.replace("/", "-") or "asset"
    return f"assets/{digest[:16]}-{safe}{suffix}"


def _copy_workflow_bundle(resource_root: Path, destination: Path) -> dict[str, Path]:
    members = {name: resource_root / name for name in ("workflow.py", "workflow.vibe.json", "source.json")}
    for name, member in members.items():
        if not member.is_file():
            raise CompilationError(f"selected packaged workflow is missing {name}")
    destination.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, Path] = {}
    for name, source in members.items():
        target = destination / name
        shutil.copy2(source, target)
        if _sha256(target) != _sha256(source):
            raise CompilationError(f"copied workflow member {name} failed integrity validation")
        frozen[name] = target
    return frozen


def _member_by_binding(manifest: Mapping[str, Any]) -> dict[str, str]:
    records = manifest.get("assets")
    if not isinstance(records, list):
        raise CompilationError("managed asset manifest is malformed")
    return {str(record["binding"]): PurePosixPath(str(record["member"])).name for record in records}


def _reference_port_order(selected: tuple[str, ...], modalities: Mapping[str, str]) -> tuple[tuple[str, ...], ...]:
    """Compare effective slots, deduplicated in first-use order per modality."""
    unique = tuple(dict.fromkeys(selected))
    return tuple(tuple(name for name in unique if modalities[name] == modality)
                 for modality in ("image", "video", "audio"))


def _conditioning_rows(request: H3Request, assets: Mapping[str, Path], *, selected: tuple[str, ...] | None = None) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    """Resolve occurrence identity in the same order as the target node's ports."""
    references = [item for item in request.value["media"]
                  if item["role"] == "reference" and item.get("use") != "replacement"]
    for item in references:
        if item.get("modality") not in {"image", "video", "audio"}:
            raise CompilationError(f"conditioning occurrence {item['occurrence_id']!r} has unresolved modality; declare image, video, or audio")
    if selected is not None:
        by_occurrence = {item["occurrence_id"]: item for item in references}
        references = [by_occurrence[occurrence] for occurrence in dict.fromkeys(selected)]
    rows: list[dict[str, Any]] = []
    bindings: dict[str, Path] = {}
    audio_number = 0
    for modality, prefix, label in (("image", "reference", "Picture"), ("video", "video_reference", "Video"), ("audio", "audio_reference", "Audio")):
        items = [item for item in references if item.get("modality") == modality]
        for index, item in enumerate(items):
            binding = f"{prefix}_{index}"
            asset = str(item["asset"])
            if asset not in assets:
                raise CompilationError(f"reference {item['occurrence_id']!r} asset {asset!r} is missing from preparation")
            bindings[binding] = assets[asset]
            if modality == "audio":
                audio_number += 1
                number = audio_number
            else:
                number = index + 1
            input_binding: dict[str, Any] = {"binding": binding, "port": f"ref_{modality if modality != 'image' else 'image'}s.ref_{modality}_{index}"}
            row = {"occurrence": item["occurrence_id"], "modality": modality,
                   "trim": json_times(item.get("range")), "input_binding": input_binding,
                   "tag": f"<{label} {number}>"}
            if modality == "video":
                raw = item.get("range")
                resolved = item.get("resolved_range")
                input_binding.update(start_time=float(raw[0]) if isinstance(raw, list) else 0.0,
                           frame_load_cap=int(resolved[1]) - int(resolved[0]) if isinstance(resolved, list) else 0,
                           audio=item.get("audio", True))
                if input_binding["audio"]:
                    audio_number += 1
                    input_binding["soundtrack"] = {"port": f"ref_video_audios.ref_video_audio_{index}", "tag": f"<Audio {audio_number}>"}
            elif modality == "audio":
                input_binding["resolved_range"] = item.get("resolved_range")
            rows.append(row)
    labels = {row["tag"] for row in rows} | {row["input_binding"]["soundtrack"]["tag"] for row in rows if "soundtrack" in row["input_binding"]}
    for tag in re.findall(r"<(?:Picture|Video|Audio) [0-9]+>", request.value["prompt"]):
        if tag not in labels:
            raise CompilationError(f"prompt reference tag {tag} has no effective binding")
    return rows, bindings


def _conditioning_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe the one effective row list without restating declared inputs."""
    counts = {modality: sum(row["modality"] == modality for row in rows) for modality in ("image", "video", "audio")}
    audio_tags = [row["input_binding"]["soundtrack"]["tag"] for row in rows
                  if "soundtrack" in row["input_binding"]]
    audio_tags.extend(row["tag"] for row in rows if row["modality"] == "audio")
    return {"effective_reference_count": len(rows),
            "effective_reference_order": [row["occurrence"] for row in rows],
            "reference_modality_counts": counts, "effective_audio_tags": audio_tags}

def _with_v2_intent(inputs: Any, request: H3Request) -> Any:
    """Attach the normalized placed items and edit grants to the shared record."""
    from dataclasses import replace

    value = request.value
    placed = tuple(dict(item) for item in value["media"]
                   if item.get("role") == "timeline" or item.get("use") == "replacement")
    grants = []
    occurrence_by_id = {item.get("id", item["occurrence_id"]): item["occurrence_id"] for item in value["media"]}
    for item in value["media"]:
        for edit in item.get("edit", []):
            if edit.get("action") == "preserve":
                continue
            grants.append({"stream": edit["stream"], "interval": edit["during"],
                           "source_occurrence": item["occurrence_id"], "region_raster": edit.get("mask"),
                           "strength": float(edit.get("strength", 1)),
                           "seed": edit.get("seed", inputs.sampling["seed"]),
                           "references": [occurrence_by_id[name] for name in edit["guides"]] if "guides" in edit else [row["occurrence"] for row in inputs.conditioning]})
    for item in placed:
        if item.get("role") == "timeline" and item.get("modality") == "image":
            for stream, interval in (("video", [1 / 24, value["duration"]]), ("audio", [0, value["duration"]])):
                grants.append({"stream": stream, "interval": interval, "source_occurrence": item["occurrence_id"],
                               "region_raster": None, "strength": 1.0, "seed": inputs.sampling["seed"],
                               "references": [row["occurrence"] for row in inputs.conditioning] if stream == "video" else []})
    if not any(item.get("role") == "timeline" for item in value["media"]):
        grants.append({"stream": "av", "interval": [0, value["duration"]], "source_occurrence": None,
                       "region_raster": None, "strength": 1, "seed": inputs.sampling["seed"],
                       "references": [row["occurrence"] for row in inputs.conditioning]})
    return replace(inputs, placed=placed, grants=tuple(grants))


def _compile_manifest(
    *,
    request: H3Request,
    destination: Path,
    resource_root: Path,
    workflow_inputs: dict[str, Any],
    asset_bindings: Mapping[str, Path],
    capabilities: Mapping[str, Any],
    limitations: list[str],
    asset_lineage: Mapping[str, Any] | None = None,
    continuation_timing: Mapping[str, Any] | None = None,
    profile_id: str = _PROFILE_ID,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from h3.generation import DEFAULT_SIZE

    public_generation = capabilities.get("public_generation")
    if not isinstance(public_generation, Mapping):
        raise CompilationError("selected H3 graph is missing its sealed public generation contract")
    selectors = public_generation.get("selectors")
    if not isinstance(selectors, list) or not selectors:
        raise CompilationError("sealed H3 generation contract must declare at least one public selector")
    frozen = _copy_workflow_bundle(resource_root, destination / "workflow-bundle")
    managed_path = destination / "managed-assets.zip"
    asset_manifest = (_write_asset_bundle(
        managed_path, asset_bindings, workflow_inputs=workflow_inputs, lineage=asset_lineage,
    ) if asset_bindings else None)
    graph_identity = {name: {"path": str(frozen[name]), "sha256": _sha256(frozen[name])} for name in sorted(frozen)}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "steerable_motion_compilation",
        "status": "compiled",
        "profile": profile_id,
        "request_digest": request.digest,
        "size": dict(request.value.get("canvas") or {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}),
        "workflow": graph_identity,
        "workflow_inputs": workflow_inputs,
        "capabilities": dict(capabilities),
        "limitations": limitations,
    }
    if asset_manifest is not None:
        manifest["managed_assets"] = {"path": str(managed_path), "sha256": _sha256(managed_path), "manifest": asset_manifest}
    if extra_manifest:
        manifest.update(dict(extra_manifest))
    if continuation_timing is not None:
        manifest["continuation_timing"] = dict(continuation_timing)
    digest_payload = {
        **{key: value for key, value in manifest.items() if key not in {"workflow", "managed_assets", "compilation_digest"}},
        "workflow": {name: {"sha256": value["sha256"]} for name, value in graph_identity.items()},
        **({"managed_assets": {"sha256": manifest["managed_assets"]["sha256"], "manifest": asset_manifest}} if asset_manifest is not None else {}),
    }
    manifest["compilation_digest"] = hashlib.sha256(_canonical_bytes(digest_payload)).hexdigest()
    manifest_path = destination / "compilation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _v1_native_settings(overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _settings(v1_native_settings(overrides))


# Assumes white-on-black grayscale masks (white = edited region). Manager
# decision; revisit if the real masks carry the region in alpha.
_MASK_CHANNEL = "red"


def _raster_cells(frames: int) -> list[tuple[int, int]]:
    """Return the canonical ``1,4,4,4,4`` temporal cells covering ``frames`` frames.

    A grant raster holds one frame per delivered canvas frame at the start of the
    sampled run, so its last cell may be shorter than the run's own cell; the run
    padding beyond it belongs to the graph and is never granted here.
    """
    cells: list[tuple[int, int]] = []
    start = 0
    while start < frames:
        stop = min(temporal_group_span(start)[1], frames)
        cells.append((start, stop))
        start = stop
    return cells


def _cell_aligned_window(during: tuple[int, int], *, frames: int) -> tuple[int, int]:
    """Widen an authored edit window to the temporal cells the sampler can hold.

    The pinned node reduces ``source_mask`` with ``max`` over each canonical cell,
    so a window boundary inside a cell is not representable: the raster the
    sampler receives carries the whole boundary cell, and the emitted window says
    so instead of leaving the node to widen it silently.
    """
    start, end = during
    cells = _raster_cells(frames)
    return (min((cell[0] for cell in cells if cell[1] > start), default=start),
            max((cell[1] for cell in cells if cell[0] < end), default=end))



def _bounded_edit_mask(path: Path, *, kind: str, frames: int, during: tuple[int, int], destination: Path) -> Path:
    """Bound spatial permissions to the edit interval before the existing loader.

    This is mask preprocessing, not another sampling or execution path. FFV1
    retains exact mask pixels; bitexact flags make the sealed asset repeatable.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CompilationError("bounded native edit masks require ffmpeg")
    target = destination / "bounded-mask.mkv"
    start, end = during
    inputs = ["-loop", "1", "-framerate", "24"] if kind == "image" else []
    try:
        subprocess.run([
            ffmpeg, "-v", "error", "-y", "-fflags", "+bitexact", *inputs, "-i", str(path),
            "-vf", f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='lt(n,{start})+gte(n,{end})'",
            "-frames:v", str(frames), "-an", "-fflags", "+bitexact", "-map_metadata", "-1", "-c:v", "ffv1",
            "-flags:v", "+bitexact", "-threads", "1", "-level", "3", "-pix_fmt", "gbrp" if kind == "video" else "gray", str(target),
        ], check=True, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompilationError(f"cannot bound native edit mask to its interval: {exc}") from exc
    return target


def _combined_strength_mask(grants: list[tuple[Path, str, tuple[int, int], float, str]], *, frames: int, destination: Path, size: tuple[int, int]) -> Path:
    """Rasterize group-constant ``max`` grant permission into a lossless video.

    The pinned node reduces ``source_mask`` over each canonical ``1,4,4,4,4``
    temporal cell with ``max``, so a per-frame raster would let one granted frame
    of a cell reopen the neighbouring frames the creator never granted. Every cell
    is therefore pooled by ``max`` and the pooled cell is written back across all
    of its frames: the kept reducer is an identity, and the emitted raster is
    exactly the permission the sampler applies.
    """
    from PIL import Image, ImageChops

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise CompilationError("regions per pass: combined masks require ffmpeg")
    output = destination / "sampler-strength-mask.mkv"
    width, height = size
    readers: list[subprocess.Popen[bytes] | None] = []
    static: list[Any] = []
    for path, kind, _, _, _ in grants:
        if kind == "image":
            with Image.open(path) as image:
                static.append(image.convert("RGB").getchannel("R"))
            readers.append(None)
        else:
            static.append(None)
            readers.append(subprocess.Popen([ffmpeg, "-v", "error", "-i", str(path),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
    writer = None
    if len(grants) > 1:
        writer = subprocess.Popen([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
            "-s", f"{width}x{height}", "-r", "24", "-i", "-", "-frames:v", str(frames), "-an", "-c:v", "ffv1",
            "-threads", "1", "-level", "3", "-pix_fmt", "gray", str(output)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    survived = [False] * len(grants)
    try:
        for start, stop in _raster_cells(frames):
            cell = Image.new("L", size)
            for frame in range(start, stop):
                for index, (path, kind, (first, last), strength, name) in enumerate(grants):
                    if kind == "video":
                        reader = readers[index]
                        if reader is None or reader.stdout is None:
                            raise CompilationError(f"grant {name} mask reader is unavailable")
                        data = reader.stdout.read(width * height * 3)
                        if len(data) != width * height * 3:
                            raise CompilationError(f"grant {name} mask video is short or has the wrong dimensions")
                        if not data[::3] == data[1::3] == data[2::3]:
                            raise CompilationError(f"grant {name} mask video frame {frame}: Color mask channels disagree")
                        support = Image.frombytes("RGB", size, data).getchannel("R")
                        if any(value not in (0, 255) for _, value in support.getcolors(maxcolors=256)):
                            raise CompilationError(f"grant {name} mask red permission must be binary (0 or 255)")
                    else:
                        support = static[index]
                    if not first <= frame < last or strength == 0:
                        continue
                    # The raster is checked at the strength the sampler applies, so
                    # a grant too faint to survive 8-bit quantization is refused
                    # rather than silently shipped as an empty permission.
                    weight = support.point(lambda pixel: round(pixel * strength))
                    if not survived[index]:
                        # The pinned node samples bilinearly with align_corners=False
                        # at 16x reduction: each token samples these four centres.
                        pixels = weight.tobytes()
                        survived[index] = any(
                            any(pixels[(y + dy) * width + 7 + dx:(y + dy + 1) * width:16])
                            for y in range(7, height - 1, 16) for dy in (0, 1) for dx in (0, 1)
                        )
                    cell = ImageChops.lighter(cell, weight)
            if writer:
                if writer.stdin is None:
                    raise CompilationError("regions per pass: mask writer is unavailable")
                # Broadcast the pooled cell across its own frames: the max reducer
                # then has nothing left to lift.
                writer.stdin.write(cell.tobytes() * (stop - start))
            elif grants[0][1] != "video" and (survived[0] or grants[0][3] == 0):
                break
        if writer:
            if writer.stdin is None:
                raise CompilationError("regions per pass: mask writer is unavailable")
            writer.stdin.close()
            if writer.wait() != 0:
                raise CompilationError("regions per pass: could not encode sampler strength mask")
    except (OSError, BrokenPipeError) as exc:
        raise CompilationError(f"regions per pass: cannot rasterize sampler masks: {exc}") from exc
    finally:
        for reader in readers:
            if reader is not None:
                if reader.stdout:
                    reader.stdout.close()
                reader.terminate()
                reader.wait()
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait()
    for index, (_, _, _, strength, name) in enumerate(grants):
        if strength > 0 and not survived[index]:
            raise CompilationError(f"grant {name} vanishes on the model grid")
    return output


def _audio_time_mask(grants: list[tuple[int, int, float]], fixed: list[tuple[int, int]], *,
                     frames: int, destination: Path) -> tuple[Path, list[float], list[float]]:
    """Integrate the audio mask on the native 40 Hz grid and transport it losslessly.

    The H3 audio latent ticks at 40 Hz, so a ``frames``-long sampled run carries
    ``Ta = round(frames * 40 / 24)`` ticks and each tick covers exactly 1,200
    samples of 48 kHz PCM. The creator's sample grants are integrated directly on
    that grid: there is no 24 fps intermediate and no linear resampling, so the
    scalars the paired setter receives are the ticks the grants describe. A tick
    that runs past the sampled source is integrated over the samples the source
    has. Fixed audio has priority, generated overlaps use the maximum strength,
    and the internal H3 padding has zero generation weight. Quantization is
    1/65535.
    """
    import struct

    from h3.generation import (H3_AUDIO_SAMPLES_PER_FRAME, H3_AUDIO_SAMPLES_PER_TICK,
                               H3_AUDIO_TICK_HZ, audio_tick_count)

    ticks = audio_tick_count(frames)
    source_samples = frames * H3_AUDIO_SAMPLES_PER_FRAME
    requested = []
    quantized = []
    raw = bytearray()
    for tick in range(ticks):
        first = tick * H3_AUDIO_SAMPLES_PER_TICK
        last = min(first + H3_AUDIO_SAMPLES_PER_TICK, source_samples)
        edges = {first, last}
        for start, end, _strength in grants:
            if start < last and end > first:
                edges.update((max(first, start), min(last, end)))
        for start, end in fixed:
            if start < last and end > first:
                edges.update((max(first, start), min(last, end)))
        ordered = sorted(edges)
        weighted = 0.0
        for start, end in zip(ordered, ordered[1:]):
            if any(a < end and b > start for a, b in fixed):
                continue
            weight = max((strength for a, b, strength in grants if a < end and b > start), default=0.0)
            weighted += (end - start) * weight
        value = weighted / (last - first)
        code = round(value * 65535)
        requested.append(value)
        quantized.append(code / 65535)
        raw.extend(struct.pack("<HHH", code, code, code) * 64)
    output = destination / "audio-time-mask.mkv"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb48le",
               "-video_size", "8x8", "-framerate", str(H3_AUDIO_TICK_HZ), "-i", "-", "-fflags", "+bitexact",
               "-flags:v", "+bitexact", "-c:v", "ffv1",
               "-pix_fmt", "gbrp16le", str(output)]
    try:
        subprocess.run(command, input=bytes(raw), check=True, capture_output=True)
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-pix_fmt", "rgba64le",
                                  "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompilationError(f"could not encode or decode the managed audio mask: {exc}") from exc
    if len(decoded) != ticks * 8 * 8 * 8:
        raise CompilationError("managed audio mask tick count does not match the target")
    for tick, value in enumerate(quantized):
        pixels = decoded[tick * 512:(tick + 1) * 512]
        expected = round(value * 65535)
        if any(struct.unpack_from("<H", pixels, pixel * 8)[0] != expected for pixel in range(64)):
            raise CompilationError(f"managed audio mask tick {tick} failed lossless red-channel verification")
    return output, requested, quantized


def _prepare_source_grants(request: H3Request, assets: Mapping[str, Path], destination: Path, *,
                           spec: Any, passes: Any, video_passes: list[Any], audio_passes: list[Any],
                           operation: Any, frame_load_cap: int, canvas_size: tuple[int, int],
                           preparation: Mapping[str, Any] | None) -> dict[str, Any]:
    """Materialize only source context and grant artifacts; never build or sample."""
    from .compose import CompositionError, probe_mask
    from h3.generation import generation_timing
    from .spec import Region
    from h3.static_regions import resolve_static_region

    source = spec.source
    source_id = source.asset
    references_by_name = {item.name: item for item in spec.refs}
    # Resolve each static grant once at the request canvas for both consumers.
    regions = {region.name: region for region in spec.regions}
    destination.mkdir(parents=True, exist_ok=True)
    grant_masks = []
    for index, item in enumerate(video_passes):
        grant = item.operation
        region = regions[grant.region] if grant.region else Region("full-frame", box=(0, 0, *canvas_size), canvas=canvas_size)
        mask_kind = "image"
        if region.mask_asset:
            if region.mask_asset not in assets:
                raise CompilationError(f"native masked edit mask {region.mask_asset!r} is missing from preparation")
            try:
                mask_info = probe_mask(assets[region.mask_asset], mask_id=region.mask_asset)
            except CompositionError as exc:
                raise CompilationError(str(exc)) from exc
            mask_kind = str(mask_info["kind"])
            if mask_kind == "video":
                from .compose import _probe, _video_dimensions
                mask_width, mask_height = _video_dimensions(_probe(assets[region.mask_asset]), role="mask")
                if (mask_width, mask_height) != canvas_size:
                    raise CompilationError(
                        f"native masked edit mask video {region.mask_asset!r} is {mask_width}x{mask_height}; "
                        f"expected {canvas_size[0]}x{canvas_size[1]}"
                    )
                if region.threshold is not None:
                    raise CompilationError("thresholded moving masks are not supported by native masked edit")
                if int(mask_info["frames"]) != frame_load_cap:
                    raise CompilationError(f"native masked edit mask video {region.mask_asset!r} has {mask_info['frames']} frames; the source window loads {frame_load_cap}")
                mask_path = assets[region.mask_asset]
        if mask_kind == "image":
            try:
                resolved = resolve_static_region(region, width=canvas_size[0], height=canvas_size[1], assets=assets, authored_canvas=True,
                    polarity="black_preserve_white_edit" if region.mask_asset else None, threshold=region.threshold)
            except H3RequestError as exc:
                raise CompilationError(str(exc)) from exc
            mask_path = destination / ("resolved-mask.png" if index == 0 else f"resolved-mask-{index}.png")
            mask_path.write_bytes(resolved.mask_png)
        interval = (round(grant.during[0] * 24), round(grant.during[1] * 24))
        grant_masks.append((mask_path, mask_kind, interval, grant.strength, f"{source.occurrence_id or source_id}.edit[{index}]"))
    during = (round(operation.during[0] * 24), round(operation.during[1] * 24))
    static_union = len(grant_masks) > 1 and all(
        kind == "image" and (interval, strength) == (during, operation.strength)
        for _, kind, interval, strength, _ in grant_masks
    )
    sampler_strength = operation.strength
    if static_union:
        from PIL import Image, ImageChops

        union = Image.new("L", canvas_size)
        for path, _, _, _, _ in grant_masks:
            with Image.open(path) as raster:
                union = ImageChops.lighter(union, raster.convert("L"))
        first_path, *details = grant_masks[0]
        first_raster = destination / "resolved-mask-0.png"
        first_path.replace(first_raster)
        grant_masks[0] = (first_raster, *details)
        mask_path, mask_kind = first_path, "image"
        union.save(mask_path, format="PNG")
        _combined_strength_mask([(mask_path, mask_kind, during, sampler_strength, "static mask union")],
                                frames=frame_load_cap, destination=destination, size=canvas_size)
    elif len(grant_masks) > 1:
        mask_path = _combined_strength_mask(grant_masks, frames=frame_load_cap, destination=destination, size=canvas_size)
        mask_kind = "video"
        sampler_strength = 1.0
    else:
        _combined_strength_mask(grant_masks, frames=frame_load_cap, destination=destination, size=canvas_size)
        mask_path, mask_kind, _, _, _ = grant_masks[0]
    if (len(grant_masks) == 1 or static_union) and during != (0, frame_load_cap):
        mask_path = _bounded_edit_mask(mask_path, kind=mask_kind, frames=frame_load_cap,
                                       during=_cell_aligned_window(during, frames=frame_load_cap),
                                       destination=destination)
        mask_kind = "video"
        # Validate the exact transformed bytes that the managed graph receives.
        _combined_strength_mask([(mask_path, mask_kind, (0, frame_load_cap), sampler_strength, grant_masks[0][4])],
                                frames=frame_load_cap, destination=destination, size=canvas_size)
    mask_binding = "video_mask_0" if mask_kind == "video" else "mask_0"
    source_path = assets[source_id]
    still_source = request.value.get("version") == 2 and any(
        item.get("role") == "timeline" and item.get("modality") == "image" for item in request.value["media"])
    implicit_still_grant = still_source and not any(
        item.get("role") == "timeline" and any(edit.get("stream") == "video" for edit in item.get("edit", []))
        for item in request.value["media"])
    if still_source:
        source_path = destination / "prepared-still-source.mkv"
        command = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "24", "-i", str(assets[source_id]),
                   "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                   "-vf", f"scale={canvas_size[0]}:{canvas_size[1]}:flags=lanczos,format=gbrp",
                   "-frames:v", str(frame_load_cap), "-t", str(float(spec.duration)), "-fflags", "+bitexact",
                   "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-c:v", "ffv1", "-pix_fmt", "gbrp",
                   "-c:a", "pcm_s16le", str(source_path)]
        try:
            subprocess.run(command, check=True, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CompilationError(f"could not prepare timeline still source: {exc}") from exc
    bindings: dict[str, Path] = {"source_video": source_path, mask_binding: mask_path}
    generated_audio = []
    fixed_audio_spans = []
    fixed_replacements = []
    for item in audio_passes:
        audio_op = item.operation
        span: tuple[int, int] = (
            int(audio_op.during[0] * 48000),
            int(audio_op.during[1] * 48000),
        )
        if audio_op.refs:
            if len(audio_op.refs) != 1 or references_by_name[audio_op.refs[0]].use != "replacement":
                raise CompilationError("an audio guide must identify exactly one fixed replacement occurrence")
            fixed_audio_spans.append(span)
            fixed_replacements.append((audio_op, references_by_name[audio_op.refs[0]]))
        else:
            generated_audio.append((*span, audio_op.strength))
    requested_audio_grants = []
    for item in passes:
        audio_op = item.operation
        if audio_op.stream != "audio":
            continue
        requested_audio_grants.append({
            "samples": [int(value * 48000) for value in audio_op.during],
            "strength": audio_op.strength,
            "use": "fixed" if audio_op.refs else "generated",
            "occurrences": [references_by_name[name].occurrence_id for name in audio_op.refs],
        })
    # The prepared schedule includes implicit generation for missing source audio.
    # Explicit grants retain their requested strength; implicit spans use full strength.
    schedule = (preparation or {}).get("mask_schedule", {}).get("audio", {})
    scheduled = schedule.get("generated_intervals") if isinstance(schedule, Mapping) else None
    if scheduled is not None:
        effective = []
        for start, end in scheduled:
            first, last = round(float(start) * 48000), round(float(end) * 48000)
            points = sorted({first, last,
                             *(max(first, min(last, x)) for a, b, _ in generated_audio for x in (a, b)),
                             *(max(first, min(last, x)) for a, b in fixed_audio_spans for x in (a, b))})
            for a, b in zip(points, points[1:]):
                if a < b and not any(x <= a and b <= y for x, y in fixed_audio_spans):
                    strength = max((strength for x, y, strength in generated_audio if x <= a and b <= y), default=1.0)
                    effective.append((a, b, strength))
        generated_audio = effective
    total_audio_samples = int(spec.duration * 48000)
    edges = sorted({0, total_audio_samples,
                    *(point for start, end, _ in generated_audio for point in (start, end)),
                    *(point for start, end in fixed_audio_spans for point in (start, end))})
    expected_audio_spans = []
    for first, last in zip(edges, edges[1:]):
        owner = "fixed" if any(a <= first and last <= b for a, b in fixed_audio_spans) else (
            "generated" if any(a <= first and last <= b for a, b, _ in generated_audio) else "source")
        expected_audio_spans.append({"samples": [first, last], "source": owner})
    audio_mask_values = None
    if generated_audio:
        try:
            raw_frames = generation_timing(spec.duration)["raw_frames"]
        except ValueError as exc:
            raise CompilationError(str(exc)) from exc
        mask_grants = [(0, raw_frames * 2000, 1.0)] if still_source else generated_audio
        path, requested_ticks, decoded_ticks = _audio_time_mask(mask_grants, fixed_audio_spans,
                                                                 frames=raw_frames, destination=destination)
        bindings["audio_time_mask"] = path
        # The transport is the projection: ``Ta`` scalars on the model's own grid.
        audio_mask_values = {"format": "FFV1 gbrp16le 8x8 uniform RGB, red channel", "precision": "1/65535",
                             "requested_tick_values": requested_ticks, "decoded_tick_values": decoded_ticks,
                             "padding": "generated" if still_source else "keep"}
    replacement_audio = None
    if fixed_replacements:
        from .compose import _exact_audio_for_request
        prepared = preparation or {"request": request.value, "assets": [
            {"asset": name, "path": str(path), "status": "resolved"} for name, path in assets.items()]}
        try:
            exact = _exact_audio_for_request(prepared, source=assets[source_id], generated=assets[source_id],
                                             destination=destination / "source-with-fixed-audio.wav",
                                             duration=float(spec.duration), source_offset=float(source.range[0]),
                                             pre_splice_only=True)
        except CompositionError as exc:
            raise CompilationError(str(exc)) from exc
        if exact is None:
            raise CompilationError("fixed replacement audio has no prepared PCM")
        bindings["source_audio_prepared"] = exact[0]
        if len(fixed_replacements) == 1:
            audio_op, replacement = fixed_replacements[0]
            replacement_audio = {
                "asset": replacement.asset,
                "binding": "source_audio_prepared",
                "media_range_seconds": (
                    [float(point) for point in replacement.range] if replacement.range is not None else None
                ),
                "during_seconds": [float(point) for point in audio_op.during],
                "clip_trim": "first delivery-length samples of the selected PCM",
                "spliced_over": "during_seconds",
                "source_window_seconds": frame_load_cap / 24,
                "audio_strength": 0,
                "length_check": "decoded_pcm",
            }
    if scheduled is not None and not schedule.get("baseline_intervals") and not still_source:
        # H3's video loader requires audio even when the original has none.
        # This managed input is model context only; composition retains the original.
        model_source = destination / "prepared-silent-source.mkv"
        command = ["ffmpeg", "-v", "error", "-y", "-i", str(source_path),
                   "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                   "-map", "0:v:0", "-map", "1:a:0", "-c:v", "ffv1", "-c:a", "pcm_s16le",
                   "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
                   "-frames:v", str(round(float(source.range[1]) * 24)),
                   "-t", str(float(source.range[1])), str(model_source)]
        try:
            subprocess.run(command, check=True, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CompilationError(f"could not prepare silent timeline source: {exc}") from exc
        bindings["source_video"] = model_source
    return {
        "grant_masks": grant_masks,
        "during": during,
        "static_union": static_union,
        "sampler_strength": sampler_strength,
        "mask_path": mask_path,
        "mask_kind": mask_kind,
        "mask_binding": mask_binding,
        "bindings": bindings,
        "requested_audio_grants": requested_audio_grants,
        "scheduled": scheduled,
        "expected_audio_spans": expected_audio_spans,
        "audio_mask_values": audio_mask_values,
        "replacement_audio": replacement_audio,
        "implicit_still_grant": implicit_still_grant,
    }


def _publish_masked(graph: Any, request: H3Request, destination: Path, *,
                    context: Mapping[str, Any], active_assets: list[Any] | None = None) -> dict[str, Any]:
    """Publish source/grant evidence for an already sampled graph."""
    from vibecomfy.model_assets import resolve_referenced_assets
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import emit_bundle

    from h3.generation import LIMITS

    settings = context["settings"]
    seed = context["seed"]
    prompt = context["prompt"]
    bindings = context["bindings"]
    grant_masks = context["grant_masks"]
    implicit_still_grant = context["implicit_still_grant"]
    static_union = context["static_union"]
    mask_kind = context["mask_kind"]
    conditioning = context["conditioning"]
    references = context["references"]
    during = context["during"]
    frame_load_cap = context["frame_load_cap"]
    operation = context["operation"]
    timing = context["timing"]
    replacement_audio = context["replacement_audio"]
    requested_audio_grants = context["requested_audio_grants"]
    scheduled = context["scheduled"]
    expected_audio_spans = context["expected_audio_spans"]
    audio_mask_values = context["audio_mask_values"]
    turbo = settings["turbo"]
    if active_assets is None:
        active_assets, unresolved = resolve_referenced_assets(graph)
        if unresolved:
            raise CompilationError(f"H3 model requirements are unresolved: {unresolved!r}")
    members = _member_by_binding(facts().build_asset_manifest(bindings))
    active_index = 0
    for permission_path, kind, _, strength, _ in grant_masks:
        if strength <= 0:
            continue
        if kind == "image" and not implicit_still_grant:
            bindings[f"permission_mask_{active_index}"] = permission_path
        active_index += 1
    destination.mkdir(parents=True, exist_ok=True)
    workflow_resource = destination / "native-masked-edit-bundle"
    emit_bundle(graph, workflow_resource / "workflow.py", provenance=Provenance.AGENT_AUTHORED)
    (workflow_resource / "source.json").write_text(json.dumps({
        "kind": "authored_h3_native_masked_edit",
        "node": "H3V2VGranularFractionalDenoise",
        "comfy_commit": facts().comfy_commit(),
    }, sort_keys=True) + "\n", encoding="utf-8")
    workflow_inputs: dict[str, Any] = {
        "model": settings["model"], "steps": settings["steps"], "seed": seed,
        "sampler": settings["sampler"], "scheduler": settings["scheduler"], "prompt": prompt, **members,
    }
    if turbo["enabled"]:
        workflow_inputs["guidance"] = turbo["strength"]
    return _compile_manifest(
        request=request, destination=destination, resource_root=workflow_resource,
        workflow_inputs=workflow_inputs, asset_bindings=bindings,
        capabilities={
            "operation": "transform",
            "source_binding": "source_video",
            "mask_binding": (
                f"union of {len(grant_masks)} static image masks (per-pixel max), bounded to one shared interval"
                if static_union else "per-frame video mask"
                if mask_kind == "video"
                else "mask_0 (static image, spatial, crop disabled, channel " + _MASK_CHANNEL + ")"),
            "audio_binding": ("prepared source with fixed PCM, audio_strength=0" if "source_audio_prepared" in bindings
                              else "source_audio_from_source_video, audio_strength=0"),
            **({"replacement_audio": replacement_audio} if replacement_audio is not None else {}),
            **({"requested_audio_grants": requested_audio_grants,
                "expected_delivered_audio_spans": expected_audio_spans} if requested_audio_grants or scheduled is not None else {}),
            **({"audio_time_mask": audio_mask_values} if audio_mask_values is not None else {}),
            "references": len(conditioning) if conditioning is not None else len(references),
            "reference_order": ([next(item["asset"] for item in request.value["media"] if item["occurrence_id"] == row["occurrence"]) for row in conditioning] if conditioning is not None else [item.asset for item in references]),
            **({"conditioning": conditioning, **_conditioning_summary(conditioning)} if conditioning is not None else {}),
            **({"reference_capacity": LIMITS["reference"]["limits"]["builder_slots"]["value"]["image"]} if conditioning else {}),
            "sampler_mask_precision": "8-bit" if len(grant_masks) > 1 and not static_union else "native",
            "edit_binding": {"during_frames": list(during), "frame_load_cap": frame_load_cap,
                             "strength": operation.strength, "seed": seed, "refs": list(operation.refs)},
            "overrides": ["model", "steps", "seed", "sampler", "guidance", "turbo_lora",
                          "scheduler", "cfg", "video_shift", "audio_shift"],
            "generation_timing": timing,
            "source_frame_fit": {
                "source_window_frames": frame_load_cap,
                "internal_tail_frames": timing["trim_tail_frames"],
                "video_tail": "repeat_last_selected_frame",
                "audio_tail": "silence",
                "video_mask_tail": "preserve" if mask_kind == "video" else "broadcast_static_mask",
            },
            "output_contract": "muxed_av_full_timeline",
            "public_generation": {"modality": "video", "selectors": [
                {"selector": "main-0", "ordinal": 0, "variant_key": "original", "required": True}],
                "internal_outputs": []},
            "connected_model_assets": sorted(str(row["name"]) for row in active_assets),
        },
        limitations=[
            "native masked edit is CPU-verified only; spatial mode on ref2va plus Turbo is unproven on GPU",
            "static boxes, image masks or per-frame mask video; active regions share one reference set and one seed",
            "polygon masks and per-operation adapters are unsupported",
            "long windows use one pass without automatic chunking",
            "zero-reference requests assume MiniMaxH3ReferenceToVideo accepts no ref images (unverified)",
        ],
        profile_id="steerable_motion.native.v2" if request.value.get("version") == 2 else _PROFILE_ID,
        extra_manifest={"effective_settings": settings},
    )


def _publish_character_swap(graph: Any, request: H3Request, bindings: Mapping[str, Path],
                            destination: Path, *, settings: Mapping[str, Any],
                            conditioning: list[dict[str, Any]], timing: Mapping[str, Any],
                            adapter_sha256: str,
                            active_assets: list[Any] | None = None) -> dict[str, Any]:
    """Publish and verify an already assembled graph; no lowering or sampling."""
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import emit_bundle

    from h3.generation import (
        CHARACTER_SWAP_FILENAME,
        CHARACTER_SWAP_REPOSITORY,
        CHARACTER_SWAP_REVISION,
        DEFAULT_SIZE,
        PIKA_REF2VA_FILENAME,
    )

    value = request.value
    prompt = value["prompt"]
    turbo, adapter = settings["turbo"], settings["adapter"]
    images = [row for row in conditioning if row["modality"] == "image"]
    videos = [row for row in conditioning if row["modality"] == "video"]
    # Reconcile the declaration against connected loaders. This prevents a
    # disabled Turbo node from leaving a stale model download requirement.
    from vibecomfy.model_assets import resolve_referenced_assets

    if active_assets is None:
        active_assets, unresolved = resolve_referenced_assets(graph)
        if unresolved:
            raise CompilationError(f"H3 model requirements are unresolved: {unresolved!r}")
    declared_rows = graph.metadata.get("model_assets", [])
    declared_names = {
        str(row["name"]) for row in declared_rows if isinstance(row, Mapping) and isinstance(row.get("name"), str)
    }
    active_names = {str(row["name"]) for row in active_assets}
    requirement_rows = graph.requirements.models
    requirement_names = {
        str(row["name"]) for row in requirement_rows if isinstance(row, Mapping) and isinstance(row.get("name"), str)
    }
    if declared_names != active_names or requirement_names != active_names:
        raise CompilationError("H3 workflow model requirements do not match the connected model chain")
    assets_by_name = {str(row["name"]): dict(row) for row in active_assets}
    adapter_asset = assets_by_name.get(CHARACTER_SWAP_FILENAME)
    if adapter_asset is None or adapter_asset.get("sha256") != adapter_sha256 or adapter_asset.get("hf_revision") != CHARACTER_SWAP_REVISION:
        raise CompilationError("connected Character Swap loader does not resolve to the immutable pinned asset")
    if bool(PIKA_REF2VA_FILENAME in assets_by_name) != bool(turbo["enabled"]):
        raise CompilationError("Turbo loader and managed model requirement disagree")

    bindings_manifest = facts().build_asset_manifest(bindings)
    members = _member_by_binding(bindings_manifest)
    destination.mkdir(parents=True, exist_ok=True)
    workflow_resource = destination / "character-swap-bundle"
    emit_bundle(graph, workflow_resource / "workflow.py", provenance=Provenance.AGENT_AUTHORED)
    (workflow_resource / "source.json").write_text(json.dumps({
        "kind": "authored_h3_character_swap_adapter",
        "node": "MiniMaxH3ReferenceToVideo",
        "comfy_commit": facts().comfy_commit(),
    }, sort_keys=True) + "\n", encoding="utf-8")
    workflow_inputs: dict[str, Any] = {
        "model": settings["model"],
        "steps": settings["steps"],
        "seed": settings["seed"],
        "sampler": settings["sampler"],
        "scheduler": settings["scheduler"],
        "prompt": prompt,
        **members,
    }
    if turbo["enabled"]:
        workflow_inputs["guidance"] = turbo["strength"]
    asset_manifest = _write_asset_bundle(destination / "managed-assets.zip", bindings, workflow_inputs=workflow_inputs)
    workflow_identity = {name: {"path": str(path), "sha256": _sha256(path)} for name, path in {
        "workflow.py": workflow_resource / "workflow.py",
        "workflow.vibe.json": workflow_resource / "workflow.vibe.json",
        "source.json": workflow_resource / "source.json",
    }.items()}
    effective_configuration = {
        "schema_version": 1,
        "base_model": assets_by_name[settings["model"]],
        "adapter": {
            "id": CHARACTER_SWAP_ID,
            "repository": CHARACTER_SWAP_REPOSITORY,
            "revision": CHARACTER_SWAP_REVISION,
            "filename": CHARACTER_SWAP_FILENAME,
            "sha256": adapter_sha256,
            "strength": adapter["strength"],
            "asset": adapter_asset,
        },
        "turbo": {
            "enabled": turbo["enabled"],
            "lora": turbo["lora"],
            "strength": turbo["strength"] if turbo["enabled"] else None,
            "asset": assets_by_name.get(PIKA_REF2VA_FILENAME) if turbo["enabled"] else None,
        },
        "sampling": {key: settings[key] for key in ("steps", "seed", "sampler", "scheduler", "cfg")},
        "model_processing": {
            "attention": "comfy kitchen attention",
            "sigma_shift": {"video": settings["video_shift"], "audio": settings["audio_shift"]},
            "denoise": 1,
        },
        "connected_model_assets": [dict(row) for row in active_assets],
    }
    public_generation = {"modality": "video", "selectors": [
        {"selector": "main-0", "ordinal": 0, "variant_key": "original", "required": True}],
        "internal_outputs": []}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "steerable_motion_compilation",
        "status": "compiled",
        "profile": "steerable_motion.native.v2",
        "request_digest": request.digest,
        "size": dict(request.value.get("canvas") or {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}),
        "workflow": workflow_identity,
        "workflow_inputs": workflow_inputs,
        "managed_assets": {"path": str(destination / "managed-assets.zip"), "sha256": _sha256(destination / "managed-assets.zip"), "manifest": asset_manifest},
        "capabilities": {
            "operation": "transform",
            "character_swap": {"id": CHARACTER_SWAP_ID, "strength": adapter["strength"]},
            "references": len(conditioning),
            "reference_video": len(videos),
            "reference_image": len(images),
            **_conditioning_summary(conditioning),
            "reference_tags": {modality: next(row["tag"] for row in conditioning if row["modality"] == modality) for modality in ("video", "image")},
            "conditioning": conditioning,
            "output_contract": "muxed_av_full_timeline",
            "source_audio": "preserved by existing composition permissions when a timeline video is present",
            "masks": "preserved by normalized native-v2 preparation and existing composition permissions",
            "public_generation": public_generation,
            "overrides": ["model", "steps", "seed", "sampler", "scheduler", "turbo"],
        },
        "limitations": [
            "Character Swap is opt-in; this compilation does not claim inference quality or live GPU acceptance",
            "the source timeline remains a composition baseline; reference conditioning uses the declared video and replacement image",
            "continuation, audio-only timelines, separate timeline audio, and image timeline anchors are unsupported for this adapter",
        ],
        "effective_configuration": effective_configuration,
        "generation_timing": timing,
    }
    digest_payload = {
        **{key: item for key, item in manifest.items() if key not in {"workflow", "managed_assets", "compilation_digest"}},
        "workflow": {name: {"sha256": row["sha256"]} for name, row in workflow_identity.items()},
        "managed_assets": {"sha256": manifest["managed_assets"]["sha256"], "manifest": asset_manifest},
    }
    manifest["compilation_digest"] = hashlib.sha256(_canonical_bytes(digest_payload)).hexdigest()
    manifest_path = destination / "compilation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _validate_job_pass_controls(job: Mapping[str, Any]) -> None:
    """Resolve the one shared seed and reference set from active sealed grants."""
    modalities = {row["occurrence"]: row["modality"] for row in job["conditioning"]}
    video_references: tuple[tuple[str, ...], ...] | None = None
    reference_owner = None
    for grant in job["grants"]:
        if grant["action"] != "generate" or grant["strength"] == 0:
            continue
        if grant.get("seed") is not None and grant["seed"] != job["sampling"]["seed"]:
            raise CompilationError(f"grant {grant['id']} conflicts with the shared sampler seed")
        if grant["stream"] != "video":
            continue
        selected = tuple(row["occurrence"] for row in grant["references"])
        missing = set(selected) - set(modalities)
        if missing:
            raise CompilationError(f"grant {grant['id']} has unresolved references {sorted(missing)}")
        effective = _reference_port_order(selected, modalities)
        if video_references is not None and effective != video_references:
            raise CompilationError(f"grants {reference_owner} and {grant['id']} have different reference sets in one pass")
        video_references, reference_owner = effective, grant["id"]


def _job_lowering_inputs(job: Mapping[str, Any], bindings: Mapping[str, Any], *, continuation: bool
                         ) -> tuple[H3Request, dict[str, Path], dict[str, Any]]:
    """Project sealed integer-clock rows onto the existing lowering interfaces.

    This adapter never reads the author's request or intent. The projection is
    temporary while the lowerings shed their legacy H3Request interfaces.
    Physical locators and provenance belong to bindings, never to job intent.
    """
    from .prepare import _bound_prepared_mask, _remaining_ownership, _subtract_owned_interval

    records = bindings.get("assets")
    occurrences = bindings.get("occurrence_bindings")
    if not isinstance(records, list) or not isinstance(occurrences, list):
        raise CompilationError("job bindings require assets and occurrence_bindings arrays")
    by_asset = {row["asset"]: row for row in records}
    superseded_masks: set[str] = set()
    consumed_assets = {asset_id for row in occurrences
                       for asset_id in (row.get("asset"), row.get("prepared_asset"))
                       if asset_id is not None}
    for grant in job["grants"]:
        mask_id = (grant.get("region") or {}).get("asset")
        if mask_id is None:
            continue
        if _bound_prepared_mask(grant, by_asset) is not None:
            superseded_masks.add(mask_id)
            continue
        consumed_assets.add(mask_id)
        asset = by_asset.get(mask_id, {})
        try:
            actual = _sha256(Path(asset["path"]))
        except (OSError, KeyError, TypeError) as exc:
            raise CompilationError(f"grant {grant['id']} mask asset {mask_id!r} cannot be read") from exc
        expected = grant.get("region_sha256")
        if not isinstance(expected, str) or asset.get("sha256") != expected or actual != expected:
            raise CompilationError(f"grant {grant['id']} mask asset {mask_id!r} differs from its sealed digest")
    # A prepared permission replaces only its original mask locator. Originals
    # still used by another grant or media occurrence retain normal validation.
    assets = _asset_paths({"assets": [row for row in records
                                     if row["asset"] not in superseded_masks - consumed_assets]})
    placed = list(job["placed"])
    grants = list(job["grants"])
    conditioning = {row["occurrence"]: row for row in job["conditioning"]}
    if len(conditioning) != len(job["conditioning"]):
        raise CompilationError("resolved job has duplicate conditioning occurrences")
    from h3.generation import guide_crop
    guide_rows = job.get("guides", [])
    if (not isinstance(guide_rows, (list, tuple))
            or any(not isinstance(row, Mapping) or not isinstance(row.get("occurrence"), str)
                   for row in guide_rows)):
        raise CompilationError("resolved job guides must be ordered occurrence rows")
    guides = {row["occurrence"]: row for row in guide_rows}
    if (len(guides) != len(guide_rows) or set(guides) & (set(conditioning) | {row["occurrence"] for row in placed})):
        raise CompilationError("guide occurrences must be distinct from owners and references")
    guide_positions = set()
    guide_order = []
    seen: set[str] = set()
    media = []
    for binding in occurrences:
        occurrence = binding["occurrence"]
        if occurrence in seen:
            raise CompilationError(f"duplicate occurrence binding {occurrence!r}")
        seen.add(occurrence)
        owners = [row for row in placed if row["occurrence"] == occurrence]
        reference = conditioning.get(occurrence)
        guide = guides.get(occurrence)
        if not owners and reference is None and guide is None:
            raise CompilationError(f"occurrence {occurrence!r} has no job row")
        prepared_asset = binding.get("prepared_asset", binding["asset"])
        asset = by_asset.get(prepared_asset)
        if asset is None or prepared_asset not in assets:
            raise CompilationError(f"occurrence {occurrence!r} prepared asset is unresolved")
        if binding.get("prepared_sha256") != asset.get("sha256"):
            raise CompilationError(f"occurrence {occurrence!r} prepared bytes changed")
        row = guide if guide is not None else reference if reference is not None else owners[0]
        modality = row.get("modality")
        if modality not in {"image", "video", "audio"}:
            raise CompilationError(f"occurrence {occurrence!r} has no resolved modality")
        item: dict[str, Any] = {"occurrence_id": occurrence, "id": row.get("id", occurrence),
                                "asset": prepared_asset, "modality": modality,
                                "role": "guide" if guide is not None else "reference" if reference is not None else "timeline"}
        if guide is not None:
            stream = "audio" if modality == "audio" else "video"
            selected = binding.get("tracks", {}).get(stream, {}).get("range")
            frame = guide.get("resolved_frame")
            try:
                crop = guide_crop(modality, frame, selected, job["canvas"]["frames"], label=row.get("id", occurrence))
            except ValueError as exc:
                raise CompilationError(str(exc)) from exc
            if (guide.get("status") != "soft" or guide.get("asset") != binding["asset"]
                    or guide.get("source_range") != selected or frame != binding.get("destination_frame")
                    or any(guide.get(key) != val for key, val in crop.items())):
                raise CompilationError(f"{occurrence}: guide row differs from its sealed measured binding")
            position = (stream, frame)
            if position in guide_positions:
                raise CompilationError(f"{occurrence}: duplicate timed guide position {position}")
            guide_positions.add(position)
            guide_order.append(occurrence)
            item.update(at=guide["requested_at"], resolved_at={"unit": "frames", "value": frame})
        elif reference is not None:
            item["use"] = reference.get("use", "conditioning")
            if modality == "video":
                item["audio"] = reference.get("audio", True)
        else:
            primary = next((owner for owner in owners if owner["stream"] == modality), owners[0])
            still = primary.get("still")
            frame = still["requested_frame"] if still else primary["interval"][0] * 24 // primary["clock"]
            if still:
                if frame != binding.get("destination_frame"):
                    raise CompilationError(f"{occurrence}: still position differs from its sealed binding")
                item["hold"] = still["hold"]
            item.update(at={"frame": frame}, resolved_at={"unit": "frames", "value": frame},
                        hard=row.get("hard", False), edit=[])
        if modality != "image":
            clock = 48000 if modality == "audio" else 24
            track = binding.get("tracks", {}).get(modality)
            selected = (track or {}).get("range")
            offset = binding.get("prepared_offsets", {}).get(modality,
                       binding.get("prepared_local_offset", 0))
            if selected is not None:
                count = selected[1] - selected[0]
            elif owners:
                primary = next(owner for owner in owners if owner["stream"] == modality)
                count = primary["interval"][1] - primary["interval"][0]
            else:
                count = None
            if count is not None:
                item["resolved_range"] = [offset, offset + count]
                item["range"] = [Fraction(offset, clock), Fraction(offset + count, clock)]
        media.append(item)
    expected = {row["occurrence"] for row in placed} | set(conditioning) | set(guides)
    if guide_order != list(guides):
        raise CompilationError("resolved guide order differs from occurrence binding order")
    if expected != seen:
        raise CompilationError(f"job occurrence bindings are missing {sorted(expected - seen)}")
    by_occurrence = {item["occurrence_id"]: item for item in media}
    for grant in grants:
        item = by_occurrence.get(grant["occurrence"])
        if item is None or item["role"] != "timeline":
            raise CompilationError(f"grant {grant['id']} does not name a placed occurrence")
        clock = 48000 if grant["stream"] == "audio" else 24
        edit = {"stream": grant["stream"], "action": grant["action"],
                "during": [Fraction(value, clock) for value in grant["interval"]],
                "resolved": {"unit": "samples" if clock == 48000 else "frames", "range": list(grant["interval"])},
                "guides": [row["id"] for row in grant["references"]]}
        if grant["stream"] == "video":
            edit["mask"] = grant.get("region") or {"full_frame": True}
            prepared_mask = _bound_prepared_mask(grant, by_asset)
            if prepared_mask is not None:
                # This canonical permission was already resized/thresholded.
                edit["mask"] = {"asset": prepared_mask["asset"]}
        else:
            edit["channels"] = grant.get("channels", "all")
        if grant.get("strength_authored") or grant["strength"] != 1:
            edit["strength"] = grant["strength"]
        if grant.get("seed_authored"):
            edit["seed"] = grant["seed"]
        item["edit"].append(edit)
    settings = {**job["sampling"], "model": job["model"]["base"]}
    adapters = job["model"].get("adapters", [])
    if len(adapters) > 1:
        raise CompilationError("the current adapter lowering supports one adapter")
    if adapters:
        settings["adapter"] = adapters[0]
    value = {"version": 2, "duration": Fraction(job["canvas"]["frames"], 24),
             "canvas": {key: job["canvas"][key] for key in ("width", "height")},
             "prompt": job["prompt"], "settings": settings, "media": media,
             "continuation": continuation, "profile": "steerable_motion.native.v2", "output_count": 1}
    digest = bindings.get("request_digest")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise CompilationError("job bindings require the prepared request_digest")
    request = H3Request(value=value, digest=digest)
    owners = _remaining_ownership(placed, grants)
    count = job["canvas"]["frames"] * 2000
    generated = [[0, count]]
    for owner, span in owners:
        if owner["stream"] == "audio":
            generated = _subtract_owned_interval(generated, span)
    schedule = {"audio": {"baseline_intervals": [[float(Fraction(row["interval"][0], 48000)),
                                                     float(Fraction(row["interval"][1], 48000))]
                                                    for row in placed if row["stream"] == "audio"],
                          "generated_intervals": [[float(Fraction(a, 48000)), float(Fraction(b, 48000))]
                                                  for a, b in generated]}}
    return request, assets, {"request": value, "assets": records, "mask_schedule": schedule}


def _lower_job_model(state: dict[str, Any]) -> None:
    """Resolve model/adapters into the shared builder input, once per pass."""
    from h3.generation import (
        LIMITS,
        PIKA_REF2VA_FILENAME,
        GenerationInputs,
        character_swap_asset_sha256,
        character_swap_asset_size_bytes,
        generation_timing,
    )

    job, settings = state["job"], state["request"].value["settings"]
    adapter = settings.get("adapter")
    adapter_sha256 = None
    adapter_size = None
    if adapter:
        if (adapter.get("id") not in LIMITS["LoRA"]["adapters"]
                or settings["model"] not in LIMITS["LoRA"]["adapter_models"].get(adapter.get("id"), [])):
            raise CompilationError("Character Swap adapter requires the Ref2VA base model")
        try:
            adapter_sha256 = character_swap_asset_sha256()
            adapter_size = character_swap_asset_size_bytes(adapter_sha256)
        except ValueError as exc:
            raise CompilationError(str(exc)) from exc
    if state.get("prefix"):
        source = next(row for row in job["placed"] if row["stream"] == "video")
        prefix_timing = plan_continuation(source_end=Fraction(source["interval"][1], 24),
                                         output_duration=Fraction(job["canvas"]["frames"], 24))
        state["continuation_timing"] = prefix_timing
        timing = {"fps": 24, "requested_frames": prefix_timing.requested_output_frames,
                  "raw_frames": prefix_timing.raw_extension_frames,
                  "trim_tail_frames": prefix_timing.trim_tail_frames,
                  "duration": prefix_timing.requested_output_duration}
    elif state.get("bridge") is not None:
        bridge = state["bridge"]
        timing = {"fps": 24, "requested_frames": bridge.delivered_frames,
                  "raw_frames": bridge.raw_frames, "trim_tail_frames": 0,
                  "duration": bridge.delivered_frames / 24}
    else:
        timing = generation_timing(Fraction(job["canvas"]["frames"], 24))
    state.update(settings=settings, timing=timing, adapter_sha256=adapter_sha256)
    state["inputs"] = GenerationInputs(
        canvas={**job["canvas"], "frames": job["canvas"]["frames"]
                if state.get("prefix") or state.get("bridge") is not None else timing["raw_frames"]},
        placed=(), grants=(), conditioning=(),
        prompt=job["prompt"], branches=tuple(job.get("branches", ())),
        contribution_snapshot=job.get("contribution_snapshot"),
        socket_assembly=state.get('socket_assembly'),
        model={"base": job["model"]["base"], "turbo_filename": PIKA_REF2VA_FILENAME,
               "adapter": ({**adapter, "sha256": adapter_sha256, "size_bytes": adapter_size} if adapter else None)},
        sampling={**job["sampling"], "guidance": settings["turbo"]["strength"],
                  "turbo_enabled": settings["turbo"]["enabled"]},
    )


def _lower_job_references(state: dict[str, Any]) -> None:
    """Bind the effective reference slots independently of source and adapter."""
    from PIL import Image

    from h3.generation import LIMITS

    job, request = state["job"], state["request"]
    active = [grant for grant in job["grants"] if grant["stream"] == "video"
              and grant["action"] == "generate" and grant["strength"] > 0]
    video = [grant for grant in job["grants"] if grant["stream"] == "video" and grant["action"] == "generate"]
    selected = tuple(row["occurrence"] for row in (active or video)[0]["references"]) if (active or video) else None
    conditioning, paths = _conditioning_rows(request, state["assets"], selected=selected)
    for binding, path in paths.items():
        if binding.startswith("reference_"):
            try:
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1:
                        raise CompilationError(f"{binding} must be a still image")
                    image.verify()
            except (OSError, ValueError) as exc:
                raise CompilationError(f"{binding} must be a decodable still image") from exc
    if state["settings"].get("adapter"):
        minimum = LIMITS["LoRA"]["limits"]["character_swap_references"]["value"]
        required = ("image",) if state.get("prefix") or state.get("bridge") is not None else ("image", "video")
        if any(sum(row["modality"] == kind for row in conditioning) < minimum[kind] for kind in required):
            raise CompilationError("Character Swap effective references: lowering requires at least one video and one image reference")
    # Guide media bind by occurrence, independently of reference ports and tags.
    media = {item["occurrence_id"]: item for item in request.value["media"]}
    guides = []
    for index, row in enumerate(job.get("guides", ())):
        item = media[row["occurrence"]]
        binding = f"guide_{index}"
        path = state["assets"][item["asset"]]
        if row["modality"] == "image":
            try:
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1:
                        raise CompilationError(f"{binding} must be a still image")
                    image.verify()
            except (OSError, ValueError) as exc:
                raise CompilationError(f"{binding} must be a decodable still image") from exc
        paths[binding] = path
        guides.append({**row, "binding": binding})
    if guides:
        # Do not emit a graph whose selected native capability or loader was
        # not admitted.
        snapshot = job["contribution_snapshot"]["document"]
        if "guide" not in snapshot["used_kinds"]:
            raise CompilationError("timed guide capability is missing from the admitted snapshot")
        if any(row["modality"] == "video" for row in guides) and "video_guide" not in snapshot["requirement_conditions"]:
            raise CompilationError("timed clip guide loader is missing from the admitted snapshot")
    state.update(conditioning=conditioning, paths=paths)
    state["inputs"] = _with_v2_intent(replace(state["inputs"], conditioning=tuple(conditioning), guides=tuple(guides)), request)


def _bind_still_inputs(state: dict[str, Any]) -> None:
    """Bind a full sampled canvas and masks from the sealed exact owners."""
    from h3.generation import bind_still_guides, still_frame_mask
    from .prepare import PreparationError, _prepare_still_canvas, _remaining_ownership

    job, destination = state["job"], state["destination"]
    if job["grants"]:
        raise CompilationError("exact still canvas does not support edited source occurrences; edit the source first, then place it")
    stills = [row["still"] for row in job["placed"] if row.get("modality") == "image"]
    guide_bindings = {row["occurrence"]: f"still_guide_{index}" for index, row in enumerate(stills)
                      if row["hold"] == "frame"}
    guides = [*state["inputs"].guides, *bind_still_guides(stills, guide_bindings)]
    order = {row["occurrence"]: index for index, row in enumerate(state["bindings"]["occurrence_bindings"])}
    guides.sort(key=lambda row: order[row["occurrence"]])
    positions = {}
    for row in guides:
        position = ("audio" if row["modality"] == "audio" else "video", row["resolved_frame"])
        if position in positions:
            raise CompilationError(f"guides {positions[position]} and {row['id']} share the same {position[0]} guide frame {position[1]}")
        positions[position] = row["id"]
    if guide_bindings and "guide" not in job["contribution_snapshot"]["document"]["used_kinds"]:
        raise CompilationError("frame-hold guide capability is missing from the admitted snapshot")
    try:
        source = _prepare_still_canvas(job, state["bindings"], destination)
    except PreparationError as exc:
        raise CompilationError(str(exc)) from exc
    frames = source["sampled_frame_count"]
    video_mask = still_frame_mask(stills, raw_frames=frames)
    owners = _remaining_ownership(job["placed"], job["grants"])
    for row, span in owners:
        if row["stream"] == "video" and row["modality"] != "image":
            video_mask[span[0]:span[1]] = [0.0] * (span[1] - span[0])
    mask_raw, mask_path = destination / "still-video-mask.gray", destination / "still-video-mask.mkv"
    size = job["canvas"]["width"] * job["canvas"]["height"]
    pixels = {0.0: bytes(size), 1.0: bytes([255]) * size}
    try:
        with mask_raw.open("wb") as output:
            for value in video_mask:
                output.write(pixels[value])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "gray",
                        "-video_size", f"{job['canvas']['width']}x{job['canvas']['height']}",
                        "-framerate", "24", "-i", str(mask_raw), "-an", "-fflags", "+bitexact",
                        "-flags:v", "+bitexact", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray",
                        str(mask_path)], check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompilationError(f"could not encode the exact-still video mask: {exc}") from exc
    finally:
        mask_raw.unlink(missing_ok=True)
    fixed_audio = [tuple(span) for row, span in owners if row["stream"] == "audio"]
    audio_path, requested_ticks, decoded_ticks = _audio_time_mask(
        [(0, frames * 2000, 1.0)], fixed_audio, frames=frames, destination=destination)
    state["paths"].update(source_video=Path(source["path"]), video_mask_0=mask_path)
    if any(requested_ticks):
        state["paths"]["audio_time_mask"] = audio_path
    for occurrence, binding in guide_bindings.items():
        state["paths"][binding] = Path(source["prepared_stills"][occurrence]["path"])
    # This one private builder source is context only. The admitted ownership
    # map and public guide occurrences remain unchanged for exact composition.
    context_id = "h3-still-canvas"
    state["inputs"] = replace(state["inputs"], guides=tuple(guides),
        placed=({"occurrence": context_id, "input_binding": "source_video", "start_time": 0.0,
                 "frame_count": frames,
                 **({"audio_mask_binding": "audio_time_mask"} if any(requested_ticks) else {})},),
        grants=({"stream": "video", "source_occurrence": context_id,
                 "region_raster": {"input_binding": "video_mask_0", "kind": "video",
                                   "channel": "red", "sampler_strength": 1.0}},))
    state["still_evidence"] = {
        "stills": stills, "source_sha256": source["sha256"],
        "requested_frame_count": source["requested_frame_count"],
        "sampled_frame_count": frames, "delivered_frame_count": source["delivered_frame_count"],
        "video_time_mask": {"frame_values": video_mask, "padding": "generated except frozen still chunks"},
        "audio_time_mask": {"requested_tick_values": requested_ticks, "decoded_tick_values": decoded_ticks,
                            "padding": "generated"},
    }


def _publish_stills(state: dict[str, Any]) -> dict[str, Any]:
    """Publish the ordinary H3 graph with exact-still context evidence."""
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import emit_bundle

    graph, request, destination = state["graph"], state["request"], state["destination"]
    settings, paths, conditioning = state["settings"], state["paths"], state["conditioning"]
    resource = destination / "still-bundle"
    emit_bundle(graph, resource / "workflow.py", provenance=Provenance.AGENT_AUTHORED)
    (resource / "source.json").write_text(json.dumps({"kind": "authored_h3_exact_stills",
        "node": "H3V2VGranularFractionalDenoise", "comfy_commit": facts().comfy_commit()}, sort_keys=True) + "\n")
    members = _member_by_binding(facts().build_asset_manifest(paths))
    workflow_inputs = {key: settings[key] for key in ("model", "steps", "seed", "sampler", "scheduler")}
    workflow_inputs.update(prompt=request.value["prompt"], **members)
    if settings["turbo"]["enabled"]:
        workflow_inputs["guidance"] = settings["turbo"]["strength"]
    return _compile_manifest(request=request, destination=destination, resource_root=resource,
        workflow_inputs=workflow_inputs, asset_bindings=paths, profile_id="steerable_motion.native.v2",
        capabilities={"operation": "transform", "source_binding": "source_video",
            "mask_binding": "per-frame video mask", "generation_timing": state["timing"],
            "conditioning": conditioning, **_conditioning_summary(conditioning),
            **state["still_evidence"], "output_contract": "muxed_av_full_timeline",
            "public_generation": {"modality": "video", "selectors": [{"selector": "main-0", "ordinal": 0,
                "variant_key": "original", "required": True}], "internal_outputs": []}},
        limitations=["exact stills are CPU-verified; live guide adherence and GPU compatibility are untested",
                     "edit declared sources before placing them beside exact stills"],
        extra_manifest={"effective_settings": settings})


def _lower_job_masks(state: dict[str, Any]) -> None:
    """Add source context, permission/strength rasters and fixed PCM artifacts."""
    if state.get("bridge") is not None:
        from h3.generation import _bind_bridge_inputs
        try:
            _bind_bridge_inputs(state)
        except ValueError as exc:
            raise CompilationError(str(exc)) from exc
        return
    if state.get("prefix"):
        owners = state["job"]["placed"]
        prefix = next(row for row in owners if row["stream"] == "video")
        item = next(row for row in state["request"].value["media"]
                    if row["occurrence_id"] == prefix["occurrence"])
        state["paths"]["source_video"] = state["assets"][item["asset"]]
        placed = tuple({**row, "input_binding": "source_video",
                        "frame_count": prefix["interval"][1]} if row["stream"] == "video" else dict(row)
                       for row in owners)
        state["inputs"] = replace(state["inputs"], placed=placed,
                                  grants=tuple(state["job"]["grants"]))
        return
    from h3.generation import _bind_insert_inputs, _is_insert_job
    if _is_insert_job(state["job"]):
        try:
            _bind_insert_inputs(state)
        except ValueError as exc:
            raise CompilationError(str(exc)) from exc
        return
    if state.get("still_canvas"):
        _bind_still_inputs(state)
        return
    if not state["source_latent"]:
        return
    from h3.generation import LIMITS, _socket_mask_tick_values
    from .spec import canonical_spec

    request, assets, destination = state["request"], state["assets"], state["destination"]
    try:
        spec = canonical_spec(request)
    except H3RequestError as exc:
        raise CompilationError(str(exc)) from exc
    passes = spec.sampling_passes()
    video = [item for item in passes if item.operation.stream == "video"]
    audio = [item for item in passes if item.operation.stream == "audio" and item.operation.strength > 0]
    if not video or any(item.operation.op != "regenerate" for item in passes):
        raise CompilationError("native masked edit requires modifying video operations")
    operation = next((item.operation for item in video if item.operation.strength > 0), video[0].operation)
    source = spec.source
    if source is None:
        raise CompilationError("native masked edit requires one bounded timeline video")
    frames = round((source.range[1] - source.range[0]) * 24)
    if frames != state["job"]["canvas"]["frames"]:
        raise CompilationError("native masked edit source window must match output duration")
    if state["settings"].get("adapter"):
        for grant in state["job"]["grants"]:
            rectangle = (grant.get("region") or {}).get("rectangle")
            if rectangle and any(not float(value).is_integer() for value in rectangle):
                raise CompilationError(f"Character Swap mask rectangle requires {LIMITS['LoRA']['limits']['character_swap_mask_rectangle']['value']}")
    size = (state["job"]["canvas"]["width"], state["job"]["canvas"]["height"])
    contribution = _prepare_source_grants(request, assets, destination, spec=spec, passes=passes,
        video_passes=video, audio_passes=audio, operation=operation, frame_load_cap=frames,
        canvas_size=size, preparation=state["preparation"])
    audio_mask = contribution['audio_mask_values']
    if audio_mask is not None:
        decoded = audio_mask['decoded_tick_values']
        # The graph multiplies the provider's restrictions into the transported
        # tick mask, so the evidence multiplies the same factors on the same
        # native grid: a claim's frames round outward onto every tick they touch.
        factors = _socket_mask_tick_values(state['socket_assembly'], frames=frames, ticks=len(decoded))
        if factors is not None:
            audio_mask.update(provider_tick_multipliers=factors,
                effective_tick_values=[value * factor for value, factor in zip(decoded, factors, strict=True)])
    state["paths"].update(contribution["bindings"])
    inputs = state["inputs"]
    grants = [dict(grant) for grant in inputs.grants]
    for grant, raster in zip((grant for grant in grants if grant["stream"] == "video"),
                              contribution["grant_masks"], strict=True):
        grant["region_raster"] = {"path": str(raster[0]), "kind": raster[1],
            "sampler_kind": contribution["mask_kind"], "input_binding": contribution["mask_binding"],
            "channel": _MASK_CHANNEL, "sampler_strength": contribution["sampler_strength"]}
    placed = tuple({**item, "input_binding": "source_video", "start_time": float(source.range[0]),
                    "frame_count": frames,
                    **({"audio_input_binding": "source_audio_prepared"} if "source_audio_prepared" in state["paths"] else {}),
                    **({"audio_mask_binding": "audio_time_mask"} if "audio_time_mask" in state["paths"] else {})}
                   if item.get("occurrence_id") == source.occurrence_id else item for item in inputs.placed)
    state["inputs"] = replace(inputs, grants=tuple(grants), placed=placed)
    contribution.update(settings=state["settings"], seed=state["job"]["sampling"]["seed"],
        prompt=state["job"]["prompt"], bindings=state["paths"],
        conditioning=state["conditioning"], references=spec.refs, frame_load_cap=frames,
        operation=operation, timing=state["timing"])
    state["mask_evidence"] = contribution


def _lower_job_sample(state: dict[str, Any]) -> None:
    """Assemble the same executable graph contributions for every feature set."""
    from vibecomfy.model_assets import resolve_referenced_assets

    from h3.generation import build_generation_workflow

    try:
        graph = state.get("placement_builder", build_generation_workflow)(state["inputs"])
    except ValueError as exc:
        raise CompilationError(str(exc)) from exc
    active, unresolved = resolve_referenced_assets(graph)
    if unresolved:
        raise CompilationError(f"H3 model requirements are unresolved: {unresolved!r}")
    declared = {str(row["name"]) for row in graph.metadata.get("model_assets", [])}
    required = {str(row["name"]) for row in graph.requirements.models}
    connected = {str(row["name"]) for row in active}
    if declared != connected or required != connected:
        raise CompilationError("H3 workflow model requirements do not match the connected model chain")
    if len(graph.outputs) != 1 or graph.outputs[0].expected_cardinality != "one":
        raise CompilationError("generation adapter must expose exactly one output")
    state.update(graph=graph, active_assets=active)


def _lower_job_compose(state: dict[str, Any]) -> dict[str, Any]:
    """Seal sampled output plus exact-placement evidence for the composer."""
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import emit_bundle

    from h3.generation import IMAGE_REFERENCE_CAPACITY

    graph, request, destination = state["graph"], state["request"], state["destination"]
    if state.get("still_canvas"):
        return _publish_stills(state)
    if "mask_evidence" in state:
        return _publish_masked(graph, request, destination, context=state["mask_evidence"], active_assets=state["active_assets"])
    settings, conditioning = state["settings"], state["conditioning"]
    if settings.get("adapter") and not state.get("prefix") and state.get("bridge") is None:
        return _publish_character_swap(graph, request, state["paths"], destination,
            settings=settings, conditioning=conditioning, timing=state["timing"],
            adapter_sha256=state["adapter_sha256"], active_assets=state["active_assets"])
    paths = state["paths"]
    members = _member_by_binding(facts().build_asset_manifest(paths)) if paths else {}
    resource = destination / "generation-bundle"
    emit_bundle(graph, resource / "workflow.py", provenance=Provenance.AGENT_AUTHORED)
    (resource / "source.json").write_text(json.dumps({"kind": "authored_h3_reference_adapter",
        "node": "MiniMaxH3ReferenceToVideo", "comfy_commit": facts().comfy_commit()}, sort_keys=True) + "\n")
    media = {item["occurrence_id"]: item for item in request.value["media"]}
    images = [row for row in conditioning if row["modality"] == "image"]
    audio = [row for row in conditioning if row["modality"] == "audio"]
    workflow_inputs = {key: settings[key] for key in ("model", "steps", "seed", "sampler", "scheduler")}
    workflow_inputs.update(prompt=request.value["prompt"], **members)
    if settings["turbo"]["enabled"]:
        workflow_inputs["guidance"] = settings["turbo"]["strength"]
    prefix_timing = state.get("continuation_timing")
    continuation_timing = None
    prefix_capabilities = {}
    if prefix_timing is not None:
        continuation_timing = {**prefix_timing.to_dict(),
            "raw_capacity_output_frames": prefix_timing.expected_graph_output_frames,
            "expected_graph_output_frames": prefix_timing.requested_output_frames,
            "expected_graph_output_duration": prefix_timing.requested_output_duration}
        prefix_capabilities = {"source_binding": "source_video", "source_node": "99", "source_field": "video",
                               "prefix_context": graph.metadata["prefix_context"]}
    return _compile_manifest(request=request, destination=destination, resource_root=resource,
        workflow_inputs=workflow_inputs, asset_bindings=paths, profile_id="steerable_motion.native.v2",
        continuation_timing=continuation_timing,
        capabilities={"operation": "transform", **prefix_capabilities,
            **({"bridge_context": graph.metadata["bridge_context"]} if state.get("bridge") is not None else {}),
            "reference_capacity": IMAGE_REFERENCE_CAPACITY, "references": len(images),
            "reference_order": [media[row["occurrence"]]["asset"] for row in images],
            "reference_binding": "ordered image conditioning; Picture 1..N",
            "audio_references": len(audio), "audio_reference_order": [media[row["occurrence"]]["asset"] for row in audio],
            "audio_reference_binding": "ordered standalone audio conditioning; tags follow paired video soundtracks",
            "reference_count_modality": "image", "conditioning": conditioning, **_conditioning_summary(conditioning),
            "generation_timing": state["timing"], "output_contract": "muxed_av_full_timeline",
            "public_generation": {"modality": "video", "selectors": [{"selector": "main-0", "ordinal": 0,
                "variant_key": "original", "required": True}], "internal_outputs": []},
            "validation": "CPU structural; live GPU acceptance pending"},
        limitations=["no source-free masks", "timed guides are soft conditioning; live adherence is untested", "single pass, up to 3592 frames at 24 fps; outside 124–362 frames is untested"],
        extra_manifest={"effective_settings": settings})


def _identity_equal(kind: str, claimed: Any, actual: Any) -> None:
    if claimed != actual:
        raise CompilationError(f"H3 admitted {kind} drift: claimed {json.dumps(claimed, sort_keys=True)}; actual {json.dumps(actual, sort_keys=True)}; prepare the request again")


def _node_identities(rows: Any) -> list[dict[str, Any]]:
    grouped = {}
    for row in rows:
        key = (row.get('repository', row.get('url')), row['commit'])
        grouped.setdefault(key, set()).update(row.get('classes', row.get('classes_used', [])))
    return [{'repository': repository, 'commit': commit, 'classes': sorted(classes)}
            for (repository, commit), classes in sorted(grouped.items())]


def _validate_snapshot_host(snapshot: Any, job: Mapping[str, Any]) -> None:
    """Reconcile admitted identities with the maintained host and builder sources."""
    from h3.engine_facts import facts
    from .prepare import _native_host_lock_identity, _native_model_pins, _native_workflow_sources
    document = snapshot.as_dict()
    native = next(row['fields'] for row in document['providers'] if row['id'] == 'steerable_motion.settings')
    from h3.generation import native_runtime_requirements
    _identity_equal('worker pins', native['runtime'], native_runtime_requirements())
    _identity_equal('workflow sources', native['workflow_sources'], _native_workflow_sources(job))
    _identity_equal('host lock identity', native['host_lock_identity'], _native_host_lock_identity(native['models']))
    try:
        models = _native_model_pins(job)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        models = {'unavailable': str(exc)}
    _identity_equal('model pins', native['models'], models)
    sources = facts().custom_node_sources()
    for row in _node_identities(document['node_requirements']):
        # Native requirements retain their host source key. External requirements
        # carry an explicit repository and must be supplied by that same host.
        names = sorted({item['source'] for item in document['node_requirements']
                        if item.get('repository') == row['repository'] and 'source' in item})
        pins = ([sources.get(name) for name in names] if names else
                [pin for pin in sources.values() if pin.repository == row['repository']])
        actual = [{'repository': pin.repository, 'commit': pin.revision} if pin else None for pin in pins]
        expected = [{'repository': row['repository'], 'commit': row['commit']} for _ in pins]
        if not pins:
            expected = [{'repository': row['repository'], 'commit': row['commit']}]
        _identity_equal('custom node sources', expected, actual)


def _validate_snapshot_graph(snapshot: Any, graph: Any) -> None:
    document = snapshot.as_dict()
    nodes = graph.requirements.custom_node_refs or graph.metadata['requirements'].get('custom_node_refs')
    if nodes is None:
        nodes = graph.metadata.get('custom_node_packs', {}).values()
    _identity_equal('native node references', _node_identities(document['node_requirements']), _node_identities(nodes))
    claimed_classes = sorted({name for row in document['node_requirements'] for name in row['classes']})
    actual_classes = {node.class_type for node in graph.nodes.values()}
    _identity_equal('native node usage', claimed_classes, sorted(actual_classes.intersection(claimed_classes)))
    declared = sorted(document['model_requirements'], key=lambda row: row.get('name', row.get('id', '')))
    for models in (graph.requirements.models, graph.metadata['model_assets'], graph.metadata['requirements']['models']):
        _identity_equal('graph model pins', declared, sorted(models, key=lambda row: row.get('name', row.get('id', ''))))
    native = next(row['fields'] for row in document['providers'] if row['id'] == 'steerable_motion.settings')
    _identity_equal('graph worker pins', native['runtime'], graph.requirements.runtime.to_dict())
    _identity_equal('graph worker pins', native['runtime'], graph.metadata['requirements']['runtime'])


def _add_typed_bindings(path: Path, previous: Any,
                       paths: Mapping[str, Path], identities: Mapping[str, Mapping[str, Any]],
                       workflow_inputs: Mapping[str, Any], receipts: Mapping[str, Any]) -> dict[str, Any]:
    """Append checked files to a job's verified archive, preserving original members."""
    import tempfile
    import zipfile

    lineage = {name: {"kind": "typed_input", "source_kind": receipts[name]["kind"], **identity}
               for name, identity in identities.items()}
    manifest = facts().build_asset_manifest(paths, lineage=lineage)
    records = manifest["assets"]
    members = dict(previous.members) if previous else {}
    inputs = dict(workflow_inputs)
    for record in records:
        name, member = record["binding"], record["member"]
        if name in inputs or any(record[k] != v for k, v in identities[name].items()):
            raise CompilationError(f"typed binding {name} differs from its admitted identity")
        data = paths[name].read_bytes()
        if len(data) != record["size"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise CompilationError(f"typed binding {name} changed during packaging")
        if member in members and members[member] != data:
            raise CompilationError(f"typed binding {name} collides with an archive member")
        members[member] = data
        inputs[name] = PurePosixPath(member).name
    manifest = {**(previous.manifest if previous else manifest),
        "assets": [*(previous.manifest["assets"] if previous else []), *records], "workflow_inputs": inputs}
    content = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / "managed-assets.zip"
        with zipfile.ZipFile(temp, "w") as archive:
            for name, data in [("manifest.json", content), *sorted(members.items())]:
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100600 << 16
                archive.writestr(info, data)
        facts().read_archive(temp)
        temp.replace(path)
    return manifest


def _bind_snapshot_files(manifest, snapshot, assets, assembly, destination):
    import tempfile
    import wave

    from .compose import _decode_exact_pcm

    paths, identities = {}, {}
    for name, receipt in snapshot.document.get('asset_bindings', {}).items():
        source_id = receipt['asset'] if receipt['kind'] == 'audio' else name
        path = assets.get(source_id)
        if path is None or path.stat().st_size != receipt['size'] or _sha256(path) != receipt['sha256']:
            raise CompilationError(f'{name}: prepared file differs from its admitted asset')
        digest, size = receipt['sha256'], receipt['size']
        if receipt['kind'] == 'audio':
            # Probe and decode one private, verified copy even if the original media changes.
            with tempfile.TemporaryDirectory(dir=destination) as scratch:
                isolated = Path(scratch) / 'source'
                shutil.copyfile(path, isolated)
                if _sha256(isolated) != digest or isolated.stat().st_size != size:
                    raise CompilationError(f'{name}: audio changed before decoding')
                pcm, channels = _decode_exact_pcm(isolated, model_context=True)
            first, end = receipt['source_samples']
            if end * channels * 2 > len(pcm):
                raise CompilationError(f'{name}: selected audio range exceeds verified samples')
            target = destination / (name + '.wav')
            with wave.open(str(target), 'wb') as out:
                out.setparams((channels, 2, 48000, 0, 'NONE', 'not compressed'))
                for frame in assembly['frame_map']:
                    start = first + (frame - receipt['clip_frame']) * 2000
                    block = bytearray(2000 * channels * 2)
                    lo, hi = max(start, first), min(start + 2000, end)
                    if hi > lo:
                        block[(lo-start)*channels*2:(hi-start)*channels*2] = pcm[lo*channels*2:hi*channels*2]
                    out.writeframesraw(block)
            path = target
            digest, size = _sha256(path), path.stat().st_size
        paths[name] = path
        identities[name] = {'sha256': digest, 'size': size, 'binding_type': receipt['binding_type']}
    if paths:
        path = destination / 'managed-assets.zip'
        previous = facts().read_archive(manifest['managed_assets']['path']) if 'managed_assets' in manifest else None
        archive = _add_typed_bindings(path, previous, paths, identities, manifest['workflow_inputs'],
                                      snapshot.document['asset_bindings'])
        manifest['managed_assets'] = {'path': str(path), 'manifest': archive, 'sha256': _sha256(path)}
        manifest['workflow_inputs'] = archive['workflow_inputs']


_TARGET_CLASSES = ('MiniMaxH3ReferenceToVideo', 'MiniMaxH3ImageToVideo')
_LOADER_FIELDS = {'LoadImage': 'image', 'VHS_LoadVideoFFmpeg': 'video', 'LoadAudio': 'audio'}


def _linked(value: Any) -> str | None:
    """The producing node of an API link ``[node, output]``, else ``None``."""
    return value[0] if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], str) else None


def _reaches(api: Mapping[str, Any], start: str, goal: str) -> bool:
    """Whether ``goal`` is ``start`` or one of its upstream producers in the emitted graph."""
    pending, seen = [start], set()
    while pending:
        ident = pending.pop()
        if ident == goal:
            return True
        if ident in seen or ident not in api:
            continue
        seen.add(ident)
        pending.extend(source for value in api[ident].get('inputs', {}).values()
                       if (source := _linked(value)) is not None)
    return False


def _bind_reference_controls(job: Mapping[str, Any], snapshot: Any, manifest: Mapping[str, Any],
                             bindings: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve authored values to compiled occurrences and name the graph that must carry them.

    Each row keeps the loader node, the bytes it loads, and the target node and
    input that receive it, so sealing can compare the claim with the emitted
    graph rather than trust the compiler's own table.
    """
    from providers.reference_contract import ReferenceContractError, admit_controls, bind_controls

    from .stages import reference_projection
    try:
        rows = bind_controls(admit_controls(snapshot, job['controls'], job['conditioning'], job.get('branches', ())),
                             reference_projection(job, manifest)[1])
    except ReferenceContractError as exc:
        raise CompilationError(str(exc)) from exc
    compiled = {row['occurrence']: row for row in manifest['capabilities']['conditioning']}
    prepared = {row['occurrence']: row.get('prepared_sha256') for row in bindings['occurrence_bindings']}
    branch_ids = [branch.get('id', f'branch-{index}') for index, branch in enumerate(job.get('branches') or ())]
    specs = job.get('branches') or ({'encoder': 'Omni'},)
    bound = []
    for row in rows:
        index = branch_ids.index(row['branch']) if 'branch' in row else 0
        first_frame = specs[index]['encoder'] == 'FirstFrame'
        if first_frame and row['port'] != 'ref_images.ref_image_0':
            raise CompilationError(f"{row['input_id']}.{row['component']}: a FirstFrame branch encodes only its one image")
        bound.append({**row, 'binding': compiled[row['occurrence']]['input_binding']['binding'],
                      'sha256': prepared[row['occurrence']],
                      'target': 'target' if index == 0 else f'target_{index}',
                      'wire': 'first_frame' if first_frame else row['port']})
    return bound


def _validate_reference_controls(manifest: Mapping[str, Any], api: Mapping[str, Any]) -> None:
    """Every authored value must reach its occurrence's bytes through the emitted graph."""
    assets = {row['binding']: row for row in manifest.get('managed_assets', {}).get('manifest', {}).get('assets', ())}
    for row in manifest.get('reference_controls', ()):
        label = f"{row['input_id']}.{row['component']}"
        target = api.get(row['target'])
        source = _linked((target or {}).get('inputs', {}).get(row['wire']))
        loader = api.get(row['binding'])
        field = _LOADER_FIELDS.get((loader or {}).get('class_type'))
        if target is None or source is None or field is None or not _reaches(api, source, row['binding']):
            raise CompilationError(f"{label}: the emitted graph does not wire {row['wire']} on {row['target']} "
                                   f"from {row['binding']}; this route cannot carry the value")
        record = assets.get(row['binding'])
        if (record is None or record['sha256'] != row['sha256']
                or loader['inputs'].get(field) != manifest['workflow_inputs'].get(row['binding'])):
            raise CompilationError(f"{label}: {row['binding']} does not load the bytes of occurrence {row['occurrence']}")


def _validate_emitted_graph(manifest: Mapping[str, Any], api: Mapping[str, Any]) -> None:
    """Compare the socket assembly's claims with the graph that was actually emitted."""
    assembly = manifest.get('socket_assembly') or {}
    for row in assembly.get('lowerings', ()):
        emitted = [ident for ident in api if ident == row['node_id'] or ident.startswith(row['node_id'] + '::')]
        if not emitted:
            raise CompilationError(f"{row['provider']}.{row['id']}: lowering node {row['node_id']} is absent from the emitted graph")
        wrong = sorted({api[ident]['class_type'] for ident in emitted} - {row['node']['class']})
        if wrong:
            raise CompilationError(f"{row['provider']}.{row['id']}: emitted {wrong} where {row['node']['class']} was admitted")
    frames = len(assembly.get('frame_map', ()))
    for ident, node in api.items():
        length = node.get('inputs', {}).get('length') if node.get('class_type') in _TARGET_CLASSES else None
        if type(length) is int and length != frames:
            raise CompilationError(f"{ident}: emitted {length} sampled frames but the socket frame map holds {frames}")
    _validate_reference_controls(manifest, api)


def _seal_contribution_snapshot(manifest: dict[str, Any], snapshot: Any) -> dict[str, Any]:
    """Bind the existing admitted snapshot to every native compiler result."""
    from vibecomfy.cli_loader import load_workflow_any
    graph = load_workflow_any(manifest['workflow']['workflow.py']['path'])
    _validate_snapshot_graph(snapshot, graph)
    if 'socket_assembly' in manifest or manifest.get('reference_controls'):
        api = graph.compile('api', run_inputs=manifest['workflow_inputs'])
        _validate_emitted_graph(manifest, api)
        calls = []
        for row in manifest.get('socket_assembly', {}).get('lowerings', ()):
            for ident in sorted(api):
                if ident == row['node_id'] or ident.startswith(row['node_id'] + '::'):
                    calls.append({'provider': row['provider'], 'lowering': row['id'], 'node_id': ident,
                                  'node': row['node'], 'inputs': api[ident]['inputs'],
                                  'output': row['output'], 'outputs': row['outputs']})
        if 'socket_assembly' in manifest:
            manifest['socket_assembly']['calls'] = calls
    document = snapshot.as_dict()
    manifest['contribution_snapshot_digest'] = snapshot.digest
    from providers.contributions import selected_provider_metadata
    manifest['providers'] = selected_provider_metadata(snapshot)
    manifest['provider_requirements'] = {
        'requirements': document['requirements'], 'nodes': document['node_requirements'],
        'models': document['model_requirements']}
    payload = {key: value for key, value in manifest.items()
               if key not in {'workflow', 'managed_assets', 'compilation_digest', 'manifest_path'}}
    payload['workflow'] = {name: {'sha256': row['sha256']} for name, row in manifest['workflow'].items()}
    if 'managed_assets' in manifest:
        managed = manifest['managed_assets']
        payload['managed_assets'] = {'sha256': managed['sha256'], 'manifest': managed['manifest']}
    manifest['compilation_digest'] = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    Path(manifest['manifest_path']).write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest


def compile_job(job: Any, bindings: Mapping[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Compile a frozen resolved job and verified occurrence file bindings.

    ``bindings`` contains prepared ``assets`` and ``occurrence_bindings`` rows,
    plus the original ``request_digest`` for compilation provenance. Request
    documents, scheduling flags and authored expressions are not inputs.
    """
    destination = Path(out_dir).expanduser().resolve()
    if is_dataclass(job):
        job = asdict(job)
    if not isinstance(job, Mapping):
        raise CompilationError("compile_job requires a resolved GenerationInputs job")
    from .prepare import _remaining_ownership, require_resolved_job_fields
    require_resolved_job_fields(job, error_type=CompilationError)
    _validate_job_pass_controls(job)
    from providers.contributions import snapshot_from_job, validate_snapshot_job
    try:
        snapshot = snapshot_from_job(job, validate_facts=False)
    except (ValueError, KeyError, TypeError) as exc:
        raise CompilationError(str(exc)) from exc
    video_owners = [row for row in job["placed"] if row["stream"] == "video"]
    video_occurrences = {row["occurrence"] for row in video_owners}
    from h3.generation import _bridge_context_plan, _is_bridge_job
    bridge = None
    if _is_bridge_job(job):
        try:
            bridge = _bridge_context_plan(job["canvas"], job["placed"], job["grants"])
        except ValueError as exc:
            raise CompilationError(str(exc)) from exc
    stills = [row["still"] for row in video_owners if row.get("modality") == "image"]
    # Keep the existing single frame-zero chunk route and its requested-length
    # source contract. New placements need the full sampled canvas binder.
    still_canvas = bool(stills) and not (
        len(job["placed"]) == 1 and len(stills) == 1
        and stills[0]["requested_frame"] == 0 and stills[0]["hold"] == "chunk")
    if len(video_occurrences) > 1 and bridge is None:
        prefix = next((row for row in video_owners if row.get("modality") == "video"
                       and row["interval"][0] == 0 and row["interval"][1] < job["canvas"]["frames"]), None)
        if prefix is not None:
            other = next(row for row in video_owners if row["occurrence"] != prefix["occurrence"])
            raise CompilationError(f"{other['id']} and prefix {prefix['id']}: exact placements cannot share "
                                   "this context; use two jobs")
        if not still_canvas:
            raise CompilationError("the source latent lowering currently requires one placed picture occurrence")
    video_grants = [row for row in job["grants"] if row["stream"] == "video" and row["action"] == "generate"]
    regional = any(not (grant.get("region") or {}).get("full_frame") for grant in video_grants)
    audio_grants = [row for row in job["grants"] if row["stream"] == "audio"
                    and row["action"] == "generate" and row["strength"] > 0]
    placed_prefix = (len(video_owners) == 1 and video_owners[0].get("modality") == "video"
                    and video_owners[0]["interval"][0] == 0
                    and video_owners[0]["interval"][1] < job["canvas"]["frames"])
    from h3.generation import authored_control_refusal
    refusal = authored_control_refusal("place", "sealed_continuation", job["grants"]) if placed_prefix else None
    if refusal:
        raise CompilationError(refusal)
    if placed_prefix:
        for grant in job["grants"]:
            end = video_owners[0]["interval"][1] * (2000 if grant["stream"] == "audio" else 1)
            first, last = grant["interval"]
            if (grant["action"] == "generate" and grant["strength"] > 0
                    and max(0, first) < min(end, last)):
                raise CompilationError(f"{grant['id']}: cannot modify continuation prefix {video_owners[0]['id']}; "
                                       "edit it first, then continue that result in a second job (two jobs)")
    continuation = placed_prefix and not video_grants
    adapters = job["model"].get("adapters", [])
    source_latent = bool(video_owners and (not adapters or regional or audio_grants)) and bridge is None
    from h3.generation import serialize_prompt
    # Keep the admitted job and intent untouched. All existing native publishers
    # consume the same private dispatch string, including continuation and masks.
    lowering_job = {**job, "prompt": serialize_prompt(job["prompt"])}
    request, assets, preparation = _job_lowering_inputs(lowering_job, bindings, continuation=continuation)
    try:
        validate_snapshot_job(snapshot, job)
        _validate_snapshot_host(snapshot, job)
    except (ValueError, KeyError, TypeError) as exc:
        raise CompilationError(str(exc)) from exc
    if job["placed"] and not video_owners:
        raise CompilationError("media timeline audio requires a paired video input; supply a video timeline or remove the audio placement.")
    from h3.generation import generation_timing, prepare_socket_assembly
    try:
        if continuation:
            continuation_time = plan_continuation(source_end=Fraction(video_owners[0]['interval'][1], 24),
                output_duration=Fraction(job['canvas']['frames'], 24))
            origin = continuation_time.source_frames - continuation_time.context_frames
            frame_map = tuple(range(origin, origin + continuation_time.raw_extension_frames))
        elif bridge is not None:
            frame_map = bridge.frame_map
        else:
            frame_map = tuple(range(generation_timing(Fraction(job['canvas']['frames'], 24))['raw_frames']))
        ownership = _remaining_ownership(job['placed'], job['grants'])
        kept_frames = tuple(sorted({frame for owner, span in ownership
                                    if owner['stream'] == 'video' for frame in range(*span)}))
        kept_audio_samples = tuple(tuple(span) for owner, span in ownership if owner['stream'] == 'audio')
        replacement_occurrences = {row['occurrence'] for row in job['conditioning']
                                   if row['use'] == 'replacement'}
        # Supplied PCM remains exact after its grant releases the source owner.
        kept_audio_samples += tuple(tuple(grant['interval']) for grant in audio_grants
            if any(ref['occurrence'] in replacement_occurrences for ref in grant['references']))
        sockets = prepare_socket_assembly(snapshot, job, frame_map=frame_map,
            arrangement='continuation' if continuation else 'bridge' if bridge is not None else 'native', kept_frames=kept_frames,
            kept_audio_samples=kept_audio_samples)
    except (ValueError, KeyError, TypeError) as exc:
        label = f"{video_owners[0]['id']}: " if continuation else ""
        raise CompilationError(label + str(exc)) from exc
    destination.mkdir(parents=True, exist_ok=True)
    if adapters:
        # Preserve the admitted adapter's authored-control refusals before any
        # output artifact is built. Effective per-pass controls remain sealed.
        refusal = authored_control_refusal("LoRA", "sealed_adapter", job["grants"])
        if refusal:
            raise CompilationError(refusal)
        for grant in job["grants"]:
            if grant["stream"] == "audio" and grant.get("channels", "all") != "all":
                raise CompilationError(f"character_swap_v1 grant {grant['id']} requests channel-specific audio; "
                                       "the current composer supports whole-stream audio intervals only")
    state = {"job": lowering_job, "request": request, "assets": assets, "preparation": preparation,
             "destination": destination, "source_latent": source_latent, 'socket_assembly': sockets,
             "prefix": continuation, "bridge": bridge,
             "still_canvas": still_canvas, "bindings": bindings}
    _lower_job_model(state)
    _lower_job_references(state)
    _lower_job_masks(state)
    _lower_job_sample(state)
    _validate_snapshot_graph(snapshot, state["graph"])
    manifest = _lower_job_compose(state)
    manifest['socket_assembly'] = sockets
    _bind_snapshot_files(manifest, snapshot, assets, sockets, destination)
    if job.get('controls'):
        manifest['reference_controls'] = _bind_reference_controls(job, snapshot, manifest, bindings)
    return _seal_contribution_snapshot(manifest, snapshot)


def compile_preparation(preparation: Mapping[str, Any], *, out_dir: str | Path) -> dict[str, Any]:
    """Compile one prepared request into immutable runtime bindings and assets."""
    request = _resolved_request(preparation)
    destination = Path(out_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    from .prepare import (
        has_resolved_job_envelope,
        validate_prepared_permissions,
        validate_resolved_job,
    )
    if has_resolved_job_envelope(preparation):
        validate_resolved_job(preparation)
        job = preparation["job"]
        result = compile_job(job, {key: preparation[key] for key in
            ("assets", "occurrence_bindings", "request_digest")}, destination)
    else:
        # Lead #7253564917 retains ordered v1 planning until Plan 107. Its root
        # is orchestration-only; sampling_request children compile as sealed v2.
        if request.value.get("version") == 1:
            raise CompilationError("Ordered version 1 requests must be planned before compilation.")
        raise CompilationError("preparation is missing its resolved job; prepare the request again")
    managed = result.get("managed_assets", {})
    records = managed.get("manifest", {}).get("assets", [])
    permission_records = [r for r in records if str(r.get("binding", "")).startswith("permission_mask_")]
    # This locator is a consistency handoff, never admission authority.
    compiled = {"manifest_path": result["manifest_path"], "compilation_digest": result["compilation_digest"]}
    if permission_records and isinstance(preparation.get("mask_schedule"), Mapping):
        import os
        import tempfile
        import uuid
        import zipfile
        if not isinstance(preparation, dict) or not isinstance(preparation.get("assets"), list):
            raise CompilationError("prepared permission masks require mutable preparation assets")
        import copy
        schedule = copy.deepcopy(preparation["mask_schedule"])
        changes = [change for change in schedule["video"]["changes"]
                   if change.get("action") == "generate"]
        previous_ids = {change.get("prepared_mask_asset") for change in changes
                        if change.get("prepared_mask_asset") is not None}
        for index, change in enumerate(changes):
            previous_id = change.get("prepared_mask_asset")
            if previous_id is None:
                continue
            matches = [row for row in preparation["assets"] if row.get("asset") == previous_id]
            if (len(matches) != 1 or matches[0].get("binding") != f"permission_mask_{index}"
                    or matches[0].get("derivation") != {
                        "selector": change.get("area"), "mask_asset": change.get("mask_asset"),
                        "occurrence_id": change.get("occurrence_id"), "index": change.get("index")}):
                raise CompilationError("prepared permission cannot be associated with its scheduled grant")
        existing_ids = {row.get("asset") for row in preparation["assets"]}
        # Keep the composition handoff current without accumulating stale records.
        new_assets = [row for row in preparation["assets"]
                      if row.get("asset") not in previous_ids]
        existing_ids.difference_update(previous_ids)
        published: list[Path] = []
        try:
            with zipfile.ZipFile(managed["path"]) as archive:
                for record in permission_records:
                    binding = record["binding"]
                    index = int(binding.removeprefix("permission_mask_"))
                    if index >= len(changes):
                        raise CompilationError("prepared permission cannot be associated with its scheduled grant")
                    payload = archive.read(record["member"])
                    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                        raise CompilationError(f"managed permission mask {binding} failed integrity validation")
                    path = destination / (binding + ".png")
                    # Never replace a file held by a prior handoff, even if a
                    # later permission in this compilation fails to publish.
                    if path.is_file():
                        path = destination / f"{binding}-{uuid.uuid4().hex}.png"
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=destination, prefix=f".{binding}-", delete=False) as handle:
                            temporary = Path(handle.name)
                            handle.write(payload)
                        os.replace(temporary, path)
                        published.append(path)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                    change = changes[index]
                    asset_id = binding
                    suffix = 1
                    while asset_id in existing_ids:
                        asset_id = f"{binding}_{suffix}"
                        suffix += 1
                    existing_ids.add(asset_id)
                    change["prepared_mask_asset"] = asset_id
                    new_assets.append({"asset": asset_id, "binding": binding, "member": record["member"],
                        "path": str(path), "status": "resolved", "sha256": record["sha256"], "size": len(payload),
                        "derivation": {"selector": change.get("area"), "mask_asset": change.get("mask_asset"),
                                       "occurrence_id": change.get("occurrence_id"), "index": change.get("index")}})
            for record in permission_records:
                index = int(record["binding"].removeprefix("permission_mask_"))
                if index >= len(changes):
                    raise CompilationError("prepared permission does not match a scheduled grant")
            schedule["digest"] = hashlib.sha256(json.dumps(
                {key: value for key, value in schedule.items() if key != "digest"},
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            candidate = {**preparation, "assets": new_assets, "mask_schedule": schedule, "compiled": compiled}
            validate_prepared_permissions(candidate, compilation=result)
            preparation.update({"assets": new_assets, "mask_schedule": schedule, "compiled": compiled})
        except BaseException:
            for path in published:
                path.unlink(missing_ok=True)
            raise
    elif isinstance(preparation, dict):
        validate_prepared_permissions({**preparation, "compiled": compiled}, compilation=result)
        preparation["compiled"] = compiled
    return result


__all__ = ["CompilationError", "compile_job", "compile_preparation"]
