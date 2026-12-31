"""Attempt-local preparation for an H3 audiovisual request."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import subprocess
from contextvars import ContextVar
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping

from .errors import CompilationError, PreparationError
from h3.generation import _BUILDER_SLOT_VALUES, DEFAULT_SIZE, LIMITS
from h3.masks import (
    MaskScheduleError,
    build_mask_schedule,
    interval_difference,
    merge_intervals,
)
from .request import H3Request, H3RequestError, _asset_ids
from .request_v2 import timeline_image_limit_error

_MEASURED_SOURCE_PROBES: ContextVar[Mapping[str, Mapping[str, Any]]] = ContextVar(
    "h3_measured_source_probes", default={},
)

_MEASURED_CONDITIONING_INPUTS: ContextVar[Mapping[str, Any]] = ContextVar(
    "h3_measured_conditioning_inputs", default={},
)

class _GrantConflictError(PreparationError, CompilationError):
    """Early refusal retaining the compiler boundary's established catch type."""


def _measure_originals(assets: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure each distinct original byte sequence once, before any conform."""
    measured: dict[str, Any] = {}
    for asset in assets:
        digest = asset.get("sha256")
        if not digest or digest in measured:
            continue
        try:
            from PIL import Image
            with Image.open(asset["path"]) as picture:
                picture_width, picture_height = picture.size
                picture.verify()
            measured[digest] = {"sha256": digest, "tracks": [
                {"stream": "video", "index": 0, "clock": Fraction(24), "start_pts": Fraction(0),
                 "exclusive_end": Fraction(1, 24), "duration": Fraction(1, 24), "count": 1,
                 "time_base": "1/24", "first_pts": 0, "channels": None, "channel_layout": None,
                 "width": picture_width, "height": picture_height}
            ]}
            continue
        except (ImportError, OSError, ValueError):
            pass
        probe = None
        executable = shutil.which("ffprobe")
        if executable:
            try:
                result = subprocess.run(
                    [executable, "-v", "error", "-count_frames", "-show_streams", "-show_format",
                     "-show_frames", "-show_entries",
                     "stream:format:frame=media_type,stream_index,best_effort_timestamp,nb_samples",
                     "-of", "json", asset["path"]],
                    check=True, capture_output=True, text=True, timeout=120,
                )
                probe = json.loads(result.stdout)
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
                pass  # Legacy non-media fixtures and unresolved assets stay distinguishable.
        tracks = []
        for stream in (probe or {}).get("streams", []):
            kind = stream.get("codec_type")
            if kind not in {"video", "audio"}:
                continue
            try:
                clock = Fraction(str(stream.get("avg_frame_rate", "24"))) if kind == "video" else Fraction(str(stream.get("sample_rate", "48000")))
            except (ValueError, ZeroDivisionError):
                clock = Fraction(24 if kind == "video" else 48000)
            if not clock:
                clock = Fraction(24)
            duration = stream.get("duration", (probe or {}).get("format", {}).get("duration"))
            if duration is None:
                continue
            duration = Fraction(str(duration))
            start = Fraction(str(stream.get("start_time", 0)))
            raw_count = stream.get("nb_read_frames", stream.get("nb_frames", "0"))
            count = int(raw_count) if kind == "video" and str(raw_count).isdigit() else int(duration * clock)
            frames = [row for row in (probe or {}).get("frames", []) if row.get("stream_index") == stream.get("index")]
            if frames:
                count = len(frames) if kind == "video" else sum(int(row.get("nb_samples", 0)) for row in frames)
                if count:
                    duration = Fraction(count, clock)
                timestamp = frames[0].get("best_effort_timestamp")
                if timestamp is not None and stream.get("time_base"):
                    start = int(timestamp) * Fraction(stream["time_base"])
            tracks.append({"stream": kind, "index": stream.get("index", len(tracks)),
                           "clock": clock, "start_pts": start, "exclusive_end": start + duration,
                           "time_base": stream.get("time_base"), "first_pts": stream.get("start_pts"),
                           "duration": duration, "count": count,
                           "channels": stream.get("channels"), "channel_layout": stream.get("channel_layout")})
        if probe:
            probe.pop("frames", None)
        measured[digest] = {"sha256": digest, "tracks": tracks, "_probe": probe}
    return measured


def _resolve_v2_job_times(request: H3Request, assets: list[dict[str, Any]],
                          measurements: Mapping[str, Any], *, conform_timeline: bool = False) -> H3Request:
    from .request_v2 import FPS, SAMPLE_RATE, guide_frame, resolve_time
    value = copy.deepcopy(request.value)
    identities = {row["asset"]: row.get("sha256") for row in assets}
    duration = value.get("duration")
    duration_frames = int(Fraction(duration) * FPS) if duration is not None else None
    ends = []
    for item in value["media"]:
        name = item.get("id", item["occurrence_id"])
        tracks = measurements.get(identities.get(item["asset"]), {}).get("tracks", [])
        item["resolved_streams"] = {}
        modality = item.get("modality")
        selected_kinds = ({"audio"} if modality == "audio" else {"video"} if modality == "image"
                          or modality == "video" and (item["role"] == "guide"
                              or item["role"] == "reference" and not item.get("audio", True))
                          else {"video", "audio"})
        for track in tracks:
            kind = track["stream"]
            if kind not in selected_kinds or kind in item["resolved_streams"]:
                continue  # Match the existing loaders' first-track selection.
            clock = FPS if kind == "video" else Fraction(SAMPLE_RATE)
            limit = Fraction(track["duration"]) * clock
            expression = item.get("range", [0, "end"])
            selected = []
            for i, t in enumerate(expression):
                number = next(iter(t.values())) if isinstance(t, Mapping) else t
                # A timeline conform owns the bounded head/tail repair policy.
                # Keep absolute requested PCM bounds for that validation; end-
                # relative expressions still resolve on the actual track clock.
                defer_coverage = (conform_timeline and kind == "audio" and item["role"] == "timeline"
                                  and modality == "video" and number != "end" and Fraction(number) >= 0)
                selected.append(resolve_time(t, clock=clock, end=None if defer_coverage else limit,
                                             source=True, path=f"{name}.range[{i}]"))
            if selected[1] <= selected[0]:
                raise PreparationError(f"{name}.range must have end > start on its {kind} clock")
            if kind == "audio" and item["role"] == "reference" and track.get("channels") not in {1, 2}:
                raise PreparationError(f"{name}: unsupported audio channel layout {track.get('channel_layout')}; explicitly downmix to mono or stereo")
            origin = Fraction(track.get("start_pts", 0))
            item["resolved_streams"][kind] = {"track": track["index"], "clock": int(clock), "range": selected,
                                               "source_pts": origin + Fraction(selected[0], clock),
                                               "source_end_pts": origin + Fraction(selected[1], clock)}
            if selected[1] > limit:
                item["resolved_streams"][kind]["coverage_repair"] = {
                    "policy": "timeline_conform", "measured_end": math.floor(limit),
                    "requested_end": selected[1],
                }
        kind = item.get("modality")
        selected = item["resolved_streams"].get(kind)
        if selected:
            item["resolved_range"] = selected["range"]
        if item["role"] != "timeline":
            continue
        frame = resolve_time(item["at"], clock=FPS, end=duration_frames,
                             path=f"{name}.at", point=True)
        item["resolved_at"] = {"unit": "frames", "value": frame}
        if kind == "image":
            ends.append(frame + 1)
        elif selected:
            span = Fraction(selected["range"][1] - selected["range"][0], selected["clock"])
            ends.append(frame + math.ceil(span * FPS))
        elif item.get("resolved_range"):
            clock = SAMPLE_RATE if kind == "audio" else FPS
            ends.append(frame + math.ceil(Fraction(item["resolved_range"][1] - item["resolved_range"][0], clock) * FPS))
    if duration_frames is None:
        if not ends:
            raise PreparationError("duration cannot be inferred without measured placements")
        duration_frames = max(ends)
        value["duration"] = Fraction(duration_frames, FPS)
    for item in value["media"]:
        name = item.get("id", item["occurrence_id"])
        if item["role"] == "guide":
            frame = guide_frame(item["at"], end=duration_frames, path=f"{name}.at")
            item["resolved_at"] = {"unit": "frames", "value": frame}
        for index, edit in enumerate(item.get("edit", [])):
            clock = FPS if edit["stream"] == "video" else Fraction(SAMPLE_RATE)
            end = int(Fraction(value["duration"]) * clock)
            edit_span = [resolve_time(t, clock=clock, end=end, path=f"{name}.edit[{index}].during[{i}]")
                         for i, t in enumerate(edit["during"])]
            if edit_span[1] <= edit_span[0]:
                raise PreparationError(f"{name}.edit[{index}].during must have end > start")
            edit["resolved"] = {"unit": "frames" if edit["stream"] == "video" else "samples", "range": edit_span}
            # Temporary adapter for the existing mask/compile entry points.
            edit["during"] = [Fraction(t, clock) for t in edit_span]
        if item.get("resolved_range"):
            clock = SAMPLE_RATE if item.get("modality") == "audio" else FPS
            item["range"] = [Fraction(t, clock) for t in item["resolved_range"]]
    from .request_v2 import _identity_value, json_times
    encoded = json.dumps(json_times(_identity_value(value)), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return H3Request(value=value, digest=hashlib.sha256(encoded).hexdigest())


def _admit_insert_placement(request: H3Request):
    """Refuse interior snapping/overflow before conforming or sealing a job."""
    from h3.generation import GenerationInputs, _insert_context_plan

    value = request.value
    timeline = [item for item in value.get("media", ()) if item.get("role") == "timeline"]
    if len(timeline) != 1 or timeline[0].get("modality") != "video":
        return None
    item = timeline[0]
    first = item.get("resolved_at", {}).get("value", 0)
    if first <= 0:
        return None
    name = item.get("id", item["occurrence_id"])
    if first % 51:
        raise PreparationError(f"{name}: insert offset {first} must be a positive multiple of 51 frames; "
                               "choose an explicit aligned placement, without snapping")
    streams = item.get("resolved_streams", {})
    selected = streams.get("video", {}).get("range") or item.get("resolved_range")
    if not isinstance(selected, list) or len(selected) != 2:
        raise PreparationError(f"{name}: insert requires a measured complete source range")
    count = selected[1] - selected[0]
    placed = [{"id": name, "occurrence": item["occurrence_id"], "modality": "video", "stream": "video",
               "interval": [first, first + count], "source_offset": selected[0]}]
    audio = streams.get("audio", {})
    if audio.get("coverage_repair"):
        raise PreparationError(f"{name}: insert requires source audio covering the complete clip; no padding is allowed")
    if audio.get("range"):
        a, b = audio["range"]
        placed.append({"id": name, "occurrence": item["occurrence_id"], "modality": "video", "stream": "audio",
                       "interval": [first * 2000, first * 2000 + b - a], "source_offset": a})
    grants = tuple({**edit, "id": f"{name}.edit[{index}]", "interval": edit["resolved"]["range"]}
                   for index, edit in enumerate(item.get("edit", ())))
    try:
        return _insert_context_plan(GenerationInputs(
            canvas={"frames": int(Fraction(value["duration"]) * 24), "fps": 24, "sample_rate": 48000},
            placed=tuple(placed), grants=grants, conditioning=(), prompt=value["prompt"], model={}, sampling={}))
    except ValueError as exc:
        raise PreparationError(str(exc)) from exc


def _conform_insert_source(source: Path, destination: Path, **options) -> dict[str, Any]:
    """Retain source-conformance guards and losslessly encode the kept insert."""
    from .conform import conform_source
    from h3.engine_facts import facts

    manifest = conform_source(source, destination, **options)
    timing, output = manifest["timing"], manifest["output"]
    if any(timing[key] for key in ("head_pad_samples", "tail_pad_samples", "audio_offset_samples")):
        raise PreparationError(f"{source.name}: insert requires aligned complete source AV; "
                               "prepare the source explicitly first; no PCM padding or shift is allowed")
    frames, width, height = output["frames"], output["width"], output["height"]
    first, last = map(Fraction, options.get("video_range") or (options["start"], options["end"]))
    audio_first, audio_last = map(Fraction, options.get("audio_range") or (options["start"], options["end"]))
    if any((value * 48000).denominator != 1 for value in (audio_first, audio_last)):
        raise PreparationError(f"{source.name}: insert source audio endpoints must be whole samples")
    anchor = Fraction(str(timing["video_start_seconds"])) + first
    end = Fraction(str(timing["video_start_seconds"])) + last
    square = manifest["source"]["sample_aspect_assumed_square"]
    if output["fit"] == "fill":
        scale = facts().fill_filter(width, height, square_default=square)
    else:
        scale = (f"scale=w='if(gt(dar,{width}/{height}),{width},max(2,trunc({height}*dar/2)*2))':"
                 f"h='if(gt(dar,{width}/{height}),max(2,trunc({width}/dar/2)*2),{height})',"
                 f"setsar=1,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
        if square:
            scale = "setsar=1," + scale
    video = (f"trim=start={float(anchor):.15f}:end={float(end):.15f},"
             f"setpts=PTS-({float(anchor):.15f})/TB,fps=24:start_time=0:round=near,"
             f"trim=end_frame={frames},{scale},setsar=1")
    audio = (f"aresample=48000,atrim=start_sample={int(audio_first * 48000)}:"
             f"end_sample={int(audio_last * 48000)},asetpts=N/SR/TB")
    candidate = destination / "exact-source.mp4"
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-copyts", "-i", str(source),
            "-filter_complex", f"[0:v:0]{video}[v];[0:a:0]{audio}[a]", "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "rgb24",
            "-c:a", "alac", "-sample_fmt", "s16p", "-ar", "48000", str(candidate)],
            check=True, capture_output=True, text=True, timeout=120)
        if _file_digest(source) != manifest["source"]["sha256"]:
            raise PreparationError("insert source changed while conforming")
        _check_source_av_rate("conformed insert source", candidate, expected_size=(width, height))
        digest = _file_digest(candidate)
        tracks = _measure_originals([{"path": str(candidate), "sha256": digest}])[digest]["tracks"]
        picture = next((row for row in tracks if row["stream"] == "video"), {})
        sound = next((row for row in tracks if row["stream"] == "audio"), {})
        if picture.get("count") != frames or sound.get("count") != frames * 2000:
            raise PreparationError("conformed insert must contain every selected frame and PCM sample, without padding")
        measurement = options["validate"](candidate)
        manifest["decoded_av"] = measurement.to_dict() if hasattr(measurement, "to_dict") else dict(measurement)
        candidate.replace(destination / "source.mp4")
        manifest["output"]["sha256"] = digest
        manifest["audio"] = {"sample_rate": 48000, "codec": "alac"}
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise PreparationError(f"could not losslessly prepare insert: {getattr(exc, 'stderr', '') or exc}") from exc
    finally:
        candidate.unlink(missing_ok=True)


def _conform_identity(conform: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not conform:
        return None
    return {"source": {key: val for key, val in conform["source"].items() if key != "path"},
            "output": {key: val for key, val in conform["output"].items() if key != "file"},
            "audio": conform.get("audio"), "timing": conform.get("timing")}


def _native_model_pins(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read existing host/native bundle data before the one snapshot is sealed."""
    from copy import deepcopy

    from providers.contributions import job_snapshot_facts
    from h3.generation import (
        _h3_locked_urls,
        character_swap_asset_sha256,
        character_swap_asset_size_bytes,
        select_native_model_pins,
    )

    selected = deepcopy(job)
    adapters = selected['model'].get('adapters', [])
    if adapters:
        digest = character_swap_asset_sha256()
        adapters[0].update(sha256=digest, size_bytes=character_swap_asset_size_bytes(digest))
    _, _, conditions = job_snapshot_facts(job)
    _, rows = select_native_model_pins(_h3_locked_urls(), selected,
                                       continuation='continuation' in conditions)
    return list(rows.values())


def _native_host_lock_identity(models: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Selected host model provenance."""
    from h3.engine_facts import facts
    locks = facts().locked_models()
    result = {}
    for model in models:
        destination = f"{model['subdir']}/{model['name']}"
        pin = locks.get(destination)
        result[destination] = ({key: getattr(pin, key) for key in
            ('repository', 'revision', 'path', 'sha256', 'bytes', 'url')} if pin is not None else None)
    return result


def _native_workflow_sources(job: Mapping[str, Any]) -> dict[str, Any]:
    """Identity of the maintained native builder, compiler and latent projection."""
    root = Path(__file__).resolve().parents[1]
    names = ['h3/generation.py', 'generation/compile.py', 'h3/masks.py', 'h3/timing.py']
    result = {}
    for name in names:
        try:
            result[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        except FileNotFoundError:
            result[name] = None
    return result


def _still_holds(value: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve exact still ownership without confusing sampled and delivered time."""
    from h3.generation import generation_timing, still_chunk
    from .request_v2 import json_times

    images = [item for item in value["media"]
              if item.get("role") == "timeline" and item.get("modality") == "image"]
    if not images:
        return []
    delivered = int(Fraction(value["duration"]) * 24)
    # Identity may describe fewer frames than a model run can admit. Keep the
    # true delivery count below; only sampled metadata uses the model minimum.
    timing = generation_timing(Fraction(max(5, delivered), 24))
    rows = []
    occupied: dict[tuple[int, int], str] = {}
    for item in images:
        name = item.get("id", item["occurrence_id"])
        frame = item.get("resolved_at", {}).get("value")
        if type(frame) is not int or not 0 <= frame < delivered:
            raise PreparationError(f"{name}: still frame must be inside the delivered canvas [0,{delivered})")
        hold = item.get("hold", "chunk")
        if hold not in ("chunk", "frame"):
            raise PreparationError(f"{name}: hold must be chunk or frame")
        chunk = still_chunk(frame)
        previous = occupied.get(tuple(chunk))
        if previous is not None:
            raise PreparationError(f"stills {previous} and {name} share H3 latent chunk [{chunk[0]},{chunk[1]})")
        occupied[tuple(chunk)] = name
        span = [frame, frame + 1] if hold == "frame" else [chunk[0], min(delivered, chunk[1])]
        rows.append({"occurrence": item["occurrence_id"], "id": name,
                     "requested_at": json_times(item["at"]), "requested_frame": frame,
                     "snapped_chunk": chunk, "delivered_hold": span,
                     "source_offset": 0, "hold": hold,
                     "frozen_chunk": chunk if hold == "chunk" else None,
                     "requested_frame_count": delivered, "sampled_frame_count": timing["raw_frames"],
                     "delivered_frame_count": delivered,
                     **({"warning": "A single exact frame uses soft guidance; a small jump is possible."}
                        if hold == "frame" else {})})
    return rows


def _prepare_still_canvas(job: Mapping[str, Any], bindings: Mapping[str, Any], destination: Path
                          ) -> dict[str, Any]:
    """Build lossless full-canvas source context from sealed occurrence bindings.

    Black pixels and silent PCM in gaps are stand-ins, never delivered owners.
    The full sampled chunk remains present when its delivered hold is clipped.
    The returned prepared stills let the caller bind any size conform explicitly.
    """
    import wave

    from PIL import Image

    from .compose import CompositionError, _decode_exact_pcm, _decoded_rgb
    from h3.generation import generation_timing

    canvas = job["canvas"]
    width, height, delivered = canvas["width"], canvas["height"], canvas["frames"]
    require_resolved_job_fields(job)
    timing = generation_timing(Fraction(delivered, 24))
    sampled = timing["raw_frames"]
    stills = [row["still"] for row in job["placed"] if row.get("modality") == "image"]
    if not stills:
        raise PreparationError("full-canvas still preparation requires an exact still")
    chunks = {}
    for row in stills:
        chunk = tuple(row["snapped_chunk"])
        if chunk in chunks:
            raise PreparationError(f"stills {chunks[chunk]} and {row['id']} share H3 latent chunk {chunk}")
        chunks[chunk] = row["id"]
    by_asset = {row["asset"]: row for row in bindings["assets"]}
    occurrences = {row["occurrence"]: row for row in bindings["occurrence_bindings"]}
    paths = {}
    for row in job["placed"]:
        occurrence = row["occurrence"]
        binding = occurrences.get(occurrence)
        if binding is None:
            raise PreparationError(f"{row['id']}: missing prepared occurrence binding")
        record = by_asset.get(binding.get("prepared_asset", binding["asset"]))
        if not record or record.get("status") != "resolved":
            raise PreparationError(f"{row['id']}: exact occurrence is unresolved")
        path = Path(record["path"])
        if record.get("sha256") != binding.get("prepared_sha256") or _file_digest(path) != record["sha256"]:
            raise PreparationError(f"{row['id']}: prepared occurrence bytes changed")
        if row.get("modality") == "image" and row["stream"] != "video":
            raise PreparationError(f"{row['id']}: a still cannot own audio")
        paths[occurrence] = path
    owners = _remaining_ownership(job["placed"], job["grants"])
    for index, (row, span) in enumerate(owners):
        for other, previous in owners[:index]:
            if row["stream"] == other["stream"] and max(span[0], previous[0]) < min(span[1], previous[1]):
                raise PreparationError(f"exact {row['stream']} owners {other['id']} and {row['id']} overlap")
    destination.mkdir(parents=True, exist_ok=True)
    raw = destination / "still-canvas.rgb"
    audio = destination / "still-canvas.wav"
    source = destination / "prepared-still-source.mkv"
    stride = width * height * 3
    prepared_images = {}
    decoded_audio = {}
    channels = None
    try:
        with raw.open("w+b") as output:
            output.truncate(sampled * stride)
            for row, span in owners:
                if row["stream"] != "video":
                    continue
                occurrence = row["occurrence"]
                path = paths[occurrence]
                binding = occurrences[occurrence]
                offset = binding.get("prepared_offsets", {}).get("video", binding.get("prepared_local_offset", 0))
                first = offset + span[0] - row["interval"][0]
                if row["modality"] == "image":
                    with Image.open(path) as image:
                        if getattr(image, "n_frames", 1) != 1:
                            raise PreparationError(f"{row['id']}: exact still must contain one image")
                        image = image.convert("RGB")
                        if image.size != (width, height):
                            image = image.resize((width, height), Image.Resampling.LANCZOS)
                        prepared = destination / f"still-{len(prepared_images)}.png"
                        image.save(prepared, format="PNG")
                    prepared_images[occurrence] = {"path": str(prepared), "sha256": _file_digest(prepared),
                                                    "source_sha256": binding["prepared_sha256"]}
                    path, first = prepared, 0
                    if row["still"]["hold"] == "chunk":
                        span = row["still"]["snapped_chunk"]
                output.seek(span[0] * stride)
                for picture in _decoded_rgb(path, first=first, count=span[1] - span[0],
                                            width=width, height=height, still=row["modality"] == "image"):
                    output.write(picture)
        pieces = []
        for row, span in owners:
            if row["stream"] != "audio":
                continue
            occurrence = row["occurrence"]
            path = paths[occurrence]
            if path not in decoded_audio:
                pcm, channels = _decode_exact_pcm(path, expected_channels=channels)
                decoded_audio[path] = pcm
            pcm = decoded_audio[path]
            binding = occurrences[occurrence]
            offset = binding.get("prepared_offsets", {}).get("audio", binding.get("prepared_local_offset", 0))
            first = offset + span[0] - row["interval"][0]
            count = span[1] - span[0]
            if first < 0 or len(pcm) < (first + count) * channels * 2:
                raise PreparationError(f"{row['id']}: source PCM does not cover its owned samples")
            pieces.append((span[0], pcm[first * channels * 2:(first + count) * channels * 2]))
        channels = channels or 2
        baseline = bytearray(sampled * 2000 * channels * 2)
        for first, pcm in pieces:
            baseline[first * channels * 2:first * channels * 2 + len(pcm)] = pcm
        with wave.open(str(audio), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(2)
            output.setframerate(48000)
            output.writeframes(baseline)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                        "-video_size", f"{width}x{height}", "-framerate", "24", "-i", str(raw),
                        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-fflags", "+bitexact",
                        "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-c:v", "ffv1",
                        "-level", "3", "-pix_fmt", "gbrp", "-c:a", "pcm_s16le", str(source)],
                       check=True, capture_output=True)
    except (CompositionError, OSError, subprocess.SubprocessError) as exc:
        raise PreparationError(f"could not prepare exact-still canvas: {exc}") from exc
    finally:
        raw.unlink(missing_ok=True)
        audio.unlink(missing_ok=True)
    return {"path": str(source), "sha256": _file_digest(source), "stills": stills,
            "prepared_stills": prepared_images, "requested_frame_count": delivered,
            "sampled_frame_count": sampled, "delivered_frame_count": delivered}


def _prepare_still_bindings(preparation: dict[str, Any], out_dir: str | Path | None) -> None:
    """Seal resized stills per occurrence before compilation or composition."""
    import tempfile

    from PIL import Image

    from .stages import stable_digest

    job = preparation["job"]
    size = (job["canvas"]["width"], job["canvas"]["height"])
    assets = {row["asset"]: row for row in preparation["assets"]}
    owners = {row["occurrence"]: row for row in job["placed"] if row.get("modality") == "image"}
    root = None
    for binding in preparation["occurrence_bindings"]:
        if binding["occurrence"] not in owners:
            continue
        record = assets.get(binding["prepared_asset"], {})
        if record.get("status") != "resolved":
            continue
        path = Path(record["path"])
        if _file_digest(path) != binding["prepared_sha256"]:
            raise PreparationError(f"{binding['occurrence']}: still changed during preparation")
        try:
            with Image.open(path) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise PreparationError(f"{binding['occurrence']}: exact still must contain one image")
                if image.size == size:
                    continue
                if root is None:
                    root = (Path(out_dir) / "still-inputs" if out_dir is not None
                            else Path(tempfile.mkdtemp(prefix="h3-still-inputs-")))
                    root.mkdir(parents=True, exist_ok=True)
                prepared = root / f"{binding['occurrence']}.png"
                image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(prepared, format="PNG")
        except (OSError, ValueError) as exc:
            raise PreparationError(f"{binding['occurrence']}: could not prepare exact still: {exc}") from exc
        identity = f"h3-still:{binding['occurrence']}"
        if identity in assets:
            raise PreparationError(f"{identity}: prepared still binding collides with an authored asset")
        digest = _file_digest(prepared)
        preparation["assets"].append({"asset": identity, "status": "resolved", "path": str(prepared.resolve()),
                                       "sha256": digest, "size": prepared.stat().st_size})
        binding.update(prepared_asset=identity, prepared_sha256=digest, conform_transform="resize_lanczos")
    keys = ("job", "occurrence_bindings", "measurements", "intent", "intent_digest")
    preparation["job_digest"] = stable_digest({key: preparation[key] for key in keys})


def _resolved_job(intent: H3Request, resolved: H3Request, assets: list[dict[str, Any]],
                  measurements: Mapping[str, Any], source_conform: Any,
                  source_binding_asset: str | None = None,
                  original_bindings: Mapping[str, str] | None = None,
                  provider_inputs: Any = None, admitted_snapshot: Any = None, *,
                  out_dir: str | Path | None = None, prepared_files=None) -> dict[str, Any]:
    """Freeze path-free job semantics separately from prepared file bindings."""
    from .compile import _reference_port_order
    from h3.generation import LIMITS, GenerationInputs, guide_crop
    from .request_v2 import (
        FPS,
        continuation_prefix_conflict,
        _validate_output_prefix,
        prefix_video_geometry,
        effective_settings,
        json_times,
        resolve_time,
    )
    from .stages import stable_digest
    from providers.contributions import pair_branches

    value = resolved.value
    stills = {row["occurrence"]: row for row in _still_holds(value)}
    prompt = value["prompt"]
    if isinstance(prompt, list):
        end_frame = int(Fraction(value["duration"]) * FPS)
        segments = []
        for index, segment in enumerate(prompt):
            path = f"prompt[{index}].during"
            try:
                span = [resolve_time(t, clock=FPS, end=end_frame, path=f"{path}[{i}]")
                        for i, t in enumerate(segment["during"])]
            except H3RequestError as exc:
                raise PreparationError(str(exc)) from exc
            if span[1] <= span[0]:
                raise PreparationError(f"{path} must have end > start")
            segments.append({"authored_index": index, "interval": span, "text": segment["text"]})
        # The sort is stable; each authored span (including overlap or gaps)
        # remains independently inspectable on the final delivery clock.
        prompt = sorted(segments, key=lambda row: row["interval"][0])
    try:
        _validate_output_prefix(value["media"], value.get("duration"),
                                required=intent.pending_output_check or "lead_in" in value.get("output", {}))
    except H3RequestError as exc:
        raise PreparationError(str(exc)) from exc
    prefix_conflict = continuation_prefix_conflict(
        value["media"], prefix_video_geometry(value["media"], value.get("duration")), value.get("duration"))
    if prefix_conflict:
        raise PreparationError(prefix_conflict)
    placed, grants, conditioning, bindings = [], [], [], []
    timed_guides = []
    guide_positions: dict[tuple[str, int], str] = {}
    by_asset = {row["asset"]: row for row in assets}
    by_name = {row.get("id", row["occurrence_id"]): row["occurrence_id"] for row in value["media"]}
    references = {row.get("id", row["occurrence_id"]): row for row in value["media"] if row["role"] == "reference"}
    reference_modalities = {row["occurrence_id"]: row.get("modality") for row in references.values()}
    default_references = [name for name, row in references.items() if row.get("use") != "replacement"]
    settings = effective_settings(resolved)
    active_video = []
    for item in value["media"]:
        occurrence = item["occurrence_id"]
        name = item.get("id", occurrence)
        asset = by_asset.get(item["asset"], {})
        conformed = bool(source_conform and item["role"] == "timeline" and item.get("modality") == "video")
        bindings.append({"occurrence": occurrence, "asset": item["asset"], "sha256": asset.get("sha256"),
                         "prepared_asset": source_binding_asset if conformed else (original_bindings or {}).get(occurrence, item["asset"]),
                         "tracks": copy.deepcopy(item.get("resolved_streams", {})),
                         "conform": _conform_identity(source_conform) if conformed else None,
                         "conform_transform": "trim_fill" if conformed else "identity",
                         "prepared_sha256": source_conform["output"]["sha256"] if conformed else asset.get("sha256"),
                         "prepared_local_offset": 0 if conformed else (item.get("resolved_range") or [0])[0],
                         "prepared_offsets": {stream: 0 if conformed else row["range"][0]
                                              for stream, row in item.get("resolved_streams", {}).items()},
                         "destination_frame": item.get("resolved_at", {}).get("value")})
        if item["role"] == "guide":
            modality = item.get("modality")
            stream = "audio" if modality == "audio" else "video"
            selected = item.get("resolved_streams", {}).get(stream, {}).get("range")
            frame = item["resolved_at"]["value"]
            try:
                crop = guide_crop(modality, frame, selected, int(Fraction(value["duration"]) * 24), label=name)
            except ValueError as exc:
                raise PreparationError(str(exc)) from exc
            position = (stream, frame)
            if position in guide_positions:
                raise PreparationError(f"guides {guide_positions[position]} and {name} share the same {stream} guide frame {frame}")
            guide_positions[position] = name
            timed_guides.append({"occurrence": occurrence, "id": name, "asset": item["asset"],
                           "modality": modality, "status": "soft", "requested_at": json_times(item["at"]),
                           "resolved_frame": frame, "source_range": list(selected), **crop})
            continue
        if item["role"] == "reference":
            conditioning.append({"occurrence": occurrence, "id": name, "asset": item["asset"],
                                 "modality": item.get("modality"), "use": item.get("use", "conditioning"),
                                 **({"audio": item["audio"]} if "audio" in item else {}),
                                 **({"for": item["for"]} if "for" in item else {}),
                                 "streams": copy.deepcopy(item.get("resolved_streams", {}))})
            continue
        for stream in (("video",) if item.get("modality") == "image" else
                       tuple(item.get("resolved_streams", {})) or (("audio",) if item.get("modality") == "audio" else ("video", "audio"))):
            clock = 24 if stream == "video" else 48000
            start = item["resolved_at"]["value"] * clock // 24
            selected = item.get("resolved_streams", {}).get(stream, {}).get("range")
            if selected is None:
                primary = item.get("resolved_range")
                primary_clock = 48000 if item.get("modality") == "audio" else 24
                if primary:
                    selected = [int(Fraction(t * clock, primary_clock)) for t in primary]
                elif item.get("range"):
                    raise PreparationError(f"{name}.range requires a measured source clock")
                else:
                    selected = [0, int(Fraction(value["duration"]) * clock)]
            count = 1 if item.get("modality") == "image" else selected[1] - selected[0]
            still = stills.get(occurrence)
            placed.append({"occurrence": occurrence, "id": name, "stream": stream,
                           "modality": item.get("modality"), "hard": item.get("hard", False),
                           "interval": list(still["delivered_hold"]) if still else
                               [start, min(int(Fraction(value["duration"]) * clock), start + count)],
                           "source_offset": selected[0], "clock": clock,
                           **({"still": still} if still else {})})
        for index, edit in enumerate(item.get("edit", [])):
            guides = edit.get("guides", default_references if edit["stream"] == "video" and edit["action"] == "generate" else [])
            grant = {"id": f"{name}.edit[{index}]", "occurrence": occurrence,
                     "stream": edit["stream"], "interval": list(edit["resolved"]["range"]),
                     "action": edit["action"], "region": edit.get("mask"),
                     **({"channels": edit["channels"]} if "channels" in edit else {}),
                     "strength": edit.get("strength", 1), "seed": edit.get("seed", settings.get("seed")),
                     "seed_authored": "seed" in edit,
                     "strength_authored": "strength" in edit,
                     "references": [{"id": guide, "occurrence": by_name[guide]} for guide in guides]}
            mask_id = (grant.get("region") or {}).get("asset")
            if mask_id is not None:
                mask_asset = by_asset.get(mask_id, {})
                grant["region_sha256"] = None
                if mask_asset.get("status") == "resolved":
                    try:
                        grant["region_sha256"] = _file_digest(Path(mask_asset["path"]))
                    except (OSError, KeyError) as exc:
                        raise PreparationError(f"grant {grant['id']} mask asset {mask_id!r} cannot be read") from exc
                    if grant["region_sha256"] != mask_asset.get("sha256"):
                        raise PreparationError(f"grant {grant['id']} mask asset {mask_id!r} changed during preparation")
            grants.append(grant)
            if grant["stream"] == "video" and grant["action"] == "generate" and grant["strength"] > 0:
                active_video.append(grant)
    pass_limits = LIMITS["edit"]["limits"]["regions_per_pass"]["value"]
    for first, second in zip(active_video, active_video[1:]):
        if len({first["seed"], second["seed"]}) > pass_limits["seeds"]:
            conflict = LIMITS["edit"]["conflicts"][0]
            raise _GrantConflictError(conflict["message"].format(first=first["id"], second=second["id"], first_value=first["seed"], second_value=second["seed"]))
        first_refs = _reference_port_order(tuple(row["occurrence"] for row in first["references"]), reference_modalities)
        second_refs = _reference_port_order(tuple(row["occurrence"] for row in second["references"]), reference_modalities)
        if len({first_refs, second_refs}) > pass_limits["reference_sets"]:
            conflict = LIMITS["edit"]["conflicts"][1]
            raise _GrantConflictError(conflict["message"].format(first=first["id"], second=second["id"], first_value=[row["id"] for row in first["references"]], second_value=[row["id"] for row in second["references"]]))
    generated_video = [grant for grant in grants
                       if grant["stream"] == "video" and grant["action"] == "generate"]
    # A zero-only pass keeps its source, but its exposed inert sampler binding
    # still follows the first generated-video operation, as the public adapter did.
    pass_seed = (active_video or generated_video)[0]["seed"] if (active_video or generated_video) else settings["seed"]
    for grant in grants:
        if grant["action"] != "generate" or grant["strength"] == 0:
            grant["seed"] = None
        elif grant["stream"] == "audio":
            # Supplied PCM is spliced, while generated audio shares the paired
            # sampler's effective seed rather than imposing a second default.
            grant["seed"] = None if grant["references"] else pass_seed
    owners = _remaining_ownership(placed, grants)
    replacement_occurrences = {row["occurrence"] for row in conditioning if row["use"] == "replacement"}
    for grant in grants:
        if (grant["stream"] == "audio" and grant["action"] == "generate" and grant["strength"] > 0
                and any(ref["occurrence"] in replacement_occurrences for ref in grant["references"])):
            # Supplied PCM replaces the released source but remains an exact
            # ownership claim, unlike an ordinary generation permission.
            owners.append(({"stream": "audio", "occurrence": grant["id"],
                            "id": f"{grant['id']} replacement audio"}, grant["interval"]))
    for index, (row, span) in enumerate(owners):
        for other, previous in owners[:index]:
            if (other["stream"] == row["stream"] and other["occurrence"] != row["occurrence"]
                    and max(previous[0], span[0]) < min(previous[1], span[1])):
                raise PreparationError(f"exact {row['stream']} owners {other['id']} and {row['id']} overlap")
    job = asdict(GenerationInputs(
        canvas={**value.get("canvas", {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}),
                "fps": 24, "sample_rate": 48000, "frames": int(Fraction(value["duration"]) * 24)},
        placed=tuple(placed), grants=tuple(grants), conditioning=tuple(conditioning), prompt=prompt,
        model={"base": settings.get("model"), "adapters": [settings["adapter"]] if settings.get("adapter") else []},
        sampling={**{key: val for key, val in settings.items() if key not in {"model", "adapter"}}, "seed": pass_seed},
        passes=({"id": "pass-1"},),
        branches=pair_branches(provider_inputs) or ({"id": "omni", "encoder": "Omni"},)))
    # Keep historical no-guide jobs byte-compatible.
    job.pop("guides", None)
    if timed_guides:
        job["guides"] = timed_guides
    # Authored per-reference values ride the job only when present, so every
    # uncontrolled job keeps its historical bytes and digests.
    job.pop("controls", None)
    if value.get("controls"):
        job["controls"] = copy.deepcopy(value["controls"])
    job = json.loads(json.dumps(json_times(job)))
    _admit_bridge_placement(job, bindings, assets)
    from providers.contributions import ArchivedBindings, snapshot_for_job, snapshot_from_job
    if admitted_snapshot is None or isinstance(provider_inputs, ArchivedBindings):
        from h3.generation import native_runtime_requirements
        native_models = _native_model_pins(job)
        snapshot = snapshot_for_job(LIMITS, job, provider_inputs, native_models=native_models,
            occurrence_bindings=bindings, prepared_assets=assets, out_dir=out_dir, prepared_files=prepared_files,
            native_host_lock_identity=_native_host_lock_identity(native_models),
            native_runtime=native_runtime_requirements(), native_workflow_sources=_native_workflow_sources(job))
        if admitted_snapshot is not None and snapshot.digest != admitted_snapshot['digest']:
            raise ValueError('typed input archive differs from the prepared source snapshot')
        job['contribution_snapshot'] = {'document': snapshot.as_dict(), 'digest': snapshot.digest}
    else:
        job['contribution_snapshot'] = admitted_snapshot
        snapshot_from_job(job)
    _admit_job_controls(job)
    # Physical locators remain in preparation.assets, outside the sealed job.
    envelope = {"job": job, "occurrence_bindings": bindings, "measurements": {digest: {key: val for key, val in row.items() if key != "_probe"} for digest, row in measurements.items()},
                "intent": intent.value, "intent_digest": intent.digest}
    return {**envelope, "job_digest": stable_digest(envelope)}


def _admit_job_controls(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Admit the job's authored values against its own frozen snapshot, or refuse."""
    if not job.get("controls"):
        return []
    from providers.contributions import snapshot_from_job
    from providers.reference_contract import ReferenceContractError, admit_controls
    try:
        return admit_controls(snapshot_from_job(job), job["controls"], job["conditioning"], job.get("branches", ()))
    except (ReferenceContractError, ValueError, KeyError, TypeError) as exc:
        raise PreparationError(str(exc)) from exc


def _admit_bridge_placement(job: Mapping[str, Any], bindings, assets) -> None:
    """Check both complete AV owners before admitting a native bridge."""
    from h3.generation import _bridge_context_plan, _is_bridge_job
    if not _is_bridge_job(job):
        return
    try:
        context = _bridge_context_plan(job["canvas"], job["placed"], job["grants"])
        from .compose import _decode_exact_pcm, _occurrence_source
        preparation = {"assets": assets, "occurrence_bindings": bindings}
        channels = None
        for owner in context.sources:
            audio_owner = next(row for row in job["placed"] if row["occurrence"] == owner["occurrence"] and row["stream"] == "audio")
            path, offset = _occurrence_source(preparation, audio_owner)
            pcm, channels = _decode_exact_pcm(path, expected_channels=channels)
            count = audio_owner["interval"][1] - audio_owner["interval"][0]
            if len(pcm) < (offset + count) * channels * 2:
                raise ValueError(f"{owner['id']}: bridge source audio is short; no PCM padding is allowed")
    except ValueError as exc:
        raise PreparationError(str(exc)) from exc


def _subtract_owned_interval(spans: list[list[int]], removed: list[int]) -> list[list[int]]:
    first, last = removed
    return [part for left, right in spans
            for part in ([left, min(right, first)], [max(left, last), right])
            if part[0] < part[1]]


def _remaining_ownership(placed, grants):
    """Subtract each occurrence's full-stream releases from its own exact spans.

    A spatial permission leaves protected pixels, so it cannot discharge an
    exact picture owner's temporal footprint or another occurrence's rights.
    """
    owners = []
    for row in placed:
        spans = [list(row["interval"])]
        for grant in grants:
            if (grant["occurrence"] != row["occurrence"] or grant["stream"] != row["stream"]
                    or grant["action"] != "generate" or grant["strength"] == 0):
                continue
            if row["stream"] == "video" and not (grant.get("region") or {}).get("full_frame"):
                continue
            spans = _subtract_owned_interval(spans, grant["interval"])
        owners.extend((row, span) for span in spans)
    return owners


def require_resolved_job_fields(job: Mapping[str, Any], *, error_type: type[Exception] = PreparationError) -> None:
    """Refuse incomplete sealed rows instead of inventing missing semantics."""
    def require(row: Mapping[str, Any], path: str, fields: tuple[str, ...]) -> None:
        if not isinstance(row, Mapping):
            raise error_type(f"resolved job {path} must be an object")
        for field in fields:
            if field not in row:
                raise error_type(f"resolved job {path} is missing required field {field}")

    require(job, "record", ("canvas", "placed", "grants", "conditioning", "prompt", "model", "sampling"))
    for index, row in enumerate(job["placed"]):
        require(row, f"placed[{index}]", ("modality", "hard"))
        if row.get("modality") == "image":
            require(row, f"placed[{index}]", ("still",))
        if "still" in row:
            from h3.generation import generation_timing, still_chunk
            hold = row["still"]
            require(hold, f"placed[{index}].still", ("occurrence", "id", "requested_at", "requested_frame",
                "snapped_chunk", "delivered_hold", "source_offset", "hold", "frozen_chunk",
                "requested_frame_count", "sampled_frame_count", "delivered_frame_count"))
            frame, mode, frames = hold["requested_frame"], hold["hold"], job["canvas"]["frames"]
            if (row["modality"] != "image" or row["stream"] != "video" or row["hard"]
                    or row["clock"] != 24 or type(frame) is not int
                    or not 0 <= frame < frames or mode not in ("chunk", "frame")):
                raise error_type(f"{row['id']}: invalid exact-still owner")
            from .request_v2 import FPS, resolve_time
            try:
                requested = resolve_time(hold["requested_at"], clock=FPS, end=frames,
                                         path=f"{row['id']}.at", point=True)
            except H3RequestError as exc:
                raise error_type(f"{row['id']}: invalid exact-still requested position") from exc
            chunk = still_chunk(frame)
            span = [frame, frame + 1] if mode == "frame" else [chunk[0], min(frames, chunk[1])]
            if (requested != frame or hold["occurrence"] != row["occurrence"] or hold["id"] != row["id"]
                    or hold["source_offset"] != row["source_offset"] or row["source_offset"] != 0
                    or hold["snapped_chunk"] != chunk or hold["delivered_hold"] != span or row["interval"] != span
                    or hold["frozen_chunk"] != (chunk if mode == "chunk" else None)
                    or hold["requested_frame_count"] != frames or hold["delivered_frame_count"] != frames
                    or hold["sampled_frame_count"] != generation_timing(Fraction(max(5, frames), 24))["raw_frames"]):
                raise error_type(f"{row['id']}: exact-still metadata differs from its owned span")
    for index, row in enumerate(job["conditioning"]):
        if row.get("modality") == "video":
            require(row, f"conditioning[{index}]", ("audio",))
    for index, row in enumerate(job["grants"]):
        path = f"grants[{index}]"
        require(row, path, ("seed_authored", "strength_authored"))
        for field in ("seed_authored", "strength_authored"):
            if type(row[field]) is not bool:
                raise error_type(f"resolved job {path}.{field} must be a boolean")
        if row["stream"] == "audio":
            require(row, path, ("channels",))
        if (row.get("region") or {}).get("asset") is not None:
            require(row, path, ("region_sha256",))


def has_resolved_job_envelope(preparation: Mapping[str, Any]) -> bool:
    """Recognize a sealed envelope even if one of its required members is absent."""
    return any(key in preparation for key in ("job", "job_digest", "occurrence_bindings", "intent_digest"))


def _bound_prepared_mask(grant: Mapping[str, Any], assets: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Find the existing compiler handoff for this grant, outside frozen intent."""
    matches = []
    for asset in assets.values():
        derivation = asset.get("derivation", {})
        index = derivation.get("index")
        if (str(asset.get("binding", "")).startswith("permission_mask_")
                and type(index) is int and index >= 0
                and derivation.get("occurrence_id") == grant["occurrence"]
                and grant["id"].endswith(f".edit[{index}]")
                and derivation.get("selector") == grant.get("region")):
            matches.append(asset)
    if len(matches) > 1:
        raise PreparationError(f"grant {grant['id']} has ambiguous prepared permission masks")
    return matches[0] if matches else None


def validate_prepared_permissions(preparation: Mapping[str, Any], *,
                                  compilation: Mapping[str, Any] | None = None) -> None:
    """Bind each derived raster to its sealed grant and compiled byte identity.

    This checks the local handoff's consistency. Only comparison with the
    host-retained build commitment authenticates a reopened worker build.
    Original mask files may have been replaced by their compiled derivatives;
    their sealed selectors and original digests remain in the resolved job.
    """
    job = preparation.get("job")
    if not isinstance(job, Mapping):
        return
    validate_resolved_job(preparation)
    assets = preparation.get("assets", [])
    derived = [row for row in assets if str(row.get("binding", "")).startswith("permission_mask_")]
    changes = preparation.get("mask_schedule", {}).get("video", {}).get("changes", [])
    selected = [change for change in changes if change.get("prepared_mask_asset") is not None]
    by_id = {row.get("asset"): row for row in derived}
    # Composition resolves a path from the entire prepared asset table. A
    # second row carrying a derived asset's ID would shadow its verified path.
    if sum(row.get("asset") in by_id for row in assets) != len(by_id):
        raise PreparationError("prepared permission asset identities are duplicated")
    if any(change["prepared_mask_asset"] not in by_id for change in selected):
        raise PreparationError("prepared permission mask is missing from its scheduled grant")
    if compilation is None:
        if not derived and "compiled" not in preparation:
            return
        from .stages import _load_compilation
        compilation = _load_compilation(preparation)
    published = compilation.get("managed_assets", {}).get("manifest", {}).get("assets", [])
    expected = {row.get("binding"): row for row in published
                if str(row.get("binding", "")).startswith("permission_mask_")}
    if set(expected) != {row.get("binding") for row in derived} or len(expected) != len(derived):
        raise PreparationError("prepared permission set differs from its compilation")

    # The native compiler advances the slot for every positive video grant,
    # including moving masks, which have no derived raster in the archive.
    video_grants = [grant for grant in job["grants"] if grant["stream"] == "video"
                    and grant["action"] == "generate" and grant["strength"] > 0]
    slots = {f"permission_mask_{index}": grant for index, grant in enumerate(video_grants)}
    scheduled_grants = set()
    for change in changes:
        if change.get("action") != "generate":
            continue
        grant = next((grant for grant in video_grants if grant["occurrence"] == change.get("occurrence_id")
                      and grant["id"].endswith(f".edit[{change.get('index')}]")), None)
        if (grant is None or grant["id"] in scheduled_grants or change.get("area") != grant.get("region")
                or change.get("mask_asset") not in (None, (grant.get("region") or {}).get("asset"))):
            raise PreparationError("scheduled video permission differs from its sealed grant")
        scheduled_grants.add(grant["id"])
    if len(scheduled_grants) != len(video_grants):
        raise PreparationError("scheduled video permission is missing its sealed grant")

    for row in derived:
        derivation = row.get("derivation")
        if not isinstance(derivation, Mapping) or type(derivation.get("index")) is not int:
            raise PreparationError("prepared permission has no exact grant association")
        grant = slots.get(row["binding"])
        if (grant is None or grant["occurrence"] != derivation.get("occurrence_id")
                or not grant["id"].endswith(f".edit[{derivation['index']}]")
                or derivation.get("selector") != grant.get("region")):
            raise PreparationError("prepared permission differs from its sealed grant selector or occurrence")
        linked = [change for change in selected if change["prepared_mask_asset"] == row["asset"]]
        if len(linked) != 1 or linked[0].get("action") != "generate":
            raise PreparationError("prepared permission differs from its scheduled grant association")
        change = linked[0]
        if derivation != {"selector": change.get("area"), "mask_asset": change.get("mask_asset"),
                          "occurrence_id": change.get("occurrence_id"), "index": change.get("index")}:
            raise PreparationError("prepared permission differs from its scheduled grant association")
        sealed = expected[row["binding"]]
        try:
            path = Path(row["path"])
            valid = (row.get("status") == "resolved" and row.get("member") == sealed["member"]
                     and row.get("sha256") == sealed["sha256"]
                     and _file_digest(path) == sealed["sha256"]
                     and path.stat().st_size == row.get("size") == sealed["size"])
        except (OSError, KeyError, TypeError) as exc:
            raise PreparationError("prepared permission artifact cannot be read") from exc
        if not valid:
            raise PreparationError("prepared permission artifact bytes differ from its compiled grant")


def validate_resolved_job(preparation: Mapping[str, Any]) -> None:
    """Validate the frozen job independently of its legacy compile adapter."""
    if not has_resolved_job_envelope(preparation):
        return  # Legacy inputs without a resolved-job envelope use their adapter.
    from .request_v2 import read_prepared_request
    from .stages import stable_digest

    keys = ("job", "occurrence_bindings", "measurements", "intent", "intent_digest")
    for key in keys:
        if key not in preparation:
            raise PreparationError(f"resolved job envelope is incomplete: missing required field {key}")
    envelope = {key: preparation[key] for key in keys}
    if stable_digest(envelope) != preparation.get("job_digest"):
        raise PreparationError("resolved job or occurrence bindings digest mismatch")
    require_resolved_job_fields(preparation["job"])
    from providers.contributions import snapshot_from_job
    try:
        snapshot_from_job(preparation['job'])
    except (ValueError, KeyError, TypeError) as exc:
        raise PreparationError(str(exc)) from exc
    read_prepared_request(preparation["intent"], preparation["intent_digest"], require_normalized_v2=True)
    if (preparation["intent"].get("controls") or None) != (preparation["job"].get("controls") or None):
        raise PreparationError("resolved job controls differ from the authored intent")
    _admit_job_controls(preparation["job"])
    occurrences = [row["occurrence"] for row in preparation["occurrence_bindings"]]
    expected = [row["occurrence_id"] for row in preparation["intent"]["media"]]
    if occurrences != expected or len(set(occurrences)) != len(occurrences):
        raise PreparationError("resolved job occurrence bindings do not match authored intent")
    assets = {row["asset"]: row for row in preparation.get("assets", [])}
    for binding in preparation["occurrence_bindings"]:
        asset = assets.get(binding.get("prepared_asset", binding["asset"]))
        if asset and asset.get("status") == "resolved" and asset.get("sha256") != binding["prepared_sha256"]:
            raise PreparationError(f"{binding['occurrence']}: prepared bytes do not match occurrence binding digest")
        if binding.get("conform") is not None and stable_digest(binding["conform"]) != stable_digest(_conform_identity(preparation.get("source_conform"))):
            raise PreparationError(f"{binding['occurrence']}: conform transform does not match frozen binding")
    for grant in preparation["job"]["grants"]:
        mask_id = (grant.get("region") or {}).get("asset")
        if mask_id is None:
            continue
        if _bound_prepared_mask(grant, assets) is not None:
            # Compilation handed custody to the prepared asset, as in the
            # legacy composer. Its record is not authenticated by job_digest.
            continue
        asset = assets.get(mask_id, {})
        expected = grant["region_sha256"]
        if expected is None and asset.get("status") != "resolved":
            continue
        try:
            actual = _file_digest(Path(asset["path"]))
        except (OSError, KeyError, TypeError) as exc:
            raise PreparationError(f"grant {grant['id']} mask asset {mask_id!r} cannot be read") from exc
        if not isinstance(expected, str) or asset.get("sha256") != expected or actual != expected:
            raise PreparationError(f"grant {grant['id']} mask asset {mask_id!r} differs from its sealed digest")


def schedule_from_job(preparation: Mapping[str, Any]) -> dict[str, Any]:
    """Project the job's integer ownership intervals to the legacy composer."""
    validate_resolved_job(preparation)
    schedule = copy.deepcopy(preparation["mask_schedule"])
    job = preparation.get("job")
    if not isinstance(job, Mapping):
        return schedule
    owners = _remaining_ownership(job["placed"], job["grants"])
    # Keep spatial permissions attached to their owner. A full release on A
    # grants no authority over an exact B occupying that released interval.
    video_changes = []
    spatial_intervals = []
    for change in schedule["video"].get("changes", []):
        if change.get("action") != "generate":
            video_changes.append(change)
            continue
        grant = next((row for row in job["grants"]
                      if row["occurrence"] == change.get("occurrence_id") and row["stream"] == "video"
                      and row["id"].endswith(f".edit[{change.get('index')}]")), None)
        if grant is None:
            video_changes.append(change)
            continue
        is_partial = not (grant.get("region") or {}).get("full_frame")
        if is_partial:
            spans = [[max(grant["interval"][0], span[0]), min(grant["interval"][1], span[1])]
                     for owner, span in owners
                     if owner["stream"] == "video" and owner["occurrence"] == grant["occurrence"]]
            spans = [span for span in spans if span[0] < span[1]]
        else:
            spans = [list(grant["interval"])]
            for owner, span in owners:
                if owner["stream"] == "video" and owner["occurrence"] != grant["occurrence"]:
                    spans = _subtract_owned_interval(spans, span)
        for span in spans:
            video_changes.append({**change, "during": [float(Fraction(t, 24)) for t in span]})
            if is_partial:
                spatial_intervals.append(span)
    schedule["video"]["changes"] = video_changes
    for stream in ("video", "audio"):
        clock = 24 if stream == "video" else 48000
        count = job["canvas"]["frames"] * clock // 24
        kept = [span for row, span in owners if row["stream"] == stream]
        partial = spatial_intervals if stream == "video" else []
        boundaries = sorted({0, count, *(x for span in kept + partial for x in span)})
        protected, generated = [], []
        for start, end in zip(boundaries, boundaries[1:]):
            if start >= count or end <= start:
                continue
            keep = any(a <= start and end <= b for a, b in kept) and not any(a <= start and end <= b for a, b in partial)
            target = protected if keep else generated
            interval = [float(Fraction(start, clock)), float(Fraction(end, clock))]
            if target and target[-1][1] == interval[0]:
                target[-1][1] = interval[1]
            else:
                target.append(interval)
        schedule[stream]["protected_intervals"] = protected
        schedule[stream]["generated_intervals"] = generated
    schedule["source_protected"] = not any(schedule[stream]["generated_intervals"] for stream in ("video", "audio"))
    schedule.pop("digest", None)
    from .request_v2 import json_times
    schedule["digest"] = hashlib.sha256(json.dumps(json_times(schedule), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    return schedule


def _probe_conditioning(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise PreparationError("conditioning limits require ffprobe")
    try:
        result = subprocess.run([ffprobe, "-v", "error", "-show_entries",
            "stream=codec_type,duration,start_time,nb_frames,width,height,avg_frame_rate,sample_rate,channels:format=duration", "-of", "json", str(path)],
            check=False, capture_output=True, text=True, timeout=30)
        payload = json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise PreparationError(f"cannot measure conditioning media {path.name!r}: {exc}") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("streams"), list):
        raise PreparationError(f"conditioning media {path.name!r} is unreadable (conditioning clip 2–15 seconds)")
    return dict(payload)



def _retained_video_frames(loaded: int, target: int) -> int | None:
    """Apply the pinned H3 node's target cap and 5+17k alignment."""
    frames = min(loaded, target)
    return frames - ((frames - 5) % 17) if frames >= 5 else None


def _reference_size(
    modality: str, width: int, height: int, *, canvas: tuple[int, int] = DEFAULT_SIZE,
) -> dict[str, int]:
    # MiniMaxH3ReferenceToVideo uses the target canvas area for image size "match".
    if modality == "image":
        scale = min(1.0, math.sqrt((canvas[0] * canvas[1]) / (width * height)))
        w, h = width * scale, height * scale
    else:
        ratio = width / height
        w, h = (768 * ratio, 768) if ratio >= 1 else (768, 768 / ratio)
        if w * h > 768 * 1344:
            scale = math.sqrt((768 * 1344) / (w * h))
            w, h = w * scale, h * scale
        cw, ch = max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
        if width * height >= cw * ch:
            return {"width": cw, "height": ch}
        w, h = width, height
    return {"width": max(32, round(w / 32) * 32), "height": max(32, round(h / 32) * 32)}

def _admit_conditioning(request: H3Request, assets: list[dict[str, Any]], warnings: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    """Apply the shared reference table before scheduling any paid/runtime work."""
    from .compose import _number, _streams
    warnings = warnings if warnings is not None else []
    original_measurements = _MEASURED_CONDITIONING_INPUTS.get()
    resolved = {str(row["asset"]): Path(str(row["path"])) for row in assets
                if row.get("status") == "resolved" and isinstance(row.get("path"), str)}
    refs = [row for row in request.value["media"] if row.get("role") == "reference" and row.get("use") != "replacement"]
    counts = {"image": 0, "video": 0, "audio": 0}
    totals = {"image": Fraction(0), "video": Fraction(0), "audio": Fraction(0)}
    total_uncertainty = {"video": Fraction(0), "audio": Fraction(0)}
    files = 0
    entry: dict[str, int] = {
        "image": _BUILDER_SLOT_VALUES["image"],
        "video": _BUILDER_SLOT_VALUES["video"],
        "audio": _BUILDER_SLOT_VALUES["audio"],
    }
    duration_clock = {"video": 24, "audio": 48000}
    canvas = request.value.get("canvas")
    target_size = (canvas["width"], canvas["height"]) if isinstance(canvas, Mapping) else DEFAULT_SIZE
    measurements: list[dict[str, Any]] = []
    for item in refs:
        modality = item.get("modality")
        if modality not in counts:
            raise PreparationError(f"conditioning occurrence {item['occurrence_id']!r} has unresolved modality; declare image, video, or audio")
        counts[modality] += 1
        files += 1
        ordinal = counts[modality]
        slot = {"image": f"ref_images.ref_image_{ordinal - 1}", "video": f"ref_videos.ref_video_{ordinal - 1}", "audio": f"ref_audios.ref_audio_{ordinal - 1}"}[modality]
        tag = {"image": f"<Picture {ordinal}>", "video": f"<Video {ordinal}>", "audio": None}[modality]
        measurement: dict[str, Any] = {"occurrence": item["occurrence_id"], "modality": modality,
            "trim": item.get("range"), "bound_file": None, "tracks": [], "retained_picture_frames": None,
            "audio_duration_seconds": None, "slot": slot, "tag": tag, "effective_size": None,
            "resource_estimate": {"schema_valid": False, "qualified": False, "observed": False, "raw_bytes": None}}
        if modality == "video":
            measurement["audio_enabled"] = item.get("audio", True)
        measurements.append(measurement)
        path = resolved.get(str(item["asset"]))
        if path is None:
            continue
        measurement["bound_file"] = str(path)
        if modality == "image":
            digest = next((row.get("sha256") for row in assets if row["asset"] == item["asset"]), None)
            track = next(iter((original_measurements or {}).get(digest, {}).get("tracks", [])), {})
            try:
                if "width" in track and "height" in track:
                    width, height = track["width"], track["height"]
                else:
                    from PIL import Image
                    with Image.open(path) as image:
                        width, height = image.size
                        image.verify()
            except Exception as exc:
                raise PreparationError(f"conditioning image metadata is unreadable: {item['occurrence_id']}") from exc
            measurement["tracks"] = ["video"]
            measurement["effective_size"] = _reference_size(modality, width, height, canvas=target_size)
            measurement["retained_picture_frames"] = 1
            measurement["resource_estimate"].update({"schema_valid": True, "raw_bytes": measurement["effective_size"]["width"] * measurement["effective_size"]["height"] * 3})
            continue
        digest = next((row.get("sha256") for row in assets if row["asset"] == item["asset"]), None)
        probe = (original_measurements or {}).get(digest, {}).get("_probe")
        if probe is None:
            probe = _probe_conditioning(path)
        measurement["tracks"] = [str(row.get("codec_type")) for row in probe.get("streams", []) if isinstance(row, Mapping)]
        streams = _streams(probe, modality)
        if not streams:
            raise PreparationError(f"conditioning clip 2–15 seconds: {item['occurrence_id']} has no {modality} stream")
        stream = streams[0]
        measured = _number(stream.get("duration"))
        measured_tracks = (original_measurements or {}).get(digest, {}).get("tracks", [])
        if measured is None:
            measured = next((_number(row["duration"]) for row in measured_tracks if row["stream"] == modality), None)
        width, height = stream.get("width"), stream.get("height")
        if (
            modality == "video"
            and isinstance(width, int)
            and width > 0
            and isinstance(height, int)
            and height > 0
        ):
            measurement["effective_size"] = _reference_size(modality, width, height)
        if measured is None:
            raise PreparationError(f"conditioning clip 2–15 seconds: cannot measure {item['occurrence_id']} duration")
        selected = item.get("resolved_range")
        if isinstance(selected, list) and len(selected) == 2:
            start, end = (float(v) / duration_clock[modality] for v in selected)
            if end > measured + 1e-6:
                raise PreparationError(f"conditioning clip 2–15 seconds: {item['occurrence_id']} trim ends past measured stream duration")
            span_exact = Fraction(int(selected[1]) - int(selected[0]), duration_clock[modality])
            span = float(span_exact)
        else:
            span = measured
            span_exact = Fraction(str(span))
            start = 0.0
            end = measured
        clip_min, clip_max = LIMITS["reference"]["limits"]["clip_seconds"]["value"]
        exact_trim = isinstance(selected, list) and len(selected) == 2
        uncertainty = Fraction(0) if exact_trim else Fraction(1, duration_clock[modality])
        if span_exact < Fraction(str(clip_min)) - uncertainty or span_exact > Fraction(str(clip_max)) + uncertainty:
            raise PreparationError(f"conditioning clip 2–15 seconds: {item['occurrence_id']} selects {span:.3f}s")
        if span_exact <= Fraction(str(clip_min)) + uncertainty or span_exact >= Fraction(str(clip_max)) - uncertainty:
            warnings.append({"limit": "clip_seconds", "message": f"{item['occurrence_id']} selects {span:.3f}s near the clip duration limit."})
        if modality == "video":
            video_bound = (
                int(selected[1]) - int(selected[0])
                if isinstance(selected, list)
                else math.ceil(span * 24 - 1e-9) + 1
            )
            totals[modality] += Fraction(video_bound, 24)
        else:
            video_bound = None
            totals[modality] += span_exact
        if not exact_trim:
            total_uncertainty[modality] += Fraction(2, 24) if modality == "video" else Fraction(1, 48000)
        if modality == "video":
            # Estimate the loader's maximum 24-fps frames from metadata; the
            # actual filter output and node-retained count remain unobserved.
            assert video_bound is not None
            bound = video_bound
            duration = request.value.get("duration")
            if duration is not None:
                from h3.timing import frame_index, smallest_h3_run_at_least
                target = smallest_h3_run_at_least(frame_index(float(duration), "duration"))
            else:
                target = bound
            estimate = _retained_video_frames(bound, target)
            measurement["retained_picture_frames_estimate"] = {"value": estimate, "kind": "metadata_upper_bound", "observed": False}
            effective = measurement["effective_size"]
            measurement["resource_estimate"].update({"schema_valid": True, "raw_bytes_upper_bound": estimate * effective["width"] * effective["height"] * 3 if estimate is not None and effective else None})
        else:
            measurement["resource_estimate"]["schema_valid"] = True
        if modality == "video" and item.get("audio", True):
            audio_streams = _streams(probe, "audio")
            if not audio_streams:
                raise PreparationError(f"conditioning soundtrack trim: {item['occurrence_id']} requests audio but the video has no audio stream")
            audio_duration = _number(audio_streams[0].get("duration"))
            if audio_duration is None:
                audio_duration = next((_number(row["duration"]) for row in measured_tracks if row["stream"] == "audio"), None)
            if audio_duration is None:
                raise PreparationError(f"conditioning soundtrack trim: cannot measure soundtrack for {item['occurrence_id']}")
            audio_start, audio_end = start, end
            try:
                video_origin = float(stream.get("start_time", 0))
                audio_origin = float(audio_streams[0].get("start_time", 0))
            except (TypeError, ValueError):
                raise PreparationError(f"conditioning soundtrack trim: cannot measure stream start for {item['occurrence_id']}") from None
            if not math.isfinite(video_origin) or not math.isfinite(audio_origin):
                raise PreparationError(f"conditioning soundtrack trim: cannot measure stream start for {item['occurrence_id']}")
            if video_origin + audio_start < audio_origin - 1e-6 or video_origin + audio_end > audio_origin + audio_duration + 1e-6:
                raise PreparationError(f"conditioning soundtrack trim: {item['occurrence_id']} trim ends past measured audio stream duration")
            # VHS frame_load_cap=0 extracts the whole soundtrack; capped loads
            # extract the selected span, independent of H3 picture truncation.
            bound_audio = span if exact_trim else audio_duration
            totals["audio"] += span_exact if exact_trim else Fraction(str(audio_duration))
            if not exact_trim:
                total_uncertainty["audio"] += Fraction(1, 48000)
            measurement["audio_duration_seconds"] = bound_audio
        elif modality == "audio":
            measurement["audio_duration_seconds"] = span
            channels = int(stream.get("channels") or 1)
            measurement["resource_estimate"]["raw_bytes"] = round(span * int(stream.get("sample_rate") or 48000) * channels * 4)
    # Audio tags follow node input order: video soundtracks, then standalone clips.
    audio_index = 0
    pairs = list(zip([row for row in refs if row.get("modality") in counts], measurements))
    for item, measurement in pairs:
        if item.get("modality") == "video" and item.get("audio", True):
            audio_index += 1
            measurement["audio_tag"] = f"<Audio {audio_index}>"
    for item, measurement in pairs:
        if item.get("modality") == "audio":
            audio_index += 1
            measurement["tag"] = f"<Audio {audio_index}>"
            measurement["input_type"] = "AUDIO"
    for row in measurements:
        estimate = row["resource_estimate"]["raw_bytes"]
        row["resource_estimate"].update({"qualified": estimate is not None, "unit": "bytes"})
    for modality, slot_limit in entry.items():
        if counts[modality] > slot_limit:
            raise PreparationError(f"builder slots {entry}: {modality} has {counts[modality]} references (limit {slot_limit})")
    if files > LIMITS["reference"]["limits"]["conditioning_files"]["value"]:
        raise PreparationError("conditioning files 12: supplied conditioning occurrences exceed 12")
    if files == LIMITS["reference"]["limits"]["conditioning_files"]["value"]:
        warnings.append({"limit": "conditioning_files", "message": "Conditioning references are at the 12-file limit."})
    for modality, total in totals.items():
        limit = Fraction(str(LIMITS["reference"]["limits"]["modality_seconds"]["value"]))
        uncertainty = total_uncertainty.get(modality, Fraction(0))
        if total > limit + uncertainty:
            raise PreparationError(f"per modality total 15 seconds: {modality} selects {float(total):.3f}s")
        if total >= limit - uncertainty:
            warnings.append({"limit": "modality_seconds", "message": f"{modality} selects {float(total):.3f}s near the modality duration limit."})
    return measurements


class _SourceAVError(H3RequestError, PreparationError):
    """A G21-shaped source error that remains catchable as PreparationError."""


def _missing_ffprobe(message: str) -> _SourceAVError:
    return _SourceAVError(
        message, code="H3_SOURCE_AV_FFPROBE", field="source.asset",
        fix="Install ffprobe and ensure it is available on PATH",
    )


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _video_stream_types(path: Path) -> set[str]:
    """Inspect timeline streams before composition permissions are sealed."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise _missing_ffprobe("Character Swap source inspection requires ffprobe")
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        payload = json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise PreparationError(f"cannot inspect Character Swap source video streams: {exc}") from exc
    streams = payload.get("streams") if isinstance(payload, Mapping) else None
    if not isinstance(streams, list):
        raise PreparationError("ffprobe returned no stream list for the Character Swap source video")
    return {
        str(row["codec_type"])
        for row in streams
        if isinstance(row, Mapping) and isinstance(row.get("codec_type"), str)
    }


def _resolve_assets(request: H3Request, asset_map: Mapping[str, str] | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for asset_id in _asset_ids(request):
        raw_path = asset_map.get(asset_id) if asset_map else None
        record: dict[str, Any] = {"asset": asset_id}
        if raw_path is None:
            record.update({"kind": "managed_asset", "status": "unresolved"})
        else:
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file():
                raise PreparationError(f"asset {asset_id!r} does not resolve to a file: {path}")
            record.update(
                {
                    "kind": "file",
                    "status": "resolved",
                    "path": str(path),
                    "size": path.stat().st_size,
                    "sha256": _file_digest(path),
                }
            )
        records.append(record)
    return records


def _validate_mask_assets(request: H3Request, assets: list[dict[str, Any]]) -> None:
    """Fail before scheduling when a resolved video mask breaks the contract."""

    from .compose import CompositionError, iter_mask_frames, probe_mask

    resolved = {
        str(record["asset"]): Path(str(record["path"]))
        for record in assets
        if record.get("status") == "resolved" and isinstance(record.get("path"), str)
    }
    duration = request.value["duration"]
    total = round(float(duration) * 24)
    for item in request.value["media"]:
        for edit in item.get("edit", []):
            mask = edit.get("mask")
            if edit.get("stream") != "video" or not isinstance(mask, Mapping) or "asset" not in mask:
                continue
            mask_id = str(mask["asset"])
            path = resolved.get(mask_id)
            if path is None:
                continue
            source = resolved.get(str(item["asset"])) if item.get("modality") == "video" else None
            start = round(float(edit["during"][0]) * 24)
            end = round(float(edit["during"][1]) * 24)
            try:
                info = probe_mask(path, mask_id=mask_id, source=source, duration=duration)
                if info["kind"] != "video":
                    continue
                if "threshold" in mask:
                    raise H3RequestError(f"mask {mask_id!r} has unsupported field: threshold for video mask")
                width, height = _mask_dimensions(path, mask_id)
                for index, frame in enumerate(
                    iter_mask_frames(path, start_frame=0, count=total, width=width, height=height)
                ):
                    red = frame[::3]
                    if not red == frame[1::3] == frame[2::3]:
                        raise PreparationError(f"mask video {mask_id!r} frame {index}: Color mask channels disagree")
                    values = set(red)
                    if not values <= {0, 255}:
                        raise PreparationError(
                            f"mask video {mask_id!r} frame {index} has values other than 0 and 255"
                        )
                    if not start <= index < end and values - {0}:
                        raise PreparationError(
                            f"mask video {mask_id!r} frame {index} is non-zero outside the edit's during"
                        )
            except CompositionError as exc:
                raise PreparationError(f"mask video {mask_id!r}: {exc}") from exc


def _mask_dimensions(path: Path, mask_id: str) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise PreparationError(f"mask video {mask_id!r} inspection requires ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        check=False, capture_output=True, text=True, timeout=30,
    )
    try:
        width, height = (int(part) for part in result.stdout.strip().split(","))
    except ValueError as exc:
        raise PreparationError(f"mask video {mask_id!r} has no readable dimensions") from exc
    return width, height


SOURCE_AV_RATE_CODE = "H3_SOURCE_AV_RATE"
SOURCE_AV_CONFORM_HINT = "H3 could not prepare the requested audiovisual source"
_SOURCE_AV_RATE = Fraction(24, 1)
# One output frame at 24 fps, the same bound compose.py applies to continuation audio coverage.
_SOURCE_AV_TOLERANCE_SECONDS = 1.0 / 24.0


def _rate_fraction(text: Any) -> Fraction | None:
    try:
        rate = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def _seconds(text: Any) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fps_text(rate: Fraction | None) -> str:
    return f"{float(rate):.3f} fps" if rate is not None else "unknown fps"


def _check_source_av_rate(
    asset_id: str, path: Path, *, expected_size: tuple[int, int] = DEFAULT_SIZE,
) -> None:
    """Reject a source-backed video that is not exactly 24/1 CFR or whose audio and video diverge."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise _missing_ffprobe(f"{SOURCE_AV_RATE_CODE}: source {asset_id!r} rate check requires ffprobe")
    payload = _MEASURED_SOURCE_PROBES.get().get(str(path))
    if payload is None:
        try:
            result = subprocess.run(
                [
                    ffprobe, "-v", "error", "-show_entries",
                    "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
                    "-of", "json", str(path),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            payload = json.loads(result.stdout) if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise _SourceAVError(
                f"{SOURCE_AV_RATE_CODE}: cannot probe source {asset_id!r}: {exc}",
                code="H3_SOURCE_AV_PROBE", field="source.asset",
                fix="Check that ffprobe can read the source and retry",
            ) from exc
        except json.JSONDecodeError:
            payload = None
    streams = payload.get("streams") if isinstance(payload, Mapping) else None
    if not isinstance(streams, list):
        raise _SourceAVError(
            f"H3_SOURCE_AV_PROBE: cannot read media streams for source {asset_id!r}",
            code="H3_SOURCE_AV_PROBE", field="source.asset",
            fix="Provide a readable audiovisual source and retry",
        )
    video = next((row for row in streams if isinstance(row, Mapping) and row.get("codec_type") == "video"), None)
    audio = next((row for row in streams if isinstance(row, Mapping) and row.get("codec_type") == "audio"), None)
    if video is None:
        raise _SourceAVError(
            f"{SOURCE_AV_RATE_CODE}: source {asset_id!r} has no video stream; {SOURCE_AV_CONFORM_HINT}",
            code=SOURCE_AV_RATE_CODE, field="source.asset", fix="Check the source range, audio and video and retry",
        )
    container = payload.get("format") if isinstance(payload, Mapping) else None
    container_duration = _seconds(container.get("duration")) if isinstance(container, Mapping) else None
    r_rate = _rate_fraction(video.get("r_frame_rate"))
    avg_rate = _rate_fraction(video.get("avg_frame_rate"))
    video_duration = _seconds(video.get("duration"))
    if video_duration is None:
        video_duration = container_duration
    audio_duration: float | None = None
    if audio is not None:
        audio_duration = _seconds(audio.get("duration"))
        if audio_duration is None:
            audio_duration = container_duration

    problems: list[str] = []
    if r_rate != _SOURCE_AV_RATE or avg_rate != _SOURCE_AV_RATE:
        problems.append("video is not exactly 24/1 CFR")
    if (video.get("width"), video.get("height")) != expected_size:
        problems.append(f"video dimensions are not {expected_size[0]}x{expected_size[1]}")
    if video_duration is None or (audio is not None and audio_duration is None):
        problems.append("durations could not be measured")
    elif (
        audio is not None
        and audio_duration is not None
        and video_duration is not None
        and abs(audio_duration - video_duration) > _SOURCE_AV_TOLERANCE_SECONDS
    ):
        problems.append(
            f"audio and video durations differ by more than {_SOURCE_AV_TOLERANCE_SECONDS:.6f}s"
        )
    if not problems:
        return

    audio_text = f"{audio_duration:.6f}s" if audio_duration is not None else "none"
    video_text = f"{video_duration:.6f}s" if video_duration is not None else "unknown"
    measured = (
        f"video r_frame_rate={video.get('r_frame_rate')} ({_fps_text(r_rate)}), "
        f"avg_frame_rate={video.get('avg_frame_rate')} ({_fps_text(avg_rate)}); "
        f"dimensions {video.get('width')}x{video.get('height')}; "
        f"video duration {video_text}, audio duration {audio_text}"
    )
    hint = SOURCE_AV_CONFORM_HINT
    codec = audio.get("codec_name") if audio is not None else None
    if audio is not None and codec != "aac":
        hint += f" (audio codec is {codec})"
    code = SOURCE_AV_RATE_CODE if r_rate != _SOURCE_AV_RATE or avg_rate != _SOURCE_AV_RATE else (
        "H3_SOURCE_AV_SIZE" if (video.get("width"), video.get("height")) != expected_size
        else SOURCE_AV_RATE_CODE
    )
    raise _SourceAVError(
        f"{SOURCE_AV_RATE_CODE}: source {asset_id!r} rejected before any pod is held: "
        f"{'; '.join(problems)}. Measured {measured}. {hint}",
        code=code, field="source.asset", fix="Check the source range, audio and video and retry",
    )


def _check_source_av_rates(request: H3Request, assets: list[dict[str, Any]], measured: Mapping[str, Any] | None = None) -> None:
    """Probe each resolved source-backed video input; source-free and audio-only requests are not probed."""
    value = request.value
    if value.get("version") == 2:
        if not any(item.get("role") == "timeline" and item.get("modality") == "video"
                   for item in value["media"]):
            return
        targets = [
            str(item["asset"])
            for item in value["media"]
            if item.get("role") == "timeline" and item.get("modality") == "video"
        ]
    else:
        source = value.get("source")
        if value.get("operation") not in {"edit", "continue"} or not isinstance(source, Mapping):
            return
        targets = [str(source["asset"])]
    resolved = {
        str(record["asset"]): Path(str(record["path"]))
        for record in assets
        if record.get("status") == "resolved" and isinstance(record.get("path"), str)
    }
    expected_size = DEFAULT_SIZE
    if value.get("version") == 2:
        canvas = value.get("canvas")
        if isinstance(canvas, Mapping):
            expected_size = (int(canvas["width"]), int(canvas["height"]))
    for asset_id in dict.fromkeys(targets):
        path = resolved.get(asset_id)
        # An unresolved source is blocked_until_resolution, so no pod can be held for it.
        if path is None:
            continue
        digest = next((row.get("sha256") for row in assets if row["asset"] == asset_id), None)
        probe = (measured or {}).get(digest, {}).get("_probe")
        token = _MEASURED_SOURCE_PROBES.set({str(path): probe} if probe is not None else {})
        try:
            if expected_size == DEFAULT_SIZE:
                _check_source_av_rate(asset_id, path)
            else:
                _check_source_av_rate(asset_id, path, expected_size=expected_size)
        finally:
            _MEASURED_SOURCE_PROBES.reset(token)


def _v2_mask_schedule(
    request: H3Request,
    *,
    timeline_audio_presence: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Translate native-v2 timeline media into composer permissions.

    Timeline coverage is an authoritative baseline only for the streams the
    media actually carries. Everything outside that coverage must be
    generated. In particular, references in a source-free request never
    invent protected intervals.
    """

    value = request.value
    duration = float(value["duration"])
    baselines: dict[str, list[list[float]]] = {"video": [], "audio": []}
    changes: dict[str, list[dict[str, Any]]] = {"video": [], "audio": []}
    stills = {row["occurrence"]: row for row in _still_holds(value)}

    for item in value["media"]:
        if item["role"] == "timeline":
            if item.get("modality") == "image":
                baselines["video"].append([frame / 24 for frame in stills[item["occurrence_id"]]["delivered_hold"]])
                continue
            start = float(item["resolved_at"]["value"]) / 24.0
            raw_range = item.get("range")
            span = (
                float(raw_range[1]) - float(raw_range[0])
                if isinstance(raw_range, list) and len(raw_range) == 2
                else duration - start
            )
            end = min(duration, start + span)
            if end > start:
                modality = item.get("modality")
                if modality == "video":
                    baselines["video"].append([start, end])
                    # A measured silent video cannot own prepared audio.
                    has_audio = (timeline_audio_presence or {}).get(str(item["asset"]), True)
                    if has_audio:
                        baselines["audio"].append([start, end])
                elif modality == "audio":
                    baselines["audio"].append([start, end])

        for edit_index, edit in enumerate(item.get("edit", [])):
            # A zero-strength generation grant keeps the source. Other active
            # grants still contribute their own independent permissions.
            if edit.get("action") == "generate" and edit.get("strength", 1) == 0:
                continue
            stream = str(edit["stream"])
            start, end = map(float, edit["during"])
            if end > duration:
                raise MaskScheduleError(
                    f"media[{item['occurrence_id']}].edit[{edit_index}].during ends after duration"
                )
            record = {
                "occurrence_id": item["occurrence_id"],
                "index": edit_index,
                "during": [start, end],
                "action": edit["action"],
            }
            if stream == "video":
                record["area"] = dict(edit["mask"])
            else:
                record["channels"] = edit.get("channels", "all")
            if "guides" in edit:
                record["guides"] = edit["guides"]
            changes[stream].append(record)

    schedule: dict[str, Any] = {
        "schema_version": 2,
        "request_digest": request.digest,
        "profile": value.get("profile"),
        "operation": "transform" if any(item["role"] == "timeline" for item in value["media"]) else "generate",
        "duration": duration,
        "requires_resolution": [],
        "status": "ready",
    }
    for stream in ("video", "audio"):
        baseline = merge_intervals(baselines[stream])
        generated_edits = merge_intervals(
            record["during"]
            for record in changes[stream]
            if record["action"] == "generate"
        )
        preserved_edits = merge_intervals(
            record["during"]
            for record in changes[stream]
            if record["action"] == "preserve"
        )
        uncovered_preservation = [
            interval
            for interval in preserved_edits
            if interval_difference(interval, baseline)
        ]
        if uncovered_preservation:
            raise MaskScheduleError(
                f"{stream} preserve edit has no source {stream} coverage; keep it within the source interval or remove the preserve edit."
            )
        for interval in preserved_edits:
            if interval_difference(interval, generated_edits) != [interval]:
                raise MaskScheduleError(
                    f"{stream} generate and preserve edits overlap; separate their intervals."
                )
        generated = merge_intervals(
            [
                *generated_edits,
                *interval_difference([0.0, duration], baseline),
            ]
        )
        protected: list[list[float]] = []
        for interval in baseline:
            protected.extend(interval_difference(interval, generated))
        schedule[stream] = {
            "changes": changes[stream],
            "baseline_intervals": baseline,
            "generated_intervals": generated,
            "protected_intervals": merge_intervals(protected),
        }

    schedule["source_protected"] = not any(
        schedule[stream]["generated_intervals"] for stream in ("video", "audio")
    )
    encoded = json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode("utf-8")
    schedule["digest"] = hashlib.sha256(encoded).hexdigest()
    return schedule


def _validate_frozen_source(request: H3Request, source: Mapping[str, Any], path: Path,
                            envelope: Mapping[str, Any], *, canvas: tuple[int, int], intent_digest: str | None = None) -> dict[str, Any]:
    """Verify the controller's sealed derivative before using local coordinates."""
    record = envelope.get("conform")
    if (envelope.get("version") != 2 or envelope.get("request_digest") != (intent_digest or request.digest)
            or envelope.get("asset") != source.get("asset") or not isinstance(record, Mapping)):
        raise PreparationError("prepared source identity does not match the original request")
    origin, output = record.get("source"), record.get("output")
    managed = envelope.get("managed_source")
    if not isinstance(managed, Mapping):
        raise PreparationError("prepared source managed object descriptor is missing")
    if not isinstance(origin, Mapping) or not isinstance(output, Mapping):
        raise PreparationError("prepared source provenance is missing")
    try:
        expected_range = [Fraction(str(value)) for value in source["range"]]
        actual_range = [Fraction(str(value)) for value in origin["range_seconds"]]
        frame_value = (expected_range[1] - expected_range[0]) * 24
        expected_frames = round(frame_value)
        valid = (expected_range[0] >= 0 and expected_frames > 0
                 and len(actual_range) == 2 and expected_range == actual_range
                 and output["fit"] == source.get("fit", "fill")
                 and output["frames"] == expected_frames
                 and output["fps"] == 24 and (output["width"], output["height"]) == canvas
                 and output["range_seconds"] == [0, expected_frames / 24])
        selected_audio = source.get("resolved_streams", {}).get("audio")
        if selected_audio is not None:
            expected_audio = [Fraction(value, 48000) for value in selected_audio["range"]]
            actual_audio = [Fraction(str(value)) for value in origin.get("audio_range_seconds", origin["range_seconds"])]
            valid = valid and expected_audio == actual_audio
        digest = output["sha256"]
        original_digest = origin["sha256"]
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError) as exc:
        raise PreparationError("prepared source provenance is malformed") from exc
    if (not valid or not isinstance(digest, str) or len(digest) != 64
            or not isinstance(original_digest, str) or len(original_digest) != 64
            or any(char not in "0123456789abcdef" for char in original_digest)):
        raise PreparationError("prepared source provenance does not match the requested range")
    if source["asset"].startswith("sha256:") and source["asset"] != "sha256:" + original_digest:
        raise PreparationError("prepared source original digest does not match its media handle")
    if (managed.get("digest") != "sha256:" + digest or managed.get("sha256") != digest
            or not path.is_file() or _file_digest(path) != digest):
        raise PreparationError("prepared source digest mismatch")
    # A sealed digest binds bytes, but the envelope can still claim the wrong
    # geometry for those bytes. Probe the managed file before accepting it.
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise _missing_ffprobe("prepared source geometry check requires ffprobe")
    try:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=30,
        )
        # CSV includes an extra field separator when a stream carries side
        # data such as an ICC profile. Compare the named geometry fields only.
        stream, = json.loads(probe.stdout)["streams"]
        width, height = stream["width"], stream["height"]
        if type(width) is not int or type(height) is not int:
            raise ValueError("invalid video dimensions")
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
        raise PreparationError("cannot probe prepared source geometry") from exc
    if (width, height) != canvas:
        raise PreparationError(
            f"prepared source video dimensions {width}x{height} "
            f"do not match requested {canvas[0]}x{canvas[1]}"
        )
    if not isinstance(record.get("decoded_av"), Mapping):
        raise PreparationError("prepared source decoded AV measurement is missing")
    return dict(record)


def prepare_request(
    request: H3Request,
    *,
    asset_map: Mapping[str, str] | None = None,
    fps: float = 24.0,
    width: int | None = None,
    height: int | None = None,
    sample_rate: int = 48000,
    out_dir: str | Path | None = None,
    frozen_source: Mapping[str, Any] | None = None,
    provider_inputs: Any = None,
    _output_check_only: bool = False,
) -> dict[str, Any]:
    """Create a deterministic preparation manifest without touching a runtime."""

    if frozen_source is not None:
        if frozen_source.get('version') != 2:
            raise PreparationError('prepared source envelope version is unsupported; re-prepare this request with updated controller and worker')
        from providers.contributions import ContributionSnapshot
        record = frozen_source.get('contribution_snapshot')
        if not isinstance(record, Mapping) or set(record) != {'document', 'digest'}:
            raise PreparationError('prepared source is missing its contribution snapshot')
        try:
            ContributionSnapshot.restore(record['document'], record['digest'])
        except (ValueError, KeyError, TypeError) as exc:
            raise PreparationError(f'prepared source contribution snapshot invalid: {exc}') from exc

    if (width is None) != (height is None):
        raise PreparationError("width and height compatibility inputs must be supplied together")
    resolved_canvas = request.value.get("canvas")
    has_resolved_canvas = isinstance(resolved_canvas, Mapping)
    if has_resolved_canvas:
        effective_width = resolved_canvas.get("width")
        effective_height = resolved_canvas.get("height")
    else:
        effective_width, effective_height = DEFAULT_SIZE
    canvas = LIMITS["settings"]["limits"]["canvas_dimension"]["value"]
    # Compatibility for existing internal callers. Normalized request records
    # are authoritative: a compatibility argument may confirm, but cannot
    # replace, their canvas. Unresolved legacy records have no canvas to conflict.
    if width is not None and height is not None:
        if any(type(value) is not int or value < canvas["min"] or value > canvas["max"]
               or value % canvas["multiple"] for value in (width, height)):
            raise PreparationError(f"width and height 32–16384, multiples of 32: received {width}x{height}")
        if has_resolved_canvas and (width, height) != (effective_width, effective_height):
            raise PreparationError("width and height compatibility inputs cannot override the normalized request canvas")
        if not has_resolved_canvas:
            # Persisted normalized v2 requests predate the canvas field; their
            # identity and compiler both imply the historical default.
            if request.value.get("version") == 2 and request.value.get("profile") and (width, height) != DEFAULT_SIZE:
                raise PreparationError("width and height compatibility inputs cannot override the normalized request canvas")
            effective_width, effective_height = width, height
    width, height = effective_width, effective_height
    if any(type(value) is not int or value < canvas["min"] or value > canvas["max"] or value % canvas["multiple"] for value in (width, height)):
        raise PreparationError(f"width and height 32–16384, multiples of 32: received {width}x{height}")
    if fps <= 0 or sample_rate <= 0:
        raise PreparationError("fps and sample_rate must be positive")
    duration = request.value.get("duration") if request.value.get("version") == 2 else request.value.get("output", {}).get("duration")
    duration_limits = LIMITS["settings"]["limits"]["job_duration_seconds"]
    warnings = []
    if duration is not None and not duration_limits["value"][0] <= float(duration) <= duration_limits["value"][1]:
        warnings.append({"limit": "job_duration_seconds", "message": duration_limits["warning"]})
    original_request = request
    source_conform = None
    source_binding_asset = None
    original_bindings = {}
    is_v2 = request.value.get("version") == 2
    measurements = {}
    resolved_original = request
    insert_context = None
    if is_v2:
        original_asset_map = dict(asset_map or {})
        if frozen_source is not None:
            for item in request.value["media"]:
                alias = f"h3-original:{item['occurrence_id']}"
                if item.get("role") == "timeline" and item.get("modality") == "video" and alias in original_asset_map:
                    original_asset_map[item["asset"]] = original_asset_map[alias]
        original_assets = _resolve_assets(request, original_asset_map)
        frozen_origin = (frozen_source or {}).get("conform", {}).get("source", {})
        frozen_measurement = frozen_origin.get("original_measurement")
        frozen_assets = []
        for row in original_assets:
            if (isinstance(frozen_measurement, Mapping) and row["asset"] == frozen_source.get("asset")
                    and row.get("sha256") == frozen_source.get("conform", {}).get("output", {}).get("sha256")):
                if frozen_measurement.get("sha256") != frozen_origin.get("sha256"):
                    raise PreparationError("prepared source provenance is malformed")
                row["sha256"] = frozen_origin["sha256"]
                row["size"] = frozen_origin.get("original_size", row["size"])
                measurements[row["sha256"]] = dict(frozen_measurement)
            else:
                if (frozen_source is not None and row["asset"] == frozen_source.get("asset")
                        and frozen_origin.get("sha256") and row.get("sha256") != frozen_origin["sha256"]):
                    raise PreparationError("prepared source original digest does not match its media handle")
                frozen_assets.append(row)
        measurements.update(_measure_originals(frozen_assets))
        try:
            request = _resolve_v2_job_times(
                request, original_assets, measurements,
                conform_timeline=out_dir is not None and sum(
                    item.get("role") == "timeline" and item.get("modality") == "video"
                    for item in request.value["media"]
                ) == 1,
            )
            from .request_v2 import _validate_output_prefix
            _validate_output_prefix(request.value["media"], request.value.get("duration"),
                                    required=original_request.pending_output_check
                                    or "lead_in" in request.value.get("output", {}))
        except H3RequestError as exc:
            raise PreparationError(str(exc)) from exc
        if _output_check_only:
            return {}
        resolved_original = request
        insert_context = _admit_insert_placement(resolved_original)
    if out_dir is not None:
        if is_v2:
            candidates = [(i, item) for i, item in enumerate(request.value["media"])
                          if item.get("role") == "timeline" and item.get("modality") == "video"]
            source_index, source = candidates[0] if len(candidates) == 1 else (None, None)
        else:
            source_index, source = None, request.value.get("source")
        if isinstance(source, Mapping) and source.get("range") and asset_map and source["asset"] in asset_map:
            from .conform import conform_source
            from h3.engine_facts import facts
            original_path = Path(original_asset_map[source["asset"]]) if is_v2 else Path(asset_map[source["asset"]])
            source_binding_asset = source["asset"]
            if is_v2 and any(item is not source and item["asset"] == source["asset"] for item in request.value["media"]):
                original_alias = f"h3-original:{source['occurrence_id']}"
                asset_map = dict(asset_map)
                asset_map[original_alias] = str(original_path)
                original_bindings = {item["occurrence_id"]: original_alias for item in request.value["media"]
                                     if item is not source and item["asset"] == source["asset"]}
            start, end = source["range"]
            if frozen_source is None:
                selections = {}
                if is_v2:
                    streams = source.get("resolved_streams", {})
                    picture = tuple(str(Fraction(t, 24)) for t in streams.get("video", {}).get("range", []))
                    soundtrack = tuple(str(Fraction(t, 48000)) for t in streams.get("audio", {}).get("range", []))
                    if picture and soundtrack and picture != soundtrack:
                        selections = {"video_range": picture, "audio_range": soundtrack}
                conformer = conform_source if insert_context is None else _conform_insert_source
                source_conform = conformer(
                    original_path, Path(out_dir) / "conformed-source", start=str(start), end=str(end),
                    fit=source.get("fit", "fill"),
                    validate=facts().measure_source_av, canvas=(width, height), **selections,
                )
                if is_v2:
                    from .request_v2 import json_times
                    original = next(row for row in original_assets if row["asset"] == source["asset"])
                    if source_conform["source"]["sha256"] != original["sha256"]:
                        raise PreparationError("source changed while conforming")
                    source_conform["source"]["original_measurement"] = json_times({key: val for key, val in measurements[original["sha256"]].items() if key != "_probe"})
                    source_conform["source"]["original_size"] = original["size"]
                    (Path(out_dir) / "conformed-source" / "manifest.json").write_text(
                        json.dumps(source_conform, indent=2) + "\n", encoding="utf-8")
                asset_map = dict(asset_map)
                asset_map[source_binding_asset] = str(Path(out_dir) / "conformed-source" / "source.mp4")
            else:
                prepared_path = Path(asset_map.get(source_binding_asset, original_path))
                source_conform = _validate_frozen_source(request, source, prepared_path, frozen_source, canvas=(width, height), intent_digest=original_request.digest)
            adjusted = copy.deepcopy(request.value)
            if is_v2:
                from .request_v2 import _identity_value, json_times
                adjusted_source = adjusted["media"][source_index]
                adjusted_source["asset"] = source_binding_asset
                for item in adjusted["media"]:
                    if item["occurrence_id"] in original_bindings:
                        item["asset"] = original_bindings[item["occurrence_id"]]
                span = Fraction(str(end)) - Fraction(str(start))
                adjusted_source["range"] = [Fraction(0), span]
                adjusted_source["resolved_range"] = [0, int(span * 24)]
                encoded = json.dumps(json_times(_identity_value(adjusted)), ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")
                request = H3Request(value=adjusted, digest=hashlib.sha256(encoded).hexdigest())
            else:
                adjusted["source"]["range"] = [0, source_conform["output"]["range_seconds"][1]]
                from .request import normalize_request
                request = normalize_request(adjusted)
    if frozen_source is not None and source_conform is None:
        raise PreparationError("prepared source handoff has no matching ranged source")
    if request.value.get("version") == 2:
        assets = _resolve_assets(request, asset_map)
        still_error = timeline_image_limit_error(request.value)
        if still_error:
            placed_media = [item for item in request.value["media"] if item.get("role") == "timeline"]
            prefix = next((item for item in placed_media if item.get("modality") == "video"
                           and item.get("resolved_at", {}).get("value") == 0
                           and isinstance(item.get("resolved_range"), list)
                           and item["resolved_range"][1] - item["resolved_range"][0] < Fraction(request.value["duration"]) * 24), None)
            still = next((item for item in placed_media if item.get("modality") == "image"), None)
            if prefix is not None and still is not None:
                raise PreparationError(f"{still.get('id', still['occurrence_id'])} and prefix "
                    f"{prefix.get('id', prefix['occurrence_id'])}: exact placements cannot share this context; use two jobs")
            raise PreparationError(still_error)
        token = _MEASURED_CONDITIONING_INPUTS.set(measurements)
        try:
            conditioning_measurements = _admit_conditioning(request, assets, warnings)
        finally:
            _MEASURED_CONDITIONING_INPUTS.reset(token)
        timelines = [item for item in request.value["media"] if item["role"] == "timeline"]
        has_video = any(item.get("modality") == "video" for item in timelines)
        audio_only = bool(timelines) and all(item.get("modality") == "audio" for item in timelines)
        prefix = timelines[0] if len(timelines) == 1 and has_video else None
        selected = prefix.get("resolved_range") if prefix else None
        continuation = bool(prefix and isinstance(selected, list) and len(selected) == 2
            and prefix.get("resolved_at", {}).get("value") == 0
            and not any(edit.get("stream") == "video" and edit.get("action") == "generate"
                        for edit in prefix.get("edit", ()))
            and selected[1] - selected[0] < Fraction(request.value["duration"]) * 24)
        if not request.value["media"]:
            warnings.append({"limit": "text_only_documented_use", "message": "Text-only generation is outside the documented use of the Ref2VA checkpoint."})
        if timelines and not audio_only and not continuation:
            for row in conditioning_measurements:
                row.update({"slot": None, "tag": None, "binding_status": "provisional_until_lowering"})
                row.pop("audio_tag", None)
        from h3.generation import generation_timing
        if not audio_only and not continuation:
            try:
                target_timing = generation_timing(float(request.value["duration"]))
            except ValueError as exc:
                raise PreparationError(str(exc)) from exc
        else:
            target_timing = {"requested_frames": round(float(request.value["duration"]) * 24), "raw_frames": None}
            if continuation:
                from h3.timing import ContinuationTimingError, plan_continuation
                timeline = next((item for item in request.value["media"] if item.get("role") == "timeline" and item.get("modality") == "video"), None)
                selected = timeline.get("resolved_range") if timeline else None
                if isinstance(selected, list) and len(selected) == 2:
                    try:
                        continuation_timing = plan_continuation(source_end=Fraction(int(selected[1]) - int(selected[0]), 24), output_duration=request.value["duration"])
                    except ContinuationTimingError:
                        pass  # The continuation lowering reports its own unsupported timing.
                    else:
                        target_timing["raw_frames"] = continuation_timing.raw_extension_frames
        unresolved = [record["asset"] for record in assets if record["status"] != "resolved"]
        timeline_audio_presence: dict[str, bool] = {}
        adapter = request.value.get("settings", {}).get("adapter")
        if source_conform is not None:
            timeline_audio_presence[str(source["asset"])] = source_conform.get("audio") is not None
        elif isinstance(adapter, Mapping) and adapter.get("id") == "character_swap_v1":
            resolved_paths = {
                str(record["asset"]): Path(str(record["path"]))
                for record in assets
                if record.get("status") == "resolved" and isinstance(record.get("path"), str)
            }
            for item in request.value["media"]:
                if item.get("role") != "timeline" or item.get("modality") != "video":
                    continue
                path = resolved_paths.get(str(item["asset"]))
                if path is not None:
                    streams = _video_stream_types(path)
                    if "video" not in streams:
                        raise PreparationError("Character Swap timeline source contains no video stream")
                    timeline_audio_presence[str(item["asset"])] = "audio" in streams
        _validate_mask_assets(request, assets)
        # Runs after the Character Swap stream inspection so its more specific errors win.
        if source_conform is None:
            _check_source_av_rates(request, assets, measurements)
        try:
            schedule = _v2_mask_schedule(request, timeline_audio_presence=timeline_audio_presence)
        except MaskScheduleError as exc:
            raise PreparationError(str(exc)) from exc
        # Exact composition copies protected samples without resampling. Check
        # those prerequisites before runtime, but leave unowned model context
        # free to use the compositor's optional resampling path.
        audio_schedule = schedule.get("audio")
        if timelines and not audio_only and not (
            isinstance(audio_schedule, Mapping)
            and isinstance(audio_schedule.get("protected_intervals"), list)
            and isinstance(audio_schedule.get("generated_intervals"), list)
        ):
            # Source-free, unresolved and non-media inputs do not need PCM
            # ownership. A readable source must never bypass admission because
            # its schedule is missing or malformed.
            from .compose import _probe
            paths = {str(row["asset"]): Path(str(row["path"])) for row in assets
                     if row.get("status") == "resolved" and row.get("path")}
            for item in request.value["media"]:
                if item.get("role") == "timeline" and item.get("modality") == "video":
                    path = paths.get(str(item["asset"]))
                    if path is not None and _probe(path) is not None:
                        raise PreparationError("source-backed audio ownership schedule is missing or malformed")
        active_audio_edits = any(
            edit.get("stream") == "audio" and edit.get("action") == "generate"
            and edit.get("strength", 1) > 0
            for item in request.value["media"] if item.get("role") == "timeline"
            for edit in item.get("edit", [])
        )
        if (isinstance(audio_schedule, Mapping)
                and audio_schedule.get("protected_intervals")
                and (audio_schedule.get("generated_intervals") or active_audio_edits)):
            from .compose import CompositionError, _decode_exact_pcm, _probe
            paths = {str(row["asset"]): Path(str(row["path"])) for row in assets
                     if row.get("status") == "resolved" and row.get("path")}
            decoded_pcm = {}
            for item in request.value["media"]:
                if item.get("role") != "timeline" or item.get("modality") != "video":
                    continue
                path = paths.get(str(item["asset"]))
                if path is None or _probe(path) is None:
                    continue  # unresolved or non-media fixture
                streams = item.get("resolved_streams", {})
                if streams and "audio" not in streams:
                    continue  # This occurrence owns picture, not PCM.
                selected = streams.get("audio", {}).get("range")
                conformed = item["asset"] == source_binding_asset
                if selected is not None and not conformed:
                    offset, selected_end = map(int, selected)
                    count = selected_end - offset
                else:
                    first, last = item.get("resolved_range", [0, 0])
                    offset, count = int(first) * 2000, int(last - first) * 2000
                destination = int(item["resolved_at"]["value"]) * 2000
                end = min(target_timing["requested_frames"] * 2000, destination + count)
                kept = [[destination, end]] if destination < end else []
                for edit in item.get("edit", []):
                    if (edit.get("stream") == "audio" and edit.get("action") == "generate"
                            and edit.get("strength", 1) > 0):
                        kept = _subtract_owned_interval(kept, edit["resolved"]["range"])
                if not kept:
                    continue
                try:
                    if path not in decoded_pcm:
                        decoded_pcm[path] = _decode_exact_pcm(path)
                    pcm, channels = decoded_pcm[path]
                    required = max(offset + last - destination for _, last in kept)
                    if len(pcm) < required * channels * 2:
                        name = item.get("id", item["occurrence_id"])
                        raise CompositionError(f"{name} ({path.name}): source audio does not cover kept samples")
                except CompositionError as exc:
                    raise PreparationError(f"source-owned audio rejected before submission: {exc}") from exc
        guide_occurrences = {
            guide for item in request.value["media"] if item.get("role") == "timeline"
            for edit in item.get("edit", []) for guide in edit.get("guides", [])
        }
        adapter_value = copy.deepcopy(request.value)
        for item in adapter_value["media"]:
            item.pop("resolved_streams", None)
        manifest = {
            **({"managed_source": dict(frozen_source["managed_source"])} if frozen_source is not None else {}),
            "source_conform": source_conform,
            "original_request_digest": original_request.digest,
            "original_request": original_request.value,
            "schema_version": 2,
            "kind": "steerable_motion_preparation",
            "request_digest": request.digest,
            "request": adapter_value,
            "media": {"fps": float(fps), "width": int(width), "height": int(height), "sample_rate": int(sample_rate)},
            "assets": assets,
            "conditioning_measurements": conditioning_measurements,
            "warnings": warnings,
            "resource_estimate": {
                "schema_valid": True,
                "qualified": False,  # The target is not yet resource-qualified.
                "conditioning_qualified": all(row["resource_estimate"]["qualified"] for row in conditioning_measurements),
                "target_qualified": None,  # Target resource feasibility has not been established.
                "observed": False,
                "target_rows": target_timing["raw_frames"],
                "requested_target_rows": target_timing["requested_frames"],
                "target_raw_rgb_bytes": (target_timing["raw_frames"] * int(width) * int(height) * 3 if target_timing["raw_frames"] is not None else None),
                "target_raw_float32_rgb_bytes": (target_timing["raw_frames"] * int(width) * int(height) * 3 * 4 if target_timing["raw_frames"] is not None else None),
                "reference_rows": len(conditioning_measurements),
                "reference_raw_rgb_bytes": (sum(row["resource_estimate"]["raw_bytes"] for row in conditioning_measurements if row["modality"] in {"image", "video"}) if all(row["resource_estimate"]["raw_bytes"] is not None for row in conditioning_measurements if row["modality"] in {"image", "video"}) else None),
                "reference_raw_rgb_bytes_upper_bound": (sum((row["resource_estimate"].get("raw_bytes_upper_bound") if row["modality"] == "video" else row["resource_estimate"]["raw_bytes"]) for row in conditioning_measurements if row["modality"] in {"image", "video"}) if all((row["resource_estimate"].get("raw_bytes_upper_bound") if row["modality"] == "video" else row["resource_estimate"]["raw_bytes"]) is not None for row in conditioning_measurements if row["modality"] in {"image", "video"}) else None),
                "reference_raw_audio_bytes": (None if any(row.get("audio_enabled") for row in conditioning_measurements) or any(row["resource_estimate"]["raw_bytes"] is None for row in conditioning_measurements if row["modality"] == "audio") else sum(row["resource_estimate"]["raw_bytes"] for row in conditioning_measurements if row["modality"] == "audio")),
                "guide_rows": len(guide_occurrences) + sum(item.get("role") == "guide" for item in request.value["media"]),
                "unit": "bytes",
            },
            "unresolved_assets": unresolved,
            "mask_schedule": schedule,
            "status": "prepared" if not unresolved else "requires_resolution",
            "runtime_submission": "eligible" if not unresolved else "blocked_until_resolution",
        }
        try:
            manifest.update(_resolved_job(original_request, resolved_original, original_assets, measurements,
                                          source_conform, source_binding_asset, original_bindings, provider_inputs,
                                          (frozen_source or {}).get("contribution_snapshot"),
                                          out_dir=out_dir, prepared_files=manifest["assets"]))
        except CompilationError as exc:
            manifest.update(status="blocked_until_compilation", runtime_submission="blocked_until_compilation")
            exc.preparation = manifest
            raise
        _prepare_still_bindings(manifest, out_dir)
        warnings.extend({"limit": "timeline_image_hold", "message": row["still"]["warning"]}
                        for row in manifest["job"]["placed"] if "warning" in row.get("still", {}))
        if manifest["status"] == "prepared":
            from .compose import CompositionError, _exact_delivery_audio_clock
            try:
                _exact_delivery_audio_clock(manifest, defer_unmeasured=True)
            except CompositionError as exc:
                raise PreparationError(f"source-owned audio rejected before submission: {exc}") from exc
        return manifest
    try:
        schedule = build_mask_schedule(request)
    except MaskScheduleError as exc:
        raise PreparationError(str(exc)) from exc
    assets = _resolve_assets(request, asset_map)
    if source_conform is None:
        _check_source_av_rates(request, assets)
    unresolved = [record["asset"] for record in assets if record["status"] != "resolved"]
    # Managed identifiers are intentionally retained for the runtime, but a
    # local asset map must never silently contain a missing path.
    return {
        **({"managed_source": dict(frozen_source["managed_source"])} if frozen_source is not None else {}),
        "source_conform": source_conform,
        "original_request_digest": original_request.digest,
        "original_request": original_request.value,
        "schema_version": 1,
        "warnings": warnings,
        "kind": "steerable_motion_preparation",
        "request_digest": request.digest,
        "request": request.value,
        "media": {
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
            "sample_rate": int(sample_rate),
        },
        "assets": assets,
        "unresolved_assets": unresolved,
        "mask_schedule": schedule,
        "status": "prepared" if schedule["status"] == "ready" else "requires_resolution",
        "runtime_submission": "blocked_until_resolution" if schedule["status"] != "ready" else "eligible",
    }


def write_preparation(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    from .request_v2 import json_times

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(json_times(manifest), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination


__all__ = ["PreparationError", "prepare_request", "write_preparation"]
