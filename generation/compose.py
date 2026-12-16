"""Deterministic H3 composition and preservation-evidence boundary."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
import zipfile
from array import array
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from h3.timing import (
    ContinuationTiming,
    ContinuationTimingError,
    plan_continuation,
    plan_from_preparation,
)


class CompositionError(ValueError):
    """A generated candidate cannot be safely composed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe(path: Path) -> dict[str, Any] | None:
    """Return ffprobe data, or ``None`` for a non-media fixture."""

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        value = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _stream_types(probe: Mapping[str, Any] | None) -> set[str]:
    streams = probe.get("streams") if isinstance(probe, Mapping) else None
    if not isinstance(streams, list):
        return set()
    return {
        str(stream.get("codec_type"))
        for stream in streams
        if isinstance(stream, Mapping) and isinstance(stream.get("codec_type"), str)
    }


def _video_dimensions(probe: Mapping[str, Any] | None, *, role: str) -> tuple[int, int]:
    videos = _streams(probe, "video")
    if len(videos) != 1:
        raise CompositionError(f"{role} media must contain exactly one video stream")
    try:
        width = int(videos[0]["width"])
        height = int(videos[0]["height"])
    except (KeyError, TypeError, ValueError):
        raise CompositionError(f"{role} video stream has no usable dimensions") from None
    if width <= 0 or height <= 0:
        raise CompositionError(f"{role} video stream has no usable dimensions")
    return width, height


def _streams(probe: Mapping[str, Any] | None, stream_type: str) -> list[Mapping[str, Any]]:
    values = probe.get("streams") if isinstance(probe, Mapping) else None
    if not isinstance(values, list):
        return []
    return [
        item
        for item in values
        if isinstance(item, Mapping) and item.get("codec_type") == stream_type
    ]


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _duration(probe: Mapping[str, Any], stream: Mapping[str, Any]) -> float | None:
    direct = _number(stream.get("duration"))
    if direct is not None:
        return direct
    fmt = probe.get("format")
    return _number(fmt.get("duration")) if isinstance(fmt, Mapping) else None


def _video_coverage(path: Path) -> dict[str, Any]:
    probe = _probe(path)
    video = _streams(probe, "video")
    if probe is None or len(video) != 1:
        raise CompositionError("generated/candidate media must contain exactly one video stream")
    stream = video[0]
    rate_text = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    try:
        rate = Fraction(str(rate_text))
    except (ValueError, ZeroDivisionError):
        raise CompositionError("video stream has no usable frame rate") from None
    if rate <= 0:
        raise CompositionError("video stream has no usable frame rate")
    raw_frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        if raw_frames is None:
            raise TypeError("frame count is unavailable")
        frames = int(raw_frames)
    except (TypeError, ValueError):
        observed_duration = _duration(probe, stream)
        if observed_duration is None:
            raise CompositionError("video stream has no measurable frame coverage") from None
        frames = round(observed_duration * float(rate))
    if frames <= 0:
        raise CompositionError("video stream contains no frames")
    coverage = {
        "path": str(path),
        "frames": frames,
        "fps": float(rate),
        "duration": frames / float(rate),
        "stream_count": 1,
    }
    # Synthetic coverage callers may provide only timing fields. Public
    # composition and verification require usable dimensions separately.
    try:
        width, height = _video_dimensions(probe, role="generated/candidate")
    except CompositionError:
        pass
    else:
        coverage.update(width=width, height=height)
    return coverage


def _audio_coverage(path: Path) -> dict[str, Any]:
    probe = _probe(path)
    audio = _streams(probe, "audio")
    if probe is None or len(audio) != 1:
        raise CompositionError("generated/candidate media must contain exactly one audio stream")
    observed_duration = _duration(probe, audio[0])
    if observed_duration is None or observed_duration <= 0:
        raise CompositionError("audio stream has no measurable duration")
    return {
        "path": str(path),
        "duration": observed_duration,
        "sample_rate": int(audio[0]["sample_rate"]) if str(audio[0].get("sample_rate", "")).isdigit() else None,
        "stream_count": 1,
    }


def _has_continuation_video(preparation: Mapping[str, Any]) -> bool:
    job = preparation.get("job")
    if isinstance(job, Mapping):
        video = [row for row in job.get("placed", ()) if row.get("stream") == "video"]
        return (len(video) == 1 and video[0].get("modality") == "video"
                and not any(row.get("stream") == "video" and row.get("action") == "generate"
                            for row in job.get("grants", ()))
                and video[0].get("source_offset") == 0
                and video[0]["interval"][0] == 0
                and video[0]["interval"][1] < job["canvas"]["frames"])
    from .request_v2 import has_preserved_video_prefix

    request = preparation.get("request", {})
    return (isinstance(request, Mapping) and request.get("version") == 2
            and has_preserved_video_prefix(request.get("media", []), request.get("duration")))


def _has_editable_timeline(preparation: Mapping[str, Any]) -> bool:
    request = preparation.get("request", {})
    if not isinstance(request, Mapping) or request.get("version") != 2:
        return False
    timelines = [item for item in request.get("media", []) if item.get("role") == "timeline"]
    return (bool(timelines) and not all(item.get("modality") == "audio" for item in timelines)
            and not _has_continuation_video(preparation))


def _continuation_timing(preparation: Mapping[str, Any]) -> ContinuationTiming | None:
    try:
        timing = plan_from_preparation(preparation)
        if timing is not None:
            return timing
        request = preparation.get("request")
        schedule = preparation.get("mask_schedule")
        if (
            not isinstance(request, Mapping)
            or request.get("version") != 2
            or not isinstance(schedule, Mapping)
            or not _has_continuation_video(preparation)
        ):
            return None
        videos = [
            item
            for item in request.get("media", [])
            if isinstance(item, Mapping)
            and item.get("role") == "timeline"
            and item.get("modality") == "video"
        ]
        if len(videos) != 1:
            raise ContinuationTimingError(
                "continuation=true requires exactly one video timeline; remove extra video timelines."
            )
        source_range = videos[0].get("range")
        if not isinstance(source_range, list) or len(source_range) != 2:
            raise ContinuationTimingError(
                "continuation=true requires media[].range=[start, end] for its video timeline."
            )
        return plan_continuation(
            source_end=float(source_range[1]) - float(source_range[0]),
            output_duration=float(request["duration"]),
        )
    except ContinuationTimingError as exc:
        raise CompositionError(str(exc)) from exc


def _is_source_free_generation(preparation: Mapping[str, Any]) -> bool:
    request = preparation.get("request")
    if not isinstance(request, Mapping):
        return False
    if request.get("operation") == "generate":
        return True
    schedule = preparation.get("mask_schedule")
    return (
        request.get("version") == 2
        and isinstance(schedule, Mapping)
        and "media" in request
        and not any(item.get("role") == "timeline" for item in request["media"])
    )


def _generation_duration(preparation: Mapping[str, Any]) -> float:
    request = preparation["request"]
    if request.get("version") == 2:
        return float(request["duration"])
    return float(request["output"]["duration"])


def _require_decoded_video_size(video: Mapping[str, Any], *, role: str) -> None:
    if any(type(video.get(key)) is not int or video[key] <= 0 for key in ("width", "height")):
        raise CompositionError(f"{role} video has no usable decoded dimensions")


def _validate_video_size(preparation: Mapping[str, Any], video: Mapping[str, Any], *, role: str) -> None:
    media = preparation.get("media")
    if not isinstance(media, Mapping) or any(
        type(media.get(key)) is not int or media[key] <= 0 for key in ("width", "height")
    ):
        raise CompositionError("preparation has no usable requested video dimensions")
    _require_decoded_video_size(video, role=role)
    actual = (video["width"], video["height"])
    requested = (media["width"], media["height"])
    if actual != requested:
        raise CompositionError(
            f"{role} video size is {actual[0]}x{actual[1]}, requested {requested[0]}x{requested[1]}"
        )


def _has_insert_video(preparation: Mapping[str, Any]) -> bool:
    job = preparation.get("job")
    if not isinstance(job, Mapping):
        return False
    pictures = [row for row in job.get("placed", ()) if row.get("stream") == "video"]
    return (len(pictures) == 1 and pictures[0].get("modality") == "video"
            and 0 < pictures[0]["interval"][0] < pictures[0]["interval"][1] < job["canvas"]["frames"]
            and not any(grant.get("action") == "generate" and grant.get("strength", 1) > 0
                        for grant in job.get("grants", ())))


def _validate_insert_generated_coverage(preparation, generated_video, generated_audio):
    """Require both generated sides before exact occurrence restoration."""
    from h3.generation import generation_timing

    timing = generation_timing(Fraction(preparation["job"]["canvas"]["frames"], 24))
    video = _video_coverage(generated_video)
    _validate_video_size(preparation, video, role="generated")
    if video["fps"] != 24 or video["frames"] != timing["raw_frames"]:
        raise CompositionError("H3 insert frame coverage does not match the compiled timeline")
    pcm, channels = _decode_exact_pcm(generated_audio or generated_video, generated=True)
    if len(pcm) < timing["requested_frames"] * 2000 * channels * 2:
        raise CompositionError("insert generated audio is short; no PCM padding is allowed")
    return {"video": video, "audio": _audio_coverage(generated_audio or generated_video), "timing": timing}


def _validate_generated_coverage(
    *,
    preparation: Mapping[str, Any],
    generated_video: Path,
    generated_audio: Path | None,
) -> dict[str, Any]:
    """Reject a no-op/short H3 result before attempting final composition."""

    if _has_insert_video(preparation):
        return _validate_insert_generated_coverage(preparation, generated_video, generated_audio)
    if _is_source_free_generation(preparation):
        from h3.generation import generation_timing
        plan = generation_timing(_generation_duration(preparation))
        video = _video_coverage(generated_video)
        _validate_video_size(preparation, video, role="generated")
        audio = _audio_coverage(generated_audio or generated_video)
        if video["fps"] != plan["fps"] or video["frames"] != plan["raw_frames"]:
            raise CompositionError("H3 generation frame coverage does not match the compiled plan")
        if abs(audio["duration"] - plan["raw_frames"] / plan["fps"]) > 1 / plan["fps"]:
            raise CompositionError("H3 generation audio does not cover the compiled timeline")
        return {"video": video, "audio": audio, "timing": plan}
    timing = _continuation_timing(preparation)
    if timing is None:
        schedule = preparation.get("mask_schedule")
        if isinstance(schedule, Mapping) and _has_editable_timeline(preparation):
            video = _video_coverage(generated_video)
            _validate_video_size(preparation, video, role="generated")
            return {"video": video}
        return {}
    video = _video_coverage(generated_video)
    _require_decoded_video_size(video, role="generated")
    audio = _audio_coverage(generated_audio or generated_video)
    if abs(video["fps"] - timing.fps) > 1e-6:
        raise CompositionError(f"H3 continuation output must be {timing.fps} fps")
    if video["frames"] <= timing.source_frames:
        raise CompositionError(
            "H3 continuation produced no net new frames "
            f"({video['frames']} observed, {timing.source_frames} source)"
        )
    # Native assembly returns exactly the requested timeline. Retain the
    # bounded captured-capacity stand-in until captured workflows retire in
    # CC-7d; both contracts trim to the same requested delivery.
    if video["frames"] not in {timing.requested_output_frames, timing.expected_graph_output_frames}:
        raise CompositionError(
            "H3 continuation frame coverage does not match the compiled raw/context plan: "
            f"observed {video['frames']}, expected {timing.expected_graph_output_frames}"
        )
    tolerance = 1.0 / timing.fps
    expected_audio_duration = video["frames"] / timing.fps
    if abs(audio["duration"] - expected_audio_duration) > tolerance:
        raise CompositionError(
            "H3 continuation audio does not cover the compiled raw/context timeline: "
            f"observed {audio['duration']:.6f}s, expected {expected_audio_duration:.6f}s"
        )
    return {"video": video, "audio": audio, "timing": timing.to_dict()}


def _validate_candidate_coverage(
    *, preparation: Mapping[str, Any], candidate: Path
) -> dict[str, Any]:
    """Prove final duration and AV stream coverage from delivered bytes."""

    video = _video_coverage(candidate)
    audio = _audio_coverage(candidate)
    timing = _continuation_timing(preparation)
    if _is_source_free_generation(preparation):
        from h3.generation import generation_timing
        plan = generation_timing(_generation_duration(preparation))
        if video["fps"] != plan["fps"] or video["frames"] != plan["requested_frames"]:
            raise CompositionError("H3 generation candidate does not match requested frame coverage")
        requested_duration = plan["duration"]
    elif timing is not None:
        if abs(video["fps"] - timing.fps) > 1e-6:
            raise CompositionError(f"composed H3 candidate must be {timing.fps} fps")
        if video["frames"] != timing.requested_output_frames:
            raise CompositionError(
                "composed H3 candidate does not match requested frame coverage: "
                f"observed {video['frames']}, expected {timing.requested_output_frames}"
            )
        requested_duration = timing.requested_output_duration
    else:
        schedule = preparation.get("mask_schedule")
        if not isinstance(schedule, Mapping):
            raise CompositionError("preparation is missing mask_schedule")
        requested_duration = float(schedule["duration"])
        if _has_editable_timeline(preparation):
            native_fps = 24.0
            if abs(video["fps"] - native_fps) > 1e-6:
                raise CompositionError(
                    f"video timeline candidate must be {native_fps:g} fps; provide a 24 fps candidate."
                )
            requested_frames = round(requested_duration * native_fps)
            if abs(requested_frames / native_fps - requested_duration) > 1e-6:
                raise CompositionError(
                    "video timeline duration is not representable on the 24 fps frame grid; use a whole-frame duration."
                )
            if video["frames"] != requested_frames:
                raise CompositionError(
                    "video timeline candidate does not match requested frame coverage: "
                    f"observed {video['frames']}, expected {requested_frames}"
                )
            requested_duration = requested_frames / native_fps
        else:
            tolerance = max(1.0 / video["fps"], 0.05)
            if abs(video["duration"] - requested_duration) > tolerance:
                raise CompositionError(
                    "composed candidate video does not cover output.duration: "
                    f"observed {video['duration']:.6f}s, expected {requested_duration:.6f}s"
                )
    if abs(audio["duration"] - requested_duration) > max(1.0 / video["fps"], 0.05):
        raise CompositionError(
            "composed candidate audio does not cover output.duration: "
            f"observed {audio['duration']:.6f}s, expected {requested_duration:.6f}s"
        )
    return {
        "requested_duration": requested_duration,
        "video": video,
        "audio": audio,
        "status": "covered",
    }


def _source_offset(preparation: Mapping[str, Any]) -> float:
    request = preparation.get("request")
    source = request.get("source") if isinstance(request, Mapping) else None
    value = source.get("range") if isinstance(source, Mapping) else None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0])
    if isinstance(request, Mapping) and request.get("version") == 2:
        for item in request.get("media", []):
            if (
                isinstance(item, Mapping)
                and item.get("role") == "timeline"
                and item.get("modality") == "video"
            ):
                value = item.get("range")
                if isinstance(value, (list, tuple)) and len(value) == 2:
                    return float(value[0])
    return 0.0


def _generated_at(intervals: list[list[float]], start: float, end: float) -> bool:
    midpoint = (start + end) / 2.0
    return any(float(item[0]) <= midpoint < float(item[1]) for item in intervals)


def _segments(duration: float, generated: list[list[float]]) -> list[tuple[float, float, bool]]:
    boundaries = {0.0, float(duration)}
    for interval in generated:
        boundaries.add(max(0.0, min(float(duration), float(interval[0]))))
        boundaries.add(max(0.0, min(float(duration), float(interval[1]))))
    ordered = sorted(boundaries)
    return [
        (start, end, _generated_at(generated, start, end))
        for start, end in zip(ordered, ordered[1:])
        if end > start
    ]


_IMAGE_MASK_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
_LOSSLESS_MASK_CODECS = {"ffv1", "ffvhuff", "huffyuv", "png", "rawvideo", "utvideo"}
_MASK_FPS = 24


def _validate_mask_clock(path: Path, probe: Mapping[str, Any], stream: Mapping[str, Any],
                         *, mask_id: str, frames: int) -> None:
    """Verify the decoded frame clock that both the graph and composer consume."""
    rate = str(stream.get("r_frame_rate", "unknown"))
    average = str(stream.get("avg_frame_rate", "unknown"))
    stream_start = stream.get("start_time")
    container = probe.get("format")
    container_start = container.get("start_time") if isinstance(container, Mapping) else None
    try:
        time_base = Fraction(str(stream["time_base"]))
        valid = (Fraction(rate) == Fraction(24) and Fraction(average) == Fraction(24)
                 and Fraction(str(stream_start)) == 0 and Fraction(str(container_start)) == 0
                 and 0 < time_base <= Fraction(1, 24))
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        valid = False
    if not valid:
        raise CompositionError(
            f"regional video mask {mask_id!r} clock observed rate={rate}, average={average}, "
            f"stream_start={stream_start}, container_start={container_start}, "
            f"time_base={stream.get('time_base')}; expected 24/1 CFR from zero"
        )
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise CompositionError(f"regional video mask {mask_id!r} clock requires ffprobe")
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
             "-show_entries", "frame=best_effort_timestamp", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=30,
        )
        decoded = json.loads(result.stdout).get("frames")
        if not isinstance(decoded, list) or len(decoded) != frames:
            raise ValueError("decoded timestamp count does not match the frame count")
        timestamps = [int(row["best_effort_timestamp"]) * time_base for row in decoded]
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise CompositionError(f"regional video mask {mask_id!r} clock timestamps are unreadable: {exc}") from exc
    if not timestamps or timestamps[0] != 0:
        raise CompositionError(
            f"regional video mask {mask_id!r} first frame must start at 0; "
            f"observed {float(timestamps[0]) if timestamps else 'none'}"
        )
    for index, timestamp in enumerate(timestamps):
        expected = Fraction(index, 24)
        if abs(timestamp - expected) > time_base:
            raise CompositionError(
                f"regional video mask {mask_id!r} frame {index} observed timestamp {float(timestamp):.6f}s; "
                f"expected {float(expected):.6f}s on the 24 fps clock"
            )


def probe_mask(
    path: Path,
    *,
    mask_id: str = "mask",
    source: Path | None = None,
    duration: float | None = None,
) -> dict[str, Any]:
    """Classify a mask as a still image or a lossless per-frame mask video."""

    if path.suffix.lower() in _IMAGE_MASK_SUFFIXES:
        try:
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
        except Exception as exc:  # noqa: BLE001 - fail closed on untrusted mask bytes
            raise CompositionError(f"regional video mask {mask_id!r} is not a decodable image") from exc
        return {"kind": "image", "frames": 1}
    probe = _probe(path)
    if probe is None:
        raise CompositionError(f"regional video mask {mask_id!r} is not decodable image or video media")
    width, height = _video_dimensions(probe, role=f"mask {mask_id!r}")
    stream = _streams(probe, "video")[0]
    if str(stream.get("codec_name")) not in _LOSSLESS_MASK_CODECS:
        raise CompositionError(
            f"regional video mask {mask_id!r} must use a lossless codec "
            f"({', '.join(sorted(_LOSSLESS_MASK_CODECS))}), not {stream.get('codec_name')!r}"
        )
    if source is not None:
        source_dimensions = _video_dimensions(_probe(source), role="source")
        if (width, height) != source_dimensions:
            raise CompositionError(
                f"regional video mask {mask_id!r} is {width}x{height} but the source is "
                f"{source_dimensions[0]}x{source_dimensions[1]}"
            )
    try:
        raw_frames = stream.get("nb_read_frames") or stream.get("nb_frames")
        if raw_frames is None:
            raise CompositionError(f"regional video mask {mask_id!r} has no countable frames")
        frames = int(raw_frames)
    except (TypeError, ValueError):
        raise CompositionError(f"regional video mask {mask_id!r} has no countable frames") from None
    _validate_mask_clock(path, probe, stream, mask_id=mask_id, frames=frames)
    if duration is not None and frames != round(float(duration) * _MASK_FPS):
        raise CompositionError(
            f"regional video mask {mask_id!r} has {frames} frames; "
            f"expected {round(float(duration) * _MASK_FPS)}"
        )
    return {"kind": "video", "frames": frames}



def _guard_unprepared_static_permissions(preparation: Mapping[str, Any]) -> None:
    """Reject legacy static fallbacks when they would change authored pixels."""
    from h3.generation import DEFAULT_SIZE

    media = preparation.get("media")
    request = preparation.get("request")
    canvas = request.get("canvas") if isinstance(request, Mapping) else None
    dimensions = media if isinstance(media, Mapping) else canvas
    if isinstance(dimensions, Mapping):
        width, height = dimensions.get("width"), dimensions.get("height")
        if type(width) is not int or type(height) is not int:
            if isinstance(media, Mapping):
                raise CompositionError("preparation has no usable requested video dimensions")
            raise CompositionError("preparation has invalid canvas dimensions")
        target = (width, height)
    else:
        target = DEFAULT_SIZE  # Historical preparations without dimensions use the default.
    schedule = preparation.get("mask_schedule")
    video = schedule.get("video") if isinstance(schedule, Mapping) else None
    changes = video.get("changes") if isinstance(video, Mapping) else None
    assets = {row.get("asset"): row.get("path") for row in preparation.get("assets", [])
              if isinstance(row, Mapping) and row.get("status") == "resolved"}
    for change in changes if isinstance(changes, list) else []:
        if not isinstance(change, Mapping) or change.get("action") != "generate" or change.get("prepared_mask_asset"):
            continue
        area = change.get("area")
        if not isinstance(area, Mapping):
            continue
        selector = area.get("selector") if isinstance(area.get("selector"), Mapping) else area
        if "rectangle" in selector:
            authored = selector.get("canvas", DEFAULT_SIZE)
            if not isinstance(authored, (list, tuple)) or tuple(authored) != target:
                raise CompositionError("static permission requires a compiled mask for its authored canvas")
        mask_id = change.get("mask_asset") or selector.get("mask_asset") or selector.get("asset")
        if mask_id:
            path = assets.get(mask_id)
            if not isinstance(path, str) or not Path(path).is_file():
                raise CompositionError(f"regional video mask {mask_id!r} is not resolved")
            if probe_mask(Path(path), mask_id=str(mask_id))["kind"] == "image":
                if selector.get("threshold") is not None:
                    raise CompositionError("static permission requires a compiled mask for its threshold")
                from .request import H3RequestError
                from h3.static_regions import _image_pixels
                try:
                    _image_pixels(Path(path), str(mask_id), width=target[0], height=target[1], threshold=None)
                except H3RequestError as exc:
                    raise CompositionError(f"static permission requires a compiled mask: {exc}") from exc

def _spatial_video_masks(
    preparation: Mapping[str, Any], source: Path | None = None
) -> list[dict[str, Any]]:
    """Resolve generated-region masks needed to preserve unedited pixels."""
    from .prepare import validate_prepared_permissions
    try:
        validate_prepared_permissions(preparation)
    except ValueError as exc:
        raise CompositionError(str(exc)) from exc
    schedule = preparation.get("mask_schedule")
    video = schedule.get("video") if isinstance(schedule, Mapping) else None
    changes = video.get("changes") if isinstance(video, Mapping) else None
    if not isinstance(changes, list):
        return []
    assets = preparation.get("assets")
    resolved = {
        str(record.get("asset")): Path(str(record["path"]))
        for record in assets or []
        if isinstance(record, Mapping)
        and record.get("status") == "resolved"
        and isinstance(record.get("asset"), str)
        and isinstance(record.get("path"), str)
    }
    result: list[dict[str, Any]] = []
    schedule_duration = schedule.get("duration") if isinstance(schedule, Mapping) else None
    has_regional = any(
        isinstance(change, Mapping) and change.get("action") == "generate"
        and isinstance(change.get("area"), Mapping)
        and change["area"].get("selector", change["area"]).get("full_frame") is not True
        for change in changes
    )
    for change in changes:
        if not isinstance(change, Mapping) or change.get("action") != "generate":
            continue
        area = change.get("area")
        if not isinstance(area, Mapping):
            raise CompositionError("generated video change is missing its spatial selector")
        selector = area.get("selector")
        selector = selector if isinstance(selector, Mapping) else area
        mask_id = change.get("mask_asset") or selector.get("mask_asset") or selector.get("asset")
        derived = False
        prepared_id = change.get("prepared_mask_asset")
        prepared_path = resolved.get(prepared_id) if isinstance(prepared_id, str) else None
        if prepared_id is not None:
            if prepared_path is None:
                raise CompositionError("prepared static permission mask is missing")
            mask_id = prepared_id
        if not mask_id and selector.get("full_frame") is True and not has_regional:
            continue
        if not mask_id and ("rectangle" in selector or selector.get("full_frame") is True):
            if source is None:
                raise CompositionError("regional video generation requires an authoritative source")
            from .request import H3RequestError
            from .spec import Region
            from h3.static_regions import resolve_static_region

            width, height = _video_dimensions(_probe(source), role="source")
            box = tuple(selector.get("rectangle", (0, 0, width, height)))
            try:
                region = resolve_static_region(Region("composition", box=box), width=width, height=height)
            except H3RequestError as exc:
                raise CompositionError(str(exc)) from exc
            digest = hashlib.sha256(region.mask_png).hexdigest()
            mask_id = "resolved-box:" + digest
            mask_path = source.parent / (digest + ".mask.png")
            mask_path.write_bytes(region.mask_png)
            derived = True
        else:
            if not isinstance(mask_id, str) or not mask_id:
                raise CompositionError(
                    "regional video generation requires a resolved image mask for preservation"
                )
            resolved_path = resolved.get(mask_id)
            if resolved_path is None:
                raise CompositionError(f"regional video mask {mask_id!r} is not resolved")
            mask_path = resolved_path
            if mask_path is None or not mask_path.is_file():
                raise CompositionError(f"regional video mask {mask_id!r} is not resolved")
        mask_info = probe_mask(
            mask_path,
            mask_id=mask_id,
            source=source,
            duration=schedule_duration,
        )
        if prepared_path is not None and source is not None:
            from PIL import Image
            with Image.open(mask_path) as prepared_image:
                if prepared_image.size != _video_dimensions(_probe(source), role="source"):
                    raise CompositionError("prepared static permission dimensions do not match the source")
        during = change.get("during")
        if not isinstance(during, (list, tuple)) or len(during) != 2:
            raise CompositionError("regional video mask has a malformed edit interval")
        start, end = float(during[0]), float(during[1])
        if end <= start:
            raise CompositionError("regional video mask interval must be positive")
        result.append({
            "during": [start, end], "asset": mask_id, "path": mask_path,
            "kind": mask_info["kind"], "frames": mask_info["frames"],
            **({"prepared": True} if prepared_path is not None else {}),
            **({"derived_box": list(box)} if derived else {}),
        })
    return result


# Canonical decoded-pixel conversion shared by composition and verification.
# Composition converts source segments to planar gbrp with a lanczos scaler;
# swscale upsamples subsampled chroma differently for planar RGB than for the
# packed rgb24 it picks by default (duplicated chroma samples), so evidence
# must be decoded through the same path or yuv420p sources never compare equal.
_CANONICAL_RGB_FILTER = "scale={size}:flags=lanczos,format=gbrp,format=rgb24"


def iter_mask_frames(path: Path, *, start_frame: int, count: int, width: int, height: int):
    """Yield ``count`` decoded rgb24 mask frames starting at ``start_frame``."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CompositionError("ffmpeg is required to verify regional video preservation")
    video_filter = (
        f"trim=start_frame={start_frame}:end_frame={start_frame + count},setpts=PTS-STARTPTS,"
        "format=gbrp,format=rgb24"
    )
    frame_bytes = width * height * 3
    process = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-vf", video_filter,
         "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        for _ in range(count):
            frame = process.stdout.read(frame_bytes)
            if len(frame) != frame_bytes:
                raise CompositionError("regional mask video ended before the requested frames")
            yield frame
    finally:
        if process.stdout is not None:
            process.stdout.close()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stderr is not None:
            process.stderr.close()


def _protected_from_rgb(frame: bytes) -> list[int]:
    """Pixel indexes whose red permission channel is zero."""

    return [index for index in range(len(frame) // 3) if not frame[index * 3]]


def _verify_spatial_mask_complement(
    *,
    source: Path,
    candidate: Path,
    masks: list[Mapping[str, Any]],
    source_offset: float,
    fps: float = 24.0,
    tolerance: int = 0,
) -> list[dict[str, Any]]:
    """Compare every fully protected pixel in masked generated intervals."""

    if not masks:
        return []
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CompositionError("ffmpeg is required to verify regional video preservation")
    source_probe = _probe(source)
    candidate_probe = _probe(candidate)
    width, height = _video_dimensions(source_probe, role="source")
    if _video_dimensions(candidate_probe, role="candidate") != (width, height):
        raise CompositionError("regional preservation candidate dimensions do not match the source")
    try:
        from PIL import Image

        resampling = getattr(Image, "Resampling", Image).NEAREST
    except ImportError as exc:
        raise CompositionError("Pillow is required to verify regional video preservation") from exc

    results: list[dict[str, Any]] = []
    duration = max(float(mask["during"][1]) for mask in masks)
    segments = _segments_with_spatial_masks(duration, [list(mask["during"]) for mask in masks], masks)
    for start, end, _generated, original_mask in segments:
        if original_mask is None:
            continue
        mask = {**original_mask, "during": [start, end]}
        members = _mask_members(mask)
        duration = end - start
        exact_frames = duration * fps
        frame_count = round(exact_frames)
        if frame_count <= 0 or abs(exact_frames - frame_count) > 1e-6:
            raise CompositionError("regional mask interval is not aligned to the native frame grid")
        is_video = any(member.get("kind") == "video" for member in members)
        mask_frame_iters = []
        static_pixels = []
        for member in members:
            mask_path = Path(str(member["path"]))
            if member.get("kind") == "video":
                if _video_dimensions(_probe(mask_path), role="mask") != (width, height):
                    raise CompositionError("regional video mask dimensions do not match the source")
                mask_frame_iters.append(iter_mask_frames(
                    mask_path, start_frame=round(start * fps), count=frame_count,
                    width=width, height=height,
                ))
            else:
                with Image.open(mask_path) as opened:
                    channel = opened.convert("RGB").getchannel("R")
                    static_pixels.append((channel if member.get("prepared") else channel.resize((width, height), resampling)).tobytes())
        protected_pixels = [
            index for index in range(width * height)
            if all(pixels[index] == 0 for pixels in static_pixels)
        ]
        mask_evidence = _mask_segment_evidence(mask)
        frame_bytes = width * height * 3

        def start_decoder(path: Path, decode_start: float):
            video_filter = (
                f"trim=start={decode_start}:duration={duration},setpts=PTS-STARTPTS,"
                f"fps={fps},{_CANONICAL_RGB_FILTER.format(size=f'{width}:{height}')}"
            )
            return subprocess.Popen(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
                    "-vf", video_filter, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        decoders = [
            start_decoder(source, source_offset + start),
            start_decoder(candidate, start),
        ]
        max_difference = 0
        observed_frames = 0
        per_frame_counts: list[int] = []
        try:
            for frame_index in range(frame_count):
                if mask_frame_iters:
                    mask_frames = [next(iterator) for iterator in mask_frame_iters]
                    protected_pixels = [
                        pixel for pixel in range(width * height)
                        if all(pixels[pixel] == 0 for pixels in static_pixels)
                        and all(frame[pixel * 3] == 0 for frame in mask_frames)
                    ]
                    per_frame_counts.append(len(protected_pixels))
                frames: list[bytes] = []
                for decoder in decoders:
                    assert decoder.stdout is not None
                    frame = decoder.stdout.read(frame_bytes)
                    if len(frame) != frame_bytes:
                        raise CompositionError("regional preservation media ended before the requested frames")
                    frames.append(frame)
                source_frame, candidate_frame = frames
                observed_frames += 1
                for pixel_index in protected_pixels:
                    offset = pixel_index * 3
                    difference = max(
                        abs(source_frame[offset + channel] - candidate_frame[offset + channel])
                        for channel in range(3)
                    )
                    max_difference = max(max_difference, difference)
                    if difference > tolerance:
                        x, y = pixel_index % width, pixel_index // width
                        source_rgb = list(source_frame[offset:offset + 3])
                        candidate_rgb = list(candidate_frame[offset:offset + 3])
                        raise CompositionError(
                            "candidate changes source pixels outside the declared regional video mask "
                            f"at frame {frame_index}, pixel ({x}, {y}): "
                            f"source={source_rgb}, candidate={candidate_rgb}, max_delta={difference}"
                        )
            for decoder in decoders:
                assert decoder.stdout is not None
                if decoder.stdout.read(1):
                    raise CompositionError("regional preservation decoder returned extra frames")
        finally:
            for mask_frame_iter in mask_frame_iters:
                mask_frame_iter.close()
            for decoder in decoders:
                if decoder.stdout is not None:
                    decoder.stdout.close()
                try:
                    decoder.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    decoder.kill()
                    decoder.wait()
                if decoder.stderr is not None:
                    decoder.stderr.close()
        results.append({
            "during": [start, end],
            "asset": members[0].get("asset") if len(members) == 1 else None,
            "mask_sha256": mask_evidence.get("mask_sha256"),
            **({"mask_union": mask_evidence["mask_union"]} if "mask_union" in mask_evidence else {}),
            "frame_count": observed_frames,
            "protected_pixel_count_per_frame": len(protected_pixels),
            "max_abs_channel_difference": max_difference,
            "tolerance": tolerance,
            **({"mask_kind": "video", "protected_pixel_count_per_frame": per_frame_counts}
               if is_video else {}),
        })
    return results


def _mask_members(mask: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(mask["union"]) if "union" in mask else [mask]


def _mask_segment_evidence(mask: Mapping[str, Any]) -> dict[str, Any]:
    members = _mask_members(mask)
    evidence = [{"mask_asset": item["asset"], "mask_sha256": _sha256(Path(item["path"])),
                 "mask_kind": item.get("kind", "image"), "mask_frames": item.get("frames", 1)}
                for item in members]
    return evidence[0] if len(evidence) == 1 else {"mask_union": evidence}


def _segments_with_spatial_masks(
    duration: float,
    generated: list[list[float]],
    masks: Sequence[Mapping[str, Any]],
) -> list[tuple[float, float, bool, Mapping[str, Any] | None]]:
    base = _segments(duration, generated)
    boundaries = {point for start, end, _ in base for point in (start, end)}
    for boundary_mask in masks:
        start, end = map(float, boundary_mask["during"])
        boundaries.update((max(0.0, min(float(duration), start)), max(0.0, min(float(duration), end))))
    ordered = sorted(boundaries)
    result: list[tuple[float, float, bool, Mapping[str, Any] | None]] = []
    for start, end in zip(ordered, ordered[1:]):
        if end <= start:
            continue
        use_generated = _generated_at(generated, start, end)
        active = [
            active_mask for active_mask in masks
            if float(active_mask["during"][0]) <= (start + end) / 2 < float(active_mask["during"][1])
        ] if use_generated else []
        mask: Mapping[str, Any] | None = (
            {"during": [start, end], "union": active}
            if len(active) > 1
            else (active[0] if active else None)
        )
        result.append((start, end, use_generated, mask))
    return result


@contextmanager
def _generated_inputs(path: Path):
    """Yield verified generated video/audio paths and their role manifest."""

    if path.suffix.lower() != ".zip":
        yield path, None, {}
        return
    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise CompositionError("generated audiovisual bundle is not a readable ZIP") from exc
    with archive:
        names = archive.namelist()
        if names.count("manifest.json") != 1 or len(names) != len(set(names)):
            raise CompositionError("generated audiovisual bundle has an invalid member inventory")
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CompositionError("generated audiovisual bundle manifest is unreadable") from exc
        if not isinstance(manifest, Mapping) or manifest.get("schema_version") != 1 or manifest.get("kind") != "steerable_motion_generated_av":
            raise CompositionError("generated audiovisual bundle has an unsupported contract")
        records = manifest.get("outputs")
        if not isinstance(records, list) or {item.get("role") for item in records if isinstance(item, Mapping)} != {"video", "audio"} or len(records) != 2:
            raise CompositionError("generated audiovisual bundle must declare one video and one audio output")
        parsed: dict[str, Mapping[str, Any]] = {}
        for record in records:
            if not isinstance(record, Mapping):
                raise CompositionError("generated audiovisual output record is malformed")
            role = record.get("role")
            member = record.get("member")
            digest = record.get("sha256")
            size = record.get("size")
            member_path = PurePosixPath(str(member))
            if (
                role not in {"video", "audio"}
                or role in parsed
                or not isinstance(member, str)
                or member_path.is_absolute()
                or ".." in member_path.parts
                or not member_path.name
                or member_path.as_posix() != member
                or not isinstance(digest, str)
                or len(digest) != 64
                or not isinstance(size, int)
                or size < 0
            ):
                raise CompositionError("generated audiovisual output record is invalid")
            if member not in names or member == "manifest.json":
                raise CompositionError(f"generated audiovisual member {member!r} is missing")
            data = archive.read(member)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise CompositionError(f"generated audiovisual member {member!r} failed integrity validation")
            parsed[str(role)] = record
        declared_members = {"manifest.json", *(str(record["member"]) for record in records)}
        if set(names) != declared_members:
            raise CompositionError("generated audiovisual bundle contains undeclared members")
        with tempfile.TemporaryDirectory(prefix="h3-av-generated-") as raw_root:
            root = Path(raw_root)
            paths: dict[str, Path] = {}
            for role in ("video", "audio"):
                record = parsed[role]
                member = str(record["member"])
                target = root / PurePosixPath(member).name
                target.write_bytes(archive.read(member))
                paths[role] = target
            yield paths["video"], paths["audio"], {"outputs": [dict(record) for record in records]}


def _compose_media(
    *,
    source: Path,
    generated: Path,
    generated_audio_path: Path | None = None,
    destination: Path,
    duration: float,
    generated_video: list[list[float]],
    generated_audio: list[list[float]],
    source_offset: float,
    video_fps: float | None = None,
    spatial_video_masks: Sequence[Mapping[str, Any]] | None = None,
    exact_audio_path: Path | None = None,
    preserve_rgb: bool = False,
) -> dict[str, Any]:
    """Compose source and generated streams into a lossless MKV candidate."""

    ffmpeg = shutil.which("ffmpeg")
    source_probe = _probe(source)
    generated_probe = _probe(generated)
    generated_audio_probe = _probe(generated_audio_path) if generated_audio_path is not None else generated_probe
    if ffmpeg is None or source_probe is None or generated_probe is None or generated_audio_probe is None:
        raise CompositionError("media composition requires ffmpeg and decodable source/video/audio files")
    source_types = _stream_types(source_probe)
    generated_types = _stream_types(generated_probe)
    generated_audio_types = _stream_types(generated_audio_probe)
    output_width, output_height = _video_dimensions(source_probe, role="source")
    source_video_stream = _streams(source_probe, "video")[0]
    source_pixel_format = source_video_stream.get("pix_fmt")
    video_segments = _segments_with_spatial_masks(
        duration, generated_video, spatial_video_masks or []
    )
    audio_segments = [
        (start, end, use_generated, None)
        for start, end, use_generated in _segments(duration, generated_audio)
    ]
    for stream_type, segments in (("video", video_segments), ("audio", audio_segments)):
        for segment in segments:
            _start, _end, use_generated = segment[0], segment[1], segment[2]
            available = (
                (generated_types if stream_type == "video" else generated_audio_types)
                if use_generated
                else source_types
            )
            if stream_type not in available:
                raise CompositionError(
                    f"{stream_type} stream is missing from the {'generated candidate' if use_generated else 'source baseline'}"
                )

    filters: list[str] = []
    maps: list[str] = []
    input_args = ["-i", str(source), "-i", str(generated)]
    if generated_audio_path is not None:
        input_args.extend(["-i", str(generated_audio_path)])
    exact_audio_index = 2 + int(generated_audio_path is not None)
    if exact_audio_path is not None:
        input_args.extend(["-i", str(exact_audio_path)])
    mask_fps = video_fps or 24.0
    mask_input_indices: dict[str, int] = {}
    next_input_index = exact_audio_index + int(exact_audio_path is not None)
    for mask in spatial_video_masks or []:
        path = str(mask["path"])
        if path not in mask_input_indices:
            mask_input_indices[path] = next_input_index
            if mask.get("kind") == "video":
                input_args.extend(["-i", path])
            else:
                input_args.extend(["-loop", "1", "-framerate", str(mask_fps), "-i", path])
            next_input_index += 1
    if mask_input_indices or preserve_rgb:
        # Preservation is verified on decoded RGB pixels. Keep every segment
        # and the lossless candidate in full-resolution planar RGB so a mask
        # boundary cannot alter shared chroma samples when converted back to
        # a subsampled YUV source format.
        video_format = "gbrp"
    else:
        video_format = None

    def video_trim(first: float, last: float) -> str:
        if video_fps is not None:
            return f"trim=start_frame={round(first * video_fps)}:end_frame={round(last * video_fps)}"
        return f"trim=start={first}:end={last}"

    for stream_type, segments, label in (("video", video_segments, "v"), ("audio", audio_segments, "a")):
        if stream_type == "audio" and exact_audio_path is not None:
            filters.append(f"[{exact_audio_index}:a:0]asetpts=PTS-STARTPTS[aout]")
            maps.append("[aout]")
            continue
        pieces: list[str] = []
        for index, segment in enumerate(segments):
            start, end, use_generated = segment[0], segment[1], segment[2]
            spatial_mask = segment[3] if stream_type == "video" else None
            input_index = (
                0
                if not use_generated
                else (1 if stream_type == "video" or generated_audio_path is None else 2)
            )
            trim_start = start if use_generated else source_offset + start
            trim_end = end if use_generated else source_offset + end
            piece = f"{label}{index}"
            if stream_type == "video":
                # H3 intentionally runs at its working resolution.  The source
                # timeline remains authoritative, so normalize every segment to
                # its dimensions before concat; otherwise ffmpeg rejects a
                # perfectly valid low-resolution generated continuation.
                if spatial_mask is not None:
                    base = f"vbase{index}"
                    overlay = f"voverlay{index}"
                    mask_label = f"vmask{index}"
                    mask_filters = []
                    member_labels = []
                    for ordinal, member in enumerate(_mask_members(spatial_mask)):
                        member_label = f"vmask{index}_{ordinal}"
                        member_labels.append(member_label)
                        mask_index = mask_input_indices[str(member["path"])]
                        if member.get("kind") == "video":
                            mask_filter = (
                                f"[{mask_index}:v:0]"
                                f"trim=start_frame={round(start * 24)}:end_frame={round(end * 24)},"
                                f"setpts=PTS-STARTPTS,fps={mask_fps},format=gbrp,extractplanes=r,format=gray,format=gbrp[{member_label}]"
                            )
                        else:
                            mask_filter = (
                                f"[{mask_index}:v:0]"
                                f"{'' if member.get('prepared') else f'scale={output_width}:{output_height}:flags=neighbor,'}fps={mask_fps},format=gbrp,"
                                f"extractplanes=r,format=gray,format=gbrp,trim=duration={end - start},setpts=PTS-STARTPTS[{member_label}]"
                            )
                        mask_filters.append(mask_filter)
                    current_label = member_labels[0]
                    for ordinal, member_label in enumerate(member_labels[1:], 1):
                        merged_label = f"vmask{index}_union{ordinal}"
                        mask_filters.append(
                            f"[{current_label}][{member_label}]blend=all_mode=lighten[{merged_label}]"
                        )
                        current_label = merged_label
                    mask_filters.append(f"[{current_label}]null[{mask_label}]")
                    filters.extend([
                        f"[0:v:0]{video_trim(source_offset + start, source_offset + end)},"
                        f"scale={output_width}:{output_height}:flags=lanczos,setsar=1,fps={mask_fps},"
                        f"format=gbrp,setpts=PTS-STARTPTS[{base}]",
                        f"[1:v:0]{video_trim(start, end)},"
                        f"scale={output_width}:{output_height}:flags=lanczos,setsar=1,fps={mask_fps},"
                        f"format=gbrp,setpts=PTS-STARTPTS[{overlay}]",
                        *mask_filters,
                        f"[{base}][{overlay}][{mask_label}]maskedmerge[{piece}_rgb]",
                        f"[{piece}_rgb]format={video_format}[{piece}]",
                    ])
                else:
                    filters.append(
                        f"[{input_index}:v:0]{video_trim(trim_start, trim_end)},"
                        f"scale={output_width}:{output_height}:flags=lanczos,setsar=1,"
                        f"{f'format={video_format},' if video_format else ''}setpts=PTS-STARTPTS[{piece}]"
                    )
            else:
                filters.append(
                    f"[{input_index}:a:0]atrim=start={trim_start}:end={trim_end},asetpts=PTS-STARTPTS[{piece}]"
                )
            pieces.append(f"[{piece}]")
        output_label = f"{label}out"
        if len(pieces) == 1:
            passthrough_filter = "null" if stream_type == "video" else "anull"
            filters.append(f"{pieces[0]}{passthrough_filter}[{output_label}]")
        else:
            filters.append(
                "".join(pieces)
                + f"concat=n={len(pieces)}:v={'1' if stream_type == 'video' else '0'}:a={'1' if stream_type == 'audio' else '0'}[{output_label}]"
            )
        if stream_type == "video" and video_fps is not None:
            # Interior native-v2 edit cuts must stay on the native frame grid.
            # Concatenated container timestamps can drift by a millisecond and
            # put a protected boundary frame before its declared interval.
            filters.append(f"[{output_label}]setpts=N/({video_fps}*TB)[vclock]")
            output_label = "vclock"
        maps.append(f"[{output_label}]")

    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        *input_args,
        "-filter_complex", ";".join(filters),
        "-map", maps[0], "-map", maps[1], "-map_metadata", "-1",
        *( ["-c:v", "ffv1", "-level", "3", "-pix_fmt", video_format]
           if video_format else ["-c:v", "libx264", "-qp", "0", "-preset", "medium"] ),
        "-c:a", "pcm_s16le", "-t", str(duration), str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise CompositionError(f"ffmpeg composition failed: {detail[-500:]}") from exc
    return {
        "method": "ffmpeg-stream-compose-v1",
        "container": "matroska",
        "video_segments": [
            {
                "during": [start, end],
                "source": "generated" if use_generated else "source",
                **(_mask_segment_evidence(spatial_mask) if spatial_mask is not None else {}),
            }
            for start, end, use_generated, spatial_mask in video_segments
        ],
        "audio_segments": [
            {"during": [start, end], "source": "generated" if use_generated else "source"}
            for start, end, use_generated, _mask in audio_segments
        ],
    }


def _mux_generated(video: Path, audio: Path, destination: Path) -> None:
    """Create one candidate container without dropping the paired audio role."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or _probe(video) is None or _probe(audio) is None:
        raise CompositionError("paired audiovisual composition requires ffmpeg and decodable video/audio files")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
        "-c:v", "libx264", "-qp", "0", "-preset", "medium",
        "-c:a", "pcm_s16le", str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise CompositionError(f"ffmpeg audiovisual mux failed: {detail[-500:]}") from exc


def _normalize_full_replacement(
    *, generated_video: Path, generated_audio: Path | None,
    destination: Path, duration: float,
) -> dict[str, Any]:
    """Trim and remux a full replacement to the requested AV timeline."""

    ffmpeg = shutil.which("ffmpeg")
    video_probe = _probe(generated_video)
    videos = _streams(video_probe, "video")
    if ffmpeg is None or video_probe is None or len(videos) != 1:
        raise CompositionError("full-replacement composition requires one decodable generated video")
    rate_text = videos[0].get("avg_frame_rate") or videos[0].get("r_frame_rate")
    try:
        rate = Fraction(str(rate_text))
    except (ValueError, ZeroDivisionError):
        raise CompositionError("full-replacement video has no usable frame rate") from None
    if rate <= 0:
        raise CompositionError("full-replacement video has no usable frame rate")
    requested_frames = round(duration * float(rate))
    if requested_frames <= 0 or abs(requested_frames / float(rate) - duration) > 1 / float(rate):
        raise CompositionError("requested full-replacement duration is not representable at the generated frame rate")

    pcm, channels = _decode_exact_pcm(generated_audio or generated_video, generated=True)
    total = round(duration * 48000)
    mux_floor = (_muxed_audio_tail_floor(generated_audio or generated_video, total)
                 if len(pcm) < total * channels * 2 else None)
    available = len(pcm) // (channels * 2)
    pcm = _splice_exact_pcm(b"", channels=channels, total_samples=total,
                            generated=pcm, generated_spans=[(0, total)], generated_mux_floor=mux_floor)
    audio = destination.with_suffix(".delivery.wav")
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(pcm)
    inputs = ["-i", str(generated_video), "-i", str(audio)]
    audio_map = "1:a:0"

    fps = f"{rate.numerator}/{rate.denominator}"
    duration_text = f"{duration:.12g}"
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inputs,
        "-map", "0:v:0", "-map", audio_map,
        "-vf", f"trim=end_frame={requested_frames},setpts=N/({fps}*TB)",
        "-af", f"atrim=end={duration_text},asetpts=PTS-STARTPTS",
        "-r", fps, "-fps_mode", "cfr", "-map_metadata", "-1",
        "-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp",
        "-c:a", "pcm_s16le", str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise CompositionError(f"full-replacement AV normalization failed: {detail[-500:]}") from exc
    result: dict[str, Any] = {
        "method": "h3-full-replacement-trim-v1",
        "requested_duration": duration,
        "fps": float(rate),
        "requested_frames": requested_frames,
    }
    if mux_floor is not None and mux_floor <= available < total:
        result["generated_mux_tail_silence"] = [available, total]
    return result



def _decode_exact_pcm(path: Path, *, expected_channels: int | None = None, generated: bool = False,
                      model_context: bool = False, sample_rate: int = 48000) -> tuple[bytes, int]:
    """Decode interleaved signed 16-bit PCM at the required rate (48 kHz by default).

    Kept and supplied inputs must already have the required mono or stereo rate/layout;
    the generated input alone may be conformed to the baseline sample rate.
    Stereo generated audio is mixed to mono as (left + right) / 2 when the
    prepared source is mono. Optional model context may also duplicate mono
    to stereo; no kept or supplied delivery channel is transformed.
    An untouched whole video soundtrack may explicitly retain its native rate.
    """
    probe = _probe(path)
    streams = _streams(probe, "audio") if probe else []
    if len(streams) != 1:
        raise CompositionError(f"{path.name}: exactly one audio stream is required")
    stream = streams[0]
    try:
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
    except (KeyError, TypeError, ValueError):
        raise CompositionError(f"{path.name}: audio sample rate and channel layout must be measurable") from None
    layout = stream.get("channel_layout")
    allowed_layout = "mono" if channels == 1 else "stereo" if channels == 2 else None
    downmix = (generated or model_context) and channels == 2 and expected_channels == 1
    duplicate_context = model_context and channels == 1 and expected_channels == 2
    if (allowed_layout is None or layout not in (None, "unknown", allowed_layout)
            or (expected_channels is not None and channels != expected_channels and not (downmix or duplicate_context))):
        raise CompositionError(f"{path.name}: audio layout must match the source mono or stereo layout")
    if rate != sample_rate and not (generated or model_context):
        raise CompositionError(f"{path.name}: kept and supplied audio must be {sample_rate} Hz; prepare a {sample_rate} Hz source")
    channel_filter = ("pan=mono|c0=0.5*c0+0.5*c1" if downmix else
                      "pan=stereo|c0=c0|c1=c0" if duplicate_context else None)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-map", "0:a:0", "-vn", *( ["-ar", str(sample_rate)] if generated or model_context else [] ),
               *( ["-af", channel_filter] if channel_filter else [] ),
               "-c:a", "pcm_s16le", "-f", "s16le", "-"]
    try:
        pcm = subprocess.run(command, check=True, capture_output=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompositionError(f"{path.name}: cannot decode canonical PCM: {exc}") from exc
    if downmix:
        channels = 1
    elif duplicate_context:
        channels = 2
    if len(pcm) % (channels * 2):
        raise CompositionError(f"{path.name}: decoded PCM has an incomplete sample")
    return pcm, channels


# Samples per coded frame for packetized generated audio. The H3 workflow's
# VHS_VideoCombine encodes AAC-LC (1024 samples per frame).
_MUXED_AUDIO_FRAME_SAMPLES = {("aac", "LC"): 1024}


def _muxed_audio_tail_floor(path: Path, needed: int) -> int | None:
    """Return the 48 kHz sample a picture-bounded generated audio mux must reach.

    The H3 workflow decodes model audio past the last picture (32 kHz, 40 Hz
    latent ticks) and VHS_VideoCombine muxes it as AAC with ``apad`` and
    ``-shortest``. ffmpeg then keeps only the whole AAC frames that end at or
    before the last picture, so the decoded file can stop up to one codec frame
    (< 1536 samples at 48 kHz) before the video end, e.g. 247296 of 248000
    samples for 124 frames. Those samples were never deliverable from this
    file. Returns the exact cut, or ``None`` when ``path`` is not such a mux,
    ``needed`` extends past its pictures, or the shortfall from ``needed`` to
    the cut would be 1536 or more samples at 48 kHz (possible at low sample
    rates, where one codec frame spans more than 1536 samples at 48 kHz), so
    only a shortfall under one 48 kHz codec frame is ever accepted; a tail
    short of the cut is a real truncation and stays refused.
    """
    probe = _probe(path)
    audio, video = _streams(probe, "audio"), _streams(probe, "video")
    if len(audio) != 1 or len(video) != 1:
        return None
    frame = _MUXED_AUDIO_FRAME_SAMPLES.get((audio[0].get("codec_name"), audio[0].get("profile")))
    try:
        rate = int(audio[0]["sample_rate"])
        fps = Fraction(str(video[0].get("avg_frame_rate") or video[0].get("r_frame_rate")))
        frames = int(video[0].get("nb_read_frames") or video[0]["nb_frames"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if frame is None or rate <= 0 or fps <= 0 or frames <= 0:
        return None
    picture_end = Fraction(frames) / fps
    if needed > picture_end * 48000:
        return None
    whole_frames = math.floor(picture_end * rate / frame)
    cut = math.floor(Fraction(whole_frames * frame * 48000, rate))
    if needed - cut >= 1536:
        return None
    return cut


def _splice_exact_pcm(source: bytes, *, channels: int, total_samples: int,
                      source_start: int = 0, generated: bytes | None = None,
                      generated_spans: list[tuple[int, int]] | None = None,
                      fixed_spans: list[tuple[int, int, bytes, int]] | None = None,
                      unfilled_generated_spans: list[tuple[int, int]] | None = None,
                      generated_mux_floor: int | None = None) -> bytes:
    """Resolve each sample owner, then copy only the owner's available PCM.

    Unfilled generated spans reserve ownership during pre-splice and retain
    compatible source context when available. Fixed audio wins over both.
    ``generated_mux_floor`` is the sample the generated container's own
    picture-bounded audio mux is guaranteed to reach (see
    ``_muxed_audio_tail_floor``); a shorter generated tail is refused.
    """
    generated_spans = generated_spans or []
    fixed_spans = fixed_spans or []
    unfilled_generated_spans = unfilled_generated_spans or []
    stride = channels * 2
    if channels not in (1, 2) or source_start < 0 or total_samples < 0:
        raise CompositionError("invalid canonical PCM source or channel count")
    if len(source) % stride:
        raise CompositionError("source audio has an incomplete sample")
    for first, last in (*generated_spans, *unfilled_generated_spans):
        if not 0 <= first < last <= total_samples:
            raise CompositionError("invalid generated audio sample span")
    if generated_spans and generated is None:
        raise CompositionError("invalid generated audio sample span")
    seen: list[tuple[int, int]] = []
    for first, last, pcm, offset in fixed_spans:
        if not 0 <= first < last <= total_samples or offset < 0 or len(pcm) < (offset + last - first) * stride:
            raise CompositionError("supplied audio does not cover its requested sample span")
        if any(first < other_end and other_start < last for other_start, other_end in seen):
            raise CompositionError("supplied audio sample spans overlap")
        seen.append((first, last))
    boundaries = sorted({0, total_samples,
        *(point for first, last in (*generated_spans, *unfilled_generated_spans) for point in (first, last)),
        *(point for first, last, _, _ in fixed_spans for point in (first, last))})
    segments: list[tuple[int, int, str, tuple[int, int, bytes, int] | None]] = []
    for first, last in zip(boundaries, boundaries[1:]):
        fixed = next((item for item in fixed_spans if item[0] <= first and last <= item[1]), None)
        if fixed is not None:
            segments.append((first, last, "fixed", fixed))
        elif any(a <= first and last <= b for a, b in generated_spans):
            segments.append((first, last, "generated", None))
        elif any(a <= first and last <= b for a, b in unfilled_generated_spans):
            segments.append((first, last, "unfilled", None))
        else:
            segments.append((first, last, "source", None))
    if generated is not None:
        if len(generated) % stride:
            raise CompositionError("generated audio has an incomplete sample")
        available = len(generated) // stride
        needed = max((last for _, last, owner, _ in segments if owner == "generated"), default=0)
        if available < needed:
            # A 40 Hz H3 tick can be at most 600 samples short of the video end.
            nearest_tick = round(total_samples / 1200) * 1200
            tick_rounded = available == nearest_tick and needed - available <= 600
            # The generated MP4 keeps only whole AAC frames that end by its
            # last picture; the model's audio beyond that cut is not in the file.
            mux_cut = generated_mux_floor is not None and generated_mux_floor <= available
            if not (tick_rounded or mux_cut):
                raise CompositionError("generated audio does not cover its requested sample spans")
            generated += bytes((needed - available) * stride)
    result = bytearray(total_samples * stride)
    for first, last, owner, fixed in segments:
        if owner == "fixed":
            assert fixed is not None
            fixed_start, _, pcm, offset = fixed
            begin = (offset + first - fixed_start) * stride
            result[first * stride:last * stride] = pcm[begin:begin + (last - first) * stride]
        elif owner == "generated":
            assert generated is not None
            result[first * stride:last * stride] = generated[first * stride:last * stride]
        elif owner == "unfilled":
            # Retain compatible source context for fractional denoising, but
            # do not require source samples in generated-owned intervals.
            begin = (source_start + first) * stride
            count = min((last - first) * stride, max(0, len(source) - begin))
            result[first * stride:first * stride + count] = source[begin:begin + count]
        elif owner == "source":
            begin, end = (source_start + first) * stride, (source_start + last) * stride
            if len(source) < end:
                raise CompositionError("source audio does not cover the requested sample window")
            result[first * stride:last * stride] = source[begin:end]
    return bytes(result)



def _exact_audio_for_request(preparation: Mapping[str, Any], *, source: Path, generated: Path,
                             destination: Path, duration: float, source_offset: float,
                             pre_splice_only: bool = False) -> tuple[Path, bytes, int, list[dict[str, Any]]] | None:
    """Prepare the v2 delivered PCM from occurrence and sample-grid intent."""
    request = preparation.get("request")
    if not isinstance(request, Mapping) or request.get("version") != 2:
        return None
    media = request["media"]
    refs = {item.get("id", item["occurrence_id"]): item for item in media if item.get("role") == "reference"}
    edits = [edit for item in media if item.get("role") == "timeline" for edit in item.get("edit", [])
             if edit.get("stream") == "audio" and edit.get("action") == "generate" and edit.get("strength", 1) > 0]
    mask_schedule = preparation.get("mask_schedule", {})
    schedule = mask_schedule.get("audio", {})
    scheduled_generated = schedule.get("generated_intervals") if isinstance(schedule, Mapping) else None
    if not edits and not scheduled_generated:
        return None
    assets = {row["asset"]: Path(row["path"]) for row in preparation.get("assets", [])
              if row.get("status") == "resolved" and row.get("path")}
    total = round(duration * 48000)
    fixed_items = []
    explicit_generated = []
    for edit in edits:
        first, last = edit["resolved"]["range"]
        guides = edit.get("guides", [])
        fixed = [refs[name] for name in guides if name in refs and refs[name].get("use") == "replacement"]
        if fixed:
            if len(fixed) != 1 or len(guides) != 1:
                raise CompositionError("a fixed audio span requires exactly one replacement audio occurrence")
            item = fixed[0]
            if item["asset"] not in assets:
                raise CompositionError(f"fixed audio asset {item['asset']!r} is missing")
            selected = item.get("resolved_range")
            offset = selected[0] if selected is not None else 0
            if selected is not None and selected[1] - offset < last - first:
                raise CompositionError("fixed audio trim does not cover its delivery span")
            fixed_items.append((first, last, item, offset))
        else:
            explicit_generated.append((first, last))
    # A derived pass retains all classified references, including fixed clips
    # it does not select. Such a pass has nothing to pre-splice.
    if pre_splice_only and not fixed_items:
        return None
    if shutil.which("ffprobe") is None:
        raise CompositionError("ffprobe is required to verify exact audio coverage")

    decoded_fixed = []
    fixed_channels = None
    for first, last, item, offset in fixed_items:
        clip = assets[item["asset"]]
        try:
            pcm, fixed_channels = _decode_exact_pcm(clip, expected_channels=fixed_channels)
        except CompositionError as exc:
            raise CompositionError(f"cannot read replacement audio {item['asset']!r}: {exc}") from exc
        decoded_samples = len(pcm) // (fixed_channels * 2)
        selected = item.get("resolved_range")
        required_end = selected[1] if selected is not None else offset + last - first
        if decoded_samples < required_end:
            if selected is not None:
                raise CompositionError(
                    f"replacement audio {item['asset']!r} lasts {decoded_samples / 48000:.6f}s "
                    f"but its range ends at {required_end / 48000:.6f}s"
                )
            raise CompositionError(
                f"replacement audio {item['asset']!r} does not cover its delivery span"
            )
        decoded_fixed.append((first, last, pcm, offset))

    owned_generated_spans = (
        [(round(float(first) * 48000), round(float(last) * 48000)) for first, last in scheduled_generated]
        if scheduled_generated is not None else explicit_generated)
    # Fixed owners take priority; don't require generated samples underneath them.
    for fixed_start, fixed_end, _, _ in fixed_items:
        remaining = []
        for first, last in owned_generated_spans:
            if first < fixed_start:
                remaining.append((first, min(last, fixed_start)))
            if last > fixed_end:
                remaining.append((max(first, fixed_end), last))
        owned_generated_spans = [(first, last) for first, last in remaining if first < last]
    generated_spans = [] if pre_splice_only else owned_generated_spans
    owned_spans = sorted([*owned_generated_spans, *((first, last) for first, last, _, _ in fixed_items)])
    covered = 0
    source_owned = False
    for first, last in owned_spans:
        if first > covered:
            source_owned = True
        covered = max(covered, last)
    source_owned = source_owned or covered < total
    source_probe = _probe(source)
    has_source_audio = bool(_streams(source_probe, "audio")) if source_probe else False
    source_pcm = None
    candidate_pcm = None
    if source_owned:
        if not has_source_audio:
            raise CompositionError("source has no audio and generation or supplied audio does not cover the timeline")
        source_pcm, channels = _decode_exact_pcm(source, expected_channels=fixed_channels)
        if generated_spans:
            candidate_pcm, _ = _decode_exact_pcm(generated, expected_channels=channels, generated=True)
    elif fixed_channels is not None:
        channels = fixed_channels
        if generated_spans:
            candidate_pcm, _ = _decode_exact_pcm(generated, expected_channels=channels, generated=True)
    elif generated_spans:
        candidate_pcm, channels = _decode_exact_pcm(generated, generated=True)
    else:
        raise CompositionError("source has no audio and no generated or supplied audio covers the timeline")
    if source_pcm is None and pre_splice_only and has_source_audio:
        try:
            source_pcm, _ = _decode_exact_pcm(source, expected_channels=channels)
        except CompositionError:
            # Resampling is permitted only for optional model context in
            # fractional generated grants, never for source-owned delivery.
            fractional = [edit["resolved"]["range"] for edit in edits
                          if not edit.get("guides") and 0 < edit.get("strength", 1) < 1]
            if fractional:
                try:
                    context, _ = _decode_exact_pcm(source, expected_channels=channels, model_context=True)
                except CompositionError:
                    pass
                else:
                    sparse = bytearray(len(context))
                    stride = channels * 2
                    source_base = round(source_offset * 48000)
                    for first, last in fractional:
                        begin = (source_base + first) * stride
                        end = min((source_base + last) * stride, len(context))
                        if begin < end:
                            sparse[begin:end] = context[begin:end]
                    source_pcm = bytes(sparse)
    if source_pcm is None:
        source_pcm = bytes(total * channels * 2)
        source_start = 0
    else:
        source_start = round(source_offset * 48000)
    mux_floor = None
    unavailable_tail = None
    if generated_spans and candidate_pcm is not None:
        needed = max(last for _, last in generated_spans)
        available = len(candidate_pcm) // (channels * 2)
        if available < needed:
            # The workflow's -shortest AAC mux keeps only whole codec frames that
            # end by the last picture, so the file can stop up to one AAC frame
            # (< 1536 samples at 48 kHz) before the timeline end even though the
            # model decoded every sample (MiniMaxH3AssembleExtension delivers the
            # exact timeline). That cut is the most the file can carry; audio
            # short of it was really truncated.
            mux_floor = _muxed_audio_tail_floor(generated, needed)
            if _has_continuation_video(preparation) and (mux_floor is None or available < mux_floor):
                # A continuation's tail has no other owner, so only the mux's own
                # sub-frame cut may be filled; anything shorter stays refused.
                raise CompositionError("prefix continuation generated audio is short; no PCM padding is allowed")
            if mux_floor is not None and mux_floor <= available:
                unavailable_tail = (available, needed)
    pcm = _splice_exact_pcm(source_pcm, channels=channels, total_samples=total,
                            source_start=source_start, generated=candidate_pcm,
                            generated_spans=generated_spans, fixed_spans=decoded_fixed,
                            unfilled_generated_spans=owned_generated_spans if pre_splice_only else [],
                            generated_mux_floor=mux_floor)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(pcm)
    boundaries = sorted({0, total, *(point for first, last in owned_generated_spans for point in (first, last)),
                         *(point for first, last, _, _ in decoded_fixed for point in (first, last))})
    spans = []
    for first, last in zip(boundaries, boundaries[1:]):
        owner = "fixed" if any(a <= first and last <= b for a, b, _, _ in decoded_fixed) else (
            "generated" if any(a <= first and last <= b for a, b in owned_generated_spans) else "source")
        span: dict[str, Any] = {"samples": [first, last], "source": owner}
        if unavailable_tail is not None and owner == "generated" and last > unavailable_tail[0]:
            # Record, never hide, the generated samples the AAC mux dropped and
            # silence now stands in for. Every delivered sample keeps its index.
            span["generated_mux_tail_silence"] = [max(first, unavailable_tail[0]), min(last, unavailable_tail[1])]
        spans.append(span)
    return destination, pcm, channels, spans


def _decode_audio_samples(path: Path, start: float, duration: float) -> tuple[list[int], int]:
    """Decode one interval to a stable comparison format."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CompositionError("ffmpeg is required for protected audio evidence")
    if duration <= 0:
        raise CompositionError("protected audio interval must be positive")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-ss", str(start), "-t", str(duration), "-map", "0:a:0", "-vn",
        "-ar", "48000", "-ac", "2", "-f", "s16le", "-",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", b"") or str(exc).encode()
        raise CompositionError(f"could not decode protected audio samples: {detail[-500:]!r}") from exc
    if not completed.stdout or len(completed.stdout) % 2:
        raise CompositionError("protected audio interval produced no complete PCM samples")
    values = array("h")
    values.frombytes(completed.stdout)
    if sys.byteorder != "little":
        values.byteswap()
    decoded = list(values)
    return decoded, len(decoded)


def _audio_witness(
    *, source: Path, candidate: Path, source_start: float, candidate_start: float, duration: float
) -> dict[str, float | int]:
    """Compare decoded protected audio without requiring codec-identical PCM."""

    source_values, source_count = _decode_audio_samples(source, source_start, duration)
    candidate_values, candidate_count = _decode_audio_samples(candidate, candidate_start, duration)
    source_frames = len(source_values) // 2
    candidate_frames = len(candidate_values) // 2
    frame_count = min(source_frames, candidate_frames)
    if frame_count <= 0:
        raise CompositionError("protected audio interval produced no complete stereo frames")
    if frame_count < max(source_frames, candidate_frames) * 0.98:
        raise CompositionError("protected audio interval has insufficient sample overlap")

    source_mono = [
        (source_values[offset] + source_values[offset + 1]) / 2.0
        for offset in range(0, frame_count * 2, 2)
    ]
    candidate_mono = [
        (candidate_values[offset] + candidate_values[offset + 1]) / 2.0
        for offset in range(0, frame_count * 2, 2)
    ]
    source_mean = sum(source_mono) / frame_count
    candidate_mean = sum(candidate_mono) / frame_count
    source_energy = sum((value - source_mean) ** 2 for value in source_mono)
    candidate_energy = sum((value - candidate_mean) ** 2 for value in candidate_mono)
    if source_energy <= 1.0 or candidate_energy <= 1.0:
        similarity = 1.0 if max(abs(value) for value in source_mono) < 8 and max(abs(value) for value in candidate_mono) < 8 else 0.0
    else:
        covariance = sum(
            (source_mono[index] - source_mean) * (candidate_mono[index] - candidate_mean)
            for index in range(frame_count)
        )
        similarity = covariance / math.sqrt(source_energy * candidate_energy)
    return {
        "similarity": float(similarity),
        "source_sample_count": source_count,
        "candidate_sample_count": candidate_count,
        "sample_count": min(source_count, candidate_count),
    }


def _sample_digest(path: Path, stream_type: str, start: float, duration: float) -> tuple[str, int]:
    """Hash decoded video frames or PCM samples for one protected interval."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CompositionError("ffmpeg is required for protected-sample evidence")
    if duration <= 0:
        raise CompositionError("protected sample interval must be positive")
    if stream_type == "video":
        # Compare decoded pixels in one canonical representation. Regional
        # compositions may use full-resolution gbrp to preserve protected
        # RGB values across subsampled source chroma boundaries.
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-ss", str(start), "-t", str(duration), "-map", "0:v:0", "-an",
            "-vf", _CANONICAL_RGB_FILTER.format(size="iw:ih"), "-pix_fmt", "rgb24",
            "-f", "framemd5", "-",
        ]
    elif stream_type == "audio":
        values, sample_count = _decode_audio_samples(path, start, duration)
        if not values:
            raise CompositionError("protected audio interval produced no samples")
        # This digest remains useful diagnostic evidence, but is not the
        # acceptance criterion because codec/container plumbing can change a
        # few decoded PCM values without changing the protected content.
        payload = json.dumps(values, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(payload).hexdigest(), sample_count
    else:
        raise CompositionError(f"unsupported protected sample stream: {stream_type}")
    try:
        completed = subprocess.run(command, check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", b"") or str(exc).encode()
        raise CompositionError(f"could not decode protected {stream_type} samples: {detail[-500:]!r}") from exc
    if stream_type == "video":
        hashes = [
            line.rsplit(b",", 1)[-1].strip()
            for line in completed.stdout.splitlines()
            if line and not line.startswith(b"#") and b"," in line
        ]
        if not hashes:
            raise CompositionError(f"protected {stream_type} interval produced no samples")
        return hashlib.sha256(b"\n".join(hashes)).hexdigest(), len(hashes)
    raise CompositionError(f"unsupported protected sample stream: {stream_type}")


def _auto_sample_evidence(
    *, source: Path, candidate: Path, schedule: Mapping[str, Any], source_offset: float
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {"video": [], "audio": []}
    for stream_type in ("video", "audio"):
        for interval in schedule[stream_type]["protected_intervals"]:
            start, end = float(interval[0]), float(interval[1])
            source_hash, sample_count = _sample_digest(source, stream_type, source_offset + start, end - start)
            candidate_hash, candidate_count = _sample_digest(candidate, stream_type, start, end - start)
            entry: dict[str, Any] = {
                "interval": [start, end],
                "source_sha256": source_hash,
                "candidate_sha256": candidate_hash,
                "sample_count": min(sample_count, candidate_count),
                "method": "ffmpeg-decoded-samples-v1",
            }
            if stream_type == "audio":
                entry.update(
                    _audio_witness(
                        source=source,
                        candidate=candidate,
                        source_start=source_offset + start,
                        candidate_start=start,
                        duration=end - start,
                    )
                )
                entry["method"] = "ffmpeg-decoded-audio-similarity-v1"
            result[stream_type].append(entry)
    return result


def _occurrence_source(preparation: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[Path, int]:
    """Resolve one sealed prepared occurrence, never an asset-level trim."""
    bindings = {item["occurrence"]: item for item in preparation["occurrence_bindings"]}
    binding = bindings[row["occurrence"]]
    assets = {item["asset"]: item for item in preparation.get("assets", [])}
    asset = assets.get(binding.get("prepared_asset", binding["asset"]))
    if not asset or asset.get("status") != "resolved" or not asset.get("path"):
        raise CompositionError(f"{row['id']}: exact occurrence is unresolved")
    path = Path(asset["path"])
    digest = binding.get("prepared_sha256")
    if not digest or not path.is_file() or _sha256(path) != digest:
        raise CompositionError(f"{row['id']}: prepared occurrence digest mismatch")
    return path, binding.get("prepared_offsets", {}).get(row["stream"], row["source_offset"])


def _decoded_rgb(path: Path, *, first: int, count: int, width: int, height: int,
                 still: bool = False):
    """Stream canonical RGB on integer prepared-local frame boundaries."""
    if still:
        from PIL import Image
        with Image.open(path) as image:
            if image.size != (width, height):
                raise CompositionError("prepared still dimensions do not match the canvas")
            frame = image.convert("RGB").tobytes()
        for _ in range(count):
            yield frame
        return
    video_filter = (f"trim=start_frame={first}:end_frame={first + count},"
                    + _CANONICAL_RGB_FILTER.format(size=f"{width}:{height}"))
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", video_filter,
         "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert process.stdout is not None
        for _ in range(count):
            frame = process.stdout.read(width * height * 3)
            if len(frame) != width * height * 3:
                raise CompositionError(f"{path.name}: prepared RGB does not cover its owned frames")
            yield frame
        if process.stdout.read(1):
            raise CompositionError("canonical RGB decoder returned extra frames")
        if process.wait(timeout=30) != 0:
            raise CompositionError(f"{path.name}: canonical RGB decode failed")
    finally:
        if process.stdout is not None:
            process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()


def _occurrence_audio_baseline(preparation: Mapping[str, Any], source: Path,
                               destination: Path) -> tuple[Path, bool]:
    """Build the authoritative RGB/PCM timeline from each occurrence's bytes.

    The historical name is retained for callers. Both streams use their own
    integer prepared offsets; generated gaps are left empty for paste-over.
    """
    job = preparation.get("job")
    if not isinstance(job, Mapping):
        return source, False
    from .prepare import _remaining_ownership
    owners = _remaining_ownership(job["placed"], job["grants"])
    timeline = [item for item in preparation["request"].get("media", [])
                if item.get("role") == "timeline"]
    # The ordinary one-clip baseline already has the correct coordinate system.
    if (len(timeline) == 1 and timeline[0].get("modality") == "video"
            and timeline[0].get("resolved_at", {}).get("value") == 0):
        row = next(row for row in job["placed"] if row["occurrence"] == timeline[0]["occurrence_id"])
        prepared_source, _ = _occurrence_source(preparation, row)
        needs_trim = _probe(prepared_source) is not None and (
            _source_offset(preparation) != 0
            or _video_coverage(prepared_source)["frames"] != job["canvas"]["frames"]
        )
        return prepared_source, needs_trim
    if not owners:
        return source, False
    width, height = _video_dimensions(_probe(source), role="source")
    source_frame = round(_source_offset(preparation) * 24)
    frames = max(_video_coverage(source)["frames"], source_frame + job["canvas"]["frames"])
    destination.mkdir(parents=True, exist_ok=True)
    raw = destination / "occurrence-source.rgb"
    audio = destination / "occurrence-source-audio.wav"
    stride = width * height * 3
    with raw.open("w+b") as output:
        output.truncate(frames * stride)
        for row, span in owners:
            if row["stream"] != "video":
                continue
            path, offset = _occurrence_source(preparation, row)
            first = offset + span[0] - row["interval"][0]
            output.seek((source_frame + span[0]) * stride)
            for frame in _decoded_rgb(path, first=first, count=span[1] - span[0],
                                      width=width, height=height, still=row["modality"] == "image"):
                output.write(frame)
    decoded = {}
    channels = None
    pieces = []
    for row, span in owners:
        if row["stream"] != "audio":
            continue
        path, offset = _occurrence_source(preparation, row)
        if path not in decoded:
            pcm, channels = _decode_exact_pcm(path, expected_channels=channels)
            decoded[path] = pcm
        pcm = decoded[path]
        first = offset + span[0] - row["interval"][0]
        count = span[1] - span[0]
        if first < 0 or len(pcm) < (first + count) * channels * 2:
            raise CompositionError(f"{row['id']}: prepared audio does not cover its owned samples")
        pieces.append((source_frame * 2000 + span[0], pcm[first * channels * 2:(first + count) * channels * 2]))
    channels = channels or 2
    baseline_pcm = bytearray(frames * 2000 * channels * 2)
    for first, pcm in pieces:
        baseline_pcm[first * channels * 2:first * channels * 2 + len(pcm)] = pcm
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(baseline_pcm)
    baseline = destination / "occurrence-source-baseline.mkv"
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                        "-video_size", f"{width}x{height}", "-framerate", "24", "-i", str(raw),
                        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "ffv1",
                        "-level", "3", "-pix_fmt", "gbrp", "-c:a", "pcm_s16le", str(baseline)],
                       check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CompositionError("could not bind occurrence-owned RGB/PCM for composition") from exc
    finally:
        raw.unlink(missing_ok=True)
    actual, _ = _decode_exact_pcm(baseline, expected_channels=channels)
    if actual != baseline_pcm:
        raise CompositionError("occurrence baseline did not preserve its prepared PCM")
    return baseline, source_frame != 0 or frames != job["canvas"]["frames"]


def _exact_delivery_owners(preparation: Mapping[str, Any]):
    """Include supplied PCM references as exact delivery owners."""
    from .prepare import _remaining_ownership
    job = preparation["job"]
    owners = _remaining_ownership(job["placed"], job["grants"])
    references = {row["occurrence"]: row for row in job["conditioning"]
                  if row.get("use") == "replacement" and row.get("modality") == "audio"}
    for grant in job["grants"]:
        if grant["stream"] != "audio" or grant["action"] != "generate" or grant["strength"] == 0:
            continue
        fixed = [references[row["occurrence"]] for row in grant["references"] if row["occurrence"] in references]
        if fixed:
            if len(fixed) != 1 or len(grant["references"]) != 1:
                raise CompositionError(f"{grant['id']}: supplied PCM requires one exact reference")
            reference = fixed[0]
            row = {"id": grant["id"], "occurrence": reference["occurrence"], "stream": "audio",
                   "modality": "audio", "interval": grant["interval"], "source_offset": 0}
            owners.append((row, list(grant["interval"])))
    return owners


def _exact_delivery_audio_clock(preparation: Mapping[str, Any], owners=None, *,
                                defer_unmeasured: bool = False) -> tuple[int, int]:
    """Resolve the delivery clock without rounding native source endpoints."""
    job = preparation["job"]
    total = job["canvas"]["frames"] * 2000
    owners = _exact_delivery_owners(preparation) if owners is None else owners
    audio_owners = [(row, span) for row, span in owners if row["stream"] == "audio"]
    audio_rate = 48000
    if (len(audio_owners) == 1 and audio_owners[0][0]["modality"] == "video"
            and audio_owners[0][1] == [0, total]
            and not any(grant["stream"] == "audio" and grant["action"] == "generate"
                        and grant["strength"] > 0 for grant in job["grants"])):
        row, span = audio_owners[0]
        if defer_unmeasured:
            binding = next(item for item in preparation["occurrence_bindings"]
                           if item["occurrence"] == row["occurrence"])
            asset = next((item for item in preparation["assets"]
                          if item["asset"] == binding.get("prepared_asset", binding["asset"])), {})
            if not asset.get("path") or not Path(asset["path"]).is_file():
                return 48000, total
            if not binding.get("prepared_sha256") and _probe(Path(asset["path"])) is None:
                # Metadata-only provisional inputs cannot establish a native
                # clock yet. Known or measurable sources still authenticate.
                return 48000, total
        audio_source, offset = _occurrence_source(preparation, row)
        streams = _streams(_probe(audio_source), "audio")
        if len(streams) == 1:
            try:
                audio_rate = int(streams[0]["sample_rate"])
                if audio_rate <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                if defer_unmeasured:
                    return 48000, total
                raise CompositionError("untouched source audio has no measurable native rate") from None
        native_total = Fraction(total * audio_rate, 48000)
        if native_total.denominator != 1:
            raise CompositionError(f"{row['id']}: untouched native-rate audio has non-integral sample endpoints (destination end)")
        first = offset + span[0] - row["interval"][0]
        for name, point in (("source start", first), ("source end", first + span[1] - span[0]),
                            ("destination start", span[0]), ("destination end", span[1])):
            if Fraction(point * audio_rate, 48000).denominator != 1:
                raise CompositionError(f"{row['id']}: untouched native-rate audio has non-integral sample endpoints ({name})")
    return audio_rate, int(Fraction(total * audio_rate, 48000))


def _verify_occurrence_delivery(preparation: Mapping[str, Any], candidate: Path,
                                masks: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Compare the final file to each named prepared RGB/PCM owner.

    Counts and bytes are exact; channel comparisons never downmix. Regional
    permission is binary and changes which pixels are compared, not tolerance.
    This oracle is shared with the publication verifier.
    Without owners, only decoded delivery claims are checked, not content identity.
    """
    job = preparation.get("job")
    if not isinstance(job, Mapping):
        return {}
    from PIL import Image, ImageChops
    owners = _exact_delivery_owners(preparation)
    width, height = _video_dimensions(_probe(candidate), role="candidate")
    expected_frames = job["canvas"]["frames"]
    coverage = _video_coverage(candidate)
    if coverage["frames"] != expected_frames or coverage["fps"] != 24:
        raise CompositionError("published RGB count differs from the resolved canvas")
    audio_rate, native_total = _exact_delivery_audio_clock(preparation, owners)
    actual_pcm, channels = _decode_exact_pcm(candidate, sample_rate=audio_rate)
    if len(actual_pcm) != native_total * channels * 2:
        raise CompositionError("published PCM count differs from the resolved canvas")
    decoded_rgb_bytes = None
    if not owners:
        # Generated pixels have no source-content oracle. Decode only to
        # establish the published RGB representation and frame-byte count.
        decoded_rgb_bytes = sum(len(frame) for frame in _decoded_rgb(
            candidate, first=0, count=expected_frames, width=width, height=height))
    decoded_audio = {}
    results = []
    for row, span in owners:
        path, offset = _occurrence_source(preparation, row)
        first = offset + span[0] - row["interval"][0]
        count = span[1] - span[0]
        evidence = {"occurrence": row["occurrence"], "stream": row["stream"],
                    "destination": list(span), "prepared_offset": first, "count": count}
        if row["stream"] == "audio":
            native_points = [Fraction(value * audio_rate, 48000)
                             for value in (first, span[0], span[1])]
            if any(value.denominator != 1 for value in native_points):
                raise CompositionError("untouched native-rate audio has non-integral sample endpoints")
            first, destination_first, destination_last = map(int, native_points)
            count = destination_last - destination_first
            if audio_rate != 48000:
                evidence.update(job_destination_samples=list(span), destination=[destination_first, destination_last],
                                prepared_offset=first, count=count)
            if path not in decoded_audio:
                decoded_audio[path], _ = _decode_exact_pcm(path, expected_channels=channels, sample_rate=audio_rate)
            expected = decoded_audio[path][first * channels * 2:(first + count) * channels * 2]
            actual = actual_pcm[destination_first * channels * 2:destination_last * channels * 2]
            if len(expected) != count * channels * 2 or actual != expected:
                raise CompositionError(f"{row['id']}: published PCM differs from its prepared occurrence")
            evidence["channel_sha256"] = [
                hashlib.sha256(memoryview(expected).cast("h")[channel::channels].tobytes()).hexdigest()
                for channel in range(channels)]
        else:
            expected = _decoded_rgb(path, first=first, count=count, width=width, height=height,
                                    still=row["modality"] == "image")
            actual = _decoded_rgb(candidate, first=span[0], count=count, width=width, height=height)
            static = {}
            moving = {}
            pixel_count = 0
            digest = hashlib.sha256()
            try:
                for local, (left, right) in enumerate(zip(expected, actual, strict=True)):
                    frame_index = span[0] + local
                    permission = Image.new("L", (width, height), 0)
                    for mask_index, mask in enumerate(masks):
                        if not round(mask["during"][0] * 24) <= frame_index < round(mask["during"][1] * 24):
                            continue
                        key = mask_index
                        if mask.get("kind") == "video":
                            if key not in moving:
                                moving[key] = iter_mask_frames(Path(mask["path"]), start_frame=frame_index,
                                                               count=min(span[1], round(mask["during"][1] * 24)) - frame_index,
                                                               width=width, height=height)
                            channel = Image.frombytes("RGB", (width, height), next(moving[key])).getchannel("R")
                        else:
                            if key not in static:
                                with Image.open(mask["path"]) as opened:
                                    channel = opened.convert("RGB").getchannel("R")
                                    static[key] = channel if mask.get("prepared") else channel.resize((width, height), Image.Resampling.NEAREST)
                            channel = static[key]
                        # The prepared static raster is already binary. Moving
                        # red-channel permissions use the same nonzero rule.
                        permission = ImageChops.lighter(permission, channel.point(lambda value: 255 if value else 0))
                    protected = ImageChops.invert(permission)
                    difference = ImageChops.difference(Image.frombytes("RGB", (width, height), left),
                                                      Image.frombytes("RGB", (width, height), right))
                    if Image.composite(difference, Image.new("RGB", (width, height)), protected).getbbox():
                        raise CompositionError(f"{row['id']}: published RGB differs from its prepared occurrence at frame {frame_index}")
                    pixel_count += protected.histogram()[255]
                    digest.update(Image.composite(Image.frombytes("RGB", (width, height), left),
                                                  Image.new("RGB", (width, height)), protected).tobytes())
            finally:
                expected.close()
                actual.close()
                for iterator in moving.values():
                    iterator.close()
            evidence.update(protected_pixels=pixel_count, protected_rgb_sha256=digest.hexdigest())
        results.append(evidence)
    return {"video": {"fps": 24, "frames": expected_frames,
                      "conversion": _CANONICAL_RGB_FILTER.format(size=f"{width}:{height}"),
                      **({"decoded_rgb_bytes": decoded_rgb_bytes} if not owners else {})},
            "audio": {"rate": audio_rate, "channels": channels, "layout": "mono" if channels == 1 else "stereo",
                      **({"job_sample_rate": 48000, "policy": "untouched-source-native-rate"}
                         if audio_rate != 48000 else {}),
                      "representation": "interleaved signed 16-bit little endian", "samples": len(actual_pcm) // (channels * 2)},
            "occurrences": results, "owner_bytes_compared": bool(owners),
            "status": "byte_identical" if owners else "decoded_delivery_claims_match"}


def _validate_bridge_generated_coverage(preparation: Mapping[str, Any], video: Path, audio: Path | None) -> None:
    """A raw bridge is assembled with both complete owners before delivery."""
    from h3.generation import _bridge_context_plan, _is_bridge_job
    job = preparation.get("job")
    if not isinstance(job, Mapping) or not _is_bridge_job(job):
        return
    try:
        context = _bridge_context_plan(job["canvas"], job["placed"], job["grants"])
    except ValueError as exc:
        raise CompositionError(str(exc)) from exc
    coverage = _video_coverage(video)
    _validate_video_size(preparation, coverage, role="bridge generated")
    if coverage["fps"] != 24 or coverage["frames"] != context.delivered_frames:
        raise CompositionError(f"bridge assembled AV must cover {context.delivered_frames} frames at 24 fps; "
                               f"raw {context.raw_frames}-frame context is not the complete owner timeline")
    pcm, channels = _decode_exact_pcm(audio or video, generated=True)
    needed = context.delivered_frames * 2000
    if len(pcm) < needed * channels * 2:
        # The workflow's -shortest AAC mux stops at the last whole codec frame
        # before the final picture; that cut is the most the file can carry.
        floor = _muxed_audio_tail_floor(audio or video, needed)
        if floor is None or len(pcm) < floor * channels * 2:
            raise CompositionError("bridge generated audio is short; no PCM padding is allowed")


def compose_candidate(
    *,
    preparation: Mapping[str, Any],
    generated: str | Path,
    source: str | Path | None = None,
    baseline: str | Path | None = None,
    out_dir: str | Path,
    preservation_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose one candidate and publish custody plus preservation evidence."""

    if preparation.get("status") == "orchestration_only":
        raise CompositionError("orchestration-only preparation cannot be composed; use a compiled pass preparation")
    if preparation.get("status") == "requires_resolution":
        raise CompositionError("cannot compose a request whose mask schedule requires resolution")
    if preparation.get("status") != "prepared":
        raise CompositionError("preparation is not ready")
    _guard_unprepared_static_permissions(preparation)
    generated_path = Path(generated).expanduser().resolve()
    if not generated_path.is_file():
        raise CompositionError(f"generated candidate does not exist: {generated_path}")
    schedule = preparation.get("mask_schedule")
    if not isinstance(schedule, Mapping):
        raise CompositionError("preparation is missing mask_schedule")
    if "job" in preparation:
        from .prepare import schedule_from_job
        try:
            schedule = schedule_from_job(preparation)
        except ValueError as exc:
            raise CompositionError(str(exc)) from exc
        preparation = {**preparation, "mask_schedule": schedule}
    if source is not None and baseline is not None:
        raise CompositionError("source and baseline are mutually exclusive")
    if source is None:
        source = baseline
    if source is None:
        from h3.generation import _bridge_context_plan, _is_bridge_job
        job = preparation.get("job", {})
        if _is_bridge_job(job):
            # A bridge has two authenticated owners, not one authored baseline.
            # Seed the existing occurrence compositor from their sealed binding;
            # it then resolves and verifies every owner's independent AV trim.
            context = _bridge_context_plan(job["canvas"], job["placed"], job["grants"])
            source, _ = _occurrence_source(preparation, context.sources[0])
    source_path: Path | None = None
    if source is not None:
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise CompositionError(f"source does not exist: {source_path}")
    trim_occurrence_baseline = False
    if source_path is not None:
        source_path, trim_occurrence_baseline = _occurrence_audio_baseline(
            preparation, source_path, Path(out_dir).expanduser().resolve())
    spatial_video_masks = _spatial_video_masks(preparation, source_path)
    protected = (
        any(schedule[domain]["protected_intervals"] for domain in ("video", "audio"))
        or bool(spatial_video_masks)
    )
    request_value = preparation.get("request", {})
    exact_audio_requested = request_value.get("version") == 2 and any(
        edit.get("stream") == "audio" and edit.get("action") == "generate" and edit.get("strength", 1) > 0
        for item in request_value.get("media", []) for edit in item.get("edit", [])
    )
    if protected and source_path is None:
        raise CompositionError("protected composition requires an authoritative source baseline")

    destination = Path(out_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with _generated_inputs(generated_path) as (generated_video, generated_audio, generated_manifest):
        _validate_bridge_generated_coverage(preparation, generated_video, generated_audio)
        generated_coverage = _validate_generated_coverage(
            preparation=preparation,
            generated_video=generated_video,
            generated_audio=generated_audio,
        )
        composition_method: dict[str, Any] = {"method": "candidate-custody-v1"}
        candidate = destination / generated_video.name
        if _is_source_free_generation(preparation):
            plan = generated_coverage["timing"]
            candidate = destination / "candidate.mkv"
            normalized = _normalize_full_replacement(generated_video=generated_video, generated_audio=generated_audio,
                                        destination=candidate, duration=plan["duration"])
            composition_method = {"method": "h3-generation-tail-trim-v1", **plan}
            if "generated_mux_tail_silence" in normalized:
                composition_method["generated_mux_tail_silence"] = normalized["generated_mux_tail_silence"]
        elif source_path is not None and protected and not trim_occurrence_baseline and not any(
            schedule[domain]["generated_intervals"] for domain in ("video", "audio")
        ):
            # An admitted preserve-only request has no generated permissions.
            # Its candidate is the authoritative input, never the model output.
            candidate = destination / f"{source_path.stem}.preserved{source_path.suffix}"
            shutil.copy2(source_path, candidate)
            composition_method = {"method": "h3-source-preservation-v1"}
        elif source_path is not None and (protected or exact_audio_requested) and (trim_occurrence_baseline or any(
            schedule[domain]["generated_intervals"] for domain in ("video", "audio")
        )):
            if _probe(source_path) is not None and _probe(generated_video) is not None:
                candidate = destination / f"{generated_video.stem}.composed.mkv"
                exact_audio = _exact_audio_for_request(
                    preparation, source=source_path, generated=generated_audio or generated_video,
                    destination=destination / "prepared-delivery-audio.wav", duration=float(schedule["duration"]),
                    source_offset=_source_offset(preparation),
                )
                composition_method = _compose_media(
                    source=source_path,
                    generated=generated_video,
                    generated_audio_path=generated_audio,
                    destination=candidate,
                    duration=float(schedule["duration"]),
                    generated_video=list(schedule["video"]["generated_intervals"]),
                    generated_audio=list(schedule["audio"]["generated_intervals"]),
                    source_offset=_source_offset(preparation),
                    video_fps=24.0 if preparation.get("job") or _has_editable_timeline(preparation) else None,
                    spatial_video_masks=spatial_video_masks,
                    exact_audio_path=exact_audio[0] if exact_audio is not None else None,
                    preserve_rgb=bool(preparation.get("job", {}).get("placed")),
                )
                if exact_audio is not None:
                    decoded, channels = _decode_exact_pcm(candidate, expected_channels=exact_audio[2])
                    if channels != exact_audio[2] or decoded != exact_audio[1]:
                        raise CompositionError("published PCM differs from the prepared exact audio baseline")
                    composition_method["audio_segments"] = [
                        {"during": [span["samples"][0] / 48000, span["samples"][1] / 48000], "source": span["source"]}
                        for span in exact_audio[3]
                    ]
                    composition_method["exact_audio"] = {"rate": 48000, "channels": channels,
                                                          "representation": "interleaved signed 16-bit little endian",
                                                          "samples": len(decoded) // (channels * 2),
                                                          "delivered_spans": exact_audio[3]}
            else:
                if spatial_video_masks:
                    raise CompositionError(
                        "regional video preservation requires decodable source and generated media"
                    )
                # Non-media fixtures remain composable for legacy unit coverage,
                # but verification will not accept interval-only preservation.
                shutil.copy2(generated_video, candidate)
        elif source_path is not None and not protected:
            candidate = destination / f"{generated_video.stem}.full-replacement.mkv"
            composition_method = _normalize_full_replacement(
                generated_video=generated_video,
                generated_audio=generated_audio,
                destination=candidate,
                duration=float(schedule["duration"]),
            )
        elif generated_audio is not None:
            # A paired generated result must never silently discard its audio
            # stream, even when no protected source interval needs splicing.
            candidate = destination / f"{generated_video.stem}.muxed.mkv"
            _mux_generated(generated_video, generated_audio, candidate)
        elif candidate.resolve() != generated_video:
            shutil.copy2(generated_video, candidate)

        candidate_coverage: dict[str, Any] = {}
        if _probe(candidate) is not None:
            candidate_coverage = _validate_candidate_coverage(
                preparation=preparation,
                candidate=candidate,
            )
            _validate_video_size(preparation, candidate_coverage["video"], role="candidate")
        elif _continuation_timing(preparation) is not None:
            raise CompositionError("H3 continuation result is not decodable audiovisual media")

        evidence = dict(preservation_evidence or {})
        if preparation.get("job") and _probe(candidate) is not None:
            evidence["exact_delivery"] = _verify_occurrence_delivery(preparation, candidate, spatial_video_masks)
        if source_path is not None and protected and _probe(source_path) is not None and _probe(candidate) is not None:
            try:
                auto = _auto_sample_evidence(
                    source=source_path,
                    candidate=candidate,
                    schedule=schedule,
                    source_offset=_source_offset(preparation),
                )
            except CompositionError:
                auto = {"video": [], "audio": []}
            if any(auto.values()):
                evidence["protected_samples"] = auto

        provenance = preparation.get("provenance")
        generated_types = _stream_types(_probe(generated_video))
        output_roles = (
            ["video", "audio"]
            if generated_audio is not None
            else (["muxed_av"] if {"video", "audio"}.issubset(generated_types) else ["video"])
        )
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "kind": "steerable_motion_composition",
            "request_digest": preparation.get("request_digest"),
            "schedule_digest": schedule.get("digest"),
            "candidate": {"path": str(candidate), "sha256": _sha256(candidate), "size": candidate.stat().st_size},
            "source": None if source_path is None else {"path": str(source_path), "sha256": _sha256(source_path), "size": source_path.stat().st_size},
            "generated_outputs": generated_manifest.get("outputs", []),
            "changed_permissions": {"video": schedule["video"]["generated_intervals"], "audio": schedule["audio"]["generated_intervals"]},
            "protected_permissions": {"video": schedule["video"]["protected_intervals"], "audio": schedule["audio"]["protected_intervals"]},
            "preservation_evidence": evidence,
            "composition": {**composition_method, "output_roles": output_roles},
            "coverage": {
                "generated": generated_coverage,
                "candidate": candidate_coverage,
            },
            "provenance": dict(provenance) if isinstance(provenance, Mapping) else {},
            "status": "composed",
        }
        manifest_path = destination / "composition-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)
        return manifest


__all__ = ["CompositionError", "compose_candidate", "_probe", "_sample_digest"]
