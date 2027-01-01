"""Native-v2 media-list normalization kept beside the parent-v1 contract."""

from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from fractions import Fraction
from typing import Any, Mapping

from h3.generation import REF2VA_MODEL
from .request import (
    DEFAULT_LEAD_IN,
    H3Request,
    H3RequestError,
    _nonblank,
    _number,
    _object,
    _unknown,
    lead_in_mode,
)

FPS = Fraction(24, 1)
SAMPLE_RATE = 48000
PROFILE = "steerable_motion.native.v2"

CHARACTER_SWAP_ID = "character_swap_v1"
_NATIVE_SAMPLERS = frozenset({
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp",
    "heun", "heunpp2", "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2",
    "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive",
    "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde",
    "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm",
    "ipndm_v", "deis", "res_multistep", "res_multistep_cfg_pp",
    "res_multistep_ancestral", "res_multistep_ancestral_cfg_pp",
    "gradient_estimation", "gradient_estimation_cfg_pp", "er_sde",
    "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece", "ddim",
    "uni_pc", "uni_pc_bh2",
})
_SUPPORTED_SAMPLERS = frozenset(name for name in _NATIVE_SAMPLERS if not name.endswith("cfg_pp"))
_NATIVE_SCHEDULERS = frozenset({
    "normal", "karras", "exponential", "sgm_uniform", "simple",
    "ddim_uniform", "beta", "linear_quadratic", "kl_optimal",
})
_MODALITIES = {"image", "video", "audio"}
_ROLES = {"timeline", "reference", "control", "guide"}


def _fraction(value: Any, path: str, *, minimum: Fraction | None = Fraction(0)) -> Fraction:
    if isinstance(value, bool):
        raise H3RequestError(f"{path} must be a rational number")
    try:
        if isinstance(value, (int, Fraction)):
            result = Fraction(value)
        elif isinstance(value, float) and math.isfinite(value):
            result = Fraction(str(value))
        elif isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d+(?:/\d+)?\s*", value):
            result = Fraction(value.replace(" ", ""))
        else:
            raise ValueError
    except (ValueError, ZeroDivisionError):
        raise H3RequestError(f"{path} must be a rational number") from None
    if minimum is not None and result < minimum:
        raise H3RequestError(f"{path} must be >= {minimum}")
    return result


def _time_value(value: Fraction) -> int | Fraction:
    return value.numerator if value.denominator == 1 else value


def _text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def json_times(value: Any) -> Any:
    """Project exact times to JSON without a floating-point round trip.

    Integral times retain their existing JSON spelling. Rational text is the
    wire representation for non-integral Fractions; calculations use Fraction.
    """
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else _text(value)
    if isinstance(value, Mapping):
        return {key: json_times(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(json_times(item) for item in value)
    return value


def _read_times(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Restore rational wire times while retaining sealed legacy numeric bytes."""
    value = deepcopy(dict(raw))

    def time(item: Any, path: str) -> Any:
        if isinstance(item, Mapping):
            return {key: time(val, path) for key, val in item.items()}
        return _time_value(_fraction(item, path, minimum=None)) if isinstance(item, str) and item != "end" else item

    if "duration" in value:
        value["duration"] = time(value["duration"], "duration")
    media = value.get("media")
    for item in media if isinstance(media, list) else []:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("range"), (list, tuple)):
            item["range"] = [time(t, "media.range") for t in item["range"]]
        if "at" in item:
            item["at"] = time(item["at"], "media.at")
        edits = item.get("edit")
        for edit in edits if isinstance(edits, list) else []:
            if isinstance(edit, dict) and isinstance(edit.get("during"), (list, tuple)):
                edit["during"] = [time(t, "media.edit.during") for t in edit["during"]]
    return value


def _ticks(value: Fraction, clock: Fraction, path: str) -> int:
    resolved = value * clock
    if resolved.denominator != 1:
        raise H3RequestError(f"{path} is not representable on the native clock")
    return resolved.numerator


def _interval(value: Any, path: str, clock: Fraction) -> tuple[list[int | Fraction], list[int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise H3RequestError(f"{path} must be [start, end]")
    expressions = [_time_expression(t, f"{path}[{i}]") for i, t in enumerate(value)]
    if any(isinstance(t, Mapping) or t == "end" or Fraction(t) < 0 for t in expressions):
        return expressions, None
    start, end = map(Fraction, expressions)
    if end <= start:
        raise H3RequestError(f"{path} must have end > start")
    return [_time_value(start), _time_value(end)], [_ticks(start, clock, f"{path}[0]"), _ticks(end, clock, f"{path}[1]")]


def _time_expression(value: Any, path: str) -> Any:
    """Keep units and end-relative intent until a measured clock is available."""
    if value == "end":
        return value
    if isinstance(value, Mapping):
        _unknown(value, {"frame", "frames", "seconds", "sample", "samples"}, path)
        if len(value) != 1:
            raise H3RequestError(f"{path} must contain exactly one time unit")
        unit, number = next(iter(value.items()))
        parsed = "end" if number == "end" else _fraction(number, path, minimum=None)
        if unit != "seconds" and parsed != "end" and parsed.denominator != 1:
            raise H3RequestError(f"{path}.{unit} must be an integer")
        return {unit: parsed if parsed == "end" else _time_value(parsed)}
    return _time_value(_fraction(value, path, minimum=None))


def resolve_time(value: Any, *, clock: Fraction, end: int | Fraction | None, path: str,
                 point: bool = False, source: bool = False) -> int:
    """Resolve on an integer clock. Source boundaries floor toward earlier ticks.

    For a 6.3s stream the 24fps exclusive boundary is 151, while PCM ends
    at sample 302400. Negative seconds are added before that floor.
    """
    unit = "seconds"
    if isinstance(value, Mapping):
        unit, value = next(iter(value.items()))
    if value == "end":
        if end is None:
            raise H3RequestError(f"{path} requires duration or a measured source clock")
        return math.floor(end) - int(point)
    number = _fraction(value, path, minimum=None)
    scale = {"seconds": clock, "frame": clock / FPS, "frames": clock / FPS,
             "sample": clock / SAMPLE_RATE, "samples": clock / SAMPLE_RATE}[unit]
    ticks = number * scale
    if number < 0:
        if end is None:
            raise H3RequestError(f"{path} requires duration for an end-relative expression")
        ticks += end
    if ticks < 0 or (end is not None and ticks > end):
        raise H3RequestError(f"{path} is past the measured end or before zero")
    if source:
        result = ticks.numerator // ticks.denominator
    else:
        result = _ticks(ticks, Fraction(1), path)
    if result < 0 or (end is not None and (result >= end if point else result > end)):
        raise H3RequestError(f"{path} is past the measured end or before zero")
    return result


def _asset(value: Any, path: str, modalities: Mapping[str, str] | None) -> tuple[str, str | None]:
    declared: str | None = None
    if isinstance(value, Mapping):
        _unknown(value, {"id", "asset", "modality", "inspection"}, path)
        raw = value.get("id", value.get("asset"))
        declared = value.get("modality")
        inspection = value.get("inspection")
        inspected = inspection.get("modality") if isinstance(inspection, Mapping) else None
        if declared is not None and inspected is not None and declared != inspected:
            raise H3RequestError(f"{path}.modality contradicts asset inspection")
        declared = declared or inspected
    else:
        raw = value
    asset_id = _nonblank(raw, path)
    inspected = modalities.get(asset_id) if modalities is not None else None
    if declared is not None and inspected is not None and declared != inspected:
        raise H3RequestError(f"{path}.modality contradicts asset inspection")
    modality = declared or inspected
    if modality is not None and modality not in _MODALITIES:
        raise H3RequestError(f"{path}.modality must be image, video, or audio")
    return asset_id, modality


def _at(value: Any, path: str) -> tuple[Any, int | None]:
    parsed = _time_expression(value, path)
    number = next(iter(parsed.values())) if isinstance(parsed, Mapping) else parsed
    if number == "end" or Fraction(number) < 0:
        return parsed, None
    return parsed, resolve_time(parsed, clock=FPS, end=None, path=path, point=True)


def guide_frame(value: Any, *, end: int | None, path: str) -> int | None:
    """Guide scalars denote frames; explicit seconds use the native picture clock."""
    if isinstance(value, Mapping):
        if next(iter(value)) not in {"frame", "frames", "seconds"}:
            raise H3RequestError(f"{path} guide position must use frames or seconds")
        expression = value
    else:
        expression = {"frame": value}
    unit, number = next(iter(expression.items()))
    if number == "end" or (unit in {"frame", "frames"} and number == -1):
        return None if end is None else end - 1
    if Fraction(number) < 0:
        raise H3RequestError(f"{path} guide position must be non-negative or -1 frame")
    return resolve_time(expression, clock=FPS, end=None, path=path, point=True)


def _edge(value: Any, path: str) -> dict[str, int]:
    item = _object(value, path) or {}
    _unknown(item, {"dilate", "feather"}, path)
    result = {}
    for key in ("dilate", "feather"):
        number = item.get(key, 0)
        if type(number) is not int or not 0 <= number <= 64:
            raise H3RequestError(f"{path}.{key} must be an integer 0..64")
        result[key] = number
    return result


def _mask(value: Any, path: str, modalities: Mapping[str, str] | None) -> dict[str, Any]:
    if isinstance(value, str):
        asset, modality = _asset(value, path, modalities)
        if modality not in (None, "image", "video"):
            raise H3RequestError(f"{path} must reference an image/video mask")
        return {"asset": asset, "polarity": "black_preserve_white_edit"}
    item = _object(value, path) or {}
    _unknown(item, {"asset", "full_frame", "rectangle", "polygon", "range", "polarity", "shape", "edge", "track", "threshold", "canvas"}, path)
    geometry = [key for key in ("full_frame", "rectangle", "polygon") if key in item]
    if "asset" in item and geometry:
        raise H3RequestError(f"{path} cannot combine an asset with geometry")
    if "asset" not in item and not geometry:
        raise H3RequestError(f"{path} must contain an asset or geometry")
    result: dict[str, Any] = {}
    if "asset" in item:
        asset, modality = _asset(item["asset"], f"{path}.asset", modalities)
        if modality not in (None, "image", "video"):
            raise H3RequestError(f"{path}.asset must reference an image/video mask")
        result["asset"] = asset
        result["edge"] = _edge(item.get("edge", {}), f"{path}.edge")
        if "threshold" in item:
            if modality == "video":
                raise H3RequestError(f"{path} has unsupported field: threshold for video mask")
            threshold = item["threshold"]
            if type(threshold) is not int or not 1 <= threshold <= 254:
                raise H3RequestError(f"{path}.threshold must be an integer 1..254")
            result["threshold"] = threshold
    elif item.get("full_frame") is True:
        result["full_frame"] = True
    elif "rectangle" in item:
        values = item["rectangle"]
        if not isinstance(values, list) or len(values) != 4:
            raise H3RequestError(f"{path}.rectangle must be [x, y, width, height]")
        result["rectangle"] = [_number(value, f"{path}.rectangle[{i}]") for i, value in enumerate(values)]
    else:
        points = item["polygon"]
        if not isinstance(points, list) or len(points) < 3:
            raise H3RequestError(f"{path}.polygon must contain at least three points")
        result["polygon"] = [[_number(coord, f"{path}.polygon[{i}][{axis}]") for axis, coord in enumerate(point)] for i, point in enumerate(points)]
    if "canvas" in item:
        canvas = item["canvas"]
        if "rectangle" not in item or not isinstance(canvas, list) or len(canvas) != 2 or any(type(n) is not int or n <= 0 for n in canvas):
            raise H3RequestError(f"{path}.canvas must be two positive integers on a rectangle mask")
        result["canvas"] = list(canvas)
    if "edge" in item and "asset" not in item:
        raise H3RequestError(f"{path}.edge is allowed only with an asset mask")
    if "threshold" in item and "asset" not in item:
        raise H3RequestError(f"{path}.threshold is allowed only with an asset mask")
    if "track" in item:
        # Reserved for M4: accepted and stored, never acted on here.
        result["track"] = item["track"]
    if "range" in item:
        raw_range = item["range"]
        if not isinstance(raw_range, list) or len(raw_range) != 2 or any(type(value) is not int for value in raw_range) or raw_range[0] < 0 or raw_range[1] <= raw_range[0]:
            raise H3RequestError(f"{path}.range must be a non-negative integer frame interval")
        result["range"] = list(raw_range)
        result["resolved_range"] = list(raw_range)
    if item.get("polarity", "black_preserve_white_edit") not in {"black_preserve_white_edit", "black=preserve_white=editable", "black_protected_white_editable"}:
        raise H3RequestError(f"{path}.polarity must be black-preserve/white-edit")
    result["polarity"] = "black_preserve_white_edit"
    return result


def v1_native_settings(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Retained ordered-v1 settings decoder; Plan 107 removes it (Lead #7253564917)."""
    """Translate the v1 spelling into the canonical settings vocabulary."""
    raw = dict(overrides)
    choice = raw.pop("turbo_lora", None)
    if choice is not None:
        raw["turbo"] = {"lora": choice}
    return raw


def _settings(value: Any) -> dict[str, Any]:
    from h3.generation import LIMITS
    item = _object(value, "settings") or {}
    _unknown(item, {"model", "steps", "sampler", "scheduler", "seed", "turbo", "adapter", "guidance_scale", "guidance", "cfg", "video_shift", "audio_shift"}, "settings")
    aliases = [name for name in ("guidance", "guidance_scale") if name in item]
    if len(aliases) > 1:
        raise H3RequestError("settings.guidance and settings.guidance_scale are duplicate Turbo aliases")
    turbo = _object(item.get("turbo", {}), "settings.turbo") or {}
    _unknown(turbo, {"enabled", "strength", "lora"}, "settings.turbo")
    lora = _nonblank(turbo.get("lora", "pika_flex_8step"), "settings.turbo.lora")
    if lora not in {"pika_flex_8step", "lightx2v_8step"}:
        raise H3RequestError(f"unknown settings.turbo.lora {lora!r}")
    if aliases and "strength" in turbo:
        raise H3RequestError("legacy guidance and settings.turbo.strength are duplicate spellings")
    result: dict[str, Any] = {
        "model": REF2VA_MODEL,
        "steps": 8,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "seed": 123456789,
        "turbo": {"enabled": True, "strength": 1.0 if lora == "pika_flex_8step" else 0.95, "lora": lora},
        "cfg": 1.0, "video_shift": 12.0, "audio_shift": 3.0,
    }
    for key in ("cfg", "video_shift", "audio_shift"):
        if key in item: result[key] = _number(item[key], f"settings.{key}", minimum=LIMITS["settings"]["limits"]["shift"]["value"]["min"] if key != "cfg" else 0)
    if result["cfg"] != LIMITS["settings"]["limits"]["cfg"]["value"][0]:
        raise H3RequestError("settings.cfg must be 1.0; remove the override or set it to 1.0")
    if "model" in item: result["model"] = _nonblank(item["model"], "settings.model")
    if "sampler" in item: result["sampler"] = _nonblank(item["sampler"], "settings.sampler")
    if result["sampler"] not in _NATIVE_SAMPLERS:
        raise H3RequestError("settings.sampler is unsupported; choose a supported sampler")
    if result["sampler"] not in _SUPPORTED_SAMPLERS:
        raise H3RequestError("settings.sampler requires unconditional CFG predictions; choose a supported sampler")
    if "scheduler" in item: result["scheduler"] = _nonblank(item["scheduler"], "settings.scheduler")
    if result["scheduler"] not in _NATIVE_SCHEDULERS:
        raise H3RequestError("settings.scheduler is unsupported; choose a supported scheduler")
    step_min, step_max = LIMITS["settings"]["limits"]["steps"]["value"]
    if "steps" in item and (type(item["steps"]) is not int or not step_min <= item["steps"] <= step_max): raise H3RequestError("settings.steps must be an integer from 1 to 200")
    if "steps" in item: result["steps"] = item["steps"]
    seed_min, seed_max = LIMITS["settings"]["limits"]["seed"]["value"]
    if "seed" in item and (type(item["seed"]) is not int or not seed_min <= item["seed"] <= seed_max): raise H3RequestError("settings.seed must be an unsigned 64-bit integer")
    if "seed" in item: result["seed"] = item["seed"]
    if "enabled" in turbo:
        if type(turbo["enabled"]) is not bool:
            raise H3RequestError("settings.turbo.enabled must be boolean")
        result["turbo"]["enabled"] = turbo["enabled"]
    if aliases:
        alias = aliases[0]
        result["turbo"]["strength"] = _number(item[alias], f"settings.{alias}", minimum=LIMITS["settings"]["limits"]["turbo_strength"]["value"]["min"])
    elif "strength" in turbo:
        result["turbo"]["strength"] = _number(turbo["strength"], "settings.turbo.strength", minimum=LIMITS["settings"]["limits"]["turbo_strength"]["value"]["min"])
    if result["turbo"]["enabled"] and (result["model"] != REF2VA_MODEL or lora == "lightx2v_8step"):
        raise H3RequestError(f"settings.turbo.lora {lora!r} has no matching variant for model {result['model']!r}; choose a supported model and LoRA combination")
    if "adapter" in item:
        adapter = _object(item["adapter"], "settings.adapter") or {}
        _unknown(adapter, {"id", "strength", "phase"}, "settings.adapter")
        if adapter.get("id") not in LIMITS["LoRA"]["adapters"]:
            allowed = ", ".join(repr(name) for name in LIMITS["LoRA"]["adapters"])
            raise H3RequestError(f"settings.adapter.id must be {allowed}")
        strength_min, strength_max = LIMITS["LoRA"]["limits"]["adapter_strength"]["value"]
        strength = _number(adapter.get("strength", 1.0), "settings.adapter.strength", minimum=strength_min)
        if strength > strength_max:
            raise H3RequestError("settings.adapter.strength must be in the range 0..2")
        if result["model"] not in LIMITS["LoRA"]["adapter_models"][adapter["id"]]:
            conflict = LIMITS["LoRA"]["conflicts"][1]
            raise H3RequestError(f"{conflict['features'][0]} and {conflict['features'][1]}: settings.adapter {adapter['id']} requires Ref2VA model {LIMITS['LoRA']['adapter_models'][adapter['id']][0]!r}; {conflict['fix']}")
        result["adapter"] = {"id": adapter["id"], "strength": strength}
        if "phase" in adapter:
            row = LIMITS["LoRA"]["shared_fields"]["phase"]
            if row["status"] != "compiles":
                raise H3RequestError("settings.adapter.phase is unavailable; " + row["fix"])
            phase = adapter["phase"]
            if (not isinstance(phase, list) or len(phase) != 2
                    or any(type(endpoint) not in (int, float) for endpoint in phase)
                    or not 0 <= phase[0] < phase[1] <= 1):
                raise H3RequestError("settings.adapter.phase is unavailable; expected a numeric [start, end] with 0 <= start < end <= 1")
            result["adapter"]["phase"] = list(phase)
    if not result["turbo"]["enabled"] and result["model"] != REF2VA_MODEL:
        raise H3RequestError("settings.turbo.enabled=false requires the supported native Ref2VA base; no non-Turbo recipe is declared for this model")
    return result


def effective_settings(request: H3Request) -> dict[str, Any]:
    """Project canonical execution settings without rewriting sealed requests."""
    if request.value.get("version") != 2:
        raise H3RequestError("canonical effective settings require an H3 v2 request")
    settings = _settings(request.value.get("settings", {}))
    media = request.value.get("media")
    if "adapter" in settings:
        if not isinstance(media, list):
            raise H3RequestError("character_swap_v1 requires normalized v2 media")
        _validate_character_swap_media(settings, media, duration=request.value.get("duration"))
    return settings


def _validate_character_swap_media(settings: Mapping[str, Any], media: list[dict[str, Any]],
                                   *, duration: Any = None) -> None:
    if "adapter" not in settings:
        return
    if not isinstance(media, list) or any(not isinstance(item, Mapping) for item in media):
        raise H3RequestError("character_swap_v1 requires normalized v2 media")
    references = [item for item in media if item.get("role") == "reference"]
    modalities = [str(item.get("modality")) for item in references]
    timeline = [item for item in media if item.get("role") == "timeline"]
    videos = [item for item in timeline if item.get("modality") == "video"]
    native_prefix = (len(timeline) == len(videos) == 1 and duration is not None
                     and videos[0].get("resolved_at", {}).get("value") == 0
                     and isinstance(videos[0].get("resolved_range"), list)
                     and len(videos[0]["resolved_range"]) == 2
                     and 0 < videos[0]["resolved_range"][1] - videos[0]["resolved_range"][0] < Fraction(duration) * FPS)
    from h3.generation import LIMITS
    # This is only the bounded two-owner geometry. Preparation subsequently
    # proves both measured AV trims and compilation validates the sealed plan.
    native_bridge = False
    if len(timeline) == len(videos) == 2:
        spans = []
        for item in videos:
            first = item.get("resolved_at", {}).get("value")
            selected = item.get("resolved_range")
            authored = item.get("range")
            if (selected is None and isinstance(authored, list) and len(authored) == 2
                    and all(isinstance(point, Mapping) and set(point) == {"frame"}
                            and type(point["frame"]) is int for point in authored)):
                # Frame-authored source ranges become measured in prepare;
                # native bridge admission still requires both sources at 24 fps.
                selected = [point["frame"] for point in authored]
            if (type(first) is not int or not isinstance(selected, list) or len(selected) != 2
                    or any(type(point) is not int for point in selected)
                    or selected[0] < 0 or selected[1] - selected[0] < 39
                    or any(edit.get("action", "generate") == "generate" and edit.get("strength", 1) > 0
                           for edit in item.get("edit", []))):
                break
            spans.append((first, first + selected[1] - selected[0]))
        if len(spans) == 2:
            left, right = sorted(spans)
            gap = right[0] - left[1]
            raw_frames = 78 + gap
            native_bridge = (left[0] == 0 and (duration is None or right[1] == Fraction(duration) * FPS) and gap > 0
                             and (raw_frames - 5) % 17 == 0
                             and raw_frames <= LIMITS["settings"]["limits"]["job_length_frames"]["value"]["max"])
    minimum = LIMITS["LoRA"]["limits"]["character_swap_references"]["value"]
    if (
        modalities.count("image") < minimum["image"]
        or (not native_prefix and not native_bridge and modalities.count("video") < minimum["video"])
    ):
        raise H3RequestError("character_swap_v1 references: lowering requires at least one video (<Video 1>) and one image (<Picture 1>); further references are allowed but untested")
    if (not native_prefix and len(timeline) == len(videos) == 1
            and has_preserved_video_prefix(media, duration, allow_unresolved=True)):
        # The typed form of the retired flag's conflict: a prefix continuation the
        # adapter cannot bound before preparation (an omitted or end-relative range).
        conflict = LIMITS["LoRA"]["conflicts"][0]
        raise H3RequestError(f"{conflict['features'][0]} and {conflict['features'][1]}: {conflict['reason']}; {conflict['fix']}")
    if any(item.get("modality") == "audio" for item in timeline) and not any(item.get("modality") == "video" for item in timeline):
        conflict = LIMITS["LoRA"]["conflicts"][2]
        raise H3RequestError(f"{conflict['features'][0]} and {conflict['features'][1]}: {conflict['reason']}; {conflict['fix']}")
    if any(item.get("modality") != "video" for item in timeline):
        conflict = LIMITS["LoRA"]["conflicts"][3]
        raise H3RequestError(f"{conflict['features'][0]} and {conflict['features'][1]}: {conflict['reason']}; {conflict['fix']}")
    if native_bridge:
        return
    if len(videos) > 1:
        conflict = LIMITS["LoRA"]["conflicts"][4]
        raise H3RequestError(f"{conflict['features'][0]} and {conflict['features'][1]}: {conflict['reason']}; {conflict['fix']}")
    if videos:
        source = videos[0]
        resolved_at = source.get("resolved_at")
        if not isinstance(resolved_at, Mapping) or resolved_at.get("value") != 0:
            raise H3RequestError("character_swap_v1 requires its timeline video at frame 0")
        if not isinstance(source.get("resolved_range"), list) or len(source["resolved_range"]) != 2:
            raise H3RequestError("character_swap_v1 requires a bounded timeline video range")
        edits = source.get("edit", [])
        if not native_prefix and (not isinstance(edits, list) or not any(
            isinstance(edit, Mapping) and edit.get("stream") == "video" for edit in edits
        )):
            raise H3RequestError("character_swap_v1 does not support the implicit continuation route; declare the timeline's video edit permissions")


def prefix_video_geometry(media: list[dict[str, Any]], duration: Any, *, allow_unresolved: bool = False) -> bool:
    """One video placed at frame zero, leaving a nonempty generated suffix.

    Timeline stills are additional exact owners inside the suffix, not a second
    source: they are placed by frame and never define the preserved prefix, so
    the relation stays a function of the one timeline video (Plan 157 LM-4).
    """
    timelines = [item for item in media if item.get("role") == "timeline"]
    sources = [item for item in timelines if item.get("modality") == "video"
               or (allow_unresolved and item.get("modality") is None)]
    if len(sources) != 1 or duration is None:
        return False
    if any(item.get("modality") != "image" for item in timelines if item is not sources[0]):
        return False
    source = sources[0]
    if source.get("resolved_at", {}).get("value") != 0:
        return False
    selected = source.get("resolved_range")
    if selected is None and "range" in source:
        try:
            selected = [resolve_time(point, clock=FPS, end=None, source=True, path="prefix.range")
                        for point in source["range"]]
        except H3RequestError:
            return allow_unresolved
    if selected is None:
        return allow_unresolved
    return (len(selected) == 2 and 0 <= selected[0] < selected[1]
            and selected[1] - selected[0] < Fraction(duration) * FPS)


def has_preserved_video_prefix(media: list[dict[str, Any]], duration: Any,
                               *, allow_unresolved: bool = False) -> bool:
    """Derive continuation from placement and video ownership, not a request switch."""
    return prefix_video_geometry(media, duration, allow_unresolved=allow_unresolved) and not any(
        edit.get("stream") == "video" and edit.get("action") == "generate" and edit.get("strength", 1) > 0
        for item in media if item.get("role") == "timeline" for edit in item.get("edit", ()))


def continuation_prefix_conflict(media: list[dict[str, Any]], continuation: bool, duration: Any = None) -> str | None:
    """Refuse generated video edits within a placed prefix.

    Unmeasured source ranges are checked again after preparation resolves them.
    """
    if not continuation:
        return None
    from h3.generation import LIMITS
    conflict = LIMITS["place"]["conflicts"][0]
    for index, item in enumerate(media):
        if item.get("role") != "timeline" or item.get("modality") != "video":
            continue
        selected = item.get("resolved_range")
        start = item.get("resolved_at", {}).get("value")
        if not isinstance(selected, list) or len(selected) != 2 or type(start) is not int or start != 0:
            continue
        end = start + selected[1] - selected[0]
        if duration is not None and end >= Fraction(duration) * FPS:
            continue
        for edit_index, edit in enumerate(item.get("edit", [])):
            interval = edit.get("resolved", {}).get("range")
            if (edit.get("stream") == "video" and edit.get("action") == "generate"
                    and edit.get("strength", 1) > 0
                    and isinstance(interval, list) and len(interval) == 2
                    and max(start, interval[0]) < min(end, interval[1])):
                label = f"media[{index}].edit[{edit_index}]"
                if item.get("id"):
                    label = f"{item['id']}.edit[{edit_index}] ({label})"
                return f"{label}: {conflict['reason']}; {conflict['fix']} (two jobs)"
    return None


def _identity_value(value: Mapping[str, Any]) -> dict[str, Any]:
    """Identity covers authored intent, not inspection or clock projections."""
    result = {key: val for key, val in value.items() if key not in {"profile", "output_count"}}
    # Preserve the pre-canvas v2 identity for requests using the historical
    # default. Non-default canvases are authored intent and remain digestible.
    from h3.generation import DEFAULT_SIZE
    if result.get("canvas") == {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}:
        result.pop("canvas")
    media = []
    for item in value["media"]:
        row = {key: val for key, val in item.items()
               if key not in {"inspection", "modality_inferred", "resolved_at", "resolved_range", "resolved_streams"}}
        if item.get("modality_inferred"):
            row.pop("modality", None)
            row.pop("use", None)
            if item.get("audio_inferred"):
                row.pop("audio", None)
        row.pop("audio_inferred", None)
        if "edit" in row:
            row["edit"] = [{key: val for key, val in edit.items() if key != "resolved"}
                           for edit in row["edit"]]
        media.append(row)
    result["media"] = media
    return result


def _validate_output_prefix(media: list[dict[str, Any]], duration: Any, *,
                            required: bool, allow_unresolved: bool = False) -> bool:
    """Return whether a prefix-only output still needs measurement."""
    if not required or has_preserved_video_prefix(media, duration):
        return False
    if allow_unresolved and has_preserved_video_prefix(media, duration, allow_unresolved=True):
        return True
    raise H3RequestError("output.lead_in is valid only for a continuation; generation output must declare size")


def _controls(raw: Any, occurrences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Authored per-reference values, keyed by input and component, never by port or position."""
    from providers.reference_contract import ReferenceContractError, normalize_authored_controls
    references = {item.get("id", item["occurrence_id"]): {"modality": item.get("modality"), "audio": item.get("audio")}
                  for item in occurrences if item["role"] == "reference" and item.get("use") != "replacement"}
    try:
        return normalize_authored_controls(raw, references)
    except ReferenceContractError as exc:
        raise H3RequestError(str(exc), field="controls",
                             fix="Author controls from a current provider preview, naming each input id and component") from exc


def normalize_v2(raw: Mapping[str, Any], *, asset_modalities: Mapping[str, str] | None = None) -> H3Request:
    if "_derived_pass_view" in raw:
        raise H3RequestError("derived pass view cannot be executed: rebuild it from the full request")
    _unknown(raw, {"version", "prompt", "duration", "media", "settings", "output", "controls"}, "request")
    if raw.get("version") != 2: raise H3RequestError("version must be 2")
    prompt = raw.get("prompt")
    if isinstance(prompt, list) and prompt and all(isinstance(segment, Mapping) for segment in prompt):
        segments = []
        for index, segment in enumerate(prompt):
            path = f"prompt[{index}]"
            _unknown(segment, {"during", "text"}, path)
            text = segment.get("text")
            if not isinstance(text, str) or not text.strip():
                raise H3RequestError(f"{path}.text must be a non-empty string")
            during, _ = _interval(segment.get("during"), f"{path}.during", FPS)
            # Keep authored expressions on the exact JSON wire clock until the
            # job's measured or explicit duration is settled in preparation.
            segments.append({"during": json_times(during), "text": text})
        prompt = segments
    elif not isinstance(prompt, str) or not prompt.strip():
        # Retain the existing error for malformed scalar/array inputs.
        raise H3RequestError("prompt must be a non-empty string")
    media_raw = raw.get("media")
    if not isinstance(media_raw, list): raise H3RequestError("media must be an array")
    from h3.generation import DEFAULT_SIZE, LIMITS
    output = _object(raw.get("output", {}), "output") or {}
    _unknown(output, {"size", "lead_in"}, "output")
    lead_in = DEFAULT_LEAD_IN
    if "lead_in" in output:
        lead_in = lead_in_mode(output["lead_in"], "output.lead_in")
    size = output.get("size", DEFAULT_SIZE)
    size_limits = LIMITS["settings"]["limits"]["canvas_dimension"]["value"]
    if (("size" in output and not isinstance(size, list))
            or not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(dimension) is not int for dimension in size)):
        raise H3RequestError("output.size must be exactly two JSON integers [width, height]")
    width, height = size
    if any(dimension < size_limits["min"] or dimension > size_limits["max"]
           or dimension % size_limits["multiple"] for dimension in (width, height)):
        raise H3RequestError(
            "output.size width and height must each be 32–16384 inclusive and divisible by 32"
        )
    duration_fraction = (
        None if raw.get("duration") is None else _fraction(raw["duration"], "duration")
    )
    if duration_fraction == 0: raise H3RequestError("duration must be > 0 when supplied")
    duration = None if duration_fraction is None else _time_value(duration_fraction)
    occurrences: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, raw_item in enumerate(media_raw):
        path = f"media[{index}]"
        item = _object(raw_item, path) or {}
        role = item.get("role")
        fields = {"id", "asset", "role", "modality", "at", "range", "edit", "audio", "hard", "for"}
        if role == "timeline":
            fields.add("hold")
        if role == "control":
            fields.update({"strength", "phase", "mask", "params"})
        _unknown(item, fields, path)
        if role not in _ROLES: raise H3RequestError(f"{path}.role must be timeline or reference")
        if "for" in item and role != "reference":
            raise H3RequestError(f"{path}.for is only valid for reference occurrences")
        if role == "control" and item.get("asset") is None:
            raise H3RequestError(f"{path}.asset control video is required; mask and params.source do not replace it")
        asset, inspected = _asset(item.get("asset"), f"{path}.asset", asset_modalities)
        modality = item.get("modality", inspected)
        if modality is not None and modality not in _MODALITIES: raise H3RequestError(f"{path}.modality must be image, video, or audio")
        if "hold" in item and (modality != "image" or item["hold"] not in ("chunk", "frame")):
            raise H3RequestError(f"{path}.hold must be chunk or frame and is only valid for timeline images")
        identifier = _nonblank(item["id"], f"{path}.id") if "id" in item else f"occurrence-{index + 1}"
        if identifier in ids: raise H3RequestError(f"{path}.occurrence_id {identifier!r} is duplicated")
        ids.add(identifier)
        if role == "control" and LIMITS["control"]["status"] == "unavailable":
            row = LIMITS["control"]
            params = _object(item.get("params", {}), f"{path}.params") or {}
            _unknown(params, {"type", "source"}, f"{path}.params")
            selected = (f"{path}.params.type {_nonblank(params['type'], f'{path}.params.type')!r}; "
                        if "type" in params else "")
            supported = ", ".join(sorted(row["types"])) or "none"
            # Refuse before a control mask/source can become a grant, asset,
            # provider selection or model patch. Candidate metadata is not proof.
            raise H3RequestError(
                f"{path}.role control is unavailable; {selected}supported control types: {supported}; "
                f"{row['reason']} Source: {row['source_ref']}. {row['fix']}",
                field=f"{path}.role", fix=row["fix"],
            )
        occurrence: dict[str, Any] = {"occurrence_id": f"occurrence-{index + 1}", "asset": asset, "role": role}
        if "hold" in item:
            occurrence["hold"] = item["hold"]
        if "id" in item: occurrence["id"] = identifier
        if modality is not None:
            occurrence["modality"] = modality
            authored_modality = item.get("modality") or (item["asset"].get("modality") if isinstance(item["asset"], Mapping) else None)
            if not authored_modality:
                occurrence["modality_inferred"] = True
        else: occurrence["inspection"] = "deferred"
        if role == "reference":
            if "for" in item:
                occurrence["for"] = _nonblank(item["for"], f"{path}.for")
            if any(key in item for key in ("at", "edit", "hard", "latent_pin")): raise H3RequestError(f"{path} reference entries cannot contain placement or edit fields")
            if "audio" in item:
                if modality != "video" or type(item["audio"]) is not bool: raise H3RequestError(f"{path}.audio is only valid for video references")
                occurrence["audio"] = item["audio"]
            elif modality == "video":
                occurrence["audio"] = True
                if occurrence.get("modality_inferred"): occurrence["audio_inferred"] = True
            if "range" in item:
                if modality not in {"video", "audio"}: raise H3RequestError(f"{path}.range is unsupported for {modality or 'unresolved'} references")
                clock = FPS if modality == "video" else Fraction(SAMPLE_RATE)
                occurrence["range"], occurrence["resolved_range"] = _interval(item["range"], f"{path}.range", clock)
        elif role == "guide":
            if any(key in item for key in ("edit", "hard", "audio")):
                raise H3RequestError(f"{path} guide entries cannot contain edit, hard or audio fields")
            if "at" not in item:
                raise H3RequestError(f"{path}.at is required for guide media")
            at = _time_expression(item["at"], f"{path}.at")
            at_frame = guide_frame(at, end=None, path=f"{path}.at")
            occurrence.update(at=at, resolved_at={"unit": "frames", "value": at_frame})
            if "range" in item:
                if modality not in {"video", "audio"}:
                    raise H3RequestError(f"{path}.range is unsupported for {modality or 'unresolved'} guides")
                clock = FPS if modality == "video" else Fraction(SAMPLE_RATE)
                occurrence["range"], occurrence["resolved_range"] = _interval(item["range"], f"{path}.range", clock)
        else:
            if modality == "image" and item.get("latent_pin"):
                raise H3RequestError(f"{path}.latent_pin is unsupported for timeline images")
            if "at" not in item: raise H3RequestError(f"{path}.at is required for timeline media")
            at, at_frame = _at(item["at"], f"{path}.at")
            occurrence.update({"at": at, "resolved_at": {"unit": "frames", "value": at_frame}, "hard": item.get("hard", False), "edit": []})
            if type(occurrence["hard"]) is not bool: raise H3RequestError(f"{path}.hard must be boolean")
            if "range" in item:
                if modality not in {"video", "audio"}:
                    raise H3RequestError(f"{path}.range is unsupported for {modality or 'unresolved'} timeline media")
                clock = FPS if modality == "video" else Fraction(SAMPLE_RATE)
                occurrence["range"], occurrence["resolved_range"] = _interval(item["range"], f"{path}.range", clock)
            edits = item.get("edit", [])
            if not isinstance(edits, list): raise H3RequestError(f"{path}.edit must be an array")
            for edit_index, raw_edit in enumerate(edits):
                edit_path = f"{path}.edit[{edit_index}]"
                edit = _object(raw_edit, edit_path) or {}
                _unknown(edit, {"stream", "during", "mask", "guides", "channels", "action", "keep", "strength", "seed"}, edit_path)
                stream = edit.get("stream")
                if stream not in {"video", "audio"}: raise H3RequestError(f"{edit_path}.stream must be video or audio")
                action = "preserve" if edit.get("keep") is True else edit.get("action", "generate")
                if action not in {"generate", "preserve"}: raise H3RequestError(f"{edit_path}.action must be generate or preserve")
                clock = FPS if stream == "video" else Fraction(SAMPLE_RATE)
                if "during" not in edit: raise H3RequestError(f"{edit_path}.during is required")
                during, resolved = _interval(edit["during"], f"{edit_path}.during", clock)
                normalized: dict[str, Any] = {"stream": stream, "during": during, "resolved": {"unit": "frames" if stream == "video" else "samples", "range": resolved}, "action": action}
                if stream == "video": normalized["mask"] = _mask(edit.get("mask", {"full_frame": True}), f"{edit_path}.mask", asset_modalities)
                if stream == "audio": normalized["channels"] = edit.get("channels", "all")
                if "guides" in edit:
                    guides = edit["guides"] if isinstance(edit["guides"], list) else [edit["guides"]]
                    normalized["guides"] = [_nonblank(guide, f"{edit_path}.guides[{i}]") for i, guide in enumerate(guides)]
                if "strength" in edit or "seed" in edit:
                    if action != "generate" or ("seed" in edit and stream != "video"):
                        raise H3RequestError(f"{edit_path} strength requires a generated edit and seed requires a generated video edit")
                    if "strength" in edit:
                        from h3.generation import LIMITS
                        lower, upper = LIMITS["edit"]["limits"][f"{stream}_grant_strength"]["value"]
                        label = "audio grant strength" if stream == "audio" else f"{edit_path}.strength"
                        strength = _number(edit["strength"], label, minimum=lower)
                        if strength > upper:
                            raise H3RequestError(f"{label} must be in the range {lower}..{upper}")
                        normalized["strength"] = strength
                    if "seed" in edit:
                        seed_min, seed_max = LIMITS["settings"]["limits"]["seed"]["value"]
                        if type(edit["seed"]) is not int or not seed_min <= edit["seed"] <= seed_max:
                            raise H3RequestError(f"{edit_path}.seed must be an unsigned 64-bit integer")
                        normalized["seed"] = edit["seed"]
                occurrence["edit"].append(normalized)
        occurrences.append(occurrence)
    by_id = {item.get("id", item["occurrence_id"]): item for item in occurrences}
    audio_uses: dict[str, set[str]] = {}
    for item in occurrences:
        if item["role"] != "timeline": continue
        for edit in item["edit"]:
            guides = edit.get("guides", [])
            fixed = edit["stream"] == "audio" and edit["action"] == "generate" and bool(guides)
            if fixed and len(guides) != 1:
                raise H3RequestError("replacement audio edit requires guides naming exactly one audio reference")
            for guide in guides:
                target = by_id.get(guide)
                if target is None: raise H3RequestError(f"guide {guide!r} is dangling")
                if target["role"] == "guide":
                    raise H3RequestError(f"edit.guides {guide!r} points to a timed guide, not a reference")
                if target["role"] != "reference": raise H3RequestError(f"guide {guide!r} points to timeline media, not a reference")
                if fixed and target.get("modality") != "audio":
                    raise H3RequestError(f"guide {guide!r} has modality {target.get('modality') or 'unresolved'}; audio edits support modalities: audio")
                if target.get("modality") == "audio":
                    audio_uses.setdefault(target["occurrence_id"], set()).add("replacement" if fixed else "conditioning")
                selected = target.get("resolved_range")
                if fixed and selected is not None and edit["resolved"]["range"] is not None:
                    first, last = edit["resolved"]["range"]
                    if selected[1] - selected[0] < last - first:
                        raise H3RequestError(f"replacement audio length must match or exceed the edited span: {guide!r} is shorter than {last - first} samples at {SAMPLE_RATE} Hz")
    for item in occurrences:
        if item["role"] == "reference" and item.get("modality") == "audio":
            uses = audio_uses.get(item["occurrence_id"], set())
            if len(uses) > 1:
                raise H3RequestError(f"{item['occurrence_id']} cannot be both conditioning and replacement audio")
            item["use"] = next(iter(uses), "conditioning")
    controls = _controls(raw.get("controls", []), occurrences) if "controls" in raw else []
    settings = _settings(raw.get("settings", {}))
    if duration_fraction is None:
        ends: list[Fraction] = []
        for item in occurrences:
            if item["role"] != "timeline":
                continue
            if item["resolved_at"]["value"] is None:
                raise H3RequestError(f"{item.get('id', item['occurrence_id'])}.at requires duration for an end-relative expression")
            start = Fraction(item["resolved_at"]["value"], int(FPS))
            resolved_range = item.get("resolved_range")
            if isinstance(resolved_range, list) and len(resolved_range) == 2:
                range_clock = SAMPLE_RATE if item.get("modality") == "audio" else int(FPS)
                span = Fraction(resolved_range[1] - resolved_range[0], range_clock)
            elif item.get("modality") == "image":
                span = Fraction(1, int(FPS))
            else:
                # The original stream, rather than a one-frame placeholder,
                # determines the canvas after measurement in preparation.
                ends = []
                break
            ends.append(start + span)
        if not ends and not any(item["role"] == "timeline" for item in occurrences):
            raise H3RequestError("duration is required for a wholly generative request")
        if ends:
            duration_fraction = max(ends)
            duration = _time_value(duration_fraction)
    if duration_fraction is not None:
        end_frame = _ticks(duration_fraction, FPS, "duration")
        if isinstance(prompt, list):
            for index, segment in enumerate(prompt):
                path = f"prompt[{index}].during"
                span = [resolve_time(t, clock=FPS, end=end_frame, path=f"{path}[{i}]")
                        for i, t in enumerate(segment["during"])]
                if span[1] <= span[0]:
                    raise H3RequestError(f"{path} must have end > start")
    pending_output_check = _validate_output_prefix(
        occurrences, duration, allow_unresolved=True,
        required="output" in raw and ("size" not in output or "lead_in" in output),
    )
    _validate_character_swap_media(settings, occurrences, duration=duration)
    prefix_conflict = continuation_prefix_conflict(
        occurrences, prefix_video_geometry(occurrences, duration), duration)
    if prefix_conflict:
        raise H3RequestError(prefix_conflict)
    reference_counts = {
        "Picture": sum(item["role"] == "reference" and item.get("modality") == "image" for item in occurrences),
        "Video": sum(item["role"] == "reference" and item.get("modality") == "video" for item in occurrences),
        "Audio": sum(item["role"] == "reference" and (item.get("modality") == "audio" or item.get("modality") == "video" and item.get("audio", True)) for item in occurrences),
    }
    prompt_texts = [segment["text"] for segment in prompt] if isinstance(prompt, list) else [prompt]
    for index, text in enumerate(prompt_texts):
        for kind, ordinal in re.findall(r"<(Picture|Video|Audio)\s+(\d+)>", text):
            if not 1 <= int(ordinal) <= reference_counts[kind] and any(item["role"] == "timeline" for item in occurrences):
                location = f"prompt[{index}].text: " if isinstance(prompt, list) else ""
                raise H3RequestError(f"{location}<{kind} {ordinal}> names no reference; placed items and guides have no prompt tags")
    value = {"version": 2, "prompt": prompt, "duration": duration, "media": occurrences, "settings": settings, "profile": PROFILE, "output_count": 1}
    value["canvas"] = {"width": width, "height": height}
    if controls:
        # Authored values join the request identity only when present, so an
        # uncontrolled request keeps its historical digest.
        value["controls"] = controls
    if lead_in != DEFAULT_LEAD_IN:
        value["output"] = {"lead_in": lead_in}
    encoded = json.dumps(json_times(_identity_value(value)), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return H3Request(value=value, digest=hashlib.sha256(encoded).hexdigest(),
                     _pending_output_check=pending_output_check)


def read_prepared_request(raw: Mapping[str, Any], expected_digest: Any, *, require_normalized_v2: bool = False) -> H3Request:
    if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest): raise H3RequestError("prepared request digest is missing or malformed")
    if raw.get("version") == 2 and "continuation" in raw:
        raise H3RequestError("request contains unsupported field(s): continuation")
    if raw.get("version") == 2 and raw.get("profile") == PROFILE and raw.get("output_count") == 1:
        encoded = json.dumps(json_times(raw if "model_tags" in raw else _identity_value(raw)), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request = H3Request(value=_read_times(raw), digest=hashlib.sha256(encoded).hexdigest())
    else:
        request = normalize_v2(raw) if raw.get("version") == 2 else H3Request(value=dict(raw), digest=expected_digest)
    if request.digest != expected_digest: raise H3RequestError("prepared request digest does not match its normalized request")
    if request.value.get("version") == 2:
        effective_settings(request)
    if require_normalized_v2 and request.value.get("version") != 2: raise H3RequestError("prepared v2 request is missing normalized derived fields")
    return request


def verify_historical_request(raw: Mapping[str, Any], expected_digest: Any) -> str:
    """Verify sealed pre-SR1 request bytes for readback without admitting them.

    Hashes every saved field exactly as stored and returns only the verified
    digest: never an H3Request or normalized value, so historical readback
    cannot feed preparation, compilation, or generation. The retired
    ``continuation`` field is hashed as saved, never interpreted or stripped.
    The input mapping is not mutated.
    """
    if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise H3RequestError("historical request digest is missing or malformed")
    if (not isinstance(raw, Mapping) or raw.get("version") != 2
            or raw.get("profile") != PROFILE or raw.get("output_count") != 1
            or "model_tags" not in raw):
        raise H3RequestError("request is not a sealed historical v2 request")
    tags = raw["model_tags"]
    media = raw.get("media")
    if not isinstance(tags, Mapping) or not isinstance(media, list):
        raise H3RequestError("sealed historical request model tags are malformed")
    for item in media:
        if not isinstance(item, Mapping) or "model_tag" not in item:
            raise H3RequestError("sealed historical request media is missing its model tag")
        if tags.get(item.get("id", item.get("occurrence_id"))) != item["model_tag"]:
            raise H3RequestError("sealed historical request model tags do not match media model tags")
    encoded = json.dumps(json_times(raw), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    if digest != expected_digest:
        raise H3RequestError("historical request digest does not match its sealed bytes")
    return digest


def timeline_image_limit_error(value: Mapping[str, Any]) -> str | None:
    for item in value["media"]:
        if item.get("role") != "timeline" or item.get("modality") != "image":
            continue
        if item.get("edit") or item.get("hard") or item.get("latent_pin"):
            return "timeline image lowering does not support explicit edits, anchors or continuation"
        if item.get("hold", "chunk") not in ("chunk", "frame"):
            return "timeline image hold must be chunk or frame"
        duration = value.get("duration")
        if duration is None:
            return "timeline image frame requires a resolved delivered duration"
        delivered = int(Fraction(duration) * FPS)
        try:
            frame = resolve_time(item["at"], clock=FPS, end=delivered,
                                 path=f"{item.get('id', item['occurrence_id'])}.at", point=True)
        except H3RequestError as exc:
            return f"timeline image frame must be inside the delivered canvas [0,{delivered}): {exc}"
        if not 0 <= frame < delivered:
            return f"timeline image frame must be inside the delivered canvas [0,{delivered})"
    return None



__all__ = ["PROFILE", "SAMPLE_RATE", "FPS", "normalize_v2", "read_prepared_request", "verify_historical_request"]
