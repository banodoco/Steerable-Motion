"""CPU intent view, including the fenced ordered-v1 planner dependencies.

Lead #7253564917 retains ordered v1 until Plan 107 supplies v2 ordering.

The typed input below is an adapter to that validation path, not another JSON
request grammar. It describes intent and ordered dependencies, never GPU proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Mapping, NoReturn

from h3.generation import DEFAULT_SIZE
from .request import H3Request, H3RequestError, _nonblank
from .request_v2 import FPS, SAMPLE_RATE, _fraction, _interval, json_times


class H3SpecError(H3RequestError):
    """G21 envelope, also catchable by existing H3 request callers."""


def _fail(code: str, message: str, path: str, fix: str) -> NoReturn:
    raise H3SpecError(message, code=f"h3.spec.{code}", field=path, fix=fix)


@dataclass(frozen=True)
class Source:
    asset: str
    range: tuple[Fraction, Fraction]
    occurrence_id: str | None = field(default=None, compare=False)
    name: str = field(default="__source__", compare=False)
    modality: str = field(default="video", compare=False)


@dataclass(frozen=True)
class Reference:
    name: str
    asset: str
    modality: str = "image"
    range: tuple[Fraction, Fraction] | None = None
    audio: bool | None = None
    use: str | None = None
    occurrence_id: str | None = field(default=None, compare=False)
    authored_id: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Region:
    name: str
    mask_asset: str | None = None
    box: tuple[float, float, float, float] | None = None
    canvas: tuple[int, int] | None = None
    threshold: int | None = None


@dataclass(frozen=True)
class Operation:
    op: str
    during: tuple[Fraction, Fraction]
    region: str | None = None  # None selects the full frame.
    refs: tuple[str, ...] = ()
    stream: str = "video"
    strength: float = 1.0
    seed: int | None = None
    replacement_asset: str | None = None  # audio regeneration: replacement clip media
    replacement_range: tuple[Fraction, Fraction] | None = None  # seconds window inside the clip


@dataclass(frozen=True)
class SamplingPass:
    operation: Operation
    reads: str  # source, previous_verified_output, or none
    preserves: tuple[Operation, ...]  # always constraints on original_source
    preserve_reads: str = "original_source"


@dataclass(frozen=True)
class H3Spec:
    prompt: str
    duration: Fraction
    source: Source | None = None
    refs: tuple[Reference, ...] = ()
    regions: tuple[Region, ...] = ()
    ops: tuple[Operation, ...] = ()
    settings: Mapping[str, Any] = field(default_factory=dict)
    allow_v2_audio_regeneration: bool = field(default=False, compare=False, repr=False)

    @property
    def capabilities(self) -> dict[str, dict[str, Any]]:
        return {
            op: {"available": False, "reason": "Requires recorded GPU proof"}
            for op in ("generate", "extend", "regenerate", "preserve")
        }

    def sampling_passes(self) -> tuple[SamplingPass, ...]:
        """Planning dependencies only; later editable pixels win after verification."""
        spec = normalize_spec(self)
        constraints = tuple(op for op in spec.ops if op.op == "preserve")
        result: list[SamplingPass] = []
        for op in spec.ops:
            if op.op == "preserve":
                continue
            reads = "previous_verified_output" if result else ("source" if spec.source else "none")
            result.append(SamplingPass(op, reads, constraints))
        return tuple(result)


def _names(items: tuple, path: str) -> dict:
    result = {}
    for index, item in enumerate(items):
        name = _nonblank(item.name, f"{path}[{index}].name")
        if name != item.name:
            _fail(
                "invalid_name",
                "Names cannot contain surrounding whitespace",
                path,
                "Trim the name and its uses",
            )
        if name in result:
            _fail("duplicate_name", f"Duplicate name {name!r}", path, "Use distinct names")
        result[name] = item
    return result


def _mask(region: Region, path: str) -> dict[str, Any]:
    if (region.mask_asset is None) == (region.box is None):
        _fail(
            "region",
            "A static region needs exactly one mask file or box",
            path,
            "Supply mask_asset or box [x, y, width, height]",
        )
    if region.mask_asset is not None:
        if region.canvas is not None:
            _fail("region", "canvas is only valid on a box", path, "Remove canvas from the image mask")
        value = {"asset": _nonblank(region.mask_asset, f"{path}.mask_asset")}
        if region.threshold is not None:
            value["threshold"] = region.threshold
        from .request_v2 import _mask as normalize_mask
        normalized = normalize_mask(value, path, None)
        return {key: normalized[key] for key in ("asset", "threshold") if key in normalized}
    if region.threshold is not None:
        _fail("region", "threshold is only valid on an image mask", path, "Remove threshold from the box")
    box = region.box
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        _fail("region", "box must be [x, y, width, height]", path, "Supply four pixel coordinates")
    # The existing mask normalizer checks numeric finiteness; positivity is a
    # permission constraint (a zero or negative box cannot authorize pixels).
    from .request_v2 import _mask as normalize_mask

    if region.canvas is not None and (not isinstance(region.canvas, (tuple, list)) or len(region.canvas) != 2 or any(type(n) is not int or n <= 0 for n in region.canvas)):
        _fail("region", "canvas must contain two positive integers", path, "Correct the authored canvas")
    mask = normalize_mask({"rectangle": list(box), **({"canvas": list(region.canvas)} if region.canvas is not None else {})}, path, None)
    x, y, width, height = mask["rectangle"]
    canvas_w, canvas_h = mask.get("canvas", DEFAULT_SIZE)
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > canvas_w or y + height > canvas_h:
        _fail(
            "region",
            "box needs nonnegative origin and positive size",
            path,
            "Correct the box coordinates",
        )
    return {"rectangle": mask["rectangle"], **({"canvas": mask["canvas"]} if "canvas" in mask else {})}


def _overlap(a: Operation, b: Operation, regions: Mapping[str, Region]) -> bool:
    if a.stream != b.stream and "av" not in (a.stream, b.stream):
        return False
    if max(a.during[0], b.during[0]) >= min(a.during[1], b.during[1]):
        return False
    if a.region is None or b.region is None or a.region == b.region:
        return True
    left, right = regions[a.region], regions[b.region]
    if left.box is not None and right.box is not None:
        x, y, w, h = left.box
        xx, yy, ww, hh = right.box
        lw, lh = left.canvas or DEFAULT_SIZE
        rw, rh = right.canvas or DEFAULT_SIZE
        x, y, w, h = x / lw, y / lh, w / lw, h / lh
        xx, yy, ww, hh = xx / rw, yy / rh, ww / rw, hh / rh
        return max(x, xx) < min(x + w, xx + ww) and max(y, yy) < min(y + h, yy + hh)
    # No pixel inspection in normalization: distinct files are not proof of
    # disjointness. Refuse ambiguous edit/preserve permission combinations.
    _fail(
        "conflicting_permissions",
        "Mask-file permissions cannot be proven disjoint",
        "ops",
        "Use disjoint time intervals or explicit disjoint boxes",
    )


def _normalize_spec(
    spec: H3Spec, modalities: Mapping[str, str] | None,
    *, request_document: dict[str, Any] | None = None,
) -> H3Spec:
    if not isinstance(spec, H3Spec):
        _fail(
            "input",
            "Canonical input must be a typed H3Spec",
            "spec",
            "Import a v1/v2 request or construct H3Spec",
        )
    if spec.source is not None and not isinstance(spec.source, Source):
        _fail(
            "source_count", "At most one source is supported", "source", "Supply one Source or None"
        )
    spec = replace(spec, duration=_fraction(spec.duration, "duration"))
    if spec.source is not None:
        source_range, _ = _interval(spec.source.range, "source.range", FPS)
        normalized_range = (Fraction(source_range[0]), Fraction(source_range[1]))
        spec = replace(spec, source=replace(spec.source, range=normalized_range))
    refs = _names(spec.refs, "refs")
    regions = _names(spec.regions, "regions")
    masks = {name: _mask(region, f"regions.{name}") for name, region in regions.items()}
    for name, region in regions.items():
        if (
            region.mask_asset is not None
            and modalities is not None
            and modalities.get(region.mask_asset) not in (None, "image")
        ):
            _fail(
                "unsupported_region",
                "Only static image mask files are supported",
                f"regions.{name}",
                "Supply an image mask or box",
            )
    edits = []
    replacements: list[dict[str, Any]] = []
    ops = []
    for index, op in enumerate(spec.ops):
        path = f"ops[{index}]"
        if (
            not isinstance(op, Operation)
            or not isinstance(op.op, str)
            or op.op not in {"generate", "extend", "regenerate", "preserve"}
        ):
            _fail(
                "unsupported_op",
                "Unsupported operation",
                path,
                "Use generate, extend, regenerate, or preserve",
            )
        if isinstance(op.strength, bool) or not isinstance(op.strength, (int, float)) or not 0 <= op.strength <= 1:
            _fail("unsupported_control", "Strength must be a finite number in 0..1", f"{path}.strength",
                  "Supply a supported native spatial strength")
        if op.seed is not None and (type(op.seed) is not int or not 0 <= op.seed <= 2**64 - 1):
            _fail("unsupported_control", "Seed must be an unsigned 64-bit integer", f"{path}.seed",
                  "Supply an integer from 0 to 2**64-1")
        if op.op != "regenerate" and (op.strength != 1 or op.seed is not None):
            _fail("unsupported_control", "Strength and seed apply to video regeneration only", path,
                  "Remove per-operation controls from generation, extension and preservation")
        if op.stream not in {"video", "audio", "av"}:
            _fail(
                "unsupported_op", "Unsupported stream", f"{path}.stream", "Use video, audio, or av"
            )
        clock = Fraction(SAMPLE_RATE) if spec.allow_v2_audio_regeneration and op.stream == "audio" else FPS
        during, _ = _interval(op.during, f"{path}.during", clock)
        normalized_during = (Fraction(during[0]), Fraction(during[1]))
        op = replace(op, during=normalized_during)
        if op.region is not None and op.region not in regions:
            _fail(
                "dangling_region",
                f"Unknown region {op.region!r}",
                f"{path}.region",
                "Declare the named static region",
            )
        if any(name not in refs for name in op.refs):
            _fail(
                "dangling_reference",
                "Unknown reference name",
                f"{path}.refs",
                "Declare every referenced name in refs",
            )
        if during[1] > spec.duration:
            _fail(
                "window",
                "Operation ends after duration",
                f"{path}.during",
                "Keep operations inside the output interval",
            )
        if op.op in {"generate", "extend"}:
            if op.refs and op.refs != tuple(refs):
                _fail(
                    "unsupported_reference",
                    "Generation/extension uses the global reference order",
                    f"{path}.refs",
                    "Omit refs or use every reference in declaration order",
                )
            expected = (
                (0, spec.duration)
                if spec.source is None
                else (spec.source.range[1] - spec.source.range[0], spec.duration)
            )
            if op.region is not None or op.stream != "av" or tuple(during) != expected:
                _fail(
                    "unsupported_op",
                    "Generation/extension must cover the full audiovisual window",
                    path,
                    "Use one full-frame av operation over the generated interval",
                )
        elif spec.source is None:
            _fail("source", "Source-backed operation needs a source", path, "Supply one source")
        elif during[1] > spec.source.range[1] - spec.source.range[0]:
            _fail(
                "window",
                "Region resolution beyond the source is unsupported",
                path,
                "Keep source edits and preservation inside the source window",
            )
        if (
            op.op == "generate"
            and spec.source is not None
            or op.op == "extend"
            and spec.source is None
        ):
            _fail(
                "source",
                "Operation has incompatible source permissions",
                path,
                "Use generate without a source; extend with a source",
            )
        supported_audio = op.stream == "audio" and (
            op.replacement_asset is not None
            or spec.allow_v2_audio_regeneration
            or (bool(op.refs) and all(refs[name].use == "replacement" for name in op.refs))
        )
        if op.op == "regenerate" and op.stream != "video" and not supported_audio:
            _fail(
                "unsupported_op",
                "Only video regeneration is supported",
                path,
                "Use a video regeneration operation",
            )
        if op.op == "preserve" and op.refs:
            _fail(
                "unsupported_reference",
                "Preservation has no conditioning references",
                f"{path}.refs",
                "Remove refs from the preservation constraint",
            )
        if op.replacement_asset is not None and modalities and modalities.get(op.replacement_asset) not in (None, "audio"):
            _fail(
                "unsupported_reference",
                "Replacement audio must be an audio asset",
                f"{path}.replacement",
                "Supply an audio reference",
            )
        if op.stream != "video" and op.region is not None:
            _fail(
                "unsupported_region",
                "Spatial regions apply to video only",
                path,
                "Remove the region from audio/av permissions",
            )
        ops.append(op)
        if op.op in {"regenerate", "preserve"}:
            for stream in ("video", "audio") if op.stream == "av" else (op.stream,):
                edit: dict[str, Any] = {
                    "stream": stream,
                    "during": list(during),
                    "action": "preserve" if op.op == "preserve" else "generate",
                }
                if stream == "video":
                    edit["mask"] = masks[op.region] if op.region else {"full_frame": True}
                if op.op == "regenerate" and stream == "audio" and op.replacement_asset is not None:
                    # Replacement audio becomes a named audio reference that the edit guides.
                    name = f"replacement-{len(replacements) + 1}"
                    replacements.append({"id": name, "asset": op.replacement_asset, "role": "reference",
                                         "modality": "audio", "range": list(op.replacement_range)})
                    edit["guides"] = [name]
                elif op.op == "regenerate":
                    edit["guides"] = [refs[name].authored_id or name for name in op.refs]
                    if op.strength != 1:
                        edit["strength"] = op.strength
                    if op.seed is not None:
                        edit["seed"] = op.seed
                edits.append(edit)
    if spec.source is not None and spec.source.modality == "image":
        expected_ops = [Operation("regenerate", (Fraction(1, 24), spec.duration),
                              refs=tuple(ref.name for ref in refs.values() if ref.use != "replacement"), stream="video"),
                    Operation("regenerate", (Fraction(0), spec.duration), stream="audio")]
        if spec.source.range != (0, spec.duration) or ops != expected_ops:
            _fail("unsupported_source", "timeline image requires its joint implicit video and audio grants",
                  "ops", "Use the frame-zero timeline image without explicit edits")
    generators = [op for op in ops if op.op in {"generate", "extend"}]
    if generators and (len(generators) != 1 or any(op.op == "regenerate" for op in ops)):
        _fail(
            "unsupported_op",
            "This combination needs multiple generation windows",
            "ops",
            "Use standalone generation/extension or ordered source edits",
        )
    if spec.source is None and (len(ops) != 1 or not generators):
        _fail(
            "source",
            "Source-free input requires one generate operation",
            "ops",
            "Declare one full-window av generate operation",
        )
    if (
        spec.source is not None
        and not generators
        and spec.duration > spec.source.range[1] - spec.source.range[0]
    ):
        _fail(
            "window",
            "Output extends beyond the source without extension permissions",
            "duration",
            "Use an explicit extend operation",
        )
    from h3.generation import LIMITS
    conditioning = [ref for ref in refs.values() if ref.use != "replacement"]
    slot_limits = LIMITS["reference"]["limits"]["builder_slots"]["value"]
    for modality, limit in slot_limits.items():
        if sum(ref.modality == modality for ref in conditioning) > limit:
            _fail("unsupported_reference", f"builder slots: at most {limit} {modality} references", "refs", "Reduce references for this modality")
    file_limit = LIMITS["reference"]["limits"]["conditioning_files"]["value"]
    if len(conditioning) > file_limit:
        _fail("unsupported_reference", f"conditioning files: at most {file_limit} references", "refs", "Reduce the number of conditioning occurrences")
    for index, op in enumerate(ops):
        for other in ops[index + 1 :]:
            if (op.op == "preserve") != (other.op == "preserve") and _overlap(op, other, regions):
                _fail(
                    "conflicting_permissions",
                    "Edit and preserve permissions overlap",
                    "ops",
                    "Make explicit preservation disjoint from editable pixels and intervals",
                )
    from h3.generation import generation_timing

    generation_timing(spec.duration)  # Existing single-window bound; no splitting.
    media = [
        {"id": ref.authored_id or name, "asset": ref.asset, "role": "reference", "modality": ref.modality,
         **({"range": list(ref.range)} if ref.range is not None else {}),
         **({"audio": ref.audio} if ref.audio is not None else {})}
        for name, ref in refs.items()
    ]
    media.extend(replacements)
    if spec.source is not None:
        media.insert(
            0,
            {
                "id": spec.source.name,
                "asset": spec.source.asset,
                "role": "timeline",
                "modality": spec.source.modality,
                "at": {"frame": 0},
                **({} if spec.source.modality == "image" else {"range": list(spec.source.range), "edit": edits}),
            },
        )
    positions = {ref.authored_id or ref.name: ref.occurrence_id for ref in refs.values()}
    if spec.source is not None:
        positions[spec.source.name] = spec.source.occurrence_id
    if all(positions.get(item["id"]) for item in media):
        media.sort(key=lambda item: int(positions[item["id"]].rsplit("-", 1)[1]))
    from .request import normalize_request

    document = {
        "version": 2,
        "prompt": spec.prompt,
        "duration": spec.duration,
        "media": media,
        "settings": dict(spec.settings),
    }
    request = normalize_request(document, asset_modalities=modalities)
    if request_document is not None:
        request_document.update(json_times(document))
    result = _from_v2(request, extension=bool(generators and generators[0].op == "extend"))
    return replace(result, prompt=spec.prompt, refs=spec.refs if spec.allow_v2_audio_regeneration else result.refs,
                   allow_v2_audio_regeneration=spec.allow_v2_audio_regeneration)  # v1's prompt bytes remain significant.


def normalize_spec(spec: H3Spec, *, asset_modalities: Mapping[str, str] | None = None) -> H3Spec:
    """Validate typed intent by lowering through the existing v2 normalizer."""
    try:
        return _normalize_spec(spec, asset_modalities)
    except H3SpecError:
        raise
    except (H3RequestError, ValueError, TypeError, AttributeError, KeyError) as exc:
        _fail(
            "invalid",
            str(exc),
            "spec",
            "Correct the declared fields using the v1/v2 request contract",
        )


def sampling_request_document(
    request: H3Request, index: int, *, previous_verified_output: bool = False,
) -> dict[str, Any]:
    """Lower one canonical pass through the existing public v2 normalizer.

    The parent request keeps its identity. Each derived request owns its normal
    digest and carries every original preservation constraint. Later inputs are
    already composed output timelines, so their source window starts at zero.
    """
    spec = canonical_spec(request)
    if spec.source is not None and spec.source.modality == "image":
        _fail("unsupported_op", "timeline image grants are atomic and cannot be split into derived passes",
              "ops", "Plan the complete timeline image request")
    sampling_pass = spec.sampling_passes()[index]
    source = spec.source
    if previous_verified_output and source is not None:
        source = replace(source, range=(Fraction(0), spec.duration))
    document: dict[str, Any] = {}
    _normalize_spec(
        replace(spec, source=source, ops=(sampling_pass.operation, *sampling_pass.preserves)),
        None, request_document=document,
    )
    canvas = request.value.get("canvas")
    if canvas is not None and (canvas["width"], canvas["height"]) != DEFAULT_SIZE:
        document.setdefault("output", {})["size"] = [canvas["width"], canvas["height"]]
    selected = set(sampling_pass.operation.refs) if sampling_pass.operation.stream == "audio" else set()
    if any(ref.use == "replacement" and ref.name not in selected for ref in spec.refs):
        document["_derived_pass_view"] = "contains unselected replacement audio; rebuild from the full request"
    return document


def sampling_request(request: H3Request, index: int, *, previous_verified_output: bool = False) -> H3Request:
    """Build an internal pass while preserving the parent's classified occurrences."""
    import hashlib
    import json

    from .request import normalize_request
    from .request_v2 import _identity_value

    document = sampling_request_document(request, index, previous_verified_output=previous_verified_output)
    if request.value.get("version") != 2:
        return normalize_request(document)
    document.pop("_derived_pass_view", None)
    derived = normalize_request(document)
    parent = {item["occurrence_id"]: item for item in request.value["media"]}
    for item in derived.value["media"]:
        original = parent[item["occurrence_id"]]
        if original.get("use") is not None:
            inferred = item.get("use")
            # An unselected replacement is expected to appear as conditioning in
            # the isolated raw document; selected contradictory guides are not.
            selected = any(item.get("id", item["occurrence_id"]) in edit.get("guides", [])
                           for row in derived.value["media"] for edit in row.get("edit", []))
            if selected and inferred != original["use"]:
                _fail("unsupported_reference", "Derived pass conflicts with the original audio use", "media", "Rebuild from the full request")
            item["use"] = original["use"]
    encoded = json.dumps(json_times(_identity_value(derived.value)), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return H3Request(value=derived.value, digest=hashlib.sha256(encoded).hexdigest())


def _region(mask: Mapping, regions: list[Region]) -> str | None:
    if mask.get("full_frame") is True and set(mask) <= {"full_frame", "polarity"}:
        return None
    if set(mask) - {"asset", "rectangle", "polarity", "edge", "canvas", "threshold"} or mask.get("edge", {}) not in (
        {},
        {"dilate": 0, "feather": 0},
    ):
        _fail(
            "unsupported_region",
            "Only static mask files and boxes are representable",
            "regions",
            "Remove tracking, polygons, ranges, and edge transforms",
        )
    candidate = Region(
        "",
        mask_asset=mask.get("asset"),
        box=tuple(mask["rectangle"]) if "rectangle" in mask else None,
        canvas=tuple(mask["canvas"]) if "canvas" in mask else None,
        threshold=mask.get("threshold"),
    )
    for region in regions:
        if replace(region, name="") == candidate:
            return region.name
    name = f"region-{len(regions) + 1}"
    regions.append(replace(candidate, name=name))
    return name


def _from_v2(request: H3Request, *, extension: bool | None = None) -> H3Spec:
    value = request.value
    from .request_v2 import timeline_image_limit_error
    still_error = timeline_image_limit_error(value)
    if still_error:
        _fail("unsupported_source", still_error, "media", "Use a frame-zero timeline image without explicit controls")
    timelines = [item for item in value["media"] if item["role"] == "timeline"]
    if len(timelines) > 1:
        _fail("source_count", "At most one source is supported", "media", "Use one timeline source")
    refs: list[Reference] = []
    names = {}
    for item in value["media"]:
        if item["role"] != "reference":
            continue
        name = f"ref-{len(refs) + 1}"
        authored_id = item.get("id", item["occurrence_id"])
        names[authored_id] = name
        refs.append(Reference(name, item["asset"], item.get("modality", "image"),
                              (_fraction(item["range"][0], "media.range"),
                               _fraction(item["range"][1], "media.range")) if "range" in item else None,
                              item.get("audio"), item.get("use"), item["occurrence_id"], authored_id))
    source = None
    ops: list[Operation] = []
    regions: list[Region] = []
    if timelines:
        item = timelines[0]
        is_still = item.get("modality") == "image" and item["resolved_at"]["value"] == 0
        if (
            not is_still and (item.get("modality") != "video"
            or item["resolved_at"]["value"] != 0
            or "range" not in item
            or item.get("hard")
            or "latent_pin" in item)
        ):
            _fail(
                "unsupported_source",
                "Source must be a bounded video at frame zero",
                "media",
                "Use one bounded video without hard anchors",
            )
        source_range: tuple[Fraction, Fraction] = (
            (Fraction(0), _fraction(value["duration"], "duration"))
            if is_still
            else (
                _fraction(item["range"][0], "media.range"),
                _fraction(item["range"][1], "media.range"),
            )
        )
        source = Source(
            item["asset"], source_range, item["occurrence_id"],
            item.get("id", item["occurrence_id"]), "image" if is_still else "video",
        )
        if is_still:
            duration = _fraction(value["duration"], "duration")
            ops.extend([
                Operation(
                    "regenerate", (Fraction(1, 24), duration),
                    refs=tuple(ref.name for ref in refs if ref.use != "replacement"),
                    stream="video",
                ),
                Operation("regenerate", (Fraction(0), duration), stream="audio"),
            ])
        for edit in item["edit"]:
            if (
                set(edit) - {"stream", "during", "resolved", "action", "mask", "guides", "channels", "strength", "seed"}
                or edit.get("channels", "all") != "all"
            ):
                _fail(
                    "unsupported_op",
                    "Dialogue and audio edits for individual channels are unavailable",
                    "media.edit",
                    "Use video edits or whole-stream preservation",
                )
            region = _region(edit["mask"], regions) if edit["stream"] == "video" else None
            default_guides = (tuple(ref.authored_id for ref in refs if ref.use != "replacement")
                              if edit["action"] != "preserve" and edit["stream"] == "video" else ())
            guides = tuple(names[name] for name in edit.get("guides", default_guides))
            ops.append(
                Operation(
                    "preserve" if edit["action"] == "preserve" else "regenerate",
                    (_fraction(edit["during"][0], "media.edit.during"),
                     _fraction(edit["during"][1], "media.edit.during")),
                    region,
                    guides,
                    edit["stream"],
                    edit.get("strength", 1.0),
                    edit.get("seed"),
                )
            )
    if source is None:
        ops = [
            Operation("generate", (Fraction(0), _fraction(value["duration"], "duration")), refs=tuple(names.values()), stream="av")
        ]
    elif (extension if extension is not None else (
            source.modality == "video" and source.range[1] - source.range[0] < _fraction(value["duration"], "duration")
            and all(op.op == "preserve" for op in ops))):
        if any(op.op != "preserve" for op in ops):
            _fail(
                "unsupported_op",
                "Extension cannot contain source regeneration",
                "media.edit",
                "Use standalone extension",
            )
        ops.append(
            Operation(
                "extend",
                (source.range[1] - source.range[0], _fraction(value["duration"], "duration")),
                refs=tuple(names.values()),
                stream="av",
            )
        )
    return H3Spec(
        value["prompt"],
        _fraction(value["duration"], "duration"),
        source,
        tuple(refs),
        tuple(regions),
        tuple(ops),
        value["settings"],
        allow_v2_audio_regeneration=True,
    )


def canonical_spec(
    request: H3Request, *, asset_modalities: Mapping[str, str] | None = None
) -> H3Spec:
    """Import normalized legacy intent; never replace its schema or digest."""
    try:
        if request.value.get("version") == 2:
            return normalize_spec(_from_v2(request), asset_modalities=asset_modalities)
        value = request.value
        if value.get("version") != 1:
            _fail(
                "version", "Unsupported request version", "version", "Normalize a v1 or v2 request"
            )
        source = (
            Source(value["source"]["asset"], tuple(value["source"]["range"]))
            if value["source"]
            else None
        )
        refs: list[Reference] = []
        for ref in value["references"]:
            if ref["purpose"] != "appearance":
                _fail(
                    "unsupported_reference",
                    "Only appearance image references are equivalent",
                    "references",
                    "Use untimed appearance references",
                )
            refs.append(Reference(f"ref-{len(refs) + 1}", ref["asset"]))
        regions: list[Region] = []
        ops: list[Operation] = []
        for stream in ("video", "audio"):
            for change in value["changes"][stream]:
                if set(change) - ({"during", "action", "area", "mask_asset"} if stream == "video"
                                  else {"during", "action"}):
                    _fail(
                        "unsupported_op",
                        "These v1 edit fields are unavailable; rewrite the request as request v2",
                        "changes",
                        "Use static video permissions or whole-stream preservation",
                    )
                area = change.get("area", {})
                mask = {"asset" if key == "mask_asset" else key: val for key, val in area.items()}
                if "mask_asset" in change:
                    mask = {"asset": change["mask_asset"]}
                region = _region(mask, regions) if stream == "video" else None
                ops.append(
                    Operation(
                        "preserve" if change["action"] == "preserve" else "regenerate",
                        (Fraction(change["during"][0]), Fraction(change["during"][1])),
                        region,
                        tuple(ref.name for ref in refs) if change["action"] != "preserve" else (),
                        stream,
                    )
                )
        duration = value["output"].get("duration")
        if duration is None:
            from h3.masks import _bounded_duration

            duration = _bounded_duration(request)
        if value["operation"] == "generate":
            ops = [
                Operation(
                    "generate", (Fraction(0), _fraction(duration, "output.duration")),
                    refs=tuple(ref.name for ref in refs), stream="av"
                )
            ]
        elif value["operation"] == "continue":
            if source is None:
                _fail("source_count", "Continuation requires a source", "source", "Supply a bounded source")
            start = source.range[1] - source.range[0]
            edits = [op for op in ops if op.op != "preserve"]
            if (
                len(edits) != 2
                or {op.stream for op in edits} != {"video", "audio"}
                or any(op.region or op.during != (start, duration) for op in edits)
            ):
                _fail(
                    "unsupported_op",
                    "Continuation must generate one audiovisual suffix",
                    "changes",
                    "Use matching full-frame video/audio suffix permissions",
                )
            ops = [op for op in ops if op.op == "preserve"] + [
                Operation(
                    "extend", (start, duration), refs=tuple(ref.name for ref in refs), stream="av"
                )
            ]
        from .request_v2 import v1_native_settings

        settings = v1_native_settings(value["overrides"])
        if value["operation"] == "edit":
            settings = {
                "model": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "seed": 0,
                **settings,
            }
        return normalize_spec(
            H3Spec(
                value["content"]["prompt"],
                duration,
                source,
                tuple(refs),
                tuple(regions),
                tuple(ops),
                settings,
            ),
            asset_modalities=asset_modalities,
        )
    except H3SpecError:
        raise
    except (H3RequestError, ValueError, TypeError, KeyError) as exc:
        _fail(
            "invalid",
            str(exc),
            "request",
            "Use a bounded request in the static single-window subset",
        )
