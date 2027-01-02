"""Dependency-free reproduction of the pinned RAMP (Reference Attention Mass
Partitioning) behavior for the Steerable Motion adapter.

Plan 140 · card SM-4.  Upstream: ``WASasquatch/ramp-comfyui`` at
``bdb2ecc7779f5d8cd84736ec48c122331fd02189`` (MIT), files ``anchors.py`` and
``nodes.py``.  This module reproduces only the decisions that determine an
anchor's effect on a generation: the packed-layout lookup, the per-anchor
strength/neutrality rules, the mass-partitioning merge, the attention-path
fallback with its session cache, the widened fallback arithmetic, and the
wrapper's one declaration through the host attention broker.  Nothing here
imports ``torch`` or ``comfy``.

It is CPU fixture evidence: it shows the pinned arithmetic and refusals, not a
qualified generation.  See ``tests/test_ramp_paths.py`` for the focused proof
and ``README.md`` for the pins and the contract handed to SM-6.
"""
from __future__ import annotations

import math

# --- Pinned constants (anchors.py) -----------------------------------------

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
QWEN_FRAME_STRIDE = 12
MIN_LOG_STRENGTH = -30.0
REFERENCE_KINDS = ("Picture", "Video", "Audio")
BODIES = ("both", "latent", "vision")
BRANCHES = ("both", "positive")
SCALES = ("share", "multiplier")
TARGET_KINDS = ("audio", "video")
SPARK_KEEP = 0.2
SPARK_BLOCK = 64
SPARK_MIN_TOKENS = 12288

# --- Wrapper keys (nodes.py) ------------------------------------------------

CONTEXT_KEY = "was_ramp"
WRAPPER_KEY = "was_ramp"
SPARSE_KEY = "was_ramp_sparse_block"

PATH_ERRORS = (RuntimeError, NotImplementedError, AttributeError, TypeError, ValueError, ImportError)

# --- Host broker seam (Plan 151 · OH3-3) ------------------------------------

#: Where the host publishes the broker this subpack declares its share through.
BROKER_KEY = "attention_broker"

#: RAMP's control id on the canonical ``attention`` resource.
CONTROL = "ramp.share"

#: RAMP's own scales as the host's two verbs: a strength below 1 that fixes the
#: mass is the broker's ``share``, and the multiplier that only reweights is its
#: ``pull``.  The broker is handed the verb, never a RAMP curve name.
VERBS = {"share": "share", "multiplier": "pull"}

#: The one remedy RAMP offers with a refused declaration (the host broker is
#: missing, so there is nothing to declare through).
BROKER_REMEDY = "install the host H3 attention broker so Apply RAMP can declare its share"


def host_supports_weighted_partition(broker) -> bool:
    """True when the host's own term class takes the ``weighted_partition`` keyword.

    The host hands RAMP its own term class on ``transformer_options``; a host
    that predates the weighted opt-in declares no such field, so RAMP can neither
    request the mode nor have it honoured.  RAMP reads the class it was handed,
    never a copy and never a host module.
    """
    return "weighted_partition" in getattr(broker.AttentionTerm, "__dataclass_fields__", {})


class AnchorLayoutError(ValueError):
    """A conditioning layout RAMP cannot map, refused rather than guessed."""


class AnchorBrokerError(RuntimeError):
    """RAMP's declaration refused: no host broker on the slot to declare through."""


# --- Packed H3 layout -------------------------------------------------------

def video_pixel_frames(latent_t: int) -> int:
    """Pixel frames a video latent of ``latent_t`` tokens expands to."""
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def video_vision_runs(latent_t: int) -> int:
    """Vision-token runs the text encoder emits for a video reference."""
    qwen_frames = -(-video_pixel_frames(latent_t) // QWEN_FRAME_STRIDE)
    return -(-qwen_frames // 2)


def vision_runs(values, text_len: int):
    """Runs of zero tag values in ``values[:text_len]`` (``None`` -> no runs)."""
    if values is None:
        return []
    flat = list(values)[:text_len]
    runs = []
    start = None
    for i, value in enumerate(flat):
        if value == 0 and start is None:
            start = i
        elif value != 0 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flat)))
    return runs


def text_query_rows(values, text_len: int):
    """Per-text-row flag: does this prompt row query the references?"""
    if values is None:
        return [True] * text_len
    flat = list(values)[:text_len]
    rows = [False] * text_len
    for i, value in enumerate(flat):
        rows[i] = value != 0
    return rows


def _take(segments, cursor, kind):
    if cursor >= len(segments) or segments[cursor][2] != kind:
        raise AnchorLayoutError("reference rows do not match the conditioning's references")
    return segments[cursor], cursor + 1


def reference_groups(segments, refs, tags):
    """Map ``(kind, ordinal) -> {"latent": [...], "vision": [...]}``.

    ``segments`` is an ordered list of ``(start, stop, kind)`` packed rows; the
    numbering is the one the References node prints as ``<Picture i>``,
    ``<Video k>``, ``<Audio j>``.  Returns ``(groups, vision_ok)``.
    """
    text_len = next((b - a for a, b, kind in segments if kind == "text"), 0)
    ref_segments = [(a, b, kind) for a, b, kind in segments if kind in ("ref_img", "ref_audio")]
    groups: dict = {}
    expected = []
    counters = {kind: 0 for kind in REFERENCE_KINDS}
    cursor = 0

    def take(kind):
        nonlocal cursor
        seg, cursor = _take(ref_segments, cursor, kind)
        return (seg[0], seg[1])

    def add(kind):
        counters[kind] += 1
        key = (kind, counters[kind])
        groups[key] = {"latent": [], "vision": []}
        return key

    for blk in refs or ():
        kind = blk.get("kind")
        audio_t = int(blk.get("ref_audio_t", 0) or 0)
        if kind == "image":
            key = add("Picture")
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, 1))
        elif kind == "audio":
            key = add("Audio")
            if audio_t > 0:
                groups[key]["latent"].append(take("ref_audio"))
        elif kind in ("video", "video_audio"):
            if audio_t > 0:
                key = add("Audio")
                groups[key]["latent"].append(take("ref_audio"))
            key = add("Video")
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, video_vision_runs(int(blk["latent_t"]))))
        else:
            raise AnchorLayoutError(f"unknown reference kind {kind!r}")
    if cursor != len(ref_segments):
        raise AnchorLayoutError("reference rows do not match the conditioning's references")

    runs = vision_runs(tags, text_len)
    vision_ok = len(runs) == sum(n for _, n in expected)
    if vision_ok:
        i = 0
        for key, n in expected:
            groups[key]["vision"].extend(runs[i:i + n])
            i += n
    return groups, vision_ok


def target_segment(segments, kind):
    return next(((a, b) for a, b, k in segments if k == kind), None)


def conditioning_rows(segments):
    """Rows ahead of the target audio and video: text and every reference."""
    return min((a for a, _, kind in segments if kind in TARGET_KINDS), default=0)


# --- Frame / audio windows --------------------------------------------------

def frame_fractions(latent_t: int):
    """Midpoint fraction of the clip each latent frame covers."""
    spans = [FRAME_PER_TOKEN[k % 5] for k in range(latent_t)]
    total = float(sum(spans))
    starts = []
    acc = 0.0
    for span in spans:
        starts.append(acc)
        acc += span
    return [(starts[i] + spans[i] / 2.0) / total for i in range(latent_t)]


def _window(fractions, start, stop):
    return [1.0 if start <= f <= stop else 0.0 for f in fractions]


def video_region(latent_t, lat_h, lat_w, clip_start, clip_end, mask=None):
    """Flattened per-token weight of a clip window (and optional frame mask).

    ``mask`` (optional) is already resolved to ``(frames, grid_h * grid_w)``
    floats; the frame to read is chosen by the token's clip fraction.  The
    upstream 2-D area interpolation is not reproduced — a resolved mask is
    supplied by the fixture, as recorded in ``README.md``.
    """
    grid = (lat_h // 2) * (lat_w // 2)
    fractions = frame_fractions(latent_t)
    window = _window(fractions, clip_start, clip_end)
    if mask is None:
        return [w for w in window for _ in range(grid)]
    frames = len(mask)
    out = []
    for idx, w in enumerate(window):
        frame = min(frames - 1, max(0, round(fractions[idx] * (frames - 1))))
        out.extend(w * v for v in mask[frame])
    return out


def audio_region(audio_t, clip_start, clip_end):
    fractions = [(i + 0.5) / max(1, audio_t) for i in range(audio_t)]
    return _window(fractions, clip_start, clip_end) * 2


# --- Strength, neutrality, log strength ------------------------------------

def anchor_strength(spec, progress: float) -> float:
    """Linear ramp from ``strength`` to ``late_strength`` over sampling."""
    return spec["strength"] + (spec["late_strength"] - spec["strength"]) * progress


def is_neutral(spec, progress: float) -> bool:
    """A neutral anchor is skipped; the step runs stock attention."""
    return (anchor_strength(spec, progress) == 1.0
            and spec["outside_strength"] == 1.0
            and spec["binding"] == 1.0)


def log_strength(value: float, full_at: float = 1.0) -> float:
    """``full_at`` maps a share to ``value * full_at`` below 1, then clamps."""
    v = value * full_at if value < 1.0 else value
    return math.log(max(v, math.exp(MIN_LOG_STRENGTH)))


def share_gain(value: float, full_at: float = 1.0) -> float:
    """RAMP's own curve compiled to the broker's gain: ``exp(log_strength(...))``.

    The broker's ``share`` multiplies its rows' mass while RAMP's curve stays in
    log space, so the exponential is the whole of the conversion: the broker is
    handed a gain and never learns ``full_at`` or the scale that produced it.
    """
    return math.exp(log_strength(value, full_at))


def _softmax(values):
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


# --- Mass partitioning merge (anchors.py merge_weights) --------------------

def merge_weights(lse, bias, share: bool):
    """Per-group mixing weights from each group's log-sum-exp and log strength.

    ``lse`` is ``[queries][groups]``.  ``multiplier`` (``share=False``) is
    ``softmax(lse + bias)`` — equal to repeating a group's keys ``s`` times.
    ``share`` fixes the mass: a group below strength 1 gets ``s * p`` and the
    rest split the remainder by strength times share.
    """
    out = []
    for q, row in enumerate(lse):
        b = bias[q]
        if not share:
            out.append(_softmax([lse[q][g] + b[g] for g in range(len(row))]))
            continue
        natural = _softmax(row)
        weighted = [natural[g] * math.exp(b[g]) for g in range(len(row))]
        held = [w if b[g] < 0 else 0.0 for g, w in enumerate(weighted)]
        free = [w - h for w, h in zip(weighted, held)]
        room = max(0.0, 1.0 - sum(held))
        free_total = sum(free)
        tiny = 1e-30
        spread = [h + f * (room / max(free_total, tiny)) for h, f in zip(held, free)]
        held_sum = sum(held)
        only_held = [h / max(held_sum, tiny) for h in held]
        out.append([spread[g] if free_total > 0 else only_held[g] for g in range(len(row))])
    return out


# --- Plan construction (anchors.py build_bias) ------------------------------

def build_bias(segments, signature, groups, vision_ok, tags, anchors, progress, uncond, full_at=1.0):
    """Per-query and per-key coordinates whose product is each anchor's bias.

    Returns ``(qx, kx, columns)`` or ``None`` when every column is neutral or
    absent.  ``signature`` is ``(text_len, latent_t, lat_h, lat_w, audio_t)``.
    """
    seq_len = segments[-1][1]
    text_len, latent_t, lat_h, lat_w, audio_t = signature
    columns = []
    for spec in anchors:
        if uncond and spec.get("branches", "both") == "positive":
            continue
        group = groups.get((spec["reference"], spec["index"]))
        if group is None or is_neutral(spec, progress):
            continue
        keys = []
        if spec["body"] in ("both", "latent"):
            keys += group["latent"]
        if spec["body"] in ("both", "vision") and vision_ok:
            keys += group["vision"]
        if keys:
            columns.append((spec, keys))
    if not columns:
        return None

    qx = [[0.0] * len(columns) for _ in range(seq_len)]
    kx = [[0.0] * len(columns) for _ in range(seq_len)]
    text_rows = text_query_rows(tags, text_len)
    video = target_segment(segments, "video")
    audio = target_segment(segments, "audio")
    for r, (spec, keys) in enumerate(columns):
        for a, b in keys:
            for i in range(a, b):
                kx[i][r] = 1.0
        inside = anchor_strength(spec, progress)
        binding = float(spec["binding"]) * inside
        if binding != 1.0:
            for i in range(text_len):
                if text_rows[i]:
                    qx[i][r] = log_strength(binding)
        outside = float(spec["outside_strength"])
        if video is not None:
            m = video_region(latent_t, lat_h, lat_w, spec["clip_start"], spec["clip_end"], spec.get("mask"))
            for i, mm in zip(range(video[0], video[1]), m):
                qx[i][r] = log_strength(mm * inside + (1.0 - mm) * outside, full_at)
        if audio is not None and audio_t:
            m = audio_region(audio_t, spec["clip_start"], spec["clip_end"])
            for i, mm in zip(range(audio[0], audio[1]), m):
                qx[i][r] = log_strength(mm * inside + (1.0 - mm) * outside, full_at)
    return qx, kx, columns


def anchor_rows(columns) -> dict:
    """RAMP's own rows per reference: ``(reference, index) -> the packed rows it owns``.

    ``columns`` is :func:`build_bias`'s third return value — the anchors that
    stayed active, each with the row spans its ``body`` selects — so a
    declaration names the canonical ``attention`` rows from RAMP's own reading
    of the packed layout rather than from a host-supplied count.
    """
    rows: dict = {}
    for spec, spans in columns:
        key = (spec["reference"], spec["index"])
        mine = {i for a, b in spans for i in range(a, b)}
        rows[key] = tuple(sorted(set(rows.get(key, ())) | mine))
    return rows


# --- Widened fallback (multiplier only) ------------------------------------

def widened_bias(qx_row, kx_rows):
    """The per-key additive logit the widened head form produces for a query.

    The fallback folds the bias into extra head dimensions; the dot product of
    query row ``qx_row`` with each key row ``kx_rows[k]`` is the added logit.
    Supports ``multiplier`` only — a ``share`` plan is not representable.
    """
    return [sum(a * b for a, b in zip(qx_row, kx_rows[k])) for k in range(len(kx_rows))]


# --- Attention-path fallback with a session cache ---------------------------

DISABLED: set = set()
_short_keys_refused: set = set()


def reset_worker() -> None:
    """A fresh worker/process starts with no path disabled (upstream issue #1)."""
    DISABLED.clear()
    _short_keys_refused.clear()


def disable(name: str, error: BaseException) -> None:
    DISABLED.add(name)


def attention_paths(low: bool, kind: str, patched: bool = False):
    """Paths to try for this backend, fastest first; the widened form is last."""
    paths = []
    if patched:
        paths.append("patch")
    if kind == "approximate":
        paths.append("corrected")
    if kind in ("int8", "approximate") and low:
        paths.append("sage")
    if kind == "int8":
        paths.append("native")
    if low:
        paths.append("cudnn")
    paths.append("efficient")
    return [p for p in paths if p not in DISABLED]


def run_paths(paths, attempt, widened: str = "widened"):
    """Try each path in order; a path that raises is disabled for the worker."""
    for path in paths:
        if path in DISABLED:
            continue
        try:
            return path, attempt(path)
        except PATH_ERRORS as error:
            disable(path, error)
    return widened, attempt(widened)


# --- Model wrapper declaration (nodes.py AnchorAttention) -------------------

class AnchorAttention:
    """Reproduces the wrapper's one declaration through the host broker."""

    def __init__(self, anchors, scale: str = "share", full_at: float = 1.0, rows=None,
                 progress: float = 0.0):
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES!r}, got {scale!r}")
        self.anchors = list(anchors)
        self.scale = scale
        self.full_at = float(full_at)
        self.rows = dict(rows or {})
        self.progress = float(progress)
        self._reported: set = set()

    def report(self, key, message):
        if key not in self._reported:
            self._reported.add(key)
            return message
        return None

    def gain(self, spec) -> float:
        """RAMP's own curve, compiled: the mass fraction (``share``) or the logit (``pull``)."""
        strength = anchor_strength(spec, self.progress)
        if VERBS[self.scale] == "share":
            return share_gain(strength, self.full_at)
        return log_strength(strength, self.full_at)

    def declaration(self, broker):
        """RAMP's declaration: one term per gain, built by the host's own term class.

        A ``share`` carries one gain and owns its rows, so RAMP declares one term
        per distinct gain, each on the rows of the references that carry it; the
        host resolves those rows against its packed layout.  A neutral anchor
        skips RAMP for that step (README §3), and a reference with no rows
        declares nothing (README §4) and is reported once.

        Every declared ``share`` opts into the host's single-owner partition while
        every gain is in ``[0, 1)``, so the freed mass moves once against one
        baseline and only to rows no anchor holds — the split RAMP's own
        ``merge_weights`` computes.  A mixed declaration — a full-strength anchor
        at gain ``1`` beside fractional ones — is outside that partition, so RAMP
        asks for the host's explicit *weighted* partition instead: each reduction
        is held against the one baseline and the residual is split between the
        remaining recipients by their weighted baseline.  A host that cannot
        declare the weighted mode is refused here, before the run, with the one
        remedy rather than silently composing an unpartitioned row.
        """
        by_gain: dict = {}
        for spec in self.anchors:
            if is_neutral(spec, self.progress):
                continue
            key = (spec["reference"], spec["index"])
            spans = self.rows.get(key)
            if not spans:
                self.report(("missing", spec["reference"], spec["index"]),
                            f"RAMP: <{spec['reference']} {spec['index']}> owns no packed rows; "
                            "that anchor is skipped.")
                continue
            by_gain.setdefault(self.gain(spec), set()).update(spans)
        gains = sorted(by_gain.items(), key=lambda term: term[0])
        if VERBS[self.scale] != "share":
            return tuple(broker.AttentionTerm(control=CONTROL, mode="pull",
                                              rows=tuple(sorted(rows)), amount=gain)
                         for gain, rows in gains)
        if all(0.0 <= gain < 1.0 for gain, _ in gains):
            return tuple(broker.AttentionTerm(control=CONTROL, mode="share",
                                              rows=tuple(sorted(rows)), amount=gain,
                                              partitioned=True)
                         for gain, rows in gains)
        if not host_supports_weighted_partition(broker):
            raise AnchorBrokerError(
                f"RAMP: the host attention broker declares no weighted partition for a "
                f"mixed-gain share of {CONTROL}; {BROKER_REMEDY}")
        return tuple(broker.AttentionTerm(control=CONTROL, mode="share",
                                          rows=tuple(sorted(rows)), amount=gain,
                                          weighted_partition=True)
                     for gain, rows in gains)

    def wrapper(self, executor, transformer_options):
        """Declare RAMP's terms through the host broker, run, and take them back on exit."""
        broker = transformer_options.get(BROKER_KEY)
        if broker is None or not hasattr(broker, "AttentionTerm"):
            raise AnchorBrokerError(
                f"RAMP: nothing on transformer_options[{BROKER_KEY!r}] declares an attention term; "
                f"{BROKER_REMEDY}")
        transformer_options[CONTEXT_KEY] = {"declaration": self.declaration(broker)}
        try:
            return executor(transformer_options)
        finally:
            transformer_options.pop(CONTEXT_KEY, None)


def apply_anchors(existing, anchors, scale: str = "share", full_at: float = 1.0, rows=None,
                  progress: float = 0.0):
    """A second Apply RAMP merges its references into the first (README §5)."""
    if isinstance(existing, AnchorAttention):
        return AnchorAttention(existing.anchors + list(anchors), scale=existing.scale,
                               full_at=existing.full_at, rows={**existing.rows, **(rows or {})},
                               progress=existing.progress)
    return AnchorAttention(anchors, scale=scale, full_at=full_at, rows=rows, progress=progress)
