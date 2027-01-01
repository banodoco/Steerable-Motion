"""Deterministic CPU fixture for the pinned Omni Reference Blend.

Card ``140/SM-15``. This module is a dependency-free (stdlib only, no ``torch``
and no ``comfy``) reproduction of the arithmetic that
``context_smashing.omni_reference_blend`` performs, ported from the pinned
upstream node so the operation's input, parameter, output and report contract
can be exercised on a plain CPU host. It is the fixture ``RS1`` reviews and the
contract ``SM-16``/``SM-18`` implement against; it is not a worker and produces
no ComfyUI graph.

Upstream pins (R18-0, ``plans/140-h3-reference-controls/inputs.md``):

* repository ``Kentskooking/ComfyUI-MiniMaxH3-Experiment``
* revision ``14cc4824d965f7c900b427b4d2d0241c8e7df58c``
* ``conditioning/reference_blend.py`` lines 37-110 (``H3OmniReferenceBlend``)
* ``conditioning/reference_curve.py`` (``curve_value``, ``temporal_curve_weights``)
* ComfyUI frame grouping ``FRAME_PER_TOKEN = (1, 4, 4, 4, 4)``, supplied here as a
  constant instead of ``comfy.ldm.minimax.model`` so the fixture carries no
  ComfyUI import. Licence: MIT (see ``NOTICE``).

Only ``H3ExperimentsOmniReferenceBlend`` is reproduced. Mask Profile, Virtual
Head Start, Timeline Forward Offset, both regional guiders, the masked guider
and the Continuation Sampler are deliberately absent.
"""
from __future__ import annotations

import math

__all__ = [
    "FRAME_PER_TOKEN",
    "CURVES",
    "CONTROL_RANGES",
    "BLEND_REASON",
    "OPERATION",
    "NODE_CLASS",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_COMMIT",
    "Tensor",
    "ControlRangeError",
    "curve_value",
    "temporal_curve_weights",
    "rms_distance",
    "lerp",
    "fit_axis1",
    "admit_omni_reference_blend",
    "require_independent_handles",
    "validate_controls",
    "blend",
]

#: H3 reference-frame grouping. Pinned as a constant rather than imported from
#: ``comfy.ldm.minimax.model``; the owner ruled that dependency redundant.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

#: Reference-curve names admitted by the operation, in upstream order.
CURVES = ("constant", "sine", "triangle", "linear", "ease_in", "ease_out", "ease_in_out")

#: Declared parameter ranges (upstream ``INPUT_TYPES``). ``None`` means the
#: value is unconstrained; cyclic controls are gated on ``sine``/``triangle``.
CONTROL_RANGES = {
    "context_mix": (0.0, 1.0),
    "reference_latent_mix": (0.0, 1.0),
    "curve_start": (0.0, 1.0),
    "curve_end": (0.0, 1.0),
    "curve_cycles": (0.0, 32.0),
    "curve_phase": (-1.0, 1.0),
}

#: The one public operation and the one node it registers (upstream class
#: ``H3OmniReferenceBlend``), with the pin the lowering must carry.
OPERATION = "context_smashing.omni_reference_blend"
NODE_CLASS = "H3ExperimentsOmniReferenceBlend"
UPSTREAM_REPOSITORY = "https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment.git"
UPSTREAM_COMMIT = "14cc4824d965f7c900b427b4d2d0241c8e7df58c"

#: The staged provider's refusal, copied verbatim from
#: ``banodoco/poms_packs`` ``h3_experiments/admit.py`` (``d6bf19b4``). The
#: operation needs two separately encoded singleton conditioning values; the
#: current post-join socket cannot supply both, and feeding one joined value
#: twice would make the control ineffective.
BLEND_REASON = (
    "Omni Reference Blend requires two separate singleton conditioning values with "
    "compatible reference slots, not the single joined conditioning handle or a "
    "multi-entry conditioning value. The current post-join socket cannot supply both "
    "independent inputs. "
    "https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment/blob/"
    "14cc4824d965f7c900b427b4d2d0241c8e7df58c/conditioning/reference_blend.py#L16-L106"
)

#: Metadata keys the blend removes: it mixes predictors, not sampling controls.
_DROPPED_KEYS = (
    "mask",
    "mask_strength",
    "strength",
    "area",
    "set_area_to_bounds",
    "start_percent",
    "end_percent",
)

#: Metadata keys that mark conditioning the blend may not mix.
_FORBIDDEN_KEYS = ("control", "hooks", "gligen", "model_conds", "minimax_keyframes")

#: Reference kinds the blend pairs. Audio references are refused.
_REFERENCE_KINDS = ("image", "video")


class ControlRangeError(ValueError):
    """A control value falls outside its declared range."""


class Tensor:
    """A flat float tensor with a shape: just enough for the blend arithmetic.

    Values are stored row-major in a Python list. The fixture never needs
    autograd, a device or a dtype beyond the label it preserves for the caller.
    """

    __slots__ = ("shape", "data", "dtype")

    def __init__(self, shape, data, dtype="float32"):
        self.shape = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in self.shape):
            raise ValueError(f"negative dimension in shape {self.shape}")
        self.data = [float(value) for value in data]
        self.dtype = dtype
        expected = 1
        for dim in self.shape:
            expected *= dim
        if len(self.data) != expected:
            raise ValueError(f"data length {len(self.data)} does not match shape {self.shape}")

    @classmethod
    def full(cls, shape, value, dtype="float32"):
        count = 1
        for dim in shape:
            count *= dim
        return cls(shape, [value] * count, dtype)

    def numel(self):
        return len(self.data)

    def _coords(self, index):
        coords = [0] * len(self.shape)
        for axis in range(len(self.shape) - 1, -1, -1):
            coords[axis] = index % self.shape[axis]
            index //= self.shape[axis]
        return coords

    def _offset(self, coords):
        offset = 0
        for axis, coord in enumerate(coords):
            offset = offset * self.shape[axis] + coord
        return offset

    def tolist(self):
        """The data as nested lists, for readable assertions and diagnostics."""
        return self._nested(0, 0)

    def _nested(self, axis, offset):
        if axis == len(self.shape) - 1:
            return self.data[offset:offset + self.shape[axis]]
        stride = _count(self.shape[axis + 1:])
        return [self._nested(axis + 1, offset + i * stride) for i in range(self.shape[axis])]

    def equals(self, value):
        """A flat ``value == x`` per element, mirroring ``tensor.eq(value)``."""
        return [1 if element == float(value) else 0 for element in self.data]


def _count(shape):
    count = 1
    for dim in shape:
        count *= dim
    return count


def fit_axis1(tensor, length, pad_value=0.0):
    """Truncate or zero-pad ``tensor`` along axis 1 to ``length`` tokens."""
    if tensor.shape[1] == length:
        return Tensor(tensor.shape, tensor.data, tensor.dtype)
    tail = _count(tensor.shape[2:])
    out = []
    for row in range(tensor.shape[0]):
        for column in range(length):
            source = row * tensor.shape[1] + column
            if column < tensor.shape[1]:
                base = source * tail
                out.extend(tensor.data[base:base + tail])
            else:
                out.extend([pad_value] * tail)
    return Tensor((tensor.shape[0], length, *tensor.shape[2:]), out, tensor.dtype)


def lerp(a, b, weight):
    """Elementwise ``a + (b - a) * weight``; ``weight`` is a scalar or a list indexed by axis 2."""
    if a.shape != b.shape:
        raise ValueError(f"lerp shapes differ: {a.shape} vs {b.shape}")
    per_slice = isinstance(weight, (list, tuple))
    if per_slice and len(weight) != a.shape[2]:
        raise ValueError(f"weight has {len(weight)} entries for axis 2 of size {a.shape[2]}")
    out = []
    for index in range(a.numel()):
        factor = weight[a._coords(index)[2]] if per_slice else weight
        out.append(a.data[index] + (b.data[index] - a.data[index]) * factor)
    return Tensor(a.shape, out, a.dtype)


def rms_distance(a, b):
    """``||a - b|| / sqrt(n)`` over every element, as a Python float."""
    if a.shape != b.shape:
        raise ValueError(f"rms shapes differ: {a.shape} vs {b.shape}")
    total = 0.0
    for left, right in zip(a.data, b.data):
        total += (left - right) ** 2
    return math.sqrt(total / a.numel())


def curve_value(time, mode, constant=0.5, start=0.0, end=1.0, cycles=1.0, phase=0.0):
    """The B weight for one normalised ``time`` in ``[0, 1]`` under ``mode``."""
    if mode == "constant":
        return constant
    if mode == "sine":
        value = (1 - math.cos(math.tau * (time * cycles + phase))) / 2
    elif mode == "triangle":
        value = 1 - abs(2 * ((time * cycles + phase) % 1) - 1)
    elif mode == "linear":
        value = time
    elif mode == "ease_in":
        value = (2 ** (10 * time) - 1) / 1023
    elif mode == "ease_out":
        value = 1 - (2 ** (10 * (1 - time)) - 1) / 1023
    elif mode == "ease_in_out":
        value = ((2 ** (20 * time) - 1) / 2046 if time <= 0.5
                 else 1 - (2 ** (20 * (1 - time)) - 1) / 2046)
    else:
        raise ValueError(f"Unknown reference curve: {mode}")
    return start + (end - start) * value


def temporal_curve_weights(latent_t, mode, constant=0.5, start=0.0, end=1.0,
                           cycles=1.0, phase=0.0):
    """Per-latent-time B weights, averaged over H3's ``1,4,4,4,4`` frame groups.

    Returns ``(weights, frames)`` where ``weights`` has ``latent_t`` entries and
    ``frames`` is the reference-frame count the groups expand to.
    """
    spans = [FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(latent_t)]
    frames = sum(spans)
    values = [curve_value(i / max(1, frames - 1), mode, constant, start, end, cycles, phase)
              for i in range(frames)]
    weights = []
    offset = 0
    for span in spans:
        weights.append(sum(values[offset:offset + span]) / span)
        offset += span
    return weights, frames


def validate_controls(context_mix=0.5, reference_latent_mix=0.5, reference_curve="constant",
                      curve_start=0.0, curve_end=1.0, curve_cycles=1.0, curve_phase=0.0):
    """Refuse values outside the declared parameter ranges.

    The cyclic controls are range-checked wherever they are supplied; like
    upstream, a ``constant`` curve simply ignores them.
    """
    if reference_curve not in CURVES:
        raise ValueError(f"Unknown reference curve: {reference_curve}")
    for name, value in (("context_mix", context_mix), ("reference_latent_mix", reference_latent_mix),
                        ("curve_start", curve_start), ("curve_end", curve_end),
                        ("curve_cycles", curve_cycles), ("curve_phase", curve_phase)):
        low, high = CONTROL_RANGES[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ControlRangeError(f"{name} must be a number, got {value!r}")
        if not low <= float(value) <= high:
            raise ControlRangeError(f"{name}={value!r} is outside [{low}, {high}]")


def admit_omni_reference_blend(facts=None):
    """The staged provider's admission verdict, refused unless the pair is verified.

    Mirrors ``poms_packs`` ``h3_experiments/admit.py``: with no facts, or facts
    that do not describe the verified two-handle path, it returns the refusal
    reason verbatim. ``SM-18`` removes the refusal only on that path, which is
    one the host built and ``omni_installed.verify_pair`` recorded: this
    operation, the one pinned node, two distinct encoder outputs (``handles``)
    under one 12-hex pair identity, and nothing discarded by the blend. A verified
    path returns ``None``.
    """
    if not isinstance(facts, dict) or facts.get("operation") != OPERATION:
        return BLEND_REASON
    node = facts.get("node")
    if node != {"repository": UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT, "class": NODE_CLASS}:
        return BLEND_REASON
    handles = facts.get("handles")
    if (not isinstance(handles, (list, tuple)) or len(handles) != 2
            or not all(isinstance(handle, str) and handle.strip() for handle in handles)
            or handles[0] == handles[1]):
        return BLEND_REASON
    identity = facts.get("pair")
    if (not isinstance(identity, str) or len(identity) != 12
            or any(char not in "0123456789abcdef" for char in identity)):
        return BLEND_REASON
    if facts.get("discarded") != []:
        return BLEND_REASON
    return None


def require_independent_handles(conditioning_a, conditioning_b):
    """Refuse the old single joined handle fed into both inputs.

    The blend needs two separately encoded conditioning values. Passing one
    value twice (or the alias of it) would make the control ineffective, which is
    the refusal the staged post-join socket already records.
    """
    if conditioning_a is conditioning_b:
        raise ValueError(
            "Omni Reference Blend needs two separately encoded conditioning values; "
            "one joined handle fed into both inputs makes the control ineffective.")
    return True


def _singleton(conditioning, label):
    if len(conditioning) != 1:
        raise ValueError(
            f"H3 Omni Reference Blend needs one conditioning entry per input. "
            f"{label} carries {len(conditioning)}; connect each Reference to Video node directly.")
    return conditioning[0]


def _tags_for(source, tensor, length):
    """A's or B's token tags, truncated or ``1``-padded to ``length``.

    ``tensor`` is the original (unfitted) conditioning tensor; its token count is
    what the tag list must match.
    """
    tag = source.get("minimax_token_tags")
    if tag is None:
        tag = [1] * tensor.shape[1]
    tag = list(tag)
    if len(tag) != tensor.shape[1]:
        raise ValueError("H3 token tags must match their conditioning token count.")
    return tag[:length] + [1] * max(0, length - len(tag))


def _fmt(value):
    return f"{value:.6g}"


def blend(conditioning_a, conditioning_b, context_mix=0.5, reference_latent_mix=0.5,
          reference_curve="constant", curve_start=0.0, curve_end=1.0, curve_cycles=1.0,
          curve_phase=0.0):
    """Blend two omni conditioning packages; return ``([[context, metadata]], report)``.

    Uses A's token layout with no semantic alignment. B is truncated or
    zero-padded to A's token count. The two mix ratios are independent when the
    curve is ``constant``; an animated curve replaces the reference ratio.
    """
    validate_controls(context_mix, reference_latent_mix, reference_curve,
                      curve_start, curve_end, curve_cycles, curve_phase)
    a, ma = _singleton(conditioning_a, "input A")
    b, mb = _singleton(conditioning_b, "input B")
    for key in _FORBIDDEN_KEYS:
        if ma.get(key) is not None or mb.get(key) is not None:
            raise ValueError(
                f"H3 Omni Reference Blend cannot mix {key}; connect unmodified omni conditioning.")

    length_a, length_b = a.shape[1], b.shape[1]
    fitted_b = fit_axis1(b, length_a)
    context = lerp(a, fitted_b, context_mix)

    metadata = dict(ma)
    for key in _DROPPED_KEYS:
        metadata.pop(key, None)
    metadata.pop("pooled_output", None)
    if ma.get("pooled_output") is not None and mb.get("pooled_output") is not None:
        metadata["pooled_output"] = lerp(ma["pooled_output"], mb["pooled_output"], context_mix)

    tags = [_tags_for(ma, a, length_a), _tags_for(mb, b, length_a)]
    metadata["minimax_token_tags"] = tags[0]
    mismatches = sum(1 for left, right in zip(tags[0], tags[1]) if left != right)

    if reference_curve == "constant":
        reference_summary = (f"reference mix: A={1 - reference_latent_mix:.3f}, "
                             f"B={reference_latent_mix:.3f}")
    else:
        reference_summary = (f"reference curve: {reference_curve}, start={curve_start:.3f}, "
                             f"end/peak={curve_end:.3f}")
        if reference_curve in ("sine", "triangle"):
            reference_summary += f", cycles={curve_cycles:g}, phase={curve_phase:g}"
    report = [
        f"Context mix: A={1 - context_mix:.3f}, B={context_mix:.3f}; {reference_summary}",
        f"Tokens: A={length_a}, B={length_b}, output={length_a}; "
        f"B truncated={max(0, length_b - length_a)}, zero-padded={max(0, length_a - length_b)}",
        f"A token layout retained; text={sum(tags[0])}, visual={len(tags[0]) - sum(tags[0])}; "
        f"B tag mismatches={mismatches} (no alignment)",
        f"Context RMS distance: A-B={_fmt(rms_distance(a, fitted_b))}, "
        f"output-A={_fmt(rms_distance(context, a))}, output-B={_fmt(rms_distance(context, fitted_b))}",
    ]

    refs_a = ma.get("minimax_refs", [])
    refs_b = mb.get("minimax_refs", [])
    if not refs_a or len(refs_a) != len(refs_b):
        raise ValueError("H3 Omni Reference Blend needs matching reference slots with the video "
                         "VAE connected to both reference nodes.")
    refs = []
    for index, (ra, rb) in enumerate(zip(refs_a, refs_b), 1):
        if ra["kind"] not in _REFERENCE_KINDS or ra["kind"] != rb["kind"]:
            raise ValueError("Pair matching image/video references. Disconnect reference audio "
                             "for this experiment.")
        za, zb = ra["latent"], rb["latent"]
        if za.shape != zb.shape or any(ra.get(key) != rb.get(key)
                                       for key in ("latent_t", "latent_h", "latent_w")):
            raise ValueError("Reference latent sizes differ. Resize both videos and fit them to "
                             "the same frame count before the reference nodes.")
        weight = reference_latent_mix
        if reference_curve != "constant":
            weights, frames = temporal_curve_weights(
                za.shape[2], reference_curve, reference_latent_mix,
                curve_start, curve_end, curve_cycles, curve_phase)
            weight = weights
            report.append(
                f"Reference {index} curve: {frames} reference frames -> {len(weights)} latent "
                f"times; B weights first/middle/last={weights[0]:.6g}/"
                f"{weights[len(weights) // 2]:.6g}/{weights[-1]:.6g}; "
                f"min/max={min(weights):.6g}/{max(weights):.6g}")
        mixed = dict(ra)
        mixed["latent"] = lerp(za, zb, weight)
        refs.append(mixed)
        report.append(
            f"Reference {index} ({ra['kind']}) {list(za.shape)} RMS distance: "
            f"A-B={_fmt(rms_distance(za, zb))}, output-A={_fmt(rms_distance(mixed['latent'], za))}, "
            f"output-B={_fmt(rms_distance(mixed['latent'], zb))}")
    metadata["minimax_refs"] = refs
    if reference_curve != "constant":
        report.append("Curve weights are averaged over H3's 1,4,4,4,4 reference-frame groups. "
                      "Context mix stays constant; generated-frame timing is not pinned.")
    report.append("One blended conditioning entry. References are not starting latents or pinned "
                  "frames. RMS measures tensor mixing, not semantic quality.")
    return [[context, metadata]], "\n".join(report)
