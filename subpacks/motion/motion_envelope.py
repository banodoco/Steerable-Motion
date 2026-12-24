"""Pack-owned projected motion-LoRA envelope (Plan 149 MOD-6).

Dependency-free reproduction of the envelope Kent publishes in
``sampling/audio_lora.py`` of ``ComfyUI-MiniMaxH3-Experiment``, pinned at
``e5d518a8c27c945ec2995fa76873b1f7055cfe99``. Kent ships no ``pack.yaml`` and no
importable envelope module, so this wrapper carries the published envelope onto
the selected Ref2VA route on CPU, without reanalysing music.

Four things stay distinct instead of blurring into "audio-reactive":

* **static bias** -- this envelope, one constant bias applied once over the clip;
  the same static asset applied twice is refused by name, never double-counted or
  summed (:meth:`ClipEnvelope.apply`);
* **scheduled context** -- steps the host schedules, owned by the Dial pack;
* **clip-time velocity mix** -- Context Smashing, driven by clip time, not
  reference time;
* **token-output bypass** -- the adapter scales the LoRA contribution by video
  token group, outside the projected coefficient path
  (:func:`token_output_bypass`).

The projection identity is ``(occurrence, axis, origin, frame map, reducer)`` and
the *target owns the reducer*: this envelope keeps ``peak``.
"""
from __future__ import annotations

from types import MappingProxyType

__all__ = [
    "COMMIT",
    "ClipEnvelope",
    "EXAMPLES",
    "EXTRA_LORA",
    "EnvelopeError",
    "FIRST_UNSUPPORTED",
    "FL2VA_BASE",
    "FRAME_PER_TOKEN",
    "NODE",
    "PRESET",
    "PUBLISHED",
    "REDUCER",
    "REF2VA_BASE",
    "REPOSITORY",
    "ROUTES",
    "coefficient_path",
    "first_unsupported",
    "latent_frame_count",
    "peak_pool",
    "project_coefficient",
    "route_support",
    "token_output_bypass",
    "video_span",
]

# --- Kent's published constants (sampling/audio_lora.py, pinned e5d518a8) ----

#: H3's latent frame -> pixel-frame grid. ``pool_envelope_to_latent`` repeats it.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
#: The target owns the reducer; this envelope keeps ``peak`` (a Dial keeps ``mean``).
REDUCER = "peak"
#: The lowering preset a clip-constant bias lowers through.
PRESET = "constant_only"

#: The pinned worker node and the source it is read from.
NODE = "H3ExperimentsAudioEnvelopeLoRA"
REPOSITORY = "https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment.git"
COMMIT = "e5d518a8c27c945ec2995fa76873b1f7055cfe99"

#: Kent's published example: the node's own defaults. It is FL2VA.
PUBLISHED = MappingProxyType({
    "route": "fl2va",
    "feature": "onset_bass",
    "gamma": 1.5,
    "decay_frames": 4,
    "base_strength": 0.35,
    "peak_strength": 1.25,
    "start_sigma": 1.0,
    "end_sigma": 0.75,
})

#: The routes this wrapper carries the envelope on, and the base each pairs with.
FL2VA_BASE = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
REF2VA_BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
ROUTES = MappingProxyType({
    "fl2va": {"base": FL2VA_BASE, "keyframe": True, "status": "published"},
    "ref2va": {"base": REF2VA_BASE, "keyframe": False, "status": "unproven"},
})

#: The extra model the published FL2VA example pairs with. The wrapper lists it in
#: its graph ``models`` so reconciliation matches declarations against graph pins.
EXTRA_LORA = MappingProxyType({
    "id": "fl2v_turbo_8step",
    "repository": "Comfy-Org/MiniMax-H3",
    "revision": "e5eb578a89295337b8ff433a035929ce0279e0b6",
    "path": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "sha256": "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
})

#: The first model combination this wrapper cannot support, recorded rather than
#: claimed to work: the published FL2VA LoRA on the selected Ref2VA route. The
#: host already refuses it (``generation.request_v2._settings``).
FIRST_UNSUPPORTED = MappingProxyType({
    "lora": "fl2v_turbo_8step",
    "model": REF2VA_BASE,
    "reason": ("the published FL2VA LoRA has no matching variant for the Ref2VA "
               "base; the published example is FL2VA and the Ref2VA route is "
               "unproven until a live receipt records it"),
})

#: Small, internally consistent packed-token fixtures. Each video segment divides
#: evenly by its latent count, so an envelope maps onto it without guessing.
EXAMPLES = MappingProxyType({
    "fl2va": MappingProxyType({
        "route": "fl2va",
        "seq_len": 12,
        "signature": (124, 3),
        "segments": (("cond", 0, 3), ("video", 3, 12)),
    }),
})


class EnvelopeError(ValueError):
    """A refused layout, repeated static bias or unsupported route combination."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def latent_frame_count(latent_t: int) -> int:
    """Pixel frames a video latent of ``latent_t`` tokens expands to."""
    return sum(FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)] for k in range(int(latent_t)))


def peak_pool(envelope: "list[float]", latent_t: int) -> "list[float]":
    """Kent's ``peak`` reducer: peak-pool a 24 fps envelope onto H3's grid.

    Reproduces ``pool_envelope_to_latent`` (audio_lora.py L170-L184): each latent
    frame takes its group's maximum, and a group past the envelope's end reads 0.
    """
    latent_t = max(1, int(latent_t))
    pooled: list[float] = []
    offset = 0
    for k in range(latent_t):
        span = FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
        if offset >= len(envelope):
            pooled.append(0.0)
            continue
        pooled.append(max(envelope[offset:offset + span]))
        offset += span
    return pooled


def project_coefficient(envelope_lat, *, base_strength: float = PUBLISHED["base_strength"],
                        peak_strength: float = PUBLISHED["peak_strength"]) -> "list[float]":
    """The projected coefficient path: ``base + (peak - base) * envelope``.

    Reproduces ``strength_lat`` (audio_lora.py L361): a constant envelope yields a
    constant bias, held over the clip.
    """
    return [base_strength + (peak_strength - base_strength) * value for value in envelope_lat]


def video_span(layout) -> "tuple[int, int]":
    """The video token segment ``(v0, v1)`` of a packed H3 layout."""
    span = next(((a, b) for kind, a, b in layout["segments"] if kind == "video"), None)
    if span is None:
        raise EnvelopeError("missing_video_segment", "layout carries no video token segment")
    return span


def coefficient_path(layout, envelope, *, base_strength: float = PUBLISHED["base_strength"],
                     peak_strength: float = PUBLISHED["peak_strength"]) -> "tuple[list[float], int]":
    """The projected coefficient path for one layout: one coefficient per latent frame.

    Returns ``(coefficients, frame_rows)``. Refuses, by name, a layout whose video
    rows do not divide by its latent count -- Kent's ``_build_token_weights`` guard
    (audio_lora.py L354-L355) -- rather than guessing a mapping.
    """
    v0, v1 = video_span(layout)
    latent_t = int(layout["signature"][1])
    n_video = v1 - v0
    if latent_t <= 0 or n_video % latent_t != 0:
        raise EnvelopeError(
            "incompatible_video_layout",
            "motion-envelope LoRA requires a standard H3 video token layout")
    frame_rows = n_video // latent_t
    coefficients = project_coefficient(peak_pool(envelope, latent_t),
                                       base_strength=base_strength, peak_strength=peak_strength)
    return coefficients, frame_rows


def token_output_bypass(coefficients, frame_rows: int) -> "list[float]":
    """Kent's ``repeat_interleave``: scale the LoRA contribution by video token group.

    Kept outside the projected coefficient path: it expands each latent-frame
    coefficient across its token group, and never enters the projection identity.
    """
    weights: list[float] = []
    for value in coefficients:
        weights.extend([value] * frame_rows)
    return weights


class ClipEnvelope:
    """A clip's static biases: one constant bias per asset, applied once.

    The same static asset applied a second time is refused by name rather than
    double-counted or summed. No step is counted here: the bias is constant over
    the clip, so it is the same value whether the host runs, repeats or skips a
    step.
    """

    def __init__(self) -> None:
        self._bias: dict[str, tuple] = {}

    def apply(self, asset: str, coefficients) -> "tuple[float, ...]":
        if asset in self._bias:
            raise EnvelopeError(
                "static_bias_applied_twice",
                f"static asset {asset!r} is already applied once over this clip")
        self._bias[asset] = tuple(coefficients)
        return self._bias[asset]

    def assets(self) -> "tuple[str, ...]":
        return tuple(sorted(self._bias))

    def enabled(self) -> bool:
        return bool(self._bias)


def route_support(lora: str, model: str) -> "tuple[bool, dict]":
    """Whether one LoRA/model combination is supportable, recording the first gap.

    The first unsupported combination is returned as data rather than raised, so it
    is recorded explicitly instead of being claimed to work.
    """
    if lora == FIRST_UNSUPPORTED["lora"] and model == FIRST_UNSUPPORTED["model"]:
        return False, dict(FIRST_UNSUPPORTED)
    return True, {"lora": lora, "model": model, "reason": None}


def first_unsupported() -> dict:
    """The first model combination this wrapper records as unsupported."""
    return dict(FIRST_UNSUPPORTED)
