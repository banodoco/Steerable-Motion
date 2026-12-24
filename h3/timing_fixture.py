"""Pack-local timing consumer fixtures for Plan 149 MOD-4 (thin pre-RS1 proof).

Plan 149 *Composable signals and modulation*, card **MOD-4** ("Prove timing with
two consumers", route X). The Agent half is the deterministic colour consumer
(``astrid/packs/rendering/.../signal_colour.py``); this module is the Steerable
Motion half: it turns one declared signal into **one coefficient per H3 group**
for the timed-Dial path, so the timing behaviour and the refusals can be proved
before ``149-RS1`` freezes the wire format.

It is **fixture-level**. Nothing here is installed, nothing is imported by the
generation path, and it reads no media, calls no model and touches no GPU. The
installed production adapter lands after ``149-RS1``; this module exists to be
replayed deliberately when the candidate revision changes.

Refuse on the declared authority, never on the producer's type
--------------------------------------------------------------
The declared ``time_authority`` decides whether exact sync is possible at all, so
this consumer refuses on it rather than on the producer's action, name or ``kind``.
v1 exact sync is limited to decoded audio at a constant positive speed, constant
frame rate and a single H3 pass:

========================  ===============================  =====================
declared authority        refusal code                     admitted
========================  ===============================  =====================
``decoded_audio``         —                                exact sync
``cfr_video_frames``      —                                rehearsal movement
                                                           curve, frame-index
                                                           time authority, no
                                                           onset-accuracy claim
``optical_flow``          ``optical_flow_time_authority``  refused by name
``midi``                  ``midi_time_authority``          refused by name
``vfr_video_frames``      ``vfr_time_authority``           refused by name
``live_osc``              ``live_osc_time_authority``      refused by name
========================  ===============================  =====================

Any other authority is refused by name with one remedy. The codes and the remedy
wording are the ones the Agent colour consumer carries, so RS1 can reconcile the
two consumers field by field instead of by private interpretation.

The reducer and the cells belong to the target and the host
-----------------------------------------------------------
The consumer's own :class:`TimingTarget` descriptor supplies the ``reduction``
(``peak``, ``mean`` or ``center``). It is a **required** field: never defaulted
and never inferred from the signal, so retargeting one signal cannot carry the
wrong reduction. The **host** supplies the sampled-frame time map and its H3
grouping in :class:`TimeMap`, and a one-to-many canvas-to-sampled map is refused
by name **before any sampling happens** (T33), because two sampled frames
claiming one canvas frame is ambiguous for a point. A repeat is admissible only
where the map *declares* it (a hold or the native trim tail), and a well-formed
one-to-one map is accepted.

Holds and padding
-----------------
A declared hold makes both held frames read the same value, and an event authored
on a held frame keeps its identity and fires once, so neither padding nor
overlapping window context creates an extra beat (T10). The canvas-indexed
reading map :meth:`TimeMap.readings` is what recovers a strictly increasing
one-to-one map from the HP-4 hold example ``(0, 1, 1, 2)`` — it recovers
``[0, 1, 3]``. A native run declares its padding policy rather than hiding it:
``visible`` frames are what the renderer shows and the sampled length is the
host's own native run, so the tail count is ``smallest_h3_run_at_least``'s
answer and never a local re-derivation (T11).

Placement
---------
An event's cell is a pure function of its declared tick, the declared
``event_assignment``, the host clock and the host map, so a later cue can never
be shifted by an earlier collision (T12). The tick is converted onto the canvas
grid the declared ``canvas_fps`` names — 24 for MiniMax H3 — with exact rational
arithmetic, so 17,000 of 48 kHz is frame 8.5 and ``event_assignment: floor``
places it on H3 frame 8 and in H3 group 2. The *colour* grid the Agent consumer
drives is 48 fps; the test cross-checks the join (colour frame 17 is H3 frame
8.5) rather than duplicating that consumer's own placement.

Reduction over a cell's sampled frames
--------------------------------------
A cell's coefficient is the target's ``reduction`` over the cell's **own sampled
frames**: one value per frame of ``frame_map.groups[cell]`` in sampled-frame
order, the event's value where one lands and ``initial_value`` where none does.
A momentary unit pulse on one frame of a four-frame cell therefore reads
``peak == 1.0`` and ``mean == 0.25`` rather than 1.0 for every reducer, and a
later cell with no event of its own reduces over its own zero frames — 0.0,
never the pulse carried forward. Two events on one sampled frame are themselves
reduced with the target's reducer, so that frame contributes exactly one value
and keeps both lineages. ``center`` is the value at the sampled frame nearest the
middle of the cell; an even count has no single middle frame, so the tie breaks
to the **earlier** of the two middle frames. The Agent colour consumer
(``signal_colour.py``) reduces over the same per-frame list for the same cell.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from .timing import smallest_h3_run_at_least

__all__ = [
    "ADMISSION_BY_AUTHORITY",
    "AMBIGUOUS_GROUPING",
    "CFR_VIDEO_FRAMES",
    "DECODED_AUDIO",
    "EVENT_ASSIGNMENTS",
    "EXACT_SYNC",
    "LIVE_OSC_TIME_AUTHORITY",
    "LOWERING_PRESETS",
    "MALFORMED_CLOCK",
    "MALFORMED_DECLARATION",
    "MALFORMED_EVENT",
    "MALFORMED_FRAME_MAP",
    "MALFORMED_GROUPING",
    "MIDI_TIME_AUTHORITY",
    "MOVEMENT_CURVE_NO_ONSET_CLAIM",
    "MULTIPLE_PASSES",
    "NAMED_TIME_AUTHORITY_REFUSALS",
    "NON_CONSTANT_SPEED",
    "ONE_TO_MANY_FRAME_MAP",
    "OPTICAL_FLOW_TIME_AUTHORITY",
    "OUTSIDE_POLICIES",
    "PADDING_POLICIES",
    "REDUCERS",
    "UNDECLARED_PADDING_POLICY",
    "UNKNOWN_EVENT_ASSIGNMENT",
    "UNKNOWN_LOWERING_PRESET",
    "UNKNOWN_REDUCER",
    "UNKNOWN_SIGNAL_KIND",
    "UNKNOWN_TIME_AUTHORITY",
    "VFR_TIME_AUTHORITY",
    "CellValue",
    "TimeMap",
    "TimingClock",
    "TimingDeclaration",
    "TimingEvent",
    "TimingProjection",
    "TimingRefusal",
    "TimingTarget",
    "project_timing",
    "reduce_values",
    "validate_time_authority",
    "validate_time_map",
]

# ---------------------------------------------------------------------------
# Refusal codes — one stable code per condition, never a silent default
# ---------------------------------------------------------------------------

OPTICAL_FLOW_TIME_AUTHORITY = "optical_flow_time_authority"
MIDI_TIME_AUTHORITY = "midi_time_authority"
VFR_TIME_AUTHORITY = "vfr_time_authority"
LIVE_OSC_TIME_AUTHORITY = "live_osc_time_authority"
UNKNOWN_TIME_AUTHORITY = "unknown_time_authority"
NON_CONSTANT_SPEED = "non_constant_speed"
MULTIPLE_PASSES = "multiple_passes"
MALFORMED_FRAME_MAP = "malformed_frame_map"
ONE_TO_MANY_FRAME_MAP = "frame_map_not_one_to_one"
UNDECLARED_PADDING_POLICY = "undeclared_padding_policy"
MALFORMED_GROUPING = "malformed_grouping"
AMBIGUOUS_GROUPING = "ambiguous_grouping"
UNKNOWN_REDUCER = "unknown_reducer"
UNKNOWN_LOWERING_PRESET = "unknown_lowering_preset"
UNKNOWN_SIGNAL_KIND = "unknown_signal_kind"
UNKNOWN_EVENT_ASSIGNMENT = "unknown_event_assignment"
MALFORMED_DECLARATION = "malformed_declaration"
MALFORMED_CLOCK = "malformed_clock"
MALFORMED_EVENT = "malformed_event"


class TimingRefusal(ValueError):
    """A refusal with a stable ``code``, the ``controls`` involved and one ``remedy``.

    Nothing is approximated and nothing is defaulted: an unsupported declaration
    stops the consumer rather than producing a plausible coefficient.
    """

    def __init__(self, code: str, controls: str, remedy: str) -> None:
        self.code = code
        self.controls = controls
        self.remedy = remedy
        super().__init__(f"{code}: {controls}; remedy: {remedy}")


# ---------------------------------------------------------------------------
# Declared time authorities
# ---------------------------------------------------------------------------

DECODED_AUDIO = "decoded_audio"
CFR_VIDEO_FRAMES = "cfr_video_frames"

SUPPORTED_TIME_AUTHORITIES: tuple[str, ...] = (DECODED_AUDIO, CFR_VIDEO_FRAMES)
"""The authorities v1 exact sync admits. The set is **open** — a producer declares
its own authority — but a value outside this tuple is refused by name."""

EXACT_SYNC = "exact_sync"
MOVEMENT_CURVE_NO_ONSET_CLAIM = "movement_curve_no_onset_claim"

ADMISSION_BY_AUTHORITY: dict[str, str] = {
    DECODED_AUDIO: EXACT_SYNC,
    CFR_VIDEO_FRAMES: MOVEMENT_CURVE_NO_ONSET_CLAIM,
}
"""The admission each supported authority records. The rehearsal movement curve is
admitted with a frame-index time authority and makes **no** onset-accuracy claim,
because the analyser is MOD-10."""

NAMED_TIME_AUTHORITY_REFUSALS: dict[str, tuple[str, str]] = {
    "optical_flow": (
        OPTICAL_FLOW_TIME_AUTHORITY,
        "bring an optical-flow authority that states its own frame correspondence, "
        "or bind from a decoded_audio signal",
    ),
    "midi": (
        MIDI_TIME_AUTHORITY,
        "bring a MIDI authority with an explicit tempo map, or measure the events "
        "onto decoded_audio first",
    ),
    "vfr_video_frames": (
        VFR_TIME_AUTHORITY,
        "re-time the source to a constant frame rate and declare cfr_video_frames, "
        "or bring a timestamp-aware VFR authority",
    ),
    "live_osc": (
        LIVE_OSC_TIME_AUTHORITY,
        "capture the live OSC stream into an authorized audio range and bind from "
        "decoded_audio",
    ),
}
"""The four authorities v1 refuses **by name**, each with its own code and the one
remedy the refusal offers. Exact sync is refused rather than approximated."""

REDUCERS: tuple[str, ...] = ("peak", "mean", "center")
"""The reductions a target may ask for. Read from the target descriptor only."""

LOWERING_PRESETS: tuple[str, ...] = ("scalar_per_frame", "scalar_per_h3_group")
"""The scalar presets this fixture lowers into (T29 names the full set)."""

EVENT_ASSIGNMENTS: tuple[str, ...] = ("floor", "half_up")
"""How a fractional canvas frame is assigned. The V1 slice declares ``floor``: a
sample at 17,000 of 48 kHz is frame 8.5, which floors to H3 group 2."""

PADDING_POLICIES: tuple[str, ...] = ("none", "trim_tail")
"""How sampled frames past the visible canvas are accounted for. Never inferred."""

OUTSIDE_POLICIES: tuple[str, ...] = ("clamp", "refuse")
"""What a sample outside the map's canvas does. ``clamp`` places it on the last
visible canvas frame; ``refuse`` rejects it. v1 clamps by default, because a map is
malformed when it cannot place a *visible* canvas frame, not when a sample lands
past its end (RS1.6). Never inferred: the map declares it."""


def validate_time_authority(authority: str) -> str:
    """Return the admission the declared authority earns, or refuse by name."""

    if authority in ADMISSION_BY_AUTHORITY:
        return ADMISSION_BY_AUTHORITY[authority]
    refusal = NAMED_TIME_AUTHORITY_REFUSALS.get(authority)
    if refusal is not None:
        code, remedy = refusal
        raise TimingRefusal(code, f"declared time_authority={authority!r}", remedy)
    raise TimingRefusal(
        UNKNOWN_TIME_AUTHORITY,
        f"declared time_authority={authority!r}",
        "declare one of " + ", ".join(SUPPORTED_TIME_AUTHORITIES),
    )


# ---------------------------------------------------------------------------
# The declared signal and the host clock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimingEvent:
    """One authored point: an event, or a curve key, with its own identity."""

    id: str
    at: int
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise TimingRefusal(MALFORMED_EVENT, "an event id must be a non-empty string",
                                "give every event a stable id; identity is what lineage reports")
        if type(self.at) is not int or self.at < 0:
            raise TimingRefusal(MALFORMED_EVENT, f"event {self.id!r} at={self.at!r}",
                                "declare a non-negative integer tick on the authority's own clock")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TimingRefusal(MALFORMED_EVENT, f"event {self.id!r} value={self.value!r}",
                                "declare a finite number; a scalar is never an object or a string")
        if not math.isfinite(float(self.value)):
            raise TimingRefusal(MALFORMED_EVENT, f"event {self.id!r} value={self.value!r}",
                                "declare a finite number; never default or coerce a non-finite value")


@dataclass(frozen=True)
class TimingDeclaration:
    """What the producer declares about its signal.

    Only the declaration is read: the consumer never inspects the producer's type,
    module or action name to decide whether sync is possible.

    ``rate`` is the signal's declared ``timebase`` rate and is the **only** tick
    rate: the worked example places the 48 kHz sample at 17,000 on canvas frame
    8.5. ``observation_resolution`` is the producer's own observation grid, never
    the tick rate (RS1.4) — read as the tick rate it put the same sample on canvas
    frame 850 and refused the worked example outright.
    """

    id: str
    kind: str
    quantity: str
    time_authority: str
    rate: Fraction
    observation_resolution: int = 1

    def __post_init__(self) -> None:
        if self.kind not in ("events", "curve"):
            raise TimingRefusal(UNKNOWN_SIGNAL_KIND, f"declared kind={self.kind!r}",
                                "declare 'events' or 'curve'")
        if not isinstance(self.rate, Fraction) or self.rate <= 0:
            raise TimingRefusal(
                MALFORMED_DECLARATION,
                f"rate={self.rate!r}",
                "declare the positive rational rate of the signal's own timebase",
            )
        if type(self.observation_resolution) is not int or self.observation_resolution < 1:
            raise TimingRefusal(
                MALFORMED_DECLARATION,
                f"observation_resolution={self.observation_resolution!r}",
                "declare a positive integer observation grid",
            )


@dataclass(frozen=True)
class TimingClock:
    """The host clock. v1 exact sync needs a constant positive speed and one pass.

    Both frame rates are **exact rationals**, so ``24000/1001`` is expressible
    without a float approximation (RS1.5). ``speed`` is a positive rational
    **divisor** shared with the colour consumer: at ``s`` one canvas frame spans
    ``s`` units of the source's own time, so the placement divides by it (RS1.4).
    """

    canvas_fps: Fraction | int
    sampled_fps: Fraction | int
    speed: Fraction = Fraction(1)
    constant_speed: bool = True
    passes: int = 1

    def __post_init__(self) -> None:
        for name in ("canvas_fps", "sampled_fps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
                raise TimingRefusal(
                    MALFORMED_CLOCK, f"{name}={value!r}",
                    "declare an exact positive rational frame rate",
                )
            object.__setattr__(self, name, Fraction(value))
        if self.canvas_fps <= 0 or self.sampled_fps <= 0:
            raise TimingRefusal(
                MALFORMED_CLOCK,
                f"canvas_fps={self.canvas_fps!r} sampled_fps={self.sampled_fps!r}",
                "declare positive rational frame rates",
            )
        if not self.constant_speed or self.speed <= 0:
            raise TimingRefusal(
                NON_CONSTANT_SPEED,
                f"constant_speed={self.constant_speed!r} speed={self.speed!r}",
                "resample to a constant positive speed and declare it as a rational rate",
            )
        if self.passes != 1:
            raise TimingRefusal(
                MULTIPLE_PASSES,
                f"passes={self.passes!r}",
                "keep v1 exact sync to a single pass; a second pass is a separate resolution",
            )


# ---------------------------------------------------------------------------
# The host-supplied frame map and grouping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeMap:
    """The host's sampled-frame time map and grouping.

    ``time_map[sampled]`` is the canvas frame that sampled frame shows, in the
    pack's existing ``time_map`` direction (``length`` counts sampled frames and
    includes the internal trim tail). ``groups`` is the host's own H3 grouping of
    sampled frames: a tuple of sampled-frame tuples covering ``0..length-1`` once
    each.

    One canvas frame may be shown by several sampled frames only where the host's
    own rates derive the repeat (the sampled clock is finer than the canvas clock)
    or where the producer declares a hold (``holds``) — one rule, shared with the
    colour consumer through the same vector set (RS1.6). Every other repeat is
    refused before anything is sampled.
    """

    length: int
    time_map: tuple[int, ...]
    arrangement: str
    groups: tuple[tuple[int, ...], ...]
    visible: int | None = None
    padding: str = "none"
    holds: tuple[int, ...] = ()
    canvas_fps: Fraction | int = 24
    sampled_fps: Fraction | int = 24
    outside: str = "clamp"

    @property
    def visible_frames(self) -> int:
        """Canvas frames the renderer shows (the sampled tail is padding)."""

        return self.visible if self.visible is not None else max(self.time_map) + 1

    def canvas_at(self, sampled: int) -> int:
        """The canvas frame the host's declared rates derive for a sampled frame."""

        value = Fraction(sampled) * Fraction(self.canvas_fps) / Fraction(self.sampled_fps)
        return value.numerator // value.denominator

    def rate_derived_repeat(self, sampled: int) -> bool:
        """Whether the host's own rates repeat the previous canvas frame here.

        A sampled clock finer than the canvas clock derives the repeat: 48 sampled
        frames per second over a 24 fps canvas show every canvas frame twice.
        """

        return sampled > 0 and self.canvas_at(sampled) == self.canvas_at(sampled - 1)

    def reading_for(self, canvas: int) -> int:
        """The sampled frame a canvas frame reads: the first one that shows it.

        This is what recovers a strictly increasing map from a declared hold: the
        HP-4 example ``(0, 1, 1, 2)`` reads back as ``[0, 1, 3]``.
        """

        for sampled, target in enumerate(self.time_map):
            if target == canvas:
                return sampled
        raise TimingRefusal(
            MALFORMED_FRAME_MAP,
            f"canvas_frame={canvas}",
            "sweep every visible canvas frame; an unsampled frame has no cue to place",
        )

    def readings(self) -> tuple[int, ...]:
        """The canvas-indexed reading map (the one-to-one recovery of ``time_map``)."""

        return tuple(self.reading_for(canvas) for canvas in range(self.visible_frames))

    def cell_of(self, sampled: int) -> int:
        """The host group index containing a sampled frame."""

        matches = [cell for cell, group in enumerate(self.groups) if sampled in group]
        if not matches:
            raise TimingRefusal(
                MALFORMED_GROUPING,
                f"sampled_frame={sampled}",
                "group every sampled frame, including the trim tail",
            )
        if len(matches) > 1:
            raise TimingRefusal(
                AMBIGUOUS_GROUPING,
                f"sampled_frame={sampled} cells={matches}",
                "give every sampled frame exactly one group",
            )
        return matches[0]


def validate_time_map(frame_map: TimeMap) -> None:
    """Refuse a malformed map, an undeclared repeat or an undeclared padding tail.

    Runs before any sampling, so a one-to-many canvas-to-sampled map is refused by
    name rather than discovered half way through a reduction (T33).
    """

    if type(frame_map.length) is not int or frame_map.length < 1 \
            or len(frame_map.time_map) != frame_map.length:
        raise TimingRefusal(
            MALFORMED_FRAME_MAP,
            f"length={frame_map.length!r} entries={len(frame_map.time_map)}",
            "declare a positive sampled length that matches its time map",
        )
    if not frame_map.arrangement:
        raise TimingRefusal(MALFORMED_FRAME_MAP, "arrangement is empty",
                            "name the native or continuation arrangement the map came from")
    if any(type(target) is not int or target < 0 for target in frame_map.time_map):
        raise TimingRefusal(MALFORMED_FRAME_MAP, f"time_map={frame_map.time_map!r}",
                            "use non-negative integer canvas frames")
    if any(b < a for a, b in zip(frame_map.time_map, frame_map.time_map[1:])):
        raise TimingRefusal(MALFORMED_FRAME_MAP, f"time_map={frame_map.time_map!r}",
                            "keep the map non-decreasing; a sampled frame cannot rewind the canvas")

    if frame_map.outside not in OUTSIDE_POLICIES:
        raise TimingRefusal(
            MALFORMED_FRAME_MAP,
            f"outside={frame_map.outside!r}",
            "declare one of " + ", ".join(OUTSIDE_POLICIES),
        )

    # One canvas frame shown by several sampled frames is admissible only where the
    # host's rates derive the repeat or the producer declares a hold — the same rule
    # the colour consumer applies from the other side of the relation (RS1.6). The
    # refusal carries exactly one code, never two spellings of one condition.
    for sampled, target in enumerate(frame_map.time_map):
        if not sampled or target != frame_map.time_map[sampled - 1]:
            continue
        if frame_map.rate_derived_repeat(sampled) or target in frame_map.holds:
            continue
        raise TimingRefusal(
            ONE_TO_MANY_FRAME_MAP,
            f"canvas_frame={target} sampled_frames="
            f"({frame_map.time_map.index(target)}, {sampled})",
            "declare the repeat as a hold, or let the host's own frame rates derive it",
        )

    visible = frame_map.visible_frames
    padding_entries = [target for target in frame_map.time_map if target >= visible]
    if frame_map.padding not in PADDING_POLICIES:
        raise TimingRefusal(
            UNDECLARED_PADDING_POLICY,
            f"padding={frame_map.padding!r}",
            "declare one of " + ", ".join(PADDING_POLICIES),
        )
    if padding_entries:
        native = smallest_h3_run_at_least(visible)
        declared = native - visible
        if frame_map.padding != "trim_tail" or frame_map.length != native \
                or len(padding_entries) != declared:
            raise TimingRefusal(
                UNDECLARED_PADDING_POLICY,
                f"padding={frame_map.padding!r} sampled={frame_map.length} "
                f"visible={visible} native={native}",
                f"declare padding='trim_tail' with {declared} trailing sampled frames "
                f"for {visible} visible frames",
            )

    for canvas in range(visible):
        if canvas not in frame_map.time_map:
            raise TimingRefusal(
                MALFORMED_FRAME_MAP,
                f"canvas_frame={canvas} is in no sampled frame",
                "sweep every visible canvas frame; an unsampled frame has no cue to place",
            )

    seen: dict[int, int] = {}
    for cell, group in enumerate(frame_map.groups):
        if not group:
            raise TimingRefusal(MALFORMED_GROUPING, f"cell={cell} is empty",
                                "group at least one sampled frame per cell")
        for sampled in group:
            if type(sampled) is not int or sampled < 0 or sampled >= frame_map.length:
                raise TimingRefusal(MALFORMED_GROUPING, f"cell={cell} sampled_frame={sampled!r}",
                                    "group only sampled frames inside the map")
            if sampled in seen:
                raise TimingRefusal(
                    AMBIGUOUS_GROUPING,
                    f"sampled_frame={sampled} cells=({seen[sampled]}, {cell})",
                    "give every sampled frame exactly one group",
                )
            seen[sampled] = cell
    missing = [sampled for sampled in range(frame_map.length) if sampled not in seen]
    if missing:
        raise TimingRefusal(MALFORMED_GROUPING, f"ungrouped sampled_frames={tuple(missing)!r}",
                            "group every sampled frame, including the trim tail")


# ---------------------------------------------------------------------------
# The consumer's own target descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimingTarget:
    """The consumer's target descriptor: what is controlled and how it reduces.

    ``reduction`` and ``event_assignment`` are read from the **target**. The
    producer never declares how a fractional canvas frame is assigned, and two
    targets over one signal keep their own reduction (RS1.4).

    ``reduction`` is required. It is never defaulted and never read from the
    signal, so two targets over one signal keep their own reductions.
    """

    name: str
    reduction: str
    lowering: str
    event_assignment: str = "floor"

    def __post_init__(self) -> None:
        if not self.name:
            raise TimingRefusal(MALFORMED_DECLARATION, "target name is empty",
                                "give the target its pack-namespaced name")
        if self.reduction not in REDUCERS:
            raise TimingRefusal(
                UNKNOWN_REDUCER,
                f"reduction={self.reduction!r}",
                "declare one of " + ", ".join(REDUCERS) + " in the target descriptor",
            )
        if self.lowering not in LOWERING_PRESETS:
            raise TimingRefusal(
                UNKNOWN_LOWERING_PRESET,
                f"lowering={self.lowering!r}",
                "declare one of " + ", ".join(LOWERING_PRESETS),
            )
        if self.event_assignment not in EVENT_ASSIGNMENTS:
            raise TimingRefusal(
                UNKNOWN_EVENT_ASSIGNMENT,
                f"event_assignment={self.event_assignment!r}",
                "declare one of " + ", ".join(EVENT_ASSIGNMENTS) + " in the target descriptor",
            )


def reduce_values(values: Sequence[float], reduction: str) -> float:
    """Reduce one cell's per-sampled-frame values in sampled-frame order.

    ``values`` is exactly one coefficient per sampled frame of the cell, in
    sampled-frame order — ``initial_value`` where no event lands — so ``peak``
    reads the loudest frame, ``mean`` spreads a pulse over the cell's frame
    count, and ``center`` reads the frame nearest the middle of the cell.
    """

    if reduction == "peak":
        return max(values)
    if reduction == "mean":
        return sum(values) / len(values)
    # `center` is the value at the sampled frame nearest the middle of the cell.
    # An odd count has one middle frame; an even count has none, so the tie breaks
    # to the earlier of the two middle frames: `center` reads frames, never events.
    return values[(len(values) - 1) // 2]


# ---------------------------------------------------------------------------
# The projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellValue:
    """One H3 group's coefficient, with the events that produced it."""

    cell: int
    sampled_frames: tuple[int, ...]
    value: float
    lineage: tuple[str, ...]

    @property
    def carried(self) -> bool:
        """Whether the cell fired no event.

        Its coefficient is the declared ``initial_value`` reduced over the cell's
        own sampled frames, never a neighbouring cell's coefficient carried
        forward.
        """

        return not self.lineage


@dataclass(frozen=True)
class TimingProjection:
    """The lowered timing result: one coefficient per host group."""

    target: str
    reduction: str
    lowering: str
    admission: str
    time_authority: str
    event_assignment: str
    onset_accuracy_claimed: bool
    initial_value: float
    cells: tuple[CellValue, ...]

    def to_dict(self) -> dict[str, Any]:
        """The report: the resolved lowering, the admission and every cell."""

        return {
            "target": self.target,
            "reduction": self.reduction,
            "lowering": self.lowering,
            "admission": self.admission,
            "time_authority": self.time_authority,
            "event_assignment": self.event_assignment,
            "onset_accuracy_claimed": self.onset_accuracy_claimed,
            "initial_value": self.initial_value,
            "cells": [
                {
                    "cell": cell.cell,
                    "sampled_frames": list(cell.sampled_frames),
                    "value": cell.value,
                    "lineage": list(cell.lineage),
                    "carried": cell.carried,
                }
                for cell in self.cells
            ],
        }

    def to_json(self) -> str:
        """Canonical JSON: the same inputs always produce the same bytes."""

        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def cell(self, index: int) -> CellValue:
        return self.cells[index]

    def fired(self) -> tuple[CellValue, ...]:
        """The cells that fired at least one event, in host group order."""

        return tuple(cell for cell in self.cells if not cell.carried)


def _canvas_frame(
    declaration: TimingDeclaration, target: TimingTarget, clock: TimingClock, tick: int
) -> int:
    """Convert one declared tick to a canvas frame with exact rational arithmetic.

    The tick is on the signal's declared ``timebase`` rate — never on the
    producer's ``observation_resolution`` — and ``speed`` is a positive rational
    divisor, so one canvas frame spans ``speed`` units of the source's own time and
    the placement divides by it: the direction the colour consumer uses, so one
    sample lands on one frame in both (RS1.4). Exact rational arithmetic throughout:
    a half frame floors, it never rounds a millisecond.
    """

    value = (
        Fraction(tick)
        * Fraction(clock.canvas_fps)
        / (declaration.rate * Fraction(clock.speed))
    )
    if target.event_assignment == "floor":
        return value.numerator // value.denominator
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def project_timing(
    declaration: TimingDeclaration,
    events: Sequence[TimingEvent],
    *,
    target: TimingTarget,
    clock: TimingClock,
    frame_map: TimeMap,
    initial_value: float = 0.0,
) -> TimingProjection:
    """Lower one declared signal onto the host's groups.

    Order is deliberate: the declared authority, the clock, the target and the
    host map are all validated **before** the first event is placed.
    """

    admission = validate_time_authority(declaration.time_authority)
    validate_time_map(frame_map)

    last_visible = frame_map.visible_frames - 1
    placed: dict[int, list[TimingEvent]] = {}
    for event in sorted(events, key=lambda row: (row.at, row.id)):
        canvas = _canvas_frame(declaration, target, clock, event.at)
        if canvas > last_visible:
            # `outside` is declared, never inferred: `clamp` honours the sample on
            # the last visible canvas frame, so an event past the end still fires —
            # in a visible cell, never in the padding tail (RS1.6).
            if frame_map.outside == "refuse":
                raise TimingRefusal(
                    MALFORMED_FRAME_MAP,
                    f"canvas_frame={canvas} visible={frame_map.visible_frames}",
                    "declare outside='clamp' or place the sample inside the map",
                )
            canvas = last_visible
        placed.setdefault(frame_map.reading_for(canvas), []).append(event)

    cells: list[CellValue] = []
    for cell, group in enumerate(frame_map.groups):
        per_frame: list[float] = []
        lineage: list[str] = []
        for sampled in group:
            rows = placed.get(sampled, [])
            if rows:
                # Collision rule: the events on one sampled frame are reduced with
                # the target's reducer, so the frame contributes exactly one value.
                per_frame.append(
                    reduce_values([float(row.value) for row in rows], target.reduction)
                )
                lineage.extend(row.id for row in rows)
            else:
                per_frame.append(float(initial_value))
        cells.append(
            CellValue(
                cell=cell,
                sampled_frames=group,
                value=reduce_values(per_frame, target.reduction),
                lineage=tuple(lineage),
            )
        )

    return TimingProjection(
        target=target.name,
        reduction=target.reduction,
        lowering=target.lowering,
        admission=admission,
        time_authority=declaration.time_authority,
        event_assignment=target.event_assignment,
        onset_accuracy_claimed=admission == EXACT_SYNC,
        initial_value=float(initial_value),
        cells=tuple(cells),
    )
