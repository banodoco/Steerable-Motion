"""MOD-4 focused proof: the Steerable Motion timing consumer fixtures.

Plan 149 *Composable signals and modulation*, card **MOD-4** ("Prove timing with
two consumers", route X). The Agent half is the deterministic colour consumer
(``tests/packs/rendering/test_audio_reactive_colour.py`` in ``astrid-agent``); this
file is the Steerable Motion half, and it is the focused selector the card names:

    python -m pytest -q tests/packs/steerable_motion/test_timing_fixtures.py

It proves the V1 slice on this side of the join — 48 kHz kicks at samples 3,000,
8,000 and 17,000 placed on the H3 grid, where 17,000 is frame 8.5 and
``event_assignment: floor`` puts it in H3 group 2 while rounding half up would
reach group 3 — together with the cases the card and the RS1 evidence bar name:

* T04 placement, group lineage, and the join with the colour consumer's frames;
* T33 a one-to-many canvas-to-sampled map refused by name before any sampling,
  beside a well-formed one-to-one map that is accepted (and HP-4's hold, the
  declared form of that map: the held frames read one value, the event keeps its
  identity, and neither padding nor the window context creates a beat);
* T11 120 visible frames to 124 sampled frames with an explicit padding policy;
* T12 two events in one output group: declared collision behaviour with lineage
  and no cue shifted for a later group;
* T23 two blend fields with an ordered A/B swap: one reducer, distinct
  identities and a correct report;
* RS1.3 a cell's coefficient is the target's reduction over the cell's own
  sampled frames: a momentary unit pulse reads ``peak`` 1.0 and ``mean`` 0.25, a
  later cell with no event reads its own 0.0 rather than the pulse carried
  forward, and ``center`` reads the sampled frame nearest the middle of the cell,
  the tie going to the earlier of the two middle frames;
* the four named authority refusals with their codes and one remedy each, plus
  the admitted constant-frame-rate rehearsal curve that claims no onset accuracy;
* the reducer read from the consumer's own target descriptor and never inferred
  from the signal or silently defaulted, and byte-identical output for identical
  inputs.

Host facts are read from the pack's own modules — ``h3.generation.still_chunk``
for the H3 1,4,4,4,4 grouping and ``h3.timing.smallest_h3_run_at_least`` for the
native run — so the fixtures never re-derive a host arrangement. Nothing here is
installed, reads media, calls a model or touches a GPU.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h3 import timing_fixture as tf  # noqa: E402
from h3.generation import still_chunk  # noqa: E402
from h3.timing import (  # noqa: E402
    H3_FPS,
    ContinuationTimingError,
    frame_index,
    smallest_h3_run_at_least,
)

# --- The V1 slice -----------------------------------------------------------
RATE = 48000
COLOUR_FPS = 48
KICKS = (tf.TimingEvent("k1", 3000, 1.0),
         tf.TimingEvent("k2", 8000, 0.4),
         tf.TimingEvent("k3", 17000, 1.0))
COLOUR_FRAMES = (3, 8, 17)


def host_groups(sampled: int) -> tuple[tuple[int, ...], ...]:
    """The host's own H3 1,4,4,4,4 grouping of ``sampled`` frames."""

    groups: list[tuple[int, ...]] = []
    frame = 0
    while frame < sampled:
        first, stop = still_chunk(frame)
        groups.append(tuple(range(first, min(stop, sampled))))
        frame = stop
    return tuple(groups)


def linear_map(canvas: int, sampled: int | None = None, *, padding: str = "none") -> tf.TimeMap:
    """A well-formed one-to-one host map, optionally with its native trim tail."""

    length = canvas if sampled is None else sampled
    return tf.TimeMap(length=length, time_map=tuple(range(length)),
                      arrangement="native", groups=host_groups(length),
                      visible=canvas, padding=padding)


def declaration(**overrides) -> tf.TimingDeclaration:
    """The producer's declaration. ``rate`` is the timebase rate, never
    ``observation_resolution`` (RS1.4)."""

    fields = {"id": "kick_events_v1", "kind": "events", "quantity": "kick_onset",
              "time_authority": tf.DECODED_AUDIO, "rate": Fraction(RATE)}
    return tf.TimingDeclaration(**{**fields, **overrides})


def target(reduction: str = "mean", *, lowering: str = "scalar_per_h3_group",
           event_assignment: str = "floor") -> tf.TimingTarget:
    return tf.TimingTarget(name="dials.value@1", reduction=reduction, lowering=lowering,
                           event_assignment=event_assignment)


def clock(**overrides) -> tf.TimingClock:
    fields = {"canvas_fps": H3_FPS, "sampled_fps": H3_FPS}
    return tf.TimingClock(**{**fields, **overrides})


def project(events=KICKS, *, decl=None, tgt=None, clk=None, frame_map=None) -> tf.TimingProjection:
    return tf.project_timing(
        declaration() if decl is None else decl,
        events,
        target=target() if tgt is None else tgt,
        clock=clock() if clk is None else clk,
        frame_map=linear_map(24) if frame_map is None else frame_map,
    )


def canvas_of(tick: int, *, clk=None) -> int:
    """The canvas frame a tick lands on, recomputed here from the declared clock.

    ``speed`` is the rational divisor one canvas frame spans, so the placement
    divides by it — the same direction the colour consumer uses (RS1.4).
    """

    active = clock() if clk is None else clk
    value = Fraction(tick) * active.canvas_fps / (Fraction(RATE) * active.speed)
    return value.numerator // value.denominator


class V1SliceTests(unittest.TestCase):
    """T04: the V1 slice, its group lineage and the join with the colour grid."""

    def test_v1_slice_places_the_kicks_in_h3_groups_1_1_and_2(self):
        projection = project()
        self.assertEqual([(cell.cell, cell.lineage) for cell in projection.fired()],
                         [(1, ("k1", "k2")), (2, ("k3",))])
        self.assertEqual(projection.cell(1).sampled_frames, (1, 2, 3, 4))
        self.assertEqual(projection.cell(2).sampled_frames, (5, 6, 7, 8))

    def test_sample_17000_is_frame_8_5_and_floor_reaches_group_2_where_half_up_reaches_3(self):
        self.assertEqual(Fraction(17000, RATE) * H3_FPS, Fraction(17, 2))
        self.assertEqual(canvas_of(17000), 8)
        half_up = project(KICKS, tgt=target(event_assignment="half_up"))
        self.assertEqual([(cell.cell, cell.lineage) for cell in half_up.fired()],
                         [(1, ("k1", "k2")), (3, ("k3",))])

    def test_the_colour_consumer_frames_join_the_h3_grid(self):
        # The colour consumer changes frames 3, 8 and 17 at 48 fps; on the 24 fps
        # H3 grid the same ticks are 1.5, 4 and 8.5, so they reach H3 groups 1, 1
        # and 2 — the same groups the timing consumer fires.
        joined = [math.floor(Fraction(colour, COLOUR_FPS) * H3_FPS) for colour in COLOUR_FRAMES]
        self.assertEqual(joined, [1, 4, 8])
        frame_map = linear_map(24)
        self.assertEqual([frame_map.cell_of(frame) for frame in joined], [1, 1, 2])
        self.assertEqual([cell.cell for cell in project().fired()], [1, 2])

    def test_the_grouping_and_the_native_run_come_from_the_host_modules(self):
        self.assertEqual(host_groups(24)[:3], ((0,), (1, 2, 3, 4), (5, 6, 7, 8)))
        self.assertEqual(len(host_groups(124)), 37)
        self.assertEqual(smallest_h3_run_at_least(120), 124)


class AuthorityRefusalTests(unittest.TestCase):
    """Refuse on the declared authority, never on the producer's type."""

    def test_named_authorities_are_refused_by_name_with_one_remedy(self):
        for authority, code in (("optical_flow", tf.OPTICAL_FLOW_TIME_AUTHORITY),
                               ("midi", tf.MIDI_TIME_AUTHORITY),
                               ("vfr_video_frames", tf.VFR_TIME_AUTHORITY),
                               ("live_osc", tf.LIVE_OSC_TIME_AUTHORITY)):
            with self.subTest(authority=authority):
                with self.assertRaises(tf.TimingRefusal) as caught:
                    project(decl=declaration(time_authority=authority))
                self.assertEqual(caught.exception.code, code)
                self.assertIn(authority, caught.exception.controls)
                self.assertTrue(caught.exception.remedy)
        self.assertEqual(len(set(tf.NAMED_TIME_AUTHORITY_REFUSALS.values())), 4)

    def test_an_authority_outside_the_admitted_set_is_refused_by_name(self):
        with self.assertRaises(tf.TimingRefusal) as caught:
            project(decl=declaration(time_authority="generated_time_beats"))
        self.assertEqual(caught.exception.code, tf.UNKNOWN_TIME_AUTHORITY)
        self.assertIn("generated_time_beats", caught.exception.controls)
        self.assertIn(tf.DECODED_AUDIO, caught.exception.remedy)
        self.assertEqual(tf.validate_time_authority(tf.DECODED_AUDIO), tf.EXACT_SYNC)
        self.assertEqual(tf.validate_time_authority(tf.CFR_VIDEO_FRAMES),
                         tf.MOVEMENT_CURVE_NO_ONSET_CLAIM)

    def test_the_refusal_keys_on_the_declared_authority_not_the_producer_type(self):
        # One producer (an events signal) under three declarations: exact sync,
        # admitted without an onset claim, and refused by name.
        self.assertEqual(project().admission, tf.EXACT_SYNC)
        self.assertEqual(project(KICKS, decl=declaration(kind="curve")).admission, tf.EXACT_SYNC)
        movement = project(KICKS, decl=declaration(time_authority=tf.CFR_VIDEO_FRAMES))
        self.assertEqual(movement.admission, tf.MOVEMENT_CURVE_NO_ONSET_CLAIM)
        with self.assertRaises(tf.TimingRefusal) as caught:
            project(KICKS, decl=declaration(time_authority="optical_flow"))
        self.assertEqual(caught.exception.code, tf.OPTICAL_FLOW_TIME_AUTHORITY)

    def test_cfr_rehearsal_curve_is_admitted_without_an_onset_claim(self):
        movement = project(KICKS, decl=declaration(kind="curve",
                                                   time_authority=tf.CFR_VIDEO_FRAMES))
        self.assertEqual(movement.lowering, "scalar_per_h3_group")
        self.assertEqual(movement.admission, tf.MOVEMENT_CURVE_NO_ONSET_CLAIM)
        self.assertFalse(movement.onset_accuracy_claimed)
        self.assertTrue(project().onset_accuracy_claimed)

    def test_v1_needs_a_constant_positive_speed_and_a_single_pass(self):
        for bad, code in ((dict(constant_speed=False), tf.NON_CONSTANT_SPEED),
                          (dict(speed=Fraction(0)), tf.NON_CONSTANT_SPEED),
                          (dict(speed=Fraction(-2)), tf.NON_CONSTANT_SPEED),
                          (dict(passes=2), tf.MULTIPLE_PASSES)):
            with self.subTest(**bad):
                with self.assertRaises(tf.TimingRefusal) as caught:
                    clock(**bad)
                self.assertEqual(caught.exception.code, code)

    def test_a_constant_speed_other_than_one_scales_the_placement(self):
        # A 2x clip reaches H3 frame 4 for sample 17,000 (the colour consumer reads
        # canvas 8.5 at 48 fps -> H3 4); a 1/2x clip reaches H3 frame 17.
        frame_map = linear_map(24)
        slow = project(KICKS, clk=clock(speed=Fraction(1, 2)), frame_map=frame_map)
        fast = project(KICKS, clk=clock(speed=Fraction(2)), frame_map=frame_map)
        self.assertEqual(canvas_of(17000, clk=clock(speed=Fraction(1, 2))), 17)
        self.assertEqual(canvas_of(17000, clk=clock(speed=Fraction(2))), 4)
        self.assertEqual([(cell.cell, cell.lineage) for cell in slow.fired()],
                         [(1, ("k1",)), (2, ("k2",)), (5, ("k3",))])
        self.assertEqual([(cell.cell, cell.lineage) for cell in fast.fired()],
                         [(0, ("k1",)), (1, ("k2", "k3"))])


class FrameMapTests(unittest.TestCase):
    """T33 and T11: the host supplies the map, and a repeat must be declared."""

    def test_one_to_many_canvas_to_sampled_map_is_refused_before_any_sampling(self):
        held = tf.TimeMap(length=4, time_map=(0, 1, 1, 2), arrangement="hold",
                          groups=host_groups(4), visible=3)
        with patch.object(tf, "reduce_values", side_effect=AssertionError("sampled")):
            with self.assertRaises(tf.TimingRefusal) as caught:
                project(KICKS, frame_map=held)
        self.assertEqual(caught.exception.code, tf.ONE_TO_MANY_FRAME_MAP)
        self.assertIn("canvas_frame=1", caught.exception.controls)
        self.assertTrue(caught.exception.remedy)

    def test_a_declared_hold_reads_one_value_and_recovers_a_one_to_one_map(self):
        held = tf.TimeMap(length=4, time_map=(0, 1, 1, 2), arrangement="hold",
                         groups=host_groups(4), visible=3, holds=(1,))
        self.assertEqual(held.readings(), (0, 1, 3))
        event = tf.TimingEvent("a", 2000, 0.5)
        projection = tf.project_timing(declaration(), [event], target=target("peak"),
                                       clock=clock(), frame_map=held)
        self.assertEqual(held.reading_for(1), 1)
        self.assertEqual([(cell.cell, cell.lineage, cell.value) for cell in projection.fired()],
                         [(1, ("a",), 0.5)])
        self.assertEqual(projection.cell(0).value, 0.0)
        self.assertTrue(projection.cell(0).carried)

    def test_a_well_formed_one_to_one_map_is_accepted(self):
        projection = project(frame_map=linear_map(24))
        self.assertEqual([cell.cell for cell in projection.cells], list(range(8)))
        self.assertEqual(projection.cell(1).lineage, ("k1", "k2"))
        self.assertEqual(projection.cell(2).lineage, ("k3",))
        self.assertEqual([cell.lineage for cell in projection.cells if cell.carried],
                         [()] * 6)

    def test_a_malformed_map_is_refused_by_name(self):
        malformed = (replace(linear_map(24), length=3),
                     replace(linear_map(24), arrangement=""),
                     replace(linear_map(24), time_map=(0, -1) + tuple(range(2, 24))),
                     tf.TimeMap(length=2, time_map=(0, 2), arrangement="native",
                                groups=((0,), (1,)), visible=3))
        for frame_map in malformed:
            with self.subTest(frame_map=frame_map):
                with self.assertRaises(tf.TimingRefusal) as caught:
                    project(frame_map=frame_map)
                self.assertEqual(caught.exception.code, tf.MALFORMED_FRAME_MAP)

    def test_an_undeclared_padding_tail_is_refused_by_name(self):
        visible, sampled = 120, smallest_h3_run_at_least(120)
        declared = tf.TimeMap(length=sampled, time_map=tuple(range(sampled)),
                              arrangement="continuation", groups=host_groups(sampled),
                              visible=visible, padding="trim_tail")
        self.assertEqual(declared.length - declared.visible_frames, 4)
        self.assertEqual([cell.lineage for cell in project(frame_map=declared).fired()],
                         [("k1", "k2"), ("k3",)])
        with self.assertRaises(tf.TimingRefusal) as caught:
            project(frame_map=replace(declared, padding="none"))
        self.assertEqual(caught.exception.code, tf.UNDECLARED_PADDING_POLICY)

    def test_every_visible_frame_is_swept_and_a_group_is_never_ambiguous(self):
        sampled = smallest_h3_run_at_least(120)
        frame_map = tf.TimeMap(length=sampled, time_map=tuple(range(sampled)),
                               arrangement="continuation", groups=host_groups(sampled),
                               visible=120, padding="trim_tail")
        self.assertEqual(sorted(frame_map.readings()), list(range(frame_map.visible_frames)))
        with self.assertRaises(tf.TimingRefusal) as caught:
            project(events=[tf.TimingEvent("x", 500, 1.0)],
                    frame_map=replace(frame_map, groups=frame_map.groups + ((0,),)))
        self.assertEqual(caught.exception.code, tf.AMBIGUOUS_GROUPING)
        with self.assertRaises(tf.TimingRefusal) as caught:
            project(events=[tf.TimingEvent("x", 500, 1.0)],
                    frame_map=replace(frame_map, groups=frame_map.groups[:-1]))
        self.assertEqual(caught.exception.code, tf.MALFORMED_GROUPING)


class ReducerTests(unittest.TestCase):
    """T12 and T23: collisions keep lineage, and the target owns the reducer."""

    COLLIDING = (tf.TimingEvent("e2", 20999, 0.75), tf.TimingEvent("e1", 20000, 0.25))
    LATER = tf.TimingEvent("e3", 30000, 1.0)

    def test_two_events_in_one_group_keep_lineage_in_tick_order(self):
        projection = project(self.COLLIDING, tgt=target("mean"))
        cell = projection.cell(3)
        self.assertEqual((canvas_of(20000), canvas_of(20999)), (10, 10))
        self.assertEqual(cell.lineage, ("e1", "e2"))
        # The collision rule gives the single frame both events land on one value
        # (0.25 and 0.75 reduce to 0.5), and the cell then reduces over its own
        # four sampled frames (9, 10, 11, 12), two of which are silent.
        self.assertEqual(cell.sampled_frames, (9, 10, 11, 12))
        self.assertEqual(cell.value, tf.reduce_values([0.0, 0.5, 0.0, 0.0], "mean"))
        self.assertEqual(cell.value, 0.125)
        self.assertEqual([row.value for row in self.COLLIDING], [0.75, 0.25])

    def test_a_collision_never_shifts_a_later_group_or_defers_a_cue(self):
        alone = project((self.LATER,))
        both = project(self.COLLIDING + (self.LATER,))
        self.assertEqual(canvas_of(30000), 15)
        self.assertEqual([(cell.cell, cell.lineage, cell.value) for cell in both.fired()],
                         [(3, ("e1", "e2"), 0.125), (4, ("e3",), 0.25)])
        self.assertEqual((alone.cell(4).lineage, alone.cell(4).value),
                         (both.cell(4).lineage, both.cell(4).value))
        self.assertEqual([cell.cell for cell in alone.fired()], [4])

    def test_the_reducer_is_supplied_by_the_target_descriptor(self):
        values = {reduction: project(self.COLLIDING, tgt=target(reduction)).cell(3).value
                  for reduction in tf.REDUCERS}
        self.assertEqual(values, {"peak": 0.75, "mean": 0.125, "center": 0.25})
        self.assertEqual(project(self.COLLIDING, tgt=target("peak")).reduction, "peak")

    def test_the_reducer_is_never_inferred_from_the_signal(self):
        baseline = project(self.COLLIDING, tgt=target("mean"))
        other = declaration(quantity="snare_onset", kind="curve")
        self.assertEqual(project(self.COLLIDING, decl=other, tgt=target("mean")).to_json(),
                         baseline.to_json())
        self.assertNotEqual(project(self.COLLIDING, tgt=target("peak")).to_json(),
                            baseline.to_json())

    def test_the_reducer_is_required_and_never_defaulted(self):
        with self.assertRaises(TypeError):
            tf.TimingTarget(name="dials.value@1", lowering="scalar_per_h3_group")
        base = {"name": "dials.value@1", "reduction": "mean", "lowering": "scalar_per_h3_group"}
        for bad, code in ((dict(reduction="loudest"), tf.UNKNOWN_REDUCER),
                          (dict(lowering="scalar_per_token"), tf.UNKNOWN_LOWERING_PRESET),
                          (dict(name=""), tf.MALFORMED_DECLARATION)):
            with self.subTest(**bad):
                with self.assertRaises(tf.TimingRefusal) as caught:
                    tf.TimingTarget(**{**base, **bad})
                self.assertEqual(caught.exception.code, code)

    def test_two_blend_fields_swap_order_under_one_reducer(self):
        swapped = (tf.TimingEvent("b", 20000, 0.75), tf.TimingEvent("a", 20999, 0.25))
        report = project(self.COLLIDING, tgt=target("center"))
        other = project(swapped, tgt=target("center"))
        self.assertEqual((report.reduction, other.reduction), ("center", "center"))
        self.assertEqual(report.to_dict()["cells"][3]["lineage"], ["e1", "e2"])
        self.assertEqual(other.to_dict()["cells"][3]["lineage"], ["b", "a"])
        self.assertEqual(report.to_dict()["cells"][3]["value"], 0.25)
        self.assertEqual(other.to_dict()["cells"][3]["value"], 0.75)

    def test_the_projection_is_byte_identical_for_the_same_inputs(self):
        first, second = project(self.COLLIDING), project(self.COLLIDING)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertEqual(first.digest(), second.digest())
        self.assertNotEqual(first.digest(), project(self.COLLIDING, tgt=target("peak")).digest())


class SampledFrameReductionTests(unittest.TestCase):
    """RS1.3: a cell reduces over its own sampled frames, never over its events."""

    PULSE = (tf.TimingEvent("pulse", 17000, 1.0),)

    def test_a_unit_pulse_reads_peak_1_and_mean_a_quarter_of_its_four_frame_group(self):
        # Sample 17,000 of 48 kHz is H3 frame 8.5, so `floor` puts it on H3 frame
        # 8 and in group 2, whose four sampled frames are (5, 6, 7, 8): one frame
        # fires and three are silent. The old reduction read the pulse itself, so
        # every reducer read 1.0; the frame reduction reads the cell.
        self.assertEqual(project(self.PULSE, tgt=target("peak")).cell(2).sampled_frames,
                         (5, 6, 7, 8))
        self.assertEqual(project(self.PULSE, tgt=target("peak")).cell(2).value, 1.0)
        self.assertEqual(project(self.PULSE, tgt=target("mean")).cell(2).value, 0.25)

    def test_a_later_group_with_no_event_reads_its_own_zero_frames_not_a_carried_pulse(self):
        mean = project(self.PULSE, tgt=target("mean"))
        peak = project(self.PULSE, tgt=target("peak"))
        self.assertEqual([cell.cell for cell in mean.fired()], [2])
        self.assertEqual((mean.cell(2).value, mean.cell(3).value), (0.25, 0.0))
        self.assertEqual((peak.cell(2).value, peak.cell(3).value), (1.0, 0.0))
        later = mean.cell(3)
        self.assertEqual(later.sampled_frames, (9, 10, 11, 12))
        self.assertEqual(later.lineage, ())
        self.assertTrue(later.carried)

    def test_the_reduction_input_is_one_value_per_sampled_frame_of_the_cell(self):
        # The V1 slice's group 1 is frames (1, 2, 3, 4): k1 fires frame 1, k2
        # fires frame 4, and frames 2 and 3 are silent. The Agent colour consumer
        # builds this same list for the same cell (`signal_colour._cell_values`),
        # which is the agreement RS1.3 asks for between the two consumers.
        projection = project()
        self.assertEqual(projection.cell(1).sampled_frames, (1, 2, 3, 4))
        self.assertEqual(projection.cell(1).value,
                         tf.reduce_values([1.0, 0.0, 0.0, 0.4], "mean"))
        self.assertEqual(projection.cell(1).value, 0.35)
        self.assertEqual(project(tgt=target("peak")).cell(1).value, 1.0)
        self.assertEqual(project(tgt=target("center")).cell(1).value, 0.0)

    def test_center_reads_the_frame_nearest_the_middle_and_ties_to_the_earlier_one(self):
        # An odd cell has one middle frame; an even cell has none, so `center`
        # takes the earlier of its two middle frames. It reads a sampled frame's
        # value, never a position in the event list.
        self.assertEqual(tf.reduce_values([0.1, 0.2, 0.3], "center"), 0.2)
        self.assertEqual(tf.reduce_values([0.1, 0.2, 0.3, 0.4], "center"), 0.2)
        self.assertEqual(tf.reduce_values([0.0, 0.4, 0.1, 0.0], "center"), 0.4)
        self.assertEqual(tf.reduce_values([0.1, 0.2, 0.3, 0.4, 0.5], "center"), 0.3)
        # The V1 slice's four-frame group 1 has no event on its earlier middle
        # frame (frame 2), so `center` reads 0.0 rather than frame 4's 0.4.
        self.assertEqual(project(tgt=target("center")).cell(1).value, 0.0)
        self.assertEqual(project(ReducerTests.COLLIDING, tgt=target("center")).cell(3).value,
                         0.25)
        self.assertEqual(project(ReducerTests.COLLIDING, tgt=target("peak")).cell(3).value,
                         0.75)



# ---------------------------------------------------------------------------
# The shared vector set: one file, read unchanged by both consumers (RS1.4)
# ---------------------------------------------------------------------------

VECTORS = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "plan149-timing-vectors.json")
    .read_text(encoding="utf-8")
)


def rate(pair) -> Fraction:
    return Fraction(pair[0], pair[1])


def declaration_from(envelope: dict) -> tf.TimingDeclaration:
    """The producer's declaration: the tick rate is the declared timebase rate."""

    return tf.TimingDeclaration(
        id=envelope["id"], kind=envelope["kind"], quantity=envelope["quantity"],
        time_authority=envelope["time_authority"],
        rate=rate(envelope["timebase"]["rate"]),
        observation_resolution=envelope["observation_resolution"])


def events_from(envelope: dict) -> tuple[tf.TimingEvent, ...]:
    return tuple(tf.TimingEvent(str(sample["id"]), sample["at"], sample["value"])
                 for sample in envelope["events"])


def target_from(spec: dict) -> tf.TimingTarget:
    """The contract fields are shared; the target's name and lowering preset are
    the consumer's own."""

    return tf.TimingTarget(name=spec["h3"]["target"], reduction=spec["reduction"],
                           lowering=spec["h3"]["lowering"],
                           event_assignment=spec["event_assignment"])


def clock_from(spec: dict) -> tf.TimingClock:
    return tf.TimingClock(canvas_fps=rate(spec["canvas_fps"]),
                          sampled_fps=rate(spec["sampled_fps"]),
                          speed=rate(spec["speed"]),
                          constant_speed=spec["constant_speed"], passes=spec["passes"])


def map_from(spec: dict) -> tf.TimeMap:
    length = spec["length"]
    return tf.TimeMap(length=length, time_map=tuple(range(length)),
                      arrangement=spec["arrangement"], groups=host_groups(length),
                      visible=spec["visible"], padding=spec["padding"],
                      holds=tuple(spec["holds"]))


class SharedVectorTests(unittest.TestCase):
    def test_the_shared_vectors_place_the_same_groups_lineage_and_values(self):
        for vector in VECTORS["vectors"]:
            with self.subTest(vector=vector["name"]):
                envelope = VECTORS["envelopes"][vector["envelope"]]

                projection = tf.project_timing(
                    declaration_from(envelope), events_from(envelope),
                    target=target_from(vector["target"]),
                    clock=clock_from(vector["h3"]["clock"]),
                    frame_map=map_from(vector["h3"]["frame_map"]))
                fired = [(cell.cell, list(cell.lineage), round(cell.value, 10))
                         for cell in projection.fired()]
                self.assertEqual(fired, [(cell, lineage, round(value, 10))
                                         for cell, lineage, value in vector["expect"]["groups"]])
                self.assertEqual(projection.onset_accuracy_claimed,
                                 vector["expect"]["onset_accuracy_claimed"])

    def test_sample_17000_lands_on_the_same_h3_frame_in_both_consumers(self):
        for vector in VECTORS["vectors"]:
            with self.subTest(vector=vector["name"]):
                envelope = VECTORS["envelopes"][vector["envelope"]]
                canvas = tf._canvas_frame(declaration_from(envelope),
                                          target_from(vector["target"]),
                                          clock_from(vector["h3"]["clock"]), 17000)
                self.assertEqual(canvas, vector["expect"]["h3_frame_of_17000"])

    def test_the_tick_rate_is_the_timebase_rate_not_the_observation_resolution(self):
        envelope = VECTORS["envelopes"]["v1_kicks"]
        declaration = declaration_from(envelope)
        self.assertEqual(declaration.rate, Fraction(48000))
        self.assertNotEqual(declaration.rate, declaration.observation_resolution)
        # Reading `observation_resolution` here would have placed the sample on H3
        # frame 850 and refused the worked example.
        self.assertEqual(tf._canvas_frame(declaration, target(), clock(), 17000), 8)
        misread = replace(declaration, rate=Fraction(declaration.observation_resolution))
        self.assertEqual(tf._canvas_frame(misread, target(), clock(), 17000), 850)



class EventAssignmentTests(unittest.TestCase):
    """RS1.4: the target owns the assignment, the producer owns nothing."""

    def test_the_producer_declares_no_event_assignment(self):
        envelope = VECTORS["envelopes"]["v1_kicks"]
        self.assertNotIn("event_assignment", envelope)
        self.assertNotIn("event_assignment", VECTORS["vectors"][0]["expect"])

    def test_the_target_assignment_places_the_fractional_canvas_frame(self):
        half_up = project(KICKS, tgt=target(event_assignment="half_up"))
        self.assertEqual(half_up.event_assignment, "half_up")
        self.assertEqual(canvas_of(17000), 8)
        self.assertEqual([cell.cell for cell in half_up.fired()], [1, 3])
        with self.assertRaises(tf.TimingRefusal) as caught:
            target(event_assignment="nearest")
        self.assertEqual(caught.exception.code, tf.UNKNOWN_EVENT_ASSIGNMENT)


class RationalRateTests(unittest.TestCase):
    """RS1.5: both clocks express rational frame rates exactly, never as floats."""

    def test_the_clock_keeps_24000_1001_exact(self):
        clk = tf.TimingClock(canvas_fps=Fraction(24000, 1001),
                             sampled_fps=Fraction(24000, 1001))
        self.assertEqual(clk.canvas_fps, Fraction(24000, 1001))
        self.assertIsInstance(clk.canvas_fps, Fraction)
        projection = tf.project_timing(declaration(), KICKS, target=target(), clock=clk,
                                       frame_map=linear_map(24))
        self.assertEqual(canvas_of(17000, clk=clk), 8)
        self.assertEqual([cell.cell for cell in projection.fired()], [1, 2])

    def test_frame_index_accepts_a_rational_grid(self):
        self.assertEqual(frame_index(Fraction(30 * 1001, 24000), "path",
                                     fps=Fraction(24000, 1001)), 30)
        self.assertEqual(frame_index(Fraction(1, 24), "path"), 1)
        with self.assertRaises(ContinuationTimingError):
            frame_index(Fraction(1, 50), "path")

    def test_the_shared_rational_vectors_place_every_tick_exactly(self):
        for vector in VECTORS["rational_rates"]:
            with self.subTest(vector=vector["name"]):
                decl = replace(declaration(), rate=rate(vector["rate"]))
                clk = tf.TimingClock(canvas_fps=rate(vector["canvas_fps"]),
                                     sampled_fps=rate(vector["canvas_fps"]))
                self.assertEqual(tf._canvas_frame(decl, target(), clk, vector["tick"]),
                                 vector["expect_frame"])


class FrameMapRuleTests(unittest.TestCase):
    """RS1.6: one frame-map rule, one code per refusal, padding never fires."""
    def time_map_of(self, spec: dict, *, holds=()) -> tf.TimeMap:
        length = len(spec["time_map"])
        return tf.TimeMap(length=length, time_map=tuple(spec["time_map"]),
                          arrangement="native", groups=host_groups(length),
                          visible=spec["visible"], holds=tuple(holds),
                          canvas_fps=rate(spec["canvas_fps"]),
                          sampled_fps=rate(spec["sampled_fps"]))

    def test_the_shared_map_vectors_agree_with_the_colour_consumer(self):
        for vector in VECTORS["frame_maps"]:
            with self.subTest(vector=vector["name"]):
                frame_map = self.time_map_of(vector["h3"], holds=vector["holds"])
                try:
                    tf.validate_time_map(frame_map)
                except tf.TimingRefusal as caught:
                    self.assertEqual(vector["expect"]["status"], "refused")
                    self.assertEqual(caught.code, vector["expect"]["code"])
                    self.assertTrue(caught.remedy)
                    self.assertIn(caught.code, (tf.ONE_TO_MANY_FRAME_MAP,
                                                 tf.MALFORMED_FRAME_MAP))
                else:
                    self.assertEqual(vector["expect"]["status"], "accepted")

    def test_a_48_to_24_many_to_one_map_is_accepted(self):
        # The sampled clock is finer than the canvas clock, so the host's own rates
        # derive the repeat: 48 sampled frames per second show 24 canvas frames.
        spec = next(v for v in VECTORS["frame_maps"] if v["name"] == "48-to-24-many-to-one")
        frame_map = self.time_map_of(spec["h3"], holds=spec["holds"])
        self.assertEqual(frame_map.time_map, (0, 0, 1, 1))
        self.assertTrue(frame_map.rate_derived_repeat(1))
        self.assertEqual(frame_map.readings(), (0, 2))
        tf.validate_time_map(frame_map)

    def test_the_refusal_carries_exactly_one_code(self):
        spec = next(v for v in VECTORS["frame_maps"] if v["name"] == "undeclared-hold-hp4")
        with self.assertRaises(tf.TimingRefusal) as caught:
            tf.validate_time_map(self.time_map_of(spec["h3"], holds=spec["holds"]))
        self.assertEqual(caught.exception.code, tf.ONE_TO_MANY_FRAME_MAP)
        self.assertNotEqual(caught.exception.code, "malformed_frame_map")

    def test_an_event_past_the_last_visible_canvas_frame_never_fires_in_the_padding_tail(self):
        visible, sampled = 120, smallest_h3_run_at_least(120)
        frame_map = tf.TimeMap(length=sampled, time_map=tuple(range(sampled)),
                               arrangement="continuation", groups=host_groups(sampled),
                               visible=visible, padding="trim_tail")
        self.assertEqual((visible, sampled), (120, 124))
        # Sample 60.5 s of 48 kHz is canvas frame 121 of a 120-frame clip: it clamps
        # onto canvas frame 119 and fires there, never in the four-frame padding tail.
        late = tf.TimingEvent("late", 2_904_000, 1.0)
        projection = tf.project_timing(declaration(), [late], target=target("peak"),
                                       clock=clock(), frame_map=frame_map)
        # The 120 visible canvas frames are groups 0-35 (group 35 is the single
        # frame 119); the clamp lands the event there and never in the padding tail.
        self.assertEqual([(cell.cell, cell.sampled_frames) for cell in projection.fired()],
                         [(35, (119,))])
        self.assertEqual(len(projection.cells), 37)
        self.assertEqual(projection.cells[36].sampled_frames, (120, 121, 122, 123))
        self.assertEqual(projection.cells[36].lineage, ())

    def test_a_past_the_end_event_is_clamped_rather_than_refused_as_malformed(self):
        frame_map = linear_map(24)
        late = tf.TimingEvent("late", 2_000_000, 1.0)
        projection = tf.project_timing(declaration(), [late], target=target("peak"),
                                       clock=clock(), frame_map=frame_map)
        self.assertEqual([(cell.cell, cell.lineage) for cell in projection.fired()],
                         [(7, ("late",))])
        self.assertEqual(frame_map.outside, "clamp")
        refused = replace(frame_map, outside="refuse")
        with self.assertRaises(tf.TimingRefusal) as caught:
            tf.project_timing(declaration(), [late], target=target("peak"),
                              clock=clock(), frame_map=refused)
        self.assertEqual(caught.exception.code, tf.MALFORMED_FRAME_MAP)


if __name__ == "__main__":  # pragma: no cover - the card runs pytest
    unittest.main()
