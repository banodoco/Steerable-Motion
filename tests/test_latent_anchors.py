"""Plan 157 LM-4: backed suffix stills inside a preserved prefix continuation.

The sampled origin, the exact multi-owner restoration and the prefix
classification are three views of one timeline. These cases pin each view on
the plan's fixture - 360 delivered prefix frames plus 360 new frames, a 39-frame
context, sampled origin 321 and a 413-frame raw run - with synthetic values
only, and check that a still never moves the audio mask off its context grid.

Run from the repository root:

    python -m pytest -q tests/test_latent_anchors.py
"""
from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

from h3.generation import _prefix_anchor_rows
from h3.timing import temporal_group_index, temporal_group_span

ORIGIN = 321
CONTEXT = 39
RAW = 413


def _still(occurrence, frame, hold="chunk"):
    """One prepared still owner, exactly as ``prepare`` measures it."""
    chunk = list(temporal_group_span(frame))
    return {"occurrence": occurrence, "id": occurrence, "stream": "video", "modality": "image",
            "interval": list(chunk), "source_offset": 0,
            "still": {"occurrence": occurrence, "id": occurrence, "hold": hold,
                      "requested_frame": frame, "snapped_chunk": chunk,
                      "delivered_hold": list(chunk), "requested_frame_count": 720,
                      "delivered_frame_count": 720}}


def _anchors(frames=(538, 611, 695)):
    return _prefix_anchor_rows([_still(f"hold-{index}", frame) for index, frame in enumerate(frames)],
                               origin=ORIGIN, context_frames=CONTEXT, raw_frames=RAW)


class SampledOriginTests(unittest.TestCase):
    """An anchor is delivered intent projected onto the relinked run's clock."""

    def test_anchor_moves_by_the_origin_and_keeps_its_latent_step(self):
        rows = _anchors()
        self.assertEqual([row["delivered_frame"] for row in rows], [538, 611, 695])
        self.assertEqual([row["sampled_frame"] for row in rows], [217, 290, 374])
        self.assertEqual([row["sampled_chunk"] for row in rows], [[215, 219], [287, 291], [372, 376]])
        self.assertEqual([temporal_group_index(row["sampled_frame"]) for row in rows], [64, 86, 110])

    def test_delivered_hold_is_the_exact_owner_the_composer_restores(self):
        self.assertEqual([row["delivered_hold"] for row in _anchors()], [[536, 540], [608, 612], [693, 697]])

    def test_anchors_are_ordered_by_sampled_frame(self):
        rows = _anchors(frames=(695, 538, 611))
        self.assertEqual([row["sampled_frame"] for row in rows], [217, 290, 374])

    def test_context_and_tail_anchors_are_refused(self):
        # The prefix context already owns frames [321, 360); the raw run ends at 734.
        with self.assertRaises(ValueError) as inside:
            _anchors(frames=(340,))
        self.assertIn("the prefix already owns it exactly", str(inside.exception))
        with self.assertRaises(ValueError):
            _anchors(frames=(734,))


class PrefixClassificationTests(unittest.TestCase):
    """Stills own frames inside the suffix; they never redefine the prefix."""

    VIDEO = {"id": "source", "role": "timeline", "modality": "video",
             "resolved_at": {"value": 0}, "resolved_range": [0, 360]}
    STILLS = [{"id": name, "role": "timeline", "modality": "image", "hold": "chunk",
               "resolved_at": {"value": frame}} for name, frame in
              (("hold-0", 538), ("hold-1", 611), ("hold-2", 695))]

    def test_prefix_survives_suffix_stills(self):
        from generation.request_v2 import has_preserved_video_prefix, prefix_video_geometry

        media = [self.VIDEO, *self.STILLS]
        self.assertTrue(prefix_video_geometry(media, 30))
        self.assertTrue(has_preserved_video_prefix(media, 30))

    def test_a_second_video_owner_is_not_a_prefix(self):
        from generation.request_v2 import prefix_video_geometry

        second = {**self.VIDEO, "id": "second", "resolved_at": {"value": 600}, "resolved_range": [0, 48]}
        self.assertFalse(prefix_video_geometry([self.VIDEO, second], 30))
        self.assertFalse(prefix_video_geometry([*self.STILLS], 30))
        self.assertFalse(prefix_video_geometry([self.VIDEO, *self.STILLS], None))

    def test_generated_video_edits_in_the_prefix_are_still_refused(self):
        from generation.request_v2 import continuation_prefix_conflict, prefix_video_geometry

        edited = {**self.VIDEO, "edit": [{"stream": "video", "action": "generate", "strength": 1.0,
                                          "resolved": {"range": [10, 20]}}]}
        media = [edited, *self.STILLS]
        conflict = continuation_prefix_conflict(media, prefix_video_geometry(media, 30), 30)
        self.assertIsNotNone(conflict)
        self.assertIn("overlaps the continuation prefix", conflict)


class SnapshotConditionTests(unittest.TestCase):
    """The admitted requirement condition follows the graph the builder emits."""

    @staticmethod
    def _job(placed):
        return {"placed": placed, "canvas": {"frames": 720}, "conditioning": [], "controls": [],
                "grants": [], "guides": [], "passes": [], "branches": [],
                "sampling": {"steps": 8, "turbo": {"enabled": False}}, "model": {}}

    def _placed(self, *, stills=True, second_video=False):
        rows = [{"occurrence": "source", "id": "source", "stream": "video", "modality": "video",
                 "interval": [0, 360], "source_offset": 0},
                {"occurrence": "source", "id": "source", "stream": "audio", "modality": "video",
                 "interval": [0, 360 * 2000], "source_offset": 0}]
        if stills:
            rows += [{"occurrence": f"hold-{index}", "id": f"hold-{index}", "stream": "video",
                      "modality": "image", "interval": [536, 540], "source_offset": 0,
                      "still": {"hold": "chunk"}} for index in range(1)]
        if second_video:
            rows.append({"occurrence": "other", "id": "other", "stream": "video", "modality": "video",
                         "interval": [400, 448], "source_offset": 0})
        return rows

    def test_suffix_stills_admit_the_prefix_and_the_backed_writer(self):
        from providers.contributions import job_snapshot_facts

        _facts, _kinds, conditions = job_snapshot_facts(self._job(self._placed()))
        self.assertIn("continuation", conditions)
        self.assertIn("prefix_stills", conditions)

    def test_a_plain_prefix_keeps_its_existing_inventory(self):
        from providers.contributions import job_snapshot_facts

        _facts, _kinds, conditions = job_snapshot_facts(self._job(self._placed(stills=False)))
        self.assertEqual(conditions, ["continuation"])

    def test_a_second_video_owner_is_generated_builder(self):
        from providers.contributions import job_snapshot_facts

        _facts, _kinds, conditions = job_snapshot_facts(
            self._job(self._placed(stills=False, second_video=True)))
        self.assertEqual(conditions[0], "generated_builder")
        self.assertNotIn("continuation", conditions)

    def test_the_condition_names_the_pinned_donor_class_only(self):
        from h3.generation import LIMITS

        rows = [row for row in LIMITS["place"]["node_requirements"] if row.get("when") == "prefix_stills"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["classes"], ["MiniMaxH3CustomKeyframesMasked"])
        self.assertEqual(rows[0]["commit"], "361624fb406b63eb6694442eac6c895fc1533a70")


class TakeRangeTests(unittest.TestCase):
    """``drop`` is the whole suffix, split still permissions or not."""

    @staticmethod
    def _composition(generated, protected):
        return {"kind": "steerable_motion_composition",
                "changed_permissions": {"video": generated}, "protected_permissions": {"video": protected}}

    def test_stills_split_the_permissions_without_shortening_the_suffix(self):
        from generation.take import take_range

        composition = self._composition(
            [[15.083333, 16.0], [16.833333, 16.875], [19.5, 19.666667], [21.375, 22.416667],
             [25.458333, 25.75], [28.958333, 30.0]],
            [[0.0, 15.0], [22.333333, 22.5], [25.375, 25.416667], [28.875, 28.916667]])
        self.assertEqual(take_range(composition, lead_in="drop", media_duration=30.0), [15.0, 30.0])

    def test_keep_still_uses_the_stored_media(self):
        from generation.take import take_range

        composition = self._composition([[15.0, 30.0]], [[0.0, 15.0]])
        self.assertEqual(take_range(composition, lead_in="keep", media_duration=30.0), [0.0, 30.0])
        with self.assertRaises(Exception):
            take_range(composition, lead_in="keep", media_duration=None)

    def test_a_generated_job_still_reports_its_one_span(self):
        from generation.take import take_range

        composition = self._composition([[1.0, 2.0]], [])
        self.assertEqual(take_range(composition, lead_in="drop", media_duration=3.0), [1.0, 2.0])

    def test_a_stale_or_short_take_is_refused(self):
        from generation.take import TakeError, take_range

        composition = self._composition([[15.0, 30.0]], [[0.0, 15.0]])
        with self.assertRaises(TakeError):
            take_range(composition, lead_in="drop", media_duration=None)
        with self.assertRaises(TakeError):
            take_range({"kind": "other"}, lead_in="drop", media_duration=30.0)


class AudioGridTests(unittest.TestCase):
    """Only the picture stream gains owners; the context mask stays the model's."""

    def test_the_backed_writer_declares_no_audio_port(self):
        from h3.generation import H3_BACKED_KEYFRAMES_PORTS as ports

        self.assertEqual(ports["native_input_names"][:5],
                         ["latent", "vae", "keyframe_state", "indexing", "crop"])
        self.assertEqual(ports["native_output_types"], ["LATENT"])
        self.assertNotIn("AUDIO", ports["native_input_types"])
        self.assertEqual(len(ports["native_input_names"]), len(ports["native_input_types"]))

    def test_the_prefix_context_keeps_the_audio_context_mask(self):
        from h3.generation import _PrefixContext
        from h3.timing import plan_continuation

        timing = plan_continuation(source_end=15, output_duration=30)
        self.assertEqual((timing.context_frames, timing.raw_extension_frames), (CONTEXT, RAW))
        self.assertEqual((timing.source_frames, timing.requested_new_frames, timing.trim_tail_frames),
                         (360, 360, 14))
        # The anchor channel is picture-only and a plain prefix declares no
        # anchor node, so the audio context mask is never an anchor's business.
        self.assertEqual(_PrefixContext({"occurrence": "source"}, timing, (), ()).node_classes, [])
        self.assertEqual(_PrefixContext({"occurrence": "source"}, timing, (), ({"id": "a"},)).node_classes,
                         ["MiniMaxH3CustomKeyframesMasked"])


class PrefixStillCompileTests(unittest.TestCase):
    """The whole compiler path: remote handoff admits and builds the backed still."""

    @classmethod
    def setUpClass(cls):
        from test_h3_pack_parity import GraphParityTests

        GraphParityTests.setUpClass()
        cls.harness = GraphParityTests("test_prefix_continuation")
        cls.parent = GraphParityTests

    @classmethod
    def tearDownClass(cls):
        cls.parent.tearDownClass()

    def test_a_suffix_still_compiles_onto_the_relinked_run(self):
        still = self.parent.assets["portrait.png"]
        prepared, result, graph = self.harness._compile_case("prefix_stills", {
            "version": 2, "duration": 15, "prompt": "Continue the speaker and hold the still.",
            "output": {"size": [64, 64]},
            "media": [
                {"id": "source", "asset": "source", "role": "timeline", "modality": "video",
                 "at": {"frame": 0}, "range": [0, 5]},
                {"id": "hold-0", "asset": "still_image", "role": "timeline", "modality": "image",
                 "at": {"frame": 240}, "hold": "chunk"},
            ],
            "settings": {},
        }, {"source": self.parent.assets["cont-source.mkv"], "still_image": still})
        anchors = result["capabilities"]["prefix_context"]["anchors"]
        # 120 source frames minus the 39-frame context put the run's origin at 81,
        # so the delivered still at 240 is the graph's own frame 159.
        self.assertEqual([row["delivered_frame"] for row in anchors], [240])
        self.assertEqual(anchors[0]["sampled_frame"], 240 - 81)
        self.assertEqual(anchors[0]["sampled_chunk"], [value - 81 for value in temporal_group_span(240)])
        # The relinked run starts at the origin; the still sits inside it on that
        # same clock and its exact delivered hold is the owner the composer restores.
        prefix_context = result["capabilities"]["prefix_context"]
        self.assertEqual(prefix_context["frame_map"][0], 81)
        self.assertEqual(anchors[0]["delivered_hold"], list(temporal_group_span(240)))
        self.assertEqual(anchors[0]["binding"], f"still_{anchors[0]['occurrence']}")

        writers = {ident: row for ident, row in graph.items()
                   if row["class_type"] == "MiniMaxH3CustomKeyframesMasked"}
        self.assertEqual(list(writers), [f"still_anchor_{anchors[0]['occurrence']}"])
        writer = next(iter(writers.values()))["inputs"]
        self.assertEqual(writer["keyframe_position_1"], 159)
        self.assertEqual(writer["keyframe_state"], '{"count":1,"positions":[159]}')
        self.assertEqual(writer["indexing"], "0-based")
        self.assertEqual(writer["crop"], "disabled")
        # The still is a managed run input, so the worker loads the exact bytes.
        self.assertEqual(graph[writer["keyframe_image_1"][0]]["class_type"], "LoadImage")
        managed = next(row for row in result["managed_assets"]["manifest"]["assets"]
                       if row["binding"] == anchors[0]["binding"])
        self.assertEqual(managed["member"], f"assets/{result['workflow_inputs'][anchors[0]['binding']]}")
        self.assertEqual(managed["sha256"], hashlib.sha256(Path(still).read_bytes()).hexdigest())
        # The writer relinks the sampled latent step the prefix context produced,
        # so the preserved prefix is never rewritten and the still adds no source.
        context = next(ident for ident, row in graph.items()
                       if row["class_type"] == "MiniMaxH3ExistingVideoMaskedContext")
        self.assertEqual(writer["latent"], [context, 0])

    def test_the_still_never_touches_the_audio_context_mask(self):
        prepared, result, graph = self.harness._compile_case("prefix_stills_audio", {
            "version": 2, "duration": 15, "prompt": "Continue the speaker and hold the still.",
            "output": {"size": [64, 64]},
            "media": [
                {"id": "source", "asset": "source", "role": "timeline", "modality": "video",
                 "at": {"frame": 0}, "range": [0, 5]},
                {"id": "hold-0", "asset": "still_image", "role": "timeline", "modality": "image",
                 "at": {"frame": 240}, "hold": "chunk"},
            ],
            "settings": {},
        }, {"source": self.parent.assets["cont-source.mkv"], "still_image": self.parent.assets["portrait.png"]})
        writers = [row for row in graph.values() if row["class_type"] == "MiniMaxH3CustomKeyframesMasked"]
        self.assertEqual(len(writers), 1)
        self.assertEqual([row["class_type"] for row in graph.values() if row["class_type"] == "LoadImage"],
                         ["LoadImage"])
        # The audio stream and its mask stay the preserved prefix context's own:
        # the backed writer brings no mask node and no audio port.
        self.assertEqual([row for row in graph.values() if row["class_type"] == "MiniMaxH3SetAVNoiseMask"], [])
        self.assertEqual(result["capabilities"]["prefix_context"]["anchors"][0]["sampled_frame"], 159)
        self.assertEqual(sorted(result["capabilities"]["prefix_context"]["anchors"][0]["delivered_hold"]),
                         list(temporal_group_span(240)))


if __name__ == "__main__":
    unittest.main()
