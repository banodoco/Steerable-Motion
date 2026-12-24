"""RT-3b2: the migrated ``use`` tags map onto H3 request fields, and the manifest binds the public operation.

Each tag's request row is built by ``providers.use_tags`` and then admitted by the
unchanged H3 validator (``generation.request_v2.normalize_v2``), so the mapping is
proved against the real request contract, not a copy of it.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from generation.request import H3RequestError  # noqa: E402
from generation.request_v2 import normalize_v2  # noqa: E402
from providers.reference_contract import HOST_OPERATIONS  # noqa: E402
from providers.use_tags import (  # noqa: E402
    REQUIRED_TAGS,
    TAG_REQUEST_FIELDS,
    UseTagError,
    method_warnings,
    request_fragment,
    select_input,
)

MODALITIES = {"a.png": "image", "a.mp4": "video", "b.mp4": "video", "a.wav": "audio", "m.png": "image"}
SOURCE = {"asset": "a.mp4", "role": "timeline", "modality": "video", "at": {"frame": 0}, "range": [0, 3]}


def admit(media):
    return normalize_v2({"version": 2, "prompt": "x", "duration": 3, "settings": {}, "media": media},
                        asset_modalities=MODALITIES)


class TagMappingTests(unittest.TestCase):
    def test_every_builtin_tag_is_mapped(self):
        self.assertEqual(
            set(TAG_REQUEST_FIELDS),
            {"start", "end", "keyframe", "character", "look", "motion", "source", "mask", "voice", "layout"})

    def test_start_is_a_timeline_item_at_frame_zero(self):
        row = request_fragment("start", "a.png")["media"]
        self.assertEqual(row, {"asset": "a.png", "role": "timeline", "at": {"frame": 0}})
        admit([row | {"modality": "image"}])

    def test_end_is_an_exact_still_at_the_last_frame(self):
        row = request_fragment("end", "a.png")["media"]
        self.assertEqual(row, {"asset": "a.png", "role": "timeline", "modality": "image", "at": {"frame": -1}})
        admit([row])

    def test_keyframe_is_a_timeline_still_or_a_guide_at_a_time(self):
        still = request_fragment("keyframe", "a.png", role="timeline", at=1)["media"]
        self.assertEqual((still["role"], still["at"]), ("timeline", 1))
        admit([still | {"modality": "image"}])
        guide = request_fragment("keyframe", "a.png", role="guide", at=1)["media"]
        self.assertEqual((guide["role"], guide["at"]), ("guide", 1))
        admit([SOURCE, guide | {"modality": "image"}])

    def test_keyframe_asks_for_at_and_a_declared_role(self):
        with self.assertRaisesRegex(UseTagError, "keyframe asks for 'at'"):
            request_fragment("keyframe", "a.png", role="guide")
        with self.assertRaisesRegex(UseTagError, "keyframe needs role"):
            request_fragment("keyframe", "a.png", at=1)
        with self.assertRaisesRegex(UseTagError, "keyframe needs role"):
            request_fragment("keyframe", "a.png", role="reference", at=1)

    def test_character_and_look_are_references_that_name_their_target(self):
        character = request_fragment("character", "a.png", for_="hero")["media"]
        self.assertEqual(character, {"asset": "a.png", "role": "reference", "for": "hero"})
        admit([character | {"modality": "image"}])
        look = request_fragment("look", "a.png")["media"]
        self.assertEqual(look, {"asset": "a.png", "role": "reference"})
        admit([look | {"modality": "image"}])
        self.assertEqual(request_fragment("look", "a.png", for_="hero")["media"]["for"], "hero")
        with self.assertRaisesRegex(UseTagError, "character asks for 'for'"):
            request_fragment("character", "a.png")

    def test_motion_is_a_video_control_or_a_placed_video_guide(self):
        control = request_fragment("motion", "b.mp4", role="control")["media"]
        self.assertEqual((control["role"], control["modality"]), ("control", "video"))
        guide = request_fragment("motion", "b.mp4", role="guide", at=1)["media"]
        self.assertEqual((guide["role"], guide["modality"], guide["at"]), ("guide", "video", 1))
        admit([SOURCE, guide])
        with self.assertRaisesRegex(UseTagError, "motion asks for 'at'"):
            request_fragment("motion", "b.mp4", role="guide")
        with self.assertRaisesRegex(UseTagError, "does not take 'at'"):
            request_fragment("motion", "b.mp4", role="control", at=1)

    def test_a_control_is_refused_by_h3_rather_than_by_the_tag(self):
        # H3 validation is preserved: this host refuses control media and the tag does not hide it.
        control = request_fragment("motion", "b.mp4", role="control")["media"]
        with self.assertRaisesRegex(H3RequestError, "control is unavailable"):
            admit([control])

    def test_source_is_a_timeline_item_with_its_range(self):
        row = request_fragment("source", "a.mp4", range=[0, 3])["media"]
        self.assertEqual((row["role"], row["range"]), ("timeline", [0, 3]))
        admit([row | {"modality": "video", "at": {"frame": 0}}])
        with self.assertRaisesRegex(UseTagError, "source asks for 'range'"):
            request_fragment("source", "a.mp4")

    def test_mask_is_the_edit_mask_of_a_timeline_item(self):
        edit = request_fragment("mask", "m.png")["edit"]
        self.assertEqual(edit, {"stream": "video", "mask": {"asset": "m.png"}})
        admit([SOURCE | {"edit": [edit | {"during": [1, 2]}]}])
        with self.assertRaisesRegex(UseTagError, "mask does not take a role"):
            request_fragment("mask", "m.png", role="timeline")

    def test_voice_is_the_fixed_audio_reference_with_its_range(self):
        row = request_fragment("voice", "a.wav", range=[0, 1.5])["media"]
        self.assertEqual(row, {"asset": "a.wav", "role": "reference", "modality": "audio", "range": [0, 1.5]})
        admit([row])

    def test_layout_is_a_placed_guide(self):
        row = request_fragment("layout", "a.png", at=1)["media"]
        self.assertEqual((row["role"], row["at"]), ("guide", 1))
        admit([SOURCE, row | {"modality": "image"}])

    def test_an_unknown_tag_or_a_field_it_does_not_take_is_refused(self):
        with self.assertRaisesRegex(UseTagError, "unknown use tag 'x-grade'"):
            request_fragment("x-grade", "a.png")
        with self.assertRaisesRegex(UseTagError, "start does not take 'range'"):
            request_fragment("start", "a.png", range=[0, 1])


class SelectionTests(unittest.TestCase):
    INPUTS = [{"media": "clip", "use": "source"}, {"media": "line", "use": "voice"}, {"media": "untagged"}]

    def test_the_one_tagged_input_is_selected(self):
        self.assertEqual(select_input("s1", self.INPUTS, "voice"), {"media": "line", "use": "voice"})

    def test_a_missing_tag_stops_naming_the_shot_and_tag(self):
        with self.assertRaises(UseTagError) as caught:
            select_input("s1", self.INPUTS, "mask")
        self.assertEqual(str(caught.exception), "shot 's1' has no input tagged use: mask")

    def test_an_ambiguous_tag_stops_naming_the_shot_and_tag(self):
        inputs = self.INPUTS + [{"media": "second", "use": "voice"}]
        with self.assertRaises(UseTagError) as caught:
            select_input("s1", inputs, "voice")
        self.assertEqual(str(caught.exception), "shot 's1' has more than one input tagged use: voice")

    def test_an_unknown_tag_names_the_shot_and_tag(self):
        with self.assertRaisesRegex(UseTagError, "shot 's1': unknown use tag 'x-grade'"):
            select_input("s1", self.INPUTS, "x-grade")


class MethodAdviceTests(unittest.TestCase):
    def test_required_tags_per_retake_method(self):
        self.assertEqual(REQUIRED_TAGS, {
            "K": (), "V": ("voice",), "LC": ("source",), "LM": ("source", "mask", "voice"),
            "R": ("source", "mask", "look"), "M": ("start",), "E": ("source",)})

    def test_missing_method_inputs_are_advice_never_an_error(self):
        plan = {"method": ["LM", "K"], "inputs": [{"media": "clip", "use": "source"}, {"media": "x"}]}
        self.assertEqual(method_warnings(plan), ["method LM: missing mask input", "method LM: missing voice input"])
        self.assertEqual(method_warnings({"method": ["LC"], "inputs": [{"use": "source"}]}), [])

    def test_the_required_tags_match_the_shipped_shot_types(self):
        text = (ROOT / "docs" / "retake" / "shots" / "shot-types.md").read_text(encoding="utf-8")
        for method in REQUIRED_TAGS:
            self.assertRegex(text, rf"\b{method}\b")


class ManifestBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = yaml.safe_load((ROOT / "pack.yaml").read_text(encoding="utf-8"))

    def test_the_public_operation_is_bound_to_the_h3_entry_with_the_host_contract(self):
        declared = self.manifest["agent"]["public_operations"]
        self.assertEqual([(row["entry"], row["operation"], row["version"]) for row in declared],
                         [("h3", "reference.strength", 1)])
        row = declared[0]
        host = HOST_OPERATIONS["reference.strength@1"]
        self.assertEqual(row["schema"], host["schema"])
        self.assertEqual(row["default"], host["default"])
        self.assertEqual(row["components"], ["image", "video", "audio", "soundtrack"])

    def test_the_entry_is_the_one_the_workflow_manifest_publishes(self):
        decl = yaml.safe_load((ROOT / "extensions" / "vibecomfy.workflows" / "h3.yaml").read_text(encoding="utf-8"))
        entries = {entry["id"] for entry in decl["entries"]}
        for row in self.manifest["agent"]["public_operations"]:
            self.assertIn(row["entry"], entries)

    def test_the_manifest_lists_the_migrated_tags_and_their_doc(self):
        self.assertEqual(self.manifest["agent"]["use_tags"], list(TAG_REQUEST_FIELDS))
        paths = {resource["path"] for resource in self.manifest["resources"]}
        self.assertIn("docs/use-tags.md", paths)
        doc = (ROOT / "docs" / "use-tags.md").read_text(encoding="utf-8")
        for tag in TAG_REQUEST_FIELDS:
            self.assertIn(f"`{tag}`", doc)

    def test_identity_and_validation_are_preserved(self):
        self.assertEqual(self.manifest["id"], "steerable_motion")
        self.assertIn("schemas/request.v2.json", {resource["path"] for resource in self.manifest["resources"]})


if __name__ == "__main__":
    unittest.main()
