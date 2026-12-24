"""Focused proof for the strict RAMP pack adapter (Plan 140 · SM-6).

Run from the subpack root:

    python -m pytest -q tests/test_ramp_adapter.py

The adapter is exercised against the real pinned upstream math (``ramp_paths``
reproduces ``WASasquatch/ramp-comfyui`` at ``bdb2ecc7``) and the real node pin
(``node-source.json``), through the host's own admission
(``providers.contributions``). The negative calls cover the refusals the card
names: a missing span, a skipped block, an unexpected mask, a fallback, a silent
``share``-to-``multiplier`` fallback, a second owner of the exclusive surface and
a second apply in one active pass. Fixture evidence only: no worker, no GPU, no
upstream node import, no qualified generation.
"""
import json
import sys
import unittest
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
RAMP = ROOT / "subpacks/ramp"
for path in (ROOT, RAMP):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ramp_paths as rp  # noqa: E402
from ramp_adapter import (  # noqa: E402
    APPLY_ANCHOR,
    APPLY_CLASS,
    BLOCK_SURFACE,
    OVERRIDE_SURFACE,
    RampAdapter,
    RampAdapterError,
    SamplingPass,
)
from providers.contributions import ProviderContribution, assemble_snapshot, thaw  # noqa: E402

ENVELOPE = ("api", "name", "summary", "example", "entry", "version", "status",
            "deprecated", "budget", "effects", "compatibility")

TEXT = [(0, 8, "text"), (8, 12, "ref_img")]
SIGNATURE = (8, 1, 2, 2, 0)          # text_len, latent_t, lat_h, lat_w, audio_t
TAGS = [0] * 8
REFS = [{"kind": "image"}]

LIMITS = {"prompt": {"status": "compiles", "node_requirements": [],
                     "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}}


def read_json(name):
    return json.loads((RAMP / name).read_text(encoding="utf-8"))


def read_contribution():
    """Read the staged contribution exactly as the host does: envelope plus fields."""
    raw = yaml.safe_load((RAMP / "extensions/steerable_motion.provider/strength.yaml").read_text(encoding="utf-8"))
    fields = {name: value for name, value in raw.items() if name not in ENVELOPE}
    return raw, fields


RAW, FIELDS = read_contribution()
NODE = read_json("node-source.json")
PACK = read_json("pack.yaml")


def anchor(**over):
    base = dict(reference="Picture", index=1, strength=0.5, late_strength=0.5, binding=1.0,
                body="both", clip_start=0.0, clip_end=1.0, outside_strength=1.0)
    base.update(over)
    return base


def adapter(**over):
    return RampAdapter(RAW, NODE, [over.pop("anchor", anchor())], **over)


def contribution(identifier, fields, digest="a" * 12):
    return ProviderContribution(identifier, 1,
                                {"pack": identifier.split(".", 1)[0], "version": "0.1.0", "digest": digest},
                                fields)


def rival(kind):
    """A second pack contributing the same exclusive surface under its own kind."""
    fields = json.loads(json.dumps(FIELDS))
    fields["capabilities"] = {kind: fields["capabilities"]["ramp.strength"]}
    fields["occurrences"][0]["kind"] = kind
    return fields


class ManifestContract(unittest.TestCase):
    """The pack manifest, its independent node pin and the exclusive surface."""

    def test_pack_manifest_declares_the_host_dependency(self):
        self.assertEqual(PACK["id"], "ramp")
        self.assertEqual(PACK["dependencies"]["packs"], ["steerable_motion"])
        self.assertEqual(PACK["documentation"], {"kind": "skill", "path": "docs/SKILL.md"})
        # Installs nothing on discovery: no entrypoint and no permission.
        self.assertEqual(PACK["permissions"], [])
        self.assertEqual(PACK["agent"]["normal_entrypoints"], [])
        resources = {(row["kind"], row["path"]) for row in PACK["resources"]}
        self.assertIn(("implementation", "ramp_adapter.py"), resources)
        self.assertIn(("extension", "extensions/steerable_motion.provider/strength.yaml"), resources)
        self.assertIn(("profile", "node-source.json"), resources)

    def test_contribution_matches_the_pinned_node(self):
        self.assertEqual(RAW["api"], 1)
        self.assertEqual(RAW["effects"], "none")
        self.assertNotIn("id", RAW)
        self.assertEqual([(row["repository"], row["commit"]) for row in RAW["nodes"]],
                         [(NODE["repository"], NODE["commit"])])
        self.assertEqual(RAW["nodes"][0]["classes"], NODE["object_info"]["classes"])
        self.assertEqual(NODE["object_info"]["classes"], ["WASRampReference", "WASApplyRamp"])
        self.assertEqual(NODE["object_info"]["pack_slug"], "ramp-comfyui")
        self.assertEqual(NODE["engine"]["frame_per_token"], list(rp.FRAME_PER_TOKEN))

    def test_manifest_declares_the_exclusive_surface_and_one_lowering(self):
        surfaces = {(row["surface"], row["mode"]) for row in RAW["footprint"]["writes"]}
        self.assertIn((OVERRIDE_SURFACE, "exclusive"), surfaces)
        self.assertIn((BLOCK_SURFACE, "chain"), surfaces)
        self.assertEqual(RAW["footprint"]["node_classes"], NODE["object_info"]["classes"])
        self.assertEqual(len(RAW["lowerings"]), 1)
        self.assertEqual(RAW["lowerings"][0]["anchor"], APPLY_ANCHOR)
        self.assertEqual(RAW["lowerings"][0]["node"]["class"], APPLY_CLASS)
        self.assertEqual(RAW["lowerings"][0]["inputs"], {"model": {"source": "model"}})
        self.assertEqual(RAW["lowerings"][0]["output"], "MODEL")

    def test_intent_and_occurrence_are_published(self):
        self.assertEqual(sorted(RAW["intent"]), ["choose_when", "gives_up", "line"])
        occurrence = RAW["occurrences"][0]
        self.assertEqual((occurrence["operation"], occurrence["version"], occurrence["kind"]),
                         ("reference.strength", 1, "ramp.strength"))
        self.assertEqual(occurrence["components"], ["image", "video", "audio", "soundtrack"])
        self.assertEqual(occurrence["default"], 1)
        self.assertTrue(RAW["templates"] and RAW["skill_section"].startswith("docs/SKILL.md"))

    def test_pin_disagreement_is_refused(self):
        drifted = json.loads(json.dumps(RAW))
        drifted["nodes"][0]["commit"] = "0" * 40
        with pytest.raises(RampAdapterError, match="node pin disagrees"):
            RampAdapter(drifted, NODE, [anchor()])

    def test_a_missing_exclusive_surface_is_refused(self):
        weakened = json.loads(json.dumps(RAW))
        weakened["footprint"]["writes"] = []
        with pytest.raises(RampAdapterError, match="exclusively"):
            RampAdapter(weakened, NODE, [anchor()])

    def test_a_drifted_node_pin_identity_is_refused(self):
        drifted = json.loads(json.dumps(NODE))
        drifted["object_info"]["git_commit"] = "0" * 40
        with pytest.raises(RampAdapterError, match="object info"):
            RampAdapter(RAW, drifted, [anchor()])

    def test_a_drifted_operation_surface_is_refused(self):
        drifted = json.loads(json.dumps(RAW))
        drifted["occurrences"][0]["kind"] = "ramp2.strength"
        with pytest.raises(RampAdapterError, match="occurrence must be"):
            RampAdapter(drifted, NODE, [anchor()])

    def test_a_drifted_lowering_is_refused(self):
        drifted = json.loads(json.dumps(RAW))
        drifted["lowerings"][0]["outputs"] = ["LATENT"]
        with pytest.raises(RampAdapterError, match="MODEL -> MODEL"):
            RampAdapter(drifted, NODE, [anchor()])

    def test_admits_through_the_host_snapshot(self):
        snapshot = assemble_snapshot(LIMITS, [contribution("ramp.strength", FIELDS)])
        row = next(r for r in snapshot.document["providers"] if r["id"] == "ramp.strength")
        self.assertEqual(thaw(row["fields"]["nodes"]), RAW["nodes"])
        self.assertEqual(thaw(snapshot.document["selected"]), [])
        capability = thaw(snapshot.document["capabilities"]["ramp.strength"])
        self.assertEqual(capability["status"], "compiles")
        self.assertEqual(capability["family"], "Context")
        operation = thaw(snapshot.document["operations"])["reference.strength@1"]
        self.assertEqual([choice["provider"] for choice in operation["choices"]], ["ramp.strength"])

    def test_second_owner_of_the_exclusive_surface_is_refused(self):
        params = {"anchors": [anchor()]}
        with pytest.raises(ValueError, match="incompatible writes"):
            assemble_snapshot(
                LIMITS,
                [contribution("ramp.strength", FIELDS), contribution("ramp2.strength", rival("ramp2.strength"), "b" * 12)],
                used_kinds=["ramp.strength", "ramp2.strength"],
                job_facts={"steps": 1, "parameters": {"ramp.strength": params, "ramp2.strength": params}})


class SamplingContract(unittest.TestCase):
    """Expected groups, paths, coverage and the refusals, on the real math."""

    def setUp(self):
        rp.reset_worker()

    def tearDown(self):
        rp.reset_worker()

    def test_expected_groups_and_coverage(self):
        evidence = adapter().plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        self.assertEqual(evidence.path, "efficient")
        self.assertEqual(evidence.groups, (("Picture", 1),))
        self.assertEqual(evidence.columns, 1)
        self.assertEqual(evidence.covered_keys, 12)
        self.assertEqual(evidence.total_keys, 12)
        self.assertFalse(evidence.fallback)

    def test_missing_span_is_refused(self):
        with pytest.raises(RampAdapterError, match="missing span"):
            adapter(anchor=anchor(index=2)).plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))

    def test_layout_mismatch_is_refused(self):
        with pytest.raises(RampAdapterError, match="missing span"):
            adapter().plan(SamplingPass(TEXT, SIGNATURE, [{"kind": "image"}, {"kind": "image"}], TAGS, blocks=1))

    def test_expected_vision_spans_are_required(self):
        with pytest.raises(RampAdapterError, match="expected vision spans"):
            adapter().plan(SamplingPass(TEXT, SIGNATURE, REFS, [1] * 8, blocks=1))
        # A latent-only anchor tolerates an unmatched vision span.
        evidence = adapter(anchor=anchor(body="latent")).plan(SamplingPass(TEXT, SIGNATURE, REFS, [1] * 8, blocks=1))
        self.assertEqual(evidence.covered_keys, 4)

    def test_unexpected_mask_is_refused(self):
        with pytest.raises(RampAdapterError, match="unexpected mask"):
            adapter(anchor=anchor(mask=[[0.5, 0.5]])).plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        # The layout's latent grid is (lat_h // 2) * (lat_w // 2) == 1.
        evidence = adapter(anchor=anchor(mask=[[0.5]])).plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        self.assertEqual(evidence.covered_keys, 12)

    def test_fallback_is_refused(self):
        rp.disable("efficient", RuntimeError("no kernel"))
        with pytest.raises(RampAdapterError, match="fallback"):
            adapter().plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))

    def test_no_silent_share_to_multiplier_fallback(self):
        rp.disable("efficient", RuntimeError("no kernel"))
        with pytest.raises(RampAdapterError, match="share-to-multiplier"):
            adapter(scale="share", allow_widened=True).plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))

    def test_explicit_widened_multiplier_is_allowed(self):
        rp.disable("efficient", RuntimeError("no kernel"))
        evidence = adapter(scale="multiplier", allow_widened=True).plan(
            SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        self.assertEqual(evidence.path, "widened")
        self.assertTrue(evidence.fallback)

    def test_skipped_blocks_are_refused(self):
        with pytest.raises(RampAdapterError, match="skipped blocks"):
            adapter().plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=0))

    def test_one_apply_per_active_pass(self):
        ramp = adapter()
        ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        with pytest.raises(RampAdapterError, match="one Apply RAMP per active pass"):
            ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        ramp.reset()
        self.assertIsNotNone(ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1)))

    def test_neutral_pass_applies_nothing(self):
        ramp = adapter(anchor=anchor(strength=1.0, late_strength=1.0))
        self.assertIsNone(ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1)))
        # A neutral pass is not an active pass, so it does not consume the one apply.
        self.assertIsNone(ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1)))

    def test_evidence_is_bounded(self):
        evidence = adapter().plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        document = evidence.as_dict()
        self.assertEqual(set(document), {"path", "groups", "columns", "covered_keys",
                                         "total_keys", "blocks", "fallback", "digest"})
        self.assertEqual(len(document["digest"]), 12)
        self.assertTrue(all(isinstance(value, (str, int, bool, list)) for value in document.values()))

    def test_wrapper_restores_on_exception(self):
        ramp = adapter()
        ramp.plan(SamplingPass(TEXT, SIGNATURE, REFS, TAGS, blocks=1))
        wrapper = ramp.wrapper()
        saved = {"dit": {"x": 1}}
        options = {"patches_replace": saved, "optimized_attention_override": "later"}

        def explode(_options):
            self.assertIs(_options["optimized_attention_override"], wrapper)
            self.assertIsNot(_options["patches_replace"], saved)
            raise RuntimeError("sampling failed")

        with pytest.raises(RuntimeError):
            wrapper.wrapper(explode, options)
        self.assertIs(options["optimized_attention_override"], "later")
        self.assertIs(options["patches_replace"], saved)
        self.assertNotIn(rp.CONTEXT_KEY, options)

    def test_wrapper_merges_a_second_apply(self):
        first = adapter().wrapper()
        merged = adapter(anchor=anchor(index=1, strength=0.2)).wrapper(existing=first)
        self.assertEqual(len(merged.anchors), 2)
        self.assertEqual(merged.scale, first.scale)


if __name__ == "__main__":
    unittest.main()
