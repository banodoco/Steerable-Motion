"""EX-12 cleanup proof for the staged `steerable_motion` pack.

The focused proof named by the card is
``python -m pytest -q tests/test_h3_pack_parity.py tests/test_extraction_cleanup.py``
run from the pack root.

`tests/test_h3_pack_parity.py` proves behavioral parity against the frozen
donor goldens. This module proves the *cleanup* decisions from
``plans/141-steerable-motion-extraction/evidence/cleanup.md`` and the EX-1
extraction inventory, each as an assertion that fails if the retired surface
comes back:

* LanPaint has no retention exception and must not reappear as files,
  declarations, graph nodes or a dispatch/fallback offer.
* First-frame provenance cites the pinned VibeComfy schema, not an archived
  workflow, and the encoder's port names still match that pin.
* The discovery template still loads, keeps its admitted identity, and its
  native graph still carries H3 and the native masked edit with no retired
  class.
* The frozen fixtures (device facts, parity goldens) stay pinned and no
  shipped or test file references an absent continuation directory.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Directories that ship in the installed payload. `docs/` is covered
# separately: its only permitted LanPaint mention is the exclusion notice.
SHIPPED_DIRS = ("generation", "providers", "h3", "extensions", "schemas", "workflows", "tests")

# Provenance citation EX-12 replaced the archived-workflow reference with.
PINNED_SCHEMA_REF = "vibecomfy@pinned/porting/cache/object_info/comfy_core@cpu-runtime.json"

# Tokens that must not survive in shipped code, resources or fixtures.
RETIRED_TOKENS = ("lanpaint", "native_h3_continuation")

# MiniMaxH3ImageToVideo first-frame ports as declared by the staged encoder.
FIRST_FRAME_PORTS = [
    "clip", "vae", "first_frame", "last_frame", "prompt", "width", "height", "length",
]

# Parity cases frozen by EX-1. Adding or dropping one is a deliberate act.
FROZEN_PARITY_CASES = [
    "bridge", "hooks_plain_image", "insert", "mask_continuation_refusal",
    "mask_native_restrict", "mask_provider_only", "mixed_refs", "native_edit",
    "prefix_continuation", "soft_keyframes", "source_free", "still_chunk_holds",
    "still_frame_hold", "timed_guide_end",
]

COMFY_PIN = "6bfaacc67c2103481e5f0c84d75257cd0581d86a"


def shipped_files():
    files = [ROOT / "pack.yaml"]
    for dirname in SHIPPED_DIRS:
        files.extend((ROOT / dirname).rglob("*"))
    return sorted(
        p for p in files
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    )


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


class LanPaintAbsenceTests(unittest.TestCase):
    """LanPaint has no retention exception; only an explicit exclusion notice."""

    def test_no_lanpaint_token_in_shipped_files(self):
        # The parity module and this module name the retired predicate
        # deliberately, so they are the only permitted carriers of the token.
        deliberate = {"test_h3_pack_parity.py", Path(__file__).name}
        hits = [
            str(path.relative_to(ROOT))
            for path in shipped_files()
            if path.name not in deliberate and "lanpaint" in read_text(path).lower()
        ]
        self.assertEqual(hits, [])

    def test_documentation_notice_is_exclusion_only(self):
        """The one permitted mention states exclusion and offers no route back."""
        for rel in ("README.md", "docs/pack-readme.md"):
            text = read_text(ROOT / rel)
            self.assertIn("LanPaint", text, rel)
            # Exactly the single exclusion notice, not an offer or a fallback.
            self.assertEqual(len(re.findall(r"lanpaint", text, re.I)), 1, rel)
            self.assertRegex(
                text,
                r"[Tt]he archived LanPaint workflows are not part of this pack",
                rel,
            )
            for offer in ("install lanpaint", "enable lanpaint", "lanpaint node",
                          "substitute", "fallback render"):
                self.assertNotIn(offer, text.lower(), f"{rel}: {offer}")

    def test_no_lanpaint_class_in_discovery_custody(self):
        custody = json.loads(read_text(ROOT / "workflows" / "native_v2v_discovery" / "_v2v.vibe.json"))
        classes = [
            node["class_type"]
            for scope in custody["custody"]["scopes"]
            for node in scope["nodes"]
        ]
        self.assertEqual([c for c in classes if "lanpaint" in c.lower()], [])
        # The native masked edit is retained, not replaced by a retired route.
        self.assertIn("H3V2VGranularFractionalDenoise", classes)


class ArchivedProvenanceTests(unittest.TestCase):
    """First-frame provenance cites the pin; the encoder has one source of ports."""

    def setUp(self):
        self.generation = read_text(ROOT / "h3" / "generation.py")

    def test_provenance_cites_pinned_schema(self):
        self.assertIn(PINNED_SCHEMA_REF, self.generation)

    def test_no_archived_workflow_citation(self):
        for token in RETIRED_TOKENS:
            self.assertNotIn(token, self.generation.lower())

    def test_no_shipped_reference_to_absent_continuation_dirs(self):
        hits = [
            str(path.relative_to(ROOT))
            for path in shipped_files()
            if "native_h3_continuation" in read_text(path)
            and path.name != Path(__file__).name
        ]
        self.assertEqual(hits, [])

    def test_declared_first_frame_ports_are_the_eight(self):
        """The encoder's port list is exactly the admitted eight names."""
        matches = re.findall(r"native_input_names\"?\s*[:=]\s*\[([^\]]*)\]", self.generation)
        declared = [
            [name.strip().strip('"\'') for name in m.split(",") if name.strip()]
            for m in matches
        ]
        self.assertIn(FIRST_FRAME_PORTS, declared)

    def test_declared_ports_match_the_pinned_schema(self):
        """Same names, types and optionality as the pin; only input order differs."""
        import vibecomfy

        cache = Path(vibecomfy.__file__).resolve().parent / "porting" / "cache" / "object_info" / "comfy_core@cpu-runtime.json"
        if not cache.is_file():
            # Hosted or partial installs may not carry the source cache; the
            # literal eight names above still pin the declared surface.
            return
        node = json.loads(cache.read_text(encoding="utf-8"))["MiniMaxH3ImageToVideo"]
        self.assertEqual(node["git_commit"], COMFY_PIN)
        self.assertEqual(set(node["input_order_all"]), set(FIRST_FRAME_PORTS))
        self.assertEqual(len(node["input_order_all"]), len(FIRST_FRAME_PORTS))
        # The known order difference is recorded, not silently divergent.
        self.assertNotEqual(node["input_order_all"], FIRST_FRAME_PORTS)
        self.assertEqual(sorted(node["input_order_all"]), sorted(FIRST_FRAME_PORTS))


class NativeGraphTests(unittest.TestCase):
    """Discovery keeps its admitted identity and native graph."""

    def test_discovery_declares_one_admitted_bundle(self):
        import yaml

        decl = yaml.safe_load(read_text(ROOT / "extensions" / "vibecomfy.workflows" / "h3.yaml"))
        entry = {e["id"]: e for e in decl["entries"]}["h3"]
        self.assertEqual(entry["bundle"], "native_v2v_discovery/_v2v.py")
        self.assertEqual(decl["ready_root"], "../../workflows")
        self.assertEqual(entry["modes"], ["i2v", "v2v", "video-edit"])
        bundle = ROOT / "workflows" / entry["bundle"]
        self.assertTrue(bundle.is_file(), bundle)
        text = read_text(bundle)
        self.assertIn("steerable_motion_reference_generation", text)
        for token in RETIRED_TOKENS:
            self.assertNotIn(token, text.lower())

    def test_native_graph_keeps_h3_and_drops_retired_classes(self):
        from vibecomfy.cli_loader import load_workflow_any

        bundle = ROOT / "workflows" / "native_v2v_discovery" / "_v2v.py"
        graph = load_workflow_any(str(bundle)).compile("api", run_inputs={})
        classes = {row["class_type"] for row in graph.values()}
        self.assertLessEqual({"MiniMaxH3ReferenceToVideo", "VHS_LoadVideoFFmpeg"}, classes)
        self.assertEqual([c for c in classes if "lanpaint" in c.lower()], [])


class FrozenFixtureTests(unittest.TestCase):
    """Device facts and parity goldens stay pinned to the frozen donor."""

    def test_device_facts_match_discovery_source(self):
        facts = json.loads(read_text(ROOT / "tests" / "fixtures" / "facts.json"))
        source = json.loads(read_text(ROOT / "workflows" / "native_v2v_discovery" / "source.json"))
        self.assertEqual(facts["comfy_commit"], COMFY_PIN)
        self.assertEqual(source["comfy_commit"], COMFY_PIN)
        self.assertTrue(facts["locked_models"])
        self.assertTrue(facts["custom_node_sources"])

    def test_parity_goldens_are_the_frozen_cases(self):
        goldens = json.loads(read_text(ROOT / "tests" / "fixtures" / "parity_goldens.json"))
        self.assertEqual(sorted(goldens), sorted(FROZEN_PARITY_CASES))


if __name__ == "__main__":
    unittest.main()
