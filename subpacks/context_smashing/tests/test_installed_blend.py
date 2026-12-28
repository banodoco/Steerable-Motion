"""SM-18: expose Context Smashing only, on an isolated flat host (Plan 140).

Run from the pack root:

    python -m pytest -q subpacks/context_smashing/tests/test_installed_blend.py

Fixture evidence only: no worker, no GPU, no ComfyUI engine, no model load and no
network. The staged child is admitted exactly as the host admits it (YAML
metadata, no provider code); two control descriptors, one per Omni role, are
discovered, saved, previewed, replayed and confirmed through the host's own
reference contract, once as an App-style caller handing over Python objects and
once as a CLI-style caller handing over JSON text, and the two must agree. The
applied ``mix_report`` comes from the pinned CPU blend. Paid inference stays with
SM-11.
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CHILD = ROOT / "subpacks/context_smashing"
for path in (ROOT, CHILD):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import omni_blend as ob  # noqa: E402
import omni_installed as oi  # noqa: E402
from generation.stages import reference_projection  # noqa: E402
from providers import reference_contract as rc  # noqa: E402
from providers.contributions import ProviderContribution, assemble_snapshot, thaw  # noqa: E402
from test_omni_blend import condition  # noqa: E402

EXAMPLE = CHILD / "docs/examples/omni-reference-blend.json"
# The contribution envelope: everything else is a point field (EXTENSIBILITY 2.4).
ENVELOPE = ("api", "name", "summary", "example", "entry", "version", "status",
            "deprecated", "budget", "effects", "compatibility")
LIMITS = {"prompt": {"status": "compiles", "node_requirements": [],
                     "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}}
OWNER = "context_smashing.context_smashing"
REVISION = "12ab34cd56ef"
SHOT = "shot-7"
VALUE = {"context_mix": 0.25, "reference_latent_mix": 0.75}
BRANCHES = [{"id": oi.BRANCH_A, "encoder": "Omni"}, {"id": oi.BRANCH_B, "encoder": "Omni"}]
QUERY = {"host": "steerable_motion", "entry": "h3", "operation": oi.OPERATION,
         "version": 1, "shot_occurrence": SHOT, "input_id": "actor", "component": "image"}


def load_child():
    raw = yaml.safe_load((CHILD / "extensions/steerable_motion.provider/context_smashing.yaml")
                         .read_text(encoding="utf-8"))
    fields = {name: value for name, value in raw.items() if name not in ENVELOPE}
    return ProviderContribution(
        OWNER, raw["api"], {"pack": "context_smashing", "version": "0.1.0", "digest": "a" * 12}, fields)


def projection(order=("actor", "motion"), audio=None):
    """The compiler's own branch-qualified rows for one job with two reference inputs."""
    rows = {"actor": ({"occurrence": "occ-actor", "id": "actor", "modality": "image", "use": "reference"},
                      {"occurrence": "occ-actor", "modality": "image", "tag": "<Picture 1>",
                       "input_binding": {"port": "ref_images.ref_image_0"}}),
            "motion": ({"occurrence": "occ-motion", "id": "motion", "modality": "video",
                        "use": "reference", "audio": False},
                       {"occurrence": "occ-motion", "modality": "video", "tag": "<Video 1>",
                        "input_binding": {"port": "ref_videos.ref_video_0"}})}
    job = {"conditioning": [rows[name][0] for name in order], "branches": BRANCHES}
    compiled = {"capabilities": {"conditioning": [rows[name][1] for name in order]}}
    if audio:
        job["conditioning"].append({"occurrence": "occ-voice", "id": "voice", "modality": "audio",
                                    "use": "reference"})
        compiled["capabilities"]["conditioning"].append(
            {"occurrence": "occ-voice", "modality": "audio", "tag": "<Audio 1>",
             "input_binding": {"port": "ref_audios.ref_audio_0"}})
    _, tags, occurrences = reference_projection(job, compiled)
    return tags, occurrences


def edit_for(branch, selection, input_id="actor", component="image", value=VALUE, request=None):
    return {"shot_occurrence": SHOT, "input_id": input_id, "component": component, "branch": branch,
            "operation": oi.OPERATION, "version": 1, "provider": oi.OPERATION,
            "selection_revision": selection, "value": dict(value), "expected_revision": REVISION,
            "request_id": request or f"edit-{branch}"}


class Client:
    """One caller of the host's public contract. ``wire`` is what crosses its boundary."""

    def __init__(self, snapshot, wire):
        self.snapshot, self.wire = snapshot, wire

    def discover(self, query):
        return self.wire(rc.discover(self.snapshot, self.wire(query)))

    def preflight(self, query, group=0):
        return self.wire(rc.preflight(self.snapshot, self.wire(query), group_revision=group))

    def recheck(self, selection, group=0):
        return self.wire(rc.recheck_selection(self.snapshot, self.wire(selection), group_revision=group))

    def save(self, edit, tags, active=()):
        return self.wire(rc.apply_edit(self.snapshot, self.wire(edit), revision=REVISION,
                                       tag_bindings=self.wire(tags), active=self.wire(active)))

    def preview(self, saved, tags, facts):
        return self.wire(oi.preview(self.wire(saved), self.wire(tags), self.wire(facts), rc))

    def confirm(self, expected, execution, attempt):
        return self.wire(oi.capture_report(self.wire(expected), self.wire(execution), attempt, rc))


def app(snapshot):
    """The App hands the contract plain Python objects."""
    return Client(snapshot, lambda value: value)


def cli(snapshot):
    """The CLI hands it JSON text, so every argument and result crosses as JSON."""
    return Client(snapshot, lambda value: json.loads(json.dumps(value, sort_keys=True)))


def blend_run(context_mix=0.25, reference_latent_mix=0.75):
    mixed, report = ob.blend(condition(2.0, 10.0), condition(6.0, 30.0, 6),
                             context_mix, reference_latent_mix)
    return mixed, report


def execution_for(expected, attempt="attempt-1", report=None, **changes):
    row = {"request_digest": expected["request_digest"], "attempt": attempt, "node": dict(oi.NODE),
           "pair": expected["pair"], "inputs": [dict(item) for item in expected["inputs"]],
           "mix_report": blend_run()[1] if report is None else report}
    row.update(changes)
    return row


def session(client, tags, occurrences):
    """Discover, save both role descriptors, preview and confirm one blend."""
    facts = oi.verify_pair(BRANCHES, occurrences)
    found = client.discover(QUERY)
    saved = [client.save(edit_for(branch, found["selection_revision"]), tags)
             for branch in (oi.BRANCH_A, oi.BRANCH_B)]
    expected = client.preview(saved, tags, facts)
    receipt = client.confirm(expected, execution_for(expected), "attempt-1")
    return {"discovery": found, "facts": facts, "saved": saved, "preview": expected, "receipt": receipt}


def worked_example():
    tags, occurrences = projection()
    snapshot = assemble_snapshot(LIMITS, [load_child()])
    result = session(app(snapshot), tags, occurrences)
    return {"attempt": "attempt-1", "components": ["image", "video"], "entry": "h3", "host": "steerable_motion",
            "operation": oi.OPERATION, "owner": OWNER, "revision": REVISION, "shot_occurrence": SHOT,
            "default": result["discovery"]["default"], "schema": result["discovery"]["schema"],
            "selection_revision": result["discovery"]["selection_revision"],
            "choices": result["discovery"]["choices"],
            "pair": {"identity": result["facts"]["pair"], "inputs": result["facts"]["inputs"],
                     "roles": {"A": oi.BRANCH_A, "B": oi.BRANCH_B}},
            "saved": result["saved"], "preview": result["preview"], "receipt": result["receipt"]}


class InstalledBlend(unittest.TestCase):
    """The staged Context Smashing child, admitted and exercised on CPU."""

    @classmethod
    def setUpClass(cls):
        cls.child = load_child()
        cls.snapshot = assemble_snapshot(LIMITS, [cls.child])
        cls.stock = assemble_snapshot(LIMITS, [])
        cls.tags, cls.occurrences = projection()
        cls.facts = oi.verify_pair(BRANCHES, cls.occurrences)

    # -- admission ------------------------------------------------------------------

    def test_child_admits_as_metadata_only_with_one_operation(self):
        oi.check_contribution()
        self.assertEqual([row["id"] for row in self.snapshot.document["providers"]],
                         [OWNER, "steerable_motion.prompt"])
        operations = thaw(self.snapshot.document["operations"])
        self.assertEqual(list(operations), [f"{oi.OPERATION}@1"])
        row = operations[f"{oi.OPERATION}@1"]
        self.assertEqual([(choice["provider"], choice["components"]) for choice in row["choices"]],
                         [(oi.OPERATION, ["image", "video"])])
        self.assertEqual(row["default"], {"context_mix": 0.5, "reference_latent_mix": 0.5})
        self.assertEqual(sorted(row["schema"]["properties"]), ["context_mix", "reference_latent_mix"])
        # Declarations validate through the host's public validator and the pack stays public.
        declared = rc.validate_provider_occurrences(OWNER, thaw(self.child.fields))
        self.assertEqual([item["operation"] for item in declared], [oi.OPERATION])

    def test_the_lowering_is_one_pair_reducer_of_the_pinned_node(self):
        fields = thaw(self.child.fields)
        (lowering,) = fields["lowerings"]
        self.assertEqual((lowering["socket"], lowering["node"]),
                         ("conditioning_pair", oi.NODE))
        self.assertEqual(lowering["pair"], {"a": oi.BRANCH_A, "b": oi.BRANCH_B})
        self.assertEqual(lowering["report"], "mix_report")
        self.assertEqual(fields["ports"]["mix_report"], "STRING")
        self.assertEqual(fields["footprint"]["node_classes"], [ob.NODE_CLASS])
        source = json.loads((CHILD / "node-source.json").read_text(encoding="utf-8"))
        self.assertEqual((source["repository"], source["commit"]), (ob.UPSTREAM_REPOSITORY, ob.UPSTREAM_COMMIT))
        self.assertEqual(source["object_info"]["classes"], [ob.NODE_CLASS])

    def test_a_drifted_contribution_is_refused(self):
        raw = oi.load_contribution()
        for mutate in (lambda r: r["nodes"][0].update(commit="b" * 40),
                       lambda r: r["lowerings"][0]["pair"].update(a="left"),
                       lambda r: r["nodes"][0]["classes"].append("H3ExperimentsMaskProfile"),
                       lambda r: r["occurrences"].append(dict(r["occurrences"][0], operation="reference.strength"))):
            drifted = json.loads(json.dumps(raw))
            mutate(drifted)
            with self.assertRaises(oi.BlendRefusal):
                oi.check_contribution(drifted)

    # -- the donor's refusal ----------------------------------------------------------

    def test_the_refusal_is_removed_only_on_the_verified_path(self):
        self.assertEqual(ob.admit_omni_reference_blend({}), ob.BLEND_REASON)
        self.assertEqual(ob.admit_omni_reference_blend(None), ob.BLEND_REASON)
        self.assertIsNone(ob.admit_omni_reference_blend(self.facts))
        for change in ({"operation": "reference.strength"},
                       {"node": {**oi.NODE, "class": "H3ExperimentsMaskProfile"}},
                       {"node": {**oi.NODE, "commit": "b" * 40}},
                       {"handles": ["omni_a.conditioning", "omni_a.conditioning"]},
                       {"handles": ["omni_a.conditioning"]},
                       {"pair": "not-a-digest"},
                       {"discarded": ["hooks"]}):
            self.assertEqual(ob.admit_omni_reference_blend({**self.facts, **change}), ob.BLEND_REASON, change)

    def test_the_verified_facts_name_two_distinct_ordered_encoder_outputs(self):
        self.assertEqual(self.facts["handles"], ["omni_a.conditioning", "omni_b.conditioning"])
        self.assertEqual([row["role"] for row in self.facts["inputs"]], ["A", "B"])
        self.assertNotEqual(*[row["identity"] for row in self.facts["inputs"]])
        self.assertEqual(self.facts["placements"]["A"], self.facts["placements"]["B"])

    def test_features_the_blend_would_discard_are_refused(self):
        for feature in ("hooks", "control", "guides", "gating"):
            with self.assertRaisesRegex(oi.BlendRefusal, "discard"):
                oi.verify_pair(BRANCHES, self.occurrences, discarded=[feature])
        with self.assertRaisesRegex(oi.BlendRefusal, "reference_audio"):
            oi.verify_pair(BRANCHES, projection(audio=True)[1])
        with self.assertRaisesRegex(oi.BlendRefusal, "unknown feature"):
            oi.verify_pair(BRANCHES, self.occurrences, discarded=["mood"])
        soundtrack = [{**row, "component": "soundtrack"} for row in self.occurrences[:1]]
        with self.assertRaisesRegex(oi.BlendRefusal, "soundtrack"):
            oi.verify_pair(BRANCHES, self.occurrences + soundtrack)

    def test_a_pair_the_job_does_not_declare_is_refused(self):
        with self.assertRaisesRegex(oi.BlendRefusal, "exactly"):
            oi.verify_pair(BRANCHES[:1], self.occurrences)
        with self.assertRaisesRegex(oi.BlendRefusal, "exactly"):
            oi.verify_pair(BRANCHES + [{"id": "extra", "encoder": "Omni"}], self.occurrences)
        with self.assertRaisesRegex(oi.BlendRefusal, "use Omni"):
            oi.verify_pair([BRANCHES[0], {"id": oi.BRANCH_B, "encoder": "FirstFrame"}], self.occurrences)
        unmatched = [row for row in self.occurrences
                     if not (row["branch"] == oi.BRANCH_B and row["input_id"] == "motion")]
        with self.assertRaisesRegex(oi.BlendRefusal, "matching reference placements"):
            oi.verify_pair(BRANCHES, unmatched)
        with self.assertRaisesRegex(oi.BlendRefusal, "no bound placement"):
            oi.verify_pair(BRANCHES, [row for row in self.occurrences if row["branch"] == oi.BRANCH_A])

    # -- two controls through both clients -----------------------------------------------

    def test_two_controls_are_independent_and_range_checked(self):
        found = app(self.snapshot).discover(QUERY)
        self.assertEqual(found["choices"], [oi.OPERATION])
        for value in ({"context_mix": 0, "reference_latent_mix": 1}, {"context_mix": 1, "reference_latent_mix": 0},
                      {"context_mix": 0.5, "reference_latent_mix": 0.5}):
            saved = app(self.snapshot).save(edit_for(oi.BRANCH_A, found["selection_revision"], value=value),
                                            self.tags)
            self.assertEqual(saved["values"][0]["value"], value)
        for bad in ({"context_mix": 1.5, "reference_latent_mix": 0.5}, {"context_mix": 0.5},
                    {"context_mix": 0.5, "reference_latent_mix": -0.1},
                    {"context_mix": 0.5, "reference_latent_mix": 0.5, "curve_end": 1}):
            with self.assertRaises(rc.ReferenceContractError):
                app(self.snapshot).save(edit_for(oi.BRANCH_A, found["selection_revision"], value=bad), self.tags)
        mixed, _ = blend_run(0.0, 1.0)
        self.assertTrue(all(abs(v - 2.0) < 1e-9 for v in mixed[0][0].data))
        self.assertTrue(all(abs(v - 30.0) < 1e-9
                            for v in mixed[0][1]["minimax_refs"][0]["latent"].data))

    def test_app_and_cli_make_the_same_edits_and_get_the_same_answers(self):
        by_app = session(app(self.snapshot), self.tags, self.occurrences)
        by_cli = session(cli(self.snapshot), self.tags, self.occurrences)
        self.assertEqual(by_app, json.loads(json.dumps(by_cli)))
        self.assertEqual(by_app["preview"]["controls"], VALUE)
        self.assertEqual([row["values"][0]["input_id"] for row in by_app["preview"]["previews"]], ["actor", "actor"])
        self.assertEqual([row["values"][0]["branch"] for row in by_app["preview"]["previews"]],
                         [oi.BRANCH_A, oi.BRANCH_B])
        # The same edits, made in the other order, resolve to the same pair.
        found = app(self.snapshot).discover(QUERY)
        swapped = [app(self.snapshot).save(edit_for(branch, found["selection_revision"]), self.tags)
                   for branch in (oi.BRANCH_B, oi.BRANCH_A)]
        self.assertEqual(oi.pair_controls(swapped)["context_mix"], 0.25)
        self.assertEqual(oi.node_inputs(oi.pair_controls(swapped)),
                         {"context_mix": 0.25, "reference_latent_mix": 0.75, "reference_curve": "constant"})

    def test_a_selection_is_rechecked_and_stale_selection_is_refused(self):
        for client in (app(self.snapshot), cli(self.snapshot)):
            found = client.discover(QUERY)
            answer = client.preflight({key: QUERY[key] for key in
                                       ("host", "entry", "operation", "version", "shot_occurrence",
                                        "input_id", "component")})
            self.assertEqual(answer["status"], rc.OK)
            saved = client.save(edit_for(oi.BRANCH_A, found["selection_revision"]), self.tags)
            selection = {**QUERY, "provider": oi.OPERATION, "digest": saved["binding"]["digest"],
                         "selection_revision": answer["selection_revision"]}
            self.assertEqual(client.recheck(selection)["status"], rc.OK)
            self.assertEqual(client.recheck({**selection, "selection_revision": "0" * 12})["status"], rc.CONFLICT)
            with self.assertRaisesRegex(rc.ReferenceContractError, "no longer matches"):
                client.save(edit_for(oi.BRANCH_A, "0" * 12), self.tags)

    # -- preview, save and replay ---------------------------------------------------------

    def test_a_saved_pair_replays_on_a_reordered_job(self):
        first = session(app(self.snapshot), self.tags, self.occurrences)
        saved = json.loads(json.dumps(first["saved"]))  # what the shot stored
        tags, occurrences = projection(order=("motion", "actor"))
        facts = oi.verify_pair(BRANCHES, occurrences)
        self.assertEqual(facts["pair"], first["facts"]["pair"])
        replay = oi.preview(saved, tags, facts, rc)
        self.assertEqual(replay["controls"], VALUE)
        self.assertEqual(replay["pair"], first["preview"]["pair"])
        # Placements are keyed by input, so the reorder moves ports while values stay.
        self.assertEqual([row["values"][0]["value"] for row in replay["previews"]], [VALUE, VALUE])
        self.assertEqual(replay["request_digest"], first["preview"]["request_digest"])

    def test_a_missing_source_is_refused_before_save_and_at_replay(self):
        found = app(self.snapshot).discover(QUERY)
        with self.assertRaisesRegex(rc.ReferenceContractError, "not a bound occurrence"):
            app(self.snapshot).save(edit_for(oi.BRANCH_A, found["selection_revision"], input_id="missing"),
                                    self.tags)
        saved = [app(self.snapshot).save(edit_for(branch, found["selection_revision"]), self.tags)
                 for branch in (oi.BRANCH_A, oi.BRANCH_B)]
        gone = [row for row in self.tags if row["input_id"] != "actor"]
        with self.assertRaisesRegex(rc.ReferenceContractError, "not a bound occurrence"):
            oi.preview(saved, gone, self.facts, rc)

    def test_a_stale_pair_is_refused(self):
        found = app(self.snapshot).discover(QUERY)
        a = app(self.snapshot).save(edit_for(oi.BRANCH_A, found["selection_revision"]), self.tags)
        b = app(self.snapshot).save(edit_for(oi.BRANCH_B, found["selection_revision"]), self.tags)
        other = app(self.snapshot).save(edit_for(
            oi.BRANCH_B, found["selection_revision"],
            value={"context_mix": 0.9, "reference_latent_mix": 0.75}), self.tags)
        with self.assertRaisesRegex(oi.BlendRefusal, "different mixes"):
            oi.pair_controls([a, other])
        with self.assertRaisesRegex(oi.BlendRefusal, "role B carries no control"):
            oi.pair_controls([a])
        with self.assertRaisesRegex(oi.BlendRefusal, "role A carries no control"):
            oi.pair_controls([b])
        # The job's pair moved: another placement on both branches changes both identities.
        moved_tags, moved = projection()
        moved = moved + [{**row, "input_id": "extra", "occurrence": "occ-extra",
                          "port": "ref_images.ref_image_1", "slot": "<Picture 2>"}
                         for row in self.occurrences if row["input_id"] == "actor"]
        moved_facts = oi.verify_pair(BRANCHES, moved)
        self.assertNotEqual(moved_facts["pair"], self.facts["pair"])
        with self.assertRaisesRegex(oi.BlendRefusal, "stale"):
            oi.check_pair_identity(self.facts["pair"], moved_facts)
        expected = oi.preview([a, b], self.tags, self.facts, rc)
        late = execution_for(expected, pair=moved_facts["pair"])
        with self.assertRaisesRegex(oi.BlendRefusal, "blended pair"):
            oi.capture_report(expected, late, "attempt-1", rc)
        # An edit saved against a moved shot revision is refused outright.
        with self.assertRaisesRegex(rc.ReferenceContractError, "stale edit"):
            rc.apply_edit(self.snapshot, edit_for(oi.BRANCH_A, found["selection_revision"]),
                          revision="ff" * 6, tag_bindings=self.tags)
        # A pair is only the two declared branches.
        stray = rc.apply_edit(self.snapshot, {**edit_for(oi.BRANCH_A, found["selection_revision"]),
                                              "branch": oi.BRANCH_A}, revision=REVISION, tag_bindings=self.tags)
        stray["values"][0]["branch"] = "elsewhere"
        with self.assertRaisesRegex(oi.BlendRefusal, "names branch"):
            oi.pair_controls([stray, b])

    # -- applied report -----------------------------------------------------------------

    def test_the_applied_mix_report_is_the_receipt(self):
        done = session(app(self.snapshot), self.tags, self.occurrences)
        receipt = done["receipt"]
        self.assertTrue(receipt["applied"])
        self.assertEqual(receipt["node"], oi.NODE)
        self.assertEqual(receipt["controls"], VALUE)
        self.assertEqual(receipt["pair"], done["facts"]["pair"])
        self.assertEqual(receipt["inputs"], done["facts"]["inputs"])
        self.assertEqual(receipt["report_digest"], rc.digest_of(receipt["mix_report"]))
        self.assertEqual(receipt["mix_report"].splitlines()[0], oi.expected_header(VALUE))
        self.assertIn("Tokens: A=4, B=6, output=4; B truncated=2, zero-padded=0", receipt["mix_report"])

    def test_report_identity_refuses_anything_not_this_execution(self):
        done = session(app(self.snapshot), self.tags, self.occurrences)
        expected = done["preview"]

        def refused(pattern, **changes):
            report = changes.pop("report", None)
            attempt = changes.pop("attempt", "attempt-1")
            with self.assertRaisesRegex(oi.BlendRefusal, pattern):
                oi.capture_report(expected, execution_for(expected, attempt=attempt, report=report, **changes),
                                  "attempt-1", rc)

        refused("another attempt|current attempt", attempt="attempt-0")
        refused("not the previewed", request_digest="0" * 12)
        refused("not the pinned", node={**oi.NODE, "class": "H3ExperimentsMaskProfile"})
        refused("not the pinned", node={**oi.NODE, "commit": "b" * 40})
        refused("blended pair", pair="0" * 12)
        refused("ordered A, B", inputs=list(reversed(expected["inputs"])))
        refused("ordered A, B", inputs=[{**row, "identity": "0" * 12} for row in expected["inputs"]])
        refused("saved", report=blend_run(0.5, 0.5)[1])
        refused("saved", report=blend_run(0.75, 0.75)[1])
        refused("no mix_report", report="  ")
        with self.assertRaisesRegex(oi.BlendRefusal, "unexecuted"):
            oi.capture_report(expected, None, "attempt-1", rc)
        with self.assertRaisesRegex(oi.BlendRefusal, "unexecuted"):
            oi.capture_report(expected, {"attempt": "attempt-1"}, "attempt-1", rc)
        with self.assertRaisesRegex(oi.BlendRefusal, "current attempt"):
            oi.capture_report(expected, execution_for(expected), " ", rc)

    # -- the blend alone and the other seven ----------------------------------------------

    def test_the_two_handle_blend_refuses_the_old_single_handle(self):
        a = condition(2.0, 10.0)
        with self.assertRaisesRegex(ValueError, "separately encoded"):
            ob.require_independent_handles(a, a)
        # Two branches of one identity cannot be a pair, whatever their ids.
        same = {name: dict(row) for name, row in oi.op.encoder_outputs(BRANCHES, self.occurrences).items()}
        same["omni_b.conditioning"]["identity"] = same["omni_a.conditioning"]["identity"]
        with self.assertRaisesRegex(oi.op.PairError, "one identity"):
            oi.op.pair_outputs(same, "omni_a.conditioning", "omni_b.conditioning")
        with self.assertRaisesRegex(oi.op.PairError, "duplicate encoder output"):
            oi.op.pair_outputs(same, "omni_a.conditioning", "omni_a.conditioning")

    def test_only_the_one_blend_is_registered_inventoried_or_described(self):
        entry = ast.parse((CHILD / "comfy_nodes/__init__.py").read_text(encoding="utf-8"))
        mappings = {target.id: node.value for node in entry.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        for name in ("NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"):
            self.assertEqual([key.value for key in mappings[name].keys], [ob.NODE_CLASS])
        pack = json.loads((CHILD / "pack.yaml").read_text(encoding="utf-8"))
        shipped = [CHILD / row["path"] for row in pack["resources"]]
        self.assertIn(CHILD / "extensions/steerable_motion.provider/context_smashing.yaml", shipped)
        self.assertEqual(len(pack["resources"]), len({row["path"] for row in pack["resources"]}))
        for row in pack["resources"]:
            self.assertTrue((CHILD / row["path"]).is_file(), row["path"])
        text = {path: path.read_text(encoding="utf-8") for path in shipped
                if path.suffix in {".md", ".json", ".yaml"} or path.name == "__init__.py"}
        text[CHILD / "pack.yaml"] = json.dumps(pack)
        text[CHILD / "docs/SKILL.md"] = (CHILD / "docs/SKILL.md").read_text(encoding="utf-8")
        text[CHILD / "comfy_nodes/reference_blend.py"] = (CHILD / "comfy_nodes/reference_blend.py").read_text(
            encoding="utf-8")
        self.assertEqual(len(oi.EXCLUDED), 7)
        for contribution, spellings in oi.EXCLUDED.items():
            for path, body in text.items():
                for spelling in spellings:
                    self.assertNotIn(spelling, body, f"{contribution} appears in {path.name}")
        # Attribution names the upstream pack but ships none of it.
        self.assertIn("ComfyUI-MiniMaxH3-Experiment", (CHILD / "NOTICE").read_text(encoding="utf-8"))
        self.assertEqual(sorted(path.name for path in (CHILD / "extensions/steerable_motion.provider").iterdir()),
                         ["context_smashing.yaml"])

    def test_the_author_example_is_the_replayed_flow(self):
        self.assertEqual(json.loads(EXAMPLE.read_text(encoding="utf-8")),
                         json.loads(json.dumps(worked_example())))


FLAT_SCRIPT = textwrap.dedent('''
    import json, sys
    from pathlib import Path
    host, child = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path[:0] = [str(host)] + ([str(child)] if child.is_dir() else [])
    import yaml
    from providers import reference_contract as rc
    from providers.contributions import ProviderContribution, assemble_snapshot
    LIMITS = {"prompt": {"status": "compiles", "node_requirements": [],
                         "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}}
    out = {"host": str(Path(rc.__file__).resolve().parent.parent) == str(host.resolve())}
    contributions = []
    if child.is_dir():
        raw = yaml.safe_load((child / "extensions/steerable_motion.provider/context_smashing.yaml").read_text())
        fields = {k: v for k, v in raw.items() if k not in ("api", "name", "summary", "example", "entry",
                  "version", "status", "deprecated", "budget", "effects", "compatibility")}
        contributions.append(ProviderContribution("context_smashing.context_smashing", 1,
            {"pack": "context_smashing", "version": "0.1.0", "digest": "a" * 12}, fields))
    snapshot = assemble_snapshot(LIMITS, contributions)
    query = {"host": "steerable_motion", "entry": "h3", "operation": "context_smashing.omni_reference_blend",
             "version": 1, "shot_occurrence": "shot-7", "input_id": "actor", "component": "image"}
    answer = rc.preflight(snapshot, query)
    out["status"] = answer["status"]
    out["choices"] = [row["provider"] for row in answer["choices"]]
    out["providers"] = [row["id"] for row in snapshot.document["providers"]]
    out["operations"] = sorted(snapshot.document.get("operations") or {})
    selection = dict(query, provider="context_smashing.omni_reference_blend", digest=sys.argv[3],
                     selection_revision=sys.argv[4])
    recheck = rc.recheck_selection(snapshot, selection)
    out["recheck"] = [recheck["status"], recheck["intent"]["provider"]]
    out["stock"] = rc.preflight(snapshot, dict(query, operation="reference.strength"))["status"]
    print(json.dumps(out))
''')


class FlatHost(unittest.TestCase):
    """The same flow on an isolated flat host, with the child present and then removed."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.host, cls.child = base / "steerable_motion", base / "context_smashing"
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(ROOT / "providers", cls.host / "providers", ignore=ignore)
        shutil.copytree(ROOT / "extensions/points", cls.host / "extensions/points", ignore=ignore)
        shutil.copytree(CHILD, cls.child, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
        snapshot = assemble_snapshot(LIMITS, [load_child()])
        cls.answer = rc.preflight(snapshot, QUERY)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_flat(self):
        choice = self.answer["choices"][0]
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        done = subprocess.run(
            [sys.executable, "-c", FLAT_SCRIPT, str(self.host), str(self.child), choice["digest"],
             self.answer["selection_revision"]],
            capture_output=True, text=True, cwd=self.tmp.name, env=env, check=True)
        return json.loads(done.stdout)

    def test_the_flat_child_installs_and_removes_cleanly(self):
        installed = self.run_flat()
        self.assertTrue(installed["host"])
        self.assertEqual(installed["status"], rc.OK)
        self.assertEqual(installed["choices"], [oi.OPERATION])
        self.assertEqual(installed["providers"], [OWNER, "steerable_motion.prompt"])
        self.assertEqual(installed["operations"], [f"{oi.OPERATION}@1"])
        self.assertEqual(installed["recheck"], [rc.OK, oi.OPERATION])
        self.assertEqual(installed["stock"], rc.UNAVAILABLE)

        shutil.rmtree(self.child)
        removed = self.run_flat()
        self.assertTrue(removed["host"])
        self.assertEqual(removed["providers"], ["steerable_motion.prompt"])
        self.assertEqual(removed["operations"], [])
        self.assertEqual(removed["status"], rc.UNAVAILABLE)
        self.assertEqual(removed["choices"], [])
        # The saved selection keeps its intent and names a remedy; it is never swapped or dropped.
        self.assertEqual(removed["recheck"], [rc.UNAVAILABLE, oi.OPERATION])
        self.assertEqual(removed["stock"], installed["stock"])

    def test_the_host_without_the_child_declines_with_a_remedy(self):
        snapshot = assemble_snapshot(LIMITS, [])
        answer = rc.preflight(snapshot, QUERY)
        self.assertEqual(answer["status"], rc.UNAVAILABLE)
        self.assertTrue(answer["remedies"])
        with self.assertRaises(rc.ReferenceContractError):
            rc.discover(snapshot, QUERY)
        self.assertEqual(snapshot.document["providers"][0]["id"], "steerable_motion.prompt")


if __name__ == "__main__":
    unittest.main()
