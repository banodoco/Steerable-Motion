"""SM-17: exercise the installed NKD and Dials subpacks (Plan 140).

Run from the pack root:

    python -m pytest -q subpacks/nkd/tests/test_steering_delivery.py

Fixture evidence only: no worker, no GPU, no ComfyUI engine, no model load and no
network. The two staged children are admitted exactly as the host admits them
(YAML metadata, no provider code), then the NKD Event Curve graph and the Dials
loader -> rack binding are checked against their pinned node origins. Paid
inference stays with SM-11.
"""
import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
NKD = ROOT / "subpacks/nkd"
DIALS = ROOT / "subpacks/dials"
LOADER = DIALS / "comfy_nodes/__init__.py"
for path in (ROOT, NKD):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from media_curve import build_graph, curve_spec  # noqa: E402
from providers.contributions import ProviderContribution, assemble_snapshot, thaw  # noqa: E402

# The contribution envelope: everything else is a point field (EXTENSIBILITY 2.4).
ENVELOPE = ("api", "name", "summary", "example", "entry", "version", "status",
            "deprecated", "budget", "effects", "compatibility")
NKD_NODE = "NKDEventCurveAudio"
DIAL_LOADER = "AstridDialsLoadAdmittedDial"
RACK_NODE = "MAIDialRack"
RACK_KIND = "dials.rack"
# One ``prompt`` row is enough to admit; neither child advertises a native capability.
LIMITS = {"prompt": {"status": "compiles", "node_requirements": [],
                     "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}}


def read_json(pack, name):
    return json.loads((ROOT / "subpacks" / pack / name).read_text(encoding="utf-8"))


def read_contribution(pack, key):
    """Read one staged contribution exactly as the host does: envelope plus point fields."""
    raw = yaml.safe_load((ROOT / f"subpacks/{pack}/extensions/steerable_motion.provider/{key}.yaml")
                         .read_text(encoding="utf-8"))
    fields = {name: value for name, value in raw.items() if name not in ENVELOPE}
    contribution = ProviderContribution(
        f"{pack}.{key}", raw["api"],
        {"pack": pack, "version": str(raw.get("version", "0.1.0")), "digest": "a" * 12}, fields)
    return contribution, raw


def module_constant(name):
    """Read one declared constant from the staged loader source without importing the engine."""
    module = ast.parse(LOADER.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return node.value
    raise AssertionError(f"{name} is not declared in {LOADER}")


class InstalledSteeringDelivery(unittest.TestCase):
    """The staged NKD and Dials children, admitted and exercised on CPU."""

    @classmethod
    def setUpClass(cls):
        cls.nkd, cls.nkd_raw = read_contribution("nkd", "nkd")
        cls.rack, cls.rack_raw = read_contribution("dials", "rack")
        cls.nkd_source = read_json("nkd", "node-source.json")
        cls.dials_source = read_json("dials", "node-source.json")
        cls.contract = read_json("dials", "source-contract.json")
        cls.snapshot = assemble_snapshot(LIMITS, [cls.nkd, cls.rack],
                                         admitted_actions=["nkd.media_curve"])

    def admitted(self, identifier):
        return next(row for row in self.snapshot.document["providers"] if row["id"] == identifier)

    def test_both_children_admit_as_metadata_only(self):
        self.assertEqual([row["id"] for row in self.snapshot.document["providers"]],
                         ["dials.rack", "nkd.nkd", "steerable_motion.prompt"])
        for raw in (self.nkd_raw, self.rack_raw):
            self.assertEqual(raw["api"], 1)
            self.assertEqual(raw["effects"], "none")
            self.assertTrue(raw["summary"] and "\n" not in raw["summary"])
            self.assertNotIn("id", raw)
        # Admission keeps the point fields verbatim; it imports no provider code.
        self.assertEqual(thaw(self.admitted("dials.rack")["fields"]["nodes"]), self.rack_raw["nodes"])
        self.assertEqual(thaw(self.admitted("nkd.nkd")["fields"]["actions"]), ["nkd.media_curve"])
        self.assertEqual(thaw(self.snapshot.document["selected"]), [])

    def test_node_origins_survive_the_move(self):
        nkd = self.nkd_source
        self.assertEqual(nkd["repository"],
                         "https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools.git")
        self.assertEqual(nkd["commit"], "c157722a2b484d80dee6b6d3f166c90d9ec197b8")
        self.assertEqual([(row["repository"], row["commit"]) for row in self.nkd_raw["nodes"]],
                         [(nkd["repository"], nkd["commit"])])
        self.assertEqual(self.nkd_raw["nodes"][0]["classes"], nkd["object_info"]["classes"])
        self.assertEqual(nkd["object_info"]["classes"], [NKD_NODE, "NKDMiniMaxGuides"])
        self.assertEqual(nkd["object_info"]["pack_slug"], "ComfyUI-NKD-Basic-Tools")
        dials = self.dials_source
        self.assertEqual(dials["commit"], self.contract["source_commit"])
        self.assertEqual([(row["repository"], row["commit"]) for row in self.rack_raw["nodes"]],
                         [(dials["loader_source"]["repository"], dials["loader_source"]["commit"]),
                          (dials["repository"], dials["commit"])])
        self.assertEqual(self.rack_raw["nodes"][1]["classes"], [RACK_NODE])
        self.assertIn(RACK_NODE, dials["object_info"]["classes"])
        self.assertEqual(dials["loader_source"]["class"], DIAL_LOADER)
        self.assertEqual(dials["loader_source"]["subpath"], "dials/comfy_nodes")

    def test_event_curve_binds_the_pinned_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            points = Path(tmp) / "points.json"
            values = [[0, 0], [0.5, 0.3], [1, 0]]
            points.write_text(json.dumps({"points": values}), encoding="utf-8")
            spec, _ = curve_spec(mode="W", length=1.0, fps=24, offset=0.25, points=points)
            graph = build_graph(spec)
            api = graph.compile("api")
            event = next(row for row in api.values() if row["class_type"] == NKD_NODE)
            self.assertEqual(event["inputs"]["guide"], "W Guide")
            self.assertEqual(event["inputs"]["length"], 24)
            self.assertEqual(event["inputs"]["fps"], 24.0)
            self.assertEqual(event["inputs"]["phase"], 0.25)
            self.assertEqual(json.loads(event["inputs"]["curve"])["points"], values)
            self.assertEqual({row["class_type"] for row in api.values()}, {NKD_NODE, "SaveAudio"})
            refs = graph.requirements.custom_node_refs
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs[0]["commit"], self.nkd_source["commit"])
            self.assertEqual(refs[0]["url"], self.nkd_source["repository"])
            self.assertEqual(refs[0]["classes"], [NKD_NODE])

    def test_loader_binds_one_admitted_dial_to_the_rack(self):
        self.assertEqual(len(self.rack_raw["lowerings"]), 1)
        lowering = self.rack_raw["lowerings"][0]
        self.assertEqual(lowering["socket"], "model")
        self.assertEqual(lowering["output"], "MODEL")
        self.assertEqual(lowering["node"],
                         {"repository": self.dials_source["repository"],
                          "commit": self.dials_source["commit"], "class": RACK_NODE})
        binding = lowering["inputs"]["dials.dial_0"]
        self.assertEqual(binding["expected_type"], self.rack_raw["ports"]["dials.dial_0"])
        self.assertEqual(binding["expected_type"], "DIAL")
        loader = binding["loader"]
        declared = self.dials_source["loader_source"]
        typed = self.contract["typed_loader"]
        self.assertEqual(loader["class"], declared["class"])
        self.assertEqual(loader["class"], typed["class"])
        self.assertEqual(loader["class"], DIAL_LOADER)
        self.assertEqual(loader["input"], declared["input"]["name"])
        self.assertEqual(loader["input"], typed["input"]["name"])
        self.assertEqual(loader["output"], declared["output"]["name"])
        self.assertEqual(loader["output"], typed["output"]["name"])
        self.assertEqual((loader["repository"], loader["commit"]),
                         (declared["repository"], declared["commit"]))
        # One fixed global unit-strength row: the admitted dial, not a rack language.
        self.assertEqual(json.loads(lowering["inputs"]["rack"]["value"]),
                         [{"input": "dial_0", "strength": 1}])
        self.assertEqual(set(lowering["inputs"]), {"model", "rack", "dials.dial_0", "curve_audio"})

    def test_loader_declares_the_admitted_node_schema(self):
        # The staged loader's own ComfyUI node schema, read from source without importing the
        # engine, so the admitted class, its single DIAL output and its managed input are pinned
        # here and not only in the frozen contract.
        module = ast.parse(LOADER.read_text(encoding="utf-8"))
        cls = next(node for node in module.body
                   if isinstance(node, ast.ClassDef) and node.name == DIAL_LOADER)
        assigned = {stmt.targets[0].id: stmt.value for stmt in cls.body
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)}
        self.assertEqual(ast.literal_eval(assigned["RETURN_TYPES"]), ("DIAL",))
        self.assertEqual(ast.literal_eval(assigned["RETURN_NAMES"]), ("dial",))
        self.assertEqual(ast.literal_eval(assigned["FUNCTION"]), "load")
        self.assertEqual(ast.literal_eval(assigned["CATEGORY"]), "Astrid/Dials")
        inputs = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "INPUT_TYPES")
        self.assertEqual(ast.literal_eval(inputs.body[0].value),
                         {"required": {"file": ("STRING", {"forceInput": True})}})
        mappings = next(stmt.value for stmt in module.body
                        if isinstance(stmt, ast.Assign)
                        and getattr(stmt.targets[0], "id", None) == "NODE_CLASS_MAPPINGS")
        self.assertEqual([key.value for key in mappings.keys], [DIAL_LOADER])
        # The source schema agrees with the admitted loader contract the rack lowering binds.
        typed = self.contract["typed_loader"]
        self.assertEqual(typed["class"], DIAL_LOADER)
        self.assertEqual(typed["input"], {"name": "file", "type": "STRING"})
        self.assertEqual(typed["output"], {"name": "dial", "type": "DIAL"})

    def test_rack_declares_each_node_class_once(self):
        classes = [name for row in self.rack_raw["nodes"] for name in row["classes"]]
        self.assertEqual(classes, [DIAL_LOADER, RACK_NODE])
        self.assertEqual(len(classes), len(set(classes)))
        footprint = self.rack_raw["footprint"]["node_classes"]
        self.assertEqual(footprint, [DIAL_LOADER, RACK_NODE])
        self.assertEqual(len(footprint), len(set(footprint)))
        self.assertEqual(set(footprint), set(classes))
        # The rack family is owned once, by the pinned Dials source.
        declared = self.contract["declared_classes"]
        self.assertEqual(declared["rack_owner_otherwise"], "ComfyUI-Dials")
        self.assertFalse(set(declared["standalone_original"]) & set(declared["rack_family"]))
        self.assertIn(RACK_NODE, declared["rack_family"])
        self.assertEqual(self.rack_raw["lowerings"][0]["node"]["class"], RACK_NODE)

    def test_footprint_reports_the_declared_rack_surfaces(self):
        footprint = self.rack_raw["footprint"]
        self.assertEqual({(row["surface"], row["mode"], row.get("scope", "global"))
                          for row in footprint["writes"]},
                         {("weights:diffusion_model.condition_proj.bias", "additive", "global"),
                          ("wrapper:diffusion_model/mai_dial_post", "chain", "global")})
        self.assertEqual((footprint["requirements"], footprint["refuses"], footprint["cost"]), ([], [], 0))
        self.assertEqual(self.nkd_raw["footprint"],
                         {"writes": [], "requirements": [], "refuses": [], "cost": 0})
        # The capability is not admitted, so the snapshot carries no rack footprint.
        capability = thaw(self.snapshot.document["capabilities"][RACK_KIND])
        self.assertEqual(capability["status"], "unavailable")
        self.assertEqual(capability["family"], "Process")
        self.assertEqual(capability["footprint"],
                         {"writes": [], "requirements": [], "refuses": [], "cost": 0})

    def test_absent_assets_are_explained(self):
        self.assertEqual(self.dials_source["loader_source"]["status"], "source_only_unprovisioned")
        self.assertEqual(self.contract["typed_loader"]["status"], "source_only_unprovisioned")
        self.assertEqual(self.contract["evidence_kind"], "pinned_source_inspection_only")
        self.assertTrue(self.contract["integration_state"].startswith("Option A2"))
        self.assertIn("no installed provider receipt", self.contract["integration_state"])
        self.assertEqual(self.contract["asset_license"]["dial_weights"],
                         "MiniMax H3 Community License Agreement")
        self.assertEqual(self.contract["typed_loader"]["provisioning"],
                         "No approved selected-node provision path. "
                         "Maintained host pin validation must refuse selection.")
        self.assertFalse(list(NKD.rglob("*.safetensors")))
        self.assertFalse(list(DIALS.rglob("*.safetensors")))
        limits = thaw(self.snapshot.document["capabilities"][RACK_KIND])["limits"]
        self.assertIn("not admitted as worker custom-node sources", limits["reason"])

    def test_dial_library_point_is_the_host_identity(self):
        # Fix #4: the staged loader names the host library point, not the retired
        # h3_av pack, and keeps no alias for it.
        host = yaml.safe_load((ROOT / "pack.yaml").read_text(encoding="utf-8"))
        self.assertEqual(host["id"], "steerable_motion")
        self.assertTrue((ROOT / "extensions/points/library.yaml").is_file())
        point = f"{host['id']}.library"
        self.assertEqual(self.contract["typed_loader"]["library_point"], point)
        self.assertEqual(point, "steerable_motion.library")
        retired = "h3_av" + ".library"  # split so this scanner's own source stays clean
        for pack in ("nkd", "dials"):
            for path in sorted((ROOT / "subpacks" / pack).rglob("*")):
                if path.is_file() and path.suffix in {".json", ".yaml", ".yml", ".py", ".md"}:
                    self.assertNotIn(retired, path.read_text(encoding="utf-8"), str(path))
        # Selection is the admitted library identity, never a model-folder filename.
        self.assertEqual(self.contract["typed_loader"]["selection_fields"],
                         ["contribution", "entry"])
        self.assertEqual(self.rack_raw["parameters_schema"]["properties"]["dial_asset"]["required"],
                         ["contribution", "entry"])

    def test_disabled_capability_refuses_the_job(self):
        with self.assertRaisesRegex(ValueError, f"{RACK_KIND} and job: capability is unavailable"):
            assemble_snapshot(LIMITS, [self.nkd, self.rack], used_kinds=[RACK_KIND],
                              admitted_actions=["nkd.media_curve"])

    def test_removed_provider_refuses_the_job(self):
        with self.assertRaisesRegex(ValueError,
                                    f"{RACK_KIND} and provider inventory: capability is absent"):
            assemble_snapshot(LIMITS, [self.nkd], used_kinds=[RACK_KIND],
                              admitted_actions=["nkd.media_curve"])

    def test_install_declares_no_download_or_arbitrary_path(self):
        for pack in ("nkd", "dials"):
            manifest = read_json(pack, "pack.yaml")
            # Every path the install declares: pack resources, the skill document and
            # each action's own resources. None may be a download or an arbitrary path.
            declared = [resource["path"] for resource in manifest["resources"]]
            declared.append(manifest["documentation"]["path"])
            for action in manifest.get("actions", {}).values():
                declared.extend(resource["path"] for resource in action.get("resources", []))
            for path in declared:
                self.assertFalse(path.startswith(("http://", "https://", "/", "~")), path)
                self.assertTrue((ROOT / "subpacks" / pack / path).is_file(), path)
        for raw in (self.nkd_raw, self.rack_raw):
            self.assertNotIn("download", raw)
            self.assertNotIn("url", raw)
        # The loader accepts only the digest-prefixed managed engine-input basename.
        self.assertEqual(self.contract["typed_loader"]["managed_input"],
                         "CS-17 verified extensionless digest-prefixed engine-input member")
        self.assertEqual(self.contract["typed_loader"]["input"], {"name": "file", "type": "STRING"})
        self.assertEqual(module_constant("_MEMBER").args[0].value,
                         "[0-9a-f]{16}-provider_asset_[0-9a-f]{64}")
        self.assertEqual(set(ast.literal_eval(module_constant("_KEYS"))),
                         set(self.contract["typed_loader"]["accepted_tensor_keys"]))


if __name__ == "__main__":
    unittest.main()
