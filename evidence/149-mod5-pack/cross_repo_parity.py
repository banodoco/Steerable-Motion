"""Cross-repo check: the pack's contract module against the astrid-agent mirror.

usage: python cross_repo_parity.py <pack root> <agent root>
Loads both ``reference_contract.py`` files by path and compares vocabulary,
refusal codes and refusal texts for identical inputs.
"""
import importlib.util
import json
import sys
from pathlib import Path

pack_root, agent_root = map(Path, sys.argv[1:3])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = load("pack_rc", pack_root / "providers/reference_contract.py")
agent = load("agent_rc", agent_root / "astrid/packs/h3_av/providers/reference_contract.py")
differences = []

codes = sorted(name for name, value in vars(agent).items()
               if name.isupper() and isinstance(value, str) and name != "OPERATIONS_FIELD")
for name in [*codes, "LOWERING_PRESETS", "PROJECTION_OUTPUTS", "PROJECTION_FIELDS", "COMPONENTS"]:
    if getattr(pack, name, None) != getattr(agent, name):
        differences.append(f"constant {name}")


def outcome(module, call):
    try:
        return ("ok", json.dumps(call(module), sort_keys=True, default=list))
    except module.ReferenceContractError as exc:
        return ("refused", exc.code, str(exc))


ROW = {"operation": "dial.mix", "version": 1, "kind": "dial.mix", "schema": {"type": "number"}}
BASE = {"signal": "s", "follow": "occ", "preset": "custom", "output": "scalar"}
cases = {
    "owner": lambda m: m.validate_occurrence_declaration("dial", ROW),
    "non_object": lambda m: m.validate_occurrence_declaration("dial.pack", []),
    "unknown_field": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "x": 1}),
    "missing_field": lambda m: m.validate_occurrence_declaration("dial.pack", {}),
    "operation": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "operation": "x"}),
    "version": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "version": 0}),
    "kind": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "kind": "a.b"}),
    "components": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "components": []}),
    "external_ref": lambda m: m.validate_occurrence_declaration(
        "dial.pack", {**ROW, "schema": {"$ref": "https://x.invalid/s"}}),
    "bad_schema": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "schema": {"type": "no"}}),
    "default": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "default": "a"}),
    "caption": lambda m: m.validate_occurrence_declaration("dial.pack", {**ROW, "caption": " "}),
    "admitted": lambda m: m.validate_occurrence_declaration("dial.pack", ROW),
    "duplicate": lambda m: m.validate_provider_occurrences(
        "dial.pack", {"capabilities": {"dial.mix": {}}, "occurrences": [ROW, ROW]}),
    "undeclared": lambda m: m.validate_provider_occurrences("dial.pack", {"occurrences": [ROW]}),
    "unknown_operation": lambda m: m.resolve_operation({}, "dial.mix", 1),
    "scalar_only": lambda m: m.require_static_target("dial.mix@1", ROW, is_dynamic=True),
    "shape": lambda m: m.admit_projection_binding("o", {"value": 1}),
    "projection_object": lambda m: m.admit_projection_binding("o", {"projection": 1}),
    "no_signal": lambda m: m.admit_projection_binding("o", {"projection": {}}),
    "two_refs": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "pinned": "a" * 64}}),
    "positional": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "follow": "2"}}),
    "bad_pin": lambda m: m.admit_projection_binding(
        "o", {"projection": {"signal": "s", "pinned": "x", "preset": "custom", "output": "scalar"}}),
    "preset": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "preset": "no"}}),
    "output": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "output": "no"}}),
    "no_asset_type": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "output": "asset"}}),
    "extra_asset_type": lambda m: m.admit_projection_binding("o", {"projection": {**BASE, "asset_type": "CURVE"}}),
    "accepted": lambda m: m.admit_projection_binding("o", {"projection": BASE}),
    "port": lambda m: m.mismatched_projection_port("o", BASE, "STRING"),
}
for name, call in cases.items():
    first, second = outcome(pack, call), outcome(agent, call)
    if first != second:
        differences.append(f"case {name}: pack={first} agent={second}")

schema = "extensions/points/provider.schema.json"
branches = [json.loads(path.read_text())["$defs"]["input_binding"]["oneOf"]
            for path in (pack_root / schema, agent_root / "astrid/packs/h3_av" / schema)]
if branches[0] != branches[1]:
    differences.append("schema $defs.input_binding.oneOf")

print(f"{len(codes)} string constants, {len(cases)} refusal/admission cases, "
      f"{len(branches[0])} input_binding branches compared")
print(f"HOST_OPERATIONS pack={sorted(pack.HOST_OPERATIONS)} agent={sorted(agent.HOST_OPERATIONS)}")
for line in differences:
    print("DIFF", line)
print(f"differences: {len(differences)}")
raise SystemExit(1 if differences else 0)
