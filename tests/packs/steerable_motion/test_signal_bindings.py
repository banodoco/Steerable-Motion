"""Plan 149 MOD-5: resolve one request's bindings, and replay them (pack half).

The first block mirrors the astrid-agent test of the same name, so the
canonical schema and contract cannot quietly say something different from the
copy generated from them. The second block is the pack join: a projection-sourced
lowering input resolved through the contribution snapshot, managed inputs and
socket assembly, then replayed.

The pack imports nothing from Astrid, so the frozen SDK vocabulary is pinned
here as literals.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

from generation.stages import _resolved_job_view
from h3 import generation as h3_generation
from providers import reference_contract as rc
from providers.contributions import (
    ArchivedBindings,
    ProviderContribution,
    ProviderInputs,
    assemble_snapshot,
    snapshot_for_job,
    snapshot_from_job,
    thaw,
)

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "extensions/points/provider.schema.json"

NUMBER = {"type": "number", "minimum": 0, "maximum": 1}
LOADER = {"repository": "https://example.invalid/nodes.git", "commit": "0" * 40,
          "class": "Loader", "input": "in", "output": "out"}

#: One projected binding per representation the preset can lower into.
PROJECTIONS = [
    {"projection": {"signal": "kick_events_v1", "follow": "song_occurrence_2",
                    "preset": "scalar_per_frame", "output": "scalar"}},
    {"projection": {"signal": "kick_events_v1", "pinned": "a" * 64,
                    "preset": "constant_only", "output": "string"}},
    {"projection": {"signal": "kick_events_v1", "follow": "song_occurrence_2",
                    "preset": "custom", "output": "asset", "asset_type": "CURVE"}},
]

#: Every source the schema admitted BEFORE MOD-5; each must still validate.
LEGACY_SOURCES = [
    {"value": 0.5},
    {"source": "model"},
    {"source": "length"},
    {"parameter": "strength", "index": 0},
    {"audio_occurrence": "occ_chorus_2"},
    {"admitted_asset": "curve", "expected_type": "CURVE", "loader": LOADER},
]


def _schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    definition = {"$ref": "#/$defs/input_binding", "$defs": schema["$defs"]}
    return jsonschema.Draft202012Validator(definition), schema


def _declaration(operation, kind, *, version=1, components=("video",), schema=None, **extra):
    row = {"operation": operation, "version": version, "kind": kind, "schema": schema or dict(NUMBER)}
    if components is not None:
        row["components"] = list(components)
    row.update(extra)
    return row


def _provider(identifier, kind, declarations, capabilities):
    return {"id": identifier, "api": 1,
            "provenance": {"pack": identifier.split(".", 1)[0], "version": "1", "digest": "a" * 12},
            "fields": {"capabilities": capabilities, "occurrences": list(declarations)}}


def _document(providers, capabilities):
    return {"capabilities": capabilities, "providers": list(providers)}


def _dial_document(*, schema=None, components=("video",)):
    capabilities = {"dial.mix": {"family": "Context"}}
    row = _declaration("dial.mix", "dial.mix", schema=schema, components=components)
    return _document([_provider("dial.pack", "dial.mix", [row], capabilities)], capabilities)


def _orbit_index():
    capabilities = {"camrig.orbit": {"family": "Process"}}
    row = _declaration("camrig.orbit", "camrig.orbit", components=None)
    return rc.operation_index(_document([_provider("camrig.pack", "camrig.orbit", [row], capabilities)],
                                        capabilities))


# ---------------------------------------------------------------------------
# The canonical schema admits exactly one new projection source
# ---------------------------------------------------------------------------


def test_a_projection_sourced_binding_validates():
    validator, _ = _schema()
    for binding in PROJECTIONS:
        assert validator.is_valid(binding), binding


def test_every_source_the_schema_already_admitted_still_validates():
    validator, _ = _schema()
    for binding in LEGACY_SOURCES:
        assert validator.is_valid(binding), binding


def test_the_schema_gains_exactly_one_projection_branch():
    _, schema = _schema()
    branches = schema["$defs"]["input_binding"]["oneOf"]
    assert len(branches) == 6
    assert [sorted(branch["properties"]) for branch in branches] == [
        ["admitted_asset", "expected_type", "loader"],
        ["audio_occurrence"],
        ["source"],
        ["index", "parameter"],
        ["value"],
        ["projection"],
    ]


def test_a_bare_projection_shorthand_is_refused():
    validator, _ = _schema()
    assert not validator.is_valid({"source": "projection"})
    assert not validator.is_valid({"projection": "kick_events_v1"})
    assert not validator.is_valid({"projection": {"signal": "kick_events_v1"}})


def test_a_projection_needs_exactly_one_primary_reference():
    validator, _ = _schema()
    base = {"signal": "kick_events_v1", "preset": "scalar_per_frame", "output": "scalar"}
    assert not validator.is_valid({"projection": base})
    both = {**base, "follow": "song_occurrence_2", "pinned": "a" * 64}
    assert not validator.is_valid({"projection": both})
    assert validator.is_valid({"projection": {**base, "follow": "song_occurrence_2"}})
    assert validator.is_valid({"projection": {**base, "pinned": "a" * 64}})


def test_a_typed_asset_projection_declares_its_asset_type():
    validator, _ = _schema()
    asset = {"signal": "s", "pinned": "a" * 64, "preset": "custom", "output": "asset"}
    assert not validator.is_valid({"projection": asset})
    assert validator.is_valid({"projection": {**asset, "asset_type": "CURVE"}})
    scalar = {"signal": "s", "follow": "occ", "preset": "constant_only", "output": "scalar"}
    assert not validator.is_valid({"projection": {**scalar, "asset_type": "CURVE"}})


def test_the_schema_vocabulary_is_the_module_vocabulary():
    _, schema = _schema()
    projection = schema["$defs"]["input_binding"]["oneOf"][-1]["properties"]["projection"]
    assert projection["properties"]["preset"]["enum"] == list(rc.LOWERING_PRESETS)
    assert projection["properties"]["output"]["enum"] == list(rc.PROJECTION_OUTPUTS)
    assert projection["required"] == ["signal", "preset", "output"]


def test_the_removed_clocks_are_not_admitted():
    _, schema = _schema()
    clocks = schema["properties"]["clocks"]["additionalProperties"]["properties"]["clock"]["enum"]
    assert not {"reference_media_time", "out_of_canvas_position"} & set(clocks)


# ---------------------------------------------------------------------------
# The frozen SDK vocabulary is mirrored, not forked
# ---------------------------------------------------------------------------


def test_the_projection_vocabulary_matches_the_frozen_sdk():
    assert rc.LOWERING_PRESETS == ("scalar_per_frame", "scalar_per_group", "constant_only",
                                   "events_per_frame", "custom")
    assert rc.DYNAMIC_BINDING_ON_SCALAR == "dynamic_binding_on_scalar"


def test_the_refusal_shape_matches_the_frozen_sdk():
    assert rc.refusal(rc.UNKNOWN_OPERATION, "detail", "remedy") == {
        "status": "refused", "code": "unknown_operation", "detail": "detail", "remedy": "remedy"}


def test_the_positional_occurrence_code_matches_the_frozen_sdk():
    assert rc.POSITIONAL_OCCURRENCE_ID == "positional_occurrence_id"


# ---------------------------------------------------------------------------
# Operations resolve from the descriptors
# ---------------------------------------------------------------------------


def test_only_the_published_strength_contract_is_host_owned():
    assert sorted(rc.HOST_OPERATIONS) == ["reference.strength@1"]
    operations = rc.operation_index(_dial_document(schema={"type": "string"}))
    assert sorted(operations) == ["dial.mix@1"]
    assert operations["dial.mix@1"]["schema"] == {"type": "string"}
    assert operations["dial.mix@1"]["choices"][0]["owner"] == "dial.pack"


def test_a_non_media_target_may_omit_its_components():
    assert _orbit_index()["camrig.orbit@1"]["choices"][0]["components"] == []
    admitted = rc.validate_occurrence_declaration(
        "camrig.pack", _declaration("camrig.orbit", "camrig.orbit", components=None))
    assert "components" not in admitted


def test_a_media_target_must_name_a_real_component():
    for components in (["depth"], [], ["video", "video"]):
        row = _declaration("dial.mix", "dial.mix", components=components)
        with pytest.raises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration("dial.pack", row)
        assert caught.value.code == rc.INVALID_COMPONENTS


def test_a_provider_that_declares_no_occurrences_is_admitted():
    assert rc.validate_provider_occurrences("dial.pack", {"capabilities": {}}) == ()


def test_a_duplicate_media_source_is_refused_by_name():
    row = _declaration("dial.mix", "dial.mix")
    fields = {"capabilities": {"dial.mix": {}}, "occurrences": [row, dict(row)]}
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.validate_provider_occurrences("dial.pack", fields)
    assert caught.value.code == rc.DUPLICATE_OCCURRENCE
    assert "duplicate occurrence" in str(caught.value)


def test_a_changed_value_source_is_refused_by_name():
    capabilities = {"dial.mix": {"family": "Context"}}
    first = _provider("dial.a", "dial.mix", [_declaration("dial.mix", "dial.mix")], capabilities)
    changed = _declaration("dial.mix", "dial.mix", schema={"type": "string"})
    second = _provider("dial.b", "dial.mix", [changed], capabilities)
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.operation_index(_document([first, second], capabilities))
    assert caught.value.code == rc.EQUIVALENCE_MISMATCH


def test_a_source_changed_against_the_host_contract_is_refused_by_name():
    capabilities = {"dial.strength": {"family": "Context"}}
    row = _declaration("reference.strength", "dial.strength", schema={"type": "string"})
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.operation_index(_document([_provider("dial.pack", "dial.strength", [row], capabilities)],
                                     capabilities))
    assert caught.value.code == rc.HOST_OPERATION_MISMATCH


def test_a_withdrawn_provider_is_refused_by_name():
    served = rc.operation_index(_dial_document())
    assert rc.resolve_operation(served, "dial.mix", 1)["operation"] == "dial.mix"
    withdrawn = rc.operation_index(_document([], {"dial.mix": {"family": "Context"}}))
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.resolve_operation(withdrawn, "dial.mix", 1)
    assert caught.value.code == rc.UNKNOWN_OPERATION


# ---------------------------------------------------------------------------
# The projection binding, and the scalar-only refusal
# ---------------------------------------------------------------------------


def test_a_projection_binding_is_admitted():
    for binding in PROJECTIONS:
        admitted = rc.admit_projection_binding("dial.pack", binding)
        assert admitted["status"] == "accepted"
        assert admitted["output"] == binding["projection"]["output"]


def test_a_projection_with_a_missing_pin_is_refused_by_name():
    for projection in ({"signal": "s", "preset": "scalar_per_frame", "output": "scalar"},
                       {"signal": "s", "pinned": "not-a-digest", "preset": "constant_only", "output": "scalar"}):
        with pytest.raises(rc.ReferenceContractError) as caught:
            rc.admit_projection_binding("dial.pack", {"projection": projection})
        assert caught.value.code == rc.MISSING_PRIMARY_REFERENCE


def test_a_projection_with_a_positional_occurrence_is_refused_by_name():
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.admit_projection_binding(
            "dial.pack",
            {"projection": {"signal": "s", "follow": "2", "preset": "scalar_per_frame", "output": "scalar"}})
    assert caught.value.code == rc.POSITIONAL_OCCURRENCE_ID


def test_a_dynamic_binding_on_a_scalar_only_target_is_refused_by_name():
    target = _orbit_index()["camrig.orbit@1"]
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.require_static_target("camrig.orbit@1", target, is_dynamic=True)
    assert caught.value.code == rc.DYNAMIC_BINDING_ON_SCALAR
    assert "scalar-only" in caught.value.detail
    assert rc.require_static_target("camrig.orbit@1", target, is_dynamic=False)["status"] == "accepted"
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.admit_projection_binding("camrig.pack", PROJECTIONS[0], target=target, is_dynamic=True)
    assert caught.value.code == rc.DYNAMIC_BINDING_ON_SCALAR
    media = rc.operation_index(_dial_document())["dial.mix@1"]
    assert rc.admit_projection_binding("dial.pack", PROJECTIONS[0], target=media,
                                       is_dynamic=True)["status"] == "accepted"


def test_a_projection_into_the_wrong_port_representation_is_refused_by_name():
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.mismatched_projection_port("dial.pack", PROJECTIONS[2]["projection"], "FLOAT")
    assert caught.value.code == rc.MISMATCHED_PROJECTION_PORT
    assert rc.mismatched_projection_port("dial.pack", PROJECTIONS[2]["projection"], "CURVE")["status"] == "accepted"


# ---------------------------------------------------------------------------
# The pack join: admission, managed inputs, socket assembly and replay
# ---------------------------------------------------------------------------

SONG = hashlib.sha256(b"song take one").hexdigest()
NEW_SONG = hashlib.sha256(b"song take two").hexdigest()
NODE = {"repository": "https://example.invalid/h3-projection-fixture.git", "commit": "d" * 40,
        "class": "FixtureConditioning"}
FOLLOW = {"signal": "kick_events_v1", "follow": "song", "preset": "scalar_per_frame", "output": "scalar"}
PINNED = {"signal": "kick_events_v1", "pinned": SONG, "preset": "constant_only", "output": "string"}
CURVE = {"signal": "kick_events_v1", "follow": "song", "preset": "custom", "output": "asset",
         "asset_type": "CURVE"}
AMOUNT = "fixture.conditioning.apply.amount"
LABEL = "fixture.conditioning.apply.label"
ENVELOPE = "fixture.conditioning.apply.envelope"
KEYS = {"keys": [{"at": 3000, "value": 1.0}, {"at": 8000, "value": 0.4}]}


def _projection_provider(projections, **fields):
    """A conditioning provider whose extra ports are fed by projections."""
    wires = {"scalar": "FLOAT", "string": "STRING", "asset": "CURVE"}
    ports = {"conditioning_in": "CONDITIONING", "result": "CONDITIONING",
             **{port: wires[projection["output"]] for port, projection in projections.items()}}
    inputs = {"conditioning_in": {"source": "conditioning"},
              **{port: {"projection": projection} for port, projection in projections.items()}}
    record = {"id": "apply", "socket": "conditioning", "node": NODE, "inputs": inputs,
              "outputs": ["result"], "output": "result", "stage": "post_join"}
    body = {"sockets": ["conditioning"],
            "nodes": [{"repository": NODE["repository"], "commit": NODE["commit"], "classes": [NODE["class"]]}],
            "ports": ports,
            "parameters_schema": {"type": "object", "additionalProperties": False, "properties": {}},
            "clocks": {},
            "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0,
                          "node_classes": [NODE["class"]]},
            "dependencies": [], "capabilities": {}, "actions": [],
            "intent": {"line": "Feed a projected signal", "choose_when": "Prove the projection join.",
                       "gives_up": "This synthetic fixture has no live execution claim."},
            "templates": ["fixture:conditioning"], "skill_section": "docs/fixture.md#sockets",
            "lowerings": [record], **fields}
    return ProviderContribution("fixture.conditioning", 1,
                                {"pack": "fixture", "version": "1", "digest": "e" * 64}, body)


def _result(projection, value, source=SONG, handle="action:rhythm.project/1"):
    return {"signal": projection["signal"], "preset": projection["preset"], "source_digest": source,
            "handle": handle, "value": value}


def _inputs(projections=None, results=None):
    projections = projections or {"amount": FOLLOW, "label": PINNED}
    if results is None:
        results = {AMOUNT: _result(FOLLOW, 0.25), LABEL: _result(PINNED, "0:0.25,8:1.0")}
    provider = _projection_provider(projections)
    return ProviderInputs(contributions=(provider,), selected=(provider.id,), projections=results)


def _job(*, seed=7, media=("song",)):
    conditioning = [{"occurrence": f"occurrence-{index}", "id": name, "asset": f"{name}.wav",
                     "modality": "audio", "use": "conditioning"} for index, name in enumerate(media, 1)]
    return {"canvas": {"width": 64, "height": 64, "frames": 24, "fps": 24, "sample_rate": 48000},
            "placed": [], "conditioning": conditioning, "prompt": "A shot", "model": {"adapters": []},
            "grants": [], "sampling": {"steps": 8, "seed": seed}, "passes": [], "branches": []}


def _occurrences(job, digest=SONG):
    return [{"occurrence": row["occurrence"], "asset": row["asset"], "sha256": digest}
            for row in job["conditioning"]]


def _resolve(job, inputs, *, digest=SONG, out_dir=None, prepared_files=None):
    return snapshot_for_job(h3_generation.LIMITS, job, inputs, occurrence_bindings=_occurrences(job, digest),
                            out_dir=out_dir, prepared_files=prepared_files)


def _seal(job, snapshot):
    return {**job, "contribution_snapshot": {"document": snapshot.as_dict(), "digest": snapshot.digest}}


@pytest.fixture
def assemble(monkeypatch):
    monkeypatch.setattr(h3_generation, "facts", lambda: SimpleNamespace(extension_facts={}))

    def run(snapshot, job):
        return h3_generation.prepare_socket_assembly(snapshot, job, frame_map=tuple(range(24)),
                                                     arrangement="native")

    return run


def test_admission_refuses_a_lowering_whose_projection_cannot_feed_its_port():
    provider = _projection_provider({"amount": FOLLOW}, ports={
        "conditioning_in": "CONDITIONING", "result": "CONDITIONING", "amount": "STRING"})
    with pytest.raises(rc.ReferenceContractError) as caught:
        assemble_snapshot(h3_generation.LIMITS, [provider])
    assert caught.value.code == rc.MISMATCHED_PROJECTION_PORT


def test_a_projection_source_lowers_into_scalar_and_string_with_one_identity_per_call(assemble):
    job = _job()
    snapshot = _resolve(job, _inputs())
    assembly = assemble(snapshot, job)
    [call] = assembly["lowerings"]
    assert call["inputs"]["amount"] == {"value": 0.25}
    assert call["inputs"]["label"] == {"value": "0:0.25,8:1.0"}
    assert len(call["projection_identity"]) == 64
    assert assembly["execution_identity"] == thaw(snapshot.document["execution_identity"])
    assert assembly["execution_identity"]["seed"] == 7
    records = {row["output"]: row for row in snapshot.as_dict()["projections"].values()}
    assert records["scalar"]["occurrence"] == "occurrence-1"
    assert records["scalar"]["handle"] == "action:rhythm.project/1"
    assert records["string"]["pinned"] == SONG
    changed = _resolve(job, _inputs(results={AMOUNT: _result(FOLLOW, 0.5),
                                             LABEL: _result(PINNED, "0:0.25,8:1.0")}))
    assert assemble(changed, job)["lowerings"][0]["projection_identity"] != call["projection_identity"]


def test_a_typed_asset_projection_is_a_managed_curve_asset_with_its_lineage(tmp_path, assemble):
    job, prepared = _job(), []
    inputs = _inputs({"envelope": CURVE}, {ENVELOPE: _result(CURVE, KEYS)})
    snapshot = _resolve(job, inputs, out_dir=tmp_path, prepared_files=prepared)
    [(name, receipt)] = snapshot.as_dict()["asset_bindings"].items()
    assert (receipt["kind"], receipt["output"], receipt["asset_type"], receipt["binding_type"]) == (
        "projection", "asset", "CURVE", "CURVE")
    assert receipt["handle"] == "action:rhythm.project/1" and "value" not in receipt
    [row] = prepared
    payload = Path(row["path"]).read_bytes()
    assert (row["asset"], row["sha256"]) == (name, hashlib.sha256(payload).hexdigest())
    assert json.loads(payload) == KEYS
    with pytest.raises(ValueError, match="no pinned loader"):
        assemble(snapshot, job)


def test_a_typed_asset_replays_from_its_archive_without_a_new_projection(tmp_path):
    job, prepared = _job(), []
    inputs = _inputs({"envelope": CURVE}, {ENVELOPE: _result(CURVE, KEYS)})
    snapshot = _resolve(job, inputs, out_dir=tmp_path / "first", prepared_files=prepared)
    [(name, receipt)] = snapshot.as_dict()["asset_bindings"].items()
    payload = Path(prepared[0]["path"]).read_bytes()
    archive = SimpleNamespace(
        manifest={"assets": [{"binding": name, "binding_type": "CURVE", "member": "assets/curve",
                              "sha256": receipt["sha256"], "size": receipt["size"],
                              "lineage": {"snapshot": {"document": snapshot.as_dict(),
                                                       "digest": snapshot.digest}}}]},
        members={"assets/curve": payload})
    restored = []
    replayed = snapshot_for_job(h3_generation.LIMITS, job, ArchivedBindings.from_archive(archive),
                                out_dir=tmp_path / "replay", prepared_files=restored)
    assert replayed.digest == snapshot.digest
    assert Path(restored[0]["path"]).read_bytes() == payload


def test_duplicate_media_is_refused_when_a_projection_follows_it():
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(_job(media=("song", "song")), _inputs())
    assert caught.value.code == "ambiguous_followed_occurrence"
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(_job(media=("voice",)), _inputs())
    assert caught.value.code == "unresolved_followed_occurrence"


def test_a_changed_source_or_a_wrong_pin_is_refused_by_name():
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(_job(), _inputs(), digest=NEW_SONG)
    assert caught.value.code == "changed_projection_source"
    results = {AMOUNT: _result(FOLLOW, 0.25), LABEL: _result(PINNED, "x", source=NEW_SONG)}
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(_job(), _inputs(results=results))
    assert caught.value.code == "changed_projection_source"


@pytest.mark.parametrize("result, code", [
    (None, "missing_projection_result"),
    ({**_result(FOLLOW, 0.25), "handle": " "}, "missing_projection_result"),
    ({**_result(FOLLOW, 0.25), "preset": "constant_only"}, "mismatched_projection_result"),
])
def test_a_missing_or_foreign_projection_result_is_refused_by_name(result, code):
    results = {LABEL: _result(PINNED, "x"), **({} if result is None else {AMOUNT: result})}
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(_job(), _inputs(results=results))
    assert caught.value.code == code


def test_a_result_value_of_the_wrong_type_is_refused():
    results = {AMOUNT: _result(FOLLOW, "loud"), LABEL: _result(PINNED, "x")}
    with pytest.raises(ValueError, match="does not match FLOAT"):
        _resolve(_job(), _inputs(results=results))


def test_a_withdrawn_projection_provider_is_refused():
    with pytest.raises(ValueError, match="provider is absent"):
        _resolve(_job(), ProviderInputs(selected=("fixture.conditioning",)))


def _dial_contribution(identifier="dial.pack", family="Context"):
    kind = "dial.mix"
    row = {"family": family, "shared_fields": {}, "params": {}, "limits": {}, "conflicts": [],
           "node_requirements": [], "status": "compiles", "source_kind": "astrid_rule", "source_ref": "fixture",
           "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}
    fields = thaw(_projection_provider({}).fields)
    fields.update(sockets=[], nodes=[], ports={}, lowerings=[], capabilities={kind: row},
                  occurrences=[_declaration("dial.mix", kind, components=None)])
    fields["footprint"]["node_classes"] = []
    return ProviderContribution(identifier, 1, {"pack": "dial", "version": "1", "digest": "a" * 12}, fields)


def test_preflight_offers_a_non_media_target_and_a_stale_preview_conflicts():
    query = {"host": rc.HOST, "entry": rc.ENTRY, "operation": "dial.mix", "version": 1}
    snapshot = assemble_snapshot(h3_generation.LIMITS, [_dial_contribution()])
    preview = rc.preflight(snapshot, query)
    assert preview["status"] == rc.OK
    assert preview["applicability"]["components"] == []
    assert rc.preflight(snapshot, {**query, "component": "video"})["status"] == rc.NOT_APPLICABLE
    selection = {**query, "provider": "dial.mix", "digest": preview["choices"][0]["digest"],
                 "selection_revision": preview["selection_revision"]}
    assert rc.recheck_selection(snapshot, selection)["status"] == rc.OK
    moved = assemble_snapshot(h3_generation.LIMITS, [_dial_contribution(family="Process")])
    assert rc.recheck_selection(moved, selection)["status"] == rc.CONFLICT
    gone = assemble_snapshot(h3_generation.LIMITS, [])
    assert rc.recheck_selection(gone, selection)["status"] == rc.UNAVAILABLE


def test_a_dynamic_edit_on_a_scalar_only_operation_is_refused_before_submission():
    snapshot = assemble_snapshot(h3_generation.LIMITS, [_dial_contribution()])
    edit = {"shot_occurrence": "shot-1", "input_id": "song", "component": "audio", "operation": "dial.mix",
            "version": 1, "provider": "dial.mix", "selection_revision": "r", "value": PROJECTIONS[0],
            "expected_revision": "0" * 12, "request_id": "edit-1"}
    with pytest.raises(rc.ReferenceContractError) as caught:
        rc.apply_edit(snapshot, edit, revision="0" * 12)
    assert caught.value.code == rc.DYNAMIC_BINDING_ON_SCALAR


def test_neutral_controls_leave_the_snapshot_and_assembly_unchanged(assemble):
    job = _job()
    fields = {"ports": {"conditioning_in": "CONDITIONING", "result": "CONDITIONING", "amount": "FLOAT"}}
    record = thaw(_projection_provider({}).fields)["lowerings"][0]
    record["inputs"]["amount"] = {"value": 0.25}
    provider = _projection_provider({}, lowerings=[record], **fields)
    plain = ProviderInputs(contributions=(provider,), selected=(provider.id,))
    offered = replace(plain, projections={AMOUNT: _result(FOLLOW, 0.9)})
    first, second = _resolve(job, plain), _resolve(job, offered)
    assert first.digest == second.digest
    assert not {"projections", "execution_identity"} & set(second.document)
    assembly = assemble(second, job)
    assert "execution_identity" not in assembly
    assert "projection_identity" not in assembly["lowerings"][0]


def test_a_replay_reuses_the_recorded_seed_and_mask_digest_and_adds_no_refinement_pass(assemble):
    job = _job()
    job["grants"] = [{"id": "song.edit[0]", "occurrence": "occurrence-1", "stream": "video",
                      "action": "generate", "interval": [0, 12], "region": {"rectangle": [0, 0, 8, 8]},
                      "strength": 1, "seed": 7, "references": []}]
    snapshot = _resolve(job, _inputs())
    sealed = _seal(job, snapshot)
    first = assemble(snapshot, job)
    replayed = snapshot_from_job(sealed)
    assert assemble(replayed, sealed) == first
    assert len(replayed.document["job_facts"]["passes"]) == len(job["passes"])
    reseeded = {**sealed, "sampling": {"steps": 8, "seed": 8}}
    with pytest.raises(ValueError, match="does not match its admitted contribution snapshot"):
        snapshot_from_job(reseeded)
    remasked = {**sealed, "grants": [{**job["grants"][0], "interval": [0, 18]}]}
    with pytest.raises(ValueError, match="never adds a refinement pass"):
        snapshot_from_job(remasked)


def test_retry_keeps_the_frozen_resolution_and_regenerate_resolves_the_changed_parent(assemble):
    job = _job()
    frozen = _resolve(job, _inputs())
    sealed = _seal(job, frozen)
    # Retry: the parent song moved on, but the sealed job never reads it again.
    retried = snapshot_from_job(sealed)
    assert retried.digest == frozen.digest
    assert assemble(retried, sealed) == assemble(frozen, job)
    # Regenerate: the current project resolves again, and the old result is stale.
    with pytest.raises(rc.ReferenceContractError) as caught:
        _resolve(job, _inputs(), digest=NEW_SONG)
    assert caught.value.code == "changed_projection_source"
    fresh = _resolve(job, _inputs(results={AMOUNT: _result(FOLLOW, 0.75, source=NEW_SONG),
                                           LABEL: _result(PINNED, "0:0.25,8:1.0")}), digest=NEW_SONG)
    # A different digest is a different submission, so earlier approval does not cover it.
    assert fresh.digest != frozen.digest
    assert assemble(fresh, job)["lowerings"][0]["inputs"]["amount"] == {"value": 0.75}


def test_the_resolved_view_shows_what_a_replay_reuses():
    job = _job()
    snapshot = _resolve(job, _inputs())
    view = _resolved_job_view(
        {"job": _seal(job, snapshot), "mask_schedule": {}, "intent_digest": "a" * 64, "job_digest": "b" * 64},
        {"compilation_digest": "0" * 64, "capabilities": {"conditioning": []}, "workflow_inputs": {}})
    assert view["execution_identity"] == thaw(snapshot.document["execution_identity"])
    assert sorted(row["output"] for row in view["projections"]) == ["scalar", "string"]


def test_the_compiled_graph_receives_the_projected_values(tmp_path, monkeypatch):
    """The public prepare and compile path; needs the vibecomfy compiler."""
    pytest.importorskip("vibecomfy", reason="graph emission needs the vibecomfy compiler")
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    from test_h3_pack_parity import GraphParityTests, make_facts
    from vibecomfy.cli_loader import load_workflow_any

    from generation.compile import compile_job
    from generation.prepare import prepare_request
    from generation.request import normalize_request
    from h3 import engine_facts

    facts = make_facts()
    sources = facts.custom_node_sources()
    sources["h3-projection-fixture"] = SimpleNamespace(repository=NODE["repository"], revision=NODE["commit"])
    facts.custom_node_sources = lambda: dict(sources)
    monkeypatch.setattr(engine_facts, "_FACTS", facts)
    monkeypatch.setattr(GraphParityTests, "tmp", tmp_path, raising=False)
    monkeypatch.setattr(GraphParityTests, "assets", {}, raising=False)
    song = GraphParityTests._wav("voice.wav")
    portrait = GraphParityTests._png("portrait.png")
    source = hashlib.sha256(song.read_bytes()).hexdigest()
    follow = dict(FOLLOW)
    inputs = _inputs({"amount": follow}, {AMOUNT: _result(follow, 0.625, source=source)})
    prepared = prepare_request(normalize_request({
        "version": 2, "duration": 1, "prompt": "Move with the song.",
        "output": {"size": [64, 64]}, "settings": {"turbo": {"enabled": False}},
        "media": [{"id": "look", "asset": "portrait", "role": "reference", "modality": "image"},
                  {"id": "song", "asset": "voice", "role": "reference", "modality": "audio", "range": [0, 2]}],
    }), asset_map={"portrait": str(portrait), "voice": str(song)}, provider_inputs=inputs)
    result = compile_job(prepared["job"], {key: prepared[key] for key in
                         ("assets", "occurrence_bindings", "request_digest")}, tmp_path / "compiled")
    graph = load_workflow_any(result["workflow"]["workflow.py"]["path"]).compile(
        "api", run_inputs=result["workflow_inputs"])
    assembly = result["socket_assembly"]
    [call] = assembly["calls"]
    assert graph[call["node_id"]]["inputs"]["amount"] == 0.625
    assert call["projection_identity"] == assembly["lowerings"][0]["projection_identity"]
    assert assembly["execution_identity"]["seed"] == prepared["job"]["sampling"]["seed"]
