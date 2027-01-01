"""Provider metadata follows one job through the real public workflow hooks.

Ported from the donor's ``test_provider_snapshot_integration.py`` onto the pack's
own harness: no Astrid host, no network, no GPU. A job's contribution snapshot is
assembled once, sealed into the job, and every later view, reload and replay
reads that seal instead of discovering providers again. Authored per-reference
values (SM-5) are pinned by that same snapshot.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import binding_support as sm
from binding_support import binding, control, reference, request

from generation.compile import CompilationError, compile_job, compile_preparation
from generation.errors import PreparationError
from generation.prepare import validate_resolved_job
from providers import contributions


@pytest.fixture(scope="module", autouse=True)
def host_facts():
    # Snapshot inspection and replay call pack internals outside public hooks.
    # Keep the host's model locks available only for this suite.
    from h3.engine_facts import bound
    with bound(sm.PARITY.make_facts()):
        yield


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    return sm.make_assets(tmp_path_factory.mktemp("media"))


def _two_uses(facts):
    return request([reference("first", "street.png", "image"), reference("second", "actor.png", "image")],
                   [control(binding(facts), ("first", "image", 0.25), ("second", "image", 0.75))])


def test_public_hooks_preserve_single_snapshot_through_compile_reload_and_view(tmp_path, monkeypatch, media):
    from generation import stages
    from vibecomfy.cli_loader import load_workflow_any
    facts = sm.engine()
    assembled = []
    real_assemble = contributions.assemble_snapshot

    def once(*args, **kwargs):
        snapshot = real_assemble(*args, **kwargs)
        assembled.append(snapshot)
        return snapshot

    monkeypatch.setattr(contributions, "assemble_snapshot", once)
    description = sm.HOOKS.capabilities(engine=facts)
    pin = binding(facts)
    assert pin["provider"] in {row["provider"] for row in description["reference_controls"]["operations"]["reference.strength@1"]["choices"]}
    # Discovery is a separate query (it also resolves the pin above); count exactly one assembly for this job.
    document = _two_uses(facts)
    assembled.clear()
    built = sm.build(tmp_path, "job", facts, document, media)
    assert len(assembled) == 1
    snapshot = assembled[0]
    plan = built["plan"]
    view = plan["resolved_job_view"]
    assert plan["contribution_snapshot_digest"] == snapshot.digest == view["contribution_snapshot_digest"]
    assert view["providers"] == plan["providers"]
    assert view["provider_requirements"] == plan["provider_requirements"]
    assert view["provider_model_requirements"] == plan["provider_model_requirements"]
    assert plan["resolved_job"]["contribution_snapshot"]["document"] == snapshot.as_dict()
    assert {"ramp.pack", "steerable_motion.reference"} <= set(snapshot.document["selected"])
    assert "alternate.pack" not in snapshot.document["selected"]
    assert snapshot.document["job_facts"]["controls"][0]["binding"] == pin
    assert plan["provider_requirements"] == snapshot.as_dict()["node_requirements"]
    compilation = sm.sealed(tmp_path, "job")
    assert compilation["contribution_snapshot_digest"] == snapshot.digest
    # Reload and view projection use the sealed value even with no installed provider.
    monkeypatch.setattr(contributions, "assemble_snapshot", lambda *a, **k: pytest.fail("snapshot reassembled"))
    loaded = stages.load_build_state(tmp_path / "job" / "h3")
    assert loaded["preparation"]["job"]["contribution_snapshot"]["digest"] == snapshot.digest
    assert stages._sealed_plan(compilation, preparation=loaded["preparation"])["providers"] == plan["providers"]
    assert stages._sealed_plan(compilation, preparation=loaded["preparation"])["resolved_job_view"]["reference_controls"] == view["reference_controls"]
    restored = contributions.snapshot_from_job(loaded["preparation"]["job"])
    assert restored.digest == snapshot.digest
    with pytest.raises(TypeError):
        restored.document["providers"][0]["provenance"]["version"] = "changed"
    graph = load_workflow_any(compilation["workflow"]["workflow.py"]["path"]).compile("api", run_inputs=compilation["workflow_inputs"])
    assert any(row["class_type"] == "MiniMaxH3ReferenceToVideo" for row in graph.values())

    state_path = tmp_path / "job" / "h3" / "build-state.json"
    state = json.loads(state_path.read_text())
    state["plan"]["providers"][0]["provenance"]["version"] = "changed"
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="provider view differs"):
        stages.load_build_state(tmp_path / "job" / "h3")


def test_preparation_snapshot_rejects_corruption_before_graph_artifacts(tmp_path, media):
    facts = sm.engine()
    prepared = sm.prepare(_two_uses(facts), media, sm.inputs_of(facts))
    prepared["job"]["contribution_snapshot"]["document"]["selected"] = []
    with pytest.raises(PreparationError, match="digest mismatch"):
        validate_resolved_job(prepared)
    with pytest.raises(CompilationError, match="snapshot digest"):
        compile_job(prepared["job"], {key: prepared[key] for key in ("assets", "occurrence_bindings", "request_digest")},
                    tmp_path / "compile")
    assert not (tmp_path / "compile").exists()


def _refusal(failure):
    """One injected-provider fault and the refusal it must produce before any graph exists."""
    ramp, alternate = sm.two_strength_providers()
    if failure == "duplicate":
        return {"contributions": (ramp, ramp, alternate)}, "duplicate contribution id"
    if failure == "version":
        return {"contributions": (replace(ramp, api=2), alternate)}, "unsupported H3 contribution API"
    if failure == "absence":
        return {"selected": ("missing.provider",)}, "provider is absent"
    if failure == "requirement":
        fields = {**dict(ramp.fields), "footprint": {**dict(ramp.fields["footprint"]), "requirements": ["fixture.never.image"]}}
        return {"contributions": (replace(ramp, fields=fields), alternate)}, "requirement is missing"
    if failure == "feature":
        fields = {**dict(ramp.fields), "footprint": {**dict(ramp.fields["footprint"]), "refuses": ["kind=reference"]}}
        return {"contributions": (replace(ramp, fields=fields), alternate)}, "declared footprint refusal"
    if failure == "conflict":
        both = [replace(row, fields={**dict(row.fields), "sockets": ["guider"]}) for row in (ramp, alternate)]
        return {"contributions": tuple(both), "selected": tuple(row.id for row in both)}, "two guider writers"
    if failure == "withdrawn":
        return {"contributions": (alternate,)}, "capability is absent"
    return {"contributions": (sm.provider("ramp-strength.yaml", lambda raw: raw["capabilities"]["ramp.strength"].update(source_ref="moved")), alternate)}, "digest drifted"


@pytest.mark.parametrize("failure", ["duplicate", "version", "absence", "requirement", "feature", "conflict", "withdrawn", "moved"])
def test_injected_provider_refusals_precede_public_graph_compilation(tmp_path, monkeypatch, media, failure):
    pinned = sm.engine()
    document = _two_uses(pinned)
    changes, expected = _refusal(failure)
    from generation import compile as compiler
    monkeypatch.setattr(compiler, "compile_preparation", lambda *a, **k: pytest.fail("provider refusal reached graph compilation"))
    with pytest.raises(ValueError, match=expected):
        sm.build(tmp_path, "public-job", sm.engine(**changes) if "contributions" not in changes else
                 sm.engine(*changes["contributions"], **{k: v for k, v in changes.items() if k != "contributions"}),
                 document, media)
    assert not list((tmp_path / "public-job").rglob("workflow.py"))


def test_provider_absence_leaves_native_graph_and_requirements_unchanged(tmp_path, media):
    document = request([reference("first", "street.png", "image"), reference("second", "actor.png", "image")])
    outputs = []
    for name, injected in (("base", contributions.ProviderInputs()), ("provider", sm.inputs_of(sm.engine()))):
        prepared = sm.prepare(document, media, injected)
        compiled = compile_preparation(prepared, out_dir=tmp_path / name)
        outputs.append((sm.api_graph(compiled), compiled, prepared))
    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1]["provider_requirements"]["nodes"] == outputs[1][1]["provider_requirements"]["nodes"]
    assert outputs[0][1]["provider_requirements"]["models"] == outputs[1][1]["provider_requirements"]["models"]
    base, provided = (row[2]["job"]["contribution_snapshot"]["document"] for row in outputs)
    assert base["capabilities"] == provided["capabilities"] or set(base["capabilities"]) <= set(provided["capabilities"])
    assert base["selected"] == provided["selected"]
    assert outputs[0][1]["workflow"]["workflow.py"]["sha256"] == outputs[1][1]["workflow"]["workflow.py"]["sha256"]


def test_post_admission_branch_change_refuses_exactly_before_compile(tmp_path, media):
    facts = sm.engine()
    prepared = sm.prepare(_two_uses(facts), media, sm.inputs_of(facts))
    prepared["job"]["branches"] = [{"id": "first", "encoder": "FirstFrame"}]
    with pytest.raises(CompilationError) as error:
        compile_job(prepared["job"], {key: prepared[key] for key in ("assets", "occurrence_bindings", "request_digest")},
                    tmp_path / "refused")
    assert str(error.value) == "resolved job does not match its admitted contribution snapshot"
    assert not (tmp_path / "refused").exists()


def test_shared_discovery_preserves_every_admitted_provider_identity():
    from generation.compile import CompilationError as _  # noqa: F401  (the compiler imports cleanly)
    from h3.generation import LIMITS, describe_capabilities
    ramp, alternate = sm.two_strength_providers()
    forward = describe_capabilities(contributions.assemble_snapshot(LIMITS, [ramp, alternate]))
    backward = describe_capabilities(contributions.assemble_snapshot(LIMITS, [alternate, ramp]))
    choices = forward["reference_controls"]["operations"]["reference.strength@1"]["choices"]
    assert [(row["provider"], row["owner"]) for row in choices] == [("alternate.strength", "alternate.pack"),
                                                                    ("ramp.strength", "ramp.pack")]
    assert forward["reference_controls"] == backward["reference_controls"]
    # The identity a client pins is a digest of the admitted capability, not of the provider's name.
    moved = sm.provider("ramp-strength.yaml", lambda raw: raw["capabilities"]["ramp.strength"].update(source_ref="moved"))
    after = describe_capabilities(contributions.assemble_snapshot(LIMITS, [moved, alternate]))
    digests = {kind: row["digest"] for kind, row in
               ((r["provider"], r) for r in after["reference_controls"]["operations"]["reference.strength@1"]["choices"])}
    before = {r["provider"]: r["digest"] for r in choices}
    assert digests["alternate.strength"] == before["alternate.strength"] and digests["ramp.strength"] != before["ramp.strength"]


@pytest.mark.parametrize("case", ["source-free", "turbo"])
def test_native_snapshot_pins_equal_exact_emitted_graph_inventory(tmp_path, media, case):
    from vibecomfy.cli_loader import load_workflow_any
    facts = sm.engine()
    document = _two_uses(facts)
    document["settings"]["turbo"]["enabled"] = case == "turbo"
    prepared = sm.prepare(document, media, sm.inputs_of(facts), out=tmp_path / "prepare")
    compiled = compile_preparation(prepared, out_dir=tmp_path / "compiled")
    graph = load_workflow_any(compiled["workflow"]["workflow.py"]["path"])
    snapshot = prepared["job"]["contribution_snapshot"]["document"]
    declared = snapshot["model_requirements"]

    def node_pins(rows):
        grouped = {}
        for row in rows:
            grouped.setdefault((row.get("repository", row.get("url")), row["commit"]), set()).update(row["classes"])
        return {key: sorted(classes) for key, classes in grouped.items()}

    graph_nodes = graph.metadata["requirements"].get("custom_node_refs")
    if graph_nodes is None:
        graph_nodes = [{"repository": row["url"], "commit": row["commit"], "classes": row["classes_used"]}
                       for row in graph.metadata["custom_node_packs"].values()]
    assert node_pins(snapshot["node_requirements"]) == node_pins(graph_nodes)
    by_name = lambda rows: sorted(rows, key=lambda row: row["name"])  # noqa: E731
    assert by_name(declared) == by_name(graph.metadata["model_assets"]) == by_name(graph.requirements.models)
    base = {"minimax_h3_ref2va_pruned_int8_convrot.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_audio_vae_fp32.safetensors"}
    expected = base | ({"pika_h3_flex_turbo_8step_hd_ref2va.safetensors"} if case == "turbo" else set())
    assert {row["name"] for row in declared} == expected
    # The values' provider adds no model, node or class to the native inventory.
    assert all(row["name"] in expected for row in snapshot["model_requirements"])


def test_native_model_selection_reads_only_explicit_inputs(monkeypatch):
    import vibecomfy.templates  # Load the ordinary data class before guarding I/O.
    from h3 import generation
    locks = sm.PARITY.make_facts().locked_models()
    monkeypatch.setattr(generation, "facts", lambda: pytest.fail("pure selection read global facts"))
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: pytest.fail("pure selection read a file"))
    monkeypatch.setattr(Path, "read_bytes", lambda *a, **k: pytest.fail("pure selection read a file"))
    _, pins = generation.select_native_model_pins(locks, {"model": {"adapters": []}, "sampling": {"turbo": {"enabled": False}}})
    assert len(pins) == 4


def test_ordinary_preprocessing_action_is_host_admitted_then_bound_to_h3(tmp_path, media):
    palette = sm.provider("palette-action.yaml")
    action = "fixture.make_palette"
    requirement = f"{action}.image"
    injected = sm.engine(palette, selected=(palette.id,), admitted_actions=(action,), available_requirements=(requirement,))
    description = sm.HOOKS.capabilities(engine=injected)
    assert description["preprocessing_actions"][action]["providers"][0]["id"] == "fixture.palette"
    document = request([reference("palette", "actor.png", "image")])
    built = sm.build(tmp_path, "after-action", injected, document, media)
    selected = next(row for row in built["plan"]["providers"] if row["id"] == palette.id)
    assert selected["provenance"] == dict(palette.provenance)
    assert built["plan"]["resolved_job"]["conditioning"][0]["asset"] == "actor.png"
    snapshot = built["plan"]["resolved_job"]["contribution_snapshot"]["document"]
    assert snapshot["requirements"] == [requirement]
    # An ordinary preprocessing action creates an ordinary image binding, never a fake lever or node.
    assert "reference_0" in built["bindings"] and "reference_controls" not in built["plan"]["resolved_job_view"]
    dangling = replace(palette, fields={**dict(palette.fields), "actions": ["fixture.missing_action"]})
    with pytest.raises(ValueError, match="fixture.palette and fixture.missing_action.*absent or unadmitted"):
        sm.build(tmp_path, "missing-host-action", sm.engine(dangling, selected=(palette.id,), admitted_actions=(action,),
                                                            available_requirements=(requirement,)), document, media)
    assert not list((tmp_path / "missing-host-action").rglob("workflow.py"))
