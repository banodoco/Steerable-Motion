"""SM-5: authored per-reference values bound through admission, compilation and replay.

The request's ``controls`` carry a provider binding and values keyed by authored
input and component. The checks here follow one value from the document to the
effective slot of the emitted graph: admitted against the frozen snapshot,
resolved to its occurrence by the compiler, compared with the graph that was
actually emitted, and replayed from the sealed job. Fixtures are isolated:
metadata-only providers, small generated media and the pack's injected-facts
double. No network or GPU is used.
"""
from __future__ import annotations

import copy
import json
import zipfile
import jsonschema
import pytest

import binding_support as sm
from binding_support import ROOT, binding, control, reference, request

from generation.compile import CompilationError
from generation.errors import PreparationError
from generation.request import H3RequestError, normalize_request


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    return sm.make_assets(tmp_path_factory.mktemp("media"))


@pytest.fixture(scope="module")
def facts():
    # Direct preparation and compilation need a host of their own. A public
    # hook releases its invocation's engine facts before returning.
    from h3.engine_facts import bound
    engine = sm.engine()
    with bound(engine):
        yield engine


def _members(compilation):
    return sorted(zipfile.ZipFile(compilation["managed_assets"]["path"]).namelist())


# --- the worked example --------------------------------------------------------------------


def test_worked_example_binds_each_value_to_its_effective_slot(tmp_path, media, facts):
    pin = binding(facts)
    document = request(sm.worked_media(), [control(pin, ("street", "image", 0.65), ("motion", "video", 0.30),
                                                   ("motion", "soundtrack", 0.45), ("voice", "audio", 0.50))])
    built = sm.build(tmp_path, "worked", facts, document, media)
    rows = built["plan"]["resolved_job_view"]["reference_controls"]
    # actor -> Picture 1 (neutral, never authored), street -> Picture 2, motion -> Video 1,
    # its soundtrack -> Audio 1, voice -> Audio 2.
    expected = {("street", "image"): ("<Picture 2>", "ref_images.ref_image_1", 0.65),
                ("motion", "video"): ("<Video 1>", "ref_videos.ref_video_0", 0.30),
                ("motion", "soundtrack"): ("<Audio 1>", "ref_video_audios.ref_video_audio_0", 0.45),
                ("voice", "audio"): ("<Audio 2>", "ref_audios.ref_audio_0", 0.50)}
    assert {(r["input_id"], r["component"]): (r["slot"], r["port"], r["value"]) for r in rows} == expected
    assert all(r["provider"] == "ramp.strength" and r["digest"] == pin["digest"] and r["neutral"] is False
               for r in rows)
    assert all("binding" not in r and "target" not in r for r in rows), "the settled view is path- and graph-free"
    # The same rows are sealed with the graph identity that was compared before submit.
    compilation = sm.sealed(tmp_path, "worked")
    street = sm.row(compilation["reference_controls"], "street", "image", "omni")
    assert (street["binding"], street["target"], street["wire"]) == ("reference_1", "target", "ref_images.ref_image_1")
    soundtrack = sm.row(compilation["reference_controls"], "motion", "soundtrack", "omni")
    assert soundtrack["binding"] == sm.row(compilation["reference_controls"], "motion", "video", "omni")["binding"]
    assert [r["input_id"] for r in rows] == ["street", "motion", "motion", "voice"]
    # The snapshot admitted the provider the values name, beside the host's own rows.
    document_ = built["plan"]["resolved_job"]["contribution_snapshot"]["document"]
    assert "ramp.pack" in document_["selected"] and "alternate.pack" not in document_["selected"]
    assert built["plan"]["resolved_job"]["controls"] == document["controls"]


def test_request_without_controls_has_no_binding_rows_and_keeps_its_identity(tmp_path, media, facts):
    plain = request(sm.worked_media())
    built = sm.build(tmp_path, "plain", facts, plain, media)
    assert "reference_controls" not in built["plan"]["resolved_job_view"]
    assert "controls" not in built["plan"]["resolved_job"]
    assert "reference_controls" not in sm.sealed(tmp_path, "plain")
    # An empty authored list is no authored intent: same digest as the uncontrolled request.
    assert normalize_request({**plain, "controls": []}).digest == normalize_request(plain).digest


def test_the_published_schema_describes_the_authored_field(media, facts):
    schema = json.loads((ROOT / "schemas" / "request.v2.json").read_text(encoding="utf-8"))
    pin = binding(facts)
    good = request(sm.worked_media(), [control(pin, ("street", "image", 0.65), ("motion", "soundtrack", 0.45))])
    jsonschema.validate(good, schema)
    for bad in ({**pin, "digest": "p7"}, {**pin, "version": 0}, {k: v for k, v in pin.items() if k != "digest"}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**good, "controls": [control(bad, ("street", "image", 0.5))]}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**good, "controls": [{"binding": pin, "values": [{"input_id": "street", "component": "image"}]}]}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**good, "controls": [{"binding": pin, "values": [], "extra": 1}]}, schema)


def test_capabilities_publish_the_operations_only_when_a_provider_is_admitted(facts):
    published = sm.HOOKS.capabilities(engine=facts)["reference_controls"]
    assert published["request_field"] == "controls"
    entry = published["operations"]["reference.strength@1"]
    assert sorted(row["provider"] for row in entry["choices"]) == ["alternate.strength", "ramp.strength"]
    assert entry["schema"] == {"type": "number", "minimum": 0, "maximum": 1} and entry["default"] == 1
    assert "reference_controls" not in sm.HOOKS.capabilities(engine=sm.PARITY.make_facts())


# --- one file, two independently controlled uses ---------------------------------------


def _one_file_pair(facts, order):
    pin = binding(facts)
    both = {"first": reference("first", "street.png", "image"), "second": reference("second", "street.png", "image")}
    return request([both[name] for name in order],
                   [control(pin, ("first", "image", 0.3), ("second", "image", 0.8))])


def test_two_controlled_uses_of_one_file_keep_two_bindings_and_one_payload(tmp_path, media, facts):
    built = sm.build(tmp_path, "pair", facts, _one_file_pair(facts, ("first", "second")), media)
    rows = built["plan"]["resolved_job_view"]["reference_controls"]
    first, second = (sm.row(rows, name, "image", "omni") for name in ("first", "second"))
    assert (first["slot"], first["value"], second["slot"], second["value"]) == ("<Picture 1>", 0.3, "<Picture 2>", 0.8)
    assert first["occurrence"] != second["occurrence"] and first["port"] != second["port"]
    compilation = sm.sealed(tmp_path, "pair")
    # Two bindings, one stored file: both loaders name the same member and the same bytes.
    assert compilation["workflow_inputs"]["reference_0"] == compilation["workflow_inputs"]["reference_1"]
    assert len(_members(compilation)) == 2  # the manifest and one payload
    sealed = {row["input_id"]: row for row in compilation["reference_controls"]}
    assert sealed["first"]["binding"] == "reference_0" and sealed["second"]["binding"] == "reference_1"
    assert sealed["first"]["sha256"] == sealed["second"]["sha256"]


def test_reordering_the_uses_moves_their_slots_and_keeps_their_values(tmp_path, media, facts):
    ordered = sm.build(tmp_path, "ordered", facts, _one_file_pair(facts, ("first", "second")), media)
    swapped = sm.build(tmp_path, "swapped", facts, _one_file_pair(facts, ("second", "first")), media)
    before, after = (b["plan"]["resolved_job_view"]["reference_controls"] for b in (ordered, swapped))
    for name, value in (("first", 0.3), ("second", 0.8)):
        assert sm.row(before, name, "image", "omni")["value"] == sm.row(after, name, "image", "omni")["value"] == value
    assert sm.row(before, "first", "image", "omni")["slot"] == sm.row(after, "second", "image", "omni")["slot"] == "<Picture 1>"
    assert sm.row(before, "second", "image", "omni")["slot"] == sm.row(after, "first", "image", "omni")["slot"] == "<Picture 2>"
    # The same single payload serves both orders; only the authored order and the seal moved.
    one, two = sm.sealed(tmp_path, "ordered"), sm.sealed(tmp_path, "swapped")
    assert one["managed_assets"]["manifest"]["assets"] == two["managed_assets"]["manifest"]["assets"]
    assert one["compilation_digest"] != two["compilation_digest"]
    assert ordered["plan"]["request_digest"] != swapped["plan"]["request_digest"]


def test_local_and_remote_preparation_agree_on_both_bindings_after_reorder(tmp_path, media, facts):
    from generation import stages
    for name, order in (("ordered", ("first", "second")), ("swapped", ("second", "first"))):
        document = _one_file_pair(facts, order)
        local = sm.build(tmp_path, name, facts, document, media)
        local_rows = sm.sealed(tmp_path, name)["reference_controls"]
        commitment = stages.build_commitment_proposal(stages.load_build_state(tmp_path / name / "h3"))
        context = {"version": 1, "namespace": commitment["namespace"], "expected_digest": commitment["digest"],
                   "task_id": "task-1", "attempt_id": "attempt-1", "output_role": commitment["output_roles"][0]}
        # The remote worker prepares again in the job directory from the document and its own
        # admitted providers, and must reproduce exactly the controller's commitment.
        remote = sm.build(tmp_path, name, sm.engine(), document, media, execution_context=context)
        assert (remote["plan"]["resolved_job_view"]["reference_controls"]
                == local["plan"]["resolved_job_view"]["reference_controls"])
        assert sm.sealed(tmp_path, name)["reference_controls"] == local_rows
        assert len(_members(sm.sealed(tmp_path, name))) == 2
        # A commitment for the other order is not this build's.
        other = "swapped" if name == "ordered" else "ordered"
        if (tmp_path / other).exists():
            theirs = stages.build_commitment_proposal(stages.load_build_state(tmp_path / other / "h3"))
            assert theirs["digest"] != commitment["digest"]


def test_a_remote_worker_whose_provider_moved_refuses_the_pinned_values(tmp_path, media, facts):
    document = _one_file_pair(facts, ("first", "second"))
    moved = sm.provider("ramp-strength.yaml", lambda raw: raw["capabilities"]["ramp.strength"].update(source_ref="moved"))
    with pytest.raises(PreparationError, match="digest drifted"):
        sm.build(tmp_path, "worker", sm.engine(moved, sm.provider("alternate-strength.yaml")), document, media,
                 execution_context={"version": 1, "namespace": "steerable_motion.build.v1", "expected_digest": "0" * 64,
                                    "task_id": "t", "attempt_id": "a", "output_role": "vibecomfy_run:0"})


# --- neutral graph ------------------------------------------------------------------


def test_controls_never_change_the_emitted_graph_only_its_seal(tmp_path, media, facts):
    pin = binding(facts)
    plain = request(sm.worked_media())
    strong = request(sm.worked_media(), [control(pin, ("street", "image", 0.4), ("motion", "soundtrack", 0.2))])
    neutral = request(sm.worked_media(), [control(pin, ("street", "image", 1), ("voice", "audio", 1.0))])
    results = {}
    for name, document in (("plain", plain), ("strong", strong), ("neutral", neutral)):
        built = sm.build(tmp_path, name, facts, document, media)
        compilation = sm.sealed(tmp_path, name)
        results[name] = (sm.api_graph(compilation), compilation, built)
    assert results["plain"][0] == results["strong"][0] == results["neutral"][0]
    assert results["plain"][1]["workflow"]["workflow.py"]["sha256"] == results["strong"][1]["workflow"]["workflow.py"]["sha256"]
    assert len({r[1]["compilation_digest"] for r in results.values()}) == 3
    assert all(r["neutral"] is True for r in results["neutral"][2]["plan"]["resolved_job_view"]["reference_controls"])
    assert [r["neutral"] for r in results["strong"][2]["plan"]["resolved_job_view"]["reference_controls"]] == [False, False]
    # The provider that holds the values is pinned in the snapshot; the stock graph asks for nothing new.
    assert (results["plain"][1]["provider_requirements"]["nodes"]
            == results["strong"][1]["provider_requirements"]["nodes"])


# --- branch selection -----------------------------------------------------------------


def _branchless(media, facts, rows):
    document = request(sm.worked_media()[:2], [control(binding(facts), *rows)])
    return sm.prepare(document, media, sm.inputs_of(facts))


def test_one_declared_branch_is_selected_without_naming_it(tmp_path, media, facts):
    prepared = _branchless(media, facts, [("street", "image", 0.5)])
    assert prepared["job"]["branches"] == [{"id": "omni", "encoder": "Omni"}]
    compiled = sm.compile_prepared(prepared, tmp_path / "one", provider_inputs=sm.inputs_of(facts))
    assert [(r["branch"], r["target"]) for r in compiled["reference_controls"]] == [("omni", "target")]


def test_several_branches_need_the_branch_named_and_each_wires_its_own_target(tmp_path, media, facts):
    branches = [{"id": "left", "encoder": "Omni"}, {"id": "right", "encoder": "Omni"}]
    prepared = _branchless(media, facts, [("street", "image", 0.5)])
    with pytest.raises(CompilationError, match=r"ambiguous across branches \['left', 'right'\]"):
        sm.compile_prepared(prepared, tmp_path / "ambiguous", provider_inputs=sm.inputs_of(facts), branches=branches)
    named = copy.deepcopy(prepared)
    named["job"]["controls"] = [control(binding(facts), ("street", "image", 0.5, "right"), ("street", "image", 0.9, "left"))]
    compiled = sm.compile_prepared(named, tmp_path / "named", provider_inputs=sm.inputs_of(facts), branches=branches)
    rows = {r["branch"]: r for r in compiled["reference_controls"]}
    assert (rows["right"]["target"], rows["right"]["value"]) == ("target_1", 0.5)
    assert (rows["left"]["target"], rows["left"]["value"]) == ("target", 0.9)
    assert rows["left"]["wire"] == rows["right"]["wire"] == "ref_images.ref_image_1"
    # One shared loader feeds both branch encoders, so their values never merge.
    assert rows["left"]["binding"] == rows["right"]["binding"]


def test_an_undeclared_or_unneeded_branch_is_refused_at_admission(media, facts):
    with pytest.raises(PreparationError, match="names branch 'right', which the job does not declare"):
        _branchless(media, facts, [("street", "image", 0.5, "right")])


def test_first_frame_branch_encodes_only_its_one_image(tmp_path, media, facts):
    document = request([reference("actor", "actor.png", "image")], [control(binding(facts), ("actor", "image", 0.5))])
    prepared = sm.prepare(document, media, sm.inputs_of(facts))
    compiled = sm.compile_prepared(prepared, tmp_path / "first", provider_inputs=sm.inputs_of(facts),
                                   branches=[{"id": "first", "encoder": "FirstFrame"}])
    assert [(r["target"], r["wire"]) for r in compiled["reference_controls"]] == [("target", "first_frame")]
    graph = sm.api_graph(compiled)
    assert graph["target"]["class_type"] == "MiniMaxH3ImageToVideo" and graph["target"]["inputs"]["first_frame"][0] == "reference_0"


# --- disabled sound -----------------------------------------------------------------


def test_a_soundtrack_value_is_refused_when_the_sound_is_off(media, facts):
    pin = binding(facts)
    silent = reference("motion", "motion.mkv", "video", range=[0, 2], audio=False)
    with pytest.raises(H3RequestError, match="its sound is disabled") as caught:
        normalize_request(request([silent], [control(pin, ("motion", "soundtrack", 0.4))]))
    assert caught.value.field == "controls"


def test_with_the_sound_off_the_next_audio_takes_the_first_slot(tmp_path, media, facts):
    pin = binding(facts)
    for name, audio, slot in (("on", True, "<Audio 2>"), ("off", False, "<Audio 1>")):
        motion = reference("motion", "motion.mkv", "video", range=[0, 2], audio=audio)
        voice = reference("voice", "voice.wav", "audio", range=[0, 2])
        built = sm.build(tmp_path, name, facts, request([motion, voice], [control(pin, ("voice", "audio", 0.5))]), media)
        (voice_row,) = built["plan"]["resolved_job_view"]["reference_controls"]
        assert voice_row["slot"] == slot


# --- drift --------------------------------------------------------------------------


def test_a_moved_implementation_refuses_the_saved_pin(media, facts):
    pin = binding(facts)
    moved = sm.provider("ramp-strength.yaml", lambda raw: raw["capabilities"]["ramp.strength"].update(source_ref="moved"))
    document = request(sm.worked_media(), [control(pin, ("street", "image", 0.5))])
    with pytest.raises(PreparationError, match=r"implementation digest drifted from '%s' to" % pin["digest"]):
        sm.prepare(document, media, sm.inputs_of(sm.engine(moved, sm.provider("alternate-strength.yaml"))))


def test_a_withdrawn_or_replaced_provider_is_never_substituted(media, facts):
    pin = binding(facts)
    document = request(sm.worked_media(), [control(pin, ("street", "image", 0.5))])
    with pytest.raises(ValueError, match="ramp.strength.*capability is absent"):
        sm.prepare(document, media, sm.inputs_of(sm.engine(sm.provider("alternate-strength.yaml"))))
    # The pin may name the other implementation of the same operation; it is then the only one used.
    other = request(sm.worked_media(), [control(binding(facts, "alternate.strength"), ("street", "image", 0.5))])
    prepared = sm.prepare(other, media, sm.inputs_of(facts))
    selected = prepared["job"]["contribution_snapshot"]["document"]["selected"]
    assert "alternate.pack" in selected and "ramp.pack" not in selected


def test_a_job_edited_after_admission_no_longer_matches_its_snapshot(tmp_path, media, facts):
    from generation.prepare import validate_resolved_job
    document = request(sm.worked_media(), [control(binding(facts), ("street", "image", 0.5))])
    prepared = sm.prepare(document, media, sm.inputs_of(facts))
    validate_resolved_job(prepared)
    for mutate in (lambda job: job["controls"][0]["values"][0].update(value=0.9),
                   lambda job: job["controls"][0]["values"].append({"input_id": "street", "component": "image", "value": 0.1}),
                   lambda job: job.pop("controls")):
        forged = copy.deepcopy(prepared)
        mutate(forged["job"])
        with pytest.raises(PreparationError):
            validate_resolved_job(forged)
        with pytest.raises((CompilationError, ValueError)):
            sm.compile_prepared(forged, tmp_path / "forged")
        assert not (tmp_path / "forged").exists()


def test_a_sealed_control_row_cannot_be_edited_after_the_build(tmp_path, media, facts):
    from generation import stages
    document = request(sm.worked_media(), [control(binding(facts), ("street", "image", 0.5))])
    sm.build(tmp_path, "sealed", facts, document, media)
    state = stages.load_build_state(tmp_path / "sealed" / "h3")
    manifest = sm.sealed(tmp_path, "sealed")
    forged = copy.deepcopy(manifest)
    forged["reference_controls"][0]["value"] = 0.9
    with pytest.raises(ValueError, match="differ from the compiled projection"):
        stages._resolved_job_view(state["preparation"], forged)
    dropped = {k: v for k, v in manifest.items() if k != "reference_controls"}
    with pytest.raises(ValueError, match="differ from the compiled projection"):
        stages._resolved_job_view(state["preparation"], dropped)


# --- malformed values -----------------------------------------------------------------


def _pin():
    return {"operation": "reference.strength", "version": 1, "provider": "ramp.strength", "digest": "0" * 12}


@pytest.mark.parametrize("controls, message", [
    ({"binding": _pin()}, "controls: must be an array"),
    ([{"binding": _pin()}], r"must hold exactly \['binding', 'values'\]"),
    ([{"binding": _pin(), "values": [], }], "values: must be a non-empty array"),
    ([{"binding": {**_pin(), "digest": "p7"}, "values": [{"input_id": "street", "component": "image", "value": 0.5}]}], "12-hex identity"),
    ([{"binding": {**_pin(), "version": True}, "values": [{"input_id": "street", "component": "image", "value": 0.5}]}], "positive integer"),
    ([{"binding": {**_pin(), "extra": 1}, "values": [{"input_id": "street", "component": "image", "value": 0.5}]}], "binding: must hold exactly"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image"}]}], "must hold"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image", "value": 0.5, "port": "ref_images.ref_image_1"}]}], "must hold"),
    ([{"binding": _pin(), "values": [{"input_id": "nobody", "component": "image", "value": 0.5}]}], "names no reference input"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "sound", "value": 0.5}]}], "component"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "video", "value": 0.5}]}], "image references have no video component"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image", "value": 0.5},
                                     {"input_id": "street", "component": "image", "value": 0.6}]}], "is controlled twice"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image", "value": 0.5}]},
      {"binding": {**_pin(), "provider": "alternate.strength"}, "values": [{"input_id": "actor", "component": "image", "value": 0.5}]}], "is bound twice"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image", "value": float("nan")}]}], "must be finite"),
    ([{"binding": _pin(), "values": [{"input_id": "street", "component": "image", "value": object()}]}], "not JSON data"),
    ([{"binding": _pin(), "values": [{"input_id": " ", "component": "image", "value": 0.5}]}], "non-empty string"),
])
def test_malformed_authored_controls_are_refused_with_the_controls_field(controls, message):
    document = request(sm.worked_media(), None)
    document["controls"] = controls
    with pytest.raises(H3RequestError, match=message) as caught:
        normalize_request(document)
    assert caught.value.field == "controls"


@pytest.mark.parametrize("value, message", [
    (1.5, "value is invalid"), (-0.1, "value is invalid"), ("0.5", "value is invalid"),
    (True, "value is invalid"), (None, "value is invalid"), ([0.5], "value is invalid"),
])
def test_a_value_the_operation_schema_rejects_is_refused_at_admission(media, facts, value, message):
    document = request(sm.worked_media(), [control(binding(facts), ("street", "image", value))])
    with pytest.raises(PreparationError, match=message):
        sm.prepare(document, media, sm.inputs_of(facts))


def test_a_value_the_operation_accepts_at_its_bounds_is_admitted(tmp_path, media, facts):
    for value in (0, 1, 0.0, 1.0, 0.25):
        document = request(sm.worked_media(), [control(binding(facts), ("street", "image", value))])
        assert sm.prepare(document, media, sm.inputs_of(facts))["job"]["controls"][0]["values"][0]["value"] == value


# --- unsupported routes -----------------------------------------------------------------


def test_an_operation_no_provider_advertises_is_refused(media, facts):
    pin = binding(facts)
    document = request(sm.worked_media(), [control({**pin, "operation": "reference.cutout"}, ("street", "image", 0.5))])
    with pytest.raises(PreparationError, match="reference.cutout@1 is not advertised"):
        sm.prepare(document, media, sm.inputs_of(facts))
    both = sm.engine(*sm.two_strength_providers(), sm.provider("image-cutout.yaml"))
    with pytest.raises(PreparationError, match="imagecut.cutout: is not an admitted provider of reference.strength@1"):
        sm.prepare(request(sm.worked_media(), [control({**pin, "provider": "imagecut.cutout"}, ("street", "image", 0.5))]),
                   media, sm.inputs_of(both))


def test_a_provider_cannot_be_asked_for_a_component_it_does_not_address(media):
    from h3.engine_facts import bound
    cut = sm.engine(sm.provider("image-cutout.yaml"))
    pin = sm.binding(cut, "imagecut.cutout", operation="reference.cutout")
    document = request(sm.worked_media(), [control(pin, ("motion", "video", 1))])
    with pytest.raises(PreparationError, match="does not address this component; it supports \\['image'\\]"):
        with bound(cut):
            sm.prepare(document, media, sm.inputs_of(cut))


def test_a_reference_the_compiled_route_does_not_bind_is_refused_not_dropped(tmp_path, media, facts):
    # The edit selects only `actor`; `street` never reaches a port, so a value for it has nowhere to go.
    source = {"id": "src", "asset": "motion.mkv", "role": "timeline", "modality": "video", "at": {"frame": 0},
              "range": [0, 1], "edit": [{"stream": "video", "during": [0, 1], "mask": {"full_frame": True}, "guides": ["actor"]}]}
    refs = [reference("actor", "actor.png", "image"), reference("street", "street.png", "image")]
    document = request([source, *refs], [control(binding(facts), ("street", "image", 0.5))])
    prepared = sm.prepare(document, media, sm.inputs_of(facts))
    with pytest.raises(CompilationError, match="omni.street.image: is not a bound occurrence"):
        sm.compile_prepared(prepared, tmp_path / "unbound")
    document["controls"] = [control(binding(facts), ("actor", "image", 0.5))]
    compiled = sm.compile_prepared(sm.prepare(document, media, sm.inputs_of(facts)), tmp_path / "bound")
    assert [(r["input_id"], r["slot"]) for r in compiled["reference_controls"]] == [("actor", "<Picture 1>")]


# --- the emitted graph is compared before submit --------------------------------------------


def _reseal(worked, edit):
    """Re-seal a copy of a compiled manifest after ``edit``; the graph is the one on disk."""
    from generation.compile import _seal_contribution_snapshot
    manifest, snapshot, tmp = worked
    forged = copy.deepcopy(manifest)
    forged["manifest_path"] = str(tmp / "forged.json")
    edit(forged)
    return _seal_contribution_snapshot(forged, snapshot)


@pytest.fixture(scope="module")
def compiled_worked(tmp_path_factory, media, facts):
    tmp = tmp_path_factory.mktemp("worked-compile")
    document = request(sm.worked_media(), [control(binding(facts), ("street", "image", 0.65), ("motion", "soundtrack", 0.45),
                                                   ("voice", "audio", 0.5))])
    from providers.contributions import snapshot_from_job
    prepared = sm.prepare(document, media, sm.inputs_of(facts))
    compiled = sm.compile_prepared(prepared, tmp / "compiled")
    return compiled, snapshot_from_job(prepared["job"], validate_facts=False), tmp


def test_the_untouched_manifest_reseals_to_itself(compiled_worked):
    assert _reseal(compiled_worked, lambda m: None)["compilation_digest"] == compiled_worked[0]["compilation_digest"]


@pytest.mark.parametrize("edit, message", [
    (lambda m: m["reference_controls"][0].update(wire="ref_images.ref_image_0"), "does not wire ref_images.ref_image_0"),
    (lambda m: m["reference_controls"][0].update(binding="reference_0"), "does not wire ref_images.ref_image_1 on target from reference_0"),
    (lambda m: m["reference_controls"][0].update(target="target_9"), "does not wire"),
    (lambda m: m["reference_controls"][0].update(sha256="0" * 64), "does not load the bytes of occurrence"),
    (lambda m: m["reference_controls"][1].update(wire="ref_video_audios.ref_video_audio_9"), "does not wire"),
    (lambda m: m["reference_controls"][2].update(binding="audio_reference_9"), "does not wire"),
    (lambda m: m["socket_assembly"].update(frame_map=m["socket_assembly"]["frame_map"][:-1]), "sampled frames but the socket frame map holds"),
    (lambda m: m["socket_assembly"]["lowerings"].append(
        {"provider": "x.pack", "id": "ghost", "node_id": "socket_x_ghost", "node": {"class": "Ghost"}, "output": "o", "outputs": ["o"]}),
     "lowering node socket_x_ghost is absent from the emitted graph"),
])
def test_a_claim_the_emitted_graph_does_not_bear_is_refused_before_submit(compiled_worked, edit, message):
    with pytest.raises(CompilationError, match=message):
        _reseal(compiled_worked, edit)


def test_every_native_arrangement_frame_map_matches_its_emitted_sampler(tmp_path, media):
    # The parity suite compiles continuation, bridge, insert and masked edits through the same
    # check; this one fixes the insert case, whose sampled length is not the delivered length.
    from generation.compile import _validate_emitted_graph
    harness = sm.PARITY.GraphParityTests
    harness.setUpClass()
    try:
        case = harness("test_insert")
        _, compiled, graph = case._compile_case("insert-binding", {
            "version": 2, "duration": 5, "prompt": "Insert the clip into a longer shot.", "output": {"size": [64, 64]},
            "media": [{"id": "clip", "asset": "clip", "role": "timeline", "modality": "video", "at": {"frame": 51},
                       "range": [0, 1.625]}], "settings": {"turbo": {"enabled": False}}},
            {"clip": case.assets["insert-clip.mkv"]})
        frames = len(compiled["socket_assembly"]["frame_map"])
        assert graph["target"]["inputs"]["length"] == frames == 124
        _validate_emitted_graph(compiled, graph)
        compiled["socket_assembly"]["frame_map"] = compiled["socket_assembly"]["frame_map"][:-1]
        with pytest.raises(CompilationError, match="emitted 124 sampled frames but the socket frame map holds 123"):
            _validate_emitted_graph(compiled, graph)
    finally:
        harness.tearDownClass()
