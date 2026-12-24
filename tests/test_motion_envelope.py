"""Plan 149 MOD-6: the wrapper pack for Kent's projected motion LoRA.

Kent publishes no ``pack.yaml`` and no importable envelope module, so this card
wraps the pinned ``ComfyUI-MiniMaxH3-Experiment`` node and carries its published
envelope onto the selected Ref2VA route **without reanalysing music**. The proof
runs on CPU: it compares a constant, a pulse, a disabled and an incompatible
layout against the published FL2VA example, refuses a second application of the
same static asset by name, and records the first unsupported model combination.

The pack imports nothing from Astrid, so the published constants are pinned here as
literals and the provider contribution is read exactly as the host reads it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MOTION = ROOT / "subpacks/motion"
for path in (ROOT, MOTION):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import motion_envelope as motion  # noqa: E402
from providers.contributions import ProviderContribution, assemble_snapshot, thaw  # noqa: E402

# The contribution envelope: everything else is a point field (EXTENSIBILITY 2.4).
ENVELOPE = ("api", "name", "summary", "example", "entry", "version", "status",
            "deprecated", "budget", "effects", "compatibility")
# One ``prompt`` row is enough to admit; the wrapper advertises no native capability.
LIMITS = {"prompt": {"status": "compiles", "node_requirements": [],
                     "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0}}}
KIND = "motion.envelope"


def read_json(name):
    return json.loads((MOTION / name).read_text(encoding="utf-8"))


def read_contribution():
    """Read the staged contribution exactly as the host does: envelope plus point fields."""
    raw = yaml.safe_load((MOTION / "extensions/steerable_motion.provider/motion.yaml")
                         .read_text(encoding="utf-8"))
    fields = {name: value for name, value in raw.items() if name not in ENVELOPE}
    contribution = ProviderContribution(
        "motion.motion", raw["api"],
        {"pack": "motion", "version": str(raw.get("version", "0.1.0")), "digest": "a" * 12}, fields)
    return contribution, raw


@pytest.fixture(scope="module")
def admitted():
    contribution, raw = read_contribution()
    snapshot = assemble_snapshot(LIMITS, [contribution], selected=["motion.motion"])
    return snapshot, raw


# ---------------------------------------------------------------------------
# The published FL2VA example is reproduced exactly
# ---------------------------------------------------------------------------


def test_the_published_example_constants_are_pinned():
    assert motion.FRAME_PER_TOKEN == (1, 4, 4, 4, 4)
    assert motion.REDUCER == "peak"
    assert motion.PUBLISHED["route"] == "fl2va"
    assert motion.PUBLISHED["base_strength"] == 0.35
    assert motion.PUBLISHED["peak_strength"] == 1.25
    assert motion.PUBLISHED["gamma"] == 1.5
    assert motion.PUBLISHED["decay_frames"] == 4


def test_the_pinned_node_is_the_published_source():
    node = read_json("node-source.json")
    assert node["repository"] == motion.REPOSITORY
    assert node["commit"] == motion.COMMIT
    assert node["object_info"]["git_commit"] == motion.COMMIT
    assert node["object_info"]["classes"] == [motion.NODE]
    assert node["license"] == "MIT"


def test_the_latent_frame_grid_expands_as_kent_publishes():
    # 3 latent frames -> 1 + 4 + 4 = 9 pixel frames.
    assert motion.latent_frame_count(3) == 9
    assert motion.latent_frame_count(0) == 0


def test_the_reducer_is_peak_like_the_published_example():
    # A unit pulse in a 4-frame group reads 1.0 under ``peak`` (counterexample 2
    # records a Dial's ``mean`` reading 0.25 for the same pulse).
    assert motion.peak_pool([0, 1, 0, 0, 0, 0, 0, 0, 0], 3) == [0.0, 1.0, 0.0]
    assert motion.project_coefficient([0.0, 1.0, 0.0]) == [0.35, 1.25, 0.35]


# ---------------------------------------------------------------------------
# Constant, pulse, disabled and incompatible layouts
# ---------------------------------------------------------------------------


def test_a_constant_layout_holds_one_bias_over_the_clip():
    layout = motion.EXAMPLES["fl2va"]
    coefficients, frame_rows = motion.coefficient_path(layout, [1.0] * 9)
    assert coefficients == [motion.PUBLISHED["peak_strength"]] * 3
    assert frame_rows == 3
    # A constant bias is the same value whether a step runs, repeats or is skipped.
    assert motion.token_output_bypass(coefficients, frame_rows) == [1.25] * 9
    silent, _ = motion.coefficient_path(layout, [0.0] * 9)
    assert silent == [motion.PUBLISHED["base_strength"]] * 3


def test_a_pulse_layout_peaks_only_in_its_group():
    layout = motion.EXAMPLES["fl2va"]
    coefficients, frame_rows = motion.coefficient_path(layout, [0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert coefficients == [0.35, 1.25, 0.35]
    # The token-output bypass repeats each coefficient across its video token group,
    # outside the projected coefficient path.
    weights = motion.token_output_bypass(coefficients, frame_rows)
    assert weights == [0.35, 0.35, 0.35, 1.25, 1.25, 1.25, 0.35, 0.35, 0.35]
    assert len(weights) == 9  # one weight per video token row


def test_a_disabled_layout_applies_nothing(admitted):
    snapshot, _ = admitted
    # Nothing applied: the clip holds no static bias and the bypass never engages.
    clip = motion.ClipEnvelope()
    assert clip.enabled() is False
    assert clip.assets() == ()
    # The capability admits as unavailable, so selecting it refuses the job by name.
    contribution, _ = read_contribution()
    with pytest.raises(ValueError, match=f"{KIND} and job: capability is unavailable"):
        assemble_snapshot(LIMITS, [contribution], used_kinds=[KIND])
    assert thaw(snapshot.document["capabilities"][KIND])["status"] == "unavailable"


def test_an_incompatible_layout_is_refused_by_name():
    # Video rows (9) do not divide by the latent count (4): Kent's guard, refused
    # rather than guessed.
    broken = {"seq_len": 12, "signature": (124, 4), "segments": (("cond", 0, 3), ("video", 3, 12))}
    with pytest.raises(motion.EnvelopeError) as caught:
        motion.coefficient_path(broken, [1.0] * 12)
    assert caught.value.code == "incompatible_video_layout"
    # A layout with no video segment is refused by name too.
    with pytest.raises(motion.EnvelopeError) as caught:
        motion.video_span({"segments": (("cond", 0, 3),)})
    assert caught.value.code == "missing_video_segment"


# ---------------------------------------------------------------------------
# Static bias is distinct from scheduled context
# ---------------------------------------------------------------------------


def test_the_same_static_asset_applied_twice_is_refused_by_name():
    clip = motion.ClipEnvelope()
    coefficients, _ = motion.coefficient_path(motion.EXAMPLES["fl2va"], [1.0] * 9)
    clip.apply("song-take-one", coefficients)
    assert clip.enabled() is True
    assert clip.assets() == ("song-take-one",)
    with pytest.raises(motion.EnvelopeError) as caught:
        clip.apply("song-take-one", coefficients)
    assert caught.value.code == "static_bias_applied_twice"
    assert "song-take-one" in str(caught.value)
    # A distinct asset is a distinct static bias, applied once each.
    clip.apply("song-take-two", coefficients)
    assert clip.assets() == ("song-take-one", "song-take-two")


def test_the_token_output_bypass_stays_outside_the_projection_identity():
    # The projection identity is (occurrence, axis, origin, frame map, reducer) and
    # the target owns the reducer. The coefficient path yields one value per latent
    # frame; the bypass then scales the LoRA contribution by video token group, a
    # derived step that is not part of the identity the projection is keyed on.
    layout = motion.EXAMPLES["fl2va"]
    v0, v1 = motion.video_span(layout)
    frame_rows = (v1 - v0) // layout["signature"][1]
    coefficients, rows = motion.coefficient_path(layout, [1.0] * 9)
    assert motion.REDUCER == "peak" and motion.PRESET == "constant_only"
    assert rows == frame_rows == 3
    assert coefficients == [1.25] * 3
    assert motion.token_output_bypass(coefficients, rows) == [1.25] * 9
    # Only the bypass depends on the token group; the coefficient path does not.
    assert motion.token_output_bypass(coefficients, 1) == [1.25] * 3


# ---------------------------------------------------------------------------
# The first unsupported model combination is recorded
# ---------------------------------------------------------------------------


def test_the_first_unsupported_model_combination_is_recorded():
    assert motion.FIRST_UNSUPPORTED["lora"] == "fl2v_turbo_8step"
    assert motion.FIRST_UNSUPPORTED["model"] == motion.REF2VA_BASE
    assert motion.first_unsupported() == dict(motion.FIRST_UNSUPPORTED)
    supported, record = motion.route_support("fl2v_turbo_8step", motion.REF2VA_BASE)
    assert supported is False and record == dict(motion.FIRST_UNSUPPORTED)
    # The Ref2VA route itself is supportable with its own LoRA.
    assert motion.route_support("pika_flex_8step", motion.REF2VA_BASE)[0] is True
    # The routes carry the published example and the selected route.
    assert motion.ROUTES["fl2va"]["status"] == "published"
    assert motion.ROUTES["ref2va"]["status"] == "unproven"


# ---------------------------------------------------------------------------
# The wrapper pack admits as metadata-only and lists its graph requirements
# ---------------------------------------------------------------------------


def test_the_pack_manifest_is_a_valid_wrapper_manifest():
    manifest = read_json("pack.yaml")
    assert manifest["schema_version"] == 3
    assert manifest["pack_api"] == "2.3"
    assert manifest["id"] == "motion"
    assert manifest["dependencies"]["packs"] == ["steerable_motion"]
    for resource in manifest["resources"]:
        assert not resource["path"].startswith(("http://", "https://", "/", "~"))
        assert (MOTION / resource["path"]).is_file(), resource["path"]


def test_the_wrapper_admits_and_lists_its_pinned_node_and_extra_model(admitted):
    snapshot, raw = admitted
    node = read_json("node-source.json")
    document = snapshot.document
    assert KIND in document["capabilities"]
    # The extra model is listed under graph ``models`` so reconciliation matches.
    assert [thaw(row) for row in document["model_requirements"]] == [dict(motion.EXTRA_LORA)]
    # The pinned worker node lands in the graph node requirements.
    nodes = [thaw(row) for row in document["node_requirements"]]
    assert nodes == [{"repository": node["repository"], "commit": node["commit"],
                      "classes": [motion.NODE]}]
    assert raw["models"] == [dict(motion.EXTRA_LORA)]


def test_the_lowering_carries_the_envelope_without_reanalysing_music(admitted):
    _, raw = admitted
    lowering = raw["lowerings"][0]
    assert lowering["socket"] == "model"
    assert lowering["node"] == {"repository": motion.REPOSITORY, "commit": motion.COMMIT,
                               "class": motion.NODE}
    # The envelope is a projected signal, never an audio track to analyse.
    envelope = lowering["inputs"]["envelope"]
    assert envelope == {"projection": {"signal": "kick_events_v1", "follow": "song",
                                       "preset": "constant_only", "output": "scalar"}}
    assert "audio_occurrence" not in lowering["inputs"]
