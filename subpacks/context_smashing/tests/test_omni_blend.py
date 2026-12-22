"""Focused CPU proof for ``context_smashing.omni_reference_blend`` (card 140/SM-15).

Runs the pinned Omni Reference Blend arithmetic through the dependency-free
fixture in ``omni_blend.py``. No ``torch``, no ``comfy``, no GPU: every value is
deterministic and reproducible on a plain CPU host. This is fixture evidence for
the operation's input, parameter, output and report contract; it is not worker
evidence and does not claim a qualified generation.

From the subpack root::

    python -m pytest -q tests/test_omni_blend.py
"""
from __future__ import annotations


import pytest

from omni_blend import (
    BLEND_REASON,
    ControlRangeError,
    Tensor,
    admit_omni_reference_blend,
    blend,
    curve_value,
    require_independent_handles,
    temporal_curve_weights,
)
from omni_pair import (
    PairError,
    encoder_outputs,
    pair_outputs,
    placement_index,
    reduce_pair,
    reduction_plan,
    resolve_placement,
)


def condition(context, video, length=4, dtype="float32"):
    """A minimal omni conditioning package: one context row per token, one video ref."""
    return [[
        Tensor.full((1, length, 8), context, dtype),
        {
            "minimax_token_tags": [0, 0] + [1] * (length - 2),
            "minimax_refs": [{
                "kind": "video",
                "latent_t": 7,
                "latent_h": 2,
                "latent_w": 4,
                "latent": Tensor.full((1, 24, 7, 2, 4), video, dtype),
                "ref_audio_t": 0,
                "audio_latent": None,
            }],
        },
    ]]


def values(tensor):
    return tensor.data


def ref_latent(conditioning):
    return conditioning[0][1]["minimax_refs"][0]["latent"]


def close(sequence, expected, tol=1e-9):
    return all(abs(a - b) <= tol for a, b in zip(sequence, expected))


def axis(tensor, k):
    """The per-axis-``k`` value of a tensor that is constant along every other axis."""
    seen = [None] * tensor.shape[k]
    for index, value in enumerate(tensor.data):
        slot = tensor._coords(index)[k]
        assert seen[slot] is None or abs(seen[slot] - value) < 1e-9
        seen[slot] = value
    return seen


# --------------------------------------------------------------------------- maths

def test_independent_mix_controls_and_endpoint_values():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    for context_mix, reference_mix in ((0.0, 0.0), (1.0, 1.0), (0.25, 0.75), (0.5, 0.0), (0.0, 0.5)):
        mixed, report = blend(a, b, context_mix, reference_mix)
        assert all(value == pytest.approx(2 + context_mix * 4) for value in values(mixed[0][0]))
        assert all(value == pytest.approx(10 + reference_mix * 20)
                   for value in values(ref_latent(mixed)))
        assert "Context RMS distance: A-B=4" in report
        assert "B tag mismatches=0" in report


def test_b_truncation_uses_a_length_and_tags():
    a, b = condition(2.0, 10.0, 4), condition(6.0, 30.0, 7)
    mixed, report = blend(a, b, 1.0, 1.0)
    assert mixed[0][0].shape == (1, 4, 8)
    assert all(value == 6.0 for value in values(mixed[0][0]))
    assert mixed[0][1]["minimax_token_tags"] == a[0][1]["minimax_token_tags"]
    assert "B truncated=3, zero-padded=0" in report


def test_short_b_is_zero_padded():
    mixed, report = blend(condition(2.0, 10.0, 6), condition(6.0, 30.0, 4), 0.5, 0.5)
    assert all(value == 4.0 for value in values(mixed[0][0])[:32])
    assert all(value == 1.0 for value in values(mixed[0][0])[32:])
    assert "B truncated=0, zero-padded=2" in report


def test_a_token_layout_retained_and_tag_mismatch_reported():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    b[0][1]["minimax_token_tags"] = [1, 1, 0, 0]
    mixed, report = blend(a, b)
    assert mixed[0][1]["minimax_token_tags"] == a[0][1]["minimax_token_tags"]
    assert "B tag mismatches=4" in report
    assert "A token layout retained" in report


def with_context(contexts, video):
    """A package whose context tokens carry the given per-token values."""
    length = len(contexts)
    package = condition(0.0, video, length)
    package[0][0] = Tensor((1, length, 8), [float(v) for v in contexts for _ in range(8)])
    return package


def test_cpu_observation_reproduces():
    """The recorded probe: A=[0,2,4], B=[4,6] at context mix 0.25 -> [1,3,3]; latent 0,4 at 0.75 -> 3."""
    mixed, _ = blend(with_context([0, 2, 4], 0.0), with_context([4, 6], 4.0), 0.25, 0.75)
    assert axis(mixed[0][0], 1) == [1.0, 3.0, 3.0]
    assert all(value == pytest.approx(3.0) for value in values(ref_latent(mixed)))


def pooled(conditioning):
    return conditioning[0][1]["pooled_output"]


def test_pooled_output_interpolates_directly_with_unequal_tokens():
    """Upstream interpolates pooled outputs directly (``reference_blend.py:57-65``).

    A's and B's context token counts differ while their pooled outputs share a
    width, so the pooled feature axis is mixed as-is: it is never resized to A's
    token count. Endpoints select A or B; the midpoint is the elementwise mean.
    """
    a, b = condition(2.0, 10.0, 4), condition(6.0, 30.0, 7)
    a[0][1]["pooled_output"] = Tensor((1, 5), [0.0, 1.0, 2.0, 3.0, 4.0])
    b[0][1]["pooled_output"] = Tensor((1, 5), [4.0, 6.0, 8.0, 10.0, 12.0])
    assert a[0][0].shape[1] != b[0][0].shape[1]
    for context_mix, expected in ((0.0, [0.0, 1.0, 2.0, 3.0, 4.0]),
                                  (0.5, [2.0, 3.5, 5.0, 6.5, 8.0]),
                                  (1.0, [4.0, 6.0, 8.0, 10.0, 12.0])):
        mixed, _ = blend(a, b, context_mix, 0.5)
        assert pooled(mixed).shape == (1, 5)
        assert values(pooled(mixed)) == pytest.approx(expected)


def test_pooled_output_requires_both_inputs():
    """Upstream drops ``pooled_output`` unless both inputs carry it."""
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    a[0][1]["pooled_output"] = Tensor((1, 5), [1.0] * 5)
    mixed, _ = blend(a, b, 0.5, 0.5)
    assert "pooled_output" not in mixed[0][1]
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    b[0][1]["pooled_output"] = Tensor((1, 5), [1.0] * 5)
    mixed, _ = blend(a, b, 0.5, 0.5)
    assert "pooled_output" not in mixed[0][1]


# --------------------------------------------------------------------------- curves

def test_curve_shapes_and_controls():
    for mode in ("sine", "triangle"):
        assert [curve_value(t, mode) for t in (0.0, 0.5, 1.0)] == [0.0, 1.0, 0.0]
        assert curve_value(0.0, mode, phase=0.5) == pytest.approx(1.0)
        assert curve_value(0.25, mode, cycles=2) == pytest.approx(1.0)
        assert curve_value(0.5, mode, start=0.8, end=0.2) == pytest.approx(0.2)
    for mode in ("linear", "ease_in", "ease_out", "ease_in_out"):
        series = [curve_value(i / 100, mode) for i in range(101)]
        assert series[0] == 0.0
        assert series[-1] == 1.0
        assert series == sorted(series)
    assert curve_value(0.25, "ease_in") < 0.25
    assert curve_value(0.25, "ease_out") > 0.25
    assert curve_value(0.5, "ease_in_out") == pytest.approx(0.5)


def test_frame_groups_use_actual_reference_time():
    weights, frames = temporal_curve_weights(7, "linear")
    assert frames == 22
    assert close(weights, [0.0, 2.5 / 21, 6.5 / 21, 10.5 / 21, 14.5 / 21, 17 / 21, 19.5 / 21])
    weights, frames = temporal_curve_weights(37, "sine")
    assert frames == 124
    assert len(weights) == 37
    assert weights[0] == 0.0
    assert weights[-1] < 0.005
    assert max(weights) > 0.99
    assert temporal_curve_weights(1, "ease_in", start=0.25) == ([0.25], 1)


def test_curve_changes_only_reference_time_axis():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    mixed, report = blend(a, b, 0.34, 0.745, "triangle")
    static, _ = blend(a, b, 0.34, 0.745)
    assert mixed[0][0].data == static[0][0].data
    expected = [10 + 20 * w for w in (0.0, 5 / 21, 13 / 21, 19 / 21, 13 / 21, 8 / 21, 3 / 21)]
    assert close(axis(ref_latent(mixed), 2), expected)
    assert all(value == 10.0 for value in values(ref_latent(a)))
    assert all(value == 30.0 for value in values(ref_latent(b)))
    assert "22 reference frames -> 7 latent times" in report
    assert "Context mix stays constant" in report


def test_constant_mode_keeps_existing_behavior():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    old, _ = blend(a, b, 0.34, 0.745)
    explicit, _ = blend(a, b, 0.34, 0.745, "constant", 0.2, 0.8, 3.0, -0.25)
    assert old[0][0].data == explicit[0][0].data
    assert ref_latent(old).data == ref_latent(explicit).data


# --------------------------------------------------------------------------- inputs

def test_inputs_are_not_modified():
    a = condition(2.0, 10.0, dtype="bfloat16")
    before_context = list(values(a[0][0]))
    before_ref = list(values(ref_latent(a)))
    a[0][1]["mask"] = Tensor.full((1, 8, 8), 1.0)
    for mix in (0.0, 0.13, 0.5, 1.0):
        mixed, report = blend(a, a, mix, 1 - mix)
        assert values(mixed[0][0]) == before_context
        assert values(ref_latent(mixed)) == before_ref
        assert mixed[0][0].dtype == "bfloat16"
        assert "mask" not in mixed[0][1]
        assert "output-A=0, output-B=0" in report
    assert "mask" in a[0][1]
    assert values(a[0][0]) == before_context
    assert values(ref_latent(a)) == before_ref


def test_invalid_pairs_are_refused():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    with pytest.raises(ValueError, match="one conditioning entry per input"):
        blend(a + b, b)
    with pytest.raises(ValueError, match="one conditioning entry per input"):
        blend(a, [])
    b = condition(6.0, 30.0)
    b[0][1]["minimax_refs"] = []
    with pytest.raises(ValueError, match="video VAE connected"):
        blend(a, b)
    b = condition(6.0, 30.0)
    b[0][1]["minimax_refs"][0]["latent"] = Tensor.full((1, 24, 12, 2, 4), 30.0)
    with pytest.raises(ValueError, match="same frame count"):
        blend(a, b)
    b = condition(6.0, 30.0)
    b[0][1]["minimax_refs"][0]["kind"] = "video_audio"
    with pytest.raises(ValueError, match="Disconnect reference audio"):
        blend(a, b)
    b = condition(6.0, 30.0)
    b[0][1]["hooks"] = {"x": 1}
    with pytest.raises(ValueError, match="cannot mix hooks"):
        blend(a, b)
    b = condition(6.0, 30.0)
    b[0][1]["minimax_token_tags"] = [0, 0, 1]
    with pytest.raises(ValueError, match="token tags must match"):
        blend(a, b)


def test_old_single_handle_refusal_is_captured():
    """The staged provider refuses the operation; feeding one joined handle twice is ineffective."""
    assert admit_omni_reference_blend({}) == BLEND_REASON
    assert "single joined conditioning handle" in BLEND_REASON
    a = condition(2.0, 10.0)
    assert require_independent_handles(a, condition(6.0, 30.0)) is True
    with pytest.raises(ValueError, match="separately encoded"):
        require_independent_handles(a, a)


def test_parameter_ranges_enforced():
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    with pytest.raises(ControlRangeError, match="context_mix"):
        blend(a, b, 1.5)
    with pytest.raises(ControlRangeError, match="reference_latent_mix"):
        blend(a, b, 0.5, -0.1)
    with pytest.raises(ControlRangeError, match="outside"):
        blend(a, b, 0.5, 0.5, "linear", 0.0, 1.0, 40.0)
    with pytest.raises(ControlRangeError, match="curve_phase"):
        blend(a, b, 0.5, 0.5, "sine", 0.0, 1.0, 1.0, -2.0)
    with pytest.raises(ValueError, match="Unknown reference curve"):
        blend(a, b, 0.5, 0.5, "wobble")


# ------------------------------------------------------- branch-qualified pair (RS1.4)

BRANCHES = [{"id": "left", "encoder": "Omni"}, {"id": "right", "encoder": "Omni"}]


def row(branch, input_id, component, occurrence=None, port=None, media="clip.mp4"):
    """One binding. Both branches reuse the same media and the same local port names."""
    return {"branch": branch, "input_id": input_id, "component": component,
            "occurrence": occurrence or f"occ-{input_id}",
            "port": port or f"ref_{component}_0", "slot": f"<{component}>", "media": media}


def bindings(order=("left", "right")):
    return ([row(branch, "street", "image", port="ref_images.ref_image_0") for branch in order]
            + [row(branch, "motion", "video", port="ref_videos.ref_video_0") for branch in order])


def test_same_input_in_two_branches_stays_two_targets():
    index = placement_index(bindings(), {"left", "right"})
    left = resolve_placement(index, "left", "street", "image")
    right = resolve_placement(index, "right", "street", "image")
    assert left["port"] == right["port"] == "ref_images.ref_image_0"
    assert left is not right and left["branch"] != right["branch"]
    assert resolve_placement(index, "other", "street", "image") is None
    assert len(index) == 4


def test_swapping_a_and_b_swaps_roles_not_targets():
    outputs = encoder_outputs(BRANCHES, bindings())
    forward = pair_outputs(outputs, "left.conditioning", "right.conditioning")
    swapped = pair_outputs(outputs, "right.conditioning", "left.conditioning")
    assert forward["a"] is swapped["b"] and forward["b"] is swapped["a"]
    assert forward["identity"] != swapped["identity"]
    # Reordering the input rows changes neither the outputs nor a placement's target.
    reordered = encoder_outputs(BRANCHES, bindings(("right", "left")))
    assert {k: v["identity"] for k, v in reordered.items()} == \
        {k: v["identity"] for k, v in outputs.items()}
    assert outputs["left.conditioning"]["identity"] != outputs["right.conditioning"]["identity"]


def test_ambiguous_placements_are_refused():
    base = bindings()
    with pytest.raises(PairError, match="ambiguous placement"):
        placement_index(base + [row("left", "street", "image", port="ref_images.ref_image_1")])
    with pytest.raises(PairError, match="claimed by two inputs"):
        placement_index(base + [row("left", "other", "image", occurrence="occ-street",
                                    port="ref_images.ref_image_1")])
    with pytest.raises(PairError, match="two occurrences claim one input"):
        placement_index(base + [row("left", "street", "video", occurrence="occ-again",
                                    port="ref_videos.ref_video_9")])
    with pytest.raises(PairError, match="claimed by two placements"):
        placement_index(base + [row("left", "other", "image", port="ref_images.ref_image_0")])
    with pytest.raises(PairError, match="not declared"):
        placement_index(base, {"left"})
    with pytest.raises(PairError, match="incomplete"):
        placement_index([{"input_id": "street", "component": "image"}])
    with pytest.raises(PairError, match="incomplete"):
        placement_index([{k: v for k, v in row("left", "street", "image").items() if k != "branch"}])
    assert len(placement_index(base + base)) == len(placement_index(base))  # identical repeat is idempotent


def test_duplicate_or_unusable_encoder_outputs_are_refused():
    outputs = encoder_outputs(BRANCHES, bindings())
    with pytest.raises(PairError, match="duplicate encoder output"):
        pair_outputs(outputs, "left.conditioning", "left.conditioning")
    with pytest.raises(PairError, match="unknown encoder output"):
        pair_outputs(outputs, "left.conditioning", "ghost.conditioning")
    with pytest.raises(PairError, match="duplicate branch id"):
        encoder_outputs(BRANCHES + [{"id": "left", "encoder": "Omni"}], bindings())
    with pytest.raises(PairError, match="has no reference slots"):
        encoder_outputs([BRANCHES[0], {"id": "right", "encoder": "FirstFrame"}], bindings())
    with pytest.raises(PairError, match="no bound placement"):
        encoder_outputs(BRANCHES + [{"id": "idle", "encoder": "Omni"}], bindings())
    joined = {**outputs, "right.conditioning": {**outputs["right.conditioning"], "joined": True}}
    with pytest.raises(PairError, match="singleton per-branch"):
        pair_outputs(joined, "left.conditioning", "right.conditioning")
    multi = {**outputs, "right.conditioning": {**outputs["right.conditioning"], "entries": 2}}
    with pytest.raises(PairError, match="singleton per-branch"):
        pair_outputs(multi, "left.conditioning", "right.conditioning")
    uneven = bindings() + [row("left", "voice", "audio", port="ref_audios.ref_audio_0")]
    with pytest.raises(PairError, match="matching reference placements"):
        pair_outputs(encoder_outputs(BRANCHES, uneven), "left.conditioning", "right.conditioning")


def test_two_singleton_outputs_feed_one_reducer_then_guides():
    outputs = encoder_outputs(BRANCHES, bindings())
    pair = pair_outputs(outputs, "left.conditioning", "right.conditioning")
    plan = reduction_plan(pair)
    assert [step["output"] for step in plan["encode"]] == ["left.conditioning", "right.conditioning"]
    assert plan["reduce"]["inputs"] == ["left.conditioning", "right.conditioning"]
    assert plan["guides"]["inputs"] == [plan["reduce"]["output"]]
    assert plan["reduce"]["operation"] == "context_smashing.omni_reference_blend"
    swapped = reduction_plan(pair_outputs(outputs, "right.conditioning", "left.conditioning"))
    assert swapped["reduce"]["inputs"] == ["right.conditioning", "left.conditioning"]
    assert swapped["reduce"]["output"] != plan["reduce"]["output"]


def test_reduce_pair_blends_in_a_b_order_and_refuses_one_shared_value():
    outputs = encoder_outputs(BRANCHES, bindings())
    pair = pair_outputs(outputs, "left.conditioning", "right.conditioning")
    a, b = condition(2.0, 10.0), condition(6.0, 30.0)
    mixed, report = reduce_pair(pair, {"left.conditioning": a, "right.conditioning": b},
                                context_mix=0.25, reference_latent_mix=0.75)
    expected, _ = blend(a, b, 0.25, 0.75)
    assert values(mixed[0][0]) == values(expected[0][0])
    assert "B tag mismatches=0" in report
    with pytest.raises(PairError, match="ineffective"):
        reduce_pair(pair, {"left.conditioning": a, "right.conditioning": a})
    with pytest.raises(PairError, match="no conditioning supplied"):
        reduce_pair(pair, {"left.conditioning": a})
