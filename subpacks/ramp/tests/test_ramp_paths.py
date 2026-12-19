"""Focused proof for the pinned RAMP behavior (Plan 140 · SM-4).

Run from the subpack root:

    python -m pytest -q tests/test_ramp_paths.py

Fixture evidence only: no worker, no GPU, no upstream node import, no qualified
generation.  The nine paths the card names are covered in order: neutral
equivalence, four active anchors, keyed wrapper, override, temporary block
writes, restoration on exception, missing slot, widened math and same-worker
recovery (plus the pinned layout helpers).
"""
import math

import pytest

from ramp_paths import (
    CONTEXT_KEY,
    DISABLED,
    FRAME_PER_TOKEN,
    MIN_LOG_STRENGTH,
    AnchorAttention,
    AnchorLayoutError,
    anchor_strength,
    apply_anchors,
    attention_paths,
    build_bias,
    frame_fractions,
    is_neutral,
    log_strength,
    merge_weights,
    reference_groups,
    reset_worker,
    run_paths,
    video_pixel_frames,
    video_vision_runs,
    widened_bias,
)

TEXT = [(0, 8, "text"), (8, 12, "ref_img")]
SIGNATURE = (8, 1, 2, 2, 0)          # text_len, latent_t, lat_h, lat_w, audio_t
TAGS = [0] * 8
REFS = [{"kind": "image"}]


def spec(**over):
    base = dict(reference="Picture", index=1, strength=0.5, late_strength=0.5,
                binding=1.0, body="latent", clip_start=0.0, clip_end=1.0,
                outside_strength=1.0)
    base.update(over)
    return base


def groups_for(segments, refs, tags=TAGS):
    return reference_groups(segments, refs, tags)


# --- Pinned layout helpers --------------------------------------------------

def test_pinned_layout_helpers():
    assert FRAME_PER_TOKEN == (1, 4, 4, 4, 4)
    # five tokens -> 1 + 4*4 = 17 pixel frames; two Qwen frames -> one vision run
    assert video_pixel_frames(5) == 17
    assert video_vision_runs(5) == 1
    assert video_pixel_frames(0) == 0 and video_vision_runs(0) == 0
    # midpoint clip fractions rise with the frame span
    fr = frame_fractions(5)
    assert fr[0] < fr[1] < fr[2] and abs(sum(fr) / len(fr) - 0.5) < 0.3


# --- 1. Neutral equivalence -------------------------------------------------

def test_neutral_equivalence():
    groups, vision_ok = groups_for(TEXT, REFS)
    assert vision_ok and (("Picture", 1)) in groups

    neutral = spec(strength=1.0, late_strength=1.0, binding=1.0, outside_strength=1.0)
    assert is_neutral(neutral, 0.0)
    assert build_bias(TEXT, SIGNATURE, groups, vision_ok, TAGS, [neutral], 0.0, False) is None

    # a non-1 strength is active; so is a cut binding at stock strength
    assert not is_neutral(spec(strength=0.5), 0.0)
    assert not is_neutral(spec(binding=0.0), 0.0)


def test_strength_ramps_to_late_strength():
    s = spec(strength=0.2, late_strength=1.0)
    assert anchor_strength(s, 0.0) == 0.2
    assert anchor_strength(s, 0.5) == pytest.approx(0.6)
    assert anchor_strength(s, 1.0) == 1.0


# --- 2. Four active anchors -------------------------------------------------

def test_four_active_anchors():
    segs = [(0, 4, "text"), (4, 6, "ref_img"), (6, 8, "ref_img"),
            (8, 10, "ref_img"), (10, 12, "ref_img")]
    refs = [{"kind": "image"}] * 4
    groups, vision_ok = groups_for(segs, refs, tags=[1] * 4)
    anchors = [spec(index=i) for i in range(1, 5)]

    qx, kx, columns = build_bias(segs, (4, 1, 2, 2, 0), groups, vision_ok,
                                 [1] * 4, anchors, 0.0, False)
    assert [c[0]["index"] for c in columns] == [1, 2, 3, 4]
    # each column marks exactly its own reference's latent rows
    for r, (_s, keys) in enumerate(columns):
        marked = {i for i in range(len(kx)) if kx[i][r] == 1.0}
        assert marked == {i for a, b in keys for i in range(a, b)}
    # prompt rows carry the log strength (binding 1.0 * inside 0.5)
    assert qx[0][0] == pytest.approx(math.log(0.5))


# --- 3. Keyed wrapper -------------------------------------------------------

def test_keyed_wrapper_merges_second_apply():
    first = apply_anchors(None, [spec(index=1)])
    assert isinstance(first, AnchorAttention) and len(first.anchors) == 1
    merged = apply_anchors(first, [spec(index=2)], scale="multiplier", full_at=0.25)
    assert [a["index"] for a in merged.anchors] == [1, 2]
    # the first Apply RAMP's settings win, as upstream documents
    assert merged.scale == first.scale and merged.full_at == first.full_at


# --- 4. Override ------------------------------------------------------------

def test_override_runs_in_front_and_is_recorded():
    later = AnchorAttention([spec()])
    ramp = AnchorAttention([spec()])
    opts = {"optimized_attention_override": later}
    seen = {}

    def executor(options):
        seen["override"] = options["optimized_attention_override"]
        seen["previous"] = options[CONTEXT_KEY]["previous"]
        return "ok"

    assert ramp.wrapper(executor, opts) == "ok"
    assert seen["override"] is ramp          # RAMP is in front during the call
    assert seen["previous"] is later         # the later patch is remembered
    assert ("override",) in ramp._reported    # and reported once
    assert opts["optimized_attention_override"] is later   # restored after


# --- 5. Temporary block writes ---------------------------------------------

def test_temporary_block_writes_present_during_run():
    ramp = AnchorAttention([spec()])
    opts = {"patches_replace": {"dit": {"x": 1}}}
    captured = {}

    def executor(options):
        captured["override"] = options.get("optimized_attention_override")
        captured["blocks"] = dict(options.get("patches_replace"))
        captured["context"] = options.get(CONTEXT_KEY)
        return None

    ramp.wrapper(executor, opts)
    assert captured["override"] is ramp
    assert captured["blocks"] == {"dit": {"x": 1}}
    assert captured["context"] == {"previous": None}
    # after the run the temporary keys are gone, since none existed before
    assert "optimized_attention_override" not in opts and CONTEXT_KEY not in opts


# --- 6. Restoration on exception -------------------------------------------

def test_restoration_on_exception():
    ramp = AnchorAttention([spec()])
    saved_blocks = {"dit": {"x": 1}}
    opts = {"patches_replace": saved_blocks}

    def boom(options):
        raise RuntimeError("sampler exploded")

    with pytest.raises(RuntimeError):
        ramp.wrapper(boom, opts)
    assert opts["patches_replace"] is saved_blocks      # original object restored
    assert "optimized_attention_override" not in opts
    assert CONTEXT_KEY not in opts


# --- 7. Missing slot --------------------------------------------------------

def test_missing_slot_is_skipped_not_raised():
    groups, vision_ok = groups_for(TEXT, REFS)
    absent = spec(reference="Picture", index=9)
    # an absent anchor produces no column; a present one still does
    assert build_bias(TEXT, SIGNATURE, groups, vision_ok, TAGS, [absent], 0.0, False) is None
    mixed = build_bias(TEXT, SIGNATURE, groups, vision_ok, TAGS, [absent, spec()], 0.0, False)
    assert mixed is not None and len(mixed[2]) == 1


def test_layout_mismatch_is_refused():
    with pytest.raises(AnchorLayoutError):
        reference_groups(TEXT, [{"kind": "image"}, {"kind": "image"}], TAGS)


# --- 8. Widened math (multiplier only) -------------------------------------

def test_widened_math_matches_multiplier_not_share():
    groups, vision_ok = groups_for(TEXT, REFS)
    anchor = spec(strength=0.1, late_strength=0.1, binding=1.0)
    qx, kx, _ = build_bias(TEXT, SIGNATURE, groups, vision_ok, [1] * 8, [anchor], 0.0, False)

    # the prompt query row's added logits: log(0.1) on the anchored latent keys
    widened = widened_bias(qx[0], kx)
    anchored = {i for i, v in enumerate(kx) if v[0] == 1.0}
    for i, v in enumerate(widened):
        assert v == pytest.approx(math.log(0.1) if i in anchored else 0.0)

    # with a leaning query (natural share 0.9) the widened form reproduces the
    # multiplier result (47%), not the share result (9%)
    lse = [[math.log(0.9), math.log(0.1)]]
    bias = [[log_strength(0.1), 0.0]]
    mult = merge_weights(lse, bias, share=False)[0]
    shared = merge_weights(lse, bias, share=True)[0]
    assert mult[0] == pytest.approx(0.09 / 0.19, abs=1e-9)
    assert shared[0] == pytest.approx(0.09, abs=1e-9)
    assert abs(mult[0] - shared[0]) > 0.3


def test_log_strength_clamps_below_min():
    assert log_strength(1.0) == 0.0
    assert log_strength(0.5, full_at=0.5) == pytest.approx(math.log(0.25))
    assert log_strength(0.0) == pytest.approx(MIN_LOG_STRENGTH, abs=1e-9)


# --- 9. Same-worker recovery ------------------------------------------------

def test_same_worker_recovery():
    reset_worker()
    calls = []

    def attempt(path):
        calls.append(path)
        if path in ("sage", "native"):
            raise RuntimeError("kernel unavailable")
        return f"ran {path}"

    # int8 + low-precision tries Sage first, then the native decomposition
    paths = attention_paths(low=True, kind="int8")
    assert paths == ["sage", "native", "cudnn", "efficient"]
    path, out = run_paths(paths, attempt)
    assert path == "cudnn" and out == "ran cudnn"
    assert {"sage", "native"} <= DISABLED          # dropped for the session
    assert calls == ["sage", "native", "cudnn"]

    # a second call in the same worker never retries the failed paths
    calls.clear()
    run_paths(attention_paths(low=True, kind="int8"), attempt)
    assert calls == ["cudnn"]

    # a fresh worker restores the original path order (upstream issue #1)
    reset_worker()
    assert DISABLED == set()
    assert attention_paths(low=True, kind="int8") == ["sage", "native", "cudnn", "efficient"]


def test_all_paths_fail_falls_to_widened():
    reset_worker()

    def attempt(path):
        if path != "widened":
            raise RuntimeError("no path")
        return "widened result"

    path, out = run_paths(attention_paths(low=False, kind="approximate"), attempt)
    assert path == "widened" and out == "widened result"
    reset_worker()
