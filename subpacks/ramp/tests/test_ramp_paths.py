"""Focused proof for the pinned RAMP behavior (Plan 140 · SM-4, Plan 151 · OH3-3).

Run from the subpack root:

    python -m pytest -q tests/test_ramp_paths.py

Fixture evidence only: no worker, no GPU, no upstream node import, no qualified
generation.  The ten paths the card names are covered in order: neutral
equivalence, four active anchors, keyed wrapper, the broker declaration,
the temporary declaration, restoration on exception, missing slot, widened math,
same-worker recovery, and the partitioned declaration (plus the pinned layout
helpers).

The host broker is stubbed to its public surface
(``astrid/packs/h3_av/shared/attention_broker.py``: ``AttentionTerm`` and its
fields, ``mode`` drawn from ``provider_admission.ATTENTION_MODES``), because
RAMP is a different repository: RAMP never imports the host, and the host
hands RAMP the object through ``transformer_options['attention_broker']``.
"""
import math
import os
import sys
from dataclasses import dataclass, field, replace

import pytest

from ramp_paths import (
    BROKER_KEY,
    BROKER_REMEDY,
    CONTROL,
    CONTEXT_KEY,
    DISABLED,
    FRAME_PER_TOKEN,
    MIN_LOG_STRENGTH,
    AnchorAttention,
    AnchorBrokerError,
    AnchorLayoutError,
    anchor_rows,
    anchor_strength,
    apply_anchors,
    attention_paths,
    build_bias,
    frame_fractions,
    host_supports_weighted_partition,
    is_neutral,
    log_strength,
    merge_weights,
    reference_groups,
    reset_worker,
    run_paths,
    share_gain,
    video_pixel_frames,
    video_vision_runs,
    widened_bias,
)

TEXT = [(0, 8, "text"), (8, 12, "ref_img")]
SIGNATURE = (8, 1, 2, 2, 0)          # text_len, latent_t, lat_h, lat_w, audio_t
TAGS = [0] * 8
REFS = [{"kind": "image"}]

#: The host's two attention verbs, as ``provider_admission.ATTENTION_MODES``.
MODES = ("pull", "share")

#: The rows of ``TEXT``'s one reference, as RAMP reads them off the layout.
ROWS = {("Picture", 1): (8, 9, 10, 11)}


@dataclass(frozen=True)
class Term:
    """The host's own term class, duck-typed (``attention_broker.AttentionTerm``)."""

    control: str
    mode: str
    rows: tuple
    amount: float = 0.0
    joint: str | None = None
    # The host's single-owner partition opt-in, keyword-only as the host declares it.
    partitioned: bool = field(default=False, kw_only=True)

    # The host's weighted partition opt-in, keyword-only as the host declares it.
    weighted_partition: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"{self.mode!r} is not a write on the attention resource; "
                             f"the canonical resource carries {MODES}")
        if not self.rows:
            raise ValueError(f"{self.control}: an attention term names the rows it owns")
        # The host's own refusal: a partition is one control's disjoint shares in [0, 1).
        if type(self.partitioned) is not bool or self.partitioned and (
                self.mode != "share" or self.joint is not None or not 0 <= self.amount < 1):
            raise ValueError(f"{self.control}: a partition requires disjoint shares "
                             "with gains in [0, 1)")
        if type(self.weighted_partition) is not bool or self.weighted_partition and (
                self.partitioned or self.mode != "share" or self.joint is not None
                or self.amount < 0):
            raise ValueError(f"{self.control}: a weighted partition requires disjoint "
                             "shares with non-negative gains")


class Broker:
    """The one object the host publishes on ``transformer_options['attention_broker']``."""

    AttentionTerm = Term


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
    # a neutral anchor declares nothing either; RAMP stands aside for that step
    assert AnchorAttention([neutral], rows=ROWS).declaration(Broker) == ()

    # a non-1 strength is active; so is a cut binding at stock strength
    assert not is_neutral(spec(strength=0.5), 0.0)
    assert not is_neutral(spec(binding=0.0), 0.0)


def test_strength_ramps_to_late_strength():
    s = spec(strength=0.2, late_strength=1.0)
    assert anchor_strength(s, 0.0) == 0.2
    assert anchor_strength(s, 0.5) == pytest.approx(0.6)
    assert anchor_strength(s, 1.0) == 1.0
    # the declaration is per step: it compiles the ramp, not a fixed strength
    early = AnchorAttention([s], rows=ROWS, progress=0.0).declaration(Broker)
    assert early[0].amount == pytest.approx(0.2)
    # at the end of the ramp the anchor is stock, so RAMP declares nothing at all
    assert AnchorAttention([s], rows=ROWS, progress=1.0).declaration(Broker) == ()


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
    # four references at one strength are one share over all four row sets
    declaration = AnchorAttention(anchors, rows=anchor_rows(columns)).declaration(Broker)
    assert len(declaration) == 1
    assert declaration[0].rows == tuple(sorted(i for _s, keys in columns for a, b in keys for i in range(a, b)))
    assert declaration[0].amount == pytest.approx(0.5)


# --- 3. Keyed wrapper -------------------------------------------------------

def test_keyed_wrapper_merges_second_apply():
    first = apply_anchors(None, [spec(index=1)], rows={("Picture", 1): (8, 9, 10, 11)})
    assert isinstance(first, AnchorAttention) and len(first.anchors) == 1
    merged = apply_anchors(first, [spec(index=2)], scale="multiplier", full_at=0.25,
                           rows={("Picture", 2): (12, 13)})
    assert [a["index"] for a in merged.anchors] == [1, 2]
    # the first Apply RAMP's settings win, as upstream documents
    assert merged.scale == first.scale and merged.full_at == first.full_at
    # and both references arrive as ONE share over both row sets, not two
    declaration = merged.declaration(Broker)
    assert len(declaration) == 1
    term, = declaration
    assert (term.control, term.mode) == (CONTROL, "share")
    assert term.rows == (8, 9, 10, 11, 12, 13)
    assert term.amount == pytest.approx(share_gain(0.5, 1.0))


# --- 4. The broker declaration (was the raw override write) -----------------

def test_declaration_is_ramps_own_share_through_the_host_broker():
    ramp = AnchorAttention([spec()], rows=ROWS)
    later = object()
    opts = {BROKER_KEY: Broker, "optimized_attention_override": later}
    seen = {}

    def executor(options):
        seen["declaration"] = options[CONTEXT_KEY]["declaration"]
        seen["raw"] = options["optimized_attention_override"]
        return "ok"

    assert ramp.wrapper(executor, opts) == "ok"
    term, = seen["declaration"]
    assert (term.control, term.mode, term.rows) == (CONTROL, "share", (8, 9, 10, 11))
    # RAMP's own curve, compiled to the broker's gain before the call
    assert term.amount == pytest.approx(0.5) == pytest.approx(share_gain(spec()["strength"], 1.0))
    assert term.amount == pytest.approx(math.exp(log_strength(0.5, 1.0)))
    # the host's own term class carries it; the broker never learns full_at or RAMP's scale
    assert isinstance(term, Broker.AttentionTerm)
    # a later control's patch is left exactly where it was
    assert seen["raw"] is later
    assert opts["optimized_attention_override"] is later


def test_the_multiplier_scale_declares_the_hosts_pull_in_log_space():
    ramp = AnchorAttention([spec(strength=0.25)], scale="multiplier", rows=ROWS)
    term, = ramp.declaration(Broker)
    assert (term.control, term.mode) == (CONTROL, "pull")
    assert term.amount == pytest.approx(log_strength(0.25))     # pulls add to the rows' logits


def test_the_declared_gain_matches_ramps_own_mass_rule():
    ramp = AnchorAttention([spec(strength=0.4, late_strength=0.4)], rows=ROWS)
    term, = ramp.declaration(Broker)
    # RAMP's share path keeps ``exp(log strength)`` of the anchored group's mass p
    lse = [[math.log(0.7), math.log(0.3)]]
    shared = merge_weights(lse, [[log_strength(0.4), 0.0]], share=True)[0]
    assert shared[0] == pytest.approx(term.amount * 0.7) == pytest.approx(0.28)


# --- 5. Temporary declaration (was the temporary block writes) ---------------

def test_the_declaration_is_present_during_the_run_and_taken_back():
    ramp = AnchorAttention([spec()], rows=ROWS)
    opts = {BROKER_KEY: Broker, "patches_replace": {"dit": {"x": 1}}}
    captured = {}

    def executor(options):
        captured["declaration"] = options.get(CONTEXT_KEY)
        captured["blocks"] = dict(options.get("patches_replace"))
        captured["override"] = options.get("optimized_attention_override")
        return None

    ramp.wrapper(executor, opts)
    assert [t.control for t in captured["declaration"]["declaration"]] == [CONTROL]
    assert captured["blocks"] == {"dit": {"x": 1}}      # left alone, never replaced
    assert captured["override"] is None                 # no raw override is installed
    # after the run the declaration is gone and nothing raw was written
    assert CONTEXT_KEY not in opts
    assert opts == {BROKER_KEY: Broker, "patches_replace": {"dit": {"x": 1}}}


# --- 6. Restoration on exception -------------------------------------------

def test_restoration_on_exception():
    ramp = AnchorAttention([spec()], rows=ROWS)
    saved_blocks = {"dit": {"x": 1}}
    opts = {BROKER_KEY: Broker, "patches_replace": saved_blocks,
            "optimized_attention_override": "patch"}

    def boom(options):
        raise RuntimeError("sampler exploded")

    with pytest.raises(RuntimeError):
        ramp.wrapper(boom, opts)
    assert opts["patches_replace"] is saved_blocks      # untouched: RAMP wrote no blocks
    assert opts["optimized_attention_override"] == "patch"
    assert CONTEXT_KEY not in opts


def test_no_host_broker_is_refused_with_one_remedy():
    ramp = AnchorAttention([spec()], rows=ROWS)
    opts = {}
    calls = []

    def executor(options):
        calls.append(options)
        return "ok"

    with pytest.raises(AnchorBrokerError) as caught:
        ramp.wrapper(executor, opts)
    message = str(caught.value)
    assert calls == []                                  # refused before the run is entered
    assert BROKER_KEY in message                        # the slot that carried nothing
    assert "attention broker" in message                # naming the missing host broker
    assert message.count(BROKER_REMEDY) == 1            # one remedy, not a list
    assert opts == {}                                   # no raw path reinstalled, nothing silent


# --- 7. Missing slot --------------------------------------------------------

def test_missing_slot_is_skipped_not_raised():
    groups, vision_ok = groups_for(TEXT, REFS)
    absent = spec(reference="Picture", index=9)
    # an absent anchor produces no column; a present one still does
    assert build_bias(TEXT, SIGNATURE, groups, vision_ok, TAGS, [absent], 0.0, False) is None
    mixed = build_bias(TEXT, SIGNATURE, groups, vision_ok, TAGS, [absent, spec()], 0.0, False)
    assert mixed is not None and len(mixed[2]) == 1
    # RAMP names its rows from its own layout reading, and skips the absent anchor once
    rows = anchor_rows(mixed[2])
    assert rows == ROWS
    ramp = AnchorAttention([absent, spec()], rows=rows)
    declaration = ramp.declaration(Broker)
    assert len(declaration) == 1 and declaration[0].rows == (8, 9, 10, 11)
    assert ("missing", "Picture", 9) in ramp._reported
    assert ramp.report(("missing", "Picture", 9), "again") is None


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
    # the compiled gain is that curve's exponential, clamped the same way
    assert share_gain(1.0) == 1.0
    assert share_gain(0.5, full_at=0.5) == pytest.approx(0.25)
    assert share_gain(0.0) == pytest.approx(math.exp(MIN_LOG_STRENGTH), abs=1e-12)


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


# --- 10. The partitioned declaration (Plan 151 · OH3-3) ---------------------

#: Two references at RAMP strengths 0.65 and 0.30, plus one packed row no anchor
#: holds: the reported case, pinned by astrid-agent
#: ``tests/packs/h3_av/test_partitioned_ramp_parity.py`` at ``695991a56``.
PARTITION_ROWS = {("Picture", 1): (0,), ("Picture", 2): (1,)}
PARTITION_ANCHORS = [spec(index=1, strength=0.65, late_strength=0.65),
                     spec(index=2, strength=0.30, late_strength=0.30)]

#: RAMP's own ``share`` split for the case, and the broker's two unmarked
#: shares: the pair the opt-in separates (4 dp, total mass 1.0).
RAMP_SPLIT = (0.2167, 0.1000, 0.6833)
UNMARKED_SPLIT = (0.3143, 0.1175, 0.5682)


def r4(values):
    """``values`` rounded to four decimal places, as the card states them."""
    return tuple(round(value, 4) for value in values)


def partition_weights(weights, shares):
    """A faithful mirror of ``attention_broker._partition_weights`` at ``695991a56``.

    Scale held groups against one baseline, then hand the freed mass only to
    unheld rows; the final normalization in the caller renormalizes held rows if
    every live row is held.
    """
    gain = {row: value for rows, value in shares for row in rows}
    held = math.fsum(weights[i] * value for i, value in gain.items())
    free = math.fsum(weight for i, weight in enumerate(weights) if i not in gain)
    remaining = max(0.0, math.fsum(weights) - held)
    return [weights[i] * gain[i] if i in gain
            else ((weights[i] / free) * remaining if free else 0.0)
            for i in range(len(weights))]


def weighted_partition_weights(weights, shares):
    """A faithful mirror of ``attention_broker._weighted_partition_weights``.

    Hold each below-one reduction against the one baseline and split the residual
    between recipients — a gain of one or more, and every unheld row — by their
    weighted baseline; when nothing is free, only the held mass renormalizes.
    """
    gain = {row: value for rows, value in shares for row in rows}
    total = math.fsum(weights)
    natural = [weight / total if total else 0.0 for weight in weights]
    weighted = [value * gain.get(i, 1.0) for i, value in enumerate(natural)]
    held = [value if gain.get(i, 1.0) < 1.0 else 0.0 for i, value in enumerate(weighted)]
    free = [value - keep for value, keep in zip(weighted, held)]
    free_total = math.fsum(free)
    if not free_total:
        held_total = math.fsum(held)
        return [value / held_total if held_total else 0.0 for value in held]
    spread = max(0.0, 1.0 - math.fsum(held)) / free_total
    return [keep + value * spread for keep, value in zip(held, free)]


def _host_broker():
    """The real host broker, when a checkout named in the environment is importable.

    ``ASTRID_AGENT_ROOT`` names the checkout and ``ASTRID_RUNTIME_ROOT`` the
    ``runtime_protocol`` the host imports at load, so no machine-specific path
    lives here.  RAMP's focused proof has to run without the host, so a missing
    checkout is the mirror in ``compose_declaration``, not a failure.
    """
    for name in ("ASTRID_AGENT_ROOT", "ASTRID_RUNTIME_ROOT"):
        root = os.environ.get(name)
        if root and root not in sys.path:
            sys.path.insert(0, root)
    try:
        from astrid.packs.h3_av.shared import attention_broker
    except ImportError:
        return None
    return attention_broker


def compose_declaration(terms, rows):
    """The caller's declared ``terms`` composed over ``rows`` uniform logits.

    The real host broker composes them when its checkout is importable;
    otherwise the faithful mirror of ``_partition_weights`` and of the host's
    one-``share`` branch does.  The caller already declares concrete rows, so
    the host's selector resolution is the identity here.
    """
    host = _host_broker()
    if host is not None:
        layout = host.PackedLayout(rows=rows, blocks={str(row): (row,) for row in range(rows)})
        declared = tuple(host.AttentionTerm(control=term.control, mode=term.mode, rows=term.rows,
                                            amount=term.amount, joint=term.joint,
                                            partitioned=term.partitioned,
                                            weighted_partition=term.weighted_partition)
                         for term in terms)
        return list(host.compose(layout, declared, logits=[0.0] * rows))

    weights = [1.0] * rows
    # the host's own order: one redistribution per row set, never declaration order
    shares = sorted(((frozenset(term.rows), term.amount) for term in terms if term.mode == "share"),
                    key=lambda share: tuple(sorted(share[0])))
    if any(term.weighted_partition for term in terms):
        weights = weighted_partition_weights(weights, shares)
    elif any(term.partitioned for term in terms):
        weights = partition_weights(weights, shares)
    else:
        for held_rows, gain in shares:
            held = math.fsum(w for i, w in enumerate(weights) if i in held_rows)
            rest = math.fsum(w for i, w in enumerate(weights) if i not in held_rows)
            if not rest:
                continue                        # no mass outside the shared rows to move
            other = (held + rest - gain * held) / rest if gain < 1 else 1.0
            weights = [w * (gain if i in held_rows else other) for i, w in enumerate(weights)]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def test_the_share_declaration_opts_into_the_hosts_partition():
    ramp = AnchorAttention(PARTITION_ANCHORS, rows=PARTITION_ROWS)
    declaration = ramp.declaration(Broker)

    # (a) one share per distinct gain, each marked for the host's partition, in
    # gain order (the host's own order, never the declaration order)
    assert [(term.mode, term.rows, term.partitioned) for term in declaration] == [
        ("share", (1,), True), ("share", (0,), True)]
    assert [term.amount for term in declaration] == pytest.approx([0.30, 0.65])
    # the multiplier scale keeps declaring the host's pulls, and never a partition
    pulls = AnchorAttention(PARTITION_ANCHORS, scale="multiplier", rows=PARTITION_ROWS)
    assert [(term.mode, term.partitioned) for term in pulls.declaration(Broker)] == [
        ("pull", False), ("pull", False)]

    # (b) composed by the host, the declared terms reproduce RAMP's own split
    row = compose_declaration(declaration, rows=3)
    assert r4(row) == RAMP_SPLIT
    assert math.isclose(sum(row), 1.0, abs_tol=1e-9)
    # the opt-in is load-bearing: unmarked, the same terms give the other number
    unmarked = tuple(replace(term, partitioned=False) for term in declaration)
    assert r4(compose_declaration(unmarked, rows=3)) == UNMARKED_SPLIT


def test_an_active_anchor_at_gain_one_asks_for_the_weighted_partition():
    """A gain of exactly 1 is outside the [0, 1) partition, so RAMP asks for the weighted one."""
    full = spec(index=1, strength=1.0, late_strength=1.0, outside_strength=0.5)
    assert not is_neutral(full, 0.0)                 # active, though its gain is exactly 1
    term, = AnchorAttention([full], rows={("Picture", 1): (0,)}).declaration(Broker)
    assert (term.mode, term.amount, term.partitioned) == ("share", 1.0, False)
    assert term.weighted_partition is True
    # a full-strength gain beside a fractional one: every term asks for the same
    # weighted partition, never the single-owner one, and none is dropped
    mixed = [full, spec(index=2, strength=0.4, late_strength=0.4)]
    declaration = AnchorAttention(mixed, rows={("Picture", 1): (0,),
                                               ("Picture", 2): (1,)}).declaration(Broker)
    assert [t.partitioned for t in declaration] == [False, False]
    assert [t.weighted_partition for t in declaration] == [True, True]
    assert [t.amount for t in declaration] == pytest.approx([0.4, 1.0])


def test_a_host_without_the_weighted_opt_in_is_refused_before_the_run():
    """A host that predates the mode cannot honour it, so RAMP refuses — no silent fallback."""
    mixed = [spec(index=1, strength=1.0, late_strength=1.0, outside_strength=0.5),
             spec(index=2, strength=0.4, late_strength=0.4)]
    caller = AnchorAttention(mixed, rows={("Picture", 1): (0,), ("Picture", 2): (1,)})

    @dataclass(frozen=True)
    class LegacyTerm:
        control: str
        mode: str
        rows: tuple
        amount: float = 0.0
        joint: str | None = None
        partitioned: bool = field(default=False, kw_only=True)

    class LegacyBroker:
        AttentionTerm = LegacyTerm

    assert not host_supports_weighted_partition(LegacyBroker())
    calls = []

    def executor(options):
        calls.append(options)
        return "ran"

    with pytest.raises(AnchorBrokerError) as caught:
        caller.wrapper(executor, {BROKER_KEY: LegacyBroker()})
    message = str(caught.value)
    assert calls == []                                  # refused before the run is entered
    assert CONTROL in message                           # the control that asked
    assert message.count(BROKER_REMEDY) == 1            # one remedy, not a list
