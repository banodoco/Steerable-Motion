# Plan 149 MOD-4 — Steerable Motion timing-fixture proof receipt

**Card:** Plan 149 *Composable signals and modulation*, **MOD-4** — "Prove timing with two consumers" (thin pre-RS1 proof, route X).
**Repository:** `banodoco/Steerable-Motion`, branch `task/149/MOD-4-thin`.
**Scope of this file:** the Steerable Motion half of the card. The Agent half — the deterministic colour consumer and its time-authority refusal contract — is `banodoco/astrid-agent` branch `task/149/MOD-4-thin`.

This repository has no hosted focused-proof workflow, so the focused run is recorded here in full, on the exact head it was produced at, with the content digests so it can be checked against any later head.

## Head under test

| Field | Value |
| --- | --- |
| Commit | `9f2fc2a664a074fe48febe743a21cf914d639ae1` (`feat(149): MOD-4 pack-local timing consumer fixtures on the H3 grid`) |
| Tree | `2db69da43cd6b7a0eaec3faf4a19b8f510eb7ff8` |
| Base | `release/19/plan-149` @ `0a9f98e5` |
| `h3/timing_fixture.py` blob | `12e8a8c272b1020881e9e7abce5982e1907ad820` |
| `tests/packs/steerable_motion/test_timing_fixtures.py` blob | `c4d97d4cb8f6cee4dac9c74864a4e0d7a51f0567` |
| `pack.yaml` blob | `2afc81556912da4ca96a0bdee14fb88abed178e4` |

This receipt is committed in the commit immediately after the one above, so no source file changes between them: re-run the command below at either head and the digests above identify exactly the content that passed.

## Environment

```
$ /tmp/venv149/bin/python --version
Python 3.12.3
$ /tmp/venv149/bin/python -m pytest --version
pytest 9.2.0
```

CPU-only, offline: no GPU, no rented machine, no model call, no media read, no network.

## Command

```
$ cd /tmp/oh3-mod4/steerable-motion
$ /tmp/venv149/bin/python -m pytest -v -p no:cacheprovider \
    tests/packs/steerable_motion/test_timing_fixtures.py
```

## Output

```
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0 -- /tmp/venv149/bin/python
rootdir: /tmp/oh3-mod4/steerable-motion/tests
configfile: pytest.ini
collecting ... collected 23 items

tests/packs/steerable_motion/test_timing_fixtures.py::V1SliceTests::test_sample_17000_is_frame_8_5_and_floor_reaches_group_2_where_half_up_reaches_3 PASSED [  4%]
tests/packs/steerable_motion/test_timing_fixtures.py::V1SliceTests::test_the_colour_consumer_frames_join_the_h3_grid PASSED [  8%]
tests/packs/steerable_motion/test_timing_fixtures.py::V1SliceTests::test_the_grouping_and_the_native_run_come_from_the_host_modules PASSED [ 13%]
tests/packs/steerable_motion/test_timing_fixtures.py::V1SliceTests::test_v1_slice_places_the_kicks_in_h3_groups_1_1_and_2 PASSED [ 17%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_a_constant_speed_other_than_one_scales_the_placement PASSED [ 21%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_an_authority_outside_the_admitted_set_is_refused_by_name PASSED [ 26%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_cfr_rehearsal_curve_is_admitted_without_an_onset_claim PASSED [ 30%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_named_authorities_are_refused_by_name_with_one_remedy PASSED [ 34%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_the_refusal_keys_on_the_declared_authority_not_the_producer_type PASSED [ 39%]
tests/packs/steerable_motion/test_timing_fixtures.py::AuthorityRefusalTests::test_v1_needs_a_constant_positive_speed_and_a_single_pass PASSED [ 43%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_a_declared_hold_reads_one_value_and_recovers_a_one_to_one_map PASSED [ 47%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_a_malformed_map_is_refused_by_name PASSED [ 52%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_a_well_formed_one_to_one_map_is_accepted PASSED [ 56%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_an_undeclared_padding_tail_is_refused_by_name PASSED [ 60%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_every_visible_frame_is_swept_and_a_group_is_never_ambiguous PASSED [ 65%]
tests/packs/steerable_motion/test_timing_fixtures.py::FrameMapTests::test_one_to_many_canvas_to_sampled_map_is_refused_before_any_sampling PASSED [ 69%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_a_collision_never_shifts_a_later_group_or_defers_a_cue PASSED [ 73%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_the_projection_is_byte_identical_for_the_same_inputs PASSED [ 78%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_the_reducer_is_never_inferred_from_the_signal PASSED [ 82%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_the_reducer_is_required_and_never_defaulted PASSED [ 86%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_the_reducer_is_supplied_by_the_target_descriptor PASSED [ 91%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_two_blend_fields_swap_order_under_one_reducer PASSED [ 95%]
tests/packs/steerable_motion/test_timing_fixtures.py::ReducerTests::test_two_events_in_one_group_keep_lineage_in_tick_order PASSED [100%]

==================== 23 passed, 15 subtests passed in 0.10s ====================
```

**Exit code:** `0`

## What the run proves

| Card case | Test |
| --- | --- |
| V1 slice: 48 kHz kicks at 3,000 / 8,000 / 17,000 reach H3 groups 1, 1 and 2 with lineage | `V1SliceTests::test_v1_slice_places_the_kicks_in_h3_groups_1_1_and_2` |
| 17,000 is frame 8.5; `floor` reaches group 2 where half up reaches group 3 | `V1SliceTests::test_sample_17000_is_frame_8_5_and_floor_reaches_group_2_where_half_up_reaches_3` |
| Join with the colour consumer's frames 3, 8 and 17 at 48 fps | `V1SliceTests::test_the_colour_consumer_frames_join_the_h3_grid` |
| Grouping and native run come from `h3.generation.still_chunk` / `h3.timing.smallest_h3_run_at_least` | `V1SliceTests::test_the_grouping_and_the_native_run_come_from_the_host_modules` |
| Refusal on the declared authority, not the producer's type | `AuthorityRefusalTests::test_the_refusal_keys_on_the_declared_authority_not_the_producer_type` |
| Optical flow, MIDI, VFR and live OSC refused by name, one code and one remedy each | `AuthorityRefusalTests::test_named_authorities_are_refused_by_name_with_one_remedy` |
| Unknown authority refused by name | `AuthorityRefusalTests::test_an_authority_outside_the_admitted_set_is_refused_by_name` |
| CFR rehearsal-video movement curve admitted with no onset claim | `AuthorityRefusalTests::test_cfr_rehearsal_curve_is_admitted_without_an_onset_claim` |
| Constant positive speed and a single pass required (T04 limits) | `AuthorityRefusalTests::test_v1_needs_a_constant_positive_speed_and_a_single_pass` |
| Constant speed other than 1 scales placement | `AuthorityRefusalTests::test_a_constant_speed_other_than_one_scales_the_placement` |
| T33 one-to-many canvas-to-sampled map refused before any sampling (reduction is never reached) | `FrameMapTests::test_one_to_many_canvas_to_sampled_map_is_refused_before_any_sampling` |
| Declared hold (HP-4 `(0, 1, 1, 2)`) admitted, one value per held frame, recovery `[0, 1, 3]` | `FrameMapTests::test_a_declared_hold_reads_one_value_and_recovers_a_one_to_one_map` |
| Well-formed one-to-one map accepted | `FrameMapTests::test_a_well_formed_one_to_one_map_is_accepted` |
| Malformed map refused by name | `FrameMapTests::test_a_malformed_map_is_refused_by_name` |
| T11 120 visible frames to 124 sampled frames needs an explicit padding policy | `FrameMapTests::test_an_undeclared_padding_tail_is_refused_by_name` |
| Every visible frame swept; grouping never ambiguous | `FrameMapTests::test_every_visible_frame_is_swept_and_a_group_is_never_ambiguous` |
| T12 two events in one group keep lineage in tick order | `ReducerTests::test_two_events_in_one_group_keep_lineage_in_tick_order` |
| T12 collision never shifts a later group or defers a cue | `ReducerTests::test_a_collision_never_shifts_a_later_group_or_defers_a_cue` |
| Reducer supplied by the target descriptor (`peak` / `mean` / `center`) | `ReducerTests::test_the_reducer_is_supplied_by_the_target_descriptor` |
| Reducer never inferred from the signal | `ReducerTests::test_the_reducer_is_never_inferred_from_the_signal` |
| Reducer required, never defaulted | `ReducerTests::test_the_reducer_is_required_and_never_defaulted` |
| T23 ordered A/B blend swap under one reducer, distinct identities in the report | `ReducerTests::test_two_blend_fields_swap_order_under_one_reducer` |
| Deterministic repeat: identical inputs, identical bytes | `ReducerTests::test_the_projection_is_byte_identical_for_the_same_inputs` |

## Limits of this proof

* Fixture-level only. No production timing adapter is installed: the plan installs one after `149-RS1`, so nothing here runs on a real render.
* No audio analysis, model call, GPU or media read. Ticks are declared sample indices; onset detection is MOD-10.
* The reducer choice for the installed path (`peak` / `mean` / `center` on the target descriptor) is a MOD-4 proposal for `149-RS1` to accept or reject.
* The T23 case exercises this consumer's ordered reduction over two blend fields, which is the timing contract the card names; the installed Omni/mixer node math is owned elsewhere.
