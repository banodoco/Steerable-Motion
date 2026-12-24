# Plan 149 MOD-5 — Steerable Motion pack half, proof receipt

**Card:** Plan 149 *Composable signals and modulation*, **MOD-5** — "Resolve one request and replay it", Steerable Motion half.
**Repository:** `banodoco/Steerable-Motion`, branch `task/149/MOD-5`.
**Agent half:** `banodoco/astrid-agent` `task/149/MOD-5` @ `549bd99b16babe14f874269f8a3fc368b8cc4f7d`.

This repository has no hosted focused-proof workflow, so the runs are recorded here.

## Head under test

| Field | Value |
| --- | --- |
| Commit | `b98b69291d3dab653ec6a7774ef7c009ad2eb617` |
| Tree | `0302acd4231f3f148b4bc9af1213d4d11a94510d` |
| Base | `release/19/plan-149` @ `09996b0ebfc2ee3491331dfd1eccb92282a8749e` |
| `docs/provider-example.md` blob | `a47d46efbd198747686d76644e3d74d6e5f513a4` |
| `evidence/149-mod5-pack/cross_repo_parity.py` blob | `519d87888542dd467731bb51b79d5085cfdbafe8` |
| `extensions/points/provider.schema.json` blob | `86b94caf595c4482eccd44e1c42dc488fbc585cc` |
| `generation/compile.py` blob | `cfd0122316a90c52e593345f2cdb04d807e7a50b` |
| `generation/stages.py` blob | `f20c2458f759a1437e90f33d46ccbc7ac29fdd83` |
| `h3/generation.py` blob | `fe4b277b951db9c4e8517b97ae640ca7dc63f3b0` |
| `pack.yaml` blob | `2afc81556912da4ca96a0bdee14fb88abed178e4` |
| `providers/contributions.py` blob | `2448415fbc13e107ae235afbb17dd25717b2139c` |
| `providers/reference_contract.py` blob | `5993e2c36d5bb6929cfbcb90bd3cf97ef8d8439c` |
| `tests/packs/steerable_motion/test_signal_bindings.py` blob | `7163f03062cd81e3160f97feb20b33e732cc923a` |

This receipt is committed immediately after that commit; no source file changes between them.

## Environment

Focused command: `/tmp/venv149` — Python 3.12.3, pytest 9.2.0. It has no `vibecomfy`.
Compiler runs: `/home/ec2-user/work/oh3.2.env/venv` — Python 3.13.18, pytest 9.0.2, with
`PYTHONPATH` set to the `vibecomfy` checkout at `d9cdf4dd753df61619ce420feb77793715e5018b`.
CPU-only and offline: no GPU, rented machine or model call.

## Focused command

```
$ cd /tmp/mod5sm
$ /tmp/venv149/bin/python -m pytest -v -p no:cacheprovider tests/packs/steerable_motion/test_signal_bindings.py
```

```
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0 -- /tmp/venv149/bin/python
rootdir: /tmp/mod5sm/tests
configfile: pytest.ini
collecting ... collected 42 items

tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_sourced_binding_validates PASSED [  2%]
tests/packs/steerable_motion/test_signal_bindings.py::test_every_source_the_schema_already_admitted_still_validates PASSED [  4%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_schema_gains_exactly_one_projection_branch PASSED [  7%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_bare_projection_shorthand_is_refused PASSED [  9%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_needs_exactly_one_primary_reference PASSED [ 11%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_typed_asset_projection_declares_its_asset_type PASSED [ 14%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_schema_vocabulary_is_the_module_vocabulary PASSED [ 16%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_removed_clocks_are_not_admitted PASSED [ 19%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_projection_vocabulary_matches_the_frozen_sdk PASSED [ 21%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_refusal_shape_matches_the_frozen_sdk PASSED [ 23%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_positional_occurrence_code_matches_the_frozen_sdk PASSED [ 26%]
tests/packs/steerable_motion/test_signal_bindings.py::test_only_the_published_strength_contract_is_host_owned PASSED [ 28%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_non_media_target_may_omit_its_components PASSED [ 30%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_media_target_must_name_a_real_component PASSED [ 33%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_provider_that_declares_no_occurrences_is_admitted PASSED [ 35%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_duplicate_media_source_is_refused_by_name PASSED [ 38%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_changed_value_source_is_refused_by_name PASSED [ 40%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_source_changed_against_the_host_contract_is_refused_by_name PASSED [ 42%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_withdrawn_provider_is_refused_by_name PASSED [ 45%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_binding_is_admitted PASSED [ 47%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_with_a_missing_pin_is_refused_by_name PASSED [ 50%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_with_a_positional_occurrence_is_refused_by_name PASSED [ 52%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_dynamic_binding_on_a_scalar_only_target_is_refused_by_name PASSED [ 54%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_into_the_wrong_port_representation_is_refused_by_name PASSED [ 57%]
tests/packs/steerable_motion/test_signal_bindings.py::test_admission_refuses_a_lowering_whose_projection_cannot_feed_its_port PASSED [ 59%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_projection_source_lowers_into_scalar_and_string_with_one_identity_per_call PASSED [ 61%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_typed_asset_projection_is_a_managed_curve_asset_with_its_lineage PASSED [ 64%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_typed_asset_replays_from_its_archive_without_a_new_projection PASSED [ 66%]
tests/packs/steerable_motion/test_signal_bindings.py::test_duplicate_media_is_refused_when_a_projection_follows_it PASSED [ 69%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_changed_source_or_a_wrong_pin_is_refused_by_name PASSED [ 71%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_missing_or_foreign_projection_result_is_refused_by_name[None-missing_projection_result] PASSED [ 73%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_missing_or_foreign_projection_result_is_refused_by_name[result1-missing_projection_result] PASSED [ 76%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_missing_or_foreign_projection_result_is_refused_by_name[result2-mismatched_projection_result] PASSED [ 78%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_result_value_of_the_wrong_type_is_refused PASSED [ 80%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_withdrawn_projection_provider_is_refused PASSED [ 83%]
tests/packs/steerable_motion/test_signal_bindings.py::test_preflight_offers_a_non_media_target_and_a_stale_preview_conflicts PASSED [ 85%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_dynamic_edit_on_a_scalar_only_operation_is_refused_before_submission PASSED [ 88%]
tests/packs/steerable_motion/test_signal_bindings.py::test_neutral_controls_leave_the_snapshot_and_assembly_unchanged PASSED [ 90%]
tests/packs/steerable_motion/test_signal_bindings.py::test_a_replay_reuses_the_recorded_seed_and_mask_digest_and_adds_no_refinement_pass PASSED [ 92%]
tests/packs/steerable_motion/test_signal_bindings.py::test_retry_keeps_the_frozen_resolution_and_regenerate_resolves_the_changed_parent PASSED [ 95%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_resolved_view_shows_what_a_replay_reuses PASSED [ 97%]
tests/packs/steerable_motion/test_signal_bindings.py::test_the_compiled_graph_receives_the_projected_values SKIPPED [100%]

======================== 41 passed, 1 skipped in 0.80s =========================
```

**Exit code:** `0`

The one skip is the compile test, which needs `vibecomfy`. In the compiler environment the same file gives
**42 passed**, exit `0`.

Before this change the file did not exist (collection error, exit 4).

## Suites that must not regress

| Suite | Environment | Base `09996b0e` | This head |
| --- | --- | --- | --- |
| `tests/packs/steerable_motion/test_reference_contract.py` | venv149 | 64 passed | 64 passed, exit 0 |
| `tests/test_h3_pack_parity.py` | compiler | 25 passed | 25 passed, exit 0 |
| `tests/test_h3_pack_parity.py` | venv149 | 10 passed, 15 failed (`No module named 'vibecomfy'`) | 10 passed, 15 failed |

The work order quotes 72 contract tests from the plan-140 line. This base holds 64.
No existing test, fixture or golden was edited.

## Cross-repo parity

```
$ /tmp/venv149/bin/python evidence/149-mod5-pack/cross_repo_parity.py . /tmp/wt-mod5
26 string constants, 29 refusal/admission cases, 6 input_binding branches compared
HOST_OPERATIONS pack=['reference.strength@1'] agent=[]
differences: 0
```

`HOST_OPERATIONS` differs on purpose: Steerable Motion publishes `reference.strength@1`, and
`test_reference_contract.py:146-156` requires a declaration to match it.

## Expected schema diff against the agent copy

`diff extensions/points/provider.schema.json <agent>/astrid/packs/h3_av/extensions/points/provider.schema.json`
has these differences and no others. The `projection` branch is identical.

| Difference | Why |
| --- | --- |
| Pack drops `reference_media_time` and `out_of_canvas_position` from `clocks` | RS1.15/D12; the agent copy needs R18 regeneration |
| Pack's `mask_claim` description states the `min` contract and the multiplying lowering | RS1.15/D12; same |
| Pack alone has `occurrences` and `$defs.occurrence` (`components` now optional) | Existing pack-only surface |

## Request schema

`schemas/request.v2.json` is unchanged: a projection is authored in a provider lowering, not in a request.

## Limits of this proof

* **SM-5 is not joined.** `058ac3d0073f3394c70ef4fb6f0d918ebf9e8fce` (`release/19/main`) is not an ancestor of this
  base, and was not brought across. PK-5 public preflight on this line is exercised; SM-5 authored `controls` are not.
* **A typed-asset projection cannot reach a graph.** The frozen `projection` branch declares no loader. The asset is
  stored, sealed and replayed as a managed input, and compile refuses it by name.
* **Mask holds still multiply.** `test_h3_pack_parity.py:689-690` pins `0.125` for overlapping `0.25` and `0.5`
  claims; `min` would give `0.25`. Implementing `min` needs that test and the golden changed. Not done here.
* The host supplies each projected value. The pack checks signal, preset, source digest and port type; it does not
  run the projection or apply a reducer. The projection identity covers source, occurrence, preset, output, value
  and frame map, not axis, origin or reducer, which no pack descriptor declares.
* The scalar-only refusal fires on a PK-5 edit and in `admit_projection_binding(target=...)`. A lowering port names
  no operation, so lowering admission cannot apply it.
* Projected results enter only through an explicit `ProviderInputs`; the host metadata path does not carry them,
  as it does not carry parameters.
* A job whose projections are all scalar or string has no typed archive row, so it replays from the sealed job,
  not through `ArchivedBindings`.
* Nothing here runs on a real render or a live host.
