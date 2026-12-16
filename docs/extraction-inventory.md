# EX-1 extraction inventory — staged `steerable_motion` pack

Base: this checkout at `1b18a647f70528076156d6b9867d4684bab0e148` (legacy
ComfyUI package). Donor: `astrid-agent` `6f8d0f18bb2a37036cb58f3a9be9e2de2e6cf505`,
`astrid/packs/h3_av`, with Plans 107, 67 and 126 excluded per the Lead freeze.
R17 shared writers are preserved: no donor behavior was edited beyond the
identity rename, import-path rewrites, hook-loader removal and the LanPaint
declaration removals listed below.

## Declared dependencies (verified)

| Declaration | Value | Basis |
| --- | --- | --- |
| `dependencies.packs` | `[vibecomfy]` | The `vibecomfy.workflows` point owner. |
| `dependencies.python_requirements` | `vibecomfy>=2.8.0,<2.9`, `Pillow>=10`, `jsonschema>=4`, `referencing>=0.35`, `PyYAML>=6` | Distributions directly imported by the staged payload (AST scan): `vibecomfy`, `PIL`, `jsonschema`, `referencing`, `yaml` (lazy in `generation/request.py`). |
| Tested interpreter | CPython 3.12.14; tested versions vibecomfy 2.8.0, Pillow 12.3.0, jsonschema 4.26.0, referencing 0.37.0, PyYAML 6.0.5 | Scratch venv from the local Astrid uv cache; only the declared lower bounds' tested releases were exercised. The `<2.9` upper bound is a declaration, not a proof for untested 2.8.x releases. |
| `pack_api` | `"2.3"` | `astrid/pack_api.py` `VERSION = (2, 3)` at the donor pin. |
| Engine SDK pin (host-owned) | VibeComfy `ebce92abb03a`, ComfyUI `6bfaacc67c21`, H3 motion-context `361624fb406b`, VideoHelperSuite `4ee72c065db2` | Donor `astrid/packs/runpod/pins.json`. The exact revision stays in the engine recipe; the pack declares the compatible range above. The pinned VibeComfy tree object was not present locally; capture used the installed vibecomfy 2.8.0 distribution. |

## File mapping (donor → staged)

| Donor (`astrid/packs/h3_av/`) | Staged |
| --- | --- |
| `pack.yaml` | `pack.yaml` (new id `steerable_motion`, `pack_api`, python requirements, four `default_addons` per plan layout) |
| `shared/request.py`, `request_v2.py`, `spec.py`, `planner.py`, `prepare.py`, `stages.py`, `compile.py`, `compose.py`, `verify.py`, `conform.py`, `take.py`, `managed_assets.py`, `custody_payload.py`, `handoff.py`, `errors.py` | `generation/` (same module names) |
| `shared/contributions.py` | `providers/contributions.py` |
| `shared/generation.py`, `masks.py`, `timing.py`, `static_regions.py`, `engine_facts.py` | `h3/` (same module names) |
| `extensions/vibecomfy.workflows/h3.yaml` | `extensions/vibecomfy.workflows/h3.yaml` (unchanged) |
| `extensions/vibecomfy.workflows/hooks.py` | `extensions/vibecomfy.workflows/hooks.py` (dynamic `_h3_av_pack` loader replaced by pack-root bootstrap + absolute imports; see below) |
| `extensions/points/*` | `extensions/points/*` (point ids derive from pack id: `steerable_motion.provider`, `steerable_motion.library`) |
| `schemas/request.v1.json`, `request.v2.json` | `schemas/` (byte-identical to donor; parity test pins SHA-256) |
| `profiles/native-v1.yaml`, `native-v2.yaml` | `workflows/profiles/` (identity renamed) |
| `workflows/native_v2v_discovery/` | `workflows/native_v2v_discovery/` (identity strings renamed consistently: template id, filename prefix, bundle identity) |
| `docs/**` | `docs/**` (identity renamed; one historical donor URL restored verbatim) |
| `README.md` | `docs/pack-readme.md` (root `README.md` is the legacy file and was not modified) |
| `RECOMMENDATIONS.md` | `docs/recommendations.md` |
| `testkit/README.md`, `testkit/*.json` | `tests/testkit/` (public fixtures published) |

New in EX-1: `docs/provider-example.md` (minimal valid provider contribution),
`docs/extraction-inventory.md` (this file), `tests/test_h3_pack_parity.py`,
`tests/fixtures/parity_goldens.json`, `tests/fixtures/facts.json`,
`tests/pytest.ini` (keeps pytest collection rooted in `tests/` so the legacy
root `__init__.py` is never imported as a package).

## Identity rename (`h3_av` → `steerable_motion`)

Pack id; provider point `steerable_motion.provider` (admission predicate in
`providers/contributions.py`); library point; snapshot provider rows
`steerable_motion.settings`; profiles `steerable_motion.native.v1/.v2`
(`PROFILE` in `generation/request_v2.py`, compiler profile ids);
`steerable_motion.build.v1` commitment namespace; `steerable_motion.testkit_proofs`
fact key; discovery template id `steerable_motion_reference_generation`. No
`h3_av` string remains in staged code, manifests or workflow resources. One
historical donor URL in `docs/continuation-parity.md` retains the donor path
as provenance.

## Partitioned out of the installed payload (not staged)

| Donor file | Reason |
| --- | --- |
| `cli.py` | Imports private `astrid.core.*` (errors, engine facts, generation CLI). EX-1 removes private CLI imports by excluding the harness; the workflow hook is the public entry. |
| `shared/pack_testkit.py` | Developer harness using dynamic imports (`__import__(os.name)`, `spec_from_file_location`). Partitioned from the controller payload; kit fixtures/README published under `tests/testkit/`. |
| `testkit/native_lora.py` | Imports an engine checkout (`comfy.*`, `torch`, `safetensors`) after `sys.path` insertion. Developer harness; partitioned. Its public imports are inventoried here so a later kit owner can re-admit it with literal imports. |
| `workflows/lanpaint_h3_av_generalized/` (5 files) | LanPaint excluded completely: no files, resources, dispatch declarations or graph nodes staged. Also removed the archived-workflow provenance citation in `h3/generation.py` (now cites the pinned VibeComfy schema) and LanPaint wording in `generation/compose.py` comments. A request asking for the retired route fails closed; no substitute render is offered. The next paragraph in `docs/pack-readme.md` records the exclusion. |

Worker/test-only partitioning beyond these files follows the donor split:
pure CPU prepare/compile/compose/verify code ships in `generation/` +
`providers/` + `h3/`; test-only builders stay in `tests/`.

## Hook loader replacement

Donor `hooks.py` loaded its pack via `importlib.util.spec_from_file_location`
under the private name `_h3_av_pack` and dynamic `import_module` calls. The
staged hook adds the pack root (from `__file__`, parents[2]) to `sys.path`
once and uses ordinary absolute imports (`generation.*`, `providers.*`,
`h3.*`). No `importlib` remains in the file. The parity test loads the staged
hook exactly as the host file loader does (standalone file load) and builds a
job end to end under fake facts.

## Legacy root inventory (untouched in EX-1)

`README.md`, `__init__.py`, `SteerableMotion.py`, `LICENSE.txt`, `NOTICE`,
`requirements.txt`, `demo/` (8 JSON workflows + GIFs), `imports/`
(`ComfyUI_Frame_Interpolation`, `ComfyUI_IPAdapter_plus`) are frozen-base
legacy files. EX-1 does not modify them (EX-2 owns the recovery draft;
cutover removal needs owner authority). Consequence, recorded by the
validator run below: importing the whole checkout as one pack still finds 64
import violations, all in those legacy files (`SteerableMotion.py`: 6,
`imports/`: 58). Zero violations are in the staged EX-1 payload.

## Parity proof (local)

`tests/test_h3_pack_parity.py` (25 tests) compares the staged compiler and
hooks against goldens captured from the donor at `6f8d0f18` under frozen
injected-facts shapes (`tests/fixtures/facts.json`: comfy commit, model lock,
custom-node sources). Cases: source-free, mixed references, timed guide
(frame 23), soft keyframes (5, 17), exact chunk stills, exact frame hold,
native masked edit, provider mask claims, native edit restricted by provider
claims, prefix continuation, bridge (39+12+39), insert (offset 51), mask +
continuation refusal (named, before artifacts), hooks plain-image dry run
(request-digest identity), discovery bundle load, point contract + minimal
example validation, admission predicate rename, schema byte-identity,
complete import scan, LanPaint absence. Digests/member hash prefixes are
masked in comparison; request digests compare unmasked. Bridge sources are
ffmpeg-generated equivalents of the donor's numpy pixel fixtures (numpy is
not in the tested interpreter), so bridge parity pins timing, ownership
intervals and graph shape, not donor pixel bytes.

External validator (donor `6f8d0f18` code, complete import scan, no donor
exception) on an installer-shaped stage directory:

- Canonical manifest validation: pass. Layout validation: 0 issues.
- Payload-only copy (legacy root excluded): 0 import violations; install
  compatibility `compatible` (`ok: true`) with the vibecomfy pack selected
  and tested Python versions supplied.
- Full checkout copy: 64 import violations, all in legacy root files above;
  install compatibility fails `import_violation` for that reason only.

## Unresolved claims

- Hosted proof is outstanding: the pack repository has no
  `focused-proof.yml`; nothing here claims hosted CI.
- Install from this checkout root stays blocked by the legacy files above
  until the authorized cutover removes them (EX-2 draft, owner authority).
- Worker execution, EX-3 transport/finish normalization, EX-10 preflight and
  EX-11 installed-author proof are downstream tasks; EX-1 proves CPU
  prepare/compile/dry-run parity only. `after_outputs` composition was not
  exercised against a generated candidate.
- Character Swap / T9 model-root binding is not in the parity cases; the
  fake `bind_model_root` refuses by returning an empty inventory.
- SDK upper bound `<2.9` is declared but only 2.8.0 was exercised; the
  source-checkout validation path (separate from the managed interpreter)
  was not run.
- Test-kit harness code (`pack_testkit.py`, `native_lora.py`) is published
  as fixtures/README only; re-admitting the harness with literal imports is
  later work (EX-12/kit owner).
- `default_addons` names the four plan children (`nkd`, `ramp`, `dials`,
  `context_smashing`); child sources are staged by EX-8/Plan 140, not here.
  A host-only install must explain and skip absent addons.
