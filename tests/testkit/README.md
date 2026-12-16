# H3 CPU pack test kit (CC-14)

Run from an astrid-agent checkout:

```sh
# Once in a fresh checkout; existing environments are never deleted/reset.
bash scripts/worker-env/h3-engine-deps.sh setup
# Reusable proof command; explicitly selects the existing engine_deps lane.
bash scripts/worker-env/h3-engine-deps.sh run -q -rA
# The same environment/selector accepts additional engine_deps unit/pack tests.
bash scripts/worker-env/h3-engine-deps.sh run tests/packs/steerable_motion/test_pack_testkit.py -q -rA
```

`engine.json` pins the clean ComfyUI source revision, CPU torch/torchvision and
model-import kernel dependencies. ComfyUI matches `runpod/pins.json`; torch
2.10.0 matches the worker's release, with CPU wheels replacing CUDA wheels.
Missing or changed engine dependencies fail the lane; they never skip. Setup
uses public source and package downloads, no model weights, GPUs or credentials.
The lane registry excludes `engine_deps` from the ordinary suite. The `engine
deps` job in `.github/workflows/ci.yml` runs the lane on every push and pull
request with the same setup and run commands, and a hosted
`Proof: tests/packs/steerable_motion/test_pack_testkit.py` trailer invokes them through
Focused proof. The full suite includes real Linux bind
mounts, which use `sudo -n` for mount and cleanup when pytest runs as a regular user.

## Pack adapter

Pass the **same admitted `ContributionSnapshot`** used by the job, plus one explicit
adapter per selected contribution. The kit does no discovery and no re-admission:

```python
from pathlib import Path
from the donor test-kit harness (partitioned from this payload; see docs/extraction-inventory.md) import measure

result = measure(
    snapshot,
    {"my_pack.my_contribution": "/checkout/tests/tiny_adapter.py:build"},
    engine=Path("/checkout.env/comfyui"),
    scratch=Path("/proof/unique-run"),
    receipt=Path("/proof/unique-receipt.json"),
)
assert result["status"] == "verified compiles", result["findings"]
```

The adapter's `build(context)` calls the pack's real node(s), assigns a returned
model to `context.patcher` when needed, and updates `context.conditioning` or
`context.latent`. The context starts with a real `comfy.model_base.MiniMaxH3`
containing a real `MiniMaxH3Model`: one transformer block, width 12, finite
initialized parameters, one video patch and two audio tokens. A real Comfy
`CFGGuider` and Euler sampler run one denoising step with CFG 1. No trained model,
text encoder or VAE is downloaded. Adapters must exercise their real contribution
path; an adapter that substitutes another implementation proves only itself.

The pack gets `context.scratch` for writes and an unserved aiohttp
`context.routes` registry. Import effects are observed too. Each contribution
runs alone in a fresh interpreter before the selected combination runs together.
This prevents one contributor borrowing another's footprint declaration. The
baseline is warmed before observation, and its one real model evaluation is
measured and reported separately. The contributed run uses the same real step;
exact output tensor values are compared against the warmed baseline. Changed
values with an empty write footprint refuse as `output values changed with empty
footprint`, independently of surface enumeration. Cost is **additional** evaluations for this first step;
the kit compares `1 + sum(effective footprint.cost[0])` with actual DiT-core
calls, including direct calls which bypass PyTorch module hooks.

## Measurements and refusals

The receipt records exact surfaces, real model calls, conditioning metadata keys,
registered HTTP routes, output shapes, baseline output equality and runtime-installed hook surfaces.
Persistent patcher wrappers and cloned runtime `model_options` wrappers are both
observed, including `prepare_sampling` and `sampler_sample`. Effective footprints
come from the frozen snapshot, including parent/selected-row union and costs.

Surface spelling follows actual Comfy keys:

- `wrapper:<lowercase WrappersMP value>/<key>`, e.g. `wrapper:sampler_sample/runtime`.
- `object_patch:<dotted model path>`.
- `patch_replace:<category>/<repr(tuple key)>`, e.g. `patch_replace:dit/('double_block', 0)`.
- `weights:<actual state/Patcher key>`; direct in-place tensor changes are measured too.
- `denoise_mask_fn` and `forward_hook:<named module>` (pre-hooks included).

`runtime_hooks` lists the same surface strings for hooks first installed while
the step runs, rather than during adapter construction. Both undeclared effects
and declared-but-unobserved effects refuse the run. `weights:*` never counts as
a measured key: measurement requires exact keys. Legacy unkeyed transformer
patches refuse rather than receiving an invented keyed identity.

Module/class changes under `comfy.ldm.minimax`, and class changes along the
actual model modules’ and patcher’s complete MROs, are refused, including transient
changes in adapter code. Provider writes of `noise_mask`, writes outside scratch,
environment reads from provider execution, and user-home reads are refused with
exact findings. Network connections, listening sockets and child processes are
blocked, including ordinary `os.posix_spawn`, `subprocess.Popen`, `os.fork` and
`os.forkpty` (also used by `pty.fork`; its `os.fork` fallback is blocked too). User-home
enumeration includes omitted-path `os.listdir()` / `os.scandir()` as well as
explicit paths and extended-attribute reads through `listxattr` / `getxattr`.
The kit inventories the running interpreter's `os.supports_fd`,
`os.supports_dir_fd` and `os.supports_follow_symlinks`, path/fd signatures and
C docstrings in `os` and `posix`/`nt`, all `os.path` callables, `shutil.disk_usage`,
and the public `Path` and `DirEntry` surfaces. `FILESYSTEM_DECISIONS` in
`shared/pack_testkit.py` is the one decision table: each qualified member is
**guarded** (directly or through a named dependency) or **allowed** with a reason.
`filesystem_surface()` discovers members independently. The table test requires
exact equality, so a new path/fd API needs an explicit reviewed decision; discovery
never silently classifies a new API as safe. On the proof's Python 3.13 this is
309 members, including aliases. To print every expanded row on your Python:

```sh
"$(pwd).env/venv/bin/python" -c 'from the donor test-kit harness (partitioned from this payload; see docs/extraction-inventory.md) import FILESYSTEM_DECISIONS; import json; print(json.dumps(FILESYSTEM_DECISIONS, indent=2, sort_keys=True))'
```

Direct metadata guards are installed from that table in both `os` and its
`posix`/`nt` module: `stat`/`lstat`/`fstat`, `statvfs`/`fstatvfs`,
`pathconf`/`fpathconf`, `access`, `readlink`, `getxattr`/`listxattr`,
`listdir`/`scandir`, plus `shutil.disk_usage` and `os.path.realpath`. The latter
checks before non-strict path resolution can catch a permission error and return
a path. They bind the native signatures,
retaining supported positional and keyword forms (`path=`, `fd=`, `dir_fd=` and
`follow_symlinks=`). Descriptor checks report the actual inherited target.
`os.path` and `Path` metadata helpers, including enumeration/walk helpers,
delegate to these guards. An API that catches `OSError` still leaves the finding
and cannot receive a success receipt.

Native aliases are derived from each guarded `os` function's identity or native
`__name__`, and every derived table row names its `alias_of` entry. Installation
assigns the same wrapper object to all those spellings, including directory-fd
`open`. Independent alias enumeration and real-engine wrapper-identity tests
fail if a native spelling is absent or gets a different guard. `lseek` is guarded
for `SEEK_END`, `SEEK_DATA` and `SEEK_HOLE`: these return file-size/extent metadata.
Scratch descriptors and ordinary `SEEK_SET`/`SEEK_CUR` positioning remain allowed.

One path classifier uses both lexical and fully resolved HOME and scratch roots.
Resolution retains traversed components and intermediate symlink expansions,
including a path entering HOME and leaving again for scratch. It reports the
first attributable HOME path, even for non-following metadata and link text.
Scratch beneath HOME remains permitted; its necessary parent traversal does not
authorize metadata queries on HOME itself. Relative targets are expanded at each
link's directory without collapsing `..` before traversal. On Linux, one, two
or more leading slashes share the same root. The classifier also compares
captured native `(st_dev, st_ino)` root identities along existing ancestors, so
pre-existing HOME bind aliases and inherited descriptors receive the same
refusal; scratch aliases remain usable, including scratch beneath HOME.

Non-following reads classify the final directory entry without traversing its
referent: `readlink` and `lstat` can inspect a scratch self-link. The final
link text still participates in the HOME policy, preserving existing refusals
for public links naming HOME without traversing their final referents. Unlink and rename
classify the entries they change; `utime(..., follow_symlinks=False)` classifies
the link metadata. These checks precede mutation, including native aliases and
directory-fd forms. Linux `dir_fd=-100` (`AT_FDCWD`) uses the current directory.

Scanned entries preserve every public native member, including `is_junction`,
names, paths and PathLike behavior. All metadata methods check their actual
target before returning even cached/non-following results, including pre-existing
links into HOME and directory-fd scans. The public-surface test compares the
wrapper with the native class on this Python, rather than keeping a second list.
Refusals retain the exact user-folder path and never produce a verified receipt;
imports and reads inside managed scratch remain allowed. Relative symlink targets
are resolved against the link's own location, including directory-fd destinations;
both the destination and target must remain inside scratch.

The table also records non-metadata APIs discovered by the scan: pure string
operations, stream/content I/O, mutations, process/terminal/event descriptors,
and descriptor flags/lifetime/offset operations. Their written reasons retain
the existing audit guards and decision 147's native-I/O boundary. Enumeration is
not a new guarantee for arbitrary descriptor byte I/O, native writers, races or
deliberate observation evasion. Python/OS upgrades must pass the inventory test;
this proof does not qualify another platform.

The API compatibility fixture checks signatures, call forms and stable result
fields. Free block/inode counts and disk usage's used/free counters are explicitly
volatile and checked for native types/relationships, not equality across calls.
A separate real-engine control changes capacity with allocation/truncation
between calls, preserving the original compatibility assertions without retries.

Registered routes are recorded but never served: workers have no HTTP
server in this harness, and a contribution that tries to bind/connect is refused.
Routes registered on a provider’s own `aiohttp.RouteTableDef` are recorded too,
including static resources. The tests include positive registration and a
negative HTTP dependency. Descriptor-relative `os.open` writes resolve against
the directory fd before opening; unresolved descriptors refuse honestly.
Custom openers preserve ordinary `open` / `io.open` behavior, including positional
opener arguments and the stream's original name. Only that exact call's nominal
outer filename audit event is deferred to the callback's actual target; the
callback's ordinary I/O remains observed, and its returned descriptor is checked
before constructing the stream. Inside directory-fd writes therefore work from
an external cwd, while outside writes name the actual target and refuse before
mutation. Native writers inside custom openers retain the native-I/O limitation
below; this is not a new native containment guarantee.
`sqlite3.connect` outside scratch is refused before opening (SQLite URI filenames
are unsupported; `:memory:` is allowed).
Python 3.13 emits no audit event for `os.openpty` or `pty.openpty`; these terminal
pair APIs do not create a child and are not added to the audited event set.

This is a Python observation harness, **not a hostile-code sandbox**. Native-code
I/O (including `safetensors.torch.save_file` / native safetensors writers),
`os.mkfifo` writes, deliberate trace/audit evasion, unexecuted branches, alternate shapes and
long schedules need additional qualification. Library import-time environment
reads can be attributed to the importing adapter: for example `from aiohttp
import web` can refuse for `AIOHTTP_NOSENDFILE`. Pre-importing a library is not
proof of its unexecuted import path. Passing this tiny step makes no
trained-output, numerical-quality, production memory, GPU, installed-provider,
worker-envelope, or full feature-combination claim. A multi-step cost schedule is
only sampled at its first step. Use real pack adapters and representative cases
alongside the mandatory fixtures; don't generalize a receipt beyond its inputs.

## Receipts and source custody

Only passing measurements create a durable receipt file. Receipt paths are
immutable: reuse fails instead of leaving a stale success under a new attempt.
Each receipt binds the snapshot digest (including provider provenance/pins,
selection and job facts), clean engine identity/package pins, adapter bytes,
adapter-directory Python-source digest, observed combination and individual
measurements. Its SHA256 detects accidental content changes. It is evidence,
not an installation signature. The snapshot's capability status is unchanged;
combination status is `verified compiles` in the receipt, otherwise `refused`.
No absent receipt upgrades `untested`, and the kit never writes back to admission.

## Native wildcard follow-up remains explicit

The synthetic tiny weight fixture measures the real key
`diffusion_model.video_patch_proj.weight`; it does **not** justify replacing
native production adapter footprints with that key. Decision 135 B.5 preserves
`weights:*` as conservative admission until actual native per-model keys are
measured. No production adapter tensor file is checked into this repository.

The release model lock identifies these required inputs:

- Pika Flex Ref2VA: `Pika-Labs/Pika-H3-Flex-Turbo-LoRA` at
  `dcacd93a50f714ba1cd61c7ca2cc5f65e9a1ec60`,
  `pika_h3_flex_turbo_8step_hd_ref2va.safetensors`, 3,912,311,400 bytes,
  SHA256 `dfe46d972408d1094053ff1f30c720bf16176ec334962009767ab0fff29e6de2`.
- The remaining native adapters/base configurations must likewise come from
  their frozen model/adapter inventory, not fabricated tensor names.

To close that CC-14 follow-up, supply approved local files matching the frozen
lock, execute the real loader against each supported production model layout,
record accepted Patcher keys and then replace that model's wildcard with those
measured keys through the native footprint owner. Header-only inspection or
this tiny fixture alone cannot assert that real tensors load against production
shapes. This kit makes the missing evidence visible; it does not close that gap.

`character-swap-measured.json` is narrower supporting evidence: the real public
Character Swap adapter pinned in `character-swap-identity.json` contains 416
tensors; Comfy's actual native mapping and ModelPatcher accept 208 exact weight
keys, and applying those patches to meta base tensors preserves every expected
shape. It uses the production topology defaults of the pinned engine. It does
not load a trained base checkpoint or run production inference, and does not
cover Flex Ref2VA or other model layouts. Native admission keeps its conservative
wildcard pending the footprint owner's ruling and the remaining model evidence.
Reproduce this measurement with matching local adapter bytes:

```sh
work_python="$(pwd).env/venv/bin/python"
"$work_python" -m the donor native_lora harness (partitioned from this payload; see docs/extraction-inventory.md) \
  --asset /approved/local/h3_character_swap_pro4500_1000.safetensors \
  --identity astrid/packs/steerable_motion/testkit/character-swap-identity.json \
  --engine "$(pwd).env/comfyui" --output /proof/new-character-swap-measured.json
```
