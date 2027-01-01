# RAMP subpack (`subpacks/ramp`)

Plan 140 · cards **SM-4** (CPU fixture) and **SM-6** (strict pack and pinned
adapter) · companion of the `steerable_motion` host.

The subpack stages **RAMP — Reference Attention Mass Partitioning** as a
removable companion of the `steerable_motion` host. RAMP sets the share of
attention each MiniMax H3 reference receives, for the generated video and audio
and, separately, for the prompt words that name it. The share is applied exactly
by splitting attention into groups of keys and merging them through their
log-sum-exp, so a reference ramps from absent at `0.0` to bit-identical stock at
`1.0`.

This directory carries the **CPU fixture and its focused proof** (`ramp_paths.py`,
`tests/test_ramp_paths.py`) and the **strict pack and adapter** (`pack.yaml`,
`extensions/steerable_motion.provider/strength.yaml`, `ramp_adapter.py`,
`docs/`, `node-source.json`). Nothing here imports `torch` or `comfy`, so the
operation's contract can be exercised on a plain CPU host.

## Pins

| Item | Value |
| --- | --- |
| Repository | [`WASasquatch/ramp-comfyui`](https://github.com/WASasquatch/ramp-comfyui) |
| Revision | `bdb2ecc7779f5d8cd84736ec48c122331fd02189` |
| Files | `anchors.py` (layout, bias, mass-partitioning merge, path fallback, widened form), `nodes.py` (`AnchorAttention` wrapper state) |
| Engine | ComfyUI `6bfaacc67c2103481e5f0c84d75257cd0581d86a`, comfy-kitchen `0.2.35`, comfy-aimdo `0.5.5` |
| Frame grouping | ComfyUI `FRAME_PER_TOKEN = (1, 4, 4, 4, 4)` |
| Licence | MIT (see `NOTICE`) |

## Contents

- `ramp_paths.py` — dependency-free reproduction of the pinned decisions that
  determine an anchor's effect: the packed-layout lookup (`reference_groups`),
  the strength/neutrality rules (`anchor_strength`, `is_neutral`), the
  mass-partitioning merge (`merge_weights`), the per-query/per-key bias
  (`build_bias`), the rows RAMP reads off the layout (`anchor_rows`), the
  attention-path fallback with its session cache (`attention_paths`,
  `run_paths`, `DISABLED`), the widened fallback arithmetic (`widened_bias`) and
  the wrapper's one declaration through the host broker
  (`AnchorAttention.wrapper`).
- `tests/test_ramp_paths.py` — the CPU fixture proof.
- `ramp_adapter.py` — the strict pack-owned adapter (SM-6).
- `pack.yaml` — the pack manifest; depends on `steerable_motion`.
- `extensions/steerable_motion.provider/strength.yaml` — the admitted
  contribution: the one host operation `reference.strength@1` under the
  qualified kind `ramp.strength`, the one canonical `attention` resource
  (`optimized_attention_override`) declared through the host broker's `share`
  verb, and one `MODEL → MODEL` lowering at `before_sample`.
- `node-source.json` — the independent node pin.
- `docs/SKILL.md` — the skill; `docs/templates/ramp-reference-strength.md` — the
  example.
- `tests/test_ramp_adapter.py` — the adapter proof.
- `NOTICE` — upstream attribution.

## Focused proof

From this directory:

```sh
python -m pytest -q tests/test_ramp_adapter.py tests/test_ramp_paths.py
```

`tests/test_ramp_paths.py` covers the nine paths SM-4 names: **neutral
equivalence**, **four active anchors**, the **keyed wrapper**, the broker
**declaration**, **restoration on exception**, a **missing slot**, the **widened
math** (multiplier only), and **same-worker recovery**, plus the pinned layout
helpers. RAMP writes nothing raw: the `optimized_attention_override` wrapper and
the `patch_replace:dit/double_block` replacement are retired, and the wrapper
declares one `share` on the canonical attention resource through the host broker
instead.

`tests/test_ramp_adapter.py` exercises the strict adapter against the real
pinned upstream math and the real node pin, through the host's own admission:
the manifest matches its independent pin and declares the canonical attention
resource, the contribution admits as metadata only, a **second share** on the
same rows is refused, and the pass enforces **expected groups**, **paths** and
**coverage**. Negative calls cover a **missing span**, an **unexpected mask**, a
**fallback**, a silent **`share`-to-`multiplier`** fallback, a **raw override
write**, a **block-replacement chain**, a **missing broker declaration** and a
**second apply** in one active pass.

Both are fixture evidence only: no worker, no GPU and no upstream node import,
and they claim no qualified generation. Forced-path cases (the fallback order and
the session cache) are separated from observed hardware behavior, which SM-11
owns.

## Scope

`ramp_paths.py` reproduces only RAMP's per-reference strength behavior. RAMP
patches no block and replaces no container — its one claim on the host is the
broker declaration above — so the host's Spark-Attn block path, the
patch/container integration and the ComfyUI node registration are worker
concerns, deliberately absent from the fixture. Mask handling assumes a mask
already resolved to `(frames, grid)` floats — the upstream 2-D area
interpolation is not reproduced, as recorded in the module docstring.

## Strict pack and adapter (SM-6)

`pack.yaml` installs RAMP as a removable companion that depends on
`steerable_motion`; it installs nothing on discovery. The contribution
`extensions/steerable_motion.provider/strength.yaml` publishes the one host
operation `reference.strength@1` under the qualified kind `ramp.strength`,
addresses the `image`, `video`, `audio` and `soundtrack` components, and declares
RAMP's one `ramp.share` term on the host's canonical `attention` resource — the
surface the host's own grammar spells `optimized_attention_override` — for the
broker to compose. `node-source.json` pins the node
independently of the manifest, and the adapter refuses a contribution whose node
pin, operation surface or `MODEL → MODEL` lowering disagrees with it.

`ramp_adapter.py` is the pack-owned hook a worker calls once per sampling pass.
It refuses rather than approximating: a **missing span** (a declared anchor whose
reference group the conditioning does not carry), an **unexpected mask** (a mask
not resolved to `(frames, grid)`), a **fallback** (no advertised attention path,
or a silent fall to the widened form, which is `multiplier`-only), a **raw or
missing declaration** (a contribution that re-adds the retired
`optimized_attention_override` wrapper or the `patch_replace:dit/double_block`
chain, or that declares no `share` on the canonical attention resource), and a
**second apply** in one active pass. It reports bounded evidence — the chosen
path, group and column counts, covered keys and a digest — never a tensor dump.

## Contract for SM-6 and RS1

- **Inputs.** Per reference, its prompt tag (`<Picture i>`, `<Video k>`,
  `<Audio j>`), `strength`, `late_strength`, `binding`, `body`
  (`latent`/`vision`/`both`), `clip_start`/`clip_end`, `outside_strength` and an
  optional `mask`. Apply options `scale` (`share`/`multiplier`) and `full_at`.
- **Neutrality.** A step with `strength`, `outside_strength` and `binding` all at
  `1.0` skips RAMP and runs the model's own attention.
- **Refusals.** A conditioning whose reference rows do not match its references
  raises `AnchorLayoutError` and the anchor is skipped, not guessed; an anchor
  whose tag is not attached is skipped with a warning; the widened fallback
  supports `multiplier` only.
- **Declaration.** The wrapper declares its terms through the broker object the
  host publishes on `transformer_options['attention_broker']`, for the duration
  of the call only. It names the rows of each reference (`anchor_rows`, from
  RAMP's own reading of the packed layout), compiles its own curve into the
  term's `amount`, and writes nothing raw: with no broker on that slot it
  refuses with `AnchorBrokerError` and one remedy rather than reinstalling the
  override. A second Apply RAMP merges its references into the first, so the
  merged wrapper still declares one term per gain — never two competing shares.
  `scale` picks the host's verb (`share` fixes the mass below 1, `multiplier` is
  the additive `pull`), and the host never learns `full_at`, a RAMP scale name or
  a token count.
