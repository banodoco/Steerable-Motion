# RAMP subpack (`subpacks/ramp`)

Plan 140 · card **SM-4** · companion of the `steerable_motion` host.

The subpack stages **RAMP — Reference Attention Mass Partitioning** as a
removable companion of the `steerable_motion` host. RAMP sets the share of
attention each MiniMax H3 reference receives, for the generated video and audio
and, separately, for the prompt words that name it. The share is applied exactly
by splitting attention into groups of keys and merging them through their
log-sum-exp, so a reference ramps from absent at `0.0` to bit-identical stock at
`1.0`.

This directory currently carries the **CPU fixture and its focused proof**, not
a worker. Nothing here imports `torch` or `comfy`, so the operation's contract
can be exercised on a plain CPU host.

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
- `tests/test_ramp_paths.py` — the focused proof.
- `NOTICE` — upstream attribution.

## Focused proof

From this directory:

```sh
python -m pytest -q tests/test_ramp_paths.py
```

The proof covers the nine paths the card names: **neutral equivalence**, **four
active anchors**, the **keyed wrapper**, the **broker declaration**,
the **temporary declaration**, **restoration on exception**, a **missing slot**,
the **widened math** (multiplier only), and **same-worker recovery**, plus the
pinned layout helpers.
It is fixture evidence only: no worker, no GPU and no upstream node import, and
it claims no qualified generation. Forced-path cases (the fallback order and the
session cache) are separated from observed hardware behavior, which SM-11 owns.

## Scope

Only RAMP's per-reference strength behavior is reproduced. The Spark-Attn block
path, the patch/container integration and the ComfyUI node registration are
worker concerns that SM-6 and the adapter own; they are deliberately absent
here. Mask handling assumes a mask already resolved to `(frames, grid)` floats —
the upstream 2-D area interpolation is not reproduced, as recorded in the module
docstring.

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
