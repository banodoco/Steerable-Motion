# Context Smashing subpack (`subpacks/context_smashing`)

Plan 140 · cards **SM-15**, **SM-18** · operation `context_smashing.omni_reference_blend`.

The subpack stages one upstream node — the **Omni Reference Blend** — as a
removable companion of the `steerable_motion` host. It blends two complete
MiniMax H3 `ReferenceToVideo` conditioning packages before generation: A's token
layout is kept, B is truncated or zero-padded to A's length, the two mix ratios
are independent, and the reference latent can follow a temporal curve.

SM-15 carried the **CPU fixture and its focused proof**; SM-18 exposes the one
operation on the installed host: a staged contribution with two control
descriptors, a pack-owned adapter and a scoped worker entry. Everything outside
`comfy_nodes/` is dependency-free (no `torch`, no `comfy`), so the contract can be
exercised on a plain CPU host.

## Pins

| Item | Value |
| --- | --- |
| Repository | [`Kentskooking/ComfyUI-MiniMaxH3-Experiment`](https://github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment) |
| Revision | `14cc4824d965f7c900b427b4d2d0241c8e7df58c` |
| Node | `conditioning/reference_blend.py` lines 37–110 (`H3OmniReferenceBlend`) |
| Curve helper | `conditioning/reference_curve.py` (`curve_value`, `temporal_curve_weights`) |
| Frame grouping | ComfyUI `FRAME_PER_TOKEN = (1, 4, 4, 4, 4)` |
| Licence | MIT (see `NOTICE`) |

## Contents

- `omni_blend.py` — dependency-free reproduction of the pinned arithmetic, the
  declared parameter ranges, the input/output contract and the `mix_report`
  surface. `admit_omni_reference_blend()` returns the staged provider's refusal
  verbatim unless the facts `omni_installed.verify_pair` builds describe the
  verified two-handle path, where the refusal is removed;
  `require_independent_handles()` captures the old single-handle refusal.
- `omni_pair.py` — card RS1.4: branch-qualified placement keys
  `(branch, input_id, component)`, per-branch encoder-output identities, the
  ordered A/B pair and the `A, B -> one reducer -> guides` plan SM-16 builds.
  The pair replaces the early prompt/reference combine; it never consumes its
  result. Swapping A/B swaps roles only; repeated media and identical local port
  names stay distinct targets. Duplicate outputs, ambiguous IDs and joined or
  multi-entry inputs are refused. The host adopts the same key: when a job
  declares `branches`, `generation/stages.py` emits one `tag_bindings` and
  `occurrence_bindings` row set per branch, and
  `providers.reference_contract.occurrence_index` keys
  `(branch, input_id, component)`; resolving without a branch is refused as
  ambiguous.
- `omni_installed.py` — SM-18's pack-owned adapter: contribution drift check,
  pair verification (two distinct singleton encoder outputs, nothing discarded),
  resolution of the two saved role descriptors to one pair of ratios, replay
  preview through `providers.reference_contract`, and `capture_report`, which
  confirms an execution (request, attempt, pinned node, ordered A, B identities,
  saved ratios in `mix_report`) and keeps the applied report as the receipt.
- `extensions/steerable_motion.provider/context_smashing.yaml` — the one
  admitted contribution: operation `context_smashing.omni_reference_blend@1`
  (value `{context_mix, reference_latent_mix}`, each in `[0, 1]`, default `0.5`),
  one `conditioning_pair` lowering of the pinned node over branches `omni_a` and
  `omni_b`, and `mix_report` as its one report output.
- `comfy_nodes/` — the scoped worker entry: the pinned `reference_blend.py` and
  `reference_curve.py`, vendored verbatim, registering only
  `H3ExperimentsOmniReferenceBlend`.
- `pack.yaml`, `node-source.json`, `docs/` — manifest, node pin, help, template and
  the author example `docs/examples/omni-reference-blend.json`, which the focused
  proof replays.
- `tests/test_omni_blend.py` — the SM-15 fixture proof.
- `tests/test_installed_blend.py` — SM-18's proof on an isolated flat host.
- `NOTICE` — upstream attribution.

## Focused proof

From the pack root:

```sh
python -m pytest -q subpacks/context_smashing/tests/test_omni_blend.py
python -m pytest -q subpacks/context_smashing/tests/test_installed_blend.py
```

The proof exercises the real pinned math with unequal token counts, independent
context and latent endpoints, the midpoint, A's retained tags, an animated
reference curve, invalid pairs, unmodified inputs and the declared ranges. The installed proof admits the child as the host does, saves both role
descriptors, previews, replays after a reorder and confirms the applied report
through an App-style and a CLI-style caller that must agree; it refuses a missing
source, a stale pair, a drifted report, discarded features and the seven other
upstream contributions, and removes the child from an isolated flat host cleanly.
It is fixture evidence only: it uses no worker, no GPU and no upstream node
import, and it does not claim a qualified generation. The ratios reach the node
through the adapter's `node_inputs`; the host's two-input pair lowering cannot
carry them, so the worker entry makes them optional widgets at the upstream
default and the applied `mix_report` proves the saved values.

## Scope

Only `H3ExperimentsOmniReferenceBlend` is reproduced. Mask Profile, Virtual Head
Start, Timeline Forward Offset, both regional guiders, the masked guider and the
Continuation Sampler are deliberately absent, per
`releases/18/evidence/scoping/steerable-motion-subpacks.md`.

## Contract for RS1

- **Inputs.** Two separately encoded singleton conditioning values A and B, each
  carrying matching image/video reference slots. Audio references, attached
  soundtracks, pre-applied hooks, `control`, guides and gating are refused.
- **Parameters.** `context_mix` and `reference_latent_mix` are independent ratios
  in `[0, 1]`, each initially `0.5`. `curve_start`, `curve_end` ∈ `[0, 1]`,
  `curve_cycles` ∈ `[0, 32]`, `curve_phase` ∈ `[-1, 1]`; the cyclic controls apply
  only to the sine and triangle curves.
- **Output.** One blended conditioning entry: A's token layout, B fitted to A's
  length, A's `minimax_token_tags`, dropped sampling controls, and mixed reference
  latents.
- **Report.** A matching `mix_report` string recording the mix ratios, token
  truncation/padding, tag mismatches, per-reference RMS distances and, for a
  curve, the frame-to-latent-weight mapping.
