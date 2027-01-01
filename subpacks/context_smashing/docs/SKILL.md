---
name: context_smashing
description: Blend two Omni reference inputs for MiniMax H3 with the one pinned Omni Reference Blend, its two mix controls and a strict pack-owned adapter.
---

# Context Smashing

## Availability

Discover `context_smashing.omni_reference_blend` through the ordinary pack
capability inventory. Its absence does not prevent native H3 jobs: Context
Smashing is a removable companion of the `steerable_motion` host and ships
exactly one operation, one node and one lowering. The pinned external source, its
MIT license and the scoped worker entry are in
[node-source.json](../node-source.json); the admitted contribution is
`extensions/steerable_motion.provider/context_smashing.yaml`. Only an admitted
ComfyUI worker carrying the scoped entry may run the graph; this pack does not
install or activate it on discovery. It registers `H3ExperimentsOmniReferenceBlend`
and nothing else from the upstream pack.

The provider advertises the operation `context_smashing.omni_reference_blend@1`
under the qualified kind of the same name, addressing the `image` and `video`
components. Its value is one object with two independent ratios, each a number
in `[0, 1]` and neutral at `0.5`:

- `context_mix` — `0` keeps input A's context, `1` uses B's, fitted to A's token
  layout (B is truncated or zero-padded, with no semantic alignment);
- `reference_latent_mix` — `0` keeps A's reference latents, `1` uses B's.

## Blend two inputs

The host reduces the job's two Omni branches, `omni_a` (A) and `omni_b` (B), with
one `conditioning_pair` reducer before guides. Each branch is encoded on its own,
so the node receives two separately encoded singleton values, never the joined
handle that fed twice would make the control ineffective. Swapping A and B swaps
roles only: A's layout is kept.

Save the same value on a placement of A and on a placement of B; the pack-owned
adapter (`omni_installed.py`) resolves the pair and refuses:

- **one role only** — a pair needs both descriptors saved;
- **disagreeing roles** — the two saved values differ, so the pair is stale;
- **a moved pair** — either branch's encoder-output identity changed since the
  save, so preview the blend again;
- **a missing source** — a saved placement the compiled route no longer binds;
- **a discarded feature** — reference audio, an attached soundtrack, pre-applied
  hooks, control, guides or gating, which the blend would silently drop;
- **a mismatched pair** — different placements on the two branches, a shared
  value fed to both, or a branch other than `omni_a` and `omni_b`.

An execution is confirmed only from evidence the worker reports: it must name the
previewed request, the current attempt, the pinned node, the ordered A, B input
identities and a `mix_report` whose first line carries the saved ratios. That
report is captured, with its digest, as the receipt. Anything else is refused,
never filled from the preview.

## Not here

Reference curves are out of the first release: the two constant controls only.
No other H3 experiment node ships in this pack.
