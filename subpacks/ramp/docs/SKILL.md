---
name: ramp
description: Steer each MiniMax H3 reference's attention mass through the pinned RAMP nodes and the strict pack-owned adapter.
---

# RAMP reference steering

## Availability

Discover `ramp.strength` through the ordinary pack capability inventory. Its
absence does not prevent native H3 jobs: RAMP is a removable companion of the
`steerable_motion` host and contributes no new H3 lever or socket lowering of its
own. The pinned external source, its MIT license and the engine pins are in
[node-source.json](../node-source.json); the admitted contribution is
`extensions/steerable_motion.provider/strength.yaml`. Only an admitted ComfyUI
worker with the exact pinned source may run the graph; this pack does not install
or activate it on discovery.

The provider advertises the one host operation `reference.strength@1` under the
qualified kind `ramp.strength`, addressing the `image`, `video`, `audio` and
`soundtrack` components. The value is a number in `[0, 1]`, neutral at `1`. RAMP
sets the share of attention each reference receives, for the generated video and
audio and, separately, for the prompt words that name it. The share is applied
exactly by splitting attention into groups of keys and merging them through their
log-sum-exp, so a reference ramps from absent at `0.0` to bit-identical stock at
`1.0`.

## Strict adapter

The pack-owned adapter (`ramp_adapter.py`) is the hook a worker calls once per
sampling pass. It emits exactly one `MODEL → MODEL` node at `before_sample`,
after the stock `ModelAttentionBackend`, and owns the
`optimized_attention_override` surface exclusively. It refuses rather than
approximating:

- a **missing span** — a declared anchor whose reference group the conditioning
  does not carry;
- a **skipped block** — a pass that does not patch every diffusion double block
  of the sequence;
- an **unexpected mask** — a mask not resolved to `(frames, grid)` floats for the
  layout's latent grid;
- a **fallback** — no advertised attention path available, or a silent fall to
  the widened form, which supports `multiplier` only and is never selected for a
  `share` plan;
- a **second apply** — a second Apply RAMP in one active pass.
- a **drifted manifest** — a contribution whose node pin, operation surface or
  `MODEL → MODEL` lowering disagrees with the pack it ships with.

A neutral step (strength, outside strength and binding all `1.0`) skips RAMP and
runs the model's own attention. The adapter reports bounded evidence — the chosen
path, group and column counts, covered keys, blocks and a digest — never a tensor
dump. The wrapper writes `optimized_attention_override` and `patches_replace` for
the duration of a call and restores the previous values, or removes them, on
exit, including on exception.

## Steer a reference

When one reference should dominate and another should barely register, set their
strengths rather than rewriting the prompt. Give the identity reference `0.8`
and a mood board `0.2`; keep every unmentioned reference at the neutral `1`.
`late_strength` blends linearly to the last step, `binding` scales how much the
prompt's words attend to the reference, and `clip_start`/`clip_end` restrict the
window. See [reference-strength](templates/ramp-reference-strength.md).

Use the admitted operation through the ordinary provider path: choose
`ramp.strength` for the shot occurrence and component, set a value in `[0, 1]`
and let the host bind it to the compiled port. Dry-run with H3 and inspect the
resolved rows and the emitted graph before spending. If the operation or its
qualified node is absent, omit the control and use native H3; do not install
anything as part of discovery. An unmatchable layout is refused, not guessed.
