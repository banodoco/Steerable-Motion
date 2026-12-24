---
name: motion
description: Pulse one motion LoRA with a projected envelope, held constant over the clip.
---

# Motion envelope

## Availability

Discover `motion.envelope` through the ordinary pack capability inventory. It is an
**optional** wrapper: its absence does not prevent native H3 jobs. The capability
admits as `unavailable`, because the pinned Kent node is not admitted as a worker
custom-node source and the published example is FL2VA while the selected Ref2VA
route is unproven. Selection must fail the maintained host source-pin check before
graph execution or claim.

The pinned external source and its MIT license are in
[node-source.json](../node-source.json). This pack ships no upstream node code; an
admitted ComfyUI worker carrying the exact revision runs the graph.

## The projected envelope

Kent's node drives a float-bypass LoRA per latent frame from an audio envelope. This
wrapper carries the *published* envelope onto the selected Ref2VA route **without
reanalysing music**: the lowering takes a projected motion signal
(`kick_events_v1`, preset `constant_only`, scalar output) rather than an audio track.

Four things stay distinct instead of blurring into "audio-reactive":

| Concept | Where it lives |
| --- | --- |
| **Static bias** | This envelope: one constant bias applied once over the clip. The same static asset applied twice is refused by name, never double-counted or summed. |
| **Scheduled context** | Steps the host schedules; owned by the Dial pack. |
| **Clip-time velocity mix** | Context Smashing's mixes, driven by clip time, not reference time. |
| **Token-output bypass** | The adapter scales the LoRA contribution by video token group, outside the projected coefficient path. |

The projection identity is `(occurrence, axis, origin, frame map, reducer)` and the
**target owns the reducer**: this envelope keeps `peak` (a Dial keeps `mean`), and no
author names one. `motion_envelope.py` reproduces Kent's published arithmetic --
the `(1, 4, 4, 4, 4)` latent grid, peak pooling, and `base + (peak - base) * env` --
so the CPU contract proves the carry without a live model.

## The first unsupported combination

The published example is FL2VA (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16`).
The selected base is Ref2VA. The first model combination this wrapper **records as
unsupported** is the published FL2VA LoRA on the Ref2VA route; the host already
refuses it (`generation/request_v2.py`). It is recorded explicitly rather than
claimed to work. The extra model the published example pairs with is listed in the
pack's graph `models`, so reconciliation matches declarations against graph pins.
