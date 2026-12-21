---
name: nkd
description: Prepare ordinary audio guides through the independently pinned NKD Event Curve node.
---

# NKD Event Curve steering

## Availability

Discover `nkd.media_curve` through the ordinary pack action inventory. Its absence does not prevent native H3 jobs. The companion provides no new H3 lever or socket lowering. The pinned external source and GPL-3.0 license are in [node-source.json](../node-source.json). Only an admitted ComfyUI worker with the exact source may run the graph; this pack does not install or activate it on discovery.

The action takes `mode` (P, F, M, B, U or W), `length` in seconds, optional `fps` (24 by default), `offset` and `strength`, and exactly one managed file input: `points` (JSON normalized [x,y] pairs with optional corner boolean), `from_audio` (loudness) or `from_video` (motion). Length must fit the frame grid. The upstream offset is in cycles and is ignored for custom or source-derived curves; it is not H3's denoising phase.

Invoke the action through the ordinary Runtime/SDK action path with a child-delegation policy admitting the exact `vibecomfy.run` capability digest on its selected CPU ComfyUI target and enough bounded derived-file capacity for the authored bundle and media archive. An existing admitted loopback CPU endpoint can be passed as `comfy_url`. No GPU model is loaded by the graph. The action settles `curve.wav` and `curve.provenance.json`; the former is a regular managed audio asset. The generic action route is used rather than adding an NKD-specific core CLI command.

Use the WAV at frame 0 as an ordinary `role: guide`, `modality: audio` item; choose a denoising `phase` on that H3 request, independently of curve offset. The cue can bias timing but does not guarantee words, onset or exactness. See [the example](templates/nkd-availability.md).

## Give an action a rhythm

When a prompt gets the right gesture but at the wrong moment, draw the beat
rather than adding more adjectives. For a six-second shot of someone listening,
speaking and listening again, keep the curve low over the first and last two
seconds, and make it active in the middle. For a chase, draw the acceleration,
pause and next burst. The curve is an influence, not an audio track to preserve.

Use [curve-guided-action](recipes/curve-guided-action.json) via
`astrid generate templates show nkd:curve-guided-action`.
Prepare a WAV of the output duration using the admitted action above; if the
action or its qualified node is absent, obtain an independently prepared cue or
omit it and use native timed prompts. Do not install anything as part of recipe
discovery. With a shot plan, tag the managed WAV as layout at output frame zero;
without a shot plan fill the cue hole directly. Dry-run with H3; inspect the
resolved guide, phase and graph before spending. The recipe uses a five-step
stock grid with an early phase window. If that grid cannot express a requested
phase, use the named supported grid or remove the phase, not an approximate
silently shifted interval. The curve offset is not the denoising phase.

Combine this guide with a reference when identity or voice matters, and an
exact still when the first picture must match. A guide occupies no reference
tag slot, and its sound is not copied into the delivered audio. Only the placed
material is exact, subject to delivery verification; the curve and prompt can
still miss the intended onset or movement. Check the actual take against the
beat.
