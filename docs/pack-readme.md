# H3 audiovisual transformations

This pack turns one small request into a deterministic preparation manifest,
an H3 workflow bundle, a generated candidate, and preservation evidence. The
public request uses `changes.video` and `changes.audio` schedules. The active
H3 pack contract supports source-backed edits, native continuation, reference-guided generation,
and explicit mask assets without creating a second project or task database.

`astrid generate video --entry h3 --dry-run` performs CPU planning only: it normalizes the request,
resolves preparation and compile bindings, and writes `plan.json` under the
operation output directory without submitting a local GPU or RunPod task. The
plan records the resolved spec and bindings, requested and raw timing with trim,
preview data, sampling-pass count, warnings, and ignored fields. Planning supports
one canonical modifying operation (`generate`, `extend`, or `regenerate`) with
preservation constraints. Rectangle regions can be previewed in the plan; the
compiler still requires supported image-mask inputs for regional edits, so a
preview does not make a rectangle executable.

## Character Swap (opt-in native-v2 candidate)

Native-v2 requests may opt into `settings.adapter.id: character_swap_v1`. The route
requires exactly one typed video reference and one typed replacement image, bound
to `<Video 1>` and `<Picture 1>`. Adapter strength defaults to `1.0` and must be
finite in `0..2`. It uses the immutable LoRA
`akatz-ai/MiniMax-H3-Character-Swap-LoRA`, revision
`62407e0cc8089c363abd9ce4b0b27662abb237af`, file
`h3_character_swap_pro4500_1000.safetensors`, SHA-256
`4b2a3f420ae804c0aa3422761ff84dbd1bf52eef6900ffab6d2e66df63cb4e79`.
The Ref2VA base, text encoder, VAEs, and optional Turbo LoRA use immutable
revisions from the RunPod model lock. Workflow bundles carry those pinned URLs
directly so they remain portable without importing Astrid.
The selected base remains Ref2VA (`minimax_h3_ref2va_pruned_int8_convrot.safetensors`);
an explicit different base is rejected rather than rewritten.

The model path is existing attention, Character Swap when selected, optional
Turbo when enabled, then sigma shift and sampler. `settings.turbo.lora` defaults to
`pika_flex_8step` (Ref2VA, strength 1.0); `lightx2v_8step` names the existing
FL2VA LoRA and is refused on the current Ref2VA native routes. Pika Flex style is
baked into the adapter. Defaults are 8 steps, res_multistep/simple, CFG 1, video
shift 12 and audio shift 3. `settings.guidance` and `settings.guidance_scale` are
legacy LoRA strength aliases, not CFG; do not combine them with turbo.strength.
Non-1 CFG is refused. Disabling Turbo removes its loader and model requirement
where supported; continuation currently refuses disabled Turbo. The compilation records
effective settings and only connected model assets. We do not download LoRA
weights as part of request preparation or claim inference quality from this
candidate.

For Character Swap, source-free use needs no timeline media. Source-backed use
accepts one bounded video timeline at frame zero with explicit video edit
permissions, or one frame-zero video prefix with an explicit range shorter than
`duration`, which it continues. The current preparation probes the timeline container for an audio stream; the composer
preserves source audio where it exists and uses generated audio for uncovered
intervals. Explicit audio preservation requires a source audio stream. The
composer applies temporal video permissions, including resolved image masks,
and whole-stream audio intervals. Character Swap accepts full-frame masks or
resolved image-mask assets; rectangle/polygon geometry masks, channel-specific
audio edits, a prefix continuation whose range is omitted or end-relative,
audio-only timelines, and separate timeline audio or image anchors fail before
execution. These are Character Swap limits. Ordinary
source-backed edits admit regional `mask_asset` requests through the native
masked-edit route; ordinary edits cannot regenerate audio and keep source audio.
Runtime raw publication and local candidate verification remain separate from
final managed publication; a passing compile or helper test does not establish that final
publication was accepted.

The request.v2 schema has no `operation` field. It requires `version: 2`, a
non-empty `prompt`, a `media` list, and `settings`; optional fields include
`duration` and `output`. The retired `continuation` field is refused; a
frame-zero video prefix shorter than `duration` is the continuation. For example, a source-free request with one
image reference is:

```json
{
  "version": 2,
  "prompt": "A paper kite drifting over a quiet field.",
  "duration": 5,
  "media": [
    {"id": "look", "asset": "look.png", "role": "reference", "modality": "image"}
  ],
  "settings": {}
}
```

Each asset-map key must exactly equal the corresponding reference's `asset`
value, including its spelling and path. `shared/generation.py` builds one
sampling graph from the existing H3 reference node family. Images are
simultaneous conditioning inputs, not successive segments or implicit
keyframes. `edit` and `continue` still require a source.

The compiler targets the packaged native Seitanism MiniMax H3 AV continuation
graph, the native `H3V2VGranularFractionalDenoise` spatial/temporal mask route
for ordinary source-backed edits, and the opt-in native-v2 Character Swap graph.
The archived LanPaint workflows are not part of this pack. A request that
asks for a retired graph fails closed instead of substituting another render.
Runtime admission and RunPod lifecycle remain Astrid/VibeComfy
responsibilities.

References are an ordered request list. Generation accepts one to nine image
references; a frame-zero prefix continuation uses the same reference builder
slots (up to nine images, three videos and three audio clips, twelve
conditioning files in total); the edit graph accepts none. Excess references fail admission or compilation. There is no
request-level `reference_strategy` or project-specific
workflow selection.

Compilation seals `capabilities.public_generation` into its digest. The
orchestrator derives `generation_intent` from that contract: all supported
routes declare one public video selector (`main-0`, ordinal 0).
The edit route's separate audio is a composition input, not another public
selector. Outputs and the composed candidate are retrieved through Runtime
managed media with size/hash verification before the final receipt is returned.

Generation requires empty video/audio change lists and creates the full AV
timeline. It supports 5..362 requested frames at 24 fps; native H3 lengths round
up to `5 + 17*k`. A 15-second request samples 362 frames, validates raw AV
coverage, and trims to exactly 360 frames and 15 seconds of audio. It does not
silently reduce duration or chain clips. For ordinary source-free generation,
video/audio references, timed keyframes, and source-free masks are not implemented
and fail closed. Character Swap is the separate native-v2 exception for one typed
video and one image reference. The default canvas is 1024×576; `guidance` uses
the Turbo LoRA strength convention. V1 native requests can set
`overrides.turbo_lora`, `sampler`, `scheduler`, `cfg`, `video_shift`, and
`audio_shift`; non-1 CFG and incompatible LoRA variants are refused.

The generated bundle is self-contained and portable. Reference filenames are
managed run inputs; media defaults remain empty to preserve VibeComfy's
emission/reload semantic identity. Submit through `astrid generate video --entry h3` with
`kind="orchestrator"`; do not hand-submit a separate VibeComfy generation.
CPU tests cover structure, bindings, duration and managed transport. Live target
schema/model attestation, GPU memory sufficiency, and visual acceptance remain
to be tested on the target machine.

The bundled continuation workflow pairs are historical source captures. Compile them
through the H3 request path, which emits the selected, compatible LoRA and settings
into a request-specific bundle before execution.
