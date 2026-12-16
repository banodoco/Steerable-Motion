# Continuation: captured active path and native port

Plan 70 CC-7a / R1.4 compares one **Existing Video** extension with the
native prefix lowering. The captured oracle is the byte-preserved
[`NEW - AV Extension.json`](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef/blob/361624fb406b63eb6694442eac6c895fc1533a70/example_workflows/NEW%20-%20AV%20Extension.json),
kept in the Agent repository at
`workflows/seitanism_steerable_motion_extension/source.json`. Its SHA-256 is
`87a85563ab868d4202a3f37f02e30d4749b865bcf8b050f55991a6c980ca9fa4`.
That archive is evidence; the comparison does not import a selectable captured
pack workflow. Deleting the captured pack bundles does not delete this oracle.

The saved active choices are Existing Video, one extension, Keep source audio,
39 context frames and eight audio feather ticks. The comparison imports the
capture with VibeComfy, follows its edges from the final output, and excludes
only previews, disconnected UI controls and the unused generated-start arm.
Linked values win over stale widgets: the scheduler receives **8** steps, not
its displayed 20; the five-second target is **124** frames, not its displayed
362. Bypassed later extensions and the generated-starter branch are not port
differences.

## What stays the same

The test compares every emitted node, class, input value and edge slot after
the seven explicit changes below. Renaming node IDs does not discard fields.
An extra node or input also fails equality. The unchanged sampling chain is:

| Part | Captured and ported contract |
| --- | --- |
| Base weights | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, default weight dtype |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`, `minimax`, default device |
| VAEs | `minimax_h3_video_vae_int8_convrot.safetensors`; `minimax_h3_audio_vae_fp32.safetensors` through `MiniMaxH3AudioVAECompatibility` |
| Model chain | UNET → `ModelAttentionBackend` with `comfy kitchen attention` → Turbo LoRA → `MiniMaxH3SigmaShift` |
| Sampling | `BasicGuider`; `res_multistep`; `simple`; eight steps; denoise 1; video/audio shifts 12/3; seed 123456789; LoRA strength 0.95 for this comparison |
| Conditioning | Authored prompt, `ref_image_size=match`, shared video/audio VAEs; target conditioning to the guider, target latent to context, context latent to the sampler |
| Context | 24 fps, 39 frames for these cases, crop disabled, eight audio feather ticks |
| Final encoding | 24 fps, H.264 MP4, `yuv420p`, CRF 19, metadata disabled, saved output |

The comparison binds the same prompt, base model, steps and seed on both sides.
It does not assert that every public request uses those example values. The
eight-tick feather is retained for **model conditioning**, not applied to the
delivered source audio.

## Listed differences

### D1: Direct context node

Capture node 103 is `MiniMaxH3StartMaskedContext` with
`start_mode=existing_video`. The port calls
`MiniMaxH3ExistingVideoMaskedContext` directly with `insert_frame=0`.
The pinned [wrapper implementation](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef/blob/361624fb406b63eb6694442eac6c895fc1533a70/existing_video_extension.py)
delegates that mode to this node. The same target latent, VAEs, context length,
fps, crop setting and audio feather reach it. A bounded prefix job has no
generated-starter selector or multi-extension controller.

### D2: Requested canvas and measured source

The raw capture loads at source dimensions with no frame cap, validates 24 fps,
crops dimensions to multiples of 32, then uses those source dimensions through
`MiniMaxH3StartCanvasSelector`. Its 0.5-MP `ResolutionSelector` belongs to the
unused generated-start arm; it does not determine the active Existing Video
canvas. The port uses the requested canvas consistently for source decode,
target latent and assembly, and caps the source at its measured frame count.
The comparison uses **512×288**, source origin zero and 24 fps.

The port has no runtime crop, canvas selector or `MiniMaxH3Validate24FPSVideo`
node. Prepared source admission supplies the measured clocks and bounds before
graph construction. This is a graph-contract comparison, not a replacement
for the source-admission tests. The selectable captured pack's later hardcoded
1024×576 loader is not the raw oracle described here.

### D3: Measured source audio

The capture's `MiniMaxH3SourceAudioPolicy` extracts audio from the selected
file's video information in Keep source audio mode and can substitute silence.
Its source-loader audio socket is not the context input. The port binds
`VHS_LoadVideoFFmpeg` audio output 2 directly to context and assembly and
requires source audio covering the complete prepared prefix. No silent
substitution or source-audio regeneration arm is part of this native lowering.
Those other admission cases are outside this parity claim.

### D4: Declared reference bindings

The archived graph has two independent image slots. The captured pack's
[one-image binding](https://github.com/banodoco/astrid-agent/blob/e5816eff10e00a022d4810f5ce6eac03f2f6e407/astrid/packs/h3_av/shared/compile.py)
fed the same image to both. The port binds each declared image once, preserving
order and `<Picture N>` tags; it adds slots for further declared references.
UI image-upload hints are replaced by managed media input bindings.

The test covers one image, two independent images, and three images plus a
speaker clip. The speaker's image and audio outputs remain paired on
`ref_videos.ref_video_0` and `ref_video_audios.ref_video_audio_0`, with
`<Video 1>` and `<Audio 1>` tags. Speaker decoding stays at source dimensions,
24 fps and its declared 48-frame cap. The target uses the requested canvas.

### D5: Native Turbo weights

The capture's LoRA is
`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`; the native Ref2VA
port uses `pika_h3_flex_turbo_8step_hd_ref2va.safetensors`. The comparison names
this weight change explicitly instead of normalizing all model filenames.
The base model, text encoder, VAEs, model-chain order, strength 0.95, shifts,
sampler, scheduler, steps and seed still compare exactly. This existing native
adapter choice means graph parity cannot imply equal generated pictures,
voices or sampler tensors.

### D6: Requested suffix and explicit trimming

The capture supplies a raw extension duration to its `5 + 17k` frame
expression. The port sizes that raw run from the requested generated suffix
plus context and discards spare tail capacity. It retains the captured frame
rule; the test evaluates the captured expression independently of the port's
timing helper.

| Prepared prefix | Requested suffix | Context | Raw extension | Discarded capacity | Delivered total |
| --- | --- | --- | --- | --- | --- |
| 120 | 24 | 39 | 73 | 10 | 144 |
| 39 | 24 | 39 | 73 | 10 | 63 |
| 120 | 72 | 39 | 124 | 13 | 192 |

The port checks the actual raw picture count and selects
`[context, context + requested_suffix)`. It checks coverage of the decoded
32-kHz stereo PCM before trimming that same span; the probe buffer cannot
supply delivered audio samples. There is no implicit padding. Existing guard
tests exercise short/empty audio and incorrect picture counts.

### D7: Overlap policy, loss of streamed decoding and output

The capture's `MiniMaxH3StreamLiveExtensionAVToVHS` retains a **39-frame video
overlap**. The pinned [streaming implementation](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef/blob/361624fb406b63eb6694442eac6c895fc1533a70/h3_streaming_vhs.py)
blends the source tail with the decoded context using weights 1/40 through
39/40, then appends the remaining extension pictures. Its audio assembly
replaces the full corresponding source-audio tail with decoded context PCM;
it is not an audio crossfade. Thus delivered overlap is allowed to change in
the capture.

The port discards decoded context on both streams, trims to the requested
suffix, then passes that suffix and the **complete source prefix** to
`MiniMaxH3AssembleExtension`. This node concatenates without crossfading and
has no preserved-count input. Composition restores and verifies exact source
pixels and PCM after the model-output mux. Model-conditioning feather remains
eight ticks; delivered source audio is never feathered.

There is a **loss of streamed decoding**: the capture streams source chunks
and individual extension decodes into VHS without building the final full
RGB movie. The port uses `VAEDecode`, `VAEDecodeAudio`, coverage/trim nodes and
the assembler, materializing arrays before `VHS_VideoCombine`. Peak memory
and latency are not proved equivalent. One bounded extension is the scope.

The port emits one ordinary `VHS_VideoCombine` output instead of the streaming
node plus `MiniMaxH3FinalizeVHSOutput`. The filename prefix becomes
`steerable_motion/generated`; `trim_to_audio` is false so audio cannot silently shorten
the requested picture range. The unchanged encoding fields are copied from
the captured stream settings in the comparison. The raw capture has
`trim_to_audio=true`; its later selectable pack had already changed that flag.

## CPU proof and limits

`tests/packs/steerable_motion/test_continuation_captured_parity.py` imports the hash-pinned
capture, selects its active dependency graph, applies only D1–D7 and compares
the **whole** resulting graph with the real port builder. It checks all three
rows above and the reference cases, without loading model weights or running
ComfyUI. Negative controls alter a model filename, LoRA strength, steps, seed,
latent edge, VAE edge, audio feather, mux policy and node inventory; each is
rejected by the same equality check.

Existing focused tests cover context/trim edges, reference order and speaker
pairing, emitted-bundle reload, actual decoded-length guards and the
144-frame composition against contrasting stand-in media. The comparison
does not prove live inference quality, memory/latency parity, numerical VAE
or sampler equivalence, or model-output seam quality. Those claims require
their own evidence; no live run is part of this card.
