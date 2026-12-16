---
name: retake-finish
description: Retake finish workstream.
---

# Retake finish


Own the first-pass edit, picture lock with the main words in place, the audio
finish (SAM Audio clean-up and mix), final delivery and close-out. Return story changes to
[story](../story/SKILL.md); reopen affected gates.

## S7 — Edit

**First pass.** Work on the alignment timeline: replace each previs shot as its
material arrives, first with its approved anchor as a still, then with its take,
and render the whole film with its contact sheet after each pass. Keep previs
on a lower track so any shot can fall back to it. When every shot is a take,
tighten timing to the main words, then ask for picture lock.


Assemble the approved takes in the source timeline, preserving its intended
order and cut points unless the creator approves a change. Match the picture
to the project (resolution, frame rate, aspect ratio, colour treatment and
grain); check every join for continuity, including screen direction, eyelines,
lighting, framing and motion. Look at the edited timeline, then inspect the
shot plans:

```sh
"${XDG_DATA_HOME:-$HOME/.local/share}/astrid/run-astrid" timelines shots plan list --project P --timeline T
"${XDG_DATA_HOME:-$HOME/.local/share}/astrid/run-astrid" timelines visualize T --project P --preset overview --shot-plans
```

Resolve every `unplanned`, `invalid` and `not_approved` item before edit lock.
Show the creator the revised cut
and ask for explicit approval of the named revision before edit lock. The S5
voice gate protects making final picture takes; edit lock follows assembly
and protects the sound pass.

**Checklist:** S7.1–S7.4; gate S7. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).

## S8 — Sound

After picture lock, using SAM Audio (see below), make the replacement dialogue intelligible and coherent with
the scene. Route each line to exactly one audible dialogue source:

| Line | Audible dialogue | Mute or remove | Bed |
| --- | --- | --- | --- |
| `V`, including V with a picture-only method such as `R` | The approved selected recording from `inputs.voice.media` and range | S1 guide or temporary voice on this line; embedded take-video audio if picture output is used | Retain the intended scene bed |
| Redub or continuation with a replacement performance | The approved take's audio | S1 guide or temporary voice, superseded S5 recording, and embedded take-video audio when take audio is separate | Retain the intended scene bed |

Before considering SAM Audio, inspect the bundled workflow's
declared inputs with `astrid generate describe FILE --json`, then choose the
original scene audio file yourself. The bundled
[`sam-audio-separation.api.json`](../../workflows/sam-audio-separation.api.json)
workflow has one `LoadAudio` input (`input.wav`) and a text `description` on
`SAMAudioTextSeparator`; it has no take-audio/reference input. To separate a
sound from the original, supply that original audio and a description such as
`man speaking`, following the inspected workflow inputs. Use this only after
a dry run on the creator's own placement:

```sh
"${XDG_DATA_HOME:-$HOME/.local/share}/astrid/run-astrid" generate workflow FILE --placement TARGET --inputs-json INPUTS.json --dry-run --json
```

The workflow saves `audio/sam_residual` (everything except the described
sound) and `audio/sam_target` (the isolated described sound). Use residual as
the scene bed. The target is the isolated sound from the original, for
inspection; it is not the replacement take. For redubs, use the approved
replacement take's own audio as the dialogue and mute the take video's
embedded audio when that audio is placed separately. Record readiness exactly:
blocked,
unreachable, and unresolved-model are distinct outcomes, and retain the
reported issues. In particular, the pinned fixture leaves
`facebook/sam-audio-large` unresolved; do not describe that as ready or claim
a live SAM result. Live proof remains unproven here; see [Plan 56 WS-L](https://github.com/banodoco/astrid-dev/blob/main/plans/56-workflow-setup/tasks.md#L39), the owner-run live separation with target and residual outputs.

Listen for residual speech in the bed, missing or surviving words in the
isolated target, dialogue level, room tone, and audible seams at every edit.
For example, loop a residual bed to the edit duration, then crossfade adjacent
bed segments with FFmpeg and listen across the join:

```sh
ffmpeg -stream_loop -1 -i residual.wav -t DURATION -c:a pcm_s16le bed-loop.wav
ffmpeg -i bed-a.wav -i bed-b.wav -filter_complex "[0:a][1:a]acrossfade=d=0.5:c1=tri:c2=tri[out]" -map "[out]" bed-crossfaded.wav
```

Choose music and sound effects only when they support the scene and are
cleared for use. The generation pack's `Generate Audio` action currently
supports music; its SFX mode is reserved and not implemented. Generate SFX
through a separate pack only if one is installed. Ask for explicit approval
of the named mixed revision at the mix gate before final review.

### Clean the audio with SAM Audio: the original's background, the generated voice

A generated clip carries its own invented background (room tone, hiss, a hint of music), and every clip's differs. The original film has one consistent bed. Keep the original's background, keep only the generated voice, and mix them.

Use SAM Audio through [ethanfel's ComfyUI-SAM-Audio](https://github.com/ethanfel/ComfyUI-SAM-Audio) (MIT). It separates a described sound from a mix and returns two outputs: `target` (the described sound) and `residual` (everything else). Output is mono at 48 kHz, a GPU is strongly recommended, and the checkpoints download into `models/sam_audio` on first use (Meta's repository is gated; the loader falls back to a pinned public mirror of the same checkpoint if access is denied). The default workflow is [sam-audio-separation.api.json](../../workflows/sam-audio-separation.api.json): Load Audio, SAM-Audio Model Loader and SAM-Audio Text Separate, then one Save Audio on each output. Set the audio file and the `description` (a short lowercase phrase such as `man speaking`).

1. **The original's background.** Cut the film's audio for the shot's range (`ffmpeg -ss S -t D -i film.mp4 -vn -ac 2 -ar 48000 bg-src.wav`), run the workflow with `description: man speaking`, and keep the **residual**. That is the background bed. The target is the original voice and is not used. Listen to the residual for leftover speech before you rely on it.
2. **The generated clips.** Extract each clip's audio, run the same workflow with `description: man speaking`, and keep the **target**. That is the clean generated voice. Drop the residual, which is the generated background.
3. **Mix.** Make one continuous bed from the original residual (loop it, with a crossfade of about 0.5 s, to the length of the cut, and match its level to the shot), and place it on its own audio track under every shot. Put each clean voice on the voice track and mute the generated clip's own audio. Convert the mono stems to the cut's channel layout.
4. **Check.** Run `timelines transcripts` on each voice stem (the words must survive the separation), listen across every seam of the bed, and compare levels against the original.

Status: the workflow is built from the node pack's own definitions and its text-separation example, but it has not yet been run on a GPU in this recast, so judge the stems by ear and expect to adjust the description or the number of inference steps (`inference_steps`, default 32).

**Checklist:** S8.1–S8.3; gate S8. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).

## S9 — Final review and delivery

Review the complete named revision from beginning to end in the App. Check
that the picture, dialogue, music and effects work together, that no source
audio is doubled, and that words, levels, cuts and continuity hold through
the ending. If the creator cannot use the App or asks for a render, first run
`timelines list --project P --json` and record the timeline's version V. Then
run `timelines status T --project P --json` and confirm `data.current_head` is
the revision to review (A). If A is the head, render with
`timelines render T --project P --expected-version V --wait --json`. The
expected-version pin fails before admission if the timeline changes; after a
successful render, verify its receipt/provenance names A as
`parent_revision_id` before reporting that it shows A. See the [render guide](../../../../rendering/actions/render/STAGE.md).

If A is older than the current head, there is no direct historical-revision
render command. First inspect existing successful render receipts for T; report
an artifact only if its receipt proves `parent_revision_id` is A. If no such
artifact exists, explain that the requested
historical revision cannot be rendered directly and ask how the creator wants
to proceed. Do not duplicate the timeline: a duplicate cannot provide the
requested exact-A render and would leave an unrelated timeline behind. Do not
substitute the current head. A render is exact only when its receipt confirms
`parent_revision_id` is A.
Ask for explicit approval of
the named final revision (or rendered media ID); silence is not approval.
Record delivery destination and the delivered revision or media ID; agree its
format, aspect ratio, platform, and destination, add captions if wanted, and
archive the approved revision.

**Checklist:** S9.1–S9.4; gate S9. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).

## S10 — Close-out

Record the approved revision A and delivery media ID in the checklist, close
any remaining notes with their outcome, and check in the project document
with `astrid documents checkin WORK`. Read the approved revision's shot plans
with `timelines shots plan list --project P --timeline T --revision-id A`; do
not write shot plans after final approval. They are already stored in A. Run
`timelines status T --project P --json` before and after check-in to confirm
`data.current_head` remains A. Make no timeline commit during close-out:
record approval and delivery in the checklist only. Retain the document
for the next session so work can resume without duplicating the scene
checklist. Record what the skill got wrong and what you fixed, or file an
issue for anything left unresolved.

**Checklist:** S10.1–S10.3. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).
