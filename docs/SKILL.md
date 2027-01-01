---
name: h3-av
description: Design and generate H3 audiovisual shots with placed media, edits and references.
---

# Design an H3 shot

Picture the moment on screen: perhaps a speaker turns toward someone off
camera, or a captured gesture carries into a new beat. Decide what must stay,
what must be generated, and what should steer the result. H3 makes a short
video with sound at 24 fps; set `duration` in seconds. For a whole scene,
start with [Retake](retake/SKILL.md) and its
[scene checklist](retake/checklist.md), which tracks progress and
decisions while the guide explains how to do the work.

## Three families of choices

- **Output:** place material on the timeline to keep its picture and available
  sound. Uncovered time is generated. Open an edit over the time, and optionally
  the region, you want to change. When changing a mouth, consider its sound
  too; listen and check sync.
- **Context:** the prompt and reference media influence generation; they are
  not exact copies. Refer to reference media in the prompt as `<Picture 1>`,
  `<Video 1>`, or `<Audio 1>`, numbered separately by modality in listing
  order. A video reference can include its soundtrack with `audio: true`.
- **Process:** settings select how generation runs. `settings.adapter` selects
  the Character Swap adapter; `settings.turbo`, seed and steps are other
  choices. Consult `astrid generate describe --entry h3` for current support.

Use the source as a ladder: place footage when a gesture or cut must stay; use
it as a reference when its look, motion or sound should influence a new shot.
The same asset can do both. A reference does not promise likeness or performance,
so inspect the take against your intention. A precise bridge that keeps two
placed clips at its endpoints, or a later insert, is not supported in one H3
job. You can generate a separate transition influenced by references and edit
it between the clips, but references do not preserve either endpoint.

## Time, regions and kinds

`at` places media in output time; `during` is an output span; `range` selects
source time. Times are seconds unless explicitly expressed in frames or samples;
negative values count back from the relevant end and `end` names that end.
H3 works on a 24 fps frame grid. Use exact fractions where necessary. A timeline
still holds one or four frames; the remaining time can be generated. The dry
run shows requested intent, effective boundaries and delivered coverage; compare
them and resolve named refusals before submitting. `describe` lists kinds, fields,
limits and availability: use only currently supported combinations. Soft timed
guides are not available yet; use references for whole-shot influence.

| Kind | Where it lives | What it does |
| --- | --- | --- |
| Place | `media` with `role: timeline` | Keeps placed image, video or audio. |
| Edit | `edit` on timeline media | Opens a `stream` and `during`; a video `mask` limits the region. |
| Reference | `media` with `role: reference` | Conditions appearance, motion or sound. |
| Guide | `guides` on an edit | Selects references for that edit. |
| Prompt | `prompt` | Describes the desired shot and spoken words. |
| LoRA | `settings.adapter` | Selects the supported Character Swap adapter. |
| Settings | `settings` | Sets process choices including `seed`, `steps` and `turbo`. |

White in a mask permits video change; black protects. A still mask holds its
shape, while a video mask can follow movement. Build and inspect masks with
`astrid media mask`. Active generated edits must share a seed in one pass;
active generated video edits must also share a reference set. Use separate
sequential passes when these differ. Heed other refusals in the plan. Fixed
replacement audio must match its edit span in length. A generated audio edit
instead creates new sound. See [reference](reference.md) for limits and
operational details.

A mask lands on the model's own cells, not the frames you drew it on: a video
region is pooled over the four-frame latent cell that contains it, so a short
region can protect its neighbours in that cell, and sound keeps one value per
40 Hz tick. The dry run lists the protected and restricted steps; check them
before submitting.

## Choose a recipe

Run `astrid generate templates list` and `astrid generate templates show h3:NAME`
to inspect holes and their sources. These installed JSON recipes are starting
points, not snippets to copy into the skill:

- [source-free](recipes/source-free.json): generate a whole audiovisual shot.
- [references](recipes/references.json): generate with reference media.
- [character-swap](recipes/character-swap.json): use a video performance and
  replacement image with the Character Swap adapter.
- [continuation](recipes/continuation.json): keep a captured prefix and extend it.
- [temporal-edit](recipes/temporal-edit.json), [first-frame-via-still](recipes/first-frame-via-still.json),
  and [regional-mask](recipes/regional-mask.json): bounded examples of edits.
- [start-still-speaker](recipes/start-still-speaker.json) and
  [mouth-mask-speaker](recipes/mouth-mask-speaker.json): speaker-reference examples.
- [fixed-audio-redub](recipes/fixed-audio-redub.json): edit a mouth against a
  supplied audio slice; [shot-fixed-audio-redub](recipes/shot-fixed-audio-redub.json)
  gets the source occurrence, line and selected voice slice from a shot plan.

Recipes are JSON files with a `template` and a v2 `request`; each hole marker
is a whole value, `{"$hole": "name"}`. Fill `--set NAME=JSON` with JSON values,
including quoted strings. There are no implicit defaults or string interpolation.
A recipe path can replace its qualified name. For shot-sourced holes supply
`--from-shot`, `--project` and `--timeline`; select the intended occurrence.
The refusal names a missing hole and its source. Choose the voice slice and
make the mask deliberately; do not infer them from another shot.

Choose the recipe that fits the shot. Use `astrid generate video --entry h3 --template h3:NAME`
with the required fills and `--dry-run`. Supply assets through the entry's
input contract; see
`astrid generate video --entry h3 --help`. Inspect the selected occurrence,
resolved assets, boundaries and warnings. `--write FILE` saves a filled request;
reopen it through normal request admission with the same asset map before
submitting through the same entry without `--dry-run` when ready. A dry run proves admission, not visual or voice quality. H3 inference
requires a qualified RunPod worker; see [compute profiles](../../../../docs/reference/compute-profiles.md).
