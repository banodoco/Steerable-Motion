---
name: retake-takes
description: Retake takes workstream.
---

# Retake takes


Own approval of every changed-shot take in its shot plan. A take answers one
question: does it match what was agreed? Check it against its anchor, the
[staging sheet](../previs/staging.md) (sides, hands, facing, who is visible) and
its words; anything that needs a new story, staging or look decision goes back
to the stage that owns it. Return story changes
to [story](../story/SKILL.md), rather than silently changing the approved cut.

## S6 — Takes

Work in scene order, one shot at a time. First check its planned method. For
`K`, record the unchanged shot in its shot plan and skip the remaining steps:
there is no recipe, voice-slice inspection, dry run, take or take approval.
For a V-only shot, keep the picture unchanged. Inspect the selected audio from
`inputs.voice.media` over the planned picture and timing, then record it as a
take with its selected source range and `covers=["V"]`; no recipe, mask,
generation dry run or GPU is involved. Get explicit take approval and set
`status=approved` in the shot plan. The take may contain a media ID without a
generation ID. For example, use
`timelines shots plan set SHOT --project P --timeline T --add-take
'{"media":"<voice media id>","range":[START,END],"covers":["V"]}'
--set status=approved`. If rejected, leave the shot unapproved
(`status=in_progress` or `take_ready`); `plan list` reports it in
`not_approved` until an approved take is recorded.

For other changed shots, then:

1. Select the actual occurrence and cut, source range, whether the cut can grow,
   and whether a continuation's lead-in belongs in it.
2. Choose the appropriate recipe with the [H3 shot guide](../../SKILL.md). Inspect
   its holes with `astrid generate templates show` and record required values and
   their sources in the shot plan. For redubs, check the resolved prompt before
   continuing: `h3:shot-fixed-audio-redub` takes it from the shot's `line`, while
   the script is stored separately in `voiceover_script`. If that line is only
   a label, use `h3:fixed-audio-redub` and fill `prompt` explicitly from the
   intended script/edit; keep the selected `inputs.voice.media` and
   `inputs.voice.range` as the voice and slice. The guide owns request-building.
3. Inspect mask edges across the shot and listen to the chosen voice slice.
   Check that it fits, including the last word and syllable. Dry-run the filled
   recipe and resolve named refusals before making a take.
4. Inspect the take across the changed region and listen for the exact words,
   voice and sync. Check the final syllable, picture and cut boundaries. Record
   the take and its verified method coverage in the shot plan; keep the shot in
   progress until a take covers every planned method. A combined-method take
   must cover every planned method. A changed-shot take requires the person's
   explicit approval in its shot plan, regardless of feedback cadence. At
   assembly, trim a continuation's lead-in if the
   preceding line already plays, so it is not heard twice.

**Silent reaction from a still.** Feed silence in as the audio; do not rely on the prompt. A prompt such as “no speech; quiet room tone only” on a plain still-reference generation still produced sound (peak −7 dB on 02b). Fixed silent audio in a source-backed edit produced digital silence (−91 dB).

1. Make the source with FFmpeg (no Astrid command exists, and none is needed): loop the still at 24 fps for 60 frames, scale to cover and crop to 1024×576, and keep a silent stereo track of the same length.
   `ffmpeg -loop 1 -framerate 24 -i still.png -f lavfi -i anullsrc=r=48000:cl=stereo -vf "scale=1024:576:force_original_aspect_ratio=increase,crop=1024:576,setsar=1,format=yuv420p" -r 24 -frames:v 60 -af "atrim=end_sample=120000,asetpts=PTS-STARTPTS" -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a aac -b:a 192k out.mp4`
2. Make a silent WAV at least as long as the edit window: `ffmpeg -f lavfi -i anullsrc=r=48000:cl=stereo -t 2.5 -c:a pcm_s16le silence.wav`. Import both with `astrid media import`.
3. Send a v2 source-backed edit. The video is `role: timeline`, `at: {frame: 0}`, with a full-frame video edit from `"1/6"` s (the first four frames are kept) and an audio edit over the same span that guides the silent WAV (`role: reference`, `modality: audio`, `range: [0, "7/3"]`, which must be exactly as long as the span):

```json
{"version": 2, "prompt": "…visible action only…", "duration": 2.5, "settings": {"steps": 8, "seed": 42},
 "media": [
  {"id": "shot", "asset": "sha256:…source.mp4", "role": "timeline", "modality": "video", "at": {"frame": 0}, "range": [0, 2.5],
   "edit": [{"stream": "video", "during": ["1/6", 2.5], "mask": {"full_frame": true}, "action": "generate"},
            {"stream": "audio", "during": ["1/6", 2.5], "guides": ["silence"]}]},
  {"id": "silence", "asset": "sha256:…silence.wav", "role": "reference", "modality": "audio", "range": [0, "7/3"]}]}
```

The compiled plan binds `source-with-fixed-audio.wav`. Two routes do not work: a still on the timeline with an audio edit is refused (“timeline image lowering does not support explicit edits”), and a silent WAV as a plain audio reference only conditions voice timbre and does not force silence. Describe visible action without sound words: “His lips stay gently together. His gaze shifts and he blinks once.” Watch the jaw and measure the result (`ffmpeg -i take.mp4 -af volumedetect -vn -f null -`); digital silence reads −91 dB.

- Snap source ranges to H3’s 24 fps grid. The 02c close-up used `["1945/24","2023/24"]`. If a take’s stream durations prevent reuse as a source, use `astrid media trim` on the usable range first.
- Start with the riskiest method on its best shot. Make one take per approach. Sweep seeds only when asked.
- Dry-run each request to check validity. Judge the picture on the returned take. Claim one machine with a spend cap and deadline. Admit jobs with `--no-wait`, follow their IDs with `astrid tasks show`, fetch each take with `astrid media open --materialize`, then release the machine. For a lossless Matroska/FFV1 take, make a browser viewing copy ([astrid-dev#864](https://github.com/banodoco/astrid-dev/issues/864)).
- Reference images with black letterbox bars baked into the pixels are cleaned before generation: `astrid media crop <media> --project P --remove-bars` (dry run first, see [media crop](../../../../_core/docs/SKILL.md#crop-still-images-and-video)); use the cleaned item as the reference, never the barred original.
- Check every take with `visualize` (region zoom on the changed area, a strip across the shot), against the staging sheet's row for its camera family, and with timed words for speech. The owner judges look, voice and lip sync.
- Plan: read the shot's inputs from its plan (`timelines shots plan show <shot> --project P --timeline T`: references, masks, voice slice), never from memory or another file. Set `status=in_progress` when the pass starts. After checking the take in visualize, record the methods it satisfies: `timelines shots plan set <shot> --project P --timeline T --add-take '{"generation": "<run id>", "media": "<media id>", "note": "...", "covers": ["LC"]}'`. Keep the shot in progress until one take covers every planned method, then set `status=take_ready`.
- When the owner approves a take, run `timelines shots plan set <shot> --project P --timeline T --set status=approved` (and say in a take's `note` which take was approved, if there are several).

**Checklist:** S6.1–S6.2. Inspect and report each shot; get explicit approval
for each changed-shot take in its shot plan. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).
