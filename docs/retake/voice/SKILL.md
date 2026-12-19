---
name: retake-voice
description: Retake voice workstream.
---

# Retake voice


Voice and [materials](../materials/SKILL.md) can proceed in parallel after
creative alignment. Own the voice gate and record the main words before takes.

## S5 — Voice track

Get the whole performance first, then retime cuts to the words rather than
truncating a line to fit. Listen to the performance and select the voice media
and ranges for each shot in `inputs.voice`; a long recording can be sliced, or
a voice-led continuation can supply the performance. Reference stills and the
work needed to get the voice can happen before this gate. For a V-only shot,
review the selected line over its unchanged picture, then record that selected
audio as the shot's take during S6. Ask the person to approve the voice track
and timing before making final picture takes.

For a creator-supplied or recorded performance, import it with
`astrid media import FILE --project P --json`. Use the timeline skill's
[Open and edit](../../../../timeline/docs/SKILL.md#open-and-edit) `Timeline.open`
and `tl.commit(...)` path to place the whole performance on an audio track;
record each shot's selected media and source-file range with
`timelines shots plan set SHOT --project P --timeline T --set
inputs.voice.media=MEDIA_ID --set inputs.voice.range=START,END` (see the
[shots guide](../../../../timeline/docs/shots/SKILL.md#shot-plans)).

## Off-screen voices, sound cues and the model's own audio

- **Off-screen and non-human lines** (a character with no visible mouth, a pixel
  character, a voice from outside the frame) are V shots. Record them in the same
  voice-first recording as the other lines in that person's voice, slice them,
  and place the slice on the voice track; the picture is made separately.
- **Sound cues** (a squeak, a pop, a door, a whoosh) are listed in the shot plan
  with their time during stage 2 and made in the audio finish. Scratch versions
  are fine for alignment; do not spend generation on them now.
- **Generated takes carry invented sound.** Judge takes on picture (and lip sync
  where it applies), never on their background audio: the audio finish keeps the
  original's background bed and only the clean voices (SAM Audio).

## Making the voice (lessons from the Minkhole recast)

1. **Continue from their real voice (LC).** Start with a real clip of the person speaking. Prompt the exact words to follow. Size the speaking window to the line: output duration = source duration + the line's natural length + a short hold, and nothing more. A window much longer than the line invites filler words. On 02c, a 4.25 s window for a 2 s line produced "…the design of voice in VoDs," before the line. A 2.5 s window gave exactly "tuning workflows by hand" (transcript 0.0–2.48 s). Use the default lead-in mode (`drop`). Read the usable `range` in the take’s `h3/take.json` and run `astrid media trim TAKE --project P --range START,END` to keep just the new performance. Check the voice, mouth and final word. This worked on 01, 04 and 02c. LC extends the real footage, so the filmed lens reflections stay as they were (the 16 Nov take and the 23 Nov rerun of the same continuation both still showed Neo in the lenses). A plan whose method is `LC` plus `R` is not finished after the LC take: run the lens pass on it (see Lenses and other regions).
2. **Make the voice first, as one long recording.** Record all the lines that need his voice together, with the picture as small as possible, then slice the recording. Do not generate a full-size video per line. On the Plan 59 recast this gave four lines in order, with the right words, in one 12 s take at 256×160 (the owner approved how it sounded).
   - **Picture reference:** one still of the speaker, as a `role: reference`, `modality: image` item. It is only there so H3 has a speaker to put the voice on.
   - **Voice reference:** a real clip of the speaker talking (2 to 15 s, here 3.25 s of the film close-up), as a `role: reference`, `modality: video` item with `audio: true` and a `range` on the frame grid (`["1945/24","2023/24"]`).
   - **Prompt:** name the subject and the timbre reference exactly as in the [start-still recipe](../../recipes/start-still-speaker.json), say he speaks in the register you want “with a short pause between lines”, give the lines in script order, and end with “says exactly these lines in order and nothing else … Do not add any other words.”
   - **Size and length:** `output.size` of `[256, 160]` (each side 32–16384 in multiples of 32), and a `duration` that fits the lines plus the pauses. Keep each recording to 15 s or less (the input limits and the tested range of 124 to 362 frames), so split a long script into several recordings, each with the same references. Leave out lines you already have from a real continuation.
   - **Slice:** transcribe the recording to get word timings (`astrid timelines transcripts run MEDIA --project P --placement runpod`, or any speech-to-text with word timestamps), cut each line from its first word to its last word with about 0.15 s either side, and fade 30 to 50 ms at the cuts. The gaps between lines are room tone around −45 dB, not silence, so do not cut on a silence detector. The model may add a stray word at the very start (“the Euro” on 02) and may hold the last word of a line (“one,” ran about 1.1 s on 02b), so listen to every slice.
   - **Check:** all lines present, in order, no extra words, and the voice against the real voice. The owner listens before any picture is generated.

   ```json
   {"version": 2, "duration": 12.0, "output": {"size": [256, 160]}, "settings": {"seed": 42},
    "prompt": "The speaker in <Picture 1> is <Subject 1> (S1). <Audio 1> is the voice-timbre reference for <Subject 1> (S1). He speaks measured and warm, with a short pause between lines, and says exactly these lines in order and nothing else: \"You take the blue pill.\" \"You keep running tools one by one,\" … Do not add any other words.",
    "media": [
      {"id": "speaker", "asset": "sha256:…speaker.png", "role": "reference", "modality": "image"},
      {"id": "voice", "asset": "sha256:…film.mp4", "role": "reference", "modality": "video", "range": ["1945/24", "2023/24"], "audio": true}]}
   ```

   A continuation from real footage also works for a single line (the voice-only continuation produced the line on 02c), but without `output.size` it comes back at the default 1024×576 (a default, not a hard limit), adds the real prefix to the output and takes a take per line, so use the long recording first. Speech quality and timing are still to be judged by ear on each new speaker ([astrid-dev#885](https://github.com/banodoco/astrid-dev/issues/885)).

**Checklist:** S5.1–S5.2; gate S5. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).
