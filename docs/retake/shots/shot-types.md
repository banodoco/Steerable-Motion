# Retake shot types: from a shot's answers to its method and assets

Every shot is a few answers. Record them in the shot plan, then read the method,
the guidance assets and any splitting off the tables below. The only judgement
left should be taste (camera, performance, look).

## 1. Answer these for every shot

| Answer | Values | Shot-plan field |
| --- | --- | --- |
| Source | `keep` existing footage · `edit` existing footage · `new` picture | `source` |
| Length | seconds; can the cut grow? | `duration`, `can_grow` |
| Camera | locked · move · continuous move across beats | `camera` |
| Beats | the actions inside the shot, in order (e.g. reach, touch, shrink, land) | `beats` |
| Speech | who speaks, and is their mouth visible? | `speaker`, `mouth_visible` |
| Changes | nothing · a region (object, reflection) · a whole new image | `changes` |
| In frame | characters and props present (never neighbours from other shots) | `in_frame` |
| Neighbours | the shots before and after, for continuity | `neighbours` |
| Previs | previs shot name and world-time range, for new picture | `previs` |

## 2. Read off the method

Work down the list; the first rule that fits decides, and rules combine where noted.

1. Nothing changes → **K keep**. No assets.
2. Speech, mouth not visible (off-screen, back to camera, a non-human or pixel
   character) → **V voice-over**. Picture follows its own rule below; the voice
   comes from the voice recording (see [voice](../voice/SKILL.md)).
3. Speech, mouth visible:
   - real footage of the speaker exists and the cut can grow → **LC continuation**;
   - the filmed frames must stay → **LM mouth mask with fixed audio**.
4. A region of existing footage changes (object, reflection, sign) → **R region
   replace**, as its own pass after any LC/LM pass.
5. New picture, one beat → **M still to motion**: one anchor (the first frame).
6. New picture, several beats or a continuous move → **chain**: split at the
   beats (section 4), one anchor per segment, each segment M, joined by cutting on
   action or by continuing from the previous take.
7. Existing footage too short for its words or beat → **E extend** (continuation).
8. POV or reflection → derive the view physically in previs (camera at the eyes
   or lens), make that frame as an anchor, then composite it into the surface (R).

## 3. Assets each method needs

| Method | Picture assets | Sound assets | H3 recipe |
| --- | --- | --- | --- |
| K | none | none | none |
| V | none (picture per its own method) | voice slice | none for the voice |
| LC | the real clip and its range | the line, or the voice slice as fixed audio | `continuation` |
| LM | the real clip, a mouth mask | voice slice (same length as the edit) | `shot-fixed-audio-redub` / `fixed-audio-redub` |
| R | the shot, a region mask, a reference still of the replacement | none | `regional-mask`, `edit-lens-reference` |
| M | one anchor (first frame) | silence or a sound cue only | `first-frame-via-still` |
| Chain | one anchor per segment | cues per segment | `first-frame-via-still`, then `continuation` |
| E | the real clip | the line if it speaks | `continuation` |

Every anchor is made in [materials](../materials/SKILL.md) from the previs frame,
the look plate, the character sheet and the previous anchor.

## 4. Model limits that split shots

Read current limits with `astrid generate describe --entry h3`; the values
below drive the splitting rules:

| Limit | Value | Consequence |
| --- | --- | --- |
| Frame grid | 24 fps | Cut points and ranges on whole frames |
| Reference clips | video/audio 2–15 s each, 15 s totals | Voice references of 2–15 s; one voice recording ≤ 15 s |
| Default canvas | 1024×576 when `output.size` is omitted, continuations included; a default, not a hard limit (each side 32–16384 in multiples of 32) | Without `output.size`, continuations are upscaled/cropped to the project frame |
| Timeline still | 1 or 4 frames; the rest is generated | An anchor is a first frame, not an end frame |
| Endpoints | A bridge that keeps two placed clips at both ends is not supported in one job | You cannot force a segment to end on the next anchor: cut on action at beat changes, or continue from the previous take with the next anchor as a reference |
| References | ≤ 9 images, 3 videos, 3 audio, 12 total | Enough for anchor + look plate + sheet + previous |

Splitting rule: a segment covers one beat and stays inside the length the
recipe handles well (keep segments to a few seconds); start a new segment at
every beat change and wherever a limit is reached. Prefer cutting on action
(the touch, the landing) so the join is invisible.

## 5. Archetypes, with examples from the Minkhole recast

| Archetype | Example | Answers → method → assets |
| --- | --- | --- |
| Keep | The ident and setup shots | keep → K → none |
| Voice-over | Tiny pixel man: "What?" | speech, no human mouth → V → voice slice; picture is its own anchor shot |
| Lip sync on real footage | Guide: "Get out of here! …" over his close-up | speech, mouth visible, frames stay → LM → mask + voice slice, then R for the lenses |
| Continuation | Extending a real reaction to fit a longer line | edit, can grow → LC/E → clip + line |
| Still to motion | Guilt close-up: the mink looks up, then down | new, one beat → M → 1–2 anchors (one per pose if cut between them) |
| Continuous move chain | Reach → touch → shrink → land | new, 4 beats, continuous → chain → 4 anchors, segments cut on the touch and the landing |
| POV / reflection composite | The guide's lenses showing his palm and the two figures | POV → physical previs view → anchor → R composite into both lenses |
| World transition | Into the watercolour world | new, one beat, style change → M → 1 anchor in the world's medium |
