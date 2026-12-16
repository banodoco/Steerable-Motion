---
name: retake-story
description: Retake story workstream.
---

# Retake story


Own the creative alignment gate: script, low-fidelity full cut, scratch voice
and any new-beat previs are reviewed together. Iterate with [previs](../previs/SKILL.md)
until the creator explicitly approves the full cut. Story changes return here,
including changes discovered during later work.

## S1 — Sequencing

Describe the story, intended changes and what must stay exact with the creator.
Work out the script, speakers and what is shown at each moment. Build a cheap
cut on the source timeline with temporary voice and source footage or stills.
Make scratch lines with the system voice (`espeak-ng`), one voice per character
(for example `espeak-ng -v en-us+m3 -s 165 -w line.wav "…"`), and record the
voice and speed for each character in the checklist. A changed line is simply
re-rendered with the same settings, so a script change never waits for a
recording at this stage; the real performance is made in [voice](../voice/SKILL.md).
Keep each scratch line and sound effect as its own clip placed on its event,
not one mixed track, so re-timing a shot keeps them in sync. Trim footage on exact
frame boundaries. Watch and revise the order and timing together; each pass says
what changed and asks one specific question. Ask the creator to approve the
script and full low-fidelity timeline revision including previs before mapping the cut. Record the
S1 decision in the feedback log; keep open choices in the scene questions.

For a low-fidelity cut, use the timeline skill's [Open and edit](../../../../timeline/docs/SKILL.md#open-and-edit) quick start: `Timeline.open(...)` and `tl.commit(...)` add temporary voice and source footage or stills to the source timeline. Use [timeline editing](../../../../timeline/docs/editing/SKILL.md#practical) for edit operations and [visualize](../../../../timeline/docs/visualize/SKILL.md) to inspect the cut.

**Checklist:** S1.1–S1.4; ask explicitly for the S1 gate decision before S2,
even at gates-only cadence. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).
