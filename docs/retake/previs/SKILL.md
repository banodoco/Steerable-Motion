---
name: retake-previs
description: Block and review new Retake beats in the full cut.
---

# Retake previs

Use previs when the story adds beats the source never filmed. Its job is to let
the creator and you agree what the finished scene will look and sound like
before anything is made for the model. It settles geometry, staging, timing and
sound placement; it is not the final look. See the parent's
[stage requirements](../SKILL.md#stage-requirements).

## One world for the scene

Follow the [world authoring guide](../../../../rendering/docs/references/worlds-authoring.md)
to build **one** Three.js world of the real room at real scale: furniture,
practical lights, people, props and their positions. Every new shot is rendered
from this world, including points of view and reflections, so all of them agree
by construction. Do not make a new shot as a separate 2D composite or a
generated image: it will drift from the others (hands swap, sides flip). Use
faceless stand-ins, readable hands and character sprite billboards embedded as
data URIs. Author events in world time and give each beat one continuous camera
move. Fix posture rather than moving furniture to solve a composition. Keep the
world, its sprites and its shot list under version control with the project.

## Staging sheet first

Before placing any camera, write the scene's [staging sheet](staging.md): who
sits where, which hand holds what, the line between the characters and which
side cameras stay on, and what that means on screen for each camera family
(straight, reverse, POV, reflection). Agree it with the creator; it is the
reference every later shot, anchor and take is checked against.

Study the source's aspect ratio, lens feel, angle family, recurring motifs,
grade, grain and lighting direction, and match its cinematography in each new
shot.

Derive reflections and points of view physically: put a camera at the eyes or
lens, aim it at what the person sees, and render the world. A reflection keeps
screen left and right of the matching straight shot from that side; it is not a
flip of the reverse. For review, show the render inside a lens-shaped mask. The
final mirrored, curved composite is made in [materials](../materials/SKILL.md).

## Fidelity budget

| Spend on | Do not spend on (later stages) |
| --- | --- |
| Framing: the subject is in frame and readable | Final look, textures, grade |
| Staging: sides, hands, facing, eyelines, scale | Compositing, mattes, generated frames |
| Timing of each beat and cut | Particle, glow or light effects |
| What is visible: nothing important hidden behind an arm or a prop | Polish of a single shot before the whole sequence works |
| Sound placement: each line and cue on its event | Sound design or mix |

An effect that carries a beat (a shrink, a hole opening) needs only what shows
its timing and direction: a scale-down, a simple pop-in. Ask before going
further, and stop when the creator can tell what happens.

## Checks before every review

Make the world report, for each rendered frame, the camera position and the
screen position of each tracked character and prop (for example a
`window.__probe` object the renderer reads after each frame). Then check by
machine, before the creator sees anything:

- every camera is on the agreed side of the line, except a POV at a character's
  eyes;
- the screen order of characters and props matches the staging sheet;
- each shot's subject is on screen, not occluded and large enough to read;
- the cut has no shot shorter than 3 frames (no pops at the joins);
- every sound cue starts on its event.

Report any failure and fix it; these are not notes for the creator to find.

## Splice into the full cut

The film has one working cut: a single Astrid timeline at the film's frame
rate. Every version of the cut is a commit on that timeline, with a label that
says what changed. Don't create a new timeline per version, and don't build the
cut outside Astrid (an FFmpeg splice has no history, shots, plans or lineage).
Each section is a shot (`add_shot` with its plan) whose media are ranged clips
of the source files. Scratch sound sits inside its shot, or on a parent audio
track when it crosses a cut.

Render previs frames at the cut's frame rate and place them on the working
timeline: use `astrid timelines import-scene` when available, otherwise add the
rendered clip in its shot. Trim footage on exact frame boundaries (floor
ranges to whole milliseconds so a clip never runs past its shot). Render the
timeline with `astrid timelines render` to review it.

Keep scratch sound as separate cues, never as one mixed track: each line and
effect is its own clip placed relative to the shot's events (contact at +3.0 s,
landing at +4.95 s), so re-timing a shot moves its sounds with it. Record the
cue list with the shot.

## Review and hand on

Review the whole film with the creator, not a shot on its own: most notes come
from context. Each pass says what changed and asks one specific question.
Iterate with [story](../story/SKILL.md) until creative alignment. Then record,
for each new shot, its name, world-time range, a frame and its sound cues for
[shots](../shots/SKILL.md), and hand the frame to
[materials](../materials/SKILL.md) as the first reference for its anchor. See
the [playbook](playbook.md) for a practical route. Follow the parent's
[look and report rhythm](../SKILL.md#look-report-get-feedback).
