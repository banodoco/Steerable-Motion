# Previs playbook: skip to the end

1. Write the [staging sheet](staging.md) from the source footage and agree it
   with the creator: positions, which hand holds what, the line and the camera
   side.
2. Start from the world template and follow the [world authoring guide](../../../../rendering/docs/references/worlds-authoring.md).
   Recreate the real room at real scale, including furniture and practical
   lights. This one world makes every new shot, POVs and reflections included.
3. Place faceless stand-ins and props at their actual positions. Make hands
   readable. Put character sprites on billboards at previs scale, turning to
   face what they look at; embed each sprite as a data URI so the world carries
   its assets. These are blocking placeholders, not final composites.
4. Put actions and changes on the world clock. Give each beat one continuous
   camera move and match the source's lens, angles, lighting and visual motifs.
   Adjust a stand-in's posture rather than moving the room's furniture.
5. For POVs and reflections put a camera at the eyes or lens and render what is
   actually visible.
6. Render frames at the cut's frame rate with the probe on, run the
   [checks](SKILL.md#checks-before-every-review), and fix every failure.
7. Splice the previs into the full cut on exact frame boundaries, with each
   scratch line and sound as its own cue on its event. Render the entire film
   and inspect its contact sheet with `timelines visualize --view contact`.
8. Review the full cut with the creator: say what changed and ask one question.
   Loop between story and blocking until creative alignment, then pass shot
   names, world-time ranges, frames and sound cues to shot plans and materials.

## Worked example: Minkhole pill scene

The approved previs sequence after the guilt close-up:

| Shot | World time | Camera | Sound cues |
| --- | --- | --- | --- |
| Reach for the blue pill, reflected in both lenses; the guide's line plays over it | lens view | camera at the guide's lenses, shown in lens masks | line at +0.45 s |
| Guilt close-up, the mink looks sad | footage | frontal | squeak after the line |
| "Oh what the hell" | footage | guide single | line on the first frame |
| Lean in, touch and shrink, one shot over his right shoulder, the guide's face in view from the first frame | 4.0–8.7 | his side, push in | touch, hum, pops on the shrink |
| The two on the palm | 8.7–10.2 | his side, locked | landing tap, "what?" |
| The mink's face, then the tiny man's face | 10.2–12.2 | his side, close | — |
| Get out of here | footage | guide single | line at +0.05 s |
| Jump: the guide's POV, his head turning to follow them down into the hole | 14.0–16.0 | POV at the guide's eyes | whooshes, fall |

## What we learned building it

- **Staging needs a sheet, not care.** Across reflections, straight shots and
  POVs the hand holding the mink kept switching until the staging sheet existed
  and every camera was forced to one side of the line.
- **One world, every shot.** The only staging error left after that came from a
  shot made outside the world (a 2D reflection composite).
- **Machine checks before the creator looks.** One-frame pops at the joins, a
  head out of frame at the start of a shot, and characters hidden under an arm
  were all found by the creator. Each is a cheap automatic check.
- **Sound as cues.** Carrying a mixed scratch track forward put the sound out of
  sync after every re-time. Separate cues on events stay aligned.
- **Watch the fidelity budget.** We spent passes on a matted reflection
  composite, implosion particles, heat glow and a hole animation. Each later
  changed or was cut; what the creator needed was framing, staging and timing.
- **Scale and spacing first:** measure the room from the source (chair distance,
  seat height, how far a hand can reach). If an arm looks too long, fix the
  posture (lean the torso from the hips) before moving furniture.
- **Sprites:** one billboard per character, nearest-neighbour filtering, a small
  contact-shadow disc, yaw-only facing, flipped toward what the character looks
  at. Swap textures per beat (front, side, running) and check the agreed size
  relationship in every shot.
- **Cameras:** when the layout changes, re-check every shot. Cameras that sat in
  open space can end up inside furniture or figures. In a POV, make sure the
  character's own arm does not hide the action: turn the head with it.
- **Review in context.** Most notes come from watching the previs inside the
  full cut with scratch voice and sound, not on its own.
