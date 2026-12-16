# Staging sheet

One source of truth for where things are in a scene. Every previs shot, anchor
and take is checked against it. If a shot disagrees, the shot is wrong, not the
sheet. Copy the template into the scene's project, fill it before placing any
camera, and get the creator's agreement.

## Template

### World facts

| Fact | Value | Previs world |
| --- | --- | --- |
| Character A | where they are, which way they face | position, facing |
| Character B | … | … |
| A's right hand holds | … | side (+z or −z) |
| A's left hand holds | … | side |
| Who reaches, with which hand | … | side |
| The line of action | between whom | axis |
| Cameras stay on | which side of the line, and why (match the source's eyelines) | sign of the axis |
| Things that move, shrink or appear | where they end up and which way they face | position |

### What that means on screen

| Camera family | Examples | Object 1 | Object 2 | Reaching arm | Small character vs object |
| --- | --- | --- | --- | --- | --- |
| Straight, from A's side | singles, inserts, over the shoulder | screen left/right | … | … | … |
| Reflection (seen from A's side) | lens, mirror | same as the straight shot from that side | … | … | … |
| Reverse, from B's side | singles, B's POV | … | … | … | … |

Eyelines: who looks screen left and who screen right. Frontal close-ups face the
camera by design; judge only their background.

## How to check

1. Tag the shot with its camera family.
2. Read the expected row.
3. Previs: the world reports each tracked object's screen position per frame and
   a script fails any mismatch (see [previs checks](SKILL.md#checks-before-every-review)).
4. Anchors, composites and takes: take one frame per shot and answer the same
   columns. Any mismatch is fixed before approval.

## Worked example: Minkhole pill scene

| Fact | Value | Previs world |
| --- | --- | --- |
| The guide | sits facing the protagonist | x = −1.0, faces +x |
| The protagonist | sits facing the guide | x = +1.0, faces −x |
| Guide's right hand | holds the mink (the original red-pill hand) | +z |
| Guide's left hand | holds the pill (the original blue-pill hand) | −z |
| Protagonist reaches with | his right hand, across his body to the mink | his right is −z |
| Cameras stay on | the pill side of the line (z < 0): the source has the protagonist looking screen right and the guide screen left | line = x axis |
| After the shrink | the tiny man is on the +z side of the mink; they face each other | man z > mink z |
| The hole | opens on the floor at the guide's right | (0.12, 0, 0.72) |

| Camera family | Examples | Mink | Pill | His reaching arm | Tiny man vs mink |
| --- | --- | --- | --- | --- | --- |
| His side | palm inserts, over his shoulder, guide singles | left | right | enters bottom right, crosses left | man left |
| Reflection in the guide's glasses | single lens, double lens | left lens | right lens | his right hand on the right | man left |
| Guide's side | protagonist singles, guide's POV | right | left | comes towards camera | man right |

The double-lens shot was first made as a separate 2D composite and came out with
the mink and pill swapped; rendering it from the world fixes that by construction.
