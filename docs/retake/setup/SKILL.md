---
name: retake-setup
description: Retake setup workstream.
---

# Retake setup


Find the **clean original source plates** in project media and trim the needed
ranges with `astrid media trim`; never rework an already-processed cut. Gather
character and brand references, such as an approved mascot sheet, and record
their media IDs. Verify rights and consent for real people; these are required,
not optional. Record the brief, budget and placement in the single checklist.

## S0 — Start

**Find or make the checklist.** Resolve the project and timeline first: use
`astrid projects list` and
`astrid timelines list --project P`; ask if more than one fits. Then use
`astrid documents list --project P --kind steerable_motion.recast-checklist`. Copy each
`document_id` exactly from the list or show response; do not retype or
reconstruct it. Show the listed documents with `astrid documents show ID
--project P` and reopen the one for this scene; do not create a duplicate. If
show returns `not_found`, list again and check the exact ID before you create
anything. Only if the verified list has no checklist for this scene, copy the
installed `checklist.md` template to a new local file, title it with the scene
name and fill in the project and timeline. Create it once with
`astrid documents create --project P --kind steerable_motion.recast-checklist --file FILE`.
Record the returned document ID in its header: check it out to a separate,
new working path with `astrid documents checkout ID --project P --file WORK`,
edit it, then save with `astrid documents checkin WORK`. Keep the working file
and its adjacent `.astrid.json` sidecar together until check-in succeeds. On a
conflict, preserve that copy, check out the current document to another new
path and reconcile before checking in. At each session start, show the same
document again and use a fresh checkout for changes.

**Bring in the footage.** Import source footage not already in project media
with `astrid media import FILE --project P --json`; record its media ID with
the checklist.

**Record the brief.** At creation, record the creator's brief (exact words,
length, cast, visual requirements and open direction) in the feedback log as
the checklist describes. Check and record permissions
for the source footage and consent for each real person's face and voice,
including any likeness or voice use planned for the recast.

**First report.** Creating the checklist is the first project change. Before
reporting it, attempt a visual inspection of
the current source timeline: load
the [timeline visualization skill](../../../../timeline/docs/visualize/SKILL.md),
run `timelines visualize T --project P --preset overview`, and open the generated
page. Then report the timeline revision and full time range with the constructed
editor link. Ask a specific question about an open choice unless the creator
chose gates-only feedback; in that case, report the change without an S0
question. If visualization fails, state exactly what failed and what could not
be checked; still report the change without implying you visually reviewed the
scene.

**Checklist:** S0.1–S0.8. Then [Look, report, get feedback](../SKILL.md#look-report-get-feedback).
