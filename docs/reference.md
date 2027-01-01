# H3 reference

The [shot guide](SKILL.md) explains the creative choices and names installed
recipes. `astrid generate describe --entry h3` is the current machine-readable
capability and field reference; the public [v2 schema](../schemas/request.v2.json)
and admission checks govern a request. Not every combination in the schema is
lowered by a current route. Dry-run the actual request and resolve its refusals.

Reference conditioning accepts up to nine images, three videos and three audio
clips, twelve inputs total. Selected video and audio clips are 2–15 seconds,
with separate 15-second totals; enabled video soundtracks count toward audio.
References influence the result, so evaluate identity, voice and lip sync.
Character Swap requires a video reference and a replacement image; additional
references are accepted but untested. Its adapter is selected by
`settings.adapter.id` as `character_swap_v1`.

`output.size` dimensions are multiples of 32 from 32 through 16384 (32–16384),
subject to the existing route checks. When `output.size` is omitted, including
for prefix continuation, the canvas is the default 1024×576; it is a default,
not a hard limit. The documented CPU examples at 512×288 and 768×448
compile; accepted sizes and CPU admission do not establish inference quality.

The v2 schema describes possible prefix shapes; it does not by itself grant
continuation eligibility. Structurally, a request with exactly one timeline
item that can be a timeline video may declare `output.lead_in` without
`output.size`, and every other shape that declares an `output` object must
declare `output.size` in it and must not declare `lead_in`; omitting `output`
entirely passes with the default size. Resolved eligibility is stricter and
depends on resolved placement and duration: the single timeline video must
sit at frame zero, span less than the full duration (leaving a nonempty
generated suffix), and carry no generated video edit inside the prefix. A
full-span or shifted single timeline video therefore passes the structural
shape yet fails normalization when it relies on `lead_in` or declares an
`output` object without `size`. When inspection is deferred, normalization
admits the unresolved shape provisionally and, once the ID-2 admission
change (`_pending_output_check`) is merged, the resolved-media recheck in
preparation refuses it if inspection resolves to a non-video modality or a
full-span range. The runtime prefix check in
normalization and preparation stays authoritative; do not treat schema
success alone as eligibility. The retired top-level `continuation` flag and
`output.clip_lead_in` are refused by both the schema and normalization.
Video edits can use full-frame, rectangle or image/video asset masks subject to
the route. White permits change. When several regions need incompatible
references, intervals or seeds, make separate passes. Fixed replacement audio
must have the same duration as its output edit. Check each pass and its sound.

A mask is projected once onto the grid the pinned consumers sample: video
restrictions pool per canonical `1,4,4,4,4` latent cell, the paired setter
receives one uniform plane per cell at 16x16 pixels per latent, and audio keeps
one value per native 40 Hz tick. Pooling is conservative - a restriction on any
frame of a cell caps the whole cell, and a grant never reopens a held cell - so a
short region can protect more than the frames it was drawn on. The dry run's
`reference_view.latent_delivery` lists the sampled frames, latent and tick
counts, the holds and the protected and restricted steps; a recorded transport or
anchor whose length disagrees with its own run is refused rather than published.
Exact delivery is verified against the composed file: the preserved prefix and
each still hold are compared with their own source bytes, and the remaining
frames are the generated output.

The H3 orchestrator prepares, compiles, validates, executes, composes and
verifies a request. Do not submit a second hand-written workflow for it. Resume
an interrupted operation with the same inputs and output directory and
`--resume`; use a new empty output directory for a fresh operation. A dry run
is an admission preview, not evidence of GPU execution, transfer or quality.
See the [pack overview](../README.md), [compute profiles](../../../../docs/reference/compute-profiles.md),
and action-specific stage documentation for operational contracts.

Validation checks bundle and graph structure offline; it does not establish
runtime readiness. The run adapter checks an attested Comfy session and fresh
target schemas before queueing. Input bundle members are hash-checked, and
managed output bytes are checked against their declared digest and size before
composition. Resume observes the admitted task using current Runtime
authorization; it does not resubmit inference after a wait or output-read
failure. A journal alone does not grant revoked access or prove an uncertain
admission. Candidate verification and final publication are separate facts.

The Character Swap adapter is pinned to
`akatz-ai/MiniMax-H3-Character-Swap-LoRA`, revision
`62407e0cc8089c363abd9ce4b0b27662abb237af`, file
`h3_character_swap_pro4500_1000.safetensors`, SHA-256
`4b2a3f420ae804c0aa3422761ff84dbd1bf52eef6900ffab6d2e66df63cb4e79`.
The Ref2VA base and other model assets use the managed worker's model lock.
A pinned asset or CPU compilation is not a claim of live inference quality.
