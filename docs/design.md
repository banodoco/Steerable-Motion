# H3 contribution contract v1

H3 owns request validation, branch encoding, scheduling, noise-mask writes,
composition and exact-delivery verification. Providers contribute inputs to
existing mechanisms. They cannot mutate arbitrary graphs, override ownership,
load packs, or discover the host installation from shared H3 modules.

The existing extension registry exposes `steerable_motion.provider` version 1. A pack puts
one YAML manifest per capability under `extensions/steerable_motion.provider/`. The point
is metadata-only (`effects: none`, no executable `entry`). Its JSON Schema is
`extensions/points/provider.schema.json`. Registry parsing checks structure
without importing provider code. The host supplies admitted manifests and pinned
provenance as `ProviderContribution` values to `providers/contributions.py`; H3
never imports Astrid. The host may resolve a declared pure `admit` reference and
supply its callable separately. A selected unresolved reference fails closed.
The test kit, rather than the schema, measures whether that callable is pure.

`assemble_snapshot` is the single admission authority for one job. It validates
all supplied metadata independently of registry scope shadowing, rejects duplicate
qualified IDs and kinds, checks API versions, and freezes nested mappings and
sequences. Built-in rows come directly from `generation.LIMITS`; there is no
second capability table. The snapshot includes discovery rows, provider identity,
selected contributions, job facts, used requirements, cost, and a canonical SHA256
digest. `as_dict()` returns a detached JSON value, never mutable snapshot storage.
Describe, admission, dry run and compilation must carry this same snapshot;
constructing another snapshot at a later boundary is not permitted.

Sockets have fixed wire signatures:

| Socket | Input → output | Cardinality |
| --- | --- | --- |
| actions | graph → media, curve or data | stack |
| conditioning | CONDITIONING → CONDITIONING | stack |
| model | MODEL → MODEL at a published anchor | ordered chain |
| guider | MODEL, CONDITIONING[] → GUIDER | one per pass |
| sampler_wrap | SAMPLER → SAMPLER | stack |
| loop | GUIDER, SAMPLER, LATENT, SIGMAS, NOISE → LATENT | one per pass |
| media | IMAGE, AUDIO or LATENT → same type | stack; execution reserved for Plan 107 |

A contribution can fill several sockets. `ports` names wire types, `nodes` pins
repository commits and classes, and `parameters_schema` validates selected job
parameters. `clocks` names clip time, frame range, mask time (`frames` or
`latent`), audio time, denoising progress, block depth, reference-media time or
out-of-canvas position, with kept-span and unsampled-span policies. Clock
conversion and socket execution belong to subsequent assembly cards. Metadata
admission does not imply that a new socket is executable or live-tested.

Every row and contribution declares a footprint. Writes use ComfyUI surface names:
`wrapper:<TYPE>/<key>`, `object_patch:<path>`, `patch_replace:<key>`,
`weights:<key>`, `denoise_mask_fn` or `forward_hook:<module>`. Modes are
`exclusive`, `single`, `additive` and `chain`; two overlapping writes require the
same stacking mode, and exclusive or single writes never stack. Scope is `global`
or an explicit branch identity. Global writes overlap every branch. Guider and
loop remain exclusive even if they declare no patch writes. Admission preserves
stable qualified-ID order for stacks; providers must not depend on discovery order.

Footprints also declare requirements, refused features or contributions,
runtime hooks, self-clocking and provided node classes. Dependencies must be
selected; declared requirements must be available. Selection never silently
activates a dependency. Native node requirements retain their existing conditional
rows and enter the job requirement union only when the host's arrangement analysis
reports that condition. Unselected providers contribute no nodes, requirements or
cost. Discovery requirements are not a claim that a graph uses them.

Module or class patches, writes outside managed scratch, HTTP dependencies,
environment or user-folder reads, and provider noise-mask writes are prohibited.
The schema refuses declarations of them; the test kit measures hidden behavior.
A passing metadata admission is not a verified combination receipt. Combinations
remain `untested` until test-kit receipts justify `verified`.

Parent and selected capability-row footprints compose by union and sum. A row
never replaces or refines its parent. Writes and requirements are deduplicated
by identity; a contributor never conflicts with its own writes. Exclusive write
conflicts require distinct contributors. Row refusals, requirements, banned
patches and branch scopes are enforced even when the parent footprint is empty.
The snapshot records the effective footprints used in this admission.

Cost is declared as evaluations per denoising step: a nonnegative scalar or one
value per declared job step. The parent's own cost plus each selected row's cost
is counted once; duplicate selection of a row adds nothing. `footprint.cost_limit`
bounds only the cost declared in that footprint. The optional
`footprint.aggregate_cost_limit` bounds the parent and all selected rows of that
contributor, including when the limit is declared on a selected row. Other
contributors are outside that aggregate scope. Equality is permitted; an excess
names the contributor or row and the limiting field. Missing limits impose none.
There is no invented global ceiling or required budget. Decisions 122 and 126
make these scopes explicit; a real release ceiling remains an RS1b/Lead question.

Action references name admitted ordinary pack-owned preprocessing actions, never
fake lever kinds or another lowering mechanism. Their output enters normal request
bindings. Dangling and unadmitted references fail even during discovery. Data
points carry a pinned asset SHA256 and licence; intent metadata, an intent-named
template and a hand-written skill section are required. Describe may index those
sections but must never generate the editorial skill.

Decision 69 reserves `weights:*` as **declared conservative, key unknown at
admission** for native adapters. It is not an actual Patcher key. It overlaps
every measured `weights:<key>` in either direction and uses the normal mode and
scope compatibility rules. Today's single native adapter remains admitted.
Open CC-14 follow-up: replace this wildcard with measured keys per model when
the pack test kit can supply them. Until then, no invented tensor key is used.

Provider identity must match the qualified ID's pack component. Versions remain
strings, as emitted by the existing registry; no new semantic-version restriction
is imposed. Manifest identities accept the registry's 12 hexadecimal SHA256 prefix
or the full 64 hexadecimal SHA256. The host remains responsible for supplying
admitted provenance: H3 cannot authenticate source bytes from a digest string
alone. `live-tested` capability rows require a run reference and calendar date,
using the same `run_reference` and `date` fields as native rows.

## Job and host workflow integration

The workflow host supplies an explicit `ProviderInputs` value under
`engine.extension_facts['steerable_motion.provider']`; absence means no external providers.
This is a value handoff through the existing engine-facts boundary, not a pack
lookup. The host admits action references and supplies their IDs, available
requirements, selected provider IDs, selected capability kinds and schema-checked
parameter values. A provider's `admit` function receives immutable facts: declared
steps, native feature labels, canvas, pass/branch records, sampling and model
settings, plus provider parameters. No local asset paths are included.

Preparation resolves the job, admits exactly one snapshot, then stores its
`{document, digest}` in `job.contribution_snapshot`, covered by `job_digest`.
Compilation verifies those facts and carries the same snapshot digest, selected
identity/provenance and requirement projection into `compilation.json` and its
compilation digest. The public sealed plan checks that preparation and compilation
name the same snapshot. Reload verifies the stored value without re-running
provider code. A metadata-only preprocessing provider leaves native graphs and
model/node requirements unchanged; socket assembly remains CC-13b's work.

`describe` projects the snapshot's lever rows. An optional
`preprocessing_actions` index advertises admitted ordinary action references with
their provider identity. It contains no fictitious lever or lowering.

**Release note:** prepared-source transport is envelope **version 2**, with a
mandatory `contribution_snapshot` containing the frozen document and digest.
The snapshot API remains **1**. Controller and remote worker must be updated
together. A version 1 envelope is refused with a re-prepare instruction; missing
or altered version 2 snapshot data is refused before compilation. Worker rebuilds
restore the controller's snapshot and do not import or re-admit provider code.
The source conform identity, managed-source digest and existing lineage checks
remain required.

Native models are now admitted as pins, rather than only as filenames.
`generation.select_native_model_pins` is the single pure selection authority for
snapshot preparation and the native builder. It receives the selected job and
host lock values; it performs no I/O or discovery. For the retained captured compatibility path, preparation
reads the existing native bundle with the existing bundle loader and supplies its
already-pinned inventory as data to this same helper. The selected built-in
`steerable_motion.settings` contribution carries those model rows in the one snapshot, using
the emitted graph's existing `name`, `url`, `subdir`, `sha256`, `size_bytes` and
optional `hf_revision` fields. Provider-declared model requirements retain their
schema-validated repository/revision identity. Both are selected-only requirements,
covered by the same snapshot digest. Compilation refuses native lock drift.

The native settings fields also bind `runtime` (the existing worker contract),
`workflow_sources` (relative source names and SHA256 of the native builder/compiler
and any selected captured bundle), and `host_lock_identity`. The latter is a
separate selected-only provenance view keyed by graph-selected model destination,
carrying the host lock repository, revision, path, SHA256, byte size and optional
URL. It never fills in the graph's missing SHA or size: captured continuation
assets retain their original null fields. A selected model absent from the host
lock has null host provenance and continues to admit when still absent; this is
an explicit limit, not proof of its asset bytes. Unused host models are excluded.

Before graph emission, compilation compares these frozen identities with current
host facts and selected source bytes, then reconciles actual graph node references,
used class names, model inventory and worker contract. Captured graphs are checked
again before their snapshot claims are sealed. Refusals name the claimed and actual
values and require preparation again. Remote envelope v2 restores this same snapshot
and applies the same checks without importing or re-admitting providers.

The Character Swap production asset carries size **155110320**, verified from
the pinned Hugging Face resolve response: `x-linked-etag` matches its existing
SHA256 and `x-repo-commit` matches the pinned revision. This completes its managed
model identity. Its executable graph is unchanged; emitted model metadata now
contains the size. The source-validated T9 synthetic override carries its own
validated fixture size. An unbacked structural test digest remains unknown-size;
the production size is never assigned to it.

The independent fixture pack declares its ordinary `fixture.make_palette`
action in its canonical schema-3 `pack.yaml`, with implementation at
`actions/make_palette.py`. The existing host admits its real capability and
executes it in a child process, validates its PNG receipt, and supplies the
admitted action ID and output availability to H3. The PNG enters a normal
reference binding with the same content hash. H3 neither discovers this pack nor
loads its action implementation. The fixture's provider manifest remains
metadata-only and declares no lowering.


Native refusal pairs retain their existing accessors, order, messages and
behaviour. `pair_kind` distinguishes arrangement limits, capability limits and
ordinary request validation from an observed `model_failure`. Shared seed,
reference-set and authored-control checks remain request validation. A
`model_failure` declaration requires observed evidence containing a run reference
and date. Existing Astrid-rule pairs make no model-failure observation claim.

Parameter schemas may use local fragments only. `$ref`, `$dynamicRef`,
`$recursiveRef`, `$schema` and `$id` cannot point outside their document or change
the base to another resource. The validator also uses a registry that cannot
retrieve any resource, so metadata cannot cause network or filesystem resolution
if a different reference keyword reaches the validator.

Selected provider capability-row `conflicts` are enforced admission rules. A
pair contains exactly two distinct, nonempty, printable literal feature labels,
a reason and a fix. The selected feature set includes selected provider IDs,
used kind IDs, their `kind=<id>` labels and explicit immutable job-fact feature
labels. Matching uses exact set membership; it adds no expression or pattern
language. Both labels must be present, and the owning capability row must be
selected. Missing features or an unused row do not trigger its rule. Pair and
provider input order cannot change the refusal; the refusal names both labels
and gives the declared reason and fix. Model-failure pairs still require their
observed evidence. Malformed feature declarations fail closed. Native rule
accessors, evaluation order and messages remain unchanged.

## Exact placed still recipes

CC-8 timeline images can be placed at any delivered frame. The default
`hold: chunk` freezes its H3 1,4,4,4,4 latent chunk, clipping the delivered
hold at the output end. Two stills in one latent chunk are refused; still
images never own audio. The requested, sampled and delivered clocks stay
distinct. The dry run exposes each occurrence, source offset, snapped chunk
and delivered hold. Exact delivery is checked against the composed media,
not inferred from conditioning.

[exact-first-last](recipes/exact-first-last.json) holds frame 0 and the
last delivered chunk (frames 69–71 of the three-second shot).
[exact-mid-shot-still](recipes/exact-mid-shot-still.json) requests frame 37
and holds frames 35–38. The other picture frames and all audio are generated.
These are CPU admission and compilation examples, not evidence of live
model quality. A single-frame hold (`hold: frame`) requires soft timed guide
admission and can produce a small jump. Timed-guide recipes and their
availability are handled by Plan 68 CC-12. Plan 67 CS-8 owns the skill section.

## Placed audiovisual continuations, bridges and inserts

The [captured-path comparison](continuation-parity.md) records the native
prefix port's complete difference list and CPU graph proof, including its
overlap policy and loss of streamed decoding.

The installed `continuation`, `bridge` and `insert` recipes describe timeline placements, not a new job mode. H3's arrangement
selection uses the placed occurrences and their measured coverage. All examples
use bounded media ranges; the uncovered time is generated. Source audio must
cover the native kept video intervals on the prepared 24 fps / 48 kHz clocks.

| Recipe | Native arrangement and graph boundary | Timing contract |
| --- | --- | --- |
| `continuation` | ExistingVideoMaskedContext at frame zero, then AssembleExtension | Prefix at zero, source trim starting at its origin, then a generated suffix; context 39 + 51k frames. |
| `bridge` | MaskedAVBridge and AssembleBridgeAudio | Two kept owners at the output endpoints; one shared 39 + 51k frame context count and a nonempty gap; sampled length 5 + 17k. |
| `insert` | ExistingVideoMaskedContext at a nonzero offset, then AssembleInterior | Positive interior offset on the 51-frame lattice; generated time on both sides; no implicit snapping. |

For example, a 141-frame bridge can keep frames [0, 39) and [102, 141),
generating 63 frames between them. A 141-frame insert can keep [51, 90),
generating on both sides. The existing
`continuation` recipe retains its explicit compatibility flag so existing
callers can still request the three captured cases retained by the Release 17
Lead: silent sources, whole-timeline all-channel audio regeneration without
guides, and a nonzero source-origin offset. Native-only requests use placement
selection; the captured flag is not a new arrangement selector.

The `guided-end` and `soft-keyframe` timed-guide recipes and `role: guide`
capability status are handled by Plan 68 CC-12. Their CPU proof covers admission
and compilation, not live inference or provider availability.

The native arrangement proofs cover CPU graph construction, clock mapping and
exact source restoration in composition using stand-in generated media. A
recipe dry run is evidence of admission and compilation, not live inference,
provider availability, or picture/voice quality. The editorial skill integration
and final trim belong to Plan 67 CS-8.

## The model's own grid and exact delivery

Creator intent is projected once onto the grid the pinned consumers sample.
`h3.masks.project_latent_grid` pools grants by `max` and holds by `min` per
canonical `1,4,4,4,4` latent cell - separately, then combined as
`min(max(grants), min(holds))` - and broadcasts every pooled cell back across its
group, so the kept `mask_temporal_reduce="max"` reducer is an identity and an
unrestricted neighbour inside a four-frame group can never reopen a partial hold.
`broadcast_latent_cells` refuses a raster whose length is not `Tv = 2 + 5k`. The
paired `MiniMaxH3SetAVNoiseMask` receives `Tv` uniform planes at the pinned
16x16-pixels-per-latent-cell grid, and the audio stream keeps one value per
native 40 Hz tick (`Ta = round(24 fps frames * 40 / 24)`), never a resampled
raster.

The joined default - a continuation that also places stills inside its generated
suffix - compiles one `ExistingVideoMaskedContext` plus one backed
`MiniMaxH3CustomKeyframesMasked` writer per still, all on the sampled run's own
clock. Its protected set is the preserved context plus each delivered hold, and a
four-frame hold pools onto exactly the local steps its own frames occupy; because
the sampled origin need not sit on a 17-frame boundary, one hold can straddle two
cells and protects both. The audio stays the context's own mask, including its
eight-tick feather.

The dry run's `reference_view.latent_delivery` states the sampled frames, `Tv`,
`Ta`, every hold and the protected and restricted steps, derived from the same
functions the graph is built from. A compilation whose recorded transport or
anchor disagrees with its own run is refused rather than published. Exact
delivery is checked against the composed media rather than inferred: the
preserved prefix and each still hold are compared with their own source bytes,
and `take_range(lead_in="drop")` is the whole generated suffix. Plan 157's
`tests/test_latent_mask_delivery.py` carries this proof, including its three
named failures: a wrong stream or shape, an altered protected byte and a stale
projection digest.
