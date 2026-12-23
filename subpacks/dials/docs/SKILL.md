---
name: dials
description: Choose a pinned, optional beta Dials steering intent for MiniMax H3 and identify its admission boundary.
---

# Dials for H3

Option A2 ships a typed loader contract and class source; it is not a provisioned runnable provider. Do not select or claim a Dials job until the installed source, library assets, node schema and measured footprint are admitted. Installing H3 alone does not require Dials. The standalone node source is [Matlow's ComfyUI-Dials](https://github.com/matlowai/ComfyUI-Dials/tree/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c). See [node-source.json](../node-source.json) and the [pinned source inventory](../source-contract.json). This package contains no upstream node code or dial weights.

## Make Dial

Choose Make Dial when the steering direction itself is missing. Compare matched prompt pairs (A and B differ in one quality), pictures, or clips. Negative strength aims toward A; positive aims toward B. Use different subjects to avoid teaching the dial one subject rather than a quality. The video variant uses visual samples, not the clip's audio.

The pinned Make nodes return a wired DIAL. A nonempty name also triggers a write under a ComfyUI LoRA directory, not an Astrid-managed output by itself. Keep that path disabled unless an admitted managed asset output exists. Do not use the info editor on workers. No trained-model, encoder, or asset-output claim is made by this source stage. See [Make nodes](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/nodes.py#L199-L381) and [save_dial](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/core.py#L280-L310).

## Dial library

Choose a dial by admitted asset identity, never an arbitrary model-folder filename. Read the asset's own `dial_info` v2: its description, two end labels, separate useful and overcook strengths for each side, evidence and kind. Missing strength means unknown, not zero or a measured default. Start with a useful value for the relevant side and pipeline if evidence supports it; overcook is a warning, not a target. A dial tensor hash is not a full asset hash: upstream metadata edits preserve the tensor hash, so asset pinning must bind the full bytes and metadata. A content-only pack contributes entries at `steerable_motion.library`: each entry declares `asset` relative to its own pack, full-file `sha256`, `license`, and `metadata` with `asset_type: DIAL` and the asset's `dial_info` v2. Select by `dial_asset: {contribution: <qualified library contribution>, entry: <entry ID>}`. CS-17 validates and freezes the exact admitted member; never put a filename in the selection. The provider does not include dial weights.

The node code is AGPL-3.0; upstream explicitly licenses dial weight files separately under the MiniMax H3 Community License Agreement. Review the asset's own terms; this package ships no dial weights. See [info validation](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/core.py#L359-L479) and [upstream licensing](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/README.md#L299-L309).

## Dial Rack

Choose the rack to change a generated quality softly, not to promise exact pixels, exact motion, dialogue, or timing. Distinguish the clocks: a step envelope is denoising progress; a time curve uses clip time (keyframes or an admitted audio curve); blocks use transformer depth. A hold protects a post-refiner direction; it is not H3's time map. The Hold Map node is not exposed.

Constant pre-refiner rows add a bias patch. Constant post-refiner rows wrap the model. Envelopes add sampler and runtime wrappers; block profiles chain block patches. Time curves use the sampled latent's own clock and can require extra model evaluations on early steps. The exact writes, active curve groups and runtime hooks must be measured for the admitted case, not inferred from a generic footprint.

Do not combine a hold with step envelopes or time curves; a time-curve row cannot also carry an envelope or block profile. Pre-refiner dials cannot take a hold, step envelope, block profile or time curve. Refuse per-branch scope, and refuse a time curve under a loop with its own arrangement. An audio-driven curve needs an admitted audio input. See [rack source](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/nodes.py#L105-L175), [envelopes](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/envelopes.py#L156-L196), [blocks](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/blocks.py#L87-L117) and [time curves](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/dials/timecurve.py#L137-L246).

## Provider identity and worker boundary

The standalone source declares five original nodes and six rack-family nodes. The rack family is conditional: if a loadable MAINodes copy is present, MAINodes owns those class IDs, routes and UI. Even a standalone-only installation may fail to import the rack. Check actual provider identity and receipts; class-name equality is not enough. Refuse a rack job when the real provider lacks its receipt. [ownership.py](https://github.com/matlowai/ComfyUI-Dials/blob/a0a8a8f6ebe3f2b78904a6a106501f1bfdcb3a0c/ownership.py) determines loadability from source and loader settings, not the folder name alone.

The rack imports a route installer. The complete declared inventory is in source-contract.json; workers must not serve these routes or write dial info. These are admission requirements, not claims that the current source stage enforces them. The generic library and asset-binding seams (CS-16/17) supply a verified managed engine-input basename to `AstridDialsLoadAdmittedDial.file`. Its `dial:DIAL` output binds to `dials.dial_0`, with rack row `input: dial_0`. The contract uses one fixed global unit-strength row and an optional explicit audio occurrence (not a time-curve execution claim). The loader reads only the staged member, checks one supported finite floating vector and explicit MiniMax H3 metadata, and writes nothing. The immutable loader source is `node-source.json`'s loader_source; the separately pinned upstream rack is unchanged. No approved worker provisioning exists yet: selected requests must fail the host source-pin check. Attached-server library-byte delivery remains unsupported.

See the [shot-steering intent template](templates/steer-a-shot-with-a-dial.md).
