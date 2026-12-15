# Legacy recovery guide — Steerable Motion ComfyUI nodes (draft)

> **Draft — proposed, not yet published.** This guide is prepared for a later
> repository transition. It does not claim that a default-branch cutover to an
> Astrid pack, a `legacy/comfyui` branch, or any release tag has already
> happened or already exists. Successor-facing branch, tag and cutover text
> below is marked **proposed** throughout. The checkout this draft was
> prepared in is frozen at the original ComfyUI commit and still contains
> the ComfyUI nodes.

## Frozen original

- Original commit: `1b18a647f70528076156d6b9867d4684bab0e148`
- [Frozen ComfyUI source](https://github.com/banodoco/Steerable-Motion/tree/1b18a647f70528076156d6b9867d4684bab0e148)
- [Original README at the frozen commit](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/README.md)
- [Frozen requirements](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/requirements.txt)
- [Frozen license](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/LICENSE.txt)
  · [Frozen notices](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/NOTICE)
  · [All original demos at the frozen commit](https://github.com/banodoco/Steerable-Motion/tree/1b18a647f70528076156d6b9867d4684bab0e148/demo)

Every legacy link in this guide and in the draft README opening uses that
exact commit. Older links that follow `main` may lead to the Astrid version
after the proposed cutover, so do not use them to recover the ComfyUI nodes.

## Manager warning and backup

> **ComfyUI Manager warning (proposed successor text):** After the proposed
> cutover, updating or reinstalling Steerable Motion through ComfyUI Manager
> from the default branch would replace the ComfyUI nodes with the Astrid
> pack and remove the nodes below. Do not include Steerable Motion in bulk
> updates. Exclude it from automatic updates, or keep the pinned copy below
> under `custom_nodes` yourself.

Back up before any update, reinstall or recovery attempt:

1. Stop ComfyUI.
2. Back up your workflows.
3. Move any existing `custom_nodes/Steerable-Motion` directory, including
   local changes, to a safe location outside `custom_nodes`.
4. Keep your working Python environment and model versions. Do not delete
   them as part of this recovery.
5. Keep just one copy of Steerable Motion under `custom_nodes` at a time.

To undo a failed recovery, stop ComfyUI, move the staged copy out of
`custom_nodes`, and only then restore your backup.

## Fresh install or recovery of the original nodes

If your workflow already works, keep your current ComfyUI setup and exclude
Steerable Motion from automatic updates. The Astrid pack has a different
installation process. A fresh install or recovery of the original nodes
uses the pinned checkout below.

1. Stop ComfyUI and back up as above.
2. In a separate staging folder, run the commands below. Check that the
   last command prints `1b18a647f70528076156d6b9867d4684bab0e148`.

   ```sh
   git clone --no-checkout https://github.com/banodoco/Steerable-Motion.git Steerable-Motion
   git -C Steerable-Motion switch --detach 1b18a647f70528076156d6b9867d4684bab0e148
   git -C Steerable-Motion rev-parse HEAD
   ```

3. Use your ComfyUI Python interpreter to install the pinned checkout's
   [requirements](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/requirements.txt).
   At the frozen commit that file contains only `matplotlib`, with no
   version pin (see "Legacy dependencies" below). For example, with the
   ComfyUI environment active, run
   `python -m pip install -r Steerable-Motion/requirements.txt` from the
   staging folder. If you use a portable installation, use its bundled
   interpreter. Move the verified folder to
   `ComfyUI/custom_nodes/Steerable-Motion`.
4. Restart ComfyUI. Search for **Batch Creative Interpolation** or
   **WAN Input Frame Number**. If neither appears, check the startup log
   for the node import error, confirm the revision and confirm which
   Python installed the requirements.
5. Open an existing workflow or download a sample below and drag its JSON
   into ComfyUI. Select your own images in the image loaders and choose
   the matching local models. Install the other nodes required by that
   workflow, then restart if needed. Avoid bulk updates or reinstalling
   Steerable Motion from the default branch.

The original "Installation in Comfy" steps are preserved in the README
below the draft opening: install ComfyUI and Comfy Manager from their own
pages, then download dependent nodes and required models from Comfy
Manager when a workflow opens. That Manager step applies to the other
required packs and models, not to reinstalling Steerable Motion itself
from the default branch after the proposed cutover.

## Sample workflows (immutable links)

Use the pinned downloads here for the original demos. Each link uses the
exact frozen commit `1b18a647f70528076156d6b9867d4684bab0e148`.

| Sample workflow | Steerable Motion node types in the JSON |
| --- | --- |
| [Wan VACE Travel](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/Vace_Travel.json) | `VideoContinuationGenerator`, `WanInputFrameNumber`, `WanVideoBlender` — set your anchor images; check for WAN Input Frame Number and WAN Video Blender. |
| [AnimateDiff Smooth n' Steady](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_smooth-n-steady.json) | `BatchCreativeInterpolation`, `IpaConfiguration`, `RemoveAndInterpolateFrames` — choose your image sequence; check for Batch Creative Interpolation and IP-Adapter Configuration. |
| [Rad Attack](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_rad-attack.json) | `BatchCreativeInterpolation`, `IpaConfiguration`, `RemoveAndInterpolateFrames` |
| [Slurshy Realistiche](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_slurshy-realistiche.json) | `BatchCreativeInterpolation`, `IpaConfiguration`, `RemoveAndInterpolateFrames` |
| [Chocky Realistiche](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_chocky-realistiche.json) | `BatchCreativeInterpolation`, `IpaConfiguration`, `RemoveAndInterpolateFrames` |
| [Liquidy Loop](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_liquidy-loop.json) | `BatchCreativeInterpolation`, `IpaConfiguration`, `RemoveAndInterpolateFrames` |

The five AnimateDiff links above are the same five downloads that
previously followed `main` in the original README. They now use the
immutable frozen commit. The Wan sample was a relative link
(`demo/Vace_Travel.json`) in the original README; the immutable form
above is provided for use after the proposed cutover.

## Registered node names (reconciled at the frozen commit)

`__init__.py` re-exports `NODE_CLASS_MAPPINGS` and
`NODE_DISPLAY_NAME_MAPPINGS` from `SteerableMotion.py`. At the frozen
commit the seven-entry registration map is at
`SteerableMotion.py` lines 1055–1073:

| Registered key | Display name in ComfyUI |
| --- | --- |
| `BatchCreativeInterpolation` | Batch Creative Interpolation |
| `IpaConfiguration` | IP-Adapter Configuration |
| `RemoveAndInterpolateFrames` | Remove and Interpolate Frames |
| `VideoFrameExtractorAndMaskGenerator` | Video Frame Extractor & Mask Generator |
| `VideoContinuationGenerator` | Video Continuation Generator |
| `WanInputFrameNumber` | WAN Input Frame Number |
| `WanVideoBlender` | WAN Video Blender |

All six node types referenced by the Wan and AnimateDiff samples above
appear in this map. `VideoFrameExtractorAndMaskGenerator` is registered
but is not referenced by those six sample workflows.

## Legacy dependencies (exact pins at the frozen commit)

Top-level pinned requirement — exactly as stored at the frozen commit:

- `requirements.txt` (blob `4b43f7e68658e87f033212c358b00c4d36075458`):
  a single unpinned line, `matplotlib`. There is no version specifier
  such as `==`, `>=` or `~=`. Do not read a specific matplotlib version
  into this file.

That is the only entry in the top-level `requirements.txt`. The code in
`SteerableMotion.py` also imports packages normally provided by the
ComfyUI Python environment, including `numpy`, `torch`,
`torchvision`, `Pillow` (`PIL`) and `comfy.utils` (`common_upscale`),
plus standard-library modules. Step 3 above installs only the pinned
top-level file into the ComfyUI interpreter; it does not by itself
install ComfyUI, the other workflow packs, or any models.

Bundled components shipped inside this repository at the frozen commit:

- `imports/ComfyUI_IPAdapter_plus/` — ComfyUI IPAdapter Plus by cubiq
  (GPLv3, see Notices below). `SteerableMotion.py` imports its
  IPAdapter batch, tiled, advanced and noise helpers from there.
- `imports/ComfyUI_Frame_Interpolation/vfi_models/film/` — FILM VFI
  from ComfyUI Frame Interpolation by Fannovel16 and contributors (MIT).
  Its bundled `requirements-no-cupy.txt` and
  `requirements-with-cupy.txt` list `torch`, `numpy`, `einops`,
  `opencv-contrib-python`, `kornia`, `scipy`, `Pillow`, `torchvision`
  and `tqdm`, with `cupy-wheel` added in the with-cupy variant. Those
  files belong to the bundled component; they are not the top-level
  `requirements.txt` and are not installed by step 3 alone.

Workflow-level prerequisites are separate from this pack. The preserved
Credits section lists, for AnimateDiff, Kosinkadink's AnimateDiff
Evolved and ComfyUI-Advanced-ControlNet, Fizzledorf's Fizznodes and
Fannovel16's Frame Interpolation, and for Wan, Kijai's
ComfyUI-WanVideoWrapper and the VACE and Wan teams. The sample JSON
files contain many node types beyond the seven Steerable Motion keys
above. If those packs or the matching local models (for example
AnimateDiff, IP-Adapter/CLIP-vision and Wan/VACE models) are missing,
ComfyUI will report those nodes or models as missing. Install them
separately from their own projects and select your own local models.
Missing third-party prerequisites are recorded separately from
Steerable Motion node resolution; this guide does not download models.

## Notices, credits and license

The original credits and license are preserved in the README. In summary,
at the frozen commit:

- First-party Steerable Motion code is licensed under the Apache License
  2.0. See the frozen [LICENSE.txt](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/LICENSE.txt).
- Bundled ComfyUI IPAdapter Plus by cubiq retains its GNU General Public
  License version 3 (`imports/ComfyUI_IPAdapter_plus/LICENSE`).
- Bundled ComfyUI Frame Interpolation by Fannovel16 and its contributors
  retains its MIT license (`imports/ComfyUI_Frame_Interpolation/LICENSE`).
- See the frozen [NOTICE](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/NOTICE)
  for component attribution. The Apache license does not replace those
  third-party terms; redistribution of a combined work that includes
  GPL-covered code must also comply with the applicable GPL requirements.

Credits for the workflows themselves remain as in the preserved README:
Cubiq's IPAdapter_plus, Kosinkadink's AnimateDiff Evolved and
ComfyUI-Advanced-ControlNet, Fizzledorf's Fizznodes, Fannovel16's Frame
Interpolation, Kijai's ComfyUI-WanVideoWrapper, and the VACE and Wan teams.

## Proposed branch and tag plan (not yet published)

The following is a **proposed** plan for the successor. Nothing in this
section asserts that the branch or tag already exists, and no link to
them should be added until the successor has published and verified them:

1. **Proposed branch `legacy/comfyui`:** the successor is proposed to
   publish a branch named `legacy/comfyui` pointing at the frozen commit
   `1b18a647f70528076156d6b9867d4684bab0e148`, with the frozen commit
   itself left unchanged. Verify the branch exists and resolves to that
   commit before linking to it.
2. **Proposed release tag:** the successor is proposed to publish a
   release tag at the same frozen commit. The tag name is to be confirmed
   by the successor before publishing; this draft asserts no tag name
   and no existing tag. Add the release-tag link only after the tag is
   published and verified to point at the frozen commit.
3. **Before switching the default branch**, the successor is proposed to
   link `legacy/comfyui` (once published), the release tag (once
   published), the exact frozen commit and the verified demo paths from
   the successor README, and to confirm that the old installation
   guidance cannot send readers back to the new default branch to install
   these ComfyUI nodes. The Astrid quickstart in the successor README is
   proposed to sit directly below the opening notice and above the
   legacy section; no Astrid quickstart exists in this frozen checkout.

## Rehearsal and publication checks (migration plan — not user-facing)

These checks belong to the migration plan. The user-facing guidance ends
above this heading.

- **EX-2 (this draft, static only):** the opening notice links to the
  "Use the original ComfyUI version" heading in the same README. The
  original README had five AnimateDiff downloads that followed `main`;
  in this draft they use immutable frozen-commit links. The frozen
  commit is preserved unchanged. See the verification record below.
- **EX-6 (proposed, not done here):** rehearse a fresh install and a
  recovery after a simulated update in disposable directories. Start
  from the opening notice. With the simulated default branch containing
  only the Astrid version, fetch each legacy link, check the expected
  contents and parse the workflow JSON. Compare the registered keys
  with the exported node map on the legacy setup, check both demos
  resolve their Steerable Motion nodes and confirm the original backup
  is intact. Record missing third-party prerequisites separately. This
  proves node loading and workflow resolution only. Rendering and
  ongoing support are outside this check.

## Verification performed for this draft and remaining claims

Verified locally at the frozen commit, with no network access, no model
downloads, no GPU use and no ComfyUI runtime change:

- `git ls-tree -r HEAD -- __init__.py SteerableMotion.py demo LICENSE.txt NOTICE requirements.txt`
  lists `__init__.py`, `SteerableMotion.py`, `LICENSE.txt`, `NOTICE`,
  `requirements.txt`, the Wan sample `demo/Vace_Travel.json`, the five
  AnimateDiff samples `demo/steerable-motion_smooth-n-steady.json`,
  `demo/steerable-motion_rad-attack.json`,
  `demo/steerable-motion_slurshy-realistiche.json`,
  `demo/steerable-motion_chocky-realistiche.json` and
  `demo/steerable-motion_liquidy-loop.json`, plus the other demo JSON
  and GIF files in `demo/`.
- All five AnimateDiff samples and the Wan sample parse as JSON locally.
  Each AnimateDiff sample references `BatchCreativeInterpolation`,
  `RemoveAndInterpolateFrames` and `IpaConfiguration`. The Wan sample
  references `VideoContinuationGenerator`, `WanInputFrameNumber` and
  `WanVideoBlender`. All six names appear in the seven-entry
  registration map at `SteerableMotion.py` lines 1055–1073.
- The five README demo links that followed `main` now use the exact
  frozen commit, as do the sample-table, source, requirements, license
  and notices links in the draft opening and in this guide. This was
  checked against the local files named by those links; the GitHub URLs
  themselves were not fetched in EX-2.
- `requirements.txt` at the frozen commit contains only the single
  unpinned line `matplotlib` (see "Legacy dependencies" above).

Not verified and not claimed here: that any GitHub link resolves online,
that a `legacy/comfyui` branch or release tag exists, that the proposed
default-branch cutover has happened, that ComfyUI loads the nodes at
runtime, that either workflow renders, or that third-party packs and
models are present. Those remain for the successor publication steps and
the proposed EX-6 rehearsal above.
