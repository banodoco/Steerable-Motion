> **Draft — proposed transition text, not yet published.** This checkout is frozen at commit `1b18a647f70528076156d6b9867d4684bab0e148` and still contains the ComfyUI nodes. The opening notice below is proposed successor-facing text for a later integration, with the Astrid quickstart to be placed directly under it by the successor. It does not claim that a default-branch cutover, a `legacy/comfyui` branch, or any release tag already exists. See [docs/legacy-recovery.md](docs/legacy-recovery.md) for the full draft recovery guide.

## Proposed successor opening (draft)

> **Steerable Motion is now an Astrid pack.** Already using the ComfyUI nodes? Updating to this version removes those nodes. [Use the original ComfyUI version](#use-the-original-comfyui-version) for existing workflows.

<!-- Proposed successor step: insert the Astrid quickstart directly below the opening notice and above the legacy section. No Astrid quickstart exists in this frozen checkout, so none is invented here. -->

## Use the original ComfyUI version

If your workflow already works, keep your current ComfyUI setup and exclude Steerable Motion from automatic updates. The Astrid pack has a different installation process. A fresh install or recovery of the original nodes uses the [frozen ComfyUI source](https://github.com/banodoco/Steerable-Motion/tree/1b18a647f70528076156d6b9867d4684bab0e148).

> **ComfyUI Manager warning:** Do not update or reinstall Steerable Motion through ComfyUI Manager from the default branch after the proposed cutover, and do not include it in bulk updates. That would replace the ComfyUI nodes with the Astrid pack. Exclude Steerable Motion from automatic updates, or keep the pinned copy below under `custom_nodes` yourself.

1. Stop ComfyUI. Back up your workflows and move any existing `custom_nodes/Steerable-Motion` directory, including local changes, to a safe location outside `custom_nodes`. Keep your working Python environment and model versions.
2. In a separate staging folder, run the commands below. Check that the last command prints `1b18a647f70528076156d6b9867d4684bab0e148`.

```sh
git clone --no-checkout https://github.com/banodoco/Steerable-Motion.git Steerable-Motion
git -C Steerable-Motion switch --detach 1b18a647f70528076156d6b9867d4684bab0e148
git -C Steerable-Motion rev-parse HEAD
```

3. Use your ComfyUI Python interpreter to install the pinned checkout's [requirements](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/requirements.txt). At the frozen commit that file contains only `matplotlib`, with no version pin. For example, with the ComfyUI environment active, run `python -m pip install -r Steerable-Motion/requirements.txt` from the staging folder. If you use a portable installation, use its bundled interpreter. Move the verified folder to `ComfyUI/custom_nodes/Steerable-Motion`. Keep just one copy under `custom_nodes`.
4. Restart ComfyUI. Search for **Batch Creative Interpolation** or **WAN Input Frame Number**. If neither appears, check the startup log for the node import error, confirm the revision and confirm which Python installed the requirements.
5. Open an existing workflow or download a sample below and drag its JSON into ComfyUI. Select your own images in the image loaders and choose the matching local models. Install the other nodes required by that workflow, then restart if needed. Avoid bulk updates or reinstalling Steerable Motion from the default branch.

| Sample workflow | What to look for |
| --- | --- |
| [Wan VACE Travel](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/Vace_Travel.json) | Set your anchor images. Check for WAN Input Frame Number and WAN Video Blender. |
| [AnimateDiff Smooth n' Steady](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_smooth-n-steady.json) | Choose your image sequence. Check for Batch Creative Interpolation and IP-Adapter Configuration. |

[Original instructions and credits](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/README.md) · [All original demos](https://github.com/banodoco/Steerable-Motion/tree/1b18a647f70528076156d6b9867d4684bab0e148/demo) · [License](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/LICENSE.txt) · [Notices](https://github.com/banodoco/Steerable-Motion/blob/1b18a647f70528076156d6b9867d4684bab0e148/NOTICE)

Use the pinned downloads here for the original demos. Older links that follow `main` may lead to the Astrid version. To undo a failed recovery, stop ComfyUI and move the staged copy out of `custom_nodes` before restoring your backup.

---

## Original frozen README (preserved below)

Everything below is the original README at `1b18a647f70528076156d6b9867d4684bab0e148`, preserved unchanged except that the five AnimateDiff demo links that followed `main` now use the immutable frozen commit. The original instructions, credits and license are retained.

# Steerable Motion, ComfyUI custom nodes & workflows node for steering videos with batches of images

Steerable Motion is a set of ComfyUI nodes and workflows for travelling between images.

## Installation in Comfy

1. If you haven't already, install [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and [Comfy Manager](https://github.com/ltdrdata/ComfyUI-Manager) - you can find instructions on their pages.
2. When the workflow opens, download the dependent nodes by pressing "Install Missing Custom Nodes" in Comfy Manager. Search and download the required models from Comfy Manager also.

## Wan

The Wan approach uses VACE to create anchor images and continuations from previous images, which are chained together at the end:

![Main example](demo/wan_example.gif)


### Sample workflow for Wan

You can find a workflow [here](demo/Vace_Travel.json) to get started.

## Animatediff

The Animatediff approach uses a combination of IP-Adapter and SparseCtrl to travel between images:

![Main example](demo/main_example.gif)


### 5 basic workflows for Animatediff

Below are 5 basic workflows - each with their own weird and unique characteristics - all with differing levels of adherence and different types of motion - most of the changes come from tweaking the IPA configuration and switching out base models:

- [Smooth n' Steady](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_smooth-n-steady.json): tends to have nice smooth motion - good starting point
- [Rad Attack](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_rad-attack.json): probably the best for realistic motion
- [Slurshy Realistiche](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_slurshy-realistiche.json): moves in a slightly realistic manner but is a little bit slurshy
- [Chocky Realistiche](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_chocky-realistiche.json): realistic-ish but very blocky
- [Liquidy Loop](https://raw.githubusercontent.com/banodoco/Steerable-Motion/1b18a647f70528076156d6b9867d4684bab0e148/demo/steerable-motion_liquidy-loop.json): smooth and liquidy

You can see each in acton below:

![basic workflows](demo/basic_workflows.gif)

## Philosophy for getting the most from these

This isn't an approach like text to video that will perform well out of the box, it's more like a paint brush - an artistic tool that you need to figure out how to get the best from. 

Through trial and error, you'll need to build an understanding of how the motion and settings work, what its limitations are, which inputs images work best with it, etc.

It won't work for everything but if you can figure out how to wield it, this approach can provide enough control for you to make beautiful things that match your imagination precisely.

In both cases, tweaking the settings can greatly influence the motion - for example, below you can see two examples of the same images animated - but with the one setting tweaked, the length of each frame's influence:

![Tweaking settings example](demo/tweaking_settings.gif)

## Want to give feedback, or join a community who are pushing open source models to their artistic and technical limits?

You're very welcome to drop into our Discord [here](https://discord.com/invite/8Wx9dFu5tP).

## Credits

For Animatediff, the code draws heavily from Cubiq's [IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus), while the workflow uses Kosinkadink's [Animatediff Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) and [ComfyUI-Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet), Fizzledorf's [Fizznodes](https://github.com/FizzleDorf/ComfyUI_FizzNodes), Fannovel16's [Frame Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) and more. 

For Wan, it's built on top of the work of Kijai's wonderful [ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) and of course the VACE and Wan teams.

## License

Steerable Motion's first-party code is licensed under the [Apache License 2.0](LICENSE.txt).
Third-party code retains its existing licenses, including the bundled
[ComfyUI IPAdapter Plus (GPLv3)](imports/ComfyUI_IPAdapter_plus/LICENSE) and
[ComfyUI Frame Interpolation (MIT)](imports/ComfyUI_Frame_Interpolation/LICENSE).
The Apache license does not replace those terms; redistribution of a combined work
that includes GPL-covered code must also comply with the applicable GPL requirements.
See [NOTICE](NOTICE) for component attribution.
