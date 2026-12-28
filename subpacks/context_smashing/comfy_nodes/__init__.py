"""Scoped worker entry for the pinned Omni Reference Blend.

Registers exactly one node, ``H3ExperimentsOmniReferenceBlend``, from the
vendored pinned source (Kentskooking/ComfyUI-MiniMaxH3-Experiment at
14cc4824d965f7c900b427b4d2d0241c8e7df58c, MIT). The upstream pack's other ten
registrations are deliberately absent: loading the whole pack would put every
other experiment on the worker.

The host's ``conditioning_pair`` lowering supplies exactly ``conditioning_a`` and
``conditioning_b``, so here the two ratios are optional widgets with the
upstream default of ``0.5``; the pack-owned adapter (``omni_installed.node_inputs``)
supplies the saved values and ``capture_report`` proves them from ``mix_report``.
The node itself is unchanged.
"""
from .reference_blend import H3OmniReferenceBlend


class H3ExperimentsOmniReferenceBlend(H3OmniReferenceBlend):
    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        required = dict(spec["required"])
        ratios = {name: required.pop(name) for name in ("context_mix", "reference_latent_mix")}
        return {"required": required, "optional": {**ratios, **spec["optional"]}}


NODE_CLASS_MAPPINGS = {"H3ExperimentsOmniReferenceBlend": H3ExperimentsOmniReferenceBlend}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ExperimentsOmniReferenceBlend": "H3 Omni Reference Blend"}
