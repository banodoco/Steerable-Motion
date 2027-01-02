"""General single-pass H3 reference-to-AV adapter; no project or fixture inputs.

Node contract: ComfyUI 423cbd20511becb1f16122ab518e92e58bfa03d9,
comfy_extras/nodes_minimax_h3.py, MiniMaxH3ReferenceToVideo.
"""
import hashlib
import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, TypedDict

from .engine_facts import facts
from .timing import (ContinuationTiming, frame_index, plan_continuation, smallest_h3_run_at_least,
                     temporal_group_span)


class _BuilderSlotValues(TypedDict):
    image: int
    video: int
    audio: int


class _JobLengthFrameValues(TypedDict):
    min: int
    max: int
    stride: int


_BUILDER_SLOT_VALUES: _BuilderSlotValues = {"image": 9, "video": 3, "audio": 3}
_JOB_LENGTH_FRAME_VALUES: _JobLengthFrameValues = {"min": 5, "max": 3600, "stride": 17}

DEFAULT_SIZE = (1024, 576)

CHARACTER_SWAP_ID = "character_swap_v1"
REF2VA_MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"

# The pinned H3 video VAE pools 16x16 image pixels into one latent cell, so the
# paired setter's video mask grid is ``[Tv, H/16, W/16]`` (Plan 157, F8).
H3_LATENT_PIXEL_POOL = 16

# The pinned H3 audio latent ticks at 40 Hz: one 1,200-sample tick per 25 ms of
# 48 kHz PCM, so one 24 fps sampled frame (2,000 samples) spans five thirds of a
# tick. The compiler transports the audio mask on that grid (Plan 157 LM-3).
H3_AUDIO_TICK_HZ = 40
H3_AUDIO_SAMPLES_PER_TICK = 48_000 // H3_AUDIO_TICK_HZ
H3_AUDIO_SAMPLES_PER_FRAME = 48_000 // 24


def audio_tick_count(frames: int) -> int:
    """``Ta = round(R x 40 / 24)``: the native 40 Hz tick count of a sampled run."""
    return round(Fraction(frames * H3_AUDIO_TICK_HZ, 24))

# The limits are grouped by the request lever that owns each rule.
LIMITS = {
    "place": {
        "family": "Output",
        "shared_fields": {"asset": {"required": True}, "at": {"required": True}, "range": {"default": None}},
        "params": {"modality": {"default": "inferred"}, "hard": {"default": False},
                   "hold": {"default": "chunk", "values": ["chunk", "frame"], "when": "timeline image",
                            "source_kind": "astrid_rule", "source_ref": "Plan 68 CC-8",
                            "frame_warning": "A single exact frame uses soft guidance; a small jump is possible."}},
        "conflicts": [{"pair_kind": "arrangement_limit", "features": ["prefix continuation", "media[].edit"], "reason": "a video edit overlaps the continuation prefix", "fix": "Edit the prefix in one job, then continue the result in a second job.", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2"}],
        "node_requirements": [{'when': 'continuation', 'source': 'ComfyUI-H3-Motion-Context-MultiRef', 'repository': 'https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git', 'commit': '361624fb406b63eb6694442eac6c895fc1533a70', 'classes': ['MiniMaxH3AudioVAECompatibility', 'MiniMaxH3ExistingVideoMaskedContext', 'MiniMaxH3AssembleExtension'], 'source_kind': 'astrid_rule', 'source_ref': 'Plan 66 CC-2'}, {'when': 'continuation', 'source': 'ComfyUI-VideoHelperSuite', 'repository': 'https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git', 'commit': '4ee72c065db22c9d96c2427954dc69e7b908444b', 'classes': ['VHS_LoadVideoFFmpeg', 'VHS_VideoCombine'], 'source_kind': 'astrid_rule', 'source_ref': 'Plan 66 CC-2'}],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "control_rules": {
            "legacy_continuation": {"pair_kind": "request_validation", "features": ["prefix continuation", "media[].edit[].seed or strength"], "reason": "per-operation controls are not bound", "fix": "Remove the per-operation controls or use separate jobs.", "seed": "present", "strength": "present", "boundary": "_compile_continuation_context", "message": "prefix continuation does not support media[].edit[].strength or media[].edit[].seed; remove those controls or use separate jobs.", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-1.2"},
            "sealed_continuation": {"pair_kind": "request_validation", "features": ["prefix continuation", "media[].edit[].seed or strength"], "reason": "per-operation controls are not bound", "fix": "Remove the per-operation controls or use separate jobs.", "seed": "authored", "strength": "authored", "boundary": "compile_job", "message": "prefix continuation does not support media[].edit[].strength or media[].edit[].seed; remove those controls or use separate jobs.", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-1.2"},
        },
        "limits": {
            "continuation_references": {"value": {"image": 9, "video": 3, "audio": 3}, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3",
                                        "description": "A frame-zero prefix continuation admits the reference builder slots and the conditioning file limit of reference.limits."},
            "continuation_canvas": {"value": list(DEFAULT_SIZE), "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
            "timeline_image_frame": {"value": {"min": 0, "max_exclusive": "delivered_frame_count"},
                                     "status": "compiles", "source_kind": "astrid_rule", "source_ref": "Plan 68 CC-8 and CC-11",
                                     "description": "Exact chunk holds at any delivered frame; single-frame holds require timed guide admission."},
        },
    },
    "edit": {
        "family": "Output",
        "shared_fields": {"stream": {"required": True}, "during": {"required": True}, "mask": {"default": {"full_frame": True}, "when": "video"}, "strength": {"default": 1}},
        "params": {"action": {"default": "generate"}, "keep": {"default": False}, "guides": {"default": "all conditioning references for generated video; otherwise none"}, "channels": {"default": "all"}, "seed": {"default": None}},
        "conflicts": [
            {"pair_kind": "request_validation", "features": ["media[].edit[].seed", "another media[].edit[].seed"], "reason": "different seeds cannot share a pass", "fix": "Use separate sequential passes.", "message": "{first} and {second} conflict on shared sampler field seed: {first_value} versus {second_value}; different seeds require separate sequential passes", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
            {"pair_kind": "request_validation", "features": ["media[].edit[].guides", "another media[].edit[].guides"], "reason": "different reference sets cannot share a pass", "fix": "Use separate sequential passes.", "message": "{first} and {second} conflict on reference set {first_value} versus {second_value}: different reference sets require separate sequential passes", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
        ],
        "node_requirements": [{"when": "masked_edit", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-H3-Motion-Context-MultiRef", "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git", "commit": "361624fb406b63eb6694442eac6c895fc1533a70", "classes": ["H3V2VGranularFractionalDenoise"]}, {"when": "masked_edit_audio_mask", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-H3-Motion-Context-MultiRef", "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git", "commit": "361624fb406b63eb6694442eac6c895fc1533a70", "classes": ["MiniMaxH3SetAVNoiseMask"]}, {"when": "masked_edit", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-VideoHelperSuite", "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git", "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b", "classes": ["VHS_LoadVideoFFmpeg"]}],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "limits": {
            "video_grant_strength": {"value": [0, 1], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
            "audio_grant_strength": {"value": [0, 1], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "regions_per_pass": {"value": {"seeds": 1, "reference_sets": 1}, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
        },
    },
    "guide": {
        "family": "Context",
        "shared_fields": {"asset": {"required": True}, "at": {"required": True}, "range": {"default": None}},
        "params": {"guides": {"default": "all conditioning references for generated video; otherwise none"},
                   "role": {"value": "guide", "status": "compiles",
                            "description": "Timed guidance influences the sampled segment; it does not promise exact delivered pixels or samples."},
                   "modality": {"default": "inferred"}},
        "conflicts": [],
        "node_requirements": [{"when": "video_guide", "source_kind": "astrid_rule", "source_ref": "Plan 68 CC-4",
                               "source": "ComfyUI-VideoHelperSuite", "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
                               "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b", "classes": ["VHS_LoadVideoFFmpeg"]}],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "limits": {
            "picture_clip_frames": {"value": {"single": [1, 4], "first": 5, "stride": 17},
                                    "source_kind": "node_schema", "source_ref": "ComfyUI@6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_minimax_h3.py#MiniMaxH3AddGuide"},
            "audio_ticks_per_second": {"value": 40, "source_kind": "node_schema",
                                       "source_ref": "ComfyUI@6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_minimax_h3.py#MiniMaxH3AddGuide"},
        },
    },
    "reference": {
        "family": "Context",
        "shared_fields": {"asset": {"required": True}, "range": {"default": None}},
        "params": {"modality": {"default": "inferred"}, "audio": {"default": True, "when": "video"},
                   "for": {"status": "soft", "description": "Reports the intended character for an occurrence and its soundtrack; write the binding in the prompt. No character routing.",
                           "source_kind": "astrid_rule", "source_ref": "Plan 116 CS-6"}},
        "conflicts": [],
        "node_requirements": [{"when": "video_reference", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-VideoHelperSuite", "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git", "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b", "classes": ["VHS_LoadVideoFFmpeg"]}],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "encoders": {
            "FirstFrame": {
                "node": "MiniMaxH3ImageToVideo",
                "inputs": {"image": 1, "video": 0, "audio": 0},
                "image_port": "first_frame",
                "status": "compiles",
                "verification": "Graph compilation only; live node compatibility is unverified.",
                "source_kind": "astrid_rule",
                "source_ref": "Plan 66 CC-15",
                "node_provenance": "vibecomfy@pinned/porting/cache/object_info/comfy_core@cpu-runtime.json#MiniMaxH3ImageToVideo (schema marked unresolved)",
            },
        },
        "limits": {
            "builder_slots": {"value": _BUILDER_SLOT_VALUES, "source_kind": "node_schema", "source_ref": "vibecomfy@pinned/porting/cache/object_info/comfy_core@cpu-runtime.json#MiniMaxH3ReferenceToVideo.inputs.optional.ref_images,ref_videos,ref_audios.template.max"},
            "clip_seconds": {"value": [2, 15], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "modality_seconds": {"value": 15, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "conditioning_files": {"value": 12, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
        },
    },
    "prompt": {
        "family": "Context",
        "shared_fields": {},
        "params": {"prompt": {"required": True},
                   "during": {"status": "soft", "description": "Shot start times are serialized into prompt text; resolved end frames are report evidence, not hard isolation.",
                              "source_kind": "model_card", "source_ref": "MiniMax-AI/MiniMax-H3@1ce88e916de7c15b63cbaf347642503f9bc21d3d/.agents/skills/h3-prompt-writing/references/ref-en.txt; Plan 116 CS-2 / decision 220"}},
        "conflicts": [],
        "node_requirements": [],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "limits": {
        },
    },
    "LoRA": {
        "family": "Process",
        "shared_fields": {
            "strength": {"default": 1.0},
            "phase": {
                "status": "compiles",
                "reason": "CPU-proven H3 graph attaches scheduled model-only LoRA hooks through positive CONDITIONING; the shifted MODEL remains the sampler model. Native execution and per-step weights are unverified.",
                "fix": "Remove settings.adapter.phase to use the static adapter.",
                "source_kind": "astrid_rule",
                "source_ref": (
                    "Plan 116 CS-7, decision 219; CPU graph probe 46526355507; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_hooks.py#L90-L114; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_hooks.py#L338-L359; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_hooks.py#L446-L499; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_hooks.py#L602-L618; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy/model_base.py#L2141-L2176; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy/hooks.py#L426-L435; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy/hooks.py#L501-L533; "
                    "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy/sampler_helpers.py#L215-L241"
                ),
            },
        },
        "params": {"id": {"required": True}},
        "conflicts": [{"pair_kind": "capability_limit", "features": ["settings.adapter.id=character_swap_v1", "prefix continuation with an unresolved media[].range"], "reason": "character_swap_v1 continues only a frame-zero video prefix whose range resolves before preparation; an omitted or end-relative range does not", "fix": "Give the prefix an explicit [start, end] media[].range shorter than duration, or remove settings.adapter.", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3; Plan 70 R1.2"}, {"pair_kind": "capability_limit", "features": ["settings.adapter.id=character_swap_v1", "settings.model"], "reason": "settings.adapter requires its supported base model", "fix": "Select the supported settings.model or remove settings.adapter.", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"}, {"pair_kind": "capability_limit", "features": ["settings.adapter.id=character_swap_v1", "media[].role=timeline with modality=audio"], "reason": "character_swap_v1 does not support an audio-only timeline", "fix": "Remove the adapter or use a supported video timeline.", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"}, {"pair_kind": "capability_limit", "features": ["settings.adapter.id=character_swap_v1", "media[].role=timeline with modality other than video"], "reason": "character_swap_v1 supports at most one video timeline source; separate timeline audio or image anchors are unsupported", "fix": "Remove the adapter or use a single video timeline.", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"}, {"pair_kind": "capability_limit", "features": ["settings.adapter.id=character_swap_v1", "multiple media[].role=timeline videos"], "reason": "character_swap_v1 supports at most one timeline video source", "fix": "Remove the adapter or use a single video timeline.", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"}],
        "node_requirements": [],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "control_rules": {
            "legacy_adapter": {"pair_kind": "request_validation", "features": ["settings.adapter.id=character_swap_v1", "media[].edit[].seed or nondefault strength"], "reason": "per-operation controls are not bound", "fix": "Remove the per-operation controls or remove the adapter.", "seed": "present", "strength": "nondefault", "boundary": "_compile_legacy_native_v2 and _compile_character_swap_v2", "message": "character_swap_v1 does not bind per-operation strength or seed", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-1.2"},
            "sealed_adapter": {"pair_kind": "request_validation", "features": ["settings.adapter.id=character_swap_v1", "media[].edit[].seed or nondefault strength"], "reason": "per-operation controls are not bound", "fix": "Remove the per-operation controls or remove the adapter.", "seed": "authored", "strength": "nondefault", "boundary": "compile_job", "message": "character_swap_v1 does not bind per-operation strength or seed", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-1.2"},
        },
        "adapters": [CHARACTER_SWAP_ID],
        "adapter_models": {CHARACTER_SWAP_ID: [REF2VA_MODEL]},
        "limits": {
            "adapter_strength": {"value": [0, 2], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
            "character_swap_references": {"value": {"video": 1, "image": 1, "additional": "allowed but untested"}, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
            "character_swap_mask_rectangle": {"value": "integer pixel coordinates", "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-3"},
        },
    },
    "control": {
        "family": "Process",
        "shared_fields": {
            "asset": {"required": True, "description": "Control video covering the whole job after its range trim."},
            "strength": {"default": 1.0},
            "phase": {"default": [0, 1], "clock": "denoising_progress"},
            "mask": {"description": "An edit grant to H3, never a direct noise-mask write."},
        },
        "params": {
            "type": {"required": True, "description": "A supported control type and its pinned patch weights."},
            "source": {"description": "Optional source video behind the control mask."},
        },
        "types": {},
        "conflicts": [],
        "node_requirements": [],
        "source_kind": "astrid_rule",
        "source_ref": (
            "Plan 116 CS-5; "
            "https://github.com/banodoco/astrid-agent/blob/32f2986a93fa79a8fcb1d5655f23770fe60e100c/astrid/packs/runpod/models.lock.json; "
            "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors; "
            "https://github.com/Comfy-Org/docs/blob/43e689bd2b390f1fbd0b58dbbf272f7baad82679/tutorials/video/minimax/minimax-h3-fun-controlnet.mdx#L7-L40; "
            "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy_extras/nodes_model_patch.py#L272-L312; "
            "https://github.com/Comfy-Org/ComfyUI/blob/6bfaacc67c2103481e5f0c84d75257cd0581d86a/comfy/ldm/minimax/controlnet.py#L44-L50"
        ),
        "status": "unavailable",
        "reason": (
            "The effective H3 recipe has no Fun ControlNet asset, and loading the published patch "
            "with the pinned Ref2VA model has not been verified on CPU. Upstream Ref2VA support is documented."
        ),
        # Published file metadata is evidence only, not a selected ModelAsset.
        "weight_candidates": [{
            "repository": "Comfy-Org/MiniMax-H3",
            "revision": "e5eb578a89295337b8ff433a035929ce0279e0b6",
            "path": "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
            "sha256": "9c645c0a308c8af361efd43b409710f6f8fec0db297c29503e141a84991fed0c",
            "size_bytes": 2296635360,
            "status": "unavailable",
        }],
        "fix": "Remove the control media item or use a supported reference.",
        "limits": {
        },
    },
    "settings": {
        "family": "Process",
        "shared_fields": {},
        "params": {"model": {"default": REF2VA_MODEL}, "steps": {"default": 8}, "seed": {"default": 123456789}, "sampler": {"default": "res_multistep"}, "scheduler": {"default": "simple"}, "cfg": {"default": 1.0}, "video_shift": {"default": 12.0}, "audio_shift": {"default": 3.0}, "turbo": {"default": {"enabled": True, "strength": 1.0, "lora": "pika_flex_8step"}}},
        "conflicts": [],
        "node_requirements": [{"when": "generated_builder", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-H3-Motion-Context-MultiRef", "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git", "commit": "361624fb406b63eb6694442eac6c895fc1533a70", "classes": ["MiniMaxH3AudioVAECompatibility"]}, {"when": "generated_builder", "source_kind": "astrid_rule", "source_ref": "Plan 66 CC-2", "source": "ComfyUI-VideoHelperSuite", "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git", "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b", "classes": ["VHS_VideoCombine"]}],
        "source_kind": "astrid_rule",
        "source_ref": "Plan 66 CC-2",
        "status": "compiles",
        "limits": {
            "cfg": {"value": [1, 1], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "shift": {"value": {"min": 0}, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "turbo_strength": {"value": {"min": 0}, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "steps": {"value": [1, 200], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "seed": {"value": [0, 2**64 - 1], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "canvas_dimension": {"value": {"min": 32, "max": 16384, "multiple": 32}, "source_kind": "node_schema", "source_ref": "vibecomfy@pinned/porting/cache/object_info/comfy_core@cpu-runtime.json#MiniMaxH3ReferenceToVideo.inputs.required.width,height"},
            "job_length_frames": {"value": _JOB_LENGTH_FRAME_VALUES, "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2"},
            "job_duration_seconds": {"value": [124 / 24, 362 / 24], "source_kind": "astrid_rule", "source_ref": "Plan 64 SR-2", "warning": "Outside 124–362 frames is outside the tested range."},
        },
    },
}
# The explicit compatibility pass retains the captured graph's class inventory.
# Runtime pins stay identical; the admitted pass selects one inventory.
LIMITS["place"]["node_requirements"].extend([{'when': 'captured_continuation', 'source': 'ComfyUI-H3-Motion-Context-MultiRef', 'repository': 'https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git', 'commit': '361624fb406b63eb6694442eac6c895fc1533a70', 'classes': ['MiniMaxH3AVExtensionController', 'MiniMaxH3AVSourceAudioModeParam', 'MiniMaxH3AVStartModeParam', 'MiniMaxH3AudioVAECompatibility', 'MiniMaxH3CropTo32', 'MiniMaxH3CustomKeyframes', 'MiniMaxH3FinalizeVHSOutput', 'MiniMaxH3GeneratedAVMaskedContext', 'MiniMaxH3LastActiveVHSPreviewBarrier', 'MiniMaxH3ReferenceToVideo', 'MiniMaxH3SigmaShift', 'MiniMaxH3SourceAudioPolicy', 'MiniMaxH3SourceAudioRegenLength', 'MiniMaxH3SourceAudioRegenMask', 'MiniMaxH3StartCanvasSelector', 'MiniMaxH3StartMaskedContext', 'MiniMaxH3StreamLiveExtensionAVToVHS', 'MiniMaxH3Validate24FPSVideo'], 'source_kind': 'astrid_rule', 'source_ref': 'Plan 66 CC-2'}, {'when': 'captured_continuation', 'source': 'ComfyUI-VideoHelperSuite', 'repository': 'https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git', 'commit': '4ee72c065db22c9d96c2427954dc69e7b908444b', 'classes': ['VHS_LoadVideoFFmpeg', 'VHS_VideoCombine'], 'source_kind': 'astrid_rule', 'source_ref': 'Plan 66 CC-2'}])

# A preserved prefix whose suffix pins exact timeline stills also needs the
# donor's backed keyframes writer, which relinks each still's latent step
# instead of refusing the arrangement (Plan 157 LM-4, F2).
LIMITS["place"]["node_requirements"].extend([
    {"when": "prefix_stills", "source": "ComfyUI-H3-Motion-Context-MultiRef",
     "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git",
     "commit": "361624fb406b63eb6694442eac6c895fc1533a70",
     "classes": ["MiniMaxH3CustomKeyframesMasked"],
     "source_kind": "astrid_rule", "source_ref": "Plan 157 LM-4"},
])

# The pinned backed-keyframes writer's declared native ports (Plan 157 LM-4, F2).
# It is a picture-only writer: the incoming audio stream and its mask survive
# unchanged, so no audio port is declared or bound.
H3_BACKED_KEYFRAMES_PORTS = {
    "native_input_names": ["latent", "vae", "keyframe_state", "indexing", "crop",
                           "keyframe_position_1", "keyframe_image_1"],
    "native_input_types": ["LATENT", "VAE", "STRING", "COMBO", "COMBO", "INT", "IMAGE"],
    "native_output_names": ["latent"],
    "native_output_types": ["LATENT"],
}

# These are compiler-owned operations, not provider patches. The footprint
# describes managed ComfyUI patch surfaces only; H3 remains the sole mask writer.
LIMITS["place"]["node_requirements"].extend([
    {"when": "bridge", "source": "ComfyUI-H3-Motion-Context-MultiRef",
     "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git",
     "commit": "361624fb406b63eb6694442eac6c895fc1533a70",
     "classes": ["MiniMaxH3MaskedAVBridge", "MiniMaxH3AssembleBridgeAudio"],
     "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7b"},
    {"when": "bridge", "source": "ComfyUI-VideoHelperSuite",
     "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
     "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b",
     "classes": ["VHS_LoadVideoFFmpeg", "VHS_VideoCombine"],
     "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7b"},
])
LIMITS["place"]["conflicts"].extend([
    {"pair_kind": "arrangement_limit", "features": ["prefix continuation", "exact end still"],
     "reason": "the prefix context cannot also preserve an exact end still",
     "fix": "Use two jobs for the prefix continuation and the exact still placement.",
     "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7a"},
    {"pair_kind": "arrangement_limit", "features": ["prefix continuation", "prefix audio edit or replacement"],
     "reason": "prefix continuation keeps both source streams unchanged",
     "fix": "Edit the prefix in one job, then continue that result in a second job.",
     "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7a"},
    {"pair_kind": "arrangement_limit", "features": ["prefix continuation", "guide outside sampled segment"],
     "reason": "a guide outside the retained context and requested new span cannot map to this sample",
     "fix": "Move the guide into the sampled span or use a separate job.",
     "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7a"},
])
for _kind, _row in LIMITS.items():
    _row["footprint"] = {
        "writes": ([{"surface": "weights:*", "mode": "chain", "scope": "global"}]
                   if _kind == "LoRA" else []),
        "requirements": [], "refuses": [], "cost": 0,
        "runtime_hooks": [], "self_clocking": False, "node_classes": [],
    }
del _kind, _row

# Decision 174: this initializer owns its complete context and feather masks;
# the pinned setter has replacement semantics and cannot restrict them safely.
LIMITS['place']['conflicts'].append({
    'pair_kind': 'arrangement_limit',
    'features': ['provider mask_claims', 'captured continuation context'],
    'reason': 'the captured initializer owns context and feather masks and exposes no mask inlet',
    'fix': 'Use source-free Omni or native masked edit, or remove the provider mask claim.',
    'source_kind': 'astrid_rule', 'source_ref': 'Plan 66 CC-13b; H3 decision 174',
})

LIMITS["place"]["node_requirements"].extend([
    {"when": "insert", "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7c",
     "source": "ComfyUI-H3-Motion-Context-MultiRef",
     "repository": "https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef.git",
     "commit": "361624fb406b63eb6694442eac6c895fc1533a70",
     "classes": ["MiniMaxH3ExistingVideoMaskedContext", "MiniMaxH3AssembleInterior"]},
    {"when": "insert", "source_kind": "astrid_rule", "source_ref": "Plan 70 CC-7c",
     "source": "ComfyUI-VideoHelperSuite",
     "repository": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
     "commit": "4ee72c065db22c9d96c2427954dc69e7b908444b",
     "classes": ["VHS_LoadVideoFFmpeg"]},
])


def authored_control_refusal(kind: str, rule_name: str, edits: Any) -> str | None:
    """Evaluate the table's authored-control rule at its declared boundary."""
    rule = LIMITS[kind]["control_rules"][rule_name]
    for edit in edits:
        for field in ("seed", "strength"):
            mode = rule[field]
            if ((mode == "present" and field in edit)
                    or (mode == "authored" and edit.get(f"{field}_authored"))
                    or (mode == "nondefault" and edit.get(field, 1) != 1)):
                return rule["message"]
    return None


def describe_capabilities(snapshot: Any = None) -> dict[str, Any]:
    """Return the admission table after verifying its node pins against the host."""
    if snapshot is None:
        from providers.contributions import assemble_snapshot
        snapshot = assemble_snapshot(LIMITS)
    rows = snapshot.as_dict()["capabilities"]
    sources = facts().custom_node_sources()
    for row in rows.values():
        for requirement in row["node_requirements"]:
            if "source" not in requirement:
                continue  # Provider schema carries explicit repository/commit pins.
            pin = sources.get(requirement["source"])
            if (pin is None or pin.repository != requirement["repository"]
                    or pin.revision != requirement["commit"]):
                raise ValueError(f"capability node requirement {requirement['source']!r} does not match the worker pins")
    actions = {}
    for provider in snapshot.as_dict()['providers']:
        for action in provider['fields'].get('actions', []):
            actions.setdefault(action, {'providers': []})['providers'].append(
                {'id': provider['id'], 'api': provider['api'], 'provenance': provider['provenance']})
    if actions:
        rows['preprocessing_actions'] = actions
    operations = snapshot.as_dict().get('operations')
    if operations:
        # Authored values: the request field that carries them and, per operation, the
        # value schema and the admitted choices a client may pin by provider and digest.
        rows['reference_controls'] = {'request_field': 'controls', 'operations': operations}
    return rows


def describe_intent_index(snapshot: Any) -> list[dict[str, Any]]:
    """Index authored skill sections without rewriting the capability table.

    Native labels point into the existing editorial guide. Provider labels and
    links are their admitted manifest metadata. Equal intent lines form a group;
    no semantic guess, generated skill prose, or provider execution is involved.
    """
    native = {
        'place': ('Keep part of the shot', 'Keep existing picture or sound.',
                  'Exact placements constrain what can be generated.', ['h3:continuation']),
        'edit': ('Change part of the shot', 'Open time or a region for generation.',
                 'Generated content still needs creative inspection.', ['h3:temporal-edit', 'h3:regional-mask']),
        'reference': ('Steer appearance, motion or sound', 'Influence a newly generated shot.',
                      'References do not promise exact copies.', ['h3:references']),
        'guide': ('Steer appearance, motion or sound', 'Select references for an edit.',
                  'Soft timed guides are not available.', ['h3:mouth-mask-speaker']),
        'prompt': ('Describe the shot', 'Describe the desired shot and spoken words.',
                   'Prompted details are not exact delivery claims.', ['h3:source-free']),
        'LoRA': ('Change appearance with an adapter', 'Use the supported Character Swap adapter.',
                 'The adapter has model and arrangement limits.', ['h3:character-swap']),
        'settings': ('Choose generation settings', 'Choose seed, steps and turbo settings.',
                     'Changing settings can change cost and results.', ['h3:source-free']),
        'control': ('Steer with a control', 'Inspect current availability before authoring a control.',
                    'Control contributions are unavailable in the native table.', []),
    }
    groups: dict[str, list[dict[str, Any]]] = {}
    document = snapshot.as_dict()
    for provider in document['providers']:
        fields = provider['fields']
        if 'intent' not in fields:
            for kind, row in fields['capabilities'].items():
                if kind not in native:
                    continue
                line, choose_when, gives_up, templates = native[kind]
                item = {'id': provider['id'], 'kind': kind, 'status': row['status'],
                        'choose_when': choose_when, 'gives_up': gives_up,
                        'skill_section': 'docs/SKILL.md#time-regions-and-kinds',
                        'templates': templates, 'provenance': provider['provenance']}
                groups.setdefault(line, []).append(item)
        else:
            intent = fields['intent']
            item = {'id': provider['id'], 'choose_when': intent['choose_when'],
                    'gives_up': intent['gives_up'], 'skill_section': fields['skill_section'],
                    'templates': fields['templates'], 'provenance': provider['provenance'],
                    'capabilities': [{'kind': kind, 'status': row['status']}
                                     for kind, row in sorted(fields.get('capabilities', {}).items())],
                    'actions': fields.get('actions', [])}
            groups.setdefault(intent['line'], []).append(item)
    for library in document.get('libraries', []):
        fields = library['fields']
        intent = fields['intent']
        item = {'id': library['id'], 'point': library['point'], 'api': library['api'],
                'status': library['status'], 'choose_when': intent['choose_when'],
                'gives_up': intent['gives_up'], 'skill_section': fields['skill_section'],
                'templates': fields['templates'], 'provenance': library['provenance'],
                'library': fields['entries']}
        groups.setdefault(intent['line'], []).append(item)
    return [{'intent': line, 'contributions': sorted(items, key=lambda item: item['id'])}
            for line, items in sorted(groups.items())]


def contribution_receipt_labels(snapshot: Any, receipt: Mapping[str, Any] | None = None, *,
                                expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Project CC-14 evidence without changing admission or capability status.

    ``expected`` must come from the caller's independent proof record, never be
    derived from the supplied receipt. This function checks matching bytes and
    scope; it does not authenticate an installation or discover proof files.
    A receipt proves the kit's first CPU step, not a whole schedule or live GPU.
    """
    document = snapshot.as_dict()
    labels = {'combination_status': 'untested',
              'cost': {'declared_evaluations_per_step': list(document['cost']),
                       'measured_additional_evaluations': None},
              'testkit': None}
    if receipt is None:
        return labels
    if not isinstance(expected, Mapping) or set(expected) != {
            'receipt_digest', 'kit_sha256', 'engine', 'adapters'}:
        raise ValueError('test-kit receipt requires an independent expected proof identity')

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode()).hexdigest()

    def require_hash(value, name):
        if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
            raise ValueError(f'test-kit {name} must be a full SHA256')

    selected = sorted(document['selected'])
    require_hash(expected['receipt_digest'], 'expected receipt identity')
    require_hash(expected['kit_sha256'], 'expected kit identity')
    adapters = expected['adapters']
    if not isinstance(adapters, Mapping) or sorted(adapters) != selected:
        raise ValueError('test-kit expected adapters must match the admitted selection')
    for owner, adapter in adapters.items():
        if not isinstance(adapter, Mapping) or set(adapter) != {'source_tree_sha256', 'adapter_sha256', 'symbol'}:
            raise ValueError(f'test-kit adapter identity is incomplete: {owner}')
        require_hash(adapter['source_tree_sha256'], 'adapter source tree')
        require_hash(adapter['adapter_sha256'], 'adapter source')
        if not isinstance(adapter['symbol'], str) or not adapter['symbol']:
            raise ValueError(f'test-kit adapter symbol is missing: {owner}')

    def check(probe, owners):
        if not isinstance(probe, Mapping):
            raise ValueError('test-kit receipt must be an object')
        payload = {key: value for key, value in probe.items() if key != 'receipt_digest'}
        if probe.get('receipt_digest') != digest(payload):
            raise ValueError('test-kit receipt digest mismatch')
        if type(probe.get('api')) is not int or probe['api'] != 1:
            raise ValueError('test-kit receipt API is unsupported')
        if probe.get('status') != 'verified compiles' or probe.get('findings') != []:
            raise ValueError('test-kit receipt does not verify compilation')
        if probe.get('snapshot_digest') != snapshot.digest or probe.get('selected') != owners:
            raise ValueError('test-kit receipt differs from the admitted job or selection')
        if (probe.get('kit_sha256') != expected['kit_sha256']
                or probe.get('engine') != expected['engine']
                or probe.get('adapters') != {owner: adapters[owner] for owner in owners}):
            raise ValueError('test-kit kit, engine or adapter identity mismatch')
        observed = probe.get('observed')
        if not isinstance(observed, Mapping) or any(
                type(observed.get(key)) is not int or observed[key] < 0
                for key in ('model_calls', 'baseline_model_calls')):
            raise ValueError('test-kit receipt has no measured model-call counts')
        extra = observed['model_calls'] - observed['baseline_model_calls']
        declared = sum(document['footprints'][owner]['cost'][0] for owner in owners)
        if extra != declared:
            raise ValueError('test-kit measured first-step cost differs from admission')
        if observed.get('worker_routes_reachable') is not False:
            raise ValueError('test-kit receipt does not show unreachable worker HTTP routes')
        limits = probe.get('limits')
        if not isinstance(limits, list) or not limits or any(not isinstance(item, str) or not item for item in limits):
            raise ValueError('test-kit receipt must retain its proof limitations')
        return extra

    extra = check(receipt, selected)
    if receipt['receipt_digest'] != expected['receipt_digest']:
        raise ValueError('test-kit receipt differs from the independently recorded proof')
    individuals = receipt.get('individual_measurements')
    expected_groups = [[owner] for owner in selected] if len(selected) > 1 else []
    if not isinstance(individuals, list) or len(individuals) != len(expected_groups):
        raise ValueError('test-kit receipt lacks individual contribution measurements')
    for probe, owners in zip(individuals, expected_groups, strict=True):
        check(probe, owners)
    labels['combination_status'] = 'verified'
    labels['cost']['measured_additional_evaluations'] = {'step_index': 0, 'value': extra,
                                                       'scope': 'tiny CPU test-kit step'}
    labels['testkit'] = {'receipt_digest': receipt['receipt_digest'],
                        'scope': 'verified compilation in the CPU test kit',
                        'limits': list(receipt['limits'])}
    return labels


def _socket_receipt_labels(snapshot: Any) -> dict[str, Any]:
    """Read proof indexed by snapshot digest in the host's steerable_motion.testkit_proofs fact.

    Each record supplies a receipt and an independently recorded expected
    identity. Missing or invalid evidence leaves the combination untested.
    """
    extensions = getattr(facts(), 'extension_facts', {})
    proofs = extensions.get('steerable_motion.testkit_proofs') if isinstance(extensions, Mapping) else None
    proof = proofs.get(snapshot.digest) if isinstance(proofs, Mapping) else None
    if isinstance(proof, Mapping):
        try:
            return contribution_receipt_labels(snapshot, proof.get('receipt'), expected=proof.get('expected'))
        except (ValueError, TypeError):
            # Proof labels are advisory. A bad receipt must not change admission.
            pass
    return contribution_receipt_labels(snapshot)


IMAGE_REFERENCE_CAPACITY = _BUILDER_SLOT_VALUES["image"]
VIDEO_REFERENCE_CAPACITY = _BUILDER_SLOT_VALUES["video"]
CHARACTER_SWAP_REPOSITORY = "akatz-ai/MiniMax-H3-Character-Swap-LoRA"
CHARACTER_SWAP_REVISION = "62407e0cc8089c363abd9ce4b0b27662abb237af"
CHARACTER_SWAP_FILENAME = "h3_character_swap_pro4500_1000.safetensors"
CHARACTER_SWAP_SHA256 = "4b2a3f420ae804c0aa3422761ff84dbd1bf52eef6900ffab6d2e66df63cb4e79"
# Pinned Hugging Face resolve HEAD: x-linked-size, x-linked-etag, x-repo-commit.
CHARACTER_SWAP_SIZE_BYTES = 155110320
PIKA_REF2VA_FILENAME = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"
TURBO_FILENAME = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
_T9_MODEL_SUBSTITUTE_MODE = "deterministic_cpu_model_boundary_v1"
_T9_MODEL_SUBSTITUTE_PURPOSE = "h3_character_swap_public_runtime_cpu_acceptance_v1"
_CANDIDATE_MANIFEST_SCHEMA = "astrid-h3-candidate-source-manifest/v1"
_T9_FIXTURE_RELATIVE_PATH = "tests/fixtures/h3_cpu/approved_character_swap_cpu_boundary.py"


def _validated_synthetic_fixture_path(substitute: Mapping[str, Any], source_files: Mapping[str, Any]) -> Path:
    """Resolve the explicitly pinned fixture independently of installed code."""
    raw_path = substitute.get("source_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("approved T9 fixture source is unavailable or aliased")
    path = Path(raw_path)
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or any(parent.is_symlink() for parent in path.parents)
            or path.resolve(strict=True) != path):
        raise ValueError("approved T9 fixture source is unavailable or aliased")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if source_files.get(_T9_FIXTURE_RELATIVE_PATH) != digest:
        raise ValueError("T9 fixture source does not match the selected candidate pin")
    if substitute.get("source_sha256") != "sha256:" + digest:
        raise ValueError("T9 profile source digest differs from the approved fixture")
    return path


def _character_swap_asset_identity() -> tuple[str, int]:
    """Return the production LoRA pin, or a source-bound T9 test asset digest.

    Production callers do not need an environment setting and always receive
    ``CHARACTER_SWAP_SHA256``. The override exists only for the explicit,
    synthetic CPU boundary. It verifies the candidate manifest, the exact
    fixture source, and the synthetic file against the readiness profile's
    digest-bound model-root inventory before returning a different digest.
    """
    raw_profile = os.environ.get("ASTRID_H3_T9_MODEL_SUBSTITUTE_PROFILE")
    if raw_profile is None:
        return CHARACTER_SWAP_SHA256, CHARACTER_SWAP_SIZE_BYTES
    if not raw_profile:
        raise ValueError("T9 model substitute profile path is empty")

    profile_path = Path(raw_profile)
    if not profile_path.is_absolute() or profile_path.is_symlink() or not profile_path.is_file():
        raise ValueError("T9 model substitute profile must be an absolute regular non-symlink file")
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("T9 model substitute profile is unreadable") from exc
    if not isinstance(profile, Mapping):
        raise ValueError("T9 model substitute profile must be an object")
    if profile.get("schema_version") != "hc03-worker-readiness.v1" or profile.get("status") != "ready":
        raise ValueError("T9 model substitute profile is not a ready profile")
    substitute = profile.get("t9_model_substitute")
    if not isinstance(substitute, Mapping) or (
        substitute.get("approved") is not True
        or substitute.get("mode") != _T9_MODEL_SUBSTITUTE_MODE
        or substitute.get("purpose") != _T9_MODEL_SUBSTITUTE_PURPOSE
    ):
        raise ValueError("T9 model substitute profile does not identify the approved synthetic boundary")

    candidate_raw = os.environ.get("ASTRID_H3_CANDIDATE_MANIFEST")
    if not isinstance(candidate_raw, str) or not candidate_raw:
        raise ValueError("T9 digest override requires ASTRID_H3_CANDIDATE_MANIFEST")
    candidate_path = Path(candidate_raw)
    if not candidate_path.is_absolute() or candidate_path.is_symlink() or not candidate_path.is_file():
        raise ValueError("T9 candidate manifest must be an absolute regular non-symlink file")
    if substitute.get("candidate_manifest_path") != str(candidate_path.resolve(strict=True)):
        raise ValueError("T9 profile candidate manifest path differs from the selected candidate")
    candidate_bytes = candidate_path.read_bytes()
    candidate_digest = hashlib.sha256(candidate_bytes).hexdigest()
    if substitute.get("candidate_manifest_sha256") != candidate_digest:
        raise ValueError("T9 profile candidate manifest digest differs from the selected candidate")
    try:
        candidate = json.loads(candidate_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError("T9 candidate manifest is invalid JSON") from exc
    if not isinstance(candidate, Mapping) or (
        candidate.get("schema") != _CANDIDATE_MANIFEST_SCHEMA
        or candidate.get("synthetic_inference") is not True
        or candidate.get("synthetic_inference_classification") != "synthetic-inference-only"
    ):
        raise ValueError("T9 digest override requires a synthetic-only H3 candidate manifest")
    source_files = candidate.get("source_files")
    if not isinstance(source_files, Mapping):
        raise ValueError("T9 candidate manifest has no source file pins")

    astrid_root = Path(__file__).resolve().parents[4]
    _validated_synthetic_fixture_path(substitute, source_files)

    for relative in (
        "astrid/packs/steerable_motion/shared/generation.py",
        "astrid/packs/steerable_motion/shared/compile.py",
    ):
        path = astrid_root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"T9 source pin target is unavailable or aliased: {relative}")
        if source_files.get(relative) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"T9 source file does not match the selected candidate pin: {relative}")

    model_asset = substitute.get("model_asset")
    if not isinstance(model_asset, Mapping) or model_asset.get("name") != CHARACTER_SWAP_FILENAME:
        raise ValueError("T9 model asset must name the pinned Character Swap LoRA")
    digest_value = model_asset.get("sha256")
    if not isinstance(digest_value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest_value):
        raise ValueError("T9 model asset digest is malformed")
    size = model_asset.get("size")
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("T9 model asset size is malformed")
    if size <= 0:
        raise ValueError("T9 model asset size must be positive")
    if model_asset.get("subdir") != "loras":
        raise ValueError("T9 model asset must be bound under the loras directory")

    launch = profile.get("launch")
    model_root = launch.get("model_root") if isinstance(launch, Mapping) else None
    if not isinstance(model_root, Mapping):
        raise ValueError("T9 profile has no digest-bound model root")
    try:
        bound_model_root = facts().bind_model_root(model_root)
    except ValueError as exc:
        raise ValueError("T9 model-root inventory is not an exact file binding") from exc
    if bound_model_root.qualification_identity is not None:
        raise ValueError("T9 synthetic model root must not claim a deployment qualification identity")
    matches = [
        row for row in bound_model_root.inventory
        if row.get("name") == CHARACTER_SWAP_FILENAME
        and row.get("subdir") == "loras"
    ]
    if len(matches) != 1:
        raise ValueError("T9 model-root inventory must contain exactly one Character Swap LoRA")
    row = matches[0]
    model_path = bound_model_root.path / "loras" / CHARACTER_SWAP_FILENAME
    if model_path.is_symlink() or not model_path.is_file():
        raise ValueError("T9 synthetic Character Swap LoRA is unavailable or aliased")
    actual_digest = "sha256:" + hashlib.sha256(model_path.read_bytes()).hexdigest()
    actual_size = model_path.stat().st_size
    if (
        digest_value != actual_digest
        or size != actual_size
        or row.get("sha256") != actual_digest
        or row.get("size") != actual_size
    ):
        raise ValueError("T9 synthetic LoRA does not match its profile and model-root inventory")
    return actual_digest.removeprefix("sha256:"), actual_size


def character_swap_asset_sha256() -> str:
    """Return the existing source-validated production or T9 fixture digest."""
    return _character_swap_asset_identity()[0]


def character_swap_asset_size_bytes(digest: str) -> int | None:
    """A production size never describes a synthetic structural-test digest."""
    if digest == CHARACTER_SWAP_SHA256:
        return CHARACTER_SWAP_SIZE_BYTES
    if os.environ.get('ASTRID_H3_T9_MODEL_SUBSTITUTE_PROFILE') is None:
        return None  # An explicit structural test may supply only a digest.
    validated_digest, size = _character_swap_asset_identity()
    if digest != validated_digest:
        raise ValueError('Character Swap size does not match the validated asset digest')
    return size


def _h3_locked_urls() -> dict[str, Any]:
    return dict(facts().locked_models())


def _locked_asset(models: Mapping[str, Any], destination: str, *,
                  preserve_revision: bool = False, **kwargs: Any) -> Any:
    """A ModelAsset carrying the lock's own url, digest and size."""
    from vibecomfy.templates import ModelAsset
    model = models[destination] if destination in models else None
    url = _required_locked_url(models, destination)
    digest = model.sha256.removeprefix("sha256:")
    if preserve_revision and model.revision is not None:
        kwargs['hf_revision'] = model.revision
    return ModelAsset(url=url, sha256=digest, size_bytes=model.bytes, **kwargs)


def _required_locked_url(models: Mapping[str, Any], destination: str) -> str:
    model = models.get(destination)
    if model is None:
        raise ValueError(f"H3 model lock is missing destination: {destination}")
    if (model.url is not None or not isinstance(model.repository, str) or not model.repository
            or not isinstance(model.path, str) or not model.path
            or not isinstance(model.revision, str)
            or not re.fullmatch(r"[0-9a-f]{40}", model.revision)):
        raise ValueError(f"H3 model lock entry must have a pinned Hugging Face source: {destination}")
    return f"https://huggingface.co/{model.repository}/resolve/{model.revision}/{model.path}"


def generation_timing(duration: Fraction | int | float) -> dict[str, Any]:
    frames = frame_index(duration, "output.duration")
    length = _JOB_LENGTH_FRAME_VALUES
    if frames < length["min"] or frames > length["max"]:
        raise ValueError("job length frames 5..3600: requested duration exceeds the node grid")
    raw = smallest_h3_run_at_least(frames)
    if raw > length["max"]:
        raise ValueError("job length frames 5..3600: requested duration exceeds the node grid")
    return {"fps": 24, "requested_frames": frames, "raw_frames": raw,
            "trim_tail_frames": raw - frames, "duration": frames / 24}


def still_chunk(frame: int) -> list[int]:
    """Return the complete H3 1,4,4,4,4 time chunk containing a frame.

    The canonical group arithmetic has one home in ``h3.timing``; this name is
    the still-placement view of it, so a chunk and a latent cell never disagree.
    """
    return list(temporal_group_span(frame))


def still_frame_mask(stills: list[Mapping[str, Any]], *, raw_frames: int) -> list[float]:
    """Keep whole chunk holds, including padding, without freezing frame holds."""
    if type(raw_frames) is not int or raw_frames < 1:
        raise ValueError("still mask requires a positive sampled frame count")
    values = [1.0] * raw_frames
    for row in stills:
        frame = row["requested_frame"]
        chunk = still_chunk(frame)
        if row.get("snapped_chunk") != chunk or chunk[1] > raw_frames:
            raise ValueError(f"{row['id']}: still chunk differs from the sampled canvas")
        if row["hold"] == "chunk":
            values[chunk[0]:chunk[1]] = [0.0] * (chunk[1] - chunk[0])
        elif row["hold"] != "frame":
            raise ValueError(f"{row['id']}: hold must be chunk or frame")
    return values


def bind_still_guides(stills: list[Mapping[str, Any]], bindings: Mapping[str, str]
                      ) -> tuple[Mapping[str, Any], ...]:
    """Give frame holds soft context through CC-4's existing ordered guide chain.

    These are builder inputs derived from exact occurrences. They are never
    additional authored guide occurrences or additional reference slots.
    """
    return tuple({"occurrence": row["occurrence"], "id": row["id"],
                  "modality": "image", "status": "soft", "binding": bindings[row["occurrence"]],
                  "requested_at": row["requested_at"], "resolved_frame": row["requested_frame"],
                  "source_range": [row["source_offset"], row["source_offset"] + 1],
                  "retained_image_frames": 1, "audio_crop": None}
                 for row in stills if row["hold"] == "frame")


def serialize_prompt(prompt: str | list[Mapping[str, Any]]) -> str:
    """Lower resolved 24-fps shot spans once, following the pinned H3 prompt guide.

    The opening shot has no timestamp; later start times strictly increase.
    End frames stay in the sealed job, not in the model's soft prompt syntax.
    """
    if isinstance(prompt, str):
        return prompt
    groups: dict[int, list[str]] = {}
    for segment in sorted(prompt, key=lambda row: row["interval"][0]):
        groups.setdefault(segment["interval"][0], []).append(segment["text"])
    shots: list[str] = []
    if 0 not in groups:
        shots.append("[Shot 1] No opening is specified.")
    for frame, texts in groups.items():
        prefix = f"[Shot {len(shots) + 1}]"
        if frame:
            # Convert exact frame ticks to nearest millisecond without floats.
            milliseconds = (frame * 1000 + 12) // 24
            minutes, remainder = divmod(milliseconds, 60_000)
            seconds, millis = divmod(remainder, 1000)
            prefix += f" At {minutes:02d}:{seconds:02d}.{millis:03d},"
        shots.append(prefix + " " + "; ".join(texts))
    return "\n".join(shots)


@dataclass(frozen=True)
class GenerationInputs:
    canvas: Mapping[str, Any]
    placed: tuple[Mapping[str, Any], ...]
    grants: tuple[Mapping[str, Any], ...]
    conditioning: tuple[Mapping[str, Any], ...]
    prompt: str | list[Mapping[str, Any]]
    model: Mapping[str, Any]
    sampling: Mapping[str, Any]
    passes: tuple[Mapping[str, Any], ...] = ()
    branches: tuple[Mapping[str, Any], ...] = ()
    contribution_snapshot: Mapping[str, Any] | None = None
    socket_assembly: Mapping[str, Any] | None = None
    guides: tuple[Mapping[str, Any], ...] = ()
    controls: tuple[Mapping[str, Any], ...] = ()



def generation_inputs_from_bindings(*, references: list[str], prompt: str, frames: int,
                                    model: str, steps: int, seed: int,
                                    canvas_size: tuple[int, int] = DEFAULT_SIZE,
                                    sampler: str = "res_multistep", guidance: float = 0.95,
                                    scheduler: str = "simple", video_references: list[dict[str, Any]] | None = None,
                                    audio_references: list[dict[str, Any]] | None = None,
                                    adapter_strength: float | None = None, turbo_enabled: bool = True,
                                    character_swap_sha256: str = CHARACTER_SWAP_SHA256,
                                    turbo_filename: str = PIKA_REF2VA_FILENAME,
                                    video_shift: float = 12.0, audio_shift: float = 3.0,
                                    masked_edit: dict[str, Any] | None = None) -> GenerationInputs:
    """Adapt the existing binding interface while callers migrate to resolved inputs."""
    rows = []
    for i, binding in enumerate(references):
        rows.append({"occurrence": binding, "modality": "image", "trim": None,
                     "input_binding": {"binding": binding, "port": f"ref_images.ref_image_{i}"}, "tag": f"<Picture {i + 1}>"})
    audio_index = 0
    for i, reference in enumerate(video_references or []):
        input_binding = dict(reference)
        input_binding.setdefault("binding", f"video_reference_{i}")
        input_binding["port"] = f"ref_videos.ref_video_{i}"
        if input_binding.get("audio", True):
            audio_index += 1
            input_binding["soundtrack"] = {"port": f"ref_video_audios.ref_video_audio_{i}", "tag": f"<Audio {audio_index}>"}
        rows.append({"occurrence": input_binding["binding"], "modality": "video", "trim": None,
                     "input_binding": input_binding, "tag": f"<Video {i + 1}>"})
    for i, reference in enumerate(audio_references or []):
        input_binding = dict(reference)
        input_binding.setdefault("binding", f"audio_reference_{i}")
        input_binding["port"] = f"ref_audios.ref_audio_{i}"
        audio_index += 1
        rows.append({"occurrence": input_binding["binding"], "modality": "audio", "trim": input_binding.get("resolved_range"),
                     "input_binding": input_binding, "tag": f"<Audio {audio_index}>"})
    return GenerationInputs(
        canvas={"width": canvas_size[0], "height": canvas_size[1], "frames": frames},
        placed=({"occurrence": "legacy-source", "input_binding": masked_edit["source_binding"],
                 "start_time": masked_edit["start_time"], "frame_count": masked_edit["frame_load_cap"]},) if masked_edit else (),
        grants=({"stream": "video", "interval": [0, masked_edit["frame_load_cap"]],
                 "source_occurrence": "legacy-source", "region_raster": {"input_binding": masked_edit["mask_binding"],
                 "channel": masked_edit["mask_channel"], "kind": masked_edit.get("mask_kind", "image"),
                 "sampler_strength": masked_edit.get("strength", 1)}, "strength": masked_edit.get("strength", 1),
                 "seed": seed, "references": []},) if masked_edit else (), conditioning=tuple(rows),
        prompt=prompt, model={"base": model, "turbo_filename": turbo_filename, "adapter": ({"id": CHARACTER_SWAP_ID, "strength": adapter_strength,
                              "sha256": character_swap_sha256,
                              "size_bytes": character_swap_asset_size_bytes(character_swap_sha256)} if adapter_strength is not None else None)},
        sampling={"steps": steps, "seed": seed, "sampler": sampler, "guidance": guidance,
                  "scheduler": scheduler, "turbo_enabled": turbo_enabled,
                  "video_shift": video_shift, "audio_shift": audio_shift},
    )

@dataclass(frozen=True)
class _GraphLowering:
    name: str
    requires: tuple[str, ...]
    apply: Any


def _execute_graph_lowerings(lowerings: tuple[_GraphLowering, ...]):
    """Run fixed graph stages against their actual previously produced handles."""
    state: dict[str, Any] = {}
    for lowering in lowerings:
        missing = tuple(name for name in lowering.requires if name not in state)
        if missing:
            raise ValueError(f"generation graph lowering {lowering.name} requires missing handles {missing}")
        produced = lowering.apply(state)
        if not isinstance(produced, Mapping):
            raise ValueError(f"generation graph lowering {lowering.name} must return a handle mapping")
        state.update(produced)
    if "workflow" not in state:
        raise ValueError("generation graph lowerings did not produce a finalized workflow")
    return state["workflow"]


def _generation_lowerings(callbacks: Mapping[str, Any]) -> tuple[_GraphLowering, ...]:
    """Return the fixed executable graph contribution order."""
    return (
        _GraphLowering("model", (), callbacks["model"]),
        _GraphLowering("references", ("clip", "video_vae", "audio"), callbacks["references"]),
        _GraphLowering("masks", ("target", "shifted", "video_vae", "audio"), callbacks["masks"]),
        _GraphLowering("sample", ("sampling_model", "sampling_latent", "target", "video_vae", "audio"), callbacks["sample"]),
        _GraphLowering("compose", ("sampled", "video_vae", "audio"), callbacks["compose"]),
    )


def _model_asset_record(asset: Any) -> dict[str, Any]:
    row = {'name': asset.filename, 'url': asset.url, 'subdir': asset.subdir,
           'sha256': asset.sha256, 'size_bytes': asset.size_bytes}
    if asset.target_path is not None:
        row['target_path'] = asset.target_path
    if asset.hf_revision is not None:
        row['hf_revision'] = asset.hf_revision
    if asset.gated:
        row['gated'] = True
    return row


def select_native_model_pins(locked_models: Mapping[str, Any], job: Mapping[str, Any], *,
                             captured_models: list[Mapping[str, Any]] | None = None,
                             captured_turbo_name: str | None = None,
                             continuation: bool = False) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Pure single native selection authority for admission and graph building.

    Host lock values and the selected job are explicit inputs. Captured bundle
    inventory is supplied as data by its existing loader, never loaded here.
    """
    from vibecomfy.templates import ModelAsset
    sampling, model = job['sampling'], job['model']
    turbo_enabled = sampling.get('turbo_enabled', sampling.get('turbo', {}).get('enabled', True))
    turbo_filename = model.get('turbo_filename', PIKA_REF2VA_FILENAME)
    if captured_models is not None:
        asset = locked_models['loras/' + turbo_filename]
        row = {'name': turbo_filename, 'url': _required_locked_url(locked_models, 'loras/' + turbo_filename),
               'subdir': 'loras', 'sha256': asset.sha256.removeprefix('sha256:'),
               'size_bytes': asset.bytes, 'hf_revision': asset.revision}
        return {}, {str(index): dict(row if item.get('name') == captured_turbo_name else item)
                    for index, item in enumerate(captured_models)}
    adapters = model.get('adapters', [model['adapter']] if model.get('adapter') else [])
    adapter = adapters[0] if adapters else None
    adapter_strength = adapter.get('strength', 1) if adapter else None
    character_swap_sha256 = adapter.get('sha256', CHARACTER_SWAP_SHA256) if adapter else CHARACTER_SWAP_SHA256
    names = {
        "model": ("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        "clip": ("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        "video_vae": ("vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
        "audio_vae": ("vae", "minimax_h3_audio_vae_fp32.safetensors"),
    }
    model_assets = {
        key: _locked_asset(locked_models, f"{subdir}/{name}", subdir=subdir)
        for key, (subdir, name) in names.items()
    }
    if turbo_enabled:
        model_assets["turbo_lora"] = _locked_asset(
            locked_models, f"loras/{turbo_filename}", filename=turbo_filename, subdir="loras",
            preserve_revision=continuation)
    if adapter_strength is not None:
        model_assets["character_swap_lora"] = ModelAsset(
            filename=CHARACTER_SWAP_FILENAME,
            url=(f"https://huggingface.co/{CHARACTER_SWAP_REPOSITORY}/resolve/"
                 f"{CHARACTER_SWAP_REVISION}/{CHARACTER_SWAP_FILENAME}"),
            subdir="loras",
            sha256=character_swap_sha256,
            hf_revision=CHARACTER_SWAP_REVISION,
            size_bytes=adapter.get("size_bytes", CHARACTER_SWAP_SIZE_BYTES if character_swap_sha256 == CHARACTER_SWAP_SHA256 else None),
        )
    return names, {key: _model_asset_record(asset) for key, asset in model_assets.items()}


def native_runtime_requirements() -> dict[str, Any]:
    """The existing worker contract, shared by admission and graph emission."""
    return {
        "comfy_commit": facts().comfy_commit(),
        "comfy_version": "==0.36.0",
        "packages": {"torch": "==2.10.0+cu130", "comfy-kitchen": "==0.2.35", "comfy-aimdo": "==0.5.5"},
        "launch_flags": ["--use-ck-attention", "--disable-comfy-compiler"],
    }


def _branch_specs(branches: Any) -> tuple[Mapping[str, Any], ...]:
    """Keep branch identity and encoder selection explicit before graph building."""
    branches = branches or ({"encoder": "Omni"},)
    if not isinstance(branches, (tuple, list)):
        raise ValueError("generation branches must be an array")
    seen = set()
    for index, branch in enumerate(branches):
        if not isinstance(branch, Mapping):
            raise ValueError(f"branch {index} must be an object")
        identifier = branch.get("id", f"branch-{index}")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"branch {index} requires a nonempty id")
        if identifier in seen:
            raise ValueError(f"duplicate branch id: {identifier}")
        seen.add(identifier)
        if branch.get("encoder") not in ("Omni", "FirstFrame"):
            raise ValueError(f"unsupported branch encoder: {branch.get('encoder')!r}")
        # No previous compiler consumed these optional arrangement fields. Do
        # not silently discard them while adding the multi-encoder path.
        if branch.get("region") is not None or branch.get("transform") is not None:
            raise ValueError(f"branch {identifier}: region and transform require a declared arrangement")
    return tuple(branches)


def _ordered_socket_providers(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    pending = {row['id']: row for row in document['providers'] if row['id'] in document['selected']}
    result = []
    while pending:
        ready = [key for key, row in pending.items()
                 if not set(row['fields'].get('dependencies', ())).intersection(pending)]
        if not ready:
            raise ValueError(f"provider dependency cycle: {', '.join(sorted(pending))}")
        for key in sorted(ready):
            result.append(pending.pop(key))
    return result


def _validate_pair_targets(label: str, pair: Mapping[str, Any], branches: tuple[Mapping[str, Any], ...]) -> None:
    """A pair joins exactly the job's two Omni branches, each named by one declared id."""
    ids = [row.get('id', f'branch-{index}') for index, row in enumerate(branches)]
    for role in ('a', 'b'):
        if ids.count(pair[role]) != 1:
            raise ValueError(f"{label}: pair {role.upper()} target {pair[role]!r} is absent or ambiguous")
    if len(ids) != 2:
        raise ValueError(f"{label}: a pair join replaces the default join of exactly two branches, "
                         f"not {len(ids)}")
    for row in branches:
        if row['encoder'] != 'Omni':
            raise ValueError(f"{label}: branch {row.get('id')} encoder {row['encoder']!r} has no "
                             f"reference slots to blend; use Omni")


def prepare_socket_assembly(snapshot: Any, job: Mapping[str, Any], *,
                            frame_map: tuple[int, ...], arrangement: str,
                            kept_frames: tuple[int, ...] = (),
                            kept_audio_samples: tuple[tuple[int, int], ...] = ()) -> dict[str, Any]:
    """Resolve admitted data once, without provider imports or re-admission."""
    from providers.contributions import (
        SOCKET_OUTPUTS,
        _binding_key,
        resolve_provider_parameters,
        validate_lowering_records,
        validate_socket_data,
        validate_socket_value,
    )
    from .timing import convert_clock_parameter, validate_loop_time_map

    document = snapshot.as_dict()
    lowerings: list[dict[str, Any]] = []
    mask_claims: list[dict[str, Any]] = []
    parameters_by_owner: dict[str, Any] = {}
    assembly = {'arrangement': arrangement, 'frame_map': list(frame_map),
                'lowerings': lowerings, 'mask_claims': mask_claims, 'parameters': parameters_by_owner,
                'receipt_labels': _socket_receipt_labels(snapshot)}
    branches = _branch_specs(job.get('branches', ()))
    branch_ids = {row.get('id', f'branch-{index}') for index, row in enumerate(branches)}
    if any(row['encoder'] == 'FirstFrame' for row in branches):
        references = job['conditioning']
        if len(references) != 1 or references[0]['modality'] != 'image':
            raise ValueError('FirstFrame requires exactly one image and no video or audio references')
    providers = _ordered_socket_providers(document)
    claiming = [row['id'] for row in providers if row['fields'].get('mask_claims')]
    if claiming and arrangement == 'continuation':
        conflict = next(row for row in document['capabilities']['place']['conflicts']
                        if row['features'] == ['provider mask_claims', 'captured continuation context'])
        raise ValueError(f"{', '.join(claiming)}: {' and '.join(conflict['features'])}: {conflict['reason']}; {conflict['fix']}")
    for provider in providers:
        owner, fields = provider['id'], provider['fields']
        validate_lowering_records(owner, fields)
        implemented = {record['socket'] for record in fields.get('lowerings', ())}
        missing = set(fields.get('sockets', ())).intersection(SOCKET_OUTPUTS) - implemented
        if missing:
            raise ValueError(f"{owner}: selected socket {', '.join(sorted(missing))} has no lowering")
        if not fields.get('lowerings') and not fields.get('mask_claims'):
            continue
        parameters = resolve_provider_parameters(owner, fields,
            document['job_facts'].get('parameters', {}).get(owner, {}))
        validate_socket_data(parameters, owner)
        for name, declaration in fields.get('clocks', {}).items():
            if name in parameters:
                parameters[name] = convert_clock_parameter(parameters[name], declaration,
                    canvas_frames=job['canvas']['frames'], frame_map=frame_map,
                    kept_frames=kept_frames, kept_audio_samples=kept_audio_samples,
                    path=f'{owner}.parameters.{name}')
        parameters_by_owner[owner] = parameters
        for record in fields.get('lowerings', ()):
            if record.get('branch') is not None and record['branch'] not in branch_ids:
                raise ValueError(f"{owner}.{record['id']}: selected branch is absent")
            if record['socket'] == 'conditioning_pair':
                _validate_pair_targets(f"{owner}.{record['id']}", record['pair'], branches)
            if record['socket'] == 'loop':
                validate_loop_time_map(fields['loop'], frame_map=frame_map,
                    arrangement=arrangement, path=f'{owner}.{record["id"]}')
            resolved = {}
            for port, binding in record['inputs'].items():
                if 'admitted_asset' in binding or 'audio_occurrence' in binding:
                    ident = _binding_key(owner, record['id'], port)
                    receipt = document.get('asset_bindings', {}).get(ident)
                    if 'audio_occurrence' in binding and binding['audio_occurrence'] not in parameters:
                        continue
                    if receipt is None or receipt['binding_type'] != fields['ports'][port]:
                        raise ValueError(f'{owner}.{port}: admitted asset binding is missing or has the wrong type')
                    resolved[port] = {'binding': ident, 'binding_type': receipt['binding_type']}
                    if 'loader' in binding:
                        resolved[port]['loader'] = binding['loader']
                    continue
                if 'parameter' in binding:
                    name = binding['parameter']
                    if name not in parameters:
                        raise ValueError(f'{owner}: missing lowering parameter {name}')
                    value = parameters[name]
                    if 'index' in binding:
                        if not isinstance(value, (tuple, list)) or len(value) != 2:
                            raise ValueError(f'{owner}.{name}: indexed socket parameter must be a two-value clock range')
                        value = value[binding['index']]
                    validate_socket_value(value, fields['ports'][port], f'{owner}.{record["id"]}.{port}')
                    resolved[port] = {'value': value}
                else:
                    resolved[port] = dict(binding)
            lowerings.append({**record, 'provider': owner,
                'node_id': f"socket_{owner.replace('_', '__').replace('.', '_')}_{record['id']}",
                'inputs': resolved, 'ports': dict(fields['ports'])})
            if record['socket'] == 'conditioning_pair':
                assembly['pair'] = {'provider': owner, 'lowering': record['id'], 'a': record['pair']['a'],
                                    'b': record['pair']['b'], 'node_id': lowerings[-1]['node_id'],
                                    'output': record['output'], 'report': record.get('report')}
        for claim in fields.get('mask_claims', ()):
            if claim['during'] not in parameters:
                raise ValueError(f"{owner}: missing mask time parameter {claim['during']}")
            strength = claim['strength']
            if isinstance(strength, str):
                if strength not in parameters:
                    raise ValueError(f'{owner}: missing mask strength parameter {strength}')
                strength = parameters[strength]
            if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= 1:
                raise ValueError(f'{owner}: mask strength must be between zero and one')
            mask_claims.append({'provider': owner, 'stream': claim['stream'],
                'interval': parameters[claim['during']], 'strength': strength})
    return assembly


def _apply_socket_lowerings(assembly: Mapping[str, Any], socket: str, values: Mapping[str, Any], *,
                            anchor: str | None = None, stage: str | None = None,
                            branch: str | None = None) -> dict[str, Any]:
    from vibecomfy.templates import node

    result = dict(values)
    output_key = {'conditioning': 'conditioning', 'conditioning_pair': 'conditioning',
                  'sampler_wrap': 'sampler', 'loop': 'latent'}.get(socket, socket)
    for row in assembly.get('lowerings', ()):
        if (row['socket'] != socket or row.get('anchor') != anchor or row.get('stage') != stage
                or row.get('branch') is not None and row['branch'] != branch):
            continue
        ident = row['node_id'] + (f'::{branch}' if stage == 'per_branch' else '')
        bound = {}
        for port, binding in row['inputs'].items():
            if 'binding' in binding:
                from vibecomfy.workflow_context import active_workflow

                workflow = active_workflow()
                name = binding['binding']
                loader = binding.get('loader')
                if loader is None:
                    from vibecomfy.nodes.core import LoadAudio
                    handle = LoadAudio(audio="", _id=name).out('audio')
                    workflow.register_input(name, name, 'audio', '', type='CHOICE', default='',
                                            required=True, media_semantics='audio')
                else:
                    field, output = loader['input'], loader['output']
                    handle = node(loader['class'], _id=name, _outputs=(output,),
                        _native_ports={'native_input_names': [field], 'native_input_types': ['STRING'],
                                       'native_output_names': [output],
                                       'native_output_types': [binding['binding_type']]}, **{field: ''}).out(output)
                    workflow.register_input(name, name, field, '', type='STRING', default='', required=True)
                bound[port] = handle
            else:
                bound[port] = result[binding['source']] if 'source' in binding else binding['value']
        built = node(row['node']['class'], _id=ident, _outputs=tuple(row['outputs']),
            _native_ports={'native_input_names': list(bound),
                           'native_input_types': [row['ports'][port] for port in bound],
                           'native_output_names': list(row['outputs']),
                           'native_output_types': [row['ports'][port] for port in row['outputs']]},
            **bound)
        result[output_key] = built.out(row['output'])
    return result


def _socket_mask_claims(assembly: Mapping[str, Any], stream: str, *,
                        frames: int) -> list[tuple[int, int, float]] | None:
    """Resolve one stream's restrictive claims against the sampled run.

    No claim ever grants permission: an unclaimed frame stays one, and a claim can
    only lower the frames it covers. Claims covering one frame combine by ``min``
    (the most restrictive holds), never by multiplying.
    """
    claims = [claim for claim in assembly.get('mask_claims', ()) if claim['stream'] == stream]
    if not claims:
        return None
    spans = []
    for claim in claims:
        start, end = claim['interval']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames:
            raise ValueError(
                f"provider mask claim on {stream} covers frames [{start}, {end}) outside the "
                f"sampled run of {frames} frames")
        spans.append((start, end, float(claim['strength'])))
    return spans


def _socket_mask_cells(assembly: Mapping[str, Any], stream: str, *, frames: int) -> list[float] | None:
    """Project one stream's restrictive claims onto the grid its consumer applies.

    Video claims pool to each canonical ``1,4,4,4,4`` temporal latent cell by
    ``min``, so the paired ``MiniMaxH3SetAVNoiseMask`` receives ``Tv`` uniform
    planes instead of the ``R`` sampled frames it would resample into their
    neighbours. The audio stream has its own 40 Hz tick grid and no temporal
    reducer here, so it keeps one restriction per frame.
    """
    spans = _socket_mask_claims(assembly, stream, frames=frames)
    if spans is None:
        return None
    if stream == 'video':
        from h3.masks import project_latent_grid

        # H3 owns the whole run here; the claims restrict it and never grant it.
        return list(project_latent_grid(frames=frames, grants=[(0, frames, 1.0)], holds=spans).cells)
    values = [1.0] * frames
    for start, end, strength in spans:
        for index in range(start, end):
            values[index] = min(values[index], strength)
    return values


def _socket_mask_tick_values(assembly: Mapping[str, Any], *, frames: int, ticks: int) -> list[float] | None:
    """Round frame-level audio claims onto the native 40 Hz tick grid.

    The compiler transports the audio mask on the model's own tick grid
    (``Ta = round(frames * 40 / 24)``, 1,200 samples at 48 kHz per tick), so a
    claim over ``[start, end)`` sampled frames covers samples
    ``[start * 2000, end * 2000)`` and therefore every tick that range touches at
    all: rounding is toward protection, so a partly covered tick is held. Claims
    combine by ``min``, never by multiplying.
    """
    spans = _socket_mask_claims(assembly, 'audio', frames=frames)
    if spans is None:
        return None
    values = [1.0] * ticks
    for start, end, strength in spans:
        first = start * H3_AUDIO_SAMPLES_PER_FRAME // H3_AUDIO_SAMPLES_PER_TICK
        last = min(-(-end * H3_AUDIO_SAMPLES_PER_FRAME // H3_AUDIO_SAMPLES_PER_TICK), ticks)
        for index in range(first, last):
            values[index] = min(values[index], strength)
    return values


def _socket_mask_values(assembly: Mapping[str, Any], stream: str, *, frames: int) -> list[float] | None:
    """Return the per-frame restriction raster a V2V ``source_mask`` receives.

    The pooled cell is broadcast back across its own frames, so the kept
    ``mask_temporal_reduce="max"`` reducer is an exact identity on the emitted
    raster and a granted neighbour, or a grant maximum of its own, can never
    reopen a frame a claim holds.
    """
    cells = _socket_mask_cells(assembly, stream, frames=frames)
    if cells is None or stream != 'video':
        return cells
    from h3.masks import broadcast_latent_cells

    return broadcast_latent_cells(cells, frames=frames)


def _mask_planes(values: list[float], *, width: int, height: int, ident: str):
    """Chain one uniform float plane per value into the single ``ident`` MASK."""
    from itertools import groupby

    from vibecomfy.nodes.core import ImageBatch, MaskToImage, RepeatImageBatch, SolidMask
    from vibecomfy.templates import node

    combined = None
    for index, (value, run) in enumerate(groupby(values)):
        count = sum(1 for _ in run)
        plane = f'{ident}_{index}'
        mask = SolidMask(value=value, width=width, height=height, _id=plane)
        image = MaskToImage(mask=mask.out('MASK'), _id=f'{plane}_image').out('IMAGE')
        if count > 1:
            image = RepeatImageBatch(image=image, amount=count, _id=f'{plane}_repeat').out('IMAGE')
        combined = image if combined is None else ImageBatch(
            image1=combined, image2=image, _id=f'{plane}_join').out('IMAGE')
    return node('ImageToMask', _outputs=('MASK',), image=combined,
                channel='red', _id=ident).out('MASK')


def _socket_mask(assembly: Mapping[str, Any], stream: str, *, frames: int,
                 width: int, height: int):
    """Build a float mask of restrictions; an unclaimed cell remains one.

    These are compiler-owned core nodes, not a provider mask writer. Float
    masks stay in the graph instead of passing through an 8-bit image file.
    """
    values = _socket_mask_values(assembly, stream, frames=frames)
    if values is None:
        return None
    return _mask_planes(values, width=width, height=height, ident=f'socket_mask_{stream}')


def _socket_latent_mask(assembly: Mapping[str, Any], *, frames: int, canvas: Mapping[str, Any]):
    """Build the paired setter's video mask: one uniform plane per latent cell.

    ``MiniMaxH3SetAVNoiseMask`` resizes the mask it is given onto the latent grid
    by trilinear interpolation, so the ``R`` sampled frames let one restricted
    frame bleed into its neighbours (a hold on frame 17 of a 22-frame run arrives
    as ``3/14``, not zero). ``Tv`` uniform planes at the pinned 16x16
    pixels-per-latent-cell grid are already that node's own grid, so the resize
    has nothing left to interpolate and the restriction arrives exactly.
    """
    values = _socket_mask_cells(assembly, 'video', frames=frames)
    if values is None:
        return None
    width, height = int(canvas['width']), int(canvas['height'])
    if width % H3_LATENT_PIXEL_POOL or height % H3_LATENT_PIXEL_POOL:
        raise ValueError(
            f"canvas {width}x{height} is not a whole number of "
            f"{H3_LATENT_PIXEL_POOL}x{H3_LATENT_PIXEL_POOL} latent cells")
    return _mask_planes(values, width=width // H3_LATENT_PIXEL_POOL,
                        height=height // H3_LATENT_PIXEL_POOL, ident='socket_mask_video')


def guide_crop(modality: str, frame: int, source_range: list[int], delivered_frames: int,
               *, label: str) -> dict[str, Any]:
    """Measure a guide against the delivered canvas, not the rounded sample tail.

    Source ranges are half-open native picture frames or 48 kHz PCM samples.
    A PCM trim is bounded to whole 40 Hz audio-latent ticks; no decoded
    adherence or exact output is claimed by this calculation.
    """
    if (type(frame) is not int or not 0 <= frame < delivered_frames):
        if modality == "audio":
            raise ValueError(f"{label}: guide starts past the delivered audio track or before zero")
        raise ValueError(f"{label}: guide frame is outside the delivered canvas")
    if (not isinstance(source_range, list) or len(source_range) != 2
            or any(type(t) is not int for t in source_range)
            or not 0 <= source_range[0] < source_range[1]):
        raise ValueError(f"{label}: guide requires a measured source interval")
    count = source_range[1] - source_range[0]
    if modality == "audio":
        ticks = LIMITS["guide"]["limits"]["audio_ticks_per_second"]["value"]
        remaining = round(Fraction(delivered_frames * ticks, 24)) - Fraction(frame * ticks, 24)
        available_ticks = remaining.numerator // remaining.denominator
        if available_ticks < 1:
            raise ValueError(f"{label}: guide starts past the delivered audio track")
        samples_per_tick = 48000 // ticks
        retained_samples = min(count, available_ticks * samples_per_tick)
        return {"retained_image_frames": None,
                "audio_crop": {"source_samples": count, "retained_samples": retained_samples,
                               "remaining_ticks": available_ticks,
                               "max_retained_ticks": min(available_ticks, (count + samples_per_tick - 1) // samples_per_tick),
                               "cropped": retained_samples < count}}
    if modality not in {"image", "video"}:
        raise ValueError(f"{label}: guide modality must be image, video or audio")
    if modality == "image" and count != 1:
        raise ValueError(f"{label}: image guide must be a single still")
    lattice = LIMITS["guide"]["limits"]["picture_clip_frames"]["value"]
    retained = 1 if count < lattice["first"] else lattice["first"] + ((count - lattice["first"]) // lattice["stride"]) * lattice["stride"]
    if frame + retained > delivered_frames:
        raise ValueError(f"{label}: {retained}-frame guide clip at frame {frame} would overrun the delivered canvas")
    return {"retained_image_frames": retained, "audio_crop": None}


def chain_guides(wf, guides, positive, latent, video_vae, audio_vae):
    """Lower ordered timed soft guides, sharing the same target latent."""
    from vibecomfy.nodes.core import LoadAudio, LoadImage, TrimAudioDuration
    from vibecomfy.nodes.videohelpersuite import VHS_LoadVideoFFmpeg
    from vibecomfy.templates import node

    for index, guide in enumerate(guides):
        binding = guide["binding"]
        modality = guide["modality"]
        if modality == "image":
            loader = LoadImage(image="", _id=binding)
            field = "image"
            media = loader.out("IMAGE")
        elif modality == "video":
            field = "video"
            loader = VHS_LoadVideoFFmpeg(
                custom_height=0, custom_width=0, force_rate=24, format="AnimateDiff",
                frame_load_cap=guide["retained_image_frames"],
                start_time=guide["source_range"][0] / 24, video="",
                videopreview={"hidden": False, "paused": False, "params": {}, "muted": False},
                _id=binding)
            media = loader.out("IMAGE")
        elif modality == "audio":
            field = "audio"
            loader = LoadAudio(audio="", _id=binding)
            media = TrimAudioDuration(audio=loader.out("audio"),
                                      start_index=guide["source_range"][0] / 48000,
                                      duration=guide["audio_crop"]["retained_samples"] / 48000).out("AUDIO")
        else:
            raise ValueError(f"unsupported timed guide modality {modality!r}")
        wf.register_input(binding, binding, field, "", type="CHOICE", default="", required=True, media_semantics=modality)
        if modality == "audio":
            guide_inputs = {"audio": media, "audio_vae": audio_vae}
            names, types = ["audio", "audio_vae"], ["AUDIO", "VAE"]
        else:
            guide_inputs = {"image": media, "vae": video_vae}
            names, types = ["image", "vae"], ["IMAGE", "VAE"]
        positive = node("MiniMaxH3AddGuide", _id=f"timed_guide_{index}", _outputs=("positive",),
                        _native_ports={"native_input_names": ["positive", "latent", "frame_idx", *names],
                                       "native_input_types": ["CONDITIONING", "LATENT", "INT", *types],
                                       "native_output_names": ["positive"], "native_output_types": ["CONDITIONING"]},
                        positive=positive, latent=latent, frame_idx=guide["resolved_frame"],
                        **guide_inputs).out("positive")
    return positive


@dataclass(frozen=True)
class _BridgeContext:
    sources: tuple[Mapping[str, Any], Mapping[str, Any]]
    preserve_frames: int
    raw_frames: int
    delivered_frames: int
    guide_clocks: tuple[Mapping[str, Any], ...] = ()

    node_classes = ("MiniMaxH3MaskedAVBridge", "MiniMaxH3AssembleBridgeAudio")

    @property
    def gap(self) -> tuple[int, int]:
        return self.sources[0]["interval"][1], self.sources[1]["interval"][0]

    @property
    def frame_map(self) -> tuple[int, ...]:
        origin = self.gap[0] - self.preserve_frames
        return tuple(range(origin, origin + self.raw_frames))

    @property
    def metadata(self) -> dict[str, Any]:
        return {"bridge_context": {
            "preserve_frames": self.preserve_frames, "raw_frames": self.raw_frames,
            "generated_frames": self.gap[1] - self.gap[0],
            "delivered_frames": self.delivered_frames, "frame_map": list(self.frame_map),
            "generated_raw_interval": [self.preserve_frames, self.raw_frames - self.preserve_frames],
            "generated_interval": list(self.gap),
            "owners": [{"occurrence": row["occurrence"], "interval": list(row["interval"]),
                        "source_range": [row["source_offset"], row["source_offset"] + row["interval"][1] - row["interval"][0]]}
                       for row in self.sources],
            "guides": list(self.guide_clocks),
            "assembly": "complete owners at explicit timeline offsets; no overlap or crossfade",
            "delivery": "composition restores both owners' exact pixels and PCM after mux",
        }}

    def lower_masks(self, wf, inputs, target_latent, video_vae, audio_vae):
        return _masked_av_bridge(wf, self, inputs, target_latent, video_vae, audio_vae)

    def lower_compose(self, wf, inputs, state, images, audio):
        return _assemble_bridge_audio(self, state, images, audio)


def _is_bridge_job(job: Mapping[str, Any]) -> bool:
    video = sorted((row for row in job.get("placed", ()) if row.get("stream") == "video"), key=lambda row: row["interval"][0])
    return (len(video) == 2 and all(row.get("modality") == "video" for row in video)
            and video[0]["interval"][0] == 0 and video[1]["interval"][1] == job["canvas"]["frames"]
            and video[0]["interval"][1] < video[1]["interval"][0])


def _bridge_context_plan(canvas: Mapping[str, Any], placed, grants=(), *, preserve_frames: int = 39) -> _BridgeContext:
    """Map complete owners onto one raw bridge without snapping the gap.

    The native default is one shared 39-frame context. Longer whole owners do
    not need to be on the context lattice: only their selected tail/head does.
    ``preserve_frames`` is an internal common count, not a request route flag.
    """
    video = sorted((row for row in placed if row.get("stream") == "video"), key=lambda row: row["interval"][0])
    if len(video) != 2 or any(row.get("modality") != "video" for row in video):
        raise ValueError("bridge requires exactly two placed video clips")
    left, right = video
    labels = [str(row.get("id", row["occurrence"])) for row in video]
    name = " and ".join(labels)
    if type(preserve_frames) is not int or preserve_frames < 39 or (preserve_frames - 39) % 51:
        raise ValueError(f"{name}: both bridge contexts require one shared 39 + 51k frame preserve count")
    if canvas.get("fps", 24) != 24 or canvas.get("sample_rate", 48000) != 48000:
        raise ValueError(f"{name}: bridge requires prepared 24 fps and 48000 Hz clocks")
    total = canvas["frames"]
    if type(total) is not int or any(
        len(row["interval"]) != 2 or any(type(point) is not int for point in row["interval"])
        for row in video
    ):
        raise ValueError(f"{name}: bridge placement boundaries must be integer frames")
    if left["interval"][0] != 0 or right["interval"][1] != total:
        raise ValueError(f"{name}: bridge owners must bound the complete timeline; use separate jobs for outside time")
    if left["occurrence"] == right["occurrence"]:
        raise ValueError(f"{name}: bridge requires distinct occurrence identities, even for one repeated asset")
    gap = right["interval"][0] - left["interval"][1]
    if gap <= 0:
        raise ValueError(f"{name}: bridge requires a non-empty generated middle")
    for row, label in zip(video, labels, strict=True):
        count = row["interval"][1] - row["interval"][0]
        if count < preserve_frames:
            raise ValueError(f"{label}: bridge kept context requires {preserve_frames} frames on the 39 + 51k lattice; only {count} available")
        if type(row.get("source_offset")) is not int or row["source_offset"] < 0:
            raise ValueError(f"{label}: bridge requires a measured nonnegative source trim")
        audio = [item for item in placed if item.get("stream") == "audio" and item.get("occurrence") == row["occurrence"]]
        if (len(audio) != 1 or audio[0].get("interval") != [point * 2000 for point in row["interval"]]
                or audio[0].get("source_offset") != row["source_offset"] * 2000):
            raise ValueError(f"{label}: bridge requires source audio with exactly matching picture and PCM trims")
    if len(placed) != 4:
        raise ValueError(f"{name}: bridge cannot share its context with another placed owner; use two jobs")
    for grant in grants:
        if grant.get("action") != "generate" or grant.get("strength", 1) <= 0:
            continue
        scale = 2000 if grant.get("stream") == "audio" else 1
        first, last = grant["interval"]
        for row, label in zip(video, labels, strict=True):
            if max(first, row["interval"][0] * scale) < min(last, row["interval"][1] * scale):
                raise ValueError(f"{grant['id']}: bridge keeps {label} unchanged; edit the clip first, then bridge in a second job")
    raw = 2 * preserve_frames + gap
    if raw < 5 or (raw - 5) % 17 or raw > _JOB_LENGTH_FRAME_VALUES["max"]:
        raise ValueError(f"{name}: the unchanged {gap}-frame gap and shared contexts map to {raw} frames, "
                         "not a supported 5 + 17k H3 run; choose an explicit compatible gap")
    return _BridgeContext((left, right), preserve_frames, raw, total)


def _bind_bridge_inputs(state: dict[str, Any]) -> None:
    """Bind each sealed occurrence independently, including reused assets."""
    job = state["job"]
    context = _bridge_context_plan(job["canvas"], job["placed"], job["grants"])
    media = {item["occurrence_id"]: item for item in state["request"].value["media"]}
    bindings = {}
    for index, owner in enumerate(context.sources):
        item = media[owner["occurrence"]]
        count = owner["interval"][1] - owner["interval"][0]
        selected = [owner["source_offset"], owner["source_offset"] + count]
        if item.get("resolved_range") != selected:
            raise ValueError(f"{owner['id']}: bridge occurrence binding differs from its complete source trim")
        binding = f"bridge_source_{index}"
        state["paths"][binding] = state["assets"][item["asset"]]
        bindings[owner["occurrence"]] = {"input_binding": binding, "frame_count": count}
    placed = tuple({**owner, **(bindings[owner["occurrence"]] if owner["stream"] == "video" else {})}
                   for owner in job["placed"])
    state["inputs"] = replace(state["inputs"], placed=placed, grants=tuple(job["grants"]))


def build_bridge_workflow(inputs: GenerationInputs, *, preserve_frames: int = 39):
    """Lower a native two-ended initializer and complete-owner AV assembly."""
    context = _bridge_context_plan(inputs.canvas, inputs.placed, inputs.grants, preserve_frames=preserve_frames)
    for row in context.sources:
        if (not isinstance(row.get("input_binding"), str) or not row["input_binding"]
                or row.get("frame_count") != row["interval"][1] - row["interval"][0]):
            raise ValueError(f"{row.get('id', row['occurrence'])}: bridge requires a complete measured occurrence binding")
    sockets = inputs.socket_assembly or {}
    if sockets.get("mask_claims"):
        owners = ", ".join(dict.fromkeys(row["provider"] for row in sockets["mask_claims"]))
        raise ValueError(f"{owners}: provider mask_claims cannot replace the native bridge context masks; "
                         "remove the claim or use a separate job")
    if "frame_map" in sockets and list(sockets["frame_map"]) != list(context.frame_map):
        raise ValueError("bridge socket clocks do not match the sampled segment")
    guides, clocks = [], []
    for guide in inputs.guides:
        label = guide.get("id", guide.get("occurrence", "guide"))
        delivered = guide["resolved_frame"]
        local = delivered - context.frame_map[0]
        if local < 0 or local >= context.raw_frames:
            raise ValueError(f"{label}: guide is outside the sampled bridge segment; use a separate job")
        crop = guide_crop(guide["modality"], local, list(guide["source_range"]), context.raw_frames, label=label)
        guides.append({**guide, **crop, "resolved_frame": local})
        position = Fraction(local * 40, 24)
        clocks.append({"id": label, "delivered_frame": delivered, "sampled_frame": local,
                       "audio_position_ticks": {"numerator": position.numerator, "denominator": position.denominator}})
    context = replace(context, guide_clocks=tuple(clocks))
    return build_generation_workflow(replace(inputs, canvas={**inputs.canvas, "frames": context.raw_frames},
                                              guides=tuple(guides)), _placement_context=context)


def _masked_av_bridge(wf, context: _BridgeContext, inputs, target, video_vae, audio_vae):
    from vibecomfy.nodes.core import AudioConcat, ComfyMathExpression, EmptyAudio, GetImageSize, ImageFromBatch, TrimAudioDuration
    from vibecomfy.nodes.videohelpersuite import VHS_LoadVideoFFmpeg
    from vibecomfy.templates import node

    owners = {}
    for side, row in zip(("start", "end"), context.sources, strict=True):
        ident = f"bridge_{side}"
        first = row["source_offset"]
        count = row["frame_count"]
        source = VHS_LoadVideoFFmpeg(custom_width=inputs.canvas["width"], custom_height=inputs.canvas["height"],
            force_rate=24, format="AnimateDiff", frame_load_cap=first + count, start_time=0.0, video="",
            videopreview={"hidden": False, "paused": False, "params": {}, "muted": False}, _id=ident)
        wf.register_input(row["input_binding"], ident, "video", "", type="CHOICE", default="", required=True, media_semantics="video")
        size = GetImageSize(image=source.out("IMAGE"), _id=f"{ident}_size")
        checked_count = ComfyMathExpression(expression=f"{count} / (a == {first + count})",
            **{"values.a": size.out("batch_size")}, _id=f"{ident}_picture_coverage")
        pictures = ImageFromBatch(image=source.out("IMAGE"), batch_index=first,
            length=checked_count.out("INT"), _id=f"{ident}_pictures").out("IMAGE")
        # Prepared bridge sources use exact 48 kHz delivery. Require the last
        # selected sample before TrimAudioDuration can clamp or native H3 can
        # pad it. The probe lies strictly outside the selected owner interval.
        probe_buffer = EmptyAudio(duration=1.0, sample_rate=48000, channels=2, _id=f"{ident}_probe_buffer")
        probe_source = AudioConcat(audio1=source.out(2), audio2=probe_buffer.out("AUDIO"),
            direction="after", _id=f"{ident}_probe_source")
        probe = TrimAudioDuration(audio=probe_source.out("AUDIO"), start_index=((first + count) * 2000 + 48000 - 1) / 48000,
            duration=1.0, _id=f"{ident}_audio_coverage")
        checked_audio = AudioConcat(audio1=source.out(2), audio2=probe.out("AUDIO"),
            direction="after", _id=f"{ident}_checked_audio")
        sound = TrimAudioDuration(audio=checked_audio.out("AUDIO"), start_index=first / 24,
            duration=count / 24, _id=f"{ident}_audio").out("AUDIO")
        owners.update({f"{side}_frames": pictures, f"{side}_audio": sound})
    bridge = node("MiniMaxH3MaskedAVBridge", _id="bridge_context", _outputs=("latent", "middle_frames", "preserve_frames"),
        _native_ports={
            "native_input_names": ["latent", "vae", "audio_vae", "start_frames", "start_audio", "end_frames", "end_audio", "start_fps", "end_fps", "preserve_frames", "crop"],
            "native_input_types": ["LATENT", "VAE", "VAE", "IMAGE", "AUDIO", "IMAGE", "AUDIO", "FLOAT", "FLOAT", "INT", "COMBO"],
            "native_output_names": ["latent", "middle_frames", "preserve_frames"],
            "native_output_types": ["LATENT", "INT", "INT"]},
        latent=target, vae=video_vae, audio_vae=audio_vae, **owners,
        start_fps=24.0, end_fps=24.0, preserve_frames=context.preserve_frames, crop="disabled")
    return {"sampling_latent": bridge.out("latent"), "bridge_owners": owners,
            "bridge_middle_frames": bridge.out("middle_frames"), "bridge_preserve_frames": bridge.out("preserve_frames")}


def _assemble_bridge_audio(context: _BridgeContext, state, pictures, waveform):
    """Assemble complete owners on both streams, with one common raw middle."""
    from vibecomfy.nodes.core import ComfyMathExpression, GetImageSize, ImageBatch, ImageFromBatch
    from vibecomfy.templates import node

    decoded_size = GetImageSize(image=pictures, _id="bridge_decoded_size")
    checked_middle = ComfyMathExpression(expression=f"b / (a == {context.raw_frames})",
        **{"values.a": decoded_size.out("batch_size"), "values.b": state["bridge_middle_frames"]},
        _id="bridge_picture_coverage")
    middle = ImageFromBatch(image=pictures, batch_index=state["bridge_preserve_frames"],
        length=checked_middle.out("INT"), _id="bridge_generated_pictures")
    owners = state["bridge_owners"]
    first = ImageBatch(image1=owners["start_frames"], image2=middle.out("IMAGE"), _id="bridge_start_and_gap")
    full = ImageBatch(image1=first.out("IMAGE"), image2=owners["end_frames"], _id="bridge_complete_pictures")
    sound = node("MiniMaxH3AssembleBridgeAudio", _id="bridge_assemble_audio", _outputs=("audio",),
        _native_ports={
            "native_input_names": ["generated_audio", "start_audio", "end_audio", "start_frames", "end_frames", "target_frames", "preserve_frames"],
            "native_input_types": ["AUDIO", "AUDIO", "AUDIO", "IMAGE", "IMAGE", "INT", "INT"],
            "native_output_names": ["audio"], "native_output_types": ["AUDIO"]},
        generated_audio=waveform, **owners, target_frames=decoded_size.out("batch_size"),
        preserve_frames=state["bridge_preserve_frames"])
    return full.out("IMAGE"), sound.out("audio")


@dataclass(frozen=True)
class _PrefixContext:
    source: Mapping[str, Any]
    timing: ContinuationTiming
    guide_clocks: tuple[Mapping[str, Any], ...]
    anchors: tuple[Mapping[str, Any], ...] = ()

    @property
    def node_classes(self) -> list[str]:
        return ["MiniMaxH3CustomKeyframesMasked"] if self.anchors else []


def _prefix_anchor_rows(stills: list[Mapping[str, Any]], *, origin: int, context_frames: int,
                        raw_frames: int) -> list[Mapping[str, Any]]:
    """Place each suffix still's exact hold on the sampled origin's own clock.

    Delivered frames are measured against the delivered canvas; the sampled
    graph only knows the relinked segment, so every anchor moves by ``origin``.
    An anchor inside the preserved context is already protected upstream, which
    the donor node refuses as two owners of one token.
    """
    rows = []
    for row in stills:
        still = row["still"]
        local = still["requested_frame"] - origin
        if local < context_frames or local >= raw_frames:
            raise ValueError(f"{still['id']}: sampled frame {local} is outside the generated suffix "
                             f"[{context_frames}, {raw_frames}); the prefix already owns it exactly")
        rows.append({"occurrence": row["occurrence"], "id": still["id"], "binding": f"still_{row['occurrence']}",
                     "delivered_frame": still["requested_frame"], "sampled_frame": local,
                     "delivered_hold": list(still["delivered_hold"]),
                     "sampled_chunk": [value - origin for value in still["snapped_chunk"]]})
    return sorted(rows, key=lambda row: row["sampled_frame"])


def _backed_still_latent(wf, context: _PrefixContext, inputs, latent, video_vae):
    """Write every suffix still into its own sampled latent step, masked exactly.

    The donor node is pinned at 361624fb: it encodes each still and overwrites
    the complete H3 latent step that contains it, then zeroes that step in the
    video noise mask and leaves the audio stream untouched (Plan 157 LM-4, F2).
    """
    from vibecomfy.nodes.core import LoadImage
    from vibecomfy.templates import node

    positions = [row["sampled_frame"] for row in context.anchors]
    current = latent
    for row in context.anchors:
        loader = LoadImage(image="", _id=row["binding"])
        wf.register_input(row["binding"], row["binding"], "image", "", type="CHOICE", default="",
                          required=True, media_semantics="image")
        current = node("MiniMaxH3CustomKeyframesMasked", _id=f"still_anchor_{row['occurrence']}",
            _outputs=("latent",),
            _native_ports=H3_BACKED_KEYFRAMES_PORTS,
            latent=current, vae=video_vae,
            keyframe_state=json.dumps({"count": 1, "positions": [row["sampled_frame"]]},
                                      sort_keys=True, separators=(",", ":")),
            indexing="0-based", crop="disabled",
            keyframe_position_1=row["sampled_frame"], keyframe_image_1=loader.out("IMAGE")).out("latent")
    assert positions == sorted(positions)
    return current

def is_backed_suffix_still(row: Mapping[str, Any]) -> bool:
    """A timeline still whose chunk hold is an exact owner inside a generated suffix.

    These are the only additional picture owners a preserved prefix can share
    its context with: the donor's backed keyframes writer relinks each still's
    latent step, so the still never becomes a second source (Plan 157 LM-4).
    """
    return (row.get("stream") == "video" and row.get("modality") == "image"
            and (row.get("still") or {}).get("hold") == "chunk")


def build_prefix_continuation_workflow(inputs: GenerationInputs):
    """Lower one measured, unchanged AV prefix and one generated suffix.

    These are prepared occurrence bindings, not authored request flags. Public
    admission and compilation must still authenticate the job and its sources.
    The returned graph is model output; composition restores exact source pixels
    and PCM after mux. Source context is chosen from measured timeline facts.
    """
    video = [row for row in inputs.placed if row.get("stream") == "video"]
    prefix = next((row for row in video if row.get("modality") == "video"
                   and row.get("interval", [None])[0] == 0), None)
    if prefix is None:
        raise ValueError("prefix continuation requires one video prefix at frame 0")
    name = prefix.get("id", prefix["occurrence"])
    others = [row for row in inputs.placed if row.get("occurrence") != prefix["occurrence"]]
    # A timeline still with a chunk hold is an exact owner *inside* the generated
    # suffix: the donor's backed keyframes writer relinks that latent step to the
    # still, so the suffix is preserved rather than refused (Plan 157 LM-4).
    anchors = [row for row in others if is_backed_suffix_still(row)]
    refused = [row for row in others if row not in anchors]
    if refused:
        other = refused[0].get("id", refused[0]["occurrence"])
        raise ValueError(f"{other} and prefix {name}: exact placements cannot share this context; use two jobs")
    owners = [row for row in video if row.get("modality") == "video"]
    if len(owners) != 1:
        raise ValueError(f"{name}: prefix continuation requires one picture owner")
    if prefix.get("source_offset") != 0:
        raise ValueError(f"{name}: source trim must start at the prefix origin; use an explicit timeline placement")
    frames = prefix["interval"][1]
    if (type(frames) is not int or prefix.get("frame_count") != frames
            or not isinstance(prefix.get("input_binding"), str) or not prefix["input_binding"]):
        raise ValueError(f"{name}: prefix requires a measured complete source binding, without padding")
    audio = [row for row in inputs.placed if row.get("stream") == "audio"]
    if (len(audio) != 1 or audio[0].get("interval") != [0, frames * 2000]
            or audio[0].get("source_offset") != 0):
        raise ValueError(f"{name}: prefix continuation requires source audio covering the complete prefix")
    if inputs.canvas.get("fps", 24) != 24 or inputs.canvas.get("sample_rate", 48000) != 48000:
        raise ValueError(f"{name}: prefix requires the prepared 24 fps and 48000 Hz clocks")
    for grant in inputs.grants:
        end = frames * 2000 if grant.get("stream") == "audio" else frames
        first, last = grant["interval"]
        if (grant.get("action") == "generate" and grant.get("strength", 1) > 0
                and max(first, 0) < min(last, end)):
            raise ValueError(f"{grant['id']}: cannot modify continuation prefix {name}; "
                             "edit it first, then continue that result in a second job (two jobs)")
    sockets = inputs.socket_assembly or {}
    if sockets.get("mask_claims"):
        owners = ", ".join(dict.fromkeys(row["provider"] for row in sockets["mask_claims"]))
        raise ValueError(f"{owners}: provider mask_claims and captured continuation context are unsupported; "
                         "use Omni or native masked edit, or remove the claim")
    try:
        timing = plan_continuation(source_end=Fraction(frames, 24),
                                   output_duration=Fraction(inputs.canvas["frames"], 24))
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    origin = timing.source_frames - timing.context_frames
    frame_map = list(range(origin, origin + timing.raw_extension_frames))
    if "frame_map" in sockets and sockets["frame_map"] != frame_map:
        raise ValueError(f"{name}: socket clocks do not match the sampled prefix segment")
    guides, clocks = [], []
    for guide in inputs.guides:
        label = guide.get("id", guide.get("occurrence", "guide"))
        delivered = guide["resolved_frame"]
        local = delivered - origin
        if local < 0 or delivered >= timing.requested_output_frames:
            raise ValueError(f"{label}: guide is outside the sampled segment "
                             f"[{origin}, {timing.requested_output_frames}); use a separate job")
        crop = guide_crop(guide["modality"], local, list(guide["source_range"]),
                          timing.context_frames + timing.requested_new_frames, label=label)
        guides.append({**guide, **crop, "resolved_frame": local})
        # PackedLayout positions guide rows at frame * 5/3 on the audio axis;
        # only their retained length is integral. Do not round the anchor.
        audio_position = Fraction(local * 40, 24)
        clocks.append({"id": label, "delivered_frame": delivered, "sampled_frame": local,
                       "audio_position_ticks": {"numerator": audio_position.numerator,
                                                "denominator": audio_position.denominator}})
    return build_generation_workflow(
        replace(inputs, canvas={**inputs.canvas, "frames": timing.raw_extension_frames}, guides=tuple(guides)),
        _source_context=_PrefixContext(
            prefix, timing, tuple(clocks),
            tuple(_prefix_anchor_rows(anchors, origin=origin, context_frames=timing.context_frames,
                                      raw_frames=timing.raw_extension_frames))),
    )


@dataclass(frozen=True)
class _InsertContext:
    source: Mapping[str, Any]
    insert_frame: int
    preserved_frames: int
    delivered_frames: int
    raw_frames: int

    node_classes = ("MiniMaxH3ExistingVideoMaskedContext", "MiniMaxH3AssembleInterior")

    @property
    def metadata(self):
        audio_ticks = round(Fraction(self.raw_frames * 40, 24))
        audio_samples = audio_ticks * 800  # Pinned H3 decoder: 32 kHz / 40 Hz.
        return {"insert_context": {
            "occurrence": self.source["occurrence"], "insert_frame": self.insert_frame,
            "preserved_frames": self.preserved_frames, "raw_frames": self.raw_frames,
            "delivered_frames": self.delivered_frames,
            "source_range": [self.source["source_offset"],
                             self.source["source_offset"] + self.preserved_frames],
            "kept_interval": [self.insert_frame, self.insert_frame + self.preserved_frames],
            "generated_intervals": [[0, self.insert_frame],
                                    [self.insert_frame + self.preserved_frames, self.delivered_frames]],
            "frame_map": list(range(self.raw_frames)),
            "audio_position_ticks": self.insert_frame * 5 // 3,
            "decoded_audio_ticks": audio_ticks,
            "decoded_audio_samples": audio_samples,
            "generated_tail_padding_samples": max(0, round(Fraction(self.raw_frames * 32000, 24)) - audio_samples),
            "generated_tail_sample_rate": 32000,
            "delivery": "composition restores source pixels and PCM after model-output mux",
        }}

    def lower_masks(self, wf, inputs, target_latent, video_vae, audio_vae):
        return _existing_video_context(wf, self, inputs, target_latent, video_vae, audio_vae,
            insert_frame=self.insert_frame, context_frames=self.preserved_frames,
            source_frames=self.preserved_frames, start_time=self.source["source_offset"] / 24,
            node_id="insert_context")

    def lower_compose(self, wf, inputs, state, images, audio):
        return _assemble_insert(self, state, images, audio)


def _insert_context_plan(inputs: GenerationInputs) -> _InsertContext:
    """Keep the selected clip on both native AV lattices without moving it."""
    video = [row for row in inputs.placed if row.get("stream") == "video"]
    if len(video) != 1 or video[0].get("modality") != "video":
        raise ValueError("insert requires exactly one placed video occurrence")
    source = video[0]
    name = source.get("id", source["occurrence"])
    if any(row.get("occurrence") != source["occurrence"] for row in inputs.placed):
        raise ValueError(f"{name}: insert context cannot share other exact placements; use two jobs")
    first, last = source["interval"]
    delivered = inputs.canvas["frames"]
    if type(first) is not int or first <= 0 or first % 51:
        raise ValueError(f"{name}: insert offset {first} must be a positive multiple of 51 frames; "
                         "choose an explicit aligned placement, without snapping")
    if last > delivered:
        raise ValueError(f"{name}: inserted clip does not fit the target; shorten the source selection or extend the target")
    if last == delivered:
        raise ValueError(f"{name}: insert requires generated time on both sides; extend the target")
    count = last - first
    if type(count) is not int or count < 39 or (count - 39) % 51:
        lower = 39 + 51 * max(0, (int(count) - 39) // 51)
        nearest = str(lower) if count < 39 else f"{lower} or {lower + 51}"
        raise ValueError(f"{name}: selected insert has {count} frames and must contain 39 + 51k frames; "
                         f"nearest valid counts: {nearest} frames. Choose an explicit source range; "
                         "the clip will not be shortened or enlarged automatically")
    if type(source.get("source_offset")) is not int or source["source_offset"] < 0:
        raise ValueError(f"{name}: insert requires a measured source frame offset")
    audio = [row for row in inputs.placed if row.get("stream") == "audio"]
    if (len(audio) != 1 or audio[0].get("interval") != [first * 2000, last * 2000]
            or audio[0].get("source_offset") != source["source_offset"] * 2000):
        raise ValueError(f"{name}: insert requires paired source audio over the complete selected clip")
    if inputs.canvas.get("fps", 24) != 24 or inputs.canvas.get("sample_rate", 48000) != 48000:
        raise ValueError(f"{name}: insert requires the prepared 24 fps and 48000 Hz clocks")
    for grant in inputs.grants:
        scale = 2000 if grant.get("stream") == "audio" else 1
        a, b = grant["interval"]
        if (grant.get("action") == "generate" and grant.get("strength", 1) > 0
                and max(first * scale, a) < min(last * scale, b)):
            raise ValueError(f"{grant['id']}: cannot modify insert {name}; edit it first, then insert in a second job")
    sockets = inputs.socket_assembly or {}
    if sockets.get("mask_claims"):
        owners = ", ".join(dict.fromkeys(row["provider"] for row in sockets["mask_claims"]))
        raise ValueError(f"{name}: {owners} provider mask_claims cannot share insert context; "
                         "use native masked edit first or remove the claim")
    timing = generation_timing(Fraction(delivered, 24))
    if "frame_map" in sockets and sockets["frame_map"] != list(range(timing["raw_frames"])):
        raise ValueError(f"{name}: socket clocks do not match the sampled insert timeline")
    return _InsertContext(source, first, count, delivered, timing["raw_frames"])


def build_insert_workflow(inputs: GenerationInputs):
    """Lower an exact interior occurrence through the prefix's context helper."""
    context = _insert_context_plan(inputs)
    source = context.source
    if (source.get("frame_count") != context.preserved_frames
            or not isinstance(source.get("input_binding"), str) or not source["input_binding"]):
        raise ValueError(f"{source.get('id', source['occurrence'])}: insert requires a measured complete source binding")
    return build_generation_workflow(
        replace(inputs, canvas={**inputs.canvas, "frames": context.raw_frames}),
        _placement_context=context,
    )


def _is_insert_job(job: Mapping[str, Any]) -> bool:
    pictures = [row for row in job.get("placed", ()) if row.get("stream") == "video"]
    return (len(pictures) == 1 and pictures[0].get("modality") == "video"
            and pictures[0]["interval"][0] > 0
            and all(row.get("occurrence") == pictures[0]["occurrence"] for row in job["placed"]))


def _bind_insert_inputs(state):
    """Use authenticated prepared-local offsets, retaining delivered owners."""
    job = state["job"]
    source = next(row for row in job["placed"] if row["stream"] == "video")
    item = next(row for row in state["request"].value["media"] if row["occurrence_id"] == source["occurrence"])
    first, last = item["resolved_range"]
    count = source["interval"][1] - source["interval"][0]
    if last - first != count:
        raise ValueError(f"{source['id']}: prepared insert range differs from its complete owner")
    state["paths"]["source_video"] = state["assets"][item["asset"]]
    placed = tuple({**row, "source_offset": first * (2000 if row["stream"] == "audio" else 1),
                    **({"input_binding": "source_video", "frame_count": count} if row["stream"] == "video" else {})}
                   for row in job["placed"])
    state["inputs"] = replace(state["inputs"], canvas=job["canvas"], placed=placed, grants=tuple(job["grants"]))
    _insert_context_plan(state["inputs"])
    state["placement_builder"] = build_insert_workflow


def backed_still_binding(occurrence: str) -> str:
    """The managed run binding that carries one backed suffix still's image."""
    return f"still_{occurrence}"


def _bind_prefix_inputs(state) -> None:
    """Bind the measured prefix source and every backed suffix still beside it.

    The prefix stays the one picture source; each still is a managed input the
    donor's backed writer installs on its own latent step (Plan 157 LM-4).
    """
    job = state["job"]
    media = state["request"].value["media"]
    prefix = next(row for row in job["placed"]
                  if row["stream"] == "video" and row.get("modality") == "video")
    item = next(row for row in media if row["occurrence_id"] == prefix["occurrence"])
    state["paths"]["source_video"] = state["assets"][item["asset"]]
    placed = []
    for row in job["placed"]:
        if row["occurrence"] == prefix["occurrence"]:
            placed.append({**row, "input_binding": "source_video", "frame_count": prefix["interval"][1]})
        elif is_backed_suffix_still(row):
            still = next(item for item in media if item["occurrence_id"] == row.get("occurrence"))
            state["paths"][backed_still_binding(row["occurrence"])] = state["assets"][still["asset"]]
            placed.append(dict(row))
        else:
            placed.append(dict(row))
    state["inputs"] = replace(state["inputs"], placed=tuple(placed), grants=tuple(job["grants"]))


def _insert_checked_audio(waveform, *, frames: int, rate: int, ident: str, grid_samples: int | None = None):
    """Reject shortages; disclose/conform only the model's fractional tail tick."""
    from vibecomfy.nodes.core import AudioConcat, EmptyAudio, TrimAudioDuration

    end = round(Fraction(frames * rate, 24))
    needed = end if grid_samples is None else grid_samples
    buffer = EmptyAudio(duration=1.0, sample_rate=rate, channels=2, _id=f"{ident}_probe_buffer")
    probe_source = AudioConcat(audio1=waveform, audio2=buffer.out("AUDIO"),
                              direction="after", _id=f"{ident}_probe_source")
    probe = TrimAudioDuration(audio=probe_source.out("AUDIO"),
        start_index=(needed + rate - 1) / rate, duration=1.0, _id=f"{ident}_coverage")
    checked = AudioConcat(audio1=waveform, audio2=probe.out("AUDIO"),
                          direction="after", _id=f"{ident}_checked")
    if needed < end:
        # temporal_shape rounds target audio to 40 Hz. This named, bounded
        # generated tail is outside the insert and is recorded in metadata.
        # Source PCM has no such allowance and must cover every kept sample.
        checked = AudioConcat(audio1=checked.out("AUDIO"), audio2=buffer.out("AUDIO"),
                              direction="after", _id=f"{ident}_grid_tail")
    return TrimAudioDuration(audio=checked.out("AUDIO"), start_index=0.0,
                             duration=frames / 24, _id=ident).out("AUDIO")


def _insert_checked_pictures(pictures, *, frames: int, ident: str):
    from vibecomfy.nodes.core import ComfyMathExpression, GetImageSize, ImageFromBatch

    size = GetImageSize(image=pictures, _id=f"{ident}_size")
    count = ComfyMathExpression(expression=f"{frames} / (a == {frames})",
        **{"values.a": size.out("batch_size")}, _id=f"{ident}_coverage")
    return ImageFromBatch(image=pictures, batch_index=0, length=count.out("INT"), _id=ident).out("IMAGE")


def _assemble_insert(context: _InsertContext, state, pictures, waveform):
    from vibecomfy.templates import node

    pictures = _insert_checked_pictures(pictures, frames=context.raw_frames, ident="insert_decoded_pictures")
    waveform = _insert_checked_audio(waveform, frames=context.raw_frames, rate=32000, ident="insert_decoded_audio",
                                     grid_samples=round(Fraction(context.raw_frames * 40, 24)) * 800)
    assembled = node("MiniMaxH3AssembleInterior", _id="insert_assemble", _outputs=("images", "audio"),
        _native_ports={
            "native_input_names": ["continuation_images", "continuation_audio", "source_frames", "source_audio",
                                   "source_fps", "insert_frame", "preserved_frames", "fps", "crop"],
            "native_input_types": ["IMAGE", "AUDIO", "IMAGE", "AUDIO", "FLOAT", "INT", "INT", "FLOAT", "COMBO"],
            "native_output_names": ["images", "audio"], "native_output_types": ["IMAGE", "AUDIO"]},
        continuation_images=pictures, continuation_audio=waveform,
        source_frames=state["context_source_frames"], source_audio=state["context_source_audio"],
        source_fps=24.0, insert_frame=state["context_insert_frame"],
        preserved_frames=state["context_preserved_frames"], fps=24.0, crop="disabled")
    return assembled.out("images"), assembled.out("audio")


def _existing_video_context(wf, context, inputs, target, video_vae, audio_vae, *,
                            insert_frame=0, context_frames=None, source_frames=None,
                            start_time=0.0, node_id="prefix_context"):
    """Bind the pinned context node; insert will share this source preparation."""
    from vibecomfy.nodes.core import LoadAudio
    from vibecomfy.nodes.videohelpersuite import VHS_LoadVideoFFmpeg
    from vibecomfy.templates import node

    source = VHS_LoadVideoFFmpeg(
        custom_width=inputs.canvas["width"], custom_height=inputs.canvas["height"],
        force_rate=24, format="AnimateDiff",
        frame_load_cap=source_frames if source_frames is not None else context.timing.source_frames,
        start_time=start_time, video="", videopreview={"hidden": False, "paused": False, "params": {}, "muted": False},
        _id="99")
    wf.register_input(context.source["input_binding"], "99", "video", "", type="CHOICE", default="",
                      required=True, media_semantics="video")
    source_audio = source.out(2)
    if context.source.get("audio_input_binding"):
        binding = context.source["audio_input_binding"]
        sound = LoadAudio(audio="", _id=binding)
        wf.register_input(binding, binding, "audio", "", type="CHOICE", default="",
                          required=True, media_semantics="audio")
        source_audio = sound.out("audio")
    pictures = source.out("IMAGE")
    if insert_frame:
        pictures = _insert_checked_pictures(pictures, frames=source_frames, ident="insert_source_pictures")
        source_audio = _insert_checked_audio(source_audio, frames=source_frames, rate=48000, ident="insert_source_audio")
    prepared = node("MiniMaxH3ExistingVideoMaskedContext", _id=node_id,
        _outputs=("latent", "trim_frames", "insert_frame", "preserved_frames"),
        _native_ports={
            "native_input_names": ["latent", "vae", "audio_vae", "source_frames", "source_audio",
                                   "source_fps", "context_length", "crop", "audio_feather_ticks", "insert_frame"],
            "native_input_types": ["LATENT", "VAE", "VAE", "IMAGE", "AUDIO", "FLOAT", "INT", "COMBO", "INT", "INT"],
            "native_output_names": ["latent", "trim_frames", "insert_frame", "preserved_frames"],
            "native_output_types": ["LATENT", "INT", "INT", "INT"]},
        latent=target, vae=video_vae, audio_vae=audio_vae, source_frames=pictures,
        source_audio=source_audio, source_fps=24.0,
        context_length=context_frames if context_frames is not None else context.timing.context_frames,
        crop="disabled", audio_feather_ticks=8, insert_frame=insert_frame)
    return {"sampling_latent": prepared.out("latent"), "context_source_frames": pictures,
            "context_source_audio": source_audio, "context_insert_frame": prepared.out("insert_frame"),
            "context_preserved_frames": prepared.out("preserved_frames")}


def build_generation_workflow(inputs: GenerationInputs, *, _source_context: _PrefixContext | None = None,
                              _placement_context: Any = None):
    """Build ordinary H3 nodes and one muxed sink, ready for canonical emission.

    ``masked_edit`` (keys ``source_binding``, ``start_time``, ``frame_load_cap``,
    ``mask_binding``, ``mask_channel``, optional ``mask_kind="video"`` and ``strength`` in 0..1) inserts the native spatial V2V node
    between the target latent and the sampler; it also permits zero references.
    The loader remains bounded to the requested source window. Only the planned
    H3 rounding tail is extended (last video frame, silent audio, black video masks);
    a genuinely short decoded source still fails the native node's fit checks.

    Graph shape follows the admitted branches and references. Filenames remain
    managed run bindings, not graph defaults; ordered slots bind Picture 1..N
    without implicit keyframe constraints.
    """
    if (_source_context is None and _placement_context is None
            and _is_bridge_job({"placed": inputs.placed, "canvas": inputs.canvas})):
        return build_bridge_workflow(inputs)
    if _source_context is None and _placement_context is None and any(
        row.get("stream") == "video" and row.get("modality") == "video"
        and row.get("interval", [None])[0] == 0
        and row["interval"][1] < inputs.canvas["frames"] for row in inputs.placed
    ):
        return build_prefix_continuation_workflow(inputs)
    references = [row["input_binding"]["binding"] for row in inputs.conditioning if row["modality"] == "image"]
    video_references = [dict(row["input_binding"]) for row in inputs.conditioning if row["modality"] == "video"]
    audio_references = [dict(row["input_binding"]) for row in inputs.conditioning if row["modality"] == "audio"]
    branches = _branch_specs(inputs.branches)
    sockets = inputs.socket_assembly or {}
    if any(branch["encoder"] == "FirstFrame" for branch in branches) and (len(references) != 1 or video_references or audio_references):
        raise ValueError("FirstFrame requires exactly one image and no video or audio references")
    prompt = serialize_prompt(inputs.prompt)
    frames = inputs.canvas["frames"]
    model = inputs.model["base"]
    adapter = inputs.model.get("adapter")
    # Do not silently flatten a phased adapter to a full-pass MODEL patch if
    # an internal caller bypasses public request admission.
    phase = LIMITS["LoRA"]["shared_fields"]["phase"]
    adapter_phase = None
    if adapter is not None and "phase" in adapter:
        if phase["status"] != "compiles":
            raise ValueError("settings.adapter.phase is unavailable; " + phase["fix"])
        adapter_phase = adapter["phase"]
        if (not isinstance(adapter_phase, list) or len(adapter_phase) != 2
                or any(type(endpoint) not in (int, float) for endpoint in adapter_phase)
                or not 0 <= adapter_phase[0] < adapter_phase[1] <= 1):
            raise ValueError("settings.adapter.phase is unavailable; expected a numeric [start, end] with 0 <= start < end <= 1")
        try:
            from vibecomfy.nodes.core import (
                ConditioningSetProperties,
                CreateHookKeyframe,
                CreateHookLoraModelOnly,
                SetHookKeyframes,
            )
        except ImportError as exc:
            raise ValueError("settings.adapter.phase is unavailable; pinned hook route is absent. " + phase["fix"]) from exc
        if not all(callable(kind) for kind in (ConditioningSetProperties, CreateHookKeyframe, CreateHookLoraModelOnly, SetHookKeyframes)):
            raise ValueError("settings.adapter.phase is unavailable; pinned hook route is absent. " + phase["fix"])
    adapter_strength = adapter["strength"] if adapter else None
    if adapter:
        # Preserve the mapping access; model selection owns the digest value.
        adapter.get("sha256", CHARACTER_SWAP_SHA256)
    steps = inputs.sampling["steps"]
    seed = inputs.sampling["seed"]
    sampler = inputs.sampling.get("sampler", "res_multistep")
    guidance = inputs.sampling.get("guidance", 0.95)
    scheduler = inputs.sampling.get("scheduler", "simple")
    turbo_enabled = inputs.sampling.get("turbo_enabled", True)
    turbo_filename = inputs.model.get("turbo_filename", PIKA_REF2VA_FILENAME)
    video_shift = inputs.sampling.get("video_shift", 12.0)
    audio_shift = inputs.sampling.get("audio_shift", 3.0)
    spatial = next((grant for grant in inputs.grants if grant.get("stream") == "video" and grant.get("source_occurrence") and isinstance(grant.get("region_raster"), Mapping) and grant["region_raster"].get("input_binding")), None)
    masked_edit = None
    if spatial:
        source = next(item for item in inputs.placed if item.get("occurrence", item.get("occurrence_id")) == spatial["source_occurrence"])
        raster = spatial["region_raster"]
        masked_edit = {"source_binding": source["input_binding"], "start_time": source["start_time"],
                       "frame_load_cap": source["frame_count"], "mask_binding": raster["input_binding"],
                       "mask_channel": raster["channel"], "mask_kind": raster.get("sampler_kind", raster["kind"]),
                       "strength": raster["sampler_strength"],
                       **({"audio_source_binding": source["audio_input_binding"]} if source.get("audio_input_binding") else {}),
                       **({"audio_mask_binding": source["audio_mask_binding"]} if source.get("audio_mask_binding") else {})}
    from vibecomfy.nodes.core import (
        AudioConcat,
        BasicGuider,
        BasicScheduler,
        CLIPLoader,
        ConditioningCombine,
        ComfyMathExpression,
        CropMask,
        EmptyAudio,
        EmptyImage,
        GetImageSize,
        ImageBatch,
        ImageFromBatch,
        KSamplerSelect,
        LoadAudio,
        LoadImage,
        LoraLoaderModelOnly,
        MaskComposite,
        PrimitiveString,
        RandomNoise,
        RepeatImageBatch,
        SamplerCustomAdvanced,
        TrimAudioDuration,
        UNETLoader,
        VAEDecode,
        VAEDecodeAudio,
        VAELoader,
    )
    from vibecomfy.nodes.videohelpersuite import VHS_LoadVideoFFmpeg, VHS_VideoCombine
    from vibecomfy.templates import ModelAsset, OutputSpec, ReadyMetadata, new_workflow, node

    if not 0 <= len(references) <= IMAGE_REFERENCE_CAPACITY:
        raise ValueError("this adapter supports at most nine image references")
    video_references = list(video_references or [])
    length = _JOB_LENGTH_FRAME_VALUES
    if frames < length["min"] or smallest_h3_run_at_least(frames) > length["max"]:
        raise ValueError("job length frames 5..3600: requested length exceeds the node grid")
    audio_references = list(audio_references or [])
    if len(video_references) > VIDEO_REFERENCE_CAPACITY:
        raise ValueError("this adapter requires at most three video references")
    if len(audio_references) > _BUILDER_SLOT_VALUES["audio"]:
        raise ValueError("this adapter supports at most three standalone audio references")
    # Match the admitted continuation condition; other arrangements keep their
    # existing inventory representation, including source-free Turbo jobs.
    continuation = _source_context is not None and not any(
        grant['stream'] == 'video' and grant['action'] == 'generate' for grant in inputs.grants)
    names, model_pins = select_native_model_pins(
        _h3_locked_urls(), {'model': inputs.model, 'sampling': inputs.sampling},
        continuation=continuation)
    model_assets = {key: ModelAsset(filename=row['name'], **{name: value for name, value in row.items() if name != 'name'})
                    for key, row in model_pins.items()}
    if inputs.contribution_snapshot is not None:
        # The caller passes the already verified snapshot record; no assembly.
        snapshot_record = inputs.contribution_snapshot['document']
        expected = next(row['fields'].get('models', []) for row in snapshot_record['providers'] if row['id'] == 'steerable_motion.settings')
        if list(model_pins.values()) != expected:
            raise ValueError('native model pins differ from the admitted contribution snapshot')
    sources = facts().custom_node_sources()
    motion = sources["ComfyUI-H3-Motion-Context-MultiRef"]
    video_helper = sources["ComfyUI-VideoHelperSuite"]
    metadata = ReadyMetadata.build(
        capability="video", template_id="steerable_motion_reference_generation",
        models=model_assets,
        requirements={
            "runtime": native_runtime_requirements(),
            "custom_node_refs": [
                {"slug": "ComfyUI-H3-Motion-Context-MultiRef", "source": "git",
                 "url": motion.repository,
                 "commit": motion.revision,
                 "classes": ["MiniMaxH3AudioVAECompatibility"]
                            + (["MiniMaxH3ExistingVideoMaskedContext", "MiniMaxH3AssembleExtension"] if _source_context else [])
                            + (list(_source_context.node_classes) if _source_context is not None else [])
                            + (list(_placement_context.node_classes) if _placement_context is not None else [])
                            + (["H3V2VGranularFractionalDenoise"] if masked_edit else [])
                            + (["MiniMaxH3SetAVNoiseMask"] if masked_edit and masked_edit.get("audio_mask_binding") else [])},
                {"slug": "ComfyUI-VideoHelperSuite", "source": "git",
                 "url": video_helper.repository,
                 "commit": video_helper.revision,
                 "classes": (["VHS_LoadVideoFFmpeg"] if video_references or masked_edit or _source_context or _placement_context is not None or any(row["modality"] == "video" for row in inputs.guides) else []) + ["VHS_VideoCombine"]},
            ],
        },
    )
    if _source_context is not None:
        timing = _source_context.timing
        origin = timing.source_frames - timing.context_frames
        metadata["prefix_context"] = {
            "source_frames": timing.source_frames, "context_frames": timing.context_frames,
            "raw_frames": timing.raw_extension_frames, "generated_frames": timing.requested_new_frames,
            "delivered_frames": timing.requested_output_frames, "discarded_capacity_frames": timing.trim_tail_frames,
            "frame_map": list(range(origin, origin + timing.raw_extension_frames)),
            "guides": list(_source_context.guide_clocks),
            "anchors": [dict(row) for row in _source_context.anchors],
            "delivery": "composition restores source pixels and PCM after model-output mux",
        }
    if _placement_context is not None:
        metadata.update(_placement_context.metadata)
    if inputs.contribution_snapshot is not None:
        # Preserve native ordering and append only additional admitted pins.
        refs = metadata['requirements']['custom_node_refs']
        for requirement in inputs.contribution_snapshot['document']['node_requirements']:
            existing = next((row for row in refs if row['url'] == requirement['repository']
                             and row['commit'] == requirement['commit']), None)
            if existing is None:
                existing = {'slug': requirement['repository'].rstrip('/').rsplit('/', 1)[-1].removesuffix('.git'),
                            'source': 'git', 'url': requirement['repository'],
                            'commit': requirement['commit'], 'classes': []}
                refs.append(existing)
            existing['classes'].extend(name for name in requirement['classes'] if name not in existing['classes'])
    with new_workflow(metadata, source_path=__file__) as wf:
        def lower_model(state):
            unet = UNETLoader(unet_name=model, weight_dtype="default", _id="model")
            clip = CLIPLoader(clip_name=names["clip"][1], type="minimax", device="default")
            video_vae = VAELoader(vae_name=names["video_vae"][1])
            audio_vae = VAELoader(vae_name=names["audio_vae"][1])
            audio = node("MiniMaxH3AudioVAECompatibility", _outputs=("audio_vae",), audio_vae=audio_vae.out("VAE"))
            loaded = _apply_socket_lowerings(sockets, 'model', {'model': unet.out('MODEL')}, anchor='loaded')['model']
            attention = node("ModelAttentionBackend", _outputs=("MODEL",), model=loaded, attention="comfy kitchen attention")
            upstream = attention.out("MODEL")
            if adapter_strength is not None and adapter_phase is None:
                character_swap = LoraLoaderModelOnly(
                    model=upstream, lora_name=CHARACTER_SWAP_FILENAME,
                    strength_model=adapter_strength, _id="character_swap",
                )
                upstream = character_swap.out("MODEL")
            if turbo_enabled:
                turbo = LoraLoaderModelOnly(
                    model=upstream, lora_name=turbo_filename,
                    strength_model=guidance, _id="turbo_lora",
                )
                upstream = turbo.out("MODEL")
            upstream = _apply_socket_lowerings(sockets, 'model', {'model': upstream}, anchor='after_adapters')['model']
            shifted = node("MiniMaxH3SigmaShift", _outputs=("MODEL",), model=upstream, shift_audio=audio_shift, shift_video=video_shift)
            model_output = _apply_socket_lowerings(sockets, 'model', {'model': shifted.out('MODEL')}, anchor='after_shift')['model']
            return {"clip": clip, "video_vae": video_vae, "audio": audio, "shifted": model_output}

        def lower_references(state):
            clip = state["clip"]
            video_vae = state["video_vae"]
            audio = state["audio"]
            refs = {}
            for index in range(len(references)):
                ident = f"reference_{index}"
                # Canonical emission deliberately clears media defaults. Keep the
                # template unbound and supply filenames only via managed run inputs
                # so emitting/reloading cannot change the graph's semantic digest.
                loaded = LoadImage(image="", _id=ident)
                wf.register_input(ident, ident, "image", "", type="CHOICE", default="", required=True, media_semantics="image")
                refs[f"ref_images.ref_image_{index}"] = loaded.out("IMAGE")
            video_audio_inputs: set[str] = set()
            for index, reference in enumerate(video_references):
                ident = str(reference.get("binding", f"video_reference_{index}"))
                loader = VHS_LoadVideoFFmpeg(
                    custom_height=0,
                    custom_width=0,
                    force_rate=24,
                    format="AnimateDiff",
                    frame_load_cap=int(reference.get("frame_load_cap", 0)),
                    start_time=float(reference.get("start_time", 0.0)),
                    video="",
                    videopreview={"hidden": False, "paused": False, "params": {}, "muted": False},
                    _id=ident,
                )
                wf.register_input(ident, ident, "video", "", type="CHOICE", default="", required=True, media_semantics="video")
                refs[f"ref_videos.ref_video_{index}"] = loader.out("IMAGE")
                if reference.get("audio", True):
                    audio_port = f"ref_video_audios.ref_video_audio_{index}"
                    refs[audio_port] = loader.out(2)
                    video_audio_inputs.add(audio_port)
            for index, reference in enumerate(audio_references):
                ident = str(reference.get("binding", f"audio_reference_{index}"))
                loader = LoadAudio(audio="", _id=ident)
                wf.register_input(ident, ident, "audio", "", type="CHOICE", default="", required=True, media_semantics="audio")
                audio_output = loader.out("audio")
                selected = reference.get("resolved_range")
                if isinstance(selected, list):
                    audio_output = TrimAudioDuration(audio=audio_output, start_index=float(selected[0]) / 48000, duration=float(selected[1] - selected[0]) / 48000).out("AUDIO")
                refs[f"ref_audios.ref_audio_{index}"] = audio_output
            branch_prompt = prompt
            if len(branches) > 1:
                branch_prompt = PrimitiveString(value=prompt, _id="branch_prompt").out("STRING")
            targets = []
            for index, branch in enumerate(branches):
                target_id = "target" if index == 0 else f"target_{index}"
                if branch["encoder"] == "FirstFrame":
                    # The captured native workflow describes these ports; its
                    # schema remains unresolved, so live compatibility is unverified.
                    target = node("MiniMaxH3ImageToVideo", _id=target_id, _outputs=("positive", "LATENT"),
                                  _native_ports={
                                      "native_input_names": ["clip", "vae", "first_frame", "last_frame", "prompt", "width", "height", "length"],
                                      "native_input_types": ["CLIP", "VAE", "IMAGE", "IMAGE", "STRING", "INT", "INT", "INT"],
                                      "native_input_optional": [False, False, True, True, False, False, False, False],
                                      "native_output_names": ["positive", "LATENT"],
                                      "native_output_types": ["CONDITIONING", "LATENT"],
                                  },
                                  clip=clip.out("CLIP"), vae=video_vae.out("VAE"),
                                  first_frame=refs["ref_images.ref_image_0"], prompt=branch_prompt,
                                  width=inputs.canvas["width"], height=inputs.canvas["height"], length=frames)
                else:
                    # Retain the pinned define_schema contract and exact dynamic
                    # reference ports; loading the media is shared by all branches.
                    target_inputs = ["clip", "vae", "audio_vae", "prompt", "width", "height", "length", "ref_image_size", *refs]
                    target = node("MiniMaxH3ReferenceToVideo", _id=target_id, _outputs=("positive", "LATENT"),
                                  _native_ports={
                                      "native_input_names": target_inputs,
                                      "native_input_types": ["CLIP", "VAE", "VAE", "STRING", "INT", "INT", "INT", "COMBO", *["AUDIO" if name in video_audio_inputs or name.startswith("ref_audios.") else "IMAGE" for name in refs]],
                                      "native_output_names": ["positive", "LATENT"],
                                      "native_output_types": ["CONDITIONING", "LATENT"],
                                  },
                                  clip=clip.out("CLIP"), vae=video_vae.out("VAE"), audio_vae=audio.out("audio_vae"),
                                  prompt=branch_prompt, width=inputs.canvas["width"], height=inputs.canvas["height"], length=frames, ref_image_size="match", **refs)
                targets.append(target)
            positives = [_apply_socket_lowerings(sockets, 'conditioning', {'conditioning': target.out('positive')},
                stage='per_branch', branch=branch.get('id', f'branch-{index}'))['conditioning']
                for index, (branch, target) in enumerate(zip(branches, targets, strict=True))]
            if "pair" in sockets:
                # The admitted reducer replaces the default join; it reads the two
                # per-branch handles and guides read only its one output.
                by_branch = {branch.get("id", f"branch-{index}"): value
                             for index, (branch, value) in enumerate(zip(branches, positives, strict=True))}
                pair = sockets["pair"]
                handles = {"conditioning_a": by_branch[pair["a"]], "conditioning_b": by_branch[pair["b"]]}
                if handles["conditioning_a"] == handles["conditioning_b"]:
                    raise ValueError("pair join: both roles resolve to one handle; the control would be ineffective")
                positive = _apply_socket_lowerings(sockets, "conditioning_pair", handles)["conditioning"]
            else:
                positive = positives[0]
                for index, next_positive in enumerate(positives[1:], 1):
                    positive = ConditioningCombine(conditioning_1=positive,
                        conditioning_2=next_positive, _id=f"branch_join_{index}").out("CONDITIONING")
            positive = _apply_socket_lowerings(sockets, 'conditioning', {'conditioning': positive}, stage='post_join')['conditioning']
            return {"target": targets[0], "positive": positive, "references": refs}

        def lower_masks(state):
            target = state["target"]
            video_vae = state["video_vae"]
            audio = state["audio"]
            sampling_model = state['shifted']
            sampling_latent = target.out("LATENT")
            if _placement_context is not None:
                context = _placement_context.lower_masks(wf, inputs, sampling_latent,
                    video_vae.out("VAE"), audio.out("audio_vae"))
                return {**context, "sampling_model": sampling_model, "video_vae": video_vae, "audio": audio}
            if _source_context is not None:
                context = _existing_video_context(wf, _source_context, inputs, sampling_latent,
                                                  video_vae.out("VAE"), audio.out("audio_vae"))
                if _source_context.anchors:
                    context["sampling_latent"] = _backed_still_latent(
                        wf, _source_context, inputs, context["sampling_latent"], video_vae.out("VAE"))
                return {**context, "sampling_model": sampling_model, "video_vae": video_vae, "audio": audio}
            if masked_edit:
                from vibecomfy.nodes.core import LoadImageMask
                source = VHS_LoadVideoFFmpeg(
                    custom_height=0, custom_width=0, force_rate=24, format="AnimateDiff",
                    frame_load_cap=int(masked_edit["frame_load_cap"]),
                    start_time=float(masked_edit["start_time"]), video="",
                    videopreview={"hidden": False, "paused": False, "params": {}, "muted": False},
                    # Match the existing vibecomfy.run source-node contract used
                    # by the packaged H3 continuation workflows.
                    _id="99",
                )
                wf.register_input(masked_edit["source_binding"], "99", "video", "",
                                  type="CHOICE", default="", required=True, media_semantics="video")
                source_frames = source.out("IMAGE")
                source_audio = source.out(2)
                if masked_edit.get("audio_source_binding"):
                    ident = masked_edit["audio_source_binding"]
                    prepared_audio = LoadAudio(audio="", _id=ident)
                    wf.register_input(ident, ident, "audio", "", type="CHOICE", default="", required=True, media_semantics="audio")
                    source_audio = prepared_audio.out("audio")
                source_count = int(masked_edit["frame_load_cap"])
                tail_frames = frames - source_count
                if source_count < 1 or tail_frames < 0:
                    raise ValueError("masked edit source window must contain 1..target frames")
                if tail_frames:
                    # Append a fixed R-N tail, never pad-to-length: missing requested
                    # frames must remain missing when the native node checks R.
                    last = ImageFromBatch(image=source_frames, batch_index=source_count - 1, length=1)
                    tail = RepeatImageBatch(image=last.out("IMAGE"), amount=tail_frames)
                    source_frames = ImageBatch(image1=source_frames, image2=tail.out("IMAGE")).out("IMAGE")
                    silence = EmptyAudio(duration=tail_frames / 24, sample_rate=44100, channels=2)
                    source_audio = AudioConcat(audio1=source_audio, audio2=silence.out("AUDIO"),
                                               direction="after").out("AUDIO")
                if masked_edit.get("mask_kind") == "video":
                    # Binary mask video: read the RED channel of the IMAGE output. The VHS MASK
                    # output is alpha-derived and must not be used.
                    mask_loader = VHS_LoadVideoFFmpeg(
                        custom_height=0, custom_width=0, force_rate=24, format="AnimateDiff",
                        frame_load_cap=int(masked_edit["frame_load_cap"]),
                        start_time=0.0, video="",
                        videopreview={"hidden": False, "paused": False, "params": {}, "muted": False},
                        _id=masked_edit["mask_binding"],
                    )
                    wf.register_input(masked_edit["mask_binding"], masked_edit["mask_binding"], "video", "",
                                      type="CHOICE", default="", required=True, media_semantics="video")
                    mask_frames = mask_loader.out("IMAGE")
                    if tail_frames:
                        # The internal tail grants no additional edit permissions.
                        preserve = EmptyImage(width=inputs.canvas["width"], height=inputs.canvas["height"], batch_size=tail_frames, color=0)
                        mask_frames = ImageBatch(image1=mask_frames, image2=preserve.out("IMAGE")).out("IMAGE")
                    mask = node("ImageToMask", _outputs=("MASK",), image=mask_frames,
                                channel=masked_edit["mask_channel"])
                else:
                    mask = LoadImageMask(image="", channel=masked_edit["mask_channel"], _id=masked_edit["mask_binding"])
                    wf.register_input(masked_edit["mask_binding"], masked_edit["mask_binding"], "image", "",
                                      type="CHOICE", default="", required=True, media_semantics="image")
                v2v_inputs = ["latent", "model", "vae", "audio_vae", "source_frames", "source_audio", "source_fps",
                              "mode", "global_strength", "inside_strength", "outside_strength", "audio_strength",
                              "source_fit", "crop", "mask_temporal_reduce", "invert_mask", "source_mask"]
                v2v = node("H3V2VGranularFractionalDenoise", _id="masked_edit",
                           _outputs=("LATENT", "MODEL", "diagnostics"),
                           _native_ports={
                               "native_input_names": v2v_inputs,
                               "native_input_types": ["LATENT", "MODEL", "VAE", "VAE", "IMAGE", "AUDIO", "FLOAT",
                                                      "COMBO", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "COMBO", "COMBO",
                                                      "COMBO", "BOOLEAN", "MASK"],
                               "native_output_names": ["latent", "model", "diagnostics"],
                               "native_output_types": ["LATENT", "MODEL", "STRING"],
                           },
                           latent=target.out("LATENT"), model=sampling_model, vae=video_vae.out("VAE"),
                           audio_vae=audio.out("audio_vae"), source_frames=source_frames,
                           source_audio=source_audio, source_fps=24.0, mode="spatial",
                           global_strength=0.9995, inside_strength=masked_edit.get("strength", 1), outside_strength=0, audio_strength=0,
                           source_fit="start", crop="disabled", mask_temporal_reduce="max", invert_mask=False,
                           source_mask=(MaskComposite(
                               destination=video_claims, source=mask.out('MASK'), x=0, y=0,
                               operation='multiply', _id='socket_mask_video_restrict').out('MASK')
                               if (video_claims := _socket_mask(sockets, 'video', frames=frames,
                                   width=inputs.canvas['width'], height=inputs.canvas['height'])) is not None
                               else mask.out('MASK')))
                sampling_model = v2v.out("MODEL")
                sampling_latent = v2v.out("LATENT")
                if masked_edit.get("audio_mask_binding"):
                    ident = masked_edit["audio_mask_binding"]
                    # The compiler transports the audio mask on the model's own
                    # 40 Hz tick grid, so the loader reproduces exactly ``Ta``
                    # planes and the paired setter's resize has nothing left to
                    # interpolate (Plan 157 LM-3, F8).
                    ticks = audio_tick_count(frames)
                    audio_mask_loader = VHS_LoadVideoFFmpeg(
                        custom_height=0, custom_width=0, force_rate=H3_AUDIO_TICK_HZ, format="AnimateDiff",
                        frame_load_cap=ticks, start_time=0.0, video="",
                        videopreview={"hidden": False, "paused": False, "params": {}, "muted": False}, _id=ident)
                    wf.register_input(ident, ident, "video", "", type="CHOICE", default="", required=True, media_semantics="video")
                    red = node("ImageToMask", _outputs=("MASK",), image=audio_mask_loader.out("IMAGE"), channel="red")
                    scalar = CropMask(mask=red.out("MASK"), x=0, y=0, width=1, height=1)
                    audio_mask = scalar.out('MASK')
                    # Provider restrictions share the transport's tick grid, so
                    # the multiply has two operands of the same length.
                    claims = _socket_mask_tick_values(sockets, frames=frames, ticks=ticks)
                    if claims is not None:
                        audio_claims = _mask_planes(claims, width=1, height=1, ident='socket_mask_audio')
                        audio_mask = MaskComposite(destination=audio_claims, source=audio_mask,
                            x=0, y=0, operation='multiply', _id='socket_mask_audio_restrict').out('MASK')
                    av_mask = node("MiniMaxH3SetAVNoiseMask", _id="audio_time_mask_apply", _outputs=("latent",),
                                   _native_ports={"native_input_names": ["latent", "audio_mask"],
                                                  "native_input_types": ["LATENT", "MASK"],
                                                  "native_output_names": ["latent"], "native_output_types": ["LATENT"]},
                                   latent=v2v.out("LATENT"), audio_mask=audio_mask)
                    sampling_latent = av_mask.out("latent")
            elif sockets.get('mask_claims'):
                video_mask = _socket_latent_mask(sockets, frames=frames, canvas=inputs.canvas)
                audio_mask = _socket_mask(sockets, 'audio', frames=frames, width=1, height=1)
                masks = {f'{stream}_mask': mask for stream, mask in
                         (('video', video_mask), ('audio', audio_mask)) if mask is not None}
                sampling_latent = node('MiniMaxH3SetAVNoiseMask', _id='socket_mask_apply', _outputs=('latent',),
                    _native_ports={'native_input_names': ['latent', *masks],
                                   'native_input_types': ['LATENT', *['MASK' for _ in masks]],
                                   'native_output_names': ['latent'], 'native_output_types': ['LATENT']},
                    latent=sampling_latent, **masks).out('latent')
            return {"sampling_model": sampling_model, "sampling_latent": sampling_latent,
                    "video_vae": video_vae, "audio": audio}

        def lower_sample(state):
            sampling_model = _apply_socket_lowerings(sockets, 'model',
                {'model': state['sampling_model']}, anchor='before_sample')['model']
            sampling_latent = state["sampling_latent"]
            schedule = BasicScheduler(model=sampling_model, scheduler=scheduler, steps=steps, denoise=1.0, _id="schedule")
            selected = KSamplerSelect(sampler_name=sampler, _id="sampler")
            noise = RandomNoise(noise_seed=seed, _id="noise")
            positive = chain_guides(wf, inputs.guides, state["positive"], state["target"].out("LATENT"),
                                    state["video_vae"].out("VAE"), state["audio"].out("audio_vae"))
            if adapter_phase is not None:
                start, end = adapter_phase
                hook = CreateHookLoraModelOnly(
                    lora_name=CHARACTER_SWAP_FILENAME, strength_model=adapter_strength, _id="character_swap_hook",
                )
                # Native keyframes are on the model's denoising-percent clock.
                # At zero the hook is off unless the requested interval starts there.
                # The end keyframe switches off; actual sampling steps follow
                # ComfyUI's native guaranteed-step semantics.
                initial = {}
                if start > 0:
                    off = CreateHookKeyframe(start_percent=0.0, strength_mult=0.0, _id="character_swap_phase_initial")
                    initial["prev_hook_kf"] = off.out("HOOK_KF")
                on = CreateHookKeyframe(start_percent=start, strength_mult=1.0, _id="character_swap_phase_start", **initial)
                end_key = CreateHookKeyframe(start_percent=end, strength_mult=0.0, prev_hook_kf=on.out("HOOK_KF"),
                                             _id="character_swap_phase_end")
                scheduled = SetHookKeyframes(hooks=hook.out("HOOKS"), hook_kf=end_key.out("HOOK_KF"),
                                            _id="character_swap_phase_schedule")
                conditioned = ConditioningSetProperties(cond_NEW=positive, hooks=scheduled.out("HOOKS"),
                                                        strength=1.0, set_cond_area="default",
                                                        _id="character_swap_phase_conditioning")
                positive = conditioned.out("CONDITIONING")
            guider = BasicGuider(model=sampling_model, conditioning=positive)
            sampler_output = _apply_socket_lowerings(sockets, 'sampler_wrap', {'sampler': selected.out('SAMPLER')})['sampler']
            guider_output = _apply_socket_lowerings(sockets, 'guider',
                {'model': sampling_model, 'conditioning': positive, 'guider': guider.out('GUIDER')})['guider']
            if any(row['socket'] == 'loop' for row in sockets.get('lowerings', ())):
                sampled = _apply_socket_lowerings(sockets, 'loop', {'guider': guider_output,
                    'sampler': sampler_output, 'latent': sampling_latent,
                    'noise': noise.out('NOISE'), 'sigmas': schedule.out('SIGMAS'), 'length': frames})['latent']
            else:
                sampled = SamplerCustomAdvanced(guider=guider_output, latent_image=sampling_latent,
                    noise=noise.out("NOISE"), sampler=sampler_output, sigmas=schedule.out("SIGMAS")).out('OUTPUT')
            return {"sampled": sampled, "video_vae": state["video_vae"], "audio": state["audio"]}

        def lower_compose(state):
            sampled = state["sampled"]
            video_vae = state["video_vae"]
            audio = state["audio"]
            video = VAEDecode(samples=sampled, vae=video_vae.out("VAE"))
            sound = VAEDecodeAudio(samples=sampled, vae=audio.out("audio_vae"))
            pictures, waveform = video.out("IMAGE"), sound.out("AUDIO")
            if _placement_context is not None:
                pictures, waveform = _placement_context.lower_compose(wf, inputs, state, pictures, waveform)
            if _source_context is not None:
                timing = _source_context.timing
                decoded_size = GetImageSize(image=pictures, _id="prefix_decoded_size")
                required_frames = ComfyMathExpression(
                    expression=f"{timing.requested_new_frames} / (a == {timing.raw_extension_frames})",
                    **{"values.a": decoded_size.out("batch_size")}, _id="prefix_picture_coverage")
                pictures = ImageFromBatch(image=pictures, batch_index=timing.context_frames,
                    length=required_frames.out("INT"), _id="prefix_generated_pictures").out("IMAGE")
                # The pinned H3 audio VAE returns 32 kHz stereo. The probe
                # makes even an empty decode nonempty, so TrimAudioDuration
                # rejects a missing last required sample instead of clamping.
                # The second concat supplies the dependency; the delivery trim
                # takes only original decoded samples, never probe samples.
                audio_rate = 32000
                needed_samples = round(Fraction((timing.context_frames + timing.requested_new_frames) * audio_rate, 24))
                probe_buffer = EmptyAudio(duration=1.0, sample_rate=audio_rate, channels=2,
                                          _id="prefix_audio_probe_buffer")
                probe_source = AudioConcat(audio1=waveform, audio2=probe_buffer.out("AUDIO"),
                    direction="after", _id="prefix_audio_probe_source")
                probe = TrimAudioDuration(audio=probe_source.out("AUDIO"),
                    start_index=(needed_samples + audio_rate - 1) / audio_rate, duration=1.0,
                    _id="prefix_audio_coverage")
                checked_audio = AudioConcat(audio1=waveform, audio2=probe.out("AUDIO"),
                    direction="after", _id="prefix_checked_audio")
                waveform = checked_audio.out("AUDIO")
                waveform = TrimAudioDuration(audio=waveform, start_index=timing.context_frames / 24,
                    duration=timing.requested_new_frames / 24, _id="prefix_generated_audio").out("AUDIO")
                assembled = node("MiniMaxH3AssembleExtension", _id="prefix_assemble", _outputs=("images", "audio"),
                    _native_ports={
                        "native_input_names": ["source_frames", "source_audio", "source_fps", "continuation_images", "continuation_audio", "fps", "crop"],
                        "native_input_types": ["IMAGE", "AUDIO", "FLOAT", "IMAGE", "AUDIO", "FLOAT", "COMBO"],
                        "native_output_names": ["images", "audio"], "native_output_types": ["IMAGE", "AUDIO"]},
                    source_frames=state["context_source_frames"], source_audio=state["context_source_audio"],
                    source_fps=24.0, continuation_images=pictures, continuation_audio=waveform, fps=24.0, crop="disabled")
                pictures, waveform = assembled.out("images"), assembled.out("audio")
            movie = VHS_VideoCombine(images=pictures, audio=waveform,
                                    frame_rate=24, loop_count=0, filename_prefix="steerable_motion/generated",
                                    format="video/h264-mp4", pingpong=False, save_output=True,
                                    crf=19, pix_fmt="yuv420p", save_metadata=False, trim_to_audio=False)
            input_rows = [
                (("prompt", "target", "prompt", prompt, "STRING") if len(branches) == 1 else
                 ("prompt", "branch_prompt", "value", prompt, "STRING")),
                ("model", "model", "unet_name", model, "CHOICE"),
                ("steps", "schedule", "steps", steps, "INT"),
                ("seed", "noise", "noise_seed", seed, "INT"),
                ("sampler", "sampler", "sampler_name", sampler, "COMBO"),
                ("scheduler", "schedule", "scheduler", scheduler, "COMBO"),
            ]
            if turbo_enabled:
                input_rows.append(("guidance", "turbo_lora", "strength_model", guidance, "FLOAT"))
            for name, ident, field, value, kind in input_rows:
                wf.register_input(name, ident, field, value, type=kind, default=value)
            return {"workflow": wf.finalize({}, outputs=[OutputSpec(
                node=movie, output_type="VHS_VideoCombine", name="video", artifact_kind="video",
                mime_type="video/mp4", filename_prefix="steerable_motion/generated", expected_cardinality="one",
            )])}

        callbacks = {"model": lower_model, "references": lower_references,
                     "masks": lower_masks, "sample": lower_sample, "compose": lower_compose}
        return _execute_graph_lowerings(_generation_lowerings(callbacks))
