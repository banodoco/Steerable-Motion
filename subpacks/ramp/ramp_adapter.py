"""Strict RAMP pack adapter for the Steerable Motion H3 host (Plan 140 · SM-6).

The subpack stages RAMP — Reference Attention Mass Partitioning — as a removable
companion of the ``steerable_motion`` host. ``ramp_paths`` reproduces the pinned
upstream arithmetic; this module is the pack-owned hook a worker calls once per
sampling pass. It enforces the strict contract the card names:

* **expected groups** — every declared anchor resolves to a reference group the
  conditioning actually carries, and the prompt's vision tokens match the
  references;
* **paths** — the chosen attention path is one the pinned backend advertises, and
  a silent fall to the widened form is refused unless it was explicitly allowed;
* **coverage** — every non-neutral anchor's keys are covered by the emitted plan,
  and the pass patches every block of the sequence;
* **manifest discipline** — the contribution must match its independent node pin,
  publish the one operation RAMP implements and carry the one ``MODEL → MODEL``
  lowering;
* **one apply per active pass** — a second Apply RAMP in one pass is refused;
* **refusals** — a missing span, a skipped block, an unexpected mask or a
  fallback is refused rather than approximated;
* **bounded evidence** — the plan reports counts, the chosen path and a digest,
  never a tensor dump.

Nothing here imports ``torch`` or ``comfy``: the enforcement is CPU-checkable
and the worker supplies the tensors. See ``tests/test_ramp_adapter.py`` for the
focused proof, ``extensions/steerable_motion.provider/strength.yaml`` for the
admitted contribution and ``node-source.json`` for the pinned node.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import ramp_paths as rp

HERE = Path(__file__).resolve().parent
NODE_SOURCE = HERE / "node-source.json"
CONTRIBUTION = HERE / "extensions/steerable_motion.provider/strength.yaml"

# The one surface RAMP owns exclusively, and the block patch it chains onto.
OVERRIDE_SURFACE = "wrapper:diffusion_model/optimized_attention_override"
BLOCK_SURFACE = "patch_replace:dit/double_block"
APPLY_ANCHOR = "before_sample"
APPLY_CLASS = "WASApplyRamp"
ANCHOR_CLASS = "WASRampReference"
OPERATION = "reference.strength"
OPERATION_VERSION = 1
QUALIFIED_KIND = "ramp.strength"


class RampAdapterError(ValueError):
    """A sampling pass RAMP must refuse rather than approximate."""


@dataclass(frozen=True)
class SamplingPass:
    """One sampling pass the adapter must plan and police.

    ``segments`` is the packed H3 layout, ``signature`` its
    ``(text_len, latent_t, lat_h, lat_w, audio_t)`` shape, ``refs`` the
    conditioning's reference blocks and ``tags`` the prompt's token tags.
    ``blocks`` is the number of diffusion double blocks the wrapper patches.
    """

    segments: tuple
    signature: tuple
    refs: tuple
    tags: object = None
    blocks: int = 1
    progress: float = 0.0
    uncond: bool = False


@dataclass(frozen=True)
class RampEvidence:
    """Bounded proof of one active pass: counts, the chosen path and a digest."""

    path: str
    groups: tuple
    columns: int
    covered_keys: int
    total_keys: int
    blocks: int
    fallback: bool
    digest: str

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "groups": [list(key) for key in self.groups],
            "columns": self.columns,
            "covered_keys": self.covered_keys,
            "total_keys": self.total_keys,
            "blocks": self.blocks,
            "fallback": self.fallback,
            "digest": self.digest,
        }


def _expand(keys):
    for start, stop in keys:
        yield from range(start, stop)


class RampAdapter:
    """The pack-owned hook: validate the manifest once, police every pass.

    ``anchors`` are the resolved ``WASRampReference`` specs (the same mapping the
    pinned node emits). ``scale`` and ``full_at`` mirror ``WASApplyRamp``.
    """

    def __init__(self, contribution, node_source, anchors, *, scale: str = "share",
                 full_at: float = 1.0, branches: str = "both", allow_widened: bool = False,
                 low: bool = False, kind: str = "exact", patched: bool = False):
        self.contribution = dict(contribution)
        self.node_source = dict(node_source)
        self.anchors = [dict(anchor) for anchor in anchors]
        if scale not in rp.SCALES:
            raise RampAdapterError(f"scale must be one of {rp.SCALES!r}, got {scale!r}")
        if branches not in rp.BRANCHES:
            raise RampAdapterError(f"branches must be one of {rp.BRANCHES!r}, got {branches!r}")
        self.scale = scale
        self.full_at = float(full_at)
        self.branches = branches
        self.allow_widened = bool(allow_widened)
        self.low = bool(low)
        self.kind = kind
        self.patched = bool(patched)
        self._applied = False
        self._validate_manifest()

    # --- manifest discipline ------------------------------------------------

    def _validate_manifest(self) -> None:
        """The contribution must match the independent node pin and own the surface."""
        pin = self.node_source
        object_info = pin["object_info"]
        if object_info.get("git_commit") != pin["commit"]:
            raise RampAdapterError("node pin disagrees with its own object info")
        if not object_info.get("pack_slug"):
            raise RampAdapterError("node pin must name its pack slug")
        if list(pin["engine"]["frame_per_token"]) != list(rp.FRAME_PER_TOKEN):
            raise RampAdapterError("node pin engine disagrees with the packed frame layout")
        nodes = self.contribution.get("nodes", ())
        pins = {(row["repository"], row["commit"]) for row in nodes}
        expected = (pin["repository"], pin["commit"])
        if pins != {expected}:
            raise RampAdapterError("contribution node pin disagrees with node-source.json")
        classes = {name for row in nodes for name in row["classes"]}
        pinned = set(object_info["classes"])
        if classes != pinned:
            raise RampAdapterError("contribution classes disagree with the pinned node inventory")
        if APPLY_CLASS not in classes or ANCHOR_CLASS not in classes:
            raise RampAdapterError(f"pinned inventory must carry {ANCHOR_CLASS} and {APPLY_CLASS}")
        occurrences = self.contribution.get("occurrences", ())
        if len(occurrences) != 1:
            raise RampAdapterError("RAMP publishes exactly one occurrence")
        occurrence = occurrences[0]
        published = (occurrence["operation"], occurrence["version"], occurrence["kind"])
        if published != (OPERATION, OPERATION_VERSION, QUALIFIED_KIND):
            raise RampAdapterError(
                f"the occurrence must be {OPERATION}@{OPERATION_VERSION} under {QUALIFIED_KIND}")
        if set(self.contribution.get("capabilities", {})) != {QUALIFIED_KIND}:
            raise RampAdapterError(
                f"the contribution must declare exactly the {QUALIFIED_KIND} capability")
        writes = {(row["surface"], row["mode"]) for row in self.contribution["footprint"]["writes"]}
        if (OVERRIDE_SURFACE, "exclusive") not in writes:
            raise RampAdapterError("RAMP must own optimized_attention_override exclusively")
        lowerings = self.contribution.get("lowerings", ())
        if len(lowerings) != 1:
            raise RampAdapterError("RAMP emits exactly one model lowering")
        lowering = lowerings[0]
        if lowering["anchor"] != APPLY_ANCHOR or lowering["node"]["class"] != APPLY_CLASS:
            raise RampAdapterError(f"the lowering must be {APPLY_CLASS} at {APPLY_ANCHOR}")
        if (lowering["socket"] != "model" or lowering["outputs"] != ["MODEL"]
                or lowering["output"] != "MODEL"):
            raise RampAdapterError("the lowering must carry one MODEL -> MODEL socket")

    # --- pass lifecycle -----------------------------------------------------

    def reset(self) -> None:
        """A fresh pass: clear the one-apply flag and the worker's path cache."""
        self._applied = False
        rp.reset_worker()

    def wrapper(self, existing=None):
        """The one Apply RAMP for this pass, merged into a previous patch."""
        return rp.apply_anchors(existing, self.anchors, scale=self.scale, full_at=self.full_at)

    def plan(self, pass_: SamplingPass):
        """Plan and police one active pass; ``None`` when every anchor is neutral."""
        if self._applied:
            raise RampAdapterError("one Apply RAMP per active pass")
        groups, vision_ok = self._groups(pass_)
        self._check_groups(groups)
        self._check_vision(vision_ok)
        self._check_masks(pass_)
        anchors = self._effective_anchors()
        bias = rp.build_bias(pass_.segments, pass_.signature, groups, vision_ok, pass_.tags,
                             anchors, pass_.progress, pass_.uncond, self.full_at)
        if bias is None:
            return None
        _, _, columns = bias
        covered, total = self._check_coverage(anchors, groups, columns, pass_.progress)
        path = self._choose_path()
        blocks = self._check_blocks(pass_)
        self._applied = True
        return RampEvidence(path=path, groups=tuple(sorted(groups)), columns=len(columns),
                            covered_keys=covered, total_keys=total, blocks=blocks,
                            fallback=path == "widened",
                            digest=self._digest(path, groups, columns, blocks))

    # --- enforcement --------------------------------------------------------

    def _groups(self, pass_):
        try:
            return rp.reference_groups(pass_.segments, pass_.refs, pass_.tags)
        except rp.AnchorLayoutError as error:
            raise RampAdapterError(f"missing span: {error}") from None

    def _check_groups(self, groups) -> None:
        for spec in self.anchors:
            if (spec["reference"], spec["index"]) not in groups:
                raise RampAdapterError(
                    f"missing span: <{spec['reference']} {spec['index']}> is not attached")

    def _check_vision(self, vision_ok: bool) -> None:
        if vision_ok:
            return
        if any(spec["body"] in ("both", "vision") for spec in self.anchors):
            raise RampAdapterError(
                "expected vision spans: the prompt's vision tokens do not match the references")

    def _check_masks(self, pass_) -> None:
        _, _, lat_h, lat_w, _ = pass_.signature
        grid = (lat_h // 2) * (lat_w // 2)
        for spec in self.anchors:
            mask = spec.get("mask")
            if mask is None:
                continue
            if len(mask) < 1 or any(len(row) != grid for row in mask):
                raise RampAdapterError(f"unexpected mask: expected (frames, {grid}) floats")

    def _effective_anchors(self):
        return [dict(spec, branches=self.branches) for spec in self.anchors]

    def _check_coverage(self, anchors, groups, columns, progress):
        planned = {id(spec): keys for spec, keys in columns}
        covered, total = set(), set()
        for spec in anchors:
            if rp.is_neutral(spec, progress):
                continue
            group = groups[(spec["reference"], spec["index"])]
            want = []
            if spec["body"] in ("both", "latent"):
                want += group["latent"]
            if spec["body"] in ("both", "vision"):
                want += group["vision"]
            total.update(_expand(want))
            keys = planned.get(id(spec))
            if not keys:
                raise RampAdapterError(
                    f"coverage: <{spec['reference']} {spec['index']}> has no emitted keys")
            covered.update(_expand(keys))
        missing = total - covered
        if missing:
            raise RampAdapterError(f"coverage: {len(missing)} anchored keys are not covered")
        return len(covered), len(total)

    def _choose_path(self) -> str:
        paths = rp.attention_paths(self.low, self.kind, self.patched)
        path = paths[0] if paths else "widened"
        if path != "widened":
            return path
        if not self.allow_widened:
            raise RampAdapterError("fallback: no advertised attention path is available")
        if self.scale != "multiplier":
            raise RampAdapterError(
                "no silent share-to-multiplier fallback: the widened form supports multiplier only")
        return "widened"

    def _check_blocks(self, pass_) -> int:
        if pass_.blocks < 1:
            raise RampAdapterError("skipped blocks: the pass declares no double block to patch")
        seq_len = pass_.segments[-1][1]
        required = -(-seq_len // rp.SPARK_BLOCK)
        if pass_.blocks < required:
            raise RampAdapterError(
                f"skipped blocks: {required} blocks cover {seq_len} rows, {pass_.blocks} declared")
        return pass_.blocks

    def _digest(self, path, groups, columns, blocks) -> str:
        payload = json.dumps({
            "path": path,
            "groups": sorted([list(key) for key in groups]),
            "columns": [[spec["reference"], spec["index"]] for spec, _ in columns],
            "blocks": blocks,
            "scale": self.scale,
            "full_at": self.full_at,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]
