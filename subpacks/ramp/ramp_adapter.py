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
* **coverage** — every non-neutral anchor's keys are covered by the emitted plan;
* **the broker declaration** — the contribution declares RAMP's one ``ramp.share``
  term on the host's canonical ``attention`` resource and nothing raw: a raw
  ``optimized_attention_override`` write or a ``patch_replace:dit/double_block``
  chain is refused, so no path parallel to the broker survives;
* **manifest discipline** — the contribution must match its independent node pin,
  publish the one operation RAMP implements and carry the one ``MODEL → MODEL``
  lowering;
* **one apply per active pass** — a second Apply RAMP in one pass is refused;
* **refusals** — a missing span, an unexpected mask or a fallback is refused
  rather than approximated;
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

#: The one canonical ``attention`` resource, as the host's own write grammar spells
#: it (``astrid.core.pack.provider_admission.ATTENTION_SURFACE`` and the point
#: schema's surface pattern): the single surface whose resource is ``attention``.
#: RAMP declares its share here, through the broker, and installs nothing itself.
ATTENTION_SURFACE = "optimized_attention_override"
#: RAMP's own share scale, as the host's verb (``ramp_paths.VERBS``).
BROKER_VERB = rp.VERBS["share"]
#: The raw surfaces RAMP's retired path reached: the override slot installed as a
#: wrapper, and the ``dit/double_block`` replacement it chained onto. A
#: contribution declaring either is refused: nothing parallel to the broker
#: survives, and a parallel raw path is not tolerated beside the primitive.
RAW_ATTENTION_SURFACES = ("wrapper:diffusion_model/optimized_attention_override",
                           "patch_replace:dit/double_block")
APPLY_ANCHOR = "before_sample"
APPLY_CLASS = "WASApplyRamp"
ANCHOR_CLASS = "WASRampReference"
OPERATION = "reference.strength"
OPERATION_VERSION = 1
QUALIFIED_KIND = "ramp.strength"


def is_raw_attention_surface(surface: str) -> bool:
    """True for a surface RAMP's retired raw path reached on the attention rows.

    The canonical ``attention`` resource is the one surface RAMP declares, through
    the broker. Everything else that reaches those rows is raw: the override slot
    named as a wrapper or an object patch, and the ``dit/double_block``
    replacement RAMP used to chain onto — in any of its index spellings, since the
    host reads ``double_block/*`` and ``double_block/3`` as the same rows.
    """
    if surface == ATTENTION_SURFACE:
        return False
    return ATTENTION_SURFACE in surface or surface.partition(":")[2].startswith("dit/double_block")


class RampAdapterError(ValueError):
    """A sampling pass RAMP must refuse rather than approximate."""


@dataclass(frozen=True)
class SamplingPass:
    """One sampling pass the adapter must plan and police.

    ``segments`` is the packed H3 layout, ``signature`` its
    ``(text_len, latent_t, lat_h, lat_w, audio_t)`` shape, ``refs`` the
    conditioning's reference blocks and ``tags`` the prompt's token tags.
    """

    segments: tuple
    signature: tuple
    refs: tuple
    tags: object = None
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
    fallback: bool
    digest: str

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "groups": [list(key) for key in self.groups],
            "columns": self.columns,
            "covered_keys": self.covered_keys,
            "total_keys": self.total_keys,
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
        self._rows = {}
        self._validate_manifest()

    # --- manifest discipline ------------------------------------------------

    def _validate_manifest(self) -> None:
        """The contribution must match the independent node pin and declare through the broker."""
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
        raw = sorted(surface for surface, _ in writes if is_raw_attention_surface(surface))
        if raw:
            raise RampAdapterError(
                f"RAMP writes nothing raw: {', '.join(raw)} is retired — declare the "
                f"{ATTENTION_SURFACE} {BROKER_VERB} through the host broker instead")
        if (ATTENTION_SURFACE, BROKER_VERB) not in writes:
            raise RampAdapterError(
                f"RAMP must declare its {rp.CONTROL} {BROKER_VERB} on the {ATTENTION_SURFACE} "
                f"attention resource")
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
        """A fresh pass: clear the one-apply flag, the planned rows and the path cache."""
        self._applied = False
        self._rows = {}
        rp.reset_worker()

    def wrapper(self, existing=None):
        """The one Apply RAMP for this pass, merged into a previous patch.

        RAMP's declaration is built from the rows the plan read off the packed
        layout, so the wrapper the worker runs declares exactly the share this
        pass planned. A wrapper built before any plan has declared no rows yet,
        which is the same thing a neutral pass declares: nothing.
        """
        return rp.apply_anchors(existing, self.anchors, scale=self.scale, full_at=self.full_at,
                                rows=self._rows)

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
        self._rows = rp.anchor_rows(columns)
        self._applied = True
        return RampEvidence(path=path, groups=tuple(sorted(groups)), columns=len(columns),
                            covered_keys=covered, total_keys=total,
                            fallback=path == "widened",
                            digest=self._digest(path, groups, columns))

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

    def _digest(self, path, groups, columns) -> str:
        payload = json.dumps({
            "path": path,
            "groups": sorted([list(key) for key in groups]),
            "columns": [[spec["reference"], spec["index"]] for spec, _ in columns],
            "scale": self.scale,
            "full_at": self.full_at,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]
