"""Pack-owned adapter that exposes the Omni Reference Blend on the installed host.

Card ``140/SM-18``. ``omni_blend`` reproduces the pinned arithmetic and
``omni_pair`` freezes the branch-qualified placements and encoder-output
identities; this module is the one place that joins them to the host's public
reference contract (``providers.reference_contract``) so the App and the CLI
read, preview, save, replay and confirm the same two controls.

The contract it enforces, and nothing else:

* **one operation** -- ``context_smashing.omni_reference_blend@1``, implemented
  by one node, ``H3ExperimentsOmniReferenceBlend``, at its one upstream pin, and
  declared by one contribution with exactly one ``conditioning_pair`` lowering;
* **two roles** -- the job's two Omni branches ``omni_a`` and ``omni_b`` carry
  the same two-ratio value; a pair whose roles disagree, or whose encoder-output
  identities moved since it was saved, is refused rather than repaired;
* **verified path only** -- ``omni_blend.admit_omni_reference_blend`` stops
  returning the staged provider's refusal solely for facts built here from two
  distinct singleton encoder outputs with nothing discarded;
* **applied report** -- a receipt exists only for execution evidence that names
  the previewed request, the current attempt, the pinned node, the ordered input
  identities and a ``mix_report`` whose ratios are the saved ones.

Nothing here imports ``torch``, ``comfy`` or a worker: the enforcement is
CPU-checkable and the worker supplies the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

import omni_blend as ob
import omni_pair as op

HERE = Path(__file__).resolve().parent
CONTRIBUTION = HERE / "extensions/steerable_motion.provider/context_smashing.yaml"
NODE_SOURCE = HERE / "node-source.json"

OPERATION = ob.OPERATION
OPERATION_VERSION = 1
NODE = {"repository": ob.UPSTREAM_REPOSITORY, "commit": ob.UPSTREAM_COMMIT, "class": ob.NODE_CLASS}

#: The two branch ids the contribution's pair names, and the role each plays.
BRANCH_A, BRANCH_B = "omni_a", "omni_b"
ROLES = {BRANCH_A: "A", BRANCH_B: "B"}
CONTROLS = ("context_mix", "reference_latent_mix")

#: What the blend would silently discard if the job carried it. Reference audio
#: and attached soundtracks are read from the placements; the rest is declared.
DISCARDED_FEATURES = ("reference_audio", "soundtrack", "hooks", "control", "guides", "gating")
_DISCARDED_COMPONENTS = {"audio": "reference_audio", "soundtrack": "soundtrack"}

#: The seven other contributions of the upstream experiments pack, each with the
#: spellings (class stems and display names) that must appear nowhere in this
#: pack's registration, inventory, help or templates. Attribution may name them.
EXCLUDED = {
    "Mask Profile": ("MaskProfile", "Mask Profile"),
    "Virtual Head Start": ("VirtualHeadStart", "Virtual Head Start"),
    "Timeline Forward Offset": ("GeneratedTimelineOffset", "Timeline Forward Offset"),
    "Regional Attention Guider": ("RegionalAttention", "Regional Attention"),
    "Regional Interaction Guider": ("RegionalInteraction", "Regional Interaction"),
    "Masked Guider": ("MaskedConditioningGuider", "Masked Conditioning Guider"),
    "Continuation Sampler": ("ContinuationSampler", "Continuation Sampler", "LoadContinuationState"),
}


class BlendRefusal(ValueError):
    """A pair, edit or execution the verified blend path must refuse."""


def _refuse(subject, reason):
    raise BlendRefusal(f"{subject}: {reason}")


def load_contribution():
    """The staged contribution exactly as the host reads it: YAML, no imports."""
    return yaml.safe_load(CONTRIBUTION.read_text(encoding="utf-8"))


def check_contribution(raw=None):
    """Refuse a contribution that drifts from the one operation this pack ships.

    Compares the declared node pin, operation, lowering and registered classes
    with ``node-source.json`` and with the constants the blend admission uses.
    """
    raw = load_contribution() if raw is None else raw
    source = json.loads(NODE_SOURCE.read_text(encoding="utf-8"))
    if (source["repository"], source["commit"]) != (NODE["repository"], NODE["commit"]):
        _refuse("node-source.json", "pin differs from the blend's upstream pin")
    if source["object_info"]["classes"] != [NODE["class"]]:
        _refuse("node-source.json", f"must register only {NODE['class']}")
    nodes = raw.get("nodes", [])
    if [(row["repository"], row["commit"], row["classes"]) for row in nodes] != [
            (NODE["repository"], NODE["commit"], [NODE["class"]])]:
        _refuse("contribution", f"must pin only {NODE['class']} at the upstream revision")
    occurrences = raw.get("occurrences", [])
    if [(row["operation"], row["version"]) for row in occurrences] != [(OPERATION, OPERATION_VERSION)]:
        _refuse("contribution", f"must publish only {OPERATION}@{OPERATION_VERSION}")
    if list(raw.get("capabilities", {})) != [OPERATION]:
        _refuse("contribution", f"must declare only the {OPERATION} capability")
    lowerings = raw.get("lowerings", [])
    if len(lowerings) != 1 or lowerings[0]["socket"] != "conditioning_pair" or lowerings[0]["node"] != NODE:
        _refuse("contribution", "must carry the one conditioning_pair lowering of the pinned node")
    if lowerings[0]["pair"] != {"a": BRANCH_A, "b": BRANCH_B}:
        _refuse("contribution", f"pair must be {BRANCH_A} (A) then {BRANCH_B} (B)")
    if raw.get("sockets") != ["conditioning_pair"]:
        _refuse("contribution", "must use only the conditioning_pair socket")
    return raw


def verify_pair(branches, bindings, discarded=()):
    """Verify the job's two Omni branches and return the facts that admit the blend.

    ``branches`` are the job's declared branches and ``bindings`` the compiler's
    branch-qualified placements (``branch``, ``input_id``, ``component``,
    ``occurrence``, ``port``). ``discarded`` names any other feature of the job
    the blend would drop. Anything the blend would discard, any branch other
    than the contribution's two, a single shared handle and unmatched
    placements are refused. The returned facts are what
    ``omni_blend.admit_omni_reference_blend`` accepts, and are checked by it.
    """
    unknown = sorted(set(discarded) - set(DISCARDED_FEATURES))
    if unknown:
        _refuse("discarded", f"unknown feature {unknown[0]!r}; use one of {list(DISCARDED_FEATURES)}")
    if sorted(branch.get("id") for branch in branches) != [BRANCH_A, BRANCH_B]:
        _refuse("branches", f"the pair joins exactly {BRANCH_A} and {BRANCH_B}")
    lost = {_DISCARDED_COMPONENTS[row["component"]] for row in bindings
            if row.get("component") in _DISCARDED_COMPONENTS}
    lost.update(discarded)
    if lost:
        names = [name for name in DISCARDED_FEATURES if name in lost]
        _refuse("pair", f"the blend would discard {names}; remove them or generate without the blend")
    try:
        outputs = op.encoder_outputs(branches, bindings)
        names = (BRANCH_A + op.OUTPUT_SUFFIX, BRANCH_B + op.OUTPUT_SUFFIX)
        pair = op.pair_outputs(outputs, *names)
    except op.PairError as exc:
        raise BlendRefusal(str(exc)) from exc
    if not pair["a"]["placements"]:
        _refuse("pair", "the roles carry no reference placements")
    facts = {"operation": OPERATION, "node": dict(NODE), "pair": pair["identity"],
             "handles": list(names), "discarded": [],
             "inputs": [{"role": ROLES[row["branch"]], "output": row["output"],
                         "identity": row["identity"]} for row in (pair["a"], pair["b"])],
             "placements": {ROLES[row["branch"]]: [list(item[:2]) for item in row["placements"]]
                            for row in (pair["a"], pair["b"])}}
    reason = ob.admit_omni_reference_blend(facts)
    if reason is not None:
        raise BlendRefusal(reason)
    return facts


def check_pair_identity(saved, facts):
    """Refuse a saved pair whose encoder-output identities moved since it was saved."""
    if saved != facts["pair"]:
        _refuse("pair", f"saved pair {saved!r} is stale; the job's pair is now {facts['pair']!r}. "
                        "Preview the blend again before saving")


def pair_controls(saved):
    """Resolve the saved edits of both roles to the one pair of mix ratios.

    ``saved`` is the ``apply_edit`` results in force, one or more per role. Every
    row must name a pair branch, both roles must carry a row, and every row must
    carry the same value; the resolved ratios are range-checked by the blend's
    own validation.
    """
    values, roles = [], {"A": [], "B": []}
    for edit in saved:
        binding = edit.get("binding", {})
        if (binding.get("operation"), binding.get("version")) != (OPERATION, OPERATION_VERSION):
            _refuse("controls", f"only {OPERATION}@{OPERATION_VERSION} edits can drive the blend")
        for row in edit.get("values", ()):
            role = ROLES.get(row.get("branch"))
            if role is None:
                _refuse(f"{row.get('input_id')}.{row.get('component')}",
                        f"names branch {row.get('branch')!r}; the pair is {BRANCH_A} and {BRANCH_B}")
            roles[role].append((row["input_id"], row["component"]))
            values.append(row["value"])
    for role, rows in roles.items():
        if not rows:
            _refuse("controls", f"role {role} carries no control; save both descriptors of the pair")
    if any(value != values[0] for value in values[1:]):
        _refuse("controls", "the pair's roles carry different mixes; the saved pair is stale, "
                            "save the same value on both")
    controls = {name: values[0][name] for name in CONTROLS}
    try:
        ob.validate_controls(**controls)
    except ValueError as exc:
        raise BlendRefusal(f"controls: {exc}") from exc
    return {**controls, "roles": roles}


def node_inputs(controls):
    """The widget values the worker feeds the node: the two ratios, constant curve."""
    return {name: float(controls[name]) for name in CONTROLS} | {"reference_curve": "constant"}


def expected_header(controls):
    """The first line of the node's ``mix_report`` for these ratios."""
    c, r = float(controls["context_mix"]), float(controls["reference_latent_mix"])
    return f"Context mix: A={1 - c:.3f}, B={c:.3f}; reference mix: A={1 - r:.3f}, B={r:.3f}"


def preview(saved, tag_bindings, facts, rc):
    """The expected projection of one execution: both roles' previews and the pair.

    ``rc`` is ``providers.reference_contract``. Each role's saved rows resolve to
    their verified ports through the host's own ``project_preview``; a source that
    no longer binds is refused there, never dropped.
    """
    check_pair_identity(facts["pair"], facts)
    controls = pair_controls(saved)
    rows = [rc.project_preview(edit, tag_bindings) for edit in saved]
    return {"operation": OPERATION, "version": OPERATION_VERSION, "pair": facts["pair"],
            "controls": {name: controls[name] for name in CONTROLS}, "previews": rows,
            "inputs": facts["inputs"],
            "request_digest": rc.digest_of({"pair": facts["pair"], "previews": [
                row["request_digest"] for row in rows]})}


_EXECUTION_FIELDS = frozenset({"request_digest", "attempt", "node", "pair", "inputs", "mix_report"})


def capture_report(expected, execution, attempt, rc):
    """Confirm one execution against the preview and capture its applied ``mix_report``.

    The report is evidence read from the executor, never derived from the
    preview: its ratios must be the saved ones, and the execution must name the
    previewed request, the current attempt, the pinned node and the ordered
    A, B input identities.
    """
    if not isinstance(execution, dict) or set(execution) != _EXECUTION_FIELDS:
        _refuse("execution", f"must hold exactly {sorted(_EXECUTION_FIELDS)}; an unexecuted "
                             "preview is not an applied blend")
    if execution["request_digest"] != expected["request_digest"]:
        _refuse("execution", f"ran request {execution['request_digest']!r}, "
                             f"not the previewed {expected['request_digest']!r}")
    if not isinstance(attempt, str) or not attempt.strip() or execution["attempt"] != attempt:
        _refuse(f"attempt {execution['attempt']!r}",
                f"is not the current attempt {attempt!r}; evidence from another attempt cannot confirm this one")
    if execution["node"] != NODE:
        _refuse("execution", f"ran {execution['node']!r}, not the pinned {NODE['class']}")
    if execution["pair"] != expected["pair"]:
        _refuse("execution", f"blended pair {execution['pair']!r}, not the previewed {expected['pair']!r}")
    if execution["inputs"] != expected["inputs"]:
        _refuse("execution", "input identities differ from the previewed ordered A, B pair")
    report = execution["mix_report"]
    if not isinstance(report, str) or not report.strip():
        _refuse("execution", "reports no mix_report; the blend was not observed")
    if report.splitlines()[0] != expected_header(expected["controls"]):
        _refuse("mix_report", f"applied {report.splitlines()[0]!r}, "
                              f"not the saved {expected_header(expected['controls'])!r}")
    return {"operation": OPERATION, "request_digest": expected["request_digest"], "attempt": attempt,
            "node": dict(NODE), "pair": expected["pair"], "inputs": list(expected["inputs"]),
            "controls": dict(expected["controls"]), "mix_report": report,
            "report_digest": rc.digest_of(report), "applied": True}
