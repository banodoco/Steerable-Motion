"""Branch-qualified placements and encoder-output identities for the Omni pair.

Dependency-free CPU fixture for card 140/RS1.4. It freezes the identities the
reducer consumes, before the reducer exists in a graph:

* A **placement** is ``(branch, input_id, component)``. Two branches encode the
  same authored inputs, so ``(input_id, component)`` alone is ambiguous: media
  is repeated and each branch reuses the same local port names. The branch is
  part of the key; media never is.
* An **encoder output** is one branch's singleton conditioning, named
  ``<branch>.conditioning`` and fingerprinted over its bound placements.
* A **pair** orders exactly two distinct encoder outputs ``A, B`` and plans
  ``A, B -> one reducer -> guides``. It replaces the early prompt/reference
  combine: both inputs are per-branch singletons that were never joined, and
  the reducer's single output is the only thing guides may consume.

Graph construction stays with SM-16; this module is the contract its tests pin to.
"""
from __future__ import annotations

import hashlib
import json

from omni_blend import blend

__all__ = [
    "PairError",
    "OUTPUT_SUFFIX",
    "placement_index",
    "resolve_placement",
    "encoder_outputs",
    "pair_outputs",
    "reduction_plan",
    "reduce_pair",
]

#: Components a compiled port can carry, as in ``providers.reference_contract``.
COMPONENTS = ("image", "video", "audio", "soundtrack")

#: Suffix of an encoder output's identity: ``<branch id>`` + this.
OUTPUT_SUFFIX = ".conditioning"

_BINDING_FIELDS = ("branch", "input_id", "component", "occurrence", "port")


class PairError(ValueError):
    """An ambiguous placement, a duplicate output or an unpairable input."""


def _digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def placement_index(bindings, branches=None):
    """Join ``(branch, input_id, component)`` to its one verified port.

    ``bindings`` rows carry ``branch``, ``input_id``, ``component``,
    ``occurrence``, ``port`` and optionally ``slot``/``media``. ``media`` is
    descriptive and never identifies a placement. ``branches`` optionally lists
    the declared branch ids; a row naming another branch is refused. Identical
    rows may repeat. A conflicting row is refused, as is a branch that reaches
    one occurrence through two inputs, one input through two occurrences, or
    one port through two placements.
    """
    declared = None if branches is None else set(branches)
    index = {}
    owners = {}
    claims = {}
    ports = {}
    for row in bindings:
        if not hasattr(row, "get"):
            raise PairError("each placement binding must be an object")
        if (not all(_nonempty(row.get(field)) for field in _BINDING_FIELDS)
                or row["component"] not in COMPONENTS):
            raise PairError(f"incomplete placement binding {dict(row)!r}")
        branch, input_id, component = row["branch"], row["input_id"], row["component"]
        if declared is not None and branch not in declared:
            raise PairError(f"{branch}: branch is not declared by the job")
        key = (branch, input_id, component)
        resolved = {"branch": branch, "input_id": input_id, "component": component,
                    "occurrence": row["occurrence"], "port": row["port"],
                    "slot": row.get("slot")}
        known = index.get(key)
        if known is not None:
            if known != resolved:
                raise PairError(f"{branch}.{input_id}.{component}: ambiguous placement, "
                                f"two bindings disagree on occurrence, port or slot")
            continue
        if owners.setdefault((branch, row["occurrence"]), input_id) != input_id:
            raise PairError(f"{branch}: occurrence {row['occurrence']!r} is claimed by two inputs")
        if claims.setdefault((branch, input_id), row["occurrence"]) != row["occurrence"]:
            raise PairError(f"{branch}.{input_id}: two occurrences claim one input")
        if ports.setdefault((branch, row["port"]), key) != key:
            raise PairError(f"{branch}: port {row['port']!r} is claimed by two placements")
        index[key] = resolved
    return index


def resolve_placement(index, branch, input_id, component):
    """The verified binding for one placement, or ``None``."""
    return index.get((branch, input_id, component))


def encoder_outputs(branches, bindings):
    """Name and fingerprint each Omni branch's singleton encoder output.

    Refuses a duplicate or empty branch id, any branch that is not an ``Omni``
    encoder (``FirstFrame`` carries no reference slots to blend), and a branch
    with no bound placement. The result maps output id to its identity row; the
    fingerprint covers the branch, encoder and every ``(placement, port)``.
    """
    seen = set()
    for branch in branches:
        identifier = branch.get("id")
        if not _nonempty(identifier):
            raise PairError("every branch requires a nonempty id")
        if identifier in seen:
            raise PairError(f"duplicate branch id: {identifier}")
        seen.add(identifier)
    index = placement_index(bindings, seen)
    outputs = {}
    for branch in branches:
        identifier = branch["id"]
        if branch.get("encoder") != "Omni":
            raise PairError(f"{identifier}: encoder {branch.get('encoder')!r} has no "
                            f"reference slots to blend; use Omni")
        placements = sorted((key[1], key[2], row["port"]) for key, row in index.items()
                            if key[0] == identifier)
        if not placements:
            raise PairError(f"{identifier}: branch has no bound placement")
        output = identifier + OUTPUT_SUFFIX
        outputs[output] = {"output": output, "branch": identifier, "encoder": "Omni",
                           "stage": "per_branch", "entries": 1, "joined": False,
                           "placements": [list(row) for row in placements],
                           "identity": _digest({"branch": identifier, "encoder": "Omni",
                                                "placements": placements})}
    return outputs


def pair_outputs(outputs, first, second):
    """Order two distinct encoder outputs as ``A`` and ``B``.

    The order is semantic (A's token layout is kept), so swapping the arguments
    swaps the roles but never a placement's target. Refuses an unknown or
    duplicated output, an output that is not a singleton per-branch encoding
    (that is, one already joined with the prompt), and mismatched placements.
    """
    if first == second:
        raise PairError(f"{first}: duplicate encoder output; the pair needs two distinct branches")
    rows = []
    for name in (first, second):
        row = outputs.get(name)
        if row is None:
            raise PairError(f"{name}: unknown encoder output")
        if row["stage"] != "per_branch" or row["joined"] or row["entries"] != 1:
            raise PairError(f"{name}: the pair needs a singleton per-branch output, not a "
                            f"joined or multi-entry conditioning")
        rows.append(row)
    a, b = rows
    if a["identity"] == b["identity"] or a["branch"] == b["branch"]:
        raise PairError(f"{first}, {second}: both outputs have one identity")
    slots_a = sorted((row[0], row[1]) for row in a["placements"])
    slots_b = sorted((row[0], row[1]) for row in b["placements"])
    if slots_a != slots_b:
        raise PairError(f"{first}, {second}: outputs do not carry matching reference placements")
    return {"a": a, "b": b,
            "identity": _digest({"a": a["identity"], "b": b["identity"]})}


def reduction_plan(pair):
    """Specify ``A, B -> one reducer -> guides`` for SM-16 to build.

    Pure data. Guides read the reducer's single output, never either encoder
    output, and no joined prompt/reference value appears anywhere in the plan.
    """
    a, b = pair["a"]["output"], pair["b"]["output"]
    reduced = "omni_reference_blend:" + pair["identity"]
    return {"pair": pair["identity"],
            "encode": [{"branch": pair["a"]["branch"], "output": a, "role": "A"},
                       {"branch": pair["b"]["branch"], "output": b, "role": "B"}],
            "reduce": {"operation": "context_smashing.omni_reference_blend",
                       "inputs": [a, b], "output": reduced},
            "guides": {"inputs": [reduced]}}


def reduce_pair(pair, conditioning, **controls):
    """Run the blend on the pair's two singleton values, in A, B order.

    ``conditioning`` maps encoder-output id to its conditioning value. Returns
    ``([[context, metadata]], report)`` exactly as :func:`omni_blend.blend`.
    """
    a, b = pair["a"]["output"], pair["b"]["output"]
    for name in (a, b):
        if name not in conditioning:
            raise PairError(f"{name}: no conditioning supplied for this encoder output")
    if conditioning[a] is conditioning[b]:
        raise PairError("one conditioning value was supplied for both outputs; "
                        "the control would be ineffective")
    return blend(conditioning[a], conditioning[b], **controls)
