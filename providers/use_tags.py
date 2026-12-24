"""Use tags: how a shot-plan input's ``use`` selects and places H3 request fields.

A shot input carries ``use: <tag>`` (Plan 126's vocabulary, carried across the
external pack boundary). The tag does two things here and nothing else:

* ``TAG_REQUEST_FIELDS`` states which v2 request field the tagged input becomes.
  A tag never silently chooses a model operation: the recipe still declares its
  exact placement, and ``request_fragment`` only builds the row the table names.
* ``select_input`` picks the one input a recipe hole names by tag. A missing or
  ambiguous tag stops naming the shot and the tag; it never guesses.

Missing method inputs (``REQUIRED_TAGS``) are advice, never a validation error.
Request validation stays with ``generation.request_v2`` and ``schemas/``.

This module is data and pure functions only: it imports neither Astrid nor any
pack code.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

# Canonical request-field meanings, including the supported alternatives.
TAG_REQUEST_FIELDS = {
    "start": {"role": "timeline", "at": {"frame": 0}, "asset": "media"},
    "end": {"role": "timeline", "at": {"frame": -1}, "modality": "image", "asset": "media"},
    "keyframe": {"roles": ("timeline", "guide"), "at": "at", "asset": "media"},
    "character": {"role": "reference", "asset": "media", "for": "for"},
    "look": {"role": "reference", "asset": "media", "for": "for"},
    "motion": {"roles": ("control", "guide"), "modality": "video", "asset": "media"},
    "source": {"role": "timeline", "asset": "media", "range": "range"},
    "mask": {"field": "media[].edit[].mask.asset", "asset": "media"},
    "voice": {"role": "reference", "modality": "audio", "asset": "media", "range": "range"},
    "layout": {"role": "guide", "asset": "media", "at": "at"},
}

# docs/retake/shots/shot-types.md, section 3. LC's voice is optional.
REQUIRED_TAGS = {
    "K": (),
    "V": ("voice",),
    "LC": ("source",),
    "LM": ("source", "mask", "voice"),
    "R": ("source", "mask", "look"),
    "M": ("start",),
    "E": ("source",),
}

_PLACEMENT = ("at", "range", "for")


class UseTagError(ValueError):
    """A tag that is unknown, absent from a shot, ambiguous, or placed without what it asks for."""


def method_warnings(plan: Mapping[str, Any]) -> list[str]:
    """Missing method inputs are advice, never a validation error."""
    tags = {entry.get("use") for entry in plan.get("inputs", [])}
    return [f"method {method}: missing {tag} input"
            for method in plan.get("method", ())
            for tag in REQUIRED_TAGS.get(method, ()) if tag not in tags]


def select_input(shot_id: str, inputs: Sequence[Mapping[str, Any]], tag: str) -> Mapping[str, Any]:
    """Return the one input of ``shot_id`` tagged ``tag``; refuse none or several."""
    if tag not in TAG_REQUEST_FIELDS:
        raise UseTagError(f"shot {shot_id!r}: unknown use tag {tag!r}")
    matches = [entry for entry in inputs if entry.get("use") == tag]
    if not matches:
        raise UseTagError(f"shot {shot_id!r} has no input tagged use: {tag}")
    if len(matches) > 1:
        raise UseTagError(f"shot {shot_id!r} has more than one input tagged use: {tag}")
    return matches[0]


def request_fragment(tag: str, asset: Any, *, role: str | None = None, at: Any = None,
                     range: Any = None, for_: str | None = None) -> dict[str, Any]:  # noqa: A002
    """The v2 request row a tagged input becomes.

    Returns ``{"media": row}`` for every tag but ``mask``, whose asset belongs to
    an edit of a timeline item: it returns ``{"edit": {"stream": "video", ...}}``.
    ``role`` chooses between a tag's declared alternatives; ``at``, ``range`` and
    ``for_`` supply what the tag asks for. A missing or unsupported choice is
    refused, never defaulted.
    """
    spec = TAG_REQUEST_FIELDS.get(tag)
    if spec is None:
        raise UseTagError(f"unknown use tag {tag!r}")
    given = {"at": at, "range": range, "for": for_}
    # A guide is placed in time, so a ``motion`` guide takes ``at`` though the control does not.
    takes = {name for name in _PLACEMENT if spec.get(name) == name} | ({"at"} if role == "guide" else set())
    unused = [name for name in _PLACEMENT if given[name] is not None and name not in takes]
    if unused:
        raise UseTagError(f"use: {tag} does not take {unused[0]!r}")
    if tag == "mask":
        if role is not None:
            raise UseTagError("use: mask does not take a role")
        return {"edit": {"stream": "video", "mask": {"asset": asset}}}
    if "roles" in spec:
        if role not in spec["roles"]:
            raise UseTagError(f"use: {tag} needs role to be one of {', '.join(spec['roles'])}")
    elif role not in (None, spec["role"]):
        raise UseTagError(f"use: {tag} has role {spec['role']!r}, not {role!r}")
    row: dict[str, Any] = {"asset": asset, "role": role or spec["role"]}
    if "modality" in spec:
        row["modality"] = spec["modality"]
    if isinstance(spec.get("at"), dict):
        row["at"] = dict(spec["at"])
    elif spec.get("at") == "at" or role == "guide":
        if at is None:
            raise UseTagError(f"use: {tag} asks for 'at'")
        row["at"] = at
    if spec.get("range") == "range" and range is not None:
        row["range"] = range
    if tag == "source" and range is None:
        raise UseTagError("use: source asks for 'range'")
    if spec.get("for") == "for" and for_ is not None:
        row["for"] = for_
    if tag == "character" and for_ is None:
        raise UseTagError("use: character asks for 'for'")
    return {"media": row}
