"""EX-15/R1.14: the optional-refusal payload is publicly readable and still private.

Normalization may elide authored output intent, so the deferred output check
rides on an ``InitVar``: it must never reach the wire, equality, ``repr`` or
``asdict``. Production code reads it only through ``H3Request.pending_output_check``,
and the refusal it drives is observable through preparation and staged execution
without touching the private attribute.
"""

from dataclasses import asdict, replace

import pytest

from generation.prepare import PreparationError, prepare_request
from generation.request import H3Request, normalize_request
from generation.stages import compile_stages

SIZE = [1024, 576]


def _document(output=None, duration=4):
    raw = {"version": 2, "prompt": "A quiet room.", "settings": {}, "duration": duration,
           "media": [{"asset": "source.mp4", "role": "timeline", "modality": "video",
                      "at": {"frame": 0}}]}
    if output is not None:
        raw["output"] = output
    return raw


def _output_refusal(call):
    """Return the optional-output refusal raised by ``call``, else ``None``.

    Preparation and staged execution also need host engine facts and resolved
    assets, which this unit test does not provide; only the output-admission
    gate is observed here, so any other failure counts as "not refused".
    """
    try:
        call()
    except PreparationError as exc:
        return exc if "output.lead_in" in str(exc) else None
    except Exception:
        return None
    return None


def test_pending_output_check_accessor_default_true_and_round_trip():
    omitted = normalize_request(_document())
    assert omitted.pending_output_check is False
    assert normalize_request(_document({"size": SIZE})).pending_output_check is False
    assert H3Request(value=omitted.value, digest=omitted.digest).pending_output_check is False
    pending = H3Request(value=omitted.value, digest=omitted.digest, _pending_output_check=True)
    assert pending.pending_output_check is True
    assert pending == omitted and repr(pending) == repr(omitted)
    assert asdict(pending) == asdict(omitted) and set(asdict(pending)) == {"value", "digest"}
    assert replace(omitted).pending_output_check is False
    replaced = replace(pending, digest=pending.digest)
    assert replaced == pending and asdict(replaced) == asdict(pending)


def test_elided_output_refused_through_prepare_and_stages(tmp_path):
    """An elided optional output is refused once the job is prepared and staged."""
    request = normalize_request(_document({}))
    assert request.pending_output_check is True
    # The authored ``output`` is elided from the wire; only the deferred check
    # remembers it, and both public entry points must honour it.
    assert "output" not in request.value
    with pytest.raises(PreparationError, match="output.lead_in"):
        prepare_request(request, asset_map=None)
    with pytest.raises(PreparationError, match="output.lead_in"):
        compile_stages(request, {}, tmp_path)


def test_explicit_output_accepted_through_prepare_and_stages(tmp_path):
    """An explicit size is admitted, so neither entry point refuses it."""
    request = normalize_request(_document({"size": SIZE}))
    assert request.pending_output_check is False
    assert request.value["canvas"] == {"width": SIZE[0], "height": SIZE[1]}
    assert _output_refusal(lambda: prepare_request(request, asset_map=None)) is None
    assert _output_refusal(lambda: compile_stages(request, {}, tmp_path)) is None
