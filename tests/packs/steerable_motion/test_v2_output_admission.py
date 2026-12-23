"""EX-15: the optional-refusal payload is publicly readable and still private.

Normalization may elide authored output intent, so the deferred output check
rides on an ``InitVar``: it must never reach the wire, equality, ``repr`` or
``asdict``. Production code reads it only through ``H3Request.pending_output_check``.
"""

from dataclasses import asdict, replace

from generation.request import H3Request, normalize_request

SIZE = [1024, 576]


def _document(output=None, duration=4):
    raw = {"version": 2, "prompt": "A quiet room.", "settings": {}, "duration": duration,
           "media": [{"asset": "source.mp4", "role": "timeline", "modality": "video",
                      "at": {"frame": 0}}]}
    if output is not None:
        raw["output"] = output
    return raw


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
