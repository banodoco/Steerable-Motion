"""Focused proof for Plan 157 LM-3: the audio mask is projected directly to 40 Hz.

The compiler resolves what may change (audio grants) and what must stay (fixed
replacement PCM and provider restrictions), and the pinned H3 consumers apply it
on the model's own grid. This file proves the LM-3 half of that contract on CPU
only:

- the transport carries ``Ta = round(R * 40 / 24)`` scalars, one per 1,200-sample
  tick of 48 kHz PCM, integrated directly on that grid: the 24 fps intermediate
  and the linear resampling are gone, so a sub-frame start, a partial tick and an
  eight-tick prefix feather all arrive exactly;
- one scalar per tick serves both stereo channels, so an asymmetric stereo source
  cannot receive a per-channel mask;
- fixed replacement audio keeps priority, padding past the sampled source is not
  generated, and the audio grid stays independent of the video latent grid;
- the loader reproduces exactly ``Ta`` planes, so the paired
  ``MiniMaxH3SetAVNoiseMask`` receives ``[Ta, 1, 1]`` and its own resize is an
  identity on the way to ``[1, 1, 2, Ta]`` (F8);
- the still evidence no longer carries ``resampled_40hz``: the direct projection
  is the only value the compiler reports (F4).

The paired-setter arithmetic is pinned here as calculated CPU expectations, not a
render. Fixtures are synthetic; no real media, GPU or live quality claim is
involved.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generation.compile import _audio_time_mask  # noqa: E402
from generation.stages import _sealed_plan  # noqa: E402
from h3.generation import (  # noqa: E402
    H3_AUDIO_SAMPLES_PER_FRAME,
    H3_AUDIO_SAMPLES_PER_TICK,
    H3_AUDIO_TICK_HZ,
    _socket_mask_tick_values,
    audio_tick_count,
)
from h3.masks import project_latent_grid  # noqa: E402
from h3.timing import latent_frame_count, temporal_groups  # noqa: E402


def _load_parity_harness():
    spec = importlib.util.spec_from_file_location(
        "steerable_lm3_parity", ROOT / "tests" / "test_h3_pack_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARITY = _load_parity_harness()
#: The pinned H3 context: 39 frames are exactly 65 audio ticks (78,000 samples).
CONTEXT_FRAMES = 39
CONTEXT_TICKS = 65
STILL_CASE = {
    "version": 2, "duration": 1, "prompt": "Hold one exact frame.",
    "output": {"size": [64, 64]},
    "media": [{"id": "key", "asset": "keyframe_image", "role": "timeline", "modality": "image",
               "at": {"frame": 10}, "hold": "frame"}],
    "settings": {"turbo": {"enabled": False}},
}


def _transport(tmp_path, *, frames, grants=(), fixed=()):
    """Run the compiler's own transport and return ``(requested, decoded)`` ticks."""
    _, requested, decoded = _audio_time_mask(list(grants), list(fixed), frames=frames,
                                             destination=tmp_path)
    return requested, decoded


def _decode_ticks(path, *, ticks):
    """Decode the lossless transport back to the exact 16-bit scalars it carries."""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgb48le",
                           "-f", "rawvideo", "-"], check=True, capture_output=True, timeout=120)
    data = proc.stdout
    assert len(data) == ticks * 8 * 8 * 6, (len(data), ticks)
    return [[struct.unpack_from("<HHH", data, (tick * 64 + pixel) * 6) for pixel in range(64)]
            for tick in range(ticks)]


def _frame_grid_values(grants, *, frames):
    """The removed 24 fps intermediate: one mean weight per 2,000-sample frame."""
    values = []
    for frame in range(frames):
        first = frame * H3_AUDIO_SAMPLES_PER_FRAME
        last = first + H3_AUDIO_SAMPLES_PER_FRAME
        weighted = 0.0
        for start, end, strength in grants:
            weighted += max(0, min(end, last) - max(start, first)) * strength
        values.append(weighted / H3_AUDIO_SAMPLES_PER_FRAME)
    return values


def _removed_linear_resample(values, ticks):
    """The removed ``_resample_audio_mask``: torch linear interpolation, align_corners=False."""
    result = []
    for tick in range(ticks):
        position = max(0.0, min(len(values) - 1, (tick + 0.5) * len(values) / ticks - 0.5))
        left = int(position)
        right = min(left + 1, len(values) - 1)
        weight = position - left
        result.append(values[left] * (1 - weight) + values[right] * weight)
    return result


def _pinned_temporal_resample(values, *, ticks):
    """Trilinear interpolation with ``align_corners=False``, the pinned setter's rule."""
    result = []
    for index in range(ticks):
        position = max(Fraction(0), Fraction(2 * index + 1, 2) * len(values) / ticks - Fraction(1, 2))
        low = min(int(position), len(values) - 1)
        high = min(low + 1, len(values) - 1)
        weight = position - low
        result.append(values[low] * (1 - weight) + values[high] * weight)
    return result


def _pinned_setter_audio_latent(mask, *, channels=2):
    """Model the paired setter's audio path: ``[Ta, 1, 1]`` in, ``[1, 1, 2, Ta]`` out.

    The pinned node resizes the mask it is handed onto the audio latent grid by
    trilinear interpolation and then pairs it with the two audio latent channels,
    which is why Plan 157 pins ``[Ta, 1, 1] -> [1, 1, 2, Ta]``.
    """
    ticks = _pinned_temporal_resample([plane[0][0] for plane in mask], ticks=len(mask))
    return (1, 1, channels, len(ticks)), [list(ticks) for _ in range(channels)]


@pytest.fixture(autouse=True)
def installed_facts():
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())


@pytest.fixture(scope="module")
def harness():
    """The EX-1 parity harness: frozen facts, synthetic assets and one compiled tmp root."""
    par = PARITY.GraphParityTests
    par.tmp = Path(tempfile.mkdtemp(prefix="lm3-latent-audio-"))
    par.goldens = json.loads((ROOT / "tests" / "fixtures" / "parity_goldens.json").read_text(encoding="utf-8"))
    par.assets = {}
    par._make_assets()
    return par


def _compile(par, name, raw, asset_map, **kwargs):
    """Compile one admitted request through the real compiler using the parity harness."""
    return par("test_still_frame_hold")._compile_case(name, raw, asset_map, **kwargs)


def test_the_transport_is_one_tick_per_1200_samples_at_40_hz():
    """The native grid is ``Ta = round(R * 40 / 24)`` ticks of 1,200 samples each."""
    assert H3_AUDIO_TICK_HZ == 40
    assert H3_AUDIO_SAMPLES_PER_TICK == 1200
    assert H3_AUDIO_SAMPLES_PER_FRAME == 2000
    assert audio_tick_count(CONTEXT_FRAMES) == CONTEXT_TICKS
    assert audio_tick_count(73) == 122
    assert audio_tick_count(413) == 688


def test_a_sub_frame_start_lands_on_the_ticks_it_touches(tmp_path):
    """A grant starting 1,000 samples into a frame covers two ticks at 0.5 each."""
    requested, decoded = _transport(tmp_path, frames=CONTEXT_FRAMES, grants=[(3000, 4200, 1.0)])
    assert len(requested) == CONTEXT_TICKS
    assert requested[2] == 0.5
    assert requested[3] == 0.5
    assert requested[:2] == [0.0, 0.0]
    assert set(requested[4:]) == {0.0}
    # The removed 24 fps grid rounds the same grant onto whole frames and reports
    # a different pair of values: the tick grid is the exact one.
    frame_grid = _frame_grid_values([(3000, 4200, 1.0)], frames=CONTEXT_FRAMES)
    assert frame_grid[1] == 0.5
    assert frame_grid[2] == 0.1
    planes = _decode_ticks(tmp_path / "audio-time-mask.mkv", ticks=CONTEXT_TICKS)
    for tick, value in enumerate(requested):
        assert len(set(planes[tick])) == 1, tick
        assert planes[tick][0][0] / 65535 == pytest.approx(value, abs=1 / 65535)


def test_a_partial_tick_is_integrated_rather_than_snapped(tmp_path):
    """A grant covering half of the last tick reports exactly half its strength."""
    requested, _ = _transport(tmp_path, frames=CONTEXT_FRAMES, grants=[(0, 77400, 0.25)])
    assert len(requested) == CONTEXT_TICKS
    assert set(requested[:64]) == {0.25}
    assert requested[64] == 0.125
    # 77,400 samples = 64 whole ticks plus 600 samples of the 65th.
    assert 64 * H3_AUDIO_SAMPLES_PER_TICK == 76800
    assert 77400 - 76800 == 600


def test_an_asymmetric_stereo_source_cannot_get_a_per_channel_mask(tmp_path):
    """One scalar per tick serves both channels: a stereo source cannot split its mask."""
    requested, _ = _transport(tmp_path, frames=CONTEXT_FRAMES, grants=[(0, 78000, 1.0)],
                               fixed=[(6000, 9000)])
    planes = _decode_ticks(tmp_path / "audio-time-mask.mkv", ticks=CONTEXT_TICKS)
    for tick, plane in enumerate(planes):
        # Red, green and blue agree on every pixel: one scalar, not one per channel.
        assert len({pixel for pixel in plane}) == 1
        assert {channel for pixel in plane for channel in pixel} == {plane[0][0]}
    # A fixed replacement over samples [6000, 9000) protects ticks 5 and 6 whole
    # and half of tick 7, alike on both channels.
    assert requested[5] == 0.0
    assert requested[6] == 0.0
    assert requested[7] == 0.5
    assert requested[4] == 1.0
    assert requested[8] == 1.0
    # The paired setter's two audio latent channels receive the same weights, so
    # this varying mask varies along time only: no channel can diverge from its peer.
    shape, channels = _pinned_setter_audio_latent([[[value]] for value in requested])
    assert shape == (1, 1, 2, CONTEXT_TICKS)
    assert channels == [requested, requested]


def test_fixed_replacement_holds_exactly_the_ticks_it_covers(tmp_path):
    """Fixed PCM has priority: its samples never count as generated on either side of a tick."""
    requested, _ = _transport(tmp_path, frames=CONTEXT_FRAMES, grants=[(0, 78000, 1.0)],
                               fixed=[(0, 3000)])
    assert requested[0] == 0.0
    assert requested[1] == 0.0
    # Tick 2 is half fixed and half granted, so only its generated half remains.
    assert requested[2] == 0.5
    assert set(requested[3:]) == {1.0}


def test_padding_past_the_sampled_source_is_not_generated(tmp_path):
    """A tick that runs past the sampled source integrates the samples the source has."""
    frames = 73
    ticks = audio_tick_count(frames)
    assert ticks == 122
    # 122 ticks cover 146,400 samples; the 73-frame run is 146,000.
    assert ticks * H3_AUDIO_SAMPLES_PER_TICK == 146400
    assert frames * H3_AUDIO_SAMPLES_PER_FRAME == 146000
    (tmp_path / "full").mkdir()
    (tmp_path / "bounded").mkdir()
    full, _ = _transport(tmp_path / "full", frames=frames, grants=[(0, 146000, 1.0)])
    assert set(full) == {1.0}
    bounded, _ = _transport(tmp_path / "bounded", frames=frames, grants=[(0, 120000, 1.0)])
    assert set(bounded[:100]) == {1.0}
    assert set(bounded[100:]) == {0.0}


def test_the_plan_fixture_context_tiles_the_tick_grid_exactly(tmp_path):
    """Origin 321 of the 413-frame plan fixture is exactly tick 535: 5/3 ticks per frame."""
    frames, origin = 413, 321
    ticks = audio_tick_count(frames)
    assert ticks == 688
    assert origin * H3_AUDIO_SAMPLES_PER_FRAME == 535 * H3_AUDIO_SAMPLES_PER_TICK == 642000
    requested, _ = _transport(tmp_path, frames=frames, grants=[(0, 642000, 1.0)])
    assert set(requested[:535]) == {1.0}
    assert set(requested[535:]) == {0.0}


def test_the_audio_grid_is_independent_of_the_video_latent_grid(tmp_path):
    """The audio transport pools nothing: a frame's grant holds only the ticks it covers."""
    frames = 22
    assert audio_tick_count(frames) == 37
    assert latent_frame_count(frames) == 7
    requested, _ = _transport(tmp_path, frames=frames, grants=[(4000, 6000, 1.0)])
    assert len(requested) == 37
    # Frame 2 alone is granted, and it covers ticks 3 and 4 only: no 1,4,4,4,4
    # grouping, so no neighbouring tick is reopened or held on its behalf.
    assert requested[3] == pytest.approx(2 / 3)
    assert requested[4] == 1.0
    assert set(requested[:3]) == {0.0}
    assert set(requested[5:]) == {0.0}
    # The video grid for the same intent is a different shape entirely.
    video = project_latent_grid(frames=frames, grants=[(2, 3, 1.0)])
    assert len(video.cells) == latent_frame_count(frames) == 7
    assert video.raster[1:5] == (1.0,) * 4
    assert [max(video.raster[start:stop]) for start, stop in temporal_groups(frames)] == list(video.cells)


def test_the_eight_tick_prefix_feather_is_exact_on_the_tick_grid(tmp_path):
    """The pinned 39-frame context is exactly 65 ticks, so its eight-tick feather is exact."""
    assert CONTEXT_FRAMES * H3_AUDIO_SAMPLES_PER_FRAME == CONTEXT_TICKS * H3_AUDIO_SAMPLES_PER_TICK == 78000
    assert 8 * H3_AUDIO_SAMPLES_PER_TICK == 9600
    frames = 73
    requested, _ = _transport(tmp_path, frames=frames, grants=[(0, 78000, 1.0)])
    assert set(requested[:CONTEXT_TICKS]) == {1.0}
    assert set(requested[CONTEXT_TICKS:]) == {0.0}
    feather = requested[CONTEXT_TICKS - 8:CONTEXT_TICKS]
    assert feather == [1.0] * 8
    # The removed path carried the same context as 39 whole frames and resampled
    # it onto 122 ticks, which bleeds across the feather boundary.
    removed = _removed_linear_resample(_frame_grid_values([(0, 78000, 1.0)], frames=frames), 122)
    assert 0.0 < removed[CONTEXT_TICKS] < 1.0
    assert 0.0 < removed[CONTEXT_TICKS - 1] < 1.0
    assert requested[CONTEXT_TICKS - 1] == 1.0


def test_frame_claims_round_outward_onto_the_tick_grid():
    """A provider restriction covers every tick its frames touch, combining by ``min``."""
    def claim(start, end, strength):
        return {"mask_claims": [{"provider": "fixture.conditioning", "stream": "audio",
                                 "interval": [start, end], "strength": strength}]}

    # Frames [4, 7) are samples [8000, 14000) = ticks [6, 12): 6.67 and 11.67 round outward.
    assert _socket_mask_tick_values(claim(4, 7, 0.75), frames=39, ticks=65) == (
        [1.0] * 6 + [0.75] * 6 + [1.0] * 53)
    # One 24 fps frame spans 5/3 ticks, so frame zero holds ticks 0 and 1: no tick
    # that touches a restricted frame is interpolated away from its hold.
    assert _socket_mask_tick_values(claim(0, 1, 0.0), frames=39, ticks=65) == [0.0, 0.0] + [1.0] * 63
    # Overlaps combine by ``min``: two 0.5 holds stay 0.5, never 0.25.
    assembly = {"mask_claims": [
        {"provider": "fixture.conditioning", "stream": "audio", "interval": [4, 10], "strength": 0.5},
        {"provider": "fixture.conditioning", "stream": "audio", "interval": [6, 12], "strength": 0.5}]}
    values = _socket_mask_tick_values(assembly, frames=39, ticks=65)
    assert values[6:10] == [0.5] * 4
    assert values[10] == 0.5
    assert _socket_mask_tick_values({"mask_claims": []}, frames=39, ticks=65) is None


def test_a_provider_restriction_reaches_the_paired_setter_on_the_tick_grid(harness):
    """A native edit with an audio grant multiplies the claim into the tick transport."""
    provider = PARITY._socket_provider(mask_only=True)
    inputs = PARITY._mask_provider_inputs(provider)
    _, result, graph = _compile(harness, "lm3-tick-claims", {
        "version": 2, "duration": 1, "prompt": "Regenerate the clip and hold beats 4 to 7.",
        "output": {"size": [64, 64]},
        "media": [{"id": "src", "asset": "matrix-clip", "role": "timeline", "modality": "video",
                   "at": {"frame": 0}, "range": [0, 1], "edit": [
                       {"stream": "video", "during": [0, 1], "mask": {"full_frame": True}},
                       {"stream": "audio", "during": [0, 1]}]}],
        "settings": {"turbo": {"enabled": False}},
    }, {"matrix-clip": harness.assets["srclip.mkv"]}, provider_inputs=inputs)
    assert graph["audio_time_mask"]["inputs"]["frame_load_cap"] == 65
    claims = PARITY.mask_values(graph, "socket_mask_audio")
    assert claims == [1.0] * 6 + [0.75] * 6 + [1.0] * 53
    audio = result["capabilities"]["audio_time_mask"]
    # The evidence mirrors the graph: the same factors, on the same tick grid, and
    # the multiply has two operands of one length.
    assert audio["provider_tick_multipliers"] == claims
    assert len(audio["effective_tick_values"]) == len(audio["decoded_tick_values"]) == 65
    assert audio["effective_tick_values"][6:12] == [0.75] * 6


def test_the_transport_reaches_the_paired_setter_as_the_tick_grid(harness):
    """F8: the loader reproduces ``Ta`` planes, so the setter's resize is an identity."""
    _, result, graph = _compile(harness, "lm3-paired-setter", STILL_CASE,
                                {"keyframe_image": harness.assets["portrait.png"]})
    raw_frames = result["capabilities"]["generation_timing"]["raw_frames"]
    ticks = audio_tick_count(raw_frames)
    assert raw_frames == CONTEXT_FRAMES
    assert ticks == CONTEXT_TICKS
    loader = graph["audio_time_mask"]["inputs"]
    assert loader["force_rate"] == H3_AUDIO_TICK_HZ
    assert loader["frame_load_cap"] == ticks
    # The transported bytes are the projection: one plane per tick, in order.
    values = result["capabilities"]["audio_time_mask"]["decoded_tick_values"]
    assert len(values) == ticks
    planes = _decode_ticks(harness.tmp / "compiled-lm3-paired-setter" / "audio-time-mask.mkv",
                           ticks=ticks)
    assert [plane[0][0] / 65535 for plane in planes] == pytest.approx(values)
    # The paired setter is the two-stream nested writer, fed from the transport.
    setter = graph["audio_time_mask_apply"]
    assert setter["class_type"] == "MiniMaxH3SetAVNoiseMask"
    crop = graph[setter["inputs"]["audio_mask"][0]]
    assert crop["class_type"] == "CropMask" and (crop["inputs"]["width"], crop["inputs"]["height"]) == (1, 1)
    # ``[Ta, 1, 1]`` is already the audio latent grid, so the resize is an identity
    # and the nested tensor is ``[1, 1, 2, Ta]`` with both channels identical.
    mask = [[[value]] for value in values]
    shape, channels = _pinned_setter_audio_latent(mask)
    assert shape == (1, 1, 2, ticks) == (1, 1, 2, 65)
    assert channels == [values, values]


def test_the_still_evidence_carries_the_direct_projection_only(harness):
    """F4: the still evidence drops ``resampled_40hz`` and reports the ticks themselves."""
    _, result, graph = _compile(harness, "lm3-still-evidence", STILL_CASE,
                                {"keyframe_image": harness.assets["portrait.png"]})
    audio = result["capabilities"]["audio_time_mask"]
    assert "resampled_40hz" not in audio
    assert "source_resampled_40hz" not in audio
    # The still evidence carries the transport itself: what the grid integrated,
    # what the bytes decode to, and how the run pads the model's own tick count.
    assert set(audio) == {"requested_tick_values", "decoded_tick_values", "padding"}
    ticks = audio["decoded_tick_values"]
    assert ticks == audio["requested_tick_values"] == [1.0] * CONTEXT_TICKS
    assert audio["padding"] == "generated"
    # The settled view reports the same direct projection, not a resampled copy.
    view = _sealed_plan(result)["reference_view"]["audio"]
    assert view["effective_40hz_mask"]["values"] == ticks
    assert view["effective_40hz_mask"]["basis"] == "direct 40 Hz integration of the decoded tick mask"
    assert view["effective_40hz_mask"]["precision"] is None
    assert view["decoded_frame_mask"] == ticks
    # The graph consumes exactly those ticks, and the run is one H3 length.
    assert graph["audio_time_mask"]["inputs"]["frame_load_cap"] == len(ticks) == CONTEXT_TICKS
