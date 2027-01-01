"""Focused proof for Plan 157 LM-2: regional edits and provider holds survive the grid.

The compiler resolves what may change (grants) and what must stay (holds and
provider restrictions), and the pinned H3 consumers apply them on their own grids.
This file proves the LM-2 half of that contract on CPU only:

- restrictive claims combine by ``min`` (never by multiplying) and pool onto the
  canonical ``1,4,4,4,4`` temporal cell by ``min``, so an unrestricted neighbour
  frame inside a group can never reopen a restricted cell;
- the kept V2V ``mask_temporal_reduce="max"`` reducer is an identity on the
  emitted ``[R, Hv, Wv]`` raster because every cell is broadcast across its group;
- the paired ``MiniMaxH3SetAVNoiseMask`` receives ``[Tv, Hv, Wv]`` -- one uniform
  plane per latent cell -- so its own trilinear resize has nothing to interpolate;
- the audio stream is untouched and keeps one restriction per frame;
- a narrow moving grant is either preserved by ``max`` pooling or refused, never
  silently dropped, and a window boundary is emitted as the whole cell.

The paired-setter arithmetic is pinned here as calculated CPU expectations (the
plan's own ``(5.5 * 22 / 7) - 0.5 = 16 + 11/14`` sample), not a render. Fixtures
are synthetic; no real media, GPU or live quality claim is involved.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generation.compile import _cell_aligned_window, _combined_strength_mask, _raster_cells  # noqa: E402
from generation.errors import CompilationError  # noqa: E402
from h3.generation import (  # noqa: E402
    H3_LATENT_PIXEL_POOL, _socket_mask_cells, _socket_mask_values,
)
from h3.masks import project_latent_grid  # noqa: E402
from h3.timing import latent_frame_count, temporal_groups  # noqa: E402


def _load_parity_harness():
    spec = importlib.util.spec_from_file_location(
        "steerable_lm2_parity", ROOT / "tests" / "test_h3_pack_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARITY = _load_parity_harness()
#: The EX-1 fixture claims: video [2, 10) at 0.25, video [6, 14) at 0.5, audio [4, 7) at 0.75.
CLAIMS_39 = [1.0] + [0.25] * 3 + [0.5] + [1.0] * 7
RASTER_39 = [1.0] + [0.25] * 12 + [0.5] * 4 + [1.0] * 22
#: The paired setter's admitted ComfyUI-H3-Motion-Context-MultiRef revision.
H3_NODE_PIN = "361624fb406b63eb6694442eac6c895fc1533a70"


def _assembly(*claims):
    return {"mask_claims": [
        {"provider": "fixture.conditioning", "stream": stream, "interval": list(interval), "strength": strength}
        for stream, interval, strength in claims]}


def _fixture_assembly():
    """The admitted parity fixture's own resolved claims."""
    return _assembly(("video", (2, 10), 0.25), ("video", (6, 14), 0.5), ("audio", (4, 7), 0.75))


def _single_pixel_frames(values):
    """One ``[1, 1]`` plane per value, so a resize can only work on the temporal axis."""
    return [[[value]] for value in values]


def _pinned_mask_resize(source, target):
    """Resize a ``[B, H, W]`` MASK the way the pinned paired setter's reshape does.

    ``source`` is one list per frame of rows of ``Fraction`` values and ``target``
    is ``(Tv, Hv, Wv)``: trilinear interpolation with ``align_corners=False``, the
    arithmetic Plan 157 pins at ``(5.5 * 22 / 7) - 0.5 = 16 + 11/14``.
    """
    count = len(source)
    height, width = len(source[0]), len(source[0][0])
    latents, latent_height, latent_width = target

    def axis(index, out_size, in_size):
        position = max(Fraction(0), Fraction(2 * index + 1, 2) * in_size / out_size - Fraction(1, 2))
        low = min(int(position), in_size - 1)
        return low, min(low + 1, in_size - 1), position - low

    result = []
    for frame in range(latents):
        first, second, weight = axis(frame, latents, count)
        plane = []
        for row in range(latent_height):
            top, bottom, row_weight = axis(row, latent_height, height)
            line = []
            for column in range(latent_width):
                left, right, column_weight = axis(column, latent_width, width)
                corners = (((top, 1 - row_weight), (left, 1 - column_weight)),
                           ((top, 1 - row_weight), (right, column_weight)),
                           ((bottom, row_weight), (left, 1 - column_weight)),
                           ((bottom, row_weight), (right, column_weight)))
                sample = Fraction(0)
                for (y, y_weight), (x, x_weight) in corners:
                    for z, z_weight in ((first, 1 - weight), (second, weight)):
                        sample += source[z][y][x] * y_weight * x_weight * z_weight
                line.append(sample)
            plane.append(line)
        result.append(plane)
    return result


def _line_video(path, *, frames, size, columns):
    """Write a synthetic FFV1 gray video of one moving one-pixel line per frame."""
    width, height = size
    raw = bytearray()
    for column in columns[:frames]:
        plane = bytearray(width * height)
        for row in range(height):
            plane[row * width + column] = 255
        raw.extend(plane)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
         "-r", "24", "-i", "-", "-frames:v", str(frames), "-c:v", "ffv1", "-level", "3",
         "-pix_fmt", "gray", str(path)],
        input=bytes(raw), check=True, capture_output=True, timeout=120)
    return str(path)


def _static_line(path, *, size, column):
    """Write a synthetic one-pixel-line still as a binary edit mask."""
    width, height = size
    image = Image.new("L", size, 0)
    for row in range(height):
        image.putpixel((column, row), 255)
    image.save(path)
    return str(path)


def _decode_gray(path, *, frames, size):
    """Decode a lossless raster back to the exact bytes the sampler consumes."""
    width, height = size
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                          check=True, capture_output=True, timeout=120)
    data = proc.stdout
    assert len(data) == width * height * frames, (len(data), width * height * frames)
    return [data[index * width * height:(index + 1) * width * height] for index in range(frames)]


def _columns(frame):
    """The one-pixel columns a decoded 32-wide frame carries."""
    return {index % 32 for index, value in enumerate(frame) if value}


def _sample_columns(width):
    """The pixels the pinned node samples at 16x reduction, as the survival check models it."""
    return {column + delta for column in range(7, width - 1, 16) for delta in (0, 1)}


@pytest.fixture(autouse=True)
def installed_facts():
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())


def _pinned_setter_schema():
    """The setter's declared CPU-runtime contract, when this install carries the pin cache."""
    import vibecomfy

    cache = (Path(vibecomfy.__file__).resolve().parent / "porting" / "cache" / "object_info"
             / "ComfyUI-H3-Motion-Context-MultiRef@cpu-runtime.json")
    if not cache.is_file():
        return None
    return json.loads(cache.read_text(encoding="utf-8"))["MiniMaxH3SetAVNoiseMask"]


@pytest.fixture(scope="module")
def harness():
    """The EX-1 parity harness: frozen facts, synthetic assets and one compiled tmp root."""
    par = PARITY.GraphParityTests
    par.tmp = Path(tempfile.mkdtemp(prefix="lm2-latent-"))
    par.goldens = json.loads((ROOT / "tests" / "fixtures" / "parity_goldens.json").read_text(encoding="utf-8"))
    par.assets = {}
    par._make_assets()
    return par


def _compile(par, name, raw, asset_map, **kwargs):
    """Compile one admitted request through the real compiler using the parity harness."""
    return par("test_mask_provider_only")._compile_case(name, raw, asset_map, **kwargs)


def test_two_half_restrictions_combine_by_minimum_not_by_product():
    """Two overlapping 0.5 holds stay 0.5; multiplying would silently weaken them to 0.25."""
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)],
                                     holds=[(1, 9, 0.5), (5, 13, 0.5)])
    assert projection.cells[1] == 0.5
    assert projection.cells[2] == 0.5
    assert projection.cells[3] == 0.5
    assert projection.cells[4] == 1.0
    assert list(projection.raster[:13]) == [1.0] + [0.5] * 12


def test_fractional_overlap_pools_by_minimum_over_the_cell():
    """A 0.75 hold and a 0.25 hold overlapping inside one group hold the whole group at 0.25."""
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)],
                                     holds=[(2, 8, 0.75), (4, 6, 0.25)])
    assert projection.cells[1] == 0.25
    assert projection.cells[2] == 0.25
    assert projection.cells[3] == 1.0
    assert list(projection.raster[5:9]) == [0.25] * 4


def test_a_grant_maximum_cannot_reopen_a_held_cell():
    """The interacting grant maxima, restrictive minima and grouping never reopen a protected frame."""
    projection = project_latent_grid(frames=22, grants=[(18, 22, 1.0)], holds=[(18, 19, 0.0)])
    assert projection.cells[6] == 0.0
    assert list(projection.raster[18:22]) == [0.0] * 4
    # Frames the claims never touched keep the permission their own class gave them.
    assert list(projection.raster[:18]) == [0.0] * 18


def test_a_restriction_pools_by_minimum_and_broadcasts_back_across_its_group():
    """The kept V2V max reducer is an identity on the projected raster."""
    cells = _socket_mask_cells(_fixture_assembly(), "video", frames=39)
    assert len(cells) == latent_frame_count(39) == 12
    assert cells == CLAIMS_39
    raster = _socket_mask_values(_fixture_assembly(), "video", frames=39)
    assert raster == RASTER_39
    assert [max(raster[start:stop]) for start, stop in temporal_groups(39)] == cells
    assert [min(raster[start:stop]) for start, stop in temporal_groups(39)] == cells


def test_audio_restrictions_stay_frame_level_and_independent():
    """The audio stream keeps one restriction per frame: no temporal pooling, no video coupling."""
    assembly = _assembly(("audio", (4, 7), 0.75), ("audio", (6, 9), 0.5))
    values = _socket_mask_values(assembly, "audio", frames=39)
    assert values == [1.0] * 4 + [0.75] * 2 + [0.5] * 3 + [1.0] * 30
    assert _socket_mask_cells(assembly, "audio", frames=39) == values
    # The fixture's own audio claim is untouched by the video projection.
    assert _socket_mask_values(_fixture_assembly(), "audio", frames=39) == [1.0] * 4 + [0.75] * 3 + [1.0] * 32


def test_the_pinned_setter_resamples_a_sampled_raster_and_holds_a_latent_grid():
    """Plan 157's pinned arithmetic: the sampled raster bleeds, the latent grid cannot."""
    frames, latents = 22, 7
    assert len(temporal_groups(frames)) == latents
    restricted = [Fraction(1)] * frames
    restricted[17] = Fraction(0)
    bled = _pinned_mask_resize(_single_pixel_frames(restricted), (latents, 1, 1))
    # Trilinear resize samples the sixth cell at (5.5 * 22 / 7) - 0.5 = 16 + 11/14,
    # so a hold on frame 17 alone arrives as 3/14 instead of zero.
    assert bled[5][0][0] == Fraction(3, 14)
    planes = _single_pixel_frames(project_latent_grid(
        frames=frames, grants=[(0, frames, 1.0)], holds=[(17, 18, 0.0)]).cells)
    assert planes[5][0][0] == Fraction(0)
    assert _pinned_mask_resize(planes, (latents, 1, 1)) == planes


def test_the_fixture_raster_would_bleed_where_the_projection_does_not():
    """The 39-frame fixture fits ``Tv = 12``; only the projected grid arrives exactly."""
    cells = [Fraction(value) for value in CLAIMS_39]
    planes = _single_pixel_frames(cells)
    assert _pinned_mask_resize(planes, (12, 1, 1)) == planes
    unpooled = [Fraction(1)] * 2 + [Fraction(1, 4)] * 12 + [Fraction(1, 2)] * 4 + [Fraction(1)] * 21
    bled = _pinned_mask_resize(_single_pixel_frames(unpooled), (12, 1, 1))
    # 29/32 = 1 - 0.125 + 0.25 * 0.125: frame-level claims would restrict the first
    # two frames of the run, which no claim covers.
    assert bled[0][0][0] == Fraction(29, 32)
    assert [plane[0][0] for plane in bled] != cells


def test_a_moving_one_pixel_line_is_pooled_by_maximum_and_a_missed_line_is_refused(tmp_path):
    """A narrow moving grant stays visible in its cell or is refused, never silently dropped."""
    frames, size = 22, (32, 32)
    samples = _sample_columns(size[0])
    assert samples == {7, 8, 23, 24}
    moving = [7 if frame < 11 else 8 for frame in range(frames)]
    line = _line_video(tmp_path / "moving-line.mkv", frames=frames, size=size, columns=moving)
    still = _static_line(tmp_path / "static-line.png", size=size, column=23)
    output = _combined_strength_mask(
        [(line, "video", (0, frames), 1.0, "moving one-pixel line"),
         (still, "image", (13, frames), 1.0, "static one-pixel line")],
        frames=frames, destination=tmp_path, size=size)
    rasters = _decode_gray(output, frames=frames, size=size)
    for start, stop in _raster_cells(frames):
        # Group-constant: the max reducer has nothing left to lift.
        assert len({rasters[frame] for frame in range(start, stop)}) == 1
    # ``max`` keeps the small moving edit visible: the union of the positions the
    # line occupied inside its own cell is what the sampler receives.
    assert _columns(rasters[0]) == {7}
    assert _columns(rasters[1]) == {7}
    assert _columns(rasters[5]) == {7}
    assert _columns(rasters[9]) == {7, 8}
    assert _columns(rasters[13]) == {8, 23}
    assert _columns(rasters[17]) == {8, 23}
    assert _columns(rasters[21]) == {8, 23}
    # A line that misses every sample centre of its token is refused, never shipped empty.
    missed = [1] * frames
    with pytest.raises(CompilationError) as caught:
        _combined_strength_mask(
            [(_line_video(tmp_path / "missed-line.mkv", frames=frames, size=size, columns=missed),
              "video", (0, frames), 1.0, "missed one-pixel line")],
            frames=frames, destination=tmp_path / "missed", size=size)
    assert "vanishes on the model grid" in str(caught.value)
    assert not set(missed) & samples


def test_a_bounded_window_is_widened_to_the_cells_the_sampler_can_hold():
    """A window boundary inside a cell is emitted as the whole cell, not widened silently."""
    assert _raster_cells(22) == [(0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 18), (18, 22)]
    assert _cell_aligned_window((2, 6), frames=22) == (1, 9)
    assert _cell_aligned_window((0, 22), frames=22) == (0, 22)


def test_provider_claims_reach_the_paired_setter_as_the_latent_grid(harness):
    """F8: the paired setter's tensor is ``[Tv, Hv, Wv]``, so its reshape is an identity."""
    provider = PARITY._socket_provider(mask_only=True)
    inputs = PARITY._mask_provider_inputs(provider)
    _, _, graph = _compile(harness, "lm2-paired-setter", {
        "version": 2, "duration": 1, "prompt": "A subject waves.",
        "output": {"size": [64, 64]},
        "media": [{"id": "portrait", "asset": "portrait", "role": "reference", "modality": "image"}],
        "settings": {"turbo": {"enabled": False}},
    }, {"portrait": harness.assets["portrait.png"]}, provider_inputs=inputs,
        branches=[{"id": "primary", "encoder": "Omni"}])
    assert graph["socket_mask_apply"]["class_type"] == "MiniMaxH3SetAVNoiseMask"
    values = PARITY.mask_values(graph, "socket_mask_video")
    assert values == CLAIMS_39
    # One plane per projected latent cell, at the pinned 16x16-pixels-per-cell grid.
    assert len(values) == latent_frame_count(39) == 12
    planes = [row for ident, row in graph.items()
              if row["class_type"] == "SolidMask" and ident.startswith("socket_mask_video_")]
    assert planes
    assert {(row["inputs"]["width"], row["inputs"]["height"]) for row in planes} == {
        (64 // H3_LATENT_PIXEL_POOL, 64 // H3_LATENT_PIXEL_POOL)}
    # The setter's own trilinear reshape is then an identity on that tensor.
    latent = _pinned_mask_resize(
        _single_pixel_frames([Fraction(value) for value in values]), (12, 1, 1))
    assert [plane[0][0] for plane in latent] == [Fraction(value) for value in values]
    # The audio stream is untouched: one restriction per sampled frame, not per cell.
    assert PARITY.mask_values(graph, "socket_mask_audio") == [1.0] * 4 + [0.75] * 3 + [1.0] * 32
    # The pinned CPU-runtime schema is the two-stream nested format: a stock
    # single-tensor setter would drop the audio mask and regenerate protected audio.
    schema = _pinned_setter_schema()
    if schema is not None:
        assert schema["git_commit"] == H3_NODE_PIN
        assert schema["input_order_all"] == ["latent", "video_mask", "audio_mask"]
        assert set(graph["socket_mask_apply"]["inputs"]) == set(schema["input_order_all"])
        assert schema["inputs"]["optional"]["video_mask"] == ["MASK"]
        assert schema["inputs"]["optional"]["audio_mask"] == ["MASK"]


def test_the_guide_only_control_emits_no_restriction_nodes(harness):
    """A timed guide and an unclaiming provider touch no mask: guide-only stays conditioning."""
    for name, provider in (("lm2-guide-only", None), ("lm2-guide-provider", PARITY._socket_provider())):
        _, _, graph = _compile(harness, name, {
            "version": 2, "duration": 1, "prompt": "End at the still.",
            "output": {"size": [64, 64]},
            "media": [{"id": "end", "asset": "end_image", "role": "guide", "modality": "image", "at": -1}],
            "settings": {"turbo": {"enabled": False}},
        }, {"end_image": harness.assets["end.png"]},
            provider_inputs=PARITY._mask_provider_inputs(provider) if provider is not None else None)
        assert not any(ident.startswith("socket_mask") for ident in graph), name
        guides = [row for row in graph.values() if row["class_type"] == "MiniMaxH3AddGuide"]
        assert len(guides) == 1, name
        assert guides[0]["inputs"]["frame_idx"] == 23, name
