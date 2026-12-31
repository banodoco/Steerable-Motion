"""Focused proof for LM-1: the one model-owned H3 latent-grid projection.

The projection is the contract between the compiler's resolved intent and the
pinned H3 mask consumers. Creator grants pool to each video latent by ``max``
and holds pool by ``min``; the two classes are pooled separately before the
restriction caps the grant, and every pooled cell is broadcast back across its
canonical ``1,4,4,4,4`` group so the kept ``mask_temporal_reduce="max"``
reducer is an identity on the projected raster.
"""
from __future__ import annotations

import json
import pathlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generation.compile import _validate_snapshot_host  # noqa: E402
from generation.errors import CompilationError  # noqa: E402
from generation.prepare import (  # noqa: E402
    _native_host_lock_identity, _native_model_pins, _native_workflow_sources, prepare_request,
)
from generation.request import normalize_request  # noqa: E402
from h3 import engine_facts  # noqa: E402
from h3.generation import LIMITS, native_runtime_requirements, still_chunk  # noqa: E402
from h3.masks import MaskScheduleError, broadcast_latent_cells, project_latent_grid  # noqa: E402
from h3.timing import (  # noqa: E402
    H3_TEMPORAL_GROUP_PATTERN, ContinuationTimingError, latent_frame_count,
    temporal_group_index, temporal_group_span, temporal_groups,
)
from providers.contributions import snapshot_for_job  # noqa: E402


SEVEN_GROUPS = [(0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 18), (18, 22)]


def test_twenty_two_frames_become_seven_groups():
    assert sum(H3_TEMPORAL_GROUP_PATTERN) == 17
    assert temporal_groups(22) == SEVEN_GROUPS
    assert latent_frame_count(22) == 7
    assert [stop - start for start, stop in temporal_groups(22)] == [1, 4, 4, 4, 4, 1, 4]
    assert sum(stop - start for start, stop in temporal_groups(22)) == 22
    assert temporal_groups(5) == [(0, 1), (1, 5)]


def test_a_hold_at_seventeen_projects_to_one_cell():
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)], holds=[(17, 18, 0.0)])
    assert list(projection.cells) == [1, 1, 1, 1, 1, 0, 1]
    assert projection.latents == 7
    assert list(projection.raster) == [1.0] * 17 + [0.0] + [1.0] * 4


def test_group_boundaries():
    expected = {0: (0, 1), 1: (1, 5), 4: (1, 5), 5: (5, 9), 16: (13, 17), 17: (17, 18), 18: (18, 22)}
    assert {frame: temporal_group_span(frame) for frame in expected} == expected
    assert [temporal_group_index(frame) for frame in expected] == [0, 1, 1, 2, 4, 5, 6]
    # Only multiples of 17 form singleton groups.
    assert temporal_group_span(374) == (374, 375)
    assert temporal_group_span(17) == (17, 18)


def test_shifted_origin_maps_global_frames():
    # Plan 157 fixture: origin 321 = 360 - 39; anchors 538/611/695 are local 217/290/374.
    assert [temporal_group_index(frame) for frame in (217, 290, 374)] == [64, 86, 110]
    assert latent_frame_count(413) == 122
    projection = project_latent_grid(frames=413, origin=321, grants=[(321, 734, 1.0)],
                                     holds=[(695, 696, 0.0)])
    assert projection.latents == 122
    assert list(projection.cells[:110]) == [1.0] * 110
    assert projection.cells[110] == 0.0
    assert list(projection.cells[111:]) == [1.0] * 11
    assert projection.raster[374] == 0.0
    assert sum(value == 0.0 for value in projection.raster) == 1


def test_padded_tail_never_reopens_a_hold():
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)], holds=[(18, 20, 0.0)], delivered=20)
    assert list(projection.cells) == [1, 1, 1, 1, 1, 1, 0]
    assert list(projection.raster[18:]) == [0.0, 0.0, 0.0, 0.0]
    # A group wholly inside the trimmed padding stays protected.
    trimmed = project_latent_grid(frames=22, grants=[(0, 22, 1.0)], delivered=17)
    assert list(trimmed.cells) == [1, 1, 1, 1, 1, 0, 0]
    assert list(trimmed.raster[17:]) == [0.0] * 5


@pytest.mark.parametrize("frames", [0, 4, 6, 17, 18, 21, 23, -17])
def test_invalid_geometry_is_refused(frames):
    with pytest.raises(MaskScheduleError):
        project_latent_grid(frames=frames)
    with pytest.raises(ContinuationTimingError):
        temporal_groups(frames)


@pytest.mark.parametrize("kwargs", [{"delivered": 0}, {"delivered": 23}, {"origin": -1},
                                    {"origin": 1, "delivered": 1}])
def test_invalid_delivered_window_is_refused(kwargs):
    with pytest.raises(MaskScheduleError):
        project_latent_grid(frames=22, **kwargs)


@pytest.mark.parametrize("kwargs", [{"grants": [(5, 5, 1.0)]}, {"grants": [(0, 5, 2.0)]},
                                    {"holds": [(0, 5, -0.5)]}, {"grants": [(0, 5)]}])
def test_invalid_spans_are_refused(kwargs):
    with pytest.raises(MaskScheduleError):
        project_latent_grid(frames=22, **kwargs)


def test_partial_group_hold_stays_protected():
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)], holds=[(18, 20, 0.0)])
    assert list(projection.cells) == [1, 1, 1, 1, 1, 1, 0]
    # The kept max reducer must not reopen frames 20-21 of the same group.
    assert list(projection.raster[18:22]) == [0.0] * 4


def test_partial_group_grant_fills_its_whole_cell():
    projection = project_latent_grid(frames=22, grants=[(18, 20, 1.0)])
    assert list(projection.cells) == [0, 0, 0, 0, 0, 0, 1]
    assert list(projection.raster[:18]) == [0.0] * 18
    assert list(projection.raster[18:22]) == [1.0] * 4


def test_overlapping_holds_combine_by_minimum():
    projection = project_latent_grid(frames=22, grants=[(0, 22, 1.0)],
                                     holds=[(18, 20, 0.5), (20, 22, 0.5)])
    assert projection.cells[6] == 0.5


def test_group_helper_matches_the_shipped_still_chunk():
    for frame in range(5 * 17 + 5):
        assert list(temporal_group_span(frame)) == still_chunk(frame)


def test_broadcast_carries_spatially_prepooled_planes():
    planes = tuple((float(index), float(index) + 0.5) for index in range(7))
    raster = broadcast_latent_cells(planes, frames=22)
    assert len(raster) == 22
    assert raster[0] == planes[0]
    assert raster[1] == raster[4] == planes[1]
    assert raster[16] == planes[4]
    assert raster[17] == planes[5]
    assert raster[18] == raster[21] == planes[6]
    with pytest.raises(MaskScheduleError):
        broadcast_latent_cells(planes[:6], frames=22)


def _frozen_facts():
    frozen = json.loads((ROOT / "tests" / "fixtures" / "facts.json").read_text(encoding="utf-8"))
    return SimpleNamespace(
        comfy_commit=lambda: frozen["comfy_commit"],
        locked_models=lambda: {name: SimpleNamespace(**row) for name, row in frozen["locked_models"].items()},
        custom_node_sources=lambda: {name: SimpleNamespace(**pin)
                                     for name, pin in frozen["custom_node_sources"].items()},
    )


def test_mutating_the_projection_module_bytes_is_refused(monkeypatch):
    with engine_facts.bound(_frozen_facts()):
        prepared = prepare_request(normalize_request({
            "version": 2, "duration": 1, "prompt": "A scene.",
            "output": {"size": [64, 64]}, "media": [],
            "settings": {"turbo": {"enabled": False}},
        }))
        job = prepared["job"]
        models = _native_model_pins(job)
        admitted = _native_workflow_sources(job)
        assert {"h3/masks.py", "h3/timing.py"} <= set(admitted)
        snapshot = snapshot_for_job(LIMITS, job, None, native_models=models,
            native_runtime=native_runtime_requirements(), native_workflow_sources=admitted,
            native_host_lock_identity=_native_host_lock_identity(models))
        _validate_snapshot_host(snapshot, job)

        real_read_bytes = pathlib.Path.read_bytes

        def tampered(self):
            data = real_read_bytes(self)
            if self.name == "masks.py" and self.parent.name == "h3":
                return data + b"\n# projection changed after admission\n"
            return data

        monkeypatch.setattr(pathlib.Path, "read_bytes", tampered)
        mutated = _native_workflow_sources(job)
        assert mutated != admitted
        assert mutated["h3/masks.py"] != admitted["h3/masks.py"]
        with pytest.raises(CompilationError, match="workflow sources drift"):
            _validate_snapshot_host(snapshot, job)
