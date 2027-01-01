"""Plan 157 LM-5: the joined default delivered through the real mask consumers.

LM-1 projects creator intent onto the H3 grid, LM-2 keeps regional edits and
provider holds exact on every consumer grid, LM-3 transports the audio mask on
the model's own 40 Hz ticks, and LM-4 backs suffix stills inside a preserved
prefix. This file proves the joined default end to end on CPU, on the plan's own
fixture - 360 delivered prefix frames plus 360 new frames, a 39-frame context,
sampled origin 321 and a 413-frame run, so ``Tv = 122`` video latents and
``Ta = 688`` audio ticks:

- the compiled grid is the pinned CPU projection: the same ``h3.masks`` functions
  the graph is built from describe the latent steps the graph writes, the
  preserved context steps and the delivered still holds;
- the managed reload reproduces those bytes and the sealed plan reports the same
  grid, so a dry run cannot state a grid no consumer applies;
- composition restores every protected prefix frame and still hold byte for byte,
  and ``take_range(drop)`` is the whole suffix;
- the three failures the plan names really fail: a wrong stream or shape, an
  altered protected byte and a stale projection digest.

Fixtures are synthetic generated imagery and PCM; no owner media, GPU or live
quality claim is involved. The paired-setter and composition arithmetic are
calculated CPU expectations, not a render.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from generation.compile import compile_job  # noqa: E402
from generation.compose import compose_candidate  # noqa: E402
from generation.errors import CompilationError  # noqa: E402
from generation.prepare import prepare_request  # noqa: E402
from generation.request import normalize_request  # noqa: E402
from generation.stages import _sealed_plan  # noqa: E402
from generation.take import take_range  # noqa: E402
from generation.verify import VerificationError, verify_candidate  # noqa: E402
from h3.generation import (  # noqa: E402
    H3_AUDIO_SAMPLES_PER_FRAME,
    H3_AUDIO_SAMPLES_PER_TICK,
    H3_AUDIO_TICK_HZ,
    H3_LATENT_PIXEL_POOL,
    _socket_latent_mask,
    _socket_mask_cells,
    _socket_mask_values,
    audio_tick_count,
)
from h3.masks import MaskScheduleError, broadcast_latent_cells, project_latent_grid  # noqa: E402
from h3.timing import (  # noqa: E402
    is_h3_run,
    latent_frame_count,
    plan_continuation,
    temporal_group_index,
    temporal_groups,
)


def _load_parity_harness():
    spec = importlib.util.spec_from_file_location(
        "steerable_lm5_parity", ROOT / "tests" / "test_h3_pack_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARITY = _load_parity_harness()
#: The plan fixture: 360 delivered prefix frames, 360 new frames, context 39.
PREFIX_FRAMES = 360
DELIVERED_FRAMES = 720
DELIVERED_SECONDS = 30
CONTEXT_FRAMES = 39
ORIGIN = 321
RAW_FRAMES = 413
TV = 122
TA = 688
ANCHOR_DELIVERED = (538, 611, 695)
ANCHOR_LOCAL = (217, 290, 374)
ANCHOR_STEPS = (64, 86, 110)
CONTEXT_STEPS = tuple(range(12))
CANVAS = (64, 64)


def _case():
    """The plan fixture as one authored request."""
    media = [{"id": "source", "asset": "source", "role": "timeline", "modality": "video",
              "at": {"frame": 0}, "range": [0, PREFIX_FRAMES // 24]}]
    for index, frame in enumerate(ANCHOR_DELIVERED):
        media.append({"id": f"hold-{index}", "asset": f"still-{index}", "role": "timeline",
                      "modality": "image", "at": {"frame": frame}, "hold": "chunk"})
    return {"version": 2, "duration": DELIVERED_SECONDS,
            "prompt": "Continue the speaker and hold the three marked stills exactly.",
            "output": {"size": list(CANVAS)}, "media": media, "settings": {}}


def _render(path, *, frames, size, color, freq=None):
    """One synthetic source: generated imagery, and synthetic PCM when asked."""
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-v", "error", "-y",
               "-f", "lavfi", "-i", f"color=c={color}:s={size[0]}x{size[1]}:r=24"]
    if freq is not None:
        command += ["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000"]
    command += ["-frames:v", str(frames), "-t", f"{frames / 24:.9f}"]
    command += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if freq is not None:
        command += ["-c:a", "pcm_s16le", "-shortest"]
    command += ["-fflags", "+bitexact", str(path)]
    subprocess.run(command, check=True, capture_output=True, timeout=600)
    return path


def _still(path, *, color, size=CANVAS):
    Image.new("RGB", size, color).save(path)
    return path


def _compile(harness, name, raw, asset_map, **kwargs):
    """Compile one admitted request through the real compiler using the parity harness."""
    return harness._compile_case(name, raw, asset_map, **kwargs)


def _decode_rgb(path, *, frames, size, pixel_format="gbrp"):
    """Return the exact decoded frame bytes a preservation check compares."""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                           "-pix_fmt", pixel_format, "-"], check=True, capture_output=True, timeout=600)
    width, height = size
    stride = width * height * (3 if pixel_format == "gbrp" else 1)
    data = proc.stdout
    assert len(data) == stride * frames, (len(data), stride * frames)
    return [data[index * stride:(index + 1) * stride] for index in range(frames)]


def _protected_delivered_frames(anchors):
    """Every delivered frame composition restores: the prefix and each still hold."""
    frames = set(range(PREFIX_FRAMES))
    for row in anchors:
        frames.update(range(*row["delivered_hold"]))
    return frames



def _protected_sources(harness, anchors, *, prefix, size):
    """The exact source pixels each protected delivered frame must carry."""
    source = _decode_rgb(harness.assets["prefix-360.mkv"], frames=prefix, size=size)
    expected = {frame: source[frame] for frame in range(prefix)}
    for index, row in enumerate(anchors):
        still = _decode_rgb(harness.assets[f"still-{index}.png"], frames=1, size=size)[0]
        for frame in range(*row["delivered_hold"]):
            expected[frame] = still
    return expected


def _assembly(*claims):
    return {"mask_claims": [
        {"provider": "fixture.conditioning", "stream": stream, "interval": list(interval), "strength": strength}
        for stream, interval, strength in claims]}


@pytest.fixture(autouse=True)
def installed_facts():
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())


@pytest.fixture(scope="module")
def harness():
    """The EX-1 parity harness with the plan fixture's own synthetic assets."""
    par = PARITY.GraphParityTests
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())
    par.tmp = Path(tempfile.mkdtemp(prefix="lm5-latent-delivery-"))
    par.goldens = json.loads((ROOT / "tests" / "fixtures" / "parity_goldens.json").read_text(encoding="utf-8"))
    par.assets = {}
    par._make_assets()
    par.assets["prefix-360.mkv"] = str(_render(par.tmp / "prefix-360.mkv", frames=PREFIX_FRAMES,
                                               size=CANVAS, color="blue", freq=440))
    for index, color in enumerate(("red", "green", "navy")):
        par.assets[f"still-{index}.png"] = str(_still(par.tmp / f"still-{index}.png", color=color))
    par.assets["stand-in-720.mkv"] = str(_render(par.tmp / "stand-in-720.mkv", frames=DELIVERED_FRAMES,
                                                 size=CANVAS, color="magenta", freq=660))
    yield par("test_prefix_continuation")
    shutil.rmtree(par.tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def joined(harness):
    """The joined job: one compile, shared by the delivery cases."""
    prepared, result, graph = _compile(harness, "lm5-joined", _case(), {
        "source": harness.assets["prefix-360.mkv"],
        "still-0": harness.assets["still-0.png"],
        "still-1": harness.assets["still-1.png"],
        "still-2": harness.assets["still-2.png"],
    })
    return {"harness": harness, "prepared": prepared, "result": result, "graph": graph}


def _anchors(result):
    return result["capabilities"]["prefix_context"]["anchors"]


def _joined_holds(anchors):
    """Every hold the joined route carries: the preserved context, then the stills."""
    return [(0, CONTEXT_FRAMES, 0.0),
            *[(row["sampled_chunk"][0], row["sampled_chunk"][1], 0.0) for row in anchors]]


def _projection(anchors, frames=RAW_FRAMES):
    """The pinned projection of the joined route's holds onto the run's own grid."""
    return project_latent_grid(frames=frames, grants=[(0, frames, 1.0)], holds=_joined_holds(anchors))


def test_the_fixture_is_the_pinned_projection():
    """Origin 321, raw 413, Tv 122, Ta 688; the anchors land on steps 64, 86 and 110."""
    timing = plan_continuation(source_end=PREFIX_FRAMES // 24, output_duration=DELIVERED_SECONDS)
    assert (timing.source_frames, timing.requested_new_frames, timing.context_frames) == (
        PREFIX_FRAMES, DELIVERED_FRAMES - PREFIX_FRAMES, CONTEXT_FRAMES)
    assert timing.raw_extension_frames == RAW_FRAMES
    origin = timing.source_frames - timing.context_frames
    assert origin == ORIGIN
    assert is_h3_run(RAW_FRAMES)
    assert latent_frame_count(RAW_FRAMES) == TV == len(temporal_groups(RAW_FRAMES))
    assert audio_tick_count(RAW_FRAMES) == TA
    # The 39-frame context is exactly 65 ticks, so its eight-tick feather is exact.
    assert CONTEXT_FRAMES * H3_AUDIO_SAMPLES_PER_FRAME == 65 * H3_AUDIO_SAMPLES_PER_TICK
    assert [frame - origin for frame in ANCHOR_DELIVERED] == list(ANCHOR_LOCAL)
    assert [temporal_group_index(frame) for frame in ANCHOR_LOCAL] == list(ANCHOR_STEPS)
    # The preserved context is the first twelve latent steps; every anchor owns a
    # separate step well outside it.
    assert temporal_group_index(CONTEXT_FRAMES - 1) == len(CONTEXT_STEPS) - 1
    assert min(ANCHOR_STEPS) > max(CONTEXT_STEPS)


def test_the_joined_job_compiles_the_projected_grid(joined):
    """The compiled graph writes the steps the pinned CPU projection describes."""
    result, graph = joined["result"], joined["graph"]
    context = result["capabilities"]["prefix_context"]
    assert (context["source_frames"], context["context_frames"], context["raw_frames"]) == (
        PREFIX_FRAMES, CONTEXT_FRAMES, RAW_FRAMES)
    assert context["delivered_frames"] == DELIVERED_FRAMES
    assert context["frame_map"][0] == ORIGIN
    assert len(context["frame_map"]) == RAW_FRAMES

    anchors = _anchors(result)
    assert [row["delivered_frame"] for row in anchors] == list(ANCHOR_DELIVERED)
    assert [row["sampled_frame"] for row in anchors] == list(ANCHOR_LOCAL)
    assert [temporal_group_index(row["sampled_frame"]) for row in anchors] == list(ANCHOR_STEPS)
    assert [row["binding"] for row in anchors] == [f"still_{row['occurrence']}" for row in anchors]

    # The pinned projection, run on the compiled holds, is the compiled grid: the
    # pooled cells are exactly the graph's own steps, and every other cell is
    # generated.
    projection = _projection(anchors)
    assert len(projection.cells) == TV
    pooled = [index for index, value in enumerate(projection.cells) if value == 0.0]
    assert set(CONTEXT_STEPS) <= set(pooled)
    assert set(ANCHOR_STEPS) <= set(pooled)
    # A delivered hold of four frames straddles the local cell boundary the sampled
    # origin creates (321 is not a multiple of 17), so it pools onto exactly the
    # local steps its own frames occupy - never onto a neighbour the creator never
    # held.
    for row in anchors:
        occupied = {temporal_group_index(frame) for frame in range(*row["sampled_chunk"])}
        around = {temporal_group_index(frame)
                  for frame in range(row["sampled_chunk"][0] - 17, row["sampled_chunk"][1] + 17)}
        assert occupied <= set(pooled)
        assert {step for step in pooled if step in around} == occupied
    assert set(pooled) == set(CONTEXT_STEPS) | {
        temporal_group_index(frame) for row in anchors for frame in range(*row["sampled_chunk"])}
    # The kept V2V ``max`` reducer is an identity on the broadcast raster, and the
    # raster is group-constant: no granted neighbour inside a group is reopened.
    assert projection.raster == tuple(broadcast_latent_cells(projection.cells, frames=RAW_FRAMES))
    for index, (start, stop) in enumerate(temporal_groups(RAW_FRAMES)):
        assert len(set(projection.raster[start:stop])) == 1
        assert projection.raster[start] == projection.cells[index]

    # The graph writes one backed writer per still, each relinking the previous
    # latent, on the sampled run's own clock.
    writers = [ident for ident, row in graph.items()
               if row["class_type"] == "MiniMaxH3CustomKeyframesMasked"]
    assert len(writers) == len(anchors) == 3
    context_node = next(ident for ident, row in graph.items()
                        if row["class_type"] == "MiniMaxH3ExistingVideoMaskedContext")
    latent = [context_node, 0]
    for ident, row in zip(writers, anchors):
        inputs = graph[ident]["inputs"]
        assert inputs["latent"] == latent
        assert inputs["keyframe_position_1"] == row["sampled_frame"]
        assert json.loads(inputs["keyframe_state"]) == {"count": 1, "positions": [row["sampled_frame"]]}
        latent = [ident, 0]
    assert latent == [writers[-1], 0]


def test_the_joined_job_keeps_the_audio_context_mask(joined):
    """The picture stream gains owners; the audio stays the context's own mask."""
    result, graph = joined["result"], joined["graph"]
    assert audio_tick_count(RAW_FRAMES) == TA
    # No transport and no paired setter on this route: the pinned context node owns
    # the audio mask, including its eight-tick feather, and nothing rewrites it.
    assert not any(row["class_type"] == "MiniMaxH3SetAVNoiseMask" for row in graph.values())
    assert not any(ident.startswith("socket_mask") for ident in graph)
    context = next(row for row in graph.values()
                   if row["class_type"] == "MiniMaxH3ExistingVideoMaskedContext")
    assert context["inputs"]["context_length"] == CONTEXT_FRAMES
    assert context["inputs"]["audio_feather_ticks"] == 8
    loader = graph[context["inputs"]["source_frames"][0]]
    assert loader["class_type"] == "VHS_LoadVideoFFmpeg"
    assert loader["inputs"]["frame_load_cap"] == PREFIX_FRAMES
    assert loader["inputs"]["force_rate"] == 24

    delivery = _sealed_plan(result)["reference_view"]["latent_delivery"]
    assert delivery["video"]["sampled_frames"] == RAW_FRAMES
    assert delivery["video"]["latents"] == TV
    # The sealed plan states the model's own tick grid and the context's own ticks;
    # it never claims a transport this route does not build.
    assert delivery["audio"] == {"ticks": TA, "samples_per_tick": H3_AUDIO_SAMPLES_PER_TICK,
                                 "context_ticks": 65}
    assert "transport_ticks" not in delivery["audio"]


def test_the_managed_reload_reproduces_the_same_grid(joined):
    """Reloaded bytes and the sealed plan agree with the pinned projection."""
    harness, result = joined["harness"], joined["result"]
    manifest = result["managed_assets"]["manifest"]["assets"]
    by_binding = {row["binding"]: row for row in manifest}
    for binding in ("source_video", *(f"still_{row['occurrence']}" for row in _anchors(result))):
        assert binding in by_binding, binding
    # The managed archive is the reload path: rehashing its members reproduces the
    # compilation's own bindings, so a reload cannot silently substitute bytes.
    archive = PARITY.read_archive(result["managed_assets"]["path"])
    members = {row["member"]: row for row in archive.manifest["assets"]}
    delivered = {}
    for binding in ("source_video", *(f"still_{row['occurrence']}" for row in _anchors(result))):
        row = by_binding[binding]
        assert hashlib.sha256(archive.members[row["member"]]).hexdigest() == row["sha256"], binding
        assert members[row["member"]]["sha256"] == row["sha256"], binding
        delivered[binding] = archive.members[row["member"]]
    assert hashlib.sha256(delivered["source_video"]).hexdigest() == \
        hashlib.sha256((harness.tmp / "prefix-360.mkv").read_bytes()).hexdigest()

    # The sealed plan is derived from those reloaded bytes and must state the same
    # grid the graph consumes.
    anchors = _anchors(result)
    projection = _projection(anchors)
    delivery = _sealed_plan(result)["reference_view"]["latent_delivery"]
    assert delivery["video"]["protected_steps"] == [
        index for index, value in enumerate(projection.cells) if value == 0.0]
    assert set(CONTEXT_STEPS) <= set(delivery["video"]["protected_steps"])
    assert delivery["video"]["holds"] == [
        {"source": "prefix_context", "frames": [0, CONTEXT_FRAMES], "strength": 0.0},
        *[{"source": f"still:{row['id']}", "frames": list(row["sampled_chunk"]), "strength": 0.0}
          for row in anchors],
    ]


def test_the_restriction_route_reaches_each_consumer_on_its_own_grid(harness):
    """The same 413-frame run: Tv latent planes for the setter, Ta ticks for audio."""
    provider = PARITY._socket_provider(mask_only=True)
    inputs = PARITY._mask_provider_inputs(provider)
    _, result, graph = _compile(harness, "lm5-restricted", {
        "version": 2, "duration": "413/24", "prompt": "A subject waves.",
        "output": {"size": list(CANVAS)},
        "media": [{"id": "portrait", "asset": "portrait", "role": "reference", "modality": "image"}],
        "settings": {"turbo": {"enabled": False}},
    }, {"portrait": harness.assets["portrait.png"]}, provider_inputs=inputs,
        branches=[{"id": "primary", "encoder": "Omni"}])
    assert result["capabilities"]["generation_timing"]["raw_frames"] == RAW_FRAMES
    assert graph["socket_mask_apply"]["class_type"] == "MiniMaxH3SetAVNoiseMask"

    # The fixture claims: video [2, 10) at 0.25 and [6, 14) at 0.5, audio [4, 7) at 0.75.
    assembly = _assembly(("video", (2, 10), 0.25), ("video", (6, 14), 0.5), ("audio", (4, 7), 0.75))
    projection = project_latent_grid(frames=RAW_FRAMES, grants=[(0, RAW_FRAMES, 1.0)],
                                     holds=[(2, 10, 0.25), (6, 14, 0.5)])
    assert list(projection.cells) == _socket_mask_cells(assembly, "video", frames=RAW_FRAMES)
    assert PARITY.mask_values(graph, "socket_mask_video") == list(projection.cells)
    assert len(PARITY.mask_values(graph, "socket_mask_video")) == TV
    # One uniform plane per latent cell at the pinned 16x16-pixels-per-latent grid.
    planes = [row for ident, row in graph.items()
              if row["class_type"] == "SolidMask" and ident.startswith("socket_mask_video_")]
    assert {(row["inputs"]["width"], row["inputs"]["height"]) for row in planes} == {
        (CANVAS[0] // H3_LATENT_PIXEL_POOL, CANVAS[1] // H3_LATENT_PIXEL_POOL)}
    # ``min`` pooling: a partial restriction inside a group is never lifted by a
    # neighbour in the same cell, so the 0.25 cap on frames 9-12 is never reopened
    # to the neighbouring 0.5, and the broadcast back across the group keeps the
    # kept ``max`` reducer exact.
    assert [value for value in projection.cells if value != 1.0] == [0.25, 0.25, 0.25, 0.5]
    # The audio stream keeps one restriction per sampled frame: it has no temporal
    # reducer here, so its own grid is untouched by the video projection.
    assert _socket_mask_values(assembly, "audio", frames=RAW_FRAMES) == \
        [1.0] * 4 + [0.75] * 3 + [1.0] * (RAW_FRAMES - 7)
    delivery = _sealed_plan(result)["reference_view"]["latent_delivery"]
    assert delivery["video"]["restricted_steps"] == [1, 2, 3, 4]
    assert delivery["video"]["protected_steps"] == []
    assert delivery["audio"] == {"ticks": TA, "samples_per_tick": H3_AUDIO_SAMPLES_PER_TICK}


def test_the_composed_output_restores_every_protected_byte(joined):
    """Composition returns the prefix and the still holds byte for byte."""
    harness, prepared = joined["harness"], joined["prepared"]
    anchors = _anchors(joined["result"])
    out_dir = harness.tmp / "lm5-composed"
    composition = compose_candidate(preparation=prepared,
                                    generated=harness.assets["stand-in-720.mkv"],
                                    source=harness.assets["prefix-360.mkv"], out_dir=out_dir)
    assert composition["status"] == "composed"
    protected = composition["protected_permissions"]["video"]
    assert [0.0, float(PREFIX_FRAMES / 24)] in [[float(a), float(b)] for a, b in protected]
    for row in anchors:
        assert any(abs(float(start) * 24 - row["delivered_hold"][0]) < 1e-3
                   for start, _end in protected), row
    assert take_range(composition, lead_in="drop", media_duration=float(DELIVERED_SECONDS)) == [
        float(PREFIX_FRAMES / 24), float(DELIVERED_SECONDS)]

    candidate = Path(composition["candidate"]["path"])
    composed = _decode_rgb(candidate, frames=DELIVERED_FRAMES, size=CANVAS)
    stand_in = _decode_rgb(harness.assets["stand-in-720.mkv"], frames=DELIVERED_FRAMES, size=CANVAS)
    expected = _protected_sources(harness, anchors, prefix=PREFIX_FRAMES, size=CANVAS)
    assert sorted(expected) == sorted(_protected_delivered_frames(anchors))
    # Composition replaced exactly the protected frames: the prefix is the source
    # video's own bytes, each still hold is the still image's own bytes (never the
    # prefix's), and every remaining frame is the generated output untouched.
    for frame, pixels in sorted(expected.items()):
        assert composed[frame] == pixels, frame
    for frame in range(PREFIX_FRAMES, DELIVERED_FRAMES):
        if frame in expected:
            assert composed[frame] != stand_in[frame], frame
        else:
            assert composed[frame] == stand_in[frame], frame

    verification = verify_candidate(preparation=prepared, composition=composition,
                                    source=harness.assets["prefix-360.mkv"], candidate=candidate)
    assert verification["status"] == "verified"
    assert verification["preservation"]["status"] == "protected_sample_evidence"
    assert verification["lifecycle"] == {"prepared": True, "composed": True, "verified": True}
    assert verification["preservation"]["exact_delivery"]


def test_a_wrong_stream_or_shape_is_refused(joined):
    """A grid of the wrong length, or one stream's grid offered to another, fails."""
    harness, result = joined["harness"], joined["result"]
    # Shape: only a native 5 + 17k run has a latent grid, and its cells are Tv.
    for frames in (RAW_FRAMES - 1, DELIVERED_FRAMES, TV):
        with pytest.raises(MaskScheduleError):
            project_latent_grid(frames=frames, grants=[(0, frames, 1.0)])
    raster = list(project_latent_grid(frames=RAW_FRAMES, grants=[(0, RAW_FRAMES, 1.0)]).raster)
    assert len(raster) == RAW_FRAMES
    with pytest.raises(MaskScheduleError, match=f"needs {TV} cells"):
        broadcast_latent_cells(raster, frames=RAW_FRAMES)
    # A canvas that is not a whole number of 16x16 latent cells cannot carry the
    # paired setter's mask at all.
    with pytest.raises(ValueError, match="whole number of"):
        _socket_latent_mask(_assembly(("video", (2, 10), 0.25)), frames=RAW_FRAMES,
                            canvas={"width": CANVAS[0], "height": CANVAS[1] - 4})
    # Stream: the run's audio mask is Ta ticks, never the R sampled frames the
    # video raster carries, and the sealed plan refuses the wrong stream's shape.
    transport = _assembly(("audio", (4, 7), 0.75))
    assert len(_socket_mask_values(transport, "audio", frames=RAW_FRAMES)) == RAW_FRAMES != TA
    stale = json.loads(json.dumps(result))
    stale["capabilities"]["audio_time_mask"] = {"decoded_tick_values": [1.0] * RAW_FRAMES}
    with pytest.raises(ValueError, match=f"carries {RAW_FRAMES} ticks, but a {RAW_FRAMES}-frame run has {TA}"):
        _sealed_plan(stale)
    # An anchor outside its own run is refused rather than clamped onto a step.
    outside = json.loads(json.dumps(result))
    outside["capabilities"]["prefix_context"]["anchors"][0]["sampled_chunk"] = [RAW_FRAMES - 1, RAW_FRAMES + 3]
    with pytest.raises(ValueError, match="outside the sampled run"):
        _sealed_plan(outside)
    assert harness is not None


def test_an_altered_protected_byte_fails_verification(joined):
    """One changed byte inside a protected interval is refused, not published."""
    harness, prepared = joined["harness"], joined["prepared"]
    anchors = _anchors(joined["result"])
    out_dir = harness.tmp / "lm5-altered"
    composition = compose_candidate(preparation=prepared,
                                    generated=harness.assets["stand-in-720.mkv"],
                                    source=harness.assets["prefix-360.mkv"], out_dir=out_dir)
    candidate = Path(composition["candidate"]["path"])
    assert verify_candidate(preparation=prepared, composition=composition,
                            source=harness.assets["prefix-360.mkv"], candidate=candidate)["status"] == "verified"

    protected_frame = min(_protected_delivered_frames(anchors) - set(range(PREFIX_FRAMES)) or {PREFIX_FRAMES - 1})
    tampered = harness.tmp / "lm5-altered" / "candidate-altered.mkv"
    _flip_protected_byte(candidate, tampered, frame=protected_frame, size=CANVAS, frames=DELIVERED_FRAMES)
    record = json.loads(json.dumps(composition))
    record["candidate"] = {"path": str(tampered), "sha256": hashlib.sha256(tampered.read_bytes()).hexdigest(),
                           "size": tampered.stat().st_size}
    # The record is self-consistent: only the protected bytes changed. Three
    # independent guards refuse them - the occurrence-delivery oracle names the
    # exact frame, then the recomputed exact-delivery comparison and the
    # protected-sample evidence check rehash every owned frame behind it.
    with pytest.raises(VerificationError, match=f"published RGB differs from its prepared occurrence at frame {protected_frame}"):
        verify_candidate(preparation=prepared, composition=record,
                         source=harness.assets["prefix-360.mkv"], candidate=tampered)
    changed = _decode_rgb(tampered, frames=DELIVERED_FRAMES, size=CANVAS)
    original = _decode_rgb(candidate, frames=DELIVERED_FRAMES, size=CANVAS)
    assert [index for index, frame in enumerate(changed) if frame != original[index]] == [protected_frame]
    assert protected_frame in _protected_delivered_frames(anchors)


def test_a_stale_projection_digest_is_refused_on_replay(joined, monkeypatch):
    """A replay after the projection module changed never rebuilds a graph."""
    harness, prepared = joined["harness"], joined["prepared"]
    job, bindings = harness._admit(prepared)
    admitted = json.loads(json.dumps(job["contribution_snapshot"]["document"]))
    native = next(row["fields"] for row in admitted["providers"] if row["id"] == "steerable_motion.settings")
    # The projection is part of the admitted source identity, not just the graph.
    assert set(native["workflow_sources"]) >= {"h3/masks.py", "h3/timing.py"}
    assert all(isinstance(value, str) and len(value) == 64 for value in native["workflow_sources"].values())

    replay = harness.tmp / "lm5-replay"
    compile_job(json.loads(json.dumps(job)), bindings, replay)
    real_read_bytes = Path.read_bytes

    def tampered(path):
        data = real_read_bytes(path)
        if path.name == "masks.py" and path.parent.name == "h3":
            return data + b"\n# the projection changed after admission\n"
        return data

    monkeypatch.setattr(Path, "read_bytes", tampered)
    with pytest.raises(CompilationError, match="workflow sources drift"):
        compile_job(json.loads(json.dumps(job)), bindings, harness.tmp / "lm5-replay-stale")
    assert not (harness.tmp / "lm5-replay-stale" / "compilation.json").exists()


def _flip_protected_byte(source, destination, *, frame, size, frames):
    """Rewrite one protected frame's first sample byte and re-encode losslessly."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-f", "rawvideo",
                          "-pix_fmt", "gbrp", "-"], check=True, capture_output=True, timeout=600).stdout
    width, height = size
    stride = width * height * 3
    assert len(raw) == stride * frames
    index = frame * stride
    flipped = bytearray(raw)
    flipped[index] ^= 0xFF
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gbrp",
                    "-s", f"{width}x{height}", "-r", "24", "-i", "-", "-i", str(source),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "gbrp",
                    "-c:a", "copy", str(destination)], input=bytes(flipped), check=True,
                   capture_output=True, timeout=600)
    return destination
