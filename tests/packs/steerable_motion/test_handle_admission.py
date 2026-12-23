"""EX-14 host harness: a selected H3 video request reuses its admitted preview.

EX-4 removed the Agent-tree admission test whose
``test_selected_video_reuses_admission_for_remote_live_build`` pinned that a
selected H3 video request reuses the preview admitted for its dry run (same entry
id, engine and target) for the live build while ``_runpod_leases`` reports a live
machine. The pack owns the admitted preview; the Astrid host owns media resolution
and the RunPod lifecycle, so this file carries the host harness that stands in for
that boundary and drives the pack's real ``inspect_inputs`` and ``build``.

The guard: the dry-run preflight declares the request's media handles, resolves
each one exactly once, freezes the request document and stages the files; the live
build reuses that admission instead of re-resolving handles, re-admitting, or
picking a different entry or engine. ``_runpod_leases`` reports a live machine, so
the live build is remote and the caller's originals are gone by then.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402


def _load(name: str, path: Path):
    """Load one module from its file, as the host loads the pack's hooks."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The pack's public entry, loaded as the host loads it: a file, not an installed module.
HOOKS = _load("steerable_motion_admission_hooks", ROOT / "extensions" / "vibecomfy.workflows" / "hooks.py")
#: The frozen injected-facts double the pack's own parity proof already maintains.
PARITY = _load("steerable_motion_admission_facts", ROOT / "tests" / "test_h3_pack_parity.py")


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class MediaService:
    """The host's managed media: one show and one staged file per digest."""

    def __init__(self, blobs: Mapping[str, tuple[bytes, str]]):
        self.blobs = dict(blobs)
        self.show_calls: list[tuple[str, str]] = []
        self.open_calls: list[tuple[str, str, Path]] = []

    def show(self, project: str, value: str):
        self.show_calls.append((project, value))
        blob = self.blobs.get(value)
        if blob is None:
            return SimpleNamespace(ok=False, error=SimpleNamespace(code="not_found",
                                                                   message=f"no media {value}"))
        data, filename = blob
        return SimpleNamespace(ok=True, data={"digest": value, "filename": filename,
                                              "media_type": "video/x-matroska", "size": len(data)})

    def open(self, project: str, value: str, *, cache_root, **kwargs: Any):
        root = Path(cache_root)
        root.mkdir(parents=True, exist_ok=True)
        data, filename = self.blobs[value]
        path = root / filename
        path.write_bytes(data)
        self.open_calls.append((project, value, path))
        return SimpleNamespace(ok=True, data={"local_path": str(path)})


class HostHarness:
    """The Astrid host boundary for one H3 video job.

    The pack declares its media dependencies through ``hooks.inspect_inputs`` and
    builds from a frozen request document and asset map. The host resolves each
    declared handle once, stages it, and reuses that admission for the dry run and
    the live build. ``_runpod_leases`` reports a live machine, so the live build is
    remote.
    """

    def __init__(self, project: str, media: Mapping[str, tuple[bytes, str]], *, machine: str, work: Path):
        self.project = project
        self.media = MediaService(media)
        self.machine = machine
        self.work = Path(work)
        self.entry_id = "h3"
        self.engine = "comfyui"
        self.target = SimpleNamespace(kind="runpod", machine=machine)
        self.admission: SimpleNamespace | None = None
        #: One record per build: the frozen request, the asset map and the transport it produced.
        self.builds: list[dict[str, Any]] = []
        self.facts = PARITY.make_facts()
        self.facts.build_transport = lambda **kw: {"transport": "host", "remote": kw.get("remote")}

    # -- the host API ``hooks.inspect_inputs`` is written against ----------------

    def read_file_map_document(self, value: Any, *, allow_output_handles: bool = False,
                               allow_empty: bool = False) -> dict[str, str]:
        if isinstance(value, str):
            value = json.loads(Path(value).read_text(encoding="utf-8"))
        if not isinstance(value, Mapping) or (not value and not allow_empty):
            raise self.validation_error("asset_map must be a readable map of asset IDs to files")
        return {str(key): str(path) for key, path in value.items()}

    def validation_error(self, message: str) -> ValueError:
        return ValueError(message)

    def is_media_handle(self, asset: Any) -> bool:
        return isinstance(asset, str) and asset.startswith("sha256:")

    def input_requirements(self, *, handle_ids: tuple[str, ...] = (), file_map_port: str | None = None,
                           lineage_port: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(handle_ids=tuple(handle_ids), file_map_port=file_map_port,
                               lineage_port=lineage_port)

    # -- placement and the RunPod lease -----------------------------------------

    def _runpod_leases(self, kind: str) -> list[dict[str, Any]]:
        return [{"machine": self.machine, "id": self.machine, "live": True}]

    def claimed_machine(self) -> str | None:
        live = [row for row in self._runpod_leases(self.target.kind) if row.get("live")]
        return str(live[0]["machine"]) if live else None

    # -- admission and build ----------------------------------------------------

    def dry_run(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        self.work.mkdir(parents=True, exist_ok=True)
        requirements = HOOKS.inspect_inputs(inputs, host=self)
        frozen = self.work / "request.json"
        frozen.write_bytes(Path(str(inputs["request"])).read_bytes())
        asset_map = dict(self.read_file_map_document(inputs.get("asset_map") or {}, allow_empty=True))
        lineage = []
        for index, handle in enumerate(requirements.handle_ids):
            descriptor, record = self._resolve(handle, index)
            asset_map[handle] = descriptor["local_path"]
            lineage.append({"port": requirements.lineage_port, **record})
        self.admission = SimpleNamespace(
            entry_id=self.entry_id, engine=self.engine, target=self.target,
            request=str(frozen), request_bytes=frozen.read_bytes(), asset_map=asset_map,
            lineage=lineage, digest=hashlib.sha256(frozen.read_bytes()).hexdigest())
        return self._build(self.work / "dry", publish=None)

    def live_build(self) -> dict[str, Any]:
        """The remote live build reuses the preview admitted for its dry run."""
        if self.admission is None:
            raise AssertionError("a live build must reuse the preview admitted for its dry run")
        return self._build(self.work / "live", publish=self._publish)

    def _resolve(self, handle: str, index: int) -> tuple[dict[str, str], dict[str, str]]:
        shown = self.media.show(self.project, handle)
        if not shown.ok:
            raise self.validation_error(f"cannot show media handle {handle!r}")
        opened = self.media.open(self.project, handle, cache_root=self.work / "media" / str(index),
                                 materialize=True, preview_bytes=0, max_bytes=shown.data["size"])
        if not opened.ok:
            raise self.validation_error(f"cannot open media handle {handle!r}")
        return ({"digest": handle, "local_path": opened.data["local_path"], "filename": shown.data["filename"]},
                {"handle": handle, "digest": handle})

    def _build(self, out: Path, *, publish: Any) -> dict[str, Any]:
        inputs = {"request": self.admission.request, "asset_map": dict(self.admission.asset_map)}
        result = HOOKS.build(inputs, {}, out, engine=self.facts, publish_source=publish)
        self.builds.append({"request": inputs["request"], "asset_map": inputs["asset_map"],
                            "transport": result["transport"]})
        return result

    def _publish(self, source: Path, expected: str) -> tuple[str, dict[str, Any]]:
        target = self.work / "managed" / f"{expected}-prepared-source.mkv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return str(target), {"digest": "sha256:" + expected, "sha256": expected,
                             "size_bytes": target.stat().st_size}


def _video(path: Path, *, frames: int = 24) -> Path:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi",
         "-i", "color=c=blue:s=64x64:r=24", "-frames:v", str(frames),
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-fflags", "+bitexact", str(path)],
        check=True, capture_output=True, timeout=120)
    return path


def _request(tmp_path: Path, source: str, mask: str) -> Path:
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "version": 2, "duration": 1, "prompt": "Keep the scene.",
        "output": {"size": [64, 64]},
        "media": [{"id": "source", "asset": source, "role": "timeline", "modality": "video",
                   "at": {"frame": 0}, "range": [0, 1],
                   "edit": [{"stream": "video", "during": [0, 1], "mask": {"asset": mask}}]}],
    }), encoding="utf-8")
    return request


def test_selected_video_reuses_admission_for_remote_live_build(tmp_path):
    """The restored live-lease admission guard, driven through the host harness."""
    source_path = _video(tmp_path / "source.mkv")
    mask_path = tmp_path / "mask.png"
    Image.new("L", (64, 64), 255).save(mask_path)
    source, mask = digest(source_path.read_bytes()), digest(mask_path.read_bytes())
    request = _request(tmp_path, source, mask)
    expected = request.read_bytes()
    harness = HostHarness(
        "selected-project",
        {source: (source_path.read_bytes(), "source.mkv"), mask: (mask_path.read_bytes(), "mask.png")},
        machine="example-machine", work=tmp_path / "host")
    inputs = {"request": str(request), "asset_map": {"existing": str(tmp_path / "staged.png")}}

    preview = harness.dry_run(inputs)
    # The caller's originals are gone: the live build must reuse the admitted preview.
    request.unlink()
    harness.media.blobs.clear()
    live = harness.live_build()

    # Exactly one show and one open per unique digest, staged once.
    assert harness.media.show_calls == [("selected-project", source), ("selected-project", mask)]
    assert [call[1] for call in harness.media.open_calls] == [source, mask]
    assert len({str(call[2]) for call in harness.media.open_calls}) == 2
    assert harness.admission.lineage == [
        {"port": "request.asset", "handle": source, "digest": source},
        {"port": "request.asset", "handle": mask, "digest": mask}]
    # The dry and live calls carry an identical request snapshot and staged filename.
    dry, live_call = harness.builds
    assert harness.admission.request_bytes == expected
    assert Path(dry["request"]).read_bytes() == expected
    assert Path(live_call["request"]).read_bytes() == expected
    assert dry["request"] == live_call["request"]
    assert dry["asset_map"] == live_call["asset_map"]
    assert preview["plan"]["request_digest"] == live["plan"]["request_digest"]
    assert preview["bindings"] == live["bindings"]
    # The dry run is local; the live build is remote, on the same entry, engine and target.
    assert dry["transport"]["remote"] is None
    assert live_call["transport"]["remote"] is not None
    assert (harness.admission.entry_id, harness.admission.engine) == ("h3", "comfyui")
    assert harness.claimed_machine() == "example-machine"
    assert harness._runpod_leases("runpod") == [
        {"machine": "example-machine", "id": "example-machine", "live": True}]
