"""R1.10: the live-lease admission guard at the production boundary.

EX-4 deleted the Agent-tree guard whose
``test_selected_video_reuses_admission_for_remote_live_build`` pinned that a
selected H3 video request reuses the preview admitted for its dry run (same entry
id, engine and target) for the live build while ``_runpod_leases`` reports a live
machine. EX-14 restored the guard with a ``HostHarness`` that stood in for the
host: ``HostHarness.live_build`` reused ``self.admission`` and the harness
hard-coded ``h3`` and ``comfyui``, so regressing ``GenerationFacade`` to re-admit
or change placement could not fail it.

This drives the real ``GenerationFacade`` dry-to-live path instead, with the pack
discoverable exactly as the host discovers it and a simulated live lease. The
facade resolves each declared media handle once, freezes the request document and
stages the files; the live build reuses that admission. The caller's originals are
removed between the two calls, so a live build that re-resolves handles, re-admits
or picks a different entry or engine fails.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("astrid.sdk", reason="drives the real Astrid GenerationFacade")

#: The pack root, as the host loads the pack's hooks and modules.
ROOT = Path(__file__).resolve().parents[3]


def _digest(byte: bytes) -> str:
    return "sha256:" + hashlib.sha256(byte).hexdigest()


class _Media:
    """The host's managed media: one show and one staged file per digest."""

    def __init__(self, digests: dict[str, bytes]):
        self.digests = dict(digests)
        self.show_calls: list[tuple[str, str]] = []
        self.open_calls: list[tuple[str, str, Path]] = []

    def show(self, project: str, digest: str):
        self.show_calls.append((project, digest))
        if digest not in self.digests:
            return SimpleNamespace(ok=False, error=SimpleNamespace(message="not found"))
        return SimpleNamespace(ok=True, data={"digest": digest, "filename": "generated_images",
                                              "media_type": "video/x-matroska",
                                              "size": len(self.digests[digest])})

    def open(self, project: str, digest: str, **kwargs):
        root = Path(kwargs["cache_root"])
        root.mkdir(parents=True, exist_ok=True)
        path = root / "media.bin"
        path.write_bytes(self.digests[digest])
        self.open_calls.append((project, digest, path))
        return SimpleNamespace(ok=True, data={"local_path": str(path)})


class _Client:
    """The host client surface the media resolution reaches."""

    def __init__(self, digests: dict[str, bytes]):
        self.media = _Media(digests)


def _request(tmp_path: Path, source: str, mask: str) -> dict[str, str]:
    request = {"version": 2, "duration": 1, "prompt": "Keep the scene.",
               "output": {"size": [64, 64]},
               "media": [{"id": "source", "asset": source, "role": "timeline", "modality": "video",
                          "at": {"frame": 0}, "range": [0, 1],
                          "edit": [{"stream": "video", "during": [0, 1], "mask": {"asset": mask}}]}]}
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    return {"request": str(path), "asset_map": {"existing": "/already/staged.png"}}


@pytest.fixture
def pack_collection(tmp_path: Path) -> Path:
    """A packs directory holding only the host pack, as the host installs it."""
    collection = tmp_path / "packs"
    collection.mkdir()
    shutil.copytree(ROOT, collection / "steerable_motion",
                    ignore=shutil.ignore_patterns(".git", "__pycache__", "tests", "subpacks"))
    return collection


@pytest.fixture
def selected_video(pack_collection, monkeypatch):
    """The real ``GenerationFacade.video`` with the pack discoverable and no Runtime."""
    monkeypatch.setenv("ASTRID_PACKS_PATH", str(pack_collection))
    from astrid.core.element.registry import clear_default_registry_cache
    from astrid.core.generation import preflight, settings
    from astrid.sdk.generation import GenerationFacade

    clear_default_registry_cache()
    monkeypatch.setattr(settings, "read",
                        lambda *args, **kwargs: settings.Snapshot({"defaults": {}}, 1, "runtime"))
    monkeypatch.setattr(preflight, "select_generation_target", lambda *args, **kwargs: None)
    monkeypatch.setattr(preflight, "require_generation_target_readiness", lambda *args, **kwargs: None)
    return GenerationFacade().video


def test_selected_video_reuses_admission_for_remote_live_build(selected_video, monkeypatch, tmp_path):
    """The restored live-lease admission guard, driven through the real facade."""
    from astrid.core.generation import entries, placement
    from astrid.sdk import generation

    class ObservedDryBuild(Exception):
        pass

    class ObservedLiveBuild(Exception):
        pass

    source, mask = _digest(b"source"), _digest(b"mask")
    client = _Client({source: b"source", mask: b"mask"})
    inputs = _request(tmp_path, source, mask)
    request = Path(inputs["request"])
    expected = request.read_bytes()
    document = tmp_path / "assets.json"
    document.write_text(json.dumps({"existing": "/already/staged.png"}), encoding="utf-8")

    # Plan 32 admits the placement at the SDK boundary, which requires the named
    # machine to be a live lease in the RunPod journal.
    target = placement.Placement(kind="runpod", machine="example-machine")
    monkeypatch.setattr(placement, "resolve_placement", lambda *args, **kwargs: target)
    monkeypatch.setattr(placement, "validate_placement", lambda value: value)
    monkeypatch.setattr(placement, "_runpod_leases",
                        lambda kind: [{"machine": "example-machine", "live": True}])
    monkeypatch.setattr(generation, "_require_claimed_machine", lambda *args: None)
    monkeypatch.setattr(entries, "runpod_engine", lambda *args: "comfyui")

    original_impl = generation.GenerationFacade._generate_on_target_impl
    calls: list[dict] = []
    built_entries: list[str] = []

    def observe_impl(self, **kwargs):
        calls.append(kwargs)
        try:
            return original_impl(self, **kwargs)
        except ObservedDryBuild:
            assert kwargs["dry_run"]
            # The live call consumes the admitted preview's entry and engine.
            return {"entry": {"id": built_entries[-1]}, "target": {"engine": "comfyui"}}

    staged: list[str] = []
    snapshots: list[Path] = []

    def build(entry, values, job_dir, *, publish_source=None, **kwargs):
        built_entries.append(entry["id"])
        mapping = values["asset_map"]
        assert mapping["existing"] == "/already/staged.png"
        staged.append(mapping[source])
        assert Path(staged[-1]).read_bytes() == b"source"
        snapshots.append(Path(values["request"]))
        assert snapshots[-1].read_bytes() == expected
        if publish_source is None:
            # The caller's originals are gone before the live build.
            request.unlink()
            document.unlink()
            client.media.digests.clear()
            raise ObservedDryBuild
        raise ObservedLiveBuild

    monkeypatch.setattr(generation.GenerationFacade, "_generate_on_target_impl", observe_impl)
    monkeypatch.setattr(entries, "build_entry", build)

    with pytest.raises(ObservedLiveBuild):
        selected_video(placement="runpod", mode="v2v", project="selected-project", client=client,
                       request=inputs["request"], asset_map=str(document))

    # Exactly one show and one open per unique digest, staged once.
    assert client.media.show_calls == [("selected-project", source), ("selected-project", mask)]
    assert [call[1] for call in client.media.open_calls] == [source, mask]
    assert len({str(call[2]) for call in client.media.open_calls}) == 2
    # The dry and live calls carry an identical request snapshot and staged filename,
    # the same admitted entry and engine, and the same runpod target.
    assert built_entries == ["h3", "h3"]
    assert len(staged) == 2 and staged[0] == staged[1]
    assert not Path(staged[0]).exists()
    assert len(snapshots) == 2 and snapshots[0] == snapshots[1]
    assert not snapshots[0].exists()
    dry, live = calls
    assert dry["dry_run"] is True and live["dry_run"] is False
    assert dry["placement"] == live["placement"] == "runpod"
    assert live["_preview"] == {"entry": {"id": "h3"}, "target": {"engine": "comfyui"}}
    assert target == placement.Placement(kind="runpod", machine="example-machine")
