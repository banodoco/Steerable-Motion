"""Pack-local Dials loader CPU contract for the staged Steerable Motion subpack.

Run from the subpack root (or the pack root):

    python -m pytest -q subpacks/dials/test_dial_loader.py

The loader is a ComfyUI node: it imports ``folder_paths`` and reads safetensors
through torch. Where those engine dependencies are absent the module skips; the
Agent mirror runs the same contract in the CS-16 engine lane.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest

CLASS = "AstridDialsLoadAdmittedDial"
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "comfy_nodes/__init__.py"

pytest.importorskip("folder_paths")
pytest.importorskip("torch")
pytest.importorskip("safetensors")

if os.environ.get("ASTRID_H3_TESTKIT_ENGINE"):
    pytestmark = pytest.mark.engine_deps


@pytest.fixture
def loader(tmp_path, monkeypatch):
    engine = os.environ.get("ASTRID_H3_TESTKIT_ENGINE")
    if engine:
        monkeypatch.syspath_prepend(engine)
        import comfy.options
        comfy.options.enable_args_parsing(False)
    import folder_paths

    root = tmp_path / "engine-input"
    root.mkdir()
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(root))
    spec = importlib.util.spec_from_file_location("astrid_dials_owned_loader", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.NODE_CLASS_MAPPINGS[CLASS]
    assert set(module.NODE_CLASS_MAPPINGS) == {CLASS}
    assert cls.RETURN_TYPES == ("DIAL",)
    assert cls.RETURN_NAMES == ("dial",)
    assert cls.INPUT_TYPES() == {"required": {"file": ("STRING", {"forceInput": True})}}
    assert cls.FUNCTION == "load"
    return cls(), root


def payload(key, vec, *, meta=None):
    from safetensors.torch import save
    return save({key: vec}, metadata=meta if meta is not None else {
        "model_family": "MiniMax H3", "name": "synthetic"})


def stage(root, data):
    # Same extensionless member spelling as the CS-17 asset_manifest.
    name = hashlib.sha256(data).hexdigest()[:16] + "-provider_asset_" + "a" * 64
    (root / name).write_bytes(data)
    return name


@pytest.mark.parametrize(("key", "target", "mode"), [
    ("diffusion_model.condition_proj.diff_b", "condition_proj", "pre"),
    ("diffusion_model.token_refiner.dials_shift", "token_refiner", "post"),
])
def test_loads_exact_cpu_vector(loader, key, target, mode):
    import torch

    node, root = loader
    data = payload(key, torch.tensor([0.25, -0.5], dtype=torch.bfloat16))
    name = stage(root, data)
    dial, = node.load(name)
    assert set(dial) == {"vec", "target", "mode", "meta"}
    assert dial["vec"].device.type == "cpu" and dial["vec"].dtype == torch.float32
    assert torch.equal(dial["vec"], torch.tensor([0.25, -0.5]))
    assert (dial["target"], dial["mode"], dial["meta"]["model_family"]) == (target, mode, "MiniMax H3")
    assert dial["meta"]["name"] == "synthetic"
    assert list(root.iterdir()) == [root / name]
    assert (root / name).read_bytes() == data


def test_rejects_raw_paths_missing_files_and_links(loader, tmp_path):
    import torch

    node, root = loader
    data = payload("diffusion_model.token_refiner.dials_shift", torch.ones(2))
    for raw in ("", "dial.safetensors", "../dial", "/tmp/dial", "sub/file", "a\\b"):
        with pytest.raises(ValueError, match="binding basename"):
            node.load(raw)
    name = stage(root, data)
    (root / name).unlink()
    with pytest.raises(ValueError, match="missing, linked"):
        node.load(name)
    other = tmp_path / "outside"
    other.write_bytes(data)
    (root / name).symlink_to(other)
    with pytest.raises(ValueError, match="missing, linked"):
        node.load(name)
    assert other.read_bytes() == data


@pytest.mark.parametrize("defect", ["unknown_key", "multi_key", "empty", "rank", "integer", "nan", "wrong_family", "no_name", "malformed"])
def test_rejects_invalid_dial_payload(loader, defect):
    import torch
    from safetensors.torch import save

    node, root = loader
    key = "diffusion_model.token_refiner.dials_shift"
    vec = torch.ones(2)
    meta = {"model_family": "MiniMax H3", "name": "synthetic"}
    if defect == "unknown_key":
        key = "diffusion_model.other.dials_shift"
    elif defect == "empty":
        vec = torch.empty(0)
    elif defect == "rank":
        vec = torch.ones(1, 2)
    elif defect == "integer":
        vec = torch.ones(2, dtype=torch.int64)
    elif defect == "nan":
        vec = torch.tensor([float("nan"), 1.0])
    elif defect == "wrong_family":
        meta["model_family"] = "MOSS-Image"
    elif defect == "no_name":
        meta.pop("name")
    tensors = {key: vec}
    if defect == "multi_key":
        tensors["other"] = torch.ones(2)
    data = b"not safetensors" if defect == "malformed" else save(tensors, metadata=meta)
    name = stage(root, data)
    with pytest.raises(ValueError, match="DIAL"):
        node.load(name)
    assert (root / name).read_bytes() == data
