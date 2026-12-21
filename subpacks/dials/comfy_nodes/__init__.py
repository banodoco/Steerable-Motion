"""Pack-local CPU loader for a CS-17 admitted DIAL asset.

The host owns the full byte/type receipt and private engine-input staging.
This node validates only the staged member and its Dials content; it neither
installs itself nor confers admission on an arbitrary Comfy workflow.
"""
from pathlib import Path
import re

import folder_paths
import torch
from safetensors import SafetensorError, safe_open


# CS-17 uses an extensionless prepared binding and a digest-prefixed member.
_MEMBER = re.compile(r"[0-9a-f]{16}-provider_asset_[0-9a-f]{64}")
_KEYS = {
    "diffusion_model.condition_proj.diff_b": ("condition_proj", "pre"),
    "diffusion_model.token_refiner.dials_shift": ("token_refiner", "post"),
}


class AstridDialsLoadAdmittedDial:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("DIAL",)
    RETURN_NAMES = ("dial",)
    FUNCTION = "load"
    CATEGORY = "Astrid/Dials"

    def load(self, file):
        if not isinstance(file, str) or not _MEMBER.fullmatch(file):
            raise ValueError("DIAL requires a managed engine-input binding basename")
        root = Path(folder_paths.get_input_directory()).resolve(strict=True)
        path = root / file
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True).parent != root:
            raise ValueError("DIAL managed input is missing, linked or not a contained regular file")
        try:
            with safe_open(str(path), framework="pt", device="cpu") as source:
                keys = list(source.keys())
                if len(keys) != 1 or keys[0] not in _KEYS:
                    raise ValueError("DIAL requires exactly one supported H3 dial tensor key")
                vec = source.get_tensor(keys[0])
                meta = dict(source.metadata() or {})
        except (SafetensorError, OSError) as exc:
            raise ValueError("DIAL managed input is not a readable safetensors file") from exc
        if (vec.ndim != 1 or vec.numel() == 0 or not vec.is_floating_point()
                or not bool(torch.isfinite(vec).all())):
            raise ValueError("DIAL requires one nonempty finite floating vector")
        vec = vec.to(dtype=torch.float32, device="cpu").contiguous()
        if not bool(torch.isfinite(vec).all()):
            raise ValueError("DIAL vector is not finite in CPU float32")
        if meta.get("model_family") != "MiniMax H3":
            raise ValueError("DIAL requires explicit MiniMax H3 family metadata")
        name = meta.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("DIAL requires a nonempty name in metadata")
        target, mode = _KEYS[keys[0]]
        return ({"vec": vec, "target": target, "mode": mode, "meta": meta},)


NODE_CLASS_MAPPINGS = {"AstridDialsLoadAdmittedDial": AstridDialsLoadAdmittedDial}
NODE_DISPLAY_NAME_MAPPINGS = {"AstridDialsLoadAdmittedDial": "Load admitted Astrid Dial"}
