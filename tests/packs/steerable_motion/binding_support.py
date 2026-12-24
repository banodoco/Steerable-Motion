"""SM-5 fixtures: authored per-reference values through admission, compilation and replay.

Everything here runs on isolated fixtures: metadata-only provider manifests
(`fixtures/providers`), small generated media and the pack's frozen injected-facts
double. The real public entry, ``hooks.build``, is loaded as the host loads it.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers.contributions import ProviderContribution, ProviderInputs  # noqa: E402

PROVIDER_DIR = Path(__file__).resolve().parent / "fixtures" / "providers"
OPERATION = "reference.strength"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The pack's public entry, loaded as a file, not an installed module.
HOOKS = _load("steerable_motion_binding_hooks", ROOT / "extensions" / "vibecomfy.workflows" / "hooks.py")
#: The frozen injected-facts double the pack's own parity proof maintains.
PARITY = _load("steerable_motion_binding_facts", ROOT / "tests" / "test_h3_pack_parity.py")


def provider(name: str, mutate=None) -> ProviderContribution:
    """One fixture manifest, admitted as metadata only."""
    raw = yaml.safe_load((PROVIDER_DIR / name).read_text(encoding="utf-8"))
    identifier, api = raw.pop("id"), raw.pop("api")
    if mutate is not None:
        mutate(raw)
    return ProviderContribution(identifier, api,
        {"pack": identifier.split(".", 1)[0], "version": "1", "digest": "a" * 12}, raw)


def two_strength_providers() -> tuple[ProviderContribution, ...]:
    return provider("ramp-strength.yaml"), provider("alternate-strength.yaml")


def engine(*providers: ProviderContribution, **changes: Any):
    """A fresh facts double whose host admits exactly these providers."""
    facts = PARITY.make_facts()
    facts.extension_facts = {"steerable_motion.provider": ProviderInputs(
        contributions=providers or two_strength_providers(), **changes)}
    return facts


def inputs_of(facts) -> ProviderInputs:
    from providers.contributions import host_provider_inputs
    return host_provider_inputs(facts)


def choices(facts, operation: str = OPERATION, version: int = 1) -> dict[str, dict[str, Any]]:
    """Admitted choices of one operation, keyed by qualified provider kind."""
    index = HOOKS.capabilities(engine=facts)["reference_controls"]["operations"]
    return {row["provider"]: row for row in index[f"{operation}@{version}"]["choices"]}


def binding(facts, kind: str = "ramp.strength", *, operation: str = OPERATION, version: int = 1,
            digest: str | None = None) -> dict[str, Any]:
    """The pin a client saves: operation, version, provider and the admitted digest."""
    return {"operation": operation, "version": version, "provider": kind,
            "digest": digest or choices(facts, operation, version)[kind]["digest"]}


def control(pin: dict[str, Any], *rows: tuple) -> dict[str, Any]:
    """``control(pin, ("street", "image", 0.65), ("lead", "image", 0.2, "left"))``."""
    values = [{"input_id": row[0], "component": row[1], "value": row[2], **({"branch": row[3]} if len(row) > 3 else {})}
              for row in rows]
    return {"binding": pin, "values": values}


def request(media: list[dict[str, Any]], controls: list[dict[str, Any]] | None = None, *,
            prompt: str = "Use every reference.") -> dict[str, Any]:
    document = {"version": 2, "duration": 1, "prompt": prompt, "output": {"size": [64, 64]},
                "media": media, "settings": {"turbo": {"enabled": False}}}
    if controls is not None:
        document["controls"] = controls
    return document


def reference(identifier: str, asset: str, modality: str, **extra: Any) -> dict[str, Any]:
    return {"id": identifier, "asset": asset, "role": "reference", "modality": modality, **extra}


def make_assets(root: Path) -> dict[str, str]:
    """Small real media: two different pictures, a clip with sound, a clip without, a voice."""
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, color in (("actor.png", "teal"), ("street.png", "orange")):
        Image.new("RGB", (64, 64), color).save(root / name)
        paths[name] = str(root / name)

    def clip(name: str, *, audio: bool):
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=24"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
        cmd += ["-frames:v", "48", "-t", "2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        if audio:
            cmd += ["-c:a", "pcm_s16le", "-shortest"]
        cmd += ["-fflags", "+bitexact", str(root / name)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        paths[name] = str(root / name)

    clip("motion.mkv", audio=True)
    clip("silent.mkv", audio=False)
    wav = root / "voice.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=330:sample_rate=48000", "-t", "2", "-c:a", "pcm_s16le",
                    "-fflags", "+bitexact", str(wav)], check=True, capture_output=True, timeout=60)
    paths["voice.wav"] = str(wav)
    return paths


def worked_media() -> list[dict[str, Any]]:
    """The plan's worked starting shot: actor, street, a blockout with sound, a voice."""
    return [reference("actor", "actor.png", "image"),
            reference("street", "street.png", "image"),
            reference("motion", "motion.mkv", "video", range=[0, 2]),
            reference("voice", "voice.wav", "audio", range=[0, 2])]


def build(tmp: Path, name: str, facts, document: dict[str, Any], files: dict[str, str], **options):
    """The public build hook on one request document, as the local controller runs it."""
    path = tmp / f"{name}-request.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return HOOKS.build({"request": str(path), "asset_map": dict(files)}, {}, tmp / name, engine=facts, **options)


def sealed(tmp: Path, name: str) -> dict[str, Any]:
    """The compilation manifest ``build`` retained for the job."""
    return json.loads((tmp / name / "h3" / "retained-compilation" / "compilation.json").read_text(encoding="utf-8"))


def prepare(document: dict[str, Any], files: dict[str, str], provider_inputs: ProviderInputs | None, *, out=None):
    """Admission alone: the resolved job, its snapshot and the occurrence bindings."""
    from generation.prepare import prepare_request
    from generation.request import normalize_request
    return prepare_request(normalize_request(document), asset_map=files, provider_inputs=provider_inputs, out_dir=out)


def compile_prepared(prepared: dict[str, Any], out: Path, *, provider_inputs: ProviderInputs | None = None,
                     branches: list[dict[str, Any]] | None = None):
    """Compile a prepared job, optionally re-admitting it under changed branches."""
    from generation.compile import compile_job
    job = prepared["job"]
    if branches is not None or provider_inputs is not None:
        from generation.prepare import _native_host_lock_identity, _native_model_pins, _native_workflow_sources
        from h3.generation import LIMITS, native_runtime_requirements
        from providers.contributions import snapshot_for_job
        job = {**job, **({"branches": branches} if branches is not None else {})}
        models = _native_model_pins(job)
        snapshot = snapshot_for_job(LIMITS, job, provider_inputs, native_models=models,
            native_runtime=native_runtime_requirements(), native_workflow_sources=_native_workflow_sources(job),
            native_host_lock_identity=_native_host_lock_identity(models))
        job["contribution_snapshot"] = {"document": snapshot.as_dict(), "digest": snapshot.digest}
    bindings = {key: prepared[key] for key in ("assets", "occurrence_bindings", "request_digest")}
    return compile_job(job, bindings, out)


def api_graph(compiled: dict[str, Any]) -> dict[str, Any]:
    from vibecomfy.cli_loader import load_workflow_any
    return load_workflow_any(compiled["workflow"]["workflow.py"]["path"]).compile(
        "api", run_inputs=compiled["workflow_inputs"])


def row(view_rows: list[dict[str, Any]], input_id: str, component: str, branch: str | None = None) -> dict[str, Any]:
    (found,) = [item for item in view_rows if (item["input_id"], item["component"], item.get("branch")) ==
                (input_id, component, branch)]
    return found
