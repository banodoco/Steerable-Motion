"""EX-1 staged-pack parity against the frozen donor at astrid-agent 6f8d0f18.

Goldens in ``tests/fixtures/parity_goldens.json`` were captured by running the
donor implementation (``astrid/packs/h3_av`` at
6f8d0f18bb2a37036cb58f3a9be9e2de2e6cf505) under the frozen injected-facts
shapes in ``tests/fixtures/facts.json``. This test re-runs the same requests
through the staged ``steerable_motion`` pack and compares normalized graphs,
bindings, requirements and mask values. Normalization masks content digests
and member-name hash prefixes (media bytes are regenerated per run) and
renames the retired ``h3_av`` identity to ``steerable_motion``; request
digests are compared unmasked. No donor graph behavior is changed.

Hosted proof is outstanding: this repository has no ``focused-proof.yml``
workflow yet, so this file is the local focused proof only.
"""
# Other suites load this fixture by path without registering it in sys.modules.
# HostHookResult needs concrete annotations when dataclasses examines the fields.
import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from collections import namedtuple
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

DONOR_SCHEMAS = {
    "schemas/request.v1.json": "bfe29da1691178d78d3c7b6664909fdc7fa707ab1db6acca7e946bd0620b053b",
    # SM-5 adds the authored ``controls`` array; the donor bytes were c973295209...
    "schemas/request.v2.json": "e787f14d95c527ddfc6362708b0c1bae5ee4afb4b2e3d0874ea7af4162015ff2",
}
#: The donor v2 schema as canonical JSON, once SM-5's ``controls`` additions are removed.
DONOR_V2_CANONICAL = "4f87c8fd26aa51c6f8689e8bae834e100f475a904253a57b6e8b0c2c7803fc92"
SHA_RE = re.compile(r"[0-9a-f]{64}")
MEMBER_RE = re.compile(r"assets/[0-9a-f]{16}-")
BASENAME_SHA_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{16}(?=-)")


def normalize(value, tmp):
    if isinstance(value, str):
        text = value.replace(str(tmp), "<TMP>")
        text = text.replace("h3_av", "steerable_motion")
        text = MEMBER_RE.sub("assets/<sha16>-", text)
        text = BASENAME_SHA_RE.sub("<sha16>", text)
        return SHA_RE.sub("<sha256>", text)
    if isinstance(value, list):
        return [normalize(v, tmp) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v, tmp) for k, v in value.items()}
    return value


def _probe_json(args):
    proc = subprocess.run(args, capture_output=True, text=True, check=True, timeout=60)
    return json.loads(proc.stdout)


def probe_streams(path):
    data = _probe_json(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,start_time,start_pts,duration,duration_ts,time_base,"
                        "sample_rate,nb_frames,sample_aspect_ratio,r_frame_rate,avg_frame_rate,"
                        "width,height,pix_fmt:stream=nb_read_frames,nb_read_samples:"
                        "format=start_time,duration",
                        "-count_frames", "-of", "json", str(path)])
    for stream in data.get("streams", []):
        if "nb_frames" not in stream and "nb_read_frames" in stream:
            stream["nb_frames"] = stream["nb_read_frames"]
    return data


def measure_source_av(path):
    streams = probe_streams(path).get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    frames = int(video.get("nb_read_frames") or video.get("nb_frames") or 0) if video else 0
    rate = int(audio["sample_rate"]) if audio and audio.get("sample_rate") else 48000
    samples = int(audio.get("nb_read_samples") or 0) if audio else 0
    return {
        "video_frames": frames,
        "fps": 24,
        "audio_samples": samples,
        "audio_sample_rate": rate,
        "expected_audio_samples": int(frames * rate / 24),
        "fractional_mismatch": 0.0,
        "has_audio": audio is not None,
        "source_frame_rate": str(video.get("r_frame_rate", "24/1")) if video else "24/1",
        "source_avg_frame_rate": str(video.get("avg_frame_rate", "24/1")) if video else "24/1",
    }


def fill_filter(width, height, *, square_default):
    from fractions import Fraction
    ratio = Fraction(width, height)
    prefix = "setsar=1," if square_default else ""
    return (f"{prefix}crop=w='if(gt(dar,{ratio.numerator}/{ratio.denominator}),"
            f"ih*{ratio.numerator}/({ratio.denominator}*sar),iw)':"
            f"h='if(gt(dar,{ratio.numerator}/{ratio.denominator}),ih,"
            f"iw*sar*{ratio.denominator}/{ratio.numerator})',scale={width}:{height},setsar=1")


def build_asset_manifest(bindings, *, workflow_inputs=None, lineage=None, binding_types=None):
    records = []
    for binding, source in sorted(bindings.items()):
        path = Path(source).expanduser().resolve(strict=True)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        stem = "".join(c if c.isalnum() or c in "._-" else "-" for c in path.stem).strip(".-")
        stem = stem or binding.replace("/", "-") or "asset"
        origin = (lineage or {}).get(binding)
        typed = binding in (binding_types or {}) or (isinstance(origin, dict) and origin.get("kind") == "typed_input")
        if typed:
            stem = stem.removeprefix(digest[:16] + "-")
        record = {"binding": binding, "member": f"assets/{digest[:16]}-{stem}{path.suffix.lower()}",
                  "sha256": digest, "size": len(data)}
        if binding_types and binding in binding_types:
            record["binding_type"] = binding_types[binding]
        if isinstance(lineage, dict) and binding in lineage:
            if isinstance(origin, dict) and origin.get("kind") == "typed_input":
                record["binding_type"] = origin.get("binding_type")
            record["lineage"] = origin
        else:
            record["lineage"] = {"kind": "source_bytes", "sha256": "sha256:" + digest,
                                 "filename": path.name}
        records.append(record)
    manifest = {"schema_version": 2, "kind": "vibecomfy_managed_assets", "assets": records}
    if workflow_inputs is not None:
        manifest["workflow_inputs"] = dict(workflow_inputs)
    return manifest


def read_archive(path):
    with zipfile.ZipFile(Path(path)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    return SimpleNamespace(manifest=json.loads(members["manifest.json"]), members=members)


def write_json_atomic(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


LogDecl = namedtuple("LogDecl", ["name", "kind", "path"])
RUN_LOGS = SimpleNamespace(LogDecl=LogDecl, declare=lambda *a, **k: None)


def make_facts():
    """The frozen injected helper shapes (EX-12 consumes these as test doubles)."""
    frozen = json.loads((FIXTURES / "facts.json").read_text(encoding="utf-8"))
    locked = {dest: SimpleNamespace(**row) for dest, row in frozen["locked_models"].items()}
    sources = {name: SimpleNamespace(**pin) for name, pin in frozen["custom_node_sources"].items()}
    return SimpleNamespace(
        comfy_commit=lambda: frozen["comfy_commit"],
        locked_models=lambda: dict(locked),
        bind_model_root=lambda root: SimpleNamespace(
            qualification_identity=None, inventory=[], path=Path("/nonexistent-parity-model-root")),
        build_asset_manifest=build_asset_manifest,
        read_archive=read_archive,
        write_json_atomic=write_json_atomic,
        assert_no_unresolved_placeholders=lambda bindings: None,
        measure_source_av=measure_source_av,
        astrid_error=lambda exc: exc,
        run_logs=RUN_LOGS,
        custom_node_sources=lambda: dict(sources),
        probe_media=lambda path: SimpleNamespace(
            duration=float(probe_streams(path)["format"]["duration"])),
        clip_media=None,
        probe_streams=probe_streams,
        fill_filter=fill_filter,
        invocation_error=ValueError,
        build_transport=lambda **kw: {"transport": "parity-fake", "keys": sorted(kw)},
        remote_build_transport=lambda **kw: {"transport": "parity-fake-remote", "keys": sorted(kw)},
        extension_facts={},
        extension_metadata={},
        read_extension_member=None,
    )


def replace_facts(facts, **updates):
    """A copy of the injected-facts double with fields added or replaced."""
    return SimpleNamespace(**{**vars(facts), **updates})


def class_inventory(graph):
    return sorted({row["class_type"] for row in graph.values()})


def mask_values(graph, ident):
    row = graph[ident]
    values = row["inputs"]
    if row["class_type"] == "SolidMask":
        return [values["value"]]
    if row["class_type"] in ("MaskToImage", "ImageToMask"):
        return mask_values(graph, values.get("mask", values.get("image"))[0])
    if row["class_type"] == "RepeatImageBatch":
        return mask_values(graph, values["image"][0]) * values["amount"]
    assert row["class_type"] == "ImageBatch", row["class_type"]
    return mask_values(graph, values["image1"][0]) + mask_values(graph, values["image2"][0])


class PackDeclarationTests(unittest.TestCase):
    def test_manifest_identity_dependencies_and_api(self):
        import yaml
        manifest = yaml.safe_load((ROOT / "pack.yaml").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "steerable_motion")
        self.assertEqual(manifest["schema_version"], 3)
        self.assertEqual(manifest["pack_api"], "2.3")
        self.assertEqual(manifest["dependencies"]["packs"], ["vibecomfy"])
        reqs = manifest["dependencies"]["python_requirements"]
        self.assertTrue(any(r.startswith("vibecomfy>=") for r in reqs), reqs)
        for dist in ("Pillow", "jsonschema", "referencing", "PyYAML"):
            self.assertTrue(any(r.lower().startswith(dist.lower()) for r in reqs), (dist, reqs))
        self.assertEqual(manifest["default_addons"],
                         ["nkd", "ramp", "dials", "context_smashing"])

    def test_declared_resources_exist(self):
        import yaml
        manifest = yaml.safe_load((ROOT / "pack.yaml").read_text(encoding="utf-8"))
        for resource in manifest["resources"]:
            self.assertTrue((ROOT / resource["path"]).is_file(), resource["path"])

    def test_schemas_are_byte_identical_to_donor(self):
        for rel, digest in DONOR_SCHEMAS.items():
            actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, rel)

    def test_v2_schema_differs_from_donor_only_by_the_authored_controls(self):
        schema = json.loads((ROOT / "schemas/request.v2.json").read_text(encoding="utf-8"))
        del schema["properties"]["controls"], schema["$defs"]["control"]
        canonical = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), DONOR_V2_CANONICAL)

    def test_profiles_carry_new_identity(self):
        v2 = (ROOT / "workflows" / "profiles" / "native-v2.yaml").read_text(encoding="utf-8")
        self.assertIn("profile: steerable_motion.native.v2", v2)
        from generation.request_v2 import PROFILE
        self.assertEqual(PROFILE, "steerable_motion.native.v2")


class PointContractTests(unittest.TestCase):
    def test_point_declarations(self):
        import yaml
        for name in ("provider", "library"):
            point = yaml.safe_load(
                (ROOT / "extensions" / "points" / f"{name}.yaml").read_text(encoding="utf-8"))
            self.assertEqual(point["version"], 1, name)
            self.assertEqual(point["min_supported"], 1, name)
            self.assertEqual(point["effects_allowed"], ["none"], name)
            self.assertEqual(point["protocol"], "data", name)
            schema = ROOT / "extensions" / "points" / point["schema"]
            self.assertTrue(schema.is_file(), point["schema"])

    def test_minimal_provider_example_validates(self):
        import jsonschema
        import yaml
        doc = (ROOT / "docs" / "provider-example.md").read_text(encoding="utf-8")
        block = re.search(r"```yaml\n(.*?)```", doc, re.S).group(1)
        data = yaml.safe_load(block)
        fields = {k: v for k, v in data.items() if k not in ("id", "api")}
        schema = json.loads((ROOT / "extensions" / "points" / "provider.schema.json")
                            .read_text(encoding="utf-8"))
        jsonschema.validate(fields, schema)

    def test_admission_predicate_uses_new_point(self):
        from providers.contributions import ProviderInputs, host_provider_inputs
        marker = ProviderInputs(contributions=(), parameters={"probe": 1})
        engine = SimpleNamespace(extension_facts={"steerable_motion.provider": marker},
                                 extension_metadata={})
        admitted = host_provider_inputs(engine)
        self.assertEqual(dict(admitted.parameters), {"probe": 1})
        # The retired point id is not read as explicit facts.
        engine.extension_facts = {"h3_av.provider": marker}
        ignored = host_provider_inputs(engine)
        self.assertEqual(dict(ignored.parameters), {})


class DiscoveryTests(unittest.TestCase):
    def test_ready_template_loads_with_new_identity(self):
        import yaml
        decl = yaml.safe_load((ROOT / "extensions" / "vibecomfy.workflows" / "h3.yaml")
                              .read_text(encoding="utf-8"))
        self.assertEqual(decl["ready_root"], "../../workflows")
        entries = {e["id"]: e for e in decl["entries"]}
        self.assertIn("h3", entries)
        self.assertEqual(sorted(entries["h3"]["modes"]), ["i2v", "v2v", "video-edit"])
        bundle = ROOT / "workflows" / entries["h3"]["bundle"]
        self.assertTrue(bundle.is_file(), bundle)
        text = bundle.read_text(encoding="utf-8")
        self.assertIn("steerable_motion_reference_generation", text)
        self.assertNotIn("h3_av", text)
        from vibecomfy.cli_loader import load_workflow_any
        workflow = load_workflow_any(str(bundle))
        graph = workflow.compile("api", run_inputs={})
        classes = {row["class_type"] for row in graph.values()}
        self.assertIn("MiniMaxH3ReferenceToVideo", classes)
        self.assertIn("VHS_LoadVideoFFmpeg", classes)


class ImportScanTests(unittest.TestCase):
    """Complete-scan invariants: exactly one Astrid import — the single admission
    authority, from its one importer — no dynamic loaders, no retired identity,
    no LanPaint declaration in shipped code.

    149 ``MOD-5b`` retired this pack's own admission copy onto
    ``astrid.core.pack.provider_admission`` (``R19-OPENH3-MOD5B-PIN-AND-BOUNDARY``
    pins the proof run to that merged head), so the pack is no longer Astrid-free:
    it is bound to exactly that one Astrid module, from exactly one file, and any
    other Astrid import — private or not — is still refused here.
    """

    #: The one Astrid module the pack may import, and the one file allowed to
    #: import it.
    ADMISSION_AUTHORITY = "astrid.core.pack.provider_admission"
    ADMISSION_IMPORTER = "providers/contributions.py"

    def _python_files(self):
        files = []
        for dirname in ("generation", "providers", "h3", "extensions", "workflows", "tests"):
            files.extend((ROOT / dirname).rglob("*.py"))
        return sorted(f for f in files if "__pycache__" not in f.parts)

    def test_no_astrid_or_dynamic_imports(self):
        violations = []
        for path in self._python_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Call):
                    func = node.func
                    called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                    if called in ("import_module", "__import__"):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno} dynamic {called}")
                    continue
                else:
                    continue
                for name in names:
                    if not (name == "astrid" or name.startswith("astrid.")):
                        continue
                    if (name == self.ADMISSION_AUTHORITY
                            and str(path.relative_to(ROOT)) == self.ADMISSION_IMPORTER):
                        continue  # the single admission authority, and its single importer
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
        self.assertEqual(violations, [])

    def test_no_retired_identity_in_code(self):
        hits = []
        for path in self._python_files():
            if path.name == "test_h3_pack_parity.py":
                continue  # names the retired predicate deliberately
            text = path.read_text(encoding="utf-8")
            if "h3_av" in text:
                hits.append(str(path.relative_to(ROOT)))
        pack_yaml = (ROOT / "pack.yaml").read_text(encoding="utf-8")
        self.assertNotIn("h3_av", pack_yaml)
        self.assertEqual(hits, [])

    def test_no_lanpaint_in_shipped_code_or_resources(self):
        hits = []
        targets = [ROOT / "pack.yaml"]
        for dirname in ("generation", "providers", "h3", "extensions", "schemas", "workflows"):
            targets.extend((ROOT / dirname).rglob("*"))
        for path in targets:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "lanpaint" in text.lower():
                hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [])
        self.assertFalse((ROOT / "workflows" / "lanpaint_steerable_motion_generalized").exists())


def _socket_provider(mask_only=False):
    from providers.contributions import ProviderContribution, thaw
    klass = "FixtureConditioning"
    identity = {"repository": "https://example.invalid/h3-socket-fixture.git",
                "commit": "d" * 40, "class": klass}
    ports = {"conditioning_in": "CONDITIONING", "result": "CONDITIONING",
             "amount": "FLOAT", "at": "INT"}
    inputs = {"conditioning_in": {"source": "conditioning"}, "amount": {"value": 0.375},
              "at": {"parameter": "at"}}
    record = {"id": "apply", "socket": "conditioning", "node": identity, "inputs": inputs,
              "outputs": ["result"], "output": "result", "stage": "post_join"}
    fields = {"sockets": ["conditioning"],
              "nodes": [{k: v for k, v in identity.items() if k != "class"} | {"classes": [klass]}],
              "ports": ports,
              "parameters_schema": {"type": "object", "additionalProperties": False,
                  "properties": {"at": {"type": "number", "default": 0.5}}},
              "clocks": {"at": {"clock": "clip_time", "kept_policy": "allow",
                                "unsampled_policy": "refuse"}},
              "footprint": {"writes": [], "requirements": [], "refuses": [], "cost": 0,
                            "node_classes": [klass]},
              "dependencies": [], "capabilities": {}, "actions": [],
              "intent": {"line": "Inspect a socket fixture",
                         "choose_when": "Prove concrete graph bindings.",
                         "gives_up": "This synthetic fixture has no live execution claim."},
              "templates": ["fixture:conditioning"], "skill_section": "docs/fixture.md#sockets",
              "lowerings": [record]}
    provider = ProviderContribution("fixture.conditioning", 1,
        {"pack": "fixture", "version": "1", "digest": "e" * 64}, fields)
    if not mask_only:
        return provider
    fields = thaw(provider.fields)
    fields.update(lowerings=[], sockets=[], nodes=[], ports={})
    fields["footprint"]["node_classes"] = []
    for name, interval in [("first", [2, 10]), ("second", [6, 14]), ("audio", [4, 7])]:
        fields["parameters_schema"]["properties"][name] = {
            "type": "array", "items": {"type": "integer"}, "default": interval}
        fields["clocks"][name] = {"clock": "mask_time", "space": "frames",
                                 "kept_policy": "allow", "unsampled_policy": "refuse"}
    fields["mask_claims"] = [
        {"stream": "video", "during": "first", "strength": 0.25},
        {"stream": "video", "during": "second", "strength": 0.5},
        {"stream": "audio", "during": "audio", "strength": 0.75},
    ]
    return replace(provider, fields=fields)


def _mask_provider_inputs(provider):
    from providers.contributions import ProviderInputs
    sources = make_facts().custom_node_sources()
    sources["h3-socket-fixture"] = SimpleNamespace(
        repository="https://example.invalid/h3-socket-fixture.git", revision="d" * 40)
    from h3 import engine_facts
    facts = make_facts()
    facts.custom_node_sources = lambda: dict(sources)
    engine_facts.install(facts)
    return ProviderInputs(contributions=(provider,), selected=(provider.id,),
                          parameters={provider.id: {"at": 0.5}})


class GraphParityTests(unittest.TestCase):
    """Donor goldens vs staged compiler. Assets regenerate in setUpClass."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ex1-parity-"))
        cls.goldens = json.loads((FIXTURES / "parity_goldens.json").read_text(encoding="utf-8"))
        from h3 import engine_facts
        engine_facts.install(make_facts())
        cls.assets = {}
        cls._make_assets()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _png(cls, name, size=(64, 64), color="teal", mask=False):
        path = cls.tmp / name
        mode = "L" if mask else "RGB"
        Image.new(mode, size, 255 if mask else color).save(path)
        cls.assets[name] = str(path)
        return path

    @classmethod
    def _av(cls, name, *, frames=48, size="64x64", freq=440, audio=True):
        path = cls.tmp / name
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y",
               "-f", "lavfi", "-i", f"color=c=blue:s={size}:r=24"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000"]
        cmd += ["-frames:v", str(frames), "-t", str(frames / 24),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        if audio:
            cmd += ["-c:a", "pcm_s16le", "-shortest"]
        cmd += ["-fflags", "+bitexact", str(path)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        cls.assets[name] = str(path)
        return path

    @classmethod
    def _wav(cls, name, *, seconds=2, freq=440):
        path = cls.tmp / name
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"sine=frequency={freq}:sample_rate=48000", "-t", str(seconds),
                        "-c:a", "pcm_s16le", "-fflags", "+bitexact", str(path)],
                       check=True, capture_output=True, timeout=60)
        cls.assets[name] = str(path)
        return path

    @classmethod
    def _make_assets(cls):
        cls._png("portrait.png")
        cls._png("end.png", color="navy")
        cls._png("second.png", color="green")
        cls._png("blue.png", color="blue")
        cls._png("first-still.png", size=(1024, 576), color="red")
        cls._png("last-still.png", size=(1024, 576), color="blue")
        cls._png("pill-mask.png", mask=True)
        cls._av("refclip.mkv", frames=48)
        cls._av("srclip.mkv", frames=48)
        cls._av("cont-source.mkv", frames=120)
        cls._av("bridge-a.mkv", frames=39, size="64x32", freq=330)
        cls._av("bridge-b.mkv", frames=39, size="64x32", freq=550)
        cls._av("edit-source.mkv", frames=24, size="1024x576")
        cls._av("insert-clip.mkv", frames=48)
        cls._wav("voice.wav", seconds=2)

    def _admit(self, prepared, provider_inputs=None):
        from generation.prepare import (
            _native_host_lock_identity, _native_model_pins, _native_workflow_sources,
        )
        from h3.generation import LIMITS, native_runtime_requirements
        from providers.contributions import snapshot_for_job
        job = prepared["job"]
        models = _native_model_pins(job)
        snapshot = snapshot_for_job(LIMITS, job, provider_inputs,
            native_models=models, native_runtime=native_runtime_requirements(),
            native_workflow_sources=_native_workflow_sources(job),
            native_host_lock_identity=_native_host_lock_identity(models))
        job["contribution_snapshot"] = {"document": snapshot.as_dict(), "digest": snapshot.digest}
        bindings = {k: prepared[k] for k in ("assets", "occurrence_bindings", "request_digest")}
        return job, bindings

    def _api(self, result):
        from vibecomfy.cli_loader import load_workflow_any
        return load_workflow_any(result["workflow"]["workflow.py"]["path"]).compile(
            "api", run_inputs=result["workflow_inputs"])

    def _compile_case(self, name, raw, asset_map, *, provider_inputs=None, branches=None):
        from generation.compile import compile_job
        from generation.prepare import prepare_request
        from generation.request import normalize_request
        prepared = prepare_request(normalize_request(raw), asset_map=asset_map)
        if branches is not None:
            prepared["job"]["branches"] = branches
        job, bindings = self._admit(prepared, provider_inputs)
        result = compile_job(job, bindings, self.tmp / f"compiled-{name}")
        graph = self._api(result)
        return prepared, result, graph

    def _assert_golden(self, name, data, prepared=None):
        golden = self.goldens[name]
        self.assertEqual(normalize(data, self.tmp), normalize(golden["data"], self.tmp), name)
        if prepared is not None and golden.get("request_digest"):
            self.assertEqual(prepared["request_digest"], golden["request_digest"], name)

    def _standard(self, name, raw, asset_map, **kw):
        prepared, result, graph = self._compile_case(name, raw, asset_map, **kw)
        self._assert_golden(name, {
            "graph": graph,
            "workflow_inputs": result["workflow_inputs"],
            "classes": class_inventory(graph),
            "provider_nodes": result.get("provider_requirements", {}).get("nodes"),
            "socket_assembly": result.get("socket_assembly"),
        }, prepared)
        return graph

    def test_source_free(self):
        self._standard("source_free", {
            "version": 2, "duration": 1, "prompt": "A subject waves.",
            "output": {"size": [64, 64]},
            "media": [{"id": "portrait", "asset": "portrait", "role": "reference", "modality": "image"}],
            "settings": {"turbo": {"enabled": False}},
        }, {"portrait": self.assets["portrait.png"]})

    def test_mixed_refs(self):
        self._standard("mixed_refs", {
            "version": 2, "duration": 1, "prompt": "Use every reference.",
            "output": {"size": [64, 64]},
            "media": [
                {"id": "look", "asset": "portrait", "role": "reference", "modality": "image"},
                {"id": "motion", "asset": "refclip", "role": "reference", "modality": "video", "range": [0, 2]},
                {"id": "voice", "asset": "voice", "role": "reference", "modality": "audio", "range": [0, 2]},
            ],
            "settings": {"turbo": {"enabled": False}},
        }, {"portrait": self.assets["portrait.png"], "refclip": self.assets["refclip.mkv"],
            "voice": self.assets["voice.wav"]})

    def test_timed_guide_end(self):
        graph = self._standard("timed_guide_end", {
            "version": 2, "duration": 1, "prompt": "End at the still.",
            "output": {"size": [64, 64]},
            "media": [{"id": "end", "asset": "end_image", "role": "guide", "modality": "image", "at": -1}],
            "settings": {"turbo": {"enabled": False}},
        }, {"end_image": self.assets["end.png"]})
        guides = [r for r in graph.values() if r["class_type"] == "MiniMaxH3AddGuide"]
        self.assertEqual(len(guides), 1)
        self.assertEqual(guides[0]["inputs"]["frame_idx"], 23)

    def test_soft_keyframes(self):
        self._standard("soft_keyframes", {
            "version": 2, "duration": 1, "prompt": "Pass through both keys.",
            "output": {"size": [64, 64]},
            "media": [
                {"id": "k1", "asset": "first", "role": "guide", "modality": "image", "at": {"frame": 5}},
                {"id": "k2", "asset": "second", "role": "guide", "modality": "image", "at": {"frame": 17}},
            ],
            "settings": {"turbo": {"enabled": False}},
        }, {"first": self.assets["portrait.png"], "second": self.assets["second.png"]})

    def test_still_chunk_holds(self):
        graph = self._standard("still_chunk_holds", {
            "version": 2, "duration": 3, "prompt": "Hold both ends exactly.",
            "media": [
                {"id": "first", "asset": "first_image", "role": "timeline", "modality": "image",
                 "at": {"frame": 0}, "hold": "chunk"},
                {"id": "last", "asset": "last_image", "role": "timeline", "modality": "image",
                 "at": {"frame": 71}, "hold": "chunk"},
            ],
            "settings": {"turbo": {"enabled": False}},
        }, {"first_image": self.assets["first-still.png"], "last_image": self.assets["last-still.png"]})
        self.assertNotIn("MiniMaxH3AddGuide", {r["class_type"] for r in graph.values()})
        # F4 superseded by Plan 157 LM-3. The exact-still audio transport is the
        # model's own 40 Hz tick grid: 73 sampled frames carry
        # ``Ta = round(73 * 40 / 24) = 122`` ticks, so the loader reproduces that
        # many planes and the paired setter has nothing left to resample.
        self.assertEqual({key: graph["audio_time_mask"]["inputs"][key]
                          for key in ("force_rate", "frame_load_cap")},
                         {"force_rate": 40, "frame_load_cap": 122})

    def test_still_frame_hold(self):
        graph = self._standard("still_frame_hold", {
            "version": 2, "duration": 1, "prompt": "Hold one exact frame.",
            "output": {"size": [64, 64]},
            "media": [{"id": "key", "asset": "keyframe_image", "role": "timeline", "modality": "image",
                       "at": {"frame": 10}, "hold": "frame"}],
            "settings": {"turbo": {"enabled": False}},
        }, {"keyframe_image": self.assets["portrait.png"]})
        # F4 superseded by Plan 157 LM-3: 39 sampled frames carry
        # ``Ta = round(39 * 40 / 24) = 65`` ticks on the same native grid.
        self.assertEqual({key: graph["audio_time_mask"]["inputs"][key]
                          for key in ("force_rate", "frame_load_cap")},
                         {"force_rate": 40, "frame_load_cap": 65})

    def test_native_edit(self):
        graph = self._standard("native_edit", {
            "version": 2, "duration": 2,
            "prompt": "The pill in the open palm is deep blue, not red; keep hand, lighting and motion identical.",
            "output": {"size": [64, 64]},
            "media": [
                {"id": "src", "asset": "matrix-clip", "role": "timeline", "modality": "video",
                 "at": {"frame": 0}, "range": [0, 2],
                 "edit": [{"stream": "video", "during": [0.5, 1.5], "mask": {"asset": "pill-mask"}, "guides": ["blue"]}]},
                {"id": "blue", "asset": "blue-pill-ref", "role": "reference", "modality": "image"},
            ],
            "settings": {"turbo": {"enabled": False}},
        }, {"matrix-clip": self.assets["srclip.mkv"], "pill-mask": self.assets["pill-mask.png"],
            "blue-pill-ref": self.assets["blue.png"]})
        native = graph["masked_edit"]["inputs"]
        self.assertEqual(native["mode"], "spatial")
        self.assertEqual(native["mask_temporal_reduce"], "max")
        self.assertFalse(native["invert_mask"])

    def test_prefix_continuation(self):
        self._standard("prefix_continuation", {
            "version": 2, "duration": 6, "prompt": "Continue the speaker into the requested end state.",
            "output": {"size": [64, 64]},
            "media": [{"id": "source", "asset": "source", "role": "timeline", "modality": "video",
                       "at": {"frame": 0}, "range": [0, 5]}],
            "settings": {},
        }, {"source": self.assets["cont-source.mkv"]})

    def test_insert(self):
        self._standard("insert", {
            "version": 2, "duration": 5, "prompt": "Insert the clip into a longer shot.",
            "output": {"size": [64, 64]},
            "media": [{"id": "clip", "asset": "clip", "role": "timeline", "modality": "video",
                       "at": {"frame": 51}, "range": [0, 1.625]}],
            "settings": {"turbo": {"enabled": False}},
        }, {"clip": self.assets["insert-clip.mkv"]})

    def test_bridge(self):
        from generation.compile import compile_job
        from generation.prepare import prepare_request
        from generation.request import normalize_request
        prepared = prepare_request(normalize_request({
            "version": 2, "prompt": "Bridge the exact owners.", "duration": "90/24",
            "output": {"size": [64, 32]}, "media": [
                {"id": "clip-A", "asset": "a", "role": "timeline", "modality": "video",
                 "at": {"frame": 0}, "range": [{"frame": 0}, {"frame": 39}]},
                {"id": "clip-B", "asset": "b", "role": "timeline", "modality": "video",
                 "at": {"frame": 51}, "range": [{"frame": 0}, {"frame": 39}]},
            ]}), asset_map={"a": self.assets["bridge-a.mkv"], "b": self.assets["bridge-b.mkv"]})
        job, bindings = self._admit(prepared)
        result = compile_job(job, bindings, self.tmp / "compiled-bridge")
        graph = self._api(result)
        caps = result.get("capabilities", {})
        self._assert_golden("bridge", {
            "graph": graph,
            "workflow_inputs": result["workflow_inputs"],
            "classes": class_inventory(graph),
            "bridge_context": caps.get("bridge_context") if isinstance(caps, dict) else None,
            "capabilities_keys": sorted(caps.keys()) if isinstance(caps, dict) else None,
            "mask_schedule": prepared.get("mask_schedule"),
        }, prepared)
        ctx = self.goldens["bridge"]["data"]["bridge_context"]
        self.assertEqual(ctx["delivered_frames"], 90)
        self.assertEqual(ctx["generated_interval"], [39, 51])

    def test_mask_provider_only(self):
        provider = _socket_provider(mask_only=True)
        inputs = _mask_provider_inputs(provider)
        prepared, result, graph = self._compile_case("mask_provider_only", {
            "version": 2, "duration": 1, "prompt": "A subject waves.",
            "output": {"size": [64, 64]},
            "media": [{"id": "portrait", "asset": "portrait", "role": "reference", "modality": "image"}],
            "settings": {"turbo": {"enabled": False}},
        }, {"portrait": self.assets["portrait.png"]}, provider_inputs=inputs,
            branches=[{"id": "primary", "encoder": "Omni"}])
        self._assert_golden("mask_provider_only", {
            "graph": graph,
            "workflow_inputs": result["workflow_inputs"],
            "classes": class_inventory(graph),
            "video_mask_values": mask_values(graph, "socket_mask_video"),
            "audio_mask_values": mask_values(graph, "socket_mask_audio"),
            "writer_inputs": graph["socket_mask_apply"]["inputs"],
            "mask_claims_receipt": result.get("socket_assembly", {}).get("mask_claims"),
        }, prepared)
        self.assertEqual(graph["socket_mask_apply"]["class_type"], "MiniMaxH3SetAVNoiseMask")
        # F4 superseded by Plan 157 LM-2. The fixture claims frames [2, 10) at 0.25
        # and [6, 14) at 0.5 of a 39-frame run. Claims now combine by ``min``, never
        # by multiplying (so frames 10-13 stay 0.25, not 0.125), pool onto each
        # canonical 1,4,4,4,4 cell by ``min`` (cells 1-3 hold 0.25, cell 4 holds
        # 0.5) and reach the paired setter as ``Tv = 12`` uniform latent-cell
        # planes, not 39 sampled frames it would resample into their neighbours.
        self.assertEqual(mask_values(graph, "socket_mask_video"),
                         [1.0] + [0.25] * 3 + [0.5] + [1.0] * 7)
        self.assertEqual(graph["socket_mask_video_0"]["inputs"]["width"], 4)
        self.assertEqual(graph["socket_mask_video_0"]["inputs"]["height"], 4)
        # The audio stream has no temporal reducer here, so its claims stay
        # frame-level: only frames [4, 7) are restricted, and only to 0.75.
        self.assertEqual(mask_values(graph, "socket_mask_audio"),
                         [1.0] * 4 + [0.75] * 3 + [1.0] * 32)

    def test_mask_native_restrict(self):
        provider = _socket_provider(mask_only=True)
        inputs = _mask_provider_inputs(provider)
        prepared, result, graph = self._compile_case("mask_native_restrict", {
            "version": 2, "duration": 1, "prompt": "Change the open region.",
            "output": {"size": [1024, 576]}, "settings": {"turbo": {"enabled": False}},
            "media": [{"id": "source", "asset": "source", "role": "timeline", "modality": "video",
                       "at": {"frame": 0}, "range": [0, 1], "edit": [
                           {"stream": "video", "during": [0, 1], "mask": {"rectangle": [0, 0, 48, 48]}}]}],
        }, {"source": self.assets["edit-source.mkv"]}, provider_inputs=inputs)
        self._assert_golden("mask_native_restrict", {
            "graph": graph,
            "workflow_inputs": result["workflow_inputs"],
            "classes": class_inventory(graph),
            "video_mask_values": mask_values(graph, "socket_mask_video"),
            "native_inputs": {k: graph["masked_edit"]["inputs"][k] for k in
                              ("mode", "mask_temporal_reduce", "invert_mask", "outside_strength",
                               "audio_strength", "global_strength", "source_mask")
                              if k in graph["masked_edit"]["inputs"]},
            "has_paired_writer": any(r["class_type"] == "MiniMaxH3SetAVNoiseMask"
                                     for r in graph.values()),
        }, prepared)
        self.assertEqual(graph["socket_mask_video_restrict"]["class_type"], "MaskComposite")
        self.assertFalse(any(r["class_type"] == "MiniMaxH3SetAVNoiseMask" for r in graph.values()))
        # F4 superseded by Plan 157 LM-2. This request keeps the V2V
        # ``source_mask`` path, so the same claims must arrive as a 39-frame
        # raster at canvas size: pooled per canonical cell by ``min`` and
        # broadcast back across the group. Frames 6-9 hold 0.25 (not 0.125), and
        # the broadcast makes the kept ``max`` temporal reducer an identity.
        self.assertEqual(mask_values(graph, "socket_mask_video"),
                         [1.0] + [0.25] * 12 + [0.5] * 4 + [1.0] * 22)
        self.assertEqual(graph["masked_edit"]["inputs"]["mask_temporal_reduce"], "max")
        self.assertEqual(graph["socket_mask_video_0"]["inputs"]["width"], 1024)
        # The native edit's ``source_mask`` is still the restriction composite, and
        # the restriction it multiplies in is the pooled, broadcast raster above.
        self.assertEqual(graph["masked_edit"]["inputs"]["source_mask"],
                         ["socket_mask_video_restrict", 0])

    def test_mask_continuation_refusal(self):
        from generation.compile import compile_job
        from generation.errors import CompilationError
        from generation.prepare import prepare_request
        from generation.request import normalize_request
        provider = _socket_provider(mask_only=True)
        inputs = _mask_provider_inputs(provider)
        prepared = prepare_request(normalize_request({
            "version": 2, "duration": 6, "prompt": "Continue the action.",
            "output": {"size": [64, 64]},
            "media": [{"id": "prefix", "asset": "source", "role": "timeline", "modality": "video",
                       "at": {"frame": 0}, "range": [0, 5]}]}),
            asset_map={"source": self.assets["cont-source.mkv"]})
        job, bindings = self._admit(prepared, inputs)
        out = self.tmp / "compiled-mask-refusal"
        with self.assertRaises(CompilationError) as caught:
            compile_job(job, bindings, out)
        golden = self.goldens["mask_continuation_refusal"]["data"]
        self.assertEqual(str(caught.exception), golden["error"].split(": ", 1)[1])
        self.assertFalse(out.exists())
        self.assertFalse(golden["artifacts"])

    def test_hooks_plain_image_dry_run(self):
        """Host file-loader path: staged hooks build without Astrid imports."""
        hooks_path = ROOT / "extensions" / "vibecomfy.workflows" / "hooks.py"
        spec = importlib.util.spec_from_file_location("steerable_hooks_parity", hooks_path)
        hooks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hooks)
        result = hooks.build(
            {"prompt": "A subject waves.", "image_ref": self.assets["portrait.png"], "seed": 7},
            {}, self.tmp / "hooks-job", engine=make_facts())
        graph = result["workflow"].compile("api", run_inputs=result["bindings"])
        golden = self.goldens["hooks_plain_image"]
        self.assertEqual(normalize({
            "graph": graph,
            "bindings": result["bindings"],
            "classes": class_inventory(graph),
            "plan_keys": sorted(result["plan"].keys()),
        }, self.tmp), normalize(
            {k: golden["data"][k] for k in ("graph", "bindings", "classes", "plan_keys")},
            self.tmp))
        self.assertEqual(result["plan"]["request_digest"], golden["request_digest"])


PACK_MODULES = ("h3", "generation", "providers")


def _pack_module_names():
    return [name for name in sys.modules if name.partition(".")[0] in PACK_MODULES]


def _load_hooks(root, name):
    spec = importlib.util.spec_from_file_location(name, root / "extensions" / "vibecomfy.workflows" / "hooks.py")
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    return hooks


class HookIsolationTests(unittest.TestCase):
    """Hook calls neither leak engine facts across registries nor run another revision's pack code."""

    def setUp(self):
        saved = {name: sys.modules[name] for name in _pack_module_names()}
        path = list(sys.path)

        def restore():
            for name in _pack_module_names():
                del sys.modules[name]
            sys.modules.update(saved)
            sys.path[:] = path
        self.addCleanup(restore)
        # Import into fresh packages. Removing a new submodule from sys.modules
        # alone would leave it attached to a previously loaded parent package.
        for name in saved:
            del sys.modules[name]
        self.tmp = Path(tempfile.mkdtemp(prefix="hook-isolation-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        from h3 import engine_facts
        self.engine_facts = engine_facts
        previous = engine_facts._INSTALLED
        engine_facts._INSTALLED = None
        self.addCleanup(setattr, engine_facts, "_INSTALLED", previous)
        self.hooks = _load_hooks(ROOT, "steerable_hooks_isolation")

    def _registry(self, label, seen=None, on_probe=None):
        """Frozen facts labelled ``label``; every engine call records which facts the pack then resolves."""
        facts = make_facts()
        facts.label = label

        def observe(name, original):
            def call(*args, **kwargs):
                from h3 import engine_facts
                if seen is not None:
                    seen.append((label, name, engine_facts.facts().label))
                if on_probe is not None:
                    on_probe(name)
                return original(*args, **kwargs)
            return call

        class Extension(dict):
            get = observe("extension_facts", dict.get)
        facts.extension_facts = Extension()
        facts.locked_models = observe("locked_models", facts.locked_models)
        return facts

    def test_interleaved_registries_keep_their_own_facts(self):
        seen = []
        b = self._registry("B", seen)
        nested = []
        image = self.tmp / "portrait.png"
        Image.new("RGB", (64, 64), "gray").save(image)

        def from_inside_a(name):
            if name == "locked_models" and not nested:
                nested.append(True)
                self.hooks.capabilities(engine=b)
                # B's call has returned: A's build must see A again, not B's facts.
                from h3 import engine_facts
                seen.append(("A", "after-nested-B", engine_facts.facts().label))
        a = self._registry("A", seen, from_inside_a)

        self.hooks.capabilities(engine=a)
        self.hooks.capabilities(engine=b)
        self.hooks.build({"prompt": "A subject waves.", "image_ref": str(image), "seed": 7}, {}, self.tmp / "job", engine=a)
        self.hooks.capabilities(engine=b)
        self.assertEqual({(label, name) for label, name, _ in seen},
                         {("A", "extension_facts"), ("B", "extension_facts"), ("A", "locked_models"), ("A", "after-nested-B")})
        self.assertEqual([row for row in seen if row[0] != row[2]], [])
        self.assertEqual(len(nested), 1)

    def test_failed_job_leaves_no_facts_behind(self):
        failing = self._registry("A")

        def boom(*args, **kwargs):
            raise RuntimeError("registry A failed")
        failing.locked_models = boom
        failing.custom_node_sources = boom
        with self.assertRaisesRegex(RuntimeError, "registry A failed"):
            self.hooks.capabilities(engine=failing)
        with self.assertRaises(FileNotFoundError):
            self.hooks.build({"prompt": "x", "image_ref": "missing.png"}, {}, self.tmp / "job", engine=failing)
        with self.assertRaisesRegex(ValueError, "no generated output"):
            self.hooks.after_outputs(self.tmp / "job", {}, {}, [], engine=failing, execution_context=object())
        with self.assertRaisesRegex(RuntimeError, "facts are not installed"):
            self.engine_facts.facts()
        with self.assertRaisesRegex(RuntimeError, "facts are not installed"):
            self.hooks.after_outputs(self.tmp / "job", {}, {}, ["out.mp4"], execution_context=object())

    def test_binding_restores_the_previous_facts(self):
        host, job = self._registry("host"), self._registry("job")
        self.engine_facts.install(host)
        self.hooks.capabilities(engine=job)
        self.assertIs(self.engine_facts.facts(), host)

    def test_scope_leaves_sys_path_as_found(self):
        before = list(sys.path)
        self.hooks.capabilities(engine=self._registry("A"))
        self.assertEqual(sys.path, before)

    def test_inspect_inputs_before_capabilities_on_a_fresh_path_load(self):
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != ROOT]
        before = list(sys.path)
        hooks = _load_hooks(ROOT, "steerable_hooks_inspect")
        handle = "sha256:" + "a" * 64
        document = self.tmp / "request.json"
        document.write_text(json.dumps({
            "version": 2, "duration": 1, "prompt": "Keep the scene.",
            "output": {"size": [64, 64]},
            "media": [{"id": "source", "asset": handle, "role": "timeline",
                       "modality": "video", "at": {"frame": 0}, "range": [0, 1]}],
        }), encoding="utf-8")
        host = SimpleNamespace(read_file_map_document=lambda value, **kw: value,
                               is_media_handle=lambda asset: asset.startswith("sha256:"),
                               input_requirements=SimpleNamespace)
        result = hooks.inspect_inputs({"request": str(document)}, host=host)
        self.assertEqual(result.handle_ids, (handle,))
        self.assertEqual((result.file_map_port, result.lineage_port), ("asset_map", "request.asset"))
        self.assertEqual(sys.path, before)

    def _pack_copy(self, name):
        copy = self.tmp / name
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "tests", "subpacks", "docs", "*.pyc"))
        return copy

    def test_replaced_pack_revision_at_same_path_is_not_reused(self):
        pack = self._pack_copy("pack")
        marker = pack / "h3" / "__init__.py"
        original = marker.read_text(encoding="utf-8")

        def write(revision):
            marker.write_text(original + f"\nREVISION = {revision!r}\n", encoding="utf-8")
        hooks = _load_hooks(pack, "steerable_hooks_replaced")
        # Another checkout's modules are already resident when the hook first runs.
        self.assertTrue(any(name.partition(".")[0] == "h3" for name in sys.modules))
        observed = []
        for revision in ("A", "B", "A", "B"):
            write(revision)
            hooks.capabilities(engine=self._registry(revision))
            self.assertEqual(Path(sys.modules["h3"].__file__).resolve().parent, marker.parent.resolve())
            observed.append(sys.modules["h3"].REVISION)
            # Code the call imported lazily is the same revision as the package.
            from h3 import engine_facts as resident
            self.assertEqual(Path(resident.__file__).resolve(), (marker.parent / "engine_facts.py").resolve())
        self.assertEqual(observed, ["A", "B", "A", "B"])


@dataclass(frozen=True)
class HostHookResult:
    """The host's public after_outputs result, injected as ``facts.hook_result``."""

    outputs: tuple
    evidence: object = None
    build_commitments: object = None


class AfterOutputsHookResultTests(unittest.TestCase):
    """H3's after_outputs returns the injected public result, never a list with attributes."""

    TASK, ATTEMPT = "task-1", "attempt-1"
    ROLE = "vibecomfy_run:0"
    EVIDENCE_MAX_BYTES = 131072

    def setUp(self):
        from unittest import mock
        self.tmp = Path(tempfile.mkdtemp(prefix="r14-hook-result-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        spec = importlib.util.spec_from_file_location(
            "steerable_hooks_result", ROOT / "extensions" / "vibecomfy.workflows" / "hooks.py")
        self.hooks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hooks)
        self.candidate = self.tmp / "scratch" / "candidate.bin"
        self.candidate.parent.mkdir()
        self.candidate.write_bytes(b"composed candidate")
        digests = {key: f"{index:x}" * 64 for index, key in enumerate(
            ("request_digest", "job_digest", "compilation_digest", "contribution_snapshot_digest"), 1)}
        self.view = {**digests, "references": []}
        self.commitment = {"version": 1, "namespace": "fixture.build", "output_role": self.ROLE,
                           "task_id": self.TASK, "attempt_id": self.ATTEMPT,
                           "computed_digest": "sha256:" + "a" * 64}
        state = {"preparation": {"request_digest": digests["request_digest"], "intent": {},
                                 "job": {"placed": []}},
                 "source": None, "plan": {"resolved_job_view": self.view, "compilation_digest": "c"},
                 "verified_build_commitment": self.commitment}
        from generation import compose, stages, take, verify
        for module, name, value in (
                (stages, "load_build_state", state),
                (stages, "load_compilation_manifest", {"workflow": {}}),
                (stages, "_sealed_plan", {"resolved_job_view": self.view}),
                (compose, "compose_candidate", {"candidate": {"path": str(self.candidate)}, "source": {}}),
                (verify, "verify_candidate", {"coverage": {"video": {"width": 64, "height": 64, "frames": 48}}}),
                (take, "is_continuation", False)):
            patcher = mock.patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.facts = replace_facts(make_facts(), hook_result=HostHookResult)

    def _after_outputs(self, outputs=("raw.bin",), facts=None):
        return self.hooks.after_outputs(self.tmp / "job", {}, {}, list(outputs),
                                        engine=facts or self.facts, execution_context={"sealed": True})

    def _copy_back(self, result):
        """The managed consumer: one file per output, the digest of what lands, commitments bound to the attempt."""
        self.assertIsInstance(result, HostHookResult)
        managed = self.tmp / "host"
        managed.mkdir(exist_ok=True)
        self.assertEqual(len(result.outputs), 1)
        for role, commitment in result.build_commitments.items():
            self.assertEqual((commitment["task_id"], commitment["attempt_id"]), (self.TASK, self.ATTEMPT))
            self.assertEqual(commitment["output_role"], role)
        landed = managed / "first.bin"
        shutil.copyfile(result.outputs[0], landed)
        return hashlib.sha256(landed.read_bytes()).hexdigest()

    def test_returns_the_injected_public_result_not_a_list(self):
        result = self._after_outputs()
        self.assertIs(type(result), HostHookResult)
        self.assertNotIsInstance(result, (list, tuple))
        self.assertEqual(result.outputs, (str(self.candidate),))
        self.assertEqual(result.build_commitments, {self.ROLE: self.commitment})
        self.assertFalse(hasattr(result, "producer_evidence"))

    def test_evidence_is_the_declared_bounded_json_view(self):
        evidence = self._after_outputs().evidence
        self.assertEqual(evidence["authority"], {key: self.view[key] for key in (
            "request_digest", "job_digest", "compilation_digest", "contribution_snapshot_digest")})
        self.assertEqual(evidence["view"], self.view)
        self.assertEqual(evidence["observed_delivery"],
                         {"video": {"width": 64, "height": 64, "frames": 48}, "basis": "verified_candidate"})
        encoded = json.dumps(evidence, sort_keys=True, allow_nan=False).encode("utf-8")
        self.assertLessEqual(len(encoded), self.EVIDENCE_MAX_BYTES)
        declared = (ROOT / "extensions" / "vibecomfy.workflows" / "h3.yaml").read_text(encoding="utf-8")
        self.assertIn("capability: h3.resolved-job-view.v1", declared)
        self.assertIn(f"max_bytes: {self.EVIDENCE_MAX_BYTES}", declared)

    def test_replacement_digest_is_the_composed_bytes_after_cleanup(self):
        result = self._after_outputs()
        digest = self._copy_back(result)
        shutil.rmtree(self.candidate.parent)  # the hook's scratch is gone; the managed copy remains
        self.assertEqual(digest, hashlib.sha256(b"composed candidate").hexdigest())
        self.assertEqual((self.tmp / "host" / "first.bin").read_bytes(), b"composed candidate")

    def test_one_output_role_only(self):
        with self.assertRaisesRegex(ValueError, "no generated output"):
            self._after_outputs(outputs=())
        with self.assertRaisesRegex(ValueError, "one output role"):
            self._after_outputs(outputs=("a.bin", "b.bin"))

    def test_a_host_without_the_constructor_fails_the_job(self):
        facts = make_facts()
        self.assertFalse(hasattr(facts, "hook_result"))
        with self.assertRaisesRegex(ValueError, "hook-result constructor"):
            self._after_outputs(facts=facts)
        with self.assertRaisesRegex(ValueError, "hook-result constructor"):
            self._after_outputs(facts=replace_facts(facts, hook_result=None))

    def test_no_legacy_list_shim_remains(self):
        self.assertFalse(hasattr(self.hooks, "_SettledOutputs"))


if __name__ == "__main__":
    unittest.main()
