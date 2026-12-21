"""Pack-owned Event Curve adapter. Execution and publication stay with Runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import wave
import zipfile
from datetime import datetime, timezone
from pathlib import Path

MODES = ("P", "F", "M", "B", "U", "W")
RATE = 32000
ACTION = "nkd.media_curve"
NODE = "NKDEventCurveAudio"


def _pin():
    return json.loads(Path(__file__).with_name("node-source.json").read_text(encoding="utf-8"))


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _number(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


def curve_spec(*, mode, length, fps=24, offset=0, strength=.5, points=None,
               from_audio=None, from_video=None):
    if mode not in MODES:
        raise ValueError("Unknown mode; NKD guide modes: " + ", ".join(MODES))
    fps = _number("fps", fps, 1, 240)
    length = _number("length", length, 1 / fps, 3600 / fps)
    frames = round(length * fps)
    if not math.isclose(length * fps, frames, rel_tol=0, abs_tol=1e-8):
        raise ValueError("length in seconds must be an exact number of frames at fps")
    offset = _number("offset", offset, 0, 1)
    strength = _number("strength", strength, 0, 1)
    sources = [(kind, Path(path)) for kind, path in (
        ("points", points), ("audio", from_audio), ("video", from_video)) if path is not None]
    if len(sources) != 1:
        raise ValueError("Specify exactly one of points, from_audio, from_video")
    kind, path = sources[0]
    if not path.is_file():
        raise ValueError("Source must be a managed materialized file")
    data = {"mode": mode, "seconds": frames / fps, "frames": frames, "fps": fps,
            "offset": offset, "strength": strength,
            "curve": {"kind": kind, "source_sha256": _digest(path)}}
    if kind == "points":
        if path.stat().st_size > 1024 * 1024:
            raise ValueError("Points document exceeds 1 MiB")
        document = json.loads(path.read_text(encoding="utf-8"))
        values = document.get("points") if isinstance(document, dict) else document
        if not isinstance(values, list) or not 2 <= len(values) <= 10000:
            raise ValueError("Expected two or more normalized curve points")
        previous = -1
        for point in values:
            if not isinstance(point, list) or len(point) not in (2, 3):
                raise ValueError("Each point is [x, y] or [x, y, corner]")
            x = _number("point x", point[0], 0, 1)
            _number("point y", point[1], 0, 1)
            if x <= previous or (len(point) == 3 and type(point[2]) is not bool):
                raise ValueError("Points must have increasing x and optional boolean corner")
            previous = x
        data["curve"]["points"] = values
    return data, path


def build_graph(spec):
    """Emit the ordinary typed VibeComfy graph with only the requested node pin."""
    from vibecomfy.templates import ReadyMetadata, new_workflow, node, OutputSpec

    pin = _pin()
    ref = {"slug": pin["object_info"]["pack_slug"], "source": "git",
           "url": pin["repository"], "commit": pin["commit"], "classes": [NODE]}
    metadata = ReadyMetadata.build(capability="audio", template_id="nkd_event_curve",
                                   requirements={"custom_node_refs": [ref]})
    with new_workflow(metadata) as wf:
        inputs = {"guide": spec["mode"] + " Guide", "shape": "custom", "cycles": 2.,
                  # This is the upstream periodic-curve field, not H3 denoising phase.
                  "phase": spec["offset"], "length": spec["frames"], "fps": spec["fps"],
                  "strength": spec["strength"], "preview_width": 64, "preview_height": 32}
        kind = spec["curve"]["kind"]
        names = list(inputs)
        types = ["COMBO", "COMBO", "FLOAT", "FLOAT", "INT", "FLOAT", "FLOAT", "INT", "INT"]
        if kind == "points":
            inputs["curve"] = json.dumps({"points": spec["curve"]["points"]}, separators=(",", ":"))
            names.append("curve")
            types.append("STRING")
        else:
            if kind == "audio":
                loader = node("LoadAudio", _id="source", _outputs=("AUDIO",),
                              _native_ports={"native_input_names": ["audio"], "native_input_types": ["COMBO"],
                                             "native_output_names": ["AUDIO"], "native_output_types": ["AUDIO"]},
                              audio="")
                field, output = "audio", loader.out("AUDIO")
            else:
                loader = node("LoadVideo", _id="source", _outputs=("VIDEO",),
                              _native_ports={"native_input_names": ["file"], "native_input_types": ["COMBO"],
                                             "native_output_names": ["VIDEO"], "native_output_types": ["VIDEO"]},
                              file="")
                parts = node("GetVideoComponents", _id="frames", _outputs=("images", "audio", "fps", "bit_depth", "color_space"),
                             _native_ports={"native_input_names": ["video"], "native_input_types": ["VIDEO"],
                                            "native_output_names": ["images", "audio", "fps", "bit_depth", "color_space"],
                                            "native_output_types": ["IMAGE", "AUDIO", "FLOAT", "COMBO", "COMBO"]},
                             video=loader.out("VIDEO"))
                field, output = "file", parts.out("images")
            wf.register_input("curve_source", "source", field, "", type="CHOICE", default="",
                              required=True, media_semantics=kind)
            inputs["source"] = output
            names.append("source")
            types.append("AUDIO" if kind == "audio" else "IMAGE")
        event = node(NODE, _id="event_curve", _outputs=("guide", "preview"),
                     _native_ports={"native_input_names": names, "native_input_types": types,
                                    "native_output_names": ["guide", "preview"],
                                    "native_output_types": ["AUDIO", "IMAGE"]}, **inputs)
        sink = node("SaveAudio", _id="save", _outputs=("audio",),
                    _native_ports={"native_input_names": ["audio", "filename_prefix"],
                                   "native_input_types": ["AUDIO", "STRING"],
                                   "native_output_names": ["audio"], "native_output_types": ["AUDIO"]},
                    audio=event.out("guide"), filename_prefix="nkd/event_curve")
        return wf.finalize({}, outputs=[OutputSpec(node=sink, output_type="SaveAudio", name="guide",
                            artifact_kind="audio", mime_type="audio/flac", filename_prefix="nkd/event_curve",
                            expected_cardinality="one")])


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", *map(str, args)], check=True)


def _source_archive(spec, path, work):
    # Reuse the canonical managed-asset manifest, not a local Comfy input path.
    from astrid.packs.vibecomfy.api import build_asset_manifest, resolve_inputs

    kind = spec["curve"]["kind"]
    if kind == "video":
        prepared = work / "motion.mp4"
        _ffmpeg("-i", path, "-an", "-vf", f"fps={spec['fps']},scale=64:64",
                "-frames:v", spec["frames"], "-c:v", "libx264", "-pix_fmt", "yuv420p", prepared)
        path = prepared
        spec["curve"]["prepared_sha256"] = _digest(path)
    bindings = {"curve_source": path}
    manifest = build_asset_manifest(bindings)
    manifest["workflow_inputs"] = resolve_inputs(manifest)
    archive = work / "managed-assets.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        stream.write(path, manifest["assets"][0]["member"])
    return archive


def _producer(path, root, port, mime):
    return {"filename": path.relative_to(root).as_posix(), "output_port": port, "media_type": mime}


def _materialize_audio(result, root):
    if not result.ok:
        raise RuntimeError(f"VibeComfy Event Curve failed: {result.error}")
    rows = result.outputs.get("managed_outputs", [])
    matches = [row for row in rows if row.get("output_port") == "vibecomfy_run"
               and row.get("media_type", "").startswith("audio/")]
    if len(matches) != 1:
        raise RuntimeError("Event Curve must settle exactly one managed audio result")
    row = matches[0]
    local = result.materialize_output(row["association_id"])
    path = (root / local.filename).resolve(strict=True)
    if (dict(local.output) != dict(row) or not path.is_relative_to(root) or not path.is_file()
            or path.stat().st_size != row["size"] or _digest(path) != row["digest"].removeprefix("sha256:")):
        raise RuntimeError("Settled child audio failed its managed identity check")
    return path, row


def verify_wav(path, spec):
    with wave.open(str(path), "rb") as audio:
        if audio.getframerate() != RATE or audio.getnframes() != round(spec["seconds"] * RATE):
            raise ValueError("NKD output does not match the requested duration at 32000 Hz")
        return {"sample_rate": RATE, "samples": audio.getnframes(), "channels": audio.getnchannels()}


def run(*, out, comfy_url=None, **options):
    from astrid.sdk import invoke
    from astrid.pack_api import build_manifest, write_manifest
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import emit_bundle

    spec, source = curve_spec(**options)
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    work = root / "curve-work"
    work.mkdir()
    graph = build_graph(spec)
    emit_bundle(graph, work / "workflow.py", provenance=Provenance.AGENT_AUTHORED)
    pin = _pin()
    provenance = {"action": ACTION, "node": NODE, "node_repository": pin["repository"],
                  "node_commit": pin["commit"], **spec}
    _json(work / "source.json", provenance)
    child_inputs = {
        "python": _producer(work / "workflow.py", root, "python", "text/x-python"),
        "companion": _producer(work / "workflow.vibe.json", root, "companion", "application/json"),
        "source": _producer(work / "source.json", root, "source", "application/json"),
    }
    if spec["curve"]["kind"] != "points":
        assets = _source_archive(spec, source, work)
        child_inputs["managed_assets"] = _producer(assets, root, "managed_assets", "application/zip")
    if comfy_url:
        child_inputs["comfy_url"] = comfy_url
    result = invoke("vibecomfy.run", kind="action", inputs=child_inputs,
                    child_key="event-curve", wait=True)
    settled, row = _materialize_audio(result, root)
    output = root / "curve.wav"
    # Lossless decode of the normal Comfy SaveAudio FLAC; never resample/pad a wrong result.
    _ffmpeg("-i", settled, "-map", "0:a:0", "-c:a", "pcm_s16le", output)
    measured = verify_wav(output, spec)
    provenance.update({"curve": spec["curve"], "audio": measured,
                       "child_audio_digest": row["digest"], "wav_sha256": _digest(output)})
    _json(root / "curve.provenance.json", provenance)
    receipt = build_manifest(kind=ACTION, inputs=provenance,
        outputs=[{"name": "audio", "path": "curve.wav", "type": "file",
                  "role": "result", "is_primary": True, "output_port": "audio", "media_type": "audio/wav"},
                 {"name": "provenance", "path": "curve.provenance.json", "type": "file",
                  "role": "auxiliary", "is_primary": False, "output_port": "provenance",
                  "media_type": "application/json"}], created=datetime.now(timezone.utc).isoformat())
    write_manifest(root / "manifest.json", receipt)
    return output


def main():
    parser = argparse.ArgumentParser(description="Create a managed NKD Event Curve audio guide")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--length", required=True, type=float, help="seconds")
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--offset", type=float, default=0)
    parser.add_argument("--strength", type=float, default=.5)
    sources = parser.add_mutually_exclusive_group(required=True)
    for name in ("points", "from-audio", "from-video"):
        sources.add_argument("--" + name, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--comfy-url")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
