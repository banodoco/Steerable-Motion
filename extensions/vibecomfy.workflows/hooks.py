"""H3 build and after_outputs for the vibecomfy.workflows point.

``build`` runs prepare and compile once on CPU from the ``request`` file and the ``asset_map``
file map, picks the trio, measures the source, and saves what it learned in the job directory.
It is pure and deterministic: it runs on the controller through ``requirements()``.

``after_outputs`` composes the candidate and verifies it, so preservation is still proven before
copy-back. It shares ``build``'s job directory, reads the saved state and never re-runs prepare
or compile.

Pack modules are imported by their absolute names (``h3``, ``generation``, ``providers``) only
inside ``_pack_scope``, which every entry runs under: it puts the pack root first on ``sys.path`` for
the call and removes it after, evicts those modules when they came from another root or from a
different revision of this one (a same-path replacement), and binds the ``engine`` facts for that
call alone, restoring the previous binding on return or failure. No Astrid private module is
imported. Controller capabilities use the workflow contribution contract.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator, Mapping

_ROOT = Path(__file__).resolve().parents[2]
_PACK_MODULES = ("h3", "generation", "providers")
_REVISION_DIRS = (*_PACK_MODULES, "workflows", "subpacks", "extensions")
_REVISION_ATTR = "_pack_revision"
_SCOPE_LOCK = threading.RLock()


def _revision() -> str:
    """Digest of the pack's Python sources now on disk, so a replaced file at the same path is a new revision."""
    digest = hashlib.sha256()
    for name in _REVISION_DIRS:
        for path in sorted((_ROOT / name).rglob("*.py")):
            relative = path.relative_to(_ROOT)
            if "tests" in relative.parts or "__pycache__" in relative.parts \
                    or path.name == "conftest.py" or path.name.startswith("test_"):
                continue
            digest.update(relative.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _loaded_here(module: Any, revision: str) -> bool:
    origin = getattr(module, "__file__", None)
    if not origin or not Path(origin).resolve().is_relative_to(_ROOT):
        return False
    # A module nothing has stamped yet was imported under the revision the pack is at now.
    return getattr(module, _REVISION_ATTR, revision) == revision


def _evict_stale_modules(revision: str) -> None:
    loaded = [sys.modules[name] for name in _PACK_MODULES if name in sys.modules]
    if all(_loaded_here(module, revision) for module in loaded):
        return
    for name in [name for name in sys.modules if name.partition(".")[0] in _PACK_MODULES]:
        del sys.modules[name]
    # Bytecode is validated by source mtime (whole seconds) and size, so a same-size replacement
    # within one second would reload the old revision's code from the cache.
    for name in _PACK_MODULES:
        for cache in (_ROOT / name).rglob("__pycache__"):
            for compiled in cache.glob("*.pyc"):
                with contextlib.suppress(OSError):
                    compiled.unlink()


@contextlib.contextmanager
def _pack_scope(engine: Any) -> Iterator[None]:
    """Run one hook invocation against this pack revision and, when given, this engine's facts."""
    with _SCOPE_LOCK:
        revision = _revision()
        _evict_stale_modules(revision)
        root = str(_ROOT)
        sys.path.insert(0, root)
        try:
            from h3 import engine_facts

            with engine_facts.bound(engine) if engine is not None else contextlib.nullcontext():
                yield
        finally:
            sys.path.remove(root)
            for name in _PACK_MODULES:
                module = sys.modules.get(name)
                if module is not None and not hasattr(module, _REVISION_ATTR):
                    setattr(module, _REVISION_ATTR, revision)


def _scoped(hook):
    @functools.wraps(hook)
    def run(*args, engine=None, **kwargs):
        with _pack_scope(engine):
            return hook(*args, engine=engine, **kwargs)
    return run


def _facts() -> Any:
    from h3 import engine_facts
    return engine_facts.facts()


def _settled_result(facts: Any, outputs: list[str], evidence: Mapping[str, Any],
                    build_commitments: Mapping[str, Any]) -> Any:
    """The public hook result, made by the constructor the host injects as ``facts.hook_result``.

    The host settles it once; there is no list-with-attributes shape to normalize. A host that
    does not inject the constructor fails the job instead of receiving a legacy list.
    """
    construct = getattr(facts, "hook_result", None)
    if not callable(construct):
        raise ValueError("H3 needs the host's public hook-result constructor (engine facts hook_result)")
    return construct(outputs=tuple(outputs), evidence=evidence, build_commitments=build_commitments)


def _path(inputs: Mapping[str, Any], files: Mapping[str, Any], name: str) -> Path:
    value = (files or {}).get(name) or (inputs or {}).get(name)
    if value is None:
        raise ValueError(f"h3 needs the {name!r} input")
    return Path(str(value))


def _file_map(inputs: Mapping[str, Any], files: Mapping[str, Any]) -> dict[str, str]:
    value = (files or {}).get("asset_map")
    if value is None:
        value = (inputs or {}).get("asset_map")
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("h3 needs the 'asset_map' file map ({asset id: file path})")
    return {str(key): str(path) for key, path in value.items()}


def _require_media_tools() -> None:
    """Check output tools on the execution machine before the GPU run."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise ValueError("h3 needs ffmpeg and ffprobe on PATH on the machine that runs it; missing: "
                           + ", ".join(missing))


def _given(inputs: Mapping[str, Any], files: Mapping[str, Any], name: str) -> Any:
    return (files or {}).get(name) or (inputs or {}).get(name)


def _source_av_measurement(preparation: Mapping[str, Any], source: Path, facts: Any) -> dict[str, Any]:
    """Reuse the measurement already bound to conformed source bytes when available."""
    conform = preparation.get("source_conform")
    measured = conform.get("decoded_av") if isinstance(conform, Mapping) else None
    if isinstance(measured, Mapping):
        if measured.get("has_audio") is False:
            # measure_source_av historically rejected silent video references;
            # retain that admission behavior without decoding the sealed bytes again.
            raise ValueError("H3_SOURCE_AV_MISSING_AUDIO: speaking-prefix tasks require an audio stream")
        return dict(measured)
    return dict(facts.measure_source_av(source))


def _plain_request(inputs: Mapping[str, Any], files: Mapping[str, Any], facts: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """The request.v2 document and asset map for the kind's plain inputs (a prompt and one media file).

    An image is the one reference of a source-free generation. A video is regenerated over its whole
    picture and length, keeping its audio. Anything finer (masks, continuation, more references) is a
    request document.
    """
    prompt, image, video = (_given(inputs, files, name) for name in ("prompt", "image_ref", "video_ref"))
    if not prompt or bool(image) == bool(video):
        raise ValueError("h3 needs a 'request' document with its 'asset_map', or a prompt with exactly one of "
                         "image_ref (i2v) or video_ref (v2v)")
    overrides = {name: int(inputs[name]) for name in ("seed", "steps") if (inputs or {}).get(name) is not None}
    base = {"version": 2, "prompt": str(prompt), "settings": overrides}
    if image:
        raw_frames = (inputs or {}).get("frames")
        frames = 120 if raw_frames is None else int(raw_frames)
        if frames < 5:
            raise ValueError("h3 frames must be at least 5")
        return ({**base, "duration": f"{frames}/24", "media": [
            {"id": "look", "asset": "image_ref", "role": "reference", "modality": "image"}]},
            {"image_ref": str(image)})
    if (inputs or {}).get("frames") is not None:
        raise ValueError("h3 frames is only supported with image_ref; video_ref uses its full source length")
    # Preserve the exact compliant-input path; for real footage that needs
    # conforming, select complete target frames inside its measured duration.
    try:
        duration_frames = int(facts.measure_source_av(video)["video_frames"])
    except ValueError:
        from fractions import Fraction
        probe = facts.probe_streams(Path(str(video)))
        stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
        try:
            duration_frames = int(Fraction(str(stream["duration"])) * 24)
        except (TypeError, KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError("h3 video_ref needs a measurable video duration") from exc
    if duration_frames <= 0:
        raise ValueError("h3 video_ref is shorter than one 24 fps frame")
    duration = f"{duration_frames}/24"
    return ({**base, "duration": duration, "media": [{
        "id": "source", "asset": "video_ref", "role": "timeline", "modality": "video",
        "at": {"frame": 0}, "range": [0.0, duration],
        "edit": [{"stream": "video", "during": [0.0, duration], "mask": {"full_frame": True}}]}]},
        {"video_ref": str(video)})


def _state_dir(job_dir) -> Path:
    return (Path(job_dir) if job_dir else Path(tempfile.mkdtemp(prefix="astrid-h3-"))) / "h3"


@_scoped
def capabilities(*, engine, intent=False):
    """Expose the builtin admission table using the host's pinned engine facts."""
    from h3 import generation
    from providers import contributions

    injected = contributions.host_provider_inputs(engine)
    snapshot = contributions.assemble_snapshot(generation.LIMITS, injected.contributions,
        admitted_actions=injected.admitted_actions, available_requirements=injected.available_requirements,
        libraries=contributions.host_library_inputs(engine) if intent else ())
    capabilities = generation.describe_capabilities(snapshot)
    if intent:
        return {'capabilities': capabilities, 'intent_index': generation.describe_intent_index(snapshot)}
    return capabilities


def inspect_inputs(inputs, *, host):
    """Declare the controller's project media dependencies before build."""
    supplied = host.read_file_map_document(
        inputs.get("asset_map") or {}, allow_output_handles=True, allow_empty=True)
    if isinstance(supplied, Mapping) and "__astrid_h3_prepared__" in supplied:
        raise host.validation_error("the H3 prepared-source handoff is reserved for the runtime")
    if not inputs.get("request"):
        return host.input_requirements()
    with _pack_scope(None):
        from generation import request
        value = request.normalize_request(request.load_request_document(inputs["request"]))
        handles = tuple(asset for asset in request._asset_ids(value) if host.is_media_handle(asset))
    return host.input_requirements(handle_ids=handles, file_map_port="asset_map", lineage_port="request.asset")


def _seal_local_compilation(compilation, preparation, native_bindings, facts):
    """Seal the local job-file bindings before the host retains the proposal."""
    from generation import compile as compiler
    inputs = compilation["workflow_inputs"]
    overrides = {name: value for name, value in native_bindings.items()
                 if name not in inputs or json.dumps(value, sort_keys=True, allow_nan=False) !=
                 json.dumps(inputs[name], sort_keys=True, allow_nan=False)}
    if overrides:
        # A legacy prepared job can supply a resolved seed separately from its
        # public document. Leave the admitted request and source lineage intact.
        from vibecomfy.security.provenance import Provenance
        from vibecomfy.workflow_bundle import emit_bundle

        seed = overrides.get("seed")
        from h3 import generation as _generation

        seed_min, seed_max = _generation.LIMITS["settings"]["limits"]["seed"]["value"]
        if (set(overrides) != {"seed"} or "seed" not in inputs
                or type(seed) is not int or not seed_min <= seed <= seed_max):
            raise ValueError("H3 local job can override only the compiled native seed")
        workflow = Path(compilation["workflow"]["workflow.py"]["path"])
        graph = _load_graph(workflow.parent)
        graph.set_input("seed", seed)
        emit_bundle(graph, workflow, provenance=Provenance.AGENT_AUTHORED)
        for member in compilation["workflow"].values():
            member["sha256"] = compiler._sha256(Path(member["path"]))
        inputs["seed"] = seed
        if "effective_settings" in compilation:
            compilation["effective_settings"]["seed"] = seed
        if "effective_configuration" in compilation:
            compilation["effective_configuration"]["sampling"]["seed"] = seed
        if "managed_assets" in compilation:
            import zipfile

            # Keep the existing binding-to-member names and every media byte.
            managed = compilation["managed_assets"]
            path = Path(managed["path"])
            archive = facts.read_archive(path)
            manifest = {**archive.manifest, "workflow_inputs": dict(inputs)}
            with zipfile.ZipFile(path) as original:
                members = original.infolist()
            with zipfile.ZipFile(path, "w") as rewritten:
                for member in members:
                    data = (compiler._canonical_bytes(manifest) if member.filename == "manifest.json"
                            else archive.members[member.filename])
                    rewritten.writestr(member, data)
            managed.update(manifest=manifest, sha256=compiler._sha256(path))
    compilation["local_admission"] = {"custody": "local-process", "admitted_by": "host",
                                     "native_bindings": overrides}
    from providers import contributions as _contributions

    snapshot = _contributions.snapshot_from_job(preparation["job"])
    compiler._seal_contribution_snapshot(compilation, snapshot)


@_scoped
def build(inputs, files, out, *, engine=None, check_runtime=False, publish_source=None, execution_context=None,
          local_native_bindings=None, archived_bindings=None):
    """Build the chosen trio, its bindings and media, and the controller transport."""
    # Source inspection checks its own tools during planning. Output composition
    # tools belong to execution, on the machine that will run after_outputs.
    if check_runtime:
        _require_media_tools()
    from generation import request as request_module
    from generation import stages

    facts = _facts()

    if _given(inputs, files, "request"):
        document = request_module.load_request_document(_path(inputs, files, "request"))
        asset_map = _file_map(inputs, files)
    else:
        document, asset_map = _plain_request(inputs, files, facts)
    request = request_module.normalize_request(document)
    reserved = "__astrid_h3_prepared__"
    if reserved in request_module._asset_ids(request):
        raise ValueError("H3 request asset name is reserved for internal prepared-source handoff")
    frozen_source = None
    if reserved in asset_map:
        try:
            frozen_source = json.loads(Path(asset_map.pop(reserved)).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid H3 prepared-source handoff: {exc}") from exc
        if not isinstance(frozen_source, dict):
            raise ValueError("H3 prepared-source handoff must be an object")
    from providers import contributions
    if archived_bindings is not None and execution_context is None:
        raise ValueError("restoring typed input bytes requires an admitted build commitment")
    if archived_bindings is not None:
        provider_inputs = contributions.ArchivedBindings.from_archive(archived_bindings)
    else:
        provider_inputs = contributions.host_provider_inputs(facts)
        if execution_context is not None:
            from dataclasses import replace
            provider_inputs = replace(provider_inputs, read_member=None)
    options = {"provider_inputs": provider_inputs}
    if frozen_source is not None:
        options["frozen_source"] = frozen_source
    if publish_source is not None:
        options["publish_source"] = publish_source
    # With no supplied directory _state_dir itself allocates temporary
    # storage. Otherwise compile_stages gates the first materialization.
    if not out and request.pending_output_check:
        from generation import prepare as _prepare

        _prepare.prepare_request(request, asset_map=asset_map, frozen_source=frozen_source,
                                 _output_check_only=True)
    work = _state_dir(out)
    paths, preparation, compilation = stages.compile_stages(request, asset_map, work / "plan", **options)
    if archived_bindings is not None:
        provider_inputs.verify_execution_inputs(compilation["managed_assets"]["manifest"])
    run_logs = facts.run_logs
    for name, relative in {
        "h3.preparation": "preparation.json",
        "h3.plan": "build-state.json",
        "h3.compilation": "retained-compilation/compilation.json",
        "h3.composition": "compose/composition-manifest.json",
        "h3.verification": "verify.json",
    }.items():
        run_logs.declare(work.parent, run_logs.LogDecl(name, "run", str(Path("h3") / relative)))
    if local_native_bindings is not None:
        _seal_local_compilation(compilation, preparation, local_native_bindings, facts)
    # Compile scratch can be moved or discarded after build. Retain the exact
    # declared artifacts with the job, independently of the engine's writable
    # execution copy, so reload never rediscovers or trusts a replacement seal.
    compiler_root = Path(compilation["manifest_path"]).parent
    retained = work / "retained-compilation"
    (retained / "workflow").mkdir(parents=True, exist_ok=True)
    workflow_members = {}
    for name, member in compilation["workflow"].items():
        if Path(name).name != name:
            raise ValueError("H3 workflow member must be a single filename")
        target = retained / "workflow" / name
        shutil.copyfile(member["path"], target)
        workflow_members[name] = {**member, "path": str(target)}
    compilation = {**compilation, "workflow": workflow_members,
                   "manifest_path": str(retained / "compilation.json")}
    if "managed_assets" in compilation:
        managed = compilation["managed_assets"]
        target = retained / "managed-assets.zip"
        shutil.copyfile(managed["path"], target)
        compilation["managed_assets"] = {**managed, "path": str(target)}
    facts.write_json_atomic(retained / "compilation.json", compilation)
    # Keep the established compilation evidence location byte-identical to the
    # retained manifest. Existing log consumers may snapshot that location
    # before cleanup; both names describe the same sealed build and locators.
    shutil.copyfile(retained / "compilation.json", compiler_root / "compilation.json")
    preparation["compiled"] = {"manifest_path": compilation["manifest_path"],
                               "compilation_digest": compilation["compilation_digest"]}
    bindings = compilation["workflow_inputs"]
    facts.assert_no_unresolved_placeholders(bindings)
    plan = {**stages._sealed_plan(compilation, preparation=preparation), "request_digest": request.digest}
    if preparation.get("source_conform"):
        plan["source_conform"] = preparation["source_conform"]
    prepared_request = stages.H3Request(value=preparation["request"], digest=preparation["request_digest"])
    source_id = stages._authoritative_source_asset_id(prepared_request)
    source = paths[source_id] if source_id else None
    if source is None and any(item.get("role") == "timeline" and item.get("modality") == "image"
                              for item in request.value.get("media", [])):
        # A still-canvas job has no timeline video and composes from its own
        # prepared still source. A preserved prefix whose suffix holds exact
        # stills keeps the prefix video as the one composition source: the
        # composer restores each owner from its own occurrence (Plan 157 LM-4).
        source = str(work / "plan" / "compile" / "prepared-still-source.mkv")
    if source is not None and Path(source).resolve().is_relative_to(compiler_root.resolve()):
        target = retained / ("composition-source" + Path(source).suffix)
        shutil.copyfile(source, target)
        source = str(target)
    # The archive also carries composition permissions, which stay in job custody.
    assets = {}
    lineage = stages.source_asset_lineage(plan)
    reference_assets = {}
    if "managed_assets" in compilation:
        resolved = facts.read_archive(compilation["managed_assets"]["path"])
        for record in resolved.manifest["assets"]:
            target = work / "managed" / record["member"]
            if "binding_type" in record:
                lineage[record["binding"]] = dict(record["lineage"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(resolved.members[record["member"]])
            assets[record["binding"]] = target
            reference_assets[record["binding"]] = {"member": record["member"], "sha256": record["sha256"]}
    if source is not None and "source_video" in assets:
        conform = preparation.get("source_conform")
        bound_sha256 = reference_assets["source_video"]["sha256"]
        conformed_binding = isinstance(conform, Mapping) and bound_sha256.removeprefix("sha256:") == conform["output"]["sha256"]
        plan["source_av"] = _source_av_measurement(preparation if conformed_binding else {}, assets["source_video"], facts)
    for record in preparation.get("assets", []):
        binding = record.get("binding")
        if isinstance(binding, str) and binding.startswith("permission_mask_"):
            if binding not in assets:
                raise ValueError(f"managed permission mask {binding} is missing")
            record["path"] = str(assets[binding])
    from generation import prepare as _prepare

    _prepare.write_preparation(work / "preparation.json", preparation)
    stages.save_build_state(work, request=request, document=document, preparation=preparation, source=source, plan=plan, reference_assets=reference_assets)
    state = stages.load_build_state(work, **({"execution_context": execution_context}
                                            if execution_context is not None else {}))
    commitment = stages.build_commitment_proposal(state)
    # Engine binding preparation owns its execution copy. It must not overwrite
    # the compiler artifacts which reload independently verifies. In particular
    # legacy, unadmitted local jobs may replay native controls on that copy.
    trio = work / "execution-bundle"
    trio.mkdir(exist_ok=True)
    for name, member in compilation["workflow"].items():
        if Path(name).name != name:
            raise ValueError("H3 workflow member must be a single filename")
        shutil.copyfile(member["path"], trio / name)
    runtime_assets = {binding: path for binding, path in assets.items() if binding in bindings}
    remote = None
    # Remote live builds publish on the controller and check output tools on the worker.
    if publish_source is not None and not check_runtime and source is not None:
        from generation import handoff as _handoff

        handoff = _handoff._h3_remote_handoff({"job_dir": work.parent}, work, state=state)
        if handoff is not None:
            remote = facts.remote_build_transport(
                inputs=handoff["inputs"], descriptor=handoff["descriptor"],
                idempotency={"h3_prepared_source": handoff["lineage"]})
    typed = preparation["job"]["contribution_snapshot"]["document"].get("asset_bindings")
    if typed:
        lineage[min(typed)]["snapshot"] = preparation["job"]["contribution_snapshot"]
    transport = facts.build_transport(
        lineage=lineage, preflight_source_video=False, remote=remote,
        build_commitment=commitment)
    # Discovery sees the authenticated graph, not a later read of the writable
    # execution copy. The worker separately compares that selected copy with
    # the independently retained admission before preparing the engine.
    return {"workflow": _load_graph(retained / "workflow"), "bindings": bindings, "plan": plan, "assets": runtime_assets,
            "bundle": str(trio), "transport": transport}


def _load_graph(trio: Path):
    """The trio's workflow graph, through VibeComfy's own bundle loader."""
    from vibecomfy.schema import get_authoring_schema_provider
    from vibecomfy.security.provenance import Provenance
    from vibecomfy.workflow_bundle import load_bundle
    return load_bundle(trio / "workflow.py", trust=Provenance.USER_CONFIRMED,
                       schema_provider=get_authoring_schema_provider(on_demand_schemas=False)).workflow


@_scoped
def after_outputs(job_dir, inputs, files, outputs, *, engine=None, execution_context=None):
    """Compose the generated candidate and verify it; a failure raises and fails the job."""
    if execution_context is None:
        raise ValueError("H3 requires a complete trusted build execution context")
    from generation import stages
    from generation.compose import compose_candidate
    from generation.verify import verify_candidate

    facts = _facts()

    outputs = list(outputs or [])
    if not outputs:
        raise ValueError("h3 after_outputs received no generated output")
    if len(outputs) != 1:
        raise ValueError("H3 build commitment admits one output role")
    work = _state_dir(job_dir)
    state = stages.load_build_state(work, execution_context=execution_context)
    preparation, source = state["preparation"], state["source"]
    stored_plan = state.get("plan") if isinstance(state.get("plan"), Mapping) else {}
    compilation = stages.load_compilation_manifest(
        work, expected_digest=stored_plan.get("compilation_digest"),
        expected_request_digest=preparation["request_digest"], preparation=preparation,
    )

    def verify_execution_bundle():
        import hashlib

        selected = work / "execution-bundle"
        expected = {name: member["sha256"] for name, member in compilation["workflow"].items()}
        actual = {}
        if selected.is_dir() and not selected.is_symlink():
            for path in selected.iterdir():
                if path.is_symlink():
                    raise ValueError("H3 execution bundle contains a substituted member")
                if path.is_file():
                    actual[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("H3 execution bundle differs from admitted compilation")

    verify_execution_bundle()
    canonical_plan = stages._sealed_plan(compilation, preparation=preparation)
    view = canonical_plan.get("resolved_job_view")
    if not isinstance(view, Mapping) or stored_plan.get("resolved_job_view") != view:
        raise ValueError("H3 settled resolved-job view differs from its authenticated preparation and compilation")
    composition = compose_candidate(preparation=preparation, generated=outputs[0], source=source,
                                    out_dir=work / "compose")
    verification_source = source if source is not None else (composition.get("source") or {}).get("path")
    still = next((row for row in preparation.get("job", {}).get("placed", [])
                  if row.get("modality") == "image"), None)
    if still is not None:
        # The sampler canvas is context, while delivery is bound to the sealed
        # occurrence. The verifier authenticates that occurrence and its baseline.
        from generation.compose import _occurrence_source

        verification_source, _ = _occurrence_source(preparation, still)
    verification = verify_candidate(preparation=preparation, composition=composition, source=verification_source,
                                    candidate=composition["candidate"]["path"])
    # Keep the path-free sealed view with settled verification. The separate
    # CPU re-decode derives the VHS frame count from the exact managed bytes and
    # leaves the metadata upper-bound estimate distinct.
    if isinstance(canonical_plan.get("reference_view"), Mapping):
        # Start from the canonical resolved rows, not a second projection.
        # The legacy reference_view contributes the frame cap and audio detail.
        reference_view = {**canonical_plan["reference_view"], "references": view["references"]}
        verification["reference_view"] = stages._settled_reference_view(
            reference_view, reference_assets=state.get("reference_assets", {}), workdir=work,
            composition=composition.get("composition") if isinstance(composition, Mapping) else None,
        )
    settled_view = dict(view)
    if isinstance(verification.get("reference_view"), Mapping):
        settled_view["references"] = verification["reference_view"].get("references", [])
        if "audio" in verification["reference_view"]:
            settled_view["audio"] = verification["reference_view"]["audio"]
    verification["resolved_job_view"] = settled_view
    # Reopen with the same host authority before writing settled evidence.
    # Using the earlier state here would miss a replaced or removed file.
    verify_execution_bundle()
    reopened = stages.load_build_state(work, execution_context=execution_context)
    commitment = reopened["verified_build_commitment"]
    evidence = {
        "authority": {key: view[key] for key in (
            "request_digest", "job_digest", "compilation_digest", "contribution_snapshot_digest")},
        "view": settled_view,
    }
    # Keep expected delivery in the sealed view. Actual dimensions and frame
    # count come only from the verified candidate, in this same receipt.
    video = verification.get("coverage", {}).get("video")
    if isinstance(video, Mapping):
        evidence["observed_delivery"] = {
            "video": {key: video[key] for key in ("width", "height", "frames")},
            "basis": "verified_candidate",
        }
    if "local_admission" in compilation:
        verification["local_admission"] = evidence["local_admission"] = compilation["local_admission"]
    facts.write_json_atomic(work / "verify.json", verification)
    _continuation_take(work, preparation["intent"], composition, facts)
    return _settled_result(facts, [composition["candidate"]["path"]], evidence,
                           {commitment["output_role"]: commitment})


def _continuation_take(work, request, composition, facts) -> None:
    """Record the verified continuation's range or its derivation error."""
    from generation import take
    if not take.is_continuation(request):
        return
    candidate = Path(composition["candidate"]["path"])
    mode = take.lead_in_of(request)
    report: dict[str, Any] = {"lead_in": mode, "full_take": str(candidate)}
    try:
        probe = facts.probe_media(candidate)
        report["range"] = take.take_range(composition, lead_in=mode, media_duration=take.video_duration(probe))
    except Exception as exc:  # noqa: BLE001 - the take is verified; the range is best effort
        report["error"] = f"{type(exc).__name__}: {exc}"
    take.write_take_report(work, report)
    facts.run_logs.declare(work.parent, facts.run_logs.LogDecl("h3.take", "run", str(Path("h3") / "take.json")))
