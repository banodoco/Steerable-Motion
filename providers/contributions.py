"""H3-owned contribution admission. Inputs are explicit host values, never discovery.

The admission implementation is not kept here. ``astrid.core.pack.provider_admission``
is the single authority and this module re-publishes its surface, so every former
caller resolves through that one module (149 ``MOD-5b``). What remains here is the
pack's own glue: the native-capability inventory, the occurrence index and the
job/snapshot projections. None of it decides admission.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from astrid.core.pack.provider_admission import (
    API_VERSION,
    assemble_snapshot as _canonical_assemble_snapshot,
    COMPILER_PORTS,
    EXCLUSIVE_SOCKETS,
    QUALIFIED,
    SOCKET_INPUTS,
    SOCKET_OUTPUTS,
    SOCKETS,
    ContributionSnapshot,
    ProviderContribution,
    _LOCAL_SCHEMA_REGISTRY,
    _cost,
    _deny_schema_retrieval,
    _local_schema,
    _refuse,
    _validate_pair_record,
    freeze,
    load_provider_schema,
    pair_lowering,
    resolve_provider_parameters,
    surfaces_overlap,
    thaw,
    validate_lowering_records,
    validate_pair_provenance,
    validate_socket_data,
    validate_socket_value,
    write_grammar,
)
from providers.reference_contract import operation_index, validate_provider_occurrences

#: The point whose canonical generated schema bounds this pack, and that one
#: schema read once: the write grammar and the mask-claim combination both come
#: from it rather than being re-spelled here.
POINT_DIR = Path(__file__).resolve().parents[1] / 'extensions' / 'points'
PROVIDER_SCHEMA = 'provider.schema.json'
_POINT_SCHEMA = load_provider_schema(POINT_DIR / PROVIDER_SCHEMA)
#: The write grammar every footprint write is admitted against.
SURFACE, WRITE_MODES = write_grammar(_POINT_SCHEMA)
#: The one combination a mask claim may use. A claim restricts H3-owned sampler
#: strength; pooling and combining by ``min`` is what stops a grant maximum, or
#: the temporal grouping of the sampler's own grid, from reopening a held frame.
MASK_CLAIM_REDUCTION = _POINT_SCHEMA['$defs']['mask_claim']['properties']['reduction']['const']


def assemble_snapshot(
    limits: Mapping[str, Any], providers: Sequence[ProviderContribution] = (), *,
    selected: Sequence[str] = (), used_kinds: Sequence[str] = (),
    job_facts: Mapping[str, Any] | None = None,
    available_requirements: Sequence[str] = (), admitted_actions: Sequence[str] = (),
    requirement_conditions: Sequence[str] = (), native_models: Sequence[Mapping[str, Any]] = (),
    native_host_lock_identity: Mapping[str, Any] | None = None,
    native_runtime: Mapping[str, Any] | None = None, native_workflow_sources: Mapping[str, str] | None = None,
    libraries: Sequence[Mapping[str, Any]] = (),
) -> ContributionSnapshot:
    """Admit once before claim; unused providers add no job requirements or cost.

    ``selected`` identifies requested providers, while discovery retains all
    admitted metadata. Requirement conditions are explicit facts from H3's
    existing arrangement analysis, not inferred from a kind's mere presence.

    Nothing is admitted here (149 ``MOD-5b``): this is the pack's own name for
    what ``astrid.core.pack.provider_admission`` decides, told that the native
    inventory ``limits`` carries belongs to ``steerable_motion`` and handed this
    pack's ``operation_index`` for the document's ``operations`` key.

    The one rule kept here is the pack's own occurrence contract: the hook
    indexes the admitted capabilities, so it cannot see a declaration naming a
    capability its own provider never declared, or one provider declaring the
    same operation twice. Every other refusal is the authority's.
    """
    for provider in sorted(providers, key=lambda value: value.id):
        validate_provider_occurrences(provider.id, thaw(provider.fields))
    return _canonical_assemble_snapshot(
        limits, providers, selected=selected, used_kinds=used_kinds, job_facts=job_facts,
        available_requirements=available_requirements, admitted_actions=admitted_actions,
        requirement_conditions=requirement_conditions, native_models=native_models,
        native_host_lock_identity=native_host_lock_identity, native_runtime=native_runtime,
        native_workflow_sources=native_workflow_sources, libraries=libraries,
        point_dir=POINT_DIR, native_pack_id='steerable_motion', operations_hook=operation_index)


@dataclass(frozen=True)
class ProviderInputs:
    """Explicit admitted host values; H3 performs no registry lookup.

    The existing host can supply this value under
    ``engine.extension_facts['steerable_motion.provider']``. Installation/activation is
    intentionally outside H3 and belongs to the host's provider integration.
    """
    contributions: tuple[ProviderContribution, ...] = ()
    selected: tuple[str, ...] = ()
    used_kinds: tuple[str, ...] = ()
    available_requirements: tuple[str, ...] = ()
    admitted_actions: tuple[str, ...] = ()
    parameters: Mapping[str, Any] | None = None
    libraries: tuple[Mapping[str, Any], ...] = ()
    read_member: Callable[..., bytes] | None = None

    def __post_init__(self):
        for name in ('contributions', 'selected', 'used_kinds', 'available_requirements', 'admitted_actions'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, 'parameters', freeze(self.parameters or {}))
        object.__setattr__(self, 'libraries', tuple(freeze(row) for row in self.libraries))


def pair_branches(inputs: Any) -> tuple[dict[str, str], ...] | None:
    """The two Omni branches a selected pair reducer joins, in canonical order.

    Branch order fixes the target identities (and which latent seeds the one
    sampler), so it sorts by id and never by role: swapping A and B swaps roles only.
    """
    if not isinstance(inputs, ProviderInputs):
        return None
    rows = [row for provider in inputs.contributions if provider.id in inputs.selected
            for row in [pair_lowering(provider.fields)] if row is not None]
    if not rows:
        return None
    if len(rows) > 1:
        raise ValueError('two conditioning_pair writers in one pass')
    pair = rows[0]['pair']
    return tuple({'id': name, 'encoder': 'Omni'} for name in sorted({pair['a'], pair['b']}))


def host_provider_inputs(engine: Any) -> ProviderInputs:
    """Project admitted generic host facts into H3-owned provider inputs.

    The host owns discovery, current admission and source identity. H3 interprets
    only metadata for its own point and never loads or discovers installed packs.
    """
    injected = getattr(engine, 'extension_facts', {})
    if not isinstance(injected, Mapping):
        raise ValueError('engine extension_facts must be a mapping')
    value = injected.get('steerable_motion.provider')
    if value is not None:
        # An explicit ProviderInputs value injected under the point id still wins.
        # Hooks load their own pack namespace. Structural conversion avoids requiring
        # the host and hook to have imported the identical Python module instance.
        if not all(hasattr(value, field) for field in ProviderInputs.__dataclass_fields__):
            raise ValueError('steerable_motion.provider facts must be an explicit ProviderInputs value')
        return ProviderInputs(**{field: getattr(value, field) for field in ProviderInputs.__dataclass_fields__})
    metadata = getattr(engine, 'extension_metadata', {})
    if not isinstance(metadata, Mapping):
        raise ValueError('engine extension_metadata must be a mapping')
    # Generic extension facts are indexed by contribution id, with the point
    # carried beside each row in extension_metadata. Select this point from the
    # paired metadata instead of treating the point id as a top-level key.
    facts = injected

    providers = []
    actions = set()
    requirements = set()
    for identifier, row in sorted(facts.items()):
        details = metadata.get(identifier)
        if (not isinstance(identifier, str) or not isinstance(row, Mapping)
                or not isinstance(details, Mapping) or details.get('point') != 'steerable_motion.provider'):
            continue
        pack = row.get('pack_id')
        identity = row.get('group_identity')
        version, digest, api, fields = (details.get(name) for name in ('version', 'digest', 'api', 'fields'))
        if (not isinstance(pack, str) or not pack or identifier.split('.', 1)[0] != pack
                or not isinstance(identity, Mapping)
                or not isinstance(version, str) or not version
                or type(api) is not int or api != API_VERSION
                or not isinstance(digest, str)
                or re.fullmatch(r'(?:[0-9a-f]{12}|[0-9a-f]{64})', digest) is None
                or not isinstance(fields, Mapping)):
            continue
        providers.append(ProviderContribution(identifier, api,
            {'pack': pack, 'version': version, 'digest': digest}, fields))

        action_ids = row.get('action_ids', ())
        action_outputs = row.get('action_outputs', {})
        if isinstance(action_ids, (list, tuple)) and isinstance(action_outputs, Mapping):
            for action in action_ids:
                if not isinstance(action, str) or action.split('.', 1)[0] != pack:
                    continue
                actions.add(action)
                outputs = action_outputs.get(action, ())
                if isinstance(outputs, (list, tuple)):
                    requirements.update(f'{action}.{name}' for name in outputs
                                        if isinstance(name, str) and name)

    libraries = host_library_inputs(engine)
    return ProviderInputs(contributions=tuple(providers), admitted_actions=tuple(sorted(actions)),
                          libraries=libraries, read_member=getattr(engine, 'read_extension_member', None) if libraries else None,
                          available_requirements=tuple(sorted(requirements)))


def host_library_inputs(engine: Any) -> tuple[Mapping[str, Any], ...]:
    """Project only admitted data-point libraries, never provider code or files.

    Keep these records separate from socket providers, actions and requirements.
    The host has already checked current group admission and point compatibility.
    """
    facts = getattr(engine, 'extension_facts', {})
    metadata = getattr(engine, 'extension_metadata', {})
    if not isinstance(facts, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError('engine extension facts and metadata must be mappings')
    libraries = []
    for identifier in sorted(key for key in facts if isinstance(key, str)):
        row, details = facts[identifier], metadata.get(identifier)
        if (not isinstance(row, Mapping) or not isinstance(details, Mapping)
                or details.get('point') != 'steerable_motion.library'):
            continue
        pack, identity, status = (row.get(name) for name in ('pack_id', 'group_identity', 'status'))
        version, digest, api, fields = (details.get(name) for name in ('version', 'digest', 'api', 'fields'))
        if (not QUALIFIED.fullmatch(identifier) or pack != identifier.split('.', 1)[0]
                or not isinstance(identity, Mapping)
                or status not in ('stable', 'experimental', 'deprecated')
                or not isinstance(version, str) or not version
                or type(api) is not int or api != API_VERSION
                or not isinstance(digest, str)
                or re.fullmatch(r'(?:[0-9a-f]{12}|[0-9a-f]{64})', digest) is None
                or not isinstance(fields, Mapping)):
            continue
        libraries.append(freeze({'id': identifier, 'point': details['point'], 'api': api,
            'status': status, 'provenance': {'pack': pack, 'version': version, 'digest': digest,
                                            'group_identity': identity}, 'fields': fields}))
    return tuple(libraries)


def job_snapshot_facts(job: Mapping[str, Any]) -> tuple[dict[str, Any], list[str], list[str]]:
    """Project measured job facts for metadata admission, without provider code."""
    kinds = ['prompt', 'settings']
    if job['placed']:
        kinds.append('place')
    if job['grants']:
        kinds.append('edit')
    if job['conditioning']:
        kinds.append('reference')
    if (job.get('guides') or any(grant['references'] for grant in job['grants'])
            or any(row.get('still', {}).get('hold') == 'frame' for row in job['placed'])):
        kinds.append('guide')
    if job['model'].get('adapters') or job['sampling'].get('turbo', {}).get('enabled', False):
        kinds.append('LoRA')
    video = [row for row in job['placed'] if row['stream'] == 'video']
    video_grants = [row for row in job['grants'] if row['stream'] == 'video' and row['action'] == 'generate']
    audio_grants = [row for row in job['grants'] if row['stream'] == 'audio' and row['action'] == 'generate' and row['strength'] > 0]
    # Exact suffix stills are additional picture owners inside the generated
    # suffix, so the prefix relation is a function of the video owner alone
    # (Plan 157 LM-4).
    sources = [row for row in video if row.get('modality') == 'video']
    stills = [row for row in video if row is not sources[0]] if len(sources) == 1 else []
    prefix = (len(sources) == 1
              and sources[0]['interval'][0] == 0 and sources[0]['interval'][1] < job['canvas']['frames']
              and all(row.get('modality') == 'image' and row.get('still', {}).get('hold') == 'chunk'
                      for row in stills))
    continuation = prefix and not video_grants
    from h3.generation import _is_bridge_job
    bridge = _is_bridge_job(job)
    regional = any(not (row.get('region') or {}).get('full_frame') for row in video_grants)
    source_latent = bool(video and (not job['model'].get('adapters') or regional or audio_grants)) and not continuation and not bridge
    captured = continuation and any(row.get('id') == 'captured-continuation' for row in job.get('passes', ()))
    conditions = (['captured_continuation'] if captured else ['continuation']) if continuation else ['generated_builder']
    if continuation and stills:
        # The donor's backed keyframes writer is only needed when a suffix still
        # is pinned; a plain prefix continuation keeps its existing inventory.
        conditions.append('prefix_stills')
    if bridge:
        conditions.append('bridge')
    from h3.generation import _is_insert_job
    if _is_insert_job(job):
        source_latent = False
        conditions.append('insert')
    if source_latent:
        conditions.append('masked_edit')
        from generation.prepare import _remaining_ownership, _subtract_owned_interval
        generated_audio = [[0, job['canvas']['frames'] * 2000]]
        for owner, span in _remaining_ownership(job['placed'], job['grants']):
            if owner['stream'] == 'audio':
                generated_audio = _subtract_owned_interval(generated_audio, span)
        for grant in audio_grants:
            if grant['references']:
                generated_audio = _subtract_owned_interval(generated_audio, grant['interval'])
        if generated_audio:
            conditions.append('masked_edit_audio_mask')
    active_video = [row for row in video_grants if row['strength'] > 0]
    selected_references = ({ref['occurrence'] for ref in (active_video or video_grants)[0]['references']}
                           if video_grants else None)
    if any(row.get('modality') == 'video' and row.get('use') != 'replacement'
           and (selected_references is None or row['occurrence'] in selected_references)
           for row in job['conditioning']):
        conditions.append('video_reference')
    if any(row.get('modality') == 'video' for row in job.get('guides', ())):
        conditions.append('video_guide')
    # Authored per-reference values pin the provider kind they name, so admission
    # checks that capability, its conflicts and its footprint like any used kind.
    controls = job.get('controls') or ()
    for provider in sorted({row['binding']['provider'] for row in controls}):
        if provider not in kinds:
            kinds.append(provider)
    features = [f'kind={kind}' for kind in kinds]
    if continuation:
        features.append('continuation=true')
    return ({'steps': job['sampling']['steps'], 'features': features,
             'canvas': job['canvas'], 'passes': job.get('passes', []), 'branches': job.get('branches', []),
             'sampling': job['sampling'], 'model': job['model'], **({'controls': controls} if controls else {})},
            kinds, conditions)


def _binding_key(owner: str, lowering: str, port: str) -> str:
    identity = json.dumps([owner, lowering, port], separators=(',', ':')).encode()
    return 'provider_asset_' + hashlib.sha256(identity).hexdigest()


def _library_member(inputs, reference, wire):
    if (not isinstance(reference, Mapping) or set(reference) != {'contribution', 'entry'}
            or not isinstance(reference['contribution'], str) or not QUALIFIED.fullmatch(reference['contribution'])
            or not isinstance(reference['entry'], str) or not re.fullmatch(r'[a-z][a-z0-9_-]*', reference['entry'])):
        raise ValueError('library input requires a contribution ID and entry ID')
    matches = [library for library in inputs.libraries if library['id'] == reference['contribution']]
    if len(matches) != 1 or inputs.read_member is None:
        raise ValueError('selected library is absent or ambiguous')
    library = matches[0]
    entry = library['fields']['entries'].get(reference['entry'])
    if entry is None or entry['metadata'].get('asset_type') != wire:
        raise ValueError('selected library entry is absent or has the wrong asset type')
    provenance = library['provenance']
    payload = inputs.read_member(library['point'], library['id'], provenance['group_identity'],
                                 provenance['digest'], ('entries', reference['entry'], 'asset'))
    if hashlib.sha256(payload).hexdigest() != entry['sha256']:
        raise ValueError('selected library entry bytes differ from the declared SHA256')
    return {'kind': 'library', **reference, 'provenance': provenance, 'binding_type': wire,
            'sha256': entry['sha256'], 'size': len(payload)}, payload


def _audio_reference(job, reference, occurrences, assets):
    if not isinstance(reference, Mapping) or set(reference) not in ({'occurrence'}, {'asset'}):
        raise ValueError('curve audio requires an explicit audio occurrence or asset ID')
    key, name = next(iter(reference.items()))
    if not isinstance(name, str) or not name:
        raise ValueError('curve audio requires an explicit audio occurrence or asset ID')
    rows = {row['occurrence']: row for row in (*job['conditioning'], *job['placed'], *job.get('guides', ()))
            if row.get('modality') == 'audio'}
    matches = [row for row in occurrences if row['occurrence'] in rows and
               (row['asset'] == name if key == 'asset' else name in (row['occurrence'], rows[row['occurrence']]['id']))]
    if len(matches) != 1:
        raise ValueError('selected audio occurrence is absent, ambiguous or has the wrong type')
    occurrence = matches[0]
    asset = next((row for row in assets if row['asset'] == occurrence['asset']), None)
    span = occurrence['tracks'].get('audio', {}).get('range')
    if (not asset or asset.get('status') != 'resolved' or not span or not 0 <= span[0] < span[1]
            or occurrence['sha256'] != asset['sha256']):
        raise ValueError('selected audio occurrence has no verified audio range')
    return {'kind': 'audio', 'binding_type': 'AUDIO', 'occurrence': occurrence['occurrence'],
            'asset': occurrence['asset'], 'sha256': asset['sha256'], 'size': asset['size'],
            'source_samples': list(span), 'clip_frame': occurrence.get('destination_frame') or 0}


def _selected_bindings(snapshot, inputs, job, occurrences, assets):
    records = {}
    members = {}
    selected = [p for p in inputs.contributions if p.id in snapshot.document['selected']]
    for provider in selected:
        parameters = resolve_provider_parameters(provider.id, provider.fields, inputs.parameters.get(provider.id, {}))
        for row in provider.fields.get('lowerings', ()):
            for port, spec in row['inputs'].items():
                param = spec.get('admitted_asset', spec.get('audio_occurrence'))
                if param is None:
                    continue
                binding = _binding_key(provider.id, row['id'], port)
                if 'audio_occurrence' in spec:
                    if param not in parameters:
                        continue
                    if any('loop' in p.fields.get('sockets', ()) for p in selected):
                        raise ValueError('curve audio cannot bind a loop with its own arrangement')
                    receipt = _audio_reference(job, parameters[param], occurrences, assets)
                else:
                    receipt, payload = _library_member(inputs, parameters.get(param), spec['expected_type'])
                    members[binding] = payload
                records[binding] = {**receipt, 'binding': binding}
    return records, members


def _prepare_library_members(records, members, out_dir, prepared_files):
    if not members:
        return
    if prepared_files is None:
        raise ValueError('selected library requires managed preparation storage')
    if members.keys() & {row['asset'] for row in prepared_files}:
        raise ValueError('selected library binding collides with an existing prepared asset')
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='provider-assets-', dir=out_dir))
    rows = []
    try:
        for binding, payload in members.items():
            path = root / binding
            with path.open('xb') as stream:
                stream.write(payload)
            receipt = records[binding]
            rows.append({'asset': binding, 'status': 'resolved', 'path': str(path),
                         'size': receipt['size'], 'sha256': receipt['sha256']})
    except OSError:
        shutil.rmtree(root, ignore_errors=True)
        raise
    prepared_files.extend(rows)


@dataclass(frozen=True)
class ArchivedBindings:
    """Rebuild input from a verified archive. The host checks the resulting build commitment."""
    snapshot: ContributionSnapshot
    members: Mapping[str, bytes]
    execution_inputs: Mapping[str, Mapping[str, Any]]

    def verify_execution_inputs(self, manifest):
        rebuilt = {row['binding']: {key: row[key] for key in ('sha256', 'size', 'binding_type')}
                   for row in manifest['assets'] if 'binding_type' in row}
        if rebuilt != self.execution_inputs:
            raise ValueError('rebuilt typed inputs differ from the managed archive')

    @classmethod
    def from_archive(cls, archive):
        rows = {r['binding']: r for r in archive.manifest['assets'] if 'binding_type' in r}
        if not rows:
            return None
        seals = [r['lineage']['snapshot'] for r in rows.values()
                 if 'snapshot' in r.get('lineage', {})]
        if len(seals) != 1:
            raise ValueError('typed input archive requires one contribution snapshot')
        snapshot = snapshot_from_job({'contribution_snapshot': seals[0]}, validate_facts=False)
        receipts = snapshot.document.get('asset_bindings', {})
        if set(rows) != set(receipts):
            raise ValueError('typed input archive differs from the sealed binding inventory')
        members = {}
        for name, row in rows.items():
            receipt = receipts[name]
            if (not re.fullmatch(r'provider_asset_[0-9a-f]{64}', name) or receipt['binding'] != name
                    or row['binding_type'] != receipt['binding_type']):
                raise ValueError('typed input archive differs from the sealed binding identity')
            if receipt['kind'] == 'library':
                if any(row[k] != receipt[k] for k in ('sha256', 'size')):
                    raise ValueError('typed library member differs from the sealed bytes')
                members[name] = archive.members[row['member']]
            elif receipt['kind'] != 'audio':
                raise ValueError('typed input archive has an unknown receipt kind')
        execution_inputs = {name: {key: row[key] for key in ('sha256', 'size', 'binding_type')}
                            for name, row in rows.items()}
        return cls(snapshot, members, execution_inputs)


def snapshot_for_job(limits: Mapping[str, Any], job: Mapping[str, Any], inputs: ProviderInputs | None = None, *,
                     native_models: Sequence[Mapping[str, Any]] = (),
                     native_host_lock_identity: Mapping[str, Any] | None = None,
                     native_runtime: Mapping[str, Any] | None = None,
                     native_workflow_sources: Mapping[str, str] | None = None,
                     occurrence_bindings=(), prepared_assets=(), out_dir=None, prepared_files=None) -> ContributionSnapshot:
    if isinstance(inputs, ArchivedBindings):
        validate_snapshot_job(inputs.snapshot, job)
        _prepare_library_members(inputs.snapshot.document['asset_bindings'], inputs.members,
                                 out_dir, prepared_files)
        return inputs.snapshot
    inputs = inputs or ProviderInputs()
    facts, kinds, conditions = job_snapshot_facts(job)
    facts['parameters'] = inputs.parameters
    snapshot = assemble_snapshot(limits, inputs.contributions, selected=inputs.selected,
        used_kinds=[*kinds, *inputs.used_kinds], job_facts=facts,
        available_requirements=inputs.available_requirements, admitted_actions=inputs.admitted_actions,
        requirement_conditions=conditions, native_models=native_models,
        native_host_lock_identity=native_host_lock_identity,
        native_runtime=native_runtime, native_workflow_sources=native_workflow_sources)
    records, members = _selected_bindings(snapshot, inputs, job, occurrence_bindings, prepared_assets)
    _prepare_library_members(records, members, out_dir, prepared_files)
    if not records:
        return snapshot
    document = {**snapshot.as_dict(), 'asset_bindings': thaw(freeze(records))}
    encoded = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return ContributionSnapshot(document, hashlib.sha256(encoded).hexdigest())


def snapshot_from_job(job: Mapping[str, Any], *, validate_facts: bool = True) -> ContributionSnapshot:
    """Verify persistence without discovering, importing or re-admitting providers."""
    record = job.get('contribution_snapshot')
    if not isinstance(record, Mapping) or set(record) != {'document', 'digest'}:
        raise ValueError('resolved job is missing its contribution snapshot; prepare the request again')
    snapshot = ContributionSnapshot.restore(record['document'], record['digest'])
    if validate_facts:
        validate_snapshot_job(snapshot, job)
    return snapshot


def validate_snapshot_job(snapshot: ContributionSnapshot, job: Mapping[str, Any]) -> None:
    """Check facts after malformed-binding diagnostics, before graph emission."""
    facts, kinds, conditions = job_snapshot_facts(job)
    facts['parameters'] = snapshot.document['job_facts'].get('parameters', {})
    if freeze(facts) != snapshot.document['job_facts'] or set(conditions) != set(snapshot.document['requirement_conditions']):
        raise ValueError('resolved job does not match its admitted contribution snapshot')
    if not set(kinds).issubset(snapshot.document['used_kinds']):
        raise ValueError('resolved job uses capabilities outside its admitted contribution snapshot')


def selected_provider_metadata(snapshot: ContributionSnapshot) -> list[dict[str, Any]]:
    """Detached JSON provenance projection shared by compilation and job views."""
    document = snapshot.as_dict()
    return [dict(id=row['id'], api=row['api'], provenance=row['provenance'])
            for row in document['providers'] if row['id'] in document['selected']]
