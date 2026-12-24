"""H3-owned contribution admission. Inputs are explicit host values, never discovery.

This module imports neither Astrid nor provider code. The extension host supplies
metadata and, when present, an already resolved pure admission function.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import jsonschema
from referencing import Registry
from referencing.exceptions import NoSuchResource, Unresolvable
from providers.reference_contract import (
    admit_projection_binding,
    mismatched_projection_port,
    operation_index,
    refuse,
    validate_provider_occurrences,
)

API_VERSION = 1
SOCKETS = ('actions', 'conditioning', 'model', 'guider', 'sampler_wrap', 'loop', 'media')
EXCLUSIVE_SOCKETS = ('guider', 'loop')
SURFACE = re.compile(r'^(wrapper:[^/]+/.+|object_patch:.+|patch_replace:.+|weights:.+|denoise_mask_fn|forward_hook:.+)$')
QUALIFIED = re.compile(r'^[a-z][a-z0-9_-]*\.[a-z][a-z0-9_-]*$')
# The projected action result a host supplies for one projection-sourced port.
PROJECTION_RESULT_FIELDS = frozenset({'signal', 'preset', 'source_digest', 'handle', 'value'})


def freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError('contribution mappings require string keys')
        return MappingProxyType({k: freeze(v) for k, v in sorted(value.items())})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError('contribution metadata must be finite JSON data')


def thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class ProviderContribution:
    id: str
    api: int
    provenance: Mapping[str, Any]
    fields: Mapping[str, Any]
    admit: Callable[[Mapping[str, Any]], str | None] | None = None

    def __post_init__(self):
        object.__setattr__(self, 'provenance', freeze(self.provenance))
        object.__setattr__(self, 'fields', freeze(self.fields))


@dataclass(frozen=True)
class ContributionSnapshot:
    """Single frozen admission authority; serialization preserves its digest."""
    document: Mapping[str, Any]
    digest: str

    def __post_init__(self):
        if not isinstance(self.document, Mapping):
            raise ValueError('H3 contribution snapshot document must be a mapping')
        frozen = freeze(self.document)
        encoded = json.dumps(thaw(frozen), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest() != self.digest or type(frozen.get('api')) is not int or frozen['api'] != API_VERSION:
            raise ValueError('H3 contribution snapshot digest or API mismatch')
        object.__setattr__(self, 'document', frozen)

    def as_dict(self) -> dict[str, Any]:
        return thaw(self.document)

    @classmethod
    def restore(cls, document: Mapping[str, Any], digest: str) -> 'ContributionSnapshot':
        return cls(document, digest)

    @property
    def capabilities(self) -> Mapping[str, Any]:
        return self.document['capabilities']


def surfaces_overlap(first: str, second: str) -> bool:
    """weights:* is a conservative declaration, not an actual Patcher key."""
    return first == second or (
        first.startswith('weights:') and second.startswith('weights:')
        and (first == 'weights:*' or second == 'weights:*'))


def _deny_schema_retrieval(uri: str) -> Any:
    raise NoSuchResource(ref=uri)


_LOCAL_SCHEMA_REGISTRY = Registry(retrieve=_deny_schema_retrieval)


def _local_schema(value: Any, owner: str) -> None:
    """A manifest must never cause admission to retrieve an external schema."""
    if isinstance(value, Mapping):
        for keyword in ('$ref', '$dynamicRef', '$recursiveRef', '$schema', '$id'):
            if keyword in value and (not isinstance(value[keyword], str) or not value[keyword].startswith('#')):
                raise ValueError(f'{owner}: parameter schema references must stay inside the manifest')
        for child in value.values():
            _local_schema(child, owner)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _local_schema(child, owner)


def _refuse(first: str, second: str, reason: str) -> None:
    raise ValueError(f'{first} and {second}: {reason}; remove one contribution or change the request.')


def _cost(value: Any, steps: int, owner: str) -> tuple[float, ...]:
    values = list(value) if isinstance(value, (tuple, list)) else [value] * steps
    if len(values) != steps or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f'{owner}: cost must be nonnegative evaluations per step, with one value per declared step')
    return tuple(values)


def validate_pair_provenance(rows: Mapping[str, Any]) -> None:
    """Named model failures require observations; native API limits are rules."""
    for kind, row in rows.items():
        pairs = [*row.get('conflicts', ()), *row.get('control_rules', {}).values()]
        for pair in pairs:
            if not isinstance(pair, Mapping):
                raise ValueError(f'{kind}: refusal pair must be an object')
            labels = pair.get('features')
            if (not isinstance(labels, (list, tuple)) or len(labels) != 2
                    or any(not isinstance(label, str) or not label.strip() or label != label.strip()
                           or not label.isprintable() for label in labels)
                    or len(set(labels)) != 2):
                raise ValueError(f'{kind}: conflict features must be exactly two distinct nonempty literal labels')
            if any(not isinstance(pair.get(field), str) or not pair[field].strip() for field in ('reason', 'fix')):
                raise ValueError(f'{kind}: conflict reason and fix must be nonempty strings')
            classification = pair.get('pair_kind')
            if classification not in ('model_failure', 'arrangement_limit', 'capability_limit', 'request_validation'):
                raise ValueError(f'{kind}: refusal pair needs an explicit provenance kind')
            if classification == 'model_failure':
                evidence = pair.get('evidence', {})
                try:
                    if not isinstance(evidence.get('run_reference'), str) or not evidence['run_reference'].strip():
                        raise ValueError('missing run')
                    date.fromisoformat(evidence['date'])
                except (AttributeError, KeyError, TypeError, ValueError):
                    raise ValueError(f'{kind}: model_failure pair requires observed evidence with run_reference and date') from None


SOCKET_OUTPUTS = {'model': 'MODEL', 'conditioning': 'CONDITIONING', 'guider': 'GUIDER',
                  'sampler_wrap': 'SAMPLER', 'loop': 'LATENT'}
SOCKET_INPUTS = {'model': {'model'}, 'conditioning': {'conditioning'},
                 'guider': {'model', 'conditioning'}, 'sampler_wrap': {'sampler'},
                 'loop': {'guider', 'sampler', 'latent', 'sigmas', 'noise'}}
COMPILER_PORTS = {'model': 'MODEL', 'conditioning': 'CONDITIONING', 'guider': 'GUIDER',
                  'sampler': 'SAMPLER', 'latent': 'LATENT', 'sigmas': 'SIGMAS', 'noise': 'NOISE', 'length': 'INT'}


def validate_socket_data(value: Any, label: str) -> None:
    """Socket declarations and converted values never carry local locators."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in {'path', 'local_path', 'bundle', 'manifest_path', 'workflow_path', 'scratch_dir'}:
                raise ValueError(f'{label}: socket data cannot contain local locator key {key}')
            validate_socket_data(child, f'{label}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            validate_socket_data(child, f'{label}[{index}]')


def validate_socket_value(value: Any, wire: str, label: str) -> None:
    """Literal inputs have scalar wire types; graph handles come from H3."""
    valid = ((wire == 'INT' and type(value) is int)
             or (wire == 'FLOAT' and type(value) in (int, float) and math.isfinite(value))
             or (wire == 'STRING' and isinstance(value, str))
             or (wire == 'BOOLEAN' and type(value) is bool))
    if not valid:
        raise ValueError(f'{label}: literal value does not match {wire}; graph handles require a compiler source')


def validate_lowering_records(owner: str, fields: Mapping[str, Any]) -> None:
    """Reconcile data-only node calls with the provider's pinned typed surface."""
    validate_socket_data(fields.get('lowerings', ()), owner)
    validate_socket_data(fields.get('mask_claims', ()), owner)
    ports = fields.get('ports', {})
    native_types = {'GRAPH', 'IMAGE', 'AUDIO', 'LATENT', 'CURVE', 'DATA', 'CONDITIONING',
                    'CONDITIONING[]', 'MODEL', 'GUIDER', 'SAMPLER', 'SIGMAS', 'NOISE',
                    'INT', 'FLOAT', 'STRING', 'BOOLEAN', 'MASK'}
    asset_ports = {port for lowering in fields.get('lowerings', ()) for port, spec in lowering['inputs'].items()
                   if 'admitted_asset' in spec and spec['expected_type'] == ports.get(port)}
    if any(wire not in native_types and port not in asset_ports for port, wire in ports.items()):
        raise ValueError(f'{owner}: custom port type requires a declared typed asset loader')
    parameters = fields.get('parameters_schema', {}).get('properties', {})
    identities = {(row['repository'], row['commit'], name)
                  for row in fields.get('nodes', ()) for name in row['classes']}
    ids, exclusive = set(), set()
    for row in fields.get('lowerings', ()):
        name, socket, identity = row['id'], row['socket'], row['node']
        label = f'{owner}.{name}'
        if name in ids:
            raise ValueError(f'{label}: duplicate lowering id')
        ids.add(name)
        if socket not in fields['sockets']:
            raise ValueError(f'{label}: lowering uses an undeclared socket {socket}')
        if socket in EXCLUSIVE_SOCKETS:
            if socket in exclusive:
                raise ValueError(f'{label}: two {socket} lowerings in one pass')
            exclusive.add(socket)
        if (identity['repository'], identity['commit'], identity['class']) not in identities:
            raise ValueError(f'{label}: lowering node is absent from the pinned node inventory')
        if (identity['class'] in {'MiniMaxH3SetAVNoiseMask', 'SetLatentNoiseMask', 'H3V2VGranularFractionalDenoise'}
                or 'noise_mask' in row['inputs'] or 'noise_mask' in row['outputs']):
            raise ValueError(f'{label}: undeclared noise_mask write; use H3 mask_claims')
        if any(port not in ports for port in (*row['inputs'], *row['outputs'])):
            raise ValueError(f'{label}: every input and output needs a declared port type')
        if any(port.startswith('_') or port == 'pass_raw' for port in row['inputs']):
            raise ValueError(f'{label}: lowering inputs cannot set graph construction controls')
        if row['output'] not in row['outputs'] or ports[row['output']] != SOCKET_OUTPUTS[socket]:
            raise ValueError(f'{label}: selected output does not match the {socket} socket')
        supplied = set()
        for port, binding in row['inputs'].items():
            if 'source' in binding:
                source = binding['source']
                supplied.add(source)
                if ports[port] != COMPILER_PORTS[source]:
                    raise ValueError(f'{label}.{port}: compiler source {source} has a different wire type')
            elif 'admitted_asset' in binding or 'audio_occurrence' in binding:
                parameter = binding.get('admitted_asset', binding.get('audio_occurrence'))
                if parameter not in parameters or socket != 'model':
                    raise ValueError(f'{label}.{port}: asset input requires a declared model socket parameter')
                if 'admitted_asset' in binding:
                    loader = binding['loader']
                    if (loader['repository'], loader['commit'], loader['class']) not in identities:
                        raise ValueError(f'{label}.{port}: asset loader is absent from the pinned node inventory')
                    if (binding['expected_type'] != ports[port] or ports[port] in ('INT', 'FLOAT', 'BOOLEAN', 'STRING')
                            or loader['input'].startswith('_') or loader['input'] == 'pass_raw'):
                        raise ValueError(f'{label}.{port}: asset loader requires a matching typed port')
                elif ports[port] != 'AUDIO':
                    raise ValueError(f'{label}.{port}: audio occurrence requires an AUDIO port')
            elif 'parameter' in binding and binding['parameter'] not in parameters:
                raise ValueError(f'{label}.{port}: parameter is not declared in parameters_schema.properties')
            elif 'value' in binding:
                validate_socket_value(binding['value'], ports[port], f'{label}.{port}')
            elif 'projection' in binding:
                admit_projection_binding(f'{label}.{port}', binding)
                mismatched_projection_port(f'{label}.{port}', binding['projection'], ports[port])
        if (not SOCKET_INPUTS[socket].issubset(supplied)
                or supplied - SOCKET_INPUTS[socket] - ({'length'} if socket == 'loop' else set())):
            raise ValueError(f'{label}: {socket} requires exactly compiler inputs {sorted(SOCKET_INPUTS[socket])}')
        if socket == 'model':
            if row.get('anchor') not in ('loaded', 'after_adapters', 'after_shift', 'before_sample'):
                raise ValueError(f'{label}: model lowering requires a published anchor')
        elif 'anchor' in row:
            raise ValueError(f'{label}: only model lowerings select an anchor')
        if socket == 'conditioning':
            if row.get('stage') not in ('per_branch', 'post_join'):
                raise ValueError(f'{label}: conditioning lowering requires a branch stage')
            if 'branch' in row and row['stage'] != 'per_branch':
                raise ValueError(f'{label}: a branch selector requires per_branch conditioning')
        elif 'stage' in row or 'branch' in row:
            raise ValueError(f'{label}: only conditioning lowerings select a branch stage')
    for claim in fields.get('mask_claims', ()):
        clock = fields.get('clocks', {}).get(claim['during'], {})
        if (claim['during'] not in parameters or clock.get('clock') != 'mask_time'
                or clock.get('space', 'frames') != 'frames'):
            raise ValueError(f'{owner}: mask claim requires a declared mask_time parameter in frames')
        if isinstance(claim['strength'], str) and claim['strength'] not in parameters:
            raise ValueError(f'{owner}: mask strength parameter is not declared')


def resolve_provider_parameters(owner: str, fields: Mapping[str, Any], supplied: Any) -> Any:
    """Resolve top-level defaults and validate the effective, detached object."""
    parameters = thaw(freeze(supplied))
    schema = thaw(fields.get('parameters_schema', {}))
    if isinstance(parameters, dict):
        for name, property_schema in schema.get('properties', {}).items():
            if name not in parameters and isinstance(property_schema, Mapping) and 'default' in property_schema:
                parameters[name] = thaw(freeze(property_schema['default']))
    try:
        jsonschema.Draft202012Validator(schema, registry=_LOCAL_SCHEMA_REGISTRY).validate(parameters)
    except jsonschema.ValidationError as exc:
        _refuse(owner, 'job parameters', exc.message)
    except Unresolvable as exc:
        _refuse(owner, 'job parameters', f'parameter schema reference cannot be resolved inside the manifest: {exc}')
    return parameters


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
    """
    facts = freeze(job_facts or {})
    steps = facts.get('steps', 1)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('job.steps must be a positive integer')
    rows = thaw(freeze(limits))
    schema = json.loads((Path(__file__).resolve().parents[1] / 'extensions/points/provider.schema.json').read_text())
    inventory: dict[str, ProviderContribution] = {
        f'steerable_motion.{kind.lower()}': ProviderContribution(f'steerable_motion.{kind.lower()}', API_VERSION,
            {'pack': 'steerable_motion', 'version': '1', 'digest': hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()},
            {'sockets': [], 'footprint': {'writes': [], 'requirements': [], 'refuses': [], 'cost': 0},
             'capabilities': {kind: row},
             **({'models': native_models, 'runtime': native_runtime or {}, 'host_lock_identity': native_host_lock_identity or {}, 'workflow_sources': native_workflow_sources or {}} if kind == 'settings' else {})})
        for kind, row in rows.items()
    }
    kinds: dict[str, str] = {k: f'steerable_motion.{k.lower()}' for k in rows}
    seen = set(inventory)
    for provider in sorted(providers, key=lambda value: value.id):
        if provider.id in seen:
            _refuse(provider.id, provider.id, 'duplicate contribution id')
        seen.add(provider.id)
    for p in sorted(providers, key=lambda p: p.id):
        if not QUALIFIED.fullmatch(p.id):
            raise ValueError(f'{p.id}: expected a qualified provider id')
        if p.id in inventory or p.id in kinds.values():
            _refuse(p.id, p.id, 'duplicate contribution id')
        if type(p.api) is not int or p.api != API_VERSION:
            raise ValueError(f'{p.id}: unsupported H3 contribution API {p.api}; use {API_VERSION}')
        provenance = p.provenance
        if (not isinstance(provenance, Mapping)
                or provenance.get('pack') != p.id.split('.', 1)[0]
                or not isinstance(provenance.get('version'), str) or not provenance['version'].strip()
                or not isinstance(provenance.get('digest'), str)
                or re.fullmatch(r'(?:[0-9a-f]{12}|[0-9a-f]{64})', provenance['digest']) is None):
            raise ValueError(f'{p.id}: provenance must match its pack and carry a string version and SHA256 digest (registry 12 hex or full 64 hex)')
        try:
            jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(thaw(p.fields))
            _local_schema(p.fields['parameters_schema'], p.id)
            jsonschema.Draft202012Validator.check_schema(thaw(p.fields['parameters_schema']))
        except (jsonschema.ValidationError, jsonschema.SchemaError) as exc:
            location = '.'.join(str(part) for part in exc.path)
            raise ValueError(f'{p.id}: invalid H3 contribution at {location}: {exc.message}') from None
        validate_provider_occurrences(p.id, thaw(p.fields))
        sockets = p.fields.get('sockets', ())
        if len(set(sockets)) != len(sockets) or any(s not in SOCKETS for s in sockets):
            raise ValueError(f'{p.id}: invalid sockets')
        validate_lowering_records(p.id, p.fields)
        for action in p.fields.get('actions', ()):
            if action.split('.', 1)[0] != p.provenance['pack']:
                _refuse(p.id, action, 'preprocessing action must belong to its provider pack')
            if action not in admitted_actions:
                _refuse(p.id, action, 'preprocessing action is absent or unadmitted')
        for kind, row in p.fields.get('capabilities', {}).items():
            if not QUALIFIED.fullmatch(kind):
                raise ValueError(f'{p.id}: capability {kind} must be qualified')
            if kind in kinds:
                _refuse(p.id, kinds[kind], f'duplicate capability {kind}')
            kinds[kind] = p.id
            rows[kind] = thaw(row)
        inventory[p.id] = p
    validate_pair_provenance(rows)
    requested = set(selected)
    for kind in used_kinds:
        if kind not in rows:
            _refuse(kind, 'provider inventory', 'capability is absent')
        if rows[kind].get('status') == 'unavailable':
            _refuse(kind, 'job', 'capability is unavailable')
        requested.add(kinds[kind])
    for identifier in sorted(requested):
        if identifier not in inventory:
            _refuse(identifier, 'provider inventory', 'provider is absent')
    active = [inventory[i] for i in sorted(requested)]
    writes: dict[str, list[tuple[str, str, str, str]]] = {}
    sockets_used: dict[str, str] = {}
    requirements: set[str] = set()
    total = [0.0] * steps
    effective = {}
    features = (set(facts.get('features', ())) | requested | set(used_kinds)
                | {f'kind={kind}' for kind in used_kinds})
    external_ids = {provider.id for provider in providers}
    for kind in sorted(set(used_kinds)):
        if kinds[kind] not in external_ids:
            continue  # Native validation retains its existing order and messages.
        for pair in sorted(rows[kind].get('conflicts', ()), key=lambda item: (tuple(sorted(item['features'])),
                json.dumps({**thaw(item), 'features': sorted(item['features'])}, sort_keys=True))):
            first, second = sorted(pair['features'])
            if first in features and second in features:
                raise ValueError(f"{first} and {second}: {pair['reason']}; {pair['fix']}")
    for p in active:
        f = p.fields
        for dependency in f.get('dependencies', ()):
            if dependency not in requested:
                _refuse(p.id, dependency, 'required contribution is absent')
        for socket in f.get('sockets', ()):
            if socket in EXCLUSIVE_SOCKETS:
                if socket in sockets_used:
                    _refuse(p.id, sockets_used[socket], f'two {socket} writers in one pass')
                sockets_used[socket] = p.id
        contexts = [(p.id, f.get('footprint'))]
        contexts.extend((kind, rows[kind].get('footprint')) for kind in sorted(set(used_kinds)) if kinds[kind] == p.id)
        provider_cost = [0.0] * steps
        owned_writes = set()
        owned_requirements, owned_refusals, hooks, classes = set(), set(), set(), set()
        self_clocking = False
        aggregate_limits = []
        for origin, footprint in contexts:
            if not isinstance(footprint, Mapping):
                raise ValueError(f'{origin}: footprint required')
            for banned in ('module_patches', 'class_patches', 'outside_scratch', 'http_dependency', 'environment_reads', 'user_folder_reads', 'noise_mask'):
                if footprint.get(banned):
                    _refuse(origin, banned, 'H3 forbids this patch or dependency')
            for feature in footprint.get('refuses', ()):
                if feature in features:
                    _refuse(origin, feature, 'declared footprint refusal')
                owned_refusals.add(feature)
            for requirement in footprint.get('requirements', ()):
                if requirement not in available_requirements:
                    _refuse(origin, requirement, 'requirement is missing')
                requirements.add(requirement)
                owned_requirements.add(requirement)
            for write in footprint.get('writes', ()):
                surface, mode, scope = write['surface'], write['mode'], write.get('scope', 'global')
                if not SURFACE.fullmatch(surface) or mode not in ('exclusive', 'additive', 'chain', 'single'):
                    raise ValueError(f'{origin}: invalid footprint write {surface}')
                if scope != 'global' and scope not in {branch['id'] for branch in facts.get('branches', ())}:
                    _refuse(origin, scope, 'footprint branch is absent from the job')
                identity = (surface, mode, scope)
                if identity in owned_writes:
                    continue
                for other_surface, claims in writes.items():
                    if not surfaces_overlap(surface, other_surface):
                        continue
                    for owner, other_origin, other_mode, other_scope in claims:
                        if owner == p.id:
                            continue
                        if (scope == 'global' or other_scope == 'global' or scope == other_scope) and (mode != other_mode or mode in ('exclusive', 'single')):
                            _refuse(p.id, owner, f'{origin} and {other_origin} have incompatible writes to {surface} and {other_surface}')
                writes.setdefault(surface, []).append((p.id, origin, mode, scope))
                owned_writes.add(identity)
            cost = _cost(footprint.get('cost', 0), steps, origin)
            own_limit = footprint.get('cost_limit')
            if own_limit is not None and any(a > b for a, b in zip(cost, _cost(own_limit, steps, origin))):
                _refuse(origin, f'{origin}.footprint.cost_limit', 'evaluations per step exceed footprint cost limit')
            if footprint.get('aggregate_cost_limit') is not None:
                aggregate_limits.append((origin, _cost(footprint['aggregate_cost_limit'], steps, origin)))
            provider_cost = [a + b for a, b in zip(provider_cost, cost)]
            hooks.update(footprint.get('runtime_hooks', ()))
            classes.update(footprint.get('node_classes', ()))
            self_clocking = self_clocking or footprint.get('self_clocking', False)
        for origin, ceiling in aggregate_limits:
            if any(a > b for a, b in zip(provider_cost, ceiling)):
                _refuse(p.id, f'{origin}.footprint.aggregate_cost_limit', 'evaluations per step exceed aggregate cost limit')
        resolve_provider_parameters(p.id, f, facts.get('parameters', {}).get(p.id, {}))
        if f.get('admit') and p.admit is None:
            _refuse(p.id, f['admit'], 'host has not resolved declared admit function')
        if p.admit is not None:
            reason = p.admit(facts)
            if reason is not None:
                _refuse(p.id, 'job', f'admit refused: {reason}')
        total = [a + b for a, b in zip(total, provider_cost)]
        effective[p.id] = {'writes': [{'surface': surface, 'mode': mode, 'scope': scope}
                                     for surface, mode, scope in sorted(owned_writes)],
                           'requirements': sorted(owned_requirements), 'refuses': sorted(owned_refusals),
                           'cost': provider_cost, 'runtime_hooks': sorted(hooks),
                           'node_classes': sorted(classes), 'self_clocking': self_clocking}
    # Native node rows retain pins and conditions, rather than conflating discovery
    # with requirements of an actual emitted graph.
    nodes = [thaw(node) for p in active for node in p.fields.get('nodes', ())]
    if any(p.fields.get('mask_claims') for p in active) and 'masked_edit' not in requirement_conditions:
        # Source-free claims need H3's paired writer; a masked-edit request
        # restricts its existing pre-writer wires and keeps their native pins.
        nodes.extend(thaw(row) for row in limits['edit']['node_requirements']
                     if row.get('when') == 'masked_edit_audio_mask')
    for kind in sorted(set(used_kinds) | set(limits)):
        for requirement in rows[kind].get('node_requirements', ()):
            condition = requirement.get('when')
            # Native graph conditions also cover implicit lowering, such as a
            # placed still with no authored edit grants. External capabilities
            # remain used-only; an unused provider contributes no requirements.
            selected_requirement = (condition in requirement_conditions if condition is not None
                                    else kind in used_kinds)
            if selected_requirement and requirement not in nodes:
                nodes.append(requirement)
    if libraries:
        library_schema = json.loads((Path(__file__).resolve().parents[1] / 'extensions/points/library.schema.json').read_text())
        validator = jsonschema.Draft202012Validator(library_schema)
        for library in libraries:
            try:
                validator.validate(thaw(library['fields']))
            except jsonschema.ValidationError as exc:
                raise ValueError(f"{library['id']}: invalid library metadata: {exc.message}") from None
    providers_document = [{'id': p.id, 'api': p.api, 'provenance': p.provenance, 'fields': p.fields}
                          for p in sorted(inventory.values(), key=lambda p: p.id)]
    operations = operation_index({'providers': providers_document, 'capabilities': rows})
    document = freeze({'api': API_VERSION, 'capabilities': rows, 'operations': operations,
        **({'libraries': sorted(libraries, key=lambda row: row['id'])} if libraries else {}),
        'providers': providers_document,
        'selected': sorted(requested), 'used_kinds': sorted(set(used_kinds)),
        'job_facts': facts, 'requirement_conditions': sorted(set(requirement_conditions)),
        'requirements': sorted(requirements), 'node_requirements': sorted(nodes, key=lambda r: json.dumps(r, sort_keys=True)),
        'model_requirements': [model for p in active for model in p.fields.get('models', ())],
        'cost': total, 'footprints': effective, 'combination_status': 'untested'})
    encoded = json.dumps(thaw(document), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return ContributionSnapshot(document, hashlib.sha256(encoded).hexdigest())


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
    # Projected action results, keyed by '<provider id>.<lowering id>.<port>'.
    projections: Mapping[str, Any] | None = None

    def __post_init__(self):
        for name in ('contributions', 'selected', 'used_kinds', 'available_requirements', 'admitted_actions'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, 'parameters', freeze(self.parameters or {}))
        object.__setattr__(self, 'libraries', tuple(freeze(row) for row in self.libraries))
        object.__setattr__(self, 'projections', freeze(self.projections or {}))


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
    prefix = (len(video) == 1 and video[0].get('modality') == 'video'
              and video[0]['interval'][0] == 0 and video[0]['interval'][1] < job['canvas']['frames'])
    continuation = prefix and not video_grants
    from h3.generation import _is_bridge_job
    bridge = _is_bridge_job(job)
    regional = any(not (row.get('region') or {}).get('full_frame') for row in video_grants)
    source_latent = bool(video and (not job['model'].get('adapters') or regional or audio_grants)) and not continuation and not bridge
    captured = continuation and any(row.get('id') == 'captured-continuation' for row in job.get('passes', ()))
    conditions = (['captured_continuation'] if captured else ['continuation']) if continuation else ['generated_builder']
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
    features = [f'kind={kind}' for kind in kinds]
    if continuation:
        features.append('continuation=true')
    return ({'steps': job['sampling']['steps'], 'features': features,
             'canvas': job['canvas'], 'passes': job.get('passes', []), 'branches': job.get('branches', []),
             'sampling': job['sampling'], 'model': job['model']}, kinds, conditions)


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


def _content_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _projection_source(label, projection, job, occurrences):
    """The source a projection reads now: the followed occurrence's media, or its pin."""
    if 'pinned' in projection:
        return {'pinned': projection['pinned'], 'source_digest': projection['pinned']}
    follow = projection['follow']
    rows = {row['occurrence']: row for row in (*job['conditioning'], *job['placed'], *job.get('guides', ()))}
    matches = [row for row in occurrences if row['occurrence'] in rows
               and follow in (row['occurrence'], rows[row['occurrence']].get('id'))]
    if not matches or len(matches) == 1 and not matches[0]['sha256']:
        refuse('unresolved_followed_occurrence', f'{label}: no verified media occurrence of this job is {follow!r}',
               'follow an occurrence the request carries, or pin the source digest')
    if len(matches) > 1:
        refuse('ambiguous_followed_occurrence',
               f'{label}: {follow!r} names {len(matches)} media occurrences of this job',
               'give each media occurrence a distinct id')
    return {'follow': follow, 'occurrence': matches[0]['occurrence'], 'source_digest': matches[0]['sha256']}


def _projection_receipt(label, wire, projection, result, job, occurrences):
    """Resolve one projection to its sealed value, or to typed asset bytes.

    ``projection_key`` identifies what was projected and what came out; the
    action-result ``handle`` is kept beside it as a reference only.
    """
    if (not isinstance(result, Mapping) or set(result) != PROJECTION_RESULT_FIELDS
            or not isinstance(result['handle'], str) or not result['handle'].strip()):
        refuse('missing_projection_result',
               f'{label}: needs a projected result holding {sorted(PROJECTION_RESULT_FIELDS)}',
               'run the projection action for this port and supply its result')
    if (result['signal'], result['preset']) != (projection['signal'], projection['preset']):
        refuse('mismatched_projection_result',
               f"{label}: the result projects {result['signal']!r} with {result['preset']!r}, "
               f"not {projection['signal']!r} with {projection['preset']!r}",
               'project the bound signal with the bound preset')
    source = _projection_source(label, projection, job, occurrences)
    if result['source_digest'] != source['source_digest']:
        refuse('changed_projection_source',
               f"{label}: the result was projected from source {result['source_digest']!r}, "
               f"not {source['source_digest']!r}",
               'project the signal again from the bound source')
    value = thaw(result['value'])
    validate_socket_data(value, label)
    receipt = {'kind': 'projection', 'binding_type': wire, 'signal': projection['signal'],
               'preset': projection['preset'], 'output': projection['output'], **source}
    payload = None
    if projection['output'] == 'asset':
        if not isinstance(value, (dict, list)):
            refuse('mismatched_projection_result', f'{label}: a typed {wire} asset is structured data',
                   "supply the asset's JSON object or array")
        payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        receipt.update(asset_type=projection['asset_type'], sha256=hashlib.sha256(payload).hexdigest(),
                       size=len(payload))
    else:
        validate_socket_value(value, wire, label)
        receipt['value'] = value
    receipt['projection_key'] = _content_digest(receipt)
    receipt['handle'] = result['handle']
    return receipt, payload


def _selected_bindings(snapshot, inputs, job, occurrences, assets):
    records = {}
    members = {}
    projections = {}
    selected = [p for p in inputs.contributions if p.id in snapshot.document['selected']]
    for provider in selected:
        parameters = resolve_provider_parameters(provider.id, provider.fields, inputs.parameters.get(provider.id, {}))
        for row in provider.fields.get('lowerings', ()):
            for port, spec in row['inputs'].items():
                if 'projection' in spec:
                    binding = _binding_key(provider.id, row['id'], port)
                    address = f"{provider.id}.{row['id']}.{port}"
                    receipt, payload = _projection_receipt(address, provider.fields['ports'][port],
                        spec['projection'], inputs.projections.get(address), job, occurrences)
                    projections[binding] = {**receipt, 'binding': binding}
                    if payload is not None:
                        records[binding] = projections[binding]
                        members[binding] = payload
                    continue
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
    return records, members, projections


def _prepare_members(records, members, out_dir, prepared_files):
    if not members:
        return
    if prepared_files is None:
        raise ValueError('selected library or projection asset requires managed preparation storage')
    if members.keys() & {row['asset'] for row in prepared_files}:
        raise ValueError('selected typed binding collides with an existing prepared asset')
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
            if receipt['kind'] in ('library', 'projection'):
                if any(row[k] != receipt[k] for k in ('sha256', 'size')):
                    raise ValueError('typed member differs from the sealed bytes')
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
        _prepare_members(inputs.snapshot.document['asset_bindings'], inputs.members,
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
    records, members, projections = _selected_bindings(snapshot, inputs, job, occurrence_bindings, prepared_assets)
    _prepare_members(records, members, out_dir, prepared_files)
    if not records and not projections:
        return snapshot
    document = snapshot.as_dict()
    if records:
        document['asset_bindings'] = thaw(freeze(records))
    if projections:
        document.update(projections=thaw(freeze(projections)), execution_identity=execution_identity(job))
    encoded = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return ContributionSnapshot(document, hashlib.sha256(encoded).hexdigest())


def execution_identity(job: Mapping[str, Any]) -> dict[str, Any]:
    """The resolved seed and mask digest of one execution; a replay reuses both."""
    masks = [{key: grant.get(key) for key in ('id', 'occurrence', 'stream', 'action', 'interval', 'channels',
                                              'region', 'region_sha256', 'strength', 'seed')}
             for grant in job['grants']]
    return {'seed': job['sampling']['seed'], 'mask_digest': _content_digest(thaw(freeze(masks)))}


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
    recorded = snapshot.document.get('execution_identity')
    if recorded is not None and thaw(recorded) != execution_identity(job):
        raise ValueError('resolved seed or mask digest differs from the recorded execution identity; '
                         'a replay never adds a refinement pass, so prepare and approve a new request')


def selected_provider_metadata(snapshot: ContributionSnapshot) -> list[dict[str, Any]]:
    """Detached JSON provenance projection shared by compilation and job views."""
    document = snapshot.as_dict()
    return [dict(id=row['id'], api=row['api'], provenance=row['provenance'])
            for row in document['providers'] if row['id'] in document['selected']]
