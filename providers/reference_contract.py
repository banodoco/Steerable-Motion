"""Provider-neutral occurrence contract for per-reference controls.

The host publishes one operation per control family over the admitted
``steerable_motion.provider`` point. A provider advertises an operation by
qualified ``kind``, the components it can address and a per-reference JSON
Schema. The operation and version (not the provider name or a translated intent
label) establish equivalence, so two packs serve the same
``reference.strength@1`` contract with distinct kinds.

This module is data only: it imports neither Astrid nor provider code. It is the
public validator a next provider uses to declare its occurrence contract, and
the resolver a client uses to query, edit, preview and confirm one occurrence
against the compiler's ``tag_bindings`` projection. ``preflight`` and
``recheck_selection`` join PK-5's public caller contract onto that same
declared occurrence: the operation and version identify the call, a provider's
digest identifies its admitted contribution, and the selection revision binds
the query, the offered choices and the installed group. Keeping the join here is
what stops the original binding design, which could pass one provider's tests
while coupling clients to RAMP.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import jsonschema
from referencing import Registry
from referencing.exceptions import NoSuchResource

# The one published control operation. A strength provider and any replacement
# advertise this contract; only the qualified kind differs.
OPERATION = 'reference.strength'
OPERATION_VERSION = 1
PROTOCOL_VERSION = 1
HOST = 'steerable_motion'
ENTRY = 'h3'

# A shot occurrence carries one component per compiled port. ``soundtrack`` is
# the audio paired to a video reference, addressed independently of its video.
COMPONENTS = ('image', 'video', 'audio', 'soundtrack')

QUALIFIED = re.compile(r'^[a-z][a-z0-9_-]*\.[a-z][a-z0-9_-]*$')
IDENTITY = re.compile(r'^[0-9a-f]{12}$')
_OPERATION_NAME = re.compile(r'[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*')
_COMPONENT_NAME = re.compile(r'[a-z][a-z0-9_]*')

# PK-5's public preflight contract, joined onto the declared occurrence below.
# ``OK`` and ``CHOOSE`` are usable answers; ``NONE`` leaves stock generation
# usable without the effect; the rest are refusals that carry a remedy.
CAPABILITY_CONTRACT_VERSION = 1
OK = 'ok'
CHOOSE = 'choose'
NONE = 'none'
NOT_APPLICABLE = 'not_applicable'
UNAVAILABLE = 'unavailable'
INCOMPATIBLE = 'incompatible'
CONFLICT = 'conflict'
_QUERY_FIELDS = ('host', 'entry', 'operation', 'version', 'shot_occurrence', 'input_id',
                 'component', 'expected_revision')
_TEXT_FIELDS = _QUERY_FIELDS[4:]
_SELECTION_FIELDS = frozenset({'provider', 'digest', 'selection_revision'})

_DECLARATION_FIELDS = frozenset(
    {'operation', 'version', 'kind', 'components', 'schema', 'default', 'caption'})
_EDIT_FIELDS = frozenset(
    {'shot_occurrence', 'input_id', 'component', 'operation', 'version', 'provider',
     'selection_revision', 'value', 'expected_revision', 'request_id'})
# A job with declared branches encodes the same authored inputs once per branch,
# reusing local port names, so a placement then also names its branch.
_OPTIONAL_EDIT_FIELDS = frozenset({'branch'})


class ReferenceContractError(ValueError):
    """A refused discovery query, edit, preview or receipt."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest_of(value: Any) -> str:
    """Registry-style 12-hex identity for admitted implementation data."""
    return hashlib.sha256(_canonical(value)).hexdigest()[:12]


def _refuse(subject: Any, reason: str) -> None:
    raise ReferenceContractError(f'{subject}: {reason}')


def _document(snapshot: Any) -> Mapping[str, Any]:
    if hasattr(snapshot, 'as_dict'):
        snapshot = snapshot.as_dict()
    if not isinstance(snapshot, Mapping):
        _refuse('snapshot', 'must be a ContributionSnapshot or its document')
    return snapshot


def _no_retrieval(uri: str) -> Any:
    raise NoSuchResource(ref=uri)


_REGISTRY = Registry(retrieve=_no_retrieval)


def _plain(value: Any) -> Any:
    """Detach frozen or shared mappings into plain JSON data."""
    if isinstance(value, Mapping):
        return {key: _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _assert_local_schema(value: Any, owner: str) -> None:
    """A declaration must never make validation retrieve an external schema."""
    if isinstance(value, Mapping):
        for keyword in ('$ref', '$dynamicRef', '$recursiveRef', '$schema', '$id'):
            if keyword in value and (not isinstance(value[keyword], str) or not value[keyword].startswith('#')):
                _refuse(owner, 'occurrence schema references must stay inside the manifest')
        for child in value.values():
            _assert_local_schema(child, owner)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_local_schema(child, owner)


def validate_occurrence_declaration(owner: str, declaration: Any) -> dict[str, Any]:
    """Validate one provider occurrence declaration and return its normalized form.

    This is the public validator for the next provider: it is the single place
    that decides whether an operation declaration is well formed, owned by its
    pack and safely local.
    """
    if not isinstance(owner, str) or not QUALIFIED.fullmatch(owner):
        _refuse(str(owner), 'occurrence owner must be a qualified pack provider id')
    if not isinstance(declaration, Mapping):
        _refuse(owner, 'occurrence declaration must be an object')
    declaration = _plain(declaration)
    unknown = sorted(set(declaration) - _DECLARATION_FIELDS)
    if unknown:
        _refuse(owner, f'occurrence declaration has unknown fields {unknown}')
    missing = sorted(_DECLARATION_FIELDS - {'default', 'caption'} - set(declaration))
    if missing:
        _refuse(owner, f'occurrence declaration is missing {missing}')
    pack = owner.split('.', 1)[0]

    operation = declaration['operation']
    if not isinstance(operation, str) or not QUALIFIED.fullmatch(operation):
        _refuse(owner, 'operation must be a qualified name')

    version = declaration['version']
    if type(version) is not int or version < 1:
        _refuse(owner, 'version must be a positive integer')

    kind = declaration['kind']
    if (not isinstance(kind, str) or not QUALIFIED.fullmatch(kind)
            or kind.split('.', 1)[0] != pack):
        _refuse(owner, f'kind {kind!r} must be a qualified name owned by pack {pack}')

    components = declaration['components']
    if (not isinstance(components, (list, tuple)) or not components
            or len(set(components)) != len(components)
            or any(component not in COMPONENTS for component in components)):
        _refuse(owner, f'components must be a nonempty unique subset of {list(COMPONENTS)}')

    schema = declaration['schema']
    if not isinstance(schema, Mapping):
        _refuse(owner, 'occurrence schema must be an object')
    _assert_local_schema(schema, owner)
    try:
        jsonschema.Draft202012Validator.check_schema(json.loads(json.dumps(schema)))
    except jsonschema.SchemaError as exc:
        _refuse(owner, f'occurrence schema is not a valid JSON Schema: {exc.message}')

    result = {'operation': operation, 'version': version, 'kind': kind,
              'components': tuple(components), 'schema': json.loads(json.dumps(schema))}
    if 'default' in declaration:
        try:
            jsonschema.Draft202012Validator(result['schema'], registry=_REGISTRY).validate(
                declaration['default'])
        except jsonschema.ValidationError as exc:
            _refuse(owner, f'occurrence default does not match its schema: {exc.message}')
        result['default'] = _plain(declaration['default'])
    if 'caption' in declaration:
        if not isinstance(declaration['caption'], str) or not declaration['caption'].strip():
            _refuse(owner, 'caption must be a nonempty string')
        result['caption'] = declaration['caption']
    return result


def validate_provider_occurrences(owner: str, fields: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Validate every occurrence a provider declares; each must name its kind."""
    if not isinstance(fields, Mapping):
        _refuse(owner, 'provider fields must be an object')
    declared = fields.get('occurrences', ())
    if not isinstance(declared, (list, tuple)):
        _refuse(owner, 'occurrences must be an array')
    capabilities = fields.get('capabilities') or {}
    validated, seen = [], set()
    for declaration in declared:
        row = validate_occurrence_declaration(owner, declaration)
        identity = (row['operation'], row['version'])
        if identity in seen:
            _refuse(owner, f'duplicate occurrence {row["operation"]}@{row["version"]}')
        seen.add(identity)
        if row['kind'] not in capabilities:
            _refuse(owner, f'occurrence kind {row["kind"]} is not a declared capability')
        validated.append(row)
    return tuple(validated)


# The host owns the value contract of each operation it publishes. A provider
# declaration must match it: a lone declaration may not define the operation's
# schema or default for itself. Operations the host does not publish are
# admitted from their declarations, so a pack can add a distinct control, such
# as an image-only operation, without a host edit.
HOST_OPERATIONS = {
    f'{OPERATION}@{OPERATION_VERSION}': {
        'schema': {'type': 'number', 'minimum': 0, 'maximum': 1},
        'default': 1,
    },
}


def operation_index(document: Mapping[str, Any]) -> dict[str, Any]:
    """Frozen discovery index: ``operation@version`` -> equivalent provider choices.

    An operation the host publishes keeps the host's value contract: a provider
    declaration must match it rather than define its own, so a lone declaration
    cannot move the operation's schema or default. Every other operation is
    admitted from its declarations, and providers of one operation must publish
    the identical value schema; a disagreement is an equivalence failure, not a
    client choice. Unused providers are still indexed, so discovery is
    independent of selection.
    """
    document = _document(document)
    capabilities = document.get('capabilities', {})
    index: dict[str, Any] = {}
    for provider in document.get('providers', ()):
        identifier = provider['id']
        for declaration in provider['fields'].get('occurrences', ()):
            row = validate_occurrence_declaration(identifier, declaration)
            key = f"{row['operation']}@{row['version']}"
            published = HOST_OPERATIONS.get(key)
            if published is not None:
                if row['schema'] != published['schema']:
                    _refuse(identifier,
                            f'operation {key} declares a different value schema than the host publishes')
                if 'default' in row and row['default'] != published.get('default'):
                    _refuse(identifier,
                            f'operation {key} declares a different default than the host publishes')
                schema, default = published['schema'], published.get('default')
            else:
                schema, default = row['schema'], row.get('default')
            entry = index.setdefault(key, {'operation': row['operation'], 'version': row['version'],
                                           'schema': schema, 'choices': []})
            if entry['schema'] != schema:
                _refuse(identifier, f'operation {key} declares a different value schema than another provider')
            if default is not None:
                if entry.get('default', default) != default:
                    _refuse(identifier, f'operation {key} declares a different default than another provider')
                entry['default'] = default
            capability = capabilities.get(row['kind'])
            if not isinstance(capability, Mapping):
                _refuse(identifier, f'occurrence kind {row["kind"]} is not in the admitted snapshot')
            entry['choices'].append({'provider': row['kind'], 'owner': identifier,
                                     'components': list(row['components']),
                                     'digest': digest_of(_plain(capability))})
    for entry in index.values():
        entry['choices'].sort(key=lambda choice: choice['provider'])
    return index


def _operation_row(document: Mapping[str, Any], operation: str, version: Any) -> Mapping[str, Any]:
    """Return one advertised operation, whatever its family, or refuse."""
    row = (document.get('operations') or {}).get(f'{operation}@{version}')
    if row is None:
        _refuse(operation, f'{operation}@{version} is not advertised by any admitted provider')
    return row


def _shot_occurrence(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _refuse('shot_occurrence', 'is required')
    return value


def selection_revision(entry: Mapping[str, Any], shot_occurrence: str) -> str:
    """Identity of one offered selection: the shot and the admitted inventory.

    The inventory is every admitted choice of the operation with its implementation
    digest, not just the choices this component can use, so an added, removed or
    changed implementation moves the revision. ``apply_edit`` recomputes it from the
    current snapshot; a submitted value is only ever compared, never trusted.
    """
    return digest_of({'operation': entry['operation'], 'version': entry['version'],
                      'shot_occurrence': shot_occurrence,
                      'inventory': entry['choices']})


def discover(snapshot: Any, query: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the offered implementations for one shot occurrence and component."""
    document = _document(snapshot)
    if not isinstance(query, Mapping):
        _refuse('query', 'must be an object')
    if (query.get('host'), query.get('entry')) != (HOST, ENTRY):
        _refuse(f"{query.get('host')}.{query.get('entry')}", f'unknown public entry; use {HOST}.{ENTRY}')
    entry = _operation_row(document, query.get('operation'), query.get('version'))
    component = query.get('component')
    if component not in COMPONENTS:
        _refuse(component, f'unknown component; use one of {list(COMPONENTS)}')
    input_id = query.get('input_id')
    if not isinstance(input_id, str) or not input_id.strip():
        _refuse('query', 'input_id is required')
    choices = [choice for choice in entry['choices'] if component in choice['components']]
    if not choices:
        _refuse(entry['operation'], f'no admitted provider addresses the {component} component')
    shot = _shot_occurrence(query.get('shot_occurrence'))
    result = {'protocol': PROTOCOL_VERSION, 'status': 'choose', 'operation': entry['operation'],
              'version': entry['version'], 'component': component,
              'choices': [choice['provider'] for choice in choices],
              'selection_revision': selection_revision(entry, shot),
              'schema': entry['schema']}
    if 'default' in entry:
        result['default'] = entry['default']
    return result


def _remedy(reason: str, fix: str) -> dict[str, str]:
    return {'reason': reason, 'fix': fix}


def parse_query(value: Any) -> dict[str, Any]:
    """Validate one caller query and return it as the plain eight-field mapping.

    The same fields PK-5's public preflight accepts: unknown fields are refused,
    never ignored, and the text fields default to empty so a caller can ask a
    host-level question before it has a shot, an input or a component.
    """
    if not isinstance(value, Mapping):
        _refuse('query', 'must be an object')
    unknown = sorted(set(value) - set(_QUERY_FIELDS))
    if unknown:
        _refuse('query', f'unknown field {unknown[0]!r}')
    for name in ('host', 'entry'):
        if not isinstance(value.get(name), str) or not value[name]:
            _refuse('query', f'a query needs a {name}')
    operation, version = value.get('operation'), value.get('version')
    if not isinstance(operation, str) or not _OPERATION_NAME.fullmatch(operation):
        _refuse('query', 'a query needs a dotted machine-readable operation')
    if type(version) is not int or version < 1:
        _refuse('query', 'a query needs a positive integer operation version')
    parsed: dict[str, Any] = {'host': value['host'], 'entry': value['entry'],
                              'operation': operation, 'version': version}
    for name in _TEXT_FIELDS:
        text = value.get(name, '')
        if not isinstance(text, str):
            _refuse('query', f'{name} must be text')
        parsed[name] = text
    if parsed['component'] and not _COMPONENT_NAME.fullmatch(parsed['component']):
        _refuse('query', 'component must be a lowercase word')
    return {name: parsed[name] for name in _QUERY_FIELDS}


def _shot_problem(query: Mapping[str, Any], shot: Any) -> tuple[str, str, str] | None:
    """Applicability to the supplied shot context, decided before any choice is offered."""
    if shot is None:
        return None
    if not isinstance(shot, Mapping):
        _refuse('shot', 'a shot context must be an object')
    occurrence = shot.get('occurrence', '')
    if query['shot_occurrence'] and occurrence and str(occurrence) != query['shot_occurrence']:
        return (UNAVAILABLE, f"the shot context is {occurrence!r}, not {query['shot_occurrence']!r}",
                'reread the shot before asking about it')
    revision = str(shot.get('revision', ''))
    if query['expected_revision'] and revision and revision != query['expected_revision']:
        return (CONFLICT, f"the shot is at revision {revision}, not {query['expected_revision']}",
                'reread the shot and preview the operation again')
    if query['input_id']:
        carried = [item for item in shot.get('inputs') or ()
                   if isinstance(item, Mapping) and str(item.get('input_id', '')) == query['input_id']]
        if not carried:
            return (NOT_APPLICABLE, f"the shot has no input {query['input_id']!r}",
                    'name an input the shot carries, or author it before asking')
        components = sorted({str(item.get('component', '')) for item in carried})
        if query['component'] and query['component'] not in components:
            return (NOT_APPLICABLE,
                    f"input {query['input_id']!r} carries {components}, not {query['component']!r}",
                    'ask about a component the shot actually carries')
    return None


def _decline(answer: dict[str, Any], status: str, reason: str, fix: str) -> dict[str, Any]:
    answer['status'] = status
    answer['remedies'].append(_remedy(reason, fix))
    return answer


def _group_revision(value: Any) -> int:
    if type(value) is not int or value < 0:
        _refuse('group_revision', 'must be a nonnegative integer')
    return value


def selection_revision_of(query: Mapping[str, Any], choices: Sequence[Mapping[str, Any]],
                          group_revision: int) -> str:
    """Query- and group-bound identity of one preview.

    It folds in the whole query (so another input, component or shot revision
    previews again), each offered contribution's provider, api and digest (so a
    replaced implementation does), and the installed group's revision (so a
    moved group does). It is the formula PK-5's ``preflight`` hashes; the
    choice-set identity :func:`discover` returns is deliberately narrower.
    """
    return digest_of({'contract_version': CAPABILITY_CONTRACT_VERSION, 'query': dict(query),
                      'choices': [{'provider': row['provider'], 'api': row['api'], 'digest': row['digest']}
                                  for row in choices],
                      'revision': group_revision})


def preflight(snapshot: Any, query: Mapping[str, Any], *, shot: Mapping[str, Any] | None = None,
              group_revision: int = 0) -> dict[str, Any]:
    """Ask whether one optional operation applies to a shot and which providers can serve it.

    This is the pack host's answer to PK-5's public preflight. It reads only the
    admitted snapshot, so it imports no provider code and creates no job. A
    provider's identity is its declared kind; ``owner`` is the contribution
    that declared it and ``digest`` its admitted capability identity.
    ``group_revision`` is the installed group's revision, supplied by the host
    that holds the group.
    """
    document = _document(snapshot)
    parsed = parse_query(query)
    group_revision = _group_revision(group_revision)
    answer: dict[str, Any] = {
        'contract_version': CAPABILITY_CONTRACT_VERSION, 'status': UNAVAILABLE,
        'host': parsed['host'], 'entry': parsed['entry'], 'operation': parsed['operation'],
        'version': parsed['version'],
        'applicability': {'applicable': False, 'source': 'none', 'components': [], 'limits': []},
        'choices': [], 'limitations': [], 'remedies': [], 'schema': None, 'selection_revision': '',
        'shot': None if shot is None else _plain(shot)}
    if (parsed['host'], parsed['entry']) != (HOST, ENTRY):
        return _decline(answer, UNAVAILABLE, f"no public entry {parsed['host']}.{parsed['entry']}",
                        f'ask for {HOST}.{ENTRY}')
    rows = [row for row in (document.get('operations') or {}).values()
            if row['operation'] == parsed['operation']]
    if not rows:
        declared = ', '.join(sorted({row['operation'] for row in (document.get('operations') or {}).values()})) or 'none'
        return _decline(answer, UNAVAILABLE,
                        f"{HOST}.{ENTRY} does not expose {parsed['operation']!r}",
                        f'ask for one of: {declared}')
    row = next((item for item in rows if item['version'] == parsed['version']), None)
    if row is None:
        declared = ', '.join(f"v{item['version']}" for item in sorted(rows, key=lambda item: item['version']))
        return _decline(answer, INCOMPATIBLE,
                        f"{HOST}.{ENTRY} exposes {parsed['operation']} at {declared}, not v{parsed['version']}",
                        f"ask for {parsed['operation']} at one of: {declared}")
    answer['schema'] = _plain(row['schema'])
    if 'default' in row:
        answer['default'] = _plain(row['default'])
    answer['applicability'] = {'applicable': True, 'source': 'declared',
                               'components': list(COMPONENTS), 'limits': []}
    if parsed['component'] and parsed['component'] not in COMPONENTS:
        answer['applicability']['applicable'] = False
        return _decline(answer, NOT_APPLICABLE,
                        f"{parsed['operation']} v{parsed['version']} does not apply to {parsed['component']!r}",
                        f"use a component it covers: {', '.join(COMPONENTS)}")
    refusal = _shot_problem(parsed, shot)
    if refusal is not None:
        answer['applicability']['applicable'] = False
        return _decline(answer, *refusal)
    apis = {provider['id']: provider['api'] for provider in document.get('providers', ())}
    choices = [{'provider': choice['provider'], 'owner': choice['owner'], 'api': apis[choice['owner']],
                'digest': choice['digest'], 'components': list(choice['components'])}
               for choice in row['choices']
               if not parsed['component'] or parsed['component'] in choice['components']]
    choices.sort(key=lambda choice: choice['provider'])
    for other in sorted(rows, key=lambda item: item['version']):
        if other['version'] != parsed['version']:
            for choice in other['choices']:
                answer['limitations'].append(_remedy(
                    f"{choice['provider']} implements {parsed['operation']} at v{other['version']}, "
                    f"not v{parsed['version']}",
                    f"ask for a version {choice['provider']} declares, or update {choice['owner']}"))
    answer['choices'] = choices
    answer['status'] = NONE if not choices else (OK if len(choices) == 1 else CHOOSE)
    if not choices:
        scope = f"the {parsed['component']} component" if parsed['component'] else parsed['operation']
        answer['remedies'].append(_remedy(
            f"no admitted provider implements {parsed['operation']} v{parsed['version']} for {scope}",
            'generate without the effect: stock generation stays usable, and a provider can be '
            'installed and selected later'))
    answer['selection_revision'] = selection_revision_of(parsed, choices, group_revision)
    return answer


def selection_from_edit(edit: Mapping[str, Any], binding: Mapping[str, Any]) -> dict[str, Any]:
    """The selection an edit pins: its own query fields plus the saved binding's identity.

    ``edit`` is the :func:`apply_edit` input and ``binding`` the saved row's
    ``binding``. The host and entry are this host's own constants, so a client
    never supplies them.
    """
    if not isinstance(edit, Mapping) or not isinstance(binding, Mapping):
        _refuse('selection', 'an edit and its saved binding are required')
    return {'host': HOST, 'entry': ENTRY,
            **{name: edit[name] for name in _QUERY_FIELDS[2:] if name in edit},
            'provider': binding['provider'], 'digest': binding['digest'],
            'selection_revision': edit['selection_revision']}


def recheck_selection(snapshot: Any, selection: Mapping[str, Any], *, shot: Mapping[str, Any] | None = None,
                      group_revision: int = 0) -> dict[str, Any]:
    """Revalidate one preview or saved selection when it is submitted.

    Rechecks the entry, the selected provider, its contribution digest and the
    query- and group-bound revision. A selection that no longer matches is
    refused with a remedy and its intent kept: it is never changed, dropped or
    swapped for another provider. A request the host would no longer accept at
    all (a moved shot, an unknown input) is refused with the host's own status
    instead of being reported as a missing provider.
    """
    if not isinstance(selection, Mapping):
        _refuse('selection', 'must be an object')
    unknown = sorted(set(selection) - set(_QUERY_FIELDS) - _SELECTION_FIELDS)
    if unknown:
        _refuse('selection', f'unknown field {unknown[0]!r}')
    provider = selection.get('provider')
    if not isinstance(provider, str) or not provider:
        _refuse('selection', 'a selection needs the provider it selected')
    for name in ('digest', 'selection_revision'):
        if not isinstance(selection.get(name, ''), str):
            _refuse('selection', f'{name} must be text')
    digest, revision = selection.get('digest', ''), selection.get('selection_revision', '')
    parsed = parse_query({name: selection[name] for name in _QUERY_FIELDS if name in selection})
    answer = preflight(snapshot, parsed, shot=shot, group_revision=group_revision)
    intent = {'operation': parsed['operation'], 'version': parsed['version'],
              'provider': provider, 'digest': digest}
    current = answer['selection_revision']
    if answer['status'] not in (OK, CHOOSE, NONE):
        return {'status': answer['status'], 'intent': intent, 'revision': current,
                'limitations': answer['limitations'], 'remedies': answer['remedies']}
    choice = next((row for row in answer['choices'] if row['provider'] == provider), None)
    if choice is None:
        return {'status': UNAVAILABLE, 'intent': intent, 'revision': current,
                'limitations': answer['limitations'], 'remedies': [_remedy(
                    f"{provider} is not an admitted compatible provider for "
                    f"{parsed['operation']} v{parsed['version']}",
                    'restore the pinned provider, reselect a compatible one with a new preview, '
                    'or reset the effect')]}
    if revision != current:
        return {'status': CONFLICT, 'intent': intent, 'revision': current, 'remedies': [_remedy(
            'the selection was previewed against an older inventory, query or group',
            'preview the operation again before submitting')]}
    if digest and choice['digest'] != digest:
        return {'status': CONFLICT, 'intent': intent, 'revision': current, 'remedies': [_remedy(
            f'{provider} changed since the preview', 'preview the operation again before submitting')]}
    return {'status': OK, 'intent': intent, 'revision': current, 'choices': answer['choices'],
            'binding': {'operation': parsed['operation'], 'version': parsed['version'],
                        'provider': provider, 'digest': choice['digest']}}


def occurrence_index(tag_bindings: Sequence[Mapping[str, Any]]) -> dict[tuple[str, ...], dict[str, Any]]:
    """Join input identity and component to the compiler's verified port.

    The input is the compiler's ``tag_bindings`` projection, extended with the
    authored ``input_id`` and the resolved ``component``. A label, array index or
    media asset cannot identify a placement; only this join can.

    A job without declared branches keys ``(input_id, component)``. A job with
    declared branches puts the branch on every row and keys
    ``(branch, input_id, component)``: branches repeat media and local port
    names, so the input and component alone would merge distinct targets. Mixing
    branched and unbranched rows is refused.
    """
    index: dict[tuple[str, ...], dict[str, Any]] = {}
    branched: bool | None = None
    for row in tag_bindings:
        if not isinstance(row, Mapping):
            _refuse('bindings', 'each occurrence binding must be an object')
        occurrence = row.get('occurrence')
        component = row.get('component') or ('soundtrack' if row.get('soundtrack') else row.get('modality'))
        port = row.get('port')
        branch = row.get('branch')
        if (not isinstance(occurrence, str) or not occurrence
                or component not in COMPONENTS or not isinstance(port, str) or not port
                or 'branch' in row and (not isinstance(branch, str) or not branch.strip())):
            _refuse('bindings', f'incomplete occurrence binding {dict(row)!r}')
        if branched is None:
            branched = 'branch' in row
        elif branched != ('branch' in row):
            _refuse('bindings', 'branch-qualified and unqualified bindings cannot be mixed')
        resolved = {'occurrence': occurrence, 'input_id': row.get('input_id', occurrence),
                    'component': component, 'port': port, 'slot': row.get('tag', row.get('slot'))}
        key: tuple[str, ...] = (resolved['input_id'], component)
        if branched:
            resolved['branch'] = branch
            key = (branch, *key)
        if key in index and index[key]['port'] != port:
            _refuse(resolved['input_id'], f'two compiled ports claim the {component} component')
        index[key] = resolved
    return index


def resolve_occurrence(tag_bindings: Sequence[Mapping[str, Any]],
                       input_id: str, component: str,
                       branch: str | None = None) -> dict[str, Any] | None:
    """Return the verified binding for one authored occurrence, or ``None``.

    Against branch-qualified bindings the branch is required: without it the
    placement is ambiguous and is refused, never resolved to one branch's port.
    """
    index = occurrence_index(tag_bindings)
    if any(len(key) == 3 for key in index):
        if branch is None:
            _refuse(f'{input_id}.{component}', 'is ambiguous across branches; name the branch')
        return index.get((branch, input_id, component))
    if branch is not None:
        _refuse(f'{input_id}.{component}', f'names branch {branch!r} but the job declares no branches')
    return index.get((input_id, component))


def _require_occurrence(tag_bindings, input_id: str, component: str,
                        branch: str | None = None) -> dict[str, Any]:
    resolved = resolve_occurrence(tag_bindings, input_id, component, branch)
    if resolved is None:
        where = f'{branch}.{input_id}.{component}' if branch else f'{input_id}.{component}'
        _refuse(where, 'is not a bound occurrence of this job; author the placement first')
    return resolved


def _carried_rows(edit: Mapping[str, Any], provider: str, choice: Mapping[str, Any],
                  tag_bindings: Sequence[Mapping[str, Any]],
                  active: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Active selections of the edited input that a provider replacement must carry over.

    ``active`` is the earlier ``apply_edit`` results in force for this shot, oldest
    first. A source or node that moved since a row was saved is refused. Replacing a
    provider moves every active component of the input to it, so a replacement that
    cannot address one of them is refused rather than leaving the input split.
    """
    rows: dict[tuple[str, str], tuple[str, Mapping[str, Any]]] = {}
    for saved in active:
        if not isinstance(saved, Mapping) or not isinstance(saved.get('binding'), Mapping):
            _refuse('active', 'each active selection must be a saved edit')
        for row in saved.get('values', ()):
            rows[(row['input_id'], row['component'])] = (saved['binding']['provider'], row)
    own = [(component, held, row) for (input_id, component), (held, row) in rows.items()
           if input_id == edit['input_id']]
    for component, _, row in own:
        label = f"{edit['input_id']}.{component}"
        now = resolve_occurrence(tag_bindings, edit['input_id'], component)
        if now is None:
            _refuse(label, 'is no longer a bound occurrence of this job; its source or node was replaced')
        if (row.get('occurrence'), row.get('port')) != (now['occurrence'], now['port']):
            _refuse(label, f"source or node was replaced since it was saved "
                           f"({row.get('occurrence')!r} on {row.get('port')!r} is now "
                           f"{now['occurrence']!r} on {now['port']!r}); re-author the placement")
    if all(held == provider for _, held, _ in own):
        return []
    unsupported = [component for component, _, _ in own
                   if component != edit['component'] and component not in choice['components']]
    if unsupported:
        _refuse(f"{edit['input_id']}.{edit['component']}",
                f'provider {provider} cannot replace the active {unsupported} components of '
                f"{edit['input_id']}; it supports {choice['components']}")
    return [dict(row) for component, _, row in own if component != edit['component']]


def apply_edit(snapshot: Any, edit: Mapping[str, Any], *, revision: str,
               tag_bindings: Sequence[Mapping[str, Any]] = (),
               active: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Validate one occurrence edit against the current revision and binding."""
    document = _document(snapshot)
    if not isinstance(edit, Mapping):
        _refuse('edit', 'must be an object')
    unknown = sorted(set(edit) - _EDIT_FIELDS - _OPTIONAL_EDIT_FIELDS)
    if unknown:
        _refuse('edit', f'unknown edit fields {unknown}')
    missing = sorted(_EDIT_FIELDS - set(edit))
    if missing:
        _refuse('edit', f'missing fields {missing}')
    if not isinstance(revision, str) or not IDENTITY.fullmatch(revision):
        _refuse('edit', 'the current shot revision must be a 12-hex identity')
    if edit['expected_revision'] != revision:
        _refuse(f"occurrence {edit['input_id']}",
                f'stale edit: expected revision {edit["expected_revision"]!r}, current revision {revision!r}; reload the shot')
    if not isinstance(edit['request_id'], str) or not edit['request_id'].strip():
        _refuse('edit', 'request_id is required')
    if not isinstance(edit['shot_occurrence'], str) or not edit['shot_occurrence'].strip():
        _refuse('edit', 'shot_occurrence is required')
    entry = _operation_row(document, edit['operation'], edit['version'])
    choices = {choice['provider']: choice for choice in entry['choices']}
    provider = edit['provider']
    choice = choices.get(provider)
    if choice is None:
        _refuse(provider, f'is not an admitted provider of {entry["operation"]}@{entry["version"]}; '
                          f'choose one of {sorted(choices)}')
    if edit['component'] not in choice['components']:
        _refuse(f"{edit['input_id']}.{edit['component']}",
                f'provider {provider} does not address this component; it supports {choice["components"]}')
    try:
        jsonschema.Draft202012Validator(entry['schema'], registry=_REGISTRY).validate(edit['value'])
    except jsonschema.ValidationError as exc:
        _refuse(f"{edit['input_id']}.{edit['component']}", f'value is invalid: {exc.message}')
    resolved = _require_occurrence(tag_bindings, edit['input_id'], edit['component'], edit.get('branch'))
    # The submitted selection is only compared: it must equal what the current
    # shot, component and admitted inventory would offer now.
    current = selection_revision(entry, edit['shot_occurrence'])
    if edit['selection_revision'] != current:
        _refuse(f"{edit['input_id']}.{edit['component']}",
                f'selection {edit["selection_revision"]!r} no longer matches this shot '
                f'and admitted inventory ({current!r}); rediscover before saving')
    carried = _carried_rows(edit, provider, choice, tag_bindings, active)
    binding = {'operation': entry['operation'], 'version': entry['version'],
               'provider': provider, 'digest': choice['digest']}
    own = {**({'branch': edit['branch']} if 'branch' in edit else {}),
           'input_id': edit['input_id'], 'component': edit['component'], 'value': edit['value'],
           'occurrence': resolved['occurrence'], 'port': resolved['port']}
    rows = {row['component']: row for row in carried}
    rows[edit['component']] = own
    values = [rows[component] for component in COMPONENTS if component in rows]
    return {'revision': digest_of({'previous': revision, 'request_id': edit['request_id'],
                                   'shot_occurrence': edit['shot_occurrence'],
                                   'binding': binding, 'values': values,
                                   'selection_revision': current,
                                   'inventory': entry['choices']}),
            'binding': binding, 'values': values}


def project_preview(saved: Mapping[str, Any],
                    tag_bindings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve saved occurrences to their verified ports before any commit.

    This is the caller's expected projection of one execution, not evidence
    that anything ran; only ``confirm_receipt`` reads execution evidence.
    """
    if not isinstance(saved, Mapping) or not isinstance(saved.get('binding'), Mapping):
        _refuse('preview', 'a saved binding is required')
    binding = saved['binding']
    values = []
    for value in saved.get('values', ()):
        resolved = _require_occurrence(tag_bindings, value['input_id'], value['component'], value.get('branch'))
        values.append({**({'branch': value['branch']} if 'branch' in value else {}),
                       'input_id': value['input_id'], 'component': value['component'],
                       'slot': resolved['slot'], 'port': resolved['port'], 'value': value['value']})
    preview = {'revision': saved.get('revision'), 'provider': binding['provider'],
               'digest': binding['digest'], 'values': values}
    preview['request_digest'] = digest_of({'revision': preview['revision'],
                                           'binding': binding, 'values': values})
    return preview


# Execution evidence: what an executor observed for one attempt. Every field is
# read there; none is derived from the caller's expected projection.
_EXECUTION_FIELDS = frozenset({'request_digest', 'attempt', 'provider', 'digest', 'values'})


def confirm_receipt(snapshot: Any, preview: Mapping[str, Any],
                    tag_bindings: Sequence[Mapping[str, Any]], execution: Any = None, *,
                    attempt: Any = None) -> dict[str, Any]:
    """Confirm one execution's evidence against the caller's expected projection.

    ``preview`` is what the caller expected an execution to apply and
    ``execution`` is what the executor of the current ``attempt`` observed.
    Neither is derived from the other. The receipt is ``applied`` only when the
    evidence names the previewed request, that attempt, the admitted provider
    and exactly the previewed effective rows with their values; whatever is
    missing or different is refused, never filled from the preview.
    """
    document = _document(snapshot)
    entry = _operation_row(document, OPERATION, OPERATION_VERSION)
    choices = {choice['provider']: choice for choice in entry['choices']}
    choice = choices.get(preview.get('provider'))
    if choice is None:
        _refuse(preview.get('provider'), 'provider is no longer admitted for this operation')
    if preview.get('digest') != choice['digest']:
        _refuse(preview.get('provider'),
                f"implementation digest drifted from {preview.get('digest')!r} to {choice['digest']!r}; re-preview")
    expected = {}
    for row in preview.get('values', ()):
        resolved = _require_occurrence(tag_bindings, row['input_id'], row['component'], row.get('branch'))
        if resolved['port'] != row['port'] or resolved['slot'] != row['slot']:
            _refuse(f"{row['input_id']}.{row['component']}",
                    'resolved port changed since preview; re-author the placement')
        expected[(row.get('branch'), row['input_id'], row['component'])] = row
    if not isinstance(execution, Mapping):
        _refuse('receipt', 'missing execution evidence; an unexecuted preview is not an applied edit')
    if set(execution) != _EXECUTION_FIELDS:
        _refuse('execution', f'must hold exactly {sorted(_EXECUTION_FIELDS)}')
    if execution['request_digest'] != preview.get('request_digest'):
        _refuse('execution', f"ran request {execution['request_digest']!r}, "
                             f"not the previewed request {preview.get('request_digest')!r}")
    if not isinstance(attempt, str) or not attempt.strip():
        _refuse('receipt', 'the current attempt is required to confirm execution evidence')
    if execution['attempt'] != attempt:
        _refuse(f"attempt {execution['attempt']!r}",
                f'is not the current attempt {attempt!r}; evidence from a prior attempt cannot confirm this one')
    if (execution['provider'], execution['digest']) != (preview['provider'], preview['digest']):
        _refuse('execution', f"ran {execution['provider']} at digest {execution['digest']!r}, "
                             f"not the previewed {preview['provider']} at {preview['digest']!r}")
    rows = execution['values']
    if not isinstance(rows, (list, tuple)):
        _refuse('execution', 'values must be an array of effective rows')
    if not rows:
        _refuse('execution', 'reports no effective rows; the previewed rows were not applied')
    observed = {}
    for row in rows:
        if not isinstance(row, Mapping) or not {'input_id', 'component'} <= set(row):
            _refuse('execution', f'effective row {row!r} does not name its input and component')
        key = (row.get('branch'), row['input_id'], row['component'])
        if key in observed:
            _refuse('execution', f'reports {row["input_id"]}.{row["component"]} twice')
        observed[key] = row
    for key, row in expected.items():
        if key not in observed:
            _refuse('execution', f'did not report the previewed row {row["input_id"]}.{row["component"]}')
        if observed[key].get('value') != row['value']:
            _refuse(f"{row['input_id']}.{row['component']}",
                    f"applied value {observed[key].get('value')!r}, not the previewed {row['value']!r}")
        if _canonical(_plain(observed[key])) != _canonical(_plain(row)):
            _refuse(f"{row['input_id']}.{row['component']}",
                    f'effective row {_plain(observed[key])!r} differs from the previewed {row!r}')
    for key in observed:
        if key not in expected:
            _refuse('execution', f'applied {key[1]}.{key[2]}, which the preview did not include')
    return {'request_digest': execution['request_digest'], 'attempt': attempt,
            'provider': execution['provider'], 'digest': execution['digest'],
            'applied': True, 'values': [_plain(row) for row in rows]}


# Authored values. A request's ``controls`` carry the saved edit's binding and
# the per-occurrence values keyed by authored input and component. Ports, slots
# and occurrences are never authored: the compiler derives them from its own
# verified projection, so a reorder moves them while the values stay with their
# input.
_CONTROL_FIELDS = frozenset({'binding', 'values'})
_BINDING_FIELDS = frozenset({'operation', 'version', 'provider', 'digest'})
_VALUE_FIELDS = frozenset({'input_id', 'component', 'value'})
# What the compiler adds when it verifies a bound row against its emitted graph:
# the loader node, the bytes it loads, the target node and the wired input name.
GRAPH_IDENTITY_FIELDS = ('binding', 'sha256', 'target', 'wire')
_MODALITY_COMPONENTS = {'image': ('image',), 'video': ('video', 'soundtrack'), 'audio': ('audio',)}


def _json_value(value: Any, where: str) -> Any:
    """Plain finite JSON only: a value must survive sealing and replay unchanged."""
    if isinstance(value, float) and not math.isfinite(value):
        _refuse(where, 'value must be finite')
    if isinstance(value, Mapping):
        return {_text(key, where): _json_value(child, where) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(child, where) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    _refuse(where, f'value of type {type(value).__name__} is not JSON data')


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _refuse(where, 'must be a non-empty string')
    return value


def normalize_authored_controls(controls: Any, references: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate authored ``controls`` against the declared reference inputs.

    ``references`` maps each authored input id to its row; ``modality`` may be
    ``None`` while an input is still to be inspected and ``audio`` is false for
    a video whose sound is disabled. Nothing here consults a provider: whether
    the named implementation is admitted is decided against a snapshot.
    """
    if not isinstance(controls, (list, tuple)):
        _refuse('controls', 'must be an array')
    result: list[dict[str, Any]] = []
    operations: set[tuple[Any, Any]] = set()
    placed: set[tuple[Any, str, str]] = set()
    for index, control in enumerate(controls):
        where = f'controls[{index}]'
        if not isinstance(control, Mapping) or set(control) != _CONTROL_FIELDS:
            _refuse(where, f'must hold exactly {sorted(_CONTROL_FIELDS)}')
        binding = control['binding']
        if not isinstance(binding, Mapping) or set(binding) != _BINDING_FIELDS:
            _refuse(f'{where}.binding', f'must hold exactly {sorted(_BINDING_FIELDS)}')
        if not isinstance(binding['operation'], str) or not QUALIFIED.fullmatch(binding['operation']):
            _refuse(f'{where}.binding.operation', 'must be a qualified operation name')
        if type(binding['version']) is not int or binding['version'] < 1:
            _refuse(f'{where}.binding.version', 'must be a positive integer')
        if not isinstance(binding['provider'], str) or not QUALIFIED.fullmatch(binding['provider']):
            _refuse(f'{where}.binding.provider', 'must be a qualified provider kind')
        if not isinstance(binding['digest'], str) or not IDENTITY.fullmatch(binding['digest']):
            _refuse(f'{where}.binding.digest', 'must be the 12-hex identity of the admitted implementation')
        identity = (binding['operation'], binding['version'])
        if identity in operations:
            _refuse(where, f'{identity[0]}@{identity[1]} is bound twice; one provider owns an operation')
        operations.add(identity)
        values = control['values']
        if not isinstance(values, (list, tuple)) or not values:
            _refuse(f'{where}.values', 'must be a non-empty array')
        rows = []
        for position, row in enumerate(values):
            label = f'{where}.values[{position}]'
            if (not isinstance(row, Mapping) or not _VALUE_FIELDS <= set(row)
                    or set(row) - _VALUE_FIELDS - _OPTIONAL_EDIT_FIELDS):
                _refuse(label, f'must hold {sorted(_VALUE_FIELDS)} and optionally a branch')
            input_id = _text(row['input_id'], f'{label}.input_id')
            component = row['component']
            if component not in COMPONENTS:
                _refuse(f'{label}.component', f'must be one of {list(COMPONENTS)}')
            branch = _text(row['branch'], f'{label}.branch') if 'branch' in row else None
            reference = references.get(input_id)
            if reference is None:
                _refuse(f'{label}.input_id', f'{input_id!r} names no reference input of this request')
            modality = reference.get('modality')
            if modality is not None and component not in _MODALITY_COMPONENTS[modality]:
                _refuse(f'{input_id}.{component}', f'{modality} references have no {component} component')
            if component == 'soundtrack' and reference.get('audio') is False:
                _refuse(f'{input_id}.soundtrack', 'its sound is disabled; enable audio before controlling it')
            key = (branch, input_id, component)
            if key in placed:
                _refuse(f'{input_id}.{component}', 'is controlled twice')
            placed.add(key)
            rows.append({**({'branch': branch} if branch is not None else {}), 'input_id': input_id,
                         'component': component, 'value': _json_value(row['value'], f'{input_id}.{component}')})
        result.append({'binding': {key: binding[key] for key in ('operation', 'version', 'provider', 'digest')},
                       'values': rows})
    return result


def admit_controls(snapshot: Any, controls: Sequence[Mapping[str, Any]],
                   conditioning: Sequence[Mapping[str, Any]],
                   branches: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """Admit authored values against one frozen snapshot, before any graph exists.

    The named provider must still be an admitted choice of the operation, at the
    pinned implementation digest, and must address each component; every value
    must satisfy the operation's schema. A job with declared branches resolves
    an omitted branch only when exactly one exists. Returns the effective rows,
    each flagged ``neutral`` when it equals the operation's default.
    """
    document = _document(snapshot)
    references = {row.get('id', row.get('occurrence')): {'modality': row.get('modality'), 'audio': row.get('audio')}
                  for row in conditioning if row.get('use') != 'replacement'}
    normalized = normalize_authored_controls(controls, references)
    branch_ids = [branch.get('id', f'branch-{index}') for index, branch in enumerate(branches)]
    effective: list[dict[str, Any]] = []
    for control in normalized:
        binding = control['binding']
        entry = _operation_row(document, binding['operation'], binding['version'])
        choice = next((row for row in entry['choices'] if row['provider'] == binding['provider']), None)
        if choice is None:
            _refuse(binding['provider'], f'is not an admitted provider of {entry["operation"]}@{entry["version"]}; '
                                         f'choose one of {sorted(row["provider"] for row in entry["choices"])}')
        if choice['digest'] != binding['digest']:
            _refuse(binding['provider'],
                    f'implementation digest drifted from {binding["digest"]!r} to {choice["digest"]!r}; '
                    'preview the operation again')
        validator = jsonschema.Draft202012Validator(entry['schema'], registry=_REGISTRY)
        for row in control['values']:
            label = f"{row['input_id']}.{row['component']}"
            if row['component'] not in choice['components']:
                _refuse(label, f'provider {binding["provider"]} does not address this component; '
                               f'it supports {choice["components"]}')
            try:
                validator.validate(row['value'])
            except jsonschema.ValidationError as exc:
                _refuse(label, f'value is invalid: {exc.message}')
            branch = row.get('branch')
            if branch_ids:
                if branch is None:
                    if len(branch_ids) > 1:
                        _refuse(label, f'is ambiguous across branches {branch_ids}; name the branch')
                    branch = branch_ids[0]
                elif branch not in branch_ids:
                    _refuse(label, f'names branch {branch!r}, which the job does not declare')
            elif branch is not None:
                _refuse(label, f'names branch {branch!r} but the job declares no branches')
            effective.append({**binding, **({'branch': branch} if branch is not None else {}),
                              'input_id': row['input_id'], 'component': row['component'], 'value': row['value'],
                              'neutral': 'default' in entry and row['value'] == entry['default']})
    keys = [(row.get('branch'), row['input_id'], row['component']) for row in effective]
    if len(set(keys)) != len(keys):
        _refuse('controls', 'an input component is controlled twice once its branch is resolved')
    return effective


def bind_controls(rows: Sequence[Mapping[str, Any]],
                  tag_bindings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join admitted rows to the compiler's verified occurrence, port and slot.

    A row whose input or component the compiled route does not bind is refused
    rather than dropped: a value that no port receives must never look applied.
    """
    bound = []
    for row in rows:
        resolved = _require_occurrence(tag_bindings, row['input_id'], row['component'], row.get('branch'))
        bound.append({**row, 'occurrence': resolved['occurrence'], 'port': resolved['port'],
                      'slot': resolved['slot']})
    return bound


def _main(argv: Sequence[str]) -> int:
    """Validate a provider manifest's occurrence declarations from the command line."""
    import yaml

    if len(argv) != 2:
        print('usage: python -m providers.reference_contract <manifest.yaml>', file=sys.stderr)
        return 2
    path = Path(argv[1])
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(raw, Mapping):
        print(f'{path}: manifest must be a mapping', file=sys.stderr)
        return 1
    identifier = raw.get('id')
    fields = {key: value for key, value in raw.items() if key not in ('id', 'api')}
    try:
        rows = validate_provider_occurrences(identifier, fields)
    except ReferenceContractError as exc:
        print(f'REFUSED {exc}', file=sys.stderr)
        return 1
    print(json.dumps([{'operation': row['operation'], 'version': row['version'],
                       'kind': row['kind'], 'components': list(row['components'])}
                      for row in rows], sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(_main(sys.argv))
