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
against the compiler's ``tag_bindings`` projection. Keeping the join here is
what stops the original binding design, which could pass one provider's tests
while coupling clients to RAMP.
"""
from __future__ import annotations

import hashlib
import json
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

_DECLARATION_FIELDS = frozenset(
    {'operation', 'version', 'kind', 'components', 'schema', 'default', 'caption'})
_EDIT_FIELDS = frozenset(
    {'shot_occurrence', 'input_id', 'component', 'operation', 'version', 'provider',
     'selection_revision', 'value', 'expected_revision', 'request_id'})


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


def operation_index(document: Mapping[str, Any]) -> dict[str, Any]:
    """Frozen discovery index: ``operation@version`` -> equivalent provider choices.

    Every provider advertising one operation must publish the identical value
    schema; a disagreement is an equivalence failure, not a client choice.
    Unused providers are still indexed, so discovery is independent of selection.
    """
    document = _document(document)
    capabilities = document.get('capabilities', {})
    index: dict[str, Any] = {}
    for provider in document.get('providers', ()):
        identifier = provider['id']
        for declaration in provider['fields'].get('occurrences', ()):
            row = validate_occurrence_declaration(identifier, declaration)
            key = f"{row['operation']}@{row['version']}"
            entry = index.setdefault(key, {'operation': row['operation'], 'version': row['version'],
                                           'schema': row['schema'], 'choices': []})
            if entry['schema'] != row['schema']:
                _refuse(identifier, f'operation {key} declares a different value schema than another provider')
            if 'default' in row:
                if entry.get('default', row['default']) != row['default']:
                    _refuse(identifier, f'operation {key} declares a different default than another provider')
                entry['default'] = row['default']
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
    if (operation, version) != (OPERATION, OPERATION_VERSION):
        _refuse(operation, f'unknown occurrence operation; use {OPERATION}@{OPERATION_VERSION}')
    row = (document.get('operations') or {}).get(f'{operation}@{version}')
    if row is None:
        _refuse(operation, 'operation is not advertised by any admitted provider')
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


def occurrence_index(tag_bindings: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Join input identity and component to the compiler's verified port.

    The input is the compiler's ``tag_bindings`` projection, extended with the
    authored ``input_id`` and the resolved ``component``. A label, array index or
    media asset cannot identify a placement; only this join can.
    """
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in tag_bindings:
        if not isinstance(row, Mapping):
            _refuse('bindings', 'each occurrence binding must be an object')
        occurrence = row.get('occurrence')
        component = row.get('component') or ('soundtrack' if row.get('soundtrack') else row.get('modality'))
        port = row.get('port')
        if (not isinstance(occurrence, str) or not occurrence
                or component not in COMPONENTS or not isinstance(port, str) or not port):
            _refuse('bindings', f'incomplete occurrence binding {dict(row)!r}')
        resolved = {'occurrence': occurrence, 'input_id': row.get('input_id', occurrence),
                    'component': component, 'port': port, 'slot': row.get('tag', row.get('slot'))}
        key = (resolved['input_id'], component)
        if key in index and index[key]['port'] != port:
            _refuse(resolved['input_id'], f'two compiled ports claim the {component} component')
        index[key] = resolved
    return index


def resolve_occurrence(tag_bindings: Sequence[Mapping[str, Any]],
                       input_id: str, component: str) -> dict[str, Any] | None:
    """Return the verified binding for one authored occurrence, or ``None``."""
    return occurrence_index(tag_bindings).get((input_id, component))


def _require_occurrence(tag_bindings, input_id: str, component: str) -> dict[str, Any]:
    resolved = resolve_occurrence(tag_bindings, input_id, component)
    if resolved is None:
        _refuse(f'{input_id}.{component}', 'is not a bound occurrence of this job; author the placement first')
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
    unknown = sorted(set(edit) - _EDIT_FIELDS)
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
        _refuse(provider, f'is not an admitted provider of {OPERATION}@{OPERATION_VERSION}; '
                          f'choose one of {sorted(choices)}')
    if edit['component'] not in choice['components']:
        _refuse(f"{edit['input_id']}.{edit['component']}",
                f'provider {provider} does not address this component; it supports {choice["components"]}')
    try:
        jsonschema.Draft202012Validator(entry['schema'], registry=_REGISTRY).validate(edit['value'])
    except jsonschema.ValidationError as exc:
        _refuse(f"{edit['input_id']}.{edit['component']}", f'value is invalid: {exc.message}')
    resolved = _require_occurrence(tag_bindings, edit['input_id'], edit['component'])
    # The submitted selection is only compared: it must equal what the current
    # shot, component and admitted inventory would offer now.
    current = selection_revision(entry, edit['shot_occurrence'])
    if edit['selection_revision'] != current:
        _refuse(f"{edit['input_id']}.{edit['component']}",
                f'selection {edit["selection_revision"]!r} no longer matches this shot '
                f'and admitted inventory ({current!r}); rediscover before saving')
    carried = _carried_rows(edit, provider, choice, tag_bindings, active)
    binding = {'operation': OPERATION, 'version': OPERATION_VERSION,
               'provider': provider, 'digest': choice['digest']}
    own = {'input_id': edit['input_id'], 'component': edit['component'], 'value': edit['value'],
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
    """Resolve saved occurrences to their verified ports before any commit."""
    if not isinstance(saved, Mapping) or not isinstance(saved.get('binding'), Mapping):
        _refuse('preview', 'a saved binding is required')
    binding = saved['binding']
    values = []
    for value in saved.get('values', ()):
        resolved = _require_occurrence(tag_bindings, value['input_id'], value['component'])
        values.append({'input_id': value['input_id'], 'component': value['component'],
                       'slot': resolved['slot'], 'port': resolved['port'], 'value': value['value']})
    preview = {'revision': saved.get('revision'), 'provider': binding['provider'],
               'digest': binding['digest'], 'values': values}
    preview['request_digest'] = digest_of({'revision': preview['revision'],
                                           'binding': binding, 'values': values})
    return preview


def confirm_receipt(snapshot: Any, preview: Mapping[str, Any],
                    tag_bindings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Confirm an applied preview against the current binding, refusing drift."""
    document = _document(snapshot)
    entry = _operation_row(document, OPERATION, OPERATION_VERSION)
    choices = {choice['provider']: choice for choice in entry['choices']}
    choice = choices.get(preview.get('provider'))
    if choice is None:
        _refuse(preview.get('provider'), 'provider is no longer admitted for this operation')
    if preview.get('digest') != choice['digest']:
        _refuse(preview.get('provider'),
                f"implementation digest drifted from {preview.get('digest')!r} to {choice['digest']!r}; re-preview")
    values = []
    for row in preview.get('values', ()):
        resolved = _require_occurrence(tag_bindings, row['input_id'], row['component'])
        if resolved['port'] != row['port'] or resolved['slot'] != row['slot']:
            _refuse(f"{row['input_id']}.{row['component']}",
                    'resolved port changed since preview; re-author the placement')
        values.append({'input_id': row['input_id'], 'component': row['component'],
                       'slot': row['slot'], 'port': row['port'], 'value': row['value']})
    return {'request_digest': preview.get('request_digest'), 'provider': preview['provider'],
            'digest': preview['digest'], 'applied': True, 'values': values}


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
