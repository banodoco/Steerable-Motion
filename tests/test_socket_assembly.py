from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers.contributions import (  # noqa: E402
    ProviderContribution, ProviderInputs, snapshot_for_job, thaw,
)
from generation.compile import compile_job  # noqa: E402
from generation.prepare import (  # noqa: E402
    _native_host_lock_identity, _native_model_pins, _native_workflow_sources, prepare_request,
)
from generation.request import normalize_request  # noqa: E402
from h3.generation import (  # noqa: E402
    LIMITS, build_generation_workflow, generation_inputs_from_bindings, native_runtime_requirements,
)


def _load_parity_harness():
    spec = importlib.util.spec_from_file_location(
        'steerable_motion_socket_harness', ROOT / 'tests' / 'test_h3_pack_parity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARITY = _load_parity_harness()


@pytest.fixture(autouse=True)
def installed_facts():
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())


def _prepared(tmp_path, *, branches=None, provider_inputs=None):
    portrait = tmp_path / 'portrait.png'
    Image.new('RGB', (64, 64), 'teal').save(portrait)
    prepared = prepare_request(normalize_request({
        'version': 2, 'duration': 1, 'prompt': 'A subject waves.',
        'output': {'size': [64, 64]},
        'media': [{'id': 'portrait', 'asset': 'portrait', 'role': 'reference', 'modality': 'image'}],
        'settings': {'turbo': {'enabled': False}},
    }), asset_map={'portrait': str(portrait)})
    if branches is not None:
        prepared['job']['branches'] = branches
    return _admit_fixture(prepared, provider_inputs)


def _admit_fixture(prepared, provider_inputs):
    job = prepared['job']
    models = _native_model_pins(job)
    snapshot = snapshot_for_job(LIMITS, job, provider_inputs,
        native_models=models, native_runtime=native_runtime_requirements(),
        native_workflow_sources=_native_workflow_sources(job),
        native_host_lock_identity=_native_host_lock_identity(models))
    job['contribution_snapshot'] = {'document': snapshot.as_dict(), 'digest': snapshot.digest}
    bindings = {key: prepared[key] for key in ('assets', 'occurrence_bindings', 'request_digest')}
    return job, bindings


def _api(result):
    from vibecomfy.cli_loader import load_workflow_any
    return load_workflow_any(result['workflow']['workflow.py']['path']).compile(
        'api', run_inputs=result['workflow_inputs'])


def _socket_provider(socket, **record_changes):
    signatures = {
        'model': {'model': 'MODEL'}, 'conditioning': {'conditioning': 'CONDITIONING'},
        'guider': {'model': 'MODEL', 'conditioning': 'CONDITIONING'},
        'sampler_wrap': {'sampler': 'SAMPLER'},
        'loop': {'guider': 'GUIDER', 'sampler': 'SAMPLER', 'latent': 'LATENT',
                 'sigmas': 'SIGMAS', 'noise': 'NOISE', 'length': 'INT'},
    }
    output = {'model': 'MODEL', 'conditioning': 'CONDITIONING', 'guider': 'GUIDER',
              'sampler_wrap': 'SAMPLER', 'loop': 'LATENT'}[socket]
    klass = 'Fixture' + ''.join(part.title() for part in socket.split('_'))
    identity = {'repository': 'https://example.invalid/h3-socket-fixture.git',
                'commit': 'd' * 40, 'class': klass}
    ports = {f'{name}_in': wire for name, wire in signatures[socket].items()}
    ports.update(result=output, amount='FLOAT')
    inputs = {f'{name}_in': {'source': name} for name in signatures[socket]}
    inputs['amount'] = {'value': 0.375}
    record = {'id': 'apply', 'socket': socket, 'node': identity, 'inputs': inputs,
              'outputs': ['result'], 'output': 'result', **record_changes}
    if socket == 'model':
        record.setdefault('anchor', 'after_shift')
    if socket == 'conditioning':
        record.setdefault('stage', 'post_join')
        ports['at'] = 'INT'
        inputs['at'] = {'parameter': 'at'}
    fields = {'sockets': [socket], 'nodes': [{key: value for key, value in identity.items() if key != 'class'}
                                          | {'classes': [klass]}],
        'ports': ports, 'parameters_schema': {'type': 'object', 'additionalProperties': False,
            'properties': {'at': {'type': 'number', 'default': 0.5}}},
        'clocks': {'at': {'clock': 'clip_time', 'kept_policy': 'allow', 'unsampled_policy': 'refuse'}},
        'footprint': {'writes': [], 'requirements': [], 'refuses': [], 'cost': 0,
                      'node_classes': [klass]}, 'dependencies': [], 'capabilities': {}, 'actions': [],
        'intent': {'line': 'Inspect a socket fixture', 'choose_when': 'Prove concrete graph bindings.',
                   'gives_up': 'This synthetic fixture has no live execution claim.'},
        'templates': [f'fixture:{socket}'], 'skill_section': 'docs/fixture.md#sockets',
        'lowerings': [record]}
    if socket == 'loop':
        fields['loop'] = {'length': 39, 'time_map': list(range(39)), 'arrangement': 'native'}
    return ProviderContribution(f'fixture.{socket}', 1,
        {'pack': 'fixture', 'version': '1', 'digest': 'e' * 64}, fields)


def _socket_inputs(provider):
    sources = PARITY.make_facts().custom_node_sources()
    sources['h3-socket-fixture'] = SimpleNamespace(
        repository='https://example.invalid/h3-socket-fixture.git', revision='d' * 40)
    facts = PARITY.make_facts()
    facts.custom_node_sources = lambda: dict(sources)
    from h3 import engine_facts
    engine_facts.install(facts)
    return ProviderInputs(contributions=(provider,), selected=(provider.id,),
                          parameters={provider.id: {'at': 0.5}})


def _class_id(graph, name):
    ids = [key for key, row in graph.items() if row['class_type'] == name]
    assert len(ids) == 1, (name, ids)
    return ids[0]


def test_two_encoded_branches_join_into_one_sampler(tmp_path):
    job, bindings = _prepared(tmp_path, branches=[
        {'id': 'omni', 'encoder': 'Omni'},
        {'id': 'first', 'encoder': 'FirstFrame'},
    ])
    result = compile_job(job, bindings, tmp_path / 'compiled')
    graph = _api(result)
    assert graph['target']['class_type'] == 'MiniMaxH3ReferenceToVideo'
    assert graph['target_1']['class_type'] == 'MiniMaxH3ImageToVideo'
    for target in ('target', 'target_1'):
        values = graph[target]['inputs']
        assert (values['width'], values['height'], values['length']) == (64, 64, 39)
        assert values['prompt'] == job['prompt']
    first_ref = graph['target']['inputs']['ref_images.ref_image_0']
    assert graph['target_1']['inputs']['first_frame'] == first_ref
    assert graph[first_ref[0]]['inputs']['image'] == result['workflow_inputs']['reference_0']
    join = graph['branch_join_1']
    assert join['class_type'] == 'ConditioningCombine'
    assert join['inputs'] == {'conditioning_1': ['target', 0], 'conditioning_2': ['target_1', 0]}
    guider = next(row for row in graph.values() if row['class_type'] == 'BasicGuider')
    assert guider['inputs']['conditioning'] == ['branch_join_1', 0]
    samplers = [row for row in graph.values() if row['class_type'] == 'SamplerCustomAdvanced']
    assert len(samplers) == 1
    assert samplers[0]['inputs']['latent_image'] == ['target', 1]
    assert result['contribution_snapshot_digest'] == job['contribution_snapshot']['digest']


def test_multiple_branches_share_the_registered_prompt_input():
    inputs = generation_inputs_from_bindings(references=['portrait'], prompt='Original.',
        frames=24, model='minimax_h3_ref2va_pruned_int8_convrot.safetensors', steps=8, seed=1)
    inputs = replace(inputs, branches=(
        {'id': 'left', 'encoder': 'Omni'}, {'id': 'right', 'encoder': 'Omni'}))
    workflow = build_generation_workflow(inputs)
    assert workflow.inputs['prompt'].node_id == 'branch_prompt'
    assert {(edge.from_node, edge.to_node, edge.to_input) for edge in workflow.edges
            if edge.to_input == 'prompt'} == {
                ('branch_prompt', 'target', 'prompt'),
                ('branch_prompt', 'target_1', 'prompt'),
            }
    graph = workflow.compile('api', run_inputs={
        'prompt': 'Both branches change.', 'reference_0': 'portrait.png'})
    assert graph['target']['inputs']['prompt'] == graph['target_1']['inputs']['prompt']
    assert graph['target']['inputs']['prompt'] == 'Both branches change.'


def test_duplicate_branch_identity_is_refused():
    inputs = generation_inputs_from_bindings(references=[], prompt='Scene.', frames=24,
        model='minimax_h3_ref2va_pruned_int8_convrot.safetensors', steps=8, seed=1)
    with pytest.raises(ValueError, match='duplicate branch id: left'):
        build_generation_workflow(replace(inputs, branches=(
            {'id': 'left', 'encoder': 'Omni'}, {'id': 'left', 'encoder': 'Omni'})))


@pytest.mark.parametrize('socket', ['model', 'conditioning', 'guider', 'sampler_wrap', 'loop'])
def test_each_socket_emits_its_asserted_graph_inputs(tmp_path, socket):
    provider = _socket_provider(socket)
    injected = _socket_inputs(provider)
    job, bindings = _prepared(tmp_path, provider_inputs=injected,
        branches=[{'id': 'left', 'encoder': 'Omni'}, {'id': 'right', 'encoder': 'Omni'}])
    before = job['contribution_snapshot']['digest']
    result = compile_job(job, bindings, tmp_path / 'compiled')
    graph = _api(result)
    ident = 'socket_fixture_sampler__wrap_apply' if socket == 'sampler_wrap' else f'socket_fixture_{socket}_apply'
    node = graph[ident]
    assert node['class_type'] == provider.fields['lowerings'][0]['node']['class']
    assert node['inputs']['amount'] == 0.375
    if socket == 'model':
        assert node['inputs']['model_in'] == [_class_id(graph, 'MiniMaxH3SigmaShift'), 0]
        assert graph['schedule']['inputs']['model'] == [ident, 0]
    elif socket == 'conditioning':
        assert node['inputs']['conditioning_in'] == ['branch_join_1', 0]
        assert node['inputs']['at'] == 12
        assert graph[_class_id(graph, 'BasicGuider')]['inputs']['conditioning'] == [ident, 0]
        assert result['socket_assembly']['parameters'][provider.id]['at'] == 12
    elif socket == 'guider':
        assert node['inputs']['conditioning_in'] == ['branch_join_1', 0]
        assert node['inputs']['model_in'] == graph['schedule']['inputs']['model']
        assert graph[_class_id(graph, 'SamplerCustomAdvanced')]['inputs']['guider'] == [ident, 0]
    elif socket == 'sampler_wrap':
        assert node['inputs']['sampler_in'] == ['sampler', 0]
        assert graph[_class_id(graph, 'SamplerCustomAdvanced')]['inputs']['sampler'] == [ident, 0]
    else:
        assert node['inputs'] == {'amount': 0.375, 'guider_in': [_class_id(graph, 'BasicGuider'), 0],
            'sampler_in': ['sampler', 0], 'latent_in': ['target', 1],
            'sigmas_in': ['schedule', 0], 'noise_in': ['noise', 0], 'length_in': 39}
        assert all(graph[_class_id(graph, name)]['inputs']['samples'] == [ident, 0]
                   for name in ('VAEDecode', 'VAEDecodeAudio'))
        assert not any(row['class_type'] == 'SamplerCustomAdvanced' for row in graph.values())
    assert result['socket_assembly']['calls'][0]['inputs'] == node['inputs']
    assert result['socket_assembly']['receipt_labels']['combination_status'] == 'untested'
    assert result['contribution_snapshot_digest'] == job['contribution_snapshot']['digest'] == before


def test_per_branch_and_post_join_stack_with_converted_range_endpoints(tmp_path):
    provider = _socket_provider('conditioning', stage='per_branch', branch='right')
    fields = thaw(provider.fields)
    fields['parameters_schema']['properties']['window'] = {'type': 'array', 'default': [4, 8]}
    fields['clocks']['window'] = {'clock': 'frame_range', 'kept_policy': 'allow', 'unsampled_policy': 'refuse'}
    first = fields['lowerings'][0]
    first['inputs']['at'] = {'parameter': 'window', 'index': 0}
    second = {key: value for key, value in first.items() if key != 'branch'}
    second.update(id='joined', stage='post_join',
                  inputs={**first['inputs'], 'at': {'parameter': 'window', 'index': 1}})
    fields['lowerings'].append(second)
    provider = replace(provider, fields=fields)
    job, bindings = _prepared(tmp_path, provider_inputs=_socket_inputs(provider),
        branches=[{'id': 'left', 'encoder': 'Omni'}, {'id': 'right', 'encoder': 'Omni'}])
    result = compile_job(job, bindings, tmp_path / 'compiled')
    graph = _api(result)
    assert graph['socket_fixture_conditioning_apply::right']['inputs'] == {
        'amount': 0.375, 'at': 4, 'conditioning_in': ['target_1', 0]}
    assert graph['branch_join_1']['inputs'] == {'conditioning_1': ['target', 0],
        'conditioning_2': ['socket_fixture_conditioning_apply::right', 0]}
    assert graph['socket_fixture_conditioning_joined']['inputs'] == {
        'amount': 0.375, 'at': 8, 'conditioning_in': ['branch_join_1', 0]}
    assert graph[_class_id(graph, 'BasicGuider')]['inputs']['conditioning'] == ['socket_fixture_conditioning_joined', 0]
    assert result['socket_assembly']['parameters'][provider.id]['window'] == [4, 8]
    assert {row['node_id'] for row in result['socket_assembly']['calls']} == {
        'socket_fixture_conditioning_apply::right', 'socket_fixture_conditioning_joined'}


@pytest.mark.parametrize('port,wire,value,reason', [
    ('amount', 'FLOAT', 'not a float', 'literal value does not match FLOAT'),
    ('_mode', 'INT', 4, 'cannot set graph construction controls'),
])
def test_lowering_literals_cannot_change_wire_types_or_graph_controls(tmp_path, port, wire, value, reason):
    provider = _socket_provider('model')
    fields = thaw(provider.fields)
    fields['ports'][port] = wire
    fields['lowerings'][0]['inputs'][port] = {'value': value}
    with pytest.raises(ValueError, match=reason):
        _prepared(tmp_path, provider_inputs=_socket_inputs(replace(provider, fields=fields)))


def test_socket_parameters_cannot_carry_local_locator_keys(tmp_path):
    provider = _socket_provider('model')
    fields = thaw(provider.fields)
    fields['parameters_schema']['properties']['config'] = {
        'type': 'object', 'default': {'local_path': '/untrusted/model.bin'}}
    job, bindings = _prepared(tmp_path, provider_inputs=_socket_inputs(replace(provider, fields=fields)))
    destination = tmp_path / 'refused'
    with pytest.raises(ValueError, match='socket data cannot contain local locator key local_path'):
        compile_job(job, bindings, destination)
    assert not destination.exists()


def test_two_branch_job_without_a_pair_keeps_the_stock_join(tmp_path):
    job, bindings = _prepared(tmp_path, branches=[
        {'id': 'left', 'encoder': 'Omni'}, {'id': 'right', 'encoder': 'Omni'}])
    result = compile_job(job, bindings, tmp_path / 'compiled')
    graph = _api(result)
    join = graph['branch_join_1']
    assert join['class_type'] == 'ConditioningCombine'
    assert join['inputs'] == {'conditioning_1': ['target', 0], 'conditioning_2': ['target_1', 0]}
    assert 'pair' not in result['socket_assembly']


def test_single_branch_default_graph_keeps_the_source_free_golden_digest(tmp_path):
    portrait = tmp_path / 'portrait.png'
    Image.new('RGB', (64, 64), 'teal').save(portrait)
    prepared = prepare_request(normalize_request({
        'version': 2, 'duration': 1, 'prompt': 'A subject waves.',
        'output': {'size': [64, 64]},
        'media': [{'id': 'portrait', 'asset': 'portrait', 'role': 'reference', 'modality': 'image'}],
        'settings': {'turbo': {'enabled': False}},
    }), asset_map={'portrait': str(portrait)})
    bindings = {key: prepared[key] for key in ('assets', 'occurrence_bindings', 'request_digest')}
    result = compile_job(prepared['job'], bindings, tmp_path / 'compiled')
    graph = _api(result)
    golden = json.loads((ROOT / 'tests' / 'fixtures' / 'parity_goldens.json').read_text(
        encoding='utf-8'))['source_free']['data']['graph']
    normalized = PARITY.normalize(graph, tmp_path)
    assert normalized == PARITY.normalize(golden, tmp_path)
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    expected = hashlib.sha256(json.dumps(PARITY.normalize(golden, tmp_path),
                                         sort_keys=True).encode()).hexdigest()
    assert digest == expected
