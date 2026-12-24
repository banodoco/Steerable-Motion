from __future__ import annotations

import importlib.util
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
    ProviderContribution, ProviderInputs, pair_branches, snapshot_for_job, thaw,
)
from generation.compile import compile_job  # noqa: E402
from generation.prepare import (  # noqa: E402
    _native_host_lock_identity, _native_model_pins, _native_workflow_sources, prepare_request,
)
from generation.request import normalize_request  # noqa: E402
from h3.generation import LIMITS, native_runtime_requirements  # noqa: E402


def _load_parity_harness():
    spec = importlib.util.spec_from_file_location(
        'steerable_motion_parity_harness', ROOT / 'tests' / 'test_h3_pack_parity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARITY = _load_parity_harness()

PAIR_SOURCE = 'h3-pair-fixture'
PAIR_REPOSITORY = 'https://example.invalid/h3-pair-fixture.git'
PAIR_COMMIT = 'd' * 40
PAIR_CLASS = 'FixturePairReducer'
RAW_REQUEST = {
    'version': 2, 'duration': 1, 'prompt': 'A subject waves.',
    'output': {'size': [64, 64]},
    'media': [{'id': 'portrait', 'asset': 'portrait', 'role': 'reference', 'modality': 'image'}],
    'settings': {'turbo': {'enabled': False}},
}


@pytest.fixture(autouse=True)
def installed_facts():
    from h3 import engine_facts
    engine_facts.install(PARITY.make_facts())


def _pair_provider(a='left', b='right', ident='fixture.pair', **record_changes):
    identity = {'repository': PAIR_REPOSITORY, 'commit': PAIR_COMMIT, 'class': PAIR_CLASS}
    ports = {'first': 'CONDITIONING', 'second': 'CONDITIONING',
             'joined': 'CONDITIONING', 'report': 'STRING'}
    inputs = {'first': {'source': 'conditioning_a'}, 'second': {'source': 'conditioning_b'}}
    record = {'id': 'apply', 'socket': 'conditioning_pair', 'node': identity, 'inputs': inputs,
              'outputs': ['joined', 'report'], 'output': 'joined', 'report': 'report',
              'pair': {'a': a, 'b': b}, **record_changes}
    fields = {'sockets': ['conditioning_pair'],
              'nodes': [{key: value for key, value in identity.items() if key != 'class'}
                        | {'classes': [PAIR_CLASS]}],
              'ports': ports,
              'parameters_schema': {'type': 'object', 'additionalProperties': False, 'properties': {}},
              'clocks': {},
              'footprint': {'writes': [], 'requirements': [], 'refuses': [], 'cost': 0,
                            'node_classes': [PAIR_CLASS]},
              'dependencies': [], 'capabilities': {}, 'actions': [],
              'intent': {'line': 'Inspect a pair fixture', 'choose_when': 'Prove concrete pair bindings.',
                         'gives_up': 'This synthetic fixture has no live execution claim.'},
              'templates': ['fixture:conditioning_pair'], 'skill_section': 'docs/fixture.md#pair',
              'lowerings': [record]}
    return ProviderContribution(ident, 1, {'pack': 'fixture', 'version': '1', 'digest': 'e' * 64}, fields)


def _conditioning_provider(**record_changes):
    identity = {'repository': PAIR_REPOSITORY, 'commit': PAIR_COMMIT, 'class': PAIR_CLASS}
    record = {'id': 'apply', 'socket': 'conditioning', 'node': identity,
              'inputs': {'conditioning_in': {'source': 'conditioning'}},
              'outputs': ['joined'], 'output': 'joined', 'stage': 'post_join', **record_changes}
    fields = {'sockets': ['conditioning'],
              'nodes': [{key: value for key, value in identity.items() if key != 'class'}
                        | {'classes': [PAIR_CLASS]}],
              'ports': {'conditioning_in': 'CONDITIONING', 'joined': 'CONDITIONING'},
              'parameters_schema': {'type': 'object', 'additionalProperties': False, 'properties': {}},
              'clocks': {},
              'footprint': {'writes': [], 'requirements': [], 'refuses': [], 'cost': 0,
                            'node_classes': [PAIR_CLASS]},
              'dependencies': [], 'capabilities': {}, 'actions': [],
              'intent': {'line': 'Inspect a conditioning fixture',
                         'choose_when': 'Prove concrete graph bindings.',
                         'gives_up': 'This synthetic fixture has no live execution claim.'},
              'templates': ['fixture:conditioning'], 'skill_section': 'docs/fixture.md#sockets',
              'lowerings': [record]}
    return ProviderContribution('fixture.conditioning', 1,
                                 {'pack': 'fixture', 'version': '1', 'digest': 'e' * 64}, fields)


def _pair_inputs(*providers):
    sources = PARITY.make_facts().custom_node_sources()
    sources[PAIR_SOURCE] = SimpleNamespace(repository=PAIR_REPOSITORY, revision=PAIR_COMMIT)
    facts = PARITY.make_facts()
    facts.custom_node_sources = lambda: dict(sources)
    from h3 import engine_facts
    engine_facts.install(facts)
    return ProviderInputs(contributions=tuple(providers),
                          selected=tuple(provider.id for provider in providers), parameters={})


def _prepare(tmp_path, provider_inputs=None):
    portrait = tmp_path / 'portrait.png'
    Image.new('RGB', (64, 64), 'teal').save(portrait)
    return prepare_request(normalize_request(RAW_REQUEST), asset_map={'portrait': str(portrait)},
                           provider_inputs=provider_inputs)


def _admit(prepared, provider_inputs=None):
    job = prepared['job']
    models = _native_model_pins(job)
    snapshot = snapshot_for_job(LIMITS, job, provider_inputs,
        native_models=models, native_runtime=native_runtime_requirements(),
        native_workflow_sources=_native_workflow_sources(job),
        native_host_lock_identity=_native_host_lock_identity(models))
    job['contribution_snapshot'] = {'document': snapshot.as_dict(), 'digest': snapshot.digest}
    return {key: prepared[key] for key in ('assets', 'occurrence_bindings', 'request_digest')}


def _compile_pair(tmp_path, a='left', b='right'):
    prepared = _prepare(tmp_path, _pair_inputs(_pair_provider(a=a, b=b)))
    result = compile_job(prepared['job'],
                         {key: prepared[key] for key in ('assets', 'occurrence_bindings', 'request_digest')},
                         tmp_path / f'compiled-{a}-{b}')
    return prepared, result


def _api(result):
    from vibecomfy.cli_loader import load_workflow_any
    return load_workflow_any(result['workflow']['workflow.py']['path']).compile(
        'api', run_inputs=result['workflow_inputs'])


def _reducer(graph):
    ids = [key for key in graph if key.startswith('socket_fixture_pair_')]
    assert len(ids) == 1, ids
    return graph[ids[0]]


def _samplers(graph):
    return [row for row in graph.values() if row['class_type'] == 'SamplerCustomAdvanced']


def test_two_real_handles_feed_one_sampler_without_the_default_join(tmp_path):
    prepared, result = _compile_pair(tmp_path, 'left', 'right')
    graph = _api(result)
    reducer = _reducer(graph)
    assert reducer['class_type'] == PAIR_CLASS
    assert reducer['inputs']['first'] == ['target', 0]
    assert reducer['inputs']['second'] == ['target_1', 0]
    assert reducer['inputs']['first'] != reducer['inputs']['second']
    assert graph['target']['class_type'] == 'MiniMaxH3ReferenceToVideo'
    assert graph['target_1']['class_type'] == 'MiniMaxH3ReferenceToVideo'
    assert 'branch_join_1' not in graph
    assert not any(row['class_type'] == 'ConditioningCombine' for row in graph.values())
    guider = next(row for row in graph.values() if row['class_type'] == 'BasicGuider')
    assert guider['inputs']['conditioning'] == ['socket_fixture_pair_apply', 0]
    samplers = _samplers(graph)
    assert len(samplers) == 1
    assert samplers[0]['inputs']['latent_image'] == ['target', 1]
    assert prepared['job']['branches'] == [{'id': 'left', 'encoder': 'Omni'},
                                           {'id': 'right', 'encoder': 'Omni'}]


def test_swapping_roles_swaps_only_the_reducer_inputs(tmp_path):
    prepared_a, result_a = _compile_pair(tmp_path, 'left', 'right')
    prepared_b, result_b = _compile_pair(tmp_path, 'right', 'left')
    graph_a, graph_b = _api(result_a), _api(result_b)
    assert _reducer(graph_a)['inputs'] == {'first': ['target', 0], 'second': ['target_1', 0]}
    assert _reducer(graph_b)['inputs'] == {'first': ['target_1', 0], 'second': ['target', 0]}
    assert set(graph_a) == set(graph_b)
    assert graph_a['target']['class_type'] == graph_b['target']['class_type'] == 'MiniMaxH3ReferenceToVideo'
    assert graph_a['target_1']['class_type'] == graph_b['target_1']['class_type'] == 'MiniMaxH3ReferenceToVideo'
    assert _samplers(graph_a)[0]['inputs']['latent_image'] == ['target', 1]
    assert _samplers(graph_b)[0]['inputs']['latent_image'] == ['target', 1]
    assert prepared_a['job']['branches'] == prepared_b['job']['branches']
    assert [key for key in graph_a if graph_a[key] != graph_b[key]] == ['socket_fixture_pair_apply']
    stripped_a = {**graph_a, 'socket_fixture_pair_apply': {
        **graph_a['socket_fixture_pair_apply'], 'inputs': None}}
    stripped_b = {**graph_b, 'socket_fixture_pair_apply': {
        **graph_b['socket_fixture_pair_apply'], 'inputs': None}}
    assert stripped_a == stripped_b


def test_duplicate_pair_target_is_refused_at_admission(tmp_path):
    with pytest.raises(ValueError, match='duplicate pair target left'):
        _prepare(tmp_path, _pair_inputs(_pair_provider(a='left', b='left')))


@pytest.mark.parametrize('inputs', [
    {'first': {'source': 'conditioning_a'}, 'second': {'source': 'conditioning_a'}},
    {'first': {'source': 'conditioning_a'}},
])
def test_pair_lowering_must_bind_each_compiler_input_once(tmp_path, inputs):
    provider = _pair_provider()
    fields = thaw(provider.fields)
    fields['lowerings'][0]['inputs'] = inputs
    with pytest.raises(ValueError, match='requires exactly compiler inputs'):
        _prepare(tmp_path, _pair_inputs(replace(provider, fields=fields)))


def test_pair_lowering_refuses_a_third_input(tmp_path):
    provider = _pair_provider()
    fields = thaw(provider.fields)
    fields['ports']['extra'] = 'FLOAT'
    fields['lowerings'][0]['inputs']['extra'] = {'value': 0.5}
    with pytest.raises(ValueError, match='once each, on two ports'):
        _prepare(tmp_path, _pair_inputs(replace(provider, fields=fields)))


def test_pair_naming_an_absent_branch_is_refused(tmp_path):
    prepared = _prepare(tmp_path, _pair_inputs(_pair_provider()))
    prepared['job']['branches'] = [{'id': 'omni', 'encoder': 'Omni'}]
    bindings = _admit(prepared, _pair_inputs(_pair_provider()))
    destination = tmp_path / 'refused'
    with pytest.raises(ValueError, match='absent or ambiguous'):
        compile_job(prepared['job'], bindings, destination)
    assert not destination.exists()


def test_pair_job_with_a_third_branch_is_refused(tmp_path):
    prepared = _prepare(tmp_path, _pair_inputs(_pair_provider()))
    prepared['job']['branches'] = [{'id': 'left', 'encoder': 'Omni'},
                                    {'id': 'right', 'encoder': 'Omni'},
                                    {'id': 'extra', 'encoder': 'Omni'}]
    bindings = _admit(prepared, _pair_inputs(_pair_provider()))
    destination = tmp_path / 'refused'
    with pytest.raises(ValueError, match='exactly two branches'):
        compile_job(prepared['job'], bindings, destination)
    assert not destination.exists()


def test_pair_job_with_a_first_frame_branch_is_refused(tmp_path):
    prepared = _prepare(tmp_path, _pair_inputs(_pair_provider()))
    prepared['job']['branches'] = [{'id': 'left', 'encoder': 'Omni'},
                                   {'id': 'right', 'encoder': 'FirstFrame'}]
    bindings = _admit(prepared, _pair_inputs(_pair_provider()))
    destination = tmp_path / 'refused'
    with pytest.raises(ValueError, match='use Omni'):
        compile_job(prepared['job'], bindings, destination)
    assert not destination.exists()


@pytest.mark.parametrize('report', ['joined', 'first'])
def test_report_must_be_a_string_output_other_than_the_join(tmp_path, report):
    with pytest.raises(ValueError, match='report must name one declared STRING output'):
        _prepare(tmp_path, _pair_inputs(_pair_provider(report=report)))


@pytest.mark.parametrize('change', [{'pair': {'a': 'left', 'b': 'right'}}, {'report': 'joined'}])
def test_pair_and_report_belong_only_to_a_pair_lowering(tmp_path, change):
    provider = _conditioning_provider(**change)
    with pytest.raises(ValueError, match='only a conditioning_pair lowering names a pair or report'):
        _prepare(tmp_path, _pair_inputs(provider))


def test_a_pair_lowering_cannot_select_a_branch_stage(tmp_path):
    with pytest.raises(ValueError, match='only conditioning lowerings select a branch stage'):
        _prepare(tmp_path, _pair_inputs(_pair_provider(stage='post_join')))


def test_two_pair_providers_are_refused_as_two_writers(tmp_path):
    providers = (_pair_provider(), _pair_provider(ident='fixture.pair2'))
    with pytest.raises(ValueError, match='two conditioning_pair writers'):
        _prepare(tmp_path, _pair_inputs(*providers))


def test_one_report_path_is_projected_into_the_settled_view(tmp_path):
    from generation.stages import _resolved_job_view

    prepared, result = _compile_pair(tmp_path, 'left', 'right')
    assembly = result['socket_assembly']
    assert assembly['pair']['report'] == 'report'
    assert assembly['pair']['node_id'] == 'socket_fixture_pair_apply'
    assert len(assembly['calls']) == 1
    assert assembly['calls'][0]['node_id'] == 'socket_fixture_pair_apply'
    assert assembly['calls'][0]['outputs'] == ['joined', 'report']
    view = _resolved_job_view(prepared, {
        'socket_assembly': assembly, 'compilation_digest': 'digest',
        'capabilities': {}, 'workflow_inputs': result['workflow_inputs']})
    assert view['pair_join'] == {
        'provider': 'fixture.pair', 'lowering': 'apply',
        'roles': {'A': 'left', 'B': 'right'}, 'node_id': 'socket_fixture_pair_apply',
        'report': {'node_id': 'socket_fixture_pair_apply', 'output': 'report'}}
    assert [row for row in view.values() if isinstance(row, dict) and 'report' in row] == [view['pair_join']]


def test_pair_branches_are_sorted_by_id_for_both_role_orders():
    forward = pair_branches(_pair_inputs(_pair_provider(a='left', b='right')))
    swapped = pair_branches(_pair_inputs(_pair_provider(a='right', b='left')))
    assert forward == swapped == ({'id': 'left', 'encoder': 'Omni'}, {'id': 'right', 'encoder': 'Omni'})
    assert pair_branches(ProviderInputs()) is None
    assert pair_branches(_pair_inputs(_conditioning_provider())) is None
