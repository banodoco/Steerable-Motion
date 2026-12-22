"""SM-2: provider-neutral occurrence contract, discovery fixtures and validator.

The tests freeze three things the next provider depends on:

* discovery - which provider packs implement ``reference.strength@1`` and which
  components each one addresses, derived only from admitted YAML metadata;
* the expected-revision edit loop - a saved choice, its preview and its receipt,
  refused once the shot revision has moved; and
* the public validator - the single place that decides whether an operation
  declaration is well formed, pack-owned and safely local.

Nothing here loads provider code. Every fact comes from an admitted manifest.
"""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers import reference_contract as rc  # noqa: E402
from providers.contributions import ProviderContribution, assemble_snapshot  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
PROVIDER_DIR = FIXTURES / 'providers'
EXAMPLE = ROOT / 'docs/examples/reference-strength.json'

# The host never imports provider code, so the working snapshot needs a table.
# One `compiles` row is enough; a row per advertised capability is not required.
LIMITS = {'prompt': {'status': 'compiles', 'node_requirements': [],
                     'footprint': {'writes': [], 'requirements': [], 'refuses': [], 'cost': 0}}}


def load_provider(name, mutate=None):
    """Read one manifest exactly as admission would: YAML metadata, no imports."""
    raw = yaml.safe_load((PROVIDER_DIR / name).read_text(encoding='utf-8'))
    identifier = raw.pop('id')
    api = raw.pop('api')
    if mutate is not None:
        mutate(raw)
    return ProviderContribution(identifier, api,
        {'pack': identifier.split('.', 1)[0], 'version': '1', 'digest': 'a' * 12}, raw)


def snapshot_of(*providers):
    return assemble_snapshot(LIMITS, list(providers))


def example():
    return json.loads(EXAMPLE.read_text(encoding='utf-8'))


def bindings_from(fixture):
    """Index the worked shot's resolved projection, as the compiler would."""
    return [{"input_id": row['input_id'], "component": row['component'],
             "occurrence": row['occurrence'], "port": row['port'], "slot": row['slot']}
            for row in fixture['resolved_references']]


class DiscoveryTests(unittest.TestCase):
    """The frozen discovery fixtures: two equal implementations and one narrower."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = snapshot_of(load_provider('ramp-strength.yaml'),
                                   load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))

    def test_two_same_intent_providers_share_one_operation(self):
        index = rc.operation_index(self.snapshot.document)
        entry = index['reference.strength@1']
        self.assertEqual(entry['operation'], rc.OPERATION)
        self.assertEqual(entry['version'], 1)
        self.assertEqual(entry['schema'], example()['schema'])
        self.assertEqual(entry['default'], example()['default'])
        providers = [choice['provider'] for choice in entry['choices']]
        self.assertEqual(providers, ['alternate.strength', 'imagecut.cutout', 'ramp.strength'])
        # Two of them address every component; equivalence is declared, not assumed.
        full = [c for c in entry['choices'] if c['components'] == list(rc.COMPONENTS)]
        self.assertEqual([c['provider'] for c in full], ['alternate.strength', 'ramp.strength'])
        digests = {c['provider']: c['digest'] for c in entry['choices']}
        self.assertEqual(len(set(digests.values())), 3)

    def test_operation_index_is_declared_not_imported(self):
        entry = rc.operation_index(self.snapshot.document)['reference.strength@1']
        for choice in entry['choices']:
            self.assertEqual(choice['digest'], example()['digests'][choice['provider']])

    def test_distinct_image_only_provider_narrows_components(self):
        entry = rc.operation_index(self.snapshot.document)['reference.strength@1']
        image_only = [c for c in entry['choices'] if c['components'] == ['image']]
        self.assertEqual([c['provider'] for c in image_only], ['imagecut.cutout'])

    def test_shared_snapshot_carries_the_frozen_index(self):
        operations = self.snapshot.as_dict()['operations']
        self.assertEqual(sorted(operations), ['reference.strength@1'])
        self.assertEqual([c['provider'] for c in operations['reference.strength@1']['choices']],
                         example()['choices'])
        # The admitted snapshot is the shared object, not a template per client.
        with self.assertRaises(TypeError):
            self.snapshot.document['operations']['reference.strength@1']['schema']['minimum'] = 0.5

    def test_one_operation_cannot_declare_two_value_schemas(self):
        def rival(raw):
            raw['occurrences'][0]['schema'] = {'type': 'number', 'minimum': 0, 'maximum': 2}
        with self.assertRaises(rc.ReferenceContractError) as caught:
            snapshot_of(load_provider('ramp-strength.yaml'),
                        load_provider('alternate-strength.yaml', rival)).as_dict()
        self.assertIn('different value schema', str(caught.exception))

    def test_provider_kind_must_be_a_declared_capability(self):
        def stray(raw):
            raw['occurrences'][0]['kind'] = 'ramp.missing'
        with self.assertRaises(rc.ReferenceContractError) as caught:
            snapshot_of(load_provider('ramp-strength.yaml', stray)).as_dict()
        self.assertIn('declared capability', str(caught.exception))


class DiscoveryQueryTests(unittest.TestCase):
    """Discovery is a query over the frozen index, independent of the client."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = snapshot_of(load_provider('ramp-strength.yaml'),
                                   load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))
        cls.frozen = example()

    def query(self, **overrides):
        base = {"host": "steerable_motion", "entry": "h3", "operation": "reference.strength",
                "version": 1, "shot_occurrence": "shot-7", "input_id": "street",
                "component": "image"}
        base.update(overrides)
        return base

    def test_discover_matches_the_published_example(self):
        result = rc.discover(self.snapshot, self.query())
        self.assertEqual(result['choices'], self.frozen['choices'])
        self.assertEqual(result['schema'], self.frozen['schema'])
        self.assertEqual(result['default'], self.frozen['default'])
        self.assertEqual(result['selection_revision'], self.frozen['selection_revision'])

    def test_selection_revision_tracks_the_choices_not_the_shot(self):
        one = rc.discover(self.snapshot, self.query())
        other = rc.discover(self.snapshot, self.query(input_id='motion'))
        self.assertEqual(one['selection_revision'], other['selection_revision'])
        self.assertEqual(one['choices'], other['choices'])

    def test_discovery_excludes_providers_the_component_cannot_use(self):
        result = rc.discover(self.snapshot, self.query(component='soundtrack'))
        self.assertEqual(result['choices'], self.frozen['soundtrack_choices'])

    def test_unknown_component_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.discover(self.snapshot, self.query(component='depth'))
        self.assertIn('component', str(caught.exception))

    def test_unadvertised_operation_or_version_is_refused(self):
        for overrides in ({'operation': 'reference.motion'}, {'version': 2}):
            with self.assertRaises(rc.ReferenceContractError):
                rc.discover(self.snapshot, self.query(**overrides))

    def test_unknown_host_or_entry_is_refused(self):
        for overrides in ({'host': 'other_host'}, {'entry': 'other_entry'}):
            with self.assertRaises(rc.ReferenceContractError):
                rc.discover(self.snapshot, self.query(**overrides))


class ExpectedRevisionEditTests(unittest.TestCase):
    """The expected-revision edit fixture: save, preview and receipt, then refusal."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = snapshot_of(load_provider('ramp-strength.yaml'),
                                   load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))
        cls.frozen = example()
        cls.bindings = bindings_from(cls.frozen)

    def edit(self, **overrides):
        base = dict(self.frozen['edit'])
        base.update(overrides)
        return base

    def test_edit_saved_preview_receipt_match_the_frozen_example(self):
        discovery = rc.discover(self.snapshot, {
            "host": "steerable_motion", "entry": "h3", "operation": "reference.strength",
            "version": 1, "shot_occurrence": "shot-7", "input_id": "street",
            "component": "image"})
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        self.assertEqual(discovery['selection_revision'], self.frozen['selection_revision'])
        self.assertEqual(saved, self.frozen['saved'])
        preview = rc.project_preview(saved, self.bindings)
        self.assertEqual(preview, self.frozen['preview'])
        self.assertEqual(preview['values'][0]['slot'], '<Picture 2>')
        self.assertEqual(preview['values'][0]['port'], 'ref_images.ref_image_1')
        self.assertEqual(rc.confirm_receipt(self.snapshot, preview, self.bindings),
                         self.frozen['receipt'])

    def test_stale_expected_revision_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.apply_edit(self.snapshot, self.edit(expected_revision=self.frozen['stale_revision']),
                          revision=self.frozen['revision'], tag_bindings=self.bindings)
        message = str(caught.exception)
        self.assertIn(self.frozen['stale_revision'], message)
        self.assertIn(self.frozen['revision'], message)

    def test_missing_expected_revision_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.apply_edit(self.snapshot, self.edit(expected_revision=None),
                          revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('expected revision', str(caught.exception))

    def test_value_outside_the_declared_schema_is_refused(self):
        for value in (1.5, -0.1):
            with self.assertRaises(rc.ReferenceContractError) as caught:
                rc.apply_edit(self.snapshot, self.edit(value=value),
                              revision=self.frozen['revision'], tag_bindings=self.bindings)
            self.assertIn('value is invalid', str(caught.exception))

    def test_unadmitted_provider_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.apply_edit(self.snapshot, self.edit(provider='ghost.strength'),
                          revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('admitted provider', str(caught.exception))

    def test_provider_that_cannot_use_the_component_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.apply_edit(self.snapshot, self.edit(provider='imagecut.cutout', component='soundtrack'),
                          revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('soundtrack', str(caught.exception))

    def test_unbound_input_id_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.apply_edit(self.snapshot, self.edit(input_id='nowhere'),
                          revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('nowhere', str(caught.exception))

    def test_receipt_refuses_when_the_implementation_moved(self):
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        preview = rc.project_preview(saved, self.bindings)
        drifted = dict(preview, digest='0' * 12)
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.confirm_receipt(self.snapshot, drifted, self.bindings)
        self.assertIn('digest drifted', str(caught.exception))

    def test_receipt_refuses_a_rebound_port(self):
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        preview = rc.project_preview(saved, self.bindings)
        moved = [dict(row) for row in self.bindings]
        moved[1]['port'] = 'ref_images.ref_image_0'
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.confirm_receipt(self.snapshot, preview, moved)
        self.assertIn('resolved port changed', str(caught.exception))

    def test_saved_choice_round_trips_independently_of_the_shot(self):
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        self.assertEqual(rc.confirm_receipt(self.snapshot, rc.project_preview(saved, self.bindings),
                                            self.bindings)['applied'], True)
        self.assertEqual([row['value'] for row in saved['values']], [self.frozen['edit']['value']])


class ExpectedRevisionFixtureTests(unittest.TestCase):
    """The checked-in revision fixture drives every provider and component."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = snapshot_of(load_provider('ramp-strength.yaml'),
                                   load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))
        cls.frozen = json.loads((FIXTURES / 'reference_revisions.json').read_text(encoding='utf-8'))
        cls.bindings = bindings_from(example())

    def test_fixture_matches_the_published_example(self):
        self.assertEqual(self.frozen['operation'], rc.OPERATION)
        self.assertEqual(self.frozen['revision'], example()['revision'])
        self.assertEqual(self.frozen['selection_revision'], example()['selection_revision'])
        self.assertEqual(self.frozen['providers'], example()['digests'])

    def test_current_revision_applies_and_the_stale_one_is_refused(self):
        for provider, digest in self.frozen['providers'].items():
            if digest != example()['digests']['ramp.strength']:
                continue
            for component in self.frozen['components']:
                binding = next(row for row in self.bindings if row['component'] == component)
                edit = {"shot_occurrence": "shot-7", "input_id": binding['input_id'],
                        "request_id": f"edit-{component}",
                        "component": component, "operation": rc.OPERATION, "version": 1,
                        "provider": provider,
                        "selection_revision": self.frozen['selection_revision'],
                        "value": self.frozen['values'][component]}
                saved = rc.apply_edit(self.snapshot, dict(edit, expected_revision=self.frozen['revision']),
                                      revision=self.frozen['revision'], tag_bindings=self.bindings)
                self.assertEqual(saved['values'][0]['value'], self.frozen['values'][component])
                with self.assertRaises(rc.ReferenceContractError) as caught:
                    rc.apply_edit(self.snapshot, dict(edit, expected_revision=self.frozen['stale_revision']),
                                  revision=self.frozen['revision'], tag_bindings=self.bindings)
                self.assertIn(self.frozen['stale_revision'], str(caught.exception))

    def test_every_fixture_provider_is_admitted_for_the_operation(self):
        entry = rc.operation_index(self.snapshot.document)['reference.strength@1']
        admitted = {choice['provider'] for choice in entry['choices']}
        self.assertEqual(admitted, set(self.frozen['providers']))


class SelectionRecomputeTests(unittest.TestCase):
    """`apply_edit` recomputes the offered selection instead of trusting it."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = snapshot_of(load_provider('ramp-strength.yaml'),
                                   load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))
        cls.frozen = example()
        cls.bindings = bindings_from(cls.frozen)

    def edit(self, **overrides):
        base = dict(self.frozen['edit'])
        base.update(overrides)
        return base

    def query(self, **overrides):
        base = {"host": "steerable_motion", "entry": "h3", "operation": "reference.strength",
                "version": 1, "shot_occurrence": "shot-7", "input_id": "motion",
                "component": "video"}
        base.update(overrides)
        return base

    def refused(self, snapshot, edit, **kwargs):
        """Return the refusal message; nothing may be saved before it."""
        outcome = []
        with self.assertRaises(rc.ReferenceContractError) as caught:
            outcome.append(rc.apply_edit(snapshot, edit, **kwargs))
        self.assertEqual(outcome, [])
        return str(caught.exception)

    def bindings_with(self, input_id, component, **changes):
        rows = [dict(row) for row in self.bindings]
        for row in rows:
            if (row['input_id'], row['component']) == (input_id, component):
                row.update(changes)
        return rows

    def save(self, snapshot, selection_revision, component, value, request_id):
        return rc.apply_edit(
            snapshot, self.edit(input_id='motion', component=component, value=value,
                                request_id=request_id, selection_revision=selection_revision),
            revision=self.frozen['revision'], tag_bindings=self.bindings)

    def test_a_moved_shot_occurrence_is_refused(self):
        message = self.refused(self.snapshot, self.edit(shot_occurrence='shot-8'),
                               revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('no longer matches', message)

    def test_a_changed_admitted_inventory_is_refused(self):
        narrowed = snapshot_of(load_provider('ramp-strength.yaml'),
                               load_provider('alternate-strength.yaml'))
        message = self.refused(narrowed, self.edit(),
                               revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('no longer matches', message)

    def test_an_unadmitted_provider_is_refused(self):
        without_ramp = snapshot_of(load_provider('alternate-strength.yaml'),
                                   load_provider('image-cutout.yaml'))
        message = self.refused(without_ramp, self.edit(provider='ramp.strength'),
                               revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('admitted provider', message)

    def test_a_forged_selection_revision_is_refused(self):
        message = self.refused(self.snapshot, self.edit(selection_revision='0' * 12),
                               revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertIn('no longer matches', message)

    def test_a_replaced_source_or_node_is_refused(self):
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        moved = self.bindings_with('street', 'image', occurrence='occ-street-2')
        message = self.refused(self.snapshot, self.edit(request_id='edit-10'),
                               revision=self.frozen['revision'], tag_bindings=moved,
                               active=[saved])
        self.assertIn('replaced', message)
        moved = self.bindings_with('street', 'image', port='ref_images.ref_image_5')
        message = self.refused(self.snapshot, self.edit(request_id='edit-11'),
                               revision=self.frozen['revision'], tag_bindings=moved,
                               active=[saved])
        self.assertIn('replaced', message)
        removed = [row for row in self.bindings
                   if (row['input_id'], row['component']) != ('street', 'image')]
        message = self.refused(self.snapshot, self.edit(request_id='edit-12'),
                               revision=self.frozen['revision'], tag_bindings=removed,
                               active=[saved])
        self.assertTrue('bound occurrence' in message or 'replaced' in message, message)

    def test_a_replacement_cannot_split_the_active_input(self):
        def video_only(raw):
            raw['occurrences'][0]['components'] = ['video']
        narrow = load_provider('alternate-strength.yaml', video_only)
        snapshot = snapshot_of(load_provider('ramp-strength.yaml'), narrow,
                               load_provider('image-cutout.yaml'))
        revision = rc.discover(snapshot, self.query())['selection_revision']
        active = [self.save(snapshot, revision, 'video', 0.3, 'edit-20'),
                  self.save(snapshot, revision, 'soundtrack', 0.45, 'edit-21')]
        message = self.refused(
            snapshot, self.edit(input_id='motion', component='video', value=0.6,
                                provider='alternate.strength', request_id='edit-22',
                                selection_revision=revision),
            revision=self.frozen['revision'], tag_bindings=self.bindings, active=active)
        self.assertIn('cannot replace', message)
        self.assertIn('soundtrack', message)

    def test_a_supported_replacement_carries_the_active_components(self):
        active = [self.save(self.snapshot, self.frozen['selection_revision'], 'video', 0.3, 'edit-30'),
                  self.save(self.snapshot, self.frozen['selection_revision'], 'soundtrack', 0.45, 'edit-31')]
        result = rc.apply_edit(
            self.snapshot, self.edit(input_id='motion', component='video', value=0.9,
                                     provider='alternate.strength', request_id='edit-32'),
            revision=self.frozen['revision'], tag_bindings=self.bindings, active=active)
        self.assertEqual(result['binding']['provider'], 'alternate.strength')
        self.assertEqual([row['component'] for row in result['values']], ['video', 'soundtrack'])
        self.assertEqual([row['value'] for row in result['values']], [0.9, 0.45])
        for row in result['values']:
            self.assertEqual(row['occurrence'], 'occ-motion')

    def test_the_saved_revision_does_not_echo_the_submitted_selection(self):
        saved = rc.apply_edit(self.snapshot, self.edit(), revision=self.frozen['revision'],
                              tag_bindings=self.bindings)
        self.assertEqual(saved['revision'], self.frozen['saved']['revision'])
        self.assertNotEqual(saved['revision'], self.frozen['selection_revision'])
        two = snapshot_of(load_provider('ramp-strength.yaml'),
                          load_provider('alternate-strength.yaml'))
        revision = rc.discover(two, self.query())['selection_revision']
        other = rc.apply_edit(two, self.edit(selection_revision=revision),
                              revision=self.frozen['revision'], tag_bindings=self.bindings)
        self.assertNotEqual(other['revision'], saved['revision'])


class ValidatorTests(unittest.TestCase):
    """`validate_occurrence_declaration` is the public validator for the next provider."""

    def manifest(self):
        raw = yaml.safe_load((PROVIDER_DIR / 'ramp-strength.yaml').read_text(encoding='utf-8'))
        raw.pop('id')
        raw.pop('api')
        return raw

    def declaration(self):
        return self.manifest()['occurrences'][0]

    def test_accepts_the_published_strength_example(self):
        row = rc.validate_occurrence_declaration('ramp.pack', self.declaration())
        self.assertEqual(row['operation'], rc.OPERATION)
        self.assertEqual(row['version'], 1)
        self.assertEqual(row['kind'], 'ramp.strength')
        self.assertEqual(row['components'], rc.COMPONENTS)
        self.assertEqual(row['schema'], example()['schema'])
        self.assertEqual(row['default'], example()['default'])

    def test_refuses_unknown_fields(self):
        declaration = dict(self.declaration(), surprise=True)
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', declaration)
        self.assertIn('unknown fields', str(caught.exception))

    def test_refuses_missing_fields(self):
        declaration = dict(self.declaration())
        declaration.pop('schema')
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', declaration)
        self.assertIn('missing', str(caught.exception))

    def test_refuses_a_kind_from_another_pack(self):
        declaration = dict(self.declaration(), kind='other.strength')
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', declaration)
        self.assertIn('owned by pack', str(caught.exception))

    def test_refuses_an_unqualified_or_unowned_provider(self):
        for owner in ('ramp', 'ramp.pack ', ''):
            with self.assertRaises(rc.ReferenceContractError):
                rc.validate_occurrence_declaration(owner, self.declaration())

    def test_refuses_a_non_object_declaration(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', ['reference.strength'])
        self.assertIn('object', str(caught.exception))

    def test_refuses_an_unknown_component_or_empty_list(self):
        for components in (['depth'], []):
            declaration = dict(self.declaration(), components=components)
            with self.assertRaises(rc.ReferenceContractError) as caught:
                rc.validate_occurrence_declaration('ramp.pack', declaration)
            self.assertIn('component', str(caught.exception))

    def test_refuses_an_external_schema_reference(self):
        declaration = dict(self.declaration(),
                           schema={'$ref': 'https://example.invalid/strength.json'})
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', declaration)
        self.assertIn('inside the manifest', str(caught.exception))

    def test_refuses_a_non_positive_version(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', dict(self.declaration(), version=0))
        self.assertIn('version', str(caught.exception))

    def test_refuses_a_default_that_violates_the_schema(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', dict(self.declaration(), default=3))
        self.assertIn('default', str(caught.exception))

    def test_refuses_an_invalid_json_schema(self):
        declaration = dict(self.declaration(), schema={'type': 'nonsense'})
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_occurrence_declaration('ramp.pack', declaration)
        self.assertIn('JSON Schema', str(caught.exception))

    def test_refuses_a_duplicated_occurrence(self):
        raw = self.manifest()
        raw['occurrences'] = [raw['occurrences'][0], dict(raw['occurrences'][0])]
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_provider_occurrences('ramp.pack', raw)
        self.assertIn('duplicate occurrence', str(caught.exception))

    def test_provider_occurrences_must_be_an_array(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.validate_provider_occurrences('ramp.pack', {'occurrences': {}})
        self.assertIn('array', str(caught.exception))

    def test_the_published_docs_example_validates(self):
        text = (ROOT / 'docs/provider-example.md').read_text(encoding='utf-8')
        blocks = re.findall(r"```yaml\n(.*?)```", text, re.S)
        declaration = yaml.safe_load(blocks[1])['occurrences'][0]
        row = rc.validate_occurrence_declaration('example.pack', declaration)
        self.assertEqual(row['kind'], 'example.strength')

    def test_command_line_validator_accepts_and_refuses(self):
        manifest = str(PROVIDER_DIR / 'ramp-strength.yaml')
        accepted = subprocess.run([sys.executable, '-m', 'providers.reference_contract', manifest],
                                  cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(json.loads(accepted.stdout)[0]['kind'], 'ramp.strength')
        raw = yaml.safe_load(Path(manifest).read_text(encoding='utf-8'))
        raw['occurrences'][0]['kind'] = 'ramp.missing'
        with tempfile.TemporaryDirectory() as scratch:
            broken = Path(scratch) / 'provider-broken.yaml'
            broken.write_text(yaml.safe_dump(raw), encoding='utf-8')
            refused = subprocess.run(
                [sys.executable, '-m', 'providers.reference_contract', str(broken)],
                cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn('not a declared capability', refused.stderr)


class TagBindingsProjectionTests(unittest.TestCase):
    """The extended `tag_bindings` projection resolves occurrences for edits."""

    def setUp(self):
        from h3.generation import LIMITS as HOST_LIMITS
        from providers.contributions import snapshot_for_job
        job = {
            "canvas": {"width": 64, "height": 64, "frames": 24, "fps": 24},
            "placed": [], "grants": [],
            "conditioning": [
                {"occurrence": "occ-actor", "id": "actor", "asset": "actor.png",
                 "modality": "image", "use": "conditioning"},
                {"occurrence": "occ-street", "id": "street", "asset": "street.png",
                 "modality": "image", "use": "conditioning"},
                {"occurrence": "occ-motion", "id": "motion", "asset": "blockout.mp4",
                 "modality": "video", "use": "conditioning"},
                {"occurrence": "occ-voice", "id": "voice", "asset": "voice.wav",
                 "modality": "audio", "use": "conditioning"},
            ],
            "prompt": "A shot", "model": {}, "sampling": {"steps": 8},
        }
        snapshot = snapshot_for_job(HOST_LIMITS, job)
        job['contribution_snapshot'] = {'document': snapshot.as_dict(), 'digest': snapshot.digest}
        self.job = job
        self.preparation = {"job": job, "mask_schedule": {},
                            "intent_digest": "a" * 64, "job_digest": "b" * 64}
        self.compilation = {
            "capabilities": {"conditioning": [
                {"occurrence": "occ-street", "modality": "image", "trim": None, "tag": "<Picture 1>",
                 "input_binding": {"binding": "reference_0", "port": "ref_images.ref_image_0"}},
                {"occurrence": "occ-motion", "modality": "video", "trim": None, "tag": "<Video 1>",
                 "input_binding": {"binding": "reference_1", "port": "ref_videos.ref_video_0",
                                   "soundtrack": {"port": "ref_video_audios.ref_video_audio_0",
                                                  "tag": "<Audio 1>"}}},
                {"occurrence": "occ-voice", "modality": "audio", "trim": None, "tag": "<Audio 2>",
                 "input_binding": {"binding": "reference_2", "port": "ref_audios.ref_audio_0"}},
            ]},
            "workflow_inputs": {"prompt": "A shot"},
            "compilation_digest": "0" * 64,
        }

    def view(self):
        from generation.stages import _resolved_job_view
        return _resolved_job_view(self.preparation, self.compilation)

    def test_tag_bindings_stay_the_shared_flat_rows(self):
        # SM-2 extends this projection; it does not rewrite it. The compiler's
        # existing flat rows keep their shape exactly.
        rows = self.view()['tag_bindings']
        self.assertEqual(rows, [
            {"tag": "<Picture 1>", "occurrence": "occ-street", "input_id": "street",
             "component": "image", "modality": "image", "soundtrack": False,
             "port": "ref_images.ref_image_0", "for": None},
            {"tag": "<Video 1>", "occurrence": "occ-motion", "input_id": "motion",
             "component": "video", "modality": "video", "soundtrack": False,
             "port": "ref_videos.ref_video_0", "for": None},
            {"tag": "<Audio 1>", "occurrence": "occ-motion", "input_id": "motion",
             "component": "soundtrack", "modality": "audio", "soundtrack": True,
             "port": "ref_video_audios.ref_video_audio_0", "for": None},
            {"tag": "<Audio 2>", "occurrence": "occ-voice", "input_id": "voice",
             "component": "audio", "modality": "audio", "soundtrack": False,
             "port": "ref_audios.ref_audio_0", "for": None},
        ])

    def test_occurrence_bindings_add_the_stable_identity(self):
        rows = self.view()['occurrence_bindings']
        self.assertEqual(rows, [
            {"input_id": "motion", "component": "soundtrack", "occurrence": "occ-motion",
             "port": "ref_video_audios.ref_video_audio_0", "slot": "<Audio 1>", "for": None},
            {"input_id": "motion", "component": "video", "occurrence": "occ-motion",
             "port": "ref_videos.ref_video_0", "slot": "<Video 1>", "for": None},
            {"input_id": "street", "component": "image", "occurrence": "occ-street",
             "port": "ref_images.ref_image_0", "slot": "<Picture 1>", "for": None},
            {"input_id": "voice", "component": "audio", "occurrence": "occ-voice",
             "port": "ref_audios.ref_audio_0", "slot": "<Audio 2>", "for": None},
        ])

    def test_the_projection_feeds_the_contract_directly(self):
        index = rc.occurrence_index(self.view()['occurrence_bindings'])
        self.assertEqual(index[('street', 'image')]['occurrence'], 'occ-street')
        self.assertEqual(index[('motion', 'video')]['slot'], '<Video 1>')
        self.assertEqual(index[('motion', 'soundtrack')]['slot'], '<Audio 1>')
        self.assertEqual(index[('voice', 'audio')]['occurrence'], 'occ-voice')

    def test_two_occurrences_of_one_file_keep_distinct_keys(self):
        bindings = self.view()['occurrence_bindings']
        index = rc.occurrence_index(bindings)
        self.assertEqual(set(index), {('street', 'image'), ('motion', 'video'),
                                      ('motion', 'soundtrack'), ('voice', 'audio')})


class OccurrenceIndexRefusalTests(unittest.TestCase):
    """The projection is a compiler invariant: a contradiction is refused."""

    def test_a_component_cannot_bind_two_ports(self):
        rows = [{"input_id": "street", "component": "image", "occurrence": "occ-street",
                 "port": "ref_images.ref_image_0", "slot": None},
                {"input_id": "street", "component": "image", "occurrence": "occ-street",
                 "port": "ref_images.ref_image_1", "slot": None}]
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.occurrence_index(rows)
        self.assertIn('component', str(caught.exception))

    def test_an_incomplete_row_is_refused(self):
        with self.assertRaises(rc.ReferenceContractError) as caught:
            rc.occurrence_index([{"input_id": "street", "component": "image"}])
        self.assertIn('incomplete', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
