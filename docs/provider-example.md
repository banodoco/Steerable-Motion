# Minimal `steerable_motion.provider` example

Steerable Motion declares one data-only provider point. The host publishes the
contract; provider packs contribute YAML metadata only (no code is loaded for
admission).

| Contract fact | Value |
| --- | --- |
| Point declaration | `extensions/points/provider.yaml` |
| Schema | `extensions/points/provider.schema.json` |
| Version | `1` (`min_supported: 1`) |
| Side / cardinality | `agent` / `many` |
| Effects | `none` |
| Protocol | `data` |

A provider pack places one manifest per capability under
`extensions/steerable_motion.provider/` in its own pack. Admission reads the
metadata, checks conflicts against the builtin snapshot, and binds the selected
contributions. The host never imports provider code to list or admit a job.

The smallest useful contribution restricts frames instead of drawing nodes.
It declares no sockets or lowerings, only mask claims with clocks and a
parameter schema:

```yaml
id: example.mask_restrictor
api: 1
sockets: []
nodes: []
ports: {}
parameters_schema:
  type: object
  additionalProperties: false
  properties:
    first:
      type: array
      items: {type: integer}
      default: [2, 10]
clocks:
  first:
    clock: mask_time
    space: frames
    kept_policy: allow
    unsampled_policy: refuse
footprint:
  writes: []
  requirements: []
  refuses: []
  cost: 0
  node_classes: []
dependencies: []
capabilities: {}
actions: []
intent:
  line: Restrict generation on the first interval
  choose_when: A shot needs a provider-owned hold-back window.
  gives_up: This example has no live execution claim.
templates: [example:mask_restrictor]
skill_section: docs/provider-example.md
lowerings: []
mask_claims:
- {stream: video, during: first, strength: 0.25}
```

Validate a candidate manifest against
`extensions/points/provider.schema.json` before relying on admission. The
parity test in `tests/test_h3_pack_parity.py` keeps this example valid against
the published schema.

## The occurrence contract

A provider may also advertise one *occurrence operation*: a control the creator
attaches to a shot occurrence. Steerable Motion publishes exactly one today,
`reference.strength@1`, and the host never imports provider code to find it.
Admission reads the declaration, checks the value schema against every other
provider of the same operation, and records the component set each provider
addresses:

```yaml
occurrences:
  - operation: reference.strength
    version: 1
    kind: example.strength
    caption: Reference strength
    components: [image, video, audio, soundtrack]
    schema:
      type: number
      minimum: 0
      maximum: 1
    default: 1
```

Providers of one operation must declare the identical value schema; a
disagreement is refused at admission rather than resolved per client. A provider
that addresses only some components is still admitted and is offered only for
the components it names, so a pack can add an image-only control without a host
change. A target that is not compiled per media port, such as a camera rig,
omits `components`.

Validate a declaration with
`providers.reference_contract.validate_occurrence_declaration`, or from the
command line:

```console
python -m providers.reference_contract ramp-strength.yaml
```

The validator is the single place that decides whether a declaration is well
formed, owned by its pack and safely local, and it refuses any schema that would
make validation retrieve an external document. The worked edit loop - discovery,
saved choice, preview and receipt - is published at
`docs/examples/reference-strength.json`, and the frozen discovery and
expected-revision fixtures live under
`tests/packs/steerable_motion/fixtures/`.

## Projection-sourced inputs

A lowering input may take a projected signal instead of a literal:

```yaml
amount:
  projection:
    signal: kick_events_v1
    follow: song          # or  pinned: <64-hex source digest>
    preset: scalar_per_frame
    output: scalar        # scalar | string | asset (asset also needs asset_type)
```

The host runs the projection and supplies its result in
`ProviderInputs.projections`, keyed `<provider id>.<lowering id>.<port>`, with
exactly `signal`, `preset`, `source_digest`, `handle` and `value`. Admission
refuses, by name, a result for another signal or preset, a source that differs
from the followed occurrence or the pin, and a value the port cannot carry. The
sealed snapshot keeps the value, the result handle as a reference, and the
resolved seed and mask digest; a replay reads those and projects nothing again.

An `asset` result is kept as a managed input. It cannot yet be wired into a
graph, because the projection source declares no pinned loader, so compile
refuses it.
