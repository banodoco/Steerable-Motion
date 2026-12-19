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
