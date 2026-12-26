# Use tags and the public operation

A shot input tagged `use: <tag>` selects a recipe hole by tag. The tag
vocabulary is Plan 126's; this pack owns only how each tag lands in a v2
request (`providers/use_tags.py`). A tag never silently chooses a model
operation: the recipe still declares its exact placement, and request
validation (`schemas/request.v2.json`, `generation/request_v2.py`) is unchanged.

| Tag | v2 request field |
| --- | --- |
| `start` | a `timeline` item at frame 0 |
| `end` | an exact still, `timeline` at `{"frame": -1}` |
| `keyframe` | an exact still (`timeline`) or a `guide`, both at `at` |
| `character`, `look` | a `reference`, with `for` |
| `motion` | a `control` or a video `guide` |
| `source` | a `timeline` item with `range` |
| `mask` | the edit mask, `media[].edit[].mask.asset` |
| `voice` | the fixed audio: an audio `reference` with `range` |
| `layout` | a `guide` at `at` |

`select_input(shot, inputs, tag)` returns the one input carrying the tag. A
missing or ambiguous tag stops naming the shot and the tag; an unknown tag is
refused the same way. It never picks the first.

## Method advice

`REQUIRED_TAGS` lists the tags each Retake method (`K V LC LM R M E`) expects,
from `retake/shots/shot-types.md`. `method_warnings(plan)` returns advice for
the ones a plan lacks. It is never an error, and LC's voice stays optional.

## The public operation

`pack.yaml` declares what the `h3` entry publishes under `agent.public_operations`:
`reference.strength` version 1, for the `image`, `video`, `audio` and
`soundtrack` components, with the value contract the host owns
(`providers.reference_contract.HOST_OPERATIONS`): a number from 0 to 1,
default 1. A caller such as Retake declares it as a call; whether the host
offers it for a given shot, and which provider implements it, are the host's
answers at preflight. The declaration grants no permission and imports no code.
`agent.use_tags` lists the tags above so a client can find the mapping without
importing the pack.
