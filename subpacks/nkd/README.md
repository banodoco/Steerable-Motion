# NKD subpack (`subpacks/nkd`)

Plan 141 · card **EX-8** · companion of the `steerable_motion` host.

The subpack stages the **NKD Event Curve** companion as a removable default of
the `steerable_motion` host. It prepares an ordinary managed audio guide — a
32 kHz WAV — from a points document, an audio envelope or video motion, using
the pinned `NKDEventCurveAudio` node. The guide then biases the rhythm of an H3
request as an ordinary `role: guide` audio item; it introduces no new H3 lever.

The former identity `h3_nkd_steering` is renamed to `nkd` here: the action is
`nkd.media_curve`, the skill is `nkd`, and the example template namespace is
`nkd`. The provider contribution moves under
`extensions/steerable_motion.provider/`.

## Pins

| Item | Value |
| --- | --- |
| Repository | [`Nekodificador/ComfyUI-NKD-Basic-Tools`](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) |
| Revision | `c157722a2b484d80dee6b6d3f166c90d9ec197b8` |
| Classes | `NKDEventCurveAudio`, `NKDMiniMaxGuides` |
| Licence | GPL-3.0 (see `NOTICE`) |

The pin is immutable: `node-source.json` is the single source of truth and the
authored graph carries it as its only custom-node reference.

## Contents

- `media_curve.py` — the pack-owned Event Curve adapter. It validates the
  request, authors the ordinary VibeComfy graph, delegates execution to the
  admitted `vibecomfy.run` child, converts the settled lossless audio to PCM
  WAV and verifies the duration at 32 kHz.
- `extensions/steerable_motion.provider/nkd.yaml` — the data-only provider
  contribution.
- `docs/SKILL.md`, `docs/templates/nkd-availability.md`,
  `docs/recipes/curve-guided-action.json` — the skill, intent example and
  recipe.
- `test_media_curve.py` — the focused CPU proof.
- `NOTICE` — upstream attribution.

## Focused proof

From the pack root:

```sh
python -m pytest -q subpacks/nkd/test_media_curve.py
```

It compiles the authored graph, checks the pinned node identity, the bound
clock and duration, and the input refusals. It is CPU fixture evidence: no
worker, no GPU, no model load and no qualified generation.

## Removal

This is an independent default. Removing it leaves the host and the other
companions intact; a host-only install skips the absent addon and explains the
skip. The action is discovered through the ordinary pack action inventory.
