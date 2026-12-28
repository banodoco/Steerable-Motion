# Blend two Omni reference inputs

Context Smashing mixes two separately encoded Omni inputs, A and B, before H3
generates. Check that `context_smashing.omni_reference_blend` is admitted and that
the selected ComfyUI worker carries the scoped entry pinned in
[node-source.json](../node-source.json). The operation addresses the `image` and
`video` components; its value holds two independent ratios, each in `[0, 1]` and
neutral at `0.5`.

Save the same value on a placement of each role, A on `omni_a` and B on `omni_b`:

```json
{"operation": "context_smashing.omni_reference_blend", "version": 1,
 "provider": "context_smashing.omni_reference_blend",
 "value": {"context_mix": 0.25, "reference_latent_mix": 0.75}}
```

`context_mix` `0` keeps A and `1` uses B within A's token layout; B is truncated or
zero-padded to it. `reference_latent_mix` does the same for the reference latents.
Preview before generating: a pair whose roles disagree, whose source no longer
binds or whose encoder outputs moved is refused, as is a job carrying reference
audio, a soundtrack, hooks, control, guides or gating the blend would discard.

After a run, the applied `mix_report` is the receipt. It must show the saved
ratios; a run of another request, attempt or node is not confirmed. Inspect the
resolved rows and the emitted graph in the dry run before spending; the pack
installs nothing on discovery.
