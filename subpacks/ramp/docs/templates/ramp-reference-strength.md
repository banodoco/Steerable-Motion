# Steer a reference's attention mass

RAMP sets the share of attention each MiniMax H3 reference receives. Check that
`ramp.strength` is admitted and that the selected ComfyUI worker carries the
exact pinned RAMP source from [node-source.json](../node-source.json). The
operation addresses the `image`, `video`, `audio` and `soundtrack` components;
its value is a number in `[0, 1]`, neutral at `1`.

Choose `ramp.strength` for one shot occurrence and component and set a value:

```json
{"operation": "reference.strength", "version": 1, "provider": "ramp.strength", "value": 0.65}
```

The host binds the value to the compiled port and emits one `MODEL → MODEL` node
at `before_sample`. A strength below `1` ramps the reference down; `0` hides it;
`1` is bit-identical stock. Keep every unmentioned reference at the neutral `1`.
Set `late_strength` to blend to a different value on the last step, `binding` to
scale how much the prompt's words attend to the reference, and `clip_start` /
`clip_end` to restrict the window.

The strict adapter refuses a missing span, a skipped block, an unexpected mask or
a silent fallback rather than approximating, and it applies exactly one anchor
list per active pass. A neutral step skips RAMP and runs the model's own
attention. Inspect the resolved rows and the emitted graph in the dry run before
spending; the pack installs nothing on discovery.
