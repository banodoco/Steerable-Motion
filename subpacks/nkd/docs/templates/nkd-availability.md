# Prepare an Event Curve guide

Check that `nkd.media_curve` is admitted and that the selected CPU ComfyUI has the exact pinned NKD node. Use the ordinary action runner with a managed points document such as `{"points":[[0,0],[0.2,0.2],[0.8,0.2],[1,0]]}`. Bind `mode: W`, `length: 2`, `fps: 24` and the points file; authorize the single `vibecomfy.run` child via the existing delegation contract. Alternatively bind exactly one managed audio or video file.

The returned audio is the guide; use its managed asset identity in the H3 request:

```json
{"asset":"curve.wav","role":"guide","modality":"audio","at":0,"phase":[0,0.2]}
```

The action's provenance records the authored curve or derived source identity and method, the NKD source pin and the settled WAV digest. No NKD lever is introduced. If the action is absent, use an independently prepared audio guide.
