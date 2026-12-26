"""The public build hook and worker both ask their current host to bind the image."""
import pytest
from PIL import Image

import binding_support as sm
from generation import stages
from h3 import engine_facts


def test_controller_and_worker_rebind_the_same_unsealed_proposal(tmp_path, monkeypatch):
    # This side of the contract has no Agent import, GPU, SDK, or provider call.
    # Agent tests separately verify the host's seal and approval algorithm.
    facts = sm.engine()
    monkeypatch.setattr(engine_facts, "_FACTS", None)
    sent, raw = [], []
    original = facts.build_transport
    image = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "teal").save(image)
    selected = "sha256:" + "ab" * 32

    def bind(proposal):
        raw.append(dict(proposal))
        return {**proposal, "digest": selected}

    def capture(**kwargs):
        sent.append(kwargs["build_commitment"])
        return original(**kwargs)

    facts.bind_deployment_seal = bind
    facts.build_transport = capture
    document = sm.request([sm.reference("photo", "source.png", "image")])
    sm.build(tmp_path, "controller", facts, document, {"source.png": str(image)})
    assert len(sent) == 1 and sent[0]["digest"] == selected
    assert raw[0]["namespace"] == "steerable_motion.build.v1"
    assert raw[0]["digest"] != selected
    context = {"version": 1, "namespace": sent[0]["namespace"], "expected_digest": selected,
               "task_id": "t", "attempt_id": "a", "output_role": sent[0]["output_roles"][0]}
    state = stages.load_build_state(tmp_path / "controller" / "h3")
    assert stages.verify_build_execution_context(state, context)["computed_digest"] == selected

    selected = "sha256:" + "cd" * 32
    with pytest.raises(ValueError, match="differs from the admitted build commitment"):
        stages.verify_build_execution_context(state, context)
    assert len(raw) >= 3 and all(proposal == raw[0] for proposal in raw)

    del facts.bind_deployment_seal
    with pytest.raises(ValueError, match="cannot bind the deployment seal"):
        stages.build_commitment_proposal(state)
