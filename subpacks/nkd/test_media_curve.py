"""CPU contract checks for the independently installed Event Curve action.

Run from the pack root:

    python -m pytest -q subpacks/nkd/test_media_curve.py

Fixture evidence only: no worker, no GPU, no model load. The graph is compiled
through VibeComfy and checked for the pinned node identity, the bound clock and
the exact input refusals.
"""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from media_curve import MODES, build_graph, curve_spec, verify_wav, _pin  # noqa: E402


class TestMediaCurve(unittest.TestCase):
    def test_graph_binds_node_clock_and_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            points = Path(tmp) / "points.json"
            values = [[0, 0], [.25, .2], [1, 0]]
            points.write_text(json.dumps({"points": values}))
            spec, _ = curve_spec(mode="W", length=1.5, fps=24, offset=.25, points=points)
            graph = build_graph(spec)
            api = graph.compile("api")
            event = next(row for row in api.values() if row["class_type"] == "NKDEventCurveAudio")
            inputs = event["inputs"]
            self.assertEqual(inputs["guide"], "W Guide")
            self.assertEqual(inputs["length"], 36)
            self.assertEqual(inputs["fps"], 24)
            self.assertEqual(inputs["phase"], .25)
            self.assertEqual(json.loads(inputs["curve"])["points"], values)
            self.assertEqual({row["class_type"] for row in api.values()}, {"NKDEventCurveAudio", "SaveAudio"})
            refs = graph.requirements.custom_node_refs
            self.assertEqual([row["commit"] for row in refs], [_pin()["commit"]])

    def test_input_refusals(self):
        with self.assertRaisesRegex(ValueError, ", ".join(MODES)):
            curve_spec(mode="unknown", length=1)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            curve_spec(mode="W", length=1)
        with self.assertRaisesRegex(ValueError, "exact number of frames"):
            curve_spec(mode="W", length=.123)

    def test_duration_validation_not_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\0\0" * 48000)
            self.assertEqual(verify_wav(path, {"seconds": 1.5})["samples"], 48000)
            with self.assertRaisesRegex(ValueError, "32000 Hz"):
                verify_wav(path, {"seconds": 2})


if __name__ == "__main__":
    unittest.main()
