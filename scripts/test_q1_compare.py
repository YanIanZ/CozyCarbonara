"""CPU fixtures for the Q1 numerical control. No GGUF or native build needed."""
from array import array
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import q1_compare as q1


class ControlTests(unittest.TestCase):
    def test_last_layer_crops_non_output_rows(self):
        def layer(n):
            return dict(tokens=n, spans=3, expert_counts={"0": n*8},
                        selections=n*8, mean_router_entropy_bits=5.5)
        layers = {str(i): layer(4) for i in range(40)}
        self.assertFalse(q1.complete_trace(layers))
        layers["39"] = layer(3)
        self.assertTrue(q1.complete_trace(layers))
        layers["0"]["spans"] = 0
        self.assertFalse(q1.complete_trace(layers))
        del layers["0"]
        self.assertFalse(q1.complete_trace(layers))

    def test_noise_and_top1(self):
        reference = [[1, 0], [0, 1]]
        self.assertEqual(q1.compare(reference, reference),
                         {"max_abs": 0, "top1_agreement": 1})
        self.assertEqual(q1.compare(reference, [[1.5, 0], [2, 1]]),
                         {"max_abs": 2, "top1_agreement": 0.5})

    def test_incompatible_shapes(self):
        for candidate in ([], [[1]], [[1, 0], [1, 0]]):
            with self.assertRaises(ValueError):
                q1.compare([[1, 0]], candidate)

    @patch.object(q1, "TOKENS", [0, 1, 0])
    def test_binary_order_length_and_finiteness(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.f32"
            values = array("f", range(8))
            path.write_bytes(values.tobytes())
            rows = q1.read_rows(path, 2, 2)
            self.assertEqual(rows[1][0], values[4:6])
            with self.assertRaisesRegex(ValueError, "shape"):
                q1.read_rows(path, 2, 1)
            for invalid in (math.nan, math.inf, -math.inf):
                values[0] = invalid
                path.write_bytes(values.tobytes())
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    q1.read_rows(path, 2, 2)

    @patch.object(q1, "SHARDS", {"dummy.gguf": "0" * 64})
    def test_checksum_mismatch(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "dummy.gguf").write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                q1.verify(path)


if __name__ == "__main__":
    unittest.main()
