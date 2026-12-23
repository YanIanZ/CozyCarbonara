"""Small deterministic regressions for the exact numerical and trace gates."""
from array import array
import math
import unittest

from q1_cpu_bisect import kernel_stats
from q2_sampling import schedule, paired_cost
from q1_matched import first_activation_difference, check_trace, compare_rows, distribution, summarize_pairs


def row(*values):
    return array("f", values)


class MatchedTests(unittest.TestCase):
    def test_exact_requires_same_float_bytes(self):
        left, right = [row(0.0, 1.0)], [row(-0.0, 1.0)]
        observed = compare_rows(left, right)
        self.assertEqual(observed["max_abs"], 0.0)
        self.assertEqual(observed["top1_agreement"], 1.0)
        self.assertEqual(observed["first_different_output"], 0)
        self.assertFalse(observed["same_f32_bytes"])
        self.assertTrue(compare_rows(left, left)["same_f32_bytes"])

    def test_numeric_metrics_check_all_rows(self):
        original = [row(1, 0), row(0, 1)]
        changed = [row(1, 0), row(2, 1)]
        observed = compare_rows(original, changed)
        self.assertEqual(observed["max_abs"], 2)
        self.assertEqual(observed["mean_abs"], .5)
        self.assertEqual(observed["max_relative"], 2e6)
        self.assertAlmostEqual(observed["cosine_min"], 1 / math.sqrt(5))
        self.assertGreater(observed["kl_reference_to_candidate_max"], 0)
        self.assertEqual(observed["top1_agreement"], .5)
        self.assertEqual(observed["first_different_output"], 1)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compare_rows([row(math.inf)], [row(math.inf)])
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            compare_rows([row(1, 0)], [row(1)])

    def test_trace_shapes_include_prefill_crop_and_shared_stage(self):
        def layer(rows):
            return dict(tokens=rows, ids_tokens=rows, experts=4, topk=2,
                        selections=2*rows, spans=8, router_spans=8, shared_spans=8,
                        expert_counts={"0": rows, "1": rows}, mean_router_entropy_bits=1.5)
        layers = {"0": layer(26), "1": layer(8)}
        args = dict(tokens=13, prefill=10, traced_runs=2, expected_layers=2,
                    expected_experts=4, expected_topk=2)
        self.assertTrue(check_trace(layers, **args))
        layers["1"]["expert_counts"] = {"0": 8, "4": 8}
        self.assertFalse(check_trace(layers, **args))
        layers["1"]["expert_counts"] = {"0": 8, "1": 8}
        layers["0"]["shared_spans"] = 7
        self.assertFalse(check_trace(layers, **args))

    def test_repeated_activation_names_and_missing_tensors(self):
        a = {"position": 1, "name": "hc_mixed-0", "fnv1a64": "11"}
        b = dict(a, fnv1a64="12")
        self.assertIsNone(first_activation_difference([a, b], [a, b]))
        self.assertEqual(first_activation_difference([a, a], [a, b])["occurrence"], 2)
        self.assertIsNone(first_activation_difference([a], [])["candidate"])

    def test_kernel_timing_shapes_and_bad_samples(self):
        result = kernel_stats(["noise", "COZY_MMID 1 4 2 8", "COZY_MMID 2 5 1 8"])
        self.assertEqual(result["two_rows"]["kernel_with_barrier_us"]["median"], 4)
        with self.assertRaises(ValueError):
            kernel_stats(["COZY_MMID 0 2 1 40"])
        with self.assertRaises(ValueError):
            summarize_pairs([{"hook": True, "step_s": [2]}])
        with self.assertRaises(ValueError):
            summarize_pairs([{"hook": True, "step_s": [2]}, {"hook": False, "step_s": [0]}])

    def test_sampled_blocks_alternate_and_preserve_rate(self):
        for offset in (0, 5):
            order = schedule(offset)
            self.assertEqual(len(order), 62)
            self.assertEqual(order.count("1"), 6)
            runs = [{"hook": mode == "1", "step_s": [1 + int(mode)]} for mode in order[2:]]
            for pair in paired_cost(runs):
                self.assertAlmostEqual(pair["overhead"], 1/6)
            with self.assertRaises(ValueError):
                paired_cost(runs[1:])

    def test_pair_order_is_normalized(self):
        off = {"hook": False, "step_s": [2, 3]}
        on = {"hook": True, "step_s": [3, 3]}
        self.assertAlmostEqual(summarize_pairs([on, off, off, on])["paired_overhead_fraction"]["median"], .2)
        self.assertEqual(distribution([2, 4, 9]), {"n": 3, "median": 4, "p95": 9, "mad": 2})
        with self.assertRaisesRegex(ValueError, "OFF/ON"):
            summarize_pairs([on, on])


if __name__ == "__main__":
    unittest.main()
