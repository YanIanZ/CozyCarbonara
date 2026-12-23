"""Regression tests for the header-only C0 checkpoint inventory."""

import json
import struct
import unittest
from unittest.mock import Mock, patch

import cozymind_ledger as ledger


class LedgerTests(unittest.TestCase):
    def test_ignores_no_tensor_payload_if_range_not_honored(self):
        reply = Mock(status=200, headers={"Content-Length": "4000000000"})
        reply.__enter__ = Mock(return_value=reply)
        reply.__exit__ = Mock(return_value=False)
        with patch.object(ledger, "urlopen", return_value=reply):
            with self.assertRaisesRegex(ValueError, "invalid partial response"):
                ledger.fetch("https://example.com/shard", 8, (0, 7))
        reply.read.assert_not_called()

    def test_bounded_reads_validate_header_index_and_storage(self):
        descriptor = {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}
        body = json.dumps({"a": descriptor}).encode()
        length = len(body)
        size = 8 + length + 12
        responses = [(struct.pack("<Q", length), size), (body, size)]
        with patch.object(ledger, "fetch", side_effect=responses) as fetch:
            tensors, shard = ledger.read_header("shard.safetensors", {"a"})
        self.assertEqual(tensors, {"a": descriptor})
        self.assertEqual(shard["payload_bytes"], 12)
        self.assertEqual([call.args[2] for call in fetch.call_args_list], [(0, 7), (8, 7 + length)])

        with patch.object(ledger, "fetch", side_effect=responses):
            with self.assertRaisesRegex(ValueError, "header/index"):
                ledger.read_header("shard.safetensors", {"b"})

    def test_target_ledger_counts_added_unique_parameters_once(self):
        result = ledger.plan(
            {"hidden_size": 2048, "moe_intermediate_size": 512, "num_hidden_layers": 40},
            {"primary_including_ple_compute": 35_037_607_040,
             "text_including_mtp_and_ple": 56_376_690_560,
             "base_active_primary_estimate_per_token": 3_323_427_968},
        )
        self.assertEqual(result["added_parameters"], 5_036_441_600)
        self.assertEqual(result["primary_parameters"], 40_074_048_640)
        self.assertEqual(result["selected_added_parameters_per_token"],
                         {"top_1": 129_105_920, "top_2": 254_935_040})


if __name__ == "__main__":
    unittest.main()
