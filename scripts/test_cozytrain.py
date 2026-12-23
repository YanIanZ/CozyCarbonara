"""Regression tests for toy supervision, exact bypass and routing gradients."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from cozymind_toy import Config, ToyBase, ToyCandidate
from cozytrain import FIXTURE, dataset, train
from cozymind_native_check import verify
from types import SimpleNamespace


class CozyTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rejects_commutative_split_contamination(self):
        rows = FIXTURE.read_text().splitlines()
        duplicate = json.loads(rows[0])
        duplicate["id"] = "duplicate-test"
        duplicate["split"] = "test"
        duplicate["input"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "duplicate.jsonl"
            fixture.write_text("\n".join(rows + [json.dumps(duplicate)]) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                dataset(fixture)

    def test_disabled_forward_skips_extension(self):
        torch.manual_seed(217)
        config = Config()
        model = ToyCandidate(ToyBase(config), config, "cozymind")
        tokens = torch.tensor([[2, 3], [3, 4]])
        expected = model.base(tokens)
        with patch.object(model.extension, "forward", side_effect=AssertionError("bank called")):
            actual = model(tokens, enabled=False)[0]
        self.assertTrue(torch.equal(actual, expected))

    def test_hc_all_streams_and_zero_residual(self):
        for insertion in ("post_ffn", "parallel_ffn"):
            torch.manual_seed(217)
            config = Config(insertion=insertion)
            model = ToyCandidate(ToyBase(config), config, "cozymind")
            tokens = torch.tensor([[2, 3], [1, 7]])
            streams, _ = model.base.trunk(tokens)
            self.assertEqual(tuple(streams.shape), (2, 2, 4, 16))
            streams.requires_grad_()
            residual = torch.ones(2, 2, 16, requires_grad=True)
            updated = model.base.inject(streams, residual)
            for i, weight in enumerate(model.base.inject_logits.softmax(0)):
                torch.testing.assert_close(updated[:, :, i], streams[:, :, i] + weight)
            model.base.mix(updated).sum().backward()
            self.assertTrue((streams.grad > 0).all())
            self.assertTrue((residual.grad > 0).all())
            with torch.no_grad():
                model.extension.bank.down.zero_()
                self.assertTrue(torch.equal(model(tokens)[0], model.base(tokens)))
                model.initialize_from_native()
                self.assertNotEqual(model.base.native.up.data_ptr(), model.extension.bank.up.data_ptr())
                self.assertFalse(torch.equal(model.extension.bank.up[0], model.extension.bank.up[3]))
                different_suffix = tokens.clone()
                different_suffix[:, 1] += 1
                self.assertTrue(torch.equal(model(tokens)[0][:, 0], model(different_suffix)[0][:, 0]))
                with self.assertRaises(RuntimeError):
                    model.extension.load_state_dict({}, strict=True)

    def test_artifact_tamper_and_resume_mismatch(self):
        rows, info = dataset(FIXTURE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(output=root / "first", method="cozymind", insertion="post_ffn",
                                   top_k=1, steps=12, seed=217, init="random", resume=None)
            train(args, rows, info)
            manifest_path = args.output / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["cozymind"]["top_k"] = 2
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "manifest does not describe"):
                verify(args.output, FIXTURE)
            args.resume, args.output = args.output, root / "second"
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "resume config"):
                train(args, rows, info)
            self.assertFalse(args.output.exists())

    def test_top_one_router_has_task_loss_gradient_without_balance(self):
        torch.manual_seed(217)
        config = Config(top_k=1)
        model = ToyCandidate(ToyBase(config), config, "cozymind")
        tokens = torch.tensor([[2, 3], [3, 4], [6, 5], [1, 11]])
        outputs = model(tokens)[0][:, -1]
        F.cross_entropy(outputs, torch.tensor([5, 7, 11, 12])).backward()
        grad = model.extension.bank.router.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.0)
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))


if __name__ == "__main__":
    unittest.main()
