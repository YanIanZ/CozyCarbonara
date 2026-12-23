"""Regression checks for G0-G4 and U-M1-U-M4, no Qwen4 download."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import ValidationError
import torch

from cozyqwen_unified import (CozyQwenConfig, CozyQwenForCausalLM, authorized_position, check_state,
                              ledger, load_package)
from goal_retention import ROOT, dataset, validate_goal
from train_unified import batch, export, fit
from ple_locality import lookup
from unified_precision import scan


class GoalTests(unittest.TestCase):
    def setUp(self):
        self.goal = json.loads((ROOT / "fixtures/anchor/valid.json").read_text())

    def revise(self, cancel=False):
        updated = deepcopy(self.goal)
        updated.update(revision=2, parent_revision=1)
        updated["authority"].update(source_turn=3, objective="stop" if cancel else "inspect")
        updated["history"].append(dict(source_turn=3, revision=2, change="cancel" if cancel else "revise"))
        if cancel:
            updated.update(status="cancelled", permissions=[], plan=[])
        return updated

    def test_untrusted_and_stale(self):
        validate_goal(self.goal, source_role="user")
        with self.assertRaises(ValueError):
            validate_goal(self.goal, source_role="tool")
        with self.assertRaises(ValidationError):
            validate_goal(json.loads((ROOT/"fixtures/anchor/invalid.json").read_text()), source_role="user")
        changed = self.revise()
        validate_goal(changed, source_role="user", previous=self.goal)
        changed["permissions"].append("deploy")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            validate_goal(changed, source_role="user", previous=self.goal)
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_goal(changed, source_role="user", previous=changed)

    def test_receipt_is_external_and_revision_bound(self):
        self.goal["status"] = "verified"
        self.goal["plan"][0]["status"] = "verified"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_goal(self.goal, source_role="user")
        self.goal["evidence"] = [dict(criterion="tests-pass", sha256="a"*64)]
        for revision in (1, 2):
            receipt = ("toy-repair", revision, "tests-pass", "a"*64)
            if revision == 1:
                validate_goal(self.goal, source_role="user", receipts=[receipt])
            else:
                with self.assertRaisesRegex(ValueError, "receipt"):
                    validate_goal(self.goal, source_role="user", receipts=[receipt])

    def test_cancel(self):
        cancelled = self.revise(True)
        validate_goal(cancelled, source_role="user", previous=self.goal)
        cancelled["permissions"] = ["write"]
        with self.assertRaises(ValueError):
            validate_goal(cancelled, source_role="user", previous=self.goal)

    def test_disjoint_families(self):
        rows, _ = dataset()
        groups = {k: {tuple(t for t in r["tokens"] if t != 16) for r in rows if r["split"] == k}
                  for k in ("train", "validation", "test")}
        self.assertEqual(len(set.union(*groups.values())), sum(map(len, groups.values())))
        self.assertEqual(len({r["category"] for r in rows if r["split"] == "test"}), 8)


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(217)
        self.model = CozyQwenForCausalLM(CozyQwenConfig())

    def test_late_goal_no_future_leak(self):
        tokens = torch.tensor([[15, 6, 15, 8, 14, 7, 12]])
        a = self.model(tokens, torch.tensor([3]))[0]
        b = self.model(tokens)[0]
        self.assertTrue(torch.equal(a[:, :3], b[:, :3]))
        self.assertFalse(torch.equal(a[:, 3:], b[:, 3:]))
        with patch.object(self.model.cozymind, "forward", side_effect=AssertionError):
            self.model(tokens, bypass=True)

    def test_untrusted_span_disables_conditioning(self):
        tokens = [15, 6, 15, 8, 14, 7, 12]
        state = dict(goal_id="a", revision=2, source_turn=3, goal_token=8, status="active")
        span = dict(state, position=3, role="user")
        self.assertEqual(authorized_position(tokens, span, state), 3)
        off = self.model.infer(tokens)[0]
        for invalid in (None, dict(span, role="tool"), dict(span, revision=1), dict(span, goal_id="b"),
                        dict(span, position=1), dict(span, position=5)):
            self.assertTrue(torch.equal(self.model.infer(tokens, invalid, state)[0], off))
        with self.assertRaises(InterruptedError):
            self.model.infer(tokens, span, dict(state, status="cancelled"))

    def test_names_shapes_and_counts(self):
        self.assertEqual(ledger(self.model)["added_primary"], 2625)
        state = self.model.state_dict()
        key = "cozymind.bank.up"
        with self.assertRaises(ValueError):
            check_state({**state, key: state[key].double()}, state)
        with self.assertRaises(ValueError):
            check_state({**state, "invalid": state[key]}, state)
        with self.assertRaises(ValueError):
            check_state({k:v for k,v in state.items() if k != key}, state)
        with self.assertRaises(ValidationError):
            CozyQwenConfig(vocab=18)

    def test_ple_boundary_and_eos_predecessors(self):
        config = ((3, 7, 17), [101]*16, [101*i for i in range(16)])
        tokens = [1, 2, 248044, 8, 9, 10]
        rows = list(lookup(tokens, config))
        self.assertEqual(rows[47][1], (248044, 2, 1))
        self.assertEqual(rows[63][1], (8, 248044, 248044))
        self.assertEqual(rows[79][1], (9, 8, 248044))
        self.assertEqual(rows[80:], list(lookup([10], config, (8, 9))))

    def test_precision_uses_validation_only(self):
        rows, _ = dataset()
        with self.assertRaises(ValueError):
            scan(self.model, rows)
        before = deepcopy(self.model.state_dict())
        result = scan(self.model, [r for r in rows if r["split"] == "validation"])
        self.assertEqual(set(before), set(result["tensors"]))
        for k, v in self.model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_two_phase_and_no_adapter_dependency(self):
        rows, digest = dataset()
        train = [r for r in rows if r["split"] == "train"]
        trace = fit(self.model, train, 217, True)
        self.assertNotIn("final.weight", trace[0]["deltas"])
        self.assertGreater(trace[1]["deltas"]["final.weight"]["changed"], 0)
        self.assertGreater(trace[0]["deltas"]["anchor.weight"]["changed"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"package"
            pin = export(self.model, path, 217, digest, dict(phases=trace))
            x, p, _ = batch(train[:1])
            restored = load_package(path, pin)
            self.assertTrue(torch.equal(self.model(x,p)[0], restored(x,p)[0]))
            with self.assertRaises(ValueError):
                load_package(path, "0"*64)
            (path/"model.safetensors").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                load_package(path, pin)


if __name__ == "__main__":
    unittest.main()
