"""Validate the handoff contract without loading a model."""

import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, FormatChecker, ValidationError


FIXTURES = Path(__file__).resolve().parent
SCHEMA = FIXTURES.parents[1] / "schemas" / "model-manifest.v1.schema.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ManifestSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = read_json(SCHEMA)
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema, format_checker=FormatChecker())

    def setUp(self):
        self.manifest = read_json(FIXTURES / "valid-adapter.json")

    def test_valid_adapter(self):
        self.validator.validate(self.manifest)

    def test_invalid_version_traversal_and_release(self):
        errors = self.validator.iter_errors(read_json(FIXTURES / "invalid-adapter.json"))
        issues = {tuple(error.absolute_path) for error in errors}
        self.assertTrue({("schema_version",), ("shards", 0, "file"), ("training", "status")} <= issues)

    def test_adapter_requires_content_addressed_parent(self):
        self.manifest["parent_artifact"] = None
        with self.assertRaises(ValidationError):
            self.validator.validate(self.manifest)

    def test_quantized_artifact_requires_quant_method(self):
        self.manifest["artifact_kind"] = "quantized"
        with self.assertRaises(ValidationError):
            self.validator.validate(self.manifest)

    def test_rejects_absolute_or_parent_eval_report(self):
        for reference in ("/tmp/eval.json", "reports/../eval.json", "reports/v1/eval.json\n"):
            with self.subTest(reference=reference):
                self.manifest["eval_reports"] = [reference]
                with self.assertRaises(ValidationError):
                    self.validator.validate(self.manifest)

    def test_rejects_malformed_hash_and_timestamp(self):
        self.manifest["weights_sha256"] = "a" * 63 + "\n"
        self.manifest["created_at"] = "2026-99-99T00:00:00Z"
        invalid = {tuple(error.absolute_path) for error in self.validator.iter_errors(self.manifest)}
        self.assertEqual(invalid, {("weights_sha256",), ("created_at",)})


if __name__ == "__main__":
    unittest.main()
