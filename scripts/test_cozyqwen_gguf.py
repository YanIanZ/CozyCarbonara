"""Compact GGUF header fixtures for the CozyQwen packaging contract."""
import hashlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

from cozyqwen_gguf import (
    ARCH, HEADER, STRING, UINT32, align, copy_shard, inspect_shard, scalar, string, write_header,
)


def fixture():
    metadata = b"".join(
        string(key) + struct.pack("<I", kind) + value
        for key, kind, value in [
            ("general.architecture", STRING, string("qwen4exp")),
            ("qwen4exp.context_length", UINT32, struct.pack("<I", 1048576)),
        ]
    )
    tensor = string("token_embd.weight") + struct.pack("<IQIQ", 1, 8, 0, 0)
    header = HEADER.pack(b"GGUF", 3, 1, 2) + metadata + tensor
    return header.ljust(align(len(header), 32), b"\0") + bytes(range(32))


class PackagerTests(unittest.TestCase):
    def test_rename_retains_tensor_descriptors(self):
        original = fixture()
        old = inspect_shard(original)
        header = io.BytesIO()
        write_header(original, header, old, False, 0)
        packaged = header.getvalue() + original[old[4]:]
        new = inspect_shard(packaged)
        self.assertEqual(new[1], old[1])
        self.assertEqual(packaged[new[4]:], original[old[4]:])
        self.assertEqual(scalar(packaged, new[0], "general.architecture", STRING), ARCH)
        self.assertEqual(scalar(packaged, new[0], "cozyqwen.schema_version", UINT32), 1)
        self.assertEqual(scalar(packaged, new[0], "cozyqwen.context_length", UINT32), 1048576)
        self.assertNotIn("qwen4exp.context_length", new[0])
        with self.assertRaisesRegex(ValueError, "original Qwen4"):
            write_header(packaged, io.BytesIO(), new, False, 0)

    def test_verifies_source_and_records_output(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.gguf"
            source.write_bytes(fixture())
            with self.assertRaisesRegex(ValueError, "checksum"):
                copy_shard(source, "invalid", Path(temp) / "invalid.gguf", False, 0)
            dest = Path(temp) / "output.gguf"
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            result = copy_shard(source, sha, dest, True, 4)
            self.assertEqual(result["sha256"], hashlib.sha256(dest.read_bytes()).hexdigest())
            self.assertEqual(source.read_bytes(), fixture())


if __name__ == "__main__":
    unittest.main()
