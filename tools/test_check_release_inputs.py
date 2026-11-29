"""Synthetic tests only; no dependency bytes are included."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from check_release_inputs import check_draft, check_model


class VerifyInputsTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "synthetic"

    def fixture(self, raw):
        self.out.write_bytes(raw)
        return {"size": len(raw), "digest": hashlib.sha256(raw).hexdigest()}

    def check_json(self, body):
        raw = json.dumps(body).encode() if isinstance(body, dict) else body
        check_draft(self.out, rows=2, token_limit=4, **self.fixture(raw))

    def test_draft_exact_synthetic(self):
        self.check_json({"name": "nf64k", "note": "synthetic", "rows": 2, "ids": [0, 3]})

    def test_draft_duplicates_extra_bool_and_overflow_fail(self):
        valid = {"name": "nf64k", "note": "synthetic", "rows": 2, "ids": [0, 3]}
        for data in (dict(valid, ids=[0, 0]), dict(valid, ids=[3, 0]), dict(valid, ids=[True, 2]), dict(valid, ids=[0, 4]),
                     dict(valid, extra=0), dict(valid, rows=True),
                     b'{"name":"nf64k","note":"","rows":2,"rows":2,"ids":[0,3]}'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.check_json(data)

    def test_draft_wrong_hash_fails(self):
        raw = b'{"name":"nf64k","note":"","rows":2,"ids":[0,3]}'
        self.fixture(raw)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check_draft(self.out, size=len(raw), digest="0" * 64, rows=2, token_limit=4)

    def test_gguf_hash_header_and_size(self):
        valid = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + b"synthetic"
        pin = self.fixture(valid)
        check_model(self.out, **pin)
        self.out.write_bytes(valid[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check_model(self.out, **pin)
        with self.assertRaisesRegex(ValueError, "size"):
            check_model(self.out, **{**pin, "size": len(valid)+1})
        wrong = b"BAD!" + valid[4:]
        with self.assertRaisesRegex(ValueError, "header"):
            check_model(self.out, **self.fixture(wrong))

    def test_symlink_rejected(self):
        pin = self.fixture(b"ignored")
        link = self.out.with_name("symlink")
        link.symlink_to(self.out)
        with self.assertRaises(OSError):
            check_model(link, **pin)
