#!/usr/bin/env python3
"""Read-only integrity check for separately obtained Spark 1.0 96K inputs."""

import argparse
import hashlib
import json
import os
import stat
import struct
import sys

DRAFT_SIZE = 620394
DRAFT_SHA256 = "144d7ca525ac4d4884d5222e8d96dae8c8a7d8ff42576a0aafceb5a91ad661c2"
DRAFT_ROWS = 85760
TOKEN_LIMIT = 248320
MODEL_SIZE = 12120016960
MODEL_SHA256 = "58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f"


def no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def check_draft(path, *, size=DRAFT_SIZE, digest=DRAFT_SHA256, rows=DRAFT_ROWS, token_limit=TOKEN_LIMIT):
    with regular_file(path, size) as source:
        data = source.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SHA-256 does not match")
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=no_duplicate_keys)
    except (ValueError, UnicodeError):
        raise ValueError("invalid UTF-8 JSON") from None
    if (type(value) is not dict or set(value) != {"name", "note", "rows", "ids"}
            or value["name"] != "nf64k" or not isinstance(value["note"], str)
            or type(value["rows"]) is not int or value["rows"] != rows
            or type(value["ids"]) is not list or len(value["ids"]) != rows):
        raise ValueError("unexpected vocabulary schema or row count")
    ids = value["ids"]
    if any(type(token) is not int or not 0 <= token < token_limit for token in ids):
        raise ValueError("out-of-range or non-integer token ID")
    if any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError("duplicate or unsorted token ID")


def regular_file(path, size):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    source = os.fdopen(fd, "rb")
    info = os.fstat(source.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        source.close()
        raise ValueError("not a regular file of the expected size")
    return source


def check_model(path, *, size=MODEL_SIZE, digest=MODEL_SHA256):
    with regular_file(path, size) as source:
        header = source.read(24)
        if len(header) != 24:
            raise ValueError("truncated GGUF")
        magic, version, tensors, metadata = struct.unpack("<4sIQQ", header)
        if magic != b"GGUF" or version not in (2, 3) or not tensors or not metadata:
            raise ValueError("unexpected GGUF header")
        hasher = hashlib.sha256(header)
        total = len(header)
        while total < size:
            piece = source.read(min(8 * 1024 * 1024, size - total))
            if not piece:
                break
            hasher.update(piece)
            total += len(piece)
        if total != size or source.read(1) or hasher.hexdigest() != digest:
            raise ValueError("SHA-256 does not match")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-vocab", required=True, metavar="FILE")
    p.add_argument("--gguf", required=True, metavar="FILE")
    args = p.parse_args()
    for label, path, check in (("draft vocabulary", args.draft_vocab, check_draft),
                               ("GGUF model", args.gguf, check_model)):
        try:
            check(path)
        except OSError:
            print(f"{label}: FAILED (file could not be read safely)", file=sys.stderr)
            return 1
        except ValueError as error:
            # Only fixed messages from the validators. Never print a local path or asset contents.
            print(f"{label}: FAILED ({error})", file=sys.stderr)
            return 1
        print(f"{label}: exact byte identity verified")
    print("Both inputs verified. This is not a compatibility or redistribution-rights check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
