#!/usr/bin/env python3
"""Reconstruct the exact Spark 1.0 nf64k input offline from authorized files."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

VOCAB = 248_320
RANK_SHA256 = "c692dc76388132c910547589b4fb4a0503fbd6ad50aaac6a509bbcb192a8afa5"
F32_BLOB = "43c2aed5b8b29d8d671ea5714a60fd86b03d7d4b"
F32_SHA256 = "2a053aa53217c87eeae06d0e1e97f663f965bae1952f2adef3fdae40b2da21e3"
TARGET_SHA256 = "144d7ca525ac4d4884d5222e8d96dae8c8a7d8ff42576a0aafceb5a91ad661c2"
TARGET_BLOB = "671149968566a4bec2f9eab39de87defc816b71a"
NOTE = ("top 65536 ids of the NInfer training ranking (third_party/src/ninfer "
        "tools/freq_corpus, same 248,320-token vocabulary) + our f32k_ko list (specials, frequent Korean/code)")


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def select(counts, seed, top, block):
    if not all(type(n) is int and 0 <= n < len(counts) for n in seed):
        raise ValueError("seed has invalid IDs")
    if list(seed) != sorted(set(seed)) or not 0 < top <= len(counts) or block < 1:
        raise ValueError("invalid sequence or selection bounds")
    ranking = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
    ids = set(ranking[:top]) | set(seed)
    for i in ranking:
        if len(ids) % block == 0:
            return sorted(ids)
        ids.add(i)
    if len(ids) % block:
        raise ValueError("not enough IDs for alignment")
    return sorted(ids)


def reconstruct(counts_data, seed_data):
    if len(counts_data) != 6 * 8 * VOCAB or hashlib.sha256(counts_data).hexdigest() != RANK_SHA256:
        raise ValueError("NInfer ranking pin mismatch")
    if len(seed_data) != 267_335 or git_blob(seed_data) != F32_BLOB or hashlib.sha256(seed_data).hexdigest() != F32_SHA256:
        raise ValueError("Spark f32k_ko pin mismatch")
    seed = json.loads(seed_data)
    if set(seed) != {"name", "note", "rows", "ids"} or seed["name"] != "f32k_ko" or seed["rows"] != len(seed["ids"]) or seed["rows"] != 38_400:
        raise ValueError("invalid Spark seed descriptor")
    counts = struct.unpack_from(f"<{VOCAB}q", counts_data)
    ids = select(counts, seed["ids"], 65_536, 256)
    result = json.dumps(dict(name="nf64k", note=NOTE, rows=len(ids), ids=ids)).encode()
    if len(ids) != 85_760 or len(result) != 620_394 or git_blob(result) != TARGET_BLOB or hashlib.sha256(result).hexdigest() != TARGET_SHA256:
        raise ValueError("reconstructed output pin mismatch")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranking", type=Path, required=True, help="authorized pinned upstream ranking.train.counts.i64")
    p.add_argument("--seed", type=Path, required=True, help="lawfully obtained exact Spark f32k_ko.json")
    p.add_argument("--out", type=Path, required=True, help="new local path only, never replaces a file")
    a = p.parse_args()
    try:
        if a.ranking.stat().st_size != 6 * 8 * VOCAB or a.seed.stat().st_size != 267_335:
            raise ValueError("input length mismatch")
        data = reconstruct(a.ranking.read_bytes(), a.seed.read_bytes())
        with a.out.open("xb") as f:
            f.write(data)
    except (ValueError, OSError):
        p.exit(1, "Input, output, or provenance pin check failed; no IDs printed.\n")
    print("nf64k source profile verified; sha256=" + hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
