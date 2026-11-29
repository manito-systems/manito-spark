"""Regenerate Spark 1.0's exact ggml tables without editing the source kernels."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HEADER_SHA256 = "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c"
TABLES = {
    "iq3_s.bin": (2048, "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"),
    "iq3_xxs.bin": (1024, "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"),
    "iq4_xs.bin": (512, "4a8838a3946428472c6f5bbbc0e09658c8c21d6afd1d2b8ed107c1b89983c675"),
}


def prepare(root: Path, header: Path) -> None:
    content = header.read_bytes()
    if hashlib.sha256(content).hexdigest() != HEADER_SHA256:
        raise ValueError("ggml-common.h is not the pinned llama.cpp b12531 header")
    dst = root / "kernels" / "tables"
    if dst.is_symlink():
        raise ValueError("table output directory may not be a symlink")
    with tempfile.TemporaryDirectory(prefix="spark-ggml-") as directory:
        work = Path(directory)
        home = work / "home"
        header_tmp = home / "src/llama.cpp/ggml/src/ggml-common.h"
        header_tmp.parent.mkdir(parents=True)
        header_tmp.write_bytes(content)
        tmp_kernels = work / "kernels"
        shutil.copytree(root / "kernels", tmp_kernels, ignore=shutil.ignore_patterns("tables", "__pycache__"))
        env = {**os.environ, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-B", "-I", str(tmp_kernels / "gen.py")], cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
        generated = {}
        for name, (size, pin) in TABLES.items():
            raw = (tmp_kernels / "tables" / name).read_bytes()
            if len(raw) != size or hashlib.sha256(raw).hexdigest() != pin:
                raise ValueError(f"generated table does not match the stable bytes: {name}")
            generated[name] = raw
            existing = dst / name
            if existing.is_symlink() or (existing.exists() and existing.read_bytes() != raw):
                raise ValueError(f"refusing to replace a different local file: {name}")
        dst.mkdir(parents=True, exist_ok=True)
        for name, raw in generated.items():
            output = dst / name
            if not output.exists():
                with output.open("xb") as out:
                    out.write(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", type=Path, required=True, help="local llama.cpp b12531 checkout")
    args = parser.parse_args()
    try:
        prepare(Path(__file__).resolve().parents[1], args.llama_source / "ggml/src/ggml-common.h")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Spark table preparation failed: {error}", file=sys.stderr)
        return 1
    print("All three Spark 1.0 tables match their expected hashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
