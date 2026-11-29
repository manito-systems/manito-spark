# Install Spark 96K with the bundled nf64k list

Use a fresh clone of this repository in a directory without spaces.
Build and run `s2c96k` explicitly to select the tested 96K profile. The repository
includes its exact draft token-ID list. Follow the linked upstream sources for the
external dependencies; the model remains a separate download.

## Public inputs

- Linux x86-64, working user systemd session, Python 3.12 or newer with venv and pip (only 3.14 was tested),
  and Git, curl, tar, Bash, and GNU coreutils. Use glibc 2.39+ and a C++ runtime with
  GLIBCXX_3.4.31+ for the [Loom 0.2.0 Linux wheel](https://pypi.org/project/hrx-loom/0.2.0/).
  Actual inference requires the supported RX 9070 XT, access to its device, and free VRAM.
- [AMD kernel sources at the pinned commit](https://github.com/ROCm/hrx-loom-library/commit/dde9c91628361c6066b14df5b55b9c44e51efd39).
- [llama.cpp b12531 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12531).
  Get both source and the Ubuntu x64 CPU archive. The API uses its CPU tokenizer, not its server.
- [ISTA-DASLab GGUF release](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF),
  marked Apache-2.0 by the publisher. Get the exact IQ3_S **MTP** file, 12,120,016,960 bytes;
  allow enough disk space and bandwidth. The model stays local and outside the repository.
  Follow the upstream terms and preserve the source notices.

Run the blocks from the fresh source root, in Bash. Stop at the first failure.
The build and server wrappers (`tools/memrun.sh`, `tools/job.sh`) refuse to start while the system already uses
26 GiB of RAM or more; set `MEM_STOP_GIB` to change this limit, which was chosen for the 32 GB test machine.

```bash
set -euo pipefail
mkdir -p third_party/src third_party/downloads third_party/llama-b12531
python3 -m venv third_party/loom-venv
source third_party/loom-venv/bin/activate
python -m pip --isolated install --index-url https://pypi.org/simple 'hrx-loom==0.2.0' 'numpy==2.4.4'

git init -q third_party/src/hrx-loom-library
git -C third_party/src/hrx-loom-library fetch --depth=1 \
  https://github.com/ROCm/hrx-loom-library.git dde9c91628361c6066b14df5b55b9c44e51efd39
git -C third_party/src/hrx-loom-library checkout --detach FETCH_HEAD
test "$(git -C third_party/src/hrx-loom-library rev-parse HEAD)" = dde9c91628361c6066b14df5b55b9c44e51efd39

git init -q third_party/src/llama.cpp
git -C third_party/src/llama.cpp fetch --depth=1 \
  https://github.com/ggml-org/llama.cpp.git e4b620af19f02960dea7a3a81de7c5805aa3a333
git -C third_party/src/llama.cpp checkout --detach FETCH_HEAD
test "$(git -C third_party/src/llama.cpp rev-parse HEAD)" = e4b620af19f02960dea7a3a81de7c5805aa3a333

curl --fail --location --proto '=https' \
  --output third_party/downloads/llama-b12531-bin-ubuntu-x64.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b12531/llama-b12531-bin-ubuntu-x64.tar.gz
tar -xzf third_party/downloads/llama-b12531-bin-ubuntu-x64.tar.gz -C third_party/llama-b12531
export MANITO_LLAMA_DIR="$PWD/third_party/llama-b12531/llama-b12531"
test -f "$MANITO_LLAMA_DIR/libllama.so"
test -f "$MANITO_LLAMA_DIR/libggml.so"
test -f "$MANITO_LLAMA_DIR/libggml-base.so"
test -f "$MANITO_LLAMA_DIR/libggml-cpu-haswell.so"
export MANITO_LLAMA_SRC="$PWD/third_party/src/llama.cpp"
python -m pip --isolated install --index-url https://pypi.org/simple "$MANITO_LLAMA_SRC/gguf-py"
```

```bash
export MANITO_GGUF="$PWD/third_party/downloads/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
curl --fail --location --proto '=https' --output "$MANITO_GGUF" \
  https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/resolve/d562806dbafae37109975e970aae91b43e73b440/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
test "$(stat -c %s "$MANITO_GGUF")" = 12120016960
printf '%s  %s\n' 58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f \
  "$MANITO_GGUF" | sha256sum --check -
systemctl --user show >/dev/null
python3 -B -I tools/check_release_inputs.py --draft-vocab engine/draft_vocab/nf64k.json --gguf "$MANITO_GGUF"
python3 -B -I tools/prepare_ggml_tables.py --llama-source "$MANITO_LLAMA_SRC"
bash engine/packages.sh build s2c96k
python3 -B -I tests/api/release_smoke.py
```

For a future GPU run, after confirming device access, GPU headroom and ports 8813/8092
are free, start the foreground wrapper and use another terminal to query health and the API.
This is a separate test from the CPU build. Keep both ports on loopback.

```bash
LOOM_POOL_ARGS=--pool_backing=fixed python3 -B -I server/manito_coder_serve.py \
  --host 127.0.0.1 --port 8813 --engine-port 8092 \
  --package build/serve/s2c96k --reuse exact
```

```bash
curl --fail http://127.0.0.1:8813/health
curl --fail http://127.0.0.1:8813/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"Reply with exactly this word: SPARK"}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

Stop the foreground wrapper with Ctrl+C. API metadata should report 98,304 slots,
98,000 input tokens maximum, and exact reuse. Use returned token usage for actual input.
Any timing comparison must identify the mode and test conditions.
