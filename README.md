<p align="center"><img src="docs/images/spark-banner.webp" alt="Spark: LLM inference engine for the RX 9070 XT, built on AMD HRX Loom" width="100%"></p>

# MANITO Spark

**56% faster token generation than llama.cpp b12833 (Vulkan) at 89K context on a Radeon RX 9070 XT 16 GB.** Same GGUF
file, same 98,304-token context, same card: 62.7 vs 40.1 tokens/s, median of 3 runs, measured 2026-11-29 against
llama.cpp build 12833. The gap is largest at the deepest context. With the 96K release profile, Spark is 1.40× faster
at 1K and 8K and 1.56× faster at 89K. With Spark's separate 128K package (measured for comparison; the supported release profile is 96K), both engines run a 131,072-token window:
Spark is 1.37×–1.60× faster from 1K to 89K and 1.94× faster at a 128K-token prompt (67.4 vs 34.8 tok/s).

![Code-generation race at 89K context, 10x playback: Spark 1.0 vs llama.cpp b12833, same prompt, same 8,000-token target](bench/results/showcase-2026-11-29/media/hero_code_race_x10.gif)

*Separate 8,000-token demo at 89K context, re-recorded 2026-11-29 against llama.cpp b12833 (Spark 100.33 s, llama.cpp 176.80 s for the 8,000 generated tokens: 79.7 vs 45.2 tok/s). The demo generates 8,000 tokens of code, while the benchmark below measures 129-token answers, so its ratio differs from the benchmark's. 10× playback; prompt processing is not shown.*

## Why this exists

MANITO is my attempt to build the computer from *Her*. Not the romance, the operating system: a light Linux box
with a local AI living on it. I ask it in chat to start a game, and it starts the game and hands the GPU over. I give
it work, and it does the work in the background without disturbing mine.

Off-the-shelf systems are ready-to-wear. I wanted a tailored suit: a computer shaped around one person's habits.
As I put it when I started: *"To live more lazily, you deliberately walk the rough path."* Fix an annoyance once,
properly, and never pay for it again.

I had a Radeon RX 6700 XT when I conceived MANITO OS, the first project of MANITO: an OS with an AI resident on it. With 12 GB of VRAM, keeping a local LLM resident was very difficult in practice. Among the 16 GB cards, I chose the RX 9070 XT for its value. Its gaming performance, ray tracing aside, is on par with the RTX 5070 series, so I expected it to run LLM models about as well.

On my RX 9070 XT, llama.cpp generated about 40 tokens per second in an early 27B test. Working with Claude, I found ways to make it faster, but each one helped a different kind of workload or cost me context. The next change I wanted was to cut CPU–GPU round trips during decoding, and that meant going deep into llama.cpp itself.

Around then, while exploring whether I could tune ROCm for this model, I learned about AMD's HRX. That changed the question for me: if I was going to rewrite the decoding path anyway, why not build an engine just for the GPU and model I actually use?

<details>
<summary>What I tried before writing Spark</summary>

- **DFlash2** sped up new code generation in my tests, but the usable context fell from 128K to 96K.
- **N-gram drafting** was especially fast when editing existing code, but gave less when writing new code. **llama.cpp's MTP** also helped, but I couldn't run it and DFlash2 together in the build I tested.
- **ROCm** was slower than **Vulkan** in my llama.cpp comparison on this card and model, so I kept Vulkan for that setup.
- **EXL3 through vLLM** looked promising on paper, but the reported context, quantization and drafting settings differed from mine. I reviewed the results and didn't run it locally.

</details>

Spark is that engine: an inference engine built for **one GPU and one model**. The GPU is an AMD Radeon RX 9070 XT (16 GB, RDNA4 / gfx1201). The model is Qwen3.8-27B (IQ3_S GGUF with its MTP head), serving a local coding agent with long contexts. Spark gives up generality on purpose and supports nothing else. It spends that freedom on kernels, memory layout and decoding written for exactly this card and this model. It is built on AMD's HRX Loom compiler and `loom-serve`, and it is the inference engine module of the **MANITO** project.

The llama.cpp numbers below were never the goal. They are the test of whether a local AI on my own machine can do
real coding work. The goal is a computer I can actually delegate to.

> **한국어 요약**
> - RX 9070 XT 16GB 한 장에서 Qwen3.8-27B를 긴 문맥으로 쓰기 위해 만든 전용 추론 엔진입니다.
> - 2026-11-29에 llama.cpp build 12833(2026-11-28 공개판, AMD RDNA4 최적화 포함)과 다시 쟀습니다. 같은 모델 파일·같은 문맥에서 생성 속도는 다음과 같습니다.
>   - 1K·8K 문맥: 1.40배
>   - 89K 문맥: 1.56배 (62.7 대 40.1 tok/s)
>   - 131K 창(Spark 128K 패키지): 1K~89K 문맥 1.37~1.60배, 128K 문맥 1.94배
> - 입력 처리는 1K(1.45배, 중앙값 기준이며 llama.cpp 3회 중 1회는 더 빨랐음)·89K·128K에서 Spark가, 8K에서는 llama.cpp가 빠릅니다.
> - VRAM 최고치는 1K~89K에서 평탄합니다(14,876~14,888MiB, llama.cpp도 평탄). GTT(GPU용 시스템 메모리, 바탕화면 몫 포함)는 Spark가 239~245MiB로, llama.cpp의 1,408~1,412MiB보다 약 5.8배 적습니다.
> - 긴 문서 정확도 시험은 둘 다 만점이었습니다.
> - 실사용 권장은 **Spark 1.0 96K**입니다. [벤치마크 요약](docs/benchmarks/spark1-96k-summary.md)

![Generation speed by context depth: Spark vs llama.cpp b12833](bench/results/spark1-vs-llamacpp-2026-11-29/plots/decode_bars.png)

## What it achieves (and what it does not)

All benchmark figures are medians from one machine, measured on 2026-11-29 against llama.cpp build 12833. Both
engines used 4-bit KV, MTP drafting and greedy decoding. The window was 98,304 tokens for the 1K–89K points and
131,072 tokens for the 128K point. See the [benchmark summary](docs/benchmarks/spark1-96k-summary.md) and the [measured ranges](bench/results/spark1-vs-llamacpp-2026-11-29/summary.json).

| | Result | Holds where |
|---|---|---|
| **Speed** | Spark generates faster in **every** measured condition: 1.24x–1.35x after a short prompt, 1.40x at 1K and 8K context, 1.56x at 89K (62.7 vs 40.1 tok/s) and 1.94x at a 128K prompt in a 131,072-token window with Spark's 128K package (67.4 vs 34.8 tok/s). Prompt processing is 1.45x faster at 1K (median; one of llama.cpp's three runs was faster than Spark), 1.12x faster at 89K and 1.19x faster at 128K | Generation everywhere measured; the gain is largest at the deepest context (in the 131,072-token window: 1.60x, 1.37x, 1.52x and 1.94x at 1K, 8K, 89K and 128K). Single requests vary with the prompt's content, because MTP acceptance changes. The ranges are in `summary.json` |
| **Memory** | Spark's VRAM peak (highest of 3 runs per point) stays flat at 14,876–14,888 MiB from 1K to 89K (llama.cpp's is flat too). Spark uses about 5.8× less GTT (system memory mapped for the GPU): 239–245 MiB against 1,408–1,412 MiB for llama.cpp in the 98,304-token window. llama.cpp b12833's VRAM peak is about 230 MiB **lower** (14,655–14,657 MiB), and 67 MiB lower at the 128K prompt in the 131,072-token window (15,427 vs 15,494 MiB). Both fit the 16 GB card in both windows | Whole-card VRAM, about 0.65 GB of desktop included. GTT is likewise the whole device's peak per request, with the desktop's share included (not recorded separately); what llama.cpp keeps there was not broken down further. The 2026-11-22 result, where Spark used 376 MiB less VRAM than llama.cpp b12531, does **not** hold against b12833 |
| **Practical use** | Long-document recall at 32K and 89K: full marks for both engines (27/27, 29/29). Three visual coding tasks: both engines produced working results for every task. Spark finished each one sooner (66–106 s against 81–121 s) | The recall test cannot separate the engines, because both get full marks. The coding-agent comparison of 2026-11-22 was not repeated against b12833 (see below) |

**Where llama.cpp is better or Spark is unproven**
- **Prompt processing at 8K tokens is faster in llama.cpp:** 7.94 s against 8.98 s, 1.13x. Lengths between 2K and 32K were not re-measured against b12833. In the 2026-11-22 run, llama.cpp b12531 was faster from 2K to 32K.
- **VRAM:** llama.cpp b12833 now peaks slightly lower (see the table above).
- **Model load:** llama.cpp 7.7 s, Spark 13.4 s. These are medians of 3 loads in the showcase run, with the model file in the page cache. The load times in `summary.json` (Spark 27.68 s, llama.cpp 16.52 s) come from the benchmark harness, a different measurement setting with one load per configuration, so the values differ.
- Spark runs one model on one GPU. Other GPUs, drivers and operating systems are **untested**.
- The engines read the same GGUF but compute differently (kernels, KV quantization, MTP implementation, samplers), so
  their outputs differ even with greedy decoding.
- Token generation reaches the original 1.5× goal at 89K (1.56×) and at 128K (1.94×), but not at 1K or 8K (1.40×).
  That goal did not apply to total request time.

## Benchmark results (2026-11-29, RX 9070 XT 16 GB, llama.cpp build 12833 Vulkan)

These results replace the 2026-11-22 comparison against llama.cpp build 12531 (commit `e4b620af1`). The new
llama.cpp build is 12833 (commit `31b1752ed`, release of 2026-11-28, prebuilt Ubuntu Vulkan binaries). It contains
302 commits made after build 12531. Among them are these Vulkan changes:
- RDNA4 Vulkan MMVQ tuning for Q3_K, Q5_K and IQ4_XS (`fb7090df5`)
- chunked Gated DeltaNet on Vulkan (`16f80bd0c`, `72cda4a22`, `3b103f75e`)
- GDN replay instead of rollback for speculative decoding (`d35dc4d9e`)
- stream-k MUL_MAT (`573aa89de`)

The ROCm/HIP build of b12833 was not measured, because it needs a system ROCm runtime that this machine does not have.

### Prompt processing (new prompt, 1-token request)

| Prompt tokens | Window | llama.cpp b12833 | Spark 1.0 | Faster |
|---|---|---|---|---|
| 1,024 | 98,304 | 2.29 s | 1.58 s | Spark 1.45x |
| 8,192 | 98,304 | 7.94 s | 8.98 s | llama.cpp 1.13x |
| 89,000 | 98,304 | 153.95 s | 137.32 s | Spark 1.12x |
| 128,000 | 131,072 | 273.63 s | 229.65 s | Spark 1.19x |

![Prompt processing: llama.cpp time divided by Spark time](bench/results/spark1-vs-llamacpp-2026-11-29/plots/prefill_ratio.png)

### Token generation

| Short prompt, generated tokens | llama.cpp b12833 | Spark 1.0 | Spark / llama.cpp |
|---|---|---|---|
| 128 (code / prose) | 65.1 / 75.8 tok/s | 82.6 / 94.0 tok/s | 1.27x / 1.24x |
| 512 (code / prose) | 65.3 / 67.6 tok/s | 85.2 / 91.1 tok/s | 1.30x / 1.35x |
| 2,048 (code / prose) | 71.4 / 64.0 tok/s | 91.5 / 84.7 tok/s | 1.28x / 1.32x |

| Context | Window | llama.cpp tok/s | Spark tok/s | Spark / llama.cpp | llama.cpp peak VRAM (highest of 3) | Spark peak VRAM (highest of 3) |
|---|---|---|---|---|---|---|
| 1K | 98,304 | 68.3 | 95.9 | 1.40x | 14,656 MiB | 14,876 MiB |
| 8K | 98,304 | 60.3 | 84.3 | 1.40x | 14,655 MiB | 14,888 MiB |
| 89K | 98,304 | 40.1 | 62.7 | 1.56x | 14,657 MiB | 14,884 MiB |
| 128K | 131,072 | 34.8 | 67.4 | 1.94x | 15,427 MiB | 15,494 MiB |

![Spark generation speed divided by llama.cpp, per configuration](bench/results/spark1-vs-llamacpp-2026-11-29/plots/decode_ratio_panels.png)

The 128K row compares Spark's 128K package (`s2c128k`) with llama.cpp at `-c 131072`. Spark's 96K peak stays flat
at 14,868–14,888 MiB across all 18 measured requests. The 2026-11-22 figure of 15,017 MiB was taken when the
desktop held about 140 MiB more VRAM at idle (790 MiB before loading, against 647 MiB this time), so Spark's own
share is unchanged.

![Peak VRAM by context depth](bench/results/spark1-vs-llamacpp-2026-11-29/plots/vram_by_context.png)

![GTT (GPU-mapped system memory) by context depth, whole device](bench/results/spark1-vs-llamacpp-2026-11-29/plots/gtt_bars.png)

![Memory difference at 89K: llama.cpp minus Spark, VRAM and GTT](bench/results/spark1-vs-llamacpp-2026-11-29/plots/memory_diff_89k.png)

**The llama.cpp long-context collapse does not reproduce with b12833.** On 2026-11-22, llama.cpp b12531 with a
131,072-token window overflowed the 16 GB card (16,062 MiB after load) and generated at 22–24 tok/s. Build 12833,
with the same flags and window, loads at 15,318 MiB and peaks at 15,427 MiB. At that window it generated
66.7 / 66.3 / 44.5 / 34.8 tok/s at 1K / 8K / 89K / 128K context. In the same window, Spark's 128K package generated
106.9 / 90.8 / 67.6 / 67.4 tok/s (1.60× / 1.37× / 1.52× / 1.94×); its 8K and 89K points come from a separate run
later the same day. The production-style flags (MTP + n-gram drafting,
131,072 tokens, 1 run) gave 66.5 tok/s after a short prompt, 63.6 at 1K and 58.4 at 32K.

### Real coding-agent sessions (not re-measured)

The 2026-11-22 sessions compared Spark with llama.cpp b12531's production profile at a 131,072-token context. That
profile's memory overflow does not occur with b12833 (see above), so those results no longer describe the current
llama.cpp. They are withdrawn from this version. A new agent comparison against b12833 has **not** been run. The
agent (MANITO Coder) is not open source, so this part could not be reproduced by others anyway.

## Practical Coding Showcase — Same Model, Same GPU, Same Prompts

This is a separate test and not part of the official numbers above. Three visual coding prompts were sent unchanged to
both engines, using the benchmark settings (98,304-token context, 4-bit KV, MTP drafting), greedy decoding and a 32,768-token cap. The generated code was run in a
browser and checked against fixed checklists. The design was fixed in git before the first measurement (in the development repository, so this cannot be checked from this public history), and the
re-run on 2026-11-29 used the same prompts and runner against llama.cpp b12833. The representative result is run 1.
Nothing was edited by hand. The generated outputs are linked below.

| Task | Engine | Total time | Output tokens | Generation rate | Working features |
|---|---|---|---|---|---|
| Pelican riding a bicycle (animated SVG) | **Spark 1.0** | **106.1 s** | 10,561 | **100.2 tok/s** | 8/8 |
| | llama.cpp b12833 | 121.4 s | 9,558 | 79.0 tok/s | 8/8 |
| Kanban board (single HTML file) | **Spark 1.0** | **69.6 s** | 7,652 | **110.9 tok/s** | 10/10 |
| | llama.cpp b12833 | 86.9 s | 7,913 | 91.7 tok/s | 10/10 |
| Solar system simulation (single HTML file) | **Spark 1.0** | **66.4 s** | 7,124 | **108.3 tok/s** | 8/8 |
| | llama.cpp b12833 | 81.0 s | 7,021 | 87.2 tok/s | 8/8 |

![Pelican race: Spark 1.0 vs llama.cpp b12833](bench/results/showcase-2026-11-29/media/pelican_code_race_motion_x10.gif)

![Kanban race: Spark 1.0 vs llama.cpp b12833](bench/results/showcase-2026-11-29/media/kanban_code_race_motion_x10.gif)

![Solar system race: Spark 1.0 vs llama.cpp b12833](bench/results/showcase-2026-11-29/media/solar_code_race_motion_x10.gif)

- Spark finished every task sooner and generated 1.21x–1.27x faster. **Both engines produced working results for
  all three tasks**: every checklist item passed. Some items needed a manual check because the automatic checker could
  not operate the page. For llama.cpp b12833, the visual items were judged by eye without hiding the engine's name.
- The engines wrote different code with different lengths, so total time is not pure engine speed. In the pelican
  task Spark generated 10% more tokens and still finished first. In the Kanban task it generated 3% fewer.
- Each engine gave byte-identical output in all 3 runs (greedy decoding), so this is six distinct outputs: a showcase,
  not a quality benchmark. Spark's three outputs are byte-identical to its 2026-11-22 outputs. llama.cpp b12833 wrote
  different code from b12531.

The generated files, ready to open in a browser, are in
[`bench/results/showcase-2026-11-29/outputs/`](bench/results/showcase-2026-11-29/outputs/).
GitHub shows them as source code.

## Technical design (implemented in Spark 1.0)

| Part | What Spark does | Compared with llama.cpp |
|---|---|---|
| Kernels | Generated Loom kernels for exactly the quantization formats in this GGUF (IQ3_S and the other formats it mixes) and for this model's 64-layer hybrid structure (Gated DeltaNet layers + attention layers), compiled for gfx1201 | llama.cpp's general Vulkan kernels for many models and GPUs (build 12833 adds RDNA4 MMVQ tuning and chunked Gated DeltaNet) |
| KV cache | **Rotated 4-bit**: a Walsh-Hadamard rotation, then 4-bit codes with one F16 step per 32 values (same size as q4_0), decoded inside the attention kernels | q4_0 KV |
| Long-context attention | The compressed cache is read in wide 64-value loads, split 40 ways per KV head, and each KV tile read serves all 4 rows of a speculative-decoding window. Prompt attention shares each staged tile between two query heads. Prompt passes use 256 rows | — |
| Speculative decoding | The model's own MTP head drafts tokens, which are checked in 4-row verification windows, with a reduced draft vocabulary | MTP drafting (`--spec-type draft-mtp`), optionally n-gram |
| Recurrent-state checkpoints | Copies of the Gated DeltaNet state at prompt boundaries, so a request that shares only the beginning of the kept context resumes there instead of at token 0 | — |
| Memory | One fixed memory pool sized for the 96K package | — |
| Serving | OpenAI-compatible API; "exact" prompt reuse continues the exact tokens the engine generated | Re-renders the conversation from the client's messages |

Not part of Spark 1.0 (research or rejected):
- higher-precision K5/V4 KV (offline calculation only)
- 2-bit KV (Spark 2.0 research)
- hiding the weight-dequantization cost in prompt processing
- the "render" prompt-reuse mode: measured and rejected, because it was slower and less reliable on hard tasks in earlier internal testing

## Configurations

This release ships the verified 96K profile. The 128K column was measured on 2026-11-29 for the 131K benchmark row.

| | **Spark 1.0 — 96K (release profile)** | Spark 1.0 — 128K |
|---|---|---|
| Package | `s2c96k`: 98,304 KV slots (max prompt 98,000) | `s2c128k`: 131,072 KV slots (max prompt 130,000) |
| Peak VRAM (whole card, desktop ~650 MiB included) | 14,888 MiB of 16,304 (benchmark, flat from 1K to 89K) | 15,488–15,530 MiB of 16,304 (all 128K-package benchmark requests). A browser or another desktop app using VRAM can push it over |
| Long-document test (six question types) | Full marks at 32K and 89K (2026-11-29); earlier also 41.7K, 88.6K, 96.0K | Full marks at 118.0K (earlier internal measurement) |
| Generation speed | 95.9 tok/s at 1K, 84.3 at 8K, 62.7 at 89K context (benchmark) | 106.9 tok/s at 1K, 90.8 at 8K, 67.6 at 89K, 67.4 at a 128K prompt (benchmark) |
| Prompt processing from scratch | 8K tokens in 8.98 s, 89K in 137.32 s (benchmark) | 128K tokens in 229.65 s (benchmark) |
| Stability | 4 cycles / 32 steps without a GPU error (about 3.6 h); no GPU error in the 2026-11-29 re-measurement (about 2.7 h of GPU work) | Included in the 3.6 h run |

## Install and build the 96K package

Follow the [clean 96K installation instructions](docs/INSTALL_96K.md). The recorded environment used Linux kernel
7.0.0-43 and Mesa RADV 26.0.8 without ROCm, Python 3.14 with NumPy, and a working systemd user manager for memory
limits. Other environments have not been verified. Build prerequisites:

- In a disposable source checkout, put a Python virtual environment with `hrx-loom==0.2.0` at `third_party/loom-venv`. The scripts use its `bin/loom-link`, `bin/loom-compile`, and `bin/loom-serve`.
- Put AMD hrx-loom-library sources at verified revision `dde9c91` in `third_party/src/hrx-loom-library`.
- The bundled `engine/draft_vocab/nf64k.json` is required (620,394 bytes, 85,760 token IDs; SHA-256 `144d7ca525ac4d4884d5222e8d96dae8c8a7d8ff42576a0aafceb5a91ad661c2`). It contains token IDs and descriptor metadata; its origin (NInfer's Apache-2.0 ranking and the project's own token list) is described in `THIRD_PARTY_NOTICES.md`.
- Obtain the exact GGUF separately and check the metadata in [Model](#model). Set `MANITO_GGUF` to its absolute path for both the build and the server. Set `MANITO_LLAMA_SRC` to the pinned llama.cpp source checkout for its `gguf-py` package.
- The API reads only the vocabulary and template on the CPU, through llama.cpp's tokenizer shared libraries. Use the matching build 12531 (commit `e4b620af1`). Set `MANITO_LLAMA_DIR` to the directory containing its `libllama.so` and companion libraries. This is separate from the GPU engine, and from the llama.cpp build used as the benchmark opponent.

The three small `kernels/tables/*.bin` files are generated, not stored in the repository: `tools/prepare_ggml_tables.py`
regenerates them from the pinned llama.cpp checkout's MIT-licensed ggml header and checks them against pinned SHA-256
values. The same ggml grid constants are embedded in the bundled `kernels/format/*.loom` files (see `THIRD_PARTY_NOTICES.md`).

With the project's own `f32k_ko.json` seed list (not published) and NInfer's pinned
ranking, [the offline reconstructor](tools/reconstruct_nf64k.py) reproduces
`nf64k.json` byte for byte. The seed list is not included; the bundled output makes reconstruction unnecessary for this build.

After the setup in the [96K installation instructions](docs/INSTALL_96K.md), run these
commands from the checkout root with the Loom virtual environment active. The first command
installs `gguf-py` from the pinned llama.cpp checkout and is required.

```bash
python -m pip --isolated install --index-url https://pypi.org/simple "$MANITO_LLAMA_SRC/gguf-py"
python3 -B -I tools/check_release_inputs.py --draft-vocab engine/draft_vocab/nf64k.json --gguf "$MANITO_GGUF"
python3 -B -I tools/prepare_ggml_tables.py --llama-source "$MANITO_LLAMA_SRC"
bash engine/packages.sh build s2c96k
```

The check reads both files but does not copy them. The model check hashes the full 12.1 GB file. A successful build generates the package under `build/serve/s2c96k`. The build does not run a GPU inference session. The 96K recipe has 98,304 KV slots and a 98,000-token prompt limit. `s2c96k` is also the repository's default package (`engine/DEFAULT_PACKAGE`); naming it explicitly is still recommended. The verified profile uses `nf64k` and `exact` prompt reuse.

## Run locally

Only proceed once the separate inputs and the CPU build are verified. These commands start a GPU workload. Use the verified configuration on a free GPU, and do not run another GPU engine at the same time. The ports below must be free. Do not set a public bind address.

```bash
# In the checkout root, with the Loom virtual environment active (source third_party/loom-venv/bin/activate).
# Set these to your directory of the matching shared libraries and to the model file.
export MANITO_LLAMA_DIR="/path/to/llama.cpp-b12531-libraries"
export MANITO_GGUF="/path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"

LOOM_POOL_ARGS=--pool_backing=fixed python3 -B -I server/manito_coder_serve.py \
  --host 127.0.0.1 --port 8813 --engine-port 8092 \
  --package build/serve/s2c96k --reuse exact
```

With the server running, check `http://127.0.0.1:8813/health`. Its OpenAI-style API is at `http://127.0.0.1:8813/v1`. Stop the foreground process normally (Ctrl+C); the wrapper handles its own child processes. If a GPU fault marker appears, investigate the failure before removing the marker or restarting the workload.

## CPU checks

A small loopback API smoke test uses an in-process fake engine and tokenizer. It
requires Python and NumPy but no model, Loom or GPU:

```bash
python3 -B -I tests/api/release_smoke.py
```

The checks below compile kernels and exercise mock and CPU behavior, not GPU execution. They need the Loom virtual environment and the pinned sources from the installation instructions; `test_kvq.sh` and `test_ckpt.sh` also need `gguf-py`, and `test_ckpt.sh` reads the model file (`MANITO_GGUF`). `tests/api/test_api.sh` and the template and server tests it runs need reference fixtures that are not part of this repository; use `tests/api/release_smoke.py` instead.

```bash
bash tests/test_ckpt.sh
bash tests/test_serve.sh
bash tests/test_kvq.sh
```

The serving fixtures use ports 8091 and 8095. `test_kvq.sh` regenerates sources in the checkout and also needs the pinned AMD library. Earlier CPU and GPU measurements came from the documented original environment. Production GPU verification, fresh-install verification and portability are separate questions that these checks do not answer.

## Reproducibility

| | |
|---|---|
| Hardware / drivers | RX 9070 XT 16 GB, Ryzen 5 5600X, Linux 7.0.0-43, Mesa 26.0.8 RADV (Vulkan 1.4.335), no ROCm. Full record: [`environment.json`](bench/results/spark1-vs-llamacpp-2026-11-29/environment.json) |
| Engines | Spark 1.0 as tagged `spark1.0` in the development repository (that tag is not part of this public history), hrx-loom 0.2.0, release packages `s2c96k` and `s2c128k`. llama.cpp build 12833 (commit `31b1752ed`), prebuilt Ubuntu Vulkan release; archive SHA-256 `d2792e7c…3aba` matches GitHub's published digest |
| Flags | llama.cpp: `-ngl 99 -fa on -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 4 -np 1 --jinja`, with `-c 98304` or `-c 131072`. Spark: `--reuse exact`, fixed memory pool |
| Method | Shared client and timer, a random prefix per request, greedy decoding. Every point was measured 3 times; tables show medians and VRAM is the highest of 3. Configurations ran in this order: Spark 96K, llama.cpp 98,304, llama.cpp 131,072, Spark 128K, llama.cpp production-style flags (1 run). Measured 2026-11-29 00:23–03:04 KST with no GPU error. The Spark 128K package's 8K and 89K points were added in a separate run at 11:06–11:14 KST, also with no GPU error |
| Raw data | [`raw-runs.csv`](bench/results/spark1-vs-llamacpp-2026-11-29/raw-runs.csv) (all requests), [`raw-runs-extra.csv`](bench/results/spark1-vs-llamacpp-2026-11-29/raw-runs-extra.csv) (short-prompt generation) and [`summary.json`](bench/results/spark1-vs-llamacpp-2026-11-29/summary.json) |
| Not included in this repository | The benchmark harness and the long-document test (their results are in `raw-runs.csv` and `summary.json`), the showcase runner and checklists, the stability-run logs, and the 2026-11-22 agent sessions (non-public agent; its hidden tests and graders are kept private so the task sets stay usable as held-out tests; not re-run against b12833) |

## What is inside

| Directory | Contents |
|---|---|
| `engine/` | Package generators (`gen_serve.py`, `gen_model.py`, …), build scripts, `packages.sh` (named recipes, e.g. `engine/packages.sh build s2c96k`) |
| `kernels/` | Loom kernels: quantized weight formats, attention (including the generated compressed-KV kernels `kvq*.loom`), GDN, MTP windows, checkpoints (`ckpt.loom`) |
| `server/` | `manito_api.py` (OpenAI-style API), `manito_template.py` (chat template and answer parser), `manito_vocab.py` (tokenizer via llama.cpp, CPU only), `manito_coder_serve.py` (engine + API as one process) |
| [`tests/`](tests/) | CPU checks and the API smoke test |
| [`tools/`](tools/), [`bench/results/`](bench/results/) | Release-input tools, selected measurements and generated showcase outputs |
| [`docs/`](docs/) | The 96K install guide and benchmark summary |

Code comments sometimes name internal development files, tools and services that are not part of this repository.

## Model

| | |
|---|---|
| File used | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, 12,120,016,960 bytes, sha256 `58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f` |
| Source | Hugging Face [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (repository revision `d562806`); size and sha256 checked against the LFS metadata published there on 2026-11-22 |
| Base model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |
| License | Both repositories are marked **Apache-2.0** on Hugging Face |

The weights are **not** part of this repository; download them from the source above.

## Requirements and portability (what was actually checked)

Spark was built, run and measured on **one** machine: an AMD Radeon RX 9070 XT (16 GB, gfx1201), Linux 7.0 amdgpu,
Mesa 26.0.8 RADV (Vulkan), no ROCm, and Python 3.14 with NumPy. Nothing has been tried on another computer, GPU,
driver or operating system, and nothing in this repository claims that it works there.

## Credits

Spark is part of the MANITO project, and was implemented with **Claude Fable** and **Claude Opus** (Anthropic).

## License

MIT ([`LICENSE`](LICENSE)). Parts of this repository are derived from work under the MIT license (llama.cpp/ggml, AMD
hrx-loom-library) and the Apache-2.0 license (AMD hrx-system with LLVM exceptions, NInfer, the Qwen chat template). Their notices are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and their license texts in [`licenses/`](licenses/). Model weights
are not part of this repository.
