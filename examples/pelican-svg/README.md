# Visual coding showcase: a pelican riding a bicycle

> Historical example from 2026-11-22 (llama.cpp b12531). The current comparison against llama.cpp b12833, including this task, is in the [main README](../../README.md#practical-coding-showcase--same-model-same-gpu-same-prompts).

Open [Spark's SVG](spark.svg) and [llama.cpp's SVG](llama-cpp.svg) as files in a browser with SVG animation support. Repository previews may show a still frame. Both illustrations are generated SVG with native animation and no external assets, scripts, or network requests. [The exact single prompt](prompt.txt) is included. No raw model responses, logs, private agent tasks, test corpus, screenshots, or bundled third-party media are needed.

## Method and result

This example is separate from the [96K benchmark](../../docs/benchmarks/spark1-96k-summary.md). On 2026-11-22 the same prompt was sent unchanged, using the same GGUF and RX 9070 XT 16 GB, Spark 1.0 `s2c96k` / exact, and llama.cpp build 12531 on Vulkan at a matched context setting. Both used greedy decoding and up to 32,768 output tokens. Each engine ran three times; each engine's runs emitted byte-identical output. These are the original extracted SVG bytes from run 1, not modified screenshots or animations.

| Engine | Total generation request time | Generated tokens | Recorded generation rate | Functional checks |
|---|---:|---:|---:|---:|
| Spark 1.0 | 105.6 s | 10,561 | 100.7 tok/s | 8/8 |
| llama.cpp b12531 | 121.8 s | 9,047 | 74.5 tok/s | 8/8 |

Token counts differ, including generated reasoning and code. Total time is not a controlled isolated speed measure. Visual checking included manual inspection of frames; no aesthetic score or general quality claim was made. The earlier GPU and browser runs are historical, not tests of this source release. Exact regeneration with Spark requires the separately obtained inputs described in the [build requirements](../../README.md#install-and-build-the-96k-package).

## Provenance

The three files below are unchanged from the 2026-11-22 source snapshot (their Git blob IDs and SHA-256 are listed below). That snapshot carried the MANITO Spark MIT license; these files are included with the repository’s [MIT notice](../../LICENSE). The prompt asks for a generic original illustration, with no reference image, imported artwork or external dependencies. No separate asset notice was present in these files.

| Included file | Original Git blob | SHA-256 |
|---|---|---|
| `spark.svg` | `f5c406ffff57ffc18430186d99ad1b1ffc0b6f3d` | `231769d707e4ecfd10cd3557902b98b6a363d39e40cb9cd134e310eaf08329f1` |
| `llama-cpp.svg` | `d31dc0399db8e42df407afc54e5829c8b7bb6e17` | `c92028136bdbfc9a71c5ede7e9f004a5fc67b6cae1f16e3e917809f3691ea4d9` |
| `prompt.txt` | `84d5a4b4651c2a6098dc9568196721a60f85934f` | `b815a8979eee72fbb2864339658965ede56bbe9945d990c1d831a8763f218a1f` |
