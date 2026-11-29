# Spark 1.0 96K: benchmark summary

**Setup.** Measured 2026-11-29 on one RX 9070 XT 16 GB. Both engines used the same Qwen3.8-27B IQ3_S MTP GGUF, greedy decoding, 4-bit KV and MTP drafting, with configuration-specific implementation details. The window was 98,304 slots for 1K–89K and 131,072 for the 128K point.
- **Spark** used the `s2c96k` package (and `s2c128k` for the 128K point) with exact prompt reuse.
- **llama.cpp** used build 12833 (commit `31b1752ed`, Vulkan). This build includes the RDNA4 MMVQ tuning and chunked Gated DeltaNet changes. N-gram drafting was off in this comparison.
- **Method.** Every point was measured 3 times, and the tables show medians. Timed prompt-processing requests used fresh prefixes, and decoding was measured separately.

This summary replaces the 2026-11-22 comparison against build 12531.

| Question | Result in this comparison |
|---|---|
| Decode at 89K input | Spark 62.7 tok/s, llama.cpp 40.1 tok/s; median of three runs, 1.56× |
| Decode at a 128K prompt (131,072 window, Spark `s2c128k` package) | Spark 67.4 tok/s, llama.cpp 34.8 tok/s; 1.94× |
| Decode in the 131,072 window, Spark `s2c128k` | 1.60× / 1.37× / 1.52× / 1.94× at 1K / 8K / 89K / 128K (106.9 / 90.8 / 67.6 / 67.4 vs 66.7 / 66.3 / 44.5 / 34.8 tok/s). 8K and 89K come from a separate run the same day |
| Decode at 1K and 8K input | 1.40× at both (95.9 vs 68.3, 84.3 vs 60.3 tok/s) |
| Fresh prompt processing | Spark faster at 1K (1.58 vs 2.29 s, 1.45×; one of llama.cpp's three runs was faster), 89K (137.32 vs 153.95 s, 1.12×) and 128K (229.65 vs 273.63 s, 1.19×). llama.cpp faster at 8K (7.94 vs 8.98 s, 1.13×). 2K–32K was not re-measured |
| Whole-card peak VRAM | Spark 14,876–14,888 MiB, flat from 1K to 89K. llama.cpp 14,655–14,657 MiB, about 230 MiB lower. At 131,072: Spark 15,494 (`s2c128k`), llama.cpp 15,427 MiB |
| llama.cpp at a 131,072 window | Fits the card (15,427 MiB peak) and generates 34.8–66.7 tok/s. The 22–24 tok/s collapse seen with build 12531 does not reproduce |
| Long-document recall | Both full marks at 32K and 89K (27/27 and 29/29) |

The engines read the same GGUF but use different kernels, KV encoding, drafting and samplers, so identical output tokens are not expected. Single requests vary with the prompt's content: see the ranges in `summary.json`. This is neither a universal speed claim nor a fresh GPU qualification of a packaged source snapshot. Internal coding-agent results, prompts and grading are not part of this summary.
