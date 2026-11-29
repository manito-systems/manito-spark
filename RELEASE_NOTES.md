# MANITO Spark 1.0 — Source Release

MANITO Spark is a local inference engine built for one configuration: an AMD Radeon RX 9070 XT 16 GB (RDNA4 / gfx1201) and the Qwen3.8-27B IQ3_S GGUF with its MTP head. The recommended configuration is `s2c96k` with exact prompt reuse: 98,304 KV slots and a 98,000-token prompt cap. It uses AMD HRX Loom, a rotated 4-bit KV cache, and the model's own MTP head. It exposes an OpenAI-style local API.

On the documented single-machine comparison (2026-11-29), Spark generated 62.7 tok/s at an 89K-token input versus 40.1 tok/s for llama.cpp build 12833 (Vulkan), with the same GGUF and 98,304-slot context. Spark did not win across the board: llama.cpp processed a fresh 8K prompt faster (7.94 s versus 8.98 s), and both engines achieved full marks on the tested long-document recall tasks. See the [comparison methodology, selected results and reproducibility limits](docs/benchmarks/spark1-96k-summary.md). Results are specific to the recorded hardware, configuration and dates.

## Getting started

- Use the [build requirements](README.md#install-and-build-the-96k-package). The recorded environment used Linux 7.0.0-43 and Mesa RADV 26.0.8, without ROCm.
- Obtain the model separately from the source and verify its checksum using the [model record](README.md#model). No model weights are included.
- The exact `nf64k.json` ID descriptor is bundled. Match the dependency pins, build `s2c96k` explicitly, and select `--reuse exact`. The descriptor does not include its source samples, counts, or separate seed.
- The prior CPU/build results are documented in the README; they are not evidence of a successful GPU run from this public-facing source snapshot. Other GPUs, OSes, drivers and model variants are unverified. 128K is not a supported configuration of this release.

This release does not include the private MANITO Coder agent, its undisclosed graders, or private sessions. Source is MIT; the applicable [third-party notices](THIRD_PARTY_NOTICES.md) and upstream license texts must travel with it.
