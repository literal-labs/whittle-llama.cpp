# Whittle 9B in llama.cpp

These guides cover what this fork adds to llama.cpp to run
[Whittle 9B](https://huggingface.co/literal-labs/whittle-9b), Literal Labs' ternary vision-language model.
For a first run, start with the [quick start](../../README.md#quick-start) in the main README.

| Guide | What it covers |
| --- | --- |
| [Building](build.md) | build targets, the chat UI version, CPU-only builds, other backends |
| [Running](running.md) | `llama-cli` and `llama-server`, sampling, thinking on and off, speculative decoding with the MTP head, memory |
| [Images](images.md) | the mmproj files, image size limits, accuracy on A-OKVQA |
| [Converting a model](convert.md) | making the GGUF and the mmproj files yourself |
| [The weight format](format.md) | `WTG2_0` and the other Whittle types, the graph changes, the Metal kernels, known limits |
| [Correctness](correctness.md) | how the fork's output is checked against the Whittle engine, and how to check it yourself |
| [Benchmarks](benchmarks.md) | speed on an M5 and an iPhone 17 Pro, and how to measure your own device |

The [Whittle documentation](https://www.literal-labs.ai/docs/whittle/) on the Literal Labs website covers
the model and all three runtimes. Everything not specific to Whittle is upstream llama.cpp's, documented in
[docs/](../build.md) and the [upstream README](https://github.com/ggml-org/llama.cpp/blob/master/README.md).
