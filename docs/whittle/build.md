# Building

This fork builds the same way as llama.cpp. Upstream's [build guide](../build.md) covers every platform and
option. This page covers what is different for Whittle.

## On an Apple-silicon Mac

You need the Xcode command-line tools (`xcode-select --install`) and CMake (`brew install cmake`).

```sh
git clone --branch whittle https://github.com/literal-labs/whittle-llama.cpp.git
cd whittle-llama.cpp
HF_UI_VERSION=b12484 cmake -B build
cmake --build build --config Release -j --target llama-cli llama-server llama-mtmd-cli llama-bench llama-whittle-logits
```

The binaries land in `build/bin/`. Metal is on by default on a Mac, and the build compiles the Whittle
kernels into the Metal library along with upstream's.

| Target | What it is for |
| --- | --- |
| `llama-cli` | chatting in the terminal |
| `llama-server` | the OpenAI-compatible server and its chat UI |
| `llama-mtmd-cli` | asking about an image from the terminal |
| `llama-bench` | upstream's speed benchmark |
| `llama-whittle-logits` | dumping logits to compare with the Whittle engine ([Correctness](correctness.md)) |

Leave out `--target ...` to build everything.

## Why `HF_UI_VERSION`

`llama-server` serves a chat UI that the build downloads for a given llama.cpp release. By default the build
works out the release number from the git history. A clone of this fork has none of upstream's release
tags, so it would ask for a release that doesn't exist and fall back to the newest UI, which may not match
this server. `HF_UI_VERSION=b12484` pins the UI to the upstream release this fork is based on. CMake reads
it when you configure (`cmake -B build`), so set it on that command.

## Without Metal

To build for the CPU alone, turn Metal off:

```sh
cmake -B build-cpu -DGGML_METAL=OFF
cmake --build build-cpu --config Release -j --target llama-cli llama-whittle-logits
```

In a Metal build, `-ngl 0` still sends large batches to the GPU, so use a build like this one when you want
CPU-only numbers.

## Other platforms and backends

The `WTG2_0` kernels exist for the CPU and Metal only. On CUDA, Vulkan and the other backends, llama.cpp runs
the Whittle layers on the CPU, which works but is slow. Building on Linux or Windows follows upstream's
[build guide](../build.md). The Whittle CPU kernel uses Arm NEON dot products where the CPU has them and
plain C everywhere else, so it builds on x86 too, but only Apple silicon has been measured.

To run this fork on an iPhone, use the iPhone bench in
[whittle-engine](https://github.com/literal-labs/whittle-engine), which builds this fork's `llama-bench`
into its app ([Benchmarks](benchmarks.md#on-an-iphone)).
