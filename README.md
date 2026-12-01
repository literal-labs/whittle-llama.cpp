<p align="center">
  <img src="media/whittle/whittle-mark.png" alt="Whittle logo" width="120">
</p>

# whittle-llama.cpp

This is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs
[Whittle 9B](https://huggingface.co/literal-labs/whittle-9b), Literal Labs' ternary vision-language model.
Every linear layer in Whittle 9B has weights of -1, 0 or +1, so the whole 9B model fits in a 2.5 GB GGUF.
The fork adds that ternary weight type, `WTG2_0`, to ggml on the CPU and on Metal. Once you have built it,
`llama-cli`, `llama-server` and `llama-bench` load Whittle 9B like any other GGUF.

Everything else is upstream llama.cpp, based on release b12484. Use the `whittle` branch, which is the
default. The `master` branch tracks upstream and has no Whittle changes.

## Quick start

You need an Apple-silicon Mac with the Xcode command-line tools and CMake (`brew install cmake`).

### Build

```sh
git clone --branch whittle https://github.com/literal-labs/whittle-llama.cpp.git
cd whittle-llama.cpp
HF_UI_VERSION=b12484 cmake -B build
cmake --build build --config Release -j --target llama-cli llama-server llama-mtmd-cli llama-bench llama-whittle-logits
```

`HF_UI_VERSION` tells the build which release of llama-server's chat UI to download. A clone of this fork
doesn't carry upstream's release tags, so the build can't work it out by itself.
[Building](docs/whittle/build.md) has the details.

### Download the model

The GGUF files are on Hugging Face at
[literal-labs/whittle-9b-gguf](https://huggingface.co/literal-labs/whittle-9b-gguf). These commands use the
[`hf` command-line tool](https://huggingface.co/docs/huggingface_hub/guides/cli)
(`pip install -U huggingface_hub`) and put the files in `~/models/whittle/`. Any folder works, but the
guides use this one, and `scripts/whittle-bench.py` looks there unless you set `WHITTLE_MODELS` to another.

Whittle 9B is gated. Before your first download, open
[its Hugging Face page](https://huggingface.co/literal-labs/whittle-9b-gguf) while signed in, accept the
Literal Labs Non-Production Licence (access is granted straight away), then log in once with
`hf auth login`.

```sh
hf download literal-labs/whittle-9b-gguf whittle-9b-WTG2_0.gguf SHA256SUMS --local-dir ~/models/whittle
cd ~/models/whittle && shasum -a 256 -c --ignore-missing SHA256SUMS && cd -
```

| File | Size | What it is for |
| --- | --- | --- |
| `whittle-9b-WTG2_0.gguf` | 2.53 GB | the model |
| `mmproj-whittle-9b-bf16.gguf` | 0.92 GB | reading images (optional) |
| `mmproj-whittle-9b-q8_0.gguf` | 0.62 GB | reading images, at 8 bits (optional) |

### Chat in the terminal

Ask one question and exit:

```sh
build/bin/llama-cli -m ~/models/whittle/whittle-9b-WTG2_0.gguf -ngl 99 -fa on \
  --presence-penalty 1.5 -p "Explain why the sky is blue." -st
```

Leave out `-p` and `-st` for an interactive chat. `-ngl 99` puts every layer on the GPU and `-fa on` turns
on flash attention.

The model thinks before it answers. To skip the thinking, add `--reasoning off` and the sampling the model
card recommends for that mode:

```sh
build/bin/llama-cli -m ~/models/whittle/whittle-9b-WTG2_0.gguf -ngl 99 -fa on \
  --reasoning off --temp 0.7 --top-p 0.8 --presence-penalty 1.5
```

### Serve it

`llama-server` gives you an OpenAI-compatible API and a chat UI at <http://localhost:8080>. Without `-c` it
allocates the model's full 262,144-token context, about 13 GB, so set one:

```sh
build/bin/llama-server -m ~/models/whittle/whittle-9b-WTG2_0.gguf -c 8192 -ngl 99 -fa on --presence-penalty 1.5
```

From another terminal:

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about ternary weights."}],
       "chat_template_kwargs": {"enable_thinking": false},
       "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0}'
```

Thinking is on by default and has no budget unless you set one; this example turns it off, with the model
card's non-thinking sampler, so the reply comes straight back. [Running](docs/whittle/running.md) covers thinking budgets.

Any OpenAI-compatible client works with the base URL `http://localhost:8080/v1`.

### Images

Download an mmproj file (above) and pass it with `--mmproj`:

```sh
build/bin/llama-mtmd-cli -m ~/models/whittle/whittle-9b-WTG2_0.gguf \
  --mmproj ~/models/whittle/mmproj-whittle-9b-bf16.gguf \
  -ngl 99 -fa on -c 8192 --image photo.jpg -p "What is in this picture?"
```

Keep the `-c 8192`. Without it, `llama-mtmd-cli` reserves memory for the model's full 262k-token context,
and a 16 GB Mac runs out. [Images](docs/whittle/images.md) explains why and covers `llama-server`.

## Guides

| Guide | What it covers |
| --- | --- |
| [Building](docs/whittle/build.md) | build targets, the chat UI version, CPU-only builds, other backends |
| [Running](docs/whittle/running.md) | `llama-cli` and `llama-server`, sampling, thinking on and off, speculative decoding with the MTP head, memory |
| [Images](docs/whittle/images.md) | the mmproj files, image size limits, accuracy on A-OKVQA |
| [Converting a model](docs/whittle/convert.md) | making the GGUF and the mmproj files yourself |
| [The weight format](docs/whittle/format.md) | `WTG2_0` and the other Whittle types, the graph changes, the Metal kernels, known limits |
| [Correctness](docs/whittle/correctness.md) | how the fork's output is checked against the Whittle engine, and how to check it yourself |
| [Benchmarks](docs/whittle/benchmarks.md) | speed on an M5 and an iPhone 17 Pro, and how to measure your own device |

## What this fork changes

- New ggml types: `WTG2_0` for the ternary weights, `WTG_A` for coded activations and `WTG_E` for the
  embedding, with CPU and Metal kernels (`ggml/src/ggml-metal/kernels/whittle.metal`).
- Whittle's graph additions to the Qwen3.5 model (`src/models/qwen35.cpp`).
- `convert_whittlebin_to_gguf.py`, which turns a `.whittlebin` into a GGUF.
- `llama-whittle-logits` (`examples/whittle-logits`) and `scripts/whittle-bench.py`, for checking and
  measuring.
- New cases in `tests/test-backend-ops.cpp`.

The type only exists in this fork, so apps built on upstream llama.cpp can't load the Whittle GGUF. CUDA,
Vulkan and the other backends don't have `WTG2_0` kernels yet and fall back to the CPU.

## Other ways to run Whittle 9B

- [whittle-engine](https://github.com/literal-labs/whittle-engine) is the reference runtime for Macs and
  iPhones and the fastest way to run the model on Apple silicon.
- [whittle-web](https://github.com/literal-labs/whittle-web) runs it in a Chrome tab with WebGPU.

## Further reading

- [Whittle documentation](https://www.literal-labs.ai/docs/whittle/), including the
  [llama.cpp guide](https://www.literal-labs.ai/docs/whittle/guides/llama-cpp/)
- [Whittle 9B launch post and benchmarks](https://www.literal-labs.ai/benchmarks/whittle-9b-ternary-llm.html)
- [Whittle 9B whitepaper](https://www.literal-labs.ai/benchmarks/whittle-9b-whitepaper.html)
- [Upstream llama.cpp README](https://github.com/ggml-org/llama.cpp/blob/master/README.md) and
  [docs](docs/build.md) for everything that isn't Whittle-specific

## Work with us

We're hiring at every level: research scientists and research engineers; frontend, backend, full stack and embedded engineers; and DevOps and cloud infrastructure engineers. [See careers](https://www.literal-labs.ai/careers/?ref=github).

## Licence

llama.cpp's own code stays under the MIT License, in [LICENSE](LICENSE) with the ggml authors'
copyright. Literal Labs' changes in this fork, and the Whittle 9B model, are licensed under the
[Literal Labs Non-Production Licence (version 1.0)](LICENSE-WHITTLE.md): you may use them for research,
testing, non-commercial development and internal evaluation, but not in production or for commercial
gain. For any other use, contact [service@literal-labs.ai](mailto:service@literal-labs.ai).
The latest version of the licence is always at
[literal-labs.ai/about/non-production-licence.html](https://www.literal-labs.ai/about/non-production-licence.html).
[NOTICE](NOTICE) says which code is which.
