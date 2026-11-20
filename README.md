# whittle-llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) with Whittle's ternary-grouped weights (WTG) on the CPU and
on Metal: Whittle 9B (Qwen3.5-9B with every linear layer's weights in {-1, 0, +1}) runs in `llama-cli`,
`llama-server` and `llama-bench` as one 2.5 GB GGUF. Internal for now.

**Use the `whittle` branch** (the default). `master` is upstream llama.cpp, unchanged, kept for syncing.

## Get it and build it

Needs an Apple-silicon Mac with the Xcode command-line tools and CMake (`brew install cmake`).

```sh
git clone --branch whittle https://github.com/literal-labs/whittle-llama.cpp.git && cd whittle-llama.cpp
# or: gh repo clone literal-labs/whittle-llama.cpp -- --branch whittle
HF_UI_VERSION=b12484 cmake -B build && cmake --build build --config Release -j --target llama-cli llama-server llama-bench llama-whittle-logits
```

`HF_UI_VERSION` names the upstream build this branch is on (b12484), so `llama-server`'s chat UI is that build's. Without it,
a clone of this fork has none of upstream's tags, so the UI download first tries a build "b1", fails, and takes the
latest UI.

## The model

`whittle-9b-WTG.gguf` (2.53 GB, sha256 `ae3e5afda6c3788643553b6b838082b4813f98e041582ae71ac8f0e7bfd86b4c`) is in
the [whittle-qwen3.5-9b folder](https://drive.google.com/drive/folders/1s96BQENZaywrfhd3gIq7ri4faiXwD65X) on the
Literal Labs Share drive, with a `SHA256SUMS` (`shasum -a 256 -c SHA256SUMS`). Put it in `~/whittle-bench/models/`.
`convert_whittlebin_to_gguf.py` makes it from a `.whittlebin` ([docs/whittle.md](docs/whittle.md)).

## Run it

```sh
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG.gguf -ngl 99 -fa 1                                              # a chat
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG.gguf -ngl 99 -fa 1 -p "Explain why the sky is blue." -st         # one prompt, then exit
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG.gguf -ngl 99 -fa 1 --spec-type draft-mtp --spec-draft-n-max 1   # with its MTP head
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG.gguf -ngl 99 -fa 1                                            # OpenAI-compatible, http://localhost:8080
```

## Measure it

On a Mac, one command checks the output against a stored reference and runs the standard numbers (tg128,
pp512, time to first token from 128 to 4,096 tokens, decode at 4k, peak memory, and energy per token with
`brew install macmon`):

```sh
python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG.gguf --smoke   # a check, under a minute, battery is fine
python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG.gguf           # a few minutes (2-3 on an M5), on mains, Mac left alone
python3 scripts/whittle-bench.py --model ... --baseline Qwen3.5-9B-BF16.gguf                  # + the model it was made from
```

Results land in `whittle_bench_<Mac>_<date>/`: `summary.md` to read, and `csv/` with every number as a row and
the Mac's spec in `device.csv`. Send the whole folder back.

The baseline is Qwen3.5-9B as a BF16 GGUF (about 18 GB), made from
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with
`python3 convert_hf_to_gguf.py <its folder> --outtype bf16 --outfile Qwen3.5-9B-BF16.gguf` (the packages in
`requirements/requirements-convert_hf_to_gguf.txt`). It needs a Mac with 32 GB or more: on a smaller one the
bench reports that it doesn't fit and measures Whittle alone.

On an iPhone, the [Whittle engine](https://github.com/literal-labs/whittle-engine)'s iPhone bench builds this
fork's `llama-bench` into its app and measures the GGUF beside the engine on the same phone. It needs nothing
beyond the engine's iPhone setup (a Mac with Xcode, an Apple ID, the phone on a cable; see its README) except
`ios/iphone_setup.sh --with-llama-cpp` and `whittle-9b-WTG.gguf` in `~/whittle-bench/models/`. iPhone apps
built on upstream llama.cpp cannot load this GGUF: its weight type exists only in this fork.

## More

[docs/whittle.md](docs/whittle.md): the format, how it is checked against the Whittle engine, the speed on an M5
and an iPhone 17 Pro, the kernels, and what is not done yet. Everything else is llama.cpp's own:
[upstream README](https://github.com/ggml-org/llama.cpp/blob/master/README.md), [docs/](docs/).

## Licence

MIT, as llama.cpp (`LICENSE`).
