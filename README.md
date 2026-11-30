# whittle-llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) with Whittle's ternary-grouped weights (WTG2_0) on the CPU and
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

From the [v15841 release folder](https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO)
on the Literal Labs Share drive (1. Engineering / Research / Whittle), into `~/whittle-bench/models/`, then
`shasum -a 256 -c --ignore-missing SHA256SUMS` there:

| File | Size | For | sha256 |
|---|---|---|---|
| `whittle-9b-WTG2_0.gguf` | 2.53 GB | the model | `d3e817ae860c8cd877e34a308bb149be36cc2cca26a105c1e449a1aff32d4a77` |
| `mmproj-whittle-9b-bf16.gguf` | 0.92 GB | images (optional): its vision tower, Qwen3.5-9B's | `40b39dabccd1879c0fa7436cff9712010657d7b4f9d063e47da3225fa2dc1d2c` |
| `mmproj-whittle-9b-q8_0.gguf` | 0.62 GB | the same at 8 bits (optional) | `557481efac3cad6885bf2ff7a4739e005c88b73d056d28310772d39c23ae3455` |

**Names.** Whittle has two ternary weight formats: `WTG2_0`, the 2-bit (P, N) mask pack this fork runs, and
`WTG1_0`, a dense pack of five trits a byte (1.6 bits a weight), which has no GGUF type here yet. `WTG2_0` was
called `WTG` before, and the model file `whittle-9b-WTG.gguf`; the type's id (96) is unchanged, so GGUFs made
under the old name load as they are. The v15841 release folder still has the file as `whittle-9b-WTG.gguf`
(the same bytes and sha256): rename it to `whittle-9b-WTG2_0.gguf`, or pass the old name to `-m`.

`convert_whittlebin_to_gguf.py` makes the model from a `.whittlebin` ([docs/whittle.md](docs/whittle.md)). The
mmproj files are upstream's `convert_hf_to_gguf.py --mmproj` of the tower, with the served model's image-size
limits added to their metadata (`clip.vision.image_min_pixels` 65,536 and `image_max_pixels` 802,816), so an
image takes as many tokens here as on the served model (upstream's Qwen default allows up to 4.2 MP).

The GGUF carries the model card's thinking-mode sampling as its defaults (`general.sampling.*`: temperature
1.0, top-p 0.95, top-k 20, min-p 0), so llama.cpp uses them unless told otherwise. A presence penalty has
no GGUF key: add `--presence-penalty 1.5`, as the card recommends. Greedy decoding (`--temp 0`) loops in
thinking mode.

## Run it

```sh
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa 1                                              # a chat
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa 1 -p "Explain why the sky is blue." -st         # one prompt, then exit
build/bin/llama-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa 1 --spec-type draft-mtp --spec-draft-n-max 1   # with its MTP head
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa 1                                            # OpenAI-compatible, http://localhost:8080
```

### Thinking budget

The Whittle engine's server thinks at three efforts, each with a 2,048-token answer reserve: medium (its
default) and high are the thinking budgets of two of the training evals' output tiers, and low is a quick
think of 8,192 tokens:

| Effort | Thinking budget | Reply cap |
|---|---|---|
| low | 8,192 | 10,240 |
| medium | 47,104 | 49,152 |
| high | 79,872 | 81,920 |

`llama-server` thinks without limit by default, inside a 4,096-token context. To serve as the engine
does at medium, give it the budget, the reply cap, room for both and Qwen's own words for closing the
thinking early (bash or zsh, for the `$'...'`):

```sh
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf -ngl 99 -fa 1 --presence-penalty 1.5 \
    -c 98304 -ctk q8_0 -ctv q8_0 -n 49152 --reasoning-budget 47104 \
    --reasoning-budget-message $'\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n'
```

A request sets its own with `thinking_budget_tokens` (and `max_tokens`), up to high's 79,872 / 81,920,
which the 96k context holds beside a 16k prompt. The 8-bit KV cache (`-ctk q8_0 -ctv q8_0`) keeps that
context to about 1.4 GB (2.7 GB at 16 bits); on an 8 GB Mac use `-c 65536`, which holds medium.
`reasoning_effort` does not set a budget here: `llama-server` hands it to the chat template, and
Qwen's ignores it.

With images (the chat template's image parts, or `--image` on `llama-mtmd-cli`):

```sh
build/bin/llama-server -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf --mmproj ~/whittle-bench/models/mmproj-whittle-9b-bf16.gguf -ngl 99 -fa 1
build/bin/llama-mtmd-cli -m ~/whittle-bench/models/whittle-9b-WTG2_0.gguf --mmproj ~/whittle-bench/models/mmproj-whittle-9b-bf16.gguf -ngl 99 -fa 1 -c 8192 --image photo.jpg -p "What is in this picture?"
```

`llama-mtmd-cli` needs the `-c`: without it the CLI reserves a KV cache for the model's whole 262k context
(7.2 GB at 16 bits), which with the model, its compute buffers and the vision tower overruns Metal's working-set
limit on a 16 GB Mac, and the request fails with "Insufficient Memory" (kIOGPUCommandBufferCallbackErrorOutOfMemory).
`llama-server` defaults to a 4,096-token context and needs no flag.

A-OKVQA (the served model's evaluation: 300 items, its protocol): 88.3% with either mmproj, against 87.0% for the served
model (vLLM); 300 items put about 3.7 points of noise on each, so these agree. The
tower's image processing is llama.cpp's own, close to but not bit-identical with the served processor's; the
[Whittle engine](https://github.com/literal-labs/whittle-engine) reproduces the served processor exactly.

## Measure it

On a Mac, one command checks the output against a stored reference and runs the standard numbers (tg128,
pp512, time to first token from 128 to 4,096 tokens, decode at 4k, peak memory, and the chip's energy per
token, which needs `brew install macmon`).

**If you are testing for us:** update and rebuild first, even if you have tested before (`git pull`, then the
`cmake` lines in [Get it and build it](#get-it-and-build-it)), and put `whittle-9b-WTG2_0.gguf` in
`~/whittle-bench/models/`. Then, on mains, Low Power Mode off, other apps closed:

| | Command | About |
|---|---|---|
| 1 | `python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.gguf --smoke` | 1 min (battery is fine) |
| 2 | `python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.gguf` | 2–3 min on an M5; longer on a Mac without a fan, which waits to cool |
| 3 | with 16 GB of memory or more: step 2 again with `--full` (decode at 16k, 32k and 64k; first token at 16k and 32k) | 10–20 min |

Step 1 should say the parity check passes; send the folder anyway if it doesn't. The
[Whittle engine](https://github.com/literal-labs/whittle-engine)'s README has the engine's own tests for the same
Mac, which matter more; run those first.

```sh
python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.gguf --smoke   # a check, under a minute, battery is fine
python3 scripts/whittle-bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.gguf           # a few minutes (2-3 on an M5), on mains, Mac left alone
python3 scripts/whittle-bench.py --model ... --baseline Qwen3.5-9B-BF16.gguf                  # + the model it was made from
```

Results land in `whittle_bench_<Mac>_<date>/`: `summary.md` to read, and `csv/` with every number as a row and
the Mac's spec in `device.csv`. Zip the whole folder and send it to whoever asked you to test.

Energy is the Mac energy protocol's headline measurement: a 1,024-token decode from a new chat, on every basis
(CPU + GPU, with ANE, with DRAM, with DRAM and DCS, the Mac's system power and the power supply's input; the
last two are supporting data, only with the battery not charging, so connect the charger straight to the Mac, no
hub or dock). The protocol's prompt sets with drafting (`--spec-type draft-mtp`, 1 draft; 2 are no faster than
none here) run through the Whittle engine's `tools/device_bench/tg_device_bench.py --backend llama-server
--server build/bin/llama-server --server-arms plain,mtp1`, the same driver every other engine's prompt sets use.

It refuses to measure on battery or in Low Power Mode, which caps the GPU's clock (turn it off in **System
Settings > Battery**, or `sudo pmset -a lowpowermode 0`). Before each model's measurements it checks that the Mac
is idle (the chip under 2 W); if not, the numbers are flagged BUSY in `summary.md` and kept out of the CSVs, and
the log names the processes using the most CPU: close them and run again. A measurement that fails (`--full`'s
32k on an 8 GB Mac, say) is reported as not measured, and the rest carries on.

The baseline is Qwen3.5-9B as a BF16 GGUF (about 18 GB), made from
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with
`python3 convert_hf_to_gguf.py <its folder> --outtype bf16 --outfile Qwen3.5-9B-BF16.gguf` (the packages in
`requirements/requirements-convert_hf_to_gguf.txt`). It needs a Mac with 32 GB or more: on a smaller one the
bench reports that it doesn't fit and measures Whittle alone.

On an iPhone, the [Whittle engine](https://github.com/literal-labs/whittle-engine)'s iPhone bench builds this
fork's `llama-bench` into its app and measures the GGUF beside the engine on the same phone. It needs nothing
beyond the engine's iPhone setup (a Mac with Xcode, an Apple ID, the phone on a cable; see its README) except
`ios/iphone_setup.sh --with-llama-cpp` and `whittle-9b-WTG2_0.gguf` in `~/whittle-bench/models/`. iPhone apps
built on upstream llama.cpp cannot load this GGUF: its weight type exists only in this fork.

## More

[docs/whittle.md](docs/whittle.md): the format, how it is checked against the Whittle engine, the speed on an M5
and an iPhone 17 Pro, the kernels, and what is not done yet. Everything else is llama.cpp's own:
[upstream README](https://github.com/ggml-org/llama.cpp/blob/master/README.md), [docs/](docs/).

## Licence

MIT, as llama.cpp (`LICENSE`).
