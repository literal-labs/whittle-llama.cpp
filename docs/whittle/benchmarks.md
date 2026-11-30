# Benchmarks

## Speed

On an M5 MacBook Pro, plugged in, on Metal:

| | This fork (`llama-bench -fa 1`) | Whittle engine |
| --- | --- | --- |
| Decode, tg128 | 42.1 tokens/s | 48.5 tokens/s |
| Prefill, pp512 | 728 tokens/s | 1,228 tokens/s |
| Decode with the MTP head (`llama-cli`, greedy) | 50.2 tokens/s | |

On an iPhone 17 Pro (A19 Pro, `llama-bench` built into an app, one repetition):

| | This fork | Whittle engine |
| --- | --- | --- |
| Decode, tg128 | 26.0 tokens/s | 28.3 tokens/s |
| Prefill, pp512 | 430 tokens/s | 621 tokens/s |
| Time to first token, 128 tokens | 0.35 s | |
| Time to first token, 512 tokens | 1.20 s | |

Prefill uses the matrix units on the M5 and the A19 Pro. Without them, with the ternary GEMV alone, pp512
drops to 119 tokens a second on the M5 and 66 on the iPhone. [The weight format](format.md#metal-kernels)
explains the kernels, and why prefill is still behind the engine.

## Measure your own Mac

`scripts/whittle-bench.py` checks the fork's output against a stored reference, then measures the numbers
above on any Apple-silicon Mac. It writes a readable summary and a set of CSV files.

### Before you start

1. Build `llama-bench` and `llama-whittle-logits` ([Building](build.md)). If you built before, update and
   rebuild first:

   ```sh
   git pull
   HF_UI_VERSION=b12484 cmake -B build
   cmake --build build --config Release -j --target llama-bench llama-whittle-logits
   ```

2. Install [macmon](https://github.com/vladkens/macmon), which reads the chip's power. The bench uses it for
   energy per token and to let the GPU cool before each measurement:

   ```sh
   brew install macmon
   ```

3. Download `whittle-9b-WTG2_0.gguf` into `~/models/whittle/`
   ([quick start](../../README.md#download-the-model)). The bench looks for it there by default. If you keep
   your models somewhere else, set `WHITTLE_MODELS` to that folder or pass `--model` with the file's path.

4. For the full runs, plug the Mac in, turn Low Power Mode off (**System Settings > Battery**, or
   `sudo pmset -a lowpowermode 0`) and close other apps.

### Run it

| Step | Command | Time |
| --- | --- | --- |
| 1. Smoke test | `python3 scripts/whittle-bench.py --model ~/models/whittle/whittle-9b-WTG2_0.gguf --smoke` | about a minute, on battery or mains |
| 2. Standard run | `python3 scripts/whittle-bench.py --model ~/models/whittle/whittle-9b-WTG2_0.gguf` | 2 to 3 minutes on an M5; longer on a Mac without a fan, which waits to cool down between measurements |
| 3. Long contexts (16 GB of memory or more) | step 2 with `--full` added | 10 to 20 minutes |

The smoke test should report that the parity check passes. The standard run measures:

- decode speed (tg128) and prefill speed (pp512);
- time to first token at 128, 512, 1,024 and 4,096 prompt tokens;
- decode speed with 4,096 tokens already in the context;
- the process's peak memory, for a new chat and at 4,096 tokens;
- energy per token over a 1,024-token decode from a new chat ([Energy](#energy)).

`--full` adds time to first token at 16k and 32k tokens and decode at 16k, 32k and 64k.

### Energy

Energy per token over a 1,024-token decode from a new chat is the main energy figure, the same one the
Whittle engine's Mac energy benchmark reports. macmon splits the Mac's power into parts, and the bench writes
one CSV row for each way of adding them up:

| Basis | What it counts | Needs |
| --- | --- | --- |
| CPU and GPU | the CPU and GPU only, as powermetrics-based figures do | |
| Chip | CPU, GPU and Neural Engine | |
| With DRAM | the chip plus memory | |
| With DRAM and DCS | the above plus the memory controller and fabric | macmon 0.12 |
| System power | the whole Mac | macmon 0.12, battery not charging |
| Power supply input | the DC power the Mac draws from its charger | macmon 0.12, battery not charging, charger plugged straight into the Mac |

CPU and GPU, and with DRAM, are the main figures. System power and power supply input are supporting data.
They only count when the battery isn't charging, because charging shows up in both. Plug the charger
straight into the Mac rather than through a USB-C hub or dock, which can make the input reading wrong. None
of these figures is wall power, and none has idle power subtracted.

### Prompt sets and speculative decoding

The bench doesn't run the Whittle engine's prompt sets (copy-heavy, everyday and coding-agent prompts,
thinking off, greedy, 256 tokens each) or measure speculative decoding. For those, use the engine's own
driver with this fork's `llama-server`. From a clone of
[whittle-engine](https://github.com/literal-labs/whittle-engine):

```sh
python3 tools/device_bench/tg_device_bench.py --backend llama-server \
  --server <path to this fork>/build/bin/llama-server --server-arms plain,mtp1 \
  --model ~/models/whittle/whittle-9b-WTG2_0.gguf --model-id whittle-ternary-9b --out <results folder>
```

`mtp1` drafts one token with the MTP head (`--spec-type draft-mtp`). There is no `mtp2` arm, because drafting
two tokens is no faster than not drafting in this fork.

### Compare with Qwen3.5-9B

To measure the model Whittle 9B was made from in the same way, make a BF16 GGUF of
[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (about 18 GB) with upstream's converter and pass it
as `--baseline`. The commands below assume the Qwen checkpoint is in `~/models/Qwen3.5-9B`, but any folder
works:

```sh
python3 -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
python3 convert_hf_to_gguf.py ~/models/Qwen3.5-9B --outtype bf16 --outfile ~/models/Qwen3.5-9B-BF16.gguf
python3 scripts/whittle-bench.py --model ~/models/whittle/whittle-9b-WTG2_0.gguf \
  --baseline ~/models/Qwen3.5-9B-BF16.gguf
```

The baseline needs a Mac with 32 GB of memory or more. On a smaller one, the bench reports that it doesn't
fit and measures Whittle 9B alone.

### What it checks before measuring

The bench won't measure on battery or in Low Power Mode, because Low Power Mode caps the GPU's clock.
`--allow-battery` and `--allow-low-power` override this, but then the run writes no CSV rows.

Before each model's measurements, it checks that the Mac is idle, with the chip drawing under 2 W. If
something else is running, it measures anyway, marks those numbers BUSY in `summary.md`, leaves them out of
the CSVs and logs the processes using the most CPU. Close them and run again.

If one measurement fails, for example decode at 32k running out of GPU memory on an 8 GB Mac, the bench
reports it as not measured and carries on with the rest.

### The parity check

The parity check runs every position's logits over a fixed text and compares them with the reference in
`scripts/whittle-bench-refs/`, named by the first 12 characters of the model's sha256. It passes when the
logits are bit-identical, or when the argmax differs at no more than 2 positions. A different GPU family
can run some of llama.cpp's own kernels, such as attention and the norms, in its own way, so its logits
needn't match bit for bit. The check then runs the same text one token at a time, through the decode
kernels, and holds that to the same standard. The reference also holds the Whittle engine's argmax over the
same text: on an M5, all 84 positions agree.

`--make-ref` writes the current Mac's result as a new reference, for a model that doesn't have one yet.

### The results

Results go in a new folder, `whittle_bench_<Mac>_<date>_<energy mode>/`, in the directory you ran the bench
from:

- `summary.md`, to read;
- `results.json`, everything the run recorded;
- `csv/`, with `throughput.csv`, `ttft.csv`, `energy.csv` and `memory.csv` (one row per number, with the
  device, setting, engine, date and who ran it) and `device.csv` (the Mac's chip, cores, memory, GPU memory
  budget, macOS version, power state, the model's sha256 and the parity result).

The `by` column defaults to your `git config user.name`; pass `--by <name>` to record something else.
The columns match the Whittle engine's benches, so rows from both, and from any number of Macs, append to
one table. A smoke test, or a run on battery, writes only the device row.

| Option | What it does |
| --- | --- |
| `--model <gguf>` | the Whittle GGUF (default `whittle-9b-WTG2_0.gguf` in `$WHITTLE_MODELS`, or in `~/models/whittle`) |
| `--smoke` | parity, tg128 and pp512 once; fine on battery |
| `--full` | adds the 16k, 32k and 64k measurements |
| `--baseline <gguf>` | also measures another GGUF the same way |
| `--only parity` or `--only bench` | runs one half |
| `--no-energy` | measures without macmon: no energy numbers and no cool-down |
| `--out <dir>` | where to write the results (default a `whittle_bench_...` folder in the current directory) |
| `--bin-dir <dir>` | where `llama-bench` and `llama-whittle-logits` are (default `build/bin`) |

## On an iPhone

The [Whittle engine](https://github.com/literal-labs/whittle-engine)'s iPhone bench can build this fork's
`llama-bench` into its app and measure the GGUF beside the engine on the same phone, into the same CSV
columns. Follow the engine's iPhone setup (a Mac with Xcode, an Apple ID and the phone on a cable), run
`ios/iphone_setup.sh --with-llama-cpp`, and put `whittle-9b-WTG2_0.gguf` in `~/models/whittle/`.

iPhone apps built on upstream llama.cpp can't load this GGUF, because its weight type exists only in this
fork.
