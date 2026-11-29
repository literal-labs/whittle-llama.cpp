# Whittle ternary-grouped models

This fork runs Whittle's ternary Qwen3.5 models (weight format "ternary-grouped") in llama.cpp, on the
CPU and on Metal. Everything here is on the `whittle` branch (the default; `master` is upstream llama.cpp,
unchanged): `git clone --branch whittle https://github.com/literal-labs/whittle-llama.cpp.git`.

A model ships as a `.whittlebin`. `convert_whittlebin_to_gguf.py` turns it into a GGUF:

```sh
python convert_whittlebin_to_gguf.py model.whittlebin --hf-dir <Qwen3.5 dir> --outfile whittle-9b-WTG2_0.gguf [--name "Whittle 9B"]
llama-cli -m whittle-9b-WTG2_0.gguf -ngl 99 -fa 1
llama-cli -m whittle-9b-WTG2_0.gguf -ngl 99 -fa 1 --spec-type draft-mtp --spec-draft-n-max 1   # with its MTP head
```

Whittle 9B as a GGUF, ready to run (internal for now): `whittle-9b-WTG2_0.gguf` (released as `whittle-9b-WTG.gguf`; 2.53 GB, sha256
`d3e817ae860c8cd877e34a308bb149be36cc2cca26a105c1e449a1aff32d4a77`) in the
[v15841 release folder](https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO) on the Literal Labs Share drive, beside the `.whittlebin` it was converted from
and a `SHA256SUMS` (`shasum -a 256 -c SHA256SUMS`). `scripts/whittle-bench.py`'s parity reference is for
that file.

`--hf-dir` holds `config.json`, `tokenizer.json` and `tokenizer_config.json`, the model's own or its base
model's (Qwen/Qwen3.5-9B for a 9B). The converter needs the packages in `requirements/requirements-convert_hf_to_gguf.txt`.

## The format

A linear's served arithmetic (exact, integer):

```
xr = bf16(c * FWHT_512(s . bf16(x)))      per 512-block of the input; s fixed signs, c = bf16(1/sqrt(512))
sx = 6 * sqrt(sum(xr^2) / K) / 127,  q = clamp(rint(xr / sx), -127, 127)       one scale per row
y  = bf16(f32(sum_g L[g] * sum_{k in g} q[k] * T[k]) * sx * gw)                  T in {-1, 0, +1}
```

Three ggml types carry it (`ggml/src/ggml-common.h`):

| type | holds | bits a weight |
|---|---|---|
| `WTG2_0` (was `WTG`) | the ternary weights as (P, N) masks per 32 inputs, a level `L` per 128, the row scale `gw` | 2.125 |
| `WTG_A` | an input's code: `sx`, the int8 `q`, and `q` as bit-planes (for popcount GEMVs) | (activations only) |
| `WTG_E` | the embedding, ternary in the rotated basis with a scale per 128; a lookup rotates it back | 2.25 |

The graph codes each linear's input once (`build_wtg_input`, a `CPY` to `WTG_A`), so the linears that read
the same input share the code. The head adds a second ternary head (the plane) on 32,768 vocabulary
rows, in bf16 (`build_whittle_head`). `WTG2_0` has no `to_float`, so no backend can dequantize it and multiply
it by an input that has not been rotated.

## Correctness

- **Per linear, CPU:** bit-identical to the reference engine (1,024 outputs at K = 4,096 and 12,288). The
  embedding lookup is bit-identical too (CPU and Metal).
- **End to end, 126 tokens of fixed text, every position's logits.** Every row compares with the reference engine:

  | this fork | reference engine | argmax | KL mean | KL max |
  |---|---|---|---|---|
  | CPU | CPU | 125/126 | 1.8e-3 | 3.1e-2 |
  | Metal | Metal | 125/126 | 2.2e-3 | 2.0e-2 |
  | (the engine's own Metal) | CPU | 124/126 | 2.8e-3 | 6.6e-2 |

  On Metal the 126 positions run as one batch, through the prefill GEMM; the GEMV and both GEMMs give the
  same logits bit for bit. The rest of the model (norms, attention, DeltaNet) sums in llama.cpp's own orders. The CPU rows come
  from a build without Metal: in a Metal build, `-ngl 0` still offloads large batches to the GPU. On Metal, the code's
  scale sums the squares in parallel, so it can differ from the CPU's in its last bit. The engine does the same.
- **Greedy:** identical to the engine on the CPU for 64/64 tokens on two prompts and 20/20 to EOS on a
  chat prompt. A third prompt diverges at token 40, on a near-tie.

### Checking it yourself

`llama-whittle-logits` (`examples/whittle-logits`) dumps every position's logits for a list of token ids,
or prints a greedy continuation as ids, so the output can be set beside the Whittle engine's
(`tg_cli --ids ... --dump` / `--greedy-ids`):

```sh
IDS=$(llama-whittle-logits -m model.gguf -p "some text" --tokenize)
llama-whittle-logits -m model.gguf --ids "$IDS" --dump fork.f32 -ngl 99    # -ngl 0 for the CPU
tg_cli model.whittlebin --ids "$IDS" --dump engine.f32 --metal              # no --metal for the CPU
python examples/whittle-logits/compare.py engine.f32 fork.f32 --ids "$IDS"
```

`test-backend-ops -o MUL_MAT` and `-o GET_ROWS` also cover the WTG product and the WTG_E lookup
against the CPU.

## Measuring it on a Mac

`scripts/whittle-bench.py` runs a parity check and the standard numbers on any Apple-silicon Mac, and
writes them as a summary and as CSV rows:

```sh
cmake -B build && cmake --build build --config Release -j --target llama-bench llama-whittle-logits   # once
brew install macmon                                                     # once: energy per token, and a cool GPU before each measurement
python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf --smoke    # minutes, battery is fine
python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf            # about 15 min, on mains, Mac left alone
python3 scripts/whittle-bench.py --model whittle-9b-WTG2_0.gguf --baseline Qwen3.5-9B-BF16.gguf   # + the model it came from
```

- **Parity:** every position's logits over a fixed text, against `scripts/whittle-bench-refs/<model
  sha256[:12]>.json`. Bit-identical logits, or an argmax within 2 positions on another GPU family, pass.
  The reference also holds the Whittle engine's argmax over the same text (84/84 agree on the M5).
- **Bench** (`llama-bench -fa 1 -ngl 99`): tg128, pp512, time to first token at 128 to 4,096 tokens,
  decode at a 4k depth (`--full`: 16k and 32k too), peak process memory (`/usr/bin/time -l`) and, with
  macmon, the chip's energy per token over a 1,024-token decode (a measuring run needs macmon; `--no-energy` skips it).

Results land in `whittle_bench_<Mac>_<date>/`: `summary.md` to read, and `csv/` with `throughput.csv`,
`ttft.csv`, `energy.csv` and `memory.csv` (one row per number, with the device, setting, engine, source,
date and who ran it, `--by`) and `device.csv` (the Mac's spec: chip, CPU and GPU cores, RAM, GPU memory
budget, macOS, power state, the model's sha256 and the parity result). These are the same columns as the
Whittle engine's benches write, so rows from both and from any number of Macs append to one table. Smoke
checks and runs on battery give the device row only. `--make-ref` writes a new reference for a model.

On an iPhone, the Whittle engine's iPhone bench runs this fork too: `ios/iphone_setup.sh --with-llama-cpp`
in [whittle-engine](https://github.com/literal-labs/whittle-engine) builds this fork's `llama-bench` for
iOS and links it into the same app, and `ios/iphone_bench.py` then measures the GGUF beside the engine on
the same phone, into the same CSVs (the settings say `llama.cpp`).

## Speed (M5 MacBook Pro, Metal, on mains)

| | this fork (`llama-bench -fa 1`) | reference engine |
|---|---|---|
| decode, tg128 | 42.1 tok/s | 48.5 tok/s |
| prefill, pp512 | 728 tok/s | 1,228 tok/s |
| decode with MTP 1 (`llama-cli`, greedy) | 50.2 tok/s | |

Prefill (16 or more rows a product) runs on a GEMM: `kernel_mul_mm_wtg_t` on the matrix units of an M5 or
A19 (Metal 4 `matmul2d`, int8 x int8 into int32), `kernel_mul_mm_wtg` (simdgroup matrices) on earlier
chips. Both are exact, so they give the GEMV's result bit for bit. On the M5, pp512 is 728 tok/s with the
first, 221 with the second and 119 with the GEMV alone. `GGML_METAL_WTG_TENSOR_DISABLE=1` forces the
second; `GGML_METAL_WTG_MM_MIN=<rows>` moves the switch from the GEMV.

On an iPhone 17 Pro (A19 Pro, `llama-bench` linked into an app, one rep): pp512 430 tok/s (66 with the GEMV
alone), time to first token 0.35 s at 128 tokens and 1.20 s at 512, tg128 26.0 tok/s. The reference
engine on the same phone: 621 and 28.3 tok/s.

`whittle.metal` is compiled with IEEE arithmetic (`#pragma METAL fp math_mode(safe)`), as the CPU computes.
Under the library's default fast math, the compiler reassociated each kernel's `sum * sx * gw` its own way,
and the GEMV and the GEMMs rounded to bf16 differently.

## Not done yet

- Prefill is still below the engine's (728 against 1,228 tok/s on the M5): the GEMM is the engine's, and
  the rest is attention, DeltaNet and the input codes, in llama.cpp's kernels.
- With MTP, greedy output is not identical to plain greedy. The verify batch's attention and DeltaNet run
  different kernels from a one-token step, so near-ties can flip. MTP 2 is no faster than none yet.
- CUDA, Vulkan and other backends: WTG2_0 falls back to the CPU there.
- A GGUF export in the training pipeline, next to the whittlebin one.
