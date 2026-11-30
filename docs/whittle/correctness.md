# Correctness

The [Whittle engine](https://github.com/literal-labs/whittle-engine) is the reference implementation of
Whittle 9B. This fork's output is checked against it at three levels: single layers, every position's
logits over a fixed text, and greedy generation.

## Results

### Single layers

On the CPU, each ternary linear layer's output is bit-identical to the engine's (1,024
outputs at K = 4,096 and at K = 12,288). The embedding lookup is bit-identical too, on the CPU and on Metal.

### Logits

The logits over 126 tokens of fixed text, compared at every position:

| This fork | Whittle engine | Same argmax | Mean KL | Max KL |
| --- | --- | --- | --- | --- |
| CPU | CPU | 125/126 | 1.8e-3 | 3.1e-2 |
| Metal | Metal | 125/126 | 2.2e-3 | 2.0e-2 |
| (the engine's own Metal) | CPU | 124/126 | 2.8e-3 | 6.6e-2 |

The last row compares the engine with itself across backends, to show how much difference rounding alone
makes.

On Metal, the 126 positions run as one batch through the prefill GEMM. The GEMV and both GEMMs give the same
logits bit for bit. The small differences come from the rest of the model (norms, attention, DeltaNet),
which sums in llama.cpp's own order rather than the engine's. On Metal, the input code's scale also sums its
squares in parallel, so its last bit can differ from the CPU's; the engine does the same.

The CPU rows come from a build without Metal ([Building](build.md#without-metal)). In a Metal build,
`-ngl 0` still sends large batches to the GPU.

### Greedy generation

On the CPU, the fork matches the engine token for token for 64 tokens on two prompts,
and for 20 tokens to the end of a chat reply. On a third prompt the two diverge at token 40, on a near-tie.

## Checking it yourself

`llama-whittle-logits` (`examples/whittle-logits`) dumps every position's logits for a list of token ids,
or prints a greedy continuation as ids. The Whittle engine's `tg_cli` does the same, so the two outputs can
be compared directly. Build `tg_cli` from the [Whittle engine](https://github.com/literal-labs/whittle-engine)
repository, and `llama-whittle-logits` as in [Building](build.md). The compare script needs NumPy.

```sh
IDS=$(build/bin/llama-whittle-logits -m whittle-9b-WTG2_0.gguf -p "some text" --tokenize)
build/bin/llama-whittle-logits -m whittle-9b-WTG2_0.gguf --ids "$IDS" --dump fork.f32 -ngl 99
tg_cli whittle-9b-WTG2_0.whittlebin --ids "$IDS" --dump engine.f32 --metal
python3 examples/whittle-logits/compare.py engine.f32 fork.f32 --ids "$IDS"
```

For the CPU, use a CPU-only build of the fork with `-ngl 0`, and leave out `--metal` on `tg_cli`.
`compare.py` prints how many positions agree on the argmax, the KL divergence, how many rows are
bit-identical and each side's mean next-token loss.

For greedy ids instead of logits, use `-n 64 --greedy-ids` on `llama-whittle-logits` and `--greedy-ids` on
`tg_cli`.

## Backend tests

The fork adds cases to upstream's backend tests. They check the `WTG2_0` product and the `WTG_E` lookup on
each backend against the CPU:

```sh
cmake --build build --config Release -j --target test-backend-ops
build/bin/test-backend-ops -o MUL_MAT
build/bin/test-backend-ops -o GET_ROWS
```

`scripts/whittle-bench.py` also runs a parity check against a stored reference on every run
([Benchmarks](benchmarks.md#the-parity-check)).
