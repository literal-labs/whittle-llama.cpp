# The weight format

Whittle 9B is Qwen3.5-9B with every linear layer's weights in {-1, 0, +1}. Each group of 128 inputs has a
level and each row has a scale. Activations are coded as 8-bit integers, so each weight product is an exact
integer sum. This page describes how the fork stores and computes that in ggml.

## The arithmetic of one linear layer

For an input `x` with `K` features and a row of ternary weights `T`:

```
xr = bf16(c * FWHT_512(s . bf16(x)))                                 per 512-block of the input; s fixed signs, c = bf16(1/sqrt(512))
sx = 6 * sqrt(sum(xr^2) / K) / 127,  q = clamp(rint(xr / sx), -127, 127)     one scale per row
y  = bf16(f32(sum_g L[g] * sum_{k in g} q[k] * T[k]) * sx * gw)              T in {-1, 0, +1}
```

The input is rotated block by block with a fast Walsh-Hadamard transform, then coded to int8 with one scale
`sx`. The product sums `q * T` exactly in integers within each 128-input group `g`, weights each group by its
level `L[g]`, and scales the total by `sx` and the row scale `gw`.

## The ggml types

Three types carry this (`ggml/src/ggml-common.h`):

| Type | What it holds | Bits per weight |
| --- | --- | --- |
| `WTG2_0` | the ternary weights as (P, N) bit masks per 32 inputs, a level `L` per 128 inputs and the row scale `gw` | 2.125 |
| `WTG_A` | a coded input: `sx`, the int8 `q`, and `q` again as bit-planes for popcount products | activations only |
| `WTG_E` | the embedding, ternary in the rotated basis with a scale per 128; the lookup rotates it back | 2.25 |

`WTG2_0` has type id 96. Its earlier name was `WTG`, and `gguf-py` keeps `WTG` as an alias, so GGUFs written
under that name load unchanged. A denser Whittle layout, `WTG1_0`, has no GGUF type in this fork.

`WTG2_0` has no `to_float`. No backend can turn it back into floats and multiply it by an input that hasn't
been rotated and coded, which would give the wrong answer.

## Graph changes

The fork's changes to the Qwen3.5 graph are in `src/models/qwen35.cpp` and `src/llama-graph.cpp`:

- `build_wtg_input` codes each linear layer's input once, as a `CPY` to `WTG_A`. Linear layers that read
  the same input share that code.
- `build_whittle_head` adds a second ternary head, the plane, over 32,768 of the vocabulary rows, in bf16.

The rest of the model (norms, attention, DeltaNet) is upstream's and sums in upstream's order.

## Metal kernels

The Metal kernels are in `ggml/src/ggml-metal/kernels/whittle.metal`. A product with fewer than 16 rows
runs as a GEMV. From 16 rows up, which covers prefill, it runs as a GEMM:

- `kernel_mul_mm_wtg_t` on the matrix units of an M5 or A19 (Metal 4 `matmul2d`, int8 × int8 into int32);
- `kernel_mul_mm_wtg` on simdgroup matrices on earlier chips.

Both GEMMs are exact, so they give the same result as the GEMV bit for bit. On an M5, pp512 runs at 728
tokens a second with the first, 221 with the second and 119 with the GEMV alone.

Two environment variables change the choice, for testing:

| Variable | Effect |
| --- | --- |
| `GGML_METAL_WTG_TENSOR_DISABLE=1` | use the simdgroup GEMM even where the matrix units are available |
| `GGML_METAL_WTG_MM_MIN=<rows>` | the number of rows at which the GEMM takes over from the GEMV |

`whittle.metal` compiles with IEEE arithmetic (`#pragma METAL fp math_mode(safe)`), as the CPU computes.
Under Metal's default fast math, the compiler reorders each kernel's `sum * sx * gw` in its own way, and the
GEMV and the GEMMs then round to bf16 differently.

## Known limits

- Prefill is slower than in the Whittle engine (728 against 1,228 tokens a second on an M5). The ternary
  GEMM matches the engine's; the gap is in attention, DeltaNet and coding the inputs, which use llama.cpp's
  kernels.
- With the MTP head on, greedy output is not identical to plain greedy output
  ([Running](running.md#speculative-decoding-with-the-mtp-head)). Drafting two tokens is no faster than none
  yet.
- CUDA, Vulkan and the other backends have no `WTG2_0` kernels and fall back to the CPU.
