// Whittle ternary-grouped (WTG): the input's code, the exact integer GEMV, and the embedding lookup.
// See ggml-common.h for the arithmetic. The rotation and the lookup are bit-identical to the CPU's;
// the code's scale sums the row's squares in a parallel order, so it can differ from the CPU's in its
// last bit (as the reference engine's Metal path does).

#include "common.h"
#include "dequantize.h" // the block types (ggml-common.h)

constant uint32_t wtg_signs[QK_WTG / 32] = {
    0x8e3c0559, 0x707f878d, 0x7febc391, 0x9d5c26dd, 0x99428781, 0x71cc4337, 0x500d2165, 0xbc5887e1,
    0x1eae4c07, 0x2fe2a364, 0x94287e90, 0xa4e664f9, 0x563e00db, 0xde78c38b, 0xe2af2d64, 0x519da441,
};

static inline float wtg_sign(uint i) {
    return (wtg_signs[i >> 5] >> (i & 31u)) & 1u ? -1.0f : 1.0f;
}

// round to bf16, nearest even (NaN passes through)
static inline float wtg_rbf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return f;
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}

// bf16(c * FWHT_512(s . bf16(x))) for one 512-block, held by one simdgroup: lane l holds elements
// l + 32 i. Strides below 32 are lane shuffles, the rest are in registers. Every element sees the same
// additions in the same order as the CPU's butterfly, so the result is bit-identical to it.
static inline void wtg_rotate(device const float * x, ushort lane, thread float * v) {
    FOR_UNROLL (int i = 0; i < 16; i++) {
        v[i] = wtg_rbf(x[lane + 32*i]) * wtg_sign(lane + 32*i);
    }
    FOR_UNROLL (ushort h = 1; h < 32; h <<= 1) {
        FOR_UNROLL (int i = 0; i < 16; i++) {
            const float o = simd_shuffle_xor(v[i], h);
            v[i] = (lane & h) ? (o - v[i]) : (v[i] + o);
        }
    }
    FOR_UNROLL (int hh = 1; hh < 16; hh <<= 1) {
        FOR_UNROLL (int i = 0; i < 16; i++) {
            if (!(i & hh)) {
                const float a = v[i], b = v[i | hh];
                v[i]      = a + b;
                v[i | hh] = a - b;
            }
        }
    }
    FOR_UNROLL (int i = 0; i < 16; i++) {
        v[i] = wtg_rbf(v[i] * 0.044189453125f); // bf16(1/sqrt(512))
    }
}

// f32 rows -> WTG_A rows. One threadgroup a row; each simdgroup takes 512-blocks in turn. The rotation
// runs twice (for the scale, then for the code) rather than staging the row.
kernel void kernel_cpy_f32_wtg_a(
        constant ggml_metal_kargs_wtg_code & args,
        device const char * src0,
        device       char * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32];

    device const float * x = (device const float *) (src0 + (uint64_t) tgpig*args.nb01);
    device block_wtg_a * y = (device block_wtg_a *) (dst  + (uint64_t) tgpig*args.nb1);
    const int nb = args.ne00 / QK_WTG;

    float v[16];
    float ss = 0.0f;
    for (int b = sgitg; b < nb; b += nsg) {
        wtg_rotate(x + b*QK_WTG, tiisg, v);
        FOR_UNROLL (int i = 0; i < 16; i++) {
            ss = fma(v[i], v[i], ss);
        }
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < nsg; i++) {
        tot += red[i];
    }
    const float s = tot > 0.0f ? precise::divide(6.0f * precise::sqrt(precise::divide(tot, (float) args.ne00)), 127.0f) : 1.0f;

    for (int b = sgitg; b < nb; b += nsg) {
        wtg_rotate(x + b*QK_WTG, tiisg, v);
        device block_wtg_a * yb = y + b;
        FOR_UNROLL (int i = 0; i < 16; i++) {
            const int q = (int) clamp(rint(precise::divide(v[i], s)), -127.0f, 127.0f);
            yb->q[tiisg + 32*i] = (int8_t) q;
            // chunk i holds elements 32 i .. 32 i + 31, one a lane: its planes are ballots
            const uint a = (uint) abs(q);
            uint w = 0;
            FOR_UNROLL (int p = 0; p < 8; p++) {
                const uint bp = (uint) (ulong) simd_ballot(p == 0 ? q < 0 : ((a >> (p - 1)) & 1u) != 0u);
                w = tiisg == p ? bp : w;
            }
            if (tiisg < 8) {
                yb->pl[i][tiisg] = w;
            }
        }
        if (tiisg == 0) {
            yb->s = s;
            yb->pad[0] = yb->pad[1] = yb->pad[2] = 0.0f;
        }
    }
}

// sum_b 2^b (popc(P' & M_b) - popc(N' & M_b)) over one 32-input chunk, P' N' swapped where q < 0
static inline int wtg_chunk(uint P0, uint N0, uint4 a, uint4 b) {
    const uint S = a.x;
    const uint P = (P0 & ~S) | (N0 & S), N = (N0 & ~S) | (P0 & S);
    const uint M[7] = { a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    int d = 0;
    FOR_UNROLL (int i = 0; i < 7; i++) {
        d += ((int) popcount(P & M[i]) - (int) popcount(N & M[i])) << i;
    }
    return d;
}

#define WTG_NSG 8

// y[m][n] = bf16(f32(sum_g L * sum q T) * s_m * g_n). MR activation rows share every weight load; each
// simdgroup takes R weight rows, each lane CH consecutive 32-input chunks a step. The integer sums are
// exact in any order, so a row's result does not depend on MR, R or CH.
template <int MR, int R, int CH>
kernel void kernel_mul_mv_wtg(
        constant ggml_metal_kargs_mul_mv_wtg & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int n0 = (int) (tgpig.x*WTG_NSG + sgitg)*R;
    const int m0 = (int) tgpig.y*MR;
    if (n0 >= args.ne01) {
        return;
    }
    const int kc = args.ne00 / 32;
    const int mr = min(MR, args.ne11 - m0);

    device const char * wr[R];
    FOR_UNROLL (int r = 0; r < R; r++) {
        wr[r] = src0 + (uint64_t) min(n0 + r, args.ne01 - 1)*args.nb01;
    }
    int acc[R][MR];
    FOR_UNROLL (int r = 0; r < R; r++) {
        FOR_UNROLL (int m = 0; m < MR; m++) {
            acc[r][m] = 0;
        }
    }

    for (int c0 = tiisg*CH; c0 < kc; c0 += 32*CH) {
        uint2 w[R][CH];
        int   L[R][CH];
        FOR_UNROLL (int r = 0; r < R; r++) {
            FOR_UNROLL (int j = 0; j < CH; j++) {
                const int ch = min(c0 + j, kc - 1);
                device const char * blk = wr[r] + (ch / 16)*sizeof(block_wtg);
                w[r][j] = ((device const uint2 *) (blk + 8))[ch % 16];
                L[r][j] = (int) ((device const uint8_t *) (blk + 4))[(ch % 16) / 4];
            }
        }
        FOR_UNROLL (int j = 0; j < CH; j++) {
            const int ch = c0 + j;
            if (ch >= kc) {
                break;
            }
            FOR_UNROLL (int m = 0; m < MR; m++) {
                if (m >= mr) {
                    break;
                }
                device const block_wtg_a * xb = (device const block_wtg_a *) (src1 + (uint64_t) (m0 + m)*args.nb11) + ch / 16;
                device const uint4 * pl = (device const uint4 *) xb->pl[ch % 16];
                const uint4 p0 = pl[0], p1 = pl[1];
                FOR_UNROLL (int r = 0; r < R; r++) {
                    acc[r][m] += L[r][j] * wtg_chunk(w[r][j].x, w[r][j].y, p0, p1);
                }
            }
        }
    }

    FOR_UNROLL (int r = 0; r < R; r++) {
        const int n = n0 + r;
        const float g = *(device const float *) wr[r];
        FOR_UNROLL (int m = 0; m < MR; m++) {
            if (m >= mr) {
                break;
            }
            const int tot = simd_sum(acc[r][m]);
            if (tiisg == 0 && n < args.ne01) {
                const float s = *(device const float *) (src1 + (uint64_t) (m0 + m)*args.nb11);
                ((device float *) (dst + (uint64_t) (m0 + m)*args.nb1))[n] = wtg_rbf((float) tot * s * g);
            }
        }
    }
}

typedef decltype(kernel_mul_mv_wtg<1, 1, 4>) kernel_mul_mv_wtg_t;

template [[host_name("kernel_mul_mv_wtg_m1")]] kernel kernel_mul_mv_wtg_t kernel_mul_mv_wtg<1, 1, 4>;
template [[host_name("kernel_mul_mv_wtg_m2")]] kernel kernel_mul_mv_wtg_t kernel_mul_mv_wtg<2, 2, 1>;
template [[host_name("kernel_mul_mv_wtg_m4")]] kernel kernel_mul_mv_wtg_t kernel_mul_mv_wtg<4, 2, 1>;
template [[host_name("kernel_mul_mv_wtg_m8")]] kernel kernel_mul_mv_wtg_t kernel_mul_mv_wtg<8, 2, 1>;

// WTG_E rows, rotated back: x_j = sum_k y_k R[j,k] with R = diag(s) H / sqrt(512), a sequential fma
// over k (one thread an output), rounded to bf16: bit-identical to the CPU's lookup.
// One threadgroup of 512 threads per (512-block, id).
kernel void kernel_get_rows_wtg_e(
        constant ggml_metal_kargs_get_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tpitg [[thread_index_in_threadgroup]]) {
    threadgroup float v[QK_WTG];

    const int b   = tgpig.x;
    const int i10 = tgpig.y;
    const int i11 = tgpig.z;
    const int32_t r = ((device const int32_t *) (src1 + i11*args.nb11 + i10*args.nb10))[0];

    device const block_wtg_e * xb = (device const block_wtg_e *) (src0 + (uint64_t) r*args.nb01 + (uint64_t) i11*args.nb02) + b;
    {
        const uint k = tpitg;
        const uint P = xb->pn[2*(k/32)], N = xb->pn[2*(k/32) + 1];
        v[k] = (float) ((int) ((P >> (k & 31u)) & 1u) - (int) ((N >> (k & 31u)) & 1u)) * xb->gs[k/128];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint  j  = tpitg;
    const float cs = 0x1.6a09e6p-5f * wtg_sign(j); // 1/sqrt(512) in f32, as the CPU computes it
    float acc = 0.0f;
    for (uint k = 0; k < QK_WTG; k++) {
        acc = fma(v[k], (popcount(j & k) & 1u) ? -cs : cs, acc);
    }
    ((device float *) (dst + (uint64_t) i10*args.nb1 + (uint64_t) i11*args.nb2))[b*QK_WTG + j] = wtg_rbf(acc);
}
