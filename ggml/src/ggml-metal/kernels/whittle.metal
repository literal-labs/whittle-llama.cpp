// Whittle ternary-grouped (WTG): the input's code, the exact integer GEMV, and the embedding lookup.
// See ggml-common.h for the arithmetic. The rotation and the lookup are bit-identical to the CPU's;
// the code's scale sums the row's squares in a parallel order, so it can differ from the CPU's in its
// last bit (as the reference engine's Metal path does).

#include "common.h"
#include "dequantize.h" // the block types (ggml-common.h)

// IEEE arithmetic in this file, as on the CPU. The library is otherwise compiled with fast math, which
// lets the compiler reassociate a product's epilogue (sum * s * g) differently in each kernel, so the
// GEMV and the GEMMs would round to bf16 differently. With this, they agree bit for bit.
#pragma METAL fp math_mode(safe)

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

// The prompt-side products: many activation rows at once on the matrix hardware. Both kernels are
// exact: W = T L and q are integers below 128 in magnitude, so their result is kernel_mul_mv_wtg's
// bit for bit. A weight row's 32-input chunk c sits in block c / 16: its (P, N) masks at byte
// 8 + 8 (c % 16), its level at byte 4 + (c % 16) / 4. An activation row's codes are int8 after each
// block_wtg_a's scale and bit-planes.

static inline device const char * wtg_chunk_blk(device const char * row, int c) {
    return row + (c >> 4)*(int) sizeof(block_wtg);
}

static inline device const int8_t * wtg_a_q(device const char * row, int k) {
    return (device const int8_t *) (row + (k / QK_WTG)*(int) sizeof(block_wtg_a) + 16 + QK_WTG) + k % QK_WTG;
}

// simdgroup matrices, every Apple GPU. 64 weight rows x 32 activation rows a threadgroup of four
// simdgroups (each 32 x 16), K in steps of 32, operands staged in 8 x 8 blocks as kernel_mul_mm
// stages them. Operands are exact in half and a product is at most 127 * 127, so any partial sum over
// 1024 inputs is an integer below 2^24 and the float accumulators are exact in any order; every 1024
// inputs (and at the end) they are folded into int32 through threadgroup memory.
// Threadgroup memory: 6 KB, set by the host.
kernel void kernel_mul_mm_wtg(
        constant ggml_metal_kargs_mul_mv_wtg & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sg    [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32;
    threadgroup half * sa = (threadgroup half *) shmem;
    threadgroup half * sb = sa + NR0*NK;

    const int r0 = (int) tgpig.y*NR0;
    const int r1 = (int) tgpig.x*NR1;

    // loaders: weights, two threads a row (16 inputs each); activations, four threads a row (8 each)
    const short lr0 = tid / 2, il0 = tid % 2;
    device const char * wrow = src0 + (uint64_t) min(r0 + lr0, args.ne01 - 1)*args.nb01;
    const short lr1 = tid / 4, iy = 8*(tid % 4);
    device const char * xrow = src1 + (uint64_t) min(r1 + lr1, args.ne11 - 1)*args.nb11;

    simdgroup_half8x8  ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    FOR_UNROLL (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    int iacc[16];
    FOR_UNROLL (short e = 0; e < 16; e++) {
        iacc[e] = 0;
    }
    threadgroup float * fs = (threadgroup float *) shmem + (sg % 2)*512;

    for (int k0 = 0; k0 < args.ne00; k0 += NK) {
        const int c = k0 / 32;
        device const char * blk = wtg_chunk_blk(wrow, c);
        const uint2 w  = ((device const uint2 *) (blk + 8))[c & 15];
        const half  hl = (half) (int) ((device const uint8_t *) (blk + 4))[(c & 15) >> 2];
        const uint P = w.x >> (16*il0), N = w.y >> (16*il0);
        half wv[16];
        FOR_UNROLL (short i = 0; i < 16; i++) {
            wv[i] = select(select(0.0h, -hl, bool((N >> i) & 1u)), hl, bool((P >> i) & 1u));
        }
        device const char4 * xs = (device const char4 *) wtg_a_q(xrow, k0 + iy);
        const half4 x0 = half4(xs[0]), x1 = half4(xs[1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < 16; i++) {
            const short ib = 8*(2*il0 + i/8) + lr0/8;
            sa[64*ib + 8*(i % 8) + lr0 % 8] = wv[i];
        }
        {
            const short ib = 4*(tid % 4) + lr1/8;
            threadgroup half4 * d = (threadgroup half4 *) (sb + 64*ib + 8*(lr1 % 8));
            d[0] = x0;
            d[1] = x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half * lsma = sa + 4*64*(sg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sg / 2);
        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i % 4], mc[i]);
            }
            lsma += 8*64;
            lsmb += 4*64;
        }

        if (((k0 + NK) & 1023) == 0 || k0 + NK >= args.ne00) {
            FOR_UNROLL (short pass = 0; pass < 2; pass++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg / 2 == pass) {
                    FOR_UNROLL (short i = 0; i < 8; i++) {
                        simdgroup_store(mc[i], fs + 8*(i % 4) + 8*32*(i/4), 32, 0, false);
                        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    FOR_UNROLL (short e = 0; e < 16; e++) {
                        iacc[e] += (int) fs[32*e + lane];
                    }
                }
            }
        }
    }

    const int n = r0 + 32*(sg % 2) + lane;
    if (n >= args.ne01) {
        return;
    }
    const float g = *(device const float *) (src0 + (uint64_t) n*args.nb01);
    for (short e = 0; e < 16; e++) {
        const int m = r1 + 16*(sg / 2) + e;
        if (m >= args.ne11) {
            break;
        }
        const float s = *(device const float *) (src1 + (uint64_t) m*args.nb11);
        ((device float *) (dst + (uint64_t) m*args.nb1))[n] = wtg_rbf((float) iacc[e] * s * g);
    }
}

#ifdef GGML_METAL_HAS_TENSOR
// The matrix units of M5 / A19 and later (Metal 4 matmul2d), int8 x int8 -> int32: every partial sum
// is an exact int32 (|sum| <= 127 * 127 * K). TN weight rows x TM activation rows a threadgroup of NSG
// simdgroups, K in steps of KS. Each step the threadgroup decodes its TN x KS weights to int8 in
// threadgroup memory, one 32-input chunk a thread a pass, while the next step's masks and levels load;
// the activations' codes are read in place.
static inline uint wtg_spread(uint nib) {
    return (nib*0x00204081u) & 0x01010101u;
}

template <int TN, int TM, int KS, int NSG>
kernel void kernel_mul_mm_wtg_t(
        constant ggml_metal_kargs_mul_mv_wtg & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int NT = 32*NSG, CPR = KS/32, CPT = TN*CPR/NT;
    static_assert(TN*CPR % NT == 0, "whole chunks a thread");
    static_assert(QK_WTG % KS == 0, "a K step stays in one block");
    threadgroup uint A[TN*KS/4];

    const int row0 = (int) tgpig.y*TN;
    const int t0   = (int) tgpig.x*TM;
    const int mt   = min(TM, args.ne11 - t0);

    using XT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using WT = tensor<threadgroup int8_t, extents<int32_t, KS, TN>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(TM, TN, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cI = op.template get_destination_cooperative_tensor<XT, WT, int>();
    constexpr int CAP = 2*TM*TN/(32*NSG);
    const uint16_t cap = cI.get_capacity();
    FOR_UNROLL (uint16_t i = 0; i < CAP; ++i) {
        if (i < cap && cI.is_valid_element(i)) {
            cI[i] = 0;
        }
    }

    // this thread's chunks: j = tid + p NT -> weight row j / CPR, chunk j % CPR of the step
    device const char * wr[CPT];
    short cj[CPT];
    FOR_UNROLL (int p = 0; p < CPT; p++) {
        const int j = (int) tid + p*NT;
        wr[p] = src0 + (uint64_t) min(row0 + j/CPR, args.ne01 - 1)*args.nb01;
        cj[p] = j % CPR;
    }
    uint2 w[CPT];
    uint  L[CPT];
    FOR_UNROLL (int p = 0; p < CPT; p++) {
        device const char * blk = wtg_chunk_blk(wr[p], cj[p]);
        w[p] = ((device const uint2 *) (blk + 8))[cj[p] & 15];
        L[p] = ((device const uint8_t *) (blk + 4))[(cj[p] & 15) >> 2];
    }

    device const char * xrow0 = src1 + (uint64_t) t0*args.nb11;
    for (int k0 = 0; k0 < args.ne00; k0 += KS) {
        FOR_UNROLL (int p = 0; p < CPT; p++) {
            const int j = (int) tid + p*NT;
            const uint lv = L[p], nl = (256u - lv) & 255u;
            threadgroup uint4 * d = (threadgroup uint4 *) (A + j*8);
            uint o[8];
            FOR_UNROLL (int q = 0; q < 8; q++) {
                o[q] = wtg_spread((w[p].x >> (4*q)) & 15u)*lv | wtg_spread((w[p].y >> (4*q)) & 15u)*nl;
            }
            d[0] = uint4(o[0], o[1], o[2], o[3]);
            d[1] = uint4(o[4], o[5], o[6], o[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + KS < args.ne00) {
            FOR_UNROLL (int p = 0; p < CPT; p++) {
                const int c = (k0 + KS)/32 + cj[p];
                device const char * blk = wtg_chunk_blk(wr[p], c);
                w[p] = ((device const uint2 *) (blk + 8))[c & 15];
                L[p] = ((device const uint8_t *) (blk + 4))[(c & 15) >> 2];
            }
        }
        XT xs((device int8_t *) wtg_a_q(xrow0, k0), dextents<int32_t, 2>(KS, mt), array<int, 2>({1, (int) args.nb11}));
        WT wt((threadgroup int8_t *) A, extents<int32_t, KS, TN>());
        op.run(xs, wt, cI);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (uint16_t i = 0; i < CAP; ++i) {
        if (i >= cap || !cI.is_valid_element(i)) {
            continue;
        }
        const auto idx = cI.get_multidimensional_index(i);
        const int n = row0 + idx[0], t = t0 + idx[1];
        if (t < args.ne11 && n < args.ne01) {
            const float s = *(device const float *) (src1 + (uint64_t) t*args.nb11);
            const float g = *(device const float *) (src0 + (uint64_t) n*args.nb01);
            ((device float *) (dst + (uint64_t) t*args.nb1))[n] = wtg_rbf((float) cI[i] * s * g);
        }
    }
}

// 64 weight rows x 128 activation rows, K steps of 128, 8 simdgroups: the reference engine's tile
template [[host_name("kernel_mul_mm_wtg_t")]] kernel void kernel_mul_mm_wtg_t<64, 128, 128, 8>(
        constant ggml_metal_kargs_mul_mv_wtg &, device const char *, device const char *, device char *, uint3, ushort);
#endif // GGML_METAL_HAS_TENSOR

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
