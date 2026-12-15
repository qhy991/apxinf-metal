// GGML K-quant block decoding (Q3_K, Q4_K, Q6_K), mirroring ggml-quants.c
// `dequantize_row_*` and apxinf-loader's CPU reference in FP32.
//
// A block holds 256 weights. `kq_group` decodes group `j` (0..15) of a block:
// the 16 consecutive weights `16 * j .. 16 * j + 15`, as integers `q[t]` with
// `weight = scale * q[t] - min` (`min` is zero except for Q4_K). Every group's
// integer scale is sub-block `j` (Q3_K, Q6_K) or `j / 2` (Q4_K).
//
// Blocks are 110 (Q3_K) and 210 (Q6_K) bytes, so block starts are only 2-byte
// aligned; all multi-byte reads are ushort loads at even offsets, which needs
// the matrix base to be 2-byte aligned.
#pragma once

#define KQ_Q3K 11
#define KQ_Q4K 12
#define KQ_Q6K 14

template <int KIND>
constexpr int kq_block_bytes() {
    return KIND == KQ_Q3K ? 110 : (KIND == KQ_Q4K ? 144 : 210);
}

inline float kq_half(const device uint8_t* p) {
    return float(as_type<half>(*(const device ushort*)p));
}

// Q4_K/Q5_K packed 6-bit scale (`.x`) and min (`.y`) of sub-block `j` (0..7).
inline uint2 kq_scale_min_k4(int j, const device uint8_t* q) {
    if (j < 4) {
        return uint2(q[j] & 63, q[j + 4] & 63);
    }
    return uint2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
                 (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// Integers of group `j` of block `blk` and the group's FP32 scale and min.
// `scale` is computed exactly as the CPU reference does (`d * sc` with the
// same operand order), so `scale * q - min` reproduces its values.
template <int KIND>
inline void kq_group(const device uint8_t* blk, int j, thread float q[16],
                     thread float& scale, thread float& min) {
    if (KIND == KQ_Q3K) {
        // hmask[32], qs[64], scales[12], d.
        const int hb = j >> 3, s = (j >> 1) & 3, p = j & 1;
        const device ushort* qs = (const device ushort*)(blk + 32 + 32 * hb + 16 * p);
        const device ushort* hm = (const device ushort*)(blk + 16 * p);
        const device uint8_t* sc = blk + 96;
        const uint low = j < 8 ? (sc[j] & 0xF) : (sc[j - 8] >> 4);
        const uint high = (sc[8 + (j & 3)] >> (2 * (j >> 2))) & 3;
        const int scv = int(low | (high << 4)) - 32;
        scale = kq_half(blk + 108) * float(scv);
        min = 0.0f;
        const uint shift = 2 * s;
        const uint mask = 1u << (4 * hb + s);
        for (int t = 0; t < 8; ++t) {
            const uint qq = qs[t], hh = hm[t];
            const int l0 = int((qq >> shift) & 3), l1 = int((qq >> (8 + shift)) & 3);
            const int h0 = (hh & mask) ? 0 : 4, h1 = ((hh >> 8) & mask) ? 0 : 4;
            q[2 * t] = float(l0 - h0);
            q[2 * t + 1] = float(l1 - h1);
        }
    } else if (KIND == KQ_Q4K) {
        // d, dmin, scales[12], qs[128].
        const int c = j >> 2, hi = (j >> 1) & 1, t0 = 16 * (j & 1);
        const uint2 sm = kq_scale_min_k4(2 * c + hi, blk + 4);
        scale = kq_half(blk) * float(sm.x);
        min = kq_half(blk + 2) * float(sm.y);
        const device ushort* qs = (const device ushort*)(blk + 16 + 32 * c + t0);
        const uint shift = 4 * hi;
        for (int t = 0; t < 8; ++t) {
            const uint qq = qs[t];
            q[2 * t] = float((qq >> shift) & 0xF);
            q[2 * t + 1] = float((qq >> (8 + shift)) & 0xF);
        }
    } else {
        // ql[128], qh[64], scales[16] (int8), d.
        const int n = j >> 3, k = (j >> 1) & 3, p = j & 1;
        const device ushort* ql = (const device ushort*)(blk + 64 * n + 32 * (k & 1) + 16 * p);
        const device ushort* qh = (const device ushort*)(blk + 128 + 32 * n + 16 * p);
        scale = kq_half(blk + 208) * float(as_type<char>(blk[192 + j]));
        min = 0.0f;
        const uint ls = 4 * (k >> 1), hs = 2 * k;
        for (int t = 0; t < 8; ++t) {
            const uint a = ql[t], h = qh[t];
            const int v0 = int(((a >> ls) & 0xF) | (((h >> hs) & 3) << 4)) - 32;
            const int v1 = int(((a >> (8 + ls)) & 0xF) | (((h >> (8 + hs)) & 3) << 4)) - 32;
            q[2 * t] = float(v0);
            q[2 * t + 1] = float(v1);
        }
    }
}

// `acc[m] += sum_t weight[t] * x[m][t]` over group `j` of block `blk` for
// `MT` activation rows, given `xs[m] = sum_t x[m][t]`. The integers are
// decoded with their zero offset folded into `xs` (Q3_K: `u - 4`, Q6_K:
// `u - 32`, Q4_K: `scale * u - min`), so each weight costs a bit extract, a
// convert and one FMA per activation row. Accumulation order differs from
// `kq_group`'s, so results agree to FP32 rounding, not bit-exactly.
template <int KIND, int MT>
inline void kq_dot(const device uint8_t* blk, int j, const thread float (&x)[MT][16],
                   const thread float (&xs)[MT], thread float (&acc)[MT]) {
    float d[MT];
    for (int m = 0; m < MT; ++m) d[m] = 0.0f;
    if (KIND == KQ_Q3K) {
        const int hb = j >> 3, s = (j >> 1) & 3, p = j & 1;
        const device ushort* qs = (const device ushort*)(blk + 32 + 32 * hb + 16 * p);
        const device ushort* hm = (const device ushort*)(blk + 16 * p);
        const device uint8_t* sc = blk + 96;
        const uint low = j < 8 ? (sc[j] & 0xF) : (sc[j - 8] >> 4);
        const uint high = (sc[8 + (j & 3)] >> (2 * (j >> 2))) & 3;
        const float scale = kq_half(blk + 108) * float(int(low | (high << 4)) - 32);
        const uint shift = 2 * s;
        const uint hbit = 4 * hb + s;
        for (int t = 0; t < 8; ++t) {
            const uint qq = qs[t], hh = hm[t];
            const float u0 = float(((qq >> shift) & 3) | (((hh >> hbit) & 1) << 2));
            const float u1 = float(((qq >> (8 + shift)) & 3) | (((hh >> (8 + hbit)) & 1) << 2));
            for (int m = 0; m < MT; ++m) d[m] = fma(u1, x[m][2 * t + 1], fma(u0, x[m][2 * t], d[m]));
        }
        for (int m = 0; m < MT; ++m) acc[m] = fma(scale, d[m] - 4.0f * xs[m], acc[m]);
    } else if (KIND == KQ_Q4K) {
        const int c = j >> 2, hi = (j >> 1) & 1, t0 = 16 * (j & 1);
        const uint2 sm = kq_scale_min_k4(2 * c + hi, blk + 4);
        const float scale = kq_half(blk) * float(sm.x);
        const float min = kq_half(blk + 2) * float(sm.y);
        const device ushort* qs = (const device ushort*)(blk + 16 + 32 * c + t0);
        const uint shift = 4 * hi;
        for (int t = 0; t < 8; ++t) {
            const uint qq = qs[t];
            const float u0 = float((qq >> shift) & 0xF);
            const float u1 = float((qq >> (8 + shift)) & 0xF);
            for (int m = 0; m < MT; ++m) d[m] = fma(u1, x[m][2 * t + 1], fma(u0, x[m][2 * t], d[m]));
        }
        for (int m = 0; m < MT; ++m) acc[m] += scale * d[m] - min * xs[m];
    } else {
        const int n = j >> 3, k = (j >> 1) & 3, p = j & 1;
        const device ushort* ql = (const device ushort*)(blk + 64 * n + 32 * (k & 1) + 16 * p);
        const device ushort* qh = (const device ushort*)(blk + 128 + 32 * n + 16 * p);
        const float scale = kq_half(blk + 208) * float(as_type<char>(blk[192 + j]));
        const uint ls = 4 * (k >> 1), hs = 2 * k;
        for (int t = 0; t < 8; ++t) {
            const uint a = ql[t], h = qh[t];
            const float u0 = float(((a >> ls) & 0xF) | (((h >> hs) & 3) << 4));
            const float u1 = float(((a >> (8 + ls)) & 0xF) | (((h >> (8 + hs)) & 3) << 4));
            for (int m = 0; m < MT; ++m) d[m] = fma(u1, x[m][2 * t + 1], fma(u0, x[m][2 * t], d[m]));
        }
        for (int m = 0; m < MT; ++m) acc[m] = fma(scale, d[m] - 32.0f * xs[m], acc[m]);
    }
}
