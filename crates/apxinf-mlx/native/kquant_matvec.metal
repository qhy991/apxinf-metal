// K-quant matrix times a few BF16 rows, FP32 accumulation. Each simdgroup owns
// `R` consecutive output rows; lane `l` takes 16-weight groups `l, l + 32, ...`
// of each row, holds the matching x values of an `MT`-row tile in registers,
// decodes each weight once per tile and reduces with simd_sum. Grid `y` is
// the slot: plain mode has one slot and `x_shape[0]` rows; gather mode reads
// expert `clamp(ids[s], 0, EXPERTS - 1)` at byte `e * STRIDE + OFFSET` and
// one x row (`s / TOPK` when BCAST, else `s`).
    constexpr int BB = kq_block_bytes<KIND>();
    constexpr int GROUPS = NB * 16;
    const uint lane = thread_index_in_simdgroup;
    const int row0 = int(threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * R;
    if (row0 >= OUT) return;
    const uint s = threadgroup_position_in_grid.y;
    ulong mat = ulong(OFFSET);
    uint xrow0 = 0;
    int M = 1;
    if (GATHER) {
        const int e = clamp(ids[s], 0, EXPERTS - 1);
        mat += ulong(e) * ulong(STRIDE);
        xrow0 = BCAST ? s / uint(TOPK) : s;
    } else {
        M = int(x_shape[0]);
    }
    const device uint8_t* wr = w + mat + ulong(row0) * ulong(NB * BB);
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[R][MT];
        for (int r = 0; r < R; ++r)
            for (int mi = 0; mi < MT; ++mi) acc[r][mi] = 0.0f;
        for (int g = int(lane); g < GROUPS; g += 32) {
            const int b = g >> 4, j = g & 15;
            float xv[MT][16];
            float xs[MT];
            for (int mi = 0; mi < MT; ++mi) {
                // Rows past M (last tile) reuse row M - 1; their sums are dropped.
                const int m = min(m0 + mi, M - 1);
                const device vec<bfloat16_t, 4>* xp = (const device vec<bfloat16_t, 4>*)(
                    x + (ulong(xrow0 + m) * NB + b) * 256 + 16 * j);
                xs[mi] = 0.0f;
                for (int t = 0; t < 4; ++t) {
                    const float4 v = float4(xp[t]);
                    xv[mi][4 * t] = v.x; xv[mi][4 * t + 1] = v.y;
                    xv[mi][4 * t + 2] = v.z; xv[mi][4 * t + 3] = v.w;
                    xs[mi] += (v.x + v.y) + (v.z + v.w);
                }
            }
            for (int r = 0; r < R; ++r)
                kq_dot<KIND, MT>(wr + (r * NB + b) * BB, j, xv, xs, acc[r]);
        }
        for (int mi = 0; mi < MT; ++mi) {
            if (m0 + mi >= M) break;
            for (int r = 0; r < R; ++r) {
                const float v = simd_sum(acc[r][mi]);
                if (lane == 0)
                    out[(ulong(s) * ulong(M) + ulong(m0 + mi)) * OUT + row0 + r] =
                        static_cast<bfloat16_t>(v);
            }
        }
    }
