// Dequantize selected rows of K-quant matrices to BF16, one thread per
// 16-weight group. Row `ids[i]` (clamped to `ROWS - 1`) is row `r % OUT` of
// matrix `r / OUT`, whose bytes start at `(r / OUT) * STRIDE + OFFSET`.
#pragma clang fp contract(off)
    constexpr int BB = kq_block_bytes<KIND>();
    const uint gid = thread_position_in_grid.x;
    const uint groups = uint(NB) * 16;
    const uint i = gid / groups;
    if (i >= uint(ids_shape[0])) return;
    const uint g = gid % groups;
    const int b = int(g >> 4), j = int(g & 15);
    const uint r = uint(clamp(ids[i], 0, ROWS - 1));
    const ulong base = ulong(r / OUT) * ulong(STRIDE) + ulong(OFFSET)
        + (ulong(r % OUT) * ulong(NB) + ulong(b)) * ulong(BB);
    float q[16];
    float scale, min;
    kq_group<KIND>(w + base, j, q, scale, min);
    device vec<bfloat16_t, 4>* y = (device vec<bfloat16_t, 4>*)(
        out + (ulong(i) * ulong(NB) + ulong(b)) * 256 + 16 * j);
    for (int t = 0; t < 4; ++t) {
        float4 v;
        for (int u = 0; u < 4; ++u) {
            const float p = scale * q[4 * t + u];
            v[u] = p - min;
        }
        y[t] = vec<bfloat16_t, 4>(v);
    }
