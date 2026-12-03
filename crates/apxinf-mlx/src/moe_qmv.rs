//! Fused MoE routing, quantized gather QMV (NVFP4/MXFP8), softcapped SwiGLU,
//! and sorted/unsorted combine kernels on Metal.
//!
//! Ported from EngineTailor's Stage-4 Inkling-2 MLX kernels (Apache-2.0) and
//! Apple MLX 0.32.4's `fp_quantized.h` (MIT).

use crate::{Array, MetalKernel, MlxDType, QuantMode, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::cell::OnceCell;

const ROUTER_SOURCE: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    constexpr uint PER = E / 32;
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {
        uint e = lane + 32 * j;
        float s = 1.0f / (1.0f + metal::exp(-logits[row * E + e]));
        sc[j] = s;
        key[j] = s + bias[e];
    }
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {
            if (key[j] > best) {
                best = key[j];
                bj = j;
            }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }
    if (lane == 0) {
        float norm = route_scale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {
            inds[row * K + k] = chosen[k];
            weights[row * K + k] = picked[k] * norm;
        }
    }
"#;

const TILE_QMV_HEADER: &str = r#"
struct et_fp4_e2m1 {
  uint8_t bits;
  operator half() thread {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return bits & 8 ? -converted : converted;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e4m3 {
  uint8_t bits;
  operator half() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
};

struct et_fp8_e8m0 {
  uint8_t bits;
  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
  }
};

template <typename T, int group_size>
static inline T et_dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    return T(*(thread et_fp8_e4m3*)(&s));
  } else {
    return T(*(thread et_fp8_e8m0*)(&s));
  }
}

template <int bits, typename U = float>
struct EtDequantize {
  U operator()(uint8_t x) thread {
    if constexpr (bits == 8) {
      return U(*(thread et_fp8_e4m3*)(&x));
    } else {
      return U(*(thread et_fp4_e2m1*)(&x));
    }
  }
};

template <typename U, int values_per_thread, int bits>
inline U et_qdot_dev(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U et_qdot_safe_dev(const device uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * EtDequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * EtDequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * EtDequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * EtDequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * EtDequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

constant float ET_E2M1_LUT[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
 -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

template <typename U, int values_per_thread, int bits>
inline void et_dequant_vec(const device uint8_t* w, thread U* wv) {
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      const uint16_t pack = ws[i];
      wv[4 * i + 0] = ET_E2M1_LUT[pack & 15u];
      wv[4 * i + 1] = ET_E2M1_LUT[(pack >> 4) & 15u];
      wv[4 * i + 2] = ET_E2M1_LUT[(pack >> 8) & 15u];
      wv[4 * i + 3] = ET_E2M1_LUT[(pack >> 12) & 15u];
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      wv[i] = EtDequantize<8>{}(w[i]);
    }
  }
}

template <typename U, int values_per_thread, int bits>
inline void et_dequant_vec_safe(const device uint8_t* w, thread U* wv, int N) {
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      const uint16_t pack = ws[i];
      wv[4 * i + 0] = ET_E2M1_LUT[pack & 15u];
      wv[4 * i + 1] = ET_E2M1_LUT[(pack >> 4) & 15u];
      wv[4 * i + 2] = ET_E2M1_LUT[(pack >> 8) & 15u];
      wv[4 * i + 3] = ET_E2M1_LUT[(pack >> 12) & 15u];
    }
  } else {
    for (int i = 0; i < N; i++) {
      wv[i] = EtDequantize<8>{}(w[i]);
    }
  }
}

template <typename U, typename T, int values_per_thread, int bits>
inline U et_dot_predecoded(const thread U* wv, const thread T* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum += (static_cast<U>(x_thread[4 * i]) * wv[4 * i] +
                static_cast<U>(x_thread[4 * i + 1]) * wv[4 * i + 1] +
                static_cast<U>(x_thread[4 * i + 2]) * wv[4 * i + 2] +
                static_cast<U>(x_thread[4 * i + 3]) * wv[4 * i + 3]);
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += static_cast<U>(x_thread[i]) * wv[i];
    }
  }
  return scale * accum;
}

template <typename U, typename T, int values_per_thread, int bits>
inline U et_dot_predecoded_safe(const thread U* wv, const thread T* x_thread, U scale, int N) {
  U accum = 0;
  if constexpr (bits == 4) {
    for (int i = 0; i < (N / 4); i++) {
      accum += (static_cast<U>(x_thread[4 * i]) * wv[4 * i] +
                static_cast<U>(x_thread[4 * i + 1]) * wv[4 * i + 1] +
                static_cast<U>(x_thread[4 * i + 2]) * wv[4 * i + 2] +
                static_cast<U>(x_thread[4 * i + 3]) * wv[4 * i + 3]);
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += static_cast<U>(x_thread[i]) * wv[i];
    }
  }
  return scale * accum;
}
"#;

const TILE_QMV_SOURCE: &str = r#"
    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int NP = LR * TOPK;
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int tile = int(tid.y) / NP;
    const int p = int(tid.y) % NP;
    const uint e = idx[p];
    const int xr = XPER == 1 ? p / TOPK : p;
    const int out_row = tile * 8 + simd_gid * 4;

    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;
    const device T* xp = x + size_t(xr) * IN + simd_lid * VPT;
    device T* yp = y + size_t(p) * OUT + out_row;

    thread U x_thread[VPT];
    thread U result[4] = {0};

    int k = 0;
    const int kend = FAST ? IN : IN - BLOCK;
    for (; k < kend; k += BLOCK) {
      for (int i = 0; i < VPT; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < 4; row++) {
        auto wl = (const device uint8_t*)(ws + row * INW);
        const device auto* sl = sc + row * ING;
        U s = et_dequantize_scale<U, GS>(sl[0]);
        result[row] += et_qdot_dev<U, VPT, BITS>(wl, x_thread, s);
      }
      ws += BLOCK * 4 / PF;
      sc += BLOCK / GS;
      xp += BLOCK;
    }
    if (!FAST) {
      const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);
      if (remaining > 0) {
        for (int i = 0; i < remaining; i++) {
          x_thread[i] = xp[i];
        }
        for (int i = remaining; i < VPT; i++) {
          x_thread[i] = 0;
        }
        for (int row = 0; row < 4; row++) {
          auto wl = (const device uint8_t*)(ws + row * INW);
          const device auto* sl = sc + row * ING;
          U s = et_dequantize_scale<U, GS>(sl[0]);
          result[row] += et_qdot_safe_dev<U, VPT, BITS>(wl, x_thread, s, remaining);
        }
      }
    }
    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
"#;

fn tile_qmv_swiglu_source() -> String {
    let old_yp = "    device T* yp = y + size_t(p) * OUT + out_row;\n";
    let old_store = r#"    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        yp[row] = static_cast<T>(result[row]);
      }
    }
"#;
    let new_store = r#"    for (int row = 0; row < 4; row++) {
      result[row] = simd_sum(result[row]);
    }
    if (simd_lid < 2) {
#pragma clang fp contract(off)
      const int jj = simd_lid;
      const T yraw_g = static_cast<T>(result[2 * jj]);
      const T yraw_u = static_cast<T>(result[2 * jj + 1]);
      const float gc = static_cast<float>(gcap[0]);
      const float uc = static_cast<float>(ucap[0]);
      float g;
      float u;
      if (HAS_S) {
        const float s13 = static_cast<float>(gs[e]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yraw_g * sb;
        const T yu = yraw_u * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
      } else {
        g = static_cast<float>(yraw_g);
        u = static_cast<float>(yraw_u);
      }
      const float a0 = g / gc;
      const float a1 = metal::precise::tanh(a0);
      const float a2 = a1 * gc;
      const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const float sg = (g < 0) ? sy : 1 - sy;
      const float a3 = a2 * sg;
      const float b0 = u / uc;
      const float b1 = metal::precise::tanh(b0);
      const float b2 = b1 * uc;
      const float o = a3 * b2;
      act[size_t(p) * (OUT / 2) + out_row / 2 + jj] = static_cast<T>(o);
    }
"#;
    debug_assert_eq!(TILE_QMV_SOURCE.matches(old_yp).count(), 1);
    debug_assert_eq!(TILE_QMV_SOURCE.matches(old_store).count(), 1);
    TILE_QMV_SOURCE
        .replace(old_yp, "")
        .replace(old_store, new_store)
}

const NO_FMA_HEADER: &str = "\n#pragma clang fp contract(off)\n";

const MOE_COMBINE_SORTED_SOURCE: &str = r#"
    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            w = w * s2[pair];
        }
        const device T* zr = z + (size_t)inv[pair] * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(zr[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
"#;

const MOE_SWIGLU_SOURCE: &str = r#"
    const uint j = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    if (j >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    const device T* yr = y + size_t(p) * (2 * I);
    float g;
    float u;
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        const T sb = static_cast<T>(s13);
        const T yg = yr[2 * j] * sb;
        const T yu = yr[2 * j + 1] * sb;
        g = static_cast<float>(yg);
        u = static_cast<float>(yu);
    } else {
        g = static_cast<float>(yr[2 * j]);
        u = static_cast<float>(yr[2 * j + 1]);
    }
    const float a0 = g / gc;
    const float a1 = metal::precise::tanh(a0);
    const float a2 = a1 * gc;
    const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const float sg = (g < 0) ? sy : 1 - sy;
    const float a3 = a2 * sg;
    const float b0 = u / uc;
    const float b1 = metal::precise::tanh(b0);
    const float b2 = b1 * uc;
    const float o = a3 * b2;
    act[size_t(p) * I + j] = static_cast<T>(o);
"#;

const MOE_COMBINE_ROWS_SOURCE: &str = r#"
    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            const float s2 = static_cast<float>(gs[inds[pair]]) * static_cast<float>(c[0]);
            w = w * s2;
        }
        const device T* zr = z + (size_t)pair * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(zr[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
"#;

const PREFILL_MOE_SWIGLU_V4_SOURCE: &str = r#"
    const uint j4 = thread_position_in_grid.x;
    const uint p = thread_position_in_grid.y;
    const uint j0 = j4 * 4;
    if (j0 >= I) {
        return;
    }
    const float gc = static_cast<float>(gcap[0]);
    const float uc = static_cast<float>(ucap[0]);
    T sb = T(1);
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[idx[p]]) * static_cast<float>(c[0]);
        sb = static_cast<T>(s13);
    }
    const uint4 packed = *(const device uint4*)(y + size_t(p) * (2 * I) + 2 * j0);
    ushort raw[8];
    raw[0] = ushort(packed.x & 0xFFFFu);
    raw[1] = ushort(packed.x >> 16);
    raw[2] = ushort(packed.y & 0xFFFFu);
    raw[3] = ushort(packed.y >> 16);
    raw[4] = ushort(packed.z & 0xFFFFu);
    raw[5] = ushort(packed.z >> 16);
    raw[6] = ushort(packed.w & 0xFFFFu);
    raw[7] = ushort(packed.w >> 16);
    ushort out_raw[4];
    for (int k = 0; k < 4; ++k) {
        const T gv_t = as_type<T>(raw[2 * k]);
        const T uv_t = as_type<T>(raw[2 * k + 1]);
        float g;
        float u;
        if (HAS_S) {
            const T yg = gv_t * sb;
            const T yu = uv_t * sb;
            g = static_cast<float>(yg);
            u = static_cast<float>(yu);
        } else {
            g = static_cast<float>(gv_t);
            u = static_cast<float>(uv_t);
        }
        const float a0 = g / gc;
        const float a1 = metal::precise::tanh(a0);
        const float a2 = a1 * gc;
        const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
        const float sg = (g < 0) ? sy : 1.0f - sy;
        const float a3 = a2 * sg;
        const float b0 = u / uc;
        const float b1 = metal::precise::tanh(b0);
        const float b2 = b1 * uc;
        out_raw[k] = as_type<ushort>(static_cast<T>(a3 * b2));
    }
    uint2 out_p;
    out_p.x = uint(out_raw[0]) | (uint(out_raw[1]) << 16);
    out_p.y = uint(out_raw[2]) | (uint(out_raw[3]) << 16);
    *(device uint2*)(act + size_t(p) * I + j0) = out_p;
"#;

/// Cached Metal kernels for MoE routing, quantized gather QMV, SwiGLU, and combine.
pub struct MoeKernels {
    stream: Stream,
    router: OnceCell<MetalKernel>,
    tile_qmv: OnceCell<MetalKernel>,
    qmv_swiglu: OnceCell<MetalKernel>,
    swiglu: OnceCell<MetalKernel>,
    swiglu_v4: OnceCell<MetalKernel>,
    combine_sorted: OnceCell<MetalKernel>,
    combine_rows: OnceCell<MetalKernel>,
    slot_plan_packed: OnceCell<MetalKernel>,
    tile_qmv_slot: OnceCell<MetalKernel>,
    qmv_swiglu_slot: OnceCell<MetalKernel>,
    combine_rows_slot: OnceCell<MetalKernel>,
    slot_plan_m4: OnceCell<MetalKernel>,
    tile_qmv_slot_m4: OnceCell<MetalKernel>,
    qmv_swiglu_slot_m4: OnceCell<MetalKernel>,
    tile_qmv_slot_m4_fast: OnceCell<MetalKernel>,
    qmv_swiglu_slot_m4_fast: OnceCell<MetalKernel>,
}

/// GPU-side slot plan. Four tiny single-output kernels, one thread each
/// (NP <= 64 pairs, so the sequential scan is sub-microsecond); every table
/// is written by its own launch because this MLX build's custom-kernel
/// multi-output path misaligned/bleeded same-dtype outputs, and aliased
/// read-write regions inside one launch returned stale data. All sizes are
/// padded to the dispatch NP = ROWS*TOPK pairs: `slot_e[s]` expert of slot s
/// (u32::MAX = padding), `slot_p[s*TOPK+i]` flat pair of the slot's i-th
/// member (u32::MAX = padding), `pair_pos[p]` the slot-major output row of
/// flat pair p, `x_perm[s*TOPK+i]` the input row each dispatch pair should
/// read (padding reads row 0; its outputs are never consumed). Every real
/// pair's per-lane accumulation is the same loop as the unsorted tile QMVs
/// run for it, so the per-pair sums keep their bits.
/// Packed slot-plan kernel: one thread fills all four plan tables inside a
/// single output buffer `plan` of `ROWS + 3*NP` u32 cells:
///   [0, ROWS)                 slot_e (0xFFFFFFFF = padded slot)
///   [ROWS, ROWS+NP)           slot_p (0xFFFFFFFF = padded member)
///   [ROWS+NP, ROWS+2*NP)      pair_pos
///   [ROWS+2*NP, ROWS+3*NP)    x_perm
/// A single launch writing each cell exactly once is what this MLX build
/// compiles correctly: the earlier four-launch form (one kernel per table,
/// same shapes/grid) miscompiled under `mx::compile` — the same-thread
/// sequential loops in the later launches were partially skipped and the
/// tables came back with stale/zero cells — while eager execution was
/// bit-exact. Eager and compiled agree with this packed form.
// Slot capacity is NP (rows*top_k), not rows: in the worst case every pair
// is a distinct expert needing its own slot, so slots can reach NP. The
// megakernel sizes S = min(8K, 128) the same way (up to NP slots, M pairs
// each). `slot_e` therefore spans NP cells; `slot_p`/`pair_pos`/`x_perm` span
// NP each. Buffer: [0,NP) slot_e, [NP,2NP) slot_p, [2NP,3NP) pair_pos,
// [3NP,4NP) x_perm.
// 128-thread plan (megakernel `_PLAN` design): one thread per expert counts
// its pairs, a threadgroup barrier + exclusive scan gives each expert its
// slot base, then each thread writes its own expert's slots and the padding
// stripe. The threadgroup barrier orders all writes before the kernel
// completes; the earlier single-thread variant's writes were not reliably
// visible to the downstream slot QMV kernels inside large compiled graphs
// (flaky per-layer value corruption), which the barrier form resolves. Slot
// capacity is NP (rows*top_k): slot_e [0,NP), slot_p [NP,2NP), pair_pos
// [2NP,3NP), x_perm [3NP,4NP). E must be <= 128 (one threadgroup).
const SLOT_PLAN_PACKED_SOURCE: &str = r#"
    const uint e = thread_position_in_threadgroup.x;
    if (e >= E) {
        return;
    }
    device uint* slot_e = plan;
    device uint* slot_p = plan + NP;
    device uint* pair_pos = plan + 2 * NP;
    device uint* x_perm = plan + 3 * NP;
    threadgroup uint cnt[128];
    threadgroup uint base_tg[128];
    // Count this expert's pairs and record them.
    uint pairs[NPMAX];
    uint m = 0;
    for (uint p = 0; p < NP; ++p) {
        if (idx[p] == e && m < NPMAX) {
            pairs[m] = p;
            m += 1u;
        }
    }
    const uint ns = (m + TOPK - 1) / TOPK;
    cnt[e] = ns;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Exclusive prefix sum of cnt across the threadgroup (single thread).
    if (e == 0) {
        uint off = 0;
        for (uint i = 0; i < E; ++i) {
            base_tg[i] = off;
            off += cnt[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = base_tg[e];
    // Write this expert's slots.
    for (uint s = 0; s < ns; ++s) {
        const uint slot = base + s;
        slot_e[slot] = e;
        for (uint i = 0; i < TOPK; ++i) {
            const uint pm = s * TOPK + i;
            const uint cell = slot * TOPK + i;
            if (pm < m) {
                slot_p[cell] = pairs[pm];
                pair_pos[pairs[pm]] = cell;
                x_perm[cell] = pairs[pm] / TOPK;
            } else {
                slot_p[cell] = 0xFFFFFFFFu;
                x_perm[cell] = 0u;
            }
        }
    }
    // Padding stripe: threads cooperatively clear slots [total, NP) and the
    // cells [total*TOPK, NP) those slots span.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // total = sum(cnt); recompute cheaply (single pass, all threads agree).
    uint total = 0;
    for (uint i = 0; i < E; ++i) {
        total += cnt[i];
    }
    for (uint s = total + e; s < NP; s += 128) {
        slot_e[s] = 0xFFFFFFFFu;
    }
    for (uint cell = total * TOPK + e; cell < NP; cell += 128) {
        slot_p[cell] = 0xFFFFFFFFu;
        x_perm[cell] = 0u;
    }
"#;

/// Slot-major tile QMV prologue: `p` indexes the padded dispatch pairs; a pair
/// beyond the plan (padding) exits at once. `p0` is the first real pair of the
/// slot, used as a safe x row for padding pairs inside the slot.
const SLOT_PROLOGUE: &str = r#"
    const uint e_raw = slot_e[p / TOPK];
    const uint p0 = slot_p[(p / TOPK) * TOPK];
    const uint pp = slot_p[p];
    // PAD rows (whole padded slot): clamp to expert 0 / pair 0 and mask the
    // store; no early return, so every lane executes the same simd_sum calls.
    const uint e = e_raw == 0xFFFFFFFFu ? 0u : e_raw;
    const bool live = e_raw != 0xFFFFFFFFu && pp != 0xFFFFFFFFu;
"#;

fn slot_tile_qmv_source() -> String {
    let idx_line = "    const uint e = idx[p];\n    const int xr = XPER == 1 ? p / TOPK : p;\n";
    let store = "      if (simd_lid == 0) {\n        yp[row] = static_cast<T>(result[row]);\n      }\n";
    debug_assert_eq!(TILE_QMV_SOURCE.matches(idx_line).count(), 1);
    debug_assert_eq!(TILE_QMV_SOURCE.matches(store).count(), 1);
    TILE_QMV_SOURCE
        .replace(
            idx_line,
            &format!("{SLOT_PROLOGUE}    const int xr = int(pp == 0xFFFFFFFFu ? p0 : pp);\n"),
        )
        .replace(
            store,
            "      if (simd_lid == 0 && live) {\n        yp[row] = static_cast<T>(result[row]);\n      }\n",
        )
}

fn slot_tile_qmv_swiglu_source() -> String {
    let base = tile_qmv_swiglu_source();
    let idx_line = "    const uint e = idx[p];\n    const int xr = XPER == 1 ? p / TOPK : p;\n";
    let store = "    if (simd_lid < 2) {\n";
    debug_assert_eq!(base.matches(idx_line).count(), 1);
    debug_assert_eq!(base.matches(store).count(), 1);
    base.replace(
        idx_line,
        &format!("{SLOT_PROLOGUE}    const int xr = int(x_perm[p]);\n"),
    )
    .replace(
        store,
        "    if (simd_lid < 2 && live) {\n",
    )
}

const MOE_COMBINE_ROWS_SLOT_SOURCE: &str = r#"
    const uint j = thread_position_in_grid.x * VEC;
    const uint t = thread_position_in_grid.y;
    if (j >= HD) {
        return;
    }
    float acc[VEC];
    for (int e = 0; e < VEC; ++e) {
        acc[e] = 0.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        const uint pair = t * TOPK + k;
        float w = weights[pair];
        if (HAS_S2) {
            const float s2 = static_cast<float>(gs[inds[pair]]) * static_cast<float>(c[0]);
            w = w * s2;
        }
        const device T* zr = z + (size_t)pair_pos[pair] * HD + j;
        for (int e = 0; e < VEC; ++e) {
            const float prod = static_cast<float>(zr[e]) * w;
            acc[e] = acc[e] + prod;
        }
    }
    device T* o = out + (size_t)t * HD + j;
    for (int e = 0; e < VEC; ++e) {
        o[e] = static_cast<T>(acc[e]);
    }
"#;

/// Packed M=4 GPU expert slot planner (single output buffer `[SCAP * 5]` u32):
/// Each slot `s` holds 5 contiguous u32s: `[expert_id, p0, p1, p2, p3]`, with
/// `0xFFFFFFFFu` marking unused slots/entries. Passed unsliced to the M=4 slot
/// QMV kernels so MLX's compiled graph tracks a single direct producer edge.
const SLOT_PLAN_M4_SOURCE: &str = r#"
    const uint e = thread_position_in_threadgroup.x;
    if (e >= E) {
        return;
    }
    threadgroup uint cnt[128];
    threadgroup uint base_tg[128];
    threadgroup uint total_tg[1];
    uint pairs[NPMAX];
    uint m = 0;
    for (uint p = 0; p < NP; ++p) {
        if (idx[p] == e && m < NPMAX) {
            pairs[m] = p;
            m += 1u;
        }
    }
    const uint ns = (m + 3u) >> 2;
    cnt[e] = ns;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint off = 0;
        for (uint i = 0; i < E; ++i) {
            base_tg[i] = off;
            off += cnt[i];
        }
        total_tg[0] = off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = base_tg[e];
    for (uint s = 0; s < ns; ++s) {
        const uint slot = base + s;
        const uint off5 = slot * 5u;
        plan[off5 + 0u] = e;
        const uint pm0 = s * 4u;
        plan[off5 + 1u] = (pm0 + 0u < m) ? pairs[pm0 + 0u] : 0xFFFFFFFFu;
        plan[off5 + 2u] = (pm0 + 1u < m) ? pairs[pm0 + 1u] : 0xFFFFFFFFu;
        plan[off5 + 3u] = (pm0 + 2u < m) ? pairs[pm0 + 2u] : 0xFFFFFFFFu;
        plan[off5 + 4u] = (pm0 + 3u < m) ? pairs[pm0 + 3u] : 0xFFFFFFFFu;
    }
    const uint total = total_tg[0];
    for (uint s = total + e; s < SCAP; s += E) {
        const uint off5 = s * 5u;
        plan[off5 + 0u] = 0xFFFFFFFFu;
        plan[off5 + 1u] = 0xFFFFFFFFu;
        plan[off5 + 2u] = 0xFFFFFFFFu;
        plan[off5 + 3u] = 0xFFFFFFFFu;
        plan[off5 + 4u] = 0xFFFFFFFFu;
    }
"#;

fn slot_m4_lut_header() -> String {
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
       -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0,
    ];
    let mut s = String::with_capacity(8192);
    s.push_str(TILE_QMV_HEADER);
    s.push_str("\nconstant float2 ET_E2M1B[256] = {\n");
    for b in 0..256usize {
        let lo = E2M1[b & 15];
        let hi = E2M1[(b >> 4) & 15];
        let fmt = |v: f32| {
            if v == 0.0 && v.is_sign_negative() {
                "-0.0f".to_string()
            } else {
                format!("{v:.1}f")
            }
        };
        s.push_str(&format!("  float2({},{}),", fmt(lo), fmt(hi)));
        if b % 8 == 7 {
            s.push('\n');
        }
    }
    s.push_str("};\n");
    s.push_str("\nconstant float ET_E4M3[256] = {\n");
    for b in 0..256usize {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let man = (b & 0x07) as u32;
        let v = if (b & 0x7F) == 0x7F {
            0.0f32
        } else if exp == 0 {
            sign * (man as f32) * 2.0f32.powi(-9)
        } else {
            sign * (1.0 + (man as f32) / 8.0) * 2.0f32.powi(exp - 7)
        };
        if v == 0.0 && v.is_sign_negative() {
            s.push_str("  -0.0f,");
        } else {
            s.push_str(&format!("  {v:.9e}f,"));
        }
        if b % 8 == 7 {
            s.push('\n');
        }
    }
    s.push_str("};\n");
    s
}

/// Vectorized 1-group-per-lane M=4 slot QMV body (`uint2` 64-bit NVFP4 weight
/// loads + `bfloat4` L1 activation loads + `float4` FMA + `ET_E2M1B`/`ET_E4M3`
/// LUTs). Processes `R=2` output rows per simdgroup (zero register spill).
fn slot_m4_fast_branch_body(c: usize, with_swiglu: bool) -> String {
    let mut s = String::new();
    s.push_str(&format!("      thread float result[{c}][2];\n"));
    for j in 0..c {
        s.push_str(&format!("      result[{j}][0] = 0.0f; result[{j}][1] = 0.0f;\n"));
        s.push_str(&format!(
            "      const device T* xp{j} = x + size_t(XPER == 1 ? (p{j} / TOPK) : p{j}) * IN;\n"
        ));
    }
    s.push_str("      if constexpr (BITS == 4) {\n");
    s.push_str("        constexpr int NG = IN / 16;\n");
    s.push_str("        constexpr int NIT = (NG + 31) / 32;\n");
    s.push_str("        for (int it = 0; it < NIT; ++it) {\n");
    s.push_str("          const int g = it * 32 + simd_lid;\n");
    s.push_str("          if (g < NG) {\n");
    s.push_str("            for (int row = 0; row < 2; ++row) {\n");
    s.push_str("              const uint2 q = *((const device uint2*)(w_base + size_t(row) * INW + g * 8));\n");
    s.push_str("              const float scale_v = ET_E4M3[s_base[size_t(row) * ING + g]];\n");
    s.push_str("              const float2 a01 = ET_E2M1B[q.x & 255u];\n");
    s.push_str("              const float2 a23 = ET_E2M1B[(q.x >> 8) & 255u];\n");
    s.push_str("              const float2 a45 = ET_E2M1B[(q.x >> 16) & 255u];\n");
    s.push_str("              const float2 a67 = ET_E2M1B[q.x >> 24];\n");
    s.push_str("              const float2 a89 = ET_E2M1B[q.y & 255u];\n");
    s.push_str("              const float2 aab = ET_E2M1B[(q.y >> 8) & 255u];\n");
    s.push_str("              const float2 acd = ET_E2M1B[(q.y >> 16) & 255u];\n");
    s.push_str("              const float2 aef = ET_E2M1B[q.y >> 24];\n");
    s.push_str("              const float4 w0 = float4(a01.x, a01.y, a23.x, a23.y);\n");
    s.push_str("              const float4 w1 = float4(a45.x, a45.y, a67.x, a67.y);\n");
    s.push_str("              const float4 w2 = float4(a89.x, a89.y, aab.x, aab.y);\n");
    s.push_str("              const float4 w3 = float4(acd.x, acd.y, aef.x, aef.y);\n");
    for j in 0..c {
        s.push_str(&format!(
            "              {{\n                const device vec<T, 4>* xb = (const device vec<T, 4>*)(xp{j} + g * 16);\n                float4 acc = w0 * float4(xb[0]);\n                acc = fma(w1, float4(xb[1]), acc);\n                acc = fma(w2, float4(xb[2]), acc);\n                acc = fma(w3, float4(xb[3]), acc);\n                result[{j}][row] = fma((acc.x + acc.y) + (acc.z + acc.w), scale_v, result[{j}][row]);\n              }}\n"
        ));
    }
    s.push_str("            }\n");
    s.push_str("          }\n");
    s.push_str("        }\n");
    s.push_str("      } else {\n");
    s.push_str("        constexpr int NG = IN / 32;\n");
    s.push_str("        constexpr int NIT = (NG + 31) / 32;\n");
    s.push_str("        for (int it = 0; it < NIT; ++it) {\n");
    s.push_str("          const int g = it * 32 + simd_lid;\n");
    s.push_str("          if (g < NG) {\n");
    s.push_str("            for (int row = 0; row < 2; ++row) {\n");
    s.push_str("              const device uint* wp = (const device uint*)(w_base + size_t(row) * INW + g * 32);\n");
    s.push_str("              const uint8_t sb = s_base[size_t(row) * ING + g];\n");
    s.push_str("              const float scale_v = (sb == 0) ? as_type<float>(0x00400000u) : as_type<float>(uint(sb) << 23);\n");
    s.push_str("              float4 wv[8];\n");
    s.push_str("              for (int k = 0; k < 8; ++k) {\n");
    s.push_str("                const uint q = wp[k];\n");
    s.push_str("                wv[k] = float4(ET_E4M3[q & 255u], ET_E4M3[(q >> 8) & 255u], ET_E4M3[(q >> 16) & 255u], ET_E4M3[q >> 24]);\n");
    s.push_str("              }\n");
    for j in 0..c {
        s.push_str(&format!(
            "              {{\n                const device vec<T, 4>* xb = (const device vec<T, 4>*)(xp{j} + g * 32);\n                float4 acc = wv[0] * float4(xb[0]);\n                for (int k = 1; k < 8; ++k) acc = fma(wv[k], float4(xb[k]), acc);\n                result[{j}][row] = fma((acc.x + acc.y) + (acc.z + acc.w), scale_v, result[{j}][row]);\n              }}\n"
        ));
    }
    s.push_str("            }\n");
    s.push_str("          }\n");
    s.push_str("        }\n");
    s.push_str("      }\n");
    for j in 0..c {
        s.push_str(&format!(
            "      result[{j}][0] = simd_sum(result[{j}][0]);\n      result[{j}][1] = simd_sum(result[{j}][1]);\n"
        ));
    }
    if with_swiglu {
        s.push_str("      if (simd_lid == 0) {\n");
        s.push_str("#pragma clang fp contract(off)\n");
        s.push_str("        const float gc = static_cast<float>(gcap[0]);\n");
        s.push_str("        const float uc = static_cast<float>(ucap[0]);\n");
        s.push_str("        const T sb = HAS_S ? static_cast<T>(static_cast<float>(gs[e]) * static_cast<float>(c[0])) : static_cast<T>(1);\n");
        for j in 0..c {
            s.push_str(&format!(
                r#"        {{
          const T yraw_g = static_cast<T>(result[{j}][0]);
          const T yraw_u = static_cast<T>(result[{j}][1]);
          const float g = HAS_S ? static_cast<float>(yraw_g * sb) : static_cast<float>(yraw_g);
          const float u = HAS_S ? static_cast<float>(yraw_u * sb) : static_cast<float>(yraw_u);
          const float a0 = g / gc;
          const float a1 = metal::precise::tanh(a0);
          const float a2 = a1 * gc;
          const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
          const float sg = (g < 0) ? sy : 1 - sy;
          const float a3 = a2 * sg;
          const float b0 = u / uc;
          const float b1 = metal::precise::tanh(b0);
          const float b2 = b1 * uc;
          const float o = a3 * b2;
          act[size_t(p{j}) * (OUT / 2) + out_row / 2] = static_cast<T>(o);
        }}
"#
            ));
        }
        s.push_str("      }\n");
    } else {
        s.push_str("      if (simd_lid == 0) {\n");
        for j in 0..c {
            s.push_str(&format!(
                "        device T* yp{j} = y + size_t(p{j}) * OUT + out_row;\n"
            ));
            s.push_str(&format!(
                "        yp{j}[0] = static_cast<T>(result[{j}][0]);\n        yp{j}[1] = static_cast<T>(result[{j}][1]);\n"
            ));
        }
        s.push_str("      }\n");
    }
    s
}

fn slot_m4_fast_qmv_source(with_swiglu: bool) -> String {
    format!(
        r#"
    constexpr int PF = 32 / BITS;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int TILES = OUT / 8;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int slot = int(tid.y) / TILES;
    const int tile = int(tid.y) % TILES;
    const uint off5 = uint(slot) * 5u;
    const uint e = plan[off5 + 0u];
    if (e == 0xFFFFFFFFu) {{
      return;
    }}
    const uint p0 = plan[off5 + 1u];
    const uint p1 = plan[off5 + 2u];
    const uint p2 = plan[off5 + 3u];
    const uint p3 = plan[off5 + 4u];
    const int out_row = tile * 8 + simd_gid * 2;

    const device uint8_t* w_base = (const device uint8_t*)w + (size_t(e) * OUT + out_row) * INW;
    const device uint8_t* s_base = scales + (size_t(e) * OUT + out_row) * ING;

    if (p1 == 0xFFFFFFFFu) {{
{b1}    }} else if (p2 == 0xFFFFFFFFu) {{
{b2}    }} else if (p3 == 0xFFFFFFFFu) {{
{b3}    }} else {{
{b4}    }}
"#,
        b1 = slot_m4_fast_branch_body(1, with_swiglu),
        b2 = slot_m4_fast_branch_body(2, with_swiglu),
        b3 = slot_m4_fast_branch_body(3, with_swiglu),
        b4 = slot_m4_fast_branch_body(4, with_swiglu),
    )
}

fn slot_m4_branch_body(c: usize, with_swiglu: bool) -> String {
    let mut s = String::new();
    s.push_str(&format!("      thread U result[{c}][2];\n"));
    for j in 0..c {
        s.push_str(&format!("      result[{j}][0] = 0; result[{j}][1] = 0;\n"));
        s.push_str(&format!(
            "      const device T* xp{j} = x + size_t(XPER == 1 ? (p{j} / TOPK) : p{j}) * IN + simd_lid * VPT;\n"
        ));
    }
    s.push_str("      int k = 0;\n");
    s.push_str("      constexpr bool ALIGNED = (IN % BLOCK == 0);\n");
    s.push_str("      const int kend = ALIGNED ? IN : (IN - BLOCK);\n");
    s.push_str("      for (; k < kend; k += BLOCK) {\n");
    s.push_str("        for (int row = 0; row < 2; row++) {\n");
    s.push_str("          auto wl = (const device uint8_t*)(ws + row * INW);\n");
    s.push_str("          const device auto* sl = sc + row * ING;\n");
    s.push_str("          U scale_v = (GS == 16) ? ET_E4M3[sl[0]] : et_dequantize_scale<U, GS>(sl[0]);\n");
    s.push_str("          if constexpr (BITS == 4) {\n");
    s.push_str("            const device uint32_t* w32 = (const device uint32_t*)wl;\n");
    s.push_str("            U wv[VPT];\n");
    s.push_str("            for (int i = 0; i < (VPT / 8); i++) {\n");
    s.push_str("              const uint32_t pk = w32[i];\n");
    s.push_str("              const float2 a01 = ET_E2M1B[pk & 255u];\n");
    s.push_str("              const float2 a23 = ET_E2M1B[(pk >> 8) & 255u];\n");
    s.push_str("              const float2 a45 = ET_E2M1B[(pk >> 16) & 255u];\n");
    s.push_str("              const float2 a67 = ET_E2M1B[pk >> 24];\n");
    s.push_str("              wv[8*i+0] = a01.x; wv[8*i+1] = a01.y; wv[8*i+2] = a23.x; wv[8*i+3] = a23.y;\n");
    s.push_str("              wv[8*i+4] = a45.x; wv[8*i+5] = a45.y; wv[8*i+6] = a67.x; wv[8*i+7] = a67.y;\n");
    s.push_str("            }\n");
    for j in 0..c {
        s.push_str(&format!(
            "            {{\n              const device vec<T, 4>* x4 = (const device vec<T, 4>*)xp{j};\n              U acc = 0;\n              for (int i = 0; i < (VPT / 4); i++) {{\n                const vec<T, 4> xv = x4[i];\n                acc += (U(xv.x) * wv[4*i+0] + U(xv.y) * wv[4*i+1] + U(xv.z) * wv[4*i+2] + U(xv.w) * wv[4*i+3]);\n              }}\n              result[{j}][row] += scale_v * acc;\n            }}\n"
        ));
    }
    s.push_str("          } else {\n");
    s.push_str("            U wv[VPT];\n");
    s.push_str("            for (int i = 0; i < VPT; i++) wv[i] = ET_E4M3[wl[i]];\n");
    for j in 0..c {
        s.push_str(&format!(
            "            {{\n              U acc = 0;\n              for (int i = 0; i < VPT; i++) acc += U(xp{j}[i]) * wv[i];\n              result[{j}][row] += scale_v * acc;\n            }}\n"
        ));
    }
    s.push_str("          }\n");
    s.push_str("        }\n");
    s.push_str("        ws += BLOCK * 4 / PF;\n");
    s.push_str("        sc += BLOCK / GS;\n");
    for j in 0..c {
        s.push_str(&format!("        xp{j} += BLOCK;\n"));
    }
    s.push_str("      }\n");
    s.push_str("      if constexpr (!ALIGNED) {\n");
    s.push_str("        const int remaining = clamp(IN - k - simd_lid * VPT, 0, VPT);\n");
    s.push_str("        if (remaining > 0) {\n");
    s.push_str("          for (int row = 0; row < 2; row++) {\n");
    s.push_str("            auto wl = (const device uint8_t*)(ws + row * INW);\n");
    s.push_str("            const device auto* sl = sc + row * ING;\n");
    s.push_str("            U scale_v = et_dequantize_scale<U, GS>(sl[0]);\n");
    s.push_str("            if constexpr (BITS == 4) {\n");
    s.push_str("              const device uint16_t* w16 = (const device uint16_t*)wl;\n");
    s.push_str("              U wv[VPT];\n");
    s.push_str("              for (int i = 0; i < (remaining / 4); i++) {\n");
    s.push_str("                const uint16_t pk = w16[i];\n");
    s.push_str("                const float2 a01 = ET_E2M1B[pk & 255u];\n");
    s.push_str("                const float2 a23 = ET_E2M1B[pk >> 8];\n");
    s.push_str("                wv[4*i+0] = a01.x; wv[4*i+1] = a01.y; wv[4*i+2] = a23.x; wv[4*i+3] = a23.y;\n");
    s.push_str("              }\n");
    for j in 0..c {
        s.push_str(&format!(
            "              {{\n                U acc = 0;\n                for (int i = 0; i < (remaining / 4); i++) {{\n                  acc += (U(xp{j}[4*i+0]) * wv[4*i+0] + U(xp{j}[4*i+1]) * wv[4*i+1] + U(xp{j}[4*i+2]) * wv[4*i+2] + U(xp{j}[4*i+3]) * wv[4*i+3]);\n                }}\n                result[{j}][row] += scale_v * acc;\n              }}\n"
        ));
    }
    s.push_str("            } else {\n");
    s.push_str("              U wv[VPT];\n");
    s.push_str("              for (int i = 0; i < remaining; i++) wv[i] = EtDequantize<8>{}(wl[i]);\n");
    for j in 0..c {
        s.push_str(&format!(
            "              {{\n                U acc = 0;\n                for (int i = 0; i < remaining; i++) acc += U(xp{j}[i]) * wv[i];\n                result[{j}][row] += scale_v * acc;\n              }}\n"
        ));
    }
    s.push_str("            }\n");
    s.push_str("          }\n");
    s.push_str("        }\n");
    s.push_str("      }\n");
    for j in 0..c {
        s.push_str(&format!(
            "      result[{j}][0] = simd_sum(result[{j}][0]);\n      result[{j}][1] = simd_sum(result[{j}][1]);\n"
        ));
    }
    if with_swiglu {
        s.push_str("      if (simd_lid == 0) {\n");
        s.push_str("#pragma clang fp contract(off)\n");
        s.push_str("        const float gc = static_cast<float>(gcap[0]);\n");
        s.push_str("        const float uc = static_cast<float>(ucap[0]);\n");
        s.push_str("        const T sb = HAS_S ? static_cast<T>(static_cast<float>(gs[e]) * static_cast<float>(c[0])) : static_cast<T>(1);\n");
        for j in 0..c {
            s.push_str(&format!(
                r#"        {{
          const T yraw_g = static_cast<T>(result[{j}][0]);
          const T yraw_u = static_cast<T>(result[{j}][1]);
          const float g = HAS_S ? static_cast<float>(yraw_g * sb) : static_cast<float>(yraw_g);
          const float u = HAS_S ? static_cast<float>(yraw_u * sb) : static_cast<float>(yraw_u);
          const float a0 = g / gc;
          const float a1 = metal::precise::tanh(a0);
          const float a2 = a1 * gc;
          const float sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
          const float sg = (g < 0) ? sy : 1 - sy;
          const float a3 = a2 * sg;
          const float b0 = u / uc;
          const float b1 = metal::precise::tanh(b0);
          const float b2 = b1 * uc;
          const float o = a3 * b2;
          act[size_t(p{j}) * (OUT / 2) + out_row / 2] = static_cast<T>(o);
        }}
"#
            ));
        }
        s.push_str("      }\n");
    } else {
        s.push_str("      if (simd_lid == 0) {\n");
        for j in 0..c {
            s.push_str(&format!(
                "        device T* yp{j} = y + size_t(p{j}) * OUT + out_row;\n"
            ));
            s.push_str(&format!(
                "        yp{j}[0] = static_cast<T>(result[{j}][0]);\n        yp{j}[1] = static_cast<T>(result[{j}][1]);\n"
            ));
        }
        s.push_str("      }\n");
    }
    s
}

fn slot_m4_qmv_source(with_swiglu: bool) -> String {
    format!(
        r#"
    constexpr int PACKS = FAST ? 2 : 1;
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF * PACKS;
    constexpr int BLOCK = VPT * 32;
    constexpr int SSTEP = GS / VPT;
    constexpr int INW = IN * 4 / PF;
    constexpr int ING = IN / GS;
    constexpr int TILES = OUT / 8;
    typedef float U;

    const uint3 tid = threadgroup_position_in_grid;
    const int simd_gid = int(simdgroup_index_in_threadgroup);
    const int simd_lid = int(thread_index_in_simdgroup);
    const int slot = int(tid.y) / TILES;
    const int tile = int(tid.y) % TILES;
    const uint off5 = uint(slot) * 5u;
    const uint e = plan[off5 + 0u];
    if (e == 0xFFFFFFFFu) {{
      return;
    }}
    const uint p0 = plan[off5 + 1u];
    const uint p1 = plan[off5 + 2u];
    const uint p2 = plan[off5 + 3u];
    const uint p3 = plan[off5 + 4u];
    const int out_row = tile * 8 + simd_gid * 2;

    const device uint8_t* ws = (const device uint8_t*)w
        + (size_t(e) * OUT + out_row) * INW + simd_lid * PACKS * 4;
    const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * ING + simd_lid / SSTEP;

    if (p1 == 0xFFFFFFFFu) {{
{b1}    }} else if (p2 == 0xFFFFFFFFu) {{
{b2}    }} else if (p3 == 0xFFFFFFFFu) {{
{b3}    }} else {{
{b4}    }}
"#,
        b1 = slot_m4_branch_body(1, with_swiglu),
        b2 = slot_m4_branch_body(2, with_swiglu),
        b3 = slot_m4_branch_body(3, with_swiglu),
        b4 = slot_m4_branch_body(4, with_swiglu),
    )
}

impl MoeKernels {
    pub fn new(stream: Stream) -> Self {
        Self {
            stream,
            router: OnceCell::new(),
            tile_qmv: OnceCell::new(),
            qmv_swiglu: OnceCell::new(),
            swiglu: OnceCell::new(),
            swiglu_v4: OnceCell::new(),
            combine_sorted: OnceCell::new(),
            combine_rows: OnceCell::new(),
            slot_plan_packed: OnceCell::new(),
            tile_qmv_slot: OnceCell::new(),
            qmv_swiglu_slot: OnceCell::new(),
            combine_rows_slot: OnceCell::new(),
            slot_plan_m4: OnceCell::new(),
            tile_qmv_slot_m4: OnceCell::new(),
            qmv_swiglu_slot_m4: OnceCell::new(),
            tile_qmv_slot_m4_fast: OnceCell::new(),
            qmv_swiglu_slot_m4_fast: OnceCell::new(),
        }
    }

    pub fn slot_m4_capacity(rows: usize, top_k: usize, n_experts: usize) -> usize {
        let n_pairs = rows * top_k;
        if n_pairs <= n_experts {
            n_pairs
        } else {
            n_experts + (n_pairs - n_experts) / 4
        }
    }

    /// Packed GPU-side M=4 expert slot plan: returns single `[s_cap * 5]` U32
    /// buffer where slot `s` holds `[e, p0, p1, p2, p3]` (`0xFFFFFFFF` pad).
    pub fn expert_slot_plan_m4(
        &self,
        idx: &Array,
        rows: usize,
        top_k: usize,
        n_experts: usize,
    ) -> Result<(Array, usize)> {
        let idx_u32 = if idx.dtype() == MlxDType::U32 {
            idx.clone()
        } else {
            idx.cast(MlxDType::U32)?
        };
        let n_pairs = rows * top_k;
        if n_experts > 128 {
            return Err(Error::Contract("expert_slot_plan_m4: n_experts > 128"));
        }
        let s_cap = Self::slot_m4_capacity(rows, top_k, n_experts);
        // Each expert appears at most once per row in top-k routing; cap at
        // max(rows, 16).min(n_pairs) so synthetic tests also fit comfortably.
        let npmax = rows.max(16).min(n_pairs);
        let kernel = self.slot_plan_m4.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_expert_slot_plan_m4",
                &["idx"],
                &["plan"],
                SLOT_PLAN_M4_SOURCE,
                "",
            )
            .expect("expert_slot_plan_m4 kernel creation failed")
        });
        let total_u32 = s_cap * 5;
        let outs = unsafe {
            kernel.call(
                std::slice::from_ref(&idx_u32),
                &[(&[total_u32][..], MlxDType::U32)],
                [128, 1, 1],
                [128, 1, 1],
                &[
                    ("E", TemplateArg::Int(n_experts as i32)),
                    ("NP", TemplateArg::Int(n_pairs as i32)),
                    ("SCAP", TemplateArg::Int(s_cap as i32)),
                    ("NPMAX", TemplateArg::Int(npmax as i32)),
                ],
            )?
        };
        Ok((outs.into_iter().next().unwrap(), s_cap))
    }

    /// M=4 shared-weight w13 + SwiGLU slot QMV. Loads each expert weight tile
    /// ONCE per slot and processes 1..4 pairs in registers, writing outputs
    /// directly to pair-major `act[pair, out/2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_m4(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        plan: &Array,
        s_cap: usize,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = self.qmv_swiglu_slot_m4.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_swiglu_slot_m4",
                &["w", "scales", "x", "plan", "gs", "c", "gcap", "ucap"],
                &["act"],
                &slot_m4_qmv_source(true),
                &slot_m4_lut_header(),
            )
            .expect("gather_qmv_swiglu_slot_m4 kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    plan.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 4 * tiles * s_cap, 1],
                [32, 4, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("SCAP", TemplateArg::Int(s_cap as i32)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// M=4 shared-weight w2 slot QMV. Reads pair-major `act[pair, K]`, loads
    /// each expert weight tile ONCE per slot for 1..4 pairs, and writes
    /// directly to pair-major `[rows, top_k, 1, N]` for `moe_combine_rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_slot_m4(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        plan: &Array,
        s_cap: usize,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let kernel = self.tile_qmv_slot_m4.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_slot_m4",
                &["w", "scales", "x", "plan"],
                &["y"],
                &slot_m4_qmv_source(false),
                &slot_m4_lut_header(),
            )
            .expect("gather_qmv_slot_m4 kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out];
        let out = unsafe {
            kernel.call(
                &[weight.clone(), scales.clone(), x.clone(), plan.clone()],
                &[(&out_shape[..], x.dtype())],
                [32, 4 * tiles * s_cap, 1],
                [32, 4, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(top_k as i32)),
                    ("SCAP", TemplateArg::Int(s_cap as i32)),
                    ("FAST", TemplateArg::Bool(fast)),
                ],
            )?
        }
        .remove(0);
        out.reshape(&[rows, top_k, 1, n_out])
    }

    /// Vectorized 1-group-per-lane M=4 shared-weight w13 + SwiGLU slot QMV.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_m4_fast(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        plan: &Array,
        s_cap: usize,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = self.qmv_swiglu_slot_m4_fast.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_swiglu_slot_m4_fast",
                &["w", "scales", "x", "plan", "gs", "c", "gcap", "ucap"],
                &["act"],
                &slot_m4_fast_qmv_source(true),
                &slot_m4_lut_header(),
            )
            .expect("gather_qmv_swiglu_slot_m4_fast kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    plan.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 4 * tiles * s_cap, 1],
                [32, 4, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Vectorized 1-group-per-lane M=4 shared-weight w2 slot QMV.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_slot_m4_fast(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        plan: &Array,
        s_cap: usize,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let tiles = n_out / 8;
        let kernel = self.tile_qmv_slot_m4_fast.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_slot_m4_fast",
                &["w", "scales", "x", "plan"],
                &["y"],
                &slot_m4_fast_qmv_source(false),
                &slot_m4_lut_header(),
            )
            .expect("gather_qmv_slot_m4_fast kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out];
        let out = unsafe {
            kernel.call(
                &[weight.clone(), scales.clone(), x.clone(), plan.clone()],
                &[(&out_shape[..], x.dtype())],
                [32, 4 * tiles * s_cap, 1],
                [32, 4, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(top_k as i32)),
                ],
            )?
        }
        .remove(0);
        out.reshape(&[rows, top_k, 1, n_out])
    }

    /// GPU-side expert slot plan. `idx`: `[rows, top_k]` U32 router indices.
    /// Slot capacity is `rows*top_k` (each pair may need its own slot), so all
    /// four tables have `rows*top_k` cells: `(slot_e, slot_p, pair_pos,
    /// x_perm)`. Padded slots/pairs hold `0xFFFFFFFF`. See
    /// [`SLOT_PLAN_PACKED_SOURCE`].
    ///
    /// Returns the four table **slices** plus the raw packed buffer as the
    /// fifth element. The slot QMV/combine kernels take the raw buffer (with
    /// per-table offsets) rather than the slices: a kernel reading a slice of
    /// the packed buffer does not carry a trackable producer dependency in
    /// this MLX build's compiled graphs, which let the slot kernels race the
    /// single-thread plan kernel (flaky per-layer corruption). Reading the
    /// whole buffer as one input gives the scheduler a real edge.
    pub fn expert_slot_plan_gpu(
        &self,
        idx: &Array,
        rows: usize,
        top_k: usize,
        n_experts: usize,
    ) -> Result<(Array, Array, Array, Array)> {
        let (slot_e, slot_p, pair_pos, x_perm, _raw) =
            self.expert_slot_plan_gpu_raw(idx, rows, top_k, n_experts)?;
        Ok((slot_e, slot_p, pair_pos, x_perm))
    }

    /// As [`expert_slot_plan_gpu`](Self::expert_slot_plan_gpu), but also
    /// returns the raw packed plan buffer (4*NP u32 cells) as the fifth tuple
    /// element, for the slot kernels' whole-buffer inputs.
    pub fn expert_slot_plan_gpu_raw(
        &self,
        idx: &Array,
        rows: usize,
        top_k: usize,
        n_experts: usize,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        let idx_u32 = if idx.dtype() == MlxDType::U32 {
            idx.clone()
        } else {
            idx.cast(MlxDType::U32)?
        };
        let n_pairs = rows * top_k;
        if n_experts > 128 {
            return Err(Error::Contract("expert_slot_plan_gpu: n_experts > 128"));
        }
        let templates: [(&str, TemplateArg); 4] = [
            ("E", TemplateArg::Int(n_experts as i32)),
            ("NP", TemplateArg::Int(n_pairs as i32)),
            ("TOPK", TemplateArg::Int(top_k as i32)),
            ("NPMAX", TemplateArg::Int(n_pairs as i32)),
        ];
        let kernel = self.slot_plan_packed.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_expert_slot_plan_packed",
                &["idx"],
                &["plan"],
                SLOT_PLAN_PACKED_SOURCE,
                "",
            )
            .expect("expert_slot_plan_packed kernel creation failed")
        });
        // Four tables of NP cells each: slot capacity is NP (see source).
        let total = 4 * n_pairs;
        let outs = unsafe {
            kernel.call(
                std::slice::from_ref(&idx_u32),
                &[(&[total][..], MlxDType::U32)],
                [128, 1, 1],
                [128, 1, 1],
                &templates,
            )?
        };
        let plan = outs.into_iter().next().unwrap();
        let slot_e = plan.slice(&[0], &[n_pairs])?;
        let slot_p = plan.slice(&[n_pairs], &[2 * n_pairs])?;
        let pair_pos = plan.slice(&[2 * n_pairs], &[3 * n_pairs])?;
        let x_perm = plan.slice(&[3 * n_pairs], &[4 * n_pairs])?;
        Ok((slot_e, slot_p, pair_pos, x_perm, plan))
    }


    /// Slot-major w2 tile QMV: per-pair activations `x` `[rows*top_k, K]`,
    /// reads expert ids from the slot tables, exits on padded slots, writes
    /// only real pairs. Returns `[rows*top_k, N]` (slot-major rows).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_slot(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let kernel = self.tile_qmv_slot.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_slot",
                &["w", "scales", "x", "slot_e", "slot_p"],
                &["y"],
                &slot_tile_qmv_source(),
                TILE_QMV_HEADER,
            )
            .expect("gather_qmv_tile_slot kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(top_k as i32)),
                    ("FAST", TemplateArg::Bool(fast)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Sigmoid scores, top-k by `score + bias`, renormalized unbiased weights.
    /// `logits`: `[N, E]` F32, `bias`: `[E]` F32. Returns `([N, K] U32, [N, K] F32)`.
    pub fn route_topk(
        &self,
        logits: &Array,
        bias: &Array,
        top_k: usize,
        route_scale: f32,
    ) -> Result<(Array, Array)> {
        let shape = logits.shape();
        if shape.len() != 2 || shape[1] % 32 != 0 {
            return Err(Error::Contract("route_topk requires [N, E] with E % 32 == 0"));
        }
        let (rows, experts) = (shape[0], shape[1]);
        let kernel = self.router.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "omlx_inkling2_route_topk",
                &["logits", "bias", "route_scale"],
                &["inds", "weights"],
                ROUTER_SOURCE,
                "",
            )
            .expect("route_topk kernel creation failed")
        });
        let lf = if logits.dtype() == MlxDType::F32 {
            logits.clone()
        } else {
            logits.cast(MlxDType::F32)?
        };
        let bf = if bias.dtype() == MlxDType::F32 {
            bias.clone()
        } else {
            bias.cast(MlxDType::F32)?
        };
        let rs = Array::from_f32(&self.stream, &[1], &[route_scale])?;
        let out_shape = [rows, top_k];
        let mut outs = unsafe {
            kernel.call(
                &[lf, bf, rs],
                &[(&out_shape[..], MlxDType::U32), (&out_shape[..], MlxDType::F32)],
                [rows * 32, 1, 1],
                [32, 1, 1],
                &[
                    ("E", TemplateArg::Int(experts as i32)),
                    ("K", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let weights = outs.pop().unwrap();
        let inds = outs.pop().unwrap();
        Ok((inds, weights))
    }

    pub fn dedup_qmv_supported(
        mode: QuantMode,
        weight: &Array,
        bits: i32,
        x: &Array,
    ) -> bool {
        if !matches!(mode, QuantMode::Nvfp4 | QuantMode::Mxfp8) || x.dtype() != MlxDType::BF16 {
            return false;
        }
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        n_out % 8 == 0 && k % 32 == 0 && k >= 32 * (32 / (bits as usize))
    }

    /// Tile-major exact NVFP4/MXFP8 gather QMV, bit-equal to MLX per-pair `gather_qmm`.
    /// `x`: `[L, K]` (`x_per_pair=false`) or `[L * top_k, K]` (`x_per_pair=true`) BF16.
    /// Returns `[L, top_k, 1, N]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_dedup(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        idx: &Array,
        bits: i32,
        group_size: i32,
        x_per_pair: bool,
    ) -> Result<Array> {
        let (rows, top_k) = (idx.shape()[0], idx.shape()[1]);
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let kernel = self.tile_qmv.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile",
                &["w", "scales", "x", "idx"],
                &["y"],
                TILE_QMV_SOURCE,
                TILE_QMV_HEADER,
            )
            .expect("gather_qmv_tile kernel creation failed")
        });
        let idx_u32 = if idx.dtype() == MlxDType::U32 {
            idx.clone()
        } else {
            idx.cast(MlxDType::U32)?
        };
        let out_shape = [rows * top_k, n_out];
        let out = unsafe {
            kernel.call(
                &[weight.clone(), scales.clone(), x.clone(), idx_u32],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * rows * top_k, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(if x_per_pair { top_k as i32 } else { 1 })),
                    ("FAST", TemplateArg::Bool(fast)),
                ],
            )?
        }
        .remove(0);
        out.reshape(&[rows, top_k, 1, n_out])
    }

    /// Slot-major w13 tile QMV + SwiGLU: per-input-row activations `x`
    /// `[rows, K]` indexed through `x_perm` (padding pairs read row 0 and are
    /// never stored). Returns `[rows*top_k, N / 2]` (slot-major rows).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = self.qmv_swiglu_slot.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_swiglu_slot",
                &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
                &["act"],
                &slot_tile_qmv_swiglu_source(),
                TILE_QMV_HEADER,
            )
            .expect("gather_qmv_swiglu_slot kernel creation failed")
        });
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Debug probe: identical to `gather_qmv_swiglu_slot` but with `simd_sum`
    /// replaced by an explicit `simd_shuffle_down` tree, to isolate a
    /// miscompile of `simd_sum` under `mx::compile`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_nosimd(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let src = slot_tile_qmv_swiglu_source().replace(
            "result[row] = simd_sum(result[row]);",
            "for (int off = 16; off > 0; off >>= 1) {\n        result[row] += simd_shuffle_down(result[row], off);\n      }",
        );
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = MetalKernel::new(
            &self.stream,
            "et_inkling2_gather_qmv_tile_swiglu_slot_nosimd",
            &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
            &["act"],
            &src,
            TILE_QMV_HEADER,
        )?;
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Debug probe: identical to `gather_qmv_swiglu_slot` but derives the input
    /// row as `slot_p[p] / TOPK` instead of reading `x_perm[p]`, to isolate
    /// whether `x_perm` (the 6th bound buffer) is read incorrectly inside the
    /// model's large compiled envelope while `slot_p` is read correctly.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_xrsp(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let src = slot_tile_qmv_swiglu_source().replace(
            "    const int xr = int(x_perm[p]);\n",
            "    const int xr = int((pp == 0xFFFFFFFFu ? p0 : pp) / TOPK);\n",
        );
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = MetalKernel::new(
            &self.stream,
            "et_inkling2_gather_qmv_tile_swiglu_slot_xrsp",
            &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
            &["act"],
            &src,
            TILE_QMV_HEADER,
        )?;
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Debug probe: identical to `gather_qmv_swiglu_slot` but reads the input
    /// row as the identity `p / TOPK` (ignoring the plan's x_perm). With a
    /// correct plan `x_perm[p] == slot_p[p]/TOPK`; this isolates whether the
    /// model's plan x_perm/slot_p VALUES are wrong versus the kernel reading.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_xrid(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let src = slot_tile_qmv_swiglu_source().replace(
            "    const int xr = int(x_perm[p]);\n",
            "    const int xr = int(p / TOPK);\n",
        );
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = MetalKernel::new(
            &self.stream,
            "et_inkling2_gather_qmv_tile_swiglu_slot_xrid",
            &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
            &["act"],
            &src,
            TILE_QMV_HEADER,
        )?;
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Debug probe: identical to `gather_qmv_swiglu_slot` but reads the expert
    /// id as `slot_e[p]` (per-pair) instead of `slot_e[p/TOPK]`, so the caller
    /// can pass the original per-pair `inds` through the `slot_e` argument to
    /// isolate whether the plan's slot_e VALUES are the corruption. Input row
    /// is the identity `p / TOPK`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_eidx(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let src = slot_tile_qmv_swiglu_source().replace(
            "    const uint e = e_raw == 0xFFFFFFFFu ? 0u : e_raw;\n",
            "    const uint e = ECONST;\n",
        );
        let xrc: i32 = std::env::var("APXINF_INKLING2_DEDUP_XRC")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(-1);
        let src = if xrc >= 0 {
            src.replace(
                "    const int xr = int(x_perm[p]);\n",
                "    const int xr = XRC;\n",
            )
        } else {
            src.replace(
                "    const int xr = int(x_perm[p]);\n",
                "    const int xr = int(p / TOPK);\n",
            )
        };
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let econst: i32 = std::env::var("APXINF_INKLING2_DEDUP_ECONST")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let kernel = MetalKernel::new(
            &self.stream,
            "et_inkling2_gather_qmv_tile_swiglu_slot_eidx",
            &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
            &["act"],
            &src,
            TILE_QMV_HEADER,
        )?;
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * n_pairs, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                    ("ECONST", TemplateArg::Int(econst)),
                    ("XRC", TemplateArg::Int(xrc.max(0))),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Debug probe: scalar reference slot swiglu QMV — one thread per
    /// (pair, out half-column), no simd, no tiles. If this is correct in the
    /// model while the tiled kernel is wrong, the tiled kernel's weight/x
    /// addressing is the bug. Output `[rows*top_k, OUT/2]`, identical layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu_slot_scalar(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        slot_e: &Array,
        slot_p: &Array,
        x_perm: &Array,
        rows: usize,
        top_k: usize,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let src = r#"
    const uint p = thread_position_in_grid.y;
    const uint j = thread_position_in_grid.x;  // half-output column [0, OUT/2)
    if (p >= (uint)(LR * TOPK) || j >= (uint)(OUT / 2)) { return; }
    const uint e_raw = slot_e[p / TOPK];
    if (e_raw == 0xFFFFFFFFu) { return; }
    const uint pp = slot_p[p];
    if (pp == 0xFFFFFFFFu) { return; }
    const uint e = e_raw;
    const int xr = int(x_perm[p]);
    const int INW = IN * BITS / 8;  // packed bytes per weight row
    // gate column = 2*j, up column = 2*j+1 in the full OUT row.
    float res[2] = {0.0f, 0.0f};
    for (int gu = 0; gu < 2; gu++) {
        const int out_row = int(2 * j) + gu;
        const device uint8_t* wrow = (const device uint8_t*)w
            + (size_t(e) * OUT + out_row) * INW;
        float acc = 0.0f;
        for (int g = 0; g < IN / GS; g++) {
            const device uint8_t* sc = scales + (size_t(e) * OUT + out_row) * (IN / GS) + g;
            const float s = et_dequantize_scale<float, GS>(*sc);
            for (int t = 0; t < GS; t++) {
                const int kk = g * GS + t;  // input index
                const float xv = static_cast<float>(x[size_t(xr) * IN + kk]);
                // packed weight nibble/byte for input kk
                const int byte_idx = kk * BITS / 8;
                const uint wbyte = wrow[byte_idx];
                const uint nib = (BITS == 4)
                    ? ((kk & 1) ? (wbyte >> 4) : (wbyte & 0xF))
                    : wbyte;
                acc += float(nib) * s * xv;
            }
        }
        res[gu] = acc;
    }
    const float gc = gcap[0];
    const float uc = ucap[0];
    float g = res[0];
    float u = res[1];
    if (HAS_S) {
        const float s13 = static_cast<float>(gs[e]) * c[0];
        g *= s13; u *= s13;
    }
    const float a0 = g / gc;
    const float a1 = metal::precise::tanh(a0);
    const float a2 = a1 * gc;
    const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    const float sg = (g < 0) ? sy : 1.0f - sy;
    const float a3 = a2 * sg;
    const float b0 = u / uc;
    const float b1 = metal::precise::tanh(b0);
    const float b2 = b1 * uc;
    act[size_t(p) * (OUT / 2) + j] = static_cast<T>(a3 * b2);
"#;
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = MetalKernel::new(
            &self.stream,
            "et_inkling2_gather_qmv_swiglu_slot_scalar",
            &["w", "scales", "x", "slot_e", "slot_p", "x_perm", "gs", "c", "gcap", "ucap"],
            &["act"],
            src,
            TILE_QMV_HEADER,
        )?;
        let n_pairs = rows * top_k;
        let out_shape = [n_pairs, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    slot_e.clone(),
                    slot_p.clone(),
                    x_perm.clone(),
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [n_out / 2, n_pairs, 1],
                [32usize.min(n_out / 2), 1, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        Ok(out)
    }

    /// Slot-major unsorted combine: as `moe_combine_rows`, but `z` rows are in
    /// slot-major order; `pair_pos` maps each flat pair to its slot-major row.
    /// The weighted sum over a row's top_k pairs keeps the original k order,
    /// so the committed bits are unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_rows_slot(
        &self,
        z: &Array,
        weights: &Array,
        inds: &Array,
        pair_pos: &Array,
        gs: Option<&Array>,
        c: Option<&Array>,
    ) -> Result<Array> {
        let (rows, top_k) = (weights.shape()[0], weights.shape()[1]);
        let hd = *z.shape().last().unwrap();
        let vec = 4usize;
        let has_s2 = gs.is_some();
        let kernel = self.combine_rows_slot.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_moe_combine_rows_slot",
                &["z", "weights", "inds", "pair_pos", "gs", "c"],
                &["out"],
                MOE_COMBINE_ROWS_SLOT_SOURCE,
                NO_FMA_HEADER,
            )
            .expect("moe_combine_rows_slot kernel creation failed")
        });
        let inds_flat = inds.reshape(&[inds.numel()])?;
        let inds_u32 = if inds_flat.dtype() == MlxDType::U32 {
            inds_flat
        } else {
            inds_flat.cast(MlxDType::U32)?
        };
        let out_shape = [rows, hd];
        let mut outs = unsafe {
            kernel.call(
                &[
                    z.reshape(&[rows * top_k, hd])?,
                    weights.clone(),
                    inds_u32,
                    pair_pos.clone(),
                    gs.cloned().unwrap_or_else(|| weights.clone()),
                    c.cloned().unwrap_or_else(|| weights.clone()),
                ],
                &[(&out_shape[..], z.dtype())],
                [hd / vec, rows, 1],
                [(hd / vec).min(256), 1, 1],
                &[
                    ("T", TemplateArg::DType(z.dtype())),
                    ("HD", TemplateArg::Int(hd as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("VEC", TemplateArg::Int(vec as i32)),
                    ("HAS_S2", TemplateArg::Bool(has_s2)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused w13 tile-major NVFP4/MXFP8 QMV + optional NVFP4 post-scale + softcapped SwiGLU.
    /// Returns `[L, top_k, 1, N / 2]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmv_swiglu(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        idx: &Array,
        bits: i32,
        group_size: i32,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let (rows, top_k) = (idx.shape()[0], idx.shape()[1]);
        let n_out = weight.shape()[1];
        let k = weight.shape()[2] * 32 / (bits as usize);
        let block = 32 * (32 / (bits as usize)) * 2;
        let fast = n_out % 8 == 0 && k % block == 0;
        let tiles = n_out / 8;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let kernel = self.qmv_swiglu.get_or_init(|| {
            let src = tile_qmv_swiglu_source();
            MetalKernel::new(
                &self.stream,
                "et_inkling2_gather_qmv_tile_swiglu",
                &["w", "scales", "x", "idx", "gs", "c", "gcap", "ucap"],
                &["act"],
                &src,
                TILE_QMV_HEADER,
            )
            .expect("gather_qmv_swiglu kernel creation failed")
        });
        let idx_u32 = if idx.dtype() == MlxDType::U32 {
            idx.clone()
        } else {
            idx.cast(MlxDType::U32)?
        };
        let out_shape = [rows * top_k, n_out / 2];
        let out = unsafe {
            kernel.call(
                &[
                    weight.clone(),
                    scales.clone(),
                    x.clone(),
                    idx_u32,
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], x.dtype())],
                [32, 2 * tiles * rows * top_k, 1],
                [32, 2, 1],
                &[
                    ("T", TemplateArg::DType(x.dtype())),
                    ("BITS", TemplateArg::Int(bits)),
                    ("GS", TemplateArg::Int(group_size)),
                    ("IN", TemplateArg::Int(k as i32)),
                    ("OUT", TemplateArg::Int(n_out as i32)),
                    ("LR", TemplateArg::Int(rows as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("XPER", TemplateArg::Int(1)),
                    ("FAST", TemplateArg::Bool(fast)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        out.reshape(&[rows, top_k, 1, n_out / 2])
    }

    /// Vectorized 4-pair softcapped SwiGLU (with optional NVFP4 post-scale) for sorted prefill.
    pub fn prefill_moe_swiglu_v4(
        &self,
        y: &Array,
        idx: &Array,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let orig_shape = y.shape().to_vec();
        let two_i = *orig_shape.last().unwrap();
        let half = two_i / 2;
        let pairs = y.numel() / two_i;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let gx = half / 4;
        let tg_x = if gx % 144 == 0 { 144 } else { gx.min(256) };
        let idx_flat = idx.reshape(&[idx.numel()])?;
        let idx_u32 = if idx_flat.dtype() == MlxDType::U32 {
            idx_flat
        } else {
            idx_flat.cast(MlxDType::U32)?
        };
        let kernel = self.swiglu_v4.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_prefill_moe_swiglu_v4",
                &["y", "idx", "gs", "c", "gcap", "ucap"],
                &["act"],
                PREFILL_MOE_SWIGLU_V4_SOURCE,
                NO_FMA_HEADER,
            )
            .expect("prefill_moe_swiglu_v4 kernel creation failed")
        });
        let out_shape = [pairs, half];
        let out = unsafe {
            kernel.call(
                &[
                    y.reshape(&[pairs, two_i])?,
                    idx_u32,
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], y.dtype())],
                [gx, pairs, 1],
                [tg_x, 1, 1],
                &[
                    ("T", TemplateArg::DType(y.dtype())),
                    ("I", TemplateArg::Int(half as i32)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        let mut final_shape = orig_shape;
        *final_shape.last_mut().unwrap() = half;
        out.reshape(&final_shape)
    }

    /// Unfused scalar softcapped SwiGLU with optional NVFP4 post-scale (for affine/fallback).
    pub fn moe_swiglu_scaled(
        &self,
        y: &Array,
        idx: &Array,
        gs: Option<&Array>,
        c: Option<&Array>,
        gcap: &Array,
        ucap: &Array,
    ) -> Result<Array> {
        let orig_shape = y.shape().to_vec();
        let two_i = *orig_shape.last().unwrap();
        let half = two_i / 2;
        let pairs = y.numel() / two_i;
        let has_s = gs.is_some();
        let gcap1 = gcap.reshape(&[1])?;
        let ucap1 = ucap.reshape(&[1])?;
        let idx_flat = idx.reshape(&[idx.numel()])?;
        let idx_u32 = if idx_flat.dtype() == MlxDType::U32 {
            idx_flat
        } else {
            idx_flat.cast(MlxDType::U32)?
        };
        let kernel = self.swiglu.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_moe_swiglu_scaled",
                &["y", "idx", "gs", "c", "gcap", "ucap"],
                &["act"],
                MOE_SWIGLU_SOURCE,
                NO_FMA_HEADER,
            )
            .expect("moe_swiglu_scaled kernel creation failed")
        });
        let out_shape = [pairs, half];
        let out = unsafe {
            kernel.call(
                &[
                    y.reshape(&[pairs, two_i])?,
                    idx_u32,
                    gs.cloned().unwrap_or_else(|| gcap1.clone()),
                    c.cloned().unwrap_or_else(|| gcap1.clone()),
                    gcap1,
                    ucap1,
                ],
                &[(&out_shape[..], y.dtype())],
                [half, pairs, 1],
                [half.min(256), 1, 1],
                &[
                    ("T", TemplateArg::DType(y.dtype())),
                    ("I", TemplateArg::Int(half as i32)),
                    ("HAS_S", TemplateArg::Bool(has_s)),
                ],
            )?
        }
        .remove(0);
        let mut final_shape = orig_shape;
        *final_shape.last_mut().unwrap() = half;
        out.reshape(&final_shape)
    }

    /// Fused sorted prefill combine: unsort via `inv`, multiply by `weights * s2`, sum top-k.
    pub fn moe_combine_sorted(
        &self,
        z: &Array,
        inv: &Array,
        weights: &Array,
        s2: Option<&Array>,
    ) -> Result<Array> {
        let (rows, top_k) = (weights.shape()[0], weights.shape()[1]);
        let hd = *z.shape().last().unwrap();
        let vec = 4usize;
        let has_s2 = s2.is_some();
        let kernel = self.combine_sorted.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_moe_combine_sorted",
                &["z", "inv", "weights", "s2"],
                &["out"],
                MOE_COMBINE_SORTED_SOURCE,
                NO_FMA_HEADER,
            )
            .expect("moe_combine_sorted kernel creation failed")
        });
        let wf = if weights.dtype() == MlxDType::F32 {
            weights.clone()
        } else {
            weights.cast(MlxDType::F32)?
        };
        let s2f = match s2 {
            Some(s) if s.dtype() == MlxDType::F32 => s.clone(),
            Some(s) => s.cast(MlxDType::F32)?,
            None => wf.clone(),
        };
        let inv_u32 = if inv.dtype() == MlxDType::U32 {
            inv.clone()
        } else {
            inv.cast(MlxDType::U32)?
        };
        let out_shape = [rows, hd];
        let mut outs = unsafe {
            kernel.call(
                &[z.reshape(&[rows * top_k, hd])?, inv_u32, wf, s2f],
                &[(&out_shape[..], z.dtype())],
                [hd / vec, rows, 1],
                [(hd / vec).min(256), 1, 1],
                &[
                    ("T", TemplateArg::DType(z.dtype())),
                    ("HD", TemplateArg::Int(hd as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("VEC", TemplateArg::Int(vec as i32)),
                    ("HAS_S2", TemplateArg::Bool(has_s2)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }

    /// Fused unsorted decode/verify MoE combine with optional NVFP4 `gs`/`c` gather.
    pub fn moe_combine_rows(
        &self,
        z: &Array,
        weights: &Array,
        inds: &Array,
        gs: Option<&Array>,
        c: Option<&Array>,
    ) -> Result<Array> {
        let (rows, top_k) = (weights.shape()[0], weights.shape()[1]);
        let hd = *z.shape().last().unwrap();
        let vec = 4usize;
        let has_s2 = gs.is_some();
        let kernel = self.combine_rows.get_or_init(|| {
            MetalKernel::new(
                &self.stream,
                "et_inkling2_moe_combine_rows",
                &["z", "weights", "inds", "gs", "c"],
                &["out"],
                MOE_COMBINE_ROWS_SOURCE,
                NO_FMA_HEADER,
            )
            .expect("moe_combine_rows kernel creation failed")
        });
        let inds_flat = inds.reshape(&[inds.numel()])?;
        let inds_u32 = if inds_flat.dtype() == MlxDType::U32 {
            inds_flat
        } else {
            inds_flat.cast(MlxDType::U32)?
        };
        let out_shape = [rows, hd];
        let mut outs = unsafe {
            kernel.call(
                &[
                    z.reshape(&[rows * top_k, hd])?,
                    weights.clone(),
                    inds_u32,
                    gs.cloned().unwrap_or_else(|| weights.clone()),
                    c.cloned().unwrap_or_else(|| weights.clone()),
                ],
                &[(&out_shape[..], z.dtype())],
                [hd / vec, rows, 1],
                [(hd / vec).min(256), 1, 1],
                &[
                    ("T", TemplateArg::DType(z.dtype())),
                    ("HD", TemplateArg::Int(hd as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("VEC", TemplateArg::Int(vec as i32)),
                    ("HAS_S2", TemplateArg::Bool(has_s2)),
                ],
            )?
        };
        Ok(outs.remove(0))
    }
}

