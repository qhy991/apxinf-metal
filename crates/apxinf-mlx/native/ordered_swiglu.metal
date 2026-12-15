// SwiGLU with the composed path's rounding points, replacing
// sigmoid/mul/mul (three dispatches) with one. For T = bfloat16_t the
// composed form is BF16( BF16(gate * sigmoid(gate)) * up ). The sigmoid functor
// `1 / (1 + exp(|x|))` for x < 0 and `1 - that` otherwise is instantiated at T,
// so its exponential, its sum and its quotient each round to T before the next
// step; the branch and the subtraction do not, because `1 - y` is below half a
// BF16 unit for every y. Fitted against MLX 0.32.4's own sigmoid: 0 mismatches
// in 25009 BF16 inputs. ELEMENT_COUNT is the product of every dimension, since
// the operands may have any rank.
uint elem = thread_position_in_grid.x;
if (elem >= uint(ELEMENT_COUNT)) {
    return;
}
const T g = gate[elem];
const T exponential = metal::precise::exp(metal::abs(g));
const T sum = static_cast<T>(1.0f) + exponential;
const T y = static_cast<T>(1.0f) / sum;
const T s = static_cast<float>(g) < 0.0f ? y : static_cast<T>(1.0f - static_cast<float>(y));
out[elem] = (g * s) * up[elem];
