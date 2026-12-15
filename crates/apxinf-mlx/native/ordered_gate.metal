// Attention output gate in one kernel: `attended * sigmoid(gate)`. Replaces
// sigmoid and multiply (two dispatches) with one, with the same sigmoid
// rounding chain as ordered_swiglu.metal and a T-by-T product.
uint elem = thread_position_in_grid.x;
if (elem >= uint(ELEMENT_COUNT)) {
    return;
}
const T g = gate[elem];
const T exponential = metal::precise::exp(metal::abs(g));
const T sum = static_cast<T>(1.0f) + exponential;
const T y = static_cast<T>(1.0f) / sum;
const T s = static_cast<float>(g) < 0.0f ? y : static_cast<T>(1.0f - static_cast<float>(y));
out[elem] = attended[elem] * s;
