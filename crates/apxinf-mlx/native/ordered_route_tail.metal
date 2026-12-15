// Router tail in one kernel: from the scores and the partition order, the
// selected experts and their normalized, scaled weights. Replaces
// take_along_axis, sum, add, divide, multiply, the index cast and the weight
// cast (seven dispatches) with one. `scores` and `order` are [rows, width] F32
// and U32; the outputs are [rows, TOP_K] I32 expert indices, F32 weights and
// the same weights rounded to T. `epsilon` and `scale` are F32 scalars. The
// tail of `order` holds the selected experts in routing order. The sum runs in
// slot order, as the composed path's reduction over a 16-wide row does.
uint elem = thread_position_in_grid.x;
const uint width = scores_shape[1];
const uint top_k = uint(TOP_K);
if (elem >= uint(ROW_COUNT) * top_k) {
    return;
}
const uint row = elem / top_k;
const uint slot = elem % top_k;
const uint base = row * width + (width - top_k);
float total = 0.0f;
for (uint k = 0u; k < top_k; ++k) {
    total += scores[row * width + order[base + k]];
}
const uint expert = order[base + slot];
route_out[elem] = int(expert);
const float weight = scores[row * width + expert] / (total + epsilon) * scale;
weight_out[elem] = weight;
weight_t[elem] = static_cast<T>(weight);
