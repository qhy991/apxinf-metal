// Router head in one kernel: the scores and the bias-shifted scores. Replaces
// sigmoid and add (two dispatches) with one. `logits` and `bias` are F32, the
// outputs [rows, WIDTH] F32. The sigmoid is MLX's functor at T = float:
// `1 / (1 + exp(|x|))` for x < 0 and `1 - that` otherwise, all in float.
uint elem = thread_position_in_grid.x;
if (elem >= uint(ROW_COUNT) * uint(WIDTH)) {
    return;
}
const float x = logits[elem];
const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
const float score = x < 0.0f ? y : 1.0f - y;
scores[elem] = score;
shifted[elem] = score + bias[elem % uint(WIDTH)];
