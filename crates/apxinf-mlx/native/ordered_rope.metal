// Half-split rotary embedding with the ordered path's rounding points, replacing
// slice/neg/concat/mul/mul/add (six dispatches) with one. `x` is [B, H, T, D]
// and `cos`/`sin` are [1, 1, T, D] with D even. For column d < D/2 the rotated
// pair is (d, d + D/2) and the result is
//   BF16( BF16(x[d] * cos[d]) + BF16( BF16(-x[d + D/2]) * sin[d] ) )
//   BF16( BF16(x[d + D/2] * cos[d + D/2]) + BF16( x[d] * sin[d + D/2] ) )
// Every product and the sum is rounded to T, as bfloat16_t arithmetic does.
uint elem = thread_position_in_grid.x;
const uint width = x_shape[3];
const uint half_width = width / 2u;
const uint heads = x_shape[1];
const uint length = x_shape[2];
const uint work = x_shape[0] * heads * length * half_width;
if (elem >= work) {
    return;
}
uint column = elem % half_width;
uint rest = elem / half_width;
uint t = rest % length;
rest = rest / length;
uint h = rest % heads;
uint b = rest / heads;
const uint row = ((b * heads + h) * length + t) * width;
const uint lo = row + column;
const uint hi = lo + half_width;
const uint table = t * width + column;
const T x_lo = x[lo];
const T x_hi = x[hi];
x_out[lo] = x_lo * cos[table] + (-x_hi) * sin[table];
x_out[hi] = x_hi * cos[table + half_width] + x_lo * sin[table + half_width];
