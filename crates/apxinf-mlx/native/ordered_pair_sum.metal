// Two T sums in one kernel: `x + (a + b)`, each sum rounded to T as the two
// composed adds are. Replaces add, add (two dispatches) with one. All three
// operands and the output are [rows, WIDTH] of T.
uint elem = thread_position_in_grid.x;
if (elem >= uint(ROW_COUNT) * uint(WIDTH)) {
    return;
}
out[elem] = x[elem] + (a[elem] + b[elem]);
