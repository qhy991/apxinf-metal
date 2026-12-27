/* A record is a concatenation of 2048-byte input tiles. Each tile starts
   with a base byte and a bit width. Within a tile each lane holds fields
   from 4 or 2 successive equal-length sections. No FP arithmetic. */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { TILE = 2048 };

size_t pack_scales(const uint8_t *restrict src, size_t n, uint8_t *restrict dst, size_t room) {
    if (!src || !dst || n % TILE) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < n; i += TILE) {
        const uint8_t *x = src + i;
        uint8_t lo = 255, hi = 0;
        for (size_t k = 0; k < TILE; ++k) {
            lo = x[k] < lo ? x[k] : lo;
            hi = x[k] > hi ? x[k] : hi;
        }
        unsigned bits = hi - lo < 4 ? 2 : hi - lo < 16 ? 4 : 8;
        size_t count = TILE * bits / 8;
        if (room - pos < count + 2) return 0;
        dst[pos++] = lo;
        dst[pos++] = (uint8_t)bits;
        uint8_t *p = dst + pos;
        if (bits == 2) {
            for (size_t k = 0; k < TILE / 4; ++k) {
                p[k] = (x[k] - lo) | ((x[k+512] - lo) << 2)
                     | ((x[k+1024] - lo) << 4) | ((x[k+1536] - lo) << 6);
            }
        } else if (bits == 4) {
            for (size_t k = 0; k < TILE / 2; ++k)
                p[k] = (x[k] - lo) | ((x[k+1024] - lo) << 4);
        } else {
            memcpy(p, x, TILE);
        }
        pos += count;
    }
    return pos;
}

size_t unpack_scales(const uint8_t *restrict src, size_t n, uint8_t *restrict dst, size_t room) {
    if (!src || !dst || room % TILE) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < room; i += TILE) {
        if (n - pos < 2) return 0;
        unsigned lo = src[pos++], bits = src[pos++];
        if (bits != 2 && bits != 4 && bits != 8) return 0;
        size_t count = TILE * bits / 8;
        if (n - pos < count) return 0;
        uint8_t *y = dst + i;
        const uint8_t *p = src + pos;
        if (bits == 2) {
            for (size_t k = 0; k < TILE / 4; ++k) {
                y[k] = lo + (p[k] & 3);
                y[k+512] = lo + ((p[k] >> 2) & 3);
                y[k+1024] = lo + ((p[k] >> 4) & 3);
                y[k+1536] = lo + (p[k] >> 6);
            }
        } else if (bits == 4) {
            for (size_t k = 0; k < TILE / 2; ++k) {
                y[k] = lo + (p[k] & 15);
                y[k+1024] = lo + (p[k] >> 4);
            }
        } else {
            memcpy(y, p, TILE);
        }
        pos += count;
    }
    return pos;
}
