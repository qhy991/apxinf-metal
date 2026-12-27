/* A byte contains two adjacent MXFP4 symbols. A group of eight vectors
   becomes four, six or seven vectors. Store the last vector in high bits. */
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

typedef uint8x16_t lane;
typedef uint8x16x4_t chunk;
typedef struct { chunk a, b, c, d; } dictionary;

static inline dictionary load(const uint8_t *p) {
    return (dictionary){vld1q_u8_x4(p), vld1q_u8_x4(p+64),
                        vld1q_u8_x4(p+128), vld1q_u8_x4(p+192)};
}
static inline lane map(dictionary d, lane x) {
    lane y = vqtbl4q_u8(d.a, x);
    y = vqtbx4q_u8(y, d.b, vsubq_u8(x, vdupq_n_u8(64)));
    y = vqtbx4q_u8(y, d.c, vsubq_u8(x, vdupq_n_u8(128)));
    return vqtbx4q_u8(y, d.d, vsubq_u8(x, vdupq_n_u8(192)));
}

int recode(uint8_t *buf, size_t n, const uint8_t *lut) {
    if (!buf || !lut || n % 64) return 0;
    dictionary d = load(lut);
    for (size_t i = 0; i < n; i += 64) {
        chunk z = vld1q_u8_x4(buf+i);
        for (int k = 0; k < 4; ++k) z.val[k] = map(d, z.val[k]);
        vst1q_u8_x4(buf+i, z);
    }
    return 1;
}

int compact(const uint8_t *src, size_t n, uint8_t *dst, size_t capacity,
            const uint8_t *lut, int width) {
    if (!src || !lut || !dst || n % 128 ||
        !(width == 4 || width == 6 || width == 7) || capacity != n/8 * width) return 0;
    dictionary d = load(lut);
    if (width == 6) {
        for (size_t i = 0; i < n; i += 64, dst += 48) {
            chunk x = vld1q_u8_x4(src+i);
            lane tail = map(d,x.val[3]);
            vst1q_u8(dst, vorrq_u8(map(d,x.val[0]),vshlq_n_u8(tail,6)));
            vst1q_u8(dst+16, vsliq_n_u8(map(d,x.val[1]),vshrq_n_u8(tail,2),6));
            vst1q_u8(dst+32, vsliq_n_u8(map(d,x.val[2]),vshrq_n_u8(tail,4),6));
        }
    } else if (width == 7) {
        for (size_t i = 0; i < n; i += 128, dst += 112) {
            lane tail = map(d,vld1q_u8(src+i+112));
            for (int k = 0; k < 7; ++k) {
                lane a = map(d,vld1q_u8(src+i+16*k));
                vst1q_u8(dst+16*k,vsliq_n_u8(a,tail,7));
                tail = vshrq_n_u8(tail,1);
            }
        }
    } else {
        for (size_t i = 0; i < n; i += 32, dst += 16) {
            lane a = map(d,vld1q_u8(src+i));
            lane b = map(d,vld1q_u8(src+i+16));
            vst1q_u8(dst,vsliq_n_u8(a,b,4));
        }
    }
    return 1;
}

static inline lane expand7(chunk left, chunk right, lane index) {
    lane lo = vqtbl4q_u8(left,index);
    return vqtbx4q_u8(lo,right,vsubq_u8(index,vdupq_n_u8(64)));
}

int restore(const uint8_t *src, size_t size, uint8_t *dst, size_t n,
            const uint8_t *lut, int width) {
    if (!src || !lut || !dst || n % 128 ||
        !(width == 4 || width == 6 || width == 7) || size != n/8 * width) return 0;
    if (width == 6) {
        chunk d = vld1q_u8_x4(lut);
        for (size_t i = 0; i < n; i += 64, src += 48) {
            uint8x16x3_t x = vld1q_u8_x3(src);
            lane y = vshrq_n_u8(x.val[0],6);
            y = vorrq_u8(y,vshlq_n_u8(vshrq_n_u8(x.val[1],6),2));
            y = vorrq_u8(y,vshlq_n_u8(vshrq_n_u8(x.val[2],6),4));
            for (int k = 0; k < 3; ++k) {
                lane a = vandq_u8(x.val[k],vdupq_n_u8(63));
                vst1q_u8(dst+i+16*k,vqtbl4q_u8(d,a));
            }
            vst1q_u8(dst+i+48,vqtbl4q_u8(d,y));
        }
    } else if (width == 7) {
        chunk d = vld1q_u8_x4(lut), e = vld1q_u8_x4(lut+64);
        for (size_t i = 0; i < n; i += 128, src += 112) {
            lane tail = vdupq_n_u8(0);
            for (int k = 6; k >= 0; --k) {
                lane a = vld1q_u8(src+16*k);
                tail = vorrq_u8(vshlq_n_u8(tail,1),vshrq_n_u8(a,7));
                vst1q_u8(dst+i+16*k,expand7(d,e,vandq_u8(a,vdupq_n_u8(127))));
            }
            vst1q_u8(dst+i+112,expand7(d,e,tail));
        }
    } else {
        lane d = vld1q_u8(lut);
        for (size_t i = 0; i < n; i += 32, src += 16) {
            lane a = vld1q_u8(src);
            vst1q_u8(dst+i,vqtbl1q_u8(d,vandq_u8(a,vdupq_n_u8(15))));
            vst1q_u8(dst+i+16,vqtbl1q_u8(d,vshrq_n_u8(a,4)));
        }
    }
    return 1;
}
