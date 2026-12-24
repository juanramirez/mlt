/*
 * simd_kernels.c -- AVX2 kernels for the core module
 * Copyright (C) 2026 Meltytech, LLC
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 */

#include "simd_kernels.h"

#include <framework/mlt_pool.h>
#include <framework/mlt_simd.h>

#ifdef MLT_SIMD_X86
#include <immintrin.h>
#include <string.h>

/* ---- box blur ------------------------------------------------------------------------ */

/*
 * lrint(sum / diameter) for an odd diameter has no ties, so it equals
 * (sum + diameter / 2) / diameter in integers, and that division is exact as a
 * multiplication by 2^32 / diameter while diameter < 4096.
 */
#define BLUR_MAX_RADIUS 2047

MLT_TARGET_AVX2
static inline __m256i divide_epi32(__m256i sum, __m256i half, __m256i reciprocal)
{
    __m256i n = _mm256_add_epi32(sum, half);
    __m256i even = _mm256_srli_epi64(_mm256_mul_epu32(n, reciprocal), 32);
    __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(n, 32), reciprocal);
    return _mm256_blend_epi32(even, odd, 0xAA);
}

/* The window slides as in the ordinary code: these are the samples entering and leaving. */
static inline void blur_window(int i, int n, int radius, int *add, int *sub)
{
    *add = i + radius < n ? i + radius : n - 1;
    *sub = i - radius - 1 > 0 ? i - radius - 1 : 0;
}

/* 8 int32 (two pixels) to 8 bytes */
MLT_TARGET_AVX2
static inline __m128i pack_epi32_to_epu8(__m256i v)
{
    __m128i p = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return _mm_packus_epi16(p, p);
}

MLT_TARGET_AVX2
static inline __m256i load_2_pixels(const uint8_t *a, const uint8_t *b)
{
    uint32_t pa, pb;
    memcpy(&pa, a, 4);
    memcpy(&pb, b, 4);
    return _mm256_cvtepu8_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(pa), pb, 1));
}

/* Blur two lines at once; with an odd line count the last one is paired with itself. */
MLT_TARGET_AVX2
static void blur_h_avx2(const uint8_t *src,
                        uint8_t *dst,
                        int width,
                        int radius,
                        int line_start,
                        int line_end,
                        int keep_alpha)
{
    const int diameter = radius * 2 + 1;
    const __m256i half = _mm256_set1_epi32(radius);
    const __m256i reciprocal = _mm256_set1_epi32((uint32_t) ((1ULL << 32) / diameter + 1));
    const __m128i alpha = _mm_set1_epi32(keep_alpha ? 0xFF000000 : 0);
    const int linesize = width * 4;

    for (int line = line_start; line < line_end; line += 2) {
        int other = line + 1 < line_end ? line + 1 : line;
        const uint8_t *s0 = src + (size_t) line * linesize;
        const uint8_t *s1 = src + (size_t) other * linesize;
        uint8_t *d0 = dst + (size_t) line * linesize;
        uint8_t *d1 = dst + (size_t) other * linesize;
        __m256i sum = _mm256_mullo_epi32(load_2_pixels(s0, s1), _mm256_set1_epi32(radius + 1));
        for (int x = 0; x < radius; x++)
            sum = _mm256_add_epi32(sum, load_2_pixels(s0 + x * 4, s1 + x * 4));
        for (int x = 0; x < width; x++) {
            int add, sub;
            blur_window(x, width, radius, &add, &sub);
            sum = _mm256_add_epi32(sum, load_2_pixels(s0 + add * 4, s1 + add * 4));
            sum = _mm256_sub_epi32(sum, load_2_pixels(s0 + sub * 4, s1 + sub * 4));
            __m128i out = pack_epi32_to_epu8(divide_epi32(sum, half, reciprocal));
            __m128i old = _mm_insert_epi32(_mm_loadu_si32(d0 + x * 4),
                                           _mm_cvtsi128_si32(_mm_loadu_si32(d1 + x * 4)),
                                           1);
            out = _mm_blendv_epi8(out, old, alpha);
            _mm_storeu_si32(d0 + x * 4, out);
            _mm_storeu_si32(d1 + x * 4, _mm_srli_si128(out, 4));
        }
    }
}

/*
 * Blur `columns` (a multiple of 2) adjacent columns, walking the image line by line so
 * that memory is read in order.
 */
MLT_TARGET_AVX2
static void blur_v_avx2(const uint8_t *src,
                        uint8_t *dst,
                        int width,
                        int height,
                        int radius,
                        int column_start,
                        int columns,
                        int keep_alpha,
                        int32_t *sums)
{
    const int diameter = radius * 2 + 1;
    const __m256i half = _mm256_set1_epi32(radius);
    const __m256i reciprocal = _mm256_set1_epi32((uint32_t) ((1ULL << 32) / diameter + 1));
    const __m128i alpha = _mm_set1_epi32(keep_alpha ? 0xFF000000 : 0);
    const size_t linesize = (size_t) width * 4;
    src += column_start * 4;
    dst += column_start * 4;

#define PIXELS(p) _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (p)))
    for (int c = 0; c < columns * 4; c += 8) {
        __m256i sum = _mm256_mullo_epi32(PIXELS(src + c), _mm256_set1_epi32(radius + 1));
        for (int y = 0; y < radius; y++)
            sum = _mm256_add_epi32(sum, PIXELS(src + y * linesize + c));
        _mm256_storeu_si256((__m256i *) (sums + c), sum);
    }
    for (int y = 0; y < height; y++) {
        int add, sub;
        blur_window(y, height, radius, &add, &sub);
        const uint8_t *in = src + add * linesize;
        const uint8_t *out_of_window = src + sub * linesize;
        uint8_t *d = dst + y * linesize;
        for (int c = 0; c < columns * 4; c += 8) {
            __m256i sum = _mm256_loadu_si256((const __m256i *) (sums + c));
            sum = _mm256_add_epi32(sum, PIXELS(in + c));
            sum = _mm256_sub_epi32(sum, PIXELS(out_of_window + c));
            _mm256_storeu_si256((__m256i *) (sums + c), sum);
            __m128i out = pack_epi32_to_epu8(divide_epi32(sum, half, reciprocal));
            out = _mm_blendv_epi8(out, _mm_loadl_epi64((const __m128i *) (d + c)), alpha);
            _mm_storel_epi64((__m128i *) (d + c), out);
        }
    }
#undef PIXELS
}

#endif /* MLT_SIMD_X86 */

/* ---- entry points: nothing above runs unless the CPU reports AVX2 -------------------- */

int simd_blur_h(const uint8_t *src,
                uint8_t *dst,
                int width,
                int radius,
                int line_start,
                int line_end,
                int keep_alpha)
{
#ifdef MLT_SIMD_X86
    /* a window wider than the line is left to the ordinary code */
    if (mlt_cpu_has_avx2() && radius >= 1 && radius <= BLUR_MAX_RADIUS && radius * 2 < width
        && line_end > line_start) {
        blur_h_avx2(src, dst, width, radius, line_start, line_end, keep_alpha);
        return line_end - line_start;
    }
#endif
    return 0;
}

int simd_blur_v(const uint8_t *src,
                uint8_t *dst,
                int width,
                int height,
                int radius,
                int column_start,
                int column_end,
                int keep_alpha)
{
#ifdef MLT_SIMD_X86
    int columns = (column_end - column_start) & ~1;
    if (mlt_cpu_has_avx2() && radius >= 1 && radius <= BLUR_MAX_RADIUS && radius * 2 < height
        && columns > 0) {
        int32_t *sums = mlt_pool_alloc(columns * 4 * sizeof(int32_t));
        if (sums) {
            blur_v_avx2(src, dst, width, height, radius, column_start, columns, keep_alpha, sums);
            mlt_pool_release(sums);
            return columns;
        }
    }
#endif
    return 0;
}
