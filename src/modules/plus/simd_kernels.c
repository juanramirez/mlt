/*
 * simd_kernels.c -- x86 SIMD kernels for the plus module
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

#include <framework/mlt_simd.h>

#ifdef MLT_SIMD_X86
#include <immintrin.h>
#include <math.h>
#include <string.h>

MLT_TARGET_AVX2
static int invert_avx2(uint8_t *p, int size, int invert_luma, int min, int max_luma, int max_chroma)
{
    /* bytes alternate luma, chroma */
    const __m256i low = _mm256_set1_epi8(min);
    const __m256i high = _mm256_set1_epi16(max_luma | (max_chroma << 8));
    const __m256i luma = _mm256_set1_epi16(invert_luma);
    const __m256i chroma = _mm256_set1_epi16(0x00FF);
    const __m256i chroma_one = _mm256_set1_epi16(0x0100);
    const __m256i luma_lane = _mm256_set1_epi16(0x00FF);
    int i;
    for (i = 0; i + 32 <= size; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *) (p + i));
        /* invert_luma - y, and 256 - c which saturates to 255 before clamping */
        __m256i y = _mm256_subs_epu8(luma, v);
        __m256i c = _mm256_adds_epu8(_mm256_subs_epu8(_mm256_slli_epi16(chroma, 8), v), chroma_one);
        v = _mm256_blendv_epi8(c, y, luma_lane);
        v = _mm256_min_epu8(_mm256_max_epu8(v, low), high);
        _mm256_storeu_si256((__m256i *) (p + i), v);
    }
    return i;
}

MLT_TARGET_SSE41
static inline __m128i load_pixel(const unsigned char *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(v));
}

/* interpBL_b32() with the three colors computed together */
MLT_TARGET_SSE41
static int interp_sse41(
    unsigned char *s, int w, int h, float x, float y, float o, unsigned char *d, int is_atop)
{
    int m, n, k, l, k1, l1;

    m = (int) floorf(x);
    if (m + 2 > w)
        m = w - 2;
    n = (int) floorf(y);
    if (n + 2 > h)
        n = h - 2;

    k = n * w + m;
    l = (n + 1) * w + m;
    k1 = 4 * (k + 1);
    l1 = 4 * (l + 1);
    l = 4 * l;
    k = 4 * k;

    float a, b;
    a = s[k + 3] + (s[k1 + 3] - s[k + 3]) * (x - (float) m);
    b = s[l + 3] + (s[l1 + 3] - s[l + 3]) * (x - (float) m);

    float alpha_s = a + (b - a) * (y - (float) n);
    float alpha_d = (float) d[3] / 255.0f;
    if (is_atop)
        d[3] = alpha_s;
    alpha_s = alpha_s / 255.0f * o;
    float alpha = alpha_s + alpha_d - alpha_s * alpha_d;
    if (!is_atop)
        d[3] = 255 * alpha;
    alpha = alpha_s / alpha;

    const __m128 fx = _mm_set1_ps(x - (float) m);
    const __m128 fy = _mm_set1_ps(y - (float) n);
    __m128i top = load_pixel(s + k);
    __m128i bottom = load_pixel(s + l);
    __m128 va = _mm_add_ps(_mm_cvtepi32_ps(top),
                           _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(load_pixel(s + k1), top)), fx));
    __m128 vb = _mm_add_ps(_mm_cvtepi32_ps(bottom),
                           _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(load_pixel(s + l1), bottom)),
                                      fx));
    __m128 color = _mm_add_ps(va, _mm_mul_ps(_mm_sub_ps(vb, va), fy));
    __m128 out = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(load_pixel(d)), _mm_set1_ps(1.0f - alpha)),
                            _mm_mul_ps(color, _mm_set1_ps(alpha)));

    /* truncate and keep the low byte of each color */
    __m128i bytes = _mm_shuffle_epi8(
        _mm_cvttps_epi32(out),
        _mm_setr_epi8(0, 4, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    uint32_t rgb = _mm_cvtsi128_si32(bytes);
    d[0] = rgb;
    d[1] = rgb >> 8;
    d[2] = rgb >> 16;

    return 0;
}

#endif /* MLT_SIMD_X86 */

int simd_invert_yuv422(uint8_t *p, int size, int invert_luma, int min, int max_luma, int max_chroma)
{
#ifdef MLT_SIMD_X86
    if (mlt_cpu_has_avx2())
        return invert_avx2(p, size, invert_luma, min, max_luma, max_chroma);
#endif
    return 0;
}

int simd_interp_bilinear_available(void)
{
    return mlt_cpu_has_sse41();
}

int simd_interpBL_b32(
    unsigned char *s, int w, int h, float x, float y, float o, unsigned char *d, int is_atop)
{
#ifdef MLT_SIMD_X86
    if (mlt_cpu_has_sse41())
        return interp_sse41(s, w, h, x, y, o, d, is_atop);
#endif
    return -1;
}
