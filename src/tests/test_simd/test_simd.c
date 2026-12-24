/*
 * test_simd.c -- every SIMD kernel must give the same bytes as the ordinary code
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

#include "../../modules/core/simd_kernels.h"
#include "../../modules/plus/interp.h"
#include "../../modules/plus/simd_kernels.h"

#include <framework/mlt_frame.h>
#include <framework/mlt_pool.h>
#include <framework/mlt_simd.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#define MAXW 200
#define BUF (MAXW * 4 + 64)

static int failures = 0;
static int enabled = 0;

static void fill(uint8_t *p, int n)
{
    for (int i = 0; i < n; i++) {
        int v = rand();
        /* favor the extremes, where clamping and rounding go wrong */
        p[i] = (v & 0x300) == 0 ? 0 : (v & 0x300) == 0x100 ? 255 : v & 0xff;
    }
}

static void check(const char *what, const void *got, const void *want, int n, int w)
{
    if (memcmp(got, want, n)) {
        const uint8_t *a = got, *b = want;
        int i = 0;
        while (a[i] == b[i])
            i++;
        if (failures++ < 30)
            printf("FAIL %s width=%d byte=%d got=%d want=%d\n", what, w, i, a[i], b[i]);
    }
}

/* With SIMD enabled a wide enough job must be taken, and never otherwise. */
static void check_used(const char *what, int done, int size)
{
    if (enabled ? (size >= 64 && done <= 0) || done < 0 : done != 0) {
        if (failures++ < 30)
            printf("FAIL %s size=%d done=%d with SIMD %s\n",
                   what,
                   size,
                   done,
                   enabled ? "on" : "off");
    }
}

static void blur_reference(const uint8_t *src, uint8_t *dst, int n, int step, int radius, int ch)
{
    int acc[4];
    double diameter = radius * 2 + 1;
    for (int c = 0; c < ch; c++) {
        acc[c] = src[c] * (radius + 1);
        for (int x = 0; x < radius; x++)
            acc[c] += src[x * step + c];
        for (int x = 0; x < n; x++) {
            int add = x + radius < n ? x + radius : n - 1;
            int sub = x - radius - 1 > 0 ? x - radius - 1 : 0;
            acc[c] += src[add * step + c] - src[sub * step + c];
            dst[x * step + c] = lrint((double) acc[c] / diameter);
        }
    }
}

static void test_blur(int w)
{
    enum { H = 71 };
    static uint8_t src[MAXW * H * 4], got[MAXW * H * 4], want[MAXW * H * 4];
    int radii[] = {1, 2, 7, 31, 200};
    for (int r = 0; r < 5; r++)
        for (int keep = 0; keep < 2; keep++) {
            int rh = radii[r] > (w - 1) / 2 ? (w - 1) / 2 : radii[r];
            int rv = radii[r] > (H - 1) / 2 ? (H - 1) / 2 : radii[r];
            if (rh < 1)
                continue;
            int size = w * H * 4;
            fill(src, size);
            if (r == 4)
                memset(src, 255, size / 2);
            fill(got, size);
            memcpy(want, got, size);
            int lines = simd_blur_h(src, got, w, rh, 3, H, keep);
            check_used("blur_h", lines, w);
            for (int y = 3; y < 3 + lines; y++)
                blur_reference(src + y * w * 4, want + y * w * 4, w, 4, rh, keep ? 3 : 4);
            check("blur_h", got, want, size, w);

            fill(got, size);
            memcpy(want, got, size);
            int columns = simd_blur_v(src, got, w, H, rv, 1, w, keep);
            check_used("blur_v", columns, w);
            for (int x = 1; x < 1 + columns; x++)
                blur_reference(src + x * 4, want + x * 4, H, w * 4, rv, keep ? 3 : 4);
            check("blur_v", got, want, size, w);
        }
}

static void test_invert(int w)
{
    uint8_t got[BUF], want[BUF];
    for (int full = 0; full < 2; full++) {
        int min = full ? 0 : 16, max_luma = full ? 255 : 235, max_chroma = full ? 255 : 240;
        int luma = full ? 255 : 251;
        fill(got, BUF);
        memcpy(want, got, BUF);
        int done = simd_invert_yuv422(got, w * 2, luma, min, max_luma, max_chroma);
        check_used("invert", done, w);
        for (int i = 0; i < done; i += 2) {
            int y = luma - want[i], c = 256 - want[i + 1];
            want[i] = y < min ? min : y > max_luma ? max_luma : y;
            want[i + 1] = c < min ? min : c > max_chroma ? max_chroma : c;
        }
        check("invert", got, want, BUF, w);
    }
}

static void test_interp(void)
{
    enum { W = 9, H = 7 };
    uint8_t src[W * H * 4], got[4], want[4];
    int available = simd_interp_bilinear_available();
    check_used("interp", available, 64);
    if (!available)
        return;
    for (int i = 0; i < 200000; i++) {
        if (i % 1000 == 0)
            fill(src, sizeof(src));
        float x = (float) rand() / (float) RAND_MAX * (W - 1);
        float y = (float) rand() / (float) RAND_MAX * (H - 1);
        float o = i % 3 ? (float) rand() / (float) RAND_MAX : 1.0f;
        fill(got, 4);
        memcpy(want, got, 4);
        interpBL_b32(src, W, H, x, y, o, want, i & 1);
        simd_interpBL_b32(src, W, H, x, y, o, got, i & 1);
        check("interpBL_b32", got, want, 4, i);
    }
}

int main(void)
{
    mlt_pool_init();
    enabled = mlt_cpu_has_avx2();
    printf("AVX2 kernels %s\n", enabled ? "enabled" : "disabled");
    srand(1);
    for (int w = 1; w <= MAXW; w += w < 70 ? 1 : 13) {
        test_blur(w);
        test_invert(w);
    }
    test_interp();
    printf("%d failures\n", failures);
    return failures != 0;
}
