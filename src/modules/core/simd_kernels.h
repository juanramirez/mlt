/*
 * simd_kernels.h -- AVX2 kernels for the core module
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

#ifndef CORE_SIMD_KERNELS_H
#define CORE_SIMD_KERNELS_H

#include <stdint.h>

/*
 * Every kernel returns how much work it did, counting from the start. It returns 0 when
 * the CPU lacks the instructions or the arguments are unsupported; the caller must finish
 * the rest with the ordinary code. Results are bit-identical to the ordinary code.
 */

/* Box blur of 4 bytes per pixel images. keep_alpha leaves the 4th byte of dst untouched.
 * The horizontal pass returns lines done, the vertical pass returns columns done. */
int simd_blur_h(const uint8_t *src,
                uint8_t *dst,
                int width,
                int radius,
                int line_start,
                int line_end,
                int keep_alpha);
int simd_blur_v(const uint8_t *src,
                uint8_t *dst,
                int width,
                int height,
                int radius,
                int column_start,
                int column_end,
                int keep_alpha);

#endif
