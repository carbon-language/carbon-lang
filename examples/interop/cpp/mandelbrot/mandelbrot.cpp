// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>

std::int64_t MandelbrotRows(int width, int height, int cap, int first_row,
                            int end_row) {
  constexpr int scale = 4096;
  std::int64_t checksum = 0;
  for (int row = first_row; row < end_row; ++row) {
    const int y = -4608 + (row * 9216) / (height - 1);
    for (int column = 0; column < width; ++column) {
      const int x = -8192 + (column * 12288) / (width - 1);
      int zx = 0;
      int zy = 0;
      int iterations = 0;
      while (iterations < cap && zx * zx + zy * zy <= 4 * scale * scale) {
        const int next_x = (zx * zx - zy * zy) / scale + x;
        const int next_y = (2 * zx * zy) / scale + y;
        zx = next_x;
        zy = next_y;
        ++iterations;
      }
      const int position_weight = (column + 1) * (row % 17 + 1) + 1;
      checksum += static_cast<std::int64_t>(iterations) * position_weight;
    }
  }
  return checksum;
}
