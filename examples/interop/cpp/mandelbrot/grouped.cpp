// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdint>

namespace {
constexpr int Lanes = MANDELBROT_PIXELS_PER_GROUP;
constexpr int Scale = 4096;
constexpr int Limit = 4 * Scale * Scale;

int FinishPixel(int x, int y, int cap, int zx, int zy, int count) {
  while (count < cap && zx * zx + zy * zy <= Limit) {
    const int next_x = (zx * zx - zy * zy) / Scale + x;
    const int next_y = (2 * zx * zy) / Scale + y;
    zx = next_x;
    zy = next_y;
    ++count;
  }
  return count;
}
}  // namespace

std::int64_t MandelbrotRows(int width, int height, int cap, int first_row,
                            int end_row) {
  std::int64_t checksum = 0;
  for (int row = first_row; row < end_row; ++row) {
    const int y = -4608 + (row * 9216) / (height - 1);
    int column = 0;
    for (; column <= width - Lanes; column += Lanes) {
      std::array<int, Lanes> x{}, zx{}, zy{};
      for (int lane = 0; lane < Lanes; ++lane) {
        x[lane] = -8192 + ((column + lane) * 12288) / (width - 1);
      }
      int count = 0;
      while (count < cap) {
        std::array<int, Lanes> xx, yy;
        int headroom = 0;
        for (int lane = 0; lane < Lanes; ++lane) {
          xx[lane] = zx[lane] * zx[lane];
          yy[lane] = zy[lane] * zy[lane];
          headroom |= Limit - (xx[lane] + yy[lane]);
        }
        // A negative term sets the sign bit if any pixel has escaped.
        if (headroom < 0) {
          break;
        }
        for (int lane = 0; lane < Lanes; ++lane) {
          const int next_y = (2 * zx[lane] * zy[lane]) / Scale + y;
          zx[lane] = (xx[lane] - yy[lane]) / Scale + x[lane];
          zy[lane] = next_y;
        }
        ++count;
      }
      for (int lane = 0; lane < Lanes; ++lane) {
        const int col = column + lane;
        const int iterations =
            FinishPixel(x[lane], y, cap, zx[lane], zy[lane], count);
        const int weight = (col + 1) * (row % 17 + 1) + 1;

        checksum += static_cast<std::int64_t>(iterations) * weight;
      }
    }
    for (; column < width; ++column) {
      const int x = -8192 + (column * 12288) / (width - 1);
      const int iterations = FinishPixel(x, y, cap, 0, 0, 0);
      const int col = column;
      const int weight = (col + 1) * (row % 17 + 1) + 1;

      checksum += static_cast<std::int64_t>(iterations) * weight;
    }
  }
  return checksum;
}
