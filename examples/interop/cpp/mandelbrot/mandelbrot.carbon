// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import Cpp library "suite.h";

fn MandelbrotRows(width: i32, height: i32, cap: i32, first_row: i32,
                  end_row: i32) -> i64 {
  let scale: i32 = 4096;
  var checksum: i64 = 0;
  var row: i32 = first_row;
  while (row < end_row) {
    let y: i32 = -4608 + (row * 9216) / (height - 1);
    var column: i32 = 0;
    while (column < width) {
      let x: i32 = -8192 + (column * 12288) / (width - 1);
      var zx: i32 = 0;
      var zy: i32 = 0;
      var iterations: i32 = 0;
      while (iterations < cap and zx * zx + zy * zy <= 4 * scale * scale) {
        let next_x: i32 = (zx * zx - zy * zy) / scale + x;
        let next_y: i32 = (2 * zx * zy) / scale + y;
        zx = next_x;
        zy = next_y;
        iterations += 1;
      }
      let position_weight: i32 = (column + 1) * ((row % 17) + 1) + 1;
      checksum += (iterations as i64) * (position_weight as i64);
      column += 1;
    }
    row += 1;
  }
  return checksum;
}

inline Cpp '''
int RunCarbonSuite() { return RunSuite(&Carbon::MandelbrotRows); }
''';

fn Run() -> i32 {
  return Cpp.RunCarbonSuite();
}
