// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import Core library "io";
import Cpp;

fn Increment(value: i32) -> i32 {
  return value + 1;
}

inline Cpp '''
int DoubleAfterIncrement(int value) {
  return 2 * Carbon::Increment(value);
}
''';

fn Run() {
  Core.Print(Cpp.DoubleAfterIncrement(20));
}
