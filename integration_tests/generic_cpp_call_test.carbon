// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import library "GenericCppCall";

fn Run() -> i32 {
  if (IncrementAndAdd(10) != 11) { return 1; }
  if (IncrementAndAdd(20) != 22) { return 2; }
  // Both specializations must update the same C++ object as ReadCount.
  return if ReadCount() == 2 then 0 else 3;
}
