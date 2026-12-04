// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

library "GenericCppCall";

import Cpp inline '''
static int count = 0;
template <typename T>
static T IncrementAndAdd(T value, int amount = 1) {
  count += amount;
  return count + value;
}
static int ReadCount() { return count; }
int Optional(int n = 0);
''';

// Using the C++ template's default argument requires a thunk.
fn IncrementAndAdd(generic n: i32) -> i32 { return Cpp.IncrementAndAdd(n); }

fn ReadCount() -> i32 { return Cpp.ReadCount(); }

// Merely defining this generic must not require a definition of Optional.
fn Uninstantiated[T: type](unused x: T) -> i32 { return Cpp.Optional(); }
