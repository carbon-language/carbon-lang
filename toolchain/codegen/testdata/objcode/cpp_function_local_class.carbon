// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// EXTRA-ARGS: --output-last-input-only --target=x86_64-unknown-linux-gnu --output=%t
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/codegen/testdata/objcode/cpp_function_local_class.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/codegen/testdata/objcode/cpp_function_local_class.carbon

import Cpp;

inline Cpp '''
template <typename T> T Identity(T x) { return x; }
template <typename T> int Read(T x) { return x.value; }
''';

fn OneField() -> i32 {
  class Local {
    var value: i32;
  }
  var x: Local = {.value = 42};
  return Cpp.Read(Cpp.Identity(x));
}

// A separate C++ type despite having the same Carbon name.
fn TwoFields() -> i32 {
  class Local {
    var padding: i32;
    var value: i32;
  }
  var x: Local = {.padding = 0, .value = 17};
  return Cpp.Read(x);
}

fn Nested() -> i32 {
  class Local {
    class Nested {
      var value: i32;
    }
  }
  return Cpp.Read({.value = 9} as Local.Nested);
}
