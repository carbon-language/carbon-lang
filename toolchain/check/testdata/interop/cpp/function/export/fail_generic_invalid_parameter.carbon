// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/fail_generic_invalid_parameter.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/fail_generic_invalid_parameter.carbon

import Cpp;

// CHECK:STDERR:        ╭─┤ fail_generic_invalid_parameter.carbon:[[@LINE+6]]:15
// CHECK:STDERR: ->     │ fn Invalid[T: Undeclared](_: T) {}
// CHECK:STDERR:        ·               ━━━━━┳━━━━
// CHECK:STDERR:        ·                    ┗━━┫ error: name `Undeclared` not found [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn Invalid[T: Undeclared](_: T) {}

inline Cpp '''
void Inspect() {
  // CHECK:STDERR:        ╭─┤ fail_generic_invalid_parameter.carbon:[[@LINE+7]]:11
  // CHECK:STDERR: ->     │   Carbon::Invalid(0);
  // CHECK:STDERR:        ·           ━━━┳━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: no member named 'Invalid' in namespace 'Carbon'
  // CHECK:STDERR:        ·                 ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::Invalid(0);
}
''';
