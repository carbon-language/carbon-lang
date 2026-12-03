// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
// EXTRA-ARGS: --clang-arg=-Wlifetime-safety-return-stack-addr
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/class/export/return.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/class/export/return.carbon

// --- return_move_constructor.carbon
library "[[@TEST_NAME]]";
import Cpp;

class C {};

// CHECK:STDERR:        ╭─┤ wip.carbon:[[@LINE+9]]:16
// CHECK:STDERR: ->     │ fn Make() -> C {
// CHECK:STDERR:        ·                ┳
// CHECK:STDERR:        ·                ┗━━┫ warning: stack memory associated with local variable
// CHECK:STDERR:        ·                │  ┃          'return_storage' is returned
// CHECK:STDERR:        ·                │  ┃          [CppInteropParseWarning]
// CHECK:STDERR:        ·                ╰────┤ returned here [CppInteropParseNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn Make() -> C {
    return {};
}

inline Cpp '''
void F() {
  Carbon::Make();
}
''';
