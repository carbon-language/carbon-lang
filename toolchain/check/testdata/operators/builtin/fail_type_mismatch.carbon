// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/bool.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_type_mismatch.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_type_mismatch.carbon

fn Main() {
  // CHECK:STDERR:        ╭─┤ fail_type_mismatch.carbon:[[@LINE+8]]:24
  // CHECK:STDERR: ->     │   var unused x: bool = not 12;
  // CHECK:STDERR:        ·                        ┳━━━━━
  // CHECK:STDERR:        ·                        ┗━━┫ error: cannot implicitly convert expression of type
  // CHECK:STDERR:        ·                           ┃        `Core.IntLiteral` to `bool`
  // CHECK:STDERR:        ·                           ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused x: bool = not 12;
}
