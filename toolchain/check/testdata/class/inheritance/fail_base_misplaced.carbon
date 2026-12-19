// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/inheritance/fail_base_misplaced.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/inheritance/fail_base_misplaced.carbon

base class B {}

// CHECK:STDERR:        ╭─┤ fail_base_misplaced.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ extend base: B;
// CHECK:STDERR:        · ━━━━━━━┳━━━━━━━
// CHECK:STDERR:        ·        ┗━━┫ error: `base` declaration outside class
// CHECK:STDERR:        ·           ┃        [ClassSpecificDeclOutsideClass]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
extend base: B;

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_base_misplaced.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │ fn F() {
  // CHECK:STDERR:        ·    ┬
  // CHECK:STDERR:        ·    ╰──┤ appears in this definition [EnclosingScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   extend base: B;
  // CHECK:STDERR:        ·   ━━━━━━━┳━━━━━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: `base` declaration outside class
  // CHECK:STDERR:        ·             ┃        [ClassSpecificDeclOutsideClass]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  extend base: B;
}

class C {
  fn F() {
    // CHECK:STDERR:        ╭─┤ fail_base_misplaced.carbon:[[@LINE+11]]:5
    // CHECK:STDERR:        │   fn F() {
    // CHECK:STDERR:        ·      ┬
    // CHECK:STDERR:        ·      ╰──┤ appears in this definition [EnclosingScope]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR: ->     │     extend base: B;
    // CHECK:STDERR:        ·     ━━━━━━━┳━━━━━━━
    // CHECK:STDERR:        ·            ┗━━┫ error: `base` declaration outside class
    // CHECK:STDERR:        ·               ┃        [ClassSpecificDeclOutsideClass]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    extend base: B;
  }
}

fn G() {
  if (true) {
    // CHECK:STDERR:        ╭─┤ fail_base_misplaced.carbon:[[@LINE+11]]:5
    // CHECK:STDERR:        │ fn G() {
    // CHECK:STDERR:        ·    ┬
    // CHECK:STDERR:        ·    ╰──┤ appears in this definition [EnclosingScope]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR: ->     │     extend base: B;
    // CHECK:STDERR:        ·     ━━━━━━━┳━━━━━━━
    // CHECK:STDERR:        ·            ┗━━┫ error: `base` declaration outside class
    // CHECK:STDERR:        ·               ┃        [ClassSpecificDeclOutsideClass]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    extend base: B;
  }
}
