// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/unformed.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/as/unsafe_as.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/as/unsafe_as.carbon

// --- fail_no_conversion.carbon

library "[[@TEST_NAME]]";

class A {};
class B {};

fn Convert(a: A) -> B {
  // CHECK:STDERR:        ╭─┤ fail_no_conversion.carbon:[[@LINE+8]]:12
  // CHECK:STDERR: ->     │   return a unsafe as B;
  // CHECK:STDERR:        ·          ┬ ━━━━━┳━━━━━
  // CHECK:STDERR:        ·          │      ┗━━┫ error: cannot convert expression to `B` with `unsafe as`
  // CHECK:STDERR:        ·          │         ┃        [ConversionFailureWithAs]
  // CHECK:STDERR:        ·          ╰───────────┤ expression has type `A` [AsOperandType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return a unsafe as B;
}

// --- fail_no_facet_conversion.carbon

library "[[@TEST_NAME]]";

interface I {}
class A {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_no_facet_conversion.carbon:[[@LINE+7]]:5
  // CHECK:STDERR: ->     │   A unsafe as I;
  // CHECK:STDERR:        ·     ━━━━━┳━━━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot convert type `A` into type implementing `I`
  // CHECK:STDERR:        ·             ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  A unsafe as I;
}
