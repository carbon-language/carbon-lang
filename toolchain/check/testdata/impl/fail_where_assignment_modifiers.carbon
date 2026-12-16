// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/fail_where_assignment_modifiers.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/fail_where_assignment_modifiers.carbon

// --- fail_extend_where.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

class C {}

impl () as Z {
  // CHECK:STDERR:        ╭─┤ fail_extend_where.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   extend where Z1 = C;
  // CHECK:STDERR:        ·   ━━━┳━━
  // CHECK:STDERR:        ·      ┗━━┫ error: `extend` not allowed on `where` declaration
  // CHECK:STDERR:        ·         ┃        [ModifierNotAllowedOnDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  extend where Z1 = C;
}
