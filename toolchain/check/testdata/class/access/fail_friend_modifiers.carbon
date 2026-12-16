// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/access/fail_friend_modifiers.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/access/fail_friend_modifiers.carbon

// --- fail_private_friend.carbon
library "[[@TEST_NAME]]";

class Friend;

class C {
  // CHECK:STDERR:        ╭─┤ fail_private_friend.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   private friend Friend;
  // CHECK:STDERR:        ·   ━━━┳━━━
  // CHECK:STDERR:        ·      ┗━━┫ error: `private` not allowed on `friend` declaration
  // CHECK:STDERR:        ·         ┃        [ModifierNotAllowedOnDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  private friend Friend;
}
