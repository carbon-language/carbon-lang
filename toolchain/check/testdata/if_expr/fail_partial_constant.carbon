// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/if_expr/fail_partial_constant.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/if_expr/fail_partial_constant.carbon

// --- fail_non_constant_condition.carbon

package NonConstantCondition;

fn ConditionIsNonConstant(b: bool) {
  // We choose to not accept this even if both arms evaluate to the same
  // constant value, because it notionally involves evaluating a non-constant
  // condition.
  // CHECK:STDERR:        ╭─┤ fail_non_constant_condition.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused v: if b then i32 else i32 = 1;
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·                            ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                               ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused v: if b then i32 else i32 = 1;
}

// --- fail_non_constant_result.carbon

package NonConstantResult;

fn ChosenBranchIsNonConstant(t: type) {
  // CHECK:STDERR:        ╭─┤ fail_non_constant_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused v: if true then t else i32 = 1;
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━┳━━━━━━━━━━━
  // CHECK:STDERR:        ·                            ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                               ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused v: if true then t else i32 = 1;
  // CHECK:STDERR:        ╭─┤ fail_non_constant_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused w: if false then i32 else t = 1;
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━━┳━━━━━━━━━━━
  // CHECK:STDERR:        ·                             ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                                ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused w: if false then i32 else t = 1;
}
