// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/bool.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/operators/builtin/fail_and_or_partial_constant.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/operators/builtin/fail_and_or_partial_constant.carbon

// --- fail_non_constant_result.carbon

package FailNonConstantResult;

fn PartialConstant(x: bool) {
  // CHECK:STDERR:        ╭─┤ fail_non_constant_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused a: if true and x then bool else ();
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                                   ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: if true and x then bool else ();
  // CHECK:STDERR:        ╭─┤ fail_non_constant_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused b: if false or x then bool else ();
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                                   ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused b: if false or x then bool else ();
}

// --- fail_despite_known_result.carbon

package FailDespiteKnownResult;

fn KnownValueButNonConstantCondition(x: bool) {
  // We choose not to give these cases constant values, even though we could,
  // because they notionally involve evaluating a non-constant condition.
  // CHECK:STDERR:        ╭─┤ fail_despite_known_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused c: if x and false then bool else ();
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                 ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                                    ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused c: if x and false then bool else ();
  // CHECK:STDERR:        ╭─┤ fail_despite_known_result.carbon:[[@LINE+7]]:17
  // CHECK:STDERR: ->     │   var unused d: if x or true then bool else ();
  // CHECK:STDERR:        ·                 ━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                ┗━━┫ error: cannot evaluate type expression
  // CHECK:STDERR:        ·                                   ┃        [TypeExprEvaluationFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused d: if x or true then bool else ();
}
