// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/patterns/expression.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/patterns/expression.carbon

// --- fail_todo_let.carbon

library "[[@TEST_NAME]]";

// TODO: We should reject this for using a refutable pattern in an irrefutable pattern context.
let a: () = ();
// CHECK:STDERR:        ╭─┤ fail_todo_let.carbon:[[@LINE+6]]:5
// CHECK:STDERR: ->     │ let a = ();
// CHECK:STDERR:        ·     ┳
// CHECK:STDERR:        ·     ┗━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let a = ();

// --- fail_todo_in_tuple.carbon

library "[[@TEST_NAME]]";

// TODO: We should reject this for using a refutable pattern in an irrefutable pattern context.
let a: () = ();
// CHECK:STDERR:        ╭─┤ fail_todo_in_tuple.carbon:[[@LINE+8]]:20
// CHECK:STDERR: ->     │ let (unused b: (), a, unused c: ()) = ((), (), ());
// CHECK:STDERR:        ·     ───────────────┳───────────────
// CHECK:STDERR:        ·                    ┗━━┫ error: semantics TODO: `expression pattern`
// CHECK:STDERR:        ·                    │  ┃        [SemanticsTodo]
// CHECK:STDERR:        ·                    ╰────┤ initializing this pattern [InPatternInit]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let (unused b: (), a, unused c: ()) = ((), (), ());

// --- fail_todo_in_function_param.carbon

library "[[@TEST_NAME]]";

// TODO: We should reject this for using a refutable pattern in an irrefutable pattern context.
let a: () = ();
// CHECK:STDERR:        ╭─┤ fail_todo_in_function_param.carbon:[[@LINE+6]]:6
// CHECK:STDERR: ->     │ fn F(a) {}
// CHECK:STDERR:        ·      ┳
// CHECK:STDERR:        ·      ┗━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(a) {}

// --- fail_todo_parens.carbon

library "[[@TEST_NAME]]";

let a: () = ();
// TODO: Replace this with a valid expression pattern once we support refutable
// pattern contexts.
// Note that this is a parenthesized zero-tuple expression pattern, not a
// one-tuple pattern containing a zero-tuple.
// CHECK:STDERR:        ╭─┤ fail_todo_parens.carbon:[[@LINE+6]]:6
// CHECK:STDERR: ->     │ let (a) = ();
// CHECK:STDERR:        ·      ┳
// CHECK:STDERR:        ·      ┗━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let (a) = ();

// --- fail_todo_var.carbon

library "[[@TEST_NAME]]";

let a: () = ();

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_var.carbon:[[@LINE+7]]:7
  // CHECK:STDERR: ->     │   var a = ();
  // CHECK:STDERR:        ·   ──┬─┳
  // CHECK:STDERR:        ·     │ ┗━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
  // CHECK:STDERR:        ·     ╰──────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var a = ();
}

// --- fail_todo_var_in_tuple.carbon

library "[[@TEST_NAME]]";

let a: () = ();

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_var_in_tuple.carbon:[[@LINE+7]]:8
  // CHECK:STDERR: ->     │   var (a, unused b: ()) = ((), ());
  // CHECK:STDERR:        ·   ─────┳────┬──────────
  // CHECK:STDERR:        ·        ┗━━━━━━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
  // CHECK:STDERR:        ·             ╰────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var (a, unused b: ()) = ((), ());
}

// --- fail_todo_control_flow.carbon

library "[[@TEST_NAME]]";

fn F() {
  // TODO: Replace this with a valid expression pattern once we support refutable
  // pattern contexts.
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_control_flow.carbon:[[@LINE+18]]:8
  // CHECK:STDERR: ->     │   let (if true then true else false, true and true) = (true, true);
  // CHECK:STDERR:        ·       ─━━━━━━━━━━━━━━┳━━━━━━┯━━━━━━────────────────
  // CHECK:STDERR:        ·                      ┗━━━━━━━━━┫ error: semantics TODO: `expression pattern`
  // CHECK:STDERR:        ·                             │  ┃        [SemanticsTodo]
  // CHECK:STDERR:        ·                             ╰────┤ initializing this pattern [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_control_flow.carbon:[[@LINE+10]]:38
  // CHECK:STDERR: ->     │   let (if true then true else false, true and true) = (true, true);
  // CHECK:STDERR:        ·       ──────────────────────┬────────┳━━━━━━━━━━━━─
  // CHECK:STDERR:        ·                             │        ┗━━┫ error: semantics TODO:
  // CHECK:STDERR:        ·                             │           ┃        `expression pattern`
  // CHECK:STDERR:        ·                             │           ┃        [SemanticsTodo]
  // CHECK:STDERR:        ·                             ╰─────────────┤ initializing this pattern
  // CHECK:STDERR:        ·                                           │ [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let (if true then true else false, true and true) = (true, true);
  //@dump-sem-ir-end
}

// --- fail_todo_unused.carbon

library "[[@TEST_NAME]]";

let a: () = ();
// CHECK:STDERR:        ╭─┤ fail_todo_unused.carbon:[[@LINE+13]]:5
// CHECK:STDERR: ->     │ let unused a = ();
// CHECK:STDERR:        ·     ━━━━┳━━━
// CHECK:STDERR:        ·         ┗━━┫ warning: `unused` modifier on pattern without bindings
// CHECK:STDERR:        ·            ┃          [UnusedPatternNoBindings]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_todo_unused.carbon:[[@LINE+6]]:12
// CHECK:STDERR: ->     │ let unused a = ();
// CHECK:STDERR:        ·            ┳
// CHECK:STDERR:        ·            ┗━━┫ error: semantics TODO: `expression pattern` [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let unused a = ();

// CHECK:STDOUT: --- fail_todo_control_flow.carbon = $fail_todo_control_flow
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %true: bool = bool_literal true [concrete]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete]
// CHECK:STDOUT:   %pattern_type.831: type = pattern_type bool [concrete]
// CHECK:STDOUT:   %tuple.type: type = tuple_type (bool, bool) [concrete]
// CHECK:STDOUT:   %pattern_type.860: type = pattern_type %tuple.type [concrete]
// CHECK:STDOUT:   %.566: %pattern_type.860 = tuple_pattern (@F.%expr_patt.loc26_26, @F.%expr_patt.loc26_43) [concrete]
// CHECK:STDOUT:   %tuple: %tuple.type = tuple_value (%true, %true) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %true.loc26_56: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:   %true.loc26_62: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:   %.loc26_66: %tuple.type = tuple_literal (%true.loc26_56, %true.loc26_62) [concrete = constants.%tuple]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %expr_patt.loc26_26: %pattern_type.831 = expr_pattern %.loc26_8 [concrete] in {
// CHECK:STDOUT:       %true.loc26_11: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:       if %true.loc26_11 br !if.expr.then else br !if.expr.else
// CHECK:STDOUT:
// CHECK:STDOUT:     !if.expr.then:
// CHECK:STDOUT:       %true.loc26_21: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:       br !if.expr.result(%true.loc26_21)
// CHECK:STDOUT:
// CHECK:STDOUT:     !if.expr.else:
// CHECK:STDOUT:       %false.loc26_31: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:       br !if.expr.result(%false.loc26_31)
// CHECK:STDOUT:
// CHECK:STDOUT:     !if.expr.result:
// CHECK:STDOUT:       %.loc26_8: bool = block_arg !if.expr.result [concrete = constants.%true]
// CHECK:STDOUT:       <elided>
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %expr_patt.loc26_43: %pattern_type.831 = expr_pattern %.loc26_43 [concrete] in {
// CHECK:STDOUT:       %true.loc26_38: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:       %false.loc26_43: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:       if %true.loc26_38 br !and.rhs else br !.loc26(%false.loc26_43)
// CHECK:STDOUT:
// CHECK:STDOUT:     !and.rhs:
// CHECK:STDOUT:       %true.loc26_47: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:       br !.loc26(%true.loc26_47)
// CHECK:STDOUT:
// CHECK:STDOUT:     !.loc26:
// CHECK:STDOUT:       %.loc26_43: bool = block_arg !.loc26 [concrete = constants.%true]
// CHECK:STDOUT:       <elided>
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc26_51: %pattern_type.860 = tuple_pattern (%expr_patt.loc26_26, %expr_patt.loc26_43) [concrete = constants.%.566]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
