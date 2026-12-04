// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/facet_assoc_const.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/facet_assoc_const.carbon

// --- success.carbon
library "[[@TEST_NAME]]";

interface I { let T: type; }

fn F(unused generic T: I where .T = {}) {}

// --- success_associated.carbon
library "[[@TEST_NAME]]";

interface I { let T: type; let U: type; }

fn F(unused generic T: I where .T = .U) {}

// --- rewrite_same_as_named_constraint.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N { extend require impls L where .W = {}; }

fn F(unused generic T: N where .W = {}) {}

// --- rewrite_same_in_two_named_constraints.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N { extend require impls L where .W = {}; }
constraint M { extend require impls L where .W = {}; }

fn F(unused generic T: N & M) {}

// --- fail_todo_rewrite_into_interface_named_twice.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N { extend require impls L where .W = {}; }

// TODO: L is named in the facet type and in the named constraint, which
// makes it incorrectly ambiguous.
// CHECK:STDERR:        ╭─┤ fail_todo_rewrite_into_interface_named_twice.carbon:[[@LINE+8]]:36
// CHECK:STDERR: ->     │ fn F(unused generic T: L & N where .W = {}) {}
// CHECK:STDERR:        ·                                    ┳━
// CHECK:STDERR:        ·                                    ┗━━┫ error: ambiguous use of name `W` found
// CHECK:STDERR:        ·                                       ┃        in multiple extended scopes
// CHECK:STDERR:        ·                                       ┃        [NameAmbiguousDueToExtend]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L & N where .W = {}) {}

// --- fail_two_different.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = {} and .W = ()) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                           ┃        different values `{}` and `()`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = {} and .W = ()) {}

// --- fail_two_different_first_associated.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; let X: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_first_associated.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = .X and .W = ()) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                           ┃        different values `()` and `.(L.X)`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = .X and .W = ()) {}

// --- fail_two_different_second_associated.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; let X: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_second_associated.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = () and .W = .X) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                           ┃        different values `()` and `.(L.X)`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = () and .W = .X) {}

// --- fail_two_different_first_bad.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_first_bad.carbon:[[@LINE+7]]:37
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = BAD5 and .W = ()) {}
// CHECK:STDERR:        ·                                     ━━┳━
// CHECK:STDERR:        ·                                       ┗━━┫ error: name `BAD5` not found
// CHECK:STDERR:        ·                                          ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = BAD5 and .W = ()) {}

// --- fail_two_different_second_bad.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_second_bad.carbon:[[@LINE+8]]:49
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = {} and .W = BAD6) {}
// CHECK:STDERR:        ·                                                 ┳━━━
// CHECK:STDERR:        ·                                                 ┗━━┫ error: name `BAD6` not
// CHECK:STDERR:        ·                                                    ┃        found
// CHECK:STDERR:        ·                                                    ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = {} and .W = BAD6) {}

// --- fail_two_different_both_bad.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_both_bad.carbon:[[@LINE+15]]:37
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = BAD7 and .W = BAD8) {}
// CHECK:STDERR:        ·                                     ━━┳━
// CHECK:STDERR:        ·                                       ┗━━┫ error: name `BAD7` not found
// CHECK:STDERR:        ·                                          ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_two_different_both_bad.carbon:[[@LINE+8]]:51
// CHECK:STDERR: ->     │ fn F(unused generic T: L where .W = BAD7 and .W = BAD8) {}
// CHECK:STDERR:        ·                                                   ┳━━━
// CHECK:STDERR:        ·                                                   ┗━━┫ error: name `BAD8` not
// CHECK:STDERR:        ·                                                      ┃        found
// CHECK:STDERR:        ·                                                      ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: L where .W = BAD7 and .W = BAD8) {}

// --- fail_two_different_combined_from_bitand.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_two_different_combined_from_bitand.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: (L where .W = {}) & (L where .W = ())) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                           ┃        different values `{}` and `()`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: (L where .W = {}) & (L where .W = ())) {}

// --- todo_fail_two_different_from_named_constraint.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N { extend require impls L where .W = {}; }

// TODO: .W has been given two different values, which should be diagnosed.
fn F(generic T: N where .W = ()) -> T.W {
  return ();
}

// --- todo_fail_two_different_in_two_named_constraints.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N { extend require impls L where .W = {}; }
constraint M { extend require impls L where .W = (); }

// TODO: .W has been given two different values, which should be diagnosed.
fn F(generic _: N & M) {}

// --- todo_fail_different_from_named_constraint_symbolic_in_facet_type.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .W = {};
}

// TODO: .W has been given two different values, which should be diagnosed.
fn F(unused generic T: N where .W = .X) {}

// --- todo_fail_different_from_named_constraint_symbolic_in_named_constraint.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .W = .X;
}

// TODO: .W has been given two different values, which should be diagnosed.
fn F(unused generic T: N where .W = {}) {}

// --- todo_fail_different_indirect_conflict_with_value_from_named_constraint_indirect_constraint_last.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .X = {};
}

// TODO: .X has been given two different values, which should be diagnosed.
fn F(unused generic T: N where .W = () and .X = .W) {}

// --- todo_fail_different_indirect_conflict_with_value_in_two_named_constraints_indirect_constraint_last.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .X = {};
}
constraint M {
  extend require impls L where .W = () and .X = .W;
}

// TODO: .X has been given two different values, which should be diagnosed.
fn F(unused generic T: N & M) {}

// --- todo_fail_different_indirect_conflict_with_value_from_named_constraint_indirect_constraint_first.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .X = {};
}

// TODO: .X has been given two different values, which should be diagnosed.
fn F(unused generic T: N where .X = .W and .W = ()) {}

// --- todo_fail_different_indirect_conflict_with_value_in_two_named_constraints_indirect_constraint_first.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .X = {};
}
constraint M {
  extend require impls L where .X = .W and .W = ();
}

// TODO: .X has been given two different values, which should be diagnosed.
fn F(unused generic T: N & M) {}

// --- fail_different_assigned_value_from_named_constraint.carbon
library "[[@TEST_NAME]]";

interface L {
  let W: type;
  let X: type;
}

constraint N {
  extend require impls L where .X = {};
}

// CHECK:STDERR:        ╭─┤ fail_different_assigned_value_from_named_constraint.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: N where .W = () and .W = .X) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                           ┃        different values `{}` and `()`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: N where .W = () and .W = .X) {}

// --- fail_different_assigned_error_after_named_constraint_concrete.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

constraint N {
  extend require impls L where .W = {};
}

// CHECK:STDERR:        ╭─┤ fail_different_assigned_error_after_named_constraint_concrete.carbon:[[@LINE+7]]:37
// CHECK:STDERR: ->     │ fn F(unused generic T: N where .W = Z) {}
// CHECK:STDERR:        ·                                     ┳
// CHECK:STDERR:        ·                                     ┗━━┫ error: name `Z` not found
// CHECK:STDERR:        ·                                        ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: N where .W = Z) {}

// --- fail_different_assigned_error_after_named_constraint_symbolic.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; let X: type; }

constraint N {
  extend require impls L where .W = .X;
}

// CHECK:STDERR:        ╭─┤ fail_different_assigned_error_after_named_constraint_symbolic.carbon:[[@LINE+7]]:37
// CHECK:STDERR: ->     │ fn F(unused generic T: N where .W = Z) {}
// CHECK:STDERR:        ·                                     ┳
// CHECK:STDERR:        ·                                     ┗━━┫ error: name `Z` not found
// CHECK:STDERR:        ·                                        ┃        [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: N where .W = Z) {}

// --- two_different_combined_from_impl_and_facet.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
impl forall [T: M] T as L where .W = () {}

fn F(unused generic T: M & (L where .W = {})) {}

class C;
impl C as L where .W = {} {}
impl C as M {}

fn G() {
  F(C);
}

// --- fail_two_different_combined_from_final_impl_and_facet.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

interface M {}
final impl forall [T: M] T as L where .W = () {}

fn G(generic T: M & L, a: T.W) -> () { return a; }

fn H(generic T: L where .W = {}, a: T.W) -> {} { return a; }

fn F(generic T: M & (L where .W = {}), a: T.W) {
  // One of `b` or `c` must fail, because `T.W` is either found to be `()` from
  // the impl or `{}` from the facet type of T.

  let unused b: () = G(T, a);
  // TODO: This diagnostic sucks. Can we make the facet type's value take
  // precidence over final, since that's what is written in the code and more
  // likely to show up in diagnostics? Or should we diagnose `T` as being
  // invalid directly, where we can see both `.W` values and print them?
  //
  // CHECK:STDERR:        ╭─┤ fail_two_different_combined_from_final_impl_and_facet.carbon:[[@LINE+14]]:22
  // CHECK:STDERR:        │ fn H(generic T: L where .W = {}, a: T.W) -> {} { return a; }
  // CHECK:STDERR:        ·              ─────────┬────────
  // CHECK:STDERR:        ·                       ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                          │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let unused c: {} = H(T, a);
  // CHECK:STDERR:        ·                      ┳━━━━━━
  // CHECK:STDERR:        ·                      ┗━━┫ error: cannot convert type `T` that implements
  // CHECK:STDERR:        ·                         ┃        `L & M where .(L.W) = {}` into type
  // CHECK:STDERR:        ·                         ┃        implementing `L where .(L.W) = {}`
  // CHECK:STDERR:        ·                         ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let unused c: {} = H(T, a);
}

// --- fail_many_different.carbon
library "[[@TEST_NAME]]";

interface L { let W: type; }

// CHECK:STDERR:        ╭─┤ fail_many_different.carbon:[[@LINE+9]]:24
// CHECK:STDERR: ->     │ ...unused generic T: L where .W = ((), (), ()) and .W = ({}, (), ()) and .W =...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: associated constant `.(L.W)` given two
// CHECK:STDERR:        ·                         ┃        different values `((), (), ())` and
// CHECK:STDERR:        ·                         ┃        `({}, (), ())`
// CHECK:STDERR:        ·                         ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(unused generic T: L where .W = ((), (), ()) and .W = ({}, (), ()) and .W = ({}, {}, ()) and .W = ({}, (), {})) {}

// --- fail_different_with_different_self_type.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; }
interface Y {}
// The type of `.Self` in the `.Z1` access is different in each case, but
// that should not matter.
// CHECK:STDERR:        ╭─┤ fail_different_with_different_self_type.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic T: (Z where .Z1 = ()) & (Z & Y where .Z1 = {}));
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: associated constant `.(Z.Z1)` given two different
// CHECK:STDERR:        ·                    ┃        values `()` and `{}`
// CHECK:STDERR:        ·                    ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: (Z where .Z1 = ()) & (Z & Y where .Z1 = {}));

// --- fail_cycle_different_self_type.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; let Z2: type; }
interface Y {}
// The type of `.Self` in the `.Z1` and `.Z2` accesses is different in each
// case, but that should not matter.
// CHECK:STDERR:        ╭─┤ fail_cycle_different_self_type.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic T: (Z where .Z1 = .Z2) & (Z & Y where .Z2 = .Z1));
// CHECK:STDERR:        ·                 ━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(Z.Z1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: (Z where .Z1 = .Z2) & (Z & Y where .Z2 = .Z1));

// --- rewrite_uses_second_facet.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; }

fn F(generic T: M where .X = (), generic U: M where .Y = T.X) -> U.Y {
  return ();
}

// --- fail_rewrite_conflicts_with_second_facet.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; }

// CHECK:STDERR:        ╭─┤ fail_rewrite_conflicts_with_second_facet.carbon:[[@LINE+10]]:52
// CHECK:STDERR: ->     │ ...ric T: M where .X = (), unused generic U: M where .Y = T.X and .Y = .X) {}
// CHECK:STDERR:        ·                                              ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                              ┗━━┫ error: associated constant
// CHECK:STDERR:        ·                                                 ┃        `.(M.Y)` given two
// CHECK:STDERR:        ·                                                 ┃        different values `()`
// CHECK:STDERR:        ·                                                 ┃        and `.(M.X)`
// CHECK:STDERR:        ·                                                 ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: M where .X = (), unused generic U: M where .Y = T.X and .Y = .X) {}

// --- repeated.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; }

fn F(unused generic T: M where .X = {} and .X = {}) {}

fn G(generic T: M where .X = {}) {
  F(T);
}

// --- repeated_associated.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; }

fn F(unused generic T: M where .X = .Y and .X = .Y) {}

fn G(generic T: M where .X = () and .Y = ()) {
  F(T);
}

// --- repeated_concrete_value_and_associated.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; }

fn F1(unused generic T: M where .X = () and .Y = .X and .X = .Y) {}

fn F2(unused generic T: M where .X = () and .X = .X) {}

fn G(generic T: M where .X = () and .Y = ()) {
  F1(T);
  F2(T);
}

// --- repeated_with_bitand.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; }

fn F1(generic T: (M where .X = .Y) & (M where .X = .Y and .Y = ())) -> T.X {
  return ();
}

fn F2(generic T: (M where .X = .Y and .Y = ()) & (M where .X = .Y)) -> T.X {
  return ();
}

// --- fail_repeated_and_different.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; }

// CHECK:STDERR:        ╭─┤ fail_repeated_and_different.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: M where .X = {} and .X = () and .X = {}) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(M.X)` given two
// CHECK:STDERR:        ·                           ┃        different values `{}` and `()`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: M where .X = {} and .X = () and .X = {}) {}

// --- fail_cycle_single.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; }

// This fails because it resolves to `.X = .X` which is cyclical.
//
// CHECK:STDERR:        ╭─┤ fail_cycle_single.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: M where .X = .X) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(M.X)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: M where .X = .X) {}

// Even though `.X = ()` is specified, the rewrites are resolved left to right
// and a cycle `.X = .X` is found first.
//
// CHECK:STDERR:        ╭─┤ fail_cycle_single.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn G(unused generic T: M where .X = .X and .X = ()) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(M.X)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(unused generic T: M where .X = .X and .X = ()) {}

// --- fail_cycle.carbon
library "[[@TEST_NAME]]";

interface M { let X: type; let Y: type; let Z: type; }

// This fails because it resolves to `.X = .X` which is cyclical.
// The value of .X and .Y becomes <error> but .Z is still valid.
//
//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_cycle.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: M where .X = .Y and .Y = .X and .Z = ()) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(M.X)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: M where .X = .Y and .Y = .X and .Z = ()) {}
//@dump-sem-ir-end

// --- fail_cycle_between_interfaces.carbon
library "[[@TEST_NAME]]";

interface I {
  let X1: type;
  let X2: type;
}
interface J {
  let X3: type;
}

// This fails because it resolves to `.X1 = .X1` which is cyclical.
//
// CHECK:STDERR:        ╭─┤ fail_cycle_between_interfaces.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn G(unused generic T: I & J where .X1 = .X3 and .X2 = .X1 and .X3 = .X2) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(I.X1)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(unused generic T: I & J where .X1 = .X3 and .X2 = .X1 and .X3 = .X2) {}

// --- fail_indirect_cycle.carbon
library "[[@TEST_NAME]]";

interface I {
  let X1: type;
  let X2: type;
}

// This fails because it resolves to `.X1 = .X1**` which is cyclical.
//
// CHECK:STDERR:        ╭─┤ fail_indirect_cycle.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic T: I where .X1 = .X2* and .X2 = .X1*);
// CHECK:STDERR:        ·                 ━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.X1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: I where .X1 = .X2* and .X2 = .X1*);

class C(T: type);
// This fails because it resolves to `.X1 = C(C(.X1))` which is cyclical.
//
// CHECK:STDERR:        ╭─┤ fail_indirect_cycle.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn G(generic T: I where .X1 = C(.X2) and .X2 = C(.X1));
// CHECK:STDERR:        ·                 ━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.X2)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(generic T: I where .X1 = C(.X2) and .X2 = C(.X1));

// --- fail_complex_indirect_cycle.carbon
library "[[@TEST_NAME]]";

interface I {
  let X1: type;
  let X2: type;
  let X3: type;
}

class C(T: type, U: type);

// This fails because it resolves to `.X1 = C(C(.X3, .X1), .X3)` which is
// cyclical.
//
// CHECK:STDERR:        ╭─┤ fail_complex_indirect_cycle.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic T: I where .X1 = C(.X2, .X3) and .X2 = C(.X3, .X1));
// CHECK:STDERR:        ·                 ━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.X2)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic T: I where .X1 = C(.X2, .X3) and .X2 = C(.X3, .X1));

// --- exponential_large.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T0: type;
  let T1: type;
  let T2: type;
  let T3: type;
  let T4: type;
  let T5: type;
  let T6: type;
  let T7: type;
  let T8: type;
  let T9: type;
}

// A naive attempt to resolve the rewrite rules will run take minutes to
// complete, since the resulting RHS values are exponential in size, and a naive
// approach can recursively rebuild the RHS values from the ground up
// repeatedly.

// This has a concrete value for .T9 that propagates through.
fn F(
    generic T: Z where
      .T0 = (.T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1) and
      .T1 = (.T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2) and
      .T2 = (.T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3) and
      .T3 = (.T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4) and
      .T4 = (.T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5) and
      .T5 = (.T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6) and
      .T6 = (.T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7) and
      .T7 = (.T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8) and
      .T8 = (.T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9) and
      .T9 = ()
    );

// This has a symbolic value for .T9 as it's never set that propagates
// through.
fn G(
    generic T: Z where
      .T0 = (.T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1) and
      .T1 = (.T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2) and
      .T2 = (.T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3) and
      .T3 = (.T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4) and
      .T4 = (.T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5) and
      .T5 = (.T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6) and
      .T6 = (.T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7) and
      .T7 = (.T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8) and
      .T8 = (.T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9)
    );

// --- fail_exponential_large_cycle.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T0: type;
  let T1: type;
  let T2: type;
  let T3: type;
  let T4: type;
  let T5: type;
  let T6: type;
  let T7: type;
  let T8: type;
  let T9: type;
}

// A naive attempt to resolve the rewrite rules will run take minutes to
// complete, since the resulting RHS values are exponential in size, and a naive
// approach can recursively rebuild the RHS values from the ground up
// repeatedly.
fn F(
    // CHECK:STDERR:        ╭─┤ fail_exponential_large_cycle.carbon:[[@LINE+7]]:16
    // CHECK:STDERR: ->     │     generic T: Z where
    // CHECK:STDERR:        ·                ━━━┳━━━
    // CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(Z.T0)`
    // CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    generic T: Z where
      .T9 = .T0 and
      .T8 = (.T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9, .T9) and
      .T7 = (.T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8, .T8) and
      .T6 = (.T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7, .T7) and
      .T5 = (.T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6, .T6) and
      .T4 = (.T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5, .T5) and
      .T3 = (.T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4, .T4) and
      .T2 = (.T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3, .T3) and
      .T1 = (.T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2, .T2) and
      .T0 = (.T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1, .T1)
    );

// --- non-type.carbon
library "[[@TEST_NAME]]";

interface N {
  let Y: {.a: {}};
}

fn F(unused generic T: N where .Y = {.a = {}}) { }

// --- non-type_repeated.carbon
library "[[@TEST_NAME]]";

interface N {
  let Y: {.a: {}};
}

fn F(unused generic T: N where .Y = {.a = {}} and .Y = {.a = {}}) { }

// --- fail_non-type_different.carbon
library "[[@TEST_NAME]]";

interface N {
  let Y: {.a: type};
}

// CHECK:STDERR:        ╭─┤ fail_non-type_different.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: N where .Y = {.a = {}} and .Y = {.a = ()}) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: associated constant `.(N.Y)` given two
// CHECK:STDERR:        ·                           ┃        different values `{.a = {}}` and `{.a = ()}`
// CHECK:STDERR:        ·                           ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: N where .Y = {.a = {}} and .Y = {.a = ()}) {}

// --- self_repeated_explicitly.carbon
library "[[@TEST_NAME]]";

interface N {
  let Y1: type;
  let Y2: type;
}

fn F(unused generic T: N where .Y2 = .Y1 and .Y2 = .Self.Y1) { }

// --- self_repeated_explicitly_with_value.carbon
library "[[@TEST_NAME]]";

interface N {
  let Y1: type;
  let Y2: type;
}

fn F(unused generic T: N where .Y1 = () and .Y2 = .Y1 and .Y2 = .Self.Y1) { }

// --- fail_cycle_through_self_reference.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: Z;
}

// CHECK:STDERR:        ╭─┤ fail_cycle_through_self_reference.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic A: Z where .T = .U.T and .U = .Self) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(Z.T)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic A: Z where .T = .U.T and .U = .Self) {}

// --- reference_same_constant_in_different_self.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: Z;
}

fn F(generic A: Z where .T = (), unused generic B: Z where .T = .U.T and .U = A) {}

// --- non_cycle_with_self_reference.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
  let V: Z;
}

fn F(generic A: Z where .T = .V.U and .V = .Self and .U = ()) -> A.T {
  return ();
}

// --- fail_cycle_with_unrelated_associated_constant.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T0: type;
  let T1: type;
  let T2: type;
  let T3: type;
}

// CHECK:STDERR:        ╭─┤ fail_cycle_with_unrelated_associated_constant.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ fn F(unused generic T: Z where .T0 = .T1 and .T1 = .T0 and .T2 = .T3) {}
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                           ┃        `.(Z.T0)`
// CHECK:STDERR:        ·                           ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: Z where .T0 = .T1 and .T1 = .T0 and .T2 = .T3) {}

// --- fail_cycle_with_branching_in_rhs.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T0: type;
  let T1: type;
  let T2: type;
  let T3: type;
  let T4: type;
}

// CHECK:STDERR:        ╭─┤ fail_cycle_with_branching_in_rhs.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ ...unused generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                         ┃        `.(Z.T1)`
// CHECK:STDERR:        ·                         ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T3 = .T1) {}

// CHECK:STDERR:        ╭─┤ fail_cycle_with_branching_in_rhs.carbon:[[@LINE+8]]:24
// CHECK:STDERR: ->     │ ...unused generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                         ┃        `.(Z.T0)`
// CHECK:STDERR:        ·                         ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn G(unused generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T3 = .T0) {}

// --- no_cycle_with_branching_in_rhs.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T0: type;
  let T1: type;
  let T2: type;
  let T3: type;
  let T4: type;
  let T5: type;
}

// These create misdiagnostics if the resolving algorithms messes up tracking
// its stack during replacements by leaving either of .T2 or .T3 on the stack
// (from the RHS of .T1) while resolving the other. Or it can fail to apply the
// () up the chain correctly.

fn F(generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T4 = () and .T3 = .T2) -> T.T0 {
  return ((), ());
}

fn G(generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T4 = .T5 and .T5 = () and .T3 = .T2) -> T.T0 {
  return ((), ());
}

fn H(generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = (.T4, ()) and .T3 = .T2 and .T4 = {}) -> T.T0 {
  return (({}, ()), ({}, ()));
}

fn I(generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T3 = .T2 and .T4 = ()) -> T.T0 {
  return ((), ());
}

fn J(generic T: Z where .T0 = .T1 and .T1 = (.T2, .T3) and .T2 = .T4 and .T4 = .T5 and .T3 = .T2 and .T5 = ()) -> T.T0 {
  return ((), ());
}

// --- indirection_through_self_rhs.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
}

interface J {
  let J1: I;
}

// The value of .I1 is (), but to know that requires resolving .J1 first then
// .J1.I2.
fn F(generic T: I & J where .J1 = .Self and .I1 = .J1.I2 and .I2 = ()) -> T.I1 {
  return ();
}

// --- indirection_through_not_self_rhs.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
}

interface J {
  let J1: I;
}

// The value of .I1 is (), but to know that requires resolving .J1 first then
// .J1.I2.
fn F(generic U: I where .I2 = (), generic T: I & J where .J1 = U and .I1 = .J1.I2) -> T.I1 {
  return ();
}

// --- indirection_through_unresolved_access_rhs.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
}

interface J {
  let J1: I;
}

// If we assume the nested `.J1` access will resolve to a facet value, we may
// loop forever trying to resolve the `.I2` access. We should gracefully accept
// that it does not resolve further.
fn F(unused generic T: I & J where .I1 = .J1.I2) {}

// --- cycle_broken_by_earlier_rewrite.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
  let I3: type;
  let I4: type;
}

fn F1(generic _: I where .I1 = () and .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F2(generic _: I where .I2 = () and .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F3(generic _: I where .I3 = () and .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F4(generic _: I where .I4 = () and .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}

// --- fail_todo_cycle_broken_by_earlier_rewrite_in_named_constraint.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
  let I3: type;
  let I4: type;
}

constraint N1 { extend require impls I where .I1 = (); }
constraint N2 { extend require impls I where .I2 = (); }
constraint N3 { extend require impls I where .I3 = (); }
constraint N4 { extend require impls I where .I4 = (); }

fn F1(generic _: N1 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F2(generic _: N2 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F3(generic _: N3 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}
fn F4(generic _: N4 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1) {}

class C1;
// CHECK:STDERR:        ╭─┤ fail_todo_cycle_broken_by_earlier_rewrite_in_named_constraint.carbon:[[@LINE+7]]:12
// CHECK:STDERR: ->     │ impl C1 as N1 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
// CHECK:STDERR:        ·            ━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.I1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C1 as N1 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
class C2;
// CHECK:STDERR:        ╭─┤ fail_todo_cycle_broken_by_earlier_rewrite_in_named_constraint.carbon:[[@LINE+7]]:12
// CHECK:STDERR: ->     │ impl C2 as N2 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
// CHECK:STDERR:        ·            ━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.I1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C2 as N2 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
class C3;
// CHECK:STDERR:        ╭─┤ fail_todo_cycle_broken_by_earlier_rewrite_in_named_constraint.carbon:[[@LINE+7]]:12
// CHECK:STDERR: ->     │ impl C3 as N3 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
// CHECK:STDERR:        ·            ━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.I1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C3 as N3 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
class C4;
// CHECK:STDERR:        ╭─┤ fail_todo_cycle_broken_by_earlier_rewrite_in_named_constraint.carbon:[[@LINE+7]]:12
// CHECK:STDERR: ->     │ impl C4 as N4 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}
// CHECK:STDERR:        ·            ━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.I1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl C4 as N4 where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 {}

// --- fail_cycle_not_broken_by_later_rewrite.carbon
library "[[@TEST_NAME]]";

interface I {
  let I1: type;
  let I2: type;
  let I3: type;
  let I4: type;
}

// CHECK:STDERR:        ╭─┤ fail_cycle_not_broken_by_later_rewrite.carbon:[[@LINE+7]]:17
// CHECK:STDERR: ->     │ fn F(generic _: I where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I...
// CHECK:STDERR:        ·                 ━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(I.I1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: I where .I1 = .I2 and .I2 = .I3 and .I3 = .I4 and .I4 = .I1 and .I1 = ()) {}

// --- todo_fail_where_stack_key_collision_with_named_constraint.carbon
library "[[@TEST_NAME]]";

interface X { let X1: type; let X2: type; }
constraint N { extend require impls X where .X1 = () and .X2 = (); }

interface Y { let Y1: type; }

// .X2 is () so .Y1 should be also. But if we store the constant value of
// rewrite LHS into the `where_stack`, the query `.X2` (which evals to
// `()`) through the named constraint can find an early rewrite of
// `() = {}` in the stack and use that.
// TODO: We should diagnose .X1 being given two different values (() and {}).
fn F(generic T: N & Y where .X1 = {} and .Y1 = .X2) -> T.Y1 {
  return ();
}

// --- fail_unused_facet_type_cycle.carbon
library "[[@TEST_NAME]]";

interface X { let X1: type; let X2: type; }

// The design says we resolve rewrites and diagnose cycles when we use a
// facet type as a constraint for a type. An alias does not use the facet
// type. But it also mentions "trial resolution" for facet types that are
// unused.
//
// Issue #2409 also maintains this idea, suggesting that all facet types
// are "resolved" (which I think we can read as "identified" now) at the
// end of the file. Identification is allowed to fail silently, but any
// invalid facet types due to cycles would be diagnosed.
//
// Either way, this error must persist regardless of when/how rewrite
// constraints are resolved.
//
// CHECK:STDERR:        ╭─┤ fail_unused_facet_type_cycle.carbon:[[@LINE+7]]:11
// CHECK:STDERR: ->     │ alias A = X where .X1 = .X2 and .X2 = .X1;
// CHECK:STDERR:        ·           ━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                   ┗━━┫ error: found cycle in facet type constraint for `.(X.X1)`
// CHECK:STDERR:        ·                      ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = X where .X1 = .X2 and .X2 = .X1;

// --- same_constant_type_different_order.carbon
library "[[@TEST_NAME]]";

interface X { let X1: type; let X2: type; }

// Issue #2409 makes the case that the order of constraints in a facet
// type does not change its type. So both of these facet types should be
// the same type (and same constant id internally).

class Wrap(T: type) {}
class SameType[T: type](_: Wrap(T), _: Wrap(T)) {}

alias A = SameType({} as Wrap(X where .X1 = () and .X2 = {}),
                   {} as Wrap(X where .X2 = {} and .X1 = ()));

// --- facet_type_preserved_in_generic_facet_type.carbon
library "[[@TEST_NAME]]";

interface X { let X1: type; let X2: type; }

// Issue #2409 makes the case that the order of constraints in a facet
// type does not change its type. So both of these facet types should be
// the same type (and same constant id internally).

// Here we test that equality by putting a facet type into a generic facet
// type `Expected(U)`, ensuring that the facet type is not modified by
// appearing in the specific argument for another facet type. If `.Self`
// substitution during identify recursed into nested `where` facet types, `T`
// would be substituted into the rewrite constraints of
// `X where .X1 = () and .X2 = {}`, causing a type mismatch.

interface Expected(U: type) {}
impl forall [T: type] T as Expected(T) {}
class SameType(U: type, T: Expected(U)) {}

alias A = SameType(X where .X1 = () and .X2 = {},
                   X where .X2 = {} and .X1 = ());

// --- fail_rewrite_into_alias.carbon
library "[[@TEST_NAME]]";

interface Z { let Z1: type; }
constraint N {
  require impls Z;
  alias U = Self.(Z.Z1);
}

// We expect the LHS of a rewrite to be a designator for an associated
// constant in an extended interface. If we have to go through eval, then
// we can lose information about what constant is being rewritten.
// CHECK:STDERR:        ╭─┤ fail_rewrite_into_alias.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(generic _: N where .U = ()) {}
// CHECK:STDERR:        ·                         ┳━
// CHECK:STDERR:        ·                         ┗━━┫ error: rewrite target is not a member access
// CHECK:STDERR:        ·                            ┃        designator for an associated constant
// CHECK:STDERR:        ·                            ┃        [RewriteNotDesignator]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: N where .U = ()) {}

// CHECK:STDOUT: --- fail_cycle.carbon = $fail_cycle
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %M.type: type = facet_type <@M> [concrete]
// CHECK:STDOUT:   %M.assoc_type: type = assoc_entity_type @M [concrete]
// CHECK:STDOUT:   %assoc0: %M.assoc_type = assoc_entity element0, @M.WithSelf.%X [concrete]
// CHECK:STDOUT:   %assoc1: %M.assoc_type = assoc_entity element1, @M.WithSelf.%Y [concrete]
// CHECK:STDOUT:   %assoc2: %M.assoc_type = assoc_entity element2, @M.WithSelf.%Z [concrete]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.3f0: %M.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type: type = facet_access_type %.Self.frozen.3f0 [symbolic_self]
// CHECK:STDOUT:   %M.lookup_impl_witness.302: <witness> = lookup_impl_witness %.Self.frozen.3f0, @M [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.0d6: <rewrite_target_payload> = rewrite_target_payload %.Self.frozen.3f0, @M [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.f01: type = rewrite_target %rewrite.payload.0d6, element0 [symbolic_self]
// CHECK:STDOUT:   %impl.elem1.e1e: type = impl_witness_access %M.lookup_impl_witness.302, element1 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem1.414: type = rewrite_target %rewrite.payload.0d6, element1 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem2.ee7: type = rewrite_target %rewrite.payload.0d6, element2 [symbolic_self]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self: %M.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.244: <rewrite_target_payload> = rewrite_target_payload %.Self, @M [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.27a: type = rewrite_target %rewrite.payload.244, element0 [symbolic_self]
// CHECK:STDOUT:   %M.lookup_impl_witness.a56: <witness> = lookup_impl_witness %.Self, @M [symbolic_self]
// CHECK:STDOUT:   %impl.elem1.700: type = impl_witness_access %M.lookup_impl_witness.a56, element1 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem1.b08: type = rewrite_target %rewrite.payload.244, element1 [symbolic_self]
// CHECK:STDOUT:   %impl.elem0: type = impl_witness_access %M.lookup_impl_witness.a56, element0 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem2.f68: type = rewrite_target %rewrite.payload.244, element2 [symbolic_self]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt: <error> = symbolic_binding_pattern T, 0 [concrete = <error>]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc17_26.1: type = splice_block %.loc17_26.2 [concrete = <error>] {
// CHECK:STDOUT:       %.Self.frozen.loc17_22: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %M.ref: type = name_ref M, file.%M.decl [concrete = constants.%M.type]
// CHECK:STDOUT:       %.Self.frozen.loc17_26: %M.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %M.ref [concrete]
// CHECK:STDOUT:       %.Self.ref.loc17_32: %M.type = name_ref .Self, %.Self.frozen.loc17_26 [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %.Self.as_type.loc17_32: type = facet_access_type %.Self.ref.loc17_32 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc17_32: type = converted %.Self.ref.loc17_32, %.Self.as_type.loc17_32 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %X.ref.loc17_32: %M.assoc_type = name_ref X, @X.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:       %rewrite.payload.loc17_32.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.3f0, @M [symbolic_self = constants.%rewrite.payload.0d6]
// CHECK:STDOUT:       %rewrite.elem0.loc17_32.1: type = rewrite_target %rewrite.payload.loc17_32.1, element0 [symbolic_self = constants.%rewrite.elem0.f01]
// CHECK:STDOUT:       %.Self.ref.loc17_37: %M.type = name_ref .Self, %.Self.frozen.loc17_26 [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %.Self.as_type.loc17_37: type = facet_access_type %.Self.ref.loc17_37 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc17_37: type = converted %.Self.ref.loc17_37, %.Self.as_type.loc17_37 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %Y.ref.loc17_37: %M.assoc_type = name_ref Y, @Y.%assoc1 [concrete = constants.%assoc1]
// CHECK:STDOUT:       %impl.elem1.loc17_37.1: type = impl_witness_access constants.%M.lookup_impl_witness.302, element1 [symbolic_self = constants.%impl.elem1.e1e]
// CHECK:STDOUT:       %rewrite.loc17_35.1 = requirement_rewrite %rewrite.elem0.loc17_32.1, %impl.elem1.loc17_37.1 [concrete]
// CHECK:STDOUT:       %.Self.ref.loc17_44: %M.type = name_ref .Self, %.Self.frozen.loc17_26 [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %.Self.as_type.loc17_44: type = facet_access_type %.Self.ref.loc17_44 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc17_44: type = converted %.Self.ref.loc17_44, %.Self.as_type.loc17_44 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %Y.ref.loc17_44: %M.assoc_type = name_ref Y, @Y.%assoc1 [concrete = constants.%assoc1]
// CHECK:STDOUT:       %rewrite.payload.loc17_44.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.3f0, @M [symbolic_self = constants.%rewrite.payload.0d6]
// CHECK:STDOUT:       %rewrite.elem1.loc17_44.1: type = rewrite_target %rewrite.payload.loc17_44.1, element1 [symbolic_self = constants.%rewrite.elem1.414]
// CHECK:STDOUT:       %.Self.ref.loc17_49: %M.type = name_ref .Self, %.Self.frozen.loc17_26 [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %.Self.as_type.loc17_49: type = facet_access_type %.Self.ref.loc17_49 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc17_49: type = converted %.Self.ref.loc17_49, %.Self.as_type.loc17_49 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %X.ref.loc17_49: %M.assoc_type = name_ref X, @X.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:       %impl.elem0.loc17_49.1: type = impl_witness_access constants.%M.lookup_impl_witness.302, element0 [symbolic_self = constants.%impl.elem1.e1e]
// CHECK:STDOUT:       %rewrite.loc17_47.1 = requirement_rewrite %rewrite.elem1.loc17_44.1, %impl.elem0.loc17_49.1 [concrete]
// CHECK:STDOUT:       %.Self.ref.loc17_56: %M.type = name_ref .Self, %.Self.frozen.loc17_26 [symbolic_self = constants.%.Self.frozen.3f0]
// CHECK:STDOUT:       %.Self.as_type.loc17_56: type = facet_access_type %.Self.ref.loc17_56 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %.loc17_56: type = converted %.Self.ref.loc17_56, %.Self.as_type.loc17_56 [symbolic_self = constants.%.Self.frozen.as_type]
// CHECK:STDOUT:       %Z.ref: %M.assoc_type = name_ref Z, @Z.%assoc2 [concrete = constants.%assoc2]
// CHECK:STDOUT:       %rewrite.payload.loc17_56.1: <rewrite_target_payload> = rewrite_target_payload constants.%.Self.frozen.3f0, @M [symbolic_self = constants.%rewrite.payload.0d6]
// CHECK:STDOUT:       %rewrite.elem2.loc17_56.1: type = rewrite_target %rewrite.payload.loc17_56.1, element2 [symbolic_self = constants.%rewrite.elem2.ee7]
// CHECK:STDOUT:       %.loc17_62.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:       %.loc17_62.2: type = converted %.loc17_62.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:       %rewrite.loc17_59.1 = requirement_rewrite %rewrite.elem2.loc17_56.1, %.loc17_62.2 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc17_32.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @M [symbolic_self = constants.%rewrite.payload.244]
// CHECK:STDOUT:       %rewrite.elem0.loc17_32.2: type = rewrite_target %rewrite.payload.loc17_32.2, element0 [symbolic_self = constants.%rewrite.elem0.27a]
// CHECK:STDOUT:       %impl.elem1.loc17_37.2: type = impl_witness_access constants.%M.lookup_impl_witness.a56, element1 [symbolic_self = constants.%impl.elem1.700]
// CHECK:STDOUT:       %rewrite.loc17_35.2 = requirement_rewrite %rewrite.elem0.loc17_32.2, %impl.elem1.loc17_37.2 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc17_44.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @M [symbolic_self = constants.%rewrite.payload.244]
// CHECK:STDOUT:       %rewrite.elem1.loc17_44.2: type = rewrite_target %rewrite.payload.loc17_44.2, element1 [symbolic_self = constants.%rewrite.elem1.b08]
// CHECK:STDOUT:       %impl.elem0.loc17_49.2: type = impl_witness_access constants.%M.lookup_impl_witness.a56, element0 [symbolic_self = constants.%impl.elem0]
// CHECK:STDOUT:       %rewrite.loc17_47.2 = requirement_rewrite %rewrite.elem1.loc17_44.2, %impl.elem0.loc17_49.2 [concrete]
// CHECK:STDOUT:       %rewrite.payload.loc17_56.2: <rewrite_target_payload> = rewrite_target_payload constants.%.Self, @M [symbolic_self = constants.%rewrite.payload.244]
// CHECK:STDOUT:       %rewrite.elem2.loc17_56.2: type = rewrite_target %rewrite.payload.loc17_56.2, element2 [symbolic_self = constants.%rewrite.elem2.f68]
// CHECK:STDOUT:       %rewrite.loc17_59.2 = requirement_rewrite %rewrite.elem2.loc17_56.2, %.loc17_62.2 [concrete]
// CHECK:STDOUT:       %.loc17_26.2: type = where_expr [concrete = <error>] {
// CHECK:STDOUT:         %base_facet_type = requirement_base_facet_type %M.ref [concrete]
// CHECK:STDOUT:         %rewrite.loc17_35.2 = requirement_rewrite %rewrite.elem0.loc17_32.2, %impl.elem1.loc17_37.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc17_47.2 = requirement_rewrite %rewrite.elem1.loc17_44.2, %impl.elem0.loc17_49.2 [concrete]
// CHECK:STDOUT:         %rewrite.loc17_59.2 = requirement_rewrite %rewrite.elem2.loc17_56.2, %.loc17_62.2 [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T: <error> = symbolic_binding T, 0 [concrete = <error>]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T: <error>) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(<error>) {}
// CHECK:STDOUT:
