// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/nested_facet_types.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/nested_facet_types.carbon

// --- nested_facet_types.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

fn F(generic FF: (Z where .T = ()) where .U = .T) -> FF.U {
  return ();
}

// --- nested_facet_types_same.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
}

fn F(generic FF: ((Z where .T = ()) where .T = ()) where .T = ()) -> FF.T {
  return ();
}

// --- nested_facet_types_same_associated.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

fn F(unused generic FF: ((Z where .T = .U) where .T = .U) where .T = .U) {}

// --- nested_facet_types_same_two_associated.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
  let V: type;
}

fn F(unused generic FF: ((Z where .T = .U and .U = .V) where .T = .U and .U = .V) where .T = .U and .U = .V) {}

// --- nested_facet_types_same_associated_in_generic_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}
class C(T: type) {}

fn F(unused generic FF: ((Z where .T = C(.U)) where .T = C(.U)) where .T = C(.U)) {}

// --- fail_nested_facet_types_different.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .T = ()) where .T = {}) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                            ┃        different values `()` and `{}`
// CHECK:STDERR:        ·                            ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .T = ()) where .T = {}) {}

// --- fail_nested_facet_types_different_with_associated.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_with_associated.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .T = .U) where .T = {}) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                            ┃        different values `.(Z.U)` and `{}`
// CHECK:STDERR:        ·                            ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .T = .U) where .T = {}) {}

// --- fail_nested_facet_types_different_with_impls_interface.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_with_impls_interface.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .Self impls Y and .T = ()) where .T = {}) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                            ┃        different values `()` and `{}`
// CHECK:STDERR:        ·                            ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .Self impls Y and .T = ()) where .T = {}) {}

// --- fail_nested_facet_types_different_with_impls_constraint.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}
constraint Y {}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_with_impls_constraint.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .Self impls Y and .T = ()) where .T = {}) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                            ┃        different values `()` and `{}`
// CHECK:STDERR:        ·                            ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .Self impls Y and .T = ()) where .T = {}) {}

// --- fail_nested_facet_types_different_with_associated_in_generic_parameter.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}
class C(T: type) {}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_with_associated_in_generic_parameter.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .T = C(.U)) where .T = {}) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                            ┃        different values `{}` and `C(.(Z.U))`
// CHECK:STDERR:        ·                            ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .T = C(.U)) where .T = {}) {}

// --- nested_facet_types_same_with_bitand.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

fn F(unused generic FF: ((Z where .T = .U) where .T = .U) & (Z where .T = .U)) {}

// --- fail_nested_facet_types_different_with_bitand.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_with_bitand.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ ...nused generic FF: ((Z where .T = .U) where .T = .U) & (Z where .T = {})) {...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: associated constant `.(Z.T)` given two
// CHECK:STDERR:        ·                         ┃        different values `.(Z.U)` and `{}`
// CHECK:STDERR:        ·                         ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: ((Z where .T = .U) where .T = .U) & (Z where .T = {})) {}

// --- fail_nested_facet_type_cycle.carbon
library "[[@TEST_NAME]]";

interface Z {
  let T: type;
  let U: type;
}

// CHECK:STDERR:        ╭─┤ fail_nested_facet_type_cycle.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ fn F(unused generic FF: (Z where .T = .U) where .U = .T) {}
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: found cycle in facet type constraint for
// CHECK:STDERR:        ·                            ┃        `.(Z.T)`
// CHECK:STDERR:        ·                            ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (Z where .T = .U) where .U = .T) {}

// --- fail_nested_facet_types_different_separated_order_one.carbon
library "[[@TEST_NAME]]";

interface Z {
  let S: type;
  let T: type;
  let U: type;
  let V: type;
}

// The ordering here is meant to find a way to insert a LHS between the two `.S`
// ids, by producing different orderings to get an id between them.

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_separated_order_one.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ ...nused generic FF: (((Z where .S = .U) where .V = {}) where .T = .U) & (Z w...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: associated constant `.(Z.S)` given two
// CHECK:STDERR:        ·                         ┃        different values `.(Z.U)` and `{}`
// CHECK:STDERR:        ·                         ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (((Z where .S = .U) where .V = {}) where .T = .U) & (Z where .S = {})) {}

// --- fail_nested_facet_types_different_separated_order_two.carbon
library "[[@TEST_NAME]]";

interface Z {
  let S: type;
  let T: type;
  let U: type;
  let V: type;
}

// The ordering here is meant to find a way to insert a LHS between the two `.S`
// ids, by producing different orderings to get an id between them. As of today,
// this is the case where `.T` is sorted between the two `.S` rewrite rules.

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_separated_order_two.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ ...nused generic FF: (((Z where .V = {}) where .S = .U) where .T = .U) & (Z w...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: associated constant `.(Z.S)` given two
// CHECK:STDERR:        ·                         ┃        different values `{}` and `.(Z.U)`
// CHECK:STDERR:        ·                         ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (((Z where .V = {}) where .S = .U) where .T = .U) & (Z where .S = {})) {}

// --- fail_nested_facet_types_different_separated_order_three.carbon
library "[[@TEST_NAME]]";

interface Z {
  let S: type;
  let T: type;
  let U: type;
  let V: type;
}

// The ordering here is meant to find a way to insert a LHS between the two `.S`
// ids, by producing different orderings to get an id between them.

// CHECK:STDERR:        ╭─┤ fail_nested_facet_types_different_separated_order_three.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ ...nused generic FF: (((Z where .V = {}) where .T = .U) where .S = .U) & (Z w...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: associated constant `.(Z.S)` given two
// CHECK:STDERR:        ·                         ┃        different values `{}` and `.(Z.U)`
// CHECK:STDERR:        ·                         ┃        [AssociatedConstantWithDifferentValues]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(unused generic FF: (((Z where .V = {}) where .T = .U) where .S = .U) & (Z where .S = {})) {}

// --- repeated_with_value_available.carbon
library "[[@TEST_NAME]]";

interface Z { let X: type; let Y: type; }

fn F(generic T: ((Z where .Y = ()) where .X = .Y) where .X = .Y) -> T.X {
  return ();
}

class C(T: type) { adapt (); }

fn F1(generic T: (Z where .Y = C(()) and .X = C(.Y)) where .X = C(C(()))) -> T.X {
  return () as C(C(()));
}

fn F2(generic T: ((Z where .Y = C(())) where .X = C(.Y)) where .X = C(C(()))) -> T.X {
  return () as C(C(()));
}

fn F3(generic T: Z where .Y = C(()) and .X = C(.Y) and .X = C(C(()))) -> T.X {
  return () as C(C(()));
}

// --- conflicting_syntax_same_value.carbon
library "[[@TEST_NAME]]";

interface Z { let X: type; let Y: type; }

fn F1(generic T: ((Z where .Y = ()) where .X = .Y) where .X = ()) -> T.X {
  return ();
}

fn F2(generic T: ((Z where .Y = ()) where .X = ()) where .X = .Y) -> T.X {
  return ();
}

// --- nested_impls_repeated.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface Z {
  let Z1: type;
  let Z2: type;
}
class C(T: type) {}

constraint NZ {
  extend require impls Z where .Z1 = C(.Z2);
}

fn F(unused generic FF: ((Y where .Self impls NZ)
                  where .Self impls NZ)
                 where .Self impls NZ) {}

// --- fail_todo_nested_impl_combine_rewrites_from_named_constraints.carbon
library "[[@TEST_NAME]]";

interface Y {
  let Y1: type;
}
interface Z {
  let Z1: type;
  let Z2: type;
}
class C(T: type) { adapt (); }

constraint NZ1 {
  // This uses the rewrite from NZ2.
  extend require impls Z where .Z1 = C(.Z2);
}
constraint NZ2 {
  extend require impls Z where .Z2 = ();
}

fn F(generic FF: ((Y where .Y1 = ()) where .Self impls NZ1) where .Self impls NZ2) -> FF.(Z.Z1) {
  // CHECK:STDERR:        ╭─┤ fail_todo_nested_impl_combine_rewrites_from_named_constraints.carbon:[[@LINE+16]]:10
  // CHECK:STDERR:        │ ...ere .Y1 = ()) where .Self impls NZ1) where .Self impls NZ2) -> FF.(Z.Z1) {
  // CHECK:STDERR:        ·                                                                   ┬────────
  // CHECK:STDERR:        ·                                                                   ╰──┤ return
  // CHECK:STDERR:        ·                                                                      │ type
  // CHECK:STDERR:        ·                                                                      │ declared
  // CHECK:STDERR:        ·                                                                      │ here
  // CHECK:STDERR:        ·                                                                      │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return () as C(());
  // CHECK:STDERR:        ·          ┳━━━━━━━━━━
  // CHECK:STDERR:        ·          ┗━━┫ error: cannot implicitly convert expression of type `C(())` to
  // CHECK:STDERR:        ·             ┃        `FF.(Z.Z1)`
  // CHECK:STDERR:        ·             ┃        [ConversionFailure]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return () as C(());
}

// --- fail_where_nested_inside_where_impls.carbon
library "[[@TEST_NAME]]";

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_where_impls.carbon:[[@LINE+12]]:41
// CHECK:STDERR: ->     │ fn F(generic _: type where .Self impls (type where .Self impls type)) {}
// CHECK:STDERR:        ·                 ─────┬────              ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      │                  ┗━━┫ error: found `where` expression
// CHECK:STDERR:        ·                      │                     ┃        nested on the right-hand
// CHECK:STDERR:        ·                      │                     ┃        side of `where`
// CHECK:STDERR:        ·                      │                     ┃        [NestedWhereInsideWhere]
// CHECK:STDERR:        ·                      ╰───────────────────────┤ on right-hand side of `where`
// CHECK:STDERR:        ·                                              │ here
// CHECK:STDERR:        ·                                              │ [NestedWhereInsideWhereOuterNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: type where .Self impls (type where .Self impls type)) {}

// --- fail_where_nested_inside_where_rewrite.carbon
library "[[@TEST_NAME]]";

interface Z {
  let Z1: type;
}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_where_rewrite.carbon:[[@LINE+10]]:32
// CHECK:STDERR: ->     │ fn F(generic _: Z where .Z1 = (type where .Self impls type)) {}
// CHECK:STDERR:        ·                 ───┬───        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                    │           ┗━━┫ error: found `where` expression nested on
// CHECK:STDERR:        ·                    │              ┃        the right-hand side of `where`
// CHECK:STDERR:        ·                    │              ┃        [NestedWhereInsideWhere]
// CHECK:STDERR:        ·                    ╰────────────────┤ on right-hand side of `where` here
// CHECK:STDERR:        ·                                     │ [NestedWhereInsideWhereOuterNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where .Z1 = (type where .Self impls type)) {}

// --- fail_where_nested_inside_where_same_type.carbon
library "[[@TEST_NAME]]";

interface Z {}
class C;

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_where_same_type.carbon:[[@LINE+10]]:31
// CHECK:STDERR: ->     │ fn F(generic _: Z where C == (type where .Self impls type)) {}
// CHECK:STDERR:        ·                 ───┬───       ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                    │          ┗━━┫ error: found `where` expression nested on the
// CHECK:STDERR:        ·                    │             ┃        right-hand side of `where`
// CHECK:STDERR:        ·                    │             ┃        [NestedWhereInsideWhere]
// CHECK:STDERR:        ·                    ╰───────────────┤ on right-hand side of `where` here
// CHECK:STDERR:        ·                                    │ [NestedWhereInsideWhereOuterNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z where C == (type where .Self impls type)) {}

// --- fail_where_nested_inside_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_binding.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: Z(type where .Self impls Y)) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z(type where .Self impls Y)) {}

// --- fail_where_double_nested_inside_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_double_nested_inside_binding.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: Z(type where .Self impls Y) where .Self impls Y) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z(type where .Self impls Y) where .Self impls Y) {}

// --- fail_where_triple_nested_inside_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_triple_nested_inside_binding.carbon:[[@LINE+8]]:18
// CHECK:STDERR: ->     │ fn F(generic _: (Z(type where .Self impls Y) where .Self impls Y) where .S...
// CHECK:STDERR:        ·                  ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                  ┗━━┫ error: found `where` expression in binding's type that
// CHECK:STDERR:        ·                     ┃        does not constrain the binding
// CHECK:STDERR:        ·                     ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: (Z(type where .Self impls Y) where .Self impls Y) where .Self impls Y) {}

// --- fail_where_nested_inside_binding_combined.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_binding_combined.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: Z(type where .Self impls Y) & Y) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: Z(type where .Self impls Y) & Y) {}

// --- fail_where_double_nested_inside_binding_combined.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_double_nested_inside_binding_combined.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: (Z(type where .Self impls Y) where .Self impls Y) & Y) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: (Z(type where .Self impls Y) where .Self impls Y) & Y) {}

// --- fail_where_triple_nested_inside_binding_combined.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_triple_nested_inside_binding_combined.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: ((Z(type where .Self impls Y) where .Self impls Y) where ....
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: ((Z(type where .Self impls Y) where .Self impls Y) where .Self impls Y) & Y) {}

// --- fail_where_nested_inside_binding_of_non_facet_type.carbon
library "[[@TEST_NAME]]";

class C(T: type);
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_binding_of_non_facet_type.carbon:[[@LINE+8]]:17
// CHECK:STDERR: ->     │ fn F(generic _: C(type where .Self impls Y)) {}
// CHECK:STDERR:        ·                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: found `where` expression in binding's type that does
// CHECK:STDERR:        ·                    ┃        not constrain the binding
// CHECK:STDERR:        ·                    ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(generic _: C(type where .Self impls Y)) {}

// --- fail_where_nested_inside_runtime_let_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_runtime_let_binding.carbon:[[@LINE+8]]:9
// CHECK:STDERR: ->     │ fn F(_: Z(type where .Self impls Y)) {}
// CHECK:STDERR:        ·         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·         ┗━━┫ error: found `where` expression in binding's type that does not
// CHECK:STDERR:        ·            ┃        constrain the binding
// CHECK:STDERR:        ·            ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(_: Z(type where .Self impls Y)) {}

// --- fail_where_nested_inside_form_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_form_binding.carbon:[[@LINE+8]]:10
// CHECK:STDERR: ->     │ fn F(_:? Z(type where .Self impls Y)) {}
// CHECK:STDERR:        ·          ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·          ┗━━┫ error: found `where` expression in binding's type that does not
// CHECK:STDERR:        ·             ┃        constrain the binding
// CHECK:STDERR:        ·             ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(_:? Z(type where .Self impls Y)) {}

// --- fail_where_nested_inside_var_binding.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {}
interface Y {}

// CHECK:STDERR:        ╭─┤ fail_where_nested_inside_var_binding.carbon:[[@LINE+8]]:13
// CHECK:STDERR: ->     │ fn F(var _: Z(type where .Self impls Y)) {}
// CHECK:STDERR:        ·             ┳━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·             ┗━━┫ error: found `where` expression in binding's type that does not
// CHECK:STDERR:        ·                ┃        constrain the binding
// CHECK:STDERR:        ·                ┃        [InvalidWhereInsideBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn F(var _: Z(type where .Self impls Y)) {}
