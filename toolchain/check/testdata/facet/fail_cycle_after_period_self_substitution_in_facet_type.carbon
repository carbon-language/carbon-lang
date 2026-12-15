// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/fail_cycle_after_period_self_substitution_in_facet_type.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/fail_cycle_after_period_self_substitution_in_facet_type.carbon
// CHECK:STDERR: ->     ╭─┤ fail_cycle_after_period_self_substitution_in_facet_type.carbon
// CHECK:STDERR:        · ┗━━┫ error: found cycle in facet type constraint for `X.(Z(X, X).Z1)`
// CHECK:STDERR:        ·    ┃        [FacetTypeConstraintCycle]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        │ fn F(generic U: type,
// CHECK:STDERR:        ·    ┬
// CHECK:STDERR:        ·    ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·       │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        │ fn G(generic X: Z(.Self, .Self) where .Z1 = .Z2) { F(X, X); }
// CHECK:STDERR:        ·                                                    ───┬───
// CHECK:STDERR:        · ╭─────────────────────────────────────────────────────╯
// CHECK:STDERR:        · │ in identification of facet type
// CHECK:STDERR:        · │ `Z(.Self, X) & Z(X, .Self) where .(Z(.Self, X).Z1) = .(Z(.Self, X).Z2) and .(Z(X, .Self).Z2) = .(Z(X, .Self).Z1)`
// CHECK:STDERR:        · │ here
// CHECK:STDERR:        · │ [InFacetTypeIdentification]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:

// TODO: Move to toolchain/check/testdata/facet/facet_assoc_const.carbon when
// the error will stay within the file split.
interface Z(T: type, U: type) {
  let Z1: type;
  let Z2: type;
}

// The rewrites of .Z1 and .Z2 are different in the declared facet type, since
// they are for different specific interfaces. But in the specific `F(X, X)`
// they become rewrites to the same specific interface, and a cycle should be
// detected.
fn F(generic U: type,
     generic _: (Z(.Self, U) where .Z1 = .Z2) &
                (Z(U, .Self) where .Z2 = .Z1)) {}

fn G(generic X: Z(.Self, .Self) where .Z1 = .Z2) { F(X, X); }
