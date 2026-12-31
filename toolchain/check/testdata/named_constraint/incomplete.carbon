// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/named_constraint/incomplete.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/named_constraint/incomplete.carbon

// --- fail_incomplete_constraint_in_impl_lookup.carbon
library "[[@TEST_NAME]]";

interface Z {}

// An incomplete constraint is a valid type for a symbolic facet, and is just
// not able to provide any witness for an impl lookup on that facet.
constraint N;
fn F(generic T: N) {
  // CHECK:STDERR:        ╭─┤ fail_incomplete_constraint_in_impl_lookup.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   T as Z;
  // CHECK:STDERR:        ·   ┳━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `T` that implements `N` into type implementing
  // CHECK:STDERR:        ·      ┃        `Z`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  T as Z;
}

// --- fail_does_not_diagnose_identify_failure_in_deduce.carbon
library "[[@TEST_NAME]]";

constraint N;

interface Z {}
// Since N is an incomplete constraint, it can not be identified as a target for
// impl lookup to determine if C implements N. No diagnostic is attached to the
// impl when the lookup fails, we simply fail to convert.
impl forall [T: N] T as Z {}

class C;

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_does_not_diagnose_identify_failure_in_deduce.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   C as Z;
  // CHECK:STDERR:        ·   ━━━┳━━
  // CHECK:STDERR:        ·      ┗━━┫ error: cannot convert type `C` into type implementing `Z`
  // CHECK:STDERR:        ·         ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  C as Z;
}

// --- constraint_completed_after_deducing_impl_refers_to_it.carbon
library "[[@TEST_NAME]]";

constraint N;

interface Z {}
// N is incomplete here, but that's okay. We don't need it to be identified
// until a lookup tries to use this impl.
impl forall [T: N] T as Z {}

class C;

// N is now identified, so it can be the target of a convertion, such as for
// deducing `T` in the impl above.
constraint N {}

fn F() {
  C as Z;
}

// --- fail_impl_lookup_target_not_identified.carbon
library "[[@TEST_NAME]]";

constraint Z;

fn AsZ(unused generic T: Z) {}

fn F() {
  // Converting to facet type `Z` requires `Z` to be identified.
  // CHECK:STDERR:        ╭─┤ fail_impl_lookup_target_not_identified.carbon:[[@LINE+17]]:3
  // CHECK:STDERR:        │ constraint Z;
  // CHECK:STDERR:        ·            ┬
  // CHECK:STDERR:        ·            ╰──┤ constraint was forward declared here
  // CHECK:STDERR:        ·               │ [NamedConstraintForwardDeclaredHere]
  // CHECK:STDERR:        │
  // CHECK:STDERR:        │ fn AsZ(unused generic T: Z) {}
  // CHECK:STDERR:        ·                       ──┬─
  // CHECK:STDERR:        ·                         ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                            │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   AsZ(());
  // CHECK:STDERR:        ·   ━━━┳━━━
  // CHECK:STDERR:        ·      ┗━━┫ error: facet type `Z` can not be identified
  // CHECK:STDERR:        ·         ┃        [ImplLookupInUnidentifiedFacetType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  AsZ(());
}

// --- fail_incomplete_self.carbon
library "[[@TEST_NAME]]";

// Returning a facet of type `W` requires `W` to be complete, but it's currently
// being defined where this is called. This causes an error diagnostic at the
// call.
//
// TODO: Define the function to `return U` once we can write `T: Core.Copy`.
// Right now, due to #5750, facets are not seen to implement `Core.Copy`.
eval fn ReturnFacet[T: type](generic U: T) -> T;

interface Y { let YT: type; }

interface Z {}

interface X { let XZ: Z; }
constraint W {
  require impls Z;
  // CHECK:STDERR:        ╭─┤ fail_incomplete_self.carbon:[[@LINE+29]]:31
  // CHECK:STDERR:        │ eval fn ReturnFacet[T: type](generic U: T) -> T;
  // CHECK:STDERR:        ·                                            ──┬─
  // CHECK:STDERR:        ·                                              ╰──┤ return type declared here
  // CHECK:STDERR:        ·                                                 │ [IncompleteReturnTypeHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ constraint W {
  // CHECK:STDERR:        · ───────┬──────
  // CHECK:STDERR:        ·        ╰──┤ constraint is incomplete within its definition
  // CHECK:STDERR:        ·           │ [NamedConstraintIncompleteWithinDefinition]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   require impls X where .XZ = ReturnFacet(Self);
  // CHECK:STDERR:        ·                               ━━┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                 ┗━━┫ error: function returns incomplete type `W`
  // CHECK:STDERR:        ·                                    ┃        [IncompleteTypeInFunctionReturnType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_incomplete_self.carbon:[[@LINE+12]]:31
  // CHECK:STDERR:        │ eval fn ReturnFacet[T: type](generic U: T) -> T;
  // CHECK:STDERR:        ·         ─────┬─────
  // CHECK:STDERR:        ·              ╰──┤ generic function declared here
  // CHECK:STDERR:        ·                 │ [MissingGenericFunctionDefinitionHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   require impls X where .XZ = ReturnFacet(Self);
  // CHECK:STDERR:        ·                               ━━━━━┳━━━━━
  // CHECK:STDERR:        ·                                    ┗━━┫ error: use of undefined generic function
  // CHECK:STDERR:        ·                                       ┃        [MissingGenericFunctionDefinition]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  require impls X where .XZ = ReturnFacet(Self);
}

// --- fail_todo_incomplete_named_constraint_before_where_expr_period_self_as_type.carbon
library "[[@TEST_NAME]]";

constraint N;
interface Extra {}
interface Y(T: type) {
  let Y1: type;
}

// This puts `Y((.Self: N) as type) into the facet type on the LHS of the
// last `where`. We must freeze that `.Self` so that the access of
// `Y(.Self).Y1` (which uses a frozen `.Self: N & Extra`) can find it. And
// we must be able to do this without requiring the identified type of
// `.Self` since `N` is incomplete.

// TODO: This hits conversion in `.Self` substitution and attempts to
// identify the type of `.Self`, which fails, and then we fail the
// conversion.
// CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_before_where_expr_period_self_as_type.carbon:[[@LINE+23]]:11
// CHECK:STDERR:        │ constraint N;
// CHECK:STDERR:        ·            ┬
// CHECK:STDERR:        ·            ╰──┤ constraint was forward declared here
// CHECK:STDERR:        ·               │ [NamedConstraintForwardDeclaredHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ alias A = ((N where .Self impls Y(.Self)) & Extra) where .Self.(Y(.Self).Y...
// CHECK:STDERR:        ·           ━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                       ┗━━┫ error: facet type `N` of `.Self` cannot be identified
// CHECK:STDERR:        ·                          ┃        [PeriodSelfUnidentifiedFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_before_where_expr_period_self_as_type.carbon:[[@LINE+11]]:58
// CHECK:STDERR: ->     │ ...where .Self impls Y(.Self)) & Extra) where .Self.(Y(.Self).Y1) impls type;
// CHECK:STDERR:        ·                                               ┳━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                               ┗━━┫ error: cannot convert type
// CHECK:STDERR:        ·                                                  ┃        `.Self` that
// CHECK:STDERR:        ·                                                  ┃        implements `Extra & N`
// CHECK:STDERR:        ·                                                  ┃        into type implementing
// CHECK:STDERR:        ·                                                  ┃        `Y(.Self)`
// CHECK:STDERR:        ·                                                  ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = ((N where .Self impls Y(.Self)) & Extra) where .Self.(Y(.Self).Y1) impls type;

// --- fail_todo_incomplete_named_constraint_in_type_of_period_self.carbon
library "[[@TEST_NAME]]";

constraint N;
interface Extra {}
interface Z(T: type) {}
constraint GiveZ(T: N) {
  // Converts any provided `Self` to `type`.
  require impls Z(Self);
}

// We must freeze all `.Self` on the LHS of a `where` keyword.
// - .Self type at the last `where` is `(N where...) & Extra`.
// - We have to freeze `.Self` in that facet type, which includes freezing
// `GiveZ(.Self)`.
// - Then we verify that by converting `.Self as Z`, as that `.Self` will
//   be frozen, and it will be used to look for the constraint
//   `impls GiveZ(.Self)` in order to find a witness for Z.
//
// Note that `GiveZ(T: N)` has a dependency on the incomplete named
// constraint, which ensures that the `.Self` introduced on the RHS of the
// last `where` will be represented as a `FacetValue` when converting it to
// be an argument of `GiveZ`. But that conversion can't require `N` to be
// complete.

// TODO: This hits conversion in `.Self` substitution and attempts to
// identify the type of `.Self`, which fails, and then we fail the
// conversion.
// CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_in_type_of_period_self.carbon:[[@LINE+12]]:11
// CHECK:STDERR:        │ constraint N;
// CHECK:STDERR:        ·            ┬
// CHECK:STDERR:        ·            ╰──┤ constraint was forward declared here
// CHECK:STDERR:        ·               │ [NamedConstraintForwardDeclaredHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ alias A = (
// CHECK:STDERR:        ·           ┳
// CHECK:STDERR:        ·           ┗━━┫ error: facet type `N` of `.Self` cannot be identified
// CHECK:STDERR:        ·              ┃        [PeriodSelfUnidentifiedFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = (
               // Introduces `.Self: N` and `impls GiveZ(.Self: N)`.
            (N where .Self impls GiveZ(.Self)) & Extra
          )
          // Introduces .Self: (N where ... & Extra). Then converts it to
          // `.Self: N` to construct `GiveZ(.Self)` and find a witness for
          // `Z`.
          // CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_in_type_of_period_self.carbon:[[@LINE+8]]:18
          // CHECK:STDERR: ->     │           where (.Self as Z(.Self)) impls type;
          // CHECK:STDERR:        ·                  ┳━━━━━━━━━━━━━━━━
          // CHECK:STDERR:        ·                  ┗━━┫ error: cannot convert type `.Self` that implements
          // CHECK:STDERR:        ·                     ┃        `Extra & N` into type implementing `Z(.Self)`
          // CHECK:STDERR:        ·                     ┃        [ConversionFailureFacetToFacet]
          // CHECK:STDERR:        ╰────
          // CHECK:STDERR:
          where (.Self as Z(.Self)) impls type;

// --- fail_todo_incomplete_named_constraint_in_type_of_period_self_as_type.carbon
library "[[@TEST_NAME]]";

constraint N;
interface Extra {}
interface Z(T: type) {}
constraint GiveZ(T: N) {
  // Converts `.Self: N` to `type`.
  require impls Z(T);
}

// TODO: This hits conversion in `.Self` substitution and attempts to
// identify the type of `.Self`, which fails, and then we fail the
// conversion.
// CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_in_type_of_period_self_as_type.carbon:[[@LINE+12]]:11
// CHECK:STDERR:        │ constraint N;
// CHECK:STDERR:        ·            ┬
// CHECK:STDERR:        ·            ╰──┤ constraint was forward declared here
// CHECK:STDERR:        ·               │ [NamedConstraintForwardDeclaredHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ alias A = (
// CHECK:STDERR:        ·           ┳
// CHECK:STDERR:        ·           ┗━━┫ error: facet type `N` of `.Self` cannot be identified
// CHECK:STDERR:        ·              ┃        [PeriodSelfUnidentifiedFacetType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = (
            // This `where` Introduces `.Self: N` and constructs `Z(.Self)`
            // with a frozen `(Self: N) as type` conversion.
            (N where .Self impls GiveZ(.Self)) & Extra
          )
          // Introduces .Self: (N where ... & Extra). Then converts it to
          // `.Self: N` to construct `GiveZ(.Self)`, giving a facet value
          // `(.Self: N & Extra) as N`. Then that is further converted to
          // type for `Z`, giving `((.Self: N & Extra) as N) as type)`.
          //
          // If N was complete we could identify these types to see they
          // are both `(.Self: <N contents>) as type`
          // CHECK:STDERR:        ╭─┤ fail_todo_incomplete_named_constraint_in_type_of_period_self_as_type.carbon:[[@LINE+8]]:18
          // CHECK:STDERR: ->     │           where (.Self as Z(.Self)) impls type;
          // CHECK:STDERR:        ·                  ┳━━━━━━━━━━━━━━━━
          // CHECK:STDERR:        ·                  ┗━━┫ error: cannot convert type `.Self` that implements
          // CHECK:STDERR:        ·                     ┃        `Extra & N` into type implementing `Z(.Self)`
          // CHECK:STDERR:        ·                     ┃        [ConversionFailureFacetToFacet]
          // CHECK:STDERR:        ╰────
          // CHECK:STDERR:
          where (.Self as Z(.Self)) impls type;
