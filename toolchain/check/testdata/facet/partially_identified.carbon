// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/partially_identified.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/partially_identified.carbon

// --- fail_self_doesnt_meet_constraint.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface NeedsY(T: Y) {}
constraint W {
  // CHECK:STDERR:        ╭─┤ fail_self_doesnt_meet_constraint.carbon:[[@LINE+14]]:31
  // CHECK:STDERR:        │ interface NeedsY(T: Y) {}
  // CHECK:STDERR:        ·                  ──┬─
  // CHECK:STDERR:        ·                    ╰──┤ initializing generic parameter `T` declared here
  // CHECK:STDERR:        ·                       │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   extend require impls NeedsY(Self);
  // CHECK:STDERR:        ·                               ┳━━━
  // CHECK:STDERR:        ·                               ┗━━┫ error: cannot convert type `Self` that
  // CHECK:STDERR:        ·                                  ┃        implements `W` into type implementing
  // CHECK:STDERR:        ·                                  ┃        `Y`
  // CHECK:STDERR:        ·                                  ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  extend require impls NeedsY(Self);
}

// --- self_meets_constraint.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface NeedsY(T: Y) {}
constraint W {
  require impls Y;
  extend require impls NeedsY(Self);
}

fn F(generic w: W) {
  w as Y;
  w as NeedsY(w);
}

// --- self_meets_constraint_through_indirection.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface NeedsY(T: Y) {}
constraint GivesY {
  require impls Y;
}
constraint W {
  require impls GivesY;
  extend require impls NeedsY(Self);
}

fn F(generic w: W) {
  w as Y;
  w as NeedsY(w);
}

// --- self_in_constraint_specific_interface.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface NeedsY(T: Y) {}

// All types impl Y. This requires an impl lookup to find a witness, and it will
// be a symbolic witness for a symbolic self type.
impl forall [T: type] T as Y {}

constraint W {
  // Constructs a FacetValue of `Self as Y`, containing the impl lookup
  // instruction as its witness, which will be part of the generic definition of
  // this require.
  require impls NeedsY(Self);
}

class C {}
impl C as NeedsY(C) {}

fn G(generic w: W) {
  // The witness of NeedsY(Self) monomorphized by `w` must be the same as the
  // witness of `NeedsY(w)` constructed directly here in order for this to find
  // `NeedsY(w)` in the facet type `W`.
  w as NeedsY(w);
}

fn F() {
  // Further monomorphize `NeedsY(w)` to `NeedsY(C)`.
  G(C);
}

// --- facet_access_type_of_self_meets_constraint.carbon
library "[[@TEST_NAME]]";

class C(T: type) {}
class D {}

interface Y {}
interface NeedsY(T: Y) {}
constraint W {
  require C(Self) impls Y;
  require D impls NeedsY(C(Self));
}

fn F(generic w: W) {
  C(w) as Y;
  D as NeedsY(C(w));
}

// --- multiple_use_of_self.carbon
library "[[@TEST_NAME]]";

interface Y {}
interface NeedsY(T: Y) {}
interface NeedsNeedsY(T: Y, U: NeedsY(T)) {}
constraint W {
  require impls Y;
  // The identified facet type of Self is {Y}.
  extend require impls NeedsY(Self);
  // The identified facet type of Self is {Y, NeedsY}. Ensure we don't keep
  // seeing the previous identified facet type of Self.
  extend require impls NeedsNeedsY(Self, Self);
}

fn F(generic w: W) {
  w as Y;
  w as NeedsY(w);
}

// --- access_through_previous_require.carbon
library "[[@TEST_NAME]]";

interface Z { let Z0: type; }
interface Y {}
interface X {
  let X0: type;
  fn XF() -> X0;
}

class P(T: type) { adapt (); }

constraint M {
  require impls Z where .Z0 = {};
  require impls Y;
}
constraint N {
  require impls M;
  // The facts from M travel back to here.
  require impls X where .X0 = P(Self.(Z.Z0));
}

fn F(generic T: N) -> T.(X.X0) { return T.(X.XF)(); }

fn G() -> P({}) {
  class C {}
  impl C as Z where .Z0 = {} {}
  impl C as Y {}
  impl C as X where .X0 = P({}) {
    fn XF() -> P({}) { return () as P({}); }
  }
  return F(C);
}

// --- fail_impl_lookup_target_partially_identified.carbon
library "[[@TEST_NAME]]";

interface Z {}

interface X { let XZ: Z; }
constraint W {
  require impls Z;
  // Target of impl lookup can not be partially identified.
  // CHECK:STDERR:        ╭─┤ fail_impl_lookup_target_partially_identified.carbon:[[@LINE+13]]:32
  // CHECK:STDERR:        │ constraint W {
  // CHECK:STDERR:        · ───────┬──────
  // CHECK:STDERR:        ·        ╰──┤ constraint is incomplete within its definition
  // CHECK:STDERR:        ·           │ [NamedConstraintIncompleteWithinDefinition]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   require impls X where .XZ = (Self as (W & Z));
  // CHECK:STDERR:        ·                                ┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                ┗━━┫ error: facet type `Z & W` can not be
  // CHECK:STDERR:        ·                                   ┃        identified
  // CHECK:STDERR:        ·                                   ┃        [ImplLookupInUnidentifiedFacetType]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  require impls X where .XZ = (Self as (W & Z));
}

// --- convert_from_forward_declaration.carbon
library "[[@TEST_NAME]]";

interface Z {}
// The facet type `W` is partially identified as soon as it is declared.
// Converting from a facet requires its facet type to be at least partially
// identified, not fully identified.
constraint W;

fn F(generic T: W & Z) {
  T as Z;
}
