// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interface/final.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interface/final.carbon

// --- require_specific_impl_definition.carbon
//@include-in-dumps
library "[[@TEST_NAME]]";

interface I { fn F(); }
interface J {}

final impl forall [T: J] T as I { fn F() {} }

// This is creating an indirection where the `final impl` requires an indirect
// instantiation when the caller forms the specific `UseI(C)`.
fn UseI(generic T: I) { T.F(); }
fn UseJ(generic T: J) { UseI(T); }

class C {}
impl C as J {}
fn Use() { UseJ(C); }

// --- require_specific_impl_definition_from_symbolic_impl_in_class_definition.carbon
//@include-in-dumps
library "[[@TEST_NAME]]";

interface I { fn F(); }
interface J {}

final impl forall [T: J] T as I { fn F() {} }

class B(U: I) {
  alias B1 = U;
}

class C(V: J) {
  // Does `V as I` which finds a symbolic ImplWitness. This adds a dependency
  // edge on the `T as I` impl's specific definition with a specific arg of `V`.
  alias C1 = B(V).B1;
}

class D {}
impl D as J {}
fn Use() {
  // Forms `C(D)` specific which also makes the ImplWitness concrete We now
  // have a dependency on the `T as I` impl with a specific arg of `D`. Forming
  // this specific must resolve the specific definition of the `T as I` impl
  // before we try to access `F` in it.
  alias C1 = C(D).C1;
  // Access `F` from the `T as I` impl with a specific arg of `D`. Compound member
  // access avoids performing a fresh lookup which would give an extra chance for
  // the specific definition to be resolved.
  C1.(I.F)();
}

// --- require_specific_impl_definition_from_lookup_impl_witness_in_class_definition.carbon
//@include-in-dumps
library "[[@TEST_NAME]]";

interface I { fn F(); }
interface J {}

final impl forall [T: J] T as I { fn F() {} }

class C(U: I) {
  // This puts a LookupImplWitness for `U as I` in the eval block of C.
  alias C1 = U.F;
}

fn UseI(generic T: I) { C(T).C1(); }
fn UseJ(generic T: J) { UseI(T); }

class D {}
impl D as J {}
fn Use() {
  UseJ(D);
}

// --- require_specific_impl_definition_through_specific_instantiation.carbon
//@include-in-dumps
library "[[@TEST_NAME]]";

interface L { let L1: type; }
interface M {}
final impl forall [T: M] T as L where .L1 = () {}

interface Y { let Y1: L; }
class C(U: Y) {
  // This puts a LookupImplWitness for `U.Y1 as L` in the eval block of C.
  alias C1 = U.Y1.L1;
}

fn F(generic T: Y where .Y1 impls M) {
  // Forms a specific of C whose definition must be resolved in order to
  // perform member access to C1. The resolved specific evaluates a modified
  // LookupImplWitness (`U` substed with `T`) and finds a `final impl` for L.
  //
  // A dependency on a specific impl is a dependency on the specific impl's
  // definition. We used to create a new instruction at the time we found the
  // `final impl` to encode that dependency. But that instruction would end up
  // in the eval block of `F` which is incorrect. The dependency needs to resolve
  // the impl's specific definition again when a specific is applied to `C` and
  // `U` is replaced.
  C(T).C1;
}

// --- require_specific_impl_definition_from_inside_impl_definition.carbon
//@include-in-dumps
library "[[@TEST_NAME]]";

interface I;

class B(U: I) {
  alias B1 = U;
}

interface J {}
// Allow the decl of `B(V)` where `V impls J`.
final impl forall [T: J] T as I;

interface I {
  fn F();
  fn G(generic V: J) -> B(V);
}

final impl forall [T: J] T as I {
  fn F() {}
  // The return type `B(V)` forms an ImplWitness of `V as I` which refers to
  // the impl currently being defined. This introduces a dependency from the
  // declaration of G to the specific `T as I` ImplDecl definition with a
  // symbolic argument of `V`.
  fn G(generic V: J) -> B(V) {
    return {};
  }
}

// Used to call `G` in order to form the specific `B(D)`.
class C {}
impl C as J {}

class D {}
impl D as J {}

fn Use() {
  // This calls `G(D)` which forms the specific `B(D)` for the return type.
  // That does a `D as I` lookup to form a FacetValue with an ImplWitness
  // referring to the specific `T as I` ImplDecl with argument `D`. The alias
  // is the FacetValue holding that ImplWitness.
  //
  // The decl of G should has dependency on the specific ImplDecl such that
  // forming accessing the table of ImplWitness can use a resolved `T as I`
  // specific definition with its argument `D`.
  alias D_As_I = C.(I.G)(D).B1;
  // This accesses `F` from the witness table using the `ImplWitness` from
  // the return type of `G(D)`. That needs the specific definition referred
  // to by the `ImplWitness` to be resolved.
  D_As_I.(I.F)();
}

// CHECK:STDOUT: --- require_specific_impl_definition.carbon = $require_specific_impl_definition
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %I.type: type = facet_type <@I> [concrete]
// CHECK:STDOUT:   %Self.c2f: %I.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.845: type = fn_type @I.WithSelf.F, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.87d: %I.WithSelf.F.type.845 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.assoc_type: type = assoc_entity_type @I [concrete]
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, @I.WithSelf.%I.WithSelf.F.decl [concrete]
// CHECK:STDOUT:   %J.type: type = facet_type <@J> [concrete]
// CHECK:STDOUT:   %Self.76c: %J.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.4a2: type = pattern_type %J.type [concrete]
// CHECK:STDOUT:   %T.patt.f3e: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.473: %J.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.82e: type = facet_access_type %T.473 [symbolic]
// CHECK:STDOUT:   %.f3f: <witness> = impl_self_witness %T.473, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.0f4: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T.473) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.f1c: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.473) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.3c4: %T.as_type.as.I.impl.F.type.f1c = struct_value () [symbolic]
// CHECK:STDOUT:   %I.facet.d2d: %I.type = facet_value %T.as_type.82e, (%I.impl_witness.0f4) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.b83: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.a17: %I.WithSelf.F.type.b83 = struct_value () [symbolic]
// CHECK:STDOUT:   %pattern_type.f4e: type = pattern_type %I.type [concrete]
// CHECK:STDOUT:   %T.patt.2f5: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.93d: %I.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %UseI.type: type = fn_type @UseI [concrete]
// CHECK:STDOUT:   %UseI: %UseI.type = struct_value () [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.016: type = fn_type @I.WithSelf.F, @I.WithSelf(%T.93d) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.c09: %I.WithSelf.F.type.016 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.658: type = facet_access_type %T.93d [symbolic]
// CHECK:STDOUT:   %I.lookup_impl_witness: <witness> = lookup_impl_witness %T.93d, @I [symbolic]
// CHECK:STDOUT:   %.ea3: type = fn_type_with_self_type %I.WithSelf.F.type.016, %T.93d [symbolic]
// CHECK:STDOUT:   %impl.elem0: %.ea3 = impl_witness_access %I.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn: <specific function> = specific_impl_function %impl.elem0, @I.WithSelf.F(%T.93d) [symbolic]
// CHECK:STDOUT:   %UseJ.type: type = fn_type @UseJ [concrete]
// CHECK:STDOUT:   %UseJ: %UseJ.type = struct_value () [concrete]
// CHECK:STDOUT:   %UseI.specific_fn.3a1: <specific function> = specific_function %UseI, @UseI(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %.ffd: <witness> = impl_self_witness %C, @J [symbolic_self]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness @C.as.J.impl.%J.impl_witness_table [concrete]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %C, (%J.impl_witness) [concrete]
// CHECK:STDOUT:   %Use.type: type = fn_type @Use [concrete]
// CHECK:STDOUT:   %Use: %Use.type = struct_value () [concrete]
// CHECK:STDOUT:   %UseJ.specific_fn: <specific function> = specific_function %UseJ, @UseJ(%J.facet) [concrete]
// CHECK:STDOUT:   %.112: type = fn_type_with_self_type %I.WithSelf.F.type.b83, %I.facet.d2d [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn.164: <specific function> = specific_function %T.as_type.as.I.impl.F.3c4, @T.as_type.as.I.impl.F(%T.473) [symbolic]
// CHECK:STDOUT:   %.b7f: <witness> = impl_self_witness %C, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.ba3: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %I.facet.a1c: %I.type = facet_value %C, (%I.impl_witness.ba3) [concrete]
// CHECK:STDOUT:   %UseI.specific_fn.8e3: <specific function> = specific_function %UseI, @UseI(%I.facet.a1c) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.7ec: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.a1c) [concrete]
// CHECK:STDOUT:   %.d33: type = fn_type_with_self_type %I.WithSelf.F.type.7ec, %I.facet.a1c [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.132: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.906: %T.as_type.as.I.impl.F.type.132 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn.860: <specific function> = specific_function %T.as_type.as.I.impl.F.906, @T.as_type.as.I.impl.F(%J.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:     .J = %J.decl
// CHECK:STDOUT:     .UseI = %UseI.decl
// CHECK:STDOUT:     .UseJ = %UseJ.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .Use = %Use.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %I.decl: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   %J.decl: type = interface_decl @J [concrete = constants.%J.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.I.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc7_21.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %J.type = name_ref T, %T.loc7_21.2 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:     %T.as_type.loc7_26.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %.loc7_26: type = converted %T.ref, %T.as_type.loc7_26.2 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     %.loc7_23: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc7_21.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @T.as_type.as.I.impl.%.loc7_26, @I [symbolic = @T.as_type.as.I.impl.%.loc7_33 (constants.%.f3f)]
// CHECK:STDOUT:   %UseI.decl: %UseI.type = fn_decl @UseI [concrete = constants.%UseI] {
// CHECK:STDOUT:     %T.patt.loc11_18.1: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_18.2 (constants.%T.patt.2f5)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc11_20: type = splice_block %I.ref [concrete = constants.%I.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc11_18.2: %I.type = symbolic_binding T, 0 [symbolic = %T.loc11_18.1 (constants.%T.93d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %UseJ.decl: %UseJ.type = fn_decl @UseJ [concrete = constants.%UseJ] {
// CHECK:STDOUT:     %T.patt.loc12_18.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_18.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc12_20: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc12_18.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc12_18.1 (constants.%T.473)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @C.as.J.impl [concrete] {} {
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc15: <witness> = impl_self_witness @C.as.J.impl.%C.ref, @J [symbolic_self = constants.%.ffd]
// CHECK:STDOUT:   %Use.decl: %Use.type = fn_decl @Use [concrete = constants.%Use] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = constants.%Self.c2f]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %I.WithSelf.F.decl: @I.WithSelf.%I.WithSelf.F.type (%I.WithSelf.F.type.845) = fn_decl @I.WithSelf.F [symbolic = @I.WithSelf.%I.WithSelf.F (constants.%I.WithSelf.F.87d)] {} {}
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, %I.WithSelf.F.decl [concrete = constants.%assoc0]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .F = @I.WithSelf.%assoc0
// CHECK:STDOUT:   witness = (@I.WithSelf.%I.WithSelf.F.decl)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @J {
// CHECK:STDOUT:   %Self: %J.type = symbolic_binding Self, 0 [symbolic = constants.%Self.76c]
// CHECK:STDOUT:   %J.WithSelf.decl = interface_with_self_decl @J [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as_type.as.I.impl(%T.loc7_21.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc7_21.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   %T.loc7_21.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:   %T.as_type.loc7_26.1: type = facet_access_type %T.loc7_21.1 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:   %.loc7_33: <witness> = impl_self_witness %T.loc7_21.1, @I [symbolic = %.loc7_33 (constants.%.f3f)]
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %T.as_type.as.I.impl.F.type (constants.%T.as_type.as.I.impl.F.type.f1c)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = struct_value () [symbolic = %T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %.loc7_26 as %I.ref {
// CHECK:STDOUT:     %T.as_type.as.I.impl.F.decl: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = fn_decl @T.as_type.as.I.impl.F [symbolic = @T.as_type.as.I.impl.%T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)] {} {}
// CHECK:STDOUT:     %I.impl_witness_table = impl_witness_table (%T.as_type.as.I.impl.F.decl), @T.as_type.as.I.impl [concrete]
// CHECK:STDOUT:     %I.impl_witness.loc7_33.1: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(constants.%T.473) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .F = %T.as_type.as.I.impl.F.decl
// CHECK:STDOUT:     extend %I.ref
// CHECK:STDOUT:     witness = %I.impl_witness.loc7_33.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @C.as.J.impl: %C.ref as %J.ref {
// CHECK:STDOUT:   %J.impl_witness_table = impl_witness_table (), @C.as.J.impl [concrete]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness %J.impl_witness_table [concrete = constants.%J.impl_witness]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %J.ref
// CHECK:STDOUT:   witness = %J.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.F(@I.%Self: %I.type) {
// CHECK:STDOUT:   fn();
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @T.as_type.as.I.impl.F(@T.as_type.as.I.impl.%T.loc7_21.2: %J.type) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @UseI(%T.loc11_18.2: %I.type) {
// CHECK:STDOUT:   %T.patt.loc11_18.2: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc11_18.2 (constants.%T.patt.2f5)]
// CHECK:STDOUT:   %T.loc11_18.1: %I.type = symbolic_binding T, 0 [symbolic = %T.loc11_18.1 (constants.%T.93d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc11_26.2: type = facet_access_type %T.loc11_18.1 [symbolic = %T.as_type.loc11_26.2 (constants.%T.as_type.658)]
// CHECK:STDOUT:   %I.WithSelf.F.type: type = fn_type @I.WithSelf.F, @I.WithSelf(%T.loc11_18.1) [symbolic = %I.WithSelf.F.type (constants.%I.WithSelf.F.type.016)]
// CHECK:STDOUT:   %.loc11_26.2: type = fn_type_with_self_type %I.WithSelf.F.type, %T.loc11_18.1 [symbolic = %.loc11_26.2 (constants.%.ea3)]
// CHECK:STDOUT:   %I.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc11_18.1, @I [symbolic = %I.lookup_impl_witness (constants.%I.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc11_26.2: @UseI.%.loc11_26.2 (%.ea3) = impl_witness_access %I.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc11_26.2 (constants.%impl.elem0)]
// CHECK:STDOUT:   %specific_impl_fn.loc11_26.2: <specific function> = specific_impl_function %impl.elem0.loc11_26.2, @I.WithSelf.F(%T.loc11_18.1) [symbolic = %specific_impl_fn.loc11_26.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %T.ref: %I.type = name_ref T, %T.loc11_18.2 [symbolic = %T.loc11_18.1 (constants.%T.93d)]
// CHECK:STDOUT:     %T.as_type.loc11_26.1: type = facet_access_type %T.ref [symbolic = %T.as_type.loc11_26.2 (constants.%T.as_type.658)]
// CHECK:STDOUT:     %.loc11_26.1: type = converted %T.ref, %T.as_type.loc11_26.1 [symbolic = %T.as_type.loc11_26.2 (constants.%T.as_type.658)]
// CHECK:STDOUT:     %F.ref: %I.assoc_type = name_ref F, @I.WithSelf.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:     %impl.elem0.loc11_26.1: @UseI.%.loc11_26.2 (%.ea3) = impl_witness_access constants.%I.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc11_26.2 (constants.%impl.elem0)]
// CHECK:STDOUT:     %specific_impl_fn.loc11_26.1: <specific function> = specific_impl_function %impl.elem0.loc11_26.1, @I.WithSelf.F(constants.%T.93d) [symbolic = %specific_impl_fn.loc11_26.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:     %I.WithSelf.F.call: init %empty_tuple.type = call %specific_impl_fn.loc11_26.1()
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @UseJ(%T.loc12_18.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc12_18.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_18.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   %T.loc12_18.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc12_18.1 (constants.%T.473)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc12_31.2: type = facet_access_type %T.loc12_18.1 [symbolic = %T.as_type.loc12_31.2 (constants.%T.as_type.82e)]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T.loc12_18.1) [symbolic = %I.impl_witness (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:   %I.facet.loc12_31.2: %I.type = facet_value %T.as_type.loc12_31.2, (%I.impl_witness) [symbolic = %I.facet.loc12_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:   %UseI.specific_fn.loc12_25.2: <specific function> = specific_function constants.%UseI, @UseI(%I.facet.loc12_31.2) [symbolic = %UseI.specific_fn.loc12_25.2 (constants.%UseI.specific_fn.3a1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %UseI.ref: %UseI.type = name_ref UseI, file.%UseI.decl [concrete = constants.%UseI]
// CHECK:STDOUT:     %T.ref: %J.type = name_ref T, %T.loc12_18.2 [symbolic = %T.loc12_18.1 (constants.%T.473)]
// CHECK:STDOUT:     %T.as_type.loc12_31.1: type = facet_access_type %T.ref [symbolic = %T.as_type.loc12_31.2 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %I.facet.loc12_31.1: %I.type = facet_value %T.as_type.loc12_31.1, (constants.%I.impl_witness.0f4) [symbolic = %I.facet.loc12_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:     %.loc12_31: %I.type = converted %T.ref, %I.facet.loc12_31.1 [symbolic = %I.facet.loc12_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:     %UseI.specific_fn.loc12_25.1: <specific function> = specific_function %UseI.ref, @UseI(constants.%I.facet.d2d) [symbolic = %UseI.specific_fn.loc12_25.2 (constants.%UseI.specific_fn.3a1)]
// CHECK:STDOUT:     %UseI.call: init %empty_tuple.type = call %UseI.specific_fn.loc12_25.1()
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Use() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %UseJ.ref: %UseJ.type = name_ref UseJ, file.%UseJ.decl [concrete = constants.%UseJ]
// CHECK:STDOUT:   %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %C.ref, (constants.%J.impl_witness) [concrete = constants.%J.facet]
// CHECK:STDOUT:   %.loc16: %J.type = converted %C.ref, %J.facet [concrete = constants.%J.facet]
// CHECK:STDOUT:   %UseJ.specific_fn: <specific function> = specific_function %UseJ.ref, @UseJ(constants.%J.facet) [concrete = constants.%UseJ.specific_fn]
// CHECK:STDOUT:   %UseJ.call: init %empty_tuple.type = call %UseJ.specific_fn()
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self.c2f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.845
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%Self.c2f) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%Self.76c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%T.473) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%T.473
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%T.as_type.82e
// CHECK:STDOUT:   %.loc7_33 => constants.%.f3f
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.0f4
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.f1c
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%T.473) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.d2d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.d2d
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.a17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.d2d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%T.93d) {
// CHECK:STDOUT:   %T.patt.loc11_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc11_18.1 => constants.%T.93d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%T.93d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%T.93d
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.016
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.c09
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%T.93d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseJ(constants.%T.473) {
// CHECK:STDOUT:   %T.patt.loc12_18.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc12_18.1 => constants.%T.473
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%I.facet.d2d) {
// CHECK:STDOUT:   %T.patt.loc11_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc11_18.1 => constants.%I.facet.d2d
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc11_26.2 => constants.%T.as_type.82e
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %.loc11_26.2 => constants.%.112
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.impl_witness.0f4
// CHECK:STDOUT:   %impl.elem0.loc11_26.2 => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT:   %specific_impl_fn.loc11_26.2 => constants.%T.as_type.as.I.impl.F.specific_fn.164
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseJ(constants.%J.facet) {
// CHECK:STDOUT:   %T.patt.loc12_18.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc12_18.1 => constants.%J.facet
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc12_31.2 => constants.%C
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.ba3
// CHECK:STDOUT:   %I.facet.loc12_31.2 => constants.%I.facet.a1c
// CHECK:STDOUT:   %UseI.specific_fn.loc12_25.2 => constants.%UseI.specific_fn.8e3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%J.facet) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%J.facet
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%C
// CHECK:STDOUT:   %.loc7_33 => constants.%.b7f
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.ba3
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.132
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.906
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%I.facet.a1c) {
// CHECK:STDOUT:   %T.patt.loc11_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc11_18.1 => constants.%I.facet.a1c
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc11_26.2 => constants.%C
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.7ec
// CHECK:STDOUT:   %.loc11_26.2 => constants.%.d33
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.impl_witness.ba3
// CHECK:STDOUT:   %impl.elem0.loc11_26.2 => constants.%T.as_type.as.I.impl.F.906
// CHECK:STDOUT:   %specific_impl_fn.loc11_26.2 => constants.%T.as_type.as.I.impl.F.specific_fn.860
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.a1c) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.a1c) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- require_specific_impl_definition_from_symbolic_impl_in_class_definition.carbon = $require_specific_impl_definition_from_symbolic_impl_in_class_definition
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %I.type: type = facet_type <@I> [concrete]
// CHECK:STDOUT:   %Self.c2f: %I.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.845: type = fn_type @I.WithSelf.F, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.87d: %I.WithSelf.F.type.845 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.assoc_type: type = assoc_entity_type @I [concrete]
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, @I.WithSelf.%I.WithSelf.F.decl [concrete]
// CHECK:STDOUT:   %J.type: type = facet_type <@J> [concrete]
// CHECK:STDOUT:   %Self.76c: %J.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.4a2: type = pattern_type %J.type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T: %J.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T [symbolic]
// CHECK:STDOUT:   %.f3f3a7.1: <witness> = impl_self_witness %T, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.0f47b6.1: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.f1c: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.3c4: %T.as_type.as.I.impl.F.type.f1c = struct_value () [symbolic]
// CHECK:STDOUT:   %I.facet.d2d562.1: %I.type = facet_value %T.as_type, (%I.impl_witness.0f47b6.1) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.b83: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.d2d562.1) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.a17: %I.WithSelf.F.type.b83 = struct_value () [symbolic]
// CHECK:STDOUT:   %pattern_type.f4e: type = pattern_type %I.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %I.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %B.type: type = parameterized_class_name_type @B [concrete]
// CHECK:STDOUT:   %B.generic: %B.type = struct_value () [concrete]
// CHECK:STDOUT:   %B.9f5: type = class_type @B, @B(%U) [symbolic]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %V.patt: %pattern_type.4a2 = symbolic_binding_pattern V, 0 [symbolic]
// CHECK:STDOUT:   %V: %J.type = symbolic_binding V, 0 [symbolic]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.81f: type = class_type @C, @C(%V) [symbolic]
// CHECK:STDOUT:   %V.as_type: type = facet_access_type %V [symbolic]
// CHECK:STDOUT:   %.f3f3a7.2: <witness> = impl_self_witness %V, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.0f47b6.2: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%V) [symbolic]
// CHECK:STDOUT:   %I.facet.d2d562.2: %I.type = facet_value %V.as_type, (%I.impl_witness.0f47b6.2) [symbolic]
// CHECK:STDOUT:   %B.174: type = class_type @B, @B(%I.facet.d2d562.2) [symbolic]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %B.174 [symbolic]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %.b77: <witness> = impl_self_witness %D, @J [symbolic_self]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness @D.as.J.impl.%J.impl_witness_table [concrete]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %D, (%J.impl_witness) [concrete]
// CHECK:STDOUT:   %Use.type: type = fn_type @Use [concrete]
// CHECK:STDOUT:   %Use: %Use.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.e2c: type = class_type @C, @C(%J.facet) [concrete]
// CHECK:STDOUT:   %.393: <witness> = impl_self_witness %D, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.17b: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %I.facet.580: %I.type = facet_value %D, (%I.impl_witness.17b) [concrete]
// CHECK:STDOUT:   %B.5fd: type = class_type @B, @B(%I.facet.580) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.9ce: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.580) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.28c: %I.WithSelf.F.type.9ce = struct_value () [concrete]
// CHECK:STDOUT:   %.e3e: type = fn_type_with_self_type %I.WithSelf.F.type.9ce, %I.facet.580 [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.927: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.bdc: %T.as_type.as.I.impl.F.type.927 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn: <specific function> = specific_function %T.as_type.as.I.impl.F.bdc, @T.as_type.as.I.impl.F(%J.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:     .J = %J.decl
// CHECK:STDOUT:     .B = %B.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .D = %D.decl
// CHECK:STDOUT:     .Use = %Use.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %I.decl: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   %J.decl: type = interface_decl @J [concrete = constants.%J.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.I.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc7_21.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %J.type = name_ref T, %T.loc7_21.2 [symbolic = %T.loc7_21.1 (constants.%T)]
// CHECK:STDOUT:     %T.as_type.loc7_26.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc7_26: type = converted %T.ref, %T.as_type.loc7_26.2 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     %.loc7_23: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc7_21.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @T.as_type.as.I.impl.%.loc7_26, @I [symbolic = @T.as_type.as.I.impl.%.loc7_33 (constants.%.f3f3a7.1)]
// CHECK:STDOUT:   %B.decl: %B.type = class_decl @B [concrete = constants.%B.generic] {
// CHECK:STDOUT:     %U.patt.loc9_10.1: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc9: type = splice_block %I.ref [concrete = constants.%I.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc9_10.2: %I.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %C.decl: %C.type = class_decl @C [concrete = constants.%C.generic] {
// CHECK:STDOUT:     %V.patt.loc13_10.1: %pattern_type.4a2 = symbolic_binding_pattern V, 0 [symbolic = %V.patt.loc13_10.2 (constants.%V.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc13: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %V.loc13_10.2: %J.type = symbolic_binding V, 0 [symbolic = %V.loc13_10.1 (constants.%V)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %D.decl: type = class_decl @D [concrete = constants.%D] {} {}
// CHECK:STDOUT:   impl_decl @D.as.J.impl [concrete] {} {
// CHECK:STDOUT:     %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc20: <witness> = impl_self_witness @D.as.J.impl.%D.ref, @J [symbolic_self = constants.%.b77]
// CHECK:STDOUT:   %Use.decl: %Use.type = fn_decl @Use [concrete = constants.%Use] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = constants.%Self.c2f]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %I.WithSelf.F.decl: @I.WithSelf.%I.WithSelf.F.type (%I.WithSelf.F.type.845) = fn_decl @I.WithSelf.F [symbolic = @I.WithSelf.%I.WithSelf.F (constants.%I.WithSelf.F.87d)] {} {}
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, %I.WithSelf.F.decl [concrete = constants.%assoc0]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .F = @I.WithSelf.%assoc0
// CHECK:STDOUT:   witness = (@I.WithSelf.%I.WithSelf.F.decl)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @J {
// CHECK:STDOUT:   %Self: %J.type = symbolic_binding Self, 0 [symbolic = constants.%Self.76c]
// CHECK:STDOUT:   %J.WithSelf.decl = interface_with_self_decl @J [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as_type.as.I.impl(%T.loc7_21.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc7_21.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc7_21.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T)]
// CHECK:STDOUT:   %T.as_type.loc7_26.1: type = facet_access_type %T.loc7_21.1 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %.loc7_33: <witness> = impl_self_witness %T.loc7_21.1, @I [symbolic = %.loc7_33 (constants.%.f3f3a7.1)]
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f47b6.1)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %T.as_type.as.I.impl.F.type (constants.%T.as_type.as.I.impl.F.type.f1c)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = struct_value () [symbolic = %T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %.loc7_26 as %I.ref {
// CHECK:STDOUT:     %T.as_type.as.I.impl.F.decl: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = fn_decl @T.as_type.as.I.impl.F [symbolic = @T.as_type.as.I.impl.%T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)] {} {}
// CHECK:STDOUT:     %I.impl_witness_table = impl_witness_table (%T.as_type.as.I.impl.F.decl), @T.as_type.as.I.impl [concrete]
// CHECK:STDOUT:     %I.impl_witness.loc7_33.1: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(constants.%T) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f47b6.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .F = %T.as_type.as.I.impl.F.decl
// CHECK:STDOUT:     extend %I.ref
// CHECK:STDOUT:     witness = %I.impl_witness.loc7_33.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @D.as.J.impl: %D.ref as %J.ref {
// CHECK:STDOUT:   %J.impl_witness_table = impl_witness_table (), @D.as.J.impl [concrete]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness %J.impl_witness_table [concrete = constants.%J.impl_witness]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %J.ref
// CHECK:STDOUT:   witness = %J.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @B1(@B.%U.loc9_10.2: %I.type) {
// CHECK:STDOUT:   alias = %U.ref in {
// CHECK:STDOUT:     %U.ref: %I.type = name_ref U, @B.%U.loc9_10.2 [symbolic = @B.%U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @C1.loc16(@C.%V.loc13_10.2: %J.type) {
// CHECK:STDOUT:   alias = %B1.ref in {
// CHECK:STDOUT:     %B.ref: %B.type = name_ref B, file.%B.decl [concrete = constants.%B.generic]
// CHECK:STDOUT:     %V.ref: %J.type = name_ref V, @C.%V.loc13_10.2 [symbolic = @C.%V.loc13_10.1 (constants.%V)]
// CHECK:STDOUT:     %V.as_type: type = facet_access_type %V.ref [symbolic = @C.%V.as_type (constants.%V.as_type)]
// CHECK:STDOUT:     %I.facet: %I.type = facet_value %V.as_type, (constants.%I.impl_witness.0f47b6.2) [symbolic = @C.%I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:     %.loc16_17: %I.type = converted %V.ref, %I.facet [symbolic = @C.%I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:     %B: type = class_type @B, @B(constants.%I.facet.d2d562.2) [symbolic = @C.%B (constants.%B.174)]
// CHECK:STDOUT:     %.loc16_18: %I.type = specific_constant @B.%B1.decl, @B(constants.%I.facet.d2d562.2) [symbolic = @C.%I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:     %B1.ref: %I.type = name_ref B1, %.loc16_18 [symbolic = @C.%I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @C1.loc26 = %C1.ref in {
// CHECK:STDOUT:   %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:   %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %D.ref, (constants.%J.impl_witness) [concrete = constants.%J.facet]
// CHECK:STDOUT:   %.loc26_17: %J.type = converted %D.ref, %J.facet [concrete = constants.%J.facet]
// CHECK:STDOUT:   %C: type = class_type @C, @C(constants.%J.facet) [concrete = constants.%C.e2c]
// CHECK:STDOUT:   %.loc26_18: %I.type = specific_constant @C.%C1.decl, @C(constants.%J.facet) [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %C1.ref: %I.type = name_ref C1, %.loc26_18 [concrete = constants.%I.facet.580]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @B(%U.loc9_10.2: %I.type) {
// CHECK:STDOUT:   %U.patt.loc9_10.2: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc9_10.1: %I.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %B1.decl: %I.type = alias_decl @B1 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%B.9f5
// CHECK:STDOUT:     .U = <poisoned>
// CHECK:STDOUT:     .B1 = %B1.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @C(%V.loc13_10.2: %J.type) {
// CHECK:STDOUT:   %V.patt.loc13_10.2: %pattern_type.4a2 = symbolic_binding_pattern V, 0 [symbolic = %V.patt.loc13_10.2 (constants.%V.patt)]
// CHECK:STDOUT:   %V.loc13_10.1: %J.type = symbolic_binding V, 0 [symbolic = %V.loc13_10.1 (constants.%V)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %V.as_type: type = facet_access_type %V.loc13_10.1 [symbolic = %V.as_type (constants.%V.as_type)]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%V.loc13_10.1) [symbolic = %I.impl_witness (constants.%I.impl_witness.0f47b6.2)]
// CHECK:STDOUT:   %I.facet: %I.type = facet_value %V.as_type, (%I.impl_witness) [symbolic = %I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:   %B: type = class_type @B, @B(%I.facet) [symbolic = %B (constants.%B.174)]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %B [symbolic = %require_complete (constants.%require_complete)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %C1.decl: %I.type = alias_decl @C1.loc16 [symbolic = %I.facet (constants.%I.facet.d2d562.2)]
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%C.81f
// CHECK:STDOUT:     .B = <poisoned>
// CHECK:STDOUT:     .V = <poisoned>
// CHECK:STDOUT:     .C1 = %C1.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @D {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%D
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.F(@I.%Self: %I.type) {
// CHECK:STDOUT:   fn();
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @T.as_type.as.I.impl.F(@T.as_type.as.I.impl.%T.loc7_21.2: %J.type) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Use() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %C1.decl: %I.type = alias_decl @C1.loc26 [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %C1.ref: %I.type = name_ref C1, %C1.decl [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:   %F.ref: %I.assoc_type = name_ref F, @I.WithSelf.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:   %impl.elem0: %.e3e = impl_witness_access constants.%I.impl_witness.17b, element0 [concrete = constants.%T.as_type.as.I.impl.F.bdc]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @T.as_type.as.I.impl.F(constants.%J.facet) [concrete = constants.%T.as_type.as.I.impl.F.specific_fn]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.call: init %empty_tuple.type = call %specific_fn()
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self.c2f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.845
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%Self.c2f) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%Self.76c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%T) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%T
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %.loc7_33 => constants.%.f3f3a7.1
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.0f47b6.1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.f1c
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%T) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.d2d562.1) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.d2d562.1
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.a17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.d2d562.1) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%U
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B1(constants.%U) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%V) {
// CHECK:STDOUT:   %V.patt.loc13_10.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc13_10.1 => constants.%V
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C1.loc16(constants.%V) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%V) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%V
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%V.as_type
// CHECK:STDOUT:   %.loc7_33 => constants.%.f3f3a7.2
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.0f47b6.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%I.facet.d2d562.2) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%I.facet.d2d562.2
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%J.facet) {
// CHECK:STDOUT:   %V.patt.loc13_10.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc13_10.1 => constants.%J.facet
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %V.as_type => constants.%D
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.17b
// CHECK:STDOUT:   %I.facet => constants.%I.facet.580
// CHECK:STDOUT:   %B => constants.%B.5fd
// CHECK:STDOUT:   %require_complete => constants.%complete_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%J.facet) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%J.facet
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%D
// CHECK:STDOUT:   %.loc7_33 => constants.%.393
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.17b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.927
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.bdc
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%I.facet.580) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%I.facet.580
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.580) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.580
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.9ce
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.28c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- require_specific_impl_definition_from_lookup_impl_witness_in_class_definition.carbon = $require_specific_impl_definition_from_lookup_impl_witness_in_class_definition
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %I.type: type = facet_type <@I> [concrete]
// CHECK:STDOUT:   %Self.c2f: %I.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.845: type = fn_type @I.WithSelf.F, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.87d: %I.WithSelf.F.type.845 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.assoc_type: type = assoc_entity_type @I [concrete]
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, @I.WithSelf.%I.WithSelf.F.decl [concrete]
// CHECK:STDOUT:   %J.type: type = facet_type <@J> [concrete]
// CHECK:STDOUT:   %Self.76c: %J.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.4a2: type = pattern_type %J.type [concrete]
// CHECK:STDOUT:   %T.patt.f3e: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.473: %J.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.82e: type = facet_access_type %T.473 [symbolic]
// CHECK:STDOUT:   %.f3f: <witness> = impl_self_witness %T.473, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.0f4: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T.473) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.f1c: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.473) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.3c4: %T.as_type.as.I.impl.F.type.f1c = struct_value () [symbolic]
// CHECK:STDOUT:   %I.facet.d2d: %I.type = facet_value %T.as_type.82e, (%I.impl_witness.0f4) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.b83: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.a17: %I.WithSelf.F.type.b83 = struct_value () [symbolic]
// CHECK:STDOUT:   %pattern_type.f4e: type = pattern_type %I.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %I.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.25e4d4.1: type = class_type @C, @C(%U) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.0163a3.1: type = fn_type @I.WithSelf.F, @I.WithSelf(%U) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.c09: %I.WithSelf.F.type.0163a3.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U [symbolic]
// CHECK:STDOUT:   %I.lookup_impl_witness.6d421a.1: <witness> = lookup_impl_witness %U, @I [symbolic]
// CHECK:STDOUT:   %.ea3c36.1: type = fn_type_with_self_type %I.WithSelf.F.type.0163a3.1, %U [symbolic]
// CHECK:STDOUT:   %impl.elem0.c0060b.1: %.ea3c36.1 = impl_witness_access %I.lookup_impl_witness.6d421a.1, element0 [symbolic]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %T.patt.2f5: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.93d: %I.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %UseI.type: type = fn_type @UseI [concrete]
// CHECK:STDOUT:   %UseI: %UseI.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.25e4d4.2: type = class_type @C, @C(%T.93d) [symbolic]
// CHECK:STDOUT:   %T.as_type.658: type = facet_access_type %T.93d [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.0163a3.2: type = fn_type @I.WithSelf.F, @I.WithSelf(%T.93d) [symbolic]
// CHECK:STDOUT:   %.ea3c36.2: type = fn_type_with_self_type %I.WithSelf.F.type.0163a3.2, %T.93d [symbolic]
// CHECK:STDOUT:   %I.lookup_impl_witness.6d421a.2: <witness> = lookup_impl_witness %T.93d, @I [symbolic]
// CHECK:STDOUT:   %impl.elem0.c0060b.2: %.ea3c36.2 = impl_witness_access %I.lookup_impl_witness.6d421a.2, element0 [symbolic]
// CHECK:STDOUT:   %require_complete.1e7: <witness> = require_complete_type %C.25e4d4.2 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn: <specific function> = specific_impl_function %impl.elem0.c0060b.2, @I.WithSelf.F(%T.93d) [symbolic]
// CHECK:STDOUT:   %UseJ.type: type = fn_type @UseJ [concrete]
// CHECK:STDOUT:   %UseJ: %UseJ.type = struct_value () [concrete]
// CHECK:STDOUT:   %UseI.specific_fn.3a1: <specific function> = specific_function %UseI, @UseI(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %.b77: <witness> = impl_self_witness %D, @J [symbolic_self]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness @D.as.J.impl.%J.impl_witness_table [concrete]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %D, (%J.impl_witness) [concrete]
// CHECK:STDOUT:   %Use.type: type = fn_type @Use [concrete]
// CHECK:STDOUT:   %Use: %Use.type = struct_value () [concrete]
// CHECK:STDOUT:   %UseJ.specific_fn: <specific function> = specific_function %UseJ, @UseJ(%J.facet) [concrete]
// CHECK:STDOUT:   %C.d33: type = class_type @C, @C(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %require_complete.173: <witness> = require_complete_type %C.d33 [symbolic]
// CHECK:STDOUT:   %.112: type = fn_type_with_self_type %I.WithSelf.F.type.b83, %I.facet.d2d [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn.164: <specific function> = specific_function %T.as_type.as.I.impl.F.3c4, @T.as_type.as.I.impl.F(%T.473) [symbolic]
// CHECK:STDOUT:   %.393: <witness> = impl_self_witness %D, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.17b: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %I.facet.580: %I.type = facet_value %D, (%I.impl_witness.17b) [concrete]
// CHECK:STDOUT:   %UseI.specific_fn.f93: <specific function> = specific_function %UseI, @UseI(%I.facet.580) [concrete]
// CHECK:STDOUT:   %C.ec2: type = class_type @C, @C(%I.facet.580) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.9ce: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.580) [concrete]
// CHECK:STDOUT:   %.e3e: type = fn_type_with_self_type %I.WithSelf.F.type.9ce, %I.facet.580 [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.927: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%J.facet) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.bdc: %T.as_type.as.I.impl.F.type.927 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn.9e3: <specific function> = specific_function %T.as_type.as.I.impl.F.bdc, @T.as_type.as.I.impl.F(%J.facet) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:     .J = %J.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .UseI = %UseI.decl
// CHECK:STDOUT:     .UseJ = %UseJ.decl
// CHECK:STDOUT:     .D = %D.decl
// CHECK:STDOUT:     .Use = %Use.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %I.decl: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   %J.decl: type = interface_decl @J [concrete = constants.%J.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.I.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc7_21.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %J.type = name_ref T, %T.loc7_21.2 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:     %T.as_type.loc7_26.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %.loc7_26: type = converted %T.ref, %T.as_type.loc7_26.2 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     %.loc7_23: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc7_21.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7: <witness> = impl_self_witness @T.as_type.as.I.impl.%.loc7_26, @I [symbolic = @T.as_type.as.I.impl.%.loc7_33 (constants.%.f3f)]
// CHECK:STDOUT:   %C.decl: %C.type = class_decl @C [concrete = constants.%C.generic] {
// CHECK:STDOUT:     %U.patt.loc9_10.1: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc9: type = splice_block %I.ref [concrete = constants.%I.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc9_10.2: %I.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %UseI.decl: %UseI.type = fn_decl @UseI [concrete = constants.%UseI] {
// CHECK:STDOUT:     %T.patt.loc14_18.1: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_18.2 (constants.%T.patt.2f5)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc14_20: type = splice_block %I.ref [concrete = constants.%I.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc14_18.2: %I.type = symbolic_binding T, 0 [symbolic = %T.loc14_18.1 (constants.%T.93d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %UseJ.decl: %UseJ.type = fn_decl @UseJ [concrete = constants.%UseJ] {
// CHECK:STDOUT:     %T.patt.loc15_18.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_18.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc15_20: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc15_18.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc15_18.1 (constants.%T.473)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %D.decl: type = class_decl @D [concrete = constants.%D] {} {}
// CHECK:STDOUT:   impl_decl @D.as.J.impl [concrete] {} {
// CHECK:STDOUT:     %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc18: <witness> = impl_self_witness @D.as.J.impl.%D.ref, @J [symbolic_self = constants.%.b77]
// CHECK:STDOUT:   %Use.decl: %Use.type = fn_decl @Use [concrete = constants.%Use] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = constants.%Self.c2f]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %I.WithSelf.F.decl: @I.WithSelf.%I.WithSelf.F.type (%I.WithSelf.F.type.845) = fn_decl @I.WithSelf.F [symbolic = @I.WithSelf.%I.WithSelf.F (constants.%I.WithSelf.F.87d)] {} {}
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, %I.WithSelf.F.decl [concrete = constants.%assoc0]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .F = @I.WithSelf.%assoc0
// CHECK:STDOUT:   witness = (@I.WithSelf.%I.WithSelf.F.decl)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @J {
// CHECK:STDOUT:   %Self: %J.type = symbolic_binding Self, 0 [symbolic = constants.%Self.76c]
// CHECK:STDOUT:   %J.WithSelf.decl = interface_with_self_decl @J [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as_type.as.I.impl(%T.loc7_21.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc7_21.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc7_21.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   %T.loc7_21.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc7_21.1 (constants.%T.473)]
// CHECK:STDOUT:   %T.as_type.loc7_26.1: type = facet_access_type %T.loc7_21.1 [symbolic = %T.as_type.loc7_26.1 (constants.%T.as_type.82e)]
// CHECK:STDOUT:   %.loc7_33: <witness> = impl_self_witness %T.loc7_21.1, @I [symbolic = %.loc7_33 (constants.%.f3f)]
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.loc7_21.1) [symbolic = %T.as_type.as.I.impl.F.type (constants.%T.as_type.as.I.impl.F.type.f1c)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = struct_value () [symbolic = %T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %.loc7_26 as %I.ref {
// CHECK:STDOUT:     %T.as_type.as.I.impl.F.decl: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = fn_decl @T.as_type.as.I.impl.F [symbolic = @T.as_type.as.I.impl.%T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)] {} {}
// CHECK:STDOUT:     %I.impl_witness_table = impl_witness_table (%T.as_type.as.I.impl.F.decl), @T.as_type.as.I.impl [concrete]
// CHECK:STDOUT:     %I.impl_witness.loc7_33.1: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(constants.%T.473) [symbolic = %I.impl_witness.loc7_33.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .F = %T.as_type.as.I.impl.F.decl
// CHECK:STDOUT:     extend %I.ref
// CHECK:STDOUT:     witness = %I.impl_witness.loc7_33.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @D.as.J.impl: %D.ref as %J.ref {
// CHECK:STDOUT:   %J.impl_witness_table = impl_witness_table (), @D.as.J.impl [concrete]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness %J.impl_witness_table [concrete = constants.%J.impl_witness]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %J.ref
// CHECK:STDOUT:   witness = %J.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @C1(@C.%U.loc9_10.2: %I.type) {
// CHECK:STDOUT:   alias = %impl.elem0 in {
// CHECK:STDOUT:     %U.ref: %I.type = name_ref U, @C.%U.loc9_10.2 [symbolic = @C.%U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:     %U.as_type: type = facet_access_type %U.ref [symbolic = @C.%U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:     %.loc11: type = converted %U.ref, %U.as_type [symbolic = @C.%U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:     %F.ref: %I.assoc_type = name_ref F, @I.WithSelf.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:     %impl.elem0: @C.%.loc11 (%.ea3c36.1) = impl_witness_access constants.%I.lookup_impl_witness.6d421a.1, element0 [symbolic = @C.%impl.elem0 (constants.%impl.elem0.c0060b.1)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @C(%U.loc9_10.2: %I.type) {
// CHECK:STDOUT:   %U.patt.loc9_10.2: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc9_10.1: %I.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U.loc9_10.1 [symbolic = %U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:   %I.WithSelf.F.type: type = fn_type @I.WithSelf.F, @I.WithSelf(%U.loc9_10.1) [symbolic = %I.WithSelf.F.type (constants.%I.WithSelf.F.type.0163a3.1)]
// CHECK:STDOUT:   %.loc11: type = fn_type_with_self_type %I.WithSelf.F.type, %U.loc9_10.1 [symbolic = %.loc11 (constants.%.ea3c36.1)]
// CHECK:STDOUT:   %I.lookup_impl_witness: <witness> = lookup_impl_witness %U.loc9_10.1, @I [symbolic = %I.lookup_impl_witness (constants.%I.lookup_impl_witness.6d421a.1)]
// CHECK:STDOUT:   %impl.elem0: @C.%.loc11 (%.ea3c36.1) = impl_witness_access %I.lookup_impl_witness, element0 [symbolic = %impl.elem0 (constants.%impl.elem0.c0060b.1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %C1.decl: @C.%.loc11 (%.ea3c36.1) = alias_decl @C1 [symbolic = %impl.elem0 (constants.%impl.elem0.c0060b.1)]
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%C.25e4d4.1
// CHECK:STDOUT:     .U = <poisoned>
// CHECK:STDOUT:     .C1 = %C1.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @D {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%D
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.F(@I.%Self: %I.type) {
// CHECK:STDOUT:   fn();
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @T.as_type.as.I.impl.F(@T.as_type.as.I.impl.%T.loc7_21.2: %J.type) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @UseI(%T.loc14_18.2: %I.type) {
// CHECK:STDOUT:   %T.patt.loc14_18.2: %pattern_type.f4e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_18.2 (constants.%T.patt.2f5)]
// CHECK:STDOUT:   %T.loc14_18.1: %I.type = symbolic_binding T, 0 [symbolic = %T.loc14_18.1 (constants.%T.93d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %C.loc14_28.2: type = class_type @C, @C(%T.loc14_18.1) [symbolic = %C.loc14_28.2 (constants.%C.25e4d4.2)]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %C.loc14_28.2 [symbolic = %require_complete (constants.%require_complete.1e7)]
// CHECK:STDOUT:   %I.WithSelf.F.type: type = fn_type @I.WithSelf.F, @I.WithSelf(%T.loc14_18.1) [symbolic = %I.WithSelf.F.type (constants.%I.WithSelf.F.type.0163a3.2)]
// CHECK:STDOUT:   %.loc14_29.2: type = fn_type_with_self_type %I.WithSelf.F.type, %T.loc14_18.1 [symbolic = %.loc14_29.2 (constants.%.ea3c36.2)]
// CHECK:STDOUT:   %I.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc14_18.1, @I [symbolic = %I.lookup_impl_witness (constants.%I.lookup_impl_witness.6d421a.2)]
// CHECK:STDOUT:   %impl.elem0: @UseI.%.loc14_29.2 (%.ea3c36.2) = impl_witness_access %I.lookup_impl_witness, element0 [symbolic = %impl.elem0 (constants.%impl.elem0.c0060b.2)]
// CHECK:STDOUT:   %specific_impl_fn.loc14_29.2: <specific function> = specific_impl_function %impl.elem0, @I.WithSelf.F(%T.loc14_18.1) [symbolic = %specific_impl_fn.loc14_29.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %T.ref: %I.type = name_ref T, %T.loc14_18.2 [symbolic = %T.loc14_18.1 (constants.%T.93d)]
// CHECK:STDOUT:     %C.loc14_28.1: type = class_type @C, @C(constants.%T.93d) [symbolic = %C.loc14_28.2 (constants.%C.25e4d4.2)]
// CHECK:STDOUT:     %.loc14_29.1: @UseI.%.loc14_29.2 (%.ea3c36.2) = specific_constant @C.%C1.decl, @C(constants.%T.93d) [symbolic = %impl.elem0 (constants.%impl.elem0.c0060b.2)]
// CHECK:STDOUT:     %C1.ref: @UseI.%.loc14_29.2 (%.ea3c36.2) = name_ref C1, %.loc14_29.1 [symbolic = %impl.elem0 (constants.%impl.elem0.c0060b.2)]
// CHECK:STDOUT:     %specific_impl_fn.loc14_29.1: <specific function> = specific_impl_function %C1.ref, @I.WithSelf.F(constants.%T.93d) [symbolic = %specific_impl_fn.loc14_29.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:     %I.WithSelf.F.call: init %empty_tuple.type = call %specific_impl_fn.loc14_29.1()
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @UseJ(%T.loc15_18.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc15_18.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_18.2 (constants.%T.patt.f3e)]
// CHECK:STDOUT:   %T.loc15_18.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc15_18.1 (constants.%T.473)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc15_31.2: type = facet_access_type %T.loc15_18.1 [symbolic = %T.as_type.loc15_31.2 (constants.%T.as_type.82e)]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T.loc15_18.1) [symbolic = %I.impl_witness (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:   %I.facet.loc15_31.2: %I.type = facet_value %T.as_type.loc15_31.2, (%I.impl_witness) [symbolic = %I.facet.loc15_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:   %UseI.specific_fn.loc15_25.2: <specific function> = specific_function constants.%UseI, @UseI(%I.facet.loc15_31.2) [symbolic = %UseI.specific_fn.loc15_25.2 (constants.%UseI.specific_fn.3a1)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %UseI.ref: %UseI.type = name_ref UseI, file.%UseI.decl [concrete = constants.%UseI]
// CHECK:STDOUT:     %T.ref: %J.type = name_ref T, %T.loc15_18.2 [symbolic = %T.loc15_18.1 (constants.%T.473)]
// CHECK:STDOUT:     %T.as_type.loc15_31.1: type = facet_access_type %T.ref [symbolic = %T.as_type.loc15_31.2 (constants.%T.as_type.82e)]
// CHECK:STDOUT:     %I.facet.loc15_31.1: %I.type = facet_value %T.as_type.loc15_31.1, (constants.%I.impl_witness.0f4) [symbolic = %I.facet.loc15_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:     %.loc15_31: %I.type = converted %T.ref, %I.facet.loc15_31.1 [symbolic = %I.facet.loc15_31.2 (constants.%I.facet.d2d)]
// CHECK:STDOUT:     %UseI.specific_fn.loc15_25.1: <specific function> = specific_function %UseI.ref, @UseI(constants.%I.facet.d2d) [symbolic = %UseI.specific_fn.loc15_25.2 (constants.%UseI.specific_fn.3a1)]
// CHECK:STDOUT:     %UseI.call: init %empty_tuple.type = call %UseI.specific_fn.loc15_25.1()
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Use() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %UseJ.ref: %UseJ.type = name_ref UseJ, file.%UseJ.decl [concrete = constants.%UseJ]
// CHECK:STDOUT:   %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %D.ref, (constants.%J.impl_witness) [concrete = constants.%J.facet]
// CHECK:STDOUT:   %.loc20: %J.type = converted %D.ref, %J.facet [concrete = constants.%J.facet]
// CHECK:STDOUT:   %UseJ.specific_fn: <specific function> = specific_function %UseJ.ref, @UseJ(constants.%J.facet) [concrete = constants.%UseJ.specific_fn]
// CHECK:STDOUT:   %UseJ.call: init %empty_tuple.type = call %UseJ.specific_fn()
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self.c2f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.845
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%Self.c2f) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%Self.76c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%T.473) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%T.473
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%T.as_type.82e
// CHECK:STDOUT:   %.loc7_33 => constants.%.f3f
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.0f4
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.f1c
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%T.473) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.d2d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.d2d
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.a17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.d2d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%U
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C1(constants.%U) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%U) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%U
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.0163a3.1
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.c09
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%T.93d) {
// CHECK:STDOUT:   %T.patt.loc14_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc14_18.1 => constants.%T.93d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%T.93d) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%T.93d
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %U.as_type => constants.%T.as_type.658
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.0163a3.2
// CHECK:STDOUT:   %.loc11 => constants.%.ea3c36.2
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.lookup_impl_witness.6d421a.2
// CHECK:STDOUT:   %impl.elem0 => constants.%impl.elem0.c0060b.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%T.93d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%T.93d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseJ(constants.%T.473) {
// CHECK:STDOUT:   %T.patt.loc15_18.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc15_18.1 => constants.%T.473
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%I.facet.d2d) {
// CHECK:STDOUT:   %T.patt.loc14_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc14_18.1 => constants.%I.facet.d2d
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %C.loc14_28.2 => constants.%C.d33
// CHECK:STDOUT:   %require_complete => constants.%require_complete.173
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %.loc14_29.2 => constants.%.112
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.impl_witness.0f4
// CHECK:STDOUT:   %impl.elem0 => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT:   %specific_impl_fn.loc14_29.2 => constants.%T.as_type.as.I.impl.F.specific_fn.164
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseJ(constants.%J.facet) {
// CHECK:STDOUT:   %T.patt.loc15_18.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc15_18.1 => constants.%J.facet
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc15_31.2 => constants.%D
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.17b
// CHECK:STDOUT:   %I.facet.loc15_31.2 => constants.%I.facet.580
// CHECK:STDOUT:   %UseI.specific_fn.loc15_25.2 => constants.%UseI.specific_fn.f93
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%I.facet.d2d) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%I.facet.d2d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%J.facet) {
// CHECK:STDOUT:   %T.patt.loc7_21.2 => constants.%T.patt.f3e
// CHECK:STDOUT:   %T.loc7_21.1 => constants.%J.facet
// CHECK:STDOUT:   %T.as_type.loc7_26.1 => constants.%D
// CHECK:STDOUT:   %.loc7_33 => constants.%.393
// CHECK:STDOUT:   %I.impl_witness.loc7_33.2 => constants.%I.impl_witness.17b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.927
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.bdc
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @UseI(constants.%I.facet.580) {
// CHECK:STDOUT:   %T.patt.loc14_18.2 => constants.%T.patt.2f5
// CHECK:STDOUT:   %T.loc14_18.1 => constants.%I.facet.580
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %C.loc14_28.2 => constants.%C.ec2
// CHECK:STDOUT:   %require_complete => constants.%complete_type
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.9ce
// CHECK:STDOUT:   %.loc14_29.2 => constants.%.e3e
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.impl_witness.17b
// CHECK:STDOUT:   %impl.elem0 => constants.%T.as_type.as.I.impl.F.bdc
// CHECK:STDOUT:   %specific_impl_fn.loc14_29.2 => constants.%T.as_type.as.I.impl.F.specific_fn.9e3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%I.facet.580) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%I.facet.580
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %U.as_type => constants.%D
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.9ce
// CHECK:STDOUT:   %.loc11 => constants.%.e3e
// CHECK:STDOUT:   %I.lookup_impl_witness => constants.%I.impl_witness.17b
// CHECK:STDOUT:   %impl.elem0 => constants.%T.as_type.as.I.impl.F.bdc
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.580) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.580) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%J.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- require_specific_impl_definition_through_specific_instantiation.carbon = $require_specific_impl_definition_through_specific_instantiation
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %L.type: type = facet_type <@L> [concrete]
// CHECK:STDOUT:   %Self.19a: %L.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %L.assoc_type: type = assoc_entity_type @L [concrete]
// CHECK:STDOUT:   %assoc0.246: %L.assoc_type = assoc_entity element0, @L.WithSelf.%L1 [concrete]
// CHECK:STDOUT:   %M.type: type = facet_type <@M> [concrete]
// CHECK:STDOUT:   %Self.10c: %M.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen.e58: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.c61: type = pattern_type %M.type [concrete]
// CHECK:STDOUT:   %T.patt.2be: %pattern_type.c61 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.8be: %M.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.29e: type = facet_access_type %T.8be [symbolic]
// CHECK:STDOUT:   %.Self.frozen.073: %L.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type.de1: type = facet_access_type %.Self.frozen.073 [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.553: type = rewrite_target %.Self.frozen.073, @L, element0 [symbolic_self]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %.Self.8b5: %L.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.8ff: type = rewrite_target %.Self.8b5, @L, element0 [symbolic_self]
// CHECK:STDOUT:   %L_where.type.475: type = facet_type <@L where %rewrite.elem0.8ff = %empty_tuple.type> [concrete]
// CHECK:STDOUT:   %.245: <witness> = impl_self_witness %T.8be, @L [symbolic]
// CHECK:STDOUT:   %L.impl_witness.35c: <witness> = impl_witness @T.as_type.as.L.impl.%L.impl_witness_table, @T.as_type.as.L.impl(%T.8be) [symbolic]
// CHECK:STDOUT:   %L.facet.d65: %L.type = facet_value %T.as_type.29e, (%L.impl_witness.35c) [symbolic]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %Self.536: %Y.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Y.assoc_type: type = assoc_entity_type @Y [concrete]
// CHECK:STDOUT:   %assoc0.c6b: %Y.assoc_type = assoc_entity element0, @Y.WithSelf.%Y1 [concrete]
// CHECK:STDOUT:   %pattern_type.edb: type = pattern_type %Y.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.edb = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %Y.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.47c: type = class_type @C, @C(%U) [symbolic]
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U [symbolic]
// CHECK:STDOUT:   %Y.lookup_impl_witness.0c1: <witness> = lookup_impl_witness %U, @Y [symbolic]
// CHECK:STDOUT:   %impl.elem0.d71: %L.type = impl_witness_access %Y.lookup_impl_witness.0c1, element0 [symbolic]
// CHECK:STDOUT:   %as_type.f9c: type = facet_access_type %impl.elem0.d71 [symbolic]
// CHECK:STDOUT:   %L.lookup_impl_witness: <witness> = lookup_impl_witness %impl.elem0.d71, @L [symbolic]
// CHECK:STDOUT:   %impl.elem0.2f6: type = impl_witness_access %L.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %.Self.frozen.645: %Y.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %.Self.frozen.as_type.4aa: type = facet_access_type %.Self.frozen.645 [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.2fb: <witness> = lookup_impl_witness %.Self.frozen.645, @Y [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.023: %L.type = impl_witness_access %Y.lookup_impl_witness.2fb, element0 [symbolic_self]
// CHECK:STDOUT:   %as_type.d77: type = facet_access_type %impl.elem0.023 [symbolic_self]
// CHECK:STDOUT:   %.Self.fac: %Y.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Y.lookup_impl_witness.be3: <witness> = lookup_impl_witness %.Self.fac, @Y [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.647: %L.type = impl_witness_access %Y.lookup_impl_witness.be3, element0 [symbolic_self]
// CHECK:STDOUT:   %as_type.704: type = facet_access_type %impl.elem0.647 [symbolic_self]
// CHECK:STDOUT:   %Y_where.type.d60: type = facet_type <@Y where %impl.elem0.647 impls @M> [concrete]
// CHECK:STDOUT:   %pattern_type.4d1: type = pattern_type %Y_where.type.d60 [concrete]
// CHECK:STDOUT:   %T.patt.a9c: %pattern_type.4d1 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.a2f: %Y_where.type.d60 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.478: type = facet_access_type %T.a2f [symbolic]
// CHECK:STDOUT:   %Y.lookup_impl_witness.2b5: <witness> = lookup_impl_witness %T.a2f, @Y [symbolic]
// CHECK:STDOUT:   %impl.elem0.f4b: %L.type = impl_witness_access %Y.lookup_impl_witness.2b5, element0 [symbolic]
// CHECK:STDOUT:   %Y.facet.d91: %Y.type = facet_value %T.as_type.478, (%Y.lookup_impl_witness.2b5) [symbolic]
// CHECK:STDOUT:   %C.633: type = class_type @C, @C(%Y.facet.d91) [symbolic]
// CHECK:STDOUT:   %as_type.46e: type = facet_access_type %impl.elem0.f4b [symbolic]
// CHECK:STDOUT:   %M.lookup_impl_witness.152: <witness> = lookup_impl_witness %impl.elem0.f4b, @M [symbolic]
// CHECK:STDOUT:   %M.facet: %M.type = facet_value %as_type.46e, (%M.lookup_impl_witness.152) [symbolic]
// CHECK:STDOUT:   %.67d: <witness> = impl_self_witness %impl.elem0.f4b, @L [symbolic]
// CHECK:STDOUT:   %L.impl_witness.2f6: <witness> = impl_witness @T.as_type.as.L.impl.%L.impl_witness_table, @T.as_type.as.L.impl(%M.facet) [symbolic]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %C.633 [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .L = %L.decl
// CHECK:STDOUT:     .M = %M.decl
// CHECK:STDOUT:     .Y = %Y.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %L.decl: type = interface_decl @L [concrete = constants.%L.type] {} {}
// CHECK:STDOUT:   %M.decl: type = interface_decl @M [concrete = constants.%M.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.L.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc6_21.1: %pattern_type.c61 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc6_21.2 (constants.%T.patt.2be)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref: %M.type = name_ref T, %T.loc6_21.1 [symbolic = %T.loc6_21.2 (constants.%T.8be)]
// CHECK:STDOUT:     %T.as_type.loc6_26.1: type = facet_access_type %T.ref [symbolic = %T.as_type.loc6_26.2 (constants.%T.as_type.29e)]
// CHECK:STDOUT:     %.loc6_26: type = converted %T.ref, %T.as_type.loc6_26.1 [symbolic = %T.as_type.loc6_26.2 (constants.%T.as_type.29e)]
// CHECK:STDOUT:     %L.ref: type = name_ref L, file.%L.decl [concrete = constants.%L.type]
// CHECK:STDOUT:     %.Self.frozen.loc6_33: %L.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.073]
// CHECK:STDOUT:     %base_facet_type = requirement_base_facet_type %L.ref [concrete]
// CHECK:STDOUT:     %.Self.ref: %L.type = name_ref .Self, %.Self.frozen.loc6_33 [symbolic_self = constants.%.Self.frozen.073]
// CHECK:STDOUT:     %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type.de1]
// CHECK:STDOUT:     %.loc6_39: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type.de1]
// CHECK:STDOUT:     %L1.ref: %L.assoc_type = name_ref L1, @L1.%assoc0 [concrete = constants.%assoc0.246]
// CHECK:STDOUT:     %rewrite.elem0.loc6_39.1: type = rewrite_target constants.%.Self.frozen.073, @L, element0 [symbolic_self = constants.%rewrite.elem0.553]
// CHECK:STDOUT:     %.loc6_46.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc6_46.2: type = converted %.loc6_46.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %rewrite.loc6_43.1 = requirement_rewrite %rewrite.elem0.loc6_39.1, %.loc6_46.2 [concrete]
// CHECK:STDOUT:     %rewrite.elem0.loc6_39.2: type = rewrite_target constants.%.Self.8b5, @L, element0 [symbolic_self = constants.%rewrite.elem0.8ff]
// CHECK:STDOUT:     %rewrite.loc6_43.2 = requirement_rewrite %rewrite.elem0.loc6_39.2, %.loc6_46.2 [concrete]
// CHECK:STDOUT:     %.loc6_33: type = where_expr [concrete = constants.%L_where.type.475] {
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %L.ref [concrete]
// CHECK:STDOUT:       %rewrite.loc6_43.2 = requirement_rewrite %rewrite.elem0.loc6_39.2, %.loc6_46.2 [concrete]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc6_23: type = splice_block %M.ref [concrete = constants.%M.type] {
// CHECK:STDOUT:       %.Self.frozen.loc6_21: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %M.ref: type = name_ref M, file.%M.decl [concrete = constants.%M.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc6_21.1: %M.type = symbolic_binding T, 0 [symbolic = %T.loc6_21.2 (constants.%T.8be)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc6: <witness> = impl_self_witness @T.as_type.as.L.impl.%.loc6_26, @L [symbolic = @T.as_type.as.L.impl.%.loc6_48 (constants.%.245)]
// CHECK:STDOUT:   %Y.decl: type = interface_decl @Y [concrete = constants.%Y.type] {} {}
// CHECK:STDOUT:   %C.decl: %C.type = class_decl @C [concrete = constants.%C.generic] {
// CHECK:STDOUT:     %U.patt.loc9_10.1: %pattern_type.edb = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc9: type = splice_block %Y.ref [concrete = constants.%Y.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Y.ref: type = name_ref Y, file.%Y.decl [concrete = constants.%Y.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc9_10.2: %Y.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc14_15.1: %pattern_type.4d1 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.a9c)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc14_19.1: type = splice_block %.loc14_19.2 [concrete = constants.%Y_where.type.d60] {
// CHECK:STDOUT:       %.Self.frozen.loc14_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.e58]
// CHECK:STDOUT:       %Y.ref: type = name_ref Y, file.%Y.decl [concrete = constants.%Y.type]
// CHECK:STDOUT:       %.Self.frozen.loc14_19: %Y.type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen.645]
// CHECK:STDOUT:       %base_facet_type = requirement_base_facet_type %Y.ref [concrete]
// CHECK:STDOUT:       %.Self.ref: %Y.type = name_ref .Self, %.Self.frozen.loc14_19 [symbolic_self = constants.%.Self.frozen.645]
// CHECK:STDOUT:       %.Self.as_type: type = facet_access_type %.Self.ref [symbolic_self = constants.%.Self.frozen.as_type.4aa]
// CHECK:STDOUT:       %.loc14_25.1: type = converted %.Self.ref, %.Self.as_type [symbolic_self = constants.%.Self.frozen.as_type.4aa]
// CHECK:STDOUT:       %Y1.ref: %Y.assoc_type = name_ref Y1, @Y1.%assoc0 [concrete = constants.%assoc0.c6b]
// CHECK:STDOUT:       %impl.elem0.loc14_25.1: %L.type = impl_witness_access constants.%Y.lookup_impl_witness.2fb, element0 [symbolic_self = constants.%impl.elem0.023]
// CHECK:STDOUT:       %M.ref: type = name_ref M, file.%M.decl [concrete = constants.%M.type]
// CHECK:STDOUT:       %as_type.loc14_25.1: type = facet_access_type %impl.elem0.loc14_25.1 [symbolic_self = constants.%as_type.d77]
// CHECK:STDOUT:       %.loc14_25.2: type = converted %impl.elem0.loc14_25.1, %as_type.loc14_25.1 [symbolic_self = constants.%as_type.d77]
// CHECK:STDOUT:       %impls.loc14_29.1 = requirement_impls %.loc14_25.2, %M.ref [concrete]
// CHECK:STDOUT:       %impl.elem0.loc14_25.2: %L.type = impl_witness_access constants.%Y.lookup_impl_witness.be3, element0 [symbolic_self = constants.%impl.elem0.647]
// CHECK:STDOUT:       %as_type.loc14_25.2: type = facet_access_type %impl.elem0.loc14_25.2 [symbolic_self = constants.%as_type.704]
// CHECK:STDOUT:       %.loc14_25.3: type = converted %impl.elem0.loc14_25.1, %as_type.loc14_25.2 [symbolic_self = constants.%as_type.704]
// CHECK:STDOUT:       %impls.loc14_29.2 = requirement_impls %.loc14_25.3, %M.ref [concrete]
// CHECK:STDOUT:       %.loc14_19.2: type = where_expr [concrete = constants.%Y_where.type.d60] {
// CHECK:STDOUT:         %base_facet_type = requirement_base_facet_type %Y.ref [concrete]
// CHECK:STDOUT:         %impls.loc14_29.2 = requirement_impls %.loc14_25.3, %M.ref [concrete]
// CHECK:STDOUT:       }
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc14_15.2: %Y_where.type.d60 = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.a2f)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @L {
// CHECK:STDOUT:   %Self: %L.type = symbolic_binding Self, 0 [symbolic = constants.%Self.19a]
// CHECK:STDOUT:   %L.WithSelf.decl = interface_with_self_decl @L [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %L1: type = assoc_const_decl @L1 [concrete] {
// CHECK:STDOUT:     %assoc0: %L.assoc_type = assoc_entity element0, @L.WithSelf.%L1 [concrete = constants.%assoc0.246]
// CHECK:STDOUT:   }
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .L1 = @L1.%assoc0
// CHECK:STDOUT:   witness = (@L.WithSelf.%L1)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @M {
// CHECK:STDOUT:   %Self: %M.type = symbolic_binding Self, 0 [symbolic = constants.%Self.10c]
// CHECK:STDOUT:   %M.WithSelf.decl = interface_with_self_decl @M [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Y {
// CHECK:STDOUT:   %Self: %Y.type = symbolic_binding Self, 0 [symbolic = constants.%Self.536]
// CHECK:STDOUT:   %Y.WithSelf.decl = interface_with_self_decl @Y [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %Y1: %L.type = assoc_const_decl @Y1 [concrete] {
// CHECK:STDOUT:     %assoc0: %Y.assoc_type = assoc_entity element0, @Y.WithSelf.%Y1 [concrete = constants.%assoc0.c6b]
// CHECK:STDOUT:   }
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .L = <poisoned>
// CHECK:STDOUT:   .L = <poisoned>
// CHECK:STDOUT:   .Y1 = @Y1.%assoc0
// CHECK:STDOUT:   witness = (@Y.WithSelf.%Y1)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as_type.as.L.impl(%T.loc6_21.1: %M.type) {
// CHECK:STDOUT:   %T.patt.loc6_21.2: %pattern_type.c61 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc6_21.2 (constants.%T.patt.2be)]
// CHECK:STDOUT:   %T.loc6_21.2: %M.type = symbolic_binding T, 0 [symbolic = %T.loc6_21.2 (constants.%T.8be)]
// CHECK:STDOUT:   %T.as_type.loc6_26.2: type = facet_access_type %T.loc6_21.2 [symbolic = %T.as_type.loc6_26.2 (constants.%T.as_type.29e)]
// CHECK:STDOUT:   %.loc6_48: <witness> = impl_self_witness %T.loc6_21.2, @L [symbolic = %.loc6_48 (constants.%.245)]
// CHECK:STDOUT:   %L.impl_witness.loc6_48.2: <witness> = impl_witness %L.impl_witness_table, @T.as_type.as.L.impl(%T.loc6_21.2) [symbolic = %L.impl_witness.loc6_48.2 (constants.%L.impl_witness.35c)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %.loc6_26 as %L.ref {
// CHECK:STDOUT:     %L.impl_witness_table = impl_witness_table (%impl_witness_assoc_constant), @T.as_type.as.L.impl [concrete]
// CHECK:STDOUT:     %L.impl_witness.loc6_48.1: <witness> = impl_witness %L.impl_witness_table, @T.as_type.as.L.impl(constants.%T.8be) [symbolic = %L.impl_witness.loc6_48.2 (constants.%L.impl_witness.35c)]
// CHECK:STDOUT:     %impl_witness_assoc_constant: type = impl_witness_assoc_constant constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     extend %L.ref
// CHECK:STDOUT:     witness = %L.impl_witness.loc6_48.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @C1(@C.%U.loc9_10.2: %Y.type) {
// CHECK:STDOUT:   alias = %impl.elem0.loc11_18 in {
// CHECK:STDOUT:     %U.ref: %Y.type = name_ref U, @C.%U.loc9_10.2 [symbolic = @C.%U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:     %U.as_type: type = facet_access_type %U.ref [symbolic = @C.%U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:     %.loc11_15: type = converted %U.ref, %U.as_type [symbolic = @C.%U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:     %Y1.ref: %Y.assoc_type = name_ref Y1, @Y1.%assoc0 [concrete = constants.%assoc0.c6b]
// CHECK:STDOUT:     %impl.elem0.loc11_15: %L.type = impl_witness_access constants.%Y.lookup_impl_witness.0c1, element0 [symbolic = @C.%impl.elem0.loc11_15 (constants.%impl.elem0.d71)]
// CHECK:STDOUT:     %as_type: type = facet_access_type %impl.elem0.loc11_15 [symbolic = @C.%as_type (constants.%as_type.f9c)]
// CHECK:STDOUT:     %.loc11_18: type = converted %impl.elem0.loc11_15, %as_type [symbolic = @C.%as_type (constants.%as_type.f9c)]
// CHECK:STDOUT:     %L1.ref: %L.assoc_type = name_ref L1, @L1.%assoc0 [concrete = constants.%assoc0.246]
// CHECK:STDOUT:     %impl.elem0.loc11_18: type = impl_witness_access constants.%L.lookup_impl_witness, element0 [symbolic = @C.%impl.elem0.loc11_18 (constants.%impl.elem0.2f6)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @C(%U.loc9_10.2: %Y.type) {
// CHECK:STDOUT:   %U.patt.loc9_10.2: %pattern_type.edb = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc9_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc9_10.1: %Y.type = symbolic_binding U, 0 [symbolic = %U.loc9_10.1 (constants.%U)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %U.as_type: type = facet_access_type %U.loc9_10.1 [symbolic = %U.as_type (constants.%U.as_type)]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %U.loc9_10.1, @Y [symbolic = %Y.lookup_impl_witness (constants.%Y.lookup_impl_witness.0c1)]
// CHECK:STDOUT:   %impl.elem0.loc11_15: %L.type = impl_witness_access %Y.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc11_15 (constants.%impl.elem0.d71)]
// CHECK:STDOUT:   %as_type: type = facet_access_type %impl.elem0.loc11_15 [symbolic = %as_type (constants.%as_type.f9c)]
// CHECK:STDOUT:   %L.lookup_impl_witness: <witness> = lookup_impl_witness %impl.elem0.loc11_15, @L [symbolic = %L.lookup_impl_witness (constants.%L.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc11_18: type = impl_witness_access %L.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc11_18 (constants.%impl.elem0.2f6)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %C1.decl: type = alias_decl @C1 [symbolic = %impl.elem0.loc11_18 (constants.%impl.elem0.2f6)]
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%C.47c
// CHECK:STDOUT:     .U = <poisoned>
// CHECK:STDOUT:     .C1 = %C1.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc14_15.2: %Y_where.type.d60) {
// CHECK:STDOUT:   %T.patt.loc14_15.2: %pattern_type.4d1 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc14_15.2 (constants.%T.patt.a9c)]
// CHECK:STDOUT:   %T.loc14_15.1: %Y_where.type.d60 = symbolic_binding T, 0 [symbolic = %T.loc14_15.1 (constants.%T.a2f)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.loc25_6.2: type = facet_access_type %T.loc14_15.1 [symbolic = %T.as_type.loc25_6.2 (constants.%T.as_type.478)]
// CHECK:STDOUT:   %Y.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc14_15.1, @Y [symbolic = %Y.lookup_impl_witness (constants.%Y.lookup_impl_witness.2b5)]
// CHECK:STDOUT:   %Y.facet.loc25_6.2: %Y.type = facet_value %T.as_type.loc25_6.2, (%Y.lookup_impl_witness) [symbolic = %Y.facet.loc25_6.2 (constants.%Y.facet.d91)]
// CHECK:STDOUT:   %C.loc25_6.2: type = class_type @C, @C(%Y.facet.loc25_6.2) [symbolic = %C.loc25_6.2 (constants.%C.633)]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %C.loc25_6.2 [symbolic = %require_complete (constants.%require_complete)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:     %T.ref: %Y_where.type.d60 = name_ref T, %T.loc14_15.2 [symbolic = %T.loc14_15.1 (constants.%T.a2f)]
// CHECK:STDOUT:     %T.as_type.loc25_6.1: type = facet_access_type %T.ref [symbolic = %T.as_type.loc25_6.2 (constants.%T.as_type.478)]
// CHECK:STDOUT:     %Y.facet.loc25_6.1: %Y.type = facet_value %T.as_type.loc25_6.1, (constants.%Y.lookup_impl_witness.2b5) [symbolic = %Y.facet.loc25_6.2 (constants.%Y.facet.d91)]
// CHECK:STDOUT:     %.loc25_6: %Y.type = converted %T.ref, %Y.facet.loc25_6.1 [symbolic = %Y.facet.loc25_6.2 (constants.%Y.facet.d91)]
// CHECK:STDOUT:     %C.loc25_6.1: type = class_type @C, @C(constants.%Y.facet.d91) [symbolic = %C.loc25_6.2 (constants.%C.633)]
// CHECK:STDOUT:     %.loc25_7: type = specific_constant @C.%C1.decl, @C(constants.%Y.facet.d91) [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %C1.ref: type = name_ref C1, %.loc25_7 [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @L.WithSelf(constants.%Self.19a) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @M.WithSelf(constants.%Self.10c) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @L.WithSelf(constants.%.Self.frozen.073) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.L.impl(constants.%T.8be) {
// CHECK:STDOUT:   %T.patt.loc6_21.2 => constants.%T.patt.2be
// CHECK:STDOUT:   %T.loc6_21.2 => constants.%T.8be
// CHECK:STDOUT:   %T.as_type.loc6_26.2 => constants.%T.as_type.29e
// CHECK:STDOUT:   %.loc6_48 => constants.%.245
// CHECK:STDOUT:   %L.impl_witness.loc6_48.2 => constants.%L.impl_witness.35c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @L.WithSelf(constants.%L.facet.d65) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%Self.536) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%U
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C1(constants.%U) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%U) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @L.WithSelf(constants.%impl.elem0.d71) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%.Self.frozen.645) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.a2f) {
// CHECK:STDOUT:   %T.patt.loc14_15.2 => constants.%T.patt.a9c
// CHECK:STDOUT:   %T.loc14_15.1 => constants.%T.a2f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%Y.facet.d91) {
// CHECK:STDOUT:   %U.patt.loc9_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc9_10.1 => constants.%Y.facet.d91
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %U.as_type => constants.%T.as_type.478
// CHECK:STDOUT:   %Y.lookup_impl_witness => constants.%Y.lookup_impl_witness.2b5
// CHECK:STDOUT:   %impl.elem0.loc11_15 => constants.%impl.elem0.f4b
// CHECK:STDOUT:   %as_type => constants.%as_type.46e
// CHECK:STDOUT:   %L.lookup_impl_witness => constants.%L.impl_witness.2f6
// CHECK:STDOUT:   %impl.elem0.loc11_18 => constants.%empty_tuple.type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.L.impl(constants.%M.facet) {
// CHECK:STDOUT:   %T.patt.loc6_21.2 => constants.%T.patt.2be
// CHECK:STDOUT:   %T.loc6_21.2 => constants.%M.facet
// CHECK:STDOUT:   %T.as_type.loc6_26.2 => constants.%as_type.46e
// CHECK:STDOUT:   %.loc6_48 => constants.%.67d
// CHECK:STDOUT:   %L.impl_witness.loc6_48.2 => constants.%L.impl_witness.2f6
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- require_specific_impl_definition_from_inside_impl_definition.carbon = $require_specific_impl_definition_from_inside_impl_definition
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %I.type: type = facet_type <@I> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.f4e: type = pattern_type %I.type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: %I.type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %B.type: type = parameterized_class_name_type @B [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %B.generic: %B.type = struct_value () [concrete]
// CHECK:STDOUT:   %B.9f5: type = class_type @B, @B(%U) [symbolic]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %J.type: type = facet_type <@J> [concrete]
// CHECK:STDOUT:   %Self.76c: %J.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %pattern_type.4a2: type = pattern_type %J.type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T: %J.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T [symbolic]
// CHECK:STDOUT:   %.f3f: <witness> = impl_self_witness %T, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.0f4: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%T) [symbolic]
// CHECK:STDOUT:   %Self.c2f: %I.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.845: type = fn_type @I.WithSelf.F, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.87d: %I.WithSelf.F.type.845 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.assoc_type: type = assoc_entity_type @I [concrete]
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, @I.WithSelf.%I.WithSelf.F.decl [concrete]
// CHECK:STDOUT:   %V.patt: %pattern_type.4a2 = symbolic_binding_pattern V, 1 [symbolic]
// CHECK:STDOUT:   %V: %J.type = symbolic_binding V, 1 [symbolic]
// CHECK:STDOUT:   %V.as_type: type = facet_access_type %V [symbolic]
// CHECK:STDOUT:   %.7dd: <witness> = impl_self_witness %V, @I [symbolic]
// CHECK:STDOUT:   %I.impl_witness.060: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%V) [symbolic]
// CHECK:STDOUT:   %I.facet.ddc: %I.type = facet_value %V.as_type, (%I.impl_witness.060) [symbolic]
// CHECK:STDOUT:   %B.101: type = class_type @B, @B(%I.facet.ddc) [symbolic]
// CHECK:STDOUT:   %.dec: Core.Form = init_form %B.101 [symbolic]
// CHECK:STDOUT:   %pattern_type.ba4: type = pattern_type %B.101 [symbolic]
// CHECK:STDOUT:   %return.param_patt.102: %pattern_type.ba4 = out_param_pattern [symbolic]
// CHECK:STDOUT:   %return.patt.518: %pattern_type.ba4 = return_slot_pattern %return.param_patt.102, %B.101 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.G.type.015: type = fn_type @I.WithSelf.G, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.G.fed: %I.WithSelf.G.type.015 = struct_value () [symbolic]
// CHECK:STDOUT:   %assoc1: %I.assoc_type = assoc_entity element1, @I.WithSelf.%I.WithSelf.G.decl [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.f1c: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.3c4: %T.as_type.as.I.impl.F.type.f1c = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type.c27: type = fn_type @T.as_type.as.I.impl.G, @T.as_type.as.I.impl(%T) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.a23: %T.as_type.as.I.impl.G.type.c27 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.facet.d2d: %I.type = facet_value %T.as_type, (%I.impl_witness.0f4) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.b83: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.a17: %I.WithSelf.F.type.b83 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.WithSelf.G.type.1a2: type = fn_type @I.WithSelf.G, @I.WithSelf(%I.facet.d2d) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.G.39a: %I.WithSelf.G.type.1a2 = struct_value () [symbolic]
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %B.101 [symbolic]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %B.val.771: %B.101 = struct_value () [symbolic]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %.ffd: <witness> = impl_self_witness %C, @J [symbolic_self]
// CHECK:STDOUT:   %J.impl_witness.3b5: <witness> = impl_witness @C.as.J.impl.%J.impl_witness_table [concrete]
// CHECK:STDOUT:   %J.facet.97a: %J.type = facet_value %C, (%J.impl_witness.3b5) [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
// CHECK:STDOUT:   %.b77: <witness> = impl_self_witness %D, @J [symbolic_self]
// CHECK:STDOUT:   %J.impl_witness.739: <witness> = impl_witness @D.as.J.impl.%J.impl_witness_table [concrete]
// CHECK:STDOUT:   %J.facet.30b: %J.type = facet_value %D, (%J.impl_witness.739) [concrete]
// CHECK:STDOUT:   %Use.type: type = fn_type @Use [concrete]
// CHECK:STDOUT:   %Use: %Use.type = struct_value () [concrete]
// CHECK:STDOUT:   %.b7f: <witness> = impl_self_witness %C, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.ba3: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%J.facet.97a) [concrete]
// CHECK:STDOUT:   %I.facet.a1c: %I.type = facet_value %C, (%I.impl_witness.ba3) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.7ec: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.a1c) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.2f0: %I.WithSelf.F.type.7ec = struct_value () [concrete]
// CHECK:STDOUT:   %I.WithSelf.G.type.72a: type = fn_type @I.WithSelf.G, @I.WithSelf(%I.facet.a1c) [concrete]
// CHECK:STDOUT:   %I.WithSelf.G.daf: %I.WithSelf.G.type.72a = struct_value () [concrete]
// CHECK:STDOUT:   %.f94: type = fn_type_with_self_type %I.WithSelf.G.type.72a, %I.facet.a1c [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.132: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%J.facet.97a) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.906: %T.as_type.as.I.impl.F.type.132 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type.315: type = fn_type @T.as_type.as.I.impl.G, @T.as_type.as.I.impl(%J.facet.97a) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.378: %T.as_type.as.I.impl.G.type.315 = struct_value () [concrete]
// CHECK:STDOUT:   %.393: <witness> = impl_self_witness %D, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.17b: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%J.facet.30b) [concrete]
// CHECK:STDOUT:   %I.facet.580: %I.type = facet_value %D, (%I.impl_witness.17b) [concrete]
// CHECK:STDOUT:   %B.5fd: type = class_type @B, @B(%I.facet.580) [concrete]
// CHECK:STDOUT:   %.195: Core.Form = init_form %B.5fd [concrete]
// CHECK:STDOUT:   %pattern_type.752: type = pattern_type %B.5fd [concrete]
// CHECK:STDOUT:   %return.param_patt.110: %pattern_type.752 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt.d3e: %pattern_type.752 = return_slot_pattern %return.param_patt.110, %B.5fd [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.specific_fn: <specific function> = specific_function %T.as_type.as.I.impl.G.378, @T.as_type.as.I.impl.G(%J.facet.97a, %J.facet.30b) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.9ce: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.580) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.28c: %I.WithSelf.F.type.9ce = struct_value () [concrete]
// CHECK:STDOUT:   %I.WithSelf.G.type.064: type = fn_type @I.WithSelf.G, @I.WithSelf(%I.facet.580) [concrete]
// CHECK:STDOUT:   %I.WithSelf.G.e5d: %I.WithSelf.G.type.064 = struct_value () [concrete]
// CHECK:STDOUT:   %.e3e: type = fn_type_with_self_type %I.WithSelf.F.type.9ce, %I.facet.580 [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type.927: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%J.facet.30b) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.bdc: %T.as_type.as.I.impl.F.type.927 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type.eb5: type = fn_type @T.as_type.as.I.impl.G, @T.as_type.as.I.impl(%J.facet.30b) [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.44a: %T.as_type.as.I.impl.G.type.eb5 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.specific_fn: <specific function> = specific_function %T.as_type.as.I.impl.F.bdc, @T.as_type.as.I.impl.F(%J.facet.30b) [concrete]
// CHECK:STDOUT:   %B.val.917: %B.5fd = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .I = %I.decl.loc4
// CHECK:STDOUT:     .B = %B.decl
// CHECK:STDOUT:     .J = %J.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .D = %D.decl
// CHECK:STDOUT:     .Use = %Use.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %I.decl.loc4: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   %B.decl: %B.type = class_decl @B [concrete = constants.%B.generic] {
// CHECK:STDOUT:     %U.patt.loc6_10.1: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc6_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc6: type = splice_block %I.ref [concrete = constants.%I.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl.loc4 [concrete = constants.%I.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %U.loc6_10.2: %I.type = symbolic_binding U, 0 [symbolic = %U.loc6_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %J.decl: type = interface_decl @J [concrete = constants.%J.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.I.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc12_21.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_21.2 (constants.%T.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc12: %J.type = name_ref T, %T.loc12_21.2 [symbolic = %T.loc12_21.1 (constants.%T)]
// CHECK:STDOUT:     %T.as_type.loc12_26.2: type = facet_access_type %T.ref.loc12 [symbolic = %T.as_type.loc12_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc12_26: type = converted %T.ref.loc12, %T.as_type.loc12_26.2 [symbolic = %T.as_type.loc12_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %I.ref.loc12: type = name_ref I, file.%I.decl.loc4 [concrete = constants.%I.type]
// CHECK:STDOUT:     %.loc12_23: type = splice_block %J.ref.loc12 [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen.loc12: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref.loc12: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc12_21.2: %J.type = symbolic_binding T, 0 [symbolic = %T.loc12_21.1 (constants.%T)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc12: <witness> = impl_self_witness @T.as_type.as.I.impl.%.loc12_26, @I [symbolic = @T.as_type.as.I.impl.%.loc12_32 (constants.%.f3f)]
// CHECK:STDOUT:   %I.decl.loc14: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   impl_decl @T.as_type.as.I.impl [concrete] {
// CHECK:STDOUT:     %T.patt.loc12_21.1: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_21.2 (constants.%T.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %T.ref.loc19: %J.type = name_ref T, %T.loc19 [symbolic = %T.loc12_21.1 (constants.%T)]
// CHECK:STDOUT:     %T.as_type.loc19: type = facet_access_type %T.ref.loc19 [symbolic = %T.as_type.loc12_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %.loc19_26: type = converted %T.ref.loc19, %T.as_type.loc19 [symbolic = %T.as_type.loc12_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:     %I.ref.loc19: type = name_ref I, file.%I.decl.loc4 [concrete = constants.%I.type]
// CHECK:STDOUT:     %.loc19_23: type = splice_block %J.ref.loc19 [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen.loc19: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref.loc19: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc19: %J.type = symbolic_binding T, 0 [symbolic = %T.loc12_21.1 (constants.%T)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc19: <witness> = impl_self_witness @T.as_type.as.I.impl.%.loc19_26, @I [symbolic = @T.as_type.as.I.impl.%.loc12_32 (constants.%.f3f)]
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   impl_decl @C.as.J.impl [concrete] {} {
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:     %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc32: <witness> = impl_self_witness @C.as.J.impl.%C.ref, @J [symbolic_self = constants.%.ffd]
// CHECK:STDOUT:   %D.decl: type = class_decl @D [concrete = constants.%D] {} {}
// CHECK:STDOUT:   impl_decl @D.as.J.impl [concrete] {} {
// CHECK:STDOUT:     %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:     %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc35: <witness> = impl_self_witness @D.as.J.impl.%D.ref, @J [symbolic_self = constants.%.b77]
// CHECK:STDOUT:   %Use.decl: %Use.type = fn_decl @Use [concrete = constants.%Use] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = constants.%Self.c2f]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %I.WithSelf.F.decl: @I.WithSelf.%I.WithSelf.F.type (%I.WithSelf.F.type.845) = fn_decl @I.WithSelf.F [symbolic = @I.WithSelf.%I.WithSelf.F (constants.%I.WithSelf.F.87d)] {} {}
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, %I.WithSelf.F.decl [concrete = constants.%assoc0]
// CHECK:STDOUT:   %I.WithSelf.G.decl: @I.WithSelf.%I.WithSelf.G.type (%I.WithSelf.G.type.015) = fn_decl @I.WithSelf.G [symbolic = @I.WithSelf.%I.WithSelf.G (constants.%I.WithSelf.G.fed)] {
// CHECK:STDOUT:     %V.patt.loc16_17.1: %pattern_type.4a2 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc16_17.2 (constants.%V.patt)]
// CHECK:STDOUT:     %return.param_patt.loc16_28.1: @I.WithSelf.G.%pattern_type (%pattern_type.ba4) = out_param_pattern [symbolic = %return.param_patt.loc16_28.2 (constants.%return.param_patt.102)]
// CHECK:STDOUT:     %return.patt.loc16_22.1: @I.WithSelf.G.%pattern_type (%pattern_type.ba4) = return_slot_pattern %return.param_patt.loc16_28.1, %B.loc16_28.2 [symbolic = %return.patt.loc16_22.2 (constants.%return.patt.518)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %B.ref: %B.type = name_ref B, file.%B.decl [concrete = constants.%B.generic]
// CHECK:STDOUT:     %V.ref: %J.type = name_ref V, %V.loc16_17.2 [symbolic = %V.loc16_17.1 (constants.%V)]
// CHECK:STDOUT:     %V.as_type.loc16_28.2: type = facet_access_type %V.ref [symbolic = %V.as_type.loc16_28.1 (constants.%V.as_type)]
// CHECK:STDOUT:     %I.facet.loc16_28.2: %I.type = facet_value %V.as_type.loc16_28.2, (constants.%I.impl_witness.060) [symbolic = %I.facet.loc16_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:     %.loc16_28.2: %I.type = converted %V.ref, %I.facet.loc16_28.2 [symbolic = %I.facet.loc16_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:     %B.loc16_28.2: type = class_type @B, @B(constants.%I.facet.ddc) [symbolic = %B.loc16_28.1 (constants.%B.101)]
// CHECK:STDOUT:     %.loc16_28.3: Core.Form = init_form %B.loc16_28.2 [symbolic = %.loc16_28.1 (constants.%.dec)]
// CHECK:STDOUT:     %.loc16_19: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %V.loc16_17.2: %J.type = symbolic_binding V, 1 [symbolic = %V.loc16_17.1 (constants.%V)]
// CHECK:STDOUT:     %return.param: ref @I.WithSelf.G.%B.loc16_28.1 (%B.101) = out_param call_param0
// CHECK:STDOUT:     %return: ref @I.WithSelf.G.%B.loc16_28.1 (%B.101) = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %assoc1: %I.assoc_type = assoc_entity element1, %I.WithSelf.G.decl [concrete = constants.%assoc1]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .J = <poisoned>
// CHECK:STDOUT:   .B = <poisoned>
// CHECK:STDOUT:   .F = @I.WithSelf.%assoc0
// CHECK:STDOUT:   .J = <poisoned>
// CHECK:STDOUT:   .B = <poisoned>
// CHECK:STDOUT:   .G = @I.WithSelf.%assoc1
// CHECK:STDOUT:   witness = (@I.WithSelf.%I.WithSelf.F.decl, @I.WithSelf.%I.WithSelf.G.decl)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @J {
// CHECK:STDOUT:   %Self: %J.type = symbolic_binding Self, 0 [symbolic = constants.%Self.76c]
// CHECK:STDOUT:   %J.WithSelf.decl = interface_with_self_decl @J [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic final impl @T.as_type.as.I.impl(%T.loc12_21.2: %J.type) {
// CHECK:STDOUT:   %T.patt.loc12_21.2: %pattern_type.4a2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc12_21.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc12_21.1: %J.type = symbolic_binding T, 0 [symbolic = %T.loc12_21.1 (constants.%T)]
// CHECK:STDOUT:   %T.as_type.loc12_26.1: type = facet_access_type %T.loc12_21.1 [symbolic = %T.as_type.loc12_26.1 (constants.%T.as_type)]
// CHECK:STDOUT:   %.loc12_32: <witness> = impl_self_witness %T.loc12_21.1, @I [symbolic = %.loc12_32 (constants.%.f3f)]
// CHECK:STDOUT:   %I.impl_witness.loc12_32.2: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(%T.loc12_21.1) [symbolic = %I.impl_witness.loc12_32.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type: type = fn_type @T.as_type.as.I.impl.F, @T.as_type.as.I.impl(%T.loc12_21.1) [symbolic = %T.as_type.as.I.impl.F.type (constants.%T.as_type.as.I.impl.F.type.f1c)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = struct_value () [symbolic = %T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type: type = fn_type @T.as_type.as.I.impl.G, @T.as_type.as.I.impl(%T.loc12_21.1) [symbolic = %T.as_type.as.I.impl.G.type (constants.%T.as_type.as.I.impl.G.type.c27)]
// CHECK:STDOUT:   %T.as_type.as.I.impl.G: @T.as_type.as.I.impl.%T.as_type.as.I.impl.G.type (%T.as_type.as.I.impl.G.type.c27) = struct_value () [symbolic = %T.as_type.as.I.impl.G (constants.%T.as_type.as.I.impl.G.a23)]
// CHECK:STDOUT:
// CHECK:STDOUT:   final impl: %.loc12_26 as %I.ref.loc12 {
// CHECK:STDOUT:     %T.as_type.as.I.impl.F.decl: @T.as_type.as.I.impl.%T.as_type.as.I.impl.F.type (%T.as_type.as.I.impl.F.type.f1c) = fn_decl @T.as_type.as.I.impl.F [symbolic = @T.as_type.as.I.impl.%T.as_type.as.I.impl.F (constants.%T.as_type.as.I.impl.F.3c4)] {} {}
// CHECK:STDOUT:     %T.as_type.as.I.impl.G.decl: @T.as_type.as.I.impl.%T.as_type.as.I.impl.G.type (%T.as_type.as.I.impl.G.type.c27) = fn_decl @T.as_type.as.I.impl.G [symbolic = @T.as_type.as.I.impl.%T.as_type.as.I.impl.G (constants.%T.as_type.as.I.impl.G.a23)] {
// CHECK:STDOUT:       %V.patt.loc25_17.1: %pattern_type.4a2 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc25_17.2 (constants.%V.patt)]
// CHECK:STDOUT:       %return.param_patt.loc25_28.1: @T.as_type.as.I.impl.G.%pattern_type (%pattern_type.ba4) = out_param_pattern [symbolic = %return.param_patt.loc25_28.2 (constants.%return.param_patt.102)]
// CHECK:STDOUT:       %return.patt.loc25_22.1: @T.as_type.as.I.impl.G.%pattern_type (%pattern_type.ba4) = return_slot_pattern %return.param_patt.loc25_28.1, %B.loc25_28.2 [symbolic = %return.patt.loc25_22.2 (constants.%return.patt.518)]
// CHECK:STDOUT:     } {
// CHECK:STDOUT:       %B.ref: %B.type = name_ref B, file.%B.decl [concrete = constants.%B.generic]
// CHECK:STDOUT:       %V.ref: %J.type = name_ref V, %V.loc25_17.2 [symbolic = %V.loc25_17.1 (constants.%V)]
// CHECK:STDOUT:       %V.as_type.loc25_28.2: type = facet_access_type %V.ref [symbolic = %V.as_type.loc25_28.1 (constants.%V.as_type)]
// CHECK:STDOUT:       %I.facet.loc25_28.2: %I.type = facet_value %V.as_type.loc25_28.2, (constants.%I.impl_witness.060) [symbolic = %I.facet.loc25_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:       %.loc25_28.2: %I.type = converted %V.ref, %I.facet.loc25_28.2 [symbolic = %I.facet.loc25_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:       %B.loc25_28.2: type = class_type @B, @B(constants.%I.facet.ddc) [symbolic = %B.loc25_28.1 (constants.%B.101)]
// CHECK:STDOUT:       %.loc25_28.3: Core.Form = init_form %B.loc25_28.2 [symbolic = %.loc25_28.1 (constants.%.dec)]
// CHECK:STDOUT:       %.loc25_19: type = splice_block %J.ref [concrete = constants.%J.type] {
// CHECK:STDOUT:         %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:         %J.ref: type = name_ref J, file.%J.decl [concrete = constants.%J.type]
// CHECK:STDOUT:       }
// CHECK:STDOUT:       %V.loc25_17.2: %J.type = symbolic_binding V, 1 [symbolic = %V.loc25_17.1 (constants.%V)]
// CHECK:STDOUT:       %return.param: ref @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) = out_param call_param0
// CHECK:STDOUT:       %return: ref @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) = return_slot %return.param
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %I.impl_witness_table = impl_witness_table (%T.as_type.as.I.impl.F.decl, %T.as_type.as.I.impl.G.decl), @T.as_type.as.I.impl [concrete]
// CHECK:STDOUT:     %I.impl_witness.loc12_32.1: <witness> = impl_witness %I.impl_witness_table, @T.as_type.as.I.impl(constants.%T) [symbolic = %I.impl_witness.loc12_32.2 (constants.%I.impl_witness.0f4)]
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .F = %T.as_type.as.I.impl.F.decl
// CHECK:STDOUT:     .J = <poisoned>
// CHECK:STDOUT:     .B = <poisoned>
// CHECK:STDOUT:     .G = %T.as_type.as.I.impl.G.decl
// CHECK:STDOUT:     extend %I.ref.loc12
// CHECK:STDOUT:     witness = %I.impl_witness.loc12_32.1
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @C.as.J.impl: %C.ref as %J.ref {
// CHECK:STDOUT:   %J.impl_witness_table = impl_witness_table (), @C.as.J.impl [concrete]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness %J.impl_witness_table [concrete = constants.%J.impl_witness.3b5]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %J.ref
// CHECK:STDOUT:   witness = %J.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @D.as.J.impl: %D.ref as %J.ref {
// CHECK:STDOUT:   %J.impl_witness_table = impl_witness_table (), @D.as.J.impl [concrete]
// CHECK:STDOUT:   %J.impl_witness: <witness> = impl_witness %J.impl_witness_table [concrete = constants.%J.impl_witness.739]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   extend %J.ref
// CHECK:STDOUT:   witness = %J.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic alias @B1(@B.%U.loc6_10.2: %I.type) {
// CHECK:STDOUT:   alias = %U.ref in {
// CHECK:STDOUT:     %U.ref: %I.type = name_ref U, @B.%U.loc6_10.2 [symbolic = @B.%U.loc6_10.1 (constants.%U)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @D_As_I = %B1.ref in {
// CHECK:STDOUT:   %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:   %I.ref: type = name_ref I, file.%I.decl.loc4 [concrete = constants.%I.type]
// CHECK:STDOUT:   %G.ref: %I.assoc_type = name_ref G, @I.WithSelf.%assoc1 [concrete = constants.%assoc1]
// CHECK:STDOUT:   %I.facet: %I.type = facet_value %C.ref, (constants.%I.impl_witness.ba3) [concrete = constants.%I.facet.a1c]
// CHECK:STDOUT:   %.loc46_19: %I.type = converted %C.ref, %I.facet [concrete = constants.%I.facet.a1c]
// CHECK:STDOUT:   %impl.elem1: %.f94 = impl_witness_access constants.%I.impl_witness.ba3, element1 [concrete = constants.%T.as_type.as.I.impl.G.378]
// CHECK:STDOUT:   %D.ref: type = name_ref D, file.%D.decl [concrete = constants.%D]
// CHECK:STDOUT:   %J.facet: %J.type = facet_value %D.ref, (constants.%J.impl_witness.739) [concrete = constants.%J.facet.30b]
// CHECK:STDOUT:   %.loc46_27.1: %J.type = converted %D.ref, %J.facet [concrete = constants.%J.facet.30b]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem1, @T.as_type.as.I.impl.G(constants.%J.facet.97a, constants.%J.facet.30b) [concrete = constants.%T.as_type.as.I.impl.G.specific_fn]
// CHECK:STDOUT:   %.loc46_27.2: ref %B.5fd = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.call: init %B.5fd to %.loc46_27.2 = call %specific_fn()
// CHECK:STDOUT:   %.loc46_27.3: ref %B.5fd = temporary %.loc46_27.2, %T.as_type.as.I.impl.G.call
// CHECK:STDOUT:   %.loc46_28: %I.type = specific_constant @B.%B1.decl, @B(constants.%I.facet.580) [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %B1.ref: %I.type = name_ref B1, %.loc46_28 [concrete = constants.%I.facet.580]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @B(%U.loc6_10.2: %I.type) {
// CHECK:STDOUT:   %U.patt.loc6_10.2: %pattern_type.f4e = symbolic_binding_pattern U, 0 [symbolic = %U.patt.loc6_10.2 (constants.%U.patt)]
// CHECK:STDOUT:   %U.loc6_10.1: %I.type = symbolic_binding U, 0 [symbolic = %U.loc6_10.1 (constants.%U)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %B1.decl: %I.type = alias_decl @B1 [symbolic = %U.loc6_10.1 (constants.%U)]
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%B.9f5
// CHECK:STDOUT:     .U = <poisoned>
// CHECK:STDOUT:     .B1 = %B1.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @D {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%D
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.F(@I.%Self: %I.type) {
// CHECK:STDOUT:   fn();
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.G(@I.%Self: %I.type, %V.loc16_17.2: %J.type) {
// CHECK:STDOUT:   %V.patt.loc16_17.2: %pattern_type.4a2 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc16_17.2 (constants.%V.patt)]
// CHECK:STDOUT:   %V.loc16_17.1: %J.type = symbolic_binding V, 1 [symbolic = %V.loc16_17.1 (constants.%V)]
// CHECK:STDOUT:   %V.as_type.loc16_28.1: type = facet_access_type %V.loc16_17.1 [symbolic = %V.as_type.loc16_28.1 (constants.%V.as_type)]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%V.loc16_17.1) [symbolic = %I.impl_witness (constants.%I.impl_witness.060)]
// CHECK:STDOUT:   %I.facet.loc16_28.1: %I.type = facet_value %V.as_type.loc16_28.1, (%I.impl_witness) [symbolic = %I.facet.loc16_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:   %B.loc16_28.1: type = class_type @B, @B(%I.facet.loc16_28.1) [symbolic = %B.loc16_28.1 (constants.%B.101)]
// CHECK:STDOUT:   %.loc16_28.1: Core.Form = init_form %B.loc16_28.1 [symbolic = %.loc16_28.1 (constants.%.dec)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %B.loc16_28.1 [symbolic = %pattern_type (constants.%pattern_type.ba4)]
// CHECK:STDOUT:   %return.param_patt.loc16_28.2: @I.WithSelf.G.%pattern_type (%pattern_type.ba4) = out_param_pattern [symbolic = %return.param_patt.loc16_28.2 (constants.%return.param_patt.102)]
// CHECK:STDOUT:   %return.patt.loc16_22.2: @I.WithSelf.G.%pattern_type (%pattern_type.ba4) = return_slot_pattern %return.param_patt.loc16_28.2, %B.loc16_28.1 [symbolic = %return.patt.loc16_22.2 (constants.%return.patt.518)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: @I.WithSelf.G.%B.loc16_28.1 (%B.101);
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @T.as_type.as.I.impl.F(@T.as_type.as.I.impl.%T.loc19: %J.type) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @T.as_type.as.I.impl.G(@T.as_type.as.I.impl.%T.loc19: %J.type, %V.loc25_17.2: %J.type) {
// CHECK:STDOUT:   %V.patt.loc25_17.2: %pattern_type.4a2 = symbolic_binding_pattern V, 1 [symbolic = %V.patt.loc25_17.2 (constants.%V.patt)]
// CHECK:STDOUT:   %V.loc25_17.1: %J.type = symbolic_binding V, 1 [symbolic = %V.loc25_17.1 (constants.%V)]
// CHECK:STDOUT:   %V.as_type.loc25_28.1: type = facet_access_type %V.loc25_17.1 [symbolic = %V.as_type.loc25_28.1 (constants.%V.as_type)]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness @T.as_type.as.I.impl.%I.impl_witness_table, @T.as_type.as.I.impl(%V.loc25_17.1) [symbolic = %I.impl_witness (constants.%I.impl_witness.060)]
// CHECK:STDOUT:   %I.facet.loc25_28.1: %I.type = facet_value %V.as_type.loc25_28.1, (%I.impl_witness) [symbolic = %I.facet.loc25_28.1 (constants.%I.facet.ddc)]
// CHECK:STDOUT:   %B.loc25_28.1: type = class_type @B, @B(%I.facet.loc25_28.1) [symbolic = %B.loc25_28.1 (constants.%B.101)]
// CHECK:STDOUT:   %.loc25_28.1: Core.Form = init_form %B.loc25_28.1 [symbolic = %.loc25_28.1 (constants.%.dec)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %B.loc25_28.1 [symbolic = %pattern_type (constants.%pattern_type.ba4)]
// CHECK:STDOUT:   %return.param_patt.loc25_28.2: @T.as_type.as.I.impl.G.%pattern_type (%pattern_type.ba4) = out_param_pattern [symbolic = %return.param_patt.loc25_28.2 (constants.%return.param_patt.102)]
// CHECK:STDOUT:   %return.patt.loc25_22.2: @T.as_type.as.I.impl.G.%pattern_type (%pattern_type.ba4) = return_slot_pattern %return.param_patt.loc25_28.2, %B.loc25_28.1 [symbolic = %return.patt.loc25_22.2 (constants.%return.patt.518)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %B.loc25_28.1 [symbolic = %require_complete (constants.%require_complete)]
// CHECK:STDOUT:   %B.val: @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) = struct_value () [symbolic = %B.val (constants.%B.val.771)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %.loc26_13.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc26_13.2: init @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) to %return.param = class_init () [symbolic = %B.val (constants.%B.val.771)]
// CHECK:STDOUT:     %.loc26_14: init @T.as_type.as.I.impl.G.%B.loc25_28.1 (%B.101) = converted %.loc26_13.1, %.loc26_13.2 [symbolic = %B.val (constants.%B.val.771)]
// CHECK:STDOUT:     return %.loc26_14 to %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @Use() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %D_As_I.decl: %I.type = alias_decl @D_As_I [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %D_As_I.ref: %I.type = name_ref D_As_I, %D_As_I.decl [concrete = constants.%I.facet.580]
// CHECK:STDOUT:   %I.ref: type = name_ref I, file.%I.decl.loc4 [concrete = constants.%I.type]
// CHECK:STDOUT:   %F.ref: %I.assoc_type = name_ref F, @I.WithSelf.%assoc0 [concrete = constants.%assoc0]
// CHECK:STDOUT:   %impl.elem0: %.e3e = impl_witness_access constants.%I.impl_witness.17b, element0 [concrete = constants.%T.as_type.as.I.impl.F.bdc]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @T.as_type.as.I.impl.F(constants.%J.facet.30b) [concrete = constants.%T.as_type.as.I.impl.F.specific_fn]
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.call: init %empty_tuple.type = call %specific_fn()
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%U) {
// CHECK:STDOUT:   %U.patt.loc6_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc6_10.1 => constants.%U
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B1(constants.%U) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%Self.76c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%T) {
// CHECK:STDOUT:   %T.patt.loc12_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc12_21.1 => constants.%T
// CHECK:STDOUT:   %T.as_type.loc12_26.1 => constants.%T.as_type
// CHECK:STDOUT:   %.loc12_32 => constants.%.f3f
// CHECK:STDOUT:   %I.impl_witness.loc12_32.2 => constants.%I.impl_witness.0f4
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.f1c
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.3c4
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type => constants.%T.as_type.as.I.impl.G.type.c27
// CHECK:STDOUT:   %T.as_type.as.I.impl.G => constants.%T.as_type.as.I.impl.G.a23
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self.c2f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.845
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87d
// CHECK:STDOUT:   %I.WithSelf.G.type => constants.%I.WithSelf.G.type.015
// CHECK:STDOUT:   %I.WithSelf.G => constants.%I.WithSelf.G.fed
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%Self.c2f) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%V) {
// CHECK:STDOUT:   %T.patt.loc12_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc12_21.1 => constants.%V
// CHECK:STDOUT:   %T.as_type.loc12_26.1 => constants.%V.as_type
// CHECK:STDOUT:   %.loc12_32 => constants.%.7dd
// CHECK:STDOUT:   %I.impl_witness.loc12_32.2 => constants.%I.impl_witness.060
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%I.facet.ddc) {
// CHECK:STDOUT:   %U.patt.loc6_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc6_10.1 => constants.%I.facet.ddc
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.G(constants.%Self.c2f, constants.%V) {
// CHECK:STDOUT:   %V.patt.loc16_17.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc16_17.1 => constants.%V
// CHECK:STDOUT:   %V.as_type.loc16_28.1 => constants.%V.as_type
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.060
// CHECK:STDOUT:   %I.facet.loc16_28.1 => constants.%I.facet.ddc
// CHECK:STDOUT:   %B.loc16_28.1 => constants.%B.101
// CHECK:STDOUT:   %.loc16_28.1 => constants.%.dec
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.ba4
// CHECK:STDOUT:   %return.param_patt.loc16_28.2 => constants.%return.param_patt.102
// CHECK:STDOUT:   %return.patt.loc16_22.2 => constants.%return.patt.518
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%T) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.G(constants.%T, constants.%V) {
// CHECK:STDOUT:   %V.patt.loc25_17.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc25_17.1 => constants.%V
// CHECK:STDOUT:   %V.as_type.loc25_28.1 => constants.%V.as_type
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.060
// CHECK:STDOUT:   %I.facet.loc25_28.1 => constants.%I.facet.ddc
// CHECK:STDOUT:   %B.loc25_28.1 => constants.%B.101
// CHECK:STDOUT:   %.loc25_28.1 => constants.%.dec
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.ba4
// CHECK:STDOUT:   %return.param_patt.loc25_28.2 => constants.%return.param_patt.102
// CHECK:STDOUT:   %return.patt.loc25_22.2 => constants.%return.patt.518
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.d2d) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.d2d
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b83
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.a17
// CHECK:STDOUT:   %I.WithSelf.G.type => constants.%I.WithSelf.G.type.1a2
// CHECK:STDOUT:   %I.WithSelf.G => constants.%I.WithSelf.G.39a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.d2d) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.G(constants.%I.facet.d2d, constants.%V) {
// CHECK:STDOUT:   %V.patt.loc16_17.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc16_17.1 => constants.%V
// CHECK:STDOUT:   %V.as_type.loc16_28.1 => constants.%V.as_type
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.060
// CHECK:STDOUT:   %I.facet.loc16_28.1 => constants.%I.facet.ddc
// CHECK:STDOUT:   %B.loc16_28.1 => constants.%B.101
// CHECK:STDOUT:   %.loc16_28.1 => constants.%.dec
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.ba4
// CHECK:STDOUT:   %return.param_patt.loc16_28.2 => constants.%return.param_patt.102
// CHECK:STDOUT:   %return.patt.loc16_22.2 => constants.%return.patt.518
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%J.facet.97a) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @J.WithSelf(constants.%J.facet.30b) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%J.facet.97a) {
// CHECK:STDOUT:   %T.patt.loc12_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc12_21.1 => constants.%J.facet.97a
// CHECK:STDOUT:   %T.as_type.loc12_26.1 => constants.%C
// CHECK:STDOUT:   %.loc12_32 => constants.%.b7f
// CHECK:STDOUT:   %I.impl_witness.loc12_32.2 => constants.%I.impl_witness.ba3
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.132
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.906
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type => constants.%T.as_type.as.I.impl.G.type.315
// CHECK:STDOUT:   %T.as_type.as.I.impl.G => constants.%T.as_type.as.I.impl.G.378
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.a1c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.a1c
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.7ec
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.2f0
// CHECK:STDOUT:   %I.WithSelf.G.type => constants.%I.WithSelf.G.type.72a
// CHECK:STDOUT:   %I.WithSelf.G => constants.%I.WithSelf.G.daf
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.G(constants.%J.facet.97a, constants.%J.facet.30b) {
// CHECK:STDOUT:   %V.patt.loc25_17.2 => constants.%V.patt
// CHECK:STDOUT:   %V.loc25_17.1 => constants.%J.facet.30b
// CHECK:STDOUT:   %V.as_type.loc25_28.1 => constants.%D
// CHECK:STDOUT:   %I.impl_witness => constants.%I.impl_witness.17b
// CHECK:STDOUT:   %I.facet.loc25_28.1 => constants.%I.facet.580
// CHECK:STDOUT:   %B.loc25_28.1 => constants.%B.5fd
// CHECK:STDOUT:   %.loc25_28.1 => constants.%.195
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.752
// CHECK:STDOUT:   %return.param_patt.loc25_28.2 => constants.%return.param_patt.110
// CHECK:STDOUT:   %return.patt.loc25_22.2 => constants.%return.patt.d3e
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type
// CHECK:STDOUT:   %B.val => constants.%B.val.917
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl(constants.%J.facet.30b) {
// CHECK:STDOUT:   %T.patt.loc12_21.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc12_21.1 => constants.%J.facet.30b
// CHECK:STDOUT:   %T.as_type.loc12_26.1 => constants.%D
// CHECK:STDOUT:   %.loc12_32 => constants.%.393
// CHECK:STDOUT:   %I.impl_witness.loc12_32.2 => constants.%I.impl_witness.17b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T.as_type.as.I.impl.F.type => constants.%T.as_type.as.I.impl.F.type.927
// CHECK:STDOUT:   %T.as_type.as.I.impl.F => constants.%T.as_type.as.I.impl.F.bdc
// CHECK:STDOUT:   %T.as_type.as.I.impl.G.type => constants.%T.as_type.as.I.impl.G.type.eb5
// CHECK:STDOUT:   %T.as_type.as.I.impl.G => constants.%T.as_type.as.I.impl.G.44a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @B(constants.%I.facet.580) {
// CHECK:STDOUT:   %U.patt.loc6_10.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc6_10.1 => constants.%I.facet.580
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.580) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.580
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.9ce
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.28c
// CHECK:STDOUT:   %I.WithSelf.G.type => constants.%I.WithSelf.G.type.064
// CHECK:STDOUT:   %I.WithSelf.G => constants.%I.WithSelf.G.e5d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @T.as_type.as.I.impl.F(constants.%J.facet.30b) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
