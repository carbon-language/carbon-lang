// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/require_import.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/require_import.carbon

// --- a.carbon
library "[[@TEST_NAME]]";

interface Z(T: type) {
  fn F();
}

interface Y {
  extend require impls Z(Self);
}

constraint X {
  extend require impls Z(Self);
}

// --- a.impl.carbon
//@include-in-dumps
impl library "[[@TEST_NAME]]";

fn F(generic A: X, unused generic B: Y) {
  A.F();
}

// --- fail_todo_symbolic_facet_interface_requires_interface.carbon
library "[[@TEST_NAME]]";

import library "a";

fn F(generic B: Y) {
  // TODO: We find the name F, but then fail to do impl lookup for `F` in `B:
  // Y` since the identified facet type doesn't include Z. We need to be able to
  // find a symbolic facet from the require decl in Y during impl lookup.
  //
  // CHECK:STDERR:        ╭─┤ fail_todo_symbolic_facet_interface_requires_interface.carbon:[[@LINE+8]]:3
  // CHECK:STDERR: ->     │   B.F();
  // CHECK:STDERR:        ·   ┳━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access member of interface `Z(B)` in type `B` that does not
  // CHECK:STDERR:        ·      ┃        implement that interface
  // CHECK:STDERR:        ·      ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  B.F();
}

// CHECK:STDOUT: --- a.impl.carbon = $a.impl
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %X.type: type = facet_type <@X> [concrete]
// CHECK:STDOUT:   %Self.a55: %X.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Self.as_type.3e6: type = facet_access_type %Self.a55 [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.b9b: type = facet_type <@Z, @Z(%T)> [symbolic]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %Self.a64: %Z.type.b9b = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.f6d: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%T, %Self.a64) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.c34: %Z.WithSelf.F.type.f6d = struct_value () [symbolic]
// CHECK:STDOUT:   %Z.type.535b51.1: type = facet_type <@Z, @Z(%Self.as_type.3e6)> [symbolic]
// CHECK:STDOUT:   %Self.657: %Z.type.535b51.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %require_complete.23313d.1: <witness> = require_complete_type %Z.type.535b51.1 [symbolic]
// CHECK:STDOUT:   %pattern_type.657: type = pattern_type %X.type [concrete]
// CHECK:STDOUT:   %A.patt: %pattern_type.657 = symbolic_binding_pattern A, 0 [symbolic]
// CHECK:STDOUT:   %A: %X.type = symbolic_binding A, 0 [symbolic]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %Self.b6b: %Y.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Self.as_type.d42: type = facet_access_type %Self.b6b [symbolic]
// CHECK:STDOUT:   %Z.type.44d: type = facet_type <@Z, @Z(%Self.as_type.d42)> [symbolic]
// CHECK:STDOUT:   %Self.fd6: %Z.type.44d = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %pattern_type.edb: type = pattern_type %Y.type [concrete]
// CHECK:STDOUT:   %B.patt: %pattern_type.edb = symbolic_binding_pattern B, 1 [symbolic]
// CHECK:STDOUT:   %B: %Y.type = symbolic_binding B, 1 [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %A.as_type: type = facet_access_type %A [symbolic]
// CHECK:STDOUT:   %Z.type.535b51.2: type = facet_type <@Z, @Z(%A.as_type)> [symbolic]
// CHECK:STDOUT:   %require_complete.23313d.2: <witness> = require_complete_type %Z.type.535b51.2 [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.2cd: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type, %A) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.cfe: %Z.WithSelf.F.type.2cd = struct_value () [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.fad: type = assoc_entity_type @Z, @Z(%A.as_type) [symbolic]
// CHECK:STDOUT:   %assoc0.a71: %Z.assoc_type.fad = assoc_entity element0, imports.%Main.import_ref.e88 [symbolic]
// CHECK:STDOUT:   %assoc0.d42: %Z.assoc_type.795 = assoc_entity element0, imports.%Main.import_ref.97c [symbolic]
// CHECK:STDOUT:   %Z.type.1af: type = facet_type <@Z, @Z(%A.as_type):identified> [symbolic]
// CHECK:STDOUT:   %require_complete.1a4: <witness> = require_complete_type %Z.type.1af [symbolic]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %A, @Z, @Z(%A.as_type) [symbolic]
// CHECK:STDOUT:   %Z.facet: %Z.type.535b51.2 = facet_value %A.as_type, (%Z.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.fb9: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type, %Z.facet) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.72d: %Z.WithSelf.F.type.fb9 = struct_value () [symbolic]
// CHECK:STDOUT:   %.a06: type = fn_type_with_self_type %Z.WithSelf.F.type.fb9, %Z.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0: %.a06 = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn: <specific function> = specific_impl_function %impl.elem0, @Z.WithSelf.F(%A.as_type, %Z.facet) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Z = import_ref Main//a, Z, unloaded
// CHECK:STDOUT:   %Main.Y: type = import_ref Main//a, Y, loaded [concrete = constants.%Y.type]
// CHECK:STDOUT:   %Main.X: type = import_ref Main//a, X, loaded [concrete = constants.%X.type]
// CHECK:STDOUT:   %Main.import_ref.4ac: type = import_ref Main//a, loc12_31, loaded [symbolic = @X.WithSelf.%Z.type (constants.%Z.type.535b51.1)]
// CHECK:STDOUT:   %Main.import_ref.a85: @Z.WithSelf.%Z.assoc_type (%Z.assoc_type.795) = import_ref Main//a, loc4_9, loaded [symbolic = @Z.WithSelf.%assoc0 (constants.%assoc0.d42)]
// CHECK:STDOUT:   %Main.F = import_ref Main//a, F, unloaded
// CHECK:STDOUT:   %Main.import_ref.e88: @Z.WithSelf.%Z.WithSelf.F.type (%Z.WithSelf.F.type.f6d) = import_ref Main//a, loc4_9, loaded [symbolic = @Z.WithSelf.%Z.WithSelf.F (constants.%Z.WithSelf.F.c34)]
// CHECK:STDOUT:   %Main.import_ref.b3bc94.2: type = import_ref Main//a, loc3_14, loaded [symbolic = @Z.%T (constants.%T)]
// CHECK:STDOUT:   %Main.import_ref.523ddb.2: @Z.%Z.type (%Z.type.b9b) = import_ref Main//a, loc3_22, loaded [symbolic = @Z.%Self (constants.%Self.a64)]
// CHECK:STDOUT:   %Main.import_ref.890 = import_ref Main//a, loc3_22, unloaded
// CHECK:STDOUT:   %Main.import_ref.b3bc94.3: type = import_ref Main//a, loc3_14, loaded [symbolic = @Z.%T (constants.%T)]
// CHECK:STDOUT:   %Main.import_ref.490: type = import_ref Main//a, loc12_18, loaded [symbolic = @X.WithSelf.Self.as_type.impls.Z.type.require.%Self.as_type (constants.%Self.as_type.3e6)]
// CHECK:STDOUT:   %Main.import_ref.67d: type = import_ref Main//a, loc12_30, loaded [symbolic = @X.WithSelf.Self.as_type.impls.Z.type.require.%Z.type (constants.%Z.type.535b51.1)]
// CHECK:STDOUT:   %Main.import_ref.dca2a1.2: %X.type = import_ref Main//a, loc11_14, loaded [symbolic = constants.%Self.a55]
// CHECK:STDOUT:   %Main.import_ref.5e6 = import_ref Main//a, loc11_14, unloaded
// CHECK:STDOUT:   %Main.import_ref.7fc = import_ref Main//a, loc8_31, unloaded
// CHECK:STDOUT:   %Main.import_ref.9c3: type = import_ref Main//a, loc8_18, loaded [symbolic = @Y.WithSelf.Self.as_type.impls.Z.type.require.%Self.as_type (constants.%Self.as_type.d42)]
// CHECK:STDOUT:   %Main.import_ref.e98: type = import_ref Main//a, loc8_30, loaded [symbolic = @Y.WithSelf.Self.as_type.impls.Z.type.require.%Z.type (constants.%Z.type.44d)]
// CHECK:STDOUT:   %Main.import_ref.2f5b45.2: %Y.type = import_ref Main//a, loc7_13, loaded [symbolic = constants.%Self.b6b]
// CHECK:STDOUT:   %Main.import_ref.d8f = import_ref Main//a, loc7_13, unloaded
// CHECK:STDOUT:   %Main.import_ref.97c = import_ref Main//a, loc4_9, unloaded
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Z = imports.%Main.Z
// CHECK:STDOUT:     .Y = imports.%Main.Y
// CHECK:STDOUT:     .X = imports.%Main.X
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %default.import.loc2_17.1 = import <none>
// CHECK:STDOUT:   %default.import.loc2_17.2 = import <none>
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %A.patt.loc4_15.1: %pattern_type.657 = symbolic_binding_pattern A, 0 [symbolic = %A.patt.loc4_15.2 (constants.%A.patt)]
// CHECK:STDOUT:     %B.patt.loc4_36.1: %pattern_type.edb = symbolic_binding_pattern B, 1 [symbolic = %B.patt.loc4_36.2 (constants.%B.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc4_17: type = splice_block %X.ref [concrete = constants.%X.type] {
// CHECK:STDOUT:       %.Self.frozen.loc4_15: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %X.ref: type = name_ref X, imports.%Main.X [concrete = constants.%X.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %A.loc4_15.2: %X.type = symbolic_binding A, 0 [symbolic = %A.loc4_15.1 (constants.%A)]
// CHECK:STDOUT:     %.loc4_38: type = splice_block %Y.ref [concrete = constants.%Y.type] {
// CHECK:STDOUT:       %.Self.frozen.loc4_36: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Y.ref: type = name_ref Y, imports.%Main.Y [concrete = constants.%Y.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %B.loc4_36.2: %Y.type = symbolic_binding B, 1 [symbolic = %B.loc4_36.1 (constants.%B)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic interface @Z(imports.%Main.import_ref.b3bc94.3: type) [from "a.carbon"] {
// CHECK:STDOUT:   %T.patt: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt (constants.%T.patt)]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic = %T (constants.%T)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T)> [symbolic = %Z.type (constants.%Z.type.b9b)]
// CHECK:STDOUT:   %Self: @Z.%Z.type (%Z.type.b9b) = symbolic_binding Self, 1 [symbolic = %Self (constants.%Self.a64)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = imports.%Main.import_ref.890
// CHECK:STDOUT:     .F = imports.%Main.import_ref.a85
// CHECK:STDOUT:     witness = (imports.%Main.F)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Y [from "a.carbon"] {
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = imports.%Main.import_ref.d8f
// CHECK:STDOUT:   extend imports.%Main.import_ref.7fc
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT:   @Y.WithSelf.Self.as_type.impls.Z.type.require {
// CHECK:STDOUT:     require imports.%Main.import_ref.9c3 impls imports.%Main.import_ref.e98
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: constraint @X [from "a.carbon"] {
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = imports.%Main.import_ref.5e6
// CHECK:STDOUT:   .F = <poisoned>
// CHECK:STDOUT:   extend imports.%Main.import_ref.4ac
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT:   @X.WithSelf.Self.as_type.impls.Z.type.require {
// CHECK:STDOUT:     require imports.%Main.import_ref.490 impls imports.%Main.import_ref.67d
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @X.WithSelf.Self.as_type.impls.Z.type.require(imports.%Main.import_ref.dca2a1.2: %X.type) [from "a.carbon"] {
// CHECK:STDOUT:   %Self: %X.type = symbolic_binding Self, 0 [symbolic = %Self (constants.%Self.a55)]
// CHECK:STDOUT:   %Self.as_type: type = facet_access_type %Self [symbolic = %Self.as_type (constants.%Self.as_type.3e6)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%Self.as_type)> [symbolic = %Z.type (constants.%Z.type.535b51.1)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @Y.WithSelf.Self.as_type.impls.Z.type.require(imports.%Main.import_ref.2f5b45.2: %Y.type) [from "a.carbon"] {
// CHECK:STDOUT:   %Self: %Y.type = symbolic_binding Self, 0 [symbolic = %Self (constants.%Self.b6b)]
// CHECK:STDOUT:   %Self.as_type: type = facet_access_type %Self [symbolic = %Self.as_type (constants.%Self.as_type.d42)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%Self.as_type)> [symbolic = %Z.type (constants.%Z.type.44d)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Z.WithSelf.F(imports.%Main.import_ref.b3bc94.2: type, imports.%Main.import_ref.523ddb.2: @Z.%Z.type (%Z.type.b9b)) [from "a.carbon"] {
// CHECK:STDOUT:   fn;
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%A.loc4_15.2: %X.type, %B.loc4_36.2: %Y.type) {
// CHECK:STDOUT:   %A.patt.loc4_15.2: %pattern_type.657 = symbolic_binding_pattern A, 0 [symbolic = %A.patt.loc4_15.2 (constants.%A.patt)]
// CHECK:STDOUT:   %A.loc4_15.1: %X.type = symbolic_binding A, 0 [symbolic = %A.loc4_15.1 (constants.%A)]
// CHECK:STDOUT:   %B.patt.loc4_36.2: %pattern_type.edb = symbolic_binding_pattern B, 1 [symbolic = %B.patt.loc4_36.2 (constants.%B.patt)]
// CHECK:STDOUT:   %B.loc4_36.1: %Y.type = symbolic_binding B, 1 [symbolic = %B.loc4_36.1 (constants.%B)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %A.as_type.loc5_4.2: type = facet_access_type %A.loc4_15.1 [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z, @Z(%A.as_type.loc5_4.2) [symbolic = %Z.assoc_type (constants.%Z.assoc_type.fad)]
// CHECK:STDOUT:   %assoc0: @F.%Z.assoc_type (%Z.assoc_type.fad) = assoc_entity element0, imports.%Main.import_ref.e88 [symbolic = %assoc0 (constants.%assoc0.a71)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%A.as_type.loc5_4.2)> [symbolic = %Z.type (constants.%Z.type.535b51.2)]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %A.loc4_15.1, @Z, @Z(%A.as_type.loc5_4.2) [symbolic = %Z.lookup_impl_witness (constants.%Z.lookup_impl_witness)]
// CHECK:STDOUT:   %Z.facet: @F.%Z.type (%Z.type.535b51.2) = facet_value %A.as_type.loc5_4.2, (%Z.lookup_impl_witness) [symbolic = %Z.facet (constants.%Z.facet)]
// CHECK:STDOUT:   %Z.WithSelf.F.type: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type.loc5_4.2, %Z.facet) [symbolic = %Z.WithSelf.F.type (constants.%Z.WithSelf.F.type.fb9)]
// CHECK:STDOUT:   %.loc5_4.3: type = fn_type_with_self_type %Z.WithSelf.F.type, %Z.facet [symbolic = %.loc5_4.3 (constants.%.a06)]
// CHECK:STDOUT:   %impl.elem0.loc5_4.2: @F.%.loc5_4.3 (%.a06) = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc5_4.2 (constants.%impl.elem0)]
// CHECK:STDOUT:   %specific_impl_fn.loc5_4.2: <specific function> = specific_impl_function %impl.elem0.loc5_4.2, @Z.WithSelf.F(%A.as_type.loc5_4.2, %Z.facet) [symbolic = %specific_impl_fn.loc5_4.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %A.ref: %X.type = name_ref A, %A.loc4_15.2 [symbolic = %A.loc4_15.1 (constants.%A)]
// CHECK:STDOUT:     %A.as_type.loc5_4.1: type = facet_access_type %A.ref [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:     %.loc5_4.1: type = converted %A.ref, %A.as_type.loc5_4.1 [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:     %.loc5_4.2: @F.%Z.assoc_type (%Z.assoc_type.fad) = specific_constant imports.%Main.import_ref.a85, @Z.WithSelf(constants.%A.as_type, constants.%A) [symbolic = %assoc0 (constants.%assoc0.a71)]
// CHECK:STDOUT:     %F.ref: @F.%Z.assoc_type (%Z.assoc_type.fad) = name_ref F, %.loc5_4.2 [symbolic = %assoc0 (constants.%assoc0.a71)]
// CHECK:STDOUT:     %impl.elem0.loc5_4.1: @F.%.loc5_4.3 (%.a06) = impl_witness_access constants.%Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc5_4.2 (constants.%impl.elem0)]
// CHECK:STDOUT:     %specific_impl_fn.loc5_4.1: <specific function> = specific_impl_function %impl.elem0.loc5_4.1, @Z.WithSelf.F(constants.%A.as_type, constants.%Z.facet) [symbolic = %specific_impl_fn.loc5_4.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:     %Z.WithSelf.F.call: init %empty_tuple.type = call %specific_impl_fn.loc5_4.1()
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%T) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%T
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T, constants.%Self.a64) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf.F(constants.%T, constants.%Self.a64) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%Self.as_type.3e6) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%Self.as_type.3e6
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.1
// CHECK:STDOUT:   %Self => constants.%Self.657
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf(constants.%Self.a55) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.a55
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.3e6
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.1
// CHECK:STDOUT:   %require_complete => constants.%require_complete.23313d.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf.Self.as_type.impls.Z.type.require(constants.%Self.a55) {
// CHECK:STDOUT:   %Self => constants.%Self.a55
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.3e6
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%Self.as_type.d42) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%Self.as_type.d42
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.44d
// CHECK:STDOUT:   %Self => constants.%Self.fd6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%Self.b6b) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf.Self.as_type.impls.Z.type.require(constants.%Self.b6b) {
// CHECK:STDOUT:   %Self => constants.%Self.b6b
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.d42
// CHECK:STDOUT:   %Z.type => constants.%Z.type.44d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%A, constants.%B) {
// CHECK:STDOUT:   %A.patt.loc4_15.2 => constants.%A.patt
// CHECK:STDOUT:   %A.loc4_15.1 => constants.%A
// CHECK:STDOUT:   %B.patt.loc4_36.2 => constants.%B.patt
// CHECK:STDOUT:   %B.loc4_36.1 => constants.%B
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf(constants.%A) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Self.as_type => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.2
// CHECK:STDOUT:   %require_complete => constants.%require_complete.23313d.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%A.as_type) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%A.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%A.as_type, constants.%A) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.2
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Z.WithSelf.F.type => constants.%Z.WithSelf.F.type.2cd
// CHECK:STDOUT:   %Z.WithSelf.F => constants.%Z.WithSelf.F.cfe
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.fad
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf(constants.%A):identified {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Self.as_type => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.1af
// CHECK:STDOUT:   %require_complete => constants.%require_complete.1a4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%A.as_type):identified {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%A.as_type
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf.Self.as_type.impls.Z.type.require(constants.%A):identified {
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Self.as_type => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.1af
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%A.as_type, constants.%Z.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.535b51.2
// CHECK:STDOUT:   %Self => constants.%Z.facet
// CHECK:STDOUT:   %Z.WithSelf.F.type => constants.%Z.WithSelf.F.type.fb9
// CHECK:STDOUT:   %Z.WithSelf.F => constants.%Z.WithSelf.F.72d
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.fad
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf.F(constants.%A.as_type, constants.%Z.facet) {}
// CHECK:STDOUT:
