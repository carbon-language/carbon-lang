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
// CHECK:STDOUT:   %Self.38c: %X.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Self.as_type.b69: type = facet_access_type %Self.38c [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Z.type.b04: type = facet_type <@Z, @Z(%T)> [symbolic]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %Self.c1b: %Z.type.b04 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.795: type = assoc_entity_type @Z, @Z(%T) [symbolic]
// CHECK:STDOUT:   %assoc0.43f: %Z.assoc_type.795 = assoc_entity element0, imports.%Main.F [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.20d: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%T, %Self.c1b) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.02d: %Z.WithSelf.F.type.20d = struct_value () [symbolic]
// CHECK:STDOUT:   %Z.type.b45c8f.1: type = facet_type <@Z, @Z(%Self.as_type.b69)> [symbolic]
// CHECK:STDOUT:   %Self.1f1: %Z.type.b45c8f.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %require_complete.1cc25c.1: <witness> = require_complete_type %Z.type.b45c8f.1 [symbolic]
// CHECK:STDOUT:   %pattern_type.76e: type = pattern_type %X.type [concrete]
// CHECK:STDOUT:   %A.patt: %pattern_type.76e = symbolic_binding_pattern A, 0 [symbolic]
// CHECK:STDOUT:   %A: %X.type = symbolic_binding A, 0 [symbolic]
// CHECK:STDOUT:   %Y.type: type = facet_type <@Y> [concrete]
// CHECK:STDOUT:   %Self.375: %Y.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Self.as_type.e83: type = facet_access_type %Self.375 [symbolic]
// CHECK:STDOUT:   %Z.type.99f: type = facet_type <@Z, @Z(%Self.as_type.e83)> [symbolic]
// CHECK:STDOUT:   %Self.70a: %Z.type.99f = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %pattern_type.1f6: type = pattern_type %Y.type [concrete]
// CHECK:STDOUT:   %B.patt: %pattern_type.1f6 = symbolic_binding_pattern B, 1 [symbolic]
// CHECK:STDOUT:   %B: %Y.type = symbolic_binding B, 1 [symbolic]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %A.as_type: type = facet_access_type %A [symbolic]
// CHECK:STDOUT:   %Z.type.b45c8f.2: type = facet_type <@Z, @Z(%A.as_type)> [symbolic]
// CHECK:STDOUT:   %require_complete.1cc25c.2: <witness> = require_complete_type %Z.type.b45c8f.2 [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.c1b: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type, %A) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.1ea: %Z.WithSelf.F.type.c1b = struct_value () [symbolic]
// CHECK:STDOUT:   %Z.assoc_type.7c5: type = assoc_entity_type @Z, @Z(%A.as_type) [symbolic]
// CHECK:STDOUT:   %assoc0.83f: %Z.assoc_type.7c5 = assoc_entity element0, imports.%Main.F [symbolic]
// CHECK:STDOUT:   %Z.type.82c: type = facet_type <@Z, @Z(%A.as_type):identified> [symbolic]
// CHECK:STDOUT:   %require_complete.1bd: <witness> = require_complete_type %Z.type.82c [symbolic]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %A, @Z, @Z(%A.as_type) [symbolic]
// CHECK:STDOUT:   %Z.facet: %Z.type.b45c8f.2 = facet_value %A.as_type, (%Z.lookup_impl_witness) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.type.2b1: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type, %Z.facet) [symbolic]
// CHECK:STDOUT:   %Z.WithSelf.F.96f: %Z.WithSelf.F.type.2b1 = struct_value () [symbolic]
// CHECK:STDOUT:   %.406: type = fn_type_with_self_type %Z.WithSelf.F.type.2b1, %Z.facet [symbolic]
// CHECK:STDOUT:   %impl.elem0: %.406 = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn: <specific function> = specific_impl_function %impl.elem0, @Z.WithSelf.F(%A.as_type, %Z.facet) [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Z = import_ref Main//a, Z, unloaded
// CHECK:STDOUT:   %Main.Y: type = import_ref Main//a, Y, loaded [concrete = constants.%Y.type]
// CHECK:STDOUT:   %Main.X: type = import_ref Main//a, X, loaded [concrete = constants.%X.type]
// CHECK:STDOUT:   %Main.import_ref.cad: type = import_ref Main//a, loc12_31, loaded [symbolic = @X.WithSelf.%Z.type (constants.%Z.type.b45c8f.1)]
// CHECK:STDOUT:   %Main.import_ref.d06: @Z.WithSelf.%Z.assoc_type (%Z.assoc_type.795) = import_ref Main//a, loc4_9, loaded [symbolic = @Z.WithSelf.%assoc0 (constants.%assoc0.43f)]
// CHECK:STDOUT:   %Main.F: @Z.WithSelf.%Z.WithSelf.F.type (%Z.WithSelf.F.type.20d) = import_ref Main//a, F, loaded [symbolic = @Z.WithSelf.%Z.WithSelf.F (constants.%Z.WithSelf.F.02d)]
// CHECK:STDOUT:   %Main.import_ref.b3bc94.2: type = import_ref Main//a, loc3_14, loaded [symbolic = @Z.%T (constants.%T)]
// CHECK:STDOUT:   %Main.import_ref.20a5fb.2: @Z.%Z.type (%Z.type.b04) = import_ref Main//a, loc3_22, loaded [symbolic = @Z.%Self (constants.%Self.c1b)]
// CHECK:STDOUT:   %Main.import_ref.c14 = import_ref Main//a, loc3_22, unloaded
// CHECK:STDOUT:   %Main.import_ref.b3bc94.3: type = import_ref Main//a, loc3_14, loaded [symbolic = @Z.%T (constants.%T)]
// CHECK:STDOUT:   %Main.import_ref.a57: type = import_ref Main//a, loc12_18, loaded [symbolic = @X.WithSelf.Self.as_type.impls.Z.type.require.%Self.as_type (constants.%Self.as_type.b69)]
// CHECK:STDOUT:   %Main.import_ref.5ce: type = import_ref Main//a, loc12_30, loaded [symbolic = @X.WithSelf.Self.as_type.impls.Z.type.require.%Z.type (constants.%Z.type.b45c8f.1)]
// CHECK:STDOUT:   %Main.import_ref.d93d02.2: %X.type = import_ref Main//a, loc11_14, loaded [symbolic = constants.%Self.38c]
// CHECK:STDOUT:   %Main.import_ref.899 = import_ref Main//a, loc11_14, unloaded
// CHECK:STDOUT:   %Main.import_ref.0e6 = import_ref Main//a, loc8_31, unloaded
// CHECK:STDOUT:   %Main.import_ref.836: type = import_ref Main//a, loc8_18, loaded [symbolic = @Y.WithSelf.Self.as_type.impls.Z.type.require.%Self.as_type (constants.%Self.as_type.e83)]
// CHECK:STDOUT:   %Main.import_ref.c33: type = import_ref Main//a, loc8_30, loaded [symbolic = @Y.WithSelf.Self.as_type.impls.Z.type.require.%Z.type (constants.%Z.type.99f)]
// CHECK:STDOUT:   %Main.import_ref.fe8e4b.2: %Y.type = import_ref Main//a, loc7_13, loaded [symbolic = constants.%Self.375]
// CHECK:STDOUT:   %Main.import_ref.8f6 = import_ref Main//a, loc7_13, unloaded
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
// CHECK:STDOUT:     %A.patt.loc4_15.1: %pattern_type.76e = symbolic_binding_pattern A, 0 [symbolic = %A.patt.loc4_15.2 (constants.%A.patt)]
// CHECK:STDOUT:     %B.patt.loc4_36.1: %pattern_type.1f6 = symbolic_binding_pattern B, 1 [symbolic = %B.patt.loc4_36.2 (constants.%B.patt)]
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
// CHECK:STDOUT:   %T.patt: %pattern_type.900 = symbolic_binding_pattern T, 0 [symbolic = %T.patt (constants.%T.patt)]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic = %T (constants.%T)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%T)> [symbolic = %Z.type (constants.%Z.type.b04)]
// CHECK:STDOUT:   %Self: @Z.%Z.type (%Z.type.b04) = symbolic_binding Self, 1 [symbolic = %Self (constants.%Self.c1b)]
// CHECK:STDOUT:
// CHECK:STDOUT:   interface {
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = imports.%Main.import_ref.c14
// CHECK:STDOUT:     .F = imports.%Main.import_ref.d06
// CHECK:STDOUT:     witness = (imports.%Main.F)
// CHECK:STDOUT:
// CHECK:STDOUT:   !requires:
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Y [from "a.carbon"] {
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = imports.%Main.import_ref.8f6
// CHECK:STDOUT:   extend imports.%Main.import_ref.0e6
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT:   @Y.WithSelf.Self.as_type.impls.Z.type.require {
// CHECK:STDOUT:     require imports.%Main.import_ref.836 impls imports.%Main.import_ref.c33
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: constraint @X [from "a.carbon"] {
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = imports.%Main.import_ref.899
// CHECK:STDOUT:   .F = <poisoned>
// CHECK:STDOUT:   extend imports.%Main.import_ref.cad
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT:   @X.WithSelf.Self.as_type.impls.Z.type.require {
// CHECK:STDOUT:     require imports.%Main.import_ref.a57 impls imports.%Main.import_ref.5ce
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @X.WithSelf.Self.as_type.impls.Z.type.require(imports.%Main.import_ref.d93d02.2: %X.type) [from "a.carbon"] {
// CHECK:STDOUT:   %Self: %X.type = symbolic_binding Self, 0 [symbolic = %Self (constants.%Self.38c)]
// CHECK:STDOUT:   %Self.as_type: type = facet_access_type %Self [symbolic = %Self.as_type (constants.%Self.as_type.b69)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%Self.as_type)> [symbolic = %Z.type (constants.%Z.type.b45c8f.1)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic require @Y.WithSelf.Self.as_type.impls.Z.type.require(imports.%Main.import_ref.fe8e4b.2: %Y.type) [from "a.carbon"] {
// CHECK:STDOUT:   %Self: %Y.type = symbolic_binding Self, 0 [symbolic = %Self (constants.%Self.375)]
// CHECK:STDOUT:   %Self.as_type: type = facet_access_type %Self [symbolic = %Self.as_type (constants.%Self.as_type.e83)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%Self.as_type)> [symbolic = %Z.type (constants.%Z.type.99f)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Z.WithSelf.F(imports.%Main.import_ref.b3bc94.2: type, imports.%Main.import_ref.20a5fb.2: @Z.%Z.type (%Z.type.b04)) [from "a.carbon"] {
// CHECK:STDOUT:   fn;
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%A.loc4_15.2: %X.type, %B.loc4_36.2: %Y.type) {
// CHECK:STDOUT:   %A.patt.loc4_15.2: %pattern_type.76e = symbolic_binding_pattern A, 0 [symbolic = %A.patt.loc4_15.2 (constants.%A.patt)]
// CHECK:STDOUT:   %A.loc4_15.1: %X.type = symbolic_binding A, 0 [symbolic = %A.loc4_15.1 (constants.%A)]
// CHECK:STDOUT:   %B.patt.loc4_36.2: %pattern_type.1f6 = symbolic_binding_pattern B, 1 [symbolic = %B.patt.loc4_36.2 (constants.%B.patt)]
// CHECK:STDOUT:   %B.loc4_36.1: %Y.type = symbolic_binding B, 1 [symbolic = %B.loc4_36.1 (constants.%B)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %A.as_type.loc5_4.2: type = facet_access_type %A.loc4_15.1 [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:   %Z.assoc_type: type = assoc_entity_type @Z, @Z(%A.as_type.loc5_4.2) [symbolic = %Z.assoc_type (constants.%Z.assoc_type.7c5)]
// CHECK:STDOUT:   %assoc0: @F.%Z.assoc_type (%Z.assoc_type.7c5) = assoc_entity element0, imports.%Main.F [symbolic = %assoc0 (constants.%assoc0.83f)]
// CHECK:STDOUT:   %Z.type: type = facet_type <@Z, @Z(%A.as_type.loc5_4.2)> [symbolic = %Z.type (constants.%Z.type.b45c8f.2)]
// CHECK:STDOUT:   %Z.lookup_impl_witness: <witness> = lookup_impl_witness %A.loc4_15.1, @Z, @Z(%A.as_type.loc5_4.2) [symbolic = %Z.lookup_impl_witness (constants.%Z.lookup_impl_witness)]
// CHECK:STDOUT:   %Z.facet: @F.%Z.type (%Z.type.b45c8f.2) = facet_value %A.as_type.loc5_4.2, (%Z.lookup_impl_witness) [symbolic = %Z.facet (constants.%Z.facet)]
// CHECK:STDOUT:   %Z.WithSelf.F.type: type = fn_type @Z.WithSelf.F, @Z.WithSelf(%A.as_type.loc5_4.2, %Z.facet) [symbolic = %Z.WithSelf.F.type (constants.%Z.WithSelf.F.type.2b1)]
// CHECK:STDOUT:   %.loc5_4.3: type = fn_type_with_self_type %Z.WithSelf.F.type, %Z.facet [symbolic = %.loc5_4.3 (constants.%.406)]
// CHECK:STDOUT:   %impl.elem0.loc5_4.2: @F.%.loc5_4.3 (%.406) = impl_witness_access %Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc5_4.2 (constants.%impl.elem0)]
// CHECK:STDOUT:   %specific_impl_fn.loc5_4.2: <specific function> = specific_impl_function %impl.elem0.loc5_4.2, @Z.WithSelf.F(%A.as_type.loc5_4.2, %Z.facet) [symbolic = %specific_impl_fn.loc5_4.2 (constants.%specific_impl_fn)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %A.ref: %X.type = name_ref A, %A.loc4_15.2 [symbolic = %A.loc4_15.1 (constants.%A)]
// CHECK:STDOUT:     %A.as_type.loc5_4.1: type = facet_access_type %A.ref [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:     %.loc5_4.1: type = converted %A.ref, %A.as_type.loc5_4.1 [symbolic = %A.as_type.loc5_4.2 (constants.%A.as_type)]
// CHECK:STDOUT:     %.loc5_4.2: @F.%Z.assoc_type (%Z.assoc_type.7c5) = specific_constant imports.%Main.import_ref.d06, @Z.WithSelf(constants.%A.as_type, constants.%A) [symbolic = %assoc0 (constants.%assoc0.83f)]
// CHECK:STDOUT:     %F.ref: @F.%Z.assoc_type (%Z.assoc_type.7c5) = name_ref F, %.loc5_4.2 [symbolic = %assoc0 (constants.%assoc0.83f)]
// CHECK:STDOUT:     %impl.elem0.loc5_4.1: @F.%.loc5_4.3 (%.406) = impl_witness_access constants.%Z.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc5_4.2 (constants.%impl.elem0)]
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
// CHECK:STDOUT: specific @Z.WithSelf(constants.%T, constants.%Self.c1b) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf.F(constants.%T, constants.%Self.c1b) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%Self.as_type.b69) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%Self.as_type.b69
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.1
// CHECK:STDOUT:   %Self => constants.%Self.1f1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf(constants.%Self.38c) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.38c
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.b69
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.1
// CHECK:STDOUT:   %require_complete => constants.%require_complete.1cc25c.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf.Self.as_type.impls.Z.type.require(constants.%Self.38c) {
// CHECK:STDOUT:   %Self => constants.%Self.38c
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.b69
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z(constants.%Self.as_type.e83) {
// CHECK:STDOUT:   %T.patt => constants.%T.patt
// CHECK:STDOUT:   %T => constants.%Self.as_type.e83
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Z.type => constants.%Z.type.99f
// CHECK:STDOUT:   %Self => constants.%Self.70a
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf(constants.%Self.375) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Y.WithSelf.Self.as_type.impls.Z.type.require(constants.%Self.375) {
// CHECK:STDOUT:   %Self => constants.%Self.375
// CHECK:STDOUT:   %Self.as_type => constants.%Self.as_type.e83
// CHECK:STDOUT:   %Z.type => constants.%Z.type.99f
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
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.2
// CHECK:STDOUT:   %require_complete => constants.%require_complete.1cc25c.2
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
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.2
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Z.WithSelf.F.type => constants.%Z.WithSelf.F.type.c1b
// CHECK:STDOUT:   %Z.WithSelf.F => constants.%Z.WithSelf.F.1ea
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.7c5
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.83f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @X.WithSelf(constants.%A):identified {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%A
// CHECK:STDOUT:   %Self.as_type => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.82c
// CHECK:STDOUT:   %require_complete => constants.%require_complete.1bd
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
// CHECK:STDOUT:   %Z.type => constants.%Z.type.82c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf(constants.%A.as_type, constants.%Z.facet) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %T => constants.%A.as_type
// CHECK:STDOUT:   %Z.type => constants.%Z.type.b45c8f.2
// CHECK:STDOUT:   %Self => constants.%Z.facet
// CHECK:STDOUT:   %Z.WithSelf.F.type => constants.%Z.WithSelf.F.type.2b1
// CHECK:STDOUT:   %Z.WithSelf.F => constants.%Z.WithSelf.F.96f
// CHECK:STDOUT:   %Z.assoc_type => constants.%Z.assoc_type.7c5
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.83f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Z.WithSelf.F(constants.%A.as_type, constants.%Z.facet) {}
// CHECK:STDOUT:
