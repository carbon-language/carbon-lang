// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
// TODO: Add ranges and switch to "--dump-sem-ir-ranges=only".
// EXTRA-ARGS: --dump-sem-ir-ranges=if-present
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/impl/fail_self_type_mismatch.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/impl/fail_self_type_mismatch.carbon

class C[T: type](X: T) {}

interface I {
  // Uses of `Self` inside the definition of `I` have type `I`.
  fn F(c: C(Self));
}

impl bool as I {
  // In this scope, `Self` is `bool`, but the signature of `F` uses the `Self`
  // from the interface, not the `Self` from the impl.

  fn F(c: C(bool as I));
}

impl i32 as I {
  // CHECK:STDERR:        ╭─┤ fail_self_type_mismatch.carbon:[[@LINE+14]]:3
  // CHECK:STDERR:        │   fn F(c: C(Self));
  // CHECK:STDERR:        ·   ────────┬────────
  // CHECK:STDERR:        ·           ╰──┤ while building thunk to match the signature of this function
  // CHECK:STDERR:        ·              │ [ThunkSignature]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   fn F(c: C(i32));
  // CHECK:STDERR:        ·   ━━━━━┳━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot implicitly convert expression of type `C(i32 as I)` to
  // CHECK:STDERR:        ·        │  ┃        `C(i32)`
  // CHECK:STDERR:        ·        │  ┃        [ConversionFailure]
  // CHECK:STDERR:        ·        ╰────┤ initializing function parameter [InCallToFunctionParam]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  fn F(c: C(i32));
}

// CHECK:STDOUT: --- fail_self_type_mismatch.carbon = $fail_self_type_mismatch
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T: type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d1c4.1: type = pattern_type %T [symbolic]
// CHECK:STDOUT:   %X.patt.9f0: %pattern_type.51d1c4.1 = symbolic_binding_pattern X, 1 [symbolic]
// CHECK:STDOUT:   %X: %T = symbolic_binding X, 1 [symbolic]
// CHECK:STDOUT:   %C.type: type = parameterized_class_name_type @C [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %C.generic: %C.type = struct_value () [concrete]
// CHECK:STDOUT:   %C.414: type = class_type @C, @C(%T, %X) [symbolic]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %I.type: type = facet_type <@I> [concrete]
// CHECK:STDOUT:   %Self.c2f: %I.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %pattern_type.f4e: type = pattern_type %I.type [concrete]
// CHECK:STDOUT:   %X.patt.b77: %pattern_type.f4e = symbolic_binding_pattern X, 1 [symbolic]
// CHECK:STDOUT:   %C.34e: type = class_type @C, @C(%I.type, %Self.c2f) [symbolic]
// CHECK:STDOUT:   %pattern_type.725: type = pattern_type %C.34e [symbolic]
// CHECK:STDOUT:   %c.param_patt.cc9: %pattern_type.725 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %c.patt.08e: %pattern_type.725 = wrapper_binding_pattern c, %c.param_patt.cc9 [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.type.845: type = fn_type @I.WithSelf.F, @I.WithSelf(%Self.c2f) [symbolic]
// CHECK:STDOUT:   %I.WithSelf.F.87da: %I.WithSelf.F.type.845 = struct_value () [symbolic]
// CHECK:STDOUT:   %I.assoc_type: type = assoc_entity_type @I [concrete]
// CHECK:STDOUT:   %assoc0.e22: %I.assoc_type = assoc_entity element0, @I.WithSelf.%I.WithSelf.F.decl [concrete]
// CHECK:STDOUT:   %.cb2: <witness> = impl_self_witness bool, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.95c: <witness> = impl_witness @bool.as.I.impl.%I.impl_witness_table [concrete]
// CHECK:STDOUT:   %I.facet.b3e: %I.type = facet_value bool, (%I.impl_witness.95c) [concrete]
// CHECK:STDOUT:   %C.28e: type = class_type @C, @C(%I.type, %I.facet.b3e) [concrete]
// CHECK:STDOUT:   %pattern_type.0d8: type = pattern_type %C.28e [concrete]
// CHECK:STDOUT:   %c.param_patt.fc4: %pattern_type.0d8 = value_param_pattern [concrete]
// CHECK:STDOUT:   %c.patt.e08: %pattern_type.0d8 = wrapper_binding_pattern c, %c.param_patt.fc4 [concrete]
// CHECK:STDOUT:   %bool.as.I.impl.F.type: type = fn_type @bool.as.I.impl.F [concrete]
// CHECK:STDOUT:   %bool.as.I.impl.F: %bool.as.I.impl.F.type = struct_value () [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.b32: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.b3e) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.0fb: %I.WithSelf.F.type.b32 = struct_value () [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %Int.type: type = parameterized_class_name_type @Int [concrete]
// CHECK:STDOUT:   %Int.generic: %Int.type = struct_value () [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %.c43: <witness> = impl_self_witness %i32, @I [symbolic_self]
// CHECK:STDOUT:   %I.impl_witness.258: <witness> = impl_witness @i32.as.I.impl.%I.impl_witness_table [concrete]
// CHECK:STDOUT:   %X.patt.29f: %pattern_type.e48 = symbolic_binding_pattern X, 1 [symbolic]
// CHECK:STDOUT:   %C.a70: type = class_type @C, @C(type, %i32) [concrete]
// CHECK:STDOUT:   %pattern_type.ca5: type = pattern_type %C.a70 [concrete]
// CHECK:STDOUT:   %c.param_patt.2f7: %pattern_type.ca5 = value_param_pattern [concrete]
// CHECK:STDOUT:   %c.patt.85e: %pattern_type.ca5 = wrapper_binding_pattern c, %c.param_patt.2f7 [concrete]
// CHECK:STDOUT:   %i32.as.I.impl.F.type.48cdab.1: type = fn_type @i32.as.I.impl.F.loc44_18.1 [concrete]
// CHECK:STDOUT:   %i32.as.I.impl.F.bd5be1.1: %i32.as.I.impl.F.type.48cdab.1 = struct_value () [concrete]
// CHECK:STDOUT:   %I.facet.148: %I.type = facet_value %i32, (%I.impl_witness.258) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.type.e60: type = fn_type @I.WithSelf.F, @I.WithSelf(%I.facet.148) [concrete]
// CHECK:STDOUT:   %I.WithSelf.F.87d4: %I.WithSelf.F.type.e60 = struct_value () [concrete]
// CHECK:STDOUT:   %C.fce: type = class_type @C, @C(%I.type, %I.facet.148) [concrete]
// CHECK:STDOUT:   %pattern_type.6bb: type = pattern_type %C.fce [concrete]
// CHECK:STDOUT:   %c.param_patt.3da: %pattern_type.6bb = value_param_pattern [concrete]
// CHECK:STDOUT:   %c.patt.0df: %pattern_type.6bb = wrapper_binding_pattern c, %c.param_patt.3da [concrete]
// CHECK:STDOUT:   %i32.as.I.impl.F.type.48cdab.2: type = fn_type @i32.as.I.impl.F.loc44_18.2 [concrete]
// CHECK:STDOUT:   %i32.as.I.impl.F.bd5be1.2: %i32.as.I.impl.F.type.48cdab.2 = struct_value () [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Bool = %Core.Bool
// CHECK:STDOUT:     .Int = %Core.Int
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Bool: type = import_ref Core//prelude/parts/bool, Bool, loaded [concrete = bool]
// CHECK:STDOUT:   %Core.Int: %Int.type = import_ref Core//prelude/parts/int, Int, loaded [concrete = constants.%Int.generic]
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %C.decl: %C.type = class_decl @C [concrete = constants.%C.generic] {
// CHECK:STDOUT:     %T.patt.loc15_10.1: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_10.2 (constants.%T.patt)]
// CHECK:STDOUT:     %X.patt.loc15_19.1: @C.%pattern_type (%pattern_type.51d1c4.1) = symbolic_binding_pattern X, 1 [symbolic = %X.patt.loc15_19.2 (constants.%X.patt.9f0)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc15_12.1: type = splice_block %.loc15_12.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen.loc15_10: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc15_12.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc15_10.2: type = symbolic_binding T, 0 [symbolic = %T.loc15_10.1 (constants.%T)]
// CHECK:STDOUT:     %.loc15_21: type = splice_block %T.ref [symbolic = %T.loc15_10.1 (constants.%T)] {
// CHECK:STDOUT:       %.Self.frozen.loc15_19: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %T.ref: type = name_ref T, %T.loc15_10.2 [symbolic = %T.loc15_10.1 (constants.%T)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %X.loc15_19.2: @C.%T.loc15_10.1 (%T) = symbolic_binding X, 1 [symbolic = %X.loc15_19.1 (constants.%X)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.decl: type = interface_decl @I [concrete = constants.%I.type] {} {}
// CHECK:STDOUT:   impl_decl @bool.as.I.impl [concrete] {} {
// CHECK:STDOUT:     %.loc22: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:     %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc22: <witness> = impl_self_witness @bool.as.I.impl.%.loc22, @I [symbolic_self = constants.%.cb2]
// CHECK:STDOUT:   impl_decl @i32.as.I.impl [concrete] {} {
// CHECK:STDOUT:     %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:     %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc29: <witness> = impl_self_witness @i32.as.I.impl.%i32, @I [symbolic_self = constants.%.c43]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = constants.%Self.c2f]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %I.WithSelf.F.decl: @I.WithSelf.%I.WithSelf.F.type (%I.WithSelf.F.type.845) = fn_decl @I.WithSelf.F [symbolic = @I.WithSelf.%I.WithSelf.F (constants.%I.WithSelf.F.87da)] {
// CHECK:STDOUT:     %c.param_patt.loc19_9.1: @I.WithSelf.F.%pattern_type (%pattern_type.725) = value_param_pattern [symbolic = %c.param_patt.loc19_9.2 (constants.%c.param_patt.cc9)]
// CHECK:STDOUT:     %c.patt.loc19_9.1: @I.WithSelf.F.%pattern_type (%pattern_type.725) = wrapper_binding_pattern c, %c.param_patt.loc19_9.1 [symbolic = %c.patt.loc19_9.2 (constants.%c.patt.08e)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %c.param: @I.WithSelf.F.%C.loc19_17.1 (%C.34e) = value_param call_param0
// CHECK:STDOUT:     %.loc19: type = splice_block %C.loc19_17.2 [symbolic = %C.loc19_17.1 (constants.%C.34e)] {
// CHECK:STDOUT:       %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:       %Self.ref: %I.type = name_ref Self, @I.%Self [symbolic = %Self (constants.%Self.c2f)]
// CHECK:STDOUT:       %C.loc19_17.2: type = class_type @C, @C(constants.%I.type, constants.%Self.c2f) [symbolic = %C.loc19_17.1 (constants.%C.34e)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: @I.WithSelf.F.%C.loc19_17.1 (%C.34e) = wrapper_binding c, %c.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %assoc0: %I.assoc_type = assoc_entity element0, %I.WithSelf.F.decl [concrete = constants.%assoc0.e22]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .C = <poisoned>
// CHECK:STDOUT:   .C = <poisoned>
// CHECK:STDOUT:   .F = @I.WithSelf.%assoc0
// CHECK:STDOUT:   .I = <poisoned>
// CHECK:STDOUT:   witness = (@I.WithSelf.%I.WithSelf.F.decl)
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @bool.as.I.impl: %.loc22 as %I.ref {
// CHECK:STDOUT:   %bool.as.I.impl.F.decl: %bool.as.I.impl.F.type = fn_decl @bool.as.I.impl.F [concrete = constants.%bool.as.I.impl.F] {
// CHECK:STDOUT:     %c.param_patt: %pattern_type.0d8 = value_param_pattern [concrete = constants.%c.param_patt.fc4]
// CHECK:STDOUT:     %c.patt: %pattern_type.0d8 = wrapper_binding_pattern c, %c.param_patt [concrete = constants.%c.patt.e08]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %c.param: %C.28e = value_param call_param0
// CHECK:STDOUT:     %.loc26_22: type = splice_block %C [concrete = constants.%C.28e] {
// CHECK:STDOUT:       %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:       %.loc26_13: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:       %I.ref: type = name_ref I, file.%I.decl [concrete = constants.%I.type]
// CHECK:STDOUT:       %I.facet: %I.type = facet_value %.loc26_13, (constants.%I.impl_witness.95c) [concrete = constants.%I.facet.b3e]
// CHECK:STDOUT:       %.loc26_18: %I.type = converted %.loc26_13, %I.facet [concrete = constants.%I.facet.b3e]
// CHECK:STDOUT:       %C: type = class_type @C, @C(constants.%I.type, constants.%I.facet.b3e) [concrete = constants.%C.28e]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: %C.28e = wrapper_binding c, %c.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.impl_witness_table = impl_witness_table (%bool.as.I.impl.F.decl), @bool.as.I.impl [concrete]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness %I.impl_witness_table [concrete = constants.%I.impl_witness.95c]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .C = <poisoned>
// CHECK:STDOUT:   .I = <poisoned>
// CHECK:STDOUT:   .F = %bool.as.I.impl.F.decl
// CHECK:STDOUT:   extend %I.ref
// CHECK:STDOUT:   witness = %I.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: impl @i32.as.I.impl: %i32 as %I.ref {
// CHECK:STDOUT:   %i32.as.I.impl.F.decl.loc44_18.1: %i32.as.I.impl.F.type.48cdab.1 = fn_decl @i32.as.I.impl.F.loc44_18.1 [concrete = constants.%i32.as.I.impl.F.bd5be1.1] {
// CHECK:STDOUT:     %c.param_patt: %pattern_type.ca5 = value_param_pattern [concrete = constants.%c.param_patt.2f7]
// CHECK:STDOUT:     %c.patt: %pattern_type.ca5 = wrapper_binding_pattern c, %c.param_patt [concrete = constants.%c.patt.85e]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %c.param: %C.a70 = value_param call_param0
// CHECK:STDOUT:     %.loc44: type = splice_block %C [concrete = constants.%C.a70] {
// CHECK:STDOUT:       %C.ref: %C.type = name_ref C, file.%C.decl [concrete = constants.%C.generic]
// CHECK:STDOUT:       %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:       %C: type = class_type @C, @C(type, constants.%i32) [concrete = constants.%C.a70]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %c: %C.a70 = wrapper_binding c, %c.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.as.I.impl.F.decl.loc44_18.2: %i32.as.I.impl.F.type.48cdab.2 = fn_decl @i32.as.I.impl.F.loc44_18.2 [concrete = constants.%i32.as.I.impl.F.bd5be1.2] {
// CHECK:STDOUT:     %.1: %pattern_type.6bb = specific_constant constants.%c.param_patt.3da, @I.WithSelf.F(constants.%I.facet.148) [concrete = constants.%c.param_patt.3da]
// CHECK:STDOUT:     %c.patt: %pattern_type.6bb = wrapper_binding_pattern c, %.1 [concrete = constants.%c.patt.0df]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %c.param: %C.fce = value_param call_param0
// CHECK:STDOUT:     %c: %C.fce = wrapper_binding c, %c.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.impl_witness_table = impl_witness_table (%i32.as.I.impl.F.decl.loc44_18.2), @i32.as.I.impl [concrete]
// CHECK:STDOUT:   %I.impl_witness: <witness> = impl_witness %I.impl_witness_table [concrete = constants.%I.impl_witness.258]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .C = <poisoned>
// CHECK:STDOUT:   .F = %i32.as.I.impl.F.decl.loc44_18.1
// CHECK:STDOUT:   extend %I.ref
// CHECK:STDOUT:   witness = %I.impl_witness
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @C(%T.loc15_10.2: type, %X.loc15_19.2: @C.%T.loc15_10.1 (%T)) {
// CHECK:STDOUT:   %T.patt.loc15_10.2: %pattern_type.e48 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc15_10.2 (constants.%T.patt)]
// CHECK:STDOUT:   %T.loc15_10.1: type = symbolic_binding T, 0 [symbolic = %T.loc15_10.1 (constants.%T)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.loc15_10.1 [symbolic = %pattern_type (constants.%pattern_type.51d1c4.1)]
// CHECK:STDOUT:   %X.patt.loc15_19.2: @C.%pattern_type (%pattern_type.51d1c4.1) = symbolic_binding_pattern X, 1 [symbolic = %X.patt.loc15_19.2 (constants.%X.patt.9f0)]
// CHECK:STDOUT:   %X.loc15_19.1: @C.%T.loc15_10.1 (%T) = symbolic_binding X, 1 [symbolic = %X.loc15_19.1 (constants.%X)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type.357]
// CHECK:STDOUT:     complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%C.414
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.WithSelf.F(@I.%Self: %I.type) {
// CHECK:STDOUT:   %Self: %I.type = symbolic_binding Self, 0 [symbolic = %Self (constants.%Self.c2f)]
// CHECK:STDOUT:   %C.loc19_17.1: type = class_type @C, @C(constants.%I.type, %Self) [symbolic = %C.loc19_17.1 (constants.%C.34e)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %C.loc19_17.1 [symbolic = %pattern_type (constants.%pattern_type.725)]
// CHECK:STDOUT:   %c.param_patt.loc19_9.2: @I.WithSelf.F.%pattern_type (%pattern_type.725) = value_param_pattern [symbolic = %c.param_patt.loc19_9.2 (constants.%c.param_patt.cc9)]
// CHECK:STDOUT:   %c.patt.loc19_9.2: @I.WithSelf.F.%pattern_type (%pattern_type.725) = wrapper_binding_pattern c, %c.param_patt.loc19_9.2 [symbolic = %c.patt.loc19_9.2 (constants.%c.patt.08e)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%c.param: @I.WithSelf.F.%C.loc19_17.1 (%C.34e));
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @bool.as.I.impl.F(%c.param: %C.28e);
// CHECK:STDOUT:
// CHECK:STDOUT: fn @i32.as.I.impl.F.loc44_18.1(%c.param: %C.a70);
// CHECK:STDOUT:
// CHECK:STDOUT: fn @i32.as.I.impl.F.loc44_18.2(%c.param: %C.fce) [thunk @i32.as.I.impl.%i32.as.I.impl.F.decl.loc44_18.1 for @I.WithSelf.%I.WithSelf.F.decl, @I.WithSelf.F(constants.%I.facet.148)] {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %F.ref: %i32.as.I.impl.F.type.48cdab.1 = name_ref F, @i32.as.I.impl.%i32.as.I.impl.F.decl.loc44_18.1 [concrete = constants.%i32.as.I.impl.F.bd5be1.1]
// CHECK:STDOUT:   %.loc44: %C.a70 = converted %c.param, <error> [concrete = <error>]
// CHECK:STDOUT:   %i32.as.I.impl.F.call: init %empty_tuple.type = call %F.ref(<error>)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%T, constants.%X) {
// CHECK:STDOUT:   %T.patt.loc15_10.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc15_10.1 => constants.%T
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.51d1c4.1
// CHECK:STDOUT:   %X.patt.loc15_19.2 => constants.%X.patt.9f0
// CHECK:STDOUT:   %X.loc15_19.1 => constants.%X
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self.c2f) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.845
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87da
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%I.type, constants.%Self.c2f) {
// CHECK:STDOUT:   %T.patt.loc15_10.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc15_10.1 => constants.%I.type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.f4e
// CHECK:STDOUT:   %X.patt.loc15_19.2 => constants.%X.patt.b77
// CHECK:STDOUT:   %X.loc15_19.1 => constants.%Self.c2f
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%Self.c2f) {
// CHECK:STDOUT:   %Self => constants.%Self.c2f
// CHECK:STDOUT:   %C.loc19_17.1 => constants.%C.34e
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.725
// CHECK:STDOUT:   %c.param_patt.loc19_9.2 => constants.%c.param_patt.cc9
// CHECK:STDOUT:   %c.patt.loc19_9.2 => constants.%c.patt.08e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%I.type, constants.%I.facet.b3e) {
// CHECK:STDOUT:   %T.patt.loc15_10.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc15_10.1 => constants.%I.type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.f4e
// CHECK:STDOUT:   %X.patt.loc15_19.2 => constants.%X.patt.b77
// CHECK:STDOUT:   %X.loc15_19.1 => constants.%I.facet.b3e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.b3e) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.b3e
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.b32
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.0fb
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.b3e) {
// CHECK:STDOUT:   %Self => constants.%I.facet.b3e
// CHECK:STDOUT:   %C.loc19_17.1 => constants.%C.28e
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.0d8
// CHECK:STDOUT:   %c.param_patt.loc19_9.2 => constants.%c.param_patt.fc4
// CHECK:STDOUT:   %c.patt.loc19_9.2 => constants.%c.patt.e08
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(type, constants.%i32) {
// CHECK:STDOUT:   %T.patt.loc15_10.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc15_10.1 => type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.e48
// CHECK:STDOUT:   %X.patt.loc15_19.2 => constants.%X.patt.29f
// CHECK:STDOUT:   %X.loc15_19.1 => constants.%i32
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%I.facet.148) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%I.facet.148
// CHECK:STDOUT:   %I.WithSelf.F.type => constants.%I.WithSelf.F.type.e60
// CHECK:STDOUT:   %I.WithSelf.F => constants.%I.WithSelf.F.87d4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf.F(constants.%I.facet.148) {
// CHECK:STDOUT:   %Self => constants.%I.facet.148
// CHECK:STDOUT:   %C.loc19_17.1 => constants.%C.fce
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.6bb
// CHECK:STDOUT:   %c.param_patt.loc19_9.2 => constants.%c.param_patt.3da
// CHECK:STDOUT:   %c.patt.loc19_9.2 => constants.%c.patt.0df
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @C(constants.%I.type, constants.%I.facet.148) {
// CHECK:STDOUT:   %T.patt.loc15_10.2 => constants.%T.patt
// CHECK:STDOUT:   %T.loc15_10.1 => constants.%I.type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.f4e
// CHECK:STDOUT:   %X.patt.loc15_19.2 => constants.%X.patt.b77
// CHECK:STDOUT:   %X.loc15_19.1 => constants.%I.facet.148
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT: }
// CHECK:STDOUT:
