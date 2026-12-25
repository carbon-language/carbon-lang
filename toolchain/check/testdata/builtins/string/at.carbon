// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/string/at.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/string/at.carbon

// --- symbolic.carbon

library "[[@TEST_NAME]]";

fn At(s: str, index: i64) -> char = "string.at";

fn TestSymbolicIndex(generic N: i64) -> char {
  //@dump-sem-ir-begin
  return At("Test", N);
  //@dump-sem-ir-end
}

fn TestSymbolicString(generic S: str) -> char {
  //@dump-sem-ir-begin
  return At(S, 0);
  //@dump-sem-ir-end
}

eval fn EvalAt(generic N: i64) -> char {
  return At("Test", N);
}

//@dump-sem-ir-begin
let c: char = EvalAt(1);
//@dump-sem-ir-end

// CHECK:STDOUT: --- symbolic.carbon = $symbolic
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %str.3d4: type = class_type @String [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %u64: type = class_type @UInt, @UInt(%int_64) [concrete]
// CHECK:STDOUT:   %int_8: Core.IntLiteral = int_value 8 [concrete]
// CHECK:STDOUT:   %u8: type = class_type @UInt, @UInt(%int_8) [concrete]
// CHECK:STDOUT:   %ptr.22f: type = ptr_type %u8 [concrete]
// CHECK:STDOUT:   %pattern_type.adf: type = pattern_type %str.3d4 [concrete]
// CHECK:STDOUT:   %i64: type = class_type @Int, @Int(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.c0e: type = pattern_type %i64 [concrete]
// CHECK:STDOUT:   %char: type = class_type @Char [concrete]
// CHECK:STDOUT:   %pattern_type.2ff: type = pattern_type %char [concrete]
// CHECK:STDOUT:   %At.type: type = fn_type @At [concrete]
// CHECK:STDOUT:   %At: %At.type = struct_value () [concrete]
// CHECK:STDOUT:   %N.patt.9e1: %pattern_type.c0e = symbolic_binding_pattern N, 0 [symbolic]
// CHECK:STDOUT:   %N.546: %i64 = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %str.47b: %ptr.22f = string_literal "Test" [concrete]
// CHECK:STDOUT:   %int_4: %u64 = int_value 4 [concrete]
// CHECK:STDOUT:   %String.val: %str.3d4 = struct_value (%str.47b, %int_4) [concrete]
// CHECK:STDOUT:   %S.patt: %pattern_type.adf = symbolic_binding_pattern S, 0 [symbolic]
// CHECK:STDOUT:   %S: %str.3d4 = symbolic_binding S, 0 [symbolic]
// CHECK:STDOUT:   %int_0.5c6: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.5a6: type = facet_type <@ImplicitAs, @ImplicitAs(%i64)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.402: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.2dc, @Core.IntLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.5a6 = facet_value Core.IntLiteral, (%ImplicitAs.impl_witness.402) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.203: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%i64, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.ba3: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.203, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.f65: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.605: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.f65 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.cb0: <bound method> = bound_method %int_0.5c6, %Core.IntLiteral.as.ImplicitAs.impl.Convert.605 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.IntLiteral.as.ImplicitAs.impl.Convert.605, @Core.IntLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method.e0f: <bound method> = bound_method %int_0.5c6, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_0.b72: %i64 = int_value 0 [concrete]
// CHECK:STDOUT:   %EvalAt.type: type = fn_type @EvalAt [concrete]
// CHECK:STDOUT:   %EvalAt: %EvalAt.type = struct_value () [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.2ff = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.d9f: <bound method> = bound_method %int_1.5b8, %Core.IntLiteral.as.ImplicitAs.impl.Convert.605 [concrete]
// CHECK:STDOUT:   %bound_method.81c: <bound method> = bound_method %int_1.5b8, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_1.836: %i64 = int_value 1 [concrete]
// CHECK:STDOUT:   %EvalAt.specific_fn: <specific function> = specific_function %EvalAt, @EvalAt(%int_1.836) [concrete]
// CHECK:STDOUT:   %int_101: %char = int_value 101 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.0a4: @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert.type (%Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846) = import_ref Core//prelude/parts/int, loc{{\d+_\d+}}, loaded [symbolic = @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert (constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.2dc = impl_witness_table (%Core.import_ref.0a4), @Core.IntLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %char: type = type_literal constants.%char [concrete = constants.%char]
// CHECK:STDOUT:   %c: %char = wrapper_binding c, @__global_init.%.loc23_23.4
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.2ff = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestSymbolicIndex(%N.loc6_31.2: %i64) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: %char {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %At.ref: %At.type = name_ref At, file.%At.decl [concrete = constants.%At]
// CHECK:STDOUT:     %str: %ptr.22f = string_literal "Test" [concrete = constants.%str.47b]
// CHECK:STDOUT:     %int_4: %u64 = int_value 4 [concrete = constants.%int_4]
// CHECK:STDOUT:     %String.val: %str.3d4 = struct_value (%str, %int_4) [concrete = constants.%String.val]
// CHECK:STDOUT:     %N.ref: %i64 = name_ref N, %N.loc6_31.2 [symbolic = %N.loc6_31.1 (constants.%N.546)]
// CHECK:STDOUT:     %At.call: init %char = call %At.ref(%String.val, %N.ref)
// CHECK:STDOUT:     return %At.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestSymbolicString(%S.loc12_32.2: %str.3d4) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() -> out %return.param: %char {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %At.ref: %At.type = name_ref At, file.%At.decl [concrete = constants.%At]
// CHECK:STDOUT:     %S.ref: %str.3d4 = name_ref S, %S.loc12_32.2 [symbolic = %S.loc12_32.1 (constants.%S)]
// CHECK:STDOUT:     %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0.5c6]
// CHECK:STDOUT:     %impl.elem0: %.ba3 = impl_witness_access constants.%ImplicitAs.impl_witness.402, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.605]
// CHECK:STDOUT:     %bound_method.loc14_16.1: <bound method> = bound_method %int_0, %impl.elem0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.cb0]
// CHECK:STDOUT:     %specific_fn: <specific function> = specific_function %impl.elem0, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:     %bound_method.loc14_16.2: <bound method> = bound_method %int_0, %specific_fn [concrete = constants.%bound_method.e0f]
// CHECK:STDOUT:     %Core.IntLiteral.as.ImplicitAs.impl.Convert.call: init %i64 = call %bound_method.loc14_16.2(%int_0) [concrete = constants.%int_0.b72]
// CHECK:STDOUT:     %.loc14_16.1: %i64 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%int_0.b72]
// CHECK:STDOUT:     %.loc14_16.2: %i64 = converted %int_0, %.loc14_16.1 [concrete = constants.%int_0.b72]
// CHECK:STDOUT:     %At.call: init %char = call %At.ref(%S.ref, %.loc14_16.2)
// CHECK:STDOUT:     return %At.call
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %EvalAt.ref: %EvalAt.type = name_ref EvalAt, file.%EvalAt.decl [concrete = constants.%EvalAt]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1.5b8]
// CHECK:STDOUT:   %impl.elem0: %.ba3 = impl_witness_access constants.%ImplicitAs.impl_witness.402, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.605]
// CHECK:STDOUT:   %bound_method.loc23_23.1: <bound method> = bound_method %int_1, %impl.elem0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.d9f]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc23_23.2: <bound method> = bound_method %int_1, %specific_fn [concrete = constants.%bound_method.81c]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call: init %i64 = call %bound_method.loc23_23.2(%int_1) [concrete = constants.%int_1.836]
// CHECK:STDOUT:   %.loc23_23.1: %i64 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%int_1.836]
// CHECK:STDOUT:   %.loc23_23.2: %i64 = converted %int_1, %.loc23_23.1 [concrete = constants.%int_1.836]
// CHECK:STDOUT:   %EvalAt.specific_fn: <specific function> = specific_function %EvalAt.ref, @EvalAt(constants.%int_1.836) [concrete = constants.%EvalAt.specific_fn]
// CHECK:STDOUT:   %EvalAt.call: init %char = call %EvalAt.specific_fn() [concrete = constants.%int_101]
// CHECK:STDOUT:   %.loc23_23.3: %char = value_of_initializer %EvalAt.call [concrete = constants.%int_101]
// CHECK:STDOUT:   %.loc23_23.4: %char = converted %EvalAt.call, %.loc23_23.3 [concrete = constants.%int_101]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestSymbolicIndex(constants.%N.546) {
// CHECK:STDOUT:   %N.patt.loc6_31.2 => constants.%N.patt.9e1
// CHECK:STDOUT:   %N.loc6_31.1 => constants.%N.546
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestSymbolicString(constants.%S) {
// CHECK:STDOUT:   %S.patt.loc12_32.2 => constants.%S.patt
// CHECK:STDOUT:   %S.loc12_32.1 => constants.%S
// CHECK:STDOUT: }
// CHECK:STDOUT:
