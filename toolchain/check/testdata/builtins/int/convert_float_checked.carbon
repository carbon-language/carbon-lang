// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/int/convert_float_checked.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/int/convert_float_checked.carbon
// CHECK:STDERR:        ╭─┤ min_prelude/parts/float.carbon:12:9
// CHECK:STDERR: ->     │   adapt MakeFloat(N);
// CHECK:STDERR:        ·         ━━━━━━┳━━━━━
// CHECK:STDERR:        ·               ┗━━┫ error: unsupported floating-point bit width 65
// CHECK:STDERR:        ·                  ┃        [CompileTimeFloatBitWidth]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ fail_invalid_width.carbon
// CHECK:STDERR:        │ let unused a: f65 = ConvertTo(65).FromIntLiteral(1);
// CHECK:STDERR:        ·               ─┬─
// CHECK:STDERR:        ·                ╰──┤ in monomorphization of `f65` here [ResolvingSpecificHere]
// CHECK:STDERR:        ·                ╰────┤ in completion of type `f65` here [InTypeCompletion]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:

// --- int_to_float_checked.carbon
library "[[@TEST_NAME]]";

fn ConvertIntLiteralToFloatLiteral(a: Core.IntLiteral) -> Core.FloatLiteral = "int.convert_float_checked";
fn ConvertIntLiteralToF32(a: Core.IntLiteral) -> f32 = "int.convert_float_checked";

class Expect[T: type](N: T) {}
fn Test[T: type](generic N: T) -> Expect(N) { return {}; }

// --- identity.carbon
library "[[@TEST_NAME]]";
import library "int_to_float_checked";

fn F() {
  // Exact unsized float literal checked conversion.
  Test(ConvertIntLiteralToFloatLiteral(42) as f64) as Expect(42.0 as f64);

  // Direct exact sized float conversions.
  Test(ConvertIntLiteralToF32(12345)) as Expect(12345.0 as f32);
}

// --- fail_invalid_width.carbon
library "[[@TEST_NAME]]";

class ConvertTo(N: Core.IntLiteral) {
  fn FromIntLiteral(a: Core.IntLiteral) -> Core.Float(N) =
      "int.convert_float_checked";
}

// The conversion to the invalid type `f65` produces an error value. The only
// diagnostic is the one for the invalid bit width.
//@dump-sem-ir-begin
let unused a: f65 = ConvertTo(65).FromIntLiteral(1);
//@dump-sem-ir-end

// --- fail_lossy.carbon
library "[[@TEST_NAME]]";
import library "int_to_float_checked";

//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_lossy.carbon:[[@LINE+8]]:18
// CHECK:STDERR: ->     │ let lossy: f32 = ConvertIntLiteralToF32(123456789);
// CHECK:STDERR:        ·                  ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                  ┗━━┫ error: integer value 123456789 cannot be represented
// CHECK:STDERR:        ·                     ┃        exactly in floating-point type `f32`
// CHECK:STDERR:        ·                     ┃        [IntLossyConversionToFloat]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let lossy: f32 = ConvertIntLiteralToF32(123456789);
//@dump-sem-ir-end

// CHECK:STDOUT: --- fail_invalid_width.carbon = $fail_invalid_width
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %ConvertTo.type: type = parameterized_class_name_type @ConvertTo [concrete]
// CHECK:STDOUT:   %ConvertTo.generic: %ConvertTo.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_65: Core.IntLiteral = int_value 65 [concrete]
// CHECK:STDOUT:   %f65: type = class_type @Float, @Float(%int_65) [concrete]
// CHECK:STDOUT:   %pattern_type.47c: type = pattern_type %f65 [concrete]
// CHECK:STDOUT:   %a.patt.257: %pattern_type.47c = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %ConvertTo.cbc: type = class_type @ConvertTo, @ConvertTo(%int_65) [concrete]
// CHECK:STDOUT:   %ConvertTo.FromIntLiteral.type.e73: type = fn_type @ConvertTo.FromIntLiteral, @ConvertTo(%int_65) [concrete]
// CHECK:STDOUT:   %ConvertTo.FromIntLiteral.19e: %ConvertTo.FromIntLiteral.type.e73 = struct_value () [concrete]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %ConvertTo.FromIntLiteral.specific_fn: <specific function> = specific_function %ConvertTo.FromIntLiteral.19e, @ConvertTo.FromIntLiteral(%int_65) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f65: type = type_literal constants.%f65 [concrete = constants.%f65]
// CHECK:STDOUT:   %a: %f65 = wrapper_binding a, @__global_init.%.loc11_51.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.47c = value_binding_pattern a [concrete = constants.%a.patt.257]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %ConvertTo.ref: %ConvertTo.type = name_ref ConvertTo, file.%ConvertTo.decl [concrete = constants.%ConvertTo.generic]
// CHECK:STDOUT:   %int_65: Core.IntLiteral = int_value 65 [concrete = constants.%int_65]
// CHECK:STDOUT:   %ConvertTo: type = class_type @ConvertTo, @ConvertTo(constants.%int_65) [concrete = constants.%ConvertTo.cbc]
// CHECK:STDOUT:   %.loc11_34: %ConvertTo.FromIntLiteral.type.e73 = specific_constant @ConvertTo.%ConvertTo.FromIntLiteral.decl, @ConvertTo(constants.%int_65) [concrete = constants.%ConvertTo.FromIntLiteral.19e]
// CHECK:STDOUT:   %FromIntLiteral.ref: %ConvertTo.FromIntLiteral.type.e73 = name_ref FromIntLiteral, %.loc11_34 [concrete = constants.%ConvertTo.FromIntLiteral.19e]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1]
// CHECK:STDOUT:   %ConvertTo.FromIntLiteral.specific_fn: <specific function> = specific_function %FromIntLiteral.ref, @ConvertTo.FromIntLiteral(constants.%int_65) [concrete = constants.%ConvertTo.FromIntLiteral.specific_fn]
// CHECK:STDOUT:   %ConvertTo.FromIntLiteral.call: init %f65 = call %ConvertTo.FromIntLiteral.specific_fn(%int_1) [concrete = <error>]
// CHECK:STDOUT:   %.loc11_51.1: %f65 = value_of_initializer %ConvertTo.FromIntLiteral.call [concrete = <error>]
// CHECK:STDOUT:   %.loc11_51.2: %f65 = converted %ConvertTo.FromIntLiteral.call, %.loc11_51.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_lossy.carbon = $fail_lossy
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.239: type = pattern_type %f32.3bc [concrete]
// CHECK:STDOUT:   %lossy.patt: %pattern_type.239 = value_binding_pattern lossy [concrete]
// CHECK:STDOUT:   %ConvertIntLiteralToF32.type: type = fn_type @ConvertIntLiteralToF32 [concrete]
// CHECK:STDOUT:   %ConvertIntLiteralToF32: %ConvertIntLiteralToF32.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_123456789: Core.IntLiteral = int_value 123456789 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.ConvertIntLiteralToF32: %ConvertIntLiteralToF32.type = import_ref Main//int_to_float_checked, ConvertIntLiteralToF32, loaded [concrete = constants.%ConvertIntLiteralToF32]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f32: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %lossy: %f32.3bc = wrapper_binding lossy, @__global_init.%.loc13_50.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %lossy.patt: %pattern_type.239 = value_binding_pattern lossy [concrete = constants.%lossy.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %ConvertIntLiteralToF32.ref: %ConvertIntLiteralToF32.type = name_ref ConvertIntLiteralToF32, imports.%Main.ConvertIntLiteralToF32 [concrete = constants.%ConvertIntLiteralToF32]
// CHECK:STDOUT:   %int_123456789: Core.IntLiteral = int_value 123456789 [concrete = constants.%int_123456789]
// CHECK:STDOUT:   %ConvertIntLiteralToF32.call: init %f32.3bc = call %ConvertIntLiteralToF32.ref(%int_123456789) [concrete = <error>]
// CHECK:STDOUT:   %.loc13_50.1: %f32.3bc = value_of_initializer %ConvertIntLiteralToF32.call [concrete = <error>]
// CHECK:STDOUT:   %.loc13_50.2: %f32.3bc = converted %ConvertIntLiteralToF32.call, %.loc13_50.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
