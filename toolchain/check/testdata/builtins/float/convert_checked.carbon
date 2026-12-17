// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/float/convert_checked.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/float/convert_checked.carbon
// CHECK:STDERR:        ╭─┤ min_prelude/parts/float.carbon:12:9
// CHECK:STDERR: ->     │   adapt MakeFloat(N);
// CHECK:STDERR:        ·         ━━━━━━┳━━━━━
// CHECK:STDERR:        ·               ┗━━┫ error: unsupported floating-point bit width 65
// CHECK:STDERR:        ·                  ┃        [CompileTimeFloatBitWidth]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ fail_invalid_width.carbon
// CHECK:STDERR:        │ let unused a: f65 = ConvertTo(65).FromFloatLiteral(0.0);
// CHECK:STDERR:        ·               ─┬─
// CHECK:STDERR:        ·                ╰──┤ in monomorphization of `f65` here [ResolvingSpecificHere]
// CHECK:STDERR:        ·                ╰────┤ in completion of type `f65` here [InTypeCompletion]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:

// --- literal.carbon

library "[[@TEST_NAME]]";

fn MakeFloatLiteral() -> type = "float_literal.make_type";
alias FloatLiteral = MakeFloatLiteral();

fn FloatLiteralToFloatLiteral(a: FloatLiteral) -> FloatLiteral =
    "float.convert_checked";
fn NegateFloatLiteral(a: FloatLiteral) -> FloatLiteral = "float.negate";

// --- identity_literal.carbon

library "[[@TEST_NAME]]";
import library "literal";

//@dump-sem-ir-begin
let f: FloatLiteral = FloatLiteralToFloatLiteral(1.0);
//@dump-sem-ir-end

// --- f64.carbon

library "[[@TEST_NAME]]";
export import library "literal";

fn Float64ToFloat64(a: f64) -> f64 = "float.convert_checked";
fn Float64ToFloatLiteral(a: f64) -> FloatLiteral = "float.convert_checked";
fn FloatLiteralToFloat64(a: FloatLiteral) -> f64 = "float.convert_checked";

// --- f32.carbon

library "[[@TEST_NAME]]";
export import library "literal";

fn Float32ToFloat32(a: f32) -> f32 = "float.convert_checked";
fn Float32ToFloatLiteral(a: f32) -> FloatLiteral = "float.convert_checked";
fn FloatLiteralToFloat32(a: FloatLiteral) -> f32 = "float.convert_checked";

fn Float32ToFloat64(a: f32) -> f64 = "float.convert_checked";
fn Float64ToFloat32(a: f64) -> f32 = "float.convert_checked";

// --- literal_f64.carbon

library "[[@TEST_NAME]]";
import library "f64";

//@dump-sem-ir-begin
let a: f64 = FloatLiteralToFloat64(0.0);
let neg_zero: f64 = FloatLiteralToFloat64(NegateFloatLiteral(0.0));
let neg_hex_zero: f64 = FloatLiteralToFloat64(NegateFloatLiteral(0x0.0p0));
let neg_underflow: f64 = FloatLiteralToFloat64(NegateFloatLiteral(1.0e-1000));
let b: f64 = FloatLiteralToFloat64(1.0);
let c: f64 = FloatLiteralToFloat64(1.0e308);
//@dump-sem-ir-end

// --- literal_f32.carbon

library "[[@TEST_NAME]]";
import library "f32";

//@dump-sem-ir-begin
let a: f32 = FloatLiteralToFloat32(0.0);
let neg_zero: f32 = FloatLiteralToFloat32(NegateFloatLiteral(0.0));
let b: f32 = FloatLiteralToFloat32(1.0);
let c: f32 = FloatLiteralToFloat32(1.0e38);
//@dump-sem-ir-end

// --- identity_f64.carbon

library "[[@TEST_NAME]]";
import library "f64";

//@dump-sem-ir-begin
let a: f64 = Float64ToFloat64(0.0);
let b: f64 = Float64ToFloat64(1.0);
let c: f64 = Float64ToFloat64(1.0e308);
//@dump-sem-ir-end

// --- identity_f32.carbon

library "[[@TEST_NAME]]";
import library "f32";

//@dump-sem-ir-begin
let a: f32 = Float32ToFloat32(0.0);
let b: f32 = Float32ToFloat32(1.0);
let c: f32 = Float32ToFloat32(1.0e38);
//@dump-sem-ir-end

// --- truncate.carbon

library "[[@TEST_NAME]]";
import library "f32";

//@dump-sem-ir-begin
let a: f32 = Float64ToFloat32(1.0);
//@dump-sem-ir-end

// --- fail_invalid_width.carbon

library "[[@TEST_NAME]]";

class ConvertTo(N: Core.IntLiteral) {
  fn FromFloatLiteral(a: Core.FloatLiteral) -> Core.Float(N) =
      "float.convert_checked";
}

// The conversion to the invalid type `f65` produces an error value. The only
// diagnostic is the one for the invalid bit width.
//@dump-sem-ir-begin
let unused a: f65 = ConvertTo(65).FromFloatLiteral(0.0);
//@dump-sem-ir-end

// --- fail_truncate_overflow.carbon

library "[[@TEST_NAME]]";
import library "f32";
import library "f64";

//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_truncate_overflow.carbon:[[@LINE+8]]:14
// CHECK:STDERR: ->     │ let a: f32 = Float64ToFloat32(1.0e39);
// CHECK:STDERR:        ·              ┳━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·              ┗━━┫ error: value 9.9999999999999994E+38 too large for
// CHECK:STDERR:        ·                 ┃        floating-point type `f32`
// CHECK:STDERR:        ·                 ┃        [FloatTooLargeForType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let a: f32 = Float64ToFloat32(1.0e39);
// CHECK:STDERR:        ╭─┤ fail_truncate_overflow.carbon:[[@LINE+7]]:14
// CHECK:STDERR: ->     │ let b: f32 = FloatLiteralToFloat32(1.0e39);
// CHECK:STDERR:        ·              ━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·               ┗━━┫ error: value 10*10^38 too large for floating-point type `f32`
// CHECK:STDERR:        ·                  ┃        [FloatLiteralTooLargeForType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let b: f32 = FloatLiteralToFloat32(1.0e39);
// CHECK:STDERR:        ╭─┤ fail_truncate_overflow.carbon:[[@LINE+7]]:14
// CHECK:STDERR: ->     │ let c: f64 = FloatLiteralToFloat64(1.0e309);
// CHECK:STDERR:        ·              ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·              ┗━━┫ error: value 10*10^308 too large for floating-point type `f64`
// CHECK:STDERR:        ·                 ┃        [FloatLiteralTooLargeForType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let c: f64 = FloatLiteralToFloat64(1.0e309);
// CHECK:STDERR:        ╭─┤ fail_truncate_overflow.carbon:[[@LINE+8]]:18
// CHECK:STDERR: ->     │ let neg_c: f64 = FloatLiteralToFloat64(NegateFloatLiteral(1.0e309));
// CHECK:STDERR:        ·                  ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                  ┗━━┫ error: value -10*10^308 too large for floating-point type
// CHECK:STDERR:        ·                     ┃        `f64`
// CHECK:STDERR:        ·                     ┃        [FloatLiteralTooLargeForType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let neg_c: f64 = FloatLiteralToFloat64(NegateFloatLiteral(1.0e309));
//@dump-sem-ir-end

// --- extend.carbon

library "[[@TEST_NAME]]";
import library "f32";

//@dump-sem-ir-begin
let a: f64 = Float32ToFloat64(1.0);
let b: f64 = Float32ToFloat64(1.0e30);
//@dump-sem-ir-end

// --- fail_not_constant.carbon

library "[[@TEST_NAME]]";
import library "f64";

//@dump-sem-ir-begin
let not_constant_64: f64 = 0.0;
// CHECK:STDERR:        ╭─┤ fail_not_constant.carbon:[[@LINE+14]]:33
// CHECK:STDERR: ->     │ let convert_not_constant: f64 = Float64ToFloat64(not_constant_64);
// CHECK:STDERR:        ·                                 ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                 ┗━━┫ error: non-constant call to
// CHECK:STDERR:        ·                                    ┃        compile-time-only function
// CHECK:STDERR:        ·                                    ┃        [NonConstantCallToCompTimeOnlyFunction]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ f64.carbon
// CHECK:STDERR:        │ fn Float64ToFloat64(a: f64) -> f64 = "float.convert_checked";
// CHECK:STDERR:        ·    ────────┬───────
// CHECK:STDERR:        ·            ╰──┤ compile-time-only function declared here
// CHECK:STDERR:        ·               │ [CompTimeOnlyFunctionHere]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let convert_not_constant: f64 = Float64ToFloat64(not_constant_64);
//@dump-sem-ir-end

// CHECK:STDOUT: --- identity_literal.carbon = $identity_literal
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %pattern_type: type = pattern_type Core.FloatLiteral [concrete]
// CHECK:STDOUT:   %f.patt: %pattern_type = value_binding_pattern f [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloatLiteral.type: type = fn_type @FloatLiteralToFloatLiteral [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloatLiteral: %FloatLiteralToFloatLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.FloatLiteral: type = import_ref Main//literal, FloatLiteral, loaded [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   %Main.FloatLiteralToFloatLiteral: %FloatLiteralToFloatLiteral.type = import_ref Main//literal, FloatLiteralToFloatLiteral, loaded [concrete = constants.%FloatLiteralToFloatLiteral]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %FloatLiteral.ref: type = name_ref FloatLiteral, imports.%Main.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   %f: Core.FloatLiteral = wrapper_binding f, @__global_init.%.loc6_53.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %f.patt: %pattern_type = value_binding_pattern f [concrete = constants.%f.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %FloatLiteralToFloatLiteral.ref: %FloatLiteralToFloatLiteral.type = name_ref FloatLiteralToFloatLiteral, imports.%Main.FloatLiteralToFloatLiteral [concrete = constants.%FloatLiteralToFloatLiteral]
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float]
// CHECK:STDOUT:   %FloatLiteralToFloatLiteral.call: init Core.FloatLiteral = call %FloatLiteralToFloatLiteral.ref(%float) [concrete = constants.%float]
// CHECK:STDOUT:   %.loc6_53.1: Core.FloatLiteral = value_of_initializer %FloatLiteralToFloatLiteral.call [concrete = constants.%float]
// CHECK:STDOUT:   %.loc6_53.2: Core.FloatLiteral = converted %FloatLiteralToFloatLiteral.call, %.loc6_53.1 [concrete = constants.%float]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- literal_f64.carbon = $literal_f64
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %a.patt.6ca: %pattern_type.667 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat64.type: type = fn_type @FloatLiteralToFloat64 [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat64: %FloatLiteralToFloat64.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32bc42.1: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.73e: %f64.761 = float_value 0 [concrete]
// CHECK:STDOUT:   %neg_zero.patt: %pattern_type.667 = value_binding_pattern neg_zero [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral.type: type = fn_type @NegateFloatLiteral [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral: %NegateFloatLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32bc42.2: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.6a9: Core.FloatLiteral = float_literal_value -0e-1 [concrete]
// CHECK:STDOUT:   %float.158: %f64.761 = float_value -0 [concrete]
// CHECK:STDOUT:   %neg_hex_zero.patt: %pattern_type.667 = value_binding_pattern neg_hex_zero [concrete]
// CHECK:STDOUT:   %float.c84: Core.FloatLiteral = float_literal_value 0p-4 [concrete]
// CHECK:STDOUT:   %float.64c: Core.FloatLiteral = float_literal_value -0p-4 [concrete]
// CHECK:STDOUT:   %neg_underflow.patt: %pattern_type.667 = value_binding_pattern neg_underflow [concrete]
// CHECK:STDOUT:   %float.868: Core.FloatLiteral = float_literal_value 10e-1001 [concrete]
// CHECK:STDOUT:   %float.46f: Core.FloatLiteral = float_literal_value -10e-1001 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.667 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.667 = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %float.da9: Core.FloatLiteral = float_literal_value 10e307 [concrete]
// CHECK:STDOUT:   %float.781: %f64.761 = float_value 1.0E+308 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.FloatLiteralToFloat64: %FloatLiteralToFloat64.type = import_ref Main//f64, FloatLiteralToFloat64, loaded [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %Main.NegateFloatLiteral: %NegateFloatLiteral.type = import_ref Main//literal, NegateFloatLiteral, loaded [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f64.loc6: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %a: %f64.761 = wrapper_binding a, @__global_init.%.loc6_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.667 = value_binding_pattern a [concrete = constants.%a.patt.6ca]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc7: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %neg_zero: %f64.761 = wrapper_binding neg_zero, @__global_init.%.loc7_66.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %neg_zero.patt: %pattern_type.667 = value_binding_pattern neg_zero [concrete = constants.%neg_zero.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc8: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %neg_hex_zero: %f64.761 = wrapper_binding neg_hex_zero, @__global_init.%.loc8_74.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %neg_hex_zero.patt: %pattern_type.667 = value_binding_pattern neg_hex_zero [concrete = constants.%neg_hex_zero.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc9: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %neg_underflow: %f64.761 = wrapper_binding neg_underflow, @__global_init.%.loc9_77.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %neg_underflow.patt: %pattern_type.667 = value_binding_pattern neg_underflow [concrete = constants.%neg_underflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc10: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %b: %f64.761 = wrapper_binding b, @__global_init.%.loc10_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.667 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc11: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %c: %f64.761 = wrapper_binding c, @__global_init.%.loc11_43.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.667 = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc6: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %float.loc6: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.1]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc6: init %f64.761 = call %FloatLiteralToFloat64.ref.loc6(%float.loc6) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_39.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc6 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_39.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc6, %.loc6_39.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc7: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %NegateFloatLiteral.ref.loc7: %NegateFloatLiteral.type = name_ref NegateFloatLiteral, imports.%Main.NegateFloatLiteral [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %float.loc7: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.2]
// CHECK:STDOUT:   %NegateFloatLiteral.call.loc7: init Core.FloatLiteral = call %NegateFloatLiteral.ref.loc7(%float.loc7) [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %.loc7_65.1: Core.FloatLiteral = value_of_initializer %NegateFloatLiteral.call.loc7 [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %.loc7_65.2: Core.FloatLiteral = converted %NegateFloatLiteral.call.loc7, %.loc7_65.1 [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc7: init %f64.761 = call %FloatLiteralToFloat64.ref.loc7(%.loc7_65.2) [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc7_66.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc7 [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc7_66.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc7, %.loc7_66.1 [concrete = constants.%float.158]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc8: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %NegateFloatLiteral.ref.loc8: %NegateFloatLiteral.type = name_ref NegateFloatLiteral, imports.%Main.NegateFloatLiteral [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %float.loc8: Core.FloatLiteral = float_literal_value 0p-4 [concrete = constants.%float.c84]
// CHECK:STDOUT:   %NegateFloatLiteral.call.loc8: init Core.FloatLiteral = call %NegateFloatLiteral.ref.loc8(%float.loc8) [concrete = constants.%float.64c]
// CHECK:STDOUT:   %.loc8_73.1: Core.FloatLiteral = value_of_initializer %NegateFloatLiteral.call.loc8 [concrete = constants.%float.64c]
// CHECK:STDOUT:   %.loc8_73.2: Core.FloatLiteral = converted %NegateFloatLiteral.call.loc8, %.loc8_73.1 [concrete = constants.%float.64c]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc8: init %f64.761 = call %FloatLiteralToFloat64.ref.loc8(%.loc8_73.2) [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc8_74.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc8 [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc8_74.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc8, %.loc8_74.1 [concrete = constants.%float.158]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc9: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %NegateFloatLiteral.ref.loc9: %NegateFloatLiteral.type = name_ref NegateFloatLiteral, imports.%Main.NegateFloatLiteral [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %float.loc9: Core.FloatLiteral = float_literal_value 10e-1001 [concrete = constants.%float.868]
// CHECK:STDOUT:   %NegateFloatLiteral.call.loc9: init Core.FloatLiteral = call %NegateFloatLiteral.ref.loc9(%float.loc9) [concrete = constants.%float.46f]
// CHECK:STDOUT:   %.loc9_76.1: Core.FloatLiteral = value_of_initializer %NegateFloatLiteral.call.loc9 [concrete = constants.%float.46f]
// CHECK:STDOUT:   %.loc9_76.2: Core.FloatLiteral = converted %NegateFloatLiteral.call.loc9, %.loc9_76.1 [concrete = constants.%float.46f]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc9: init %f64.761 = call %FloatLiteralToFloat64.ref.loc9(%.loc9_76.2) [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc9_77.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc9 [concrete = constants.%float.158]
// CHECK:STDOUT:   %.loc9_77.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc9, %.loc9_77.1 [concrete = constants.%float.158]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc10: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %float.loc10: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc10: init %f64.761 = call %FloatLiteralToFloat64.ref.loc10(%float.loc10) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc10_39.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc10 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc10_39.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc10, %.loc10_39.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc11: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %float.loc11: Core.FloatLiteral = float_literal_value 10e307 [concrete = constants.%float.da9]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc11: init %f64.761 = call %FloatLiteralToFloat64.ref.loc11(%float.loc11) [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc11_43.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc11 [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc11_43.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc11, %.loc11_43.1 [concrete = constants.%float.781]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- literal_f32.carbon = $literal_f32
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.239: type = pattern_type %f32.3bc [concrete]
// CHECK:STDOUT:   %a.patt.56d: %pattern_type.239 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat32.type: type = fn_type @FloatLiteralToFloat32 [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat32: %FloatLiteralToFloat32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32bc42.1: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.3f9: %f32.3bc = float_value 0 [concrete]
// CHECK:STDOUT:   %neg_zero.patt: %pattern_type.239 = value_binding_pattern neg_zero [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral.type: type = fn_type @NegateFloatLiteral [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral: %NegateFloatLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32bc42.2: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.6a9: Core.FloatLiteral = float_literal_value -0e-1 [concrete]
// CHECK:STDOUT:   %float.9f0: %f32.3bc = float_value -0 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.239 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %float.239: %f32.3bc = float_value 1 [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.239 = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %float.3c0: Core.FloatLiteral = float_literal_value 10e37 [concrete]
// CHECK:STDOUT:   %float.823: %f32.3bc = float_value 9.99999968E+37 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.FloatLiteralToFloat32: %FloatLiteralToFloat32.type = import_ref Main//f32, FloatLiteralToFloat32, loaded [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %Main.NegateFloatLiteral: %NegateFloatLiteral.type = import_ref Main//literal, NegateFloatLiteral, loaded [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f32.loc6: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %a: %f32.3bc = wrapper_binding a, @__global_init.%.loc6_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.239 = value_binding_pattern a [concrete = constants.%a.patt.56d]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc7: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %neg_zero: %f32.3bc = wrapper_binding neg_zero, @__global_init.%.loc7_66.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %neg_zero.patt: %pattern_type.239 = value_binding_pattern neg_zero [concrete = constants.%neg_zero.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc8: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %b: %f32.3bc = wrapper_binding b, @__global_init.%.loc8_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.239 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc9: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %c: %f32.3bc = wrapper_binding c, @__global_init.%.loc9_42.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.239 = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %FloatLiteralToFloat32.ref.loc6: %FloatLiteralToFloat32.type = name_ref FloatLiteralToFloat32, imports.%Main.FloatLiteralToFloat32 [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %float.loc6: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.1]
// CHECK:STDOUT:   %FloatLiteralToFloat32.call.loc6: init %f32.3bc = call %FloatLiteralToFloat32.ref.loc6(%float.loc6) [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_39.1: %f32.3bc = value_of_initializer %FloatLiteralToFloat32.call.loc6 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_39.2: %f32.3bc = converted %FloatLiteralToFloat32.call.loc6, %.loc6_39.1 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %FloatLiteralToFloat32.ref.loc7: %FloatLiteralToFloat32.type = name_ref FloatLiteralToFloat32, imports.%Main.FloatLiteralToFloat32 [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %NegateFloatLiteral.ref: %NegateFloatLiteral.type = name_ref NegateFloatLiteral, imports.%Main.NegateFloatLiteral [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %float.loc7: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.2]
// CHECK:STDOUT:   %NegateFloatLiteral.call: init Core.FloatLiteral = call %NegateFloatLiteral.ref(%float.loc7) [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %.loc7_65.1: Core.FloatLiteral = value_of_initializer %NegateFloatLiteral.call [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %.loc7_65.2: Core.FloatLiteral = converted %NegateFloatLiteral.call, %.loc7_65.1 [concrete = constants.%float.6a9]
// CHECK:STDOUT:   %FloatLiteralToFloat32.call.loc7: init %f32.3bc = call %FloatLiteralToFloat32.ref.loc7(%.loc7_65.2) [concrete = constants.%float.9f0]
// CHECK:STDOUT:   %.loc7_66.1: %f32.3bc = value_of_initializer %FloatLiteralToFloat32.call.loc7 [concrete = constants.%float.9f0]
// CHECK:STDOUT:   %.loc7_66.2: %f32.3bc = converted %FloatLiteralToFloat32.call.loc7, %.loc7_66.1 [concrete = constants.%float.9f0]
// CHECK:STDOUT:   %FloatLiteralToFloat32.ref.loc8: %FloatLiteralToFloat32.type = name_ref FloatLiteralToFloat32, imports.%Main.FloatLiteralToFloat32 [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %float.loc8: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %FloatLiteralToFloat32.call.loc8: init %f32.3bc = call %FloatLiteralToFloat32.ref.loc8(%float.loc8) [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc8_39.1: %f32.3bc = value_of_initializer %FloatLiteralToFloat32.call.loc8 [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc8_39.2: %f32.3bc = converted %FloatLiteralToFloat32.call.loc8, %.loc8_39.1 [concrete = constants.%float.239]
// CHECK:STDOUT:   %FloatLiteralToFloat32.ref.loc9: %FloatLiteralToFloat32.type = name_ref FloatLiteralToFloat32, imports.%Main.FloatLiteralToFloat32 [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %float.loc9: Core.FloatLiteral = float_literal_value 10e37 [concrete = constants.%float.3c0]
// CHECK:STDOUT:   %FloatLiteralToFloat32.call.loc9: init %f32.3bc = call %FloatLiteralToFloat32.ref.loc9(%float.loc9) [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc9_42.1: %f32.3bc = value_of_initializer %FloatLiteralToFloat32.call.loc9 [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc9_42.2: %f32.3bc = converted %FloatLiteralToFloat32.call.loc9, %.loc9_42.1 [concrete = constants.%float.823]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- identity_f64.carbon = $identity_f64
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %a.patt.6ca: %pattern_type.667 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %Float64ToFloat64.type: type = fn_type @Float64ToFloat64 [concrete]
// CHECK:STDOUT:   %Float64ToFloat64: %Float64ToFloat64.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32b: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method.95a: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.73e: %f64.761 = float_value 0 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.667 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.448: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.667 = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %float.da9: Core.FloatLiteral = float_literal_value 10e307 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.26e: <bound method> = bound_method %float.da9, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.0c0: <bound method> = bound_method %float.da9, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.781: %f64.761 = float_value 1.0E+308 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Float64ToFloat64: %Float64ToFloat64.type = import_ref Main//f64, Float64ToFloat64, loaded [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f64.loc6: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %a: %f64.761 = wrapper_binding a, @__global_init.%.loc6_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.667 = value_binding_pattern a [concrete = constants.%a.patt.6ca]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc7: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %b: %f64.761 = wrapper_binding b, @__global_init.%.loc7_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.667 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc8: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %c: %f64.761 = wrapper_binding c, @__global_init.%.loc8_38.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.667 = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Float64ToFloat64.ref.loc6: %Float64ToFloat64.type = name_ref Float64ToFloat64, imports.%Main.Float64ToFloat64 [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %float.loc6: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32b]
// CHECK:STDOUT:   %impl.elem0.loc6: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc6_31.1: <bound method> = bound_method %float.loc6, %impl.elem0.loc6 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6]
// CHECK:STDOUT:   %specific_fn.loc6: <specific function> = specific_function %impl.elem0.loc6, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_31.2: <bound method> = bound_method %float.loc6, %specific_fn.loc6 [concrete = constants.%bound_method.95a]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6: init %f64.761 = call %bound_method.loc6_31.2(%float.loc6) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_31.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_31.2: %f64.761 = converted %float.loc6, %.loc6_31.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %Float64ToFloat64.call.loc6: init %f64.761 = call %Float64ToFloat64.ref.loc6(%.loc6_31.2) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_34.1: %f64.761 = value_of_initializer %Float64ToFloat64.call.loc6 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_34.2: %f64.761 = converted %Float64ToFloat64.call.loc6, %.loc6_34.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %Float64ToFloat64.ref.loc7: %Float64ToFloat64.type = name_ref Float64ToFloat64, imports.%Main.Float64ToFloat64 [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %float.loc7: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %impl.elem0.loc7: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc7_31.1: <bound method> = bound_method %float.loc7, %impl.elem0.loc7 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0]
// CHECK:STDOUT:   %specific_fn.loc7: <specific function> = specific_function %impl.elem0.loc7, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_31.2: <bound method> = bound_method %float.loc7, %specific_fn.loc7 [concrete = constants.%bound_method.448]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7: init %f64.761 = call %bound_method.loc7_31.2(%float.loc7) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc7_31.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc7_31.2: %f64.761 = converted %float.loc7, %.loc7_31.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %Float64ToFloat64.call.loc7: init %f64.761 = call %Float64ToFloat64.ref.loc7(%.loc7_31.2) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc7_34.1: %f64.761 = value_of_initializer %Float64ToFloat64.call.loc7 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc7_34.2: %f64.761 = converted %Float64ToFloat64.call.loc7, %.loc7_34.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %Float64ToFloat64.ref.loc8: %Float64ToFloat64.type = name_ref Float64ToFloat64, imports.%Main.Float64ToFloat64 [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %float.loc8: Core.FloatLiteral = float_literal_value 10e307 [concrete = constants.%float.da9]
// CHECK:STDOUT:   %impl.elem0.loc8: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc8_31.1: <bound method> = bound_method %float.loc8, %impl.elem0.loc8 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.26e]
// CHECK:STDOUT:   %specific_fn.loc8: <specific function> = specific_function %impl.elem0.loc8, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc8_31.2: <bound method> = bound_method %float.loc8, %specific_fn.loc8 [concrete = constants.%bound_method.0c0]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc8: init %f64.761 = call %bound_method.loc8_31.2(%float.loc8) [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc8_31.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc8 [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc8_31.2: %f64.761 = converted %float.loc8, %.loc8_31.1 [concrete = constants.%float.781]
// CHECK:STDOUT:   %Float64ToFloat64.call.loc8: init %f64.761 = call %Float64ToFloat64.ref.loc8(%.loc8_31.2) [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc8_38.1: %f64.761 = value_of_initializer %Float64ToFloat64.call.loc8 [concrete = constants.%float.781]
// CHECK:STDOUT:   %.loc8_38.2: %f64.761 = converted %Float64ToFloat64.call.loc8, %.loc8_38.1 [concrete = constants.%float.781]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- identity_f32.carbon = $identity_f32
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.239: type = pattern_type %f32.3bc [concrete]
// CHECK:STDOUT:   %a.patt.56d: %pattern_type.239 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %Float32ToFloat32.type: type = fn_type @Float32ToFloat32 [concrete]
// CHECK:STDOUT:   %Float32ToFloat32: %Float32ToFloat32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32b: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.44a: type = facet_type <@ImplicitAs, @ImplicitAs(%f32.3bc)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.226: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.44a = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.226) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.3c3: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f32.3bc, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.3c6: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.3c3, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.c59: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.c59 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.7b4: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_32) [concrete]
// CHECK:STDOUT:   %bound_method.3df: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.3f9: %f32.3bc = float_value 0 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.239 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.88b: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1 [concrete]
// CHECK:STDOUT:   %bound_method.561: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.239: %f32.3bc = float_value 1 [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.239 = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %float.3c0: Core.FloatLiteral = float_literal_value 10e37 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.873: <bound method> = bound_method %float.3c0, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1 [concrete]
// CHECK:STDOUT:   %bound_method.360: <bound method> = bound_method %float.3c0, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.823: %f32.3bc = float_value 9.99999968E+37 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Float32ToFloat32: %Float32ToFloat32.type = import_ref Main//f32, Float32ToFloat32, loaded [concrete = constants.%Float32ToFloat32]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f32.loc6: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %a: %f32.3bc = wrapper_binding a, @__global_init.%.loc6_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.239 = value_binding_pattern a [concrete = constants.%a.patt.56d]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc7: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %b: %f32.3bc = wrapper_binding b, @__global_init.%.loc7_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.239 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc8: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %c: %f32.3bc = wrapper_binding c, @__global_init.%.loc8_37.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.239 = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Float32ToFloat32.ref.loc6: %Float32ToFloat32.type = name_ref Float32ToFloat32, imports.%Main.Float32ToFloat32 [concrete = constants.%Float32ToFloat32]
// CHECK:STDOUT:   %float.loc6: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32b]
// CHECK:STDOUT:   %impl.elem0.loc6: %.3c6 = impl_witness_access constants.%ImplicitAs.impl_witness.226, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1]
// CHECK:STDOUT:   %bound_method.loc6_31.1: <bound method> = bound_method %float.loc6, %impl.elem0.loc6 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.7b4]
// CHECK:STDOUT:   %specific_fn.loc6: <specific function> = specific_function %impl.elem0.loc6, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_31.2: <bound method> = bound_method %float.loc6, %specific_fn.loc6 [concrete = constants.%bound_method.3df]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6: init %f32.3bc = call %bound_method.loc6_31.2(%float.loc6) [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_31.1: %f32.3bc = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_31.2: %f32.3bc = converted %float.loc6, %.loc6_31.1 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %Float32ToFloat32.call.loc6: init %f32.3bc = call %Float32ToFloat32.ref.loc6(%.loc6_31.2) [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_34.1: %f32.3bc = value_of_initializer %Float32ToFloat32.call.loc6 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %.loc6_34.2: %f32.3bc = converted %Float32ToFloat32.call.loc6, %.loc6_34.1 [concrete = constants.%float.3f9]
// CHECK:STDOUT:   %Float32ToFloat32.ref.loc7: %Float32ToFloat32.type = name_ref Float32ToFloat32, imports.%Main.Float32ToFloat32 [concrete = constants.%Float32ToFloat32]
// CHECK:STDOUT:   %float.loc7: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %impl.elem0.loc7: %.3c6 = impl_witness_access constants.%ImplicitAs.impl_witness.226, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1]
// CHECK:STDOUT:   %bound_method.loc7_31.1: <bound method> = bound_method %float.loc7, %impl.elem0.loc7 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.88b]
// CHECK:STDOUT:   %specific_fn.loc7: <specific function> = specific_function %impl.elem0.loc7, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_31.2: <bound method> = bound_method %float.loc7, %specific_fn.loc7 [concrete = constants.%bound_method.561]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7: init %f32.3bc = call %bound_method.loc7_31.2(%float.loc7) [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc7_31.1: %f32.3bc = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7 [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc7_31.2: %f32.3bc = converted %float.loc7, %.loc7_31.1 [concrete = constants.%float.239]
// CHECK:STDOUT:   %Float32ToFloat32.call.loc7: init %f32.3bc = call %Float32ToFloat32.ref.loc7(%.loc7_31.2) [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc7_34.1: %f32.3bc = value_of_initializer %Float32ToFloat32.call.loc7 [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc7_34.2: %f32.3bc = converted %Float32ToFloat32.call.loc7, %.loc7_34.1 [concrete = constants.%float.239]
// CHECK:STDOUT:   %Float32ToFloat32.ref.loc8: %Float32ToFloat32.type = name_ref Float32ToFloat32, imports.%Main.Float32ToFloat32 [concrete = constants.%Float32ToFloat32]
// CHECK:STDOUT:   %float.loc8: Core.FloatLiteral = float_literal_value 10e37 [concrete = constants.%float.3c0]
// CHECK:STDOUT:   %impl.elem0.loc8: %.3c6 = impl_witness_access constants.%ImplicitAs.impl_witness.226, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1]
// CHECK:STDOUT:   %bound_method.loc8_31.1: <bound method> = bound_method %float.loc8, %impl.elem0.loc8 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.873]
// CHECK:STDOUT:   %specific_fn.loc8: <specific function> = specific_function %impl.elem0.loc8, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc8_31.2: <bound method> = bound_method %float.loc8, %specific_fn.loc8 [concrete = constants.%bound_method.360]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc8: init %f32.3bc = call %bound_method.loc8_31.2(%float.loc8) [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc8_31.1: %f32.3bc = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc8 [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc8_31.2: %f32.3bc = converted %float.loc8, %.loc8_31.1 [concrete = constants.%float.823]
// CHECK:STDOUT:   %Float32ToFloat32.call.loc8: init %f32.3bc = call %Float32ToFloat32.ref.loc8(%.loc8_31.2) [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc8_37.1: %f32.3bc = value_of_initializer %Float32ToFloat32.call.loc8 [concrete = constants.%float.823]
// CHECK:STDOUT:   %.loc8_37.2: %f32.3bc = converted %Float32ToFloat32.call.loc8, %.loc8_37.1 [concrete = constants.%float.823]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- truncate.carbon = $truncate
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.239: type = pattern_type %f32.3bc [concrete]
// CHECK:STDOUT:   %a.patt.56d: %pattern_type.239 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %Float64ToFloat32.type: type = fn_type @Float64ToFloat32 [concrete]
// CHECK:STDOUT:   %Float64ToFloat32: %Float64ToFloat32.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %float.239: %f32.3bc = float_value 1 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Float64ToFloat32: %Float64ToFloat32.type = import_ref Main//f32, Float64ToFloat32, loaded [concrete = constants.%Float64ToFloat32]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f32: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %a: %f32.3bc = wrapper_binding a, @__global_init.%.loc6_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.239 = value_binding_pattern a [concrete = constants.%a.patt.56d]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Float64ToFloat32.ref: %Float64ToFloat32.type = name_ref Float64ToFloat32, imports.%Main.Float64ToFloat32 [concrete = constants.%Float64ToFloat32]
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %impl.elem0: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc6_31.1: <bound method> = bound_method %float, %impl.elem0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_31.2: <bound method> = bound_method %float, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call: init %f64.761 = call %bound_method.loc6_31.2(%float) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc6_31.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc6_31.2: %f64.761 = converted %float, %.loc6_31.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %Float64ToFloat32.call: init %f32.3bc = call %Float64ToFloat32.ref(%.loc6_31.2) [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc6_34.1: %f32.3bc = value_of_initializer %Float64ToFloat32.call [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc6_34.2: %f32.3bc = converted %Float64ToFloat32.call, %.loc6_34.1 [concrete = constants.%float.239]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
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
// CHECK:STDOUT:   %ConvertTo.FromFloatLiteral.type.726: type = fn_type @ConvertTo.FromFloatLiteral, @ConvertTo(%int_65) [concrete]
// CHECK:STDOUT:   %ConvertTo.FromFloatLiteral.102: %ConvertTo.FromFloatLiteral.type.726 = struct_value () [concrete]
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %ConvertTo.FromFloatLiteral.specific_fn: <specific function> = specific_function %ConvertTo.FromFloatLiteral.102, @ConvertTo.FromFloatLiteral(%int_65) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f65: type = type_literal constants.%f65 [concrete = constants.%f65]
// CHECK:STDOUT:   %a: %f65 = wrapper_binding a, @__global_init.%.loc12_55.2 [concrete = <error>]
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
// CHECK:STDOUT:   %.loc12_34: %ConvertTo.FromFloatLiteral.type.726 = specific_constant @ConvertTo.%ConvertTo.FromFloatLiteral.decl, @ConvertTo(constants.%int_65) [concrete = constants.%ConvertTo.FromFloatLiteral.102]
// CHECK:STDOUT:   %FromFloatLiteral.ref: %ConvertTo.FromFloatLiteral.type.726 = name_ref FromFloatLiteral, %.loc12_34 [concrete = constants.%ConvertTo.FromFloatLiteral.102]
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float]
// CHECK:STDOUT:   %ConvertTo.FromFloatLiteral.specific_fn: <specific function> = specific_function %FromFloatLiteral.ref, @ConvertTo.FromFloatLiteral(constants.%int_65) [concrete = constants.%ConvertTo.FromFloatLiteral.specific_fn]
// CHECK:STDOUT:   %ConvertTo.FromFloatLiteral.call: init %f65 = call %ConvertTo.FromFloatLiteral.specific_fn(%float) [concrete = <error>]
// CHECK:STDOUT:   %.loc12_55.1: %f65 = value_of_initializer %ConvertTo.FromFloatLiteral.call [concrete = <error>]
// CHECK:STDOUT:   %.loc12_55.2: %f65 = converted %ConvertTo.FromFloatLiteral.call, %.loc12_55.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_truncate_overflow.carbon = $fail_truncate_overflow
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.239: type = pattern_type %f32.3bc [concrete]
// CHECK:STDOUT:   %a.patt.56d: %pattern_type.239 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %Float64ToFloat32.type: type = fn_type @Float64ToFloat32 [concrete]
// CHECK:STDOUT:   %Float64ToFloat32: %Float64ToFloat32.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %float.8e4896.1: Core.FloatLiteral = float_literal_value 10e38 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %float.8e4896.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %float.8e4896.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.8d8: %f64.761 = float_value 9.9999999999999994E+38 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.239 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat32.type: type = fn_type @FloatLiteralToFloat32 [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat32: %FloatLiteralToFloat32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.8e4896.2: Core.FloatLiteral = float_literal_value 10e38 [concrete]
// CHECK:STDOUT:   %c.patt: %pattern_type.667 = value_binding_pattern c [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat64.type: type = fn_type @FloatLiteralToFloat64 [concrete]
// CHECK:STDOUT:   %FloatLiteralToFloat64: %FloatLiteralToFloat64.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.9c7098.1: Core.FloatLiteral = float_literal_value 10e308 [concrete]
// CHECK:STDOUT:   %neg_c.patt: %pattern_type.667 = value_binding_pattern neg_c [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral.type: type = fn_type @NegateFloatLiteral [concrete]
// CHECK:STDOUT:   %NegateFloatLiteral: %NegateFloatLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.9c7098.2: Core.FloatLiteral = float_literal_value 10e308 [concrete]
// CHECK:STDOUT:   %float.7f5: Core.FloatLiteral = float_literal_value -10e308 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.FloatLiteralToFloat32: %FloatLiteralToFloat32.type = import_ref Main//f32, FloatLiteralToFloat32, loaded [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %Main.Float64ToFloat32: %Float64ToFloat32.type = import_ref Main//f32, Float64ToFloat32, loaded [concrete = constants.%Float64ToFloat32]
// CHECK:STDOUT:   %Main.FloatLiteralToFloat64: %FloatLiteralToFloat64.type = import_ref Main//f64, FloatLiteralToFloat64, loaded [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %Main.NegateFloatLiteral: %NegateFloatLiteral.type = import_ref Main//literal, NegateFloatLiteral, loaded [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f32.loc15: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %a: %f32.3bc = wrapper_binding a, @__global_init.%.loc15_37.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.239 = value_binding_pattern a [concrete = constants.%a.patt.56d]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f32.loc23: type = type_literal constants.%f32.3bc [concrete = constants.%f32.3bc]
// CHECK:STDOUT:   %b: %f32.3bc = wrapper_binding b, @__global_init.%.loc23_42.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.239 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc31: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %c: %f64.761 = wrapper_binding c, @__global_init.%.loc31_43.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %c.patt: %pattern_type.667 = value_binding_pattern c [concrete = constants.%c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc40: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %neg_c: %f64.761 = wrapper_binding neg_c, @__global_init.%.loc40_67.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %neg_c.patt: %pattern_type.667 = value_binding_pattern neg_c [concrete = constants.%neg_c.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Float64ToFloat32.ref: %Float64ToFloat32.type = name_ref Float64ToFloat32, imports.%Main.Float64ToFloat32 [concrete = constants.%Float64ToFloat32]
// CHECK:STDOUT:   %float.loc15: Core.FloatLiteral = float_literal_value 10e38 [concrete = constants.%float.8e4896.1]
// CHECK:STDOUT:   %impl.elem0: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc15_31.1: <bound method> = bound_method %float.loc15, %impl.elem0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc15_31.2: <bound method> = bound_method %float.loc15, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call: init %f64.761 = call %bound_method.loc15_31.2(%float.loc15) [concrete = constants.%float.8d8]
// CHECK:STDOUT:   %.loc15_31.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%float.8d8]
// CHECK:STDOUT:   %.loc15_31.2: %f64.761 = converted %float.loc15, %.loc15_31.1 [concrete = constants.%float.8d8]
// CHECK:STDOUT:   %Float64ToFloat32.call: init %f32.3bc = call %Float64ToFloat32.ref(%.loc15_31.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc15_37.1: %f32.3bc = value_of_initializer %Float64ToFloat32.call [concrete = <error>]
// CHECK:STDOUT:   %.loc15_37.2: %f32.3bc = converted %Float64ToFloat32.call, %.loc15_37.1 [concrete = <error>]
// CHECK:STDOUT:   %FloatLiteralToFloat32.ref: %FloatLiteralToFloat32.type = name_ref FloatLiteralToFloat32, imports.%Main.FloatLiteralToFloat32 [concrete = constants.%FloatLiteralToFloat32]
// CHECK:STDOUT:   %float.loc23: Core.FloatLiteral = float_literal_value 10e38 [concrete = constants.%float.8e4896.2]
// CHECK:STDOUT:   %FloatLiteralToFloat32.call: init %f32.3bc = call %FloatLiteralToFloat32.ref(%float.loc23) [concrete = <error>]
// CHECK:STDOUT:   %.loc23_42.1: %f32.3bc = value_of_initializer %FloatLiteralToFloat32.call [concrete = <error>]
// CHECK:STDOUT:   %.loc23_42.2: %f32.3bc = converted %FloatLiteralToFloat32.call, %.loc23_42.1 [concrete = <error>]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc31: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %float.loc31: Core.FloatLiteral = float_literal_value 10e308 [concrete = constants.%float.9c7098.1]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc31: init %f64.761 = call %FloatLiteralToFloat64.ref.loc31(%float.loc31) [concrete = <error>]
// CHECK:STDOUT:   %.loc31_43.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc31 [concrete = <error>]
// CHECK:STDOUT:   %.loc31_43.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc31, %.loc31_43.1 [concrete = <error>]
// CHECK:STDOUT:   %FloatLiteralToFloat64.ref.loc40: %FloatLiteralToFloat64.type = name_ref FloatLiteralToFloat64, imports.%Main.FloatLiteralToFloat64 [concrete = constants.%FloatLiteralToFloat64]
// CHECK:STDOUT:   %NegateFloatLiteral.ref: %NegateFloatLiteral.type = name_ref NegateFloatLiteral, imports.%Main.NegateFloatLiteral [concrete = constants.%NegateFloatLiteral]
// CHECK:STDOUT:   %float.loc40: Core.FloatLiteral = float_literal_value 10e308 [concrete = constants.%float.9c7098.2]
// CHECK:STDOUT:   %NegateFloatLiteral.call: init Core.FloatLiteral = call %NegateFloatLiteral.ref(%float.loc40) [concrete = constants.%float.7f5]
// CHECK:STDOUT:   %.loc40_66.1: Core.FloatLiteral = value_of_initializer %NegateFloatLiteral.call [concrete = constants.%float.7f5]
// CHECK:STDOUT:   %.loc40_66.2: Core.FloatLiteral = converted %NegateFloatLiteral.call, %.loc40_66.1 [concrete = constants.%float.7f5]
// CHECK:STDOUT:   %FloatLiteralToFloat64.call.loc40: init %f64.761 = call %FloatLiteralToFloat64.ref.loc40(%.loc40_66.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc40_67.1: %f64.761 = value_of_initializer %FloatLiteralToFloat64.call.loc40 [concrete = <error>]
// CHECK:STDOUT:   %.loc40_67.2: %f64.761 = converted %FloatLiteralToFloat64.call.loc40, %.loc40_67.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- extend.carbon = $extend
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %a.patt.6ca: %pattern_type.667 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %Float32ToFloat64.type: type = fn_type @Float32ToFloat64 [concrete]
// CHECK:STDOUT:   %Float32ToFloat64: %Float32ToFloat64.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %f32.3bc: type = class_type @Float, @Float(%int_32) [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.44a: type = facet_type <@ImplicitAs, @ImplicitAs(%f32.3bc)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.226: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.44a = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.226) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.3c3: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f32.3bc, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.3c6: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.3c3, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.c59: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.c59 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.88b: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_32) [concrete]
// CHECK:STDOUT:   %bound_method.561: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.239: %f32.3bc = float_value 1 [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.667 = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.2a9: Core.FloatLiteral = float_literal_value 10e29 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.3e9: <bound method> = bound_method %float.2a9, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1 [concrete]
// CHECK:STDOUT:   %bound_method.f1f: <bound method> = bound_method %float.2a9, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.aba: %f32.3bc = float_value 1.00000002E+30 [concrete]
// CHECK:STDOUT:   %float.f9b: %f64.761 = float_value 1.0000000150474662E+30 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Float32ToFloat64: %Float32ToFloat64.type = import_ref Main//f32, Float32ToFloat64, loaded [concrete = constants.%Float32ToFloat64]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f64.loc6: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %a: %f64.761 = wrapper_binding a, @__global_init.%.loc6_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.667 = value_binding_pattern a [concrete = constants.%a.patt.6ca]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc7: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %b: %f64.761 = wrapper_binding b, @__global_init.%.loc7_37.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.667 = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Float32ToFloat64.ref.loc6: %Float32ToFloat64.type = name_ref Float32ToFloat64, imports.%Main.Float32ToFloat64 [concrete = constants.%Float32ToFloat64]
// CHECK:STDOUT:   %float.loc6: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %impl.elem0.loc6: %.3c6 = impl_witness_access constants.%ImplicitAs.impl_witness.226, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1]
// CHECK:STDOUT:   %bound_method.loc6_31.1: <bound method> = bound_method %float.loc6, %impl.elem0.loc6 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.88b]
// CHECK:STDOUT:   %specific_fn.loc6: <specific function> = specific_function %impl.elem0.loc6, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_31.2: <bound method> = bound_method %float.loc6, %specific_fn.loc6 [concrete = constants.%bound_method.561]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6: init %f32.3bc = call %bound_method.loc6_31.2(%float.loc6) [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc6_31.1: %f32.3bc = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc6 [concrete = constants.%float.239]
// CHECK:STDOUT:   %.loc6_31.2: %f32.3bc = converted %float.loc6, %.loc6_31.1 [concrete = constants.%float.239]
// CHECK:STDOUT:   %Float32ToFloat64.call.loc6: init %f64.761 = call %Float32ToFloat64.ref.loc6(%.loc6_31.2) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc6_34.1: %f64.761 = value_of_initializer %Float32ToFloat64.call.loc6 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc6_34.2: %f64.761 = converted %Float32ToFloat64.call.loc6, %.loc6_34.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %Float32ToFloat64.ref.loc7: %Float32ToFloat64.type = name_ref Float32ToFloat64, imports.%Main.Float32ToFloat64 [concrete = constants.%Float32ToFloat64]
// CHECK:STDOUT:   %float.loc7: Core.FloatLiteral = float_literal_value 10e29 [concrete = constants.%float.2a9]
// CHECK:STDOUT:   %impl.elem0.loc7: %.3c6 = impl_witness_access constants.%ImplicitAs.impl_witness.226, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.1d1]
// CHECK:STDOUT:   %bound_method.loc7_31.1: <bound method> = bound_method %float.loc7, %impl.elem0.loc7 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.3e9]
// CHECK:STDOUT:   %specific_fn.loc7: <specific function> = specific_function %impl.elem0.loc7, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_31.2: <bound method> = bound_method %float.loc7, %specific_fn.loc7 [concrete = constants.%bound_method.f1f]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7: init %f32.3bc = call %bound_method.loc7_31.2(%float.loc7) [concrete = constants.%float.aba]
// CHECK:STDOUT:   %.loc7_31.1: %f32.3bc = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc7 [concrete = constants.%float.aba]
// CHECK:STDOUT:   %.loc7_31.2: %f32.3bc = converted %float.loc7, %.loc7_31.1 [concrete = constants.%float.aba]
// CHECK:STDOUT:   %Float32ToFloat64.call.loc7: init %f64.761 = call %Float32ToFloat64.ref.loc7(%.loc7_31.2) [concrete = constants.%float.f9b]
// CHECK:STDOUT:   %.loc7_37.1: %f64.761 = value_of_initializer %Float32ToFloat64.call.loc7 [concrete = constants.%float.f9b]
// CHECK:STDOUT:   %.loc7_37.2: %f64.761 = converted %Float32ToFloat64.call.loc7, %.loc7_37.1 [concrete = constants.%float.f9b]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_not_constant.carbon = $fail_not_constant
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %not_constant_64.patt: %pattern_type.667 = value_binding_pattern not_constant_64 [concrete]
// CHECK:STDOUT:   %float.32b: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %float.32b, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.73e: %f64.761 = float_value 0 [concrete]
// CHECK:STDOUT:   %convert_not_constant.patt: %pattern_type.667 = value_binding_pattern convert_not_constant [concrete]
// CHECK:STDOUT:   %Float64ToFloat64.type: type = fn_type @Float64ToFloat64 [concrete]
// CHECK:STDOUT:   %Float64ToFloat64: %Float64ToFloat64.type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.Float64ToFloat64: %Float64ToFloat64.type = import_ref Main//f64, Float64ToFloat64, loaded [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %f64.loc6: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %not_constant_64: %f64.761 = wrapper_binding not_constant_64, @__global_init.%.loc6_28.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %not_constant_64.patt: %pattern_type.667 = value_binding_pattern not_constant_64 [concrete = constants.%not_constant_64.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %f64.loc21: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %convert_not_constant.patt: %pattern_type.667 = value_binding_pattern convert_not_constant [concrete = constants.%convert_not_constant.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %float: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32b]
// CHECK:STDOUT:   %impl.elem0: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc6_28.1: <bound method> = bound_method %float, %impl.elem0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_28.2: <bound method> = bound_method %float, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call: init %f64.761 = call %bound_method.loc6_28.2(%float) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_28.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc6_28.2: %f64.761 = converted %float, %.loc6_28.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %Float64ToFloat64.ref: %Float64ToFloat64.type = name_ref Float64ToFloat64, imports.%Main.Float64ToFloat64 [concrete = constants.%Float64ToFloat64]
// CHECK:STDOUT:   %not_constant_64.global_ref: %f64.761 = global_ref file.%not_constant_64
// CHECK:STDOUT:   %not_constant_64.ref: %f64.761 = name_ref not_constant_64, %not_constant_64.global_ref
// CHECK:STDOUT:   %Float64ToFloat64.call: init %f64.761 = call %Float64ToFloat64.ref(%not_constant_64.ref)
// CHECK:STDOUT:   %.loc21_65.1: %f64.761 = value_of_initializer %Float64ToFloat64.call
// CHECK:STDOUT:   %.loc21_65.2: %f64.761 = converted %Float64ToFloat64.call, %.loc21_65.1
// CHECK:STDOUT:   %convert_not_constant: %f64.761 = wrapper_binding convert_not_constant, %.loc21_65.2
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
