// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/float_literal/add.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/float_literal/add.carbon

// --- float_literal_add.carbon

library "[[@TEST_NAME]]";

fn Negate(a: Core.FloatLiteral) -> Core.FloatLiteral = "float.negate";
fn NegateF128(a: f128) -> f128 = "float.negate";
fn Add(a: Core.FloatLiteral, b: Core.FloatLiteral) -> Core.FloatLiteral = "float.add";

// Since FloatLiterals are not canonical we need to compare using sized float.
class Expect(N: f128) {}
fn Test(generic N: Core.FloatLiteral) -> Expect(N) { return {}; }

//@dump-sem-ir-begin
let v1: Core.FloatLiteral = Add(0x1.0000000000, 100.0);
let v2: Core.FloatLiteral = Add(0x1000.0p10, 0x1.0p10);
//@dump-sem-ir-end

fn F() {
    Test(Add(1.0, 1.0)) as Expect(2.0);
    Test(Add(0x1.0p0, 1.0)) as Expect(2.0);
    Test(Add(0x1.8p0, 2.5)) as Expect(4.0);
    Test(Add(1.0e20, 1.0e-20)) as Expect(1.00000000000000000000000000000000000000001e20);
    Test(Add(1.0e-20, 1.0e20)) as Expect(1.00000000000000000000000000000000000000001e20);
    Test(Add(1.0, 1.000000000000000000000000000000)) as Expect(2.0);
    Test(Add(0.922337203685477580, 0.0000000000000000001)) as Expect(0.9223372036854775801);
    Test(Add(Negate(1.0), Negate(2.0))) as Expect(NegateF128(3.0));
    Test(Add(Negate(0.0), Negate(0.0))) as Expect(NegateF128(0.0));
    Test(Add(Negate(0.0), 0.0)) as Expect(0.0);
    Test(Add(0.0, Negate(0.0))) as Expect(0.0);
    Test(Add(0.0, 0.0)) as Expect(0.0);
    Test(Add(1.0, Negate(1.0))) as Expect(0.0);
    Test(Add(Negate(1.0), 1.0)) as Expect(0.0);
    Test(Add(Negate(0.0), 1.0)) as Expect(1.0);
    Test(Add(Negate(0.0), Negate(1.0))) as Expect(NegateF128(1.0));
    Test(Add(Negate(3.0), 1.0)) as Expect(NegateF128(2.0));
    Test(Add(1.0, Negate(3.0))) as Expect(NegateF128(2.0));
    Test(Add(3.0, Negate(1.0))) as Expect(2.0);
    Test(Add(Negate(1.0), 3.0)) as Expect(2.0);
    Test(Add(Negate(0x0.0p0), Negate(0.0))) as Expect(NegateF128(0.0));
    Test(Add(0xFFFF_FFFF_FFFF_FFF.0p0, 0xFFFF_FFFF_FFFF_FFF.0p0)) as Expect(0x1_FFFF_FFFF_FFFF_FFE.0p0);
    Test(Add(Negate(0xFFFF_FFFF_FFFF_FFF.0p0), Negate(0xFFFF_FFFF_FFFF_FFF.0p0))) as Expect(NegateF128(0x1_FFFF_FFFF_FFFF_FFE.0p0));
}

// --- fail_too_large.carbon

library "[[@TEST_NAME]]";

fn Add(a: Core.FloatLiteral, b: Core.FloatLiteral) -> Core.FloatLiteral = "float.add";

fn F(){
     // CHECK:STDERR:        ╭─┤ fail_too_large.carbon:[[@LINE+8]]:6
     // CHECK:STDERR: ->     │      Add(0x1.0p1024000000000, 0.0000000000000000001);
     // CHECK:STDERR:        ·      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
     // CHECK:STDERR:        ·      ┗━━┫ error: binary calculation `16*2^1023999999996 + 1*10^-19` would exceed
     // CHECK:STDERR:        ·         ┃        the maximum supported integer width of 8388608
     // CHECK:STDERR:        ·         ┃        [CompileTimeFloatLiteralBinaryOperationOutOfRange]
     // CHECK:STDERR:        ╰────
     // CHECK:STDERR:
     Add(0x1.0p1024000000000, 0.0000000000000000001);
}

// CHECK:STDOUT: --- float_literal_add.carbon = $float_literal_add
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %pattern_type.dab: type = pattern_type Core.FloatLiteral [concrete]
// CHECK:STDOUT:   %Float.type: type = parameterized_class_name_type @Float [concrete]
// CHECK:STDOUT:   %Float.generic: %Float.type = struct_value () [concrete]
// CHECK:STDOUT:   %Add.type: type = fn_type @Add [concrete]
// CHECK:STDOUT:   %Add: %Add.type = struct_value () [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT:   %v1.patt: %pattern_type.dab = value_binding_pattern v1 [concrete]
// CHECK:STDOUT:   %float.c95: Core.FloatLiteral = float_literal_value 1099511627776p-40 [concrete]
// CHECK:STDOUT:   %float.c09: Core.FloatLiteral = float_literal_value 1000e-1 [concrete]
// CHECK:STDOUT:   %float.f15: Core.FloatLiteral = float_literal_value 1010000000000000000000000000000000000000000e-40 [concrete]
// CHECK:STDOUT:   %v2.patt: %pattern_type.dab = value_binding_pattern v2 [concrete]
// CHECK:STDOUT:   %float.1fe: Core.FloatLiteral = float_literal_value 65536p6 [concrete]
// CHECK:STDOUT:   %float.870: Core.FloatLiteral = float_literal_value 16p6 [concrete]
// CHECK:STDOUT:   %float.6ad: Core.FloatLiteral = float_literal_value 65552p6 [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .FloatLiteral = %Core.FloatLiteral
// CHECK:STDOUT:     .Float = %Core.Float
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.FloatLiteral: type = import_ref Core//prelude/parts/float_literal, FloatLiteral, loaded [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   %Core.Float: %Float.type = import_ref Core//prelude/parts/float, Float, loaded [concrete = constants.%Float.generic]
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %.loc13: type = splice_block %FloatLiteral.ref.loc13 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc13: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc13: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v1: Core.FloatLiteral = wrapper_binding v1, @__global_init.%.loc13_54.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v1.patt: %pattern_type.dab = value_binding_pattern v1 [concrete = constants.%v1.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc14: type = splice_block %FloatLiteral.ref.loc14 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc14: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc14: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v2: Core.FloatLiteral = wrapper_binding v2, @__global_init.%.loc14_54.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v2.patt: %pattern_type.dab = value_binding_pattern v2 [concrete = constants.%v2.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Add.ref.loc13: %Add.type = name_ref Add, file.%Add.decl [concrete = constants.%Add]
// CHECK:STDOUT:   %float.loc13_33: Core.FloatLiteral = float_literal_value 1099511627776p-40 [concrete = constants.%float.c95]
// CHECK:STDOUT:   %float.loc13_49: Core.FloatLiteral = float_literal_value 1000e-1 [concrete = constants.%float.c09]
// CHECK:STDOUT:   %Add.call.loc13: init Core.FloatLiteral = call %Add.ref.loc13(%float.loc13_33, %float.loc13_49) [concrete = constants.%float.f15]
// CHECK:STDOUT:   %.loc13_54.1: Core.FloatLiteral = value_of_initializer %Add.call.loc13 [concrete = constants.%float.f15]
// CHECK:STDOUT:   %.loc13_54.2: Core.FloatLiteral = converted %Add.call.loc13, %.loc13_54.1 [concrete = constants.%float.f15]
// CHECK:STDOUT:   %Add.ref.loc14: %Add.type = name_ref Add, file.%Add.decl [concrete = constants.%Add]
// CHECK:STDOUT:   %float.loc14_33: Core.FloatLiteral = float_literal_value 65536p6 [concrete = constants.%float.1fe]
// CHECK:STDOUT:   %float.loc14_46: Core.FloatLiteral = float_literal_value 16p6 [concrete = constants.%float.870]
// CHECK:STDOUT:   %Add.call.loc14: init Core.FloatLiteral = call %Add.ref.loc14(%float.loc14_33, %float.loc14_46) [concrete = constants.%float.6ad]
// CHECK:STDOUT:   %.loc14_54.1: Core.FloatLiteral = value_of_initializer %Add.call.loc14 [concrete = constants.%float.6ad]
// CHECK:STDOUT:   %.loc14_54.2: Core.FloatLiteral = converted %Add.call.loc14, %.loc14_54.1 [concrete = constants.%float.6ad]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
