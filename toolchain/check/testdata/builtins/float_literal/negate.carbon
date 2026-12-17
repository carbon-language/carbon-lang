// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/float_literal/negate.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/float_literal/negate.carbon

library "[[@TEST_NAME]]";

fn Negate(a: Core.FloatLiteral) -> Core.FloatLiteral = "float.negate";

//@dump-sem-ir-begin
// Positive values become negative
let v1: Core.FloatLiteral = Negate(1.0);
let v2: Core.FloatLiteral = Negate(1.8e9);

// Negative values become positive
let v3: Core.FloatLiteral = Negate(Negate(87.87));
let v4: Core.FloatLiteral = Negate(Negate(0x1.8p1));

// Zero preserves and flips its sign
let v5: Core.FloatLiteral = Negate(0.0);
let v6: Core.FloatLiteral = Negate(Negate(0.0));
let v7: Core.FloatLiteral = Negate(0x0.0p0);
//@dump-sem-ir-end

// CHECK:STDOUT: --- negate.carbon = $negate
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %pattern_type: type = pattern_type Core.FloatLiteral [concrete]
// CHECK:STDOUT:   %Negate.type: type = fn_type @Negate [concrete]
// CHECK:STDOUT:   %Negate: %Negate.type = struct_value () [concrete]
// CHECK:STDOUT:   %v1.patt: %pattern_type = value_binding_pattern v1 [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %float.377: Core.FloatLiteral = float_literal_value -10e-1 [concrete]
// CHECK:STDOUT:   %v2.patt: %pattern_type = value_binding_pattern v2 [concrete]
// CHECK:STDOUT:   %float.459: Core.FloatLiteral = float_literal_value 18e8 [concrete]
// CHECK:STDOUT:   %float.21f: Core.FloatLiteral = float_literal_value -18e8 [concrete]
// CHECK:STDOUT:   %v3.patt: %pattern_type = value_binding_pattern v3 [concrete]
// CHECK:STDOUT:   %float.883daf.1: Core.FloatLiteral = float_literal_value 8787e-2 [concrete]
// CHECK:STDOUT:   %float.ed4: Core.FloatLiteral = float_literal_value -8787e-2 [concrete]
// CHECK:STDOUT:   %float.883daf.2: Core.FloatLiteral = float_literal_value 8787e-2 [concrete]
// CHECK:STDOUT:   %v4.patt: %pattern_type = value_binding_pattern v4 [concrete]
// CHECK:STDOUT:   %float.bd33de.1: Core.FloatLiteral = float_literal_value 24p-3 [concrete]
// CHECK:STDOUT:   %float.acd: Core.FloatLiteral = float_literal_value -24p-3 [concrete]
// CHECK:STDOUT:   %float.bd33de.2: Core.FloatLiteral = float_literal_value 24p-3 [concrete]
// CHECK:STDOUT:   %v5.patt: %pattern_type = value_binding_pattern v5 [concrete]
// CHECK:STDOUT:   %float.32bc42.1: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.6a9bbe.1: Core.FloatLiteral = float_literal_value -0e-1 [concrete]
// CHECK:STDOUT:   %v6.patt: %pattern_type = value_binding_pattern v6 [concrete]
// CHECK:STDOUT:   %float.32bc42.2: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.6a9bbe.2: Core.FloatLiteral = float_literal_value -0e-1 [concrete]
// CHECK:STDOUT:   %float.32bc42.3: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %v7.patt: %pattern_type = value_binding_pattern v7 [concrete]
// CHECK:STDOUT:   %float.c84: Core.FloatLiteral = float_literal_value 0p-4 [concrete]
// CHECK:STDOUT:   %float.64c: Core.FloatLiteral = float_literal_value -0p-4 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .FloatLiteral = %Core.FloatLiteral
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.FloatLiteral: type = import_ref Core//prelude/parts/float_literal, FloatLiteral, loaded [concrete = Core.FloatLiteral]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %.loc19: type = splice_block %FloatLiteral.ref.loc19 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc19: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc19: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v1: Core.FloatLiteral = wrapper_binding v1, @__global_init.%.loc19_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v1.patt: %pattern_type = value_binding_pattern v1 [concrete = constants.%v1.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc20: type = splice_block %FloatLiteral.ref.loc20 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc20: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc20: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v2: Core.FloatLiteral = wrapper_binding v2, @__global_init.%.loc20_41.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v2.patt: %pattern_type = value_binding_pattern v2 [concrete = constants.%v2.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc23: type = splice_block %FloatLiteral.ref.loc23 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc23: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc23: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v3: Core.FloatLiteral = wrapper_binding v3, @__global_init.%.loc23_49.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v3.patt: %pattern_type = value_binding_pattern v3 [concrete = constants.%v3.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc24: type = splice_block %FloatLiteral.ref.loc24 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc24: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc24: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v4: Core.FloatLiteral = wrapper_binding v4, @__global_init.%.loc24_51.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v4.patt: %pattern_type = value_binding_pattern v4 [concrete = constants.%v4.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc27: type = splice_block %FloatLiteral.ref.loc27 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc27: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc27: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v5: Core.FloatLiteral = wrapper_binding v5, @__global_init.%.loc27_39.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v5.patt: %pattern_type = value_binding_pattern v5 [concrete = constants.%v5.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc28: type = splice_block %FloatLiteral.ref.loc28 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc28: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc28: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v6: Core.FloatLiteral = wrapper_binding v6, @__global_init.%.loc28_47.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v6.patt: %pattern_type = value_binding_pattern v6 [concrete = constants.%v6.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc29: type = splice_block %FloatLiteral.ref.loc29 [concrete = Core.FloatLiteral] {
// CHECK:STDOUT:     %Core.ref.loc29: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %FloatLiteral.ref.loc29: type = name_ref FloatLiteral, imports.%Core.FloatLiteral [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %v7: Core.FloatLiteral = wrapper_binding v7, @__global_init.%.loc29_43.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %v7.patt: %pattern_type = value_binding_pattern v7 [concrete = constants.%v7.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Negate.ref.loc19: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc19: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %Negate.call.loc19: init Core.FloatLiteral = call %Negate.ref.loc19(%float.loc19) [concrete = constants.%float.377]
// CHECK:STDOUT:   %.loc19_39.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc19 [concrete = constants.%float.377]
// CHECK:STDOUT:   %.loc19_39.2: Core.FloatLiteral = converted %Negate.call.loc19, %.loc19_39.1 [concrete = constants.%float.377]
// CHECK:STDOUT:   %Negate.ref.loc20: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc20: Core.FloatLiteral = float_literal_value 18e8 [concrete = constants.%float.459]
// CHECK:STDOUT:   %Negate.call.loc20: init Core.FloatLiteral = call %Negate.ref.loc20(%float.loc20) [concrete = constants.%float.21f]
// CHECK:STDOUT:   %.loc20_41.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc20 [concrete = constants.%float.21f]
// CHECK:STDOUT:   %.loc20_41.2: Core.FloatLiteral = converted %Negate.call.loc20, %.loc20_41.1 [concrete = constants.%float.21f]
// CHECK:STDOUT:   %Negate.ref.loc23_29: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %Negate.ref.loc23_36: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc23: Core.FloatLiteral = float_literal_value 8787e-2 [concrete = constants.%float.883daf.1]
// CHECK:STDOUT:   %Negate.call.loc23_48: init Core.FloatLiteral = call %Negate.ref.loc23_36(%float.loc23) [concrete = constants.%float.ed4]
// CHECK:STDOUT:   %.loc23_48.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc23_48 [concrete = constants.%float.ed4]
// CHECK:STDOUT:   %.loc23_48.2: Core.FloatLiteral = converted %Negate.call.loc23_48, %.loc23_48.1 [concrete = constants.%float.ed4]
// CHECK:STDOUT:   %Negate.call.loc23_49: init Core.FloatLiteral = call %Negate.ref.loc23_29(%.loc23_48.2) [concrete = constants.%float.883daf.2]
// CHECK:STDOUT:   %.loc23_49.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc23_49 [concrete = constants.%float.883daf.2]
// CHECK:STDOUT:   %.loc23_49.2: Core.FloatLiteral = converted %Negate.call.loc23_49, %.loc23_49.1 [concrete = constants.%float.883daf.2]
// CHECK:STDOUT:   %Negate.ref.loc24_29: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %Negate.ref.loc24_36: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc24: Core.FloatLiteral = float_literal_value 24p-3 [concrete = constants.%float.bd33de.1]
// CHECK:STDOUT:   %Negate.call.loc24_50: init Core.FloatLiteral = call %Negate.ref.loc24_36(%float.loc24) [concrete = constants.%float.acd]
// CHECK:STDOUT:   %.loc24_50.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc24_50 [concrete = constants.%float.acd]
// CHECK:STDOUT:   %.loc24_50.2: Core.FloatLiteral = converted %Negate.call.loc24_50, %.loc24_50.1 [concrete = constants.%float.acd]
// CHECK:STDOUT:   %Negate.call.loc24_51: init Core.FloatLiteral = call %Negate.ref.loc24_29(%.loc24_50.2) [concrete = constants.%float.bd33de.2]
// CHECK:STDOUT:   %.loc24_51.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc24_51 [concrete = constants.%float.bd33de.2]
// CHECK:STDOUT:   %.loc24_51.2: Core.FloatLiteral = converted %Negate.call.loc24_51, %.loc24_51.1 [concrete = constants.%float.bd33de.2]
// CHECK:STDOUT:   %Negate.ref.loc27: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc27: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.1]
// CHECK:STDOUT:   %Negate.call.loc27: init Core.FloatLiteral = call %Negate.ref.loc27(%float.loc27) [concrete = constants.%float.6a9bbe.1]
// CHECK:STDOUT:   %.loc27_39.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc27 [concrete = constants.%float.6a9bbe.1]
// CHECK:STDOUT:   %.loc27_39.2: Core.FloatLiteral = converted %Negate.call.loc27, %.loc27_39.1 [concrete = constants.%float.6a9bbe.1]
// CHECK:STDOUT:   %Negate.ref.loc28_29: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %Negate.ref.loc28_36: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc28: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.2]
// CHECK:STDOUT:   %Negate.call.loc28_46: init Core.FloatLiteral = call %Negate.ref.loc28_36(%float.loc28) [concrete = constants.%float.6a9bbe.2]
// CHECK:STDOUT:   %.loc28_46.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc28_46 [concrete = constants.%float.6a9bbe.2]
// CHECK:STDOUT:   %.loc28_46.2: Core.FloatLiteral = converted %Negate.call.loc28_46, %.loc28_46.1 [concrete = constants.%float.6a9bbe.2]
// CHECK:STDOUT:   %Negate.call.loc28_47: init Core.FloatLiteral = call %Negate.ref.loc28_29(%.loc28_46.2) [concrete = constants.%float.32bc42.3]
// CHECK:STDOUT:   %.loc28_47.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc28_47 [concrete = constants.%float.32bc42.3]
// CHECK:STDOUT:   %.loc28_47.2: Core.FloatLiteral = converted %Negate.call.loc28_47, %.loc28_47.1 [concrete = constants.%float.32bc42.3]
// CHECK:STDOUT:   %Negate.ref.loc29: %Negate.type = name_ref Negate, file.%Negate.decl [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc29: Core.FloatLiteral = float_literal_value 0p-4 [concrete = constants.%float.c84]
// CHECK:STDOUT:   %Negate.call.loc29: init Core.FloatLiteral = call %Negate.ref.loc29(%float.loc29) [concrete = constants.%float.64c]
// CHECK:STDOUT:   %.loc29_43.1: Core.FloatLiteral = value_of_initializer %Negate.call.loc29 [concrete = constants.%float.64c]
// CHECK:STDOUT:   %.loc29_43.2: Core.FloatLiteral = converted %Negate.call.loc29, %.loc29_43.1 [concrete = constants.%float.64c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
