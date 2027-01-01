// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/patterns/import.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/patterns/import.carbon

// ============================================================================
// Setup files
// ============================================================================

// --- struct_patterns.carbon
//@dump-sem-ir-begin
library "[[@TEST_NAME]]";

fn A({.a = b: ()}) -> {.x: ()} {
    return {.x = b};
}

//@dump-sem-ir-end

// ============================================================================
// Test files
// ============================================================================

// --- struct_pattern_import.carbon

library "[[@TEST_NAME]]";
//@dump-sem-ir-begin
import library "struct_patterns";

// alias
alias B = A;

// call
let a: {.x: ()} = A({.a = ()});
//@dump-sem-ir-end

// CHECK:STDOUT: --- struct_patterns.carbon = $struct_patterns
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %pattern_type.cb1: type = pattern_type %empty_tuple.type [concrete]
// CHECK:STDOUT:   %b.param_patt: %pattern_type.cb1 = value_param_pattern [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.cb1 = wrapper_binding_pattern b, %b.param_patt [concrete]
// CHECK:STDOUT:   %struct_type.a: type = struct_type {.a: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %pattern_type.e85: type = pattern_type %struct_type.a [concrete]
// CHECK:STDOUT:   %.c90: %pattern_type.e85 = struct_pattern (%b.patt) [concrete]
// CHECK:STDOUT:   %struct_type.x: type = struct_type {.x: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %.a89: Core.Form = init_form %struct_type.x [concrete]
// CHECK:STDOUT:   %pattern_type.414: type = pattern_type %struct_type.x [concrete]
// CHECK:STDOUT:   %return.param_patt: %pattern_type.414 = out_param_pattern [concrete]
// CHECK:STDOUT:   %return.patt: %pattern_type.414 = return_slot_pattern %return.param_patt, %struct_type.x [concrete]
// CHECK:STDOUT:   %A.type: type = fn_type @A [concrete]
// CHECK:STDOUT:   %A: %A.type = struct_value () [concrete]
// CHECK:STDOUT:   %struct: %struct_type.x = struct_value (%empty_tuple) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %A.decl: %A.type = fn_decl @A [concrete = constants.%A] {
// CHECK:STDOUT:     %b.param_patt: %pattern_type.cb1 = value_param_pattern [concrete = constants.%b.param_patt]
// CHECK:STDOUT:     %b.patt: %pattern_type.cb1 = wrapper_binding_pattern b, %b.param_patt [concrete = constants.%b.patt]
// CHECK:STDOUT:     %.loc4_17: %pattern_type.e85 = struct_pattern (%b.patt) [concrete = constants.%.c90]
// CHECK:STDOUT:     %return.param_patt: %pattern_type.414 = out_param_pattern [concrete = constants.%return.param_patt]
// CHECK:STDOUT:     %return.patt: %pattern_type.414 = return_slot_pattern %return.param_patt, %struct_type.x [concrete = constants.%return.patt]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc4_29.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc4_29.2: type = converted %.loc4_29.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %struct_type.x: type = struct_type {.x: %empty_tuple.type} [concrete = constants.%struct_type.x]
// CHECK:STDOUT:     %.loc4_30: Core.Form = init_form %struct_type.x [concrete = constants.%.a89]
// CHECK:STDOUT:     %b.param: %empty_tuple.type = value_param call_param0
// CHECK:STDOUT:     %.loc4_16.1: type = splice_block %.loc4_16.3 [concrete = constants.%empty_tuple.type] {
// CHECK:STDOUT:       %.loc4_16.2: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:       %.loc4_16.3: type = converted %.loc4_16.2, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %b: %empty_tuple.type = wrapper_binding b, %b.param
// CHECK:STDOUT:     %return.param: ref %struct_type.x = out_param call_param1
// CHECK:STDOUT:     %return: ref %struct_type.x = return_slot %return.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @A(%b.param: %empty_tuple.type) -> out %return.param: %struct_type.x {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %b.ref: %empty_tuple.type = name_ref b, %b
// CHECK:STDOUT:   %.loc5_19.1: %struct_type.x = struct_literal (%b.ref)
// CHECK:STDOUT:   %.loc5_18: init %empty_tuple.type = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc5_19.2: init %empty_tuple.type = converted %b.ref, %.loc5_18 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc5_19.3: init %struct_type.x = struct_init (%.loc5_19.2) [concrete = constants.%struct]
// CHECK:STDOUT:   %.loc5_20: init %struct_type.x = converted %.loc5_19.1, %.loc5_19.3 [concrete = constants.%struct]
// CHECK:STDOUT:   return %.loc5_20
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- struct_pattern_import.carbon = $struct_pattern_import
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %A.type: type = fn_type @A [concrete]
// CHECK:STDOUT:   %A: %A.type = struct_value () [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %struct_type.x: type = struct_type {.x: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %pattern_type.414: type = pattern_type %struct_type.x [concrete]
// CHECK:STDOUT:   %struct_type.a: type = struct_type {.a: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %a.patt: %pattern_type.414 = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %struct: %struct_type.a = struct_value (%empty_tuple) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.A: %A.type = import_ref Main//struct_patterns, A, loaded [concrete = constants.%A]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %default.import = import <none>
// CHECK:STDOUT:   %A.ref: %A.type = name_ref A, imports.%Main.A [concrete = constants.%A]
// CHECK:STDOUT:   %B: %A.type = alias_binding B, %A.ref [concrete = constants.%A]
// CHECK:STDOUT:   %.loc10_15: type = splice_block %struct_type.x [concrete = constants.%struct_type.x] {
// CHECK:STDOUT:     %.loc10_14.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:     %.loc10_14.2: type = converted %.loc10_14.1, constants.%empty_tuple.type [concrete = constants.%empty_tuple.type]
// CHECK:STDOUT:     %struct_type.x: type = struct_type {.x: %empty_tuple.type} [concrete = constants.%struct_type.x]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.414 = value_binding_pattern a [concrete = constants.%a.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %A.ref: %A.type = name_ref A, imports.%Main.A [concrete = constants.%A]
// CHECK:STDOUT:   %.loc10_28: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc10_29.1: %struct_type.a = struct_literal (%.loc10_28) [concrete = constants.%struct]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc10_29.2: %empty_tuple.type = converted %.loc10_28, %empty_tuple [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %struct: %struct_type.a = struct_value (%.loc10_29.2) [concrete = constants.%struct]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %A.call: init %struct_type.x = call %A.ref(%.2)
// CHECK:STDOUT:   %.loc10_30.1: %struct_type.x = value_of_initializer %A.call
// CHECK:STDOUT:   %.loc10_30.2: %struct_type.x = converted %A.call, %.loc10_30.1
// CHECK:STDOUT:   %a: %struct_type.x = wrapper_binding a, %.loc10_30.2
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
