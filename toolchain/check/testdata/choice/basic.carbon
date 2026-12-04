// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/uint.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/choice/basic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/choice/basic.carbon

// --- no_alternative.carbon
library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
choice Never {}
//@dump-sem-ir-end

// --- one_alternative.carbon
library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
choice Always {
  Sunny
}

let mood: Always = Always.Sunny;
//@dump-sem-ir-end

// --- multiple_alternatives.carbon
library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
choice Ordering {
  Less,
  Equivalent,
  Greater,
  Incomparable
}

let less: Ordering = Ordering.Less;
let equiv: Ordering = Ordering.Equivalent;
let greater: Ordering = Ordering.Greater;
let inc: Ordering = Ordering.Incomparable;
//@dump-sem-ir-end

// --- destroy.carbon
library "[[@TEST_NAME]]";

choice Ordering {
  Less,
  Equivalent,
  Greater
}

fn Make() -> Ordering;

fn F() {
  var _: Ordering = Make();
}

// --- fail_no_alternative_construct.carbon
library "[[@TEST_NAME]]";

choice Never {}

// TODO: Can we produce a better diagnostic?
// CHECK:STDERR:        ╭─┤ fail_no_alternative_construct.carbon:[[@LINE+8]]:20
// CHECK:STDERR: ->     │ let never: Never = {};
// CHECK:STDERR:        ·                    ┳━
// CHECK:STDERR:        ·                    ┗━━┫ error: missing value for field `discriminant` in struct
// CHECK:STDERR:        ·                       ┃        initialization
// CHECK:STDERR:        ·                       ┃        [StructInitMissingFieldInLiteral]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let never: Never = {};

// CHECK:STDOUT: --- no_alternative.carbon = $no_alternative
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Never: type = class_type @Never [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %struct_type.discriminant: type = struct_type {.discriminant: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %struct_type.discriminant [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Never.decl: type = class_decl @Never [concrete = constants.%Never] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @Never {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%struct_type.discriminant [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%Never
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- one_alternative.carbon = $one_alternative
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Always: type = class_type @Always [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %struct_type.discriminant: type = struct_type {.discriminant: %empty_tuple.type} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %struct_type.discriminant [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %struct: %struct_type.discriminant = struct_value (%empty_tuple) [concrete]
// CHECK:STDOUT:   %Always.val: %Always = struct_value (%empty_tuple) [concrete]
// CHECK:STDOUT:   %.302: ref %Always = temporary invalid, %Always.val [concrete]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %Always [concrete]
// CHECK:STDOUT:   %mood.patt: %pattern_type = value_binding_pattern mood [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Always.decl: type = class_decl @Always [concrete = constants.%Always] {} {}
// CHECK:STDOUT:   %Always.ref: type = name_ref Always, %Always.decl [concrete = constants.%Always]
// CHECK:STDOUT:   %mood: %Always = wrapper_binding mood, @__global_init.%Sunny.ref
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %mood.patt: %pattern_type = value_binding_pattern mood [concrete = constants.%mood.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @Sunny = %.loc6_1.10 in {
// CHECK:STDOUT:   %.loc6_1.1: %struct_type.discriminant = struct_literal (@Always.%.loc6_1.2) [concrete = constants.%struct]
// CHECK:STDOUT:   %.loc6_1.2: ref %Always = temporary_storage
// CHECK:STDOUT:   %.loc6_1.3: ref %empty_tuple.type = class_element_access %.loc6_1.2, element0
// CHECK:STDOUT:   %.loc6_1.4: init %empty_tuple.type to %.loc6_1.3 = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_1.5: init %empty_tuple.type = converted @Always.%.loc6_1.2, %.loc6_1.4 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_1.6: init %empty_tuple.type to %.loc6_1.3 = in_place_init %.loc6_1.5 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_1.7: init %Always to %.loc6_1.2 = class_init (%.loc6_1.6) [concrete = constants.%Always.val]
// CHECK:STDOUT:   %.loc6_1.8: init %Always = converted %.loc6_1.1, %.loc6_1.7 [concrete = constants.%Always.val]
// CHECK:STDOUT:   %.loc6_1.9: ref %Always = temporary %.loc6_1.2, %.loc6_1.8 [concrete = constants.%.302]
// CHECK:STDOUT:   %.loc6_1.10: %Always = acquire_value %.loc6_1.9 [concrete = constants.%Always.val]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @Always {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%struct_type.discriminant [concrete = constants.%complete_type]
// CHECK:STDOUT:   %.loc6_1.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_1.2: %empty_tuple.type = converted %.loc6_1.1, %empty_tuple [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %Sunny.decl: %Always = alias_decl @Sunny [concrete = constants.%Always.val]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%Always
// CHECK:STDOUT:   .Sunny = %Sunny.decl
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Always.ref: type = name_ref Always, file.%Always.decl [concrete = constants.%Always]
// CHECK:STDOUT:   %Sunny.ref: %Always = name_ref Sunny, @Always.%Sunny.decl [concrete = constants.%Always.val]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- multiple_alternatives.carbon = $multiple_alternatives
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Ordering: type = class_type @Ordering [concrete]
// CHECK:STDOUT:   %int_2.ecc: Core.IntLiteral = int_value 2 [concrete]
// CHECK:STDOUT:   %N: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %u2: type = class_type @UInt, @UInt(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %struct_type.discriminant: type = struct_type {.discriminant: %u2} [concrete]
// CHECK:STDOUT:   %complete_type.b66: <witness> = complete_type_witness %struct_type.discriminant [concrete]
// CHECK:STDOUT:   %int_0.5c6: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.173: type = facet_type <@ImplicitAs, @ImplicitAs(%u2)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.bad: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.9c7: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.bad = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.0bf: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.9a7, @Core.IntLiteral.as.ImplicitAs.impl(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.173 = facet_value Core.IntLiteral, (%ImplicitAs.impl_witness.0bf) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.684: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%u2, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.aad: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.684, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.778: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.778 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.17c: <bound method> = bound_method %int_0.5c6, %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8, @Core.IntLiteral.as.ImplicitAs.impl.Convert(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %bound_method.254: <bound method> = bound_method %int_0.5c6, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_0.fdb: %u2 = int_value 0 [concrete]
// CHECK:STDOUT:   %struct.9be: %struct_type.discriminant = struct_value (%int_0.fdb) [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.type.035: type = fn_type @UInt.as.Copy.impl.Op, @UInt.as.Copy.impl(%N) [symbolic]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.545: %UInt.as.Copy.impl.Op.type.035 = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.934: <witness> = impl_witness imports.%Copy.impl_witness_table.f41, @UInt.as.Copy.impl(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value %u2, (%Copy.impl_witness.934) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.03f: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [concrete]
// CHECK:STDOUT:   %.0d2: type = fn_type_with_self_type %Copy.WithSelf.Op.type.03f, %Copy.facet [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.type.ee1: type = fn_type @UInt.as.Copy.impl.Op, @UInt.as.Copy.impl(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.1cd: %UInt.as.Copy.impl.Op.type.ee1 = struct_value () [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.bound.87e: <bound method> = bound_method %int_0.fdb, %UInt.as.Copy.impl.Op.1cd [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.specific_fn: <specific function> = specific_function %UInt.as.Copy.impl.Op.1cd, @UInt.as.Copy.impl.Op(%int_2.ecc) [concrete]
// CHECK:STDOUT:   %bound_method.50c: <bound method> = bound_method %int_0.fdb, %UInt.as.Copy.impl.Op.specific_fn [concrete]
// CHECK:STDOUT:   %Ordering.val.cff: %Ordering = struct_value (%int_0.fdb) [concrete]
// CHECK:STDOUT:   %.51f: ref %Ordering = temporary invalid, %Ordering.val.cff [concrete]
// CHECK:STDOUT:   %int_1.5b8: Core.IntLiteral = int_value 1 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.f43: <bound method> = bound_method %int_1.5b8, %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8 [concrete]
// CHECK:STDOUT:   %bound_method.ace: <bound method> = bound_method %int_1.5b8, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_1.cd4: %u2 = int_value 1 [concrete]
// CHECK:STDOUT:   %struct.a72: %struct_type.discriminant = struct_value (%int_1.cd4) [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.bound.b23: <bound method> = bound_method %int_1.cd4, %UInt.as.Copy.impl.Op.1cd [concrete]
// CHECK:STDOUT:   %bound_method.5b0: <bound method> = bound_method %int_1.cd4, %UInt.as.Copy.impl.Op.specific_fn [concrete]
// CHECK:STDOUT:   %Ordering.val.168: %Ordering = struct_value (%int_1.cd4) [concrete]
// CHECK:STDOUT:   %.6c9: ref %Ordering = temporary invalid, %Ordering.val.168 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.ba7: <bound method> = bound_method %int_2.ecc, %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8 [concrete]
// CHECK:STDOUT:   %bound_method.49b: <bound method> = bound_method %int_2.ecc, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_2.830: %u2 = int_value 2 [concrete]
// CHECK:STDOUT:   %struct.675: %struct_type.discriminant = struct_value (%int_2.830) [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.bound.c11: <bound method> = bound_method %int_2.830, %UInt.as.Copy.impl.Op.1cd [concrete]
// CHECK:STDOUT:   %bound_method.b4a: <bound method> = bound_method %int_2.830, %UInt.as.Copy.impl.Op.specific_fn [concrete]
// CHECK:STDOUT:   %Ordering.val.b35: %Ordering = struct_value (%int_2.830) [concrete]
// CHECK:STDOUT:   %.14c: ref %Ordering = temporary invalid, %Ordering.val.b35 [concrete]
// CHECK:STDOUT:   %int_3.1ba: Core.IntLiteral = int_value 3 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.0c8: <bound method> = bound_method %int_3.1ba, %Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8 [concrete]
// CHECK:STDOUT:   %bound_method.be3: <bound method> = bound_method %int_3.1ba, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_3.d95: %u2 = int_value 3 [concrete]
// CHECK:STDOUT:   %struct.58e: %struct_type.discriminant = struct_value (%int_3.d95) [concrete]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.bound.579: <bound method> = bound_method %int_3.d95, %UInt.as.Copy.impl.Op.1cd [concrete]
// CHECK:STDOUT:   %bound_method.c6e: <bound method> = bound_method %int_3.d95, %UInt.as.Copy.impl.Op.specific_fn [concrete]
// CHECK:STDOUT:   %Ordering.val.40a: %Ordering = struct_value (%int_3.d95) [concrete]
// CHECK:STDOUT:   %.7f3: ref %Ordering = temporary invalid, %Ordering.val.40a [concrete]
// CHECK:STDOUT:   %pattern_type.542: type = pattern_type %Ordering [concrete]
// CHECK:STDOUT:   %less.patt: %pattern_type.542 = value_binding_pattern less [concrete]
// CHECK:STDOUT:   %equiv.patt: %pattern_type.542 = value_binding_pattern equiv [concrete]
// CHECK:STDOUT:   %greater.patt: %pattern_type.542 = value_binding_pattern greater [concrete]
// CHECK:STDOUT:   %inc.patt: %pattern_type.542 = value_binding_pattern inc [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.ac4: @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert.type (%Core.IntLiteral.as.ImplicitAs.impl.Convert.type.bad) = import_ref Core//prelude/parts/uint, loc{{\d+_\d+}}, loaded [symbolic = @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert (constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.9c7)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.9a7 = impl_witness_table (%Core.import_ref.ac4), @Core.IntLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.74f: @UInt.as.Copy.impl.%UInt.as.Copy.impl.Op.type (%UInt.as.Copy.impl.Op.type.035) = import_ref Core//prelude/parts/uint, loc{{\d+_\d+}}, loaded [symbolic = @UInt.as.Copy.impl.%UInt.as.Copy.impl.Op (constants.%UInt.as.Copy.impl.Op.545)]
// CHECK:STDOUT:   %Copy.impl_witness_table.f41 = impl_witness_table (%Core.import_ref.74f), @UInt.as.Copy.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Ordering.decl: type = class_decl @Ordering [concrete = constants.%Ordering] {} {}
// CHECK:STDOUT:   %Ordering.ref.loc11: type = name_ref Ordering, %Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %less: %Ordering = wrapper_binding less, @__global_init.%Less.ref
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %less.patt: %pattern_type.542 = value_binding_pattern less [concrete = constants.%less.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Ordering.ref.loc12: type = name_ref Ordering, %Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %equiv: %Ordering = wrapper_binding equiv, @__global_init.%Equivalent.ref
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %equiv.patt: %pattern_type.542 = value_binding_pattern equiv [concrete = constants.%equiv.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Ordering.ref.loc13: type = name_ref Ordering, %Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %greater: %Ordering = wrapper_binding greater, @__global_init.%Greater.ref
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %greater.patt: %pattern_type.542 = value_binding_pattern greater [concrete = constants.%greater.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Ordering.ref.loc14: type = name_ref Ordering, %Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %inc: %Ordering = wrapper_binding inc, @__global_init.%Incomparable.ref
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %inc.patt: %pattern_type.542 = value_binding_pattern inc [concrete = constants.%inc.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @Less = %.loc5_7.8 in {
// CHECK:STDOUT:   %.loc5_7.1: %struct_type.discriminant = struct_literal (@Ordering.%.loc5_7.2) [concrete = constants.%struct.9be]
// CHECK:STDOUT:   %impl.elem0: %.0d2 = impl_witness_access constants.%Copy.impl_witness.934, element0 [concrete = constants.%UInt.as.Copy.impl.Op.1cd]
// CHECK:STDOUT:   %bound_method.loc5_7.1: <bound method> = bound_method @Ordering.%.loc5_7.2, %impl.elem0 [concrete = constants.%UInt.as.Copy.impl.Op.bound.87e]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @UInt.as.Copy.impl.Op(constants.%int_2.ecc) [concrete = constants.%UInt.as.Copy.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc5_7.2: <bound method> = bound_method @Ordering.%.loc5_7.2, %specific_fn [concrete = constants.%bound_method.50c]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.call: init %u2 = call %bound_method.loc5_7.2(@Ordering.%.loc5_7.2) [concrete = constants.%int_0.fdb]
// CHECK:STDOUT:   %.loc5_7.2: ref %Ordering = temporary_storage
// CHECK:STDOUT:   %.loc5_7.3: ref %u2 = class_element_access %.loc5_7.2, element0
// CHECK:STDOUT:   %.loc5_7.4: init %u2 to %.loc5_7.3 = in_place_init %UInt.as.Copy.impl.Op.call [concrete = constants.%int_0.fdb]
// CHECK:STDOUT:   %.loc5_7.5: init %Ordering to %.loc5_7.2 = class_init (%.loc5_7.4) [concrete = constants.%Ordering.val.cff]
// CHECK:STDOUT:   %.loc5_7.6: init %Ordering = converted %.loc5_7.1, %.loc5_7.5 [concrete = constants.%Ordering.val.cff]
// CHECK:STDOUT:   %.loc5_7.7: ref %Ordering = temporary %.loc5_7.2, %.loc5_7.6 [concrete = constants.%.51f]
// CHECK:STDOUT:   %.loc5_7.8: %Ordering = acquire_value %.loc5_7.7 [concrete = constants.%Ordering.val.cff]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @Equivalent = %.loc6_13.8 in {
// CHECK:STDOUT:   %.loc6_13.1: %struct_type.discriminant = struct_literal (@Ordering.%.loc6_13.2) [concrete = constants.%struct.a72]
// CHECK:STDOUT:   %impl.elem0: %.0d2 = impl_witness_access constants.%Copy.impl_witness.934, element0 [concrete = constants.%UInt.as.Copy.impl.Op.1cd]
// CHECK:STDOUT:   %bound_method.loc6_13.1: <bound method> = bound_method @Ordering.%.loc6_13.2, %impl.elem0 [concrete = constants.%UInt.as.Copy.impl.Op.bound.b23]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @UInt.as.Copy.impl.Op(constants.%int_2.ecc) [concrete = constants.%UInt.as.Copy.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_13.2: <bound method> = bound_method @Ordering.%.loc6_13.2, %specific_fn [concrete = constants.%bound_method.5b0]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.call: init %u2 = call %bound_method.loc6_13.2(@Ordering.%.loc6_13.2) [concrete = constants.%int_1.cd4]
// CHECK:STDOUT:   %.loc6_13.2: ref %Ordering = temporary_storage
// CHECK:STDOUT:   %.loc6_13.3: ref %u2 = class_element_access %.loc6_13.2, element0
// CHECK:STDOUT:   %.loc6_13.4: init %u2 to %.loc6_13.3 = in_place_init %UInt.as.Copy.impl.Op.call [concrete = constants.%int_1.cd4]
// CHECK:STDOUT:   %.loc6_13.5: init %Ordering to %.loc6_13.2 = class_init (%.loc6_13.4) [concrete = constants.%Ordering.val.168]
// CHECK:STDOUT:   %.loc6_13.6: init %Ordering = converted %.loc6_13.1, %.loc6_13.5 [concrete = constants.%Ordering.val.168]
// CHECK:STDOUT:   %.loc6_13.7: ref %Ordering = temporary %.loc6_13.2, %.loc6_13.6 [concrete = constants.%.6c9]
// CHECK:STDOUT:   %.loc6_13.8: %Ordering = acquire_value %.loc6_13.7 [concrete = constants.%Ordering.val.168]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @Greater = %.loc7_10.8 in {
// CHECK:STDOUT:   %.loc7_10.1: %struct_type.discriminant = struct_literal (@Ordering.%.loc7_10.2) [concrete = constants.%struct.675]
// CHECK:STDOUT:   %impl.elem0: %.0d2 = impl_witness_access constants.%Copy.impl_witness.934, element0 [concrete = constants.%UInt.as.Copy.impl.Op.1cd]
// CHECK:STDOUT:   %bound_method.loc7_10.1: <bound method> = bound_method @Ordering.%.loc7_10.2, %impl.elem0 [concrete = constants.%UInt.as.Copy.impl.Op.bound.c11]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @UInt.as.Copy.impl.Op(constants.%int_2.ecc) [concrete = constants.%UInt.as.Copy.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_10.2: <bound method> = bound_method @Ordering.%.loc7_10.2, %specific_fn [concrete = constants.%bound_method.b4a]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.call: init %u2 = call %bound_method.loc7_10.2(@Ordering.%.loc7_10.2) [concrete = constants.%int_2.830]
// CHECK:STDOUT:   %.loc7_10.2: ref %Ordering = temporary_storage
// CHECK:STDOUT:   %.loc7_10.3: ref %u2 = class_element_access %.loc7_10.2, element0
// CHECK:STDOUT:   %.loc7_10.4: init %u2 to %.loc7_10.3 = in_place_init %UInt.as.Copy.impl.Op.call [concrete = constants.%int_2.830]
// CHECK:STDOUT:   %.loc7_10.5: init %Ordering to %.loc7_10.2 = class_init (%.loc7_10.4) [concrete = constants.%Ordering.val.b35]
// CHECK:STDOUT:   %.loc7_10.6: init %Ordering = converted %.loc7_10.1, %.loc7_10.5 [concrete = constants.%Ordering.val.b35]
// CHECK:STDOUT:   %.loc7_10.7: ref %Ordering = temporary %.loc7_10.2, %.loc7_10.6 [concrete = constants.%.14c]
// CHECK:STDOUT:   %.loc7_10.8: %Ordering = acquire_value %.loc7_10.7 [concrete = constants.%Ordering.val.b35]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @Incomparable = %.loc9_1.8 in {
// CHECK:STDOUT:   %.loc9_1.1: %struct_type.discriminant = struct_literal (@Ordering.%.loc9_1.2) [concrete = constants.%struct.58e]
// CHECK:STDOUT:   %impl.elem0: %.0d2 = impl_witness_access constants.%Copy.impl_witness.934, element0 [concrete = constants.%UInt.as.Copy.impl.Op.1cd]
// CHECK:STDOUT:   %bound_method.loc9_1.1: <bound method> = bound_method @Ordering.%.loc9_1.2, %impl.elem0 [concrete = constants.%UInt.as.Copy.impl.Op.bound.579]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @UInt.as.Copy.impl.Op(constants.%int_2.ecc) [concrete = constants.%UInt.as.Copy.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc9_1.2: <bound method> = bound_method @Ordering.%.loc9_1.2, %specific_fn [concrete = constants.%bound_method.c6e]
// CHECK:STDOUT:   %UInt.as.Copy.impl.Op.call: init %u2 = call %bound_method.loc9_1.2(@Ordering.%.loc9_1.2) [concrete = constants.%int_3.d95]
// CHECK:STDOUT:   %.loc9_1.2: ref %Ordering = temporary_storage
// CHECK:STDOUT:   %.loc9_1.3: ref %u2 = class_element_access %.loc9_1.2, element0
// CHECK:STDOUT:   %.loc9_1.4: init %u2 to %.loc9_1.3 = in_place_init %UInt.as.Copy.impl.Op.call [concrete = constants.%int_3.d95]
// CHECK:STDOUT:   %.loc9_1.5: init %Ordering to %.loc9_1.2 = class_init (%.loc9_1.4) [concrete = constants.%Ordering.val.40a]
// CHECK:STDOUT:   %.loc9_1.6: init %Ordering = converted %.loc9_1.1, %.loc9_1.5 [concrete = constants.%Ordering.val.40a]
// CHECK:STDOUT:   %.loc9_1.7: ref %Ordering = temporary %.loc9_1.2, %.loc9_1.6 [concrete = constants.%.7f3]
// CHECK:STDOUT:   %.loc9_1.8: %Ordering = acquire_value %.loc9_1.7 [concrete = constants.%Ordering.val.40a]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @Ordering {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%struct_type.discriminant [concrete = constants.%complete_type.b66]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete = constants.%int_0.5c6]
// CHECK:STDOUT:   %impl.elem0.loc5: %.aad = impl_witness_access constants.%ImplicitAs.impl_witness.0bf, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8]
// CHECK:STDOUT:   %bound_method.loc5_7.1: <bound method> = bound_method %int_0, %impl.elem0.loc5 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.17c]
// CHECK:STDOUT:   %specific_fn.loc5: <specific function> = specific_function %impl.elem0.loc5, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_2.ecc) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc5_7.2: <bound method> = bound_method %int_0, %specific_fn.loc5 [concrete = constants.%bound_method.254]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc5: init %u2 = call %bound_method.loc5_7.2(%int_0) [concrete = constants.%int_0.fdb]
// CHECK:STDOUT:   %.loc5_7.1: %u2 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc5 [concrete = constants.%int_0.fdb]
// CHECK:STDOUT:   %.loc5_7.2: %u2 = converted %int_0, %.loc5_7.1 [concrete = constants.%int_0.fdb]
// CHECK:STDOUT:   %Less.decl: %Ordering = alias_decl @Less [concrete = constants.%Ordering.val.cff]
// CHECK:STDOUT:   %int_1: Core.IntLiteral = int_value 1 [concrete = constants.%int_1.5b8]
// CHECK:STDOUT:   %impl.elem0.loc6: %.aad = impl_witness_access constants.%ImplicitAs.impl_witness.0bf, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8]
// CHECK:STDOUT:   %bound_method.loc6_13.1: <bound method> = bound_method %int_1, %impl.elem0.loc6 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.f43]
// CHECK:STDOUT:   %specific_fn.loc6: <specific function> = specific_function %impl.elem0.loc6, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_2.ecc) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc6_13.2: <bound method> = bound_method %int_1, %specific_fn.loc6 [concrete = constants.%bound_method.ace]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc6: init %u2 = call %bound_method.loc6_13.2(%int_1) [concrete = constants.%int_1.cd4]
// CHECK:STDOUT:   %.loc6_13.1: %u2 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc6 [concrete = constants.%int_1.cd4]
// CHECK:STDOUT:   %.loc6_13.2: %u2 = converted %int_1, %.loc6_13.1 [concrete = constants.%int_1.cd4]
// CHECK:STDOUT:   %Equivalent.decl: %Ordering = alias_decl @Equivalent [concrete = constants.%Ordering.val.168]
// CHECK:STDOUT:   %int_2: Core.IntLiteral = int_value 2 [concrete = constants.%int_2.ecc]
// CHECK:STDOUT:   %impl.elem0.loc7: %.aad = impl_witness_access constants.%ImplicitAs.impl_witness.0bf, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8]
// CHECK:STDOUT:   %bound_method.loc7_10.1: <bound method> = bound_method %int_2, %impl.elem0.loc7 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.ba7]
// CHECK:STDOUT:   %specific_fn.loc7: <specific function> = specific_function %impl.elem0.loc7, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_2.ecc) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_10.2: <bound method> = bound_method %int_2, %specific_fn.loc7 [concrete = constants.%bound_method.49b]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc7: init %u2 = call %bound_method.loc7_10.2(%int_2) [concrete = constants.%int_2.830]
// CHECK:STDOUT:   %.loc7_10.1: %u2 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc7 [concrete = constants.%int_2.830]
// CHECK:STDOUT:   %.loc7_10.2: %u2 = converted %int_2, %.loc7_10.1 [concrete = constants.%int_2.830]
// CHECK:STDOUT:   %Greater.decl: %Ordering = alias_decl @Greater [concrete = constants.%Ordering.val.b35]
// CHECK:STDOUT:   %int_3: Core.IntLiteral = int_value 3 [concrete = constants.%int_3.1ba]
// CHECK:STDOUT:   %impl.elem0.loc9: %.aad = impl_witness_access constants.%ImplicitAs.impl_witness.0bf, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.cb8]
// CHECK:STDOUT:   %bound_method.loc9_1.1: <bound method> = bound_method %int_3, %impl.elem0.loc9 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound.0c8]
// CHECK:STDOUT:   %specific_fn.loc9: <specific function> = specific_function %impl.elem0.loc9, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_2.ecc) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc9_1.2: <bound method> = bound_method %int_3, %specific_fn.loc9 [concrete = constants.%bound_method.be3]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc9: init %u2 = call %bound_method.loc9_1.2(%int_3) [concrete = constants.%int_3.d95]
// CHECK:STDOUT:   %.loc9_1.1: %u2 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call.loc9 [concrete = constants.%int_3.d95]
// CHECK:STDOUT:   %.loc9_1.2: %u2 = converted %int_3, %.loc9_1.1 [concrete = constants.%int_3.d95]
// CHECK:STDOUT:   %Incomparable.decl: %Ordering = alias_decl @Incomparable [concrete = constants.%Ordering.val.40a]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%Ordering
// CHECK:STDOUT:   .Less = %Less.decl
// CHECK:STDOUT:   .Equivalent = %Equivalent.decl
// CHECK:STDOUT:   .Greater = %Greater.decl
// CHECK:STDOUT:   .Incomparable = %Incomparable.decl
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Ordering.ref.loc11: type = name_ref Ordering, file.%Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %Less.ref: %Ordering = name_ref Less, @Ordering.%Less.decl [concrete = constants.%Ordering.val.cff]
// CHECK:STDOUT:   %Ordering.ref.loc12: type = name_ref Ordering, file.%Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %Equivalent.ref: %Ordering = name_ref Equivalent, @Ordering.%Equivalent.decl [concrete = constants.%Ordering.val.168]
// CHECK:STDOUT:   %Ordering.ref.loc13: type = name_ref Ordering, file.%Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %Greater.ref: %Ordering = name_ref Greater, @Ordering.%Greater.decl [concrete = constants.%Ordering.val.b35]
// CHECK:STDOUT:   %Ordering.ref.loc14: type = name_ref Ordering, file.%Ordering.decl [concrete = constants.%Ordering]
// CHECK:STDOUT:   %Incomparable.ref: %Ordering = name_ref Incomparable, @Ordering.%Incomparable.decl [concrete = constants.%Ordering.val.40a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
