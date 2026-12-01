// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/alias/basics.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/alias/basics.carbon

// --- alias.carbon

library "[[@TEST_NAME]]";

class C {};

//@dump-sem-ir-begin
alias c = C;
//@dump-sem-ir-end

let l: c = {};

// --- alias_of_alias.carbon

library "[[@TEST_NAME]]";

class C {}

//@dump-sem-ir-begin
alias a = C;
alias b = a;
alias c = b;
let d: c = {};
//@dump-sem-ir-end

// --- alias_to_generic.carbon

library "[[@TEST_NAME]]";

class A(T: type) {}

//@dump-sem-ir-begin
alias a = A({});
//@dump-sem-ir-end

let v: a = {} as A({});

// --- alias_in_template.carbon

library "[[@TEST_NAME]]";

class Cache {
  class ScopedLookup {}
}

//@dump-sem-ir-begin
class Box(template T: type) {
  alias C = T.ScopedLookup;
  var x: C;
}

fn F(template T: type) {
  alias C = T.ScopedLookup;
  var unused l: C = {};
}
//@dump-sem-ir-end

// TODO: Uncomment once aliases inside templates attach to the enclosing
// generic; currently instantiating these crashes during check.
// fn Trigger() {
//   var unused b: Box(Cache) = {.x = {}};
//   F(Cache);
// }

// --- fail_control_flow.carbon

library "[[@TEST_NAME]]";

// CHECK:STDERR:        ╭─┤ fail_control_flow.carbon:[[@LINE+18]]:11
// CHECK:STDERR: ->     │ alias a = true or false;
// CHECK:STDERR:        ·           ━━━┳━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: semantics TODO:
// CHECK:STDERR:        · ┃        `Control flow expressions are currently only supported inside functions.`
// CHECK:STDERR:        · ┃        [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_control_flow.carbon:[[@LINE+9]]:11
// CHECK:STDERR: ->     │ alias a = true or false;
// CHECK:STDERR:        ·           ━━━━━━┳━━━━━━
// CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━┛
// CHECK:STDERR:        · ┃ error: semantics TODO:
// CHECK:STDERR:        · ┃        `Control flow expressions are currently only supported inside functions.`
// CHECK:STDERR:        · ┃        [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias a = true or false;

// --- fail_name_conflict.carbon

library "[[@TEST_NAME]]";

class C {}

alias a = C;
// CHECK:STDERR:        ╭─┤ fail_name_conflict.carbon:[[@LINE+11]]:5
// CHECK:STDERR:        │ alias a = C;
// CHECK:STDERR:        ·       ┬
// CHECK:STDERR:        ·       ╰──┤ name is previously declared here [NameDeclPrevious]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ var a: C = {};
// CHECK:STDERR:        ·     ┳
// CHECK:STDERR:        ·     ┗━━┫ error: duplicate name `a` being declared in the same scope
// CHECK:STDERR:        ·        ┃        [NameDeclDuplicate]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
var a: C = {};

var b: C = {};
// CHECK:STDERR:        ╭─┤ fail_name_conflict.carbon:[[@LINE+11]]:7
// CHECK:STDERR:        │ var b: C = {};
// CHECK:STDERR:        ·     ──┬─
// CHECK:STDERR:        ·       ╰──┤ name is previously declared here [NameDeclPrevious]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ alias b = C;
// CHECK:STDERR:        ·       ┳
// CHECK:STDERR:        ·       ┗━━┫ error: duplicate name `b` being declared in the same scope
// CHECK:STDERR:        ·          ┃        [NameDeclDuplicate]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias b = C;

// --- fail_not_constant.carbon

library "[[@TEST_NAME]]";

var a: () = ();
var b: ()* = &a;

// CHECK:STDERR:        ╭─┤ fail_not_constant.carbon:[[@LINE+7]]:11
// CHECK:STDERR: ->     │ alias c = *b;
// CHECK:STDERR:        ·           ━┳
// CHECK:STDERR:        ·            ┗━━┫ error: alias refers to a runtime value
// CHECK:STDERR:        ·               ┃        [AliasRequiresConstantValue]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias c = *b;

// --- fail_params.carbon

library "[[@TEST_NAME]]";

// CHECK:STDERR:        ╭─┤ fail_params.carbon:[[@LINE+7]]:8
// CHECK:STDERR: ->     │ alias A(T: type) = T*;
// CHECK:STDERR:        ·        ━━━━┳━━━━
// CHECK:STDERR:        ·            ┗━━┫ error: `alias` declaration cannot have parameters
// CHECK:STDERR:        ·               ┃        [UnexpectedDeclNameParams]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A(T: type) = T*;

// CHECK:STDERR:        ╭─┤ fail_params.carbon:[[@LINE+7]]:8
// CHECK:STDERR: ->     │ alias B(template T: type) = T.Member;
// CHECK:STDERR:        ·        ━━━━━━━━━┳━━━━━━━━
// CHECK:STDERR:        ·                 ┗━━┫ error: `alias` declaration cannot have parameters
// CHECK:STDERR:        ·                    ┃        [UnexpectedDeclNameParams]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias B(template T: type) = T.Member;

class Box(template T: type) {}
// CHECK:STDERR:        ╭─┤ fail_params.carbon:[[@LINE+8]]:29
// CHECK:STDERR: ->     │ alias Box(template T: type).C = T.Member;
// CHECK:STDERR:        ·                             ┳
// CHECK:STDERR:        ·                             ┗━━┫ error: out-of-line declaration requires a
// CHECK:STDERR:        ·                                ┃        declaration in scoped entity
// CHECK:STDERR:        ·                                ┃        [QualifiedDeclOutsideScopeEntity]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias Box(template T: type).C = T.Member;

// --- fail_modifiers.carbon

library "[[@TEST_NAME]]";

class Class {}

// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+33]]:10
// CHECK:STDERR: ->     │ abstract base default final alias A = Class;
// CHECK:STDERR:        · ────┬─── ━━┳━
// CHECK:STDERR:        ·     │      ┗━━┫ error: `base` not allowed on declaration with `abstract`
// CHECK:STDERR:        ·     │         ┃        [ModifierNotAllowedWith]
// CHECK:STDERR:        ·     ╰───────────┤ `abstract` previously appeared here [ModifierPrevious]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+25]]:15
// CHECK:STDERR: ->     │ abstract base default final alias A = Class;
// CHECK:STDERR:        · ────┬───      ━━┳━━━━
// CHECK:STDERR:        ·     │           ┗━━┫ error: `default` not allowed on declaration with `abstract`
// CHECK:STDERR:        ·     │              ┃        [ModifierNotAllowedWith]
// CHECK:STDERR:        ·     ╰────────────────┤ `abstract` previously appeared here [ModifierPrevious]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+17]]:23
// CHECK:STDERR: ->     │ abstract base default final alias A = Class;
// CHECK:STDERR:        · ────┬───              ┳━━━━
// CHECK:STDERR:        ·     │                 ┗━━┫ error: `final` not allowed on declaration with
// CHECK:STDERR:        ·     │                    ┃        `abstract`
// CHECK:STDERR:        ·     │                    ┃        [ModifierNotAllowedWith]
// CHECK:STDERR:        ·     ╰──────────────────────┤ `abstract` previously appeared here
// CHECK:STDERR:        ·                            │ [ModifierPrevious]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ abstract base default final alias A = Class;
// CHECK:STDERR:        · ━━━━┳━━━
// CHECK:STDERR:        ·     ┗━━┫ error: `abstract` not allowed on `alias` declaration
// CHECK:STDERR:        ·        ┃        [ModifierNotAllowedOnDeclaration]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
abstract base default final alias A = Class;

// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ impl alias B = Class;
// CHECK:STDERR:        · ━━┳━
// CHECK:STDERR:        ·   ┗━━┫ error: `impl` not allowed on `alias` declaration
// CHECK:STDERR:        ·      ┃        [ModifierNotAllowedOnDeclaration]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
impl alias B = Class;

// CHECK:STDERR:        ╭─┤ fail_modifiers.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ extern alias C = Class;
// CHECK:STDERR:        · ━━━┳━━
// CHECK:STDERR:        ·    ┗━━┫ error: `extern` not allowed on `alias` declaration
// CHECK:STDERR:        ·       ┃        [ModifierNotAllowedOnDeclaration]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
extern alias C = Class;

// CHECK:STDOUT: --- alias.carbon = $alias
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %C.ref: type = name_ref C, %C.decl [concrete = constants.%C]
// CHECK:STDOUT:   %c: type = alias_binding c, %C.ref [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- alias_of_alias.carbon = $alias_of_alias
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %C [concrete]
// CHECK:STDOUT:   %d.patt: %pattern_type = value_binding_pattern d [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %C.val: %C = struct_value () [concrete]
// CHECK:STDOUT:   %.115: ref %C = temporary invalid, %C.val [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %C.ref: type = name_ref C, %C.decl [concrete = constants.%C]
// CHECK:STDOUT:   %a: type = alias_binding a, %C.ref [concrete = constants.%C]
// CHECK:STDOUT:   %a.ref: type = name_ref a, %a [concrete = constants.%C]
// CHECK:STDOUT:   %b: type = alias_binding b, %a.ref [concrete = constants.%C]
// CHECK:STDOUT:   %b.ref: type = name_ref b, %b [concrete = constants.%C]
// CHECK:STDOUT:   %c: type = alias_binding c, %b.ref [concrete = constants.%C]
// CHECK:STDOUT:   %c.ref: type = name_ref c, %c [concrete = constants.%C]
// CHECK:STDOUT:   %d: %C = wrapper_binding d, @__global_init.%.loc10_13.6
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %d.patt: %pattern_type = value_binding_pattern d [concrete = constants.%d.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc10_13.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc10_13.2: ref %C = temporary_storage
// CHECK:STDOUT:   %.loc10_13.3: init %C to %.loc10_13.2 = class_init () [concrete = constants.%C.val]
// CHECK:STDOUT:   %.loc10_13.4: init %C = converted %.loc10_13.1, %.loc10_13.3 [concrete = constants.%C.val]
// CHECK:STDOUT:   %.loc10_13.5: ref %C = temporary %.loc10_13.2, %.loc10_13.4 [concrete = constants.%.115]
// CHECK:STDOUT:   %.loc10_13.6: %C = acquire_value %.loc10_13.5 [concrete = constants.%C.val]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- alias_to_generic.carbon = $alias_to_generic
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %A.type: type = parameterized_class_name_type @A [concrete]
// CHECK:STDOUT:   %A.generic: %A.type = struct_value () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %A.e9e: type = class_type @A, @A(%empty_struct_type) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %A.ref: %A.type = name_ref A, %A.decl [concrete = constants.%A.generic]
// CHECK:STDOUT:   %.loc7_14: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_15: type = converted %.loc7_14, constants.%empty_struct_type [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   %A: type = class_type @A, @A(constants.%empty_struct_type) [concrete = constants.%A.e9e]
// CHECK:STDOUT:   %a: type = alias_binding a, %A [concrete = constants.%A.e9e]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- alias_in_template.carbon = $alias_in_template
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.9a587c.1: type = pattern_type type [concrete]
// CHECK:STDOUT:   %T.patt.3a0592.1: %pattern_type.9a587c.1 = symbolic_binding_pattern T, 0, template [template]
// CHECK:STDOUT:   %T.67d: type = symbolic_binding T, 0, template [template]
// CHECK:STDOUT:   %Box.type: type = parameterized_class_name_type @Box [concrete]
// CHECK:STDOUT:   %Box.generic: %Box.type = struct_value () [concrete]
// CHECK:STDOUT:   %Box: type = class_type @Box, @Box(%T.67d) [template]
// CHECK:STDOUT:   %.068dad.1: type = type_of_inst <unexpected>.inst{{[0-9A-F]+}}.loc10_14 [template]
// CHECK:STDOUT:   %.9f9968.1: %.068dad.1 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc10_14 [template]
// CHECK:STDOUT:   %require_complete.7f714e.1: <witness> = require_complete_type %.068dad.1 [template]
// CHECK:STDOUT:   %.5d9db1.1: %.068dad.1 = splice_inst @Box.%.loc10_14.6 [template]
// CHECK:STDOUT:   %.5372ba.1: type = splice_inst @Box.%.loc11_10.3 [template]
// CHECK:STDOUT:   %require_complete.cb0614.1: <witness> = require_complete_type %.5372ba.1 [template]
// CHECK:STDOUT:   %Box.elem: type = unbound_element_type %Box, %.5372ba.1 [template]
// CHECK:STDOUT:   %struct_type.x: type = struct_type {.x: %.5372ba.1} [template]
// CHECK:STDOUT:   %complete_type.c9b: <witness> = complete_type_witness %struct_type.x [template]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %.068dad.2: type = type_of_inst <unexpected>.inst{{[0-9A-F]+}}.loc15_14 [template]
// CHECK:STDOUT:   %.9f9968.2: %.068dad.2 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc15_14 [template]
// CHECK:STDOUT:   %require_complete.7f714e.2: <witness> = require_complete_type %.068dad.2 [template]
// CHECK:STDOUT:   %.5d9db1.2: %.068dad.2 = splice_inst @F.%.loc15_14.6 [template]
// CHECK:STDOUT:   %.5372ba.2: type = splice_inst @F.%.loc16_17.3 [template]
// CHECK:STDOUT:   %require_complete.cb0614.2: <witness> = require_complete_type %.5372ba.2 [template]
// CHECK:STDOUT:   %pattern_type.fcb8f3.2: type = pattern_type %.5372ba.2 [template]
// CHECK:STDOUT:   %l.patt: %pattern_type.fcb8f3.2 = ref_binding_pattern l [template]
// CHECK:STDOUT:   %l.var_patt: %pattern_type.fcb8f3.2 = var_pattern %l.patt [template]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %tuple.type: type = tuple_type (<instruction>) [concrete]
// CHECK:STDOUT:   %.5d6: %.5372ba.2 = splice_inst @F.%tuple.elem0 [template]
// CHECK:STDOUT:   %SelfDestruct.type: type = fn_type @SelfDestruct [concrete]
// CHECK:STDOUT:   %SelfDestruct: %SelfDestruct.type = struct_value () [concrete]
// CHECK:STDOUT:   %.f90: type = type_of_inst @F.%.loc16_3.6 [template]
// CHECK:STDOUT:   %.6c5: %.f90 = splice_inst @F.%.loc16_3.6 [template]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %Box.decl: %Box.type = class_decl @Box [concrete = constants.%Box.generic] {
// CHECK:STDOUT:     %T.patt.loc9_21.1: %pattern_type.9a587c.1 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc9_21.2 (constants.%T.patt.3a0592.1)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc9_23.1: type = splice_block %.loc9_23.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc9_23.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc9_21.2: type = symbolic_binding T, 0, template [template = %T.loc9_21.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type = fn_decl @F [concrete = constants.%F] {
// CHECK:STDOUT:     %T.patt.loc14_16.1: %pattern_type.9a587c.1 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc14_16.2 (constants.%T.patt.3a0592.1)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc14_18.1: type = splice_block %.loc14_18.2 [concrete = type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %.loc14_18.2: type = type_literal type [concrete = type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc14_16.2: type = symbolic_binding T, 0, template [template = %T.loc14_16.1 (constants.%T.67d)]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic class @Box(%T.loc9_21.2: type) {
// CHECK:STDOUT:   %T.patt.loc9_21.2: %pattern_type.9a587c.1 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc9_21.2 (constants.%T.patt.3a0592.1)]
// CHECK:STDOUT:   %T.loc9_21.1: type = symbolic_binding T, 0, template [template = %T.loc9_21.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %.loc10_14.4: <instruction> = access_member_action %T.ref, ScopedLookup [template = %.loc10_14.4 (<unexpected>.inst{{[0-9A-F]+}}.loc10_14)]
// CHECK:STDOUT:   %.loc10_14.5: type = type_of_inst %.loc10_14.4 [template = %.loc10_14.5 (constants.%.068dad.1)]
// CHECK:STDOUT:   %require_complete.loc10: <witness> = require_complete_type %.loc10_14.5 [template = %require_complete.loc10 (constants.%require_complete.7f714e.1)]
// CHECK:STDOUT:   %.loc10_14.6: <instruction> = convert_to_category_action %.loc10_14.2, element2 [template]
// CHECK:STDOUT:   %.loc10_14.7: @Box.%.loc10_14.5 (%.068dad.1) = splice_inst %.loc10_14.6 [template = %.loc10_14.7 (constants.%.5d9db1.1)]
// CHECK:STDOUT:   %.loc11_10.3: <instruction> = convert_to_value_action %C.ref, type [template]
// CHECK:STDOUT:   %.loc11_10.4: type = splice_inst %.loc11_10.3 [template = %.loc11_10.4 (constants.%.5372ba.1)]
// CHECK:STDOUT:   %require_complete.loc11: <witness> = require_complete_type %.loc11_10.4 [template = %require_complete.loc11 (constants.%require_complete.cb0614.1)]
// CHECK:STDOUT:   %Box: type = class_type @Box, @Box(%T.loc9_21.1) [template = %Box (constants.%Box)]
// CHECK:STDOUT:   %Box.elem: type = unbound_element_type %Box, %.loc11_10.4 [template = %Box.elem (constants.%Box.elem)]
// CHECK:STDOUT:   %struct_type.x: type = struct_type {.x: @Box.%.loc11_10.4 (%.5372ba.1)} [template = %struct_type.x (constants.%struct_type.x)]
// CHECK:STDOUT:   %complete_type.loc12_1.2: <witness> = complete_type_witness %struct_type.x [template = %complete_type.loc12_1.2 (constants.%complete_type.c9b)]
// CHECK:STDOUT:
// CHECK:STDOUT:   class {
// CHECK:STDOUT:     %.loc10_13: type = specific_constant %T.loc9_21.2, @Box(constants.%T.67d) [template = constants.%T.67d]
// CHECK:STDOUT:     %T.ref: type = name_ref T, %.loc10_13 [template = constants.%T.67d]
// CHECK:STDOUT:     %.loc10_14.1: type = type_of_inst <unexpected>.inst{{[0-9A-F]+}}.loc10_14 [template = constants.%.068dad.1]
// CHECK:STDOUT:     %.loc10_14.2: %.068dad.1 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc10_14 [template = constants.%.9f9968.1]
// CHECK:STDOUT:     %.loc10_14.3: @Box.%.loc10_14.5 (%.068dad.1) = splice_inst %.loc10_14.6 [template = %.loc10_14.7 (constants.%.5d9db1.1)]
// CHECK:STDOUT:     %C: @Box.%.loc10_14.5 (%.068dad.1) = alias_binding C, %.loc10_14.3 [template = %.loc10_14.7 (constants.%.5d9db1.1)]
// CHECK:STDOUT:     %field_decl: @Box.%Box.elem (%Box.elem) = field_decl x, element0, %.loc11_10.2 in [concrete] {
// CHECK:STDOUT:       %.loc11_10.1: @Box.%.loc10_14.5 (%.068dad.1) = specific_constant %C, @Box(constants.%T.67d) [template = %.loc10_14.7 (constants.%.5d9db1.1)]
// CHECK:STDOUT:       %C.ref: @Box.%.loc10_14.5 (%.068dad.1) = name_ref C, %.loc11_10.1 [template = %.loc10_14.7 (constants.%.5d9db1.1)]
// CHECK:STDOUT:       %.loc11_10.2: type = splice_inst %.loc11_10.3 [template = %.loc11_10.4 (constants.%.5372ba.1)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %complete_type.loc12_1.1: <witness> = complete_type_witness constants.%struct_type.x [template = %complete_type.loc12_1.2 (constants.%complete_type.c9b)]
// CHECK:STDOUT:     complete_type_witness = %complete_type.loc12_1.1
// CHECK:STDOUT:
// CHECK:STDOUT:   !members:
// CHECK:STDOUT:     .Self = constants.%Box
// CHECK:STDOUT:     .T = <poisoned>
// CHECK:STDOUT:     .C = %C
// CHECK:STDOUT:     .x = %field_decl
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @F(%T.loc14_16.2: type) {
// CHECK:STDOUT:   %T.patt.loc14_16.2: %pattern_type.9a587c.1 = symbolic_binding_pattern T, 0, template [template = %T.patt.loc14_16.2 (constants.%T.patt.3a0592.1)]
// CHECK:STDOUT:   %T.loc14_16.1: type = symbolic_binding T, 0, template [template = %T.loc14_16.1 (constants.%T.67d)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %.loc15_14.4: <instruction> = access_member_action %T.ref, ScopedLookup [template = %.loc15_14.4 (<unexpected>.inst{{[0-9A-F]+}}.loc15_14)]
// CHECK:STDOUT:   %.loc15_14.5: type = type_of_inst %.loc15_14.4 [template = %.loc15_14.5 (constants.%.068dad.2)]
// CHECK:STDOUT:   %require_complete.loc15: <witness> = require_complete_type %.loc15_14.5 [template = %require_complete.loc15 (constants.%require_complete.7f714e.2)]
// CHECK:STDOUT:   %.loc15_14.6: <instruction> = convert_to_category_action %.loc15_14.2, element2 [template]
// CHECK:STDOUT:   %.loc15_14.7: @F.%.loc15_14.5 (%.068dad.2) = splice_inst %.loc15_14.6 [template = %.loc15_14.7 (constants.%.5d9db1.2)]
// CHECK:STDOUT:   %.loc16_17.3: <instruction> = convert_to_value_action %C.ref, type [template]
// CHECK:STDOUT:   %.loc16_17.4: type = splice_inst %.loc16_17.3 [template = %.loc16_17.4 (constants.%.5372ba.2)]
// CHECK:STDOUT:   %require_complete.loc16: <witness> = require_complete_type %.loc16_17.4 [template = %require_complete.loc16 (constants.%require_complete.cb0614.2)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %.loc16_17.4 [template = %pattern_type (constants.%pattern_type.fcb8f3.2)]
// CHECK:STDOUT:   %l.patt.loc16_15.2: @F.%pattern_type (%pattern_type.fcb8f3.2) = ref_binding_pattern l [template = %l.patt.loc16_15.2 (constants.%l.patt)]
// CHECK:STDOUT:   %l.var_patt.loc16_3.2: @F.%pattern_type (%pattern_type.fcb8f3.2) = var_pattern %l.patt.loc16_15.2 [template = %l.var_patt.loc16_3.2 (constants.%l.var_patt)]
// CHECK:STDOUT:   %.loc16_3.4: %tuple.type = initialize_action %.loc16_22, %.loc16_17.4, %l.var, none, false [template]
// CHECK:STDOUT:   %tuple.elem0: <instruction> = tuple_access %.loc16_3.4, element0 [template]
// CHECK:STDOUT:   %.loc16_3.5: @F.%.loc16_17.4 (%.5372ba.2) = splice_inst %tuple.elem0 [template = %.loc16_3.5 (constants.%.5d6)]
// CHECK:STDOUT:   %.loc16_3.6: <instruction> = call_action (constants.%SelfDestruct, %l.var), true [template]
// CHECK:STDOUT:   %.loc16_3.7: type = type_of_inst %.loc16_3.6 [template = %.loc16_3.7 (constants.%.f90)]
// CHECK:STDOUT:   %.loc16_3.8: @F.%.loc16_3.7 (%.f90) = splice_inst %.loc16_3.6 [template = %.loc16_3.8 (constants.%.6c5)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %.loc15_13: type = specific_constant %T.loc14_16.2, @F(constants.%T.67d) [template = constants.%T.67d]
// CHECK:STDOUT:     %T.ref: type = name_ref T, %.loc15_13 [template = constants.%T.67d]
// CHECK:STDOUT:     %.loc15_14.1: type = type_of_inst <unexpected>.inst{{[0-9A-F]+}}.loc15_14 [template = constants.%.068dad.2]
// CHECK:STDOUT:     %.loc15_14.2: %.068dad.2 = splice_inst <unexpected>.inst{{[0-9A-F]+}}.loc15_14 [template = constants.%.9f9968.2]
// CHECK:STDOUT:     %.loc15_14.3: @F.%.loc15_14.5 (%.068dad.2) = splice_inst %.loc15_14.6 [template = %.loc15_14.7 (constants.%.5d9db1.2)]
// CHECK:STDOUT:     %C: @F.%.loc15_14.5 (%.068dad.2) = alias_binding C, %.loc15_14.3 [template = %.loc15_14.7 (constants.%.5d9db1.2)]
// CHECK:STDOUT:     %l.var: ref @F.%.loc16_17.4 (%.5372ba.2) = var_storage %l.var_patt.loc16_3.1
// CHECK:STDOUT:     %.loc16_22: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc16_3.1: @F.%.loc16_17.4 (%.5372ba.2) = splice_inst %tuple.elem0 [template = %.loc16_3.5 (constants.%.5d6)]
// CHECK:STDOUT:     assign %l.var, %.loc16_3.1
// CHECK:STDOUT:     %.loc16_17.1: type = splice_block %.loc16_17.2 [template = %.loc16_17.4 (constants.%.5372ba.2)] {
// CHECK:STDOUT:       %C.ref: @F.%.loc15_14.5 (%.068dad.2) = name_ref C, %C [template = %.loc15_14.7 (constants.%.5d9db1.2)]
// CHECK:STDOUT:       %.loc16_17.2: type = splice_inst %.loc16_17.3 [template = %.loc16_17.4 (constants.%.5372ba.2)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %l: ref @F.%.loc16_17.4 (%.5372ba.2) = wrapper_binding l, %l.var
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %l.patt.loc16_15.1: @F.%pattern_type (%pattern_type.fcb8f3.2) = ref_binding_pattern l [template = %l.patt.loc16_15.2 (constants.%l.patt)]
// CHECK:STDOUT:       %l.var_patt.loc16_3.1: @F.%pattern_type (%pattern_type.fcb8f3.2) = var_pattern %l.patt.loc16_15.1 [template = %l.var_patt.loc16_3.2 (constants.%l.var_patt)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %.loc16_3.2: type = type_of_inst %.loc16_3.6 [template = %.loc16_3.7 (constants.%.f90)]
// CHECK:STDOUT:     %.loc16_3.3: @F.%.loc16_3.7 (%.f90) = splice_inst %.loc16_3.6 [template = %.loc16_3.8 (constants.%.6c5)]
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Box(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc9_21.2 => constants.%T.patt.3a0592.1
// CHECK:STDOUT:   %T.loc9_21.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @F(constants.%T.67d) {
// CHECK:STDOUT:   %T.patt.loc14_16.2 => constants.%T.patt.3a0592.1
// CHECK:STDOUT:   %T.loc14_16.1 => constants.%T.67d
// CHECK:STDOUT: }
// CHECK:STDOUT:
