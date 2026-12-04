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

// --- alias_to_constant_address.carbon
library "[[@TEST_NAME]]";

var a: () = ();
//@dump-sem-ir-begin
alias b = &a;
//@dump-sem-ir-end

// --- fail_control_flow.carbon

library "[[@TEST_NAME]]";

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
// CHECK:STDERR:        ·     ┬
// CHECK:STDERR:        ·     ╰──┤ name is previously declared here [NameDeclPrevious]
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

// --- fail_use_not_constant.carbon

library "[[@TEST_NAME]]";

fn Make() -> ();
// CHECK:STDERR:        ╭─┤ fail_use_not_constant.carbon:[[@LINE+7]]:11
// CHECK:STDERR: ->     │ alias T = Make();
// CHECK:STDERR:        ·           ━━━┳━━
// CHECK:STDERR:        ·              ┗━━┫ error: alias refers to a runtime value
// CHECK:STDERR:        ·                 ┃        [AliasRequiresConstantValue]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias T = Make();

fn F() { T; }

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

// --- fail_self_reference.carbon
library "[[@TEST_NAME]]";

// CHECK:STDERR:        ╭─┤ fail_self_reference.carbon:[[@LINE+13]]:11
// CHECK:STDERR: ->     │ alias A = A;
// CHECK:STDERR:        ·           ┳
// CHECK:STDERR:        ·           ┗━━┫ error: name `A` not found [NameNotFound]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_self_reference.carbon:[[@LINE+7]]:11
// CHECK:STDERR: ->     │ alias A = A;
// CHECK:STDERR:        ·       ┬   ┳
// CHECK:STDERR:        ·       │   ┗━━┫ error: name `A` used before it was declared [NameUseBeforeDecl]
// CHECK:STDERR:        ·       ╰────────┤ declared here [NameUseBeforeDeclNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
alias A = A;

// --- fail_shadowed_name.carbon
library "[[@TEST_NAME]]";

class A {}

class B {
  // CHECK:STDERR:        ╭─┤ fail_shadowed_name.carbon:[[@LINE+7]]:13
  // CHECK:STDERR: ->     │   alias A = A;
  // CHECK:STDERR:        ·         ┬   ┳
  // CHECK:STDERR:        ·         │   ┗━━┫ error: name `A` used before it was declared [NameUseBeforeDecl]
  // CHECK:STDERR:        ·         ╰────────┤ declared here [NameUseBeforeDeclNote]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  alias A = A;
}

// CHECK:STDOUT: --- alias.carbon = $alias
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %c.decl: type = alias_decl @c [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @c = %C.ref in {
// CHECK:STDOUT:   %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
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
// CHECK:STDOUT:   %a.decl: type = alias_decl @a [concrete = constants.%C]
// CHECK:STDOUT:   %b.decl: type = alias_decl @b [concrete = constants.%C]
// CHECK:STDOUT:   %c.decl: type = alias_decl @c [concrete = constants.%C]
// CHECK:STDOUT:   %c.ref: type = name_ref c, %c.decl [concrete = constants.%C]
// CHECK:STDOUT:   %d: %C = wrapper_binding d, @__global_init.%.loc10_13.6
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %d.patt: %pattern_type = value_binding_pattern d [concrete = constants.%d.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @a = %C.ref in {
// CHECK:STDOUT:   %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @b = %a.ref in {
// CHECK:STDOUT:   %a.ref: type = name_ref a, file.%a.decl [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @c = %b.ref in {
// CHECK:STDOUT:   %b.ref: type = name_ref b, file.%b.decl [concrete = constants.%C]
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
// CHECK:STDOUT:   %a.decl: type = alias_decl @a [concrete = constants.%A.e9e]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @a = %A in {
// CHECK:STDOUT:   %A.ref: %A.type = name_ref A, file.%A.decl [concrete = constants.%A.generic]
// CHECK:STDOUT:   %.loc7_14: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_15: type = converted %.loc7_14, constants.%empty_struct_type [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   %A: type = class_type @A, @A(constants.%empty_struct_type) [concrete = constants.%A.e9e]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- alias_to_constant_address.carbon = $alias_to_constant_address
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %ptr: type = ptr_type %empty_tuple.type [concrete]
// CHECK:STDOUT:   %addr: %ptr = addr_of file.%a.var [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %b.decl: %ptr = alias_decl @b [concrete = constants.%addr]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @b = %addr in {
// CHECK:STDOUT:   %a.ref: ref %empty_tuple.type = name_ref a, file.%a [concrete = file.%a.var]
// CHECK:STDOUT:   %addr: %ptr = addr_of %a.ref [concrete = constants.%addr]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
