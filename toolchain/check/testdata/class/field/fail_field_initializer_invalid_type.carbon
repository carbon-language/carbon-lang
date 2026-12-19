// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/field/fail_field_initializer_invalid_type.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/field/fail_field_initializer_invalid_type.carbon

// --- fail_incomplete.carbon
library "[[@TEST_NAME]]";

//@dump-sem-ir-begin
class C {
  // CHECK:STDERR:        ╭─┤ fail_incomplete.carbon:[[@LINE+13]]:10
  // CHECK:STDERR:        │ class C {
  // CHECK:STDERR:        · ────┬────
  // CHECK:STDERR:        ·     ╰──┤ class is incomplete within its definition
  // CHECK:STDERR:        ·        │ [ClassIncompleteWithinDefinition]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var c: C = {};
  // CHECK:STDERR:        ·          ┳
  // CHECK:STDERR:        ·          ┗━━┫ error: binding pattern has incomplete type `C` in name binding
  // CHECK:STDERR:        ·             ┃        declaration
  // CHECK:STDERR:        ·             ┃        [IncompleteTypeInBindingDecl]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var c: C = {};
}
//@dump-sem-ir-end

var unused x: C = {};

// --- fail_abstract.carbon
library "[[@TEST_NAME]]";

abstract class B {}
class C {
  // CHECK:STDERR:        ╭─┤ fail_abstract.carbon:[[@LINE+11]]:10
  // CHECK:STDERR:        │ abstract class B {}
  // CHECK:STDERR:        · ─────────┬────────
  // CHECK:STDERR:        ·          ╰──┤ class was declared abstract here [ClassAbstractHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var b: B = {};
  // CHECK:STDERR:        ·          ┳
  // CHECK:STDERR:        ·          ┗━━┫ error: binding pattern has abstract type `B` in `var` pattern
  // CHECK:STDERR:        ·             ┃        [AbstractTypeInVarPattern]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var b: B = {};
}

var unused x: C = {};

// --- fail_name_not_found.carbon
library "[[@TEST_NAME]]";

class C {
  // CHECK:STDERR:        ╭─┤ fail_name_not_found.carbon:[[@LINE+6]]:10
  // CHECK:STDERR: ->     │   var c: Undeclared = {};
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: name `Undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var c: Undeclared = {};
}

var unused x: C = {};

// --- fail_name_not_found_in_generic.carbon
library "[[@TEST_NAME]]";

class C(T: type) {
  // CHECK:STDERR:        ╭─┤ fail_name_not_found_in_generic.carbon:[[@LINE+6]]:10
  // CHECK:STDERR: ->     │   var c: Undeclared = {};
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: name `Undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var c: Undeclared = {};
}

var unused x: C(()) = {};

// --- fail_import_api.carbon
library "[[@TEST_NAME]]";

class C {
  // CHECK:STDERR:        ╭─┤ fail_import_api.carbon:[[@LINE+6]]:10
  // CHECK:STDERR: ->     │   var c: Undeclared = {};
  // CHECK:STDERR:        ·          ━━━━━┳━━━━
  // CHECK:STDERR:        ·               ┗━━┫ error: name `Undeclared` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var c: Undeclared = {};
}

// --- import_use.carbon
library "[[@TEST_NAME]]";

import library "import_api";

var unused x: C = {};

// CHECK:STDOUT: --- fail_incomplete.carbon = $fail_incomplete
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %field_decl: <error> = field_decl c, element0, initializer = inst(ErrorInst), %C.ref in [concrete] {
// CHECK:STDOUT:     %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc18: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness <error> [concrete = <error>]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT:   .C = <poisoned>
// CHECK:STDOUT:   .c = %field_decl
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
