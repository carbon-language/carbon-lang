// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/none.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/alias/in_namespace.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/alias/in_namespace.carbon

// --- in_namespace.carbon

library "[[@TEST_NAME]]";

class C { var v: (); }

//@dump-sem-ir-begin
namespace NS;
alias NS.a = C;
//@dump-sem-ir-end

let b: NS.a = {.v = ()};

fn F() -> NS.a {
  return {.v = ()};
}

// --- fail_local_in_namespace.carbon

library "[[@TEST_NAME]]";

namespace NS;

fn F() -> {} {
  // CHECK:STDERR:        ╭─┤ fail_local_in_namespace.carbon:[[@LINE+6]]:9
  // CHECK:STDERR: ->     │   alias NS.a = {};
  // CHECK:STDERR:        ·         ━┳
  // CHECK:STDERR:        ·          ┗━━┫ error: name `NS` not found [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  alias NS.a = {};
  // CHECK:STDERR:        ╭─┤ fail_local_in_namespace.carbon:[[@LINE+7]]:10
  // CHECK:STDERR: ->     │   return NS.a;
  // CHECK:STDERR:        ·          ━━┳━
  // CHECK:STDERR:        ·            ┗━━┫ error: member name `a` not found in `NS`
  // CHECK:STDERR:        ·               ┃        [MemberNameNotFoundInInstScope]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return NS.a;
}

// CHECK:STDOUT: --- in_namespace.carbon = $in_namespace
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %NS: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .C = <poisoned>
// CHECK:STDOUT:     .a = %a.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a.decl: type = alias_decl @a [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: alias @a = %C.ref in {
// CHECK:STDOUT:   %C.ref: type = name_ref C, file.%C.decl [concrete = constants.%C]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
