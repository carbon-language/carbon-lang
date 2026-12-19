// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
// TODO: Add ranges and switch to "--dump-sem-ir-ranges=only".
// EXTRA-ARGS: --dump-sem-ir-ranges=if-present
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/namespace/fail_not_top_level.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/namespace/fail_not_top_level.carbon

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   namespace N;
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: `namespace` declaration not at top level
  // CHECK:STDERR:        ·            ┃        [NamespaceDeclNotAtTopLevel]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  namespace N;
  fn N.F() {}
}

class C {
  // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │ class C {
  // CHECK:STDERR:        ·       ┬
  // CHECK:STDERR:        ·       ╰──┤ appears in this definition [NamespaceEnclosingScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   namespace N;
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: `namespace` declaration not at top level
  // CHECK:STDERR:        ·            ┃        [NamespaceDeclNotAtTopLevel]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  namespace N;
  fn N.F() {}
}

interface I {
  // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │ interface I {
  // CHECK:STDERR:        ·           ┬
  // CHECK:STDERR:        ·           ╰──┤ appears in this definition [NamespaceEnclosingScope]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   namespace N;
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: `namespace` declaration not at top level
  // CHECK:STDERR:        ·            ┃        [NamespaceDeclNotAtTopLevel]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  namespace N;
  fn N.I() {}
}

fn G() {
  if (true) {
    namespace N;
  }
}

class D {}

// The declaration is written at file scope, so the `namespace` diagnostic gets
// no enclosing-scope label.
namespace D.N;

// CHECK:STDOUT: --- fail_not_top_level.carbon = $fail_not_top_level
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %F.type.eb3: type = fn_type @F.loc15 [concrete]
// CHECK:STDOUT:   %F.708: %F.type.eb3 = struct_value () [concrete]
// CHECK:STDOUT:   %F.type.23e: type = fn_type @F.loc24 [concrete]
// CHECK:STDOUT:   %F.7e0: %F.type.23e = struct_value () [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %F.type.4e3: type = fn_type @F.loc40 [concrete]
// CHECK:STDOUT:   %F.57d: %F.type.4e3 = struct_value () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %I.type.c49: type = facet_type <@I.loc43> [concrete]
// CHECK:STDOUT:   %Self: %I.type.c49 = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.type.9a4: type = fn_type @I.loc56, @I.WithSelf(%Self) [symbolic]
// CHECK:STDOUT:   %I: %I.type.9a4 = struct_value () [symbolic]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:     .C = %C.decl
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %F.decl: %F.type.eb3 = fn_decl @F.loc15 [concrete = constants.%F.708] {} {}
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   %I.decl: type = interface_decl @I.loc43 [concrete = constants.%I.type.c49] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I.loc43 {
// CHECK:STDOUT:   %Self: %I.type.c49 = symbolic_binding Self, 0 [symbolic = constants.%Self]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I.loc43 [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.decl: @I.WithSelf.%I.type (%I.type.9a4) = fn_decl @I.loc56 [symbolic = @I.WithSelf.%I (constants.%I)] {} {}
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   .N = @I.WithSelf.%N
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @C {
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type.4e3 = fn_decl @F.loc40 [concrete = constants.%F.57d] {} {}
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT:   .N = %N
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc15() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type.23e = fn_decl @F.loc24 [concrete = constants.%F.7e0] {} {}
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc24() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc40() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.loc56(@I.loc43.%Self: %I.type.c49) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self
// CHECK:STDOUT:   %I.type => constants.%I.type.9a4
// CHECK:STDOUT:   %I => constants.%I
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.loc56(constants.%Self) {}
// CHECK:STDOUT:
