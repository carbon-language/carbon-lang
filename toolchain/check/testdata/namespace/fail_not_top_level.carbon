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
  // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │ fn F() {
  // CHECK:STDERR:        ·    ┬
  // CHECK:STDERR:        ·    ╰──┤ appears in this definition [EnclosingScope]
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

class C {
  // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │ class C {
  // CHECK:STDERR:        ·       ┬
  // CHECK:STDERR:        ·       ╰──┤ appears in this definition [EnclosingScope]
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
  // CHECK:STDERR:        ·           ╰──┤ appears in this definition [EnclosingScope]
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
    // CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+11]]:5
    // CHECK:STDERR:        │ fn G() {
    // CHECK:STDERR:        ·    ┬
    // CHECK:STDERR:        ·    ╰──┤ appears in this definition [EnclosingScope]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR: ->     │     namespace N;
    // CHECK:STDERR:        ·     ━━━━━━┳━━━━━
    // CHECK:STDERR:        ·           ┗━━┫ error: `namespace` declaration not at top level
    // CHECK:STDERR:        ·              ┃        [NamespaceDeclNotAtTopLevel]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    namespace N;
  }
}

class D {}

// The declaration is written at file scope, so the `namespace` diagnostic gets
// no enclosing-scope label.
// CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+19]]:13
// CHECK:STDERR:        │ class D {}
// CHECK:STDERR:        ·       ┬
// CHECK:STDERR:        ·       ╰──┤ no declaration of `N` in this scope [QualifiedDeclScopeEntity]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ namespace D.N;
// CHECK:STDERR:        ·             ┳
// CHECK:STDERR:        ·             ┗━━┫ error: out-of-line declaration requires a declaration in scoped
// CHECK:STDERR:        ·                ┃        entity
// CHECK:STDERR:        ·                ┃        [QualifiedDeclOutsideScopeEntity]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR:        ╭─┤ fail_not_top_level.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ namespace D.N;
// CHECK:STDERR:        · ━━━━━━━┳━━━━━━
// CHECK:STDERR:        ·        ┗━━┫ error: `namespace` declaration not at top level
// CHECK:STDERR:        ·           ┃        [NamespaceDeclNotAtTopLevel]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
namespace D.N;

// CHECK:STDOUT: --- fail_not_top_level.carbon = $fail_not_top_level
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %F.type.eb3: type = fn_type @F.loc15 [concrete]
// CHECK:STDOUT:   %F.708: %F.type.eb3 = struct_value () [concrete]
// CHECK:STDOUT:   %F.type.23e: type = fn_type @F.loc28 [concrete]
// CHECK:STDOUT:   %F.7e0: %F.type.23e = struct_value () [concrete]
// CHECK:STDOUT:   %C: type = class_type @C [concrete]
// CHECK:STDOUT:   %F.type.4e3: type = fn_type @F.loc44 [concrete]
// CHECK:STDOUT:   %F.57d: %F.type.4e3 = struct_value () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %I.type.c49: type = facet_type <@I.loc47> [concrete]
// CHECK:STDOUT:   %Self: %I.type.c49 = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %I.type.9a4: type = fn_type @I.loc60, @I.WithSelf(%Self) [symbolic]
// CHECK:STDOUT:   %I: %I.type.9a4 = struct_value () [symbolic]
// CHECK:STDOUT:   %G.type: type = fn_type @G [concrete]
// CHECK:STDOUT:   %G: %G.type = struct_value () [concrete]
// CHECK:STDOUT:   %true: bool = bool_literal true [concrete]
// CHECK:STDOUT:   %D: type = class_type @D [concrete]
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
// CHECK:STDOUT:     .G = %G.decl
// CHECK:STDOUT:     .D = %D.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %F.decl: %F.type.eb3 = fn_decl @F.loc15 [concrete = constants.%F.708] {} {}
// CHECK:STDOUT:   %C.decl: type = class_decl @C [concrete = constants.%C] {} {}
// CHECK:STDOUT:   %I.decl: type = interface_decl @I.loc47 [concrete = constants.%I.type.c49] {} {}
// CHECK:STDOUT:   %G.decl: %G.type = fn_decl @G [concrete = constants.%G] {} {}
// CHECK:STDOUT:   %D.decl: type = class_decl @D [concrete = constants.%D] {} {}
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @I.loc47 {
// CHECK:STDOUT:   %Self: %I.type.c49 = symbolic_binding Self, 0 [symbolic = constants.%Self]
// CHECK:STDOUT:   %I.WithSelf.decl = interface_with_self_decl @I.loc47 [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !with Self:
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .I = %I.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %I.decl: @I.WithSelf.%I.type (%I.type.9a4) = fn_decl @I.loc60 [symbolic = @I.WithSelf.%I (constants.%I)] {} {}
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
// CHECK:STDOUT:   %F.decl: %F.type.4e3 = fn_decl @F.loc44 [concrete = constants.%F.57d] {} {}
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%C
// CHECK:STDOUT:   .N = %N
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @D {
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness constants.%empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = constants.%D
// CHECK:STDOUT:   .N = file.%N
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc15() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .F = %F.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.decl: %F.type.23e = fn_decl @F.loc28 [concrete = constants.%F.7e0] {} {}
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc28() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @F.loc44() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @I.loc60(@I.loc47.%Self: %I.type.c49) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:
// CHECK:STDOUT:   fn() {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %true: bool = bool_literal true [concrete = constants.%true]
// CHECK:STDOUT:   if %true br !if.then else br !if.else
// CHECK:STDOUT:
// CHECK:STDOUT: !if.then:
// CHECK:STDOUT:   %N: <namespace> = namespace [concrete] {}
// CHECK:STDOUT:   br !if.else
// CHECK:STDOUT:
// CHECK:STDOUT: !if.else:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.WithSelf(constants.%Self) {
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %Self => constants.%Self
// CHECK:STDOUT:   %I.type => constants.%I.type.9a4
// CHECK:STDOUT:   %I => constants.%I
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @I.loc60(constants.%Self) {}
// CHECK:STDOUT:
