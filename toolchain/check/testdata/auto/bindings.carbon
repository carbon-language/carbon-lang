// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/auto/bindings.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/auto/bindings.carbon

// --- var.carbon
library "[[@TEST_NAME]]";

class A {}
impl A as Core.Copy {
    fn Op(self) -> Self { return self; }
}

fn F() -> bool { return true; }
fn G() {
//@dump-sem-ir-begin
    var x: auto = F();
    var y: auto = {} as A;
    var z: auto = 20;
    var unused w: auto = (x, y, z);
//@dump-sem-ir-end
}

// --- let.carbon
library "[[@TEST_NAME]]";

class A {}
fn F() -> bool { return true; }
fn G() {
//@dump-sem-ir-begin
    let x: auto = F();
    let y: auto = {} as A;
    let z: auto = 20;
    let unused w: auto = (x, y, z);
//@dump-sem-ir-end
}

// --- fail_todo_tuple.carbon
library "[[@TEST_NAME]]";

fn F() {
    // CHECK:STDERR:        ╭─┤ fail_todo_tuple.carbon:[[@LINE+7]]:20
    // CHECK:STDERR: ->     │     let unused x: (auto, auto) = (86, false);
    // CHECK:STDERR:        ·                    ━━┳━
    // CHECK:STDERR:        ·                      ┗━━┫ error: semantics TODO: `HandleAutoTypeLiteral`
    // CHECK:STDERR:        ·                         ┃        [SemanticsTodo]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let unused x: (auto, auto) = (86, false);
    var unused y: (auto, auto) = ({}, "str");
}

// --- tuple_pattern_let.carbon
library "[[@TEST_NAME]]";

fn F() -> ((), {}, bool) { return ((), {}, true); }
fn G() {
//@dump-sem-ir-begin
    let (unused a1: auto, unused b1: auto) = ({}, ());
    let (unused a2: auto, unused b2: i32, unused c2: auto) = (false, 20, "");
    let (unused a3: auto, unused b3: auto, unused c3: auto) = F();
    let (unused a4: auto, unused b4: auto, unused c4: bool) = F();
//@dump-sem-ir-end
}

// --- tuple_pattern_var.carbon
library "[[@TEST_NAME]]";

fn F() -> ((), {}, bool) { return ((), {}, true); }
fn G() {
//@dump-sem-ir-begin
    var (unused a1: auto, unused b1: auto) = ({}, ());
    var (unused a2: auto, unused b2: i32, unused c2: auto) = (false, 20, {});
    var (unused a3: auto, unused b3: auto, unused c3: auto) = F();
    var (unused a4: auto, unused b4: auto, unused c4: bool) = F();
//@dump-sem-ir-end
}

// --- nested_tuple_pattern_let.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, bool, ({}, i32, ())) { return ({}, false, ({}, 26, ())); }
fn G() {
//@dump-sem-ir-begin
    let (unused a1: auto, (unused b1: auto, unused c1: auto)) = ({}, ((), {}));
    let (unused a2: auto, (unused b2: auto, unused c2: bool)) = ({}, ({}, false));
    let (unused a3: auto, unused b3: auto, (unused c3: auto, unused d3: auto, unused e3: auto)) = F();
    let (unused a4: {}, unused b4: bool, (unused c4: auto, unused d4: i32, unused e4: auto)) = F();
//@dump-sem-ir-end
}

// --- nested_tuple_pattern_var.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, bool, ({}, i32, ())) { return ({}, false, ({}, 26, ())); }
fn G() {
//@dump-sem-ir-begin
    var (unused a1: auto, (unused b1: auto, unused c1: auto)) = ({}, ((), {}));
    var (unused a2: auto, (unused b2: auto, unused c2: bool)) = ({}, ({}, false));
    var (unused a3: auto, unused b3: auto, (unused c3: auto, unused d3: auto, unused e3: auto)) = F();
    var (unused a4: {}, unused b4: bool, (unused c4: auto, unused d4: i32, unused e4: auto)) = F();
//@dump-sem-ir-end
}

// --- fail_tuple_pattern_size_mismatch.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, bool, ()) { return ({}, true, ()); }
fn G() {
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_size_mismatch.carbon:[[@LINE+7]]:9
    // CHECK:STDERR: ->     │     let (unused a1: auto, unused b1: auto) = ((), (), ());
    // CHECK:STDERR:        ·         ━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·            ┗━━┫ error: tuple pattern expects 2 elements, but tuple literal has 3
    // CHECK:STDERR:        ·               ┃        [TuplePatternSizeDoesntMatchLiteral]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a1: auto, unused b1: auto) = ((), (), ());
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_size_mismatch.carbon:[[@LINE+9]]:46
    // CHECK:STDERR: ->     │     let (unused a2: auto, unused b2: auto) = F();
    // CHECK:STDERR:        ·                                              ┳━━
    // CHECK:STDERR:        ·                                              ┗━━┫ error: cannot initialize tuple
    // CHECK:STDERR:        ·                                                 ┃        of 2 elements from
    // CHECK:STDERR:        ·                                                 ┃        tuple with 3 elements
    // CHECK:STDERR:        ·                                                 ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a2: auto, unused b2: auto) = F();
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_size_mismatch.carbon:[[@LINE+7]]:5
    // CHECK:STDERR: ->     │     var (unused a3: auto, unused b3: auto) = ((), (), ());
    // CHECK:STDERR:        ·     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·     ┗━━┫ error: cannot initialize tuple of 2 elements from tuple with 3 elements
    // CHECK:STDERR:        ·        ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a3: auto, unused b3: auto) = ((), (), ());
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_size_mismatch.carbon:[[@LINE+7]]:5
    // CHECK:STDERR: ->     │     var (unused a4: auto, unused b4: auto) = F();
    // CHECK:STDERR:        ·     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·     ┗━━┫ error: cannot initialize tuple of 2 elements from tuple with 3 elements
    // CHECK:STDERR:        ·        ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a4: auto, unused b4: auto) = F();
}

// --- fail_tuple_pattern_type_mismatch.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, bool) { return ({}, true); }
fn G() {
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_type_mismatch.carbon:[[@LINE+10]]:50
    // CHECK:STDERR: ->     │     let (unused a1: auto, unused b1: i32) = ({}, false);
    // CHECK:STDERR:        ·                                                  ┳━━━━
    // CHECK:STDERR:        ·                                                  ┗━━┫ error: cannot implicitly
    // CHECK:STDERR:        ·                                                     ┃        convert expression
    // CHECK:STDERR:        ·                                                     ┃        of type `bool` to
    // CHECK:STDERR:        ·                                                     ┃        `i32`
    // CHECK:STDERR:        ·                                                     ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a1: auto, unused b1: i32) = ({}, false);
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_type_mismatch.carbon:[[@LINE+9]]:45
    // CHECK:STDERR: ->     │     let (unused a2: auto, unused b2: i32) = F();
    // CHECK:STDERR:        ·                                             ┳━━
    // CHECK:STDERR:        ·                                             ┗━━┫ error: cannot implicitly
    // CHECK:STDERR:        ·                                                ┃        convert expression of
    // CHECK:STDERR:        ·                                                ┃        type `bool` to `i32`
    // CHECK:STDERR:        ·                                                ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a2: auto, unused b2: i32) = F();
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_type_mismatch.carbon:[[@LINE+9]]:45
    // CHECK:STDERR: ->     │     var (unused a3: auto, unused b3: i32) = ({}, false);
    // CHECK:STDERR:        ·                                             ┳━━━━━━━━━━
    // CHECK:STDERR:        ·                                             ┗━━┫ error: cannot implicitly
    // CHECK:STDERR:        ·                                                ┃        convert expression of
    // CHECK:STDERR:        ·                                                ┃        type `bool` to `i32`
    // CHECK:STDERR:        ·                                                ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a3: auto, unused b3: i32) = ({}, false);
    // CHECK:STDERR:        ╭─┤ fail_tuple_pattern_type_mismatch.carbon:[[@LINE+9]]:45
    // CHECK:STDERR: ->     │     var (unused a4: auto, unused b4: i32) = F();
    // CHECK:STDERR:        ·                                             ┳━━
    // CHECK:STDERR:        ·                                             ┗━━┫ error: cannot implicitly
    // CHECK:STDERR:        ·                                                ┃        convert expression of
    // CHECK:STDERR:        ·                                                ┃        type `bool` to `i32`
    // CHECK:STDERR:        ·                                                ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a4: auto, unused b4: i32) = F();
}

// --- fail_nested_tuple_pattern_size_mismatch.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, (bool, {})) { return ({}, (true, {})); }
fn G() {
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_size_mismatch.carbon:[[@LINE+8]]:27
    // CHECK:STDERR: ->     │ ...(unused a1: auto, (unused b1: auto, unused c1: auto, unused d1: auto)) = (...
    // CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·                      ┗━━┫ error: tuple pattern expects 3 elements, but tuple
    // CHECK:STDERR:        ·                         ┃        literal has 2
    // CHECK:STDERR:        ·                         ┃        [TuplePatternSizeDoesntMatchLiteral]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a1: auto, (unused b1: auto, unused c1: auto, unused d1: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_size_mismatch.carbon:[[@LINE+8]]:82
    // CHECK:STDERR: ->     │ ...used a2: auto, (unused b2: auto, unused c2: auto, unused d2: auto)) = F();
    // CHECK:STDERR:        ·                                                                          ━┳━
    // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
    // CHECK:STDERR:        · ┃ error: cannot initialize tuple of 3 elements from tuple with 2 elements
    // CHECK:STDERR:        · ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a2: auto, (unused b2: auto, unused c2: auto, unused d2: auto)) = F();
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_size_mismatch.carbon:[[@LINE+7]]:5
    // CHECK:STDERR: ->     │     var (unused a3: auto, (unused b3: auto, unused c3: auto, unused d3: au...
    // CHECK:STDERR:        ·     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·     ┗━━┫ error: cannot initialize tuple of 3 elements from tuple with 2 elements
    // CHECK:STDERR:        ·        ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a3: auto, (unused b3: auto, unused c3: auto, unused d3: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_size_mismatch.carbon:[[@LINE+7]]:5
    // CHECK:STDERR: ->     │     var (unused a4: auto, (unused b4: auto, unused c4: auto, unused d4: au...
    // CHECK:STDERR:        ·     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·     ┗━━┫ error: cannot initialize tuple of 3 elements from tuple with 2 elements
    // CHECK:STDERR:        ·        ┃        [TupleInitElementCountMismatch]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a4: auto, (unused b4: auto, unused c4: auto, unused d4: auto)) = F();
}

// --- fail_nested_tuple_pattern_type_mismatch.carbon
library "[[@TEST_NAME]]";

fn F() -> ({}, (bool, {})) { return ({}, (true, {})); }
fn G() {
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_type_mismatch.carbon:[[@LINE+8]]:70
    // CHECK:STDERR: ->     │     let (unused a1: auto, (unused b1: i32, unused c1: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ·                                                                      ━┳
    // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
    // CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `{}` to `i32`
    // CHECK:STDERR:        · ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a1: auto, (unused b1: i32, unused c1: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_type_mismatch.carbon:[[@LINE+8]]:64
    // CHECK:STDERR: ->     │     let (unused a2: auto, (unused b2: i32, unused c2: auto)) = F();
    // CHECK:STDERR:        ·                                                                ━┳━
    // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
    // CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `bool` to `i32`
    // CHECK:STDERR:        · ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    let (unused a2: auto, (unused b2: i32, unused c2: auto)) = F();
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_type_mismatch.carbon:[[@LINE+8]]:69
    // CHECK:STDERR: ->     │     var (unused a3: auto, (unused b3: i32, unused c3: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ·                                                                     ━━━━┳━━━
    // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
    // CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `{}` to `i32`
    // CHECK:STDERR:        · ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a3: auto, (unused b3: i32, unused c3: auto)) = ((), ({}, ()));
    // CHECK:STDERR:        ╭─┤ fail_nested_tuple_pattern_type_mismatch.carbon:[[@LINE+8]]:64
    // CHECK:STDERR: ->     │     var (unused a4: auto, (unused b4: i32, unused c4: auto)) = F();
    // CHECK:STDERR:        ·                                                                ━┳━
    // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
    // CHECK:STDERR:        · ┃ error: cannot implicitly convert expression of type `bool` to `i32`
    // CHECK:STDERR:        · ┃        [ConversionFailure]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var (unused a4: auto, (unused b4: i32, unused c4: auto)) = F();
}

// --- fail_uninitialized_var.carbon
library "[[@TEST_NAME]]";

fn F() {
    // CHECK:STDERR:        ╭─┤ fail_uninitialized_var.carbon:[[@LINE+8]]:5
    // CHECK:STDERR: ->     │     var unused x: auto;
    // CHECK:STDERR:        ·     ┳━━━━━━━━━━━━━━━━━━
    // CHECK:STDERR:        ·     ┗━━┫ error: expected `=`; `var` declaration with type `auto` must have an
    // CHECK:STDERR:        ·        ┃        initializer
    // CHECK:STDERR:        ·        ┃        [ExpectedInitializerAfterAutoTypedVar]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    var unused x: auto;
}

// CHECK:STDOUT: --- var.carbon = $var
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %A: type = class_type @A [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.impl_witness.69a: <witness> = impl_witness @A.as.Copy.impl.%Copy.impl_witness_table [concrete]
// CHECK:STDOUT:   %A.as.Copy.impl.Op.type: type = fn_type @A.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %A.as.Copy.impl.Op: %A.as.Copy.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %Copy.facet.d15: %Copy.type = facet_value %A, (%Copy.impl_witness.69a) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.ca7: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.d15) [concrete]
// CHECK:STDOUT:   %.9b9: type = fn_type_with_self_type %Copy.WithSelf.Op.type.ca7, %Copy.facet.d15 [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %Copy.impl_witness.9c1: <witness> = impl_witness imports.%Copy.impl_witness_table.296 [concrete]
// CHECK:STDOUT:   %Copy.facet.767: %Copy.type = facet_value bool, (%Copy.impl_witness.9c1) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.93a: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.767) [concrete]
// CHECK:STDOUT:   %.41c: type = fn_type_with_self_type %Copy.WithSelf.Op.type.93a, %Copy.facet.767 [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.type: type = fn_type @bool.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op: %bool.as.Copy.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.f6d = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.var_patt: %pattern_type.f6d = var_pattern %x.patt [concrete]
// CHECK:STDOUT:   %y.patt: %pattern_type.f6d = ref_binding_pattern y [concrete]
// CHECK:STDOUT:   %y.var_patt: %pattern_type.f6d = var_pattern %y.patt [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %A.val: %A = struct_value () [concrete]
// CHECK:STDOUT:   %z.patt: %pattern_type.f6d = ref_binding_pattern z [concrete]
// CHECK:STDOUT:   %z.var_patt: %pattern_type.f6d = var_pattern %z.patt [concrete]
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete]
// CHECK:STDOUT:   %Copy.impl_witness.113: <witness> = impl_witness imports.%Copy.impl_witness_table.d6f [concrete]
// CHECK:STDOUT:   %Copy.facet.aba: %Copy.type = facet_value Core.IntLiteral, (%Copy.impl_witness.113) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.abe: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet.aba) [concrete]
// CHECK:STDOUT:   %.493: type = fn_type_with_self_type %Copy.WithSelf.Op.type.abe, %Copy.facet.aba [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.Copy.impl.Op.type: type = fn_type @Core.IntLiteral.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.Copy.impl.Op: %Core.IntLiteral.as.Copy.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.Copy.impl.Op.bound: <bound method> = bound_method %int_20, %Core.IntLiteral.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %w.patt: %pattern_type.f6d = ref_binding_pattern w [concrete]
// CHECK:STDOUT:   %w.var_patt: %pattern_type.f6d = var_pattern %w.patt [concrete]
// CHECK:STDOUT:   %tuple.type.545: type = tuple_type (bool, %A, Core.IntLiteral) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.9c3475.1: %bool.as.Copy.impl.Op.type = import_ref Core//prelude/parts/copy, loc{{\d+_\d+}}, loaded [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %Copy.impl_witness_table.296 = impl_witness_table (%Core.import_ref.9c3475.1), @bool.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.9c3475.2: %Core.IntLiteral.as.Copy.impl.Op.type = import_ref Core//prelude/parts/copy, loc{{\d+_\d+}}, loaded [concrete = constants.%Core.IntLiteral.as.Copy.impl.Op]
// CHECK:STDOUT:   %Copy.impl_witness_table.d6f = impl_witness_table (%Core.import_ref.9c3475.2), @Core.IntLiteral.as.Copy.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %x.var: ref bool = var_storage %x.var_patt
// CHECK:STDOUT:   %F.ref: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %F.call: init bool = call %F.ref()
// CHECK:STDOUT:   assign %x.var, %F.call
// CHECK:STDOUT:   %x: ref bool = wrapper_binding x, %x.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.f6d = ref_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:     %x.var_patt: %pattern_type.f6d = var_pattern %x.patt [concrete = constants.%x.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %y.var: ref %A = var_storage %y.var_patt
// CHECK:STDOUT:   %.loc12_20.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %A.ref: type = name_ref A, file.%A.decl [concrete = constants.%A]
// CHECK:STDOUT:   %.loc12_5: ref %A = splice_block %y.var {}
// CHECK:STDOUT:   %.loc12_20.2: init %A to %.loc12_5 = class_init () [concrete = constants.%A.val]
// CHECK:STDOUT:   %.loc12_22: init %A = converted %.loc12_20.1, %.loc12_20.2 [concrete = constants.%A.val]
// CHECK:STDOUT:   assign %y.var, %.loc12_22
// CHECK:STDOUT:   %y: ref %A = wrapper_binding y, %y.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %y.patt: %pattern_type.f6d = ref_binding_pattern y [concrete = constants.%y.patt]
// CHECK:STDOUT:     %y.var_patt: %pattern_type.f6d = var_pattern %y.patt [concrete = constants.%y.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %z.var: ref Core.IntLiteral = var_storage %z.var_patt
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete = constants.%int_20]
// CHECK:STDOUT:   %impl.elem0.loc13: %.493 = impl_witness_access constants.%Copy.impl_witness.113, element0 [concrete = constants.%Core.IntLiteral.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method.loc13: <bound method> = bound_method %int_20, %impl.elem0.loc13 [concrete = constants.%Core.IntLiteral.as.Copy.impl.Op.bound]
// CHECK:STDOUT:   %Core.IntLiteral.as.Copy.impl.Op.call.loc13: init Core.IntLiteral = call %bound_method.loc13(%int_20) [concrete = constants.%int_20]
// CHECK:STDOUT:   assign %z.var, %Core.IntLiteral.as.Copy.impl.Op.call.loc13
// CHECK:STDOUT:   %z: ref Core.IntLiteral = wrapper_binding z, %z.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %z.patt: %pattern_type.f6d = ref_binding_pattern z [concrete = constants.%z.patt]
// CHECK:STDOUT:     %z.var_patt: %pattern_type.f6d = var_pattern %z.patt [concrete = constants.%z.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %w.var: ref %tuple.type.545 = var_storage %w.var_patt
// CHECK:STDOUT:   %x.ref: ref bool = name_ref x, %x
// CHECK:STDOUT:   %y.ref: ref %A = name_ref y, %y
// CHECK:STDOUT:   %z.ref: ref Core.IntLiteral = name_ref z, %z
// CHECK:STDOUT:   %.loc14_34.1: %tuple.type.545 = tuple_literal (%x.ref, %y.ref, %z.ref)
// CHECK:STDOUT:   %.loc14_27: bool = acquire_value %x.ref
// CHECK:STDOUT:   %impl.elem0.loc14_27: %.41c = impl_witness_access constants.%Copy.impl_witness.9c1, element0 [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method.loc14_27: <bound method> = bound_method %.loc14_27, %impl.elem0.loc14_27
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.call: init bool = call %bound_method.loc14_27(%.loc14_27)
// CHECK:STDOUT:   %tuple.elem0: ref bool = tuple_access %w.var, element0
// CHECK:STDOUT:   %.loc14_34.2: init bool to %tuple.elem0 = in_place_init %bool.as.Copy.impl.Op.call
// CHECK:STDOUT:   %.loc14_30: %A = acquire_value %y.ref
// CHECK:STDOUT:   %impl.elem0.loc14_30: %.9b9 = impl_witness_access constants.%Copy.impl_witness.69a, element0 [concrete = constants.%A.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method.loc14_30: <bound method> = bound_method %.loc14_30, %impl.elem0.loc14_30
// CHECK:STDOUT:   %tuple.elem1: ref %A = tuple_access %w.var, element1
// CHECK:STDOUT:   %A.as.Copy.impl.Op.call: init %A to %tuple.elem1 = call %bound_method.loc14_30(%.loc14_30)
// CHECK:STDOUT:   %.loc14_33: Core.IntLiteral = acquire_value %z.ref
// CHECK:STDOUT:   %impl.elem0.loc14_33: %.493 = impl_witness_access constants.%Copy.impl_witness.113, element0 [concrete = constants.%Core.IntLiteral.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method.loc14_33: <bound method> = bound_method %.loc14_33, %impl.elem0.loc14_33
// CHECK:STDOUT:   %Core.IntLiteral.as.Copy.impl.Op.call.loc14: init Core.IntLiteral = call %bound_method.loc14_33(%.loc14_33)
// CHECK:STDOUT:   %tuple.elem2: ref Core.IntLiteral = tuple_access %w.var, element2
// CHECK:STDOUT:   %.loc14_34.3: init Core.IntLiteral to %tuple.elem2 = in_place_init %Core.IntLiteral.as.Copy.impl.Op.call.loc14
// CHECK:STDOUT:   %.loc14_34.4: init %tuple.type.545 to %w.var = tuple_init (%.loc14_34.2, %A.as.Copy.impl.Op.call, %.loc14_34.3)
// CHECK:STDOUT:   %.loc14_5: init %tuple.type.545 = converted %.loc14_34.1, %.loc14_34.4
// CHECK:STDOUT:   assign %w.var, %.loc14_5
// CHECK:STDOUT:   %w: ref %tuple.type.545 = wrapper_binding w, %w.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %w.patt: %pattern_type.f6d = ref_binding_pattern w [concrete = constants.%w.patt]
// CHECK:STDOUT:     %w.var_patt: %pattern_type.f6d = var_pattern %w.patt [concrete = constants.%w.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_5.1(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_5.2(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_5.3(%self.param: ref %A) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_5.4(%self.param: ref Core.IntLiteral) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc14_5.5(%self.param: ref %tuple.type.545) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- let.carbon = $let
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %A: type = class_type @A [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %x.patt: %pattern_type.f6d = value_binding_pattern x [concrete]
// CHECK:STDOUT:   %y.patt: %pattern_type.f6d = value_binding_pattern y [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %A.val: %A = struct_value () [concrete]
// CHECK:STDOUT:   %.367: ref %A = temporary invalid, %A.val [concrete]
// CHECK:STDOUT:   %z.patt: %pattern_type.f6d = value_binding_pattern z [concrete]
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete]
// CHECK:STDOUT:   %w.patt: %pattern_type.f6d = value_binding_pattern w [concrete]
// CHECK:STDOUT:   %tuple.type.545: type = tuple_type (bool, %A, Core.IntLiteral) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %F.ref: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %F.call: init bool = call %F.ref()
// CHECK:STDOUT:   %.loc7_21.1: bool = value_of_initializer %F.call
// CHECK:STDOUT:   %.loc7_21.2: bool = converted %F.call, %.loc7_21.1
// CHECK:STDOUT:   %x: bool = wrapper_binding x, %.loc7_21.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %x.patt: %pattern_type.f6d = value_binding_pattern x [concrete = constants.%x.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc8_20.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %A.ref: type = name_ref A, file.%A.decl [concrete = constants.%A]
// CHECK:STDOUT:   %.loc8_20.2: ref %A = temporary_storage
// CHECK:STDOUT:   %.loc8_20.3: init %A to %.loc8_20.2 = class_init () [concrete = constants.%A.val]
// CHECK:STDOUT:   %.loc8_22.1: init %A = converted %.loc8_20.1, %.loc8_20.3 [concrete = constants.%A.val]
// CHECK:STDOUT:   %.loc8_22.2: ref %A = temporary %.loc8_20.2, %.loc8_22.1 [concrete = constants.%.367]
// CHECK:STDOUT:   %.loc8_22.3: %A = acquire_value %.loc8_22.2 [concrete = constants.%A.val]
// CHECK:STDOUT:   %y: %A = wrapper_binding y, %.loc8_22.3
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %y.patt: %pattern_type.f6d = value_binding_pattern y [concrete = constants.%y.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete = constants.%int_20]
// CHECK:STDOUT:   %z: Core.IntLiteral = wrapper_binding z, %int_20
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %z.patt: %pattern_type.f6d = value_binding_pattern z [concrete = constants.%z.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %x.ref: bool = name_ref x, %x
// CHECK:STDOUT:   %y.ref: %A = name_ref y, %y
// CHECK:STDOUT:   %z.ref: Core.IntLiteral = name_ref z, %z
// CHECK:STDOUT:   %.loc10_34.1: %tuple.type.545 = tuple_literal (%x.ref, %y.ref, %z.ref)
// CHECK:STDOUT:   %tuple: %tuple.type.545 = tuple_value (%x.ref, %y.ref, %z.ref)
// CHECK:STDOUT:   %.loc10_34.2: %tuple.type.545 = converted %.loc10_34.1, %tuple
// CHECK:STDOUT:   %w: %tuple.type.545 = wrapper_binding w, %.loc10_34.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %w.patt: %pattern_type.f6d = value_binding_pattern w [concrete = constants.%w.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc8_22.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc8_22.2(%self.param: ref %A) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- tuple_pattern_let.carbon = $tuple_pattern_let
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %tuple.type.944: type = tuple_type (%empty_tuple.type, %empty_struct_type, bool) [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.831: type = pattern_type bool [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %a1.patt: %pattern_type.f6d = value_binding_pattern a1 [concrete]
// CHECK:STDOUT:   %b1.patt: %pattern_type.f6d = value_binding_pattern b1 [concrete]
// CHECK:STDOUT:   %tuple.type.dd4: type = tuple_type (auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.439: type = pattern_type %tuple.type.dd4 [concrete]
// CHECK:STDOUT:   %.cdf: %pattern_type.439 = tuple_pattern (%a1.patt, %b1.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.0e6: type = tuple_type (%empty_struct_type, %empty_tuple.type) [concrete]
// CHECK:STDOUT:   %tuple.7a9: %tuple.type.0e6 = tuple_value (%empty_struct, %empty_tuple) [concrete]
// CHECK:STDOUT:   %a2.patt: %pattern_type.f6d = value_binding_pattern a2 [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %b2.patt: %pattern_type.d94 = value_binding_pattern b2 [concrete]
// CHECK:STDOUT:   %c2.patt: %pattern_type.f6d = value_binding_pattern c2 [concrete]
// CHECK:STDOUT:   %tuple.type.ee2: type = tuple_type (auto, %i32, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.fdf: type = pattern_type %tuple.type.ee2 [concrete]
// CHECK:STDOUT:   %.d17: %pattern_type.fdf = tuple_pattern (%a2.patt, %b2.patt, %c2.patt) [concrete]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete]
// CHECK:STDOUT:   %int_20.5cd: Core.IntLiteral = int_value 20 [concrete]
// CHECK:STDOUT:   %str.3d4: type = class_type @String [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %u64: type = class_type @UInt, @UInt(%int_64) [concrete]
// CHECK:STDOUT:   %int_8: Core.IntLiteral = int_value 8 [concrete]
// CHECK:STDOUT:   %u8: type = class_type @UInt, @UInt(%int_8) [concrete]
// CHECK:STDOUT:   %ptr.22f: type = ptr_type %u8 [concrete]
// CHECK:STDOUT:   %str.1b4: %ptr.22f = string_literal "" [concrete]
// CHECK:STDOUT:   %int_0: %u64 = int_value 0 [concrete]
// CHECK:STDOUT:   %String.val: %str.3d4 = struct_value (%str.1b4, %int_0) [concrete]
// CHECK:STDOUT:   %tuple.type.203: type = tuple_type (bool, Core.IntLiteral, %str.3d4) [concrete]
// CHECK:STDOUT:   %tuple.cb9: %tuple.type.203 = tuple_value (%false, %int_20.5cd, %String.val) [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.c90: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.c2c: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.2dc, @Core.IntLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.c90 = facet_value Core.IntLiteral, (%ImplicitAs.impl_witness.c2c) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.c2b: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%i32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.8f2: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.c2b, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.c23: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.c23 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %int_20.5cd, %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66, @Core.IntLiteral.as.ImplicitAs.impl.Convert(%int_32) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %int_20.5cd, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_20.2dc: %i32 = int_value 20 [concrete]
// CHECK:STDOUT:   %a3.patt: %pattern_type.f6d = value_binding_pattern a3 [concrete]
// CHECK:STDOUT:   %b3.patt: %pattern_type.f6d = value_binding_pattern b3 [concrete]
// CHECK:STDOUT:   %c3.patt: %pattern_type.f6d = value_binding_pattern c3 [concrete]
// CHECK:STDOUT:   %tuple.type.89a: type = tuple_type (auto, auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.6a2: type = pattern_type %tuple.type.89a [concrete]
// CHECK:STDOUT:   %.df0: %pattern_type.6a2 = tuple_pattern (%a3.patt, %b3.patt, %c3.patt) [concrete]
// CHECK:STDOUT:   %a4.patt: %pattern_type.f6d = value_binding_pattern a4 [concrete]
// CHECK:STDOUT:   %b4.patt: %pattern_type.f6d = value_binding_pattern b4 [concrete]
// CHECK:STDOUT:   %c4.patt: %pattern_type.831 = value_binding_pattern c4 [concrete]
// CHECK:STDOUT:   %tuple.type.7d3: type = tuple_type (auto, auto, bool) [concrete]
// CHECK:STDOUT:   %pattern_type.ab2: type = pattern_type %tuple.type.7d3 [concrete]
// CHECK:STDOUT:   %.b59: %pattern_type.ab2 = tuple_pattern (%a4.patt, %b4.patt, %c4.patt) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.0a4: @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert.type (%Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846) = import_ref Core//prelude/parts/int, loc{{\d+_\d+}}, loaded [symbolic = @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert (constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.2dc = impl_witness_table (%Core.import_ref.0a4), @Core.IntLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc6_48.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_52.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_53: %tuple.type.0e6 = tuple_literal (%.loc6_48.1, %.loc6_52.1) [concrete = constants.%tuple.7a9]
// CHECK:STDOUT:   %empty_struct.loc6: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_48.2: %empty_struct_type = converted %.loc6_48.1, %empty_struct.loc6 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %a1: %empty_struct_type = wrapper_binding a1, %.loc6_48.2
// CHECK:STDOUT:   %empty_tuple.loc6: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_52.2: %empty_tuple.type = converted %.loc6_52.1, %empty_tuple.loc6 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %b1: %empty_tuple.type = wrapper_binding b1, %.loc6_52.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a1.patt: %pattern_type.f6d = value_binding_pattern a1 [concrete = constants.%a1.patt]
// CHECK:STDOUT:     %b1.patt: %pattern_type.f6d = value_binding_pattern b1 [concrete = constants.%b1.patt]
// CHECK:STDOUT:     %.loc6_42: %pattern_type.439 = tuple_pattern (%a1.patt, %b1.patt) [concrete = constants.%.cdf]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete = constants.%int_20.5cd]
// CHECK:STDOUT:   %str: %ptr.22f = string_literal "" [concrete = constants.%str.1b4]
// CHECK:STDOUT:   %int_0: %u64 = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %String.val: %str.3d4 = struct_value (%str, %int_0) [concrete = constants.%String.val]
// CHECK:STDOUT:   %.loc7_76: %tuple.type.203 = tuple_literal (%false, %int_20, %String.val) [concrete = constants.%tuple.cb9]
// CHECK:STDOUT:   %a2: bool = wrapper_binding a2, %false
// CHECK:STDOUT:   %impl.elem0: %.8f2 = impl_witness_access constants.%ImplicitAs.impl_witness.c2c, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.c66]
// CHECK:STDOUT:   %bound_method.loc7_70.1: <bound method> = bound_method %int_20, %impl.elem0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_70.2: <bound method> = bound_method %int_20, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call: init %i32 = call %bound_method.loc7_70.2(%int_20) [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %.loc7_70.1: %i32 = value_of_initializer %Core.IntLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %.loc7_70.2: %i32 = converted %int_20, %.loc7_70.1 [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %b2: %i32 = wrapper_binding b2, %.loc7_70.2
// CHECK:STDOUT:   %c2: %str.3d4 = wrapper_binding c2, %String.val
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a2.patt: %pattern_type.f6d = value_binding_pattern a2 [concrete = constants.%a2.patt]
// CHECK:STDOUT:     %b2.patt: %pattern_type.d94 = value_binding_pattern b2 [concrete = constants.%b2.patt]
// CHECK:STDOUT:     %c2.patt: %pattern_type.f6d = value_binding_pattern c2 [concrete = constants.%c2.patt]
// CHECK:STDOUT:     %.loc7_58: %pattern_type.fdf = tuple_pattern (%a2.patt, %b2.patt, %c2.patt) [concrete = constants.%.d17]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.ref.loc8: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc8_65.1: ref %tuple.type.944 = temporary_storage
// CHECK:STDOUT:   %F.call.loc8: init %tuple.type.944 to %.loc8_65.1 = call %F.ref.loc8()
// CHECK:STDOUT:   %.loc8_65.2: ref %tuple.type.944 = temporary %.loc8_65.1, %F.call.loc8
// CHECK:STDOUT:   %tuple.elem0.loc8: ref %empty_tuple.type = tuple_access %.loc8_65.2, element0
// CHECK:STDOUT:   %tuple.elem1.loc8: ref %empty_struct_type = tuple_access %.loc8_65.2, element1
// CHECK:STDOUT:   %tuple.elem2.loc8: ref bool = tuple_access %.loc8_65.2, element2
// CHECK:STDOUT:   %empty_tuple.loc8: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc8_65.3: %empty_tuple.type = converted %tuple.elem0.loc8, %empty_tuple.loc8 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %a3: %empty_tuple.type = wrapper_binding a3, %.loc8_65.3
// CHECK:STDOUT:   %empty_struct.loc8: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc8_65.4: %empty_struct_type = converted %tuple.elem1.loc8, %empty_struct.loc8 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %b3: %empty_struct_type = wrapper_binding b3, %.loc8_65.4
// CHECK:STDOUT:   %.loc8_65.5: bool = acquire_value %tuple.elem2.loc8
// CHECK:STDOUT:   %c3: bool = wrapper_binding c3, %.loc8_65.5
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a3.patt: %pattern_type.f6d = value_binding_pattern a3 [concrete = constants.%a3.patt]
// CHECK:STDOUT:     %b3.patt: %pattern_type.f6d = value_binding_pattern b3 [concrete = constants.%b3.patt]
// CHECK:STDOUT:     %c3.patt: %pattern_type.f6d = value_binding_pattern c3 [concrete = constants.%c3.patt]
// CHECK:STDOUT:     %.loc8_59: %pattern_type.6a2 = tuple_pattern (%a3.patt, %b3.patt, %c3.patt) [concrete = constants.%.df0]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.ref.loc9: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc9_65.1: ref %tuple.type.944 = temporary_storage
// CHECK:STDOUT:   %F.call.loc9: init %tuple.type.944 to %.loc9_65.1 = call %F.ref.loc9()
// CHECK:STDOUT:   %.loc9_65.2: ref %tuple.type.944 = temporary %.loc9_65.1, %F.call.loc9
// CHECK:STDOUT:   %tuple.elem0.loc9: ref %empty_tuple.type = tuple_access %.loc9_65.2, element0
// CHECK:STDOUT:   %tuple.elem1.loc9: ref %empty_struct_type = tuple_access %.loc9_65.2, element1
// CHECK:STDOUT:   %tuple.elem2.loc9: ref bool = tuple_access %.loc9_65.2, element2
// CHECK:STDOUT:   %empty_tuple.loc9: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc9_65.3: %empty_tuple.type = converted %tuple.elem0.loc9, %empty_tuple.loc9 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %a4: %empty_tuple.type = wrapper_binding a4, %.loc9_65.3
// CHECK:STDOUT:   %empty_struct.loc9: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc9_65.4: %empty_struct_type = converted %tuple.elem1.loc9, %empty_struct.loc9 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %b4: %empty_struct_type = wrapper_binding b4, %.loc9_65.4
// CHECK:STDOUT:   %.loc9_65.5: bool = acquire_value %tuple.elem2.loc9
// CHECK:STDOUT:   %.loc9_55: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %c4: bool = wrapper_binding c4, %.loc9_65.5
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a4.patt: %pattern_type.f6d = value_binding_pattern a4 [concrete = constants.%a4.patt]
// CHECK:STDOUT:     %b4.patt: %pattern_type.f6d = value_binding_pattern b4 [concrete = constants.%b4.patt]
// CHECK:STDOUT:     %c4.patt: %pattern_type.831 = value_binding_pattern c4 [concrete = constants.%c4.patt]
// CHECK:STDOUT:     %.loc9_59: %pattern_type.ab2 = tuple_pattern (%a4.patt, %b4.patt, %c4.patt) [concrete = constants.%.b59]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_65.1(%self.param: ref %empty_tuple.type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_65.2(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_65.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_65.4(%self.param: ref %tuple.type.944) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- tuple_pattern_var.carbon = $tuple_pattern_var
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %tuple.type.944: type = tuple_type (%empty_tuple.type, %empty_struct_type, bool) [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.impl_witness.9c1: <witness> = impl_witness imports.%Copy.impl_witness_table.296 [concrete]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value bool, (%Copy.impl_witness.9c1) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.93a: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [concrete]
// CHECK:STDOUT:   %.41c: type = fn_type_with_self_type %Copy.WithSelf.Op.type.93a, %Copy.facet [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.type: type = fn_type @bool.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op: %bool.as.Copy.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.831: type = pattern_type bool [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %a1.patt: %pattern_type.f6d = ref_binding_pattern a1 [concrete]
// CHECK:STDOUT:   %b1.patt: %pattern_type.f6d = ref_binding_pattern b1 [concrete]
// CHECK:STDOUT:   %tuple.type.dd4: type = tuple_type (auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.439: type = pattern_type %tuple.type.dd4 [concrete]
// CHECK:STDOUT:   %.920: %pattern_type.439 = tuple_pattern (%a1.patt, %b1.patt) [concrete]
// CHECK:STDOUT:   %.var_patt.759: %pattern_type.439 = var_pattern %.920 [concrete]
// CHECK:STDOUT:   %tuple.type.0e6: type = tuple_type (%empty_struct_type, %empty_tuple.type) [concrete]
// CHECK:STDOUT:   %tuple.7a9: %tuple.type.0e6 = tuple_value (%empty_struct, %empty_tuple) [concrete]
// CHECK:STDOUT:   %a2.patt: %pattern_type.f6d = ref_binding_pattern a2 [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %b2.patt: %pattern_type.d94 = ref_binding_pattern b2 [concrete]
// CHECK:STDOUT:   %c2.patt: %pattern_type.f6d = ref_binding_pattern c2 [concrete]
// CHECK:STDOUT:   %tuple.type.ee2: type = tuple_type (auto, %i32, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.fdf: type = pattern_type %tuple.type.ee2 [concrete]
// CHECK:STDOUT:   %.964: %pattern_type.fdf = tuple_pattern (%a2.patt, %b2.patt, %c2.patt) [concrete]
// CHECK:STDOUT:   %.var_patt.080: %pattern_type.fdf = var_pattern %.964 [concrete]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete]
// CHECK:STDOUT:   %int_20.5cd: Core.IntLiteral = int_value 20 [concrete]
// CHECK:STDOUT:   %tuple.type.2fd: type = tuple_type (bool, Core.IntLiteral, %empty_struct_type) [concrete]
// CHECK:STDOUT:   %tuple.229: %tuple.type.2fd = tuple_value (%false, %int_20.5cd, %empty_struct) [concrete]
// CHECK:STDOUT:   %tuple.type.049: type = tuple_type (bool, %i32, %empty_struct_type) [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.bound.84b: <bound method> = bound_method %false, %bool.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.c90: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.c2c: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.2dc, @Core.IntLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.c90 = facet_value Core.IntLiteral, (%ImplicitAs.impl_witness.c2c) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.c2b: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%i32, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.8f2: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.c2b, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.c23: type = fn_type @Core.IntLiteral.as.ImplicitAs.impl.Convert, @Core.IntLiteral.as.ImplicitAs.impl(%int_32) [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66: %Core.IntLiteral.as.ImplicitAs.impl.Convert.type.c23 = struct_value () [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %int_20.5cd, %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66 [concrete]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.IntLiteral.as.ImplicitAs.impl.Convert.c66, @Core.IntLiteral.as.ImplicitAs.impl.Convert(%int_32) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %int_20.5cd, %Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %int_20.2dc: %i32 = int_value 20 [concrete]
// CHECK:STDOUT:   %tuple.758: %tuple.type.049 = tuple_value (%false, %int_20.2dc, %empty_struct) [concrete]
// CHECK:STDOUT:   %a3.patt: %pattern_type.f6d = ref_binding_pattern a3 [concrete]
// CHECK:STDOUT:   %b3.patt: %pattern_type.f6d = ref_binding_pattern b3 [concrete]
// CHECK:STDOUT:   %c3.patt: %pattern_type.f6d = ref_binding_pattern c3 [concrete]
// CHECK:STDOUT:   %tuple.type.89a: type = tuple_type (auto, auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.6a2: type = pattern_type %tuple.type.89a [concrete]
// CHECK:STDOUT:   %.b0a: %pattern_type.6a2 = tuple_pattern (%a3.patt, %b3.patt, %c3.patt) [concrete]
// CHECK:STDOUT:   %.var_patt.d6d: %pattern_type.6a2 = var_pattern %.b0a [concrete]
// CHECK:STDOUT:   %a4.patt: %pattern_type.f6d = ref_binding_pattern a4 [concrete]
// CHECK:STDOUT:   %b4.patt: %pattern_type.f6d = ref_binding_pattern b4 [concrete]
// CHECK:STDOUT:   %c4.patt: %pattern_type.831 = ref_binding_pattern c4 [concrete]
// CHECK:STDOUT:   %tuple.type.7d3: type = tuple_type (auto, auto, bool) [concrete]
// CHECK:STDOUT:   %pattern_type.ab2: type = pattern_type %tuple.type.7d3 [concrete]
// CHECK:STDOUT:   %.b3a: %pattern_type.ab2 = tuple_pattern (%a4.patt, %b4.patt, %c4.patt) [concrete]
// CHECK:STDOUT:   %.var_patt.538: %pattern_type.ab2 = var_pattern %.b3a [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.9c3: %bool.as.Copy.impl.Op.type = import_ref Core//prelude/parts/copy, loc{{\d+_\d+}}, loaded [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %Copy.impl_witness_table.296 = impl_witness_table (%Core.import_ref.9c3), @bool.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.0a4: @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert.type (%Core.IntLiteral.as.ImplicitAs.impl.Convert.type.846) = import_ref Core//prelude/parts/int, loc{{\d+_\d+}}, loaded [symbolic = @Core.IntLiteral.as.ImplicitAs.impl.%Core.IntLiteral.as.ImplicitAs.impl.Convert (constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.3dc)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.2dc = impl_witness_table (%Core.import_ref.0a4), @Core.IntLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.var.loc6: ref %tuple.type.0e6 = var_storage %.var_patt.loc6
// CHECK:STDOUT:   %.loc6_48.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_52.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_53.1: %tuple.type.0e6 = tuple_literal (%.loc6_48.1, %.loc6_52.1) [concrete = constants.%tuple.7a9]
// CHECK:STDOUT:   %tuple.elem0.loc6_53: ref %empty_struct_type = tuple_access %.var.loc6, element0
// CHECK:STDOUT:   %.loc6_48.2: init %empty_struct_type to %tuple.elem0.loc6_53 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_53.2: init %empty_struct_type = converted %.loc6_48.1, %.loc6_48.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_53.3: init %empty_struct_type to %tuple.elem0.loc6_53 = in_place_init %.loc6_53.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %tuple.elem1.loc6_53: ref %empty_tuple.type = tuple_access %.var.loc6, element1
// CHECK:STDOUT:   %.loc6_52.2: init %empty_tuple.type to %tuple.elem1.loc6_53 = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_53.4: init %empty_tuple.type = converted %.loc6_52.1, %.loc6_52.2 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_53.5: init %empty_tuple.type to %tuple.elem1.loc6_53 = in_place_init %.loc6_53.4 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_53.6: init %tuple.type.0e6 to %.var.loc6 = tuple_init (%.loc6_53.3, %.loc6_53.5) [concrete = constants.%tuple.7a9]
// CHECK:STDOUT:   %.loc6_5: init %tuple.type.0e6 = converted %.loc6_53.1, %.loc6_53.6 [concrete = constants.%tuple.7a9]
// CHECK:STDOUT:   assign %.var.loc6, %.loc6_5
// CHECK:STDOUT:   %tuple.elem0.loc6_5: ref %empty_struct_type = tuple_access %.var.loc6, element0
// CHECK:STDOUT:   %tuple.elem1.loc6_5: ref %empty_tuple.type = tuple_access %.var.loc6, element1
// CHECK:STDOUT:   %a1: ref %empty_struct_type = wrapper_binding a1, %tuple.elem0.loc6_5
// CHECK:STDOUT:   %b1: ref %empty_tuple.type = wrapper_binding b1, %tuple.elem1.loc6_5
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a1.patt: %pattern_type.f6d = ref_binding_pattern a1 [concrete = constants.%a1.patt]
// CHECK:STDOUT:     %b1.patt: %pattern_type.f6d = ref_binding_pattern b1 [concrete = constants.%b1.patt]
// CHECK:STDOUT:     %.loc6_42: %pattern_type.439 = tuple_pattern (%a1.patt, %b1.patt) [concrete = constants.%.920]
// CHECK:STDOUT:     %.var_patt.loc6: %pattern_type.439 = var_pattern %.loc6_42 [concrete = constants.%.var_patt.759]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc7: ref %tuple.type.049 = var_storage %.var_patt.loc7
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:   %int_20: Core.IntLiteral = int_value 20 [concrete = constants.%int_20.5cd]
// CHECK:STDOUT:   %.loc7_75.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_76.1: %tuple.type.2fd = tuple_literal (%false, %int_20, %.loc7_75.1) [concrete = constants.%tuple.229]
// CHECK:STDOUT:   %impl.elem0.loc7_63: %.41c = impl_witness_access constants.%Copy.impl_witness.9c1, element0 [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method.loc7_63: <bound method> = bound_method %false, %impl.elem0.loc7_63 [concrete = constants.%bool.as.Copy.impl.Op.bound.84b]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.call: init bool = call %bound_method.loc7_63(%false) [concrete = constants.%false]
// CHECK:STDOUT:   %tuple.elem0.loc7_76: ref bool = tuple_access %.var.loc7, element0
// CHECK:STDOUT:   %.loc7_76.2: init bool to %tuple.elem0.loc7_76 = in_place_init %bool.as.Copy.impl.Op.call [concrete = constants.%false]
// CHECK:STDOUT:   %impl.elem0.loc7_76: %.8f2 = impl_witness_access constants.%ImplicitAs.impl_witness.c2c, element0 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.c66]
// CHECK:STDOUT:   %bound_method.loc7_76.1: <bound method> = bound_method %int_20, %impl.elem0.loc7_76 [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0.loc7_76, @Core.IntLiteral.as.ImplicitAs.impl.Convert(constants.%int_32) [concrete = constants.%Core.IntLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc7_76.2: <bound method> = bound_method %int_20, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.IntLiteral.as.ImplicitAs.impl.Convert.call: init %i32 = call %bound_method.loc7_76.2(%int_20) [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %.loc7_76.3: init %i32 = converted %int_20, %Core.IntLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %tuple.elem1.loc7_76: ref %i32 = tuple_access %.var.loc7, element1
// CHECK:STDOUT:   %.loc7_76.4: init %i32 to %tuple.elem1.loc7_76 = in_place_init %.loc7_76.3 [concrete = constants.%int_20.2dc]
// CHECK:STDOUT:   %tuple.elem2.loc7_76: ref %empty_struct_type = tuple_access %.var.loc7, element2
// CHECK:STDOUT:   %.loc7_75.2: init %empty_struct_type to %tuple.elem2.loc7_76 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_76.5: init %empty_struct_type = converted %.loc7_75.1, %.loc7_75.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_76.6: init %empty_struct_type to %tuple.elem2.loc7_76 = in_place_init %.loc7_76.5 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_76.7: init %tuple.type.049 to %.var.loc7 = tuple_init (%.loc7_76.2, %.loc7_76.4, %.loc7_76.6) [concrete = constants.%tuple.758]
// CHECK:STDOUT:   %.loc7_5: init %tuple.type.049 = converted %.loc7_76.1, %.loc7_76.7 [concrete = constants.%tuple.758]
// CHECK:STDOUT:   assign %.var.loc7, %.loc7_5
// CHECK:STDOUT:   %tuple.elem0.loc7_5: ref bool = tuple_access %.var.loc7, element0
// CHECK:STDOUT:   %tuple.elem1.loc7_5: ref %i32 = tuple_access %.var.loc7, element1
// CHECK:STDOUT:   %tuple.elem2.loc7_5: ref %empty_struct_type = tuple_access %.var.loc7, element2
// CHECK:STDOUT:   %a2: ref bool = wrapper_binding a2, %tuple.elem0.loc7_5
// CHECK:STDOUT:   %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %b2: ref %i32 = wrapper_binding b2, %tuple.elem1.loc7_5
// CHECK:STDOUT:   %c2: ref %empty_struct_type = wrapper_binding c2, %tuple.elem2.loc7_5
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a2.patt: %pattern_type.f6d = ref_binding_pattern a2 [concrete = constants.%a2.patt]
// CHECK:STDOUT:     %b2.patt: %pattern_type.d94 = ref_binding_pattern b2 [concrete = constants.%b2.patt]
// CHECK:STDOUT:     %c2.patt: %pattern_type.f6d = ref_binding_pattern c2 [concrete = constants.%c2.patt]
// CHECK:STDOUT:     %.loc7_58: %pattern_type.fdf = tuple_pattern (%a2.patt, %b2.patt, %c2.patt) [concrete = constants.%.964]
// CHECK:STDOUT:     %.var_patt.loc7: %pattern_type.fdf = var_pattern %.loc7_58 [concrete = constants.%.var_patt.080]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc8: ref %tuple.type.944 = var_storage %.var_patt.loc8
// CHECK:STDOUT:   %F.ref.loc8: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc8_5: ref %tuple.type.944 = splice_block %.var.loc8 {}
// CHECK:STDOUT:   %F.call.loc8: init %tuple.type.944 to %.loc8_5 = call %F.ref.loc8()
// CHECK:STDOUT:   assign %.var.loc8, %F.call.loc8
// CHECK:STDOUT:   %tuple.elem0.loc8: ref %empty_tuple.type = tuple_access %.var.loc8, element0
// CHECK:STDOUT:   %tuple.elem1.loc8: ref %empty_struct_type = tuple_access %.var.loc8, element1
// CHECK:STDOUT:   %tuple.elem2.loc8: ref bool = tuple_access %.var.loc8, element2
// CHECK:STDOUT:   %a3: ref %empty_tuple.type = wrapper_binding a3, %tuple.elem0.loc8
// CHECK:STDOUT:   %b3: ref %empty_struct_type = wrapper_binding b3, %tuple.elem1.loc8
// CHECK:STDOUT:   %c3: ref bool = wrapper_binding c3, %tuple.elem2.loc8
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a3.patt: %pattern_type.f6d = ref_binding_pattern a3 [concrete = constants.%a3.patt]
// CHECK:STDOUT:     %b3.patt: %pattern_type.f6d = ref_binding_pattern b3 [concrete = constants.%b3.patt]
// CHECK:STDOUT:     %c3.patt: %pattern_type.f6d = ref_binding_pattern c3 [concrete = constants.%c3.patt]
// CHECK:STDOUT:     %.loc8_59: %pattern_type.6a2 = tuple_pattern (%a3.patt, %b3.patt, %c3.patt) [concrete = constants.%.b0a]
// CHECK:STDOUT:     %.var_patt.loc8: %pattern_type.6a2 = var_pattern %.loc8_59 [concrete = constants.%.var_patt.d6d]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc9: ref %tuple.type.944 = var_storage %.var_patt.loc9
// CHECK:STDOUT:   %F.ref.loc9: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc9_5: ref %tuple.type.944 = splice_block %.var.loc9 {}
// CHECK:STDOUT:   %F.call.loc9: init %tuple.type.944 to %.loc9_5 = call %F.ref.loc9()
// CHECK:STDOUT:   assign %.var.loc9, %F.call.loc9
// CHECK:STDOUT:   %tuple.elem0.loc9: ref %empty_tuple.type = tuple_access %.var.loc9, element0
// CHECK:STDOUT:   %tuple.elem1.loc9: ref %empty_struct_type = tuple_access %.var.loc9, element1
// CHECK:STDOUT:   %tuple.elem2.loc9: ref bool = tuple_access %.var.loc9, element2
// CHECK:STDOUT:   %a4: ref %empty_tuple.type = wrapper_binding a4, %tuple.elem0.loc9
// CHECK:STDOUT:   %b4: ref %empty_struct_type = wrapper_binding b4, %tuple.elem1.loc9
// CHECK:STDOUT:   %.loc9_55: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %c4: ref bool = wrapper_binding c4, %tuple.elem2.loc9
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a4.patt: %pattern_type.f6d = ref_binding_pattern a4 [concrete = constants.%a4.patt]
// CHECK:STDOUT:     %b4.patt: %pattern_type.f6d = ref_binding_pattern b4 [concrete = constants.%b4.patt]
// CHECK:STDOUT:     %c4.patt: %pattern_type.831 = ref_binding_pattern c4 [concrete = constants.%c4.patt]
// CHECK:STDOUT:     %.loc9_59: %pattern_type.ab2 = tuple_pattern (%a4.patt, %b4.patt, %c4.patt) [concrete = constants.%.b3a]
// CHECK:STDOUT:     %.var_patt.loc9: %pattern_type.ab2 = var_pattern %.loc9_59 [concrete = constants.%.var_patt.538]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.1(%self.param: ref %empty_tuple.type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.2(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.4(%self.param: ref %tuple.type.944) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc7_5.1(%self.param: ref %i32.builtin) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc7_5.2(%self.param: ref %i32) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc7_5.3(%self.param: ref %tuple.type.049) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc6(%self.param: ref %tuple.type.0e6) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- nested_tuple_pattern_let.carbon = $nested_tuple_pattern_let
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %tuple.type.649: type = tuple_type (%empty_struct_type, %i32, %empty_tuple.type) [concrete]
// CHECK:STDOUT:   %tuple.type.874: type = tuple_type (%empty_struct_type, bool, %tuple.type.649) [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete]
// CHECK:STDOUT:   %pattern_type.831: type = pattern_type bool [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %a1.patt: %pattern_type.f6d = value_binding_pattern a1 [concrete]
// CHECK:STDOUT:   %b1.patt: %pattern_type.f6d = value_binding_pattern b1 [concrete]
// CHECK:STDOUT:   %c1.patt: %pattern_type.f6d = value_binding_pattern c1 [concrete]
// CHECK:STDOUT:   %tuple.type.dd4: type = tuple_type (auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.439: type = pattern_type %tuple.type.dd4 [concrete]
// CHECK:STDOUT:   %.fdd: %pattern_type.439 = tuple_pattern (%b1.patt, %c1.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.7e6: type = tuple_type (auto, %tuple.type.dd4) [concrete]
// CHECK:STDOUT:   %pattern_type.220: type = pattern_type %tuple.type.7e6 [concrete]
// CHECK:STDOUT:   %.50b: %pattern_type.220 = tuple_pattern (%a1.patt, %.fdd) [concrete]
// CHECK:STDOUT:   %tuple.type.980: type = tuple_type (%empty_tuple.type, %empty_struct_type) [concrete]
// CHECK:STDOUT:   %tuple.a1e: %tuple.type.980 = tuple_value (%empty_tuple, %empty_struct) [concrete]
// CHECK:STDOUT:   %tuple.type.ab5: type = tuple_type (%empty_struct_type, %tuple.type.980) [concrete]
// CHECK:STDOUT:   %tuple.a8b: %tuple.type.ab5 = tuple_value (%empty_struct, %tuple.a1e) [concrete]
// CHECK:STDOUT:   %a2.patt: %pattern_type.f6d = value_binding_pattern a2 [concrete]
// CHECK:STDOUT:   %b2.patt: %pattern_type.f6d = value_binding_pattern b2 [concrete]
// CHECK:STDOUT:   %c2.patt: %pattern_type.831 = value_binding_pattern c2 [concrete]
// CHECK:STDOUT:   %tuple.type.e99: type = tuple_type (auto, bool) [concrete]
// CHECK:STDOUT:   %pattern_type.d80: type = pattern_type %tuple.type.e99 [concrete]
// CHECK:STDOUT:   %.94f: %pattern_type.d80 = tuple_pattern (%b2.patt, %c2.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.e58: type = tuple_type (auto, %tuple.type.e99) [concrete]
// CHECK:STDOUT:   %pattern_type.f5b: type = pattern_type %tuple.type.e58 [concrete]
// CHECK:STDOUT:   %.14c: %pattern_type.f5b = tuple_pattern (%a2.patt, %.94f) [concrete]
// CHECK:STDOUT:   %tuple.type.445: type = tuple_type (%empty_struct_type, bool) [concrete]
// CHECK:STDOUT:   %tuple.87b: %tuple.type.445 = tuple_value (%empty_struct, %false) [concrete]
// CHECK:STDOUT:   %tuple.type.018: type = tuple_type (%empty_struct_type, %tuple.type.445) [concrete]
// CHECK:STDOUT:   %tuple.c33: %tuple.type.018 = tuple_value (%empty_struct, %tuple.87b) [concrete]
// CHECK:STDOUT:   %a3.patt: %pattern_type.f6d = value_binding_pattern a3 [concrete]
// CHECK:STDOUT:   %b3.patt: %pattern_type.f6d = value_binding_pattern b3 [concrete]
// CHECK:STDOUT:   %c3.patt: %pattern_type.f6d = value_binding_pattern c3 [concrete]
// CHECK:STDOUT:   %d3.patt: %pattern_type.f6d = value_binding_pattern d3 [concrete]
// CHECK:STDOUT:   %e3.patt: %pattern_type.f6d = value_binding_pattern e3 [concrete]
// CHECK:STDOUT:   %tuple.type.89a: type = tuple_type (auto, auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.6a2: type = pattern_type %tuple.type.89a [concrete]
// CHECK:STDOUT:   %.f92: %pattern_type.6a2 = tuple_pattern (%c3.patt, %d3.patt, %e3.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.f21: type = tuple_type (auto, auto, %tuple.type.89a) [concrete]
// CHECK:STDOUT:   %pattern_type.af0: type = pattern_type %tuple.type.f21 [concrete]
// CHECK:STDOUT:   %.543: %pattern_type.af0 = tuple_pattern (%a3.patt, %b3.patt, %.f92) [concrete]
// CHECK:STDOUT:   %pattern_type.a96: type = pattern_type %empty_struct_type [concrete]
// CHECK:STDOUT:   %a4.patt: %pattern_type.a96 = value_binding_pattern a4 [concrete]
// CHECK:STDOUT:   %b4.patt: %pattern_type.831 = value_binding_pattern b4 [concrete]
// CHECK:STDOUT:   %c4.patt: %pattern_type.f6d = value_binding_pattern c4 [concrete]
// CHECK:STDOUT:   %d4.patt: %pattern_type.d94 = value_binding_pattern d4 [concrete]
// CHECK:STDOUT:   %e4.patt: %pattern_type.f6d = value_binding_pattern e4 [concrete]
// CHECK:STDOUT:   %tuple.type.ee2: type = tuple_type (auto, %i32, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.fdf: type = pattern_type %tuple.type.ee2 [concrete]
// CHECK:STDOUT:   %.989: %pattern_type.fdf = tuple_pattern (%c4.patt, %d4.patt, %e4.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.5ae: type = tuple_type (%empty_struct_type, bool, %tuple.type.ee2) [concrete]
// CHECK:STDOUT:   %pattern_type.06e: type = pattern_type %tuple.type.5ae [concrete]
// CHECK:STDOUT:   %.be4: %pattern_type.06e = tuple_pattern (%a4.patt, %b4.patt, %.989) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc6_67.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_72.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_76.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_77: %tuple.type.980 = tuple_literal (%.loc6_72.1, %.loc6_76.1) [concrete = constants.%tuple.a1e]
// CHECK:STDOUT:   %.loc6_78: %tuple.type.ab5 = tuple_literal (%.loc6_67.1, %.loc6_77) [concrete = constants.%tuple.a8b]
// CHECK:STDOUT:   %empty_struct.loc6_67: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_67.2: %empty_struct_type = converted %.loc6_67.1, %empty_struct.loc6_67 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %a1: %empty_struct_type = wrapper_binding a1, %.loc6_67.2
// CHECK:STDOUT:   %empty_tuple.loc6: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_72.2: %empty_tuple.type = converted %.loc6_72.1, %empty_tuple.loc6 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %b1: %empty_tuple.type = wrapper_binding b1, %.loc6_72.2
// CHECK:STDOUT:   %empty_struct.loc6_76: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_76.2: %empty_struct_type = converted %.loc6_76.1, %empty_struct.loc6_76 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %c1: %empty_struct_type = wrapper_binding c1, %.loc6_76.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a1.patt: %pattern_type.f6d = value_binding_pattern a1 [concrete = constants.%a1.patt]
// CHECK:STDOUT:     %b1.patt: %pattern_type.f6d = value_binding_pattern b1 [concrete = constants.%b1.patt]
// CHECK:STDOUT:     %c1.patt: %pattern_type.f6d = value_binding_pattern c1 [concrete = constants.%c1.patt]
// CHECK:STDOUT:     %.loc6_60: %pattern_type.439 = tuple_pattern (%b1.patt, %c1.patt) [concrete = constants.%.fdd]
// CHECK:STDOUT:     %.loc6_61: %pattern_type.220 = tuple_pattern (%a1.patt, %.loc6_60) [concrete = constants.%.50b]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc7_67.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_72.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:   %.loc7_80: %tuple.type.445 = tuple_literal (%.loc7_72.1, %false) [concrete = constants.%tuple.87b]
// CHECK:STDOUT:   %.loc7_81: %tuple.type.018 = tuple_literal (%.loc7_67.1, %.loc7_80) [concrete = constants.%tuple.c33]
// CHECK:STDOUT:   %empty_struct.loc7_67: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_67.2: %empty_struct_type = converted %.loc7_67.1, %empty_struct.loc7_67 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %a2: %empty_struct_type = wrapper_binding a2, %.loc7_67.2
// CHECK:STDOUT:   %empty_struct.loc7_72: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_72.2: %empty_struct_type = converted %.loc7_72.1, %empty_struct.loc7_72 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %b2: %empty_struct_type = wrapper_binding b2, %.loc7_72.2
// CHECK:STDOUT:   %.loc7_56: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %c2: bool = wrapper_binding c2, %false
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a2.patt: %pattern_type.f6d = value_binding_pattern a2 [concrete = constants.%a2.patt]
// CHECK:STDOUT:     %b2.patt: %pattern_type.f6d = value_binding_pattern b2 [concrete = constants.%b2.patt]
// CHECK:STDOUT:     %c2.patt: %pattern_type.831 = value_binding_pattern c2 [concrete = constants.%c2.patt]
// CHECK:STDOUT:     %.loc7_60: %pattern_type.d80 = tuple_pattern (%b2.patt, %c2.patt) [concrete = constants.%.94f]
// CHECK:STDOUT:     %.loc7_61: %pattern_type.f5b = tuple_pattern (%a2.patt, %.loc7_60) [concrete = constants.%.14c]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.ref.loc8: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc8_101.1: ref %tuple.type.874 = temporary_storage
// CHECK:STDOUT:   %F.call.loc8: init %tuple.type.874 to %.loc8_101.1 = call %F.ref.loc8()
// CHECK:STDOUT:   %.loc8_101.2: ref %tuple.type.874 = temporary %.loc8_101.1, %F.call.loc8
// CHECK:STDOUT:   %tuple.elem0.loc8_101.1: ref %empty_struct_type = tuple_access %.loc8_101.2, element0
// CHECK:STDOUT:   %tuple.elem1.loc8_101.1: ref bool = tuple_access %.loc8_101.2, element1
// CHECK:STDOUT:   %tuple.elem2.loc8_101.1: ref %tuple.type.649 = tuple_access %.loc8_101.2, element2
// CHECK:STDOUT:   %empty_struct.loc8_101.1: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc8_101.3: %empty_struct_type = converted %tuple.elem0.loc8_101.1, %empty_struct.loc8_101.1 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %a3: %empty_struct_type = wrapper_binding a3, %.loc8_101.3
// CHECK:STDOUT:   %.loc8_101.4: bool = acquire_value %tuple.elem1.loc8_101.1
// CHECK:STDOUT:   %b3: bool = wrapper_binding b3, %.loc8_101.4
// CHECK:STDOUT:   %tuple.elem0.loc8_101.2: ref %empty_struct_type = tuple_access %tuple.elem2.loc8_101.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc8_101.2: ref %i32 = tuple_access %tuple.elem2.loc8_101.1, element1
// CHECK:STDOUT:   %tuple.elem2.loc8_101.2: ref %empty_tuple.type = tuple_access %tuple.elem2.loc8_101.1, element2
// CHECK:STDOUT:   %empty_struct.loc8_101.2: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc8_101.5: %empty_struct_type = converted %tuple.elem0.loc8_101.2, %empty_struct.loc8_101.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %c3: %empty_struct_type = wrapper_binding c3, %.loc8_101.5
// CHECK:STDOUT:   %.loc8_101.6: %i32 = acquire_value %tuple.elem1.loc8_101.2
// CHECK:STDOUT:   %d3: %i32 = wrapper_binding d3, %.loc8_101.6
// CHECK:STDOUT:   %empty_tuple.loc8: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc8_101.7: %empty_tuple.type = converted %tuple.elem2.loc8_101.2, %empty_tuple.loc8 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %e3: %empty_tuple.type = wrapper_binding e3, %.loc8_101.7
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a3.patt: %pattern_type.f6d = value_binding_pattern a3 [concrete = constants.%a3.patt]
// CHECK:STDOUT:     %b3.patt: %pattern_type.f6d = value_binding_pattern b3 [concrete = constants.%b3.patt]
// CHECK:STDOUT:     %c3.patt: %pattern_type.f6d = value_binding_pattern c3 [concrete = constants.%c3.patt]
// CHECK:STDOUT:     %d3.patt: %pattern_type.f6d = value_binding_pattern d3 [concrete = constants.%d3.patt]
// CHECK:STDOUT:     %e3.patt: %pattern_type.f6d = value_binding_pattern e3 [concrete = constants.%e3.patt]
// CHECK:STDOUT:     %.loc8_94: %pattern_type.6a2 = tuple_pattern (%c3.patt, %d3.patt, %e3.patt) [concrete = constants.%.f92]
// CHECK:STDOUT:     %.loc8_95: %pattern_type.af0 = tuple_pattern (%a3.patt, %b3.patt, %.loc8_94) [concrete = constants.%.543]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %F.ref.loc9: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc9_98.1: ref %tuple.type.874 = temporary_storage
// CHECK:STDOUT:   %F.call.loc9: init %tuple.type.874 to %.loc9_98.1 = call %F.ref.loc9()
// CHECK:STDOUT:   %.loc9_98.2: ref %tuple.type.874 = temporary %.loc9_98.1, %F.call.loc9
// CHECK:STDOUT:   %tuple.elem0.loc9_98.1: ref %empty_struct_type = tuple_access %.loc9_98.2, element0
// CHECK:STDOUT:   %tuple.elem1.loc9_98.1: ref bool = tuple_access %.loc9_98.2, element1
// CHECK:STDOUT:   %tuple.elem2.loc9_98.1: ref %tuple.type.649 = tuple_access %.loc9_98.2, element2
// CHECK:STDOUT:   %empty_struct.loc9_98.1: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc9_98.3: %empty_struct_type = converted %tuple.elem0.loc9_98.1, %empty_struct.loc9_98.1 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc9_22.1: type = splice_block %.loc9_22.3 [concrete = constants.%empty_struct_type] {
// CHECK:STDOUT:     %.loc9_22.2: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc9_22.3: type = converted %.loc9_22.2, constants.%empty_struct_type [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a4: %empty_struct_type = wrapper_binding a4, %.loc9_98.3
// CHECK:STDOUT:   %.loc9_98.4: bool = acquire_value %tuple.elem1.loc9_98.1
// CHECK:STDOUT:   %.loc9_36: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %b4: bool = wrapper_binding b4, %.loc9_98.4
// CHECK:STDOUT:   %tuple.elem0.loc9_98.2: ref %empty_struct_type = tuple_access %tuple.elem2.loc9_98.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc9_98.2: ref %i32 = tuple_access %tuple.elem2.loc9_98.1, element1
// CHECK:STDOUT:   %tuple.elem2.loc9_98.2: ref %empty_tuple.type = tuple_access %tuple.elem2.loc9_98.1, element2
// CHECK:STDOUT:   %empty_struct.loc9_98.2: %empty_struct_type = struct_value () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc9_98.5: %empty_struct_type = converted %tuple.elem0.loc9_98.2, %empty_struct.loc9_98.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %c4: %empty_struct_type = wrapper_binding c4, %.loc9_98.5
// CHECK:STDOUT:   %.loc9_98.6: %i32 = acquire_value %tuple.elem1.loc9_98.2
// CHECK:STDOUT:   %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %d4: %i32 = wrapper_binding d4, %.loc9_98.6
// CHECK:STDOUT:   %empty_tuple.loc9: %empty_tuple.type = tuple_value () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc9_98.7: %empty_tuple.type = converted %tuple.elem2.loc9_98.2, %empty_tuple.loc9 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %e4: %empty_tuple.type = wrapper_binding e4, %.loc9_98.7
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a4.patt: %pattern_type.a96 = value_binding_pattern a4 [concrete = constants.%a4.patt]
// CHECK:STDOUT:     %b4.patt: %pattern_type.831 = value_binding_pattern b4 [concrete = constants.%b4.patt]
// CHECK:STDOUT:     %c4.patt: %pattern_type.f6d = value_binding_pattern c4 [concrete = constants.%c4.patt]
// CHECK:STDOUT:     %d4.patt: %pattern_type.d94 = value_binding_pattern d4 [concrete = constants.%d4.patt]
// CHECK:STDOUT:     %e4.patt: %pattern_type.f6d = value_binding_pattern e4 [concrete = constants.%e4.patt]
// CHECK:STDOUT:     %.loc9_91: %pattern_type.fdf = tuple_pattern (%c4.patt, %d4.patt, %e4.patt) [concrete = constants.%.989]
// CHECK:STDOUT:     %.loc9_92: %pattern_type.06e = tuple_pattern (%a4.patt, %b4.patt, %.loc9_91) [concrete = constants.%.be4]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.2(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.3(%self.param: ref %i32.builtin) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.4(%self.param: ref %i32) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.5(%self.param: ref %empty_tuple.type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.6(%self.param: ref %tuple.type.649) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_98.7(%self.param: ref %tuple.type.874) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: --- nested_tuple_pattern_var.carbon = $nested_tuple_pattern_var
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %empty_tuple: %empty_tuple.type = tuple_value () [concrete]
// CHECK:STDOUT:   %tuple.type.649: type = tuple_type (%empty_struct_type, %i32, %empty_tuple.type) [concrete]
// CHECK:STDOUT:   %tuple.type.874: type = tuple_type (%empty_struct_type, bool, %tuple.type.649) [concrete]
// CHECK:STDOUT:   %F.type: type = fn_type @F [concrete]
// CHECK:STDOUT:   %F: %F.type = struct_value () [concrete]
// CHECK:STDOUT:   %i32.builtin: type = int_type signed, %int_32 [concrete]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete]
// CHECK:STDOUT:   %Copy.type: type = facet_type <@Copy> [concrete]
// CHECK:STDOUT:   %Copy.impl_witness.9c1: <witness> = impl_witness imports.%Copy.impl_witness_table.296 [concrete]
// CHECK:STDOUT:   %Copy.facet: %Copy.type = facet_value bool, (%Copy.impl_witness.9c1) [concrete]
// CHECK:STDOUT:   %Copy.WithSelf.Op.type.93a: type = fn_type @Copy.WithSelf.Op, @Copy.WithSelf(%Copy.facet) [concrete]
// CHECK:STDOUT:   %.41cf: type = fn_type_with_self_type %Copy.WithSelf.Op.type.93a, %Copy.facet [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.type: type = fn_type @bool.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op: %bool.as.Copy.impl.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.831: type = pattern_type bool [concrete]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.bound: <bound method> = bound_method %false, %bool.as.Copy.impl.Op [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %pattern_type.f6d: type = pattern_type auto [concrete]
// CHECK:STDOUT:   %a1.patt: %pattern_type.f6d = ref_binding_pattern a1 [concrete]
// CHECK:STDOUT:   %b1.patt: %pattern_type.f6d = ref_binding_pattern b1 [concrete]
// CHECK:STDOUT:   %c1.patt: %pattern_type.f6d = ref_binding_pattern c1 [concrete]
// CHECK:STDOUT:   %tuple.type.dd4: type = tuple_type (auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.439: type = pattern_type %tuple.type.dd4 [concrete]
// CHECK:STDOUT:   %.99e: %pattern_type.439 = tuple_pattern (%b1.patt, %c1.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.7e6: type = tuple_type (auto, %tuple.type.dd4) [concrete]
// CHECK:STDOUT:   %pattern_type.220: type = pattern_type %tuple.type.7e6 [concrete]
// CHECK:STDOUT:   %.ca1: %pattern_type.220 = tuple_pattern (%a1.patt, %.99e) [concrete]
// CHECK:STDOUT:   %.var_patt.419: %pattern_type.220 = var_pattern %.ca1 [concrete]
// CHECK:STDOUT:   %tuple.type.980: type = tuple_type (%empty_tuple.type, %empty_struct_type) [concrete]
// CHECK:STDOUT:   %tuple.a1e: %tuple.type.980 = tuple_value (%empty_tuple, %empty_struct) [concrete]
// CHECK:STDOUT:   %tuple.type.ab5: type = tuple_type (%empty_struct_type, %tuple.type.980) [concrete]
// CHECK:STDOUT:   %tuple.a8b: %tuple.type.ab5 = tuple_value (%empty_struct, %tuple.a1e) [concrete]
// CHECK:STDOUT:   %a2.patt: %pattern_type.f6d = ref_binding_pattern a2 [concrete]
// CHECK:STDOUT:   %b2.patt: %pattern_type.f6d = ref_binding_pattern b2 [concrete]
// CHECK:STDOUT:   %c2.patt: %pattern_type.831 = ref_binding_pattern c2 [concrete]
// CHECK:STDOUT:   %tuple.type.e99: type = tuple_type (auto, bool) [concrete]
// CHECK:STDOUT:   %pattern_type.d80: type = pattern_type %tuple.type.e99 [concrete]
// CHECK:STDOUT:   %.16b: %pattern_type.d80 = tuple_pattern (%b2.patt, %c2.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.e58: type = tuple_type (auto, %tuple.type.e99) [concrete]
// CHECK:STDOUT:   %pattern_type.f5b: type = pattern_type %tuple.type.e58 [concrete]
// CHECK:STDOUT:   %.0ff: %pattern_type.f5b = tuple_pattern (%a2.patt, %.16b) [concrete]
// CHECK:STDOUT:   %.var_patt.d1a: %pattern_type.f5b = var_pattern %.0ff [concrete]
// CHECK:STDOUT:   %tuple.type.445: type = tuple_type (%empty_struct_type, bool) [concrete]
// CHECK:STDOUT:   %tuple.87b: %tuple.type.445 = tuple_value (%empty_struct, %false) [concrete]
// CHECK:STDOUT:   %tuple.type.018: type = tuple_type (%empty_struct_type, %tuple.type.445) [concrete]
// CHECK:STDOUT:   %tuple.c33: %tuple.type.018 = tuple_value (%empty_struct, %tuple.87b) [concrete]
// CHECK:STDOUT:   %a3.patt: %pattern_type.f6d = ref_binding_pattern a3 [concrete]
// CHECK:STDOUT:   %b3.patt: %pattern_type.f6d = ref_binding_pattern b3 [concrete]
// CHECK:STDOUT:   %c3.patt: %pattern_type.f6d = ref_binding_pattern c3 [concrete]
// CHECK:STDOUT:   %d3.patt: %pattern_type.f6d = ref_binding_pattern d3 [concrete]
// CHECK:STDOUT:   %e3.patt: %pattern_type.f6d = ref_binding_pattern e3 [concrete]
// CHECK:STDOUT:   %tuple.type.89a: type = tuple_type (auto, auto, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.6a2: type = pattern_type %tuple.type.89a [concrete]
// CHECK:STDOUT:   %.0a0: %pattern_type.6a2 = tuple_pattern (%c3.patt, %d3.patt, %e3.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.f21: type = tuple_type (auto, auto, %tuple.type.89a) [concrete]
// CHECK:STDOUT:   %pattern_type.af0: type = pattern_type %tuple.type.f21 [concrete]
// CHECK:STDOUT:   %.4af: %pattern_type.af0 = tuple_pattern (%a3.patt, %b3.patt, %.0a0) [concrete]
// CHECK:STDOUT:   %.var_patt.a12: %pattern_type.af0 = var_pattern %.4af [concrete]
// CHECK:STDOUT:   %pattern_type.a96: type = pattern_type %empty_struct_type [concrete]
// CHECK:STDOUT:   %a4.patt: %pattern_type.a96 = ref_binding_pattern a4 [concrete]
// CHECK:STDOUT:   %b4.patt: %pattern_type.831 = ref_binding_pattern b4 [concrete]
// CHECK:STDOUT:   %c4.patt: %pattern_type.f6d = ref_binding_pattern c4 [concrete]
// CHECK:STDOUT:   %d4.patt: %pattern_type.d94 = ref_binding_pattern d4 [concrete]
// CHECK:STDOUT:   %e4.patt: %pattern_type.f6d = ref_binding_pattern e4 [concrete]
// CHECK:STDOUT:   %tuple.type.ee2: type = tuple_type (auto, %i32, auto) [concrete]
// CHECK:STDOUT:   %pattern_type.fdf: type = pattern_type %tuple.type.ee2 [concrete]
// CHECK:STDOUT:   %.2f9: %pattern_type.fdf = tuple_pattern (%c4.patt, %d4.patt, %e4.patt) [concrete]
// CHECK:STDOUT:   %tuple.type.5ae: type = tuple_type (%empty_struct_type, bool, %tuple.type.ee2) [concrete]
// CHECK:STDOUT:   %pattern_type.06e: type = pattern_type %tuple.type.5ae [concrete]
// CHECK:STDOUT:   %.7ef: %pattern_type.06e = tuple_pattern (%a4.patt, %b4.patt, %.2f9) [concrete]
// CHECK:STDOUT:   %.var_patt.86c: %pattern_type.06e = var_pattern %.7ef [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.9c3: %bool.as.Copy.impl.Op.type = import_ref Core//prelude/parts/copy, loc{{\d+_\d+}}, loaded [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %Copy.impl_witness_table.296 = impl_witness_table (%Core.import_ref.9c3), @bool.as.Copy.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @G() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.var.loc6: ref %tuple.type.ab5 = var_storage %.var_patt.loc6
// CHECK:STDOUT:   %.loc6_67.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_72.1: %empty_tuple.type = tuple_literal () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_76.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_77.1: %tuple.type.980 = tuple_literal (%.loc6_72.1, %.loc6_76.1) [concrete = constants.%tuple.a1e]
// CHECK:STDOUT:   %.loc6_78.1: %tuple.type.ab5 = tuple_literal (%.loc6_67.1, %.loc6_77.1) [concrete = constants.%tuple.a8b]
// CHECK:STDOUT:   %tuple.elem0.loc6_78: ref %empty_struct_type = tuple_access %.var.loc6, element0
// CHECK:STDOUT:   %.loc6_67.2: init %empty_struct_type to %tuple.elem0.loc6_78 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_78.2: init %empty_struct_type = converted %.loc6_67.1, %.loc6_67.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_78.3: init %empty_struct_type to %tuple.elem0.loc6_78 = in_place_init %.loc6_78.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %tuple.elem1.loc6_78: ref %tuple.type.980 = tuple_access %.var.loc6, element1
// CHECK:STDOUT:   %tuple.elem0.loc6_77: ref %empty_tuple.type = tuple_access %tuple.elem1.loc6_78, element0
// CHECK:STDOUT:   %.loc6_72.2: init %empty_tuple.type to %tuple.elem0.loc6_77 = tuple_init () [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_77.2: init %empty_tuple.type = converted %.loc6_72.1, %.loc6_72.2 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %.loc6_77.3: init %empty_tuple.type to %tuple.elem0.loc6_77 = in_place_init %.loc6_77.2 [concrete = constants.%empty_tuple]
// CHECK:STDOUT:   %tuple.elem1.loc6_77: ref %empty_struct_type = tuple_access %tuple.elem1.loc6_78, element1
// CHECK:STDOUT:   %.loc6_76.2: init %empty_struct_type to %tuple.elem1.loc6_77 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_77.4: init %empty_struct_type = converted %.loc6_76.1, %.loc6_76.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_77.5: init %empty_struct_type to %tuple.elem1.loc6_77 = in_place_init %.loc6_77.4 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc6_77.6: init %tuple.type.980 to %tuple.elem1.loc6_78 = tuple_init (%.loc6_77.3, %.loc6_77.5) [concrete = constants.%tuple.a1e]
// CHECK:STDOUT:   %.loc6_78.4: init %tuple.type.980 = converted %.loc6_77.1, %.loc6_77.6 [concrete = constants.%tuple.a1e]
// CHECK:STDOUT:   %.loc6_78.5: init %tuple.type.ab5 to %.var.loc6 = tuple_init (%.loc6_78.3, %.loc6_78.4) [concrete = constants.%tuple.a8b]
// CHECK:STDOUT:   %.loc6_5: init %tuple.type.ab5 = converted %.loc6_78.1, %.loc6_78.5 [concrete = constants.%tuple.a8b]
// CHECK:STDOUT:   assign %.var.loc6, %.loc6_5
// CHECK:STDOUT:   %tuple.elem0.loc6_5.1: ref %empty_struct_type = tuple_access %.var.loc6, element0
// CHECK:STDOUT:   %tuple.elem1.loc6_5.1: ref %tuple.type.980 = tuple_access %.var.loc6, element1
// CHECK:STDOUT:   %a1: ref %empty_struct_type = wrapper_binding a1, %tuple.elem0.loc6_5.1
// CHECK:STDOUT:   %tuple.elem0.loc6_5.2: ref %empty_tuple.type = tuple_access %tuple.elem1.loc6_5.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc6_5.2: ref %empty_struct_type = tuple_access %tuple.elem1.loc6_5.1, element1
// CHECK:STDOUT:   %b1: ref %empty_tuple.type = wrapper_binding b1, %tuple.elem0.loc6_5.2
// CHECK:STDOUT:   %c1: ref %empty_struct_type = wrapper_binding c1, %tuple.elem1.loc6_5.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a1.patt: %pattern_type.f6d = ref_binding_pattern a1 [concrete = constants.%a1.patt]
// CHECK:STDOUT:     %b1.patt: %pattern_type.f6d = ref_binding_pattern b1 [concrete = constants.%b1.patt]
// CHECK:STDOUT:     %c1.patt: %pattern_type.f6d = ref_binding_pattern c1 [concrete = constants.%c1.patt]
// CHECK:STDOUT:     %.loc6_60: %pattern_type.439 = tuple_pattern (%b1.patt, %c1.patt) [concrete = constants.%.99e]
// CHECK:STDOUT:     %.loc6_61: %pattern_type.220 = tuple_pattern (%a1.patt, %.loc6_60) [concrete = constants.%.ca1]
// CHECK:STDOUT:     %.var_patt.loc6: %pattern_type.220 = var_pattern %.loc6_61 [concrete = constants.%.var_patt.419]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc7: ref %tuple.type.018 = var_storage %.var_patt.loc7
// CHECK:STDOUT:   %.loc7_67.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_72.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %false: bool = bool_literal false [concrete = constants.%false]
// CHECK:STDOUT:   %.loc7_80.1: %tuple.type.445 = tuple_literal (%.loc7_72.1, %false) [concrete = constants.%tuple.87b]
// CHECK:STDOUT:   %.loc7_81.1: %tuple.type.018 = tuple_literal (%.loc7_67.1, %.loc7_80.1) [concrete = constants.%tuple.c33]
// CHECK:STDOUT:   %tuple.elem0.loc7_81: ref %empty_struct_type = tuple_access %.var.loc7, element0
// CHECK:STDOUT:   %.loc7_67.2: init %empty_struct_type to %tuple.elem0.loc7_81 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_81.2: init %empty_struct_type = converted %.loc7_67.1, %.loc7_67.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_81.3: init %empty_struct_type to %tuple.elem0.loc7_81 = in_place_init %.loc7_81.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %tuple.elem1.loc7_81: ref %tuple.type.445 = tuple_access %.var.loc7, element1
// CHECK:STDOUT:   %tuple.elem0.loc7_80: ref %empty_struct_type = tuple_access %tuple.elem1.loc7_81, element0
// CHECK:STDOUT:   %.loc7_72.2: init %empty_struct_type to %tuple.elem0.loc7_80 = struct_init () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_80.2: init %empty_struct_type = converted %.loc7_72.1, %.loc7_72.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc7_80.3: init %empty_struct_type to %tuple.elem0.loc7_80 = in_place_init %.loc7_80.2 [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %impl.elem0: %.41cf = impl_witness_access constants.%Copy.impl_witness.9c1, element0 [concrete = constants.%bool.as.Copy.impl.Op]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %false, %impl.elem0 [concrete = constants.%bool.as.Copy.impl.Op.bound]
// CHECK:STDOUT:   %bool.as.Copy.impl.Op.call: init bool = call %bound_method(%false) [concrete = constants.%false]
// CHECK:STDOUT:   %tuple.elem1.loc7_80: ref bool = tuple_access %tuple.elem1.loc7_81, element1
// CHECK:STDOUT:   %.loc7_80.4: init bool to %tuple.elem1.loc7_80 = in_place_init %bool.as.Copy.impl.Op.call [concrete = constants.%false]
// CHECK:STDOUT:   %.loc7_80.5: init %tuple.type.445 to %tuple.elem1.loc7_81 = tuple_init (%.loc7_80.3, %.loc7_80.4) [concrete = constants.%tuple.87b]
// CHECK:STDOUT:   %.loc7_81.4: init %tuple.type.445 = converted %.loc7_80.1, %.loc7_80.5 [concrete = constants.%tuple.87b]
// CHECK:STDOUT:   %.loc7_81.5: init %tuple.type.018 to %.var.loc7 = tuple_init (%.loc7_81.3, %.loc7_81.4) [concrete = constants.%tuple.c33]
// CHECK:STDOUT:   %.loc7_5: init %tuple.type.018 = converted %.loc7_81.1, %.loc7_81.5 [concrete = constants.%tuple.c33]
// CHECK:STDOUT:   assign %.var.loc7, %.loc7_5
// CHECK:STDOUT:   %tuple.elem0.loc7_5.1: ref %empty_struct_type = tuple_access %.var.loc7, element0
// CHECK:STDOUT:   %tuple.elem1.loc7_5.1: ref %tuple.type.445 = tuple_access %.var.loc7, element1
// CHECK:STDOUT:   %a2: ref %empty_struct_type = wrapper_binding a2, %tuple.elem0.loc7_5.1
// CHECK:STDOUT:   %tuple.elem0.loc7_5.2: ref %empty_struct_type = tuple_access %tuple.elem1.loc7_5.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc7_5.2: ref bool = tuple_access %tuple.elem1.loc7_5.1, element1
// CHECK:STDOUT:   %b2: ref %empty_struct_type = wrapper_binding b2, %tuple.elem0.loc7_5.2
// CHECK:STDOUT:   %.loc7_56: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %c2: ref bool = wrapper_binding c2, %tuple.elem1.loc7_5.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a2.patt: %pattern_type.f6d = ref_binding_pattern a2 [concrete = constants.%a2.patt]
// CHECK:STDOUT:     %b2.patt: %pattern_type.f6d = ref_binding_pattern b2 [concrete = constants.%b2.patt]
// CHECK:STDOUT:     %c2.patt: %pattern_type.831 = ref_binding_pattern c2 [concrete = constants.%c2.patt]
// CHECK:STDOUT:     %.loc7_60: %pattern_type.d80 = tuple_pattern (%b2.patt, %c2.patt) [concrete = constants.%.16b]
// CHECK:STDOUT:     %.loc7_61: %pattern_type.f5b = tuple_pattern (%a2.patt, %.loc7_60) [concrete = constants.%.0ff]
// CHECK:STDOUT:     %.var_patt.loc7: %pattern_type.f5b = var_pattern %.loc7_61 [concrete = constants.%.var_patt.d1a]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc8: ref %tuple.type.874 = var_storage %.var_patt.loc8
// CHECK:STDOUT:   %F.ref.loc8: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc8_5: ref %tuple.type.874 = splice_block %.var.loc8 {}
// CHECK:STDOUT:   %F.call.loc8: init %tuple.type.874 to %.loc8_5 = call %F.ref.loc8()
// CHECK:STDOUT:   assign %.var.loc8, %F.call.loc8
// CHECK:STDOUT:   %tuple.elem0.loc8_5.1: ref %empty_struct_type = tuple_access %.var.loc8, element0
// CHECK:STDOUT:   %tuple.elem1.loc8_5.1: ref bool = tuple_access %.var.loc8, element1
// CHECK:STDOUT:   %tuple.elem2.loc8_5.1: ref %tuple.type.649 = tuple_access %.var.loc8, element2
// CHECK:STDOUT:   %a3: ref %empty_struct_type = wrapper_binding a3, %tuple.elem0.loc8_5.1
// CHECK:STDOUT:   %b3: ref bool = wrapper_binding b3, %tuple.elem1.loc8_5.1
// CHECK:STDOUT:   %tuple.elem0.loc8_5.2: ref %empty_struct_type = tuple_access %tuple.elem2.loc8_5.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc8_5.2: ref %i32 = tuple_access %tuple.elem2.loc8_5.1, element1
// CHECK:STDOUT:   %tuple.elem2.loc8_5.2: ref %empty_tuple.type = tuple_access %tuple.elem2.loc8_5.1, element2
// CHECK:STDOUT:   %c3: ref %empty_struct_type = wrapper_binding c3, %tuple.elem0.loc8_5.2
// CHECK:STDOUT:   %d3: ref %i32 = wrapper_binding d3, %tuple.elem1.loc8_5.2
// CHECK:STDOUT:   %e3: ref %empty_tuple.type = wrapper_binding e3, %tuple.elem2.loc8_5.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a3.patt: %pattern_type.f6d = ref_binding_pattern a3 [concrete = constants.%a3.patt]
// CHECK:STDOUT:     %b3.patt: %pattern_type.f6d = ref_binding_pattern b3 [concrete = constants.%b3.patt]
// CHECK:STDOUT:     %c3.patt: %pattern_type.f6d = ref_binding_pattern c3 [concrete = constants.%c3.patt]
// CHECK:STDOUT:     %d3.patt: %pattern_type.f6d = ref_binding_pattern d3 [concrete = constants.%d3.patt]
// CHECK:STDOUT:     %e3.patt: %pattern_type.f6d = ref_binding_pattern e3 [concrete = constants.%e3.patt]
// CHECK:STDOUT:     %.loc8_94: %pattern_type.6a2 = tuple_pattern (%c3.patt, %d3.patt, %e3.patt) [concrete = constants.%.0a0]
// CHECK:STDOUT:     %.loc8_95: %pattern_type.af0 = tuple_pattern (%a3.patt, %b3.patt, %.loc8_94) [concrete = constants.%.4af]
// CHECK:STDOUT:     %.var_patt.loc8: %pattern_type.af0 = var_pattern %.loc8_95 [concrete = constants.%.var_patt.a12]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.var.loc9: ref %tuple.type.874 = var_storage %.var_patt.loc9
// CHECK:STDOUT:   %F.ref.loc9: %F.type = name_ref F, file.%F.decl [concrete = constants.%F]
// CHECK:STDOUT:   %.loc9_5: ref %tuple.type.874 = splice_block %.var.loc9 {}
// CHECK:STDOUT:   %F.call.loc9: init %tuple.type.874 to %.loc9_5 = call %F.ref.loc9()
// CHECK:STDOUT:   assign %.var.loc9, %F.call.loc9
// CHECK:STDOUT:   %tuple.elem0.loc9_5.1: ref %empty_struct_type = tuple_access %.var.loc9, element0
// CHECK:STDOUT:   %tuple.elem1.loc9_5.1: ref bool = tuple_access %.var.loc9, element1
// CHECK:STDOUT:   %tuple.elem2.loc9_5.1: ref %tuple.type.649 = tuple_access %.var.loc9, element2
// CHECK:STDOUT:   %.loc9_22.1: type = splice_block %.loc9_22.3 [concrete = constants.%empty_struct_type] {
// CHECK:STDOUT:     %.loc9_22.2: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:     %.loc9_22.3: type = converted %.loc9_22.2, constants.%empty_struct_type [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a4: ref %empty_struct_type = wrapper_binding a4, %tuple.elem0.loc9_5.1
// CHECK:STDOUT:   %.loc9_36: type = type_literal bool [concrete = bool]
// CHECK:STDOUT:   %b4: ref bool = wrapper_binding b4, %tuple.elem1.loc9_5.1
// CHECK:STDOUT:   %tuple.elem0.loc9_5.2: ref %empty_struct_type = tuple_access %tuple.elem2.loc9_5.1, element0
// CHECK:STDOUT:   %tuple.elem1.loc9_5.2: ref %i32 = tuple_access %tuple.elem2.loc9_5.1, element1
// CHECK:STDOUT:   %tuple.elem2.loc9_5.2: ref %empty_tuple.type = tuple_access %tuple.elem2.loc9_5.1, element2
// CHECK:STDOUT:   %c4: ref %empty_struct_type = wrapper_binding c4, %tuple.elem0.loc9_5.2
// CHECK:STDOUT:   %i32: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %d4: ref %i32 = wrapper_binding d4, %tuple.elem1.loc9_5.2
// CHECK:STDOUT:   %e4: ref %empty_tuple.type = wrapper_binding e4, %tuple.elem2.loc9_5.2
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a4.patt: %pattern_type.a96 = ref_binding_pattern a4 [concrete = constants.%a4.patt]
// CHECK:STDOUT:     %b4.patt: %pattern_type.831 = ref_binding_pattern b4 [concrete = constants.%b4.patt]
// CHECK:STDOUT:     %c4.patt: %pattern_type.f6d = ref_binding_pattern c4 [concrete = constants.%c4.patt]
// CHECK:STDOUT:     %d4.patt: %pattern_type.d94 = ref_binding_pattern d4 [concrete = constants.%d4.patt]
// CHECK:STDOUT:     %e4.patt: %pattern_type.f6d = ref_binding_pattern e4 [concrete = constants.%e4.patt]
// CHECK:STDOUT:     %.loc9_91: %pattern_type.fdf = tuple_pattern (%c4.patt, %d4.patt, %e4.patt) [concrete = constants.%.2f9]
// CHECK:STDOUT:     %.loc9_92: %pattern_type.06e = tuple_pattern (%a4.patt, %b4.patt, %.loc9_91) [concrete = constants.%.7ef]
// CHECK:STDOUT:     %.var_patt.loc9: %pattern_type.06e = var_pattern %.loc9_92 [concrete = constants.%.var_patt.86c]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.1(%self.param: ref %empty_struct_type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.2(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.3(%self.param: ref %i32.builtin) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.4(%self.param: ref %i32) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.5(%self.param: ref %empty_tuple.type) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.6(%self.param: ref %tuple.type.649) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc9_5.7(%self.param: ref %tuple.type.874) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc7_5.1(%self.param: ref %tuple.type.445) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc7_5.2(%self.param: ref %tuple.type.018) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc6_5.1(%self.param: ref %tuple.type.980) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc6_5.2(%self.param: ref %tuple.type.ab5) = "no_op";
// CHECK:STDOUT:
