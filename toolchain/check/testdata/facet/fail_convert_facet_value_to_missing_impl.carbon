// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// TODO: Add ranges and switch to "--dump-sem-ir-ranges=only".
// EXTRA-ARGS: --dump-sem-ir-ranges=if-present
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/fail_convert_facet_value_to_missing_impl.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/fail_convert_facet_value_to_missing_impl.carbon

interface Eats {}
interface Animal {}

fn Feed[T: Eats](unused e: T) {}

// CHECK:STDERR:        ╭─┤ fail_convert_facet_value_to_missing_impl.carbon:[[@LINE+14]]:36
// CHECK:STDERR:        │ fn Feed[T: Eats](unused e: T) {}
// CHECK:STDERR:        ·    ──┬─
// CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
// CHECK:STDERR:        ·         │ [DeductionGenericHere]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ fn HandleAnimal[T: Animal](a: T) { Feed(a); }
// CHECK:STDERR:        ·                                    ┳━━━━━━
// CHECK:STDERR:        ·                                    ┗━━┫ error: cannot convert type `T` that
// CHECK:STDERR:        ·                                       ┃        implements `Animal` into type
// CHECK:STDERR:        ·                                       ┃        implementing `Eats`
// CHECK:STDERR:        ·                                       ┃        [ConversionFailureFacetToFacet]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn HandleAnimal[T: Animal](a: T) { Feed(a); }

// CHECK:STDOUT: --- fail_convert_facet_value_to_missing_impl.carbon = $fail_convert_facet_value_to_missing_impl
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Eats.type: type = facet_type <@Eats> [concrete]
// CHECK:STDOUT:   %Self.045: %Eats.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %Animal.type: type = facet_type <@Animal> [concrete]
// CHECK:STDOUT:   %Self.a99: %Animal.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %.Self.frozen: type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.39e: type = pattern_type %Eats.type [concrete]
// CHECK:STDOUT:   %T.patt.973: %pattern_type.39e = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.1cf: %Eats.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.f13: type = facet_access_type %T.1cf [symbolic]
// CHECK:STDOUT:   %pattern_type.1fc: type = pattern_type %T.as_type.f13 [symbolic]
// CHECK:STDOUT:   %e.param_patt: %pattern_type.1fc = value_param_pattern [symbolic]
// CHECK:STDOUT:   %e.patt: %pattern_type.1fc = wrapper_binding_pattern e, %e.param_patt [symbolic]
// CHECK:STDOUT:   %Feed.type: type = fn_type @Feed [concrete]
// CHECK:STDOUT:   %Feed: %Feed.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.118: <witness> = require_complete_type %T.as_type.f13 [symbolic]
// CHECK:STDOUT:   %pattern_type.fb2: type = pattern_type %Animal.type [concrete]
// CHECK:STDOUT:   %T.patt.a68: %pattern_type.fb2 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.5fc: %Animal.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.df3: type = facet_access_type %T.5fc [symbolic]
// CHECK:STDOUT:   %pattern_type.03f: type = pattern_type %T.as_type.df3 [symbolic]
// CHECK:STDOUT:   %a.param_patt: %pattern_type.03f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %a.patt: %pattern_type.03f = wrapper_binding_pattern a, %a.param_patt [symbolic]
// CHECK:STDOUT:   %HandleAnimal.type: type = fn_type @HandleAnimal [concrete]
// CHECK:STDOUT:   %HandleAnimal: %HandleAnimal.type = struct_value () [concrete]
// CHECK:STDOUT:   %require_complete.fdf: <witness> = require_complete_type %T.as_type.df3 [symbolic]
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
// CHECK:STDOUT:     .Eats = %Eats.decl
// CHECK:STDOUT:     .Animal = %Animal.decl
// CHECK:STDOUT:     .Feed = %Feed.decl
// CHECK:STDOUT:     .HandleAnimal = %HandleAnimal.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Eats.decl: type = interface_decl @Eats [concrete = constants.%Eats.type] {} {}
// CHECK:STDOUT:   %Animal.decl: type = interface_decl @Animal [concrete = constants.%Animal.type] {} {}
// CHECK:STDOUT:   %Feed.decl: %Feed.type = fn_decl @Feed [concrete = constants.%Feed] {
// CHECK:STDOUT:     %T.patt.loc18_10.1: %pattern_type.39e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc18_10.2 (constants.%T.patt.973)]
// CHECK:STDOUT:     %e.param_patt.loc18_26.1: @Feed.%pattern_type (%pattern_type.1fc) = value_param_pattern [symbolic = %e.param_patt.loc18_26.2 (constants.%e.param_patt)]
// CHECK:STDOUT:     %e.patt.loc18_26.1: @Feed.%pattern_type (%pattern_type.1fc) = wrapper_binding_pattern e, %e.param_patt.loc18_26.1 [symbolic = %e.patt.loc18_26.2 (constants.%e.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc18_12: type = splice_block %Eats.ref [concrete = constants.%Eats.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Eats.ref: type = name_ref Eats, file.%Eats.decl [concrete = constants.%Eats.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc18_10.2: %Eats.type = symbolic_binding T, 0 [symbolic = %T.loc18_10.1 (constants.%T.1cf)]
// CHECK:STDOUT:     %e.param: @Feed.%T.as_type.loc18_28.1 (%T.as_type.f13) = value_param call_param0
// CHECK:STDOUT:     %.loc18_28.1: type = splice_block %.loc18_28.2 [symbolic = %T.as_type.loc18_28.1 (constants.%T.as_type.f13)] {
// CHECK:STDOUT:       %T.ref: %Eats.type = name_ref T, %T.loc18_10.2 [symbolic = %T.loc18_10.1 (constants.%T.1cf)]
// CHECK:STDOUT:       %T.as_type.loc18_28.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc18_28.1 (constants.%T.as_type.f13)]
// CHECK:STDOUT:       %.loc18_28.2: type = converted %T.ref, %T.as_type.loc18_28.2 [symbolic = %T.as_type.loc18_28.1 (constants.%T.as_type.f13)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %e: @Feed.%T.as_type.loc18_28.1 (%T.as_type.f13) = wrapper_binding e, %e.param
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %HandleAnimal.decl: %HandleAnimal.type = fn_decl @HandleAnimal [concrete = constants.%HandleAnimal] {
// CHECK:STDOUT:     %T.patt.loc34_18.1: %pattern_type.fb2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc34_18.2 (constants.%T.patt.a68)]
// CHECK:STDOUT:     %a.param_patt.loc34_29.1: @HandleAnimal.%pattern_type (%pattern_type.03f) = value_param_pattern [symbolic = %a.param_patt.loc34_29.2 (constants.%a.param_patt)]
// CHECK:STDOUT:     %a.patt.loc34_29.1: @HandleAnimal.%pattern_type (%pattern_type.03f) = wrapper_binding_pattern a, %a.param_patt.loc34_29.1 [symbolic = %a.patt.loc34_29.2 (constants.%a.patt)]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %.loc34_20: type = splice_block %Animal.ref [concrete = constants.%Animal.type] {
// CHECK:STDOUT:       %.Self.frozen: type = symbolic_binding .Self [symbolic_self = constants.%.Self.frozen]
// CHECK:STDOUT:       %Animal.ref: type = name_ref Animal, file.%Animal.decl [concrete = constants.%Animal.type]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %T.loc34_18.2: %Animal.type = symbolic_binding T, 0 [symbolic = %T.loc34_18.1 (constants.%T.5fc)]
// CHECK:STDOUT:     %a.param: @HandleAnimal.%T.as_type.loc34_31.1 (%T.as_type.df3) = value_param call_param0
// CHECK:STDOUT:     %.loc34_31.1: type = splice_block %.loc34_31.2 [symbolic = %T.as_type.loc34_31.1 (constants.%T.as_type.df3)] {
// CHECK:STDOUT:       %T.ref: %Animal.type = name_ref T, %T.loc34_18.2 [symbolic = %T.loc34_18.1 (constants.%T.5fc)]
// CHECK:STDOUT:       %T.as_type.loc34_31.2: type = facet_access_type %T.ref [symbolic = %T.as_type.loc34_31.1 (constants.%T.as_type.df3)]
// CHECK:STDOUT:       %.loc34_31.2: type = converted %T.ref, %T.as_type.loc34_31.2 [symbolic = %T.as_type.loc34_31.1 (constants.%T.as_type.df3)]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %a: @HandleAnimal.%T.as_type.loc34_31.1 (%T.as_type.df3) = wrapper_binding a, %a.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Eats {
// CHECK:STDOUT:   %Self: %Eats.type = symbolic_binding Self, 0 [symbolic = constants.%Self.045]
// CHECK:STDOUT:   %Eats.WithSelf.decl = interface_with_self_decl @Eats [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: interface @Animal {
// CHECK:STDOUT:   %Self: %Animal.type = symbolic_binding Self, 0 [symbolic = constants.%Self.a99]
// CHECK:STDOUT:   %Animal.WithSelf.decl = interface_with_self_decl @Animal [concrete]
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   .Self = %Self
// CHECK:STDOUT:   witness = ()
// CHECK:STDOUT:
// CHECK:STDOUT: !requires:
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @Feed(%T.loc18_10.2: %Eats.type) {
// CHECK:STDOUT:   %T.patt.loc18_10.2: %pattern_type.39e = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc18_10.2 (constants.%T.patt.973)]
// CHECK:STDOUT:   %T.loc18_10.1: %Eats.type = symbolic_binding T, 0 [symbolic = %T.loc18_10.1 (constants.%T.1cf)]
// CHECK:STDOUT:   %T.as_type.loc18_28.1: type = facet_access_type %T.loc18_10.1 [symbolic = %T.as_type.loc18_28.1 (constants.%T.as_type.f13)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.as_type.loc18_28.1 [symbolic = %pattern_type (constants.%pattern_type.1fc)]
// CHECK:STDOUT:   %e.param_patt.loc18_26.2: @Feed.%pattern_type (%pattern_type.1fc) = value_param_pattern [symbolic = %e.param_patt.loc18_26.2 (constants.%e.param_patt)]
// CHECK:STDOUT:   %e.patt.loc18_26.2: @Feed.%pattern_type (%pattern_type.1fc) = wrapper_binding_pattern e, %e.param_patt.loc18_26.2 [symbolic = %e.patt.loc18_26.2 (constants.%e.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.as_type.loc18_28.1 [symbolic = %require_complete (constants.%require_complete.118)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%e.param: @Feed.%T.as_type.loc18_28.1 (%T.as_type.f13)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @HandleAnimal(%T.loc34_18.2: %Animal.type) {
// CHECK:STDOUT:   %T.patt.loc34_18.2: %pattern_type.fb2 = symbolic_binding_pattern T, 0 [symbolic = %T.patt.loc34_18.2 (constants.%T.patt.a68)]
// CHECK:STDOUT:   %T.loc34_18.1: %Animal.type = symbolic_binding T, 0 [symbolic = %T.loc34_18.1 (constants.%T.5fc)]
// CHECK:STDOUT:   %T.as_type.loc34_31.1: type = facet_access_type %T.loc34_18.1 [symbolic = %T.as_type.loc34_31.1 (constants.%T.as_type.df3)]
// CHECK:STDOUT:   %pattern_type: type = pattern_type %T.as_type.loc34_31.1 [symbolic = %pattern_type (constants.%pattern_type.03f)]
// CHECK:STDOUT:   %a.param_patt.loc34_29.2: @HandleAnimal.%pattern_type (%pattern_type.03f) = value_param_pattern [symbolic = %a.param_patt.loc34_29.2 (constants.%a.param_patt)]
// CHECK:STDOUT:   %a.patt.loc34_29.2: @HandleAnimal.%pattern_type (%pattern_type.03f) = wrapper_binding_pattern a, %a.param_patt.loc34_29.2 [symbolic = %a.patt.loc34_29.2 (constants.%a.patt)]
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete: <witness> = require_complete_type %T.as_type.loc34_31.1 [symbolic = %require_complete (constants.%require_complete.fdf)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%a.param: @HandleAnimal.%T.as_type.loc34_31.1 (%T.as_type.df3)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %Feed.ref: %Feed.type = name_ref Feed, file.%Feed.decl [concrete = constants.%Feed]
// CHECK:STDOUT:     %a.ref: @HandleAnimal.%T.as_type.loc34_31.1 (%T.as_type.df3) = name_ref a, %a
// CHECK:STDOUT:     return
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Eats.WithSelf(constants.%Self.045) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Animal.WithSelf(constants.%Self.a99) {}
// CHECK:STDOUT:
// CHECK:STDOUT: specific @Feed(constants.%T.1cf) {
// CHECK:STDOUT:   %T.patt.loc18_10.2 => constants.%T.patt.973
// CHECK:STDOUT:   %T.loc18_10.1 => constants.%T.1cf
// CHECK:STDOUT:   %T.as_type.loc18_28.1 => constants.%T.as_type.f13
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.1fc
// CHECK:STDOUT:   %e.param_patt.loc18_26.2 => constants.%e.param_patt
// CHECK:STDOUT:   %e.patt.loc18_26.2 => constants.%e.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @HandleAnimal(constants.%T.5fc) {
// CHECK:STDOUT:   %T.patt.loc34_18.2 => constants.%T.patt.a68
// CHECK:STDOUT:   %T.loc34_18.1 => constants.%T.5fc
// CHECK:STDOUT:   %T.as_type.loc34_31.1 => constants.%T.as_type.df3
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.03f
// CHECK:STDOUT:   %a.param_patt.loc34_29.2 => constants.%a.param_patt
// CHECK:STDOUT:   %a.patt.loc34_29.2 => constants.%a.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
