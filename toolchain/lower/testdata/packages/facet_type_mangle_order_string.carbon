// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// EXTRA-ARGS: --mangle-string-fingerprint
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/packages/facet_type_mangle_order_string.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/packages/facet_type_mangle_order_string.carbon

// Tests that string-fingerprinted mangled names for multi-constraint facet
// types (including parameterized generic interfaces with variable-length
// encodings) and multi-witness facet values are independent of import order.
// All calls in `order_ij.carbon` and `order_ji.carbon` must match identically.

// --- i.carbon
package P library "i";

class A {}

interface I {
  let A: type;
  fn FI(self);
}

// --- j.carbon
package P library "j";

class B {}

interface J {
  let B: type;
  fn FJ(self);
}

// --- api.carbon
package P library "api";

export import library "i";
export import library "j";

interface G(T: type) {
  fn FG(self);
}

constraint Combined {
  extend require impls I & J;
}

class C {
  impl as I where .A = () {
    fn FI(unused self) {}
  }
  impl as J where .B = () {
    fn FJ(unused self) {}
  }
  impl as G(A) {
    fn FG(unused self) {}
  }
}

fn UseCombined[T: Combined](x: T) {
  x.(I.FI)();
  x.(J.FJ)();
}

fn PassRewrites(unused generic F1: type) {}
fn PassMixedGeneric(unused generic F2: type) {}

// --- order_ij.carbon
package P library "order_ij";

import library "i";
import library "j";
import library "api";

// Force local IDs in `I, J, G(A)` order.
fn TouchOrder(unused generic T1: I, unused generic T2: J,
              unused generic T3: G(A)) {}

fn Call(c: C) {
  UseCombined(c);
  PassRewrites(I & J where .A = () and .B = ());
  PassMixedGeneric(I & G(A));
}

// --- order_ji.carbon
package P library "order_ji";

import library "j";
import library "i";
import library "api";

// Force local IDs in reverse order relative to `order_ij.carbon`.
fn TouchOrder(unused generic T1: G(A), unused generic T2: J,
              unused generic T3: I) {}

fn Call(c: C) {
  UseCombined(c);
  PassRewrites(J & I where .B = () and .A = ());
  PassMixedGeneric(G(A) & I);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'i.carbon'
// CHECK:STDOUT: source_filename = "i.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!15}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !14 = !DIFile(filename: "i.carbon", directory: "")
// CHECK:STDOUT: !15 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !14, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'j.carbon'
// CHECK:STDOUT: source_filename = "j.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!17}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !16 = !DIFile(filename: "j.carbon", directory: "")
// CHECK:STDOUT: !17 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !16, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'api.carbon'
// CHECK:STDOUT: source_filename = "api.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CFI.C.P:I.P"(ptr %self) #0 !dbg !23 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !26
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CFJ.C.P:J.P"(ptr %self) #0 !dbg !28 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !31
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CFG.C.P:G.{1,{class_type,A,P,<package root>,!invalid,!invalid}}.P"(ptr %self) #0 !dbg !33 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !36
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!19}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !19 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !18, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !23 = distinct !DISubprogram(name: "FI", linkageName: "_CFI.C.P:I.P", scope: null, file: !18, line: 16, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !27)
// CHECK:STDOUT: !24 = !DILocalVariable(arg: 1, scope: !23, type: !20)
// CHECK:STDOUT: !26 = !DILocation(line: 16, column: 5, scope: !23)
// CHECK:STDOUT: !27 = !{!24}
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "FJ", linkageName: "_CFJ.C.P:J.P", scope: null, file: !18, line: 19, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !32)
// CHECK:STDOUT: !29 = !DILocalVariable(arg: 1, scope: !28, type: !20)
// CHECK:STDOUT: !31 = !DILocation(line: 19, column: 5, scope: !28)
// CHECK:STDOUT: !32 = !{!29}
// CHECK:STDOUT: !33 = distinct !DISubprogram(name: "FG", linkageName: "_CFG.C.P:G.{1,{class_type,A,P,<package root>,!invalid,!invalid}}.P", scope: null, file: !18, line: 22, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !37)
// CHECK:STDOUT: !34 = !DILocalVariable(arg: 1, scope: !33, type: !20)
// CHECK:STDOUT: !36 = !DILocation(line: 22, column: 5, scope: !33)
// CHECK:STDOUT: !37 = !{!34}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'order_ij.carbon'
// CHECK:STDOUT: source_filename = "order_ij.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCall.P(ptr %c) #0 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}"(ptr %c), !dbg !44
// CHECK:STDOUT:   call void @"_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}"(), !dbg !45
// CHECK:STDOUT:   call void @"_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}"(), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !49
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}"(ptr %x) #0 !dbg !51 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !54
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !55
// CHECK:STDOUT:   ret void, !dbg !56
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}"() #0 !dbg !58 {
// CHECK:STDOUT:   ret void, !dbg !59
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}"() #0 !dbg !60 {
// CHECK:STDOUT:   ret void, !dbg !61
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.{1,{class_type,A,P,<package root>,!invalid,!invalid}}.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!39}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !38 = !DIFile(filename: "order_ij.carbon", directory: "")
// CHECK:STDOUT: !39 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !38, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "Call", linkageName: "_CCall.P", scope: null, file: !38, line: 11, type: !22, spFlags: DISPFlagDefinition, unit: !39, retainedNodes: !50)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 1, scope: !40, type: !20)
// CHECK:STDOUT: !44 = !DILocation(line: 12, column: 3, scope: !40)
// CHECK:STDOUT: !45 = !DILocation(line: 13, column: 3, scope: !40)
// CHECK:STDOUT: !46 = !{null}
// CHECK:STDOUT: !47 = !DISubroutineType(types: !46)
// CHECK:STDOUT: !48 = !DILocation(line: 14, column: 3, scope: !40)
// CHECK:STDOUT: !49 = !DILocation(line: 11, column: 1, scope: !40)
// CHECK:STDOUT: !50 = !{!41}
// CHECK:STDOUT: !51 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}", scope: null, file: !18, line: 26, type: !22, spFlags: DISPFlagDefinition, unit: !39, retainedNodes: !57)
// CHECK:STDOUT: !52 = !DILocalVariable(arg: 1, scope: !51, type: !20)
// CHECK:STDOUT: !54 = !DILocation(line: 27, column: 3, scope: !51)
// CHECK:STDOUT: !55 = !DILocation(line: 28, column: 3, scope: !51)
// CHECK:STDOUT: !56 = !DILocation(line: 26, column: 1, scope: !51)
// CHECK:STDOUT: !57 = !{!52}
// CHECK:STDOUT: !58 = distinct !DISubprogram(name: "PassRewrites", linkageName: "_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}", scope: null, file: !18, line: 31, type: !47, spFlags: DISPFlagDefinition, unit: !39)
// CHECK:STDOUT: !59 = !DILocation(line: 31, column: 1, scope: !58)
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "PassMixedGeneric", linkageName: "_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}", scope: null, file: !18, line: 32, type: !47, spFlags: DISPFlagDefinition, unit: !39)
// CHECK:STDOUT: !61 = !DILocation(line: 32, column: 1, scope: !60)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'order_ji.carbon'
// CHECK:STDOUT: source_filename = "order_ji.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCall.P(ptr %c) #0 !dbg !64 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}"(ptr %c), !dbg !68
// CHECK:STDOUT:   call void @"_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}"(), !dbg !69
// CHECK:STDOUT:   call void @"_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}"(), !dbg !70
// CHECK:STDOUT:   ret void, !dbg !71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}"(ptr %x) #0 !dbg !73 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !76
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !77
// CHECK:STDOUT:   ret void, !dbg !78
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}"() #0 !dbg !80 {
// CHECK:STDOUT:   ret void, !dbg !81
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}"() #0 !dbg !82 {
// CHECK:STDOUT:   ret void, !dbg !83
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.{1,{class_type,A,P,<package root>,!invalid,!invalid}}.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!63}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !46 = !{null}
// CHECK:STDOUT: !47 = !DISubroutineType(types: !46)
// CHECK:STDOUT: !62 = !DIFile(filename: "order_ji.carbon", directory: "")
// CHECK:STDOUT: !63 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !62, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !64 = distinct !DISubprogram(name: "Call", linkageName: "_CCall.P", scope: null, file: !62, line: 11, type: !22, spFlags: DISPFlagDefinition, unit: !63, retainedNodes: !72)
// CHECK:STDOUT: !65 = !DILocalVariable(arg: 1, scope: !64, type: !20)
// CHECK:STDOUT: !68 = !DILocation(line: 12, column: 3, scope: !64)
// CHECK:STDOUT: !69 = !DILocation(line: 13, column: 3, scope: !64)
// CHECK:STDOUT: !70 = !DILocation(line: 14, column: 3, scope: !64)
// CHECK:STDOUT: !71 = !DILocation(line: 11, column: 1, scope: !64)
// CHECK:STDOUT: !72 = !{!65}
// CHECK:STDOUT: !73 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.{1,{facet_value,{facet_type,0,0,1,Combined,P,<package root>,!invalid,0,0,0,0,0},{class_type,C,P,<package root>,!invalid,!invalid},2,{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,I,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid},{impl_witness,{<witness>},{impl_witness_table,!invalid,{class_type,C,P,<package root>,!invalid,!invalid},{facet_type,1,J,P,<package root>,!invalid,0,0,0,0,0,0,0},!invalid},!invalid}}}", scope: null, file: !18, line: 26, type: !22, spFlags: DISPFlagDefinition, unit: !63, retainedNodes: !79)
// CHECK:STDOUT: !74 = !DILocalVariable(arg: 1, scope: !73, type: !20)
// CHECK:STDOUT: !76 = !DILocation(line: 27, column: 3, scope: !73)
// CHECK:STDOUT: !77 = !DILocation(line: 28, column: 3, scope: !73)
// CHECK:STDOUT: !78 = !DILocation(line: 26, column: 1, scope: !73)
// CHECK:STDOUT: !79 = !{!74}
// CHECK:STDOUT: !80 = distinct !DISubprogram(name: "PassRewrites", linkageName: "_CPassRewrites.P.{1,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,2,{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},I,P,<package root>,!invalid},0},{tuple_type,0},{impl_witness_access,{lookup_impl_witness,{<witness>},{symbolic_binding,{facet_type,2,I,P,<package root>,!invalid,J,P,<package root>,!invalid,0,0,0,0,0,0,0},.Self,0,!invalid,!invalid},J,P,<package root>,!invalid},0},{tuple_type,0},0,0,0}}", scope: null, file: !18, line: 31, type: !47, spFlags: DISPFlagDefinition, unit: !63)
// CHECK:STDOUT: !81 = !DILocation(line: 31, column: 1, scope: !80)
// CHECK:STDOUT: !82 = distinct !DISubprogram(name: "PassMixedGeneric", linkageName: "_CPassMixedGeneric.P.{1,{facet_type,2,G,P,<package root>,{interface_decl,{generic_interface_type,G,P,<package root>,!invalid},G,P,<package root>},1,{class_type,A,P,<package root>,!invalid,!invalid},0,I,P,<package root>,!invalid,0,0,0,0,0,0,0}}", scope: null, file: !18, line: 32, type: !47, spFlags: DISPFlagDefinition, unit: !63)
// CHECK:STDOUT: !83 = !DILocation(line: 32, column: 1, scope: !82)
// CHECK:STDOUT:
