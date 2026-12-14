// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/packages/facet_type_mangle_order.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/packages/facet_type_mangle_order.carbon

// Tests that mangled names for generics parameterized by multi-constraint facet
// types and multi-witness facet values do not depend on import order or
// transitive import hop count. All calls to each generic function across
// `order_ij.carbon`, `order_ji.carbon`, `mid.carbon`, and `two_hops.carbon`
// must produce identical mangled symbol names.

// --- i.carbon
package P library "i";

class A {}

interface I {
  let A: type;
  fn FI(self);
}

constraint NI {
  extend require impls I;
}

// --- j.carbon
package P library "j";

class B {}

interface J {
  let B: type;
  fn FJ(self);
}

constraint NJ {
  extend require impls J;
}

// --- api.carbon
package P library "api";

export import library "i";
export import library "j";

interface K {
  let X: type;
  let Y: type;
}

interface G(T: type) {
  fn FG(self);
}

constraint NG(T: type) {
  extend require impls G(T);
}

constraint Combined {
  extend require impls I & J;
}

class C {
  impl as I where .A = Self {
    fn FI(unused self) {}
  }
  impl as J where .B = Self {
    fn FJ(unused self) {}
  }
  impl as K where .X = Self and .Y = Self {}
  impl as G(A) {
    fn FG(unused self) {}
  }
  impl as G(B) {
    fn FG(unused self) {}
  }
}

fn UseExtend[T: I & J & K](x: T) {
  x.(I.FI)();
  x.(J.FJ)();
}

fn UseCombined[T: Combined](x: T) {
  x.(I.FI)();
  x.(J.FJ)();
}

fn UseSelfImpls[T: type where .Self impls I and .Self impls J](unused x: T) {}

fn UseExtendNamed[T: NI & NJ](unused x: T) {}

fn UseSelfImplsNamed[T: type where .Self impls NI and .Self impls NJ](unused x: T) {}

fn UseRewrites[T: I & J where .A = C and .B = C](unused x: T) {}

fn UseTypeImpls[T: K where .X impls I and .X impls J](unused x: T) {}

fn UseTypeImplsDistinct[T: I & J where .A impls I and .B impls J](unused x: T) {}

fn UseTypeImplsNamed[T: K where .X impls NI and .X impls NJ](unused x: T) {}

fn UseTypeImplsNamedDistinct[T: I & J where .A impls NI and .B impls NJ](unused x: T) {}

// Parameterized SpecificInterface / SpecificNamedConstraint cases test
// `specific_id` ordering, variable-length constraint encodings (`I` vs `G(A)`),
// and multi-pass worklist deferral when generic args are uncached.
fn UseGenericInterfaces[T: G(A) & G(B)](x: T) {
  x.(G(A).FG)();
  x.(G(B).FG)();
}

fn UseMixedGeneric[T: I & G(A)](x: T) {
  x.(I.FI)();
  x.(G(A).FG)();
}

fn UseGenericNamed[T: NG(A) & NG(B)](unused x: T) {}

fn PassExtend(unused generic F1: type) {}
fn PassSelfImpls(unused generic F2: type) {}
fn PassExtendNamed(unused generic F3: type) {}
fn PassSelfImplsNamed(unused generic F4: type) {}
fn PassRewrites(unused generic F5: type) {}
fn PassTypeImpls(unused generic F6: type) {}
fn PassTypeImplsDistinct(unused generic F6b: type) {}
fn PassTypeImplsNamed(unused generic F7: type) {}
fn PassTypeImplsNamedDistinct(unused generic F7b: type) {}
fn PassGenericInterfaces(unused generic F8: type) {}
fn PassMixedGeneric(unused generic F9: type) {}
fn PassGenericNamed(unused generic F10: type) {}

// --- mid.carbon
package P library "mid";

import library "api";

fn MakeC() -> C;

fn CallInMid(c: C) {
  UseCombined(c);
}

// `mid.carbon` imports `I` and `J` from `api.carbon` (1 hop), where LIFO
// import-ref resolution assigns `J` a lower local `InterfaceId` than `I`
// (reversing `api.carbon`'s order). `two_hops.carbon` then imports
// `ForwardCombined`'s `I & J` signature from `mid.carbon` (2 hops), reversing
// the order a second time back to `I` before `J`.
fn ForwardCombined[T: I & J](x: T) {
  UseCombined(x);
}

// --- two_hops.carbon
package P library "two_hops";

import library "mid";

fn CallTwoHops() {
  ForwardCombined(MakeC());
}

// --- order_ij.carbon
package P library "order_ij";

import library "i";
import library "j";
import library "api";

// Force local entity IDs to be assigned in `I, J, K, NI, NJ, G(A), G(B), ...`
// order so `DeclaredFacetType` and `FacetValue` sort them differently from
// `order_ji.carbon`.
fn TouchOrder(unused generic T1: I, unused generic T2: J,
              unused generic T3: K, unused generic T4: NI,
              unused generic T5: NJ, unused generic T6: G(A),
              unused generic T7: G(B), unused generic T8: NG(A),
              unused generic T9: NG(B)) {}

fn CallAll(c: C) {
  UseExtend(c);
  UseCombined(c);
  UseSelfImpls(c);
  UseExtendNamed(c);
  UseSelfImplsNamed(c);
  UseRewrites(c);
  UseTypeImpls(c);
  UseTypeImplsDistinct(c);
  UseTypeImplsNamed(c);
  UseTypeImplsNamedDistinct(c);
  UseGenericInterfaces(c);
  UseMixedGeneric(c);
  UseGenericNamed(c);
  PassExtend(I & J & K);
  PassSelfImpls(type where .Self impls I and .Self impls J);
  PassExtendNamed(NI & NJ);
  PassSelfImplsNamed(type where .Self impls NI and .Self impls NJ);
  PassRewrites(I & J where .A = () and .B = ());
  PassTypeImpls(K where .X impls I and .X impls J);
  PassTypeImplsDistinct(I & J where .A impls I and .B impls J);
  PassTypeImplsNamed(K where .X impls NI and .X impls NJ);
  PassTypeImplsNamedDistinct(I & J where .A impls NI and .B impls NJ);
  PassGenericInterfaces(G(A) & G(B));
  PassMixedGeneric(I & G(A));
  PassGenericNamed(NG(A) & NG(B));
}

// --- order_ji.carbon
package P library "order_ji";

import library "j";
import library "i";
import library "api";

// Force local entity IDs in reverse order relative to `order_ij.carbon`
// (including `G`/`NG` before `K`/`J`/`I` so mixed `I & G(A)` also inverts).
fn TouchOrder(unused generic T1: G(B), unused generic T2: G(A),
              unused generic T3: NG(B), unused generic T4: NG(A),
              unused generic T5: K, unused generic T6: J,
              unused generic T7: I, unused generic T8: NJ,
              unused generic T9: NI) {}

fn CallAll(c: C) {
  UseExtend(c);
  UseCombined(c);
  UseSelfImpls(c);
  UseExtendNamed(c);
  UseSelfImplsNamed(c);
  UseRewrites(c);
  UseTypeImpls(c);
  UseTypeImplsDistinct(c);
  UseTypeImplsNamed(c);
  UseTypeImplsNamedDistinct(c);
  UseGenericInterfaces(c);
  UseMixedGeneric(c);
  UseGenericNamed(c);
  PassExtend(K & J & I);
  PassSelfImpls(type where .Self impls J and .Self impls I);
  PassExtendNamed(NJ & NI);
  PassSelfImplsNamed(type where .Self impls NJ and .Self impls NI);
  PassRewrites(J & I where .B = () and .A = ());
  PassTypeImpls(K where .X impls J and .X impls I);
  PassTypeImplsDistinct(J & I where .B impls J and .A impls I);
  PassTypeImplsNamed(K where .X impls NJ and .X impls NI);
  PassTypeImplsNamedDistinct(J & I where .B impls NJ and .A impls NI);
  PassGenericInterfaces(G(B) & G(A));
  PassMixedGeneric(G(A) & I);
  PassGenericNamed(NG(B) & NG(A));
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
// CHECK:STDOUT: define void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr %self) #0 !dbg !33 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !36
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr %self) #0 !dbg !38 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !41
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
// CHECK:STDOUT: !23 = distinct !DISubprogram(name: "FI", linkageName: "_CFI.C.P:I.P", scope: null, file: !18, line: 25, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !27)
// CHECK:STDOUT: !24 = !DILocalVariable(arg: 1, scope: !23, type: !20)
// CHECK:STDOUT: !26 = !DILocation(line: 25, column: 5, scope: !23)
// CHECK:STDOUT: !27 = !{!24}
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "FJ", linkageName: "_CFJ.C.P:J.P", scope: null, file: !18, line: 28, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !32)
// CHECK:STDOUT: !29 = !DILocalVariable(arg: 1, scope: !28, type: !20)
// CHECK:STDOUT: !31 = !DILocation(line: 28, column: 5, scope: !28)
// CHECK:STDOUT: !32 = !{!29}
// CHECK:STDOUT: !33 = distinct !DISubprogram(name: "FG", linkageName: "_CFG.C.P:G.b9993ee15e557bf6.P", scope: null, file: !18, line: 32, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !37)
// CHECK:STDOUT: !34 = !DILocalVariable(arg: 1, scope: !33, type: !20)
// CHECK:STDOUT: !36 = !DILocation(line: 32, column: 5, scope: !33)
// CHECK:STDOUT: !37 = !{!34}
// CHECK:STDOUT: !38 = distinct !DISubprogram(name: "FG", linkageName: "_CFG.C.P:G.724f0278c1c4e845.P", scope: null, file: !18, line: 35, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !42)
// CHECK:STDOUT: !39 = !DILocalVariable(arg: 1, scope: !38, type: !20)
// CHECK:STDOUT: !41 = !DILocation(line: 35, column: 5, scope: !38)
// CHECK:STDOUT: !42 = !{!39}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'mid.carbon'
// CHECK:STDOUT: source_filename = "mid.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeC.P(ptr sret({}))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCallInMid.P(ptr %c) #0 !dbg !47 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CUseCombined.P.375d578d9944a655(ptr %c), !dbg !51
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseCombined.P.375d578d9944a655(ptr %x) #0 !dbg !54 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !57
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !58
// CHECK:STDOUT:   ret void, !dbg !59
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!44}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !43 = !DIFile(filename: "mid.carbon", directory: "")
// CHECK:STDOUT: !44 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !43, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !47 = distinct !DISubprogram(name: "CallInMid", linkageName: "_CCallInMid.P", scope: null, file: !43, line: 7, type: !22, spFlags: DISPFlagDefinition, unit: !44, retainedNodes: !53)
// CHECK:STDOUT: !48 = !DILocalVariable(arg: 1, scope: !47, type: !20)
// CHECK:STDOUT: !51 = !DILocation(line: 8, column: 3, scope: !47)
// CHECK:STDOUT: !52 = !DILocation(line: 7, column: 1, scope: !47)
// CHECK:STDOUT: !53 = !{!48}
// CHECK:STDOUT: !54 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.375d578d9944a655", scope: null, file: !18, line: 44, type: !22, spFlags: DISPFlagDefinition, unit: !44, retainedNodes: !60)
// CHECK:STDOUT: !55 = !DILocalVariable(arg: 1, scope: !54, type: !20)
// CHECK:STDOUT: !57 = !DILocation(line: 45, column: 3, scope: !54)
// CHECK:STDOUT: !58 = !DILocation(line: 46, column: 3, scope: !54)
// CHECK:STDOUT: !59 = !DILocation(line: 44, column: 1, scope: !54)
// CHECK:STDOUT: !60 = !{!55}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'two_hops.carbon'
// CHECK:STDOUT: source_filename = "two_hops.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCallTwoHops.P() #0 !dbg !65 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc6_25.1.temp = alloca {}, align 1, !dbg !66
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc6_25.1.temp), !dbg !66
// CHECK:STDOUT:   call void @_CMakeC.P(ptr %.loc6_25.1.temp), !dbg !66
// CHECK:STDOUT:   call void @_CForwardCombined.P.90509839399e864c(ptr %.loc6_25.1.temp), !dbg !67
// CHECK:STDOUT:   ret void, !dbg !68
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeC.P(ptr sret({}))
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CForwardCombined.P.90509839399e864c(ptr %x) #0 !dbg !69 {
// CHECK:STDOUT:   call void @_CUseCombined.P.375d578d9944a655(ptr %x), !dbg !73
// CHECK:STDOUT:   ret void, !dbg !74
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CCallInMid.P(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseCombined.P.375d578d9944a655(ptr %x) #0 !dbg !76 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !79
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !80
// CHECK:STDOUT:   ret void, !dbg !81
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!62}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !43 = !DIFile(filename: "mid.carbon", directory: "")
// CHECK:STDOUT: !61 = !DIFile(filename: "two_hops.carbon", directory: "")
// CHECK:STDOUT: !62 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !61, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !63 = !{null}
// CHECK:STDOUT: !64 = !DISubroutineType(types: !63)
// CHECK:STDOUT: !65 = distinct !DISubprogram(name: "CallTwoHops", linkageName: "_CCallTwoHops.P", scope: null, file: !61, line: 5, type: !64, spFlags: DISPFlagDefinition, unit: !62)
// CHECK:STDOUT: !66 = !DILocation(line: 6, column: 19, scope: !65)
// CHECK:STDOUT: !67 = !DILocation(line: 6, column: 3, scope: !65)
// CHECK:STDOUT: !68 = !DILocation(line: 5, column: 1, scope: !65)
// CHECK:STDOUT: !69 = distinct !DISubprogram(name: "ForwardCombined", linkageName: "_CForwardCombined.P.90509839399e864c", scope: null, file: !43, line: 16, type: !22, spFlags: DISPFlagDefinition, unit: !62, retainedNodes: !75)
// CHECK:STDOUT: !70 = !DILocalVariable(arg: 1, scope: !69, type: !20)
// CHECK:STDOUT: !73 = !DILocation(line: 17, column: 3, scope: !69)
// CHECK:STDOUT: !74 = !DILocation(line: 16, column: 1, scope: !69)
// CHECK:STDOUT: !75 = !{!70}
// CHECK:STDOUT: !76 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.375d578d9944a655", scope: null, file: !18, line: 44, type: !22, spFlags: DISPFlagDefinition, unit: !62, retainedNodes: !82)
// CHECK:STDOUT: !77 = !DILocalVariable(arg: 1, scope: !76, type: !20)
// CHECK:STDOUT: !79 = !DILocation(line: 45, column: 3, scope: !76)
// CHECK:STDOUT: !80 = !DILocation(line: 46, column: 3, scope: !76)
// CHECK:STDOUT: !81 = !DILocation(line: 44, column: 1, scope: !76)
// CHECK:STDOUT: !82 = !{!77}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'order_ij.carbon'
// CHECK:STDOUT: source_filename = "order_ij.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCallAll.P(ptr %c) #0 !dbg !85 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CUseExtend.P.e48c991293792892(ptr %c), !dbg !89
// CHECK:STDOUT:   call void @_CUseCombined.P.375d578d9944a655(ptr %c), !dbg !91
// CHECK:STDOUT:   call void @_CUseSelfImpls.P.e45dd6f728b04c24(ptr %c), !dbg !93
// CHECK:STDOUT:   call void @_CUseExtendNamed.P.5aa512e0c6a30ad8(ptr %c), !dbg !95
// CHECK:STDOUT:   call void @_CUseSelfImplsNamed.P.f39a6b6e25b469be(ptr %c), !dbg !97
// CHECK:STDOUT:   call void @_CUseRewrites.P.31b24df723ad469b(ptr %c), !dbg !99
// CHECK:STDOUT:   call void @_CUseTypeImpls.P.0413a0433372a865(ptr %c), !dbg !101
// CHECK:STDOUT:   call void @_CUseTypeImplsDistinct.P.3f6aad036de57af3(ptr %c), !dbg !103
// CHECK:STDOUT:   call void @_CUseTypeImplsNamed.P.8f29dacafa77a22c(ptr %c), !dbg !105
// CHECK:STDOUT:   call void @_CUseTypeImplsNamedDistinct.P.526d83278341efe8(ptr %c), !dbg !107
// CHECK:STDOUT:   call void @_CUseGenericInterfaces.P.763094246914c5ac(ptr %c), !dbg !109
// CHECK:STDOUT:   call void @_CUseMixedGeneric.P.9484f35e49a49274(ptr %c), !dbg !111
// CHECK:STDOUT:   call void @_CUseGenericNamed.P.aecacf75af673d02(ptr %c), !dbg !113
// CHECK:STDOUT:   call void @_CPassExtend.P.08666146e9d2f3ae(), !dbg !114
// CHECK:STDOUT:   call void @_CPassSelfImpls.P.494dccbe4db4e0ac(), !dbg !115
// CHECK:STDOUT:   call void @_CPassExtendNamed.P.777d15135806fffd(), !dbg !116
// CHECK:STDOUT:   call void @_CPassSelfImplsNamed.P.6b9fcd76c64c57ce(), !dbg !117
// CHECK:STDOUT:   call void @_CPassRewrites.P.8bbb0f472bf24881(), !dbg !118
// CHECK:STDOUT:   call void @_CPassTypeImpls.P.f1a15aec90ce1aa7(), !dbg !119
// CHECK:STDOUT:   call void @_CPassTypeImplsDistinct.P.f02c6088be0e37fb(), !dbg !120
// CHECK:STDOUT:   call void @_CPassTypeImplsNamed.P.c88ba1531d123365(), !dbg !121
// CHECK:STDOUT:   call void @_CPassTypeImplsNamedDistinct.P.a00283840231563d(), !dbg !122
// CHECK:STDOUT:   call void @_CPassGenericInterfaces.P.5492150fac1e035d(), !dbg !123
// CHECK:STDOUT:   call void @_CPassMixedGeneric.P.81d66e6dadc9ee5c(), !dbg !124
// CHECK:STDOUT:   call void @_CPassGenericNamed.P.80195eadf48e8968(), !dbg !125
// CHECK:STDOUT:   ret void, !dbg !126
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseExtend.P.e48c991293792892(ptr %x) #0 !dbg !128 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !131
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !132
// CHECK:STDOUT:   ret void, !dbg !133
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseCombined.P.375d578d9944a655(ptr %x) #0 !dbg !135 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !138
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !139
// CHECK:STDOUT:   ret void, !dbg !140
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseSelfImpls.P.e45dd6f728b04c24(ptr %x) #0 !dbg !142 {
// CHECK:STDOUT:   ret void, !dbg !145
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseExtendNamed.P.5aa512e0c6a30ad8(ptr %x) #0 !dbg !147 {
// CHECK:STDOUT:   ret void, !dbg !150
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseSelfImplsNamed.P.f39a6b6e25b469be(ptr %x) #0 !dbg !152 {
// CHECK:STDOUT:   ret void, !dbg !155
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseRewrites.P.31b24df723ad469b(ptr %x) #0 !dbg !157 {
// CHECK:STDOUT:   ret void, !dbg !160
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImpls.P.0413a0433372a865(ptr %x) #0 !dbg !162 {
// CHECK:STDOUT:   ret void, !dbg !165
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsDistinct.P.3f6aad036de57af3(ptr %x) #0 !dbg !167 {
// CHECK:STDOUT:   ret void, !dbg !170
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsNamed.P.8f29dacafa77a22c(ptr %x) #0 !dbg !172 {
// CHECK:STDOUT:   ret void, !dbg !175
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsNamedDistinct.P.526d83278341efe8(ptr %x) #0 !dbg !177 {
// CHECK:STDOUT:   ret void, !dbg !180
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseGenericInterfaces.P.763094246914c5ac(ptr %x) #0 !dbg !182 {
// CHECK:STDOUT:   call void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr %x), !dbg !185
// CHECK:STDOUT:   call void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr %x), !dbg !186
// CHECK:STDOUT:   ret void, !dbg !187
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseMixedGeneric.P.9484f35e49a49274(ptr %x) #0 !dbg !189 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !192
// CHECK:STDOUT:   call void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr %x), !dbg !193
// CHECK:STDOUT:   ret void, !dbg !194
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseGenericNamed.P.aecacf75af673d02(ptr %x) #0 !dbg !196 {
// CHECK:STDOUT:   ret void, !dbg !199
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassExtend.P.08666146e9d2f3ae() #0 !dbg !201 {
// CHECK:STDOUT:   ret void, !dbg !202
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassSelfImpls.P.494dccbe4db4e0ac() #0 !dbg !203 {
// CHECK:STDOUT:   ret void, !dbg !204
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassExtendNamed.P.777d15135806fffd() #0 !dbg !205 {
// CHECK:STDOUT:   ret void, !dbg !206
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassSelfImplsNamed.P.6b9fcd76c64c57ce() #0 !dbg !207 {
// CHECK:STDOUT:   ret void, !dbg !208
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassRewrites.P.8bbb0f472bf24881() #0 !dbg !209 {
// CHECK:STDOUT:   ret void, !dbg !210
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImpls.P.f1a15aec90ce1aa7() #0 !dbg !211 {
// CHECK:STDOUT:   ret void, !dbg !212
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsDistinct.P.f02c6088be0e37fb() #0 !dbg !213 {
// CHECK:STDOUT:   ret void, !dbg !214
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsNamed.P.c88ba1531d123365() #0 !dbg !215 {
// CHECK:STDOUT:   ret void, !dbg !216
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsNamedDistinct.P.a00283840231563d() #0 !dbg !217 {
// CHECK:STDOUT:   ret void, !dbg !218
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassGenericInterfaces.P.5492150fac1e035d() #0 !dbg !219 {
// CHECK:STDOUT:   ret void, !dbg !220
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassMixedGeneric.P.81d66e6dadc9ee5c() #0 !dbg !221 {
// CHECK:STDOUT:   ret void, !dbg !222
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassGenericNamed.P.80195eadf48e8968() #0 !dbg !223 {
// CHECK:STDOUT:   ret void, !dbg !224
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!84}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !63 = !{null}
// CHECK:STDOUT: !64 = !DISubroutineType(types: !63)
// CHECK:STDOUT: !83 = !DIFile(filename: "order_ij.carbon", directory: "")
// CHECK:STDOUT: !84 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !83, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !85 = distinct !DISubprogram(name: "CallAll", linkageName: "_CCallAll.P", scope: null, file: !83, line: 16, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !127)
// CHECK:STDOUT: !86 = !DILocalVariable(arg: 1, scope: !85, type: !20)
// CHECK:STDOUT: !89 = !DILocation(line: 17, column: 3, scope: !85)
// CHECK:STDOUT: !91 = !DILocation(line: 18, column: 3, scope: !85)
// CHECK:STDOUT: !93 = !DILocation(line: 19, column: 3, scope: !85)
// CHECK:STDOUT: !95 = !DILocation(line: 20, column: 3, scope: !85)
// CHECK:STDOUT: !97 = !DILocation(line: 21, column: 3, scope: !85)
// CHECK:STDOUT: !99 = !DILocation(line: 22, column: 3, scope: !85)
// CHECK:STDOUT: !101 = !DILocation(line: 23, column: 3, scope: !85)
// CHECK:STDOUT: !103 = !DILocation(line: 24, column: 3, scope: !85)
// CHECK:STDOUT: !105 = !DILocation(line: 25, column: 3, scope: !85)
// CHECK:STDOUT: !107 = !DILocation(line: 26, column: 3, scope: !85)
// CHECK:STDOUT: !109 = !DILocation(line: 27, column: 3, scope: !85)
// CHECK:STDOUT: !111 = !DILocation(line: 28, column: 3, scope: !85)
// CHECK:STDOUT: !113 = !DILocation(line: 29, column: 3, scope: !85)
// CHECK:STDOUT: !114 = !DILocation(line: 30, column: 3, scope: !85)
// CHECK:STDOUT: !115 = !DILocation(line: 31, column: 3, scope: !85)
// CHECK:STDOUT: !116 = !DILocation(line: 32, column: 3, scope: !85)
// CHECK:STDOUT: !117 = !DILocation(line: 33, column: 3, scope: !85)
// CHECK:STDOUT: !118 = !DILocation(line: 34, column: 3, scope: !85)
// CHECK:STDOUT: !119 = !DILocation(line: 35, column: 3, scope: !85)
// CHECK:STDOUT: !120 = !DILocation(line: 36, column: 3, scope: !85)
// CHECK:STDOUT: !121 = !DILocation(line: 37, column: 3, scope: !85)
// CHECK:STDOUT: !122 = !DILocation(line: 38, column: 3, scope: !85)
// CHECK:STDOUT: !123 = !DILocation(line: 39, column: 3, scope: !85)
// CHECK:STDOUT: !124 = !DILocation(line: 40, column: 3, scope: !85)
// CHECK:STDOUT: !125 = !DILocation(line: 41, column: 3, scope: !85)
// CHECK:STDOUT: !126 = !DILocation(line: 16, column: 1, scope: !85)
// CHECK:STDOUT: !127 = !{!86}
// CHECK:STDOUT: !128 = distinct !DISubprogram(name: "UseExtend", linkageName: "_CUseExtend.P.e48c991293792892", scope: null, file: !18, line: 39, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !134)
// CHECK:STDOUT: !129 = !DILocalVariable(arg: 1, scope: !128, type: !20)
// CHECK:STDOUT: !131 = !DILocation(line: 40, column: 3, scope: !128)
// CHECK:STDOUT: !132 = !DILocation(line: 41, column: 3, scope: !128)
// CHECK:STDOUT: !133 = !DILocation(line: 39, column: 1, scope: !128)
// CHECK:STDOUT: !134 = !{!129}
// CHECK:STDOUT: !135 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.375d578d9944a655", scope: null, file: !18, line: 44, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !141)
// CHECK:STDOUT: !136 = !DILocalVariable(arg: 1, scope: !135, type: !20)
// CHECK:STDOUT: !138 = !DILocation(line: 45, column: 3, scope: !135)
// CHECK:STDOUT: !139 = !DILocation(line: 46, column: 3, scope: !135)
// CHECK:STDOUT: !140 = !DILocation(line: 44, column: 1, scope: !135)
// CHECK:STDOUT: !141 = !{!136}
// CHECK:STDOUT: !142 = distinct !DISubprogram(name: "UseSelfImpls", linkageName: "_CUseSelfImpls.P.e45dd6f728b04c24", scope: null, file: !18, line: 49, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !146)
// CHECK:STDOUT: !143 = !DILocalVariable(arg: 1, scope: !142, type: !20)
// CHECK:STDOUT: !145 = !DILocation(line: 49, column: 1, scope: !142)
// CHECK:STDOUT: !146 = !{!143}
// CHECK:STDOUT: !147 = distinct !DISubprogram(name: "UseExtendNamed", linkageName: "_CUseExtendNamed.P.5aa512e0c6a30ad8", scope: null, file: !18, line: 51, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !151)
// CHECK:STDOUT: !148 = !DILocalVariable(arg: 1, scope: !147, type: !20)
// CHECK:STDOUT: !150 = !DILocation(line: 51, column: 1, scope: !147)
// CHECK:STDOUT: !151 = !{!148}
// CHECK:STDOUT: !152 = distinct !DISubprogram(name: "UseSelfImplsNamed", linkageName: "_CUseSelfImplsNamed.P.f39a6b6e25b469be", scope: null, file: !18, line: 53, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !156)
// CHECK:STDOUT: !153 = !DILocalVariable(arg: 1, scope: !152, type: !20)
// CHECK:STDOUT: !155 = !DILocation(line: 53, column: 1, scope: !152)
// CHECK:STDOUT: !156 = !{!153}
// CHECK:STDOUT: !157 = distinct !DISubprogram(name: "UseRewrites", linkageName: "_CUseRewrites.P.31b24df723ad469b", scope: null, file: !18, line: 55, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !161)
// CHECK:STDOUT: !158 = !DILocalVariable(arg: 1, scope: !157, type: !20)
// CHECK:STDOUT: !160 = !DILocation(line: 55, column: 1, scope: !157)
// CHECK:STDOUT: !161 = !{!158}
// CHECK:STDOUT: !162 = distinct !DISubprogram(name: "UseTypeImpls", linkageName: "_CUseTypeImpls.P.0413a0433372a865", scope: null, file: !18, line: 57, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !166)
// CHECK:STDOUT: !163 = !DILocalVariable(arg: 1, scope: !162, type: !20)
// CHECK:STDOUT: !165 = !DILocation(line: 57, column: 1, scope: !162)
// CHECK:STDOUT: !166 = !{!163}
// CHECK:STDOUT: !167 = distinct !DISubprogram(name: "UseTypeImplsDistinct", linkageName: "_CUseTypeImplsDistinct.P.3f6aad036de57af3", scope: null, file: !18, line: 59, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !171)
// CHECK:STDOUT: !168 = !DILocalVariable(arg: 1, scope: !167, type: !20)
// CHECK:STDOUT: !170 = !DILocation(line: 59, column: 1, scope: !167)
// CHECK:STDOUT: !171 = !{!168}
// CHECK:STDOUT: !172 = distinct !DISubprogram(name: "UseTypeImplsNamed", linkageName: "_CUseTypeImplsNamed.P.8f29dacafa77a22c", scope: null, file: !18, line: 61, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !176)
// CHECK:STDOUT: !173 = !DILocalVariable(arg: 1, scope: !172, type: !20)
// CHECK:STDOUT: !175 = !DILocation(line: 61, column: 1, scope: !172)
// CHECK:STDOUT: !176 = !{!173}
// CHECK:STDOUT: !177 = distinct !DISubprogram(name: "UseTypeImplsNamedDistinct", linkageName: "_CUseTypeImplsNamedDistinct.P.526d83278341efe8", scope: null, file: !18, line: 63, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !181)
// CHECK:STDOUT: !178 = !DILocalVariable(arg: 1, scope: !177, type: !20)
// CHECK:STDOUT: !180 = !DILocation(line: 63, column: 1, scope: !177)
// CHECK:STDOUT: !181 = !{!178}
// CHECK:STDOUT: !182 = distinct !DISubprogram(name: "UseGenericInterfaces", linkageName: "_CUseGenericInterfaces.P.763094246914c5ac", scope: null, file: !18, line: 68, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !188)
// CHECK:STDOUT: !183 = !DILocalVariable(arg: 1, scope: !182, type: !20)
// CHECK:STDOUT: !185 = !DILocation(line: 69, column: 3, scope: !182)
// CHECK:STDOUT: !186 = !DILocation(line: 70, column: 3, scope: !182)
// CHECK:STDOUT: !187 = !DILocation(line: 68, column: 1, scope: !182)
// CHECK:STDOUT: !188 = !{!183}
// CHECK:STDOUT: !189 = distinct !DISubprogram(name: "UseMixedGeneric", linkageName: "_CUseMixedGeneric.P.9484f35e49a49274", scope: null, file: !18, line: 73, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !195)
// CHECK:STDOUT: !190 = !DILocalVariable(arg: 1, scope: !189, type: !20)
// CHECK:STDOUT: !192 = !DILocation(line: 74, column: 3, scope: !189)
// CHECK:STDOUT: !193 = !DILocation(line: 75, column: 3, scope: !189)
// CHECK:STDOUT: !194 = !DILocation(line: 73, column: 1, scope: !189)
// CHECK:STDOUT: !195 = !{!190}
// CHECK:STDOUT: !196 = distinct !DISubprogram(name: "UseGenericNamed", linkageName: "_CUseGenericNamed.P.aecacf75af673d02", scope: null, file: !18, line: 78, type: !22, spFlags: DISPFlagDefinition, unit: !84, retainedNodes: !200)
// CHECK:STDOUT: !197 = !DILocalVariable(arg: 1, scope: !196, type: !20)
// CHECK:STDOUT: !199 = !DILocation(line: 78, column: 1, scope: !196)
// CHECK:STDOUT: !200 = !{!197}
// CHECK:STDOUT: !201 = distinct !DISubprogram(name: "PassExtend", linkageName: "_CPassExtend.P.08666146e9d2f3ae", scope: null, file: !18, line: 80, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !202 = !DILocation(line: 80, column: 1, scope: !201)
// CHECK:STDOUT: !203 = distinct !DISubprogram(name: "PassSelfImpls", linkageName: "_CPassSelfImpls.P.494dccbe4db4e0ac", scope: null, file: !18, line: 81, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !204 = !DILocation(line: 81, column: 1, scope: !203)
// CHECK:STDOUT: !205 = distinct !DISubprogram(name: "PassExtendNamed", linkageName: "_CPassExtendNamed.P.777d15135806fffd", scope: null, file: !18, line: 82, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !206 = !DILocation(line: 82, column: 1, scope: !205)
// CHECK:STDOUT: !207 = distinct !DISubprogram(name: "PassSelfImplsNamed", linkageName: "_CPassSelfImplsNamed.P.6b9fcd76c64c57ce", scope: null, file: !18, line: 83, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !208 = !DILocation(line: 83, column: 1, scope: !207)
// CHECK:STDOUT: !209 = distinct !DISubprogram(name: "PassRewrites", linkageName: "_CPassRewrites.P.8bbb0f472bf24881", scope: null, file: !18, line: 84, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !210 = !DILocation(line: 84, column: 1, scope: !209)
// CHECK:STDOUT: !211 = distinct !DISubprogram(name: "PassTypeImpls", linkageName: "_CPassTypeImpls.P.f1a15aec90ce1aa7", scope: null, file: !18, line: 85, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !212 = !DILocation(line: 85, column: 1, scope: !211)
// CHECK:STDOUT: !213 = distinct !DISubprogram(name: "PassTypeImplsDistinct", linkageName: "_CPassTypeImplsDistinct.P.f02c6088be0e37fb", scope: null, file: !18, line: 86, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !214 = !DILocation(line: 86, column: 1, scope: !213)
// CHECK:STDOUT: !215 = distinct !DISubprogram(name: "PassTypeImplsNamed", linkageName: "_CPassTypeImplsNamed.P.c88ba1531d123365", scope: null, file: !18, line: 87, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !216 = !DILocation(line: 87, column: 1, scope: !215)
// CHECK:STDOUT: !217 = distinct !DISubprogram(name: "PassTypeImplsNamedDistinct", linkageName: "_CPassTypeImplsNamedDistinct.P.a00283840231563d", scope: null, file: !18, line: 88, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !218 = !DILocation(line: 88, column: 1, scope: !217)
// CHECK:STDOUT: !219 = distinct !DISubprogram(name: "PassGenericInterfaces", linkageName: "_CPassGenericInterfaces.P.5492150fac1e035d", scope: null, file: !18, line: 89, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !220 = !DILocation(line: 89, column: 1, scope: !219)
// CHECK:STDOUT: !221 = distinct !DISubprogram(name: "PassMixedGeneric", linkageName: "_CPassMixedGeneric.P.81d66e6dadc9ee5c", scope: null, file: !18, line: 90, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !222 = !DILocation(line: 90, column: 1, scope: !221)
// CHECK:STDOUT: !223 = distinct !DISubprogram(name: "PassGenericNamed", linkageName: "_CPassGenericNamed.P.80195eadf48e8968", scope: null, file: !18, line: 91, type: !64, spFlags: DISPFlagDefinition, unit: !84)
// CHECK:STDOUT: !224 = !DILocation(line: 91, column: 1, scope: !223)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'order_ji.carbon'
// CHECK:STDOUT: source_filename = "order_ji.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCallAll.P(ptr %c) #0 !dbg !227 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CUseExtend.P.e48c991293792892(ptr %c), !dbg !231
// CHECK:STDOUT:   call void @_CUseCombined.P.375d578d9944a655(ptr %c), !dbg !233
// CHECK:STDOUT:   call void @_CUseSelfImpls.P.e45dd6f728b04c24(ptr %c), !dbg !235
// CHECK:STDOUT:   call void @_CUseExtendNamed.P.5aa512e0c6a30ad8(ptr %c), !dbg !237
// CHECK:STDOUT:   call void @_CUseSelfImplsNamed.P.f39a6b6e25b469be(ptr %c), !dbg !239
// CHECK:STDOUT:   call void @_CUseRewrites.P.31b24df723ad469b(ptr %c), !dbg !241
// CHECK:STDOUT:   call void @_CUseTypeImpls.P.0413a0433372a865(ptr %c), !dbg !243
// CHECK:STDOUT:   call void @_CUseTypeImplsDistinct.P.3f6aad036de57af3(ptr %c), !dbg !245
// CHECK:STDOUT:   call void @_CUseTypeImplsNamed.P.8f29dacafa77a22c(ptr %c), !dbg !247
// CHECK:STDOUT:   call void @_CUseTypeImplsNamedDistinct.P.526d83278341efe8(ptr %c), !dbg !249
// CHECK:STDOUT:   call void @_CUseGenericInterfaces.P.763094246914c5ac(ptr %c), !dbg !251
// CHECK:STDOUT:   call void @_CUseMixedGeneric.P.9484f35e49a49274(ptr %c), !dbg !253
// CHECK:STDOUT:   call void @_CUseGenericNamed.P.aecacf75af673d02(ptr %c), !dbg !255
// CHECK:STDOUT:   call void @_CPassExtend.P.08666146e9d2f3ae(), !dbg !256
// CHECK:STDOUT:   call void @_CPassSelfImpls.P.494dccbe4db4e0ac(), !dbg !257
// CHECK:STDOUT:   call void @_CPassExtendNamed.P.777d15135806fffd(), !dbg !258
// CHECK:STDOUT:   call void @_CPassSelfImplsNamed.P.6b9fcd76c64c57ce(), !dbg !259
// CHECK:STDOUT:   call void @_CPassRewrites.P.8bbb0f472bf24881(), !dbg !260
// CHECK:STDOUT:   call void @_CPassTypeImpls.P.f1a15aec90ce1aa7(), !dbg !261
// CHECK:STDOUT:   call void @_CPassTypeImplsDistinct.P.f02c6088be0e37fb(), !dbg !262
// CHECK:STDOUT:   call void @_CPassTypeImplsNamed.P.c88ba1531d123365(), !dbg !263
// CHECK:STDOUT:   call void @_CPassTypeImplsNamedDistinct.P.a00283840231563d(), !dbg !264
// CHECK:STDOUT:   call void @_CPassGenericInterfaces.P.5492150fac1e035d(), !dbg !265
// CHECK:STDOUT:   call void @_CPassMixedGeneric.P.81d66e6dadc9ee5c(), !dbg !266
// CHECK:STDOUT:   call void @_CPassGenericNamed.P.80195eadf48e8968(), !dbg !267
// CHECK:STDOUT:   ret void, !dbg !268
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFI.C.P:I.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFJ.C.P:J.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseExtend.P.e48c991293792892(ptr %x) #0 !dbg !270 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !273
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !274
// CHECK:STDOUT:   ret void, !dbg !275
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseCombined.P.375d578d9944a655(ptr %x) #0 !dbg !277 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !280
// CHECK:STDOUT:   call void @"_CFJ.C.P:J.P"(ptr %x), !dbg !281
// CHECK:STDOUT:   ret void, !dbg !282
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseSelfImpls.P.e45dd6f728b04c24(ptr %x) #0 !dbg !284 {
// CHECK:STDOUT:   ret void, !dbg !287
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseExtendNamed.P.5aa512e0c6a30ad8(ptr %x) #0 !dbg !289 {
// CHECK:STDOUT:   ret void, !dbg !292
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseSelfImplsNamed.P.f39a6b6e25b469be(ptr %x) #0 !dbg !294 {
// CHECK:STDOUT:   ret void, !dbg !297
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseRewrites.P.31b24df723ad469b(ptr %x) #0 !dbg !299 {
// CHECK:STDOUT:   ret void, !dbg !302
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImpls.P.0413a0433372a865(ptr %x) #0 !dbg !304 {
// CHECK:STDOUT:   ret void, !dbg !307
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsDistinct.P.3f6aad036de57af3(ptr %x) #0 !dbg !309 {
// CHECK:STDOUT:   ret void, !dbg !312
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsNamed.P.8f29dacafa77a22c(ptr %x) #0 !dbg !314 {
// CHECK:STDOUT:   ret void, !dbg !317
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseTypeImplsNamedDistinct.P.526d83278341efe8(ptr %x) #0 !dbg !319 {
// CHECK:STDOUT:   ret void, !dbg !322
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseGenericInterfaces.P.763094246914c5ac(ptr %x) #0 !dbg !324 {
// CHECK:STDOUT:   call void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr %x), !dbg !327
// CHECK:STDOUT:   call void @"_CFG.C.P:G.724f0278c1c4e845.P"(ptr %x), !dbg !328
// CHECK:STDOUT:   ret void, !dbg !329
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseMixedGeneric.P.9484f35e49a49274(ptr %x) #0 !dbg !331 {
// CHECK:STDOUT:   call void @"_CFI.C.P:I.P"(ptr %x), !dbg !334
// CHECK:STDOUT:   call void @"_CFG.C.P:G.b9993ee15e557bf6.P"(ptr %x), !dbg !335
// CHECK:STDOUT:   ret void, !dbg !336
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CUseGenericNamed.P.aecacf75af673d02(ptr %x) #0 !dbg !338 {
// CHECK:STDOUT:   ret void, !dbg !341
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassExtend.P.08666146e9d2f3ae() #0 !dbg !343 {
// CHECK:STDOUT:   ret void, !dbg !344
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassSelfImpls.P.494dccbe4db4e0ac() #0 !dbg !345 {
// CHECK:STDOUT:   ret void, !dbg !346
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassExtendNamed.P.777d15135806fffd() #0 !dbg !347 {
// CHECK:STDOUT:   ret void, !dbg !348
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassSelfImplsNamed.P.6b9fcd76c64c57ce() #0 !dbg !349 {
// CHECK:STDOUT:   ret void, !dbg !350
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassRewrites.P.8bbb0f472bf24881() #0 !dbg !351 {
// CHECK:STDOUT:   ret void, !dbg !352
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImpls.P.f1a15aec90ce1aa7() #0 !dbg !353 {
// CHECK:STDOUT:   ret void, !dbg !354
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsDistinct.P.f02c6088be0e37fb() #0 !dbg !355 {
// CHECK:STDOUT:   ret void, !dbg !356
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsNamed.P.c88ba1531d123365() #0 !dbg !357 {
// CHECK:STDOUT:   ret void, !dbg !358
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassTypeImplsNamedDistinct.P.a00283840231563d() #0 !dbg !359 {
// CHECK:STDOUT:   ret void, !dbg !360
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassGenericInterfaces.P.5492150fac1e035d() #0 !dbg !361 {
// CHECK:STDOUT:   ret void, !dbg !362
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassMixedGeneric.P.81d66e6dadc9ee5c() #0 !dbg !363 {
// CHECK:STDOUT:   ret void, !dbg !364
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CPassGenericNamed.P.80195eadf48e8968() #0 !dbg !365 {
// CHECK:STDOUT:   ret void, !dbg !366
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!226}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "api.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !63 = !{null}
// CHECK:STDOUT: !64 = !DISubroutineType(types: !63)
// CHECK:STDOUT: !225 = !DIFile(filename: "order_ji.carbon", directory: "")
// CHECK:STDOUT: !226 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !225, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !227 = distinct !DISubprogram(name: "CallAll", linkageName: "_CCallAll.P", scope: null, file: !225, line: 15, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !269)
// CHECK:STDOUT: !228 = !DILocalVariable(arg: 1, scope: !227, type: !20)
// CHECK:STDOUT: !231 = !DILocation(line: 16, column: 3, scope: !227)
// CHECK:STDOUT: !233 = !DILocation(line: 17, column: 3, scope: !227)
// CHECK:STDOUT: !235 = !DILocation(line: 18, column: 3, scope: !227)
// CHECK:STDOUT: !237 = !DILocation(line: 19, column: 3, scope: !227)
// CHECK:STDOUT: !239 = !DILocation(line: 20, column: 3, scope: !227)
// CHECK:STDOUT: !241 = !DILocation(line: 21, column: 3, scope: !227)
// CHECK:STDOUT: !243 = !DILocation(line: 22, column: 3, scope: !227)
// CHECK:STDOUT: !245 = !DILocation(line: 23, column: 3, scope: !227)
// CHECK:STDOUT: !247 = !DILocation(line: 24, column: 3, scope: !227)
// CHECK:STDOUT: !249 = !DILocation(line: 25, column: 3, scope: !227)
// CHECK:STDOUT: !251 = !DILocation(line: 26, column: 3, scope: !227)
// CHECK:STDOUT: !253 = !DILocation(line: 27, column: 3, scope: !227)
// CHECK:STDOUT: !255 = !DILocation(line: 28, column: 3, scope: !227)
// CHECK:STDOUT: !256 = !DILocation(line: 29, column: 3, scope: !227)
// CHECK:STDOUT: !257 = !DILocation(line: 30, column: 3, scope: !227)
// CHECK:STDOUT: !258 = !DILocation(line: 31, column: 3, scope: !227)
// CHECK:STDOUT: !259 = !DILocation(line: 32, column: 3, scope: !227)
// CHECK:STDOUT: !260 = !DILocation(line: 33, column: 3, scope: !227)
// CHECK:STDOUT: !261 = !DILocation(line: 34, column: 3, scope: !227)
// CHECK:STDOUT: !262 = !DILocation(line: 35, column: 3, scope: !227)
// CHECK:STDOUT: !263 = !DILocation(line: 36, column: 3, scope: !227)
// CHECK:STDOUT: !264 = !DILocation(line: 37, column: 3, scope: !227)
// CHECK:STDOUT: !265 = !DILocation(line: 38, column: 3, scope: !227)
// CHECK:STDOUT: !266 = !DILocation(line: 39, column: 3, scope: !227)
// CHECK:STDOUT: !267 = !DILocation(line: 40, column: 3, scope: !227)
// CHECK:STDOUT: !268 = !DILocation(line: 15, column: 1, scope: !227)
// CHECK:STDOUT: !269 = !{!228}
// CHECK:STDOUT: !270 = distinct !DISubprogram(name: "UseExtend", linkageName: "_CUseExtend.P.e48c991293792892", scope: null, file: !18, line: 39, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !276)
// CHECK:STDOUT: !271 = !DILocalVariable(arg: 1, scope: !270, type: !20)
// CHECK:STDOUT: !273 = !DILocation(line: 40, column: 3, scope: !270)
// CHECK:STDOUT: !274 = !DILocation(line: 41, column: 3, scope: !270)
// CHECK:STDOUT: !275 = !DILocation(line: 39, column: 1, scope: !270)
// CHECK:STDOUT: !276 = !{!271}
// CHECK:STDOUT: !277 = distinct !DISubprogram(name: "UseCombined", linkageName: "_CUseCombined.P.375d578d9944a655", scope: null, file: !18, line: 44, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !283)
// CHECK:STDOUT: !278 = !DILocalVariable(arg: 1, scope: !277, type: !20)
// CHECK:STDOUT: !280 = !DILocation(line: 45, column: 3, scope: !277)
// CHECK:STDOUT: !281 = !DILocation(line: 46, column: 3, scope: !277)
// CHECK:STDOUT: !282 = !DILocation(line: 44, column: 1, scope: !277)
// CHECK:STDOUT: !283 = !{!278}
// CHECK:STDOUT: !284 = distinct !DISubprogram(name: "UseSelfImpls", linkageName: "_CUseSelfImpls.P.e45dd6f728b04c24", scope: null, file: !18, line: 49, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !288)
// CHECK:STDOUT: !285 = !DILocalVariable(arg: 1, scope: !284, type: !20)
// CHECK:STDOUT: !287 = !DILocation(line: 49, column: 1, scope: !284)
// CHECK:STDOUT: !288 = !{!285}
// CHECK:STDOUT: !289 = distinct !DISubprogram(name: "UseExtendNamed", linkageName: "_CUseExtendNamed.P.5aa512e0c6a30ad8", scope: null, file: !18, line: 51, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !293)
// CHECK:STDOUT: !290 = !DILocalVariable(arg: 1, scope: !289, type: !20)
// CHECK:STDOUT: !292 = !DILocation(line: 51, column: 1, scope: !289)
// CHECK:STDOUT: !293 = !{!290}
// CHECK:STDOUT: !294 = distinct !DISubprogram(name: "UseSelfImplsNamed", linkageName: "_CUseSelfImplsNamed.P.f39a6b6e25b469be", scope: null, file: !18, line: 53, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !298)
// CHECK:STDOUT: !295 = !DILocalVariable(arg: 1, scope: !294, type: !20)
// CHECK:STDOUT: !297 = !DILocation(line: 53, column: 1, scope: !294)
// CHECK:STDOUT: !298 = !{!295}
// CHECK:STDOUT: !299 = distinct !DISubprogram(name: "UseRewrites", linkageName: "_CUseRewrites.P.31b24df723ad469b", scope: null, file: !18, line: 55, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !303)
// CHECK:STDOUT: !300 = !DILocalVariable(arg: 1, scope: !299, type: !20)
// CHECK:STDOUT: !302 = !DILocation(line: 55, column: 1, scope: !299)
// CHECK:STDOUT: !303 = !{!300}
// CHECK:STDOUT: !304 = distinct !DISubprogram(name: "UseTypeImpls", linkageName: "_CUseTypeImpls.P.0413a0433372a865", scope: null, file: !18, line: 57, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !308)
// CHECK:STDOUT: !305 = !DILocalVariable(arg: 1, scope: !304, type: !20)
// CHECK:STDOUT: !307 = !DILocation(line: 57, column: 1, scope: !304)
// CHECK:STDOUT: !308 = !{!305}
// CHECK:STDOUT: !309 = distinct !DISubprogram(name: "UseTypeImplsDistinct", linkageName: "_CUseTypeImplsDistinct.P.3f6aad036de57af3", scope: null, file: !18, line: 59, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !313)
// CHECK:STDOUT: !310 = !DILocalVariable(arg: 1, scope: !309, type: !20)
// CHECK:STDOUT: !312 = !DILocation(line: 59, column: 1, scope: !309)
// CHECK:STDOUT: !313 = !{!310}
// CHECK:STDOUT: !314 = distinct !DISubprogram(name: "UseTypeImplsNamed", linkageName: "_CUseTypeImplsNamed.P.8f29dacafa77a22c", scope: null, file: !18, line: 61, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !318)
// CHECK:STDOUT: !315 = !DILocalVariable(arg: 1, scope: !314, type: !20)
// CHECK:STDOUT: !317 = !DILocation(line: 61, column: 1, scope: !314)
// CHECK:STDOUT: !318 = !{!315}
// CHECK:STDOUT: !319 = distinct !DISubprogram(name: "UseTypeImplsNamedDistinct", linkageName: "_CUseTypeImplsNamedDistinct.P.526d83278341efe8", scope: null, file: !18, line: 63, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !323)
// CHECK:STDOUT: !320 = !DILocalVariable(arg: 1, scope: !319, type: !20)
// CHECK:STDOUT: !322 = !DILocation(line: 63, column: 1, scope: !319)
// CHECK:STDOUT: !323 = !{!320}
// CHECK:STDOUT: !324 = distinct !DISubprogram(name: "UseGenericInterfaces", linkageName: "_CUseGenericInterfaces.P.763094246914c5ac", scope: null, file: !18, line: 68, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !330)
// CHECK:STDOUT: !325 = !DILocalVariable(arg: 1, scope: !324, type: !20)
// CHECK:STDOUT: !327 = !DILocation(line: 69, column: 3, scope: !324)
// CHECK:STDOUT: !328 = !DILocation(line: 70, column: 3, scope: !324)
// CHECK:STDOUT: !329 = !DILocation(line: 68, column: 1, scope: !324)
// CHECK:STDOUT: !330 = !{!325}
// CHECK:STDOUT: !331 = distinct !DISubprogram(name: "UseMixedGeneric", linkageName: "_CUseMixedGeneric.P.9484f35e49a49274", scope: null, file: !18, line: 73, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !337)
// CHECK:STDOUT: !332 = !DILocalVariable(arg: 1, scope: !331, type: !20)
// CHECK:STDOUT: !334 = !DILocation(line: 74, column: 3, scope: !331)
// CHECK:STDOUT: !335 = !DILocation(line: 75, column: 3, scope: !331)
// CHECK:STDOUT: !336 = !DILocation(line: 73, column: 1, scope: !331)
// CHECK:STDOUT: !337 = !{!332}
// CHECK:STDOUT: !338 = distinct !DISubprogram(name: "UseGenericNamed", linkageName: "_CUseGenericNamed.P.aecacf75af673d02", scope: null, file: !18, line: 78, type: !22, spFlags: DISPFlagDefinition, unit: !226, retainedNodes: !342)
// CHECK:STDOUT: !339 = !DILocalVariable(arg: 1, scope: !338, type: !20)
// CHECK:STDOUT: !341 = !DILocation(line: 78, column: 1, scope: !338)
// CHECK:STDOUT: !342 = !{!339}
// CHECK:STDOUT: !343 = distinct !DISubprogram(name: "PassExtend", linkageName: "_CPassExtend.P.08666146e9d2f3ae", scope: null, file: !18, line: 80, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !344 = !DILocation(line: 80, column: 1, scope: !343)
// CHECK:STDOUT: !345 = distinct !DISubprogram(name: "PassSelfImpls", linkageName: "_CPassSelfImpls.P.494dccbe4db4e0ac", scope: null, file: !18, line: 81, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !346 = !DILocation(line: 81, column: 1, scope: !345)
// CHECK:STDOUT: !347 = distinct !DISubprogram(name: "PassExtendNamed", linkageName: "_CPassExtendNamed.P.777d15135806fffd", scope: null, file: !18, line: 82, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !348 = !DILocation(line: 82, column: 1, scope: !347)
// CHECK:STDOUT: !349 = distinct !DISubprogram(name: "PassSelfImplsNamed", linkageName: "_CPassSelfImplsNamed.P.6b9fcd76c64c57ce", scope: null, file: !18, line: 83, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !350 = !DILocation(line: 83, column: 1, scope: !349)
// CHECK:STDOUT: !351 = distinct !DISubprogram(name: "PassRewrites", linkageName: "_CPassRewrites.P.8bbb0f472bf24881", scope: null, file: !18, line: 84, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !352 = !DILocation(line: 84, column: 1, scope: !351)
// CHECK:STDOUT: !353 = distinct !DISubprogram(name: "PassTypeImpls", linkageName: "_CPassTypeImpls.P.f1a15aec90ce1aa7", scope: null, file: !18, line: 85, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !354 = !DILocation(line: 85, column: 1, scope: !353)
// CHECK:STDOUT: !355 = distinct !DISubprogram(name: "PassTypeImplsDistinct", linkageName: "_CPassTypeImplsDistinct.P.f02c6088be0e37fb", scope: null, file: !18, line: 86, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !356 = !DILocation(line: 86, column: 1, scope: !355)
// CHECK:STDOUT: !357 = distinct !DISubprogram(name: "PassTypeImplsNamed", linkageName: "_CPassTypeImplsNamed.P.c88ba1531d123365", scope: null, file: !18, line: 87, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !358 = !DILocation(line: 87, column: 1, scope: !357)
// CHECK:STDOUT: !359 = distinct !DISubprogram(name: "PassTypeImplsNamedDistinct", linkageName: "_CPassTypeImplsNamedDistinct.P.a00283840231563d", scope: null, file: !18, line: 88, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !360 = !DILocation(line: 88, column: 1, scope: !359)
// CHECK:STDOUT: !361 = distinct !DISubprogram(name: "PassGenericInterfaces", linkageName: "_CPassGenericInterfaces.P.5492150fac1e035d", scope: null, file: !18, line: 89, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !362 = !DILocation(line: 89, column: 1, scope: !361)
// CHECK:STDOUT: !363 = distinct !DISubprogram(name: "PassMixedGeneric", linkageName: "_CPassMixedGeneric.P.81d66e6dadc9ee5c", scope: null, file: !18, line: 90, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !364 = !DILocation(line: 90, column: 1, scope: !363)
// CHECK:STDOUT: !365 = distinct !DISubprogram(name: "PassGenericNamed", linkageName: "_CPassGenericNamed.P.80195eadf48e8968", scope: null, file: !18, line: 91, type: !64, spFlags: DISPFlagDefinition, unit: !226)
// CHECK:STDOUT: !366 = !DILocation(line: 91, column: 1, scope: !365)
// CHECK:STDOUT:
