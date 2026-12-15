// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/var/const_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/var/const_destroy.carbon

// --- types.carbon

library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}

class HasTrivialDestruction {}

// --- const_class.carbon

library "[[@TEST_NAME]]";
import library "types";

fn MakeConst() -> const HasNonTrivialDestruction;

fn Test() {
  MakeConst();
}

// --- const_class_with_field.carbon

library "[[@TEST_NAME]]";
import library "types";

class Outer {
  var x: HasNonTrivialDestruction;

  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}

fn MakeConst() -> const Outer;

fn Test() {
  MakeConst();
}

// --- nontrivial_const_generic.carbon

library "[[@TEST_NAME]]";
import library "types";

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.StaticDestroy` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.StaticDestroy(ref x);
}

fn Test(ref x: const HasNonTrivialDestruction) {
  DestroyGeneric(ref x);
}

// --- trivial_const_generic.carbon

library "[[@TEST_NAME]]";
import library "types";

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.StaticDestroy` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.StaticDestroy(ref x);
}

fn Test(ref x: const HasTrivialDestruction) {
  DestroyGeneric(ref x);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'types.carbon'
// CHECK:STDOUT: source_filename = "types.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!13}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !12 = !DIFile(filename: "types.carbon", directory: "")
// CHECK:STDOUT: !13 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !12, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'const_class.carbon'
// CHECK:STDOUT: source_filename = "const_class.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeConst.Main(ptr sret({}))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main() #0 !dbg !23 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc8_13.1.temp = alloca {}, align 1, !dbg !24
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc8_13.1.temp), !dbg !24
// CHECK:STDOUT:   call void @_CMakeConst.Main(ptr %.loc8_13.1.temp), !dbg !24
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.39dd08879b350e3f(ptr %.loc8_13.1.temp), !dbg !24
// CHECK:STDOUT:   ret void, !dbg !25
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !26 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !28
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.39dd08879b350e3f(ptr %t) #0 !dbg !30 {
// CHECK:STDOUT:   call void @"_COp.58c0630135b566d8:DestroyImpl.Core.e91bd10ea7547baa"(ptr %t), !dbg !33
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !34
// CHECK:STDOUT:   ret void, !dbg !35
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp.58c0630135b566d8:DestroyImpl.Core.e91bd10ea7547baa"(ptr %self) #0 !dbg !37 {
// CHECK:STDOUT:   call void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr %self), !dbg !42
// CHECK:STDOUT:   ret void, !dbg !43
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!18}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !17 = !DIFile(filename: "const_class.carbon", directory: "")
// CHECK:STDOUT: !18 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !17, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !21 = !{null}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !23 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !17, line: 7, type: !22, spFlags: DISPFlagDefinition, unit: !18)
// CHECK:STDOUT: !24 = !DILocation(line: 8, column: 3, scope: !23)
// CHECK:STDOUT: !25 = !DILocation(line: 7, column: 1, scope: !23)
// CHECK:STDOUT: !26 = distinct !DISubprogram(name: "Op", linkageName: "_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core", scope: null, file: !17, line: 8, type: !16, spFlags: DISPFlagDefinition, unit: !18, retainedNodes: !29)
// CHECK:STDOUT: !27 = !DILocalVariable(arg: 1, scope: !26, type: !14)
// CHECK:STDOUT: !28 = !DILocation(line: 8, column: 3, scope: !26)
// CHECK:STDOUT: !29 = !{!27}
// CHECK:STDOUT: !30 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.39dd08879b350e3f", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !18, retainedNodes: !36)
// CHECK:STDOUT: !31 = !DILocalVariable(arg: 1, scope: !30, type: !14)
// CHECK:STDOUT: !33 = !DILocation(line: 29, column: 5, scope: !30)
// CHECK:STDOUT: !34 = !DILocation(line: 30, column: 5, scope: !30)
// CHECK:STDOUT: !35 = !DILocation(line: 28, column: 1, scope: !30)
// CHECK:STDOUT: !36 = !{!31}
// CHECK:STDOUT: !37 = distinct !DISubprogram(name: "Op", linkageName: "_COp.58c0630135b566d8:DestroyImpl.Core.e91bd10ea7547baa", scope: null, file: !4, line: 47, type: !16, spFlags: DISPFlagDefinition, unit: !18, retainedNodes: !44)
// CHECK:STDOUT: !38 = !DILocalVariable(arg: 1, scope: !37, type: !14)
// CHECK:STDOUT: !42 = !DILocation(line: 48, column: 7, scope: !37)
// CHECK:STDOUT: !43 = !DILocation(line: 47, column: 5, scope: !37)
// CHECK:STDOUT: !44 = !{!38}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'const_class_with_field.carbon'
// CHECK:STDOUT: source_filename = "const_class_with_field.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.Outer.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeConst.Main(ptr sret({ {} }))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main() #0 !dbg !47 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.temp = alloca { {} }, align 1, !dbg !48
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc16_13.1.temp), !dbg !48
// CHECK:STDOUT:   call void @_CMakeConst.Main(ptr %.loc16_13.1.temp), !dbg !48
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.1e5324fe4fa43393(ptr %.loc16_13.1.temp), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !49
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.11ffe6dfe346d6c1:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !52
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.28d4458dd1d7a3a5(ptr %.loc16_13.1.x), !dbg !52
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.e396a6d79af5a9e1:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !54 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !56
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.28d4458dd1d7a3a5(ptr %.loc16_13.1.x), !dbg !56
// CHECK:STDOUT:   ret void, !dbg !56
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.cba4320f7981027b:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !58 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !60
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.099ddf018135f5ca(ptr %.loc16_13.1.x), !dbg !60
// CHECK:STDOUT:   ret void, !dbg !60
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !62 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !64
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.1e5324fe4fa43393(ptr %t) #0 !dbg !66 {
// CHECK:STDOUT:   call void @"_COp.58c0630135b566d8:DestroyImpl.Core.19aad5ab38da6057"(ptr %t), !dbg !69
// CHECK:STDOUT:   call void @"_COp.cba4320f7981027b:core.SubobjectDestroy.Core"(ptr %t), !dbg !70
// CHECK:STDOUT:   ret void, !dbg !71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.28d4458dd1d7a3a5(ptr %t) #0 !dbg !73 {
// CHECK:STDOUT:   call void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr %t), !dbg !76
// CHECK:STDOUT:   ret void, !dbg !78
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.099ddf018135f5ca(ptr %t) #0 !dbg !80 {
// CHECK:STDOUT:   call void @"_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5"(ptr %t), !dbg !83
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !84
// CHECK:STDOUT:   ret void, !dbg !85
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp.58c0630135b566d8:DestroyImpl.Core.19aad5ab38da6057"(ptr %self) #0 !dbg !87 {
// CHECK:STDOUT:   call void @"_COp.Outer.Main:DestroyImpl.Core"(ptr %self), !dbg !92
// CHECK:STDOUT:   ret void, !dbg !93
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5"(ptr %self) #0 !dbg !95 {
// CHECK:STDOUT:   call void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr %self), !dbg !100
// CHECK:STDOUT:   ret void, !dbg !101
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @_CStaticDestroy.Core.28d4458dd1d7a3a5, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!46}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !21 = !{null}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !45 = !DIFile(filename: "const_class_with_field.carbon", directory: "")
// CHECK:STDOUT: !46 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !45, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !47 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !45, line: 15, type: !22, spFlags: DISPFlagDefinition, unit: !46)
// CHECK:STDOUT: !48 = !DILocation(line: 16, column: 3, scope: !47)
// CHECK:STDOUT: !49 = !DILocation(line: 15, column: 1, scope: !47)
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "Op", linkageName: "_COp.11ffe6dfe346d6c1:core.SubobjectDestroy.Core", scope: null, file: !45, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !53)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !14)
// CHECK:STDOUT: !52 = !DILocation(line: 16, column: 3, scope: !50)
// CHECK:STDOUT: !53 = !{!51}
// CHECK:STDOUT: !54 = distinct !DISubprogram(name: "Op", linkageName: "_COp.e396a6d79af5a9e1:core.SubobjectDestroy.Core", scope: null, file: !45, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !57)
// CHECK:STDOUT: !55 = !DILocalVariable(arg: 1, scope: !54, type: !14)
// CHECK:STDOUT: !56 = !DILocation(line: 16, column: 3, scope: !54)
// CHECK:STDOUT: !57 = !{!55}
// CHECK:STDOUT: !58 = distinct !DISubprogram(name: "Op", linkageName: "_COp.cba4320f7981027b:core.SubobjectDestroy.Core", scope: null, file: !45, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !61)
// CHECK:STDOUT: !59 = !DILocalVariable(arg: 1, scope: !58, type: !14)
// CHECK:STDOUT: !60 = !DILocation(line: 16, column: 3, scope: !58)
// CHECK:STDOUT: !61 = !{!59}
// CHECK:STDOUT: !62 = distinct !DISubprogram(name: "Op", linkageName: "_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core", scope: null, file: !45, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !65)
// CHECK:STDOUT: !63 = !DILocalVariable(arg: 1, scope: !62, type: !14)
// CHECK:STDOUT: !64 = !DILocation(line: 16, column: 3, scope: !62)
// CHECK:STDOUT: !65 = !{!63}
// CHECK:STDOUT: !66 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.1e5324fe4fa43393", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !72)
// CHECK:STDOUT: !67 = !DILocalVariable(arg: 1, scope: !66, type: !14)
// CHECK:STDOUT: !69 = !DILocation(line: 29, column: 5, scope: !66)
// CHECK:STDOUT: !70 = !DILocation(line: 30, column: 5, scope: !66)
// CHECK:STDOUT: !71 = !DILocation(line: 28, column: 1, scope: !66)
// CHECK:STDOUT: !72 = !{!67}
// CHECK:STDOUT: !73 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.28d4458dd1d7a3a5", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !79)
// CHECK:STDOUT: !74 = !DILocalVariable(arg: 1, scope: !73, type: !14)
// CHECK:STDOUT: !76 = !DILocation(line: 29, column: 5, scope: !73)
// CHECK:STDOUT: !78 = !DILocation(line: 28, column: 1, scope: !73)
// CHECK:STDOUT: !79 = !{!74}
// CHECK:STDOUT: !80 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.099ddf018135f5ca", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !86)
// CHECK:STDOUT: !81 = !DILocalVariable(arg: 1, scope: !80, type: !14)
// CHECK:STDOUT: !83 = !DILocation(line: 29, column: 5, scope: !80)
// CHECK:STDOUT: !84 = !DILocation(line: 30, column: 5, scope: !80)
// CHECK:STDOUT: !85 = !DILocation(line: 28, column: 1, scope: !80)
// CHECK:STDOUT: !86 = !{!81}
// CHECK:STDOUT: !87 = distinct !DISubprogram(name: "Op", linkageName: "_COp.58c0630135b566d8:DestroyImpl.Core.19aad5ab38da6057", scope: null, file: !4, line: 47, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !94)
// CHECK:STDOUT: !88 = !DILocalVariable(arg: 1, scope: !87, type: !14)
// CHECK:STDOUT: !92 = !DILocation(line: 48, column: 7, scope: !87)
// CHECK:STDOUT: !93 = !DILocation(line: 47, column: 5, scope: !87)
// CHECK:STDOUT: !94 = !{!88}
// CHECK:STDOUT: !95 = distinct !DISubprogram(name: "Op", linkageName: "_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5", scope: null, file: !4, line: 47, type: !16, spFlags: DISPFlagDefinition, unit: !46, retainedNodes: !102)
// CHECK:STDOUT: !96 = !DILocalVariable(arg: 1, scope: !95, type: !14)
// CHECK:STDOUT: !100 = !DILocation(line: 48, column: 7, scope: !95)
// CHECK:STDOUT: !101 = !DILocation(line: 47, column: 5, scope: !95)
// CHECK:STDOUT: !102 = !{!96}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'nontrivial_const_generic.carbon'
// CHECK:STDOUT: source_filename = "nontrivial_const_generic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main(ptr %x) #0 !dbg !105 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CDestroyGeneric.Main.099ddf018135f5ca(ptr %x), !dbg !110
// CHECK:STDOUT:   ret void, !dbg !111
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !113 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !115
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CDestroyGeneric.Main.099ddf018135f5ca(ptr %x) #0 !dbg !117 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.099ddf018135f5ca(ptr %x), !dbg !122
// CHECK:STDOUT:   ret void, !dbg !123
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.099ddf018135f5ca(ptr %t) #0 !dbg !125 {
// CHECK:STDOUT:   call void @"_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5"(ptr %t), !dbg !128
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !129
// CHECK:STDOUT:   ret void, !dbg !130
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5"(ptr %self) #0 !dbg !132 {
// CHECK:STDOUT:   call void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr %self), !dbg !137
// CHECK:STDOUT:   ret void, !dbg !138
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!104}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !103 = !DIFile(filename: "nontrivial_const_generic.carbon", directory: "")
// CHECK:STDOUT: !104 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !103, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !105 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !103, line: 12, type: !16, spFlags: DISPFlagDefinition, unit: !104, retainedNodes: !112)
// CHECK:STDOUT: !106 = !DILocalVariable(arg: 1, scope: !105, type: !14)
// CHECK:STDOUT: !110 = !DILocation(line: 13, column: 3, scope: !105)
// CHECK:STDOUT: !111 = !DILocation(line: 12, column: 1, scope: !105)
// CHECK:STDOUT: !112 = !{!106}
// CHECK:STDOUT: !113 = distinct !DISubprogram(name: "Op", linkageName: "_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core", scope: null, file: !103, line: 13, type: !16, spFlags: DISPFlagDefinition, unit: !104, retainedNodes: !116)
// CHECK:STDOUT: !114 = !DILocalVariable(arg: 1, scope: !113, type: !14)
// CHECK:STDOUT: !115 = !DILocation(line: 13, column: 3, scope: !113)
// CHECK:STDOUT: !116 = !{!114}
// CHECK:STDOUT: !117 = distinct !DISubprogram(name: "DestroyGeneric", linkageName: "_CDestroyGeneric.Main.099ddf018135f5ca", scope: null, file: !103, line: 5, type: !16, spFlags: DISPFlagDefinition, unit: !104, retainedNodes: !124)
// CHECK:STDOUT: !118 = !DILocalVariable(arg: 1, scope: !117, type: !14)
// CHECK:STDOUT: !122 = !DILocation(line: 9, column: 3, scope: !117)
// CHECK:STDOUT: !123 = !DILocation(line: 5, column: 1, scope: !117)
// CHECK:STDOUT: !124 = !{!118}
// CHECK:STDOUT: !125 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.099ddf018135f5ca", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !104, retainedNodes: !131)
// CHECK:STDOUT: !126 = !DILocalVariable(arg: 1, scope: !125, type: !14)
// CHECK:STDOUT: !128 = !DILocation(line: 29, column: 5, scope: !125)
// CHECK:STDOUT: !129 = !DILocation(line: 30, column: 5, scope: !125)
// CHECK:STDOUT: !130 = !DILocation(line: 28, column: 1, scope: !125)
// CHECK:STDOUT: !131 = !{!126}
// CHECK:STDOUT: !132 = distinct !DISubprogram(name: "Op", linkageName: "_COp.58c0630135b566d8:DestroyImpl.Core.28d4458dd1d7a3a5", scope: null, file: !4, line: 47, type: !16, spFlags: DISPFlagDefinition, unit: !104, retainedNodes: !139)
// CHECK:STDOUT: !133 = !DILocalVariable(arg: 1, scope: !132, type: !14)
// CHECK:STDOUT: !137 = !DILocation(line: 48, column: 7, scope: !132)
// CHECK:STDOUT: !138 = !DILocation(line: 47, column: 5, scope: !132)
// CHECK:STDOUT: !139 = !{!133}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'trivial_const_generic.carbon'
// CHECK:STDOUT: source_filename = "trivial_const_generic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main(ptr %x) #0 !dbg !142 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CDestroyGeneric.Main.f2a43bef64a3cfca(ptr %x), !dbg !147
// CHECK:STDOUT:   ret void, !dbg !148
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CDestroyGeneric.Main.f2a43bef64a3cfca(ptr %x) #0 !dbg !150 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CStaticDestroy.Core.f2a43bef64a3cfca(ptr %x), !dbg !155
// CHECK:STDOUT:   ret void, !dbg !156
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CStaticDestroy.Core.f2a43bef64a3cfca(ptr %t) #0 !dbg !158 {
// CHECK:STDOUT:   ret void, !dbg !163
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!141}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !140 = !DIFile(filename: "trivial_const_generic.carbon", directory: "")
// CHECK:STDOUT: !141 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !140, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !142 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !140, line: 12, type: !16, spFlags: DISPFlagDefinition, unit: !141, retainedNodes: !149)
// CHECK:STDOUT: !143 = !DILocalVariable(arg: 1, scope: !142, type: !14)
// CHECK:STDOUT: !147 = !DILocation(line: 13, column: 3, scope: !142)
// CHECK:STDOUT: !148 = !DILocation(line: 12, column: 1, scope: !142)
// CHECK:STDOUT: !149 = !{!143}
// CHECK:STDOUT: !150 = distinct !DISubprogram(name: "DestroyGeneric", linkageName: "_CDestroyGeneric.Main.f2a43bef64a3cfca", scope: null, file: !140, line: 5, type: !16, spFlags: DISPFlagDefinition, unit: !141, retainedNodes: !157)
// CHECK:STDOUT: !151 = !DILocalVariable(arg: 1, scope: !150, type: !14)
// CHECK:STDOUT: !155 = !DILocation(line: 9, column: 3, scope: !150)
// CHECK:STDOUT: !156 = !DILocation(line: 5, column: 1, scope: !150)
// CHECK:STDOUT: !157 = !{!151}
// CHECK:STDOUT: !158 = distinct !DISubprogram(name: "StaticDestroy", linkageName: "_CStaticDestroy.Core.f2a43bef64a3cfca", scope: null, file: !4, line: 28, type: !16, spFlags: DISPFlagDefinition, unit: !141, retainedNodes: !164)
// CHECK:STDOUT: !159 = !DILocalVariable(arg: 1, scope: !158, type: !14)
// CHECK:STDOUT: !163 = !DILocation(line: 28, column: 1, scope: !158)
// CHECK:STDOUT: !164 = !{!159}
// CHECK:STDOUT:
