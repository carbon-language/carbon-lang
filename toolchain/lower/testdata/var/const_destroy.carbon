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
  // Explicitly call `Core.SelfDestruct` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.SelfDestruct(ref x);
}

fn Test(ref x: const HasNonTrivialDestruction) {
  DestroyGeneric(ref x);
}

// --- trivial_const_generic.carbon

library "[[@TEST_NAME]]";
import library "types";

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.SelfDestruct` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.SelfDestruct(ref x);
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
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.13bc9f5db2cbae96(ptr %.loc8_13.1.temp), !dbg !24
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
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.13bc9f5db2cbae96(ptr %t) #0 !dbg !30 {
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !34
// CHECK:STDOUT:   ret void, !dbg !35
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
// CHECK:STDOUT: !30 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.13bc9f5db2cbae96", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !18, retainedNodes: !36)
// CHECK:STDOUT: !31 = !DILocalVariable(arg: 1, scope: !30, type: !14)
// CHECK:STDOUT: !34 = !DILocation(line: 34, column: 5, scope: !30)
// CHECK:STDOUT: !35 = !DILocation(line: 32, column: 1, scope: !30)
// CHECK:STDOUT: !36 = !{!31}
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
// CHECK:STDOUT: define void @_CTest.Main() #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.temp = alloca { {} }, align 1, !dbg !40
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc16_13.1.temp), !dbg !40
// CHECK:STDOUT:   call void @_CMakeConst.Main(ptr %.loc16_13.1.temp), !dbg !40
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.532d23a02bbfa92e(ptr %.loc16_13.1.temp), !dbg !40
// CHECK:STDOUT:   ret void, !dbg !41
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.11ffe6dfe346d6c1:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !42 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !44
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.28d4458dd1d7a3a5(ptr %.loc16_13.1.x), !dbg !44
// CHECK:STDOUT:   ret void, !dbg !44
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.e396a6d79af5a9e1:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !46 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !48
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.28d4458dd1d7a3a5(ptr %.loc16_13.1.x), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.cba4320f7981027b:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc16_13.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !52
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ce25ce4ab6c0e490(ptr %.loc16_13.1.x), !dbg !52
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !54 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !56
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.532d23a02bbfa92e(ptr %t) #0 !dbg !58 {
// CHECK:STDOUT:   call void @"_COp.cba4320f7981027b:core.SubobjectDestroy.Core"(ptr %t), !dbg !62
// CHECK:STDOUT:   ret void, !dbg !63
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.28d4458dd1d7a3a5(ptr %t) #0 !dbg !65 {
// CHECK:STDOUT:   call void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr %t), !dbg !68
// CHECK:STDOUT:   ret void, !dbg !70
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.ce25ce4ab6c0e490(ptr %t) #0 !dbg !72 {
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !76
// CHECK:STDOUT:   ret void, !dbg !77
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @_CSelfDestruct.Core.28d4458dd1d7a3a5, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!38}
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
// CHECK:STDOUT: !37 = !DIFile(filename: "const_class_with_field.carbon", directory: "")
// CHECK:STDOUT: !38 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !37, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !37, line: 15, type: !22, spFlags: DISPFlagDefinition, unit: !38)
// CHECK:STDOUT: !40 = !DILocation(line: 16, column: 3, scope: !39)
// CHECK:STDOUT: !41 = !DILocation(line: 15, column: 1, scope: !39)
// CHECK:STDOUT: !42 = distinct !DISubprogram(name: "Op", linkageName: "_COp.11ffe6dfe346d6c1:core.SubobjectDestroy.Core", scope: null, file: !37, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !45)
// CHECK:STDOUT: !43 = !DILocalVariable(arg: 1, scope: !42, type: !14)
// CHECK:STDOUT: !44 = !DILocation(line: 16, column: 3, scope: !42)
// CHECK:STDOUT: !45 = !{!43}
// CHECK:STDOUT: !46 = distinct !DISubprogram(name: "Op", linkageName: "_COp.e396a6d79af5a9e1:core.SubobjectDestroy.Core", scope: null, file: !37, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !49)
// CHECK:STDOUT: !47 = !DILocalVariable(arg: 1, scope: !46, type: !14)
// CHECK:STDOUT: !48 = !DILocation(line: 16, column: 3, scope: !46)
// CHECK:STDOUT: !49 = !{!47}
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "Op", linkageName: "_COp.cba4320f7981027b:core.SubobjectDestroy.Core", scope: null, file: !37, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !53)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !14)
// CHECK:STDOUT: !52 = !DILocation(line: 16, column: 3, scope: !50)
// CHECK:STDOUT: !53 = !{!51}
// CHECK:STDOUT: !54 = distinct !DISubprogram(name: "Op", linkageName: "_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core", scope: null, file: !37, line: 16, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !57)
// CHECK:STDOUT: !55 = !DILocalVariable(arg: 1, scope: !54, type: !14)
// CHECK:STDOUT: !56 = !DILocation(line: 16, column: 3, scope: !54)
// CHECK:STDOUT: !57 = !{!55}
// CHECK:STDOUT: !58 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.532d23a02bbfa92e", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !64)
// CHECK:STDOUT: !59 = !DILocalVariable(arg: 1, scope: !58, type: !14)
// CHECK:STDOUT: !62 = !DILocation(line: 34, column: 5, scope: !58)
// CHECK:STDOUT: !63 = !DILocation(line: 32, column: 1, scope: !58)
// CHECK:STDOUT: !64 = !{!59}
// CHECK:STDOUT: !65 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.28d4458dd1d7a3a5", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !71)
// CHECK:STDOUT: !66 = !DILocalVariable(arg: 1, scope: !65, type: !14)
// CHECK:STDOUT: !68 = !DILocation(line: 33, column: 5, scope: !65)
// CHECK:STDOUT: !70 = !DILocation(line: 32, column: 1, scope: !65)
// CHECK:STDOUT: !71 = !{!66}
// CHECK:STDOUT: !72 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.ce25ce4ab6c0e490", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !38, retainedNodes: !78)
// CHECK:STDOUT: !73 = !DILocalVariable(arg: 1, scope: !72, type: !14)
// CHECK:STDOUT: !76 = !DILocation(line: 34, column: 5, scope: !72)
// CHECK:STDOUT: !77 = !DILocation(line: 32, column: 1, scope: !72)
// CHECK:STDOUT: !78 = !{!73}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'nontrivial_const_generic.carbon'
// CHECK:STDOUT: source_filename = "nontrivial_const_generic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main(ptr %x) #0 !dbg !81 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CDestroyGeneric.Main.ce25ce4ab6c0e490(ptr %x), !dbg !86
// CHECK:STDOUT:   ret void, !dbg !87
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.HasNonTrivialDestruction.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !89 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !91
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CDestroyGeneric.Main.ce25ce4ab6c0e490(ptr %x) #0 !dbg !93 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ce25ce4ab6c0e490(ptr %x), !dbg !98
// CHECK:STDOUT:   ret void, !dbg !99
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.ce25ce4ab6c0e490(ptr %t) #0 !dbg !101 {
// CHECK:STDOUT:   call void @"_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core"(ptr %t), !dbg !105
// CHECK:STDOUT:   ret void, !dbg !106
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!80}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !79 = !DIFile(filename: "nontrivial_const_generic.carbon", directory: "")
// CHECK:STDOUT: !80 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !79, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !81 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !79, line: 12, type: !16, spFlags: DISPFlagDefinition, unit: !80, retainedNodes: !88)
// CHECK:STDOUT: !82 = !DILocalVariable(arg: 1, scope: !81, type: !14)
// CHECK:STDOUT: !86 = !DILocation(line: 13, column: 3, scope: !81)
// CHECK:STDOUT: !87 = !DILocation(line: 12, column: 1, scope: !81)
// CHECK:STDOUT: !88 = !{!82}
// CHECK:STDOUT: !89 = distinct !DISubprogram(name: "Op", linkageName: "_COp.85d9c11f02ff9acb:core.SubobjectDestroy.Core", scope: null, file: !79, line: 13, type: !16, spFlags: DISPFlagDefinition, unit: !80, retainedNodes: !92)
// CHECK:STDOUT: !90 = !DILocalVariable(arg: 1, scope: !89, type: !14)
// CHECK:STDOUT: !91 = !DILocation(line: 13, column: 3, scope: !89)
// CHECK:STDOUT: !92 = !{!90}
// CHECK:STDOUT: !93 = distinct !DISubprogram(name: "DestroyGeneric", linkageName: "_CDestroyGeneric.Main.ce25ce4ab6c0e490", scope: null, file: !79, line: 5, type: !16, spFlags: DISPFlagDefinition, unit: !80, retainedNodes: !100)
// CHECK:STDOUT: !94 = !DILocalVariable(arg: 1, scope: !93, type: !14)
// CHECK:STDOUT: !98 = !DILocation(line: 9, column: 3, scope: !93)
// CHECK:STDOUT: !99 = !DILocation(line: 5, column: 1, scope: !93)
// CHECK:STDOUT: !100 = !{!94}
// CHECK:STDOUT: !101 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.ce25ce4ab6c0e490", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !80, retainedNodes: !107)
// CHECK:STDOUT: !102 = !DILocalVariable(arg: 1, scope: !101, type: !14)
// CHECK:STDOUT: !105 = !DILocation(line: 34, column: 5, scope: !101)
// CHECK:STDOUT: !106 = !DILocation(line: 32, column: 1, scope: !101)
// CHECK:STDOUT: !107 = !{!102}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'trivial_const_generic.carbon'
// CHECK:STDOUT: source_filename = "trivial_const_generic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTest.Main(ptr %x) #0 !dbg !110 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CDestroyGeneric.Main.1e31dd311dc59d7c(ptr %x), !dbg !115
// CHECK:STDOUT:   ret void, !dbg !116
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CDestroyGeneric.Main.1e31dd311dc59d7c(ptr %x) #0 !dbg !118 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.1e31dd311dc59d7c(ptr %x), !dbg !123
// CHECK:STDOUT:   ret void, !dbg !124
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.1e31dd311dc59d7c(ptr %t) #0 !dbg !126 {
// CHECK:STDOUT:   ret void, !dbg !131
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!109}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !15 = !{null, !14}
// CHECK:STDOUT: !16 = !DISubroutineType(types: !15)
// CHECK:STDOUT: !108 = !DIFile(filename: "trivial_const_generic.carbon", directory: "")
// CHECK:STDOUT: !109 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !108, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !110 = distinct !DISubprogram(name: "Test", linkageName: "_CTest.Main", scope: null, file: !108, line: 12, type: !16, spFlags: DISPFlagDefinition, unit: !109, retainedNodes: !117)
// CHECK:STDOUT: !111 = !DILocalVariable(arg: 1, scope: !110, type: !14)
// CHECK:STDOUT: !115 = !DILocation(line: 13, column: 3, scope: !110)
// CHECK:STDOUT: !116 = !DILocation(line: 12, column: 1, scope: !110)
// CHECK:STDOUT: !117 = !{!111}
// CHECK:STDOUT: !118 = distinct !DISubprogram(name: "DestroyGeneric", linkageName: "_CDestroyGeneric.Main.1e31dd311dc59d7c", scope: null, file: !108, line: 5, type: !16, spFlags: DISPFlagDefinition, unit: !109, retainedNodes: !125)
// CHECK:STDOUT: !119 = !DILocalVariable(arg: 1, scope: !118, type: !14)
// CHECK:STDOUT: !123 = !DILocation(line: 9, column: 3, scope: !118)
// CHECK:STDOUT: !124 = !DILocation(line: 5, column: 1, scope: !118)
// CHECK:STDOUT: !125 = !{!119}
// CHECK:STDOUT: !126 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.1e31dd311dc59d7c", scope: null, file: !4, line: 32, type: !16, spFlags: DISPFlagDefinition, unit: !109, retainedNodes: !132)
// CHECK:STDOUT: !127 = !DILocalVariable(arg: 1, scope: !126, type: !14)
// CHECK:STDOUT: !131 = !DILocation(line: 32, column: 1, scope: !126)
// CHECK:STDOUT: !132 = !{!127}
// CHECK:STDOUT:
