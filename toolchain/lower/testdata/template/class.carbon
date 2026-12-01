// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/template/class.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/template/class.carbon

// --- init_class.carbon
library "[[@TEST_NAME]]";

class B {
  impl as Core.Copy {
    fn Op(unused self) -> Self {
      return {};
    }
  }
}

class A(template T: type) {
  fn Make(v: T) -> A(T) {
    return {
      .field = v,
    };
  }

  var field: T;
}

fn Run() {
  A(B).Make({});
}

// --- alias_member_in_template.carbon
library "[[@TEST_NAME]]";

class Cache {
  class ScopedLookup {}
}

class Box(template T: type) {
  alias C = T.ScopedLookup;
  var x: C;
}

fn F(template T: type) {
  alias C = T.ScopedLookup;
  var unused l: C = {};
}

fn Trigger() {
  var unused b: Box(Cache) = {.x = {}};
  var unused l: Box(Cache).C = {};
  F(Cache);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'init_class.carbon'
// CHECK:STDOUT: source_filename = "init_class.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @B.val = internal constant {} zeroinitializer
// CHECK:STDOUT: @B.val.loc6_16 = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.B.Main:Copy.Core"(ptr sret({}) %return, ptr %self) #0 !dbg !24 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %return, ptr align 1 @B.val.loc6_16, i64 0, i1 false), !dbg !29
// CHECK:STDOUT:   ret void, !dbg !29
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #0 !dbg !31 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc22_15.1.temp = alloca { {} }, align 1, !dbg !32
// CHECK:STDOUT:   %.loc22_14.2.temp = alloca {}, align 1, !dbg !33
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc22_15.1.temp), !dbg !32
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc22_14.2.temp), !dbg !33
// CHECK:STDOUT:   call void @_CMake.A.Main.a6a60dfee2d7d273(ptr %.loc22_15.1.temp, ptr @B.val.loc6_16), !dbg !32
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.a2f48eddae22d125(ptr %.loc22_15.1.temp), !dbg !32
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6579a5013ba3dcd2(ptr @B.val), !dbg !33
// CHECK:STDOUT:   ret i32 0, !dbg !34
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.8fbe0c6a865381a4:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !35 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc22_15.1.field = getelementptr inbounds nuw { {} }, ptr %self, i32 0, i32 0, !dbg !37
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6579a5013ba3dcd2(ptr %.loc22_15.1.field), !dbg !37
// CHECK:STDOUT:   ret void, !dbg !37
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.7d2f7eb7cbdbe84e:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc22_15.1.field = getelementptr inbounds nuw { {} }, ptr %self, i32 0, i32 0, !dbg !41
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6579a5013ba3dcd2(ptr %.loc22_15.1.field), !dbg !41
// CHECK:STDOUT:   ret void, !dbg !41
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CMake.A.Main.a6a60dfee2d7d273(ptr sret({ {} }) %return, ptr %v) #0 !dbg !43 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.549.field = getelementptr inbounds nuw { {} }, ptr %return, i32 0, i32 0, !dbg !49
// CHECK:STDOUT:   call void @"_COp.B.Main:Copy.Core"(ptr %.549.field, ptr %v), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !50
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.a2f48eddae22d125(ptr %t) #0 !dbg !52 {
// CHECK:STDOUT:   call void @"_COp.7d2f7eb7cbdbe84e:core.SubobjectDestroy.Core"(ptr %t), !dbg !56
// CHECK:STDOUT:   ret void, !dbg !57
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.6579a5013ba3dcd2(ptr %t) #0 !dbg !59 {
// CHECK:STDOUT:   ret void, !dbg !64
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CSelfDestruct.Core.6579a5013ba3dcd2, { 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!15}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !6 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !14 = !DIFile(filename: "init_class.carbon", directory: "")
// CHECK:STDOUT: !15 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !14, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !16 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !17 = !{!16, !16}
// CHECK:STDOUT: !18 = !DISubroutineType(types: !17)
// CHECK:STDOUT: !19 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !20 = !{!19}
// CHECK:STDOUT: !21 = !DISubroutineType(types: !20)
// CHECK:STDOUT: !22 = !{null, !16}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !24 = distinct !DISubprogram(name: "Op", linkageName: "_COp.B.Main:Copy.Core", scope: null, file: !14, line: 5, type: !18, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !30)
// CHECK:STDOUT: !25 = !DILocalVariable(arg: 1, scope: !24, type: !16)
// CHECK:STDOUT: !29 = !DILocation(line: 6, column: 7, scope: !24)
// CHECK:STDOUT: !30 = !{!25}
// CHECK:STDOUT: !31 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !14, line: 21, type: !21, spFlags: DISPFlagDefinition, unit: !15)
// CHECK:STDOUT: !32 = !DILocation(line: 22, column: 3, scope: !31)
// CHECK:STDOUT: !33 = !DILocation(line: 22, column: 13, scope: !31)
// CHECK:STDOUT: !34 = !DILocation(line: 21, column: 1, scope: !31)
// CHECK:STDOUT: !35 = distinct !DISubprogram(name: "Op", linkageName: "_COp.8fbe0c6a865381a4:core.SubobjectDestroy.Core", scope: null, file: !14, line: 22, type: !23, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !38)
// CHECK:STDOUT: !36 = !DILocalVariable(arg: 1, scope: !35, type: !16)
// CHECK:STDOUT: !37 = !DILocation(line: 22, column: 3, scope: !35)
// CHECK:STDOUT: !38 = !{!36}
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "Op", linkageName: "_COp.7d2f7eb7cbdbe84e:core.SubobjectDestroy.Core", scope: null, file: !14, line: 22, type: !23, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !42)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 1, scope: !39, type: !16)
// CHECK:STDOUT: !41 = !DILocation(line: 22, column: 3, scope: !39)
// CHECK:STDOUT: !42 = !{!40}
// CHECK:STDOUT: !43 = distinct !DISubprogram(name: "Make", linkageName: "_CMake.A.Main.a6a60dfee2d7d273", scope: null, file: !14, line: 12, type: !18, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !51)
// CHECK:STDOUT: !44 = !DILocalVariable(arg: 1, scope: !43, type: !16)
// CHECK:STDOUT: !48 = !DILocation(line: 14, column: 16, scope: !43)
// CHECK:STDOUT: !49 = !DILocation(line: 13, column: 12, scope: !43)
// CHECK:STDOUT: !50 = !DILocation(line: 13, column: 5, scope: !43)
// CHECK:STDOUT: !51 = !{!44}
// CHECK:STDOUT: !52 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.a2f48eddae22d125", scope: null, file: !6, line: 32, type: !23, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !58)
// CHECK:STDOUT: !53 = !DILocalVariable(arg: 1, scope: !52, type: !16)
// CHECK:STDOUT: !56 = !DILocation(line: 34, column: 5, scope: !52)
// CHECK:STDOUT: !57 = !DILocation(line: 32, column: 1, scope: !52)
// CHECK:STDOUT: !58 = !{!53}
// CHECK:STDOUT: !59 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.6579a5013ba3dcd2", scope: null, file: !6, line: 32, type: !23, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !65)
// CHECK:STDOUT: !60 = !DILocalVariable(arg: 1, scope: !59, type: !16)
// CHECK:STDOUT: !64 = !DILocation(line: 32, column: 1, scope: !59)
// CHECK:STDOUT: !65 = !{!60}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'alias_member_in_template.carbon'
// CHECK:STDOUT: source_filename = "alias_member_in_template.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Box.val.loc18_3.1 = internal constant { {} } zeroinitializer
// CHECK:STDOUT: @ScopedLookup.val.loc19_3.1 = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTrigger.Main() #0 !dbg !70 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %b.var = alloca { {} }, align 1, !dbg !71
// CHECK:STDOUT:   %l.var = alloca {}, align 1, !dbg !74
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b.var), !dbg !71
// CHECK:STDOUT:   %.loc18_38.2.x = getelementptr inbounds nuw { {} }, ptr %b.var, i32 0, i32 0, !dbg !72
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %b.var, ptr align 1 @Box.val.loc18_3.1, i64 0, i1 false), !dbg !71
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %l.var), !dbg !74
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %l.var, ptr align 1 @ScopedLookup.val.loc19_3.1, i64 0, i1 false), !dbg !74
// CHECK:STDOUT:   call void @_CF.Main.0cd2959f27e52fb7(), !dbg !76
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6a2dbca6e637b84a(ptr %l.var), !dbg !74
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ca59842fb8f0d1c8(ptr %b.var), !dbg !71
// CHECK:STDOUT:   ret void, !dbg !77
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.31a3c7ac56305340:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !78 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc18_3.1.x = getelementptr inbounds nuw { {} }, ptr %self, i32 0, i32 0, !dbg !80
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6a2dbca6e637b84a(ptr %.loc18_3.1.x), !dbg !80
// CHECK:STDOUT:   ret void, !dbg !80
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define weak_odr void @"_COp.0cdd21af61c3aa71:core.SubobjectDestroy.Core"(ptr %self) #0 !dbg !82 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc18_3.1.x = getelementptr inbounds nuw { {} }, ptr %self, i32 0, i32 0, !dbg !84
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6a2dbca6e637b84a(ptr %.loc18_3.1.x), !dbg !84
// CHECK:STDOUT:   ret void, !dbg !84
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.0cd2959f27e52fb7() #0 !dbg !86 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %l.var = alloca {}, align 1, !dbg !87
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %l.var), !dbg !87
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %l.var, ptr align 1 @ScopedLookup.val.loc19_3.1, i64 0, i1 false), !dbg !87
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.6a2dbca6e637b84a(ptr %l.var), !dbg !87
// CHECK:STDOUT:   ret void, !dbg !89
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.6a2dbca6e637b84a(ptr %t) #0 !dbg !90 {
// CHECK:STDOUT:   ret void, !dbg !95
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.ca59842fb8f0d1c8(ptr %t) #0 !dbg !97 {
// CHECK:STDOUT:   call void @"_COp.0cdd21af61c3aa71:core.SubobjectDestroy.Core"(ptr %t), !dbg !101
// CHECK:STDOUT:   ret void, !dbg !102
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 2, 1 }
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 0, 2, 1 }
// CHECK:STDOUT: uselistorder ptr @_CSelfDestruct.Core.6a2dbca6e637b84a, { 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!67}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !6 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !16 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !22 = !{null, !16}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !66 = !DIFile(filename: "alias_member_in_template.carbon", directory: "")
// CHECK:STDOUT: !67 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !66, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !68 = !{null}
// CHECK:STDOUT: !69 = !DISubroutineType(types: !68)
// CHECK:STDOUT: !70 = distinct !DISubprogram(name: "Trigger", linkageName: "_CTrigger.Main", scope: null, file: !66, line: 17, type: !69, spFlags: DISPFlagDefinition, unit: !67)
// CHECK:STDOUT: !71 = !DILocation(line: 18, column: 3, scope: !70)
// CHECK:STDOUT: !72 = !DILocation(line: 18, column: 30, scope: !70)
// CHECK:STDOUT: !74 = !DILocation(line: 19, column: 3, scope: !70)
// CHECK:STDOUT: !76 = !DILocation(line: 20, column: 3, scope: !70)
// CHECK:STDOUT: !77 = !DILocation(line: 17, column: 1, scope: !70)
// CHECK:STDOUT: !78 = distinct !DISubprogram(name: "Op", linkageName: "_COp.31a3c7ac56305340:core.SubobjectDestroy.Core", scope: null, file: !66, line: 18, type: !23, spFlags: DISPFlagDefinition, unit: !67, retainedNodes: !81)
// CHECK:STDOUT: !79 = !DILocalVariable(arg: 1, scope: !78, type: !16)
// CHECK:STDOUT: !80 = !DILocation(line: 18, column: 3, scope: !78)
// CHECK:STDOUT: !81 = !{!79}
// CHECK:STDOUT: !82 = distinct !DISubprogram(name: "Op", linkageName: "_COp.0cdd21af61c3aa71:core.SubobjectDestroy.Core", scope: null, file: !66, line: 18, type: !23, spFlags: DISPFlagDefinition, unit: !67, retainedNodes: !85)
// CHECK:STDOUT: !83 = !DILocalVariable(arg: 1, scope: !82, type: !16)
// CHECK:STDOUT: !84 = !DILocation(line: 18, column: 3, scope: !82)
// CHECK:STDOUT: !85 = !{!83}
// CHECK:STDOUT: !86 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.0cd2959f27e52fb7", scope: null, file: !66, line: 12, type: !69, spFlags: DISPFlagDefinition, unit: !67)
// CHECK:STDOUT: !87 = !DILocation(line: 14, column: 3, scope: !86)
// CHECK:STDOUT: !89 = !DILocation(line: 12, column: 1, scope: !86)
// CHECK:STDOUT: !90 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.6a2dbca6e637b84a", scope: null, file: !6, line: 32, type: !23, spFlags: DISPFlagDefinition, unit: !67, retainedNodes: !96)
// CHECK:STDOUT: !91 = !DILocalVariable(arg: 1, scope: !90, type: !16)
// CHECK:STDOUT: !95 = !DILocation(line: 32, column: 1, scope: !90)
// CHECK:STDOUT: !96 = !{!91}
// CHECK:STDOUT: !97 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.ca59842fb8f0d1c8", scope: null, file: !6, line: 32, type: !23, spFlags: DISPFlagDefinition, unit: !67, retainedNodes: !103)
// CHECK:STDOUT: !98 = !DILocalVariable(arg: 1, scope: !97, type: !16)
// CHECK:STDOUT: !101 = !DILocation(line: 34, column: 5, scope: !97)
// CHECK:STDOUT: !102 = !DILocation(line: 32, column: 1, scope: !97)
// CHECK:STDOUT: !103 = !{!98}
// CHECK:STDOUT:
