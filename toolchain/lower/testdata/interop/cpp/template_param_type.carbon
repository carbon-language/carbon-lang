// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/template_param_type.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/template_param_type.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''
template <typename U>
struct Cache {};
''';

class Box(template T: type, N: Cpp.Cache(T)) {
  fn Find(unused self) -> Cpp.Cache(T) {
    return N;
  }
}

fn Trigger(b: Box(i32, {})*) {
  (*b).Find();
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'template_param_type.carbon'
// CHECK:STDOUT: source_filename = "template_param_type.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: @Cache.val = internal constant {} zeroinitializer
// CHECK:STDOUT: @Cache.val.Cache.val = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTrigger.Main(ptr %b) #0 !dbg !27 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc27_13.1.temp = alloca {}, align 1, !dbg !32
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc27_13.1.temp), !dbg !32
// CHECK:STDOUT:   call void @_CFind.Box.Main.c341703f3f43b423(ptr %.loc27_13.1.temp, ptr %b), !dbg !32
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.f6f88328cc892363(ptr %.loc27_13.1.temp), !dbg !32
// CHECK:STDOUT:   ret void, !dbg !33
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZN5CacheIiEC1ERKS0_.carbon_thunk._(ptr noundef %0, ptr noundef %return) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.addr = alloca ptr, align 8
// CHECK:STDOUT:   %return.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %0, ptr %.addr, align 8, !tbaa !58
// CHECK:STDOUT:   store ptr %return, ptr %return.addr, align 8, !tbaa !58
// CHECK:STDOUT:   %1 = load ptr, ptr %return.addr, align 8, !tbaa !58
// CHECK:STDOUT:   %2 = load ptr, ptr %.addr, align 8, !tbaa !58
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_COp:thunk:Copy.c33f5f16813bebdc.Core:Cache.Cpp"(ptr sret({}) %return, ptr %self) #2 !dbg !35 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_ZN5CacheIiEC1ERKS0_.carbon_thunk._(ptr %self, ptr %return), !dbg !38
// CHECK:STDOUT:   ret void, !dbg !38
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #3
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CFind.Box.Main.c341703f3f43b423(ptr sret({}) %return, ptr %self) #0 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.3a1.temp = alloca {}, align 1, !dbg !45
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.3a1.temp), !dbg !45
// CHECK:STDOUT:   call void @_ZN5CacheIiEC1ERKS0_.carbon_thunk._(ptr @Cache.val.Cache.val, ptr %return), !dbg !45
// CHECK:STDOUT:   ret void, !dbg !45
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.f6f88328cc892363(ptr %t) #0 !dbg !47 {
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { alwaysinline mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #2 = { alwaysinline nounwind }
// CHECK:STDOUT: attributes #3 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!19}
// CHECK:STDOUT: !llvm.module.flags = !{!60, !61, !62, !63, !2, !3}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!66}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !10 = !DIFile(filename: "min_prelude/parts/destroy.carbon", directory: "")
// CHECK:STDOUT: !18 = !DIFile(filename: "template_param_type.carbon", directory: "")
// CHECK:STDOUT: !19 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !18, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !21 = !{null, !20}
// CHECK:STDOUT: !22 = !DISubroutineType(types: !21)
// CHECK:STDOUT: !25 = !{!20, !20}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !27 = distinct !DISubprogram(name: "Trigger", linkageName: "_CTrigger.Main", scope: null, file: !18, line: 26, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !34)
// CHECK:STDOUT: !28 = !DILocalVariable(arg: 1, scope: !27, type: !20)
// CHECK:STDOUT: !32 = !DILocation(line: 27, column: 3, scope: !27)
// CHECK:STDOUT: !33 = !DILocation(line: 26, column: 1, scope: !27)
// CHECK:STDOUT: !34 = !{!28}
// CHECK:STDOUT: !35 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:Copy.c33f5f16813bebdc.Core:Cache.Cpp", scope: null, file: !18, line: 17, type: !26, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !39)
// CHECK:STDOUT: !36 = !DILocalVariable(arg: 1, scope: !35, type: !20)
// CHECK:STDOUT: !38 = !DILocation(line: 17, column: 8, scope: !35)
// CHECK:STDOUT: !39 = !{!36}
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "Find", linkageName: "_CFind.Box.Main.c341703f3f43b423", scope: null, file: !18, line: 21, type: !26, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !46)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 1, scope: !40, type: !20)
// CHECK:STDOUT: !45 = !DILocation(line: 22, column: 5, scope: !40)
// CHECK:STDOUT: !46 = !{!41}
// CHECK:STDOUT: !47 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.f6f88328cc892363", scope: null, file: !10, line: 32, type: !22, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !53)
// CHECK:STDOUT: !48 = !DILocalVariable(arg: 1, scope: !47, type: !20)
// CHECK:STDOUT: !52 = !DILocation(line: 32, column: 1, scope: !47)
// CHECK:STDOUT: !53 = !{!48}
// CHECK:STDOUT: !54 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !55 = !{!"omnipotent char", !54, i64 0}
// CHECK:STDOUT: !56 = !{!"any pointer", !55, i64 0}
// CHECK:STDOUT: !57 = !{!"p1 _ZTS5CacheIiE", !56, i64 0}
// CHECK:STDOUT: !58 = !{!57, !57, i64 0}
// CHECK:STDOUT: !60 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !61 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !62 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !63 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !64 = !{!"int", !55, i64 0}
// CHECK:STDOUT: !65 = !{!"__libc_errno", !64, i64 0}
// CHECK:STDOUT: !66 = !{!65, !64, i64 0}
// CHECK:STDOUT:
