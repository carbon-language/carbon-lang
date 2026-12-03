// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/template/dependent_param_type.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/template/dependent_param_type.carbon

library "[[@TEST_NAME]]";

class Outer {
  class Type {
    impl as Core.Copy {
      fn Op(unused self) -> Self {
        return {};
      }
    }
  }
}

class Box(template T: type, N: T.Type) {
  fn Find(unused self) -> T.Type {
    return N;
  }
}

fn Trigger(b: Box(Outer, {})*) {
  (*b).Find();
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'dependent_param_type.carbon'
// CHECK:STDOUT: source_filename = "dependent_param_type.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Type.val = internal constant {} zeroinitializer
// CHECK:STDOUT: @Type.val.loc19_18 = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.Type.Outer.Main:Copy.Core"(ptr sret({}) %return, ptr %self) #0 !dbg !21 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %return, ptr align 1 @Type.val.loc19_18, i64 0, i1 false), !dbg !26
// CHECK:STDOUT:   ret void, !dbg !26
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTrigger.Main(ptr %b) #0 !dbg !28 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc32_13.1.temp = alloca {}, align 1, !dbg !33
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc32_13.1.temp), !dbg !33
// CHECK:STDOUT:   call void @_CFind.Box.Main.9824226233d11c47(ptr %.loc32_13.1.temp, ptr %b), !dbg !33
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.54e55c0caf161e8f(ptr %.loc32_13.1.temp), !dbg !33
// CHECK:STDOUT:   ret void, !dbg !34
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CFind.Box.Main.9824226233d11c47(ptr sret({}) %return, ptr %self) #0 !dbg !36 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Type.Outer.Main:Copy.Core"(ptr %return, ptr @Type.val.loc19_18), !dbg !41
// CHECK:STDOUT:   ret void, !dbg !41
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.54e55c0caf161e8f(ptr %t) #0 !dbg !43 {
// CHECK:STDOUT:   ret void, !dbg !48
// CHECK:STDOUT: }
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
// CHECK:STDOUT: !14 = !DIFile(filename: "dependent_param_type.carbon", directory: "")
// CHECK:STDOUT: !15 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !14, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !16 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !17 = !{!16, !16}
// CHECK:STDOUT: !18 = !DISubroutineType(types: !17)
// CHECK:STDOUT: !19 = !{null, !16}
// CHECK:STDOUT: !20 = !DISubroutineType(types: !19)
// CHECK:STDOUT: !21 = distinct !DISubprogram(name: "Op", linkageName: "_COp.Type.Outer.Main:Copy.Core", scope: null, file: !14, line: 18, type: !18, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !27)
// CHECK:STDOUT: !22 = !DILocalVariable(arg: 1, scope: !21, type: !16)
// CHECK:STDOUT: !26 = !DILocation(line: 19, column: 9, scope: !21)
// CHECK:STDOUT: !27 = !{!22}
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "Trigger", linkageName: "_CTrigger.Main", scope: null, file: !14, line: 31, type: !20, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !35)
// CHECK:STDOUT: !29 = !DILocalVariable(arg: 1, scope: !28, type: !16)
// CHECK:STDOUT: !33 = !DILocation(line: 32, column: 3, scope: !28)
// CHECK:STDOUT: !34 = !DILocation(line: 31, column: 1, scope: !28)
// CHECK:STDOUT: !35 = !{!29}
// CHECK:STDOUT: !36 = distinct !DISubprogram(name: "Find", linkageName: "_CFind.Box.Main.9824226233d11c47", scope: null, file: !14, line: 26, type: !18, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !42)
// CHECK:STDOUT: !37 = !DILocalVariable(arg: 1, scope: !36, type: !16)
// CHECK:STDOUT: !41 = !DILocation(line: 27, column: 5, scope: !36)
// CHECK:STDOUT: !42 = !{!37}
// CHECK:STDOUT: !43 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.54e55c0caf161e8f", scope: null, file: !6, line: 32, type: !20, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !49)
// CHECK:STDOUT: !44 = !DILocalVariable(arg: 1, scope: !43, type: !16)
// CHECK:STDOUT: !48 = !DILocation(line: 32, column: 1, scope: !43)
// CHECK:STDOUT: !49 = !{!44}
// CHECK:STDOUT:
