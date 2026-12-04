// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/var/uninitialized.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/var/uninitialized.carbon

fn Run() {
  var unused a: i32;
  var unused b: f64;
  var unused c: ();
  var unused d: {};
  var unused e: bool;
  var unused f: i32*;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'uninitialized.carbon'
// CHECK:STDOUT: source_filename = "uninitialized.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #0 !dbg !10 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %a.var = alloca i32, align 4, !dbg !11
// CHECK:STDOUT:   %b.var = alloca double, align 8, !dbg !13
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !15
// CHECK:STDOUT:   %d.var = alloca {}, align 1, !dbg !17
// CHECK:STDOUT:   %e.var = alloca i1, align 1, !dbg !19
// CHECK:STDOUT:   %f.var = alloca ptr, align 8, !dbg !21
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %a.var), !dbg !11
// CHECK:STDOUT:   store i32 poison, ptr %a.var, align 4, !dbg !11
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b.var), !dbg !13
// CHECK:STDOUT:   store double poison, ptr %b.var, align 8, !dbg !13
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !15
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %d.var), !dbg !17
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %e.var), !dbg !19
// CHECK:STDOUT:   store i8 poison, ptr %e.var, align 1, !dbg !19
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %f.var), !dbg !21
// CHECK:STDOUT:   store ptr poison, ptr %f.var, align 8, !dbg !21
// CHECK:STDOUT:   ret i32 0, !dbg !23
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "uninitialized.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !8 = !{!6}
// CHECK:STDOUT: !9 = !DISubroutineType(types: !8)
// CHECK:STDOUT: !10 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !4, line: 13, type: !9, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !11 = !DILocation(line: 14, column: 3, scope: !10)
// CHECK:STDOUT: !13 = !DILocation(line: 15, column: 3, scope: !10)
// CHECK:STDOUT: !15 = !DILocation(line: 16, column: 3, scope: !10)
// CHECK:STDOUT: !17 = !DILocation(line: 17, column: 3, scope: !10)
// CHECK:STDOUT: !19 = !DILocation(line: 18, column: 3, scope: !10)
// CHECK:STDOUT: !21 = !DILocation(line: 19, column: 3, scope: !10)
// CHECK:STDOUT: !23 = !DILocation(line: 13, column: 1, scope: !10)
// CHECK:STDOUT:
