// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/global_ctors.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/global_ctors.carbon

// Checks merging Clang's C++ dynamic global initializers and Carbon's global
// constructor into a single `@llvm.global_ctors` variable, while also
// instantiating a generic from an imported library that has its own global
// constructor.

// --- lib.carbon

library "lib";

var imported_var: i32 = 1;

fn GetImported[T: type](_: T) -> i32 {
  return imported_var;
}

// --- both_ctors.carbon

library "both_ctors";

import library "lib";
import Cpp inline '''
int InitCpp();
inline int cpp_global = InitCpp();
''';

var carbon_global: i32 = Cpp.InitCpp();

fn Use() -> i32 {
  let _: i32 = GetImported(());
  let _: i32 = Cpp.cpp_global;
  return carbon_global;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'lib.carbon'
// CHECK:STDOUT: source_filename = "lib.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @_Cimported_var.Main = global i32 0
// CHECK:STDOUT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @_C__global_init.Main, ptr null }]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define internal void @_C__global_init.Main() #0 !dbg !27 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   store i32 1, ptr @_Cimported_var.Main, align 4, !dbg !28
// CHECK:STDOUT:   ret void, !dbg !29
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!23}
// CHECK:STDOUT: !llvm.module.flags = !{!6, !7}
// CHECK:STDOUT:
// CHECK:STDOUT: !6 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !7 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !22 = !DIFile(filename: "lib.carbon", directory: "")
// CHECK:STDOUT: !23 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !22, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !25 = !{null}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !27 = distinct !DISubprogram(name: "__global_init", linkageName: "_C__global_init.Main", scope: null, file: !22, type: !26, spFlags: DISPFlagDefinition, unit: !23)
// CHECK:STDOUT: !28 = !DILocation(line: 4, column: 1, scope: !27)
// CHECK:STDOUT: !29 = !DILocation(line: 0, scope: !27)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'both_ctors.carbon'
// CHECK:STDOUT: source_filename = "both_ctors.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: $cpp_global = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: @cpp_global = linkonce_odr dso_local global i32 0, comdat, align 4
// CHECK:STDOUT: @_ZGV10cpp_global = linkonce_odr dso_local global i64 0, comdat($cpp_global), align 8
// CHECK:STDOUT: @_Ccarbon_global.Main = global i32 0
// CHECK:STDOUT: @_Cimported_var.Main = external global i32
// CHECK:STDOUT: @llvm.used = appending global [1 x ptr] [ptr @cpp_global], section "llvm.metadata"
// CHECK:STDOUT: @llvm.global_ctors = appending global [2 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @__cxx_global_var_init, ptr @cpp_global }, { i32, ptr, ptr } { i32 0, ptr @_C__global_init.Main, ptr null }]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: uwtable
// CHECK:STDOUT: define internal void @__cxx_global_var_init() #0 section ".text.startup" comdat($cpp_global) personality ptr @__gxx_personality_v0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %exn.slot = alloca ptr, align 8
// CHECK:STDOUT:   %ehselector.slot = alloca i32, align 4
// CHECK:STDOUT:   %0 = load atomic i8, ptr @_ZGV10cpp_global acquire, align 8
// CHECK:STDOUT:   %guard.uninitialized = icmp eq i8 %0, 0
// CHECK:STDOUT:   br i1 %guard.uninitialized, label %init.check, label %init.end
// CHECK:STDOUT:
// CHECK:STDOUT: init.check:                                       ; preds = %entry
// CHECK:STDOUT:   %1 = call i32 @__cxa_guard_acquire(ptr @_ZGV10cpp_global) #1
// CHECK:STDOUT:   %tobool = icmp ne i32 %1, 0
// CHECK:STDOUT:   br i1 %tobool, label %init, label %init.end
// CHECK:STDOUT:
// CHECK:STDOUT: init:                                             ; preds = %init.check
// CHECK:STDOUT:   %call = invoke noundef i32 @_Z7InitCppv()
// CHECK:STDOUT:           to label %invoke.cont unwind label %lpad
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont:                                      ; preds = %init
// CHECK:STDOUT:   store i32 %call, ptr @cpp_global, align 4, !tbaa !3
// CHECK:STDOUT:   call void @__cxa_guard_release(ptr @_ZGV10cpp_global) #1
// CHECK:STDOUT:   br label %init.end
// CHECK:STDOUT:
// CHECK:STDOUT: init.end:                                         ; preds = %invoke.cont, %init.check, %entry
// CHECK:STDOUT:   ret void
// CHECK:STDOUT:
// CHECK:STDOUT: lpad:                                             ; preds = %init
// CHECK:STDOUT:   %2 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %3 = extractvalue { ptr, i32 } %2, 0
// CHECK:STDOUT:   store ptr %3, ptr %exn.slot, align 8
// CHECK:STDOUT:   %4 = extractvalue { ptr, i32 } %2, 1
// CHECK:STDOUT:   store i32 %4, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   call void @__cxa_guard_abort(ptr @_ZGV10cpp_global) #1
// CHECK:STDOUT:   br label %eh.resume
// CHECK:STDOUT:
// CHECK:STDOUT: eh.resume:                                        ; preds = %lpad
// CHECK:STDOUT:   %exn = load ptr, ptr %exn.slot, align 8
// CHECK:STDOUT:   %sel = load i32, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   %lpad.val = insertvalue { ptr, i32 } poison, ptr %exn, 0
// CHECK:STDOUT:   %lpad.val1 = insertvalue { ptr, i32 } %lpad.val, i32 %sel, 1
// CHECK:STDOUT:   resume { ptr, i32 } %lpad.val1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: declare i32 @__cxa_guard_acquire(ptr) #1
// CHECK:STDOUT:
// CHECK:STDOUT: declare noundef i32 @_Z7InitCppv() #2
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @__gxx_personality_v0(...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: declare void @__cxa_guard_abort(ptr) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: declare void @__cxa_guard_release(ptr) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CUse.Main() #1 !dbg !34 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %GetImported.call = call i32 @_CGetImported.Main.e43630e9a6c38c3f(), !dbg !37
// CHECK:STDOUT:   %.loc14 = load i32, ptr @cpp_global, align 4, !dbg !40
// CHECK:STDOUT:   %.loc15 = load i32, ptr @_Ccarbon_global.Main, align 4, !dbg !43
// CHECK:STDOUT:   ret i32 %.loc15, !dbg !44
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CGetImported.Main.e43630e9a6c38c3f() #1 !dbg !49 {
// CHECK:STDOUT:   %1 = load i32, ptr @_Cimported_var.Main, align 4, !dbg !53
// CHECK:STDOUT:   ret i32 %1, !dbg !54
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define internal void @_C__global_init.Main() #1 !dbg !45 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %InitCpp.call = call i32 @_Z7InitCppv(), !dbg !46
// CHECK:STDOUT:   store i32 %InitCpp.call, ptr @_Ccarbon_global.Main, align 4, !dbg !47
// CHECK:STDOUT:   ret void, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @cpp_global, { 2, 3, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZGV10cpp_global, { 1, 0, 2, 3 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nounwind }
// CHECK:STDOUT: attributes #2 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!31}
// CHECK:STDOUT: !llvm.module.flags = !{!55, !56, !57, !58, !6, !7}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!60}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !1 = !{!"omnipotent char", !0, i64 0}
// CHECK:STDOUT: !2 = !{!"int", !1, i64 0}
// CHECK:STDOUT: !3 = !{!2, !2, i64 0}
// CHECK:STDOUT: !6 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !7 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !22 = !DIFile(filename: "lib.carbon", directory: "")
// CHECK:STDOUT: !24 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !25 = !{null}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !30 = !DIFile(filename: "both_ctors.carbon", directory: "")
// CHECK:STDOUT: !31 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !30, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !32 = !{!24}
// CHECK:STDOUT: !33 = !DISubroutineType(types: !32)
// CHECK:STDOUT: !34 = distinct !DISubprogram(name: "Use", linkageName: "_CUse.Main", scope: null, file: !30, line: 12, type: !33, spFlags: DISPFlagDefinition, unit: !31)
// CHECK:STDOUT: !37 = !DILocation(line: 13, column: 16, scope: !34)
// CHECK:STDOUT: !40 = !DILocation(line: 14, column: 16, scope: !34)
// CHECK:STDOUT: !43 = !DILocation(line: 15, column: 10, scope: !34)
// CHECK:STDOUT: !44 = !DILocation(line: 15, column: 3, scope: !34)
// CHECK:STDOUT: !45 = distinct !DISubprogram(name: "__global_init", linkageName: "_C__global_init.Main", scope: null, file: !30, type: !26, spFlags: DISPFlagDefinition, unit: !31)
// CHECK:STDOUT: !46 = !DILocation(line: 10, column: 26, scope: !45)
// CHECK:STDOUT: !47 = !DILocation(line: 10, column: 1, scope: !45)
// CHECK:STDOUT: !48 = !DILocation(line: 0, scope: !45)
// CHECK:STDOUT: !49 = distinct !DISubprogram(name: "GetImported", linkageName: "_CGetImported.Main.e43630e9a6c38c3f", scope: null, file: !22, line: 6, type: !33, spFlags: DISPFlagDefinition, unit: !31)
// CHECK:STDOUT: !53 = !DILocation(line: 7, column: 10, scope: !49)
// CHECK:STDOUT: !54 = !DILocation(line: 7, column: 3, scope: !49)
// CHECK:STDOUT: !55 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !56 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !57 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !58 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !59 = !{!"__libc_errno", !2, i64 0}
// CHECK:STDOUT: !60 = !{!59, !2, i64 0}
// CHECK:STDOUT:
