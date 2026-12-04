// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_deref_ptr.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_deref_ptr.carbon

// Builds on call_basic.carbon and call_impl_function.carbon.
// Test that when equivalence is found for the specific fingerprint, we don't
// conclude "equivalent" for all the call graph. This is to account for
// switching to a work-queue from recursion.

fn A[U: Core.Copy](x: U) -> U {
  return x;
}

fn D[U: Core.Copy](x: U) -> U {
  return x;
}

fn B[U: Core.Copy & Core.Destroy](x: U*) {
  D(*x);
}

fn F[T: Core.Copy & Core.Destroy](x: T*) {
  A(i32);
  B(x);
}

fn M() {
  var ptr_i32 : i32*;
  var ptr_f64 : f64*;

  F(ptr_i32);
  F(ptr_f64);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_deref_ptr.carbon'
// CHECK:STDOUT: source_filename = "call_deref_ptr.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: %type.28 = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !41
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !43
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !41
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i32.var, align 8, !dbg !41
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !43
// CHECK:STDOUT:   store ptr poison, ptr %ptr_f64.var, align 8, !dbg !43
// CHECK:STDOUT:   %.loc39_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !45
// CHECK:STDOUT:   call void @_CF.Main.772bfcb3c68a801a(ptr %.loc39_5), !dbg !46
// CHECK:STDOUT:   %.loc40_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !50
// CHECK:STDOUT:   call void @_CF.Main.e9725eafa4e9fc91(ptr %.loc40_5), !dbg !51
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.772bfcb3c68a801a(ptr %x) #0 !dbg !53 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %A.call = call %type.28 @_CA.Main.42749e446ad0e500(%type.28 zeroinitializer), !dbg !56
// CHECK:STDOUT:   call void @_CB.Main.772bfcb3c68a801a(ptr %x), !dbg !60
// CHECK:STDOUT:   ret void, !dbg !61
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.e9725eafa4e9fc91(ptr %x) #0 !dbg !63 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %A.call = call %type.28 @_CA.Main.42749e446ad0e500(%type.28 zeroinitializer), !dbg !66
// CHECK:STDOUT:   call void @_CB.Main.e9725eafa4e9fc91(ptr %x), !dbg !68
// CHECK:STDOUT:   ret void, !dbg !69
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.28 @_CA.Main.42749e446ad0e500(%type.28 %x) #0 !dbg !71 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret %type.28 %x, !dbg !77
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.772bfcb3c68a801a(ptr %x) #0 !dbg !79 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc27_7.3.temp = alloca i32, align 4, !dbg !84
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc27_7.3.temp), !dbg !84
// CHECK:STDOUT:   %.loc27_5.2 = load i32, ptr %x, align 4, !dbg !83
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %.loc27_5.2), !dbg !84
// CHECK:STDOUT:   store i32 %D.call, ptr %.loc27_7.3.temp, align 4, !dbg !84
// CHECK:STDOUT:   ret void, !dbg !87
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.e9725eafa4e9fc91(ptr %x) #0 !dbg !89 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc27_7.3.temp = alloca double, align 8, !dbg !94
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc27_7.3.temp), !dbg !94
// CHECK:STDOUT:   %.loc27_5.2 = load double, ptr %x, align 8, !dbg !93
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %.loc27_5.2), !dbg !94
// CHECK:STDOUT:   store double %D.call, ptr %.loc27_7.3.temp, align 8, !dbg !94
// CHECK:STDOUT:   ret void, !dbg !97
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x) #0 !dbg !99 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret i32 %x, !dbg !105
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CD.Main.cbc454b0d16ff0bd(double %x) #0 !dbg !107 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double %x, !dbg !113
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 1, 3, 2 }
// CHECK:STDOUT: uselistorder ptr @_CA.Main.42749e446ad0e500, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!35}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !34 = !DIFile(filename: "call_deref_ptr.carbon", directory: "")
// CHECK:STDOUT: !35 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !34, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !36 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !37 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !38 = !{null}
// CHECK:STDOUT: !39 = !DISubroutineType(types: !38)
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !34, line: 35, type: !39, spFlags: DISPFlagDefinition, unit: !35)
// CHECK:STDOUT: !41 = !DILocation(line: 36, column: 3, scope: !40)
// CHECK:STDOUT: !43 = !DILocation(line: 37, column: 3, scope: !40)
// CHECK:STDOUT: !45 = !DILocation(line: 39, column: 5, scope: !40)
// CHECK:STDOUT: !46 = !DILocation(line: 39, column: 3, scope: !40)
// CHECK:STDOUT: !47 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !48 = !{null, !47}
// CHECK:STDOUT: !49 = !DISubroutineType(types: !48)
// CHECK:STDOUT: !50 = !DILocation(line: 40, column: 5, scope: !40)
// CHECK:STDOUT: !51 = !DILocation(line: 40, column: 3, scope: !40)
// CHECK:STDOUT: !52 = !DILocation(line: 35, column: 1, scope: !40)
// CHECK:STDOUT: !53 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.772bfcb3c68a801a", scope: null, file: !34, line: 30, type: !49, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !62)
// CHECK:STDOUT: !54 = !DILocalVariable(arg: 1, scope: !53, type: !47)
// CHECK:STDOUT: !56 = !DILocation(line: 31, column: 3, scope: !53)
// CHECK:STDOUT: !57 = !{!47, !47}
// CHECK:STDOUT: !58 = !DISubroutineType(types: !57)
// CHECK:STDOUT: !60 = !DILocation(line: 32, column: 3, scope: !53)
// CHECK:STDOUT: !61 = !DILocation(line: 30, column: 1, scope: !53)
// CHECK:STDOUT: !62 = !{!54}
// CHECK:STDOUT: !63 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.e9725eafa4e9fc91", scope: null, file: !34, line: 30, type: !49, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !70)
// CHECK:STDOUT: !64 = !DILocalVariable(arg: 1, scope: !63, type: !47)
// CHECK:STDOUT: !66 = !DILocation(line: 31, column: 3, scope: !63)
// CHECK:STDOUT: !68 = !DILocation(line: 32, column: 3, scope: !63)
// CHECK:STDOUT: !69 = !DILocation(line: 30, column: 1, scope: !63)
// CHECK:STDOUT: !70 = !{!64}
// CHECK:STDOUT: !71 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.42749e446ad0e500", scope: null, file: !34, line: 18, type: !58, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !78)
// CHECK:STDOUT: !72 = !DILocalVariable(arg: 1, scope: !71, type: !47)
// CHECK:STDOUT: !77 = !DILocation(line: 19, column: 3, scope: !71)
// CHECK:STDOUT: !78 = !{!72}
// CHECK:STDOUT: !79 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.772bfcb3c68a801a", scope: null, file: !34, line: 26, type: !49, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !88)
// CHECK:STDOUT: !80 = !DILocalVariable(arg: 1, scope: !79, type: !47)
// CHECK:STDOUT: !83 = !DILocation(line: 27, column: 5, scope: !79)
// CHECK:STDOUT: !84 = !DILocation(line: 27, column: 3, scope: !79)
// CHECK:STDOUT: !85 = !{!36, !36}
// CHECK:STDOUT: !86 = !DISubroutineType(types: !85)
// CHECK:STDOUT: !87 = !DILocation(line: 26, column: 1, scope: !79)
// CHECK:STDOUT: !88 = !{!80}
// CHECK:STDOUT: !89 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.e9725eafa4e9fc91", scope: null, file: !34, line: 26, type: !49, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !98)
// CHECK:STDOUT: !90 = !DILocalVariable(arg: 1, scope: !89, type: !47)
// CHECK:STDOUT: !93 = !DILocation(line: 27, column: 5, scope: !89)
// CHECK:STDOUT: !94 = !DILocation(line: 27, column: 3, scope: !89)
// CHECK:STDOUT: !95 = !{!37, !37}
// CHECK:STDOUT: !96 = !DISubroutineType(types: !95)
// CHECK:STDOUT: !97 = !DILocation(line: 26, column: 1, scope: !89)
// CHECK:STDOUT: !98 = !{!90}
// CHECK:STDOUT: !99 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.c1e78edb0fdb70ce", scope: null, file: !34, line: 22, type: !86, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !106)
// CHECK:STDOUT: !100 = !DILocalVariable(arg: 1, scope: !99, type: !36)
// CHECK:STDOUT: !105 = !DILocation(line: 23, column: 3, scope: !99)
// CHECK:STDOUT: !106 = !{!100}
// CHECK:STDOUT: !107 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.cbc454b0d16ff0bd", scope: null, file: !34, line: 22, type: !96, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !114)
// CHECK:STDOUT: !108 = !DILocalVariable(arg: 1, scope: !107, type: !37)
// CHECK:STDOUT: !113 = !DILocation(line: 23, column: 3, scope: !107)
// CHECK:STDOUT: !114 = !{!108}
// CHECK:STDOUT:
