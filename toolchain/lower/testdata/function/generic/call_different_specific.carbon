// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_different_specific.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_different_specific.carbon

// Builds on call_basic.carbon and call_impl_function.carbon.
// Test that when equivalence is found for the specific fingerprint, we don't
// conclude "equivalent" for all the call graph.

// The two calls to F have the same function type, but the corresponding
// definitions should not be coalesced. The function bodies of the two
// specifics of F look mostly identical: same type for the parameters,
// calling the same A and different specifics of B, with the same function
// type. The difference is discovered in the call graph inside the two B
// specifics, where the pointer values are different, and the calls to the
// two D specifics are to functions with different function types.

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

fn M(ptr_i32: i32*, ptr_f64: f64*) {
  F(ptr_i32);
  F(ptr_f64);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_different_specific.carbon'
// CHECK:STDOUT: source_filename = "call_different_specific.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: %type.0 = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main(ptr %ptr_i32, ptr %ptr_f64) #0 !dbg !11 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CF.Main.772bfcb3c68a801a(ptr %ptr_i32), !dbg !17
// CHECK:STDOUT:   call void @_CF.Main.e9725eafa4e9fc91(ptr %ptr_f64), !dbg !21
// CHECK:STDOUT:   ret void, !dbg !22
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.772bfcb3c68a801a(ptr %x) #0 !dbg !24 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %A.call = call %type.0 @_CA.Main.42749e446ad0e500(%type.0 zeroinitializer), !dbg !27
// CHECK:STDOUT:   call void @_CB.Main.772bfcb3c68a801a(ptr %x), !dbg !31
// CHECK:STDOUT:   ret void, !dbg !32
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.e9725eafa4e9fc91(ptr %x) #0 !dbg !34 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %A.call = call %type.0 @_CA.Main.42749e446ad0e500(%type.0 zeroinitializer), !dbg !37
// CHECK:STDOUT:   call void @_CB.Main.e9725eafa4e9fc91(ptr %x), !dbg !39
// CHECK:STDOUT:   ret void, !dbg !40
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.0 @_CA.Main.42749e446ad0e500(%type.0 %x) #0 !dbg !42 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret %type.0 %x, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.772bfcb3c68a801a(ptr %x) #0 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc34_7.3.temp = alloca i32, align 4, !dbg !55
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc34_7.3.temp), !dbg !55
// CHECK:STDOUT:   %.loc34_5.2 = load i32, ptr %x, align 4, !dbg !54
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %.loc34_5.2), !dbg !55
// CHECK:STDOUT:   store i32 %D.call, ptr %.loc34_7.3.temp, align 4, !dbg !55
// CHECK:STDOUT:   ret void, !dbg !58
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.e9725eafa4e9fc91(ptr %x) #0 !dbg !60 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc34_7.3.temp = alloca double, align 8, !dbg !65
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc34_7.3.temp), !dbg !65
// CHECK:STDOUT:   %.loc34_5.2 = load double, ptr %x, align 8, !dbg !64
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %.loc34_5.2), !dbg !65
// CHECK:STDOUT:   store double %D.call, ptr %.loc34_7.3.temp, align 8, !dbg !65
// CHECK:STDOUT:   ret void, !dbg !68
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x) #0 !dbg !70 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret i32 %x, !dbg !76
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CD.Main.cbc454b0d16ff0bd(double %x) #0 !dbg !78 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double %x, !dbg !84
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @_CA.Main.42749e446ad0e500, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "call_different_specific.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !9 = !{null, !8, !8}
// CHECK:STDOUT: !10 = !DISubroutineType(types: !9)
// CHECK:STDOUT: !11 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 42, type: !10, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !23)
// CHECK:STDOUT: !12 = !DILocalVariable(arg: 1, scope: !11, type: !8)
// CHECK:STDOUT: !13 = !DILocalVariable(arg: 2, scope: !11, type: !8)
// CHECK:STDOUT: !17 = !DILocation(line: 43, column: 3, scope: !11)
// CHECK:STDOUT: !18 = !{null, !8}
// CHECK:STDOUT: !19 = !DISubroutineType(types: !18)
// CHECK:STDOUT: !21 = !DILocation(line: 44, column: 3, scope: !11)
// CHECK:STDOUT: !22 = !DILocation(line: 42, column: 1, scope: !11)
// CHECK:STDOUT: !23 = !{!12, !13}
// CHECK:STDOUT: !24 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.772bfcb3c68a801a", scope: null, file: !4, line: 37, type: !19, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !33)
// CHECK:STDOUT: !25 = !DILocalVariable(arg: 1, scope: !24, type: !8)
// CHECK:STDOUT: !27 = !DILocation(line: 38, column: 3, scope: !24)
// CHECK:STDOUT: !28 = !{!8, !8}
// CHECK:STDOUT: !29 = !DISubroutineType(types: !28)
// CHECK:STDOUT: !31 = !DILocation(line: 39, column: 3, scope: !24)
// CHECK:STDOUT: !32 = !DILocation(line: 37, column: 1, scope: !24)
// CHECK:STDOUT: !33 = !{!25}
// CHECK:STDOUT: !34 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.e9725eafa4e9fc91", scope: null, file: !4, line: 37, type: !19, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !41)
// CHECK:STDOUT: !35 = !DILocalVariable(arg: 1, scope: !34, type: !8)
// CHECK:STDOUT: !37 = !DILocation(line: 38, column: 3, scope: !34)
// CHECK:STDOUT: !39 = !DILocation(line: 39, column: 3, scope: !34)
// CHECK:STDOUT: !40 = !DILocation(line: 37, column: 1, scope: !34)
// CHECK:STDOUT: !41 = !{!35}
// CHECK:STDOUT: !42 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.42749e446ad0e500", scope: null, file: !4, line: 25, type: !29, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !49)
// CHECK:STDOUT: !43 = !DILocalVariable(arg: 1, scope: !42, type: !8)
// CHECK:STDOUT: !48 = !DILocation(line: 26, column: 3, scope: !42)
// CHECK:STDOUT: !49 = !{!43}
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.772bfcb3c68a801a", scope: null, file: !4, line: 33, type: !19, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !59)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !8)
// CHECK:STDOUT: !54 = !DILocation(line: 34, column: 5, scope: !50)
// CHECK:STDOUT: !55 = !DILocation(line: 34, column: 3, scope: !50)
// CHECK:STDOUT: !56 = !{!6, !6}
// CHECK:STDOUT: !57 = !DISubroutineType(types: !56)
// CHECK:STDOUT: !58 = !DILocation(line: 33, column: 1, scope: !50)
// CHECK:STDOUT: !59 = !{!51}
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.e9725eafa4e9fc91", scope: null, file: !4, line: 33, type: !19, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !69)
// CHECK:STDOUT: !61 = !DILocalVariable(arg: 1, scope: !60, type: !8)
// CHECK:STDOUT: !64 = !DILocation(line: 34, column: 5, scope: !60)
// CHECK:STDOUT: !65 = !DILocation(line: 34, column: 3, scope: !60)
// CHECK:STDOUT: !66 = !{!7, !7}
// CHECK:STDOUT: !67 = !DISubroutineType(types: !66)
// CHECK:STDOUT: !68 = !DILocation(line: 33, column: 1, scope: !60)
// CHECK:STDOUT: !69 = !{!61}
// CHECK:STDOUT: !70 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 29, type: !57, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !77)
// CHECK:STDOUT: !71 = !DILocalVariable(arg: 1, scope: !70, type: !6)
// CHECK:STDOUT: !76 = !DILocation(line: 30, column: 3, scope: !70)
// CHECK:STDOUT: !77 = !{!71}
// CHECK:STDOUT: !78 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 29, type: !67, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !85)
// CHECK:STDOUT: !79 = !DILocalVariable(arg: 1, scope: !78, type: !7)
// CHECK:STDOUT: !84 = !DILocation(line: 30, column: 3, scope: !78)
// CHECK:STDOUT: !85 = !{!79}
// CHECK:STDOUT:
