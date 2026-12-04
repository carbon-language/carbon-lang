// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// EXTRA-ARGS: --include-carbon-core
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_recursive_diamond.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_recursive_diamond.carbon

import Core library "io";
fn A[T: Core.Copy](x: T, count: i32) -> T;
fn B[T: Core.Copy](x: T, count: i32) -> T;
fn C[T: Core.Copy](x: T, count: i32) -> T;
fn D[T: Core.Copy](x: T, count: i32) -> T;

// Builds on `call_recursive_mutual.carbon`. The two specifics for each of:
// A, B, C, D with a pointer type could be deduplicated.
fn A[T: Core.Copy](x: T, count: i32) -> T {
  if (count > 4) {
    return x;
  }
  if (count % 2 == 0) {
    return B(x, count);
  } else {
    return C(x, count);
  }
}

// B and C are not equivalent in the diamond: different generics and different function bodies.
fn B[T: Core.Copy](x: T, count: i32) -> T {
  Core.Print(1);
  return D(x, count);
}

fn C[T: Core.Copy](x: T, count: i32) -> T {
  Core.Print(2);
  return D(x, count);
}

fn D[T: Core.Copy](x: T, count: i32) -> T {
  return A(x, count + 1);
}

fn M() {
  var n: i32 = 0;
  var m: f64 = 1.0;
  var ptr_i32 : i32* = &n;
  var ptr_f64 : f64* = &m;

  A(n, 0);
  A(m, 0);
  A(ptr_i32, 0);
  A(ptr_f64, 0);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_recursive_diamond.carbon'
// CHECK:STDOUT: source_filename = "call_recursive_diamond.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @printf.int.format = private unnamed_addr constant [4 x i8] c"%d\0A\00", align 1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !10 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %n.var = alloca i32, align 4, !dbg !11
// CHECK:STDOUT:   %m.var = alloca double, align 8, !dbg !13
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !15
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !19
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %n.var), !dbg !11
// CHECK:STDOUT:   store i32 0, ptr %n.var, align 4, !dbg !11
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %m.var), !dbg !13
// CHECK:STDOUT:   store double 1.000000e+00, ptr %m.var, align 8, !dbg !13
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !15
// CHECK:STDOUT:   store ptr %n.var, ptr %ptr_i32.var, align 8, !dbg !15
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !19
// CHECK:STDOUT:   store ptr %m.var, ptr %ptr_f64.var, align 8, !dbg !19
// CHECK:STDOUT:   %.loc54_5 = load i32, ptr %n.var, align 4, !dbg !23
// CHECK:STDOUT:   %A.call.loc54 = call i32 @_CA.Main.c1e78edb0fdb70ce(i32 %.loc54_5, i32 0), !dbg !24
// CHECK:STDOUT:   %.loc55_5 = load double, ptr %m.var, align 8, !dbg !27
// CHECK:STDOUT:   %A.call.loc55 = call double @_CA.Main.cbc454b0d16ff0bd(double %.loc55_5, i32 0), !dbg !28
// CHECK:STDOUT:   %.loc56_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !31
// CHECK:STDOUT:   %A.call.loc56 = call ptr @_CA.Main.0c003240050f2e63(ptr %.loc56_5, i32 0), !dbg !32
// CHECK:STDOUT:   %.loc57_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !36
// CHECK:STDOUT:   %A.call.loc57 = call ptr @_CA.Main.0c003240050f2e63(ptr %.loc57_5, i32 0), !dbg !37
// CHECK:STDOUT:   ret void, !dbg !38
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CA.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !46
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc23, label %if.else.loc23, !dbg !47
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   ret i32 %x, !dbg !49
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !50
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !50
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc26, label %if.else.loc26, !dbg !51
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %B.call = call i32 @_CB.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !54
// CHECK:STDOUT:   ret i32 %B.call, !dbg !55
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %C.call = call i32 @_CC.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !58
// CHECK:STDOUT:   ret i32 %C.call, !dbg !59
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CA.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !61 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !68
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc23, label %if.else.loc23, !dbg !69
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   ret double %x, !dbg !71
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !72
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !72
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc26, label %if.else.loc26, !dbg !73
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %B.call = call double @_CB.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !76
// CHECK:STDOUT:   ret double %B.call, !dbg !77
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %C.call = call double @_CC.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !80
// CHECK:STDOUT:   ret double %C.call, !dbg !81
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CA.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !83 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !90
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc23, label %if.else.loc23, !dbg !91
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   ret ptr %x, !dbg !93
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc23:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !94
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !94
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc26, label %if.else.loc26, !dbg !95
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %B.call = call ptr @_CB.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !98
// CHECK:STDOUT:   ret ptr %B.call, !dbg !99
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc26:                                    ; preds = %if.else.loc23
// CHECK:STDOUT:   %C.call = call ptr @_CC.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !102
// CHECK:STDOUT:   ret ptr %C.call, !dbg !103
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CB.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !127 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 1), !dbg !134
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !137
// CHECK:STDOUT:   ret i32 %D.call, !dbg !138
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CC.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !140 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 2), !dbg !147
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !150
// CHECK:STDOUT:   ret i32 %D.call, !dbg !151
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CB.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !153 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 1), !dbg !160
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !163
// CHECK:STDOUT:   ret double %D.call, !dbg !164
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CC.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !166 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 2), !dbg !173
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !176
// CHECK:STDOUT:   ret double %D.call, !dbg !177
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CB.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !179 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 1), !dbg !186
// CHECK:STDOUT:   %D.call = call ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !189
// CHECK:STDOUT:   ret ptr %D.call, !dbg !190
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CC.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !192 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 2), !dbg !199
// CHECK:STDOUT:   %D.call = call ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !202
// CHECK:STDOUT:   ret ptr %D.call, !dbg !203
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @printf(ptr, ...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !231 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !239
// CHECK:STDOUT:   %A.call = call i32 @_CA.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !240
// CHECK:STDOUT:   ret i32 %A.call, !dbg !241
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !243 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !251
// CHECK:STDOUT:   %A.call = call double @_CA.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !252
// CHECK:STDOUT:   ret double %A.call, !dbg !253
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !255 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !263
// CHECK:STDOUT:   %A.call = call ptr @_CA.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !264
// CHECK:STDOUT:   ret ptr %A.call, !dbg !265
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CA.Main.0c003240050f2e63, { 1, 2, 0 }
// CHECK:STDOUT: uselistorder ptr @printf, { 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CD.Main.c1e78edb0fdb70ce, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CD.Main.cbc454b0d16ff0bd, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CD.Main.0c003240050f2e63, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "call_recursive_diamond.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !8 = !{null}
// CHECK:STDOUT: !9 = !DISubroutineType(types: !8)
// CHECK:STDOUT: !10 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 48, type: !9, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !11 = !DILocation(line: 49, column: 3, scope: !10)
// CHECK:STDOUT: !13 = !DILocation(line: 50, column: 3, scope: !10)
// CHECK:STDOUT: !15 = !DILocation(line: 51, column: 3, scope: !10)
// CHECK:STDOUT: !19 = !DILocation(line: 52, column: 3, scope: !10)
// CHECK:STDOUT: !23 = !DILocation(line: 54, column: 5, scope: !10)
// CHECK:STDOUT: !24 = !DILocation(line: 54, column: 3, scope: !10)
// CHECK:STDOUT: !25 = !{!6, !6, !6}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !27 = !DILocation(line: 55, column: 5, scope: !10)
// CHECK:STDOUT: !28 = !DILocation(line: 55, column: 3, scope: !10)
// CHECK:STDOUT: !29 = !{!7, !7, !6}
// CHECK:STDOUT: !30 = !DISubroutineType(types: !29)
// CHECK:STDOUT: !31 = !DILocation(line: 56, column: 5, scope: !10)
// CHECK:STDOUT: !32 = !DILocation(line: 56, column: 3, scope: !10)
// CHECK:STDOUT: !33 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !34 = !{!33, !33, !6}
// CHECK:STDOUT: !35 = !DISubroutineType(types: !34)
// CHECK:STDOUT: !36 = !DILocation(line: 57, column: 5, scope: !10)
// CHECK:STDOUT: !37 = !DILocation(line: 57, column: 3, scope: !10)
// CHECK:STDOUT: !38 = !DILocation(line: 48, column: 1, scope: !10)
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 22, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !60)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 1, scope: !39, type: !6)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 2, scope: !39, type: !6)
// CHECK:STDOUT: !46 = !DILocation(line: 23, column: 7, scope: !39)
// CHECK:STDOUT: !47 = !DILocation(line: 23, column: 6, scope: !39)
// CHECK:STDOUT: !49 = !DILocation(line: 24, column: 5, scope: !39)
// CHECK:STDOUT: !50 = !DILocation(line: 26, column: 7, scope: !39)
// CHECK:STDOUT: !51 = !DILocation(line: 26, column: 6, scope: !39)
// CHECK:STDOUT: !54 = !DILocation(line: 27, column: 12, scope: !39)
// CHECK:STDOUT: !55 = !DILocation(line: 27, column: 5, scope: !39)
// CHECK:STDOUT: !58 = !DILocation(line: 29, column: 12, scope: !39)
// CHECK:STDOUT: !59 = !DILocation(line: 29, column: 5, scope: !39)
// CHECK:STDOUT: !60 = !{!40, !41}
// CHECK:STDOUT: !61 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 22, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !82)
// CHECK:STDOUT: !62 = !DILocalVariable(arg: 1, scope: !61, type: !7)
// CHECK:STDOUT: !63 = !DILocalVariable(arg: 2, scope: !61, type: !6)
// CHECK:STDOUT: !68 = !DILocation(line: 23, column: 7, scope: !61)
// CHECK:STDOUT: !69 = !DILocation(line: 23, column: 6, scope: !61)
// CHECK:STDOUT: !71 = !DILocation(line: 24, column: 5, scope: !61)
// CHECK:STDOUT: !72 = !DILocation(line: 26, column: 7, scope: !61)
// CHECK:STDOUT: !73 = !DILocation(line: 26, column: 6, scope: !61)
// CHECK:STDOUT: !76 = !DILocation(line: 27, column: 12, scope: !61)
// CHECK:STDOUT: !77 = !DILocation(line: 27, column: 5, scope: !61)
// CHECK:STDOUT: !80 = !DILocation(line: 29, column: 12, scope: !61)
// CHECK:STDOUT: !81 = !DILocation(line: 29, column: 5, scope: !61)
// CHECK:STDOUT: !82 = !{!62, !63}
// CHECK:STDOUT: !83 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.0c003240050f2e63", scope: null, file: !4, line: 22, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !104)
// CHECK:STDOUT: !84 = !DILocalVariable(arg: 1, scope: !83, type: !33)
// CHECK:STDOUT: !85 = !DILocalVariable(arg: 2, scope: !83, type: !6)
// CHECK:STDOUT: !90 = !DILocation(line: 23, column: 7, scope: !83)
// CHECK:STDOUT: !91 = !DILocation(line: 23, column: 6, scope: !83)
// CHECK:STDOUT: !93 = !DILocation(line: 24, column: 5, scope: !83)
// CHECK:STDOUT: !94 = !DILocation(line: 26, column: 7, scope: !83)
// CHECK:STDOUT: !95 = !DILocation(line: 26, column: 6, scope: !83)
// CHECK:STDOUT: !98 = !DILocation(line: 27, column: 12, scope: !83)
// CHECK:STDOUT: !99 = !DILocation(line: 27, column: 5, scope: !83)
// CHECK:STDOUT: !102 = !DILocation(line: 29, column: 12, scope: !83)
// CHECK:STDOUT: !103 = !DILocation(line: 29, column: 5, scope: !83)
// CHECK:STDOUT: !104 = !{!84, !85}
// CHECK:STDOUT: !127 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 34, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !139)
// CHECK:STDOUT: !128 = !DILocalVariable(arg: 1, scope: !127, type: !6)
// CHECK:STDOUT: !129 = !DILocalVariable(arg: 2, scope: !127, type: !6)
// CHECK:STDOUT: !134 = !DILocation(line: 35, column: 3, scope: !127)
// CHECK:STDOUT: !137 = !DILocation(line: 36, column: 10, scope: !127)
// CHECK:STDOUT: !138 = !DILocation(line: 36, column: 3, scope: !127)
// CHECK:STDOUT: !139 = !{!128, !129}
// CHECK:STDOUT: !140 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 39, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !152)
// CHECK:STDOUT: !141 = !DILocalVariable(arg: 1, scope: !140, type: !6)
// CHECK:STDOUT: !142 = !DILocalVariable(arg: 2, scope: !140, type: !6)
// CHECK:STDOUT: !147 = !DILocation(line: 40, column: 3, scope: !140)
// CHECK:STDOUT: !150 = !DILocation(line: 41, column: 10, scope: !140)
// CHECK:STDOUT: !151 = !DILocation(line: 41, column: 3, scope: !140)
// CHECK:STDOUT: !152 = !{!141, !142}
// CHECK:STDOUT: !153 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 34, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !165)
// CHECK:STDOUT: !154 = !DILocalVariable(arg: 1, scope: !153, type: !7)
// CHECK:STDOUT: !155 = !DILocalVariable(arg: 2, scope: !153, type: !6)
// CHECK:STDOUT: !160 = !DILocation(line: 35, column: 3, scope: !153)
// CHECK:STDOUT: !163 = !DILocation(line: 36, column: 10, scope: !153)
// CHECK:STDOUT: !164 = !DILocation(line: 36, column: 3, scope: !153)
// CHECK:STDOUT: !165 = !{!154, !155}
// CHECK:STDOUT: !166 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 39, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !178)
// CHECK:STDOUT: !167 = !DILocalVariable(arg: 1, scope: !166, type: !7)
// CHECK:STDOUT: !168 = !DILocalVariable(arg: 2, scope: !166, type: !6)
// CHECK:STDOUT: !173 = !DILocation(line: 40, column: 3, scope: !166)
// CHECK:STDOUT: !176 = !DILocation(line: 41, column: 10, scope: !166)
// CHECK:STDOUT: !177 = !DILocation(line: 41, column: 3, scope: !166)
// CHECK:STDOUT: !178 = !{!167, !168}
// CHECK:STDOUT: !179 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.0c003240050f2e63", scope: null, file: !4, line: 34, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !191)
// CHECK:STDOUT: !180 = !DILocalVariable(arg: 1, scope: !179, type: !33)
// CHECK:STDOUT: !181 = !DILocalVariable(arg: 2, scope: !179, type: !6)
// CHECK:STDOUT: !186 = !DILocation(line: 35, column: 3, scope: !179)
// CHECK:STDOUT: !189 = !DILocation(line: 36, column: 10, scope: !179)
// CHECK:STDOUT: !190 = !DILocation(line: 36, column: 3, scope: !179)
// CHECK:STDOUT: !191 = !{!180, !181}
// CHECK:STDOUT: !192 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.0c003240050f2e63", scope: null, file: !4, line: 39, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !204)
// CHECK:STDOUT: !193 = !DILocalVariable(arg: 1, scope: !192, type: !33)
// CHECK:STDOUT: !194 = !DILocalVariable(arg: 2, scope: !192, type: !6)
// CHECK:STDOUT: !199 = !DILocation(line: 40, column: 3, scope: !192)
// CHECK:STDOUT: !202 = !DILocation(line: 41, column: 10, scope: !192)
// CHECK:STDOUT: !203 = !DILocation(line: 41, column: 3, scope: !192)
// CHECK:STDOUT: !204 = !{!193, !194}
// CHECK:STDOUT: !231 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 44, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !242)
// CHECK:STDOUT: !232 = !DILocalVariable(arg: 1, scope: !231, type: !6)
// CHECK:STDOUT: !233 = !DILocalVariable(arg: 2, scope: !231, type: !6)
// CHECK:STDOUT: !239 = !DILocation(line: 45, column: 15, scope: !231)
// CHECK:STDOUT: !240 = !DILocation(line: 45, column: 10, scope: !231)
// CHECK:STDOUT: !241 = !DILocation(line: 45, column: 3, scope: !231)
// CHECK:STDOUT: !242 = !{!232, !233}
// CHECK:STDOUT: !243 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 44, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !254)
// CHECK:STDOUT: !244 = !DILocalVariable(arg: 1, scope: !243, type: !7)
// CHECK:STDOUT: !245 = !DILocalVariable(arg: 2, scope: !243, type: !6)
// CHECK:STDOUT: !251 = !DILocation(line: 45, column: 15, scope: !243)
// CHECK:STDOUT: !252 = !DILocation(line: 45, column: 10, scope: !243)
// CHECK:STDOUT: !253 = !DILocation(line: 45, column: 3, scope: !243)
// CHECK:STDOUT: !254 = !{!244, !245}
// CHECK:STDOUT: !255 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.0c003240050f2e63", scope: null, file: !4, line: 44, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !266)
// CHECK:STDOUT: !256 = !DILocalVariable(arg: 1, scope: !255, type: !33)
// CHECK:STDOUT: !257 = !DILocalVariable(arg: 2, scope: !255, type: !6)
// CHECK:STDOUT: !263 = !DILocation(line: 45, column: 15, scope: !255)
// CHECK:STDOUT: !264 = !DILocation(line: 45, column: 10, scope: !255)
// CHECK:STDOUT: !265 = !DILocation(line: 45, column: 3, scope: !255)
// CHECK:STDOUT: !266 = !{!256, !257}
// CHECK:STDOUT:
