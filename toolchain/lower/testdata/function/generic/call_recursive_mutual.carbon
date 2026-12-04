// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_recursive_mutual.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_recursive_mutual.carbon

// Builds on `call_recursive_basic.carbon`.
// The two specifics for mutual recursive functions F and G,
// when T is a pointer, could be deduplicated.
fn G[T: Core.Copy](x: T, count: i32) -> T;

fn F[T: Core.Copy](x: T, count: i32) -> T {
  if (count > 3) {
    return x;
  }
  return G(x, count + 1);
}

fn G[T: Core.Copy](x: T, count: i32) -> T {
  if (count > 4) {
    return x;
  }
  return F(x, count + 1);
}

fn M() {
  var n: i32 = 0;
  var m: f64 = 1.0;
  var ptr_i32 : i32* = &n;
  var ptr_f64 : f64* = &m;

  F(n, 0);
  F(m, 0);
  F(ptr_i32, 0);
  F(ptr_f64, 0);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_recursive_mutual.carbon'
// CHECK:STDOUT: source_filename = "call_recursive_mutual.carbon"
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
// CHECK:STDOUT:   %.loc38_5 = load i32, ptr %n.var, align 4, !dbg !23
// CHECK:STDOUT:   %F.call.loc38 = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %.loc38_5, i32 0), !dbg !24
// CHECK:STDOUT:   %.loc39_5 = load double, ptr %m.var, align 8, !dbg !27
// CHECK:STDOUT:   %F.call.loc39 = call double @_CF.Main.cbc454b0d16ff0bd(double %.loc39_5, i32 0), !dbg !28
// CHECK:STDOUT:   %.loc40_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !31
// CHECK:STDOUT:   %F.call.loc40 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc40_5, i32 0), !dbg !32
// CHECK:STDOUT:   %.loc41_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !36
// CHECK:STDOUT:   %F.call.loc41 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc41_5, i32 0), !dbg !37
// CHECK:STDOUT:   ret void, !dbg !38
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 3, !dbg !46
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !47
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %x, !dbg !49
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !51
// CHECK:STDOUT:   %G.call = call i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !52
// CHECK:STDOUT:   ret i32 %G.call, !dbg !53
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !55 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 3, !dbg !62
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !63
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret double %x, !dbg !65
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !67
// CHECK:STDOUT:   %G.call = call double @_CG.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !68
// CHECK:STDOUT:   ret double %G.call, !dbg !69
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !71 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 3, !dbg !78
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !79
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret ptr %x, !dbg !81
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !83
// CHECK:STDOUT:   %G.call = call ptr @_CG.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !84
// CHECK:STDOUT:   ret ptr %G.call, !dbg !85
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !103 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !110
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !111
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %x, !dbg !113
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !115
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !116
// CHECK:STDOUT:   ret i32 %F.call, !dbg !117
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CG.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !119 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !126
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !127
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret double %x, !dbg !129
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !131
// CHECK:STDOUT:   %F.call = call double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !132
// CHECK:STDOUT:   ret double %F.call, !dbg !133
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CG.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !135 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !142
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !143
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret ptr %x, !dbg !145
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !147
// CHECK:STDOUT:   %F.call = call ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !148
// CHECK:STDOUT:   ret ptr %F.call, !dbg !149
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CF.Main.0c003240050f2e63, { 1, 2, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "call_recursive_mutual.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !8 = !{null}
// CHECK:STDOUT: !9 = !DISubroutineType(types: !8)
// CHECK:STDOUT: !10 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 32, type: !9, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !11 = !DILocation(line: 33, column: 3, scope: !10)
// CHECK:STDOUT: !13 = !DILocation(line: 34, column: 3, scope: !10)
// CHECK:STDOUT: !15 = !DILocation(line: 35, column: 3, scope: !10)
// CHECK:STDOUT: !19 = !DILocation(line: 36, column: 3, scope: !10)
// CHECK:STDOUT: !23 = !DILocation(line: 38, column: 5, scope: !10)
// CHECK:STDOUT: !24 = !DILocation(line: 38, column: 3, scope: !10)
// CHECK:STDOUT: !25 = !{!6, !6, !6}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !27 = !DILocation(line: 39, column: 5, scope: !10)
// CHECK:STDOUT: !28 = !DILocation(line: 39, column: 3, scope: !10)
// CHECK:STDOUT: !29 = !{!7, !7, !6}
// CHECK:STDOUT: !30 = !DISubroutineType(types: !29)
// CHECK:STDOUT: !31 = !DILocation(line: 40, column: 5, scope: !10)
// CHECK:STDOUT: !32 = !DILocation(line: 40, column: 3, scope: !10)
// CHECK:STDOUT: !33 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !34 = !{!33, !33, !6}
// CHECK:STDOUT: !35 = !DISubroutineType(types: !34)
// CHECK:STDOUT: !36 = !DILocation(line: 41, column: 5, scope: !10)
// CHECK:STDOUT: !37 = !DILocation(line: 41, column: 3, scope: !10)
// CHECK:STDOUT: !38 = !DILocation(line: 32, column: 1, scope: !10)
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 18, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !54)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 1, scope: !39, type: !6)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 2, scope: !39, type: !6)
// CHECK:STDOUT: !46 = !DILocation(line: 19, column: 7, scope: !39)
// CHECK:STDOUT: !47 = !DILocation(line: 19, column: 6, scope: !39)
// CHECK:STDOUT: !49 = !DILocation(line: 20, column: 5, scope: !39)
// CHECK:STDOUT: !51 = !DILocation(line: 22, column: 15, scope: !39)
// CHECK:STDOUT: !52 = !DILocation(line: 22, column: 10, scope: !39)
// CHECK:STDOUT: !53 = !DILocation(line: 22, column: 3, scope: !39)
// CHECK:STDOUT: !54 = !{!40, !41}
// CHECK:STDOUT: !55 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 18, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !70)
// CHECK:STDOUT: !56 = !DILocalVariable(arg: 1, scope: !55, type: !7)
// CHECK:STDOUT: !57 = !DILocalVariable(arg: 2, scope: !55, type: !6)
// CHECK:STDOUT: !62 = !DILocation(line: 19, column: 7, scope: !55)
// CHECK:STDOUT: !63 = !DILocation(line: 19, column: 6, scope: !55)
// CHECK:STDOUT: !65 = !DILocation(line: 20, column: 5, scope: !55)
// CHECK:STDOUT: !67 = !DILocation(line: 22, column: 15, scope: !55)
// CHECK:STDOUT: !68 = !DILocation(line: 22, column: 10, scope: !55)
// CHECK:STDOUT: !69 = !DILocation(line: 22, column: 3, scope: !55)
// CHECK:STDOUT: !70 = !{!56, !57}
// CHECK:STDOUT: !71 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.0c003240050f2e63", scope: null, file: !4, line: 18, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !86)
// CHECK:STDOUT: !72 = !DILocalVariable(arg: 1, scope: !71, type: !33)
// CHECK:STDOUT: !73 = !DILocalVariable(arg: 2, scope: !71, type: !6)
// CHECK:STDOUT: !78 = !DILocation(line: 19, column: 7, scope: !71)
// CHECK:STDOUT: !79 = !DILocation(line: 19, column: 6, scope: !71)
// CHECK:STDOUT: !81 = !DILocation(line: 20, column: 5, scope: !71)
// CHECK:STDOUT: !83 = !DILocation(line: 22, column: 15, scope: !71)
// CHECK:STDOUT: !84 = !DILocation(line: 22, column: 10, scope: !71)
// CHECK:STDOUT: !85 = !DILocation(line: 22, column: 3, scope: !71)
// CHECK:STDOUT: !86 = !{!72, !73}
// CHECK:STDOUT: !103 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 25, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !118)
// CHECK:STDOUT: !104 = !DILocalVariable(arg: 1, scope: !103, type: !6)
// CHECK:STDOUT: !105 = !DILocalVariable(arg: 2, scope: !103, type: !6)
// CHECK:STDOUT: !110 = !DILocation(line: 26, column: 7, scope: !103)
// CHECK:STDOUT: !111 = !DILocation(line: 26, column: 6, scope: !103)
// CHECK:STDOUT: !113 = !DILocation(line: 27, column: 5, scope: !103)
// CHECK:STDOUT: !115 = !DILocation(line: 29, column: 15, scope: !103)
// CHECK:STDOUT: !116 = !DILocation(line: 29, column: 10, scope: !103)
// CHECK:STDOUT: !117 = !DILocation(line: 29, column: 3, scope: !103)
// CHECK:STDOUT: !118 = !{!104, !105}
// CHECK:STDOUT: !119 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 25, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !134)
// CHECK:STDOUT: !120 = !DILocalVariable(arg: 1, scope: !119, type: !7)
// CHECK:STDOUT: !121 = !DILocalVariable(arg: 2, scope: !119, type: !6)
// CHECK:STDOUT: !126 = !DILocation(line: 26, column: 7, scope: !119)
// CHECK:STDOUT: !127 = !DILocation(line: 26, column: 6, scope: !119)
// CHECK:STDOUT: !129 = !DILocation(line: 27, column: 5, scope: !119)
// CHECK:STDOUT: !131 = !DILocation(line: 29, column: 15, scope: !119)
// CHECK:STDOUT: !132 = !DILocation(line: 29, column: 10, scope: !119)
// CHECK:STDOUT: !133 = !DILocation(line: 29, column: 3, scope: !119)
// CHECK:STDOUT: !134 = !{!120, !121}
// CHECK:STDOUT: !135 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.0c003240050f2e63", scope: null, file: !4, line: 25, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !150)
// CHECK:STDOUT: !136 = !DILocalVariable(arg: 1, scope: !135, type: !33)
// CHECK:STDOUT: !137 = !DILocalVariable(arg: 2, scope: !135, type: !6)
// CHECK:STDOUT: !142 = !DILocation(line: 26, column: 7, scope: !135)
// CHECK:STDOUT: !143 = !DILocation(line: 26, column: 6, scope: !135)
// CHECK:STDOUT: !145 = !DILocation(line: 27, column: 5, scope: !135)
// CHECK:STDOUT: !147 = !DILocation(line: 29, column: 15, scope: !135)
// CHECK:STDOUT: !148 = !DILocation(line: 29, column: 10, scope: !135)
// CHECK:STDOUT: !149 = !DILocation(line: 29, column: 3, scope: !135)
// CHECK:STDOUT: !150 = !{!136, !137}
// CHECK:STDOUT:
