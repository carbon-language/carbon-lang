// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_recursive_basic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_recursive_basic.carbon

class C {
  impl as Core.Copy {
    fn Op(unused self) -> Self { return {}; }
  }
}

// The two specifics for recursive function F, when T is a pointer, could be
// deduplicated.
fn F[T: Core.Copy](x: T, count: i32) -> T {
  if (count > 0) {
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

  var c: C = {};
  F(c, 0);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_recursive_basic.carbon'
// CHECK:STDOUT: source_filename = "call_recursive_basic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @C.val.loc15_43 = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.C.Main:Copy.Core"(ptr sret({}) %return, ptr %self) #0 !dbg !13 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %return, ptr align 1 @C.val.loc15_43, i64 0, i1 false), !dbg !18
// CHECK:STDOUT:   ret void, !dbg !18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !20 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %n.var = alloca i32, align 4, !dbg !21
// CHECK:STDOUT:   %m.var = alloca double, align 8, !dbg !23
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !25
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !29
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !47
// CHECK:STDOUT:   %.loc40_9.3.temp = alloca {}, align 1, !dbg !50
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %n.var), !dbg !21
// CHECK:STDOUT:   store i32 0, ptr %n.var, align 4, !dbg !21
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %m.var), !dbg !23
// CHECK:STDOUT:   store double 1.000000e+00, ptr %m.var, align 8, !dbg !23
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !25
// CHECK:STDOUT:   store ptr %n.var, ptr %ptr_i32.var, align 8, !dbg !25
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !29
// CHECK:STDOUT:   store ptr %m.var, ptr %ptr_f64.var, align 8, !dbg !29
// CHECK:STDOUT:   %.loc34_5 = load i32, ptr %n.var, align 4, !dbg !33
// CHECK:STDOUT:   %F.call.loc34 = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %.loc34_5, i32 0), !dbg !34
// CHECK:STDOUT:   %.loc35_5 = load double, ptr %m.var, align 8, !dbg !37
// CHECK:STDOUT:   %F.call.loc35 = call double @_CF.Main.cbc454b0d16ff0bd(double %.loc35_5, i32 0), !dbg !38
// CHECK:STDOUT:   %.loc36_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !41
// CHECK:STDOUT:   %F.call.loc36 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc36_5, i32 0), !dbg !42
// CHECK:STDOUT:   %.loc37_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !45
// CHECK:STDOUT:   %F.call.loc37 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc37_5, i32 0), !dbg !46
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !47
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %c.var, ptr align 1 @C.val.loc15_43, i64 0, i1 false), !dbg !47
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc40_9.3.temp), !dbg !50
// CHECK:STDOUT:   call void @_CF.Main.d3d694fc5f5e3887(ptr %.loc40_9.3.temp, ptr %c.var, i32 0), !dbg !50
// CHECK:STDOUT:   ret void, !dbg !51
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !52 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 0, !dbg !59
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !60
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %x, !dbg !62
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !64
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !65
// CHECK:STDOUT:   ret i32 %F.call, !dbg !66
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !68 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 0, !dbg !75
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !76
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret double %x, !dbg !78
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !80
// CHECK:STDOUT:   %F.call = call double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !81
// CHECK:STDOUT:   ret double %F.call, !dbg !82
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !84 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 0, !dbg !91
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !92
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret ptr %x, !dbg !94
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !96
// CHECK:STDOUT:   %F.call = call ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !97
// CHECK:STDOUT:   ret ptr %F.call, !dbg !98
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.d3d694fc5f5e3887(ptr sret({}) %return, ptr %x, i32 %count) #0 !dbg !116 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 0, !dbg !123
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !124
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   call void @"_COp.C.Main:Copy.Core"(ptr %return, ptr %x), !dbg !125
// CHECK:STDOUT:   ret void, !dbg !126
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !128
// CHECK:STDOUT:   call void @_CF.Main.d3d694fc5f5e3887(ptr %return, ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !129
// CHECK:STDOUT:   ret void, !dbg !130
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 5, 4, 3, 2, 1, 0 }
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
// CHECK:STDOUT: !4 = !DIFile(filename: "call_recursive_basic.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !9 = !{!8, !8}
// CHECK:STDOUT: !10 = !DISubroutineType(types: !9)
// CHECK:STDOUT: !11 = !{null}
// CHECK:STDOUT: !12 = !DISubroutineType(types: !11)
// CHECK:STDOUT: !13 = distinct !DISubprogram(name: "Op", linkageName: "_COp.C.Main:Copy.Core", scope: null, file: !4, line: 15, type: !10, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !19)
// CHECK:STDOUT: !14 = !DILocalVariable(arg: 1, scope: !13, type: !8)
// CHECK:STDOUT: !18 = !DILocation(line: 15, column: 34, scope: !13)
// CHECK:STDOUT: !19 = !{!14}
// CHECK:STDOUT: !20 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 28, type: !12, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !21 = !DILocation(line: 29, column: 3, scope: !20)
// CHECK:STDOUT: !23 = !DILocation(line: 30, column: 3, scope: !20)
// CHECK:STDOUT: !25 = !DILocation(line: 31, column: 3, scope: !20)
// CHECK:STDOUT: !29 = !DILocation(line: 32, column: 3, scope: !20)
// CHECK:STDOUT: !33 = !DILocation(line: 34, column: 5, scope: !20)
// CHECK:STDOUT: !34 = !DILocation(line: 34, column: 3, scope: !20)
// CHECK:STDOUT: !35 = !{!6, !6, !6}
// CHECK:STDOUT: !36 = !DISubroutineType(types: !35)
// CHECK:STDOUT: !37 = !DILocation(line: 35, column: 5, scope: !20)
// CHECK:STDOUT: !38 = !DILocation(line: 35, column: 3, scope: !20)
// CHECK:STDOUT: !39 = !{!7, !7, !6}
// CHECK:STDOUT: !40 = !DISubroutineType(types: !39)
// CHECK:STDOUT: !41 = !DILocation(line: 36, column: 5, scope: !20)
// CHECK:STDOUT: !42 = !DILocation(line: 36, column: 3, scope: !20)
// CHECK:STDOUT: !43 = !{!8, !8, !6}
// CHECK:STDOUT: !44 = !DISubroutineType(types: !43)
// CHECK:STDOUT: !45 = !DILocation(line: 37, column: 5, scope: !20)
// CHECK:STDOUT: !46 = !DILocation(line: 37, column: 3, scope: !20)
// CHECK:STDOUT: !47 = !DILocation(line: 39, column: 3, scope: !20)
// CHECK:STDOUT: !50 = !DILocation(line: 40, column: 3, scope: !20)
// CHECK:STDOUT: !51 = !DILocation(line: 28, column: 1, scope: !20)
// CHECK:STDOUT: !52 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 21, type: !36, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !67)
// CHECK:STDOUT: !53 = !DILocalVariable(arg: 1, scope: !52, type: !6)
// CHECK:STDOUT: !54 = !DILocalVariable(arg: 2, scope: !52, type: !6)
// CHECK:STDOUT: !59 = !DILocation(line: 22, column: 7, scope: !52)
// CHECK:STDOUT: !60 = !DILocation(line: 22, column: 6, scope: !52)
// CHECK:STDOUT: !62 = !DILocation(line: 23, column: 5, scope: !52)
// CHECK:STDOUT: !64 = !DILocation(line: 25, column: 15, scope: !52)
// CHECK:STDOUT: !65 = !DILocation(line: 25, column: 10, scope: !52)
// CHECK:STDOUT: !66 = !DILocation(line: 25, column: 3, scope: !52)
// CHECK:STDOUT: !67 = !{!53, !54}
// CHECK:STDOUT: !68 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 21, type: !40, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !83)
// CHECK:STDOUT: !69 = !DILocalVariable(arg: 1, scope: !68, type: !7)
// CHECK:STDOUT: !70 = !DILocalVariable(arg: 2, scope: !68, type: !6)
// CHECK:STDOUT: !75 = !DILocation(line: 22, column: 7, scope: !68)
// CHECK:STDOUT: !76 = !DILocation(line: 22, column: 6, scope: !68)
// CHECK:STDOUT: !78 = !DILocation(line: 23, column: 5, scope: !68)
// CHECK:STDOUT: !80 = !DILocation(line: 25, column: 15, scope: !68)
// CHECK:STDOUT: !81 = !DILocation(line: 25, column: 10, scope: !68)
// CHECK:STDOUT: !82 = !DILocation(line: 25, column: 3, scope: !68)
// CHECK:STDOUT: !83 = !{!69, !70}
// CHECK:STDOUT: !84 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.0c003240050f2e63", scope: null, file: !4, line: 21, type: !44, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !99)
// CHECK:STDOUT: !85 = !DILocalVariable(arg: 1, scope: !84, type: !8)
// CHECK:STDOUT: !86 = !DILocalVariable(arg: 2, scope: !84, type: !6)
// CHECK:STDOUT: !91 = !DILocation(line: 22, column: 7, scope: !84)
// CHECK:STDOUT: !92 = !DILocation(line: 22, column: 6, scope: !84)
// CHECK:STDOUT: !94 = !DILocation(line: 23, column: 5, scope: !84)
// CHECK:STDOUT: !96 = !DILocation(line: 25, column: 15, scope: !84)
// CHECK:STDOUT: !97 = !DILocation(line: 25, column: 10, scope: !84)
// CHECK:STDOUT: !98 = !DILocation(line: 25, column: 3, scope: !84)
// CHECK:STDOUT: !99 = !{!85, !86}
// CHECK:STDOUT: !116 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.d3d694fc5f5e3887", scope: null, file: !4, line: 21, type: !44, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !131)
// CHECK:STDOUT: !117 = !DILocalVariable(arg: 1, scope: !116, type: !8)
// CHECK:STDOUT: !118 = !DILocalVariable(arg: 2, scope: !116, type: !6)
// CHECK:STDOUT: !123 = !DILocation(line: 22, column: 7, scope: !116)
// CHECK:STDOUT: !124 = !DILocation(line: 22, column: 6, scope: !116)
// CHECK:STDOUT: !125 = !DILocation(line: 23, column: 12, scope: !116)
// CHECK:STDOUT: !126 = !DILocation(line: 23, column: 5, scope: !116)
// CHECK:STDOUT: !128 = !DILocation(line: 25, column: 15, scope: !116)
// CHECK:STDOUT: !129 = !DILocation(line: 25, column: 10, scope: !116)
// CHECK:STDOUT: !130 = !DILocation(line: 25, column: 3, scope: !116)
// CHECK:STDOUT: !131 = !{!117, !118}
// CHECK:STDOUT:
