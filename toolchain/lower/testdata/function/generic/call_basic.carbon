// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_basic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_basic.carbon

class C {
  impl as Core.Copy {
    fn Op(unused self) -> Self { return {}; }
  }
}

fn F[T: type](_: T) {
}

fn H[T: Core.Copy](x: T) -> T {
  return x;
}

// Simple stress test for single depth of calls with change in types.
// Check definitions are emitted for each specific.
fn G[T: Core.Copy & Core.Destroy](x: T) -> T {
  H(x);
  H(i32);
  H(G(x));

  // Calls to H with types not dependent on T.
  var var_f64: f64;
  H(var_f64);
  var ptr_i32 : i32*;
  H(ptr_i32);
  var ptr_f64 : f64*;
  H(ptr_f64);
  var ptr_i8 : i8*;
  H(ptr_i8);
  var c: C;
  H(c);

  return x;
}

fn M() {
  var n: i32 = 0;
  var p: f64 = 1.0;

  F(n);
  let _: i32 = G(n);
  F(p);
  let _: f64 = G(p);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_basic.carbon'
// CHECK:STDOUT: source_filename = "call_basic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: %type.28 = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: @C.val.loc15_43 = internal constant {} zeroinitializer
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.C.Main:Copy.Core"(ptr sret({}) %return, ptr %self) #0 !dbg !43 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %return, ptr align 1 @C.val.loc15_43, i64 0, i1 false), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %n.var = alloca i32, align 4, !dbg !51
// CHECK:STDOUT:   %p.var = alloca double, align 8, !dbg !53
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %n.var), !dbg !51
// CHECK:STDOUT:   store i32 0, ptr %n.var, align 4, !dbg !51
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %p.var), !dbg !53
// CHECK:STDOUT:   store double 1.000000e+00, ptr %p.var, align 8, !dbg !53
// CHECK:STDOUT:   %.loc52 = load i32, ptr %n.var, align 4, !dbg !55
// CHECK:STDOUT:   call void @_CF.Main.55456748a8a2eb70(i32 %.loc52), !dbg !56
// CHECK:STDOUT:   %.loc53_18 = load i32, ptr %n.var, align 4, !dbg !59
// CHECK:STDOUT:   %G.call.loc53 = call i32 @_CG.Main.772bfcb3c68a801a(i32 %.loc53_18), !dbg !60
// CHECK:STDOUT:   %.loc54 = load double, ptr %p.var, align 8, !dbg !65
// CHECK:STDOUT:   call void @_CF.Main.b709b3b9ccbae883(double %.loc54), !dbg !66
// CHECK:STDOUT:   %.loc55_18 = load double, ptr %p.var, align 8, !dbg !69
// CHECK:STDOUT:   %G.call.loc55 = call double @_CG.Main.e9725eafa4e9fc91(double %.loc55_18), !dbg !70
// CHECK:STDOUT:   ret void, !dbg !75
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.55456748a8a2eb70(i32 %_) #0 !dbg !76 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !79
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CG.Main.772bfcb3c68a801a(i32 %x) #0 !dbg !81 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc29_6.3.temp = alloca i32, align 4, !dbg !87
// CHECK:STDOUT:   %.loc31_8.3.temp = alloca i32, align 4, !dbg !90
// CHECK:STDOUT:   %.loc31_9.3.temp = alloca i32, align 4, !dbg !91
// CHECK:STDOUT:   %var_f64.var = alloca double, align 8, !dbg !92
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !96
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !100
// CHECK:STDOUT:   %ptr_i8.var = alloca ptr, align 8, !dbg !104
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !108
// CHECK:STDOUT:   %.loc43_6.3.temp = alloca {}, align 1, !dbg !111
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc29_6.3.temp), !dbg !87
// CHECK:STDOUT:   %H.call.loc29 = call i32 @_CH.Main.c1e78edb0fdb70ce(i32 %x), !dbg !87
// CHECK:STDOUT:   store i32 %H.call.loc29, ptr %.loc29_6.3.temp, align 4, !dbg !87
// CHECK:STDOUT:   %H.call.loc30 = call %type.28 @_CH.Main.42749e446ad0e500(%type.28 zeroinitializer), !dbg !88
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc31_8.3.temp), !dbg !90
// CHECK:STDOUT:   %G.call = call i32 @_CG.Main.772bfcb3c68a801a(i32 %x), !dbg !90
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc31_9.3.temp), !dbg !91
// CHECK:STDOUT:   store i32 %G.call, ptr %.loc31_8.3.temp, align 4, !dbg !90
// CHECK:STDOUT:   %.loc31_8.5 = load i32, ptr %.loc31_8.3.temp, align 4, !dbg !90
// CHECK:STDOUT:   %H.call.loc31 = call i32 @_CH.Main.c1e78edb0fdb70ce(i32 %.loc31_8.5), !dbg !91
// CHECK:STDOUT:   store i32 %H.call.loc31, ptr %.loc31_9.3.temp, align 4, !dbg !91
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %var_f64.var), !dbg !92
// CHECK:STDOUT:   store double poison, ptr %var_f64.var, align 8, !dbg !92
// CHECK:STDOUT:   %.loc35_5 = load double, ptr %var_f64.var, align 8, !dbg !94
// CHECK:STDOUT:   %H.call.loc35 = call double @_CH.Main.cbc454b0d16ff0bd(double %.loc35_5), !dbg !95
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !96
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i32.var, align 8, !dbg !96
// CHECK:STDOUT:   %.loc37_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !98
// CHECK:STDOUT:   %H.call.loc37 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc37_5), !dbg !99
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !100
// CHECK:STDOUT:   store ptr poison, ptr %ptr_f64.var, align 8, !dbg !100
// CHECK:STDOUT:   %.loc39_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !102
// CHECK:STDOUT:   %H.call.loc39 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc39_5), !dbg !103
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i8.var), !dbg !104
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i8.var, align 8, !dbg !104
// CHECK:STDOUT:   %.loc41_5 = load ptr, ptr %ptr_i8.var, align 8, !dbg !106
// CHECK:STDOUT:   %H.call.loc41 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc41_5), !dbg !107
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !108
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc43_6.3.temp), !dbg !111
// CHECK:STDOUT:   call void @_CH.Main.d3d694fc5f5e3887(ptr %.loc43_6.3.temp, ptr %c.var), !dbg !111
// CHECK:STDOUT:   ret i32 %x, !dbg !113
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.Main.b709b3b9ccbae883(double %_) #0 !dbg !115 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !118
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CG.Main.e9725eafa4e9fc91(double %x) #0 !dbg !120 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc29_6.3.temp = alloca double, align 8, !dbg !126
// CHECK:STDOUT:   %.loc31_8.3.temp = alloca double, align 8, !dbg !129
// CHECK:STDOUT:   %.loc31_9.3.temp = alloca double, align 8, !dbg !130
// CHECK:STDOUT:   %var_f64.var = alloca double, align 8, !dbg !131
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !135
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !139
// CHECK:STDOUT:   %ptr_i8.var = alloca ptr, align 8, !dbg !143
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !147
// CHECK:STDOUT:   %.loc43_6.3.temp = alloca {}, align 1, !dbg !150
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc29_6.3.temp), !dbg !126
// CHECK:STDOUT:   %H.call.loc29 = call double @_CH.Main.cbc454b0d16ff0bd(double %x), !dbg !126
// CHECK:STDOUT:   store double %H.call.loc29, ptr %.loc29_6.3.temp, align 8, !dbg !126
// CHECK:STDOUT:   %H.call.loc30 = call %type.28 @_CH.Main.42749e446ad0e500(%type.28 zeroinitializer), !dbg !127
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc31_8.3.temp), !dbg !129
// CHECK:STDOUT:   %G.call = call double @_CG.Main.e9725eafa4e9fc91(double %x), !dbg !129
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc31_9.3.temp), !dbg !130
// CHECK:STDOUT:   store double %G.call, ptr %.loc31_8.3.temp, align 8, !dbg !129
// CHECK:STDOUT:   %.loc31_8.5 = load double, ptr %.loc31_8.3.temp, align 8, !dbg !129
// CHECK:STDOUT:   %H.call.loc31 = call double @_CH.Main.cbc454b0d16ff0bd(double %.loc31_8.5), !dbg !130
// CHECK:STDOUT:   store double %H.call.loc31, ptr %.loc31_9.3.temp, align 8, !dbg !130
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %var_f64.var), !dbg !131
// CHECK:STDOUT:   store double poison, ptr %var_f64.var, align 8, !dbg !131
// CHECK:STDOUT:   %.loc35_5 = load double, ptr %var_f64.var, align 8, !dbg !133
// CHECK:STDOUT:   %H.call.loc35 = call double @_CH.Main.cbc454b0d16ff0bd(double %.loc35_5), !dbg !134
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !135
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i32.var, align 8, !dbg !135
// CHECK:STDOUT:   %.loc37_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !137
// CHECK:STDOUT:   %H.call.loc37 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc37_5), !dbg !138
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !139
// CHECK:STDOUT:   store ptr poison, ptr %ptr_f64.var, align 8, !dbg !139
// CHECK:STDOUT:   %.loc39_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !141
// CHECK:STDOUT:   %H.call.loc39 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc39_5), !dbg !142
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i8.var), !dbg !143
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i8.var, align 8, !dbg !143
// CHECK:STDOUT:   %.loc41_5 = load ptr, ptr %ptr_i8.var, align 8, !dbg !145
// CHECK:STDOUT:   %H.call.loc41 = call ptr @_CH.Main.0c003240050f2e63(ptr %.loc41_5), !dbg !146
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !147
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc43_6.3.temp), !dbg !150
// CHECK:STDOUT:   call void @_CH.Main.d3d694fc5f5e3887(ptr %.loc43_6.3.temp, ptr %c.var), !dbg !150
// CHECK:STDOUT:   ret double %x, !dbg !152
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CH.Main.c1e78edb0fdb70ce(i32 %x) #0 !dbg !154 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret i32 %x, !dbg !160
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.28 @_CH.Main.42749e446ad0e500(%type.28 %x) #0 !dbg !162 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret %type.28 %x, !dbg !168
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CH.Main.cbc454b0d16ff0bd(double %x) #0 !dbg !170 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double %x, !dbg !176
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CH.Main.0c003240050f2e63(ptr %x) #0 !dbg !178 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret ptr %x, !dbg !184
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CH.Main.d3d694fc5f5e3887(ptr sret({}) %return, ptr %x) #0 !dbg !202 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.C.Main:Copy.Core"(ptr %return, ptr %x), !dbg !207
// CHECK:STDOUT:   ret void, !dbg !208
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 18 }
// CHECK:STDOUT: uselistorder ptr @_CH.Main.c1e78edb0fdb70ce, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CH.Main.42749e446ad0e500, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CH.Main.cbc454b0d16ff0bd, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CH.Main.0c003240050f2e63, { 5, 2, 0, 4, 3, 1 }
// CHECK:STDOUT: uselistorder ptr @_CH.Main.d3d694fc5f5e3887, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!35}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !34 = !DIFile(filename: "call_basic.carbon", directory: "")
// CHECK:STDOUT: !35 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !34, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !36 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !37 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !38 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !39 = !{!38, !38}
// CHECK:STDOUT: !40 = !DISubroutineType(types: !39)
// CHECK:STDOUT: !41 = !{null}
// CHECK:STDOUT: !42 = !DISubroutineType(types: !41)
// CHECK:STDOUT: !43 = distinct !DISubprogram(name: "Op", linkageName: "_COp.C.Main:Copy.Core", scope: null, file: !34, line: 15, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !49)
// CHECK:STDOUT: !44 = !DILocalVariable(arg: 1, scope: !43, type: !38)
// CHECK:STDOUT: !48 = !DILocation(line: 15, column: 34, scope: !43)
// CHECK:STDOUT: !49 = !{!44}
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !34, line: 48, type: !42, spFlags: DISPFlagDefinition, unit: !35)
// CHECK:STDOUT: !51 = !DILocation(line: 49, column: 3, scope: !50)
// CHECK:STDOUT: !53 = !DILocation(line: 50, column: 3, scope: !50)
// CHECK:STDOUT: !55 = !DILocation(line: 52, column: 5, scope: !50)
// CHECK:STDOUT: !56 = !DILocation(line: 52, column: 3, scope: !50)
// CHECK:STDOUT: !57 = !{null, !37}
// CHECK:STDOUT: !58 = !DISubroutineType(types: !57)
// CHECK:STDOUT: !59 = !DILocation(line: 53, column: 18, scope: !50)
// CHECK:STDOUT: !60 = !DILocation(line: 53, column: 16, scope: !50)
// CHECK:STDOUT: !61 = !{!37, !37}
// CHECK:STDOUT: !62 = !DISubroutineType(types: !61)
// CHECK:STDOUT: !65 = !DILocation(line: 54, column: 5, scope: !50)
// CHECK:STDOUT: !66 = !DILocation(line: 54, column: 3, scope: !50)
// CHECK:STDOUT: !67 = !{null, !36}
// CHECK:STDOUT: !68 = !DISubroutineType(types: !67)
// CHECK:STDOUT: !69 = !DILocation(line: 55, column: 18, scope: !50)
// CHECK:STDOUT: !70 = !DILocation(line: 55, column: 16, scope: !50)
// CHECK:STDOUT: !71 = !{!36, !36}
// CHECK:STDOUT: !72 = !DISubroutineType(types: !71)
// CHECK:STDOUT: !75 = !DILocation(line: 48, column: 1, scope: !50)
// CHECK:STDOUT: !76 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.55456748a8a2eb70", scope: null, file: !34, line: 19, type: !58, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !80)
// CHECK:STDOUT: !77 = !DILocalVariable(arg: 1, scope: !76, type: !37)
// CHECK:STDOUT: !79 = !DILocation(line: 19, column: 1, scope: !76)
// CHECK:STDOUT: !80 = !{!77}
// CHECK:STDOUT: !81 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.772bfcb3c68a801a", scope: null, file: !34, line: 28, type: !62, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !114)
// CHECK:STDOUT: !82 = !DILocalVariable(arg: 1, scope: !81, type: !37)
// CHECK:STDOUT: !87 = !DILocation(line: 29, column: 3, scope: !81)
// CHECK:STDOUT: !88 = !DILocation(line: 30, column: 3, scope: !81)
// CHECK:STDOUT: !90 = !DILocation(line: 31, column: 5, scope: !81)
// CHECK:STDOUT: !91 = !DILocation(line: 31, column: 3, scope: !81)
// CHECK:STDOUT: !92 = !DILocation(line: 34, column: 3, scope: !81)
// CHECK:STDOUT: !94 = !DILocation(line: 35, column: 5, scope: !81)
// CHECK:STDOUT: !95 = !DILocation(line: 35, column: 3, scope: !81)
// CHECK:STDOUT: !96 = !DILocation(line: 36, column: 3, scope: !81)
// CHECK:STDOUT: !98 = !DILocation(line: 37, column: 5, scope: !81)
// CHECK:STDOUT: !99 = !DILocation(line: 37, column: 3, scope: !81)
// CHECK:STDOUT: !100 = !DILocation(line: 38, column: 3, scope: !81)
// CHECK:STDOUT: !102 = !DILocation(line: 39, column: 5, scope: !81)
// CHECK:STDOUT: !103 = !DILocation(line: 39, column: 3, scope: !81)
// CHECK:STDOUT: !104 = !DILocation(line: 40, column: 3, scope: !81)
// CHECK:STDOUT: !106 = !DILocation(line: 41, column: 5, scope: !81)
// CHECK:STDOUT: !107 = !DILocation(line: 41, column: 3, scope: !81)
// CHECK:STDOUT: !108 = !DILocation(line: 42, column: 3, scope: !81)
// CHECK:STDOUT: !111 = !DILocation(line: 43, column: 3, scope: !81)
// CHECK:STDOUT: !113 = !DILocation(line: 45, column: 3, scope: !81)
// CHECK:STDOUT: !114 = !{!82}
// CHECK:STDOUT: !115 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.b709b3b9ccbae883", scope: null, file: !34, line: 19, type: !68, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !119)
// CHECK:STDOUT: !116 = !DILocalVariable(arg: 1, scope: !115, type: !36)
// CHECK:STDOUT: !118 = !DILocation(line: 19, column: 1, scope: !115)
// CHECK:STDOUT: !119 = !{!116}
// CHECK:STDOUT: !120 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.e9725eafa4e9fc91", scope: null, file: !34, line: 28, type: !72, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !153)
// CHECK:STDOUT: !121 = !DILocalVariable(arg: 1, scope: !120, type: !36)
// CHECK:STDOUT: !126 = !DILocation(line: 29, column: 3, scope: !120)
// CHECK:STDOUT: !127 = !DILocation(line: 30, column: 3, scope: !120)
// CHECK:STDOUT: !129 = !DILocation(line: 31, column: 5, scope: !120)
// CHECK:STDOUT: !130 = !DILocation(line: 31, column: 3, scope: !120)
// CHECK:STDOUT: !131 = !DILocation(line: 34, column: 3, scope: !120)
// CHECK:STDOUT: !133 = !DILocation(line: 35, column: 5, scope: !120)
// CHECK:STDOUT: !134 = !DILocation(line: 35, column: 3, scope: !120)
// CHECK:STDOUT: !135 = !DILocation(line: 36, column: 3, scope: !120)
// CHECK:STDOUT: !137 = !DILocation(line: 37, column: 5, scope: !120)
// CHECK:STDOUT: !138 = !DILocation(line: 37, column: 3, scope: !120)
// CHECK:STDOUT: !139 = !DILocation(line: 38, column: 3, scope: !120)
// CHECK:STDOUT: !141 = !DILocation(line: 39, column: 5, scope: !120)
// CHECK:STDOUT: !142 = !DILocation(line: 39, column: 3, scope: !120)
// CHECK:STDOUT: !143 = !DILocation(line: 40, column: 3, scope: !120)
// CHECK:STDOUT: !145 = !DILocation(line: 41, column: 5, scope: !120)
// CHECK:STDOUT: !146 = !DILocation(line: 41, column: 3, scope: !120)
// CHECK:STDOUT: !147 = !DILocation(line: 42, column: 3, scope: !120)
// CHECK:STDOUT: !150 = !DILocation(line: 43, column: 3, scope: !120)
// CHECK:STDOUT: !152 = !DILocation(line: 45, column: 3, scope: !120)
// CHECK:STDOUT: !153 = !{!121}
// CHECK:STDOUT: !154 = distinct !DISubprogram(name: "H", linkageName: "_CH.Main.c1e78edb0fdb70ce", scope: null, file: !34, line: 22, type: !62, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !161)
// CHECK:STDOUT: !155 = !DILocalVariable(arg: 1, scope: !154, type: !37)
// CHECK:STDOUT: !160 = !DILocation(line: 23, column: 3, scope: !154)
// CHECK:STDOUT: !161 = !{!155}
// CHECK:STDOUT: !162 = distinct !DISubprogram(name: "H", linkageName: "_CH.Main.42749e446ad0e500", scope: null, file: !34, line: 22, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !169)
// CHECK:STDOUT: !163 = !DILocalVariable(arg: 1, scope: !162, type: !38)
// CHECK:STDOUT: !168 = !DILocation(line: 23, column: 3, scope: !162)
// CHECK:STDOUT: !169 = !{!163}
// CHECK:STDOUT: !170 = distinct !DISubprogram(name: "H", linkageName: "_CH.Main.cbc454b0d16ff0bd", scope: null, file: !34, line: 22, type: !72, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !177)
// CHECK:STDOUT: !171 = !DILocalVariable(arg: 1, scope: !170, type: !36)
// CHECK:STDOUT: !176 = !DILocation(line: 23, column: 3, scope: !170)
// CHECK:STDOUT: !177 = !{!171}
// CHECK:STDOUT: !178 = distinct !DISubprogram(name: "H", linkageName: "_CH.Main.0c003240050f2e63", scope: null, file: !34, line: 22, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !185)
// CHECK:STDOUT: !179 = !DILocalVariable(arg: 1, scope: !178, type: !38)
// CHECK:STDOUT: !184 = !DILocation(line: 23, column: 3, scope: !178)
// CHECK:STDOUT: !185 = !{!179}
// CHECK:STDOUT: !202 = distinct !DISubprogram(name: "H", linkageName: "_CH.Main.d3d694fc5f5e3887", scope: null, file: !34, line: 22, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !209)
// CHECK:STDOUT: !203 = !DILocalVariable(arg: 1, scope: !202, type: !38)
// CHECK:STDOUT: !207 = !DILocation(line: 23, column: 10, scope: !202)
// CHECK:STDOUT: !208 = !DILocation(line: 23, column: 3, scope: !202)
// CHECK:STDOUT: !209 = !{!203}
// CHECK:STDOUT:
