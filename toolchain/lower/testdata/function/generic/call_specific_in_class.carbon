// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_specific_in_class.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_specific_in_class.carbon

// Builds on `call_basic.carbon`. Checks different specific definitions are
// emitted for a generic function defined inside a class, when calling that
// generic function for an object, from a generic context.
// The specifics with a pointer type could be deduplicated here.
class C {
  fn Cfn[T: Core.Copy](unused self, x: T) -> T {
    return x;
  }
}

fn G[T: Core.Copy](x: T) -> T {
  var c: C;
  return c.Cfn(x);
}

fn F[T: Core.Copy](x: T) -> T {
  return G(x);
}

fn M() {
  var ptr_i32 : i32*;
  F(ptr_i32);
  var ptr_f64 : f64*;
  F(ptr_f64);
  var ptr_i8 : i8*;
  F(ptr_i8);
  var var_i32: i32 = 0;
  F(var_i32);
  var var_f64: f64 = 0.0;
  F(var_f64);
  var _: C;
  F(C);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_specific_in_class.carbon'
// CHECK:STDOUT: source_filename = "call_specific_in_class.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: %type.28 = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !41
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !48
// CHECK:STDOUT:   %ptr_i8.var = alloca ptr, align 8, !dbg !52
// CHECK:STDOUT:   %var_i32.var = alloca i32, align 4, !dbg !56
// CHECK:STDOUT:   %var_f64.var = alloca double, align 8, !dbg !62
// CHECK:STDOUT:   %_.var = alloca {}, align 1, !dbg !68
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !41
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i32.var, align 8, !dbg !41
// CHECK:STDOUT:   %.loc34_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !43
// CHECK:STDOUT:   %F.call.loc34 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc34_5), !dbg !44
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !48
// CHECK:STDOUT:   store ptr poison, ptr %ptr_f64.var, align 8, !dbg !48
// CHECK:STDOUT:   %.loc36_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !50
// CHECK:STDOUT:   %F.call.loc36 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc36_5), !dbg !51
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i8.var), !dbg !52
// CHECK:STDOUT:   store ptr poison, ptr %ptr_i8.var, align 8, !dbg !52
// CHECK:STDOUT:   %.loc38_5 = load ptr, ptr %ptr_i8.var, align 8, !dbg !54
// CHECK:STDOUT:   %F.call.loc38 = call ptr @_CF.Main.0c003240050f2e63(ptr %.loc38_5), !dbg !55
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %var_i32.var), !dbg !56
// CHECK:STDOUT:   store i32 0, ptr %var_i32.var, align 4, !dbg !56
// CHECK:STDOUT:   %.loc40_5 = load i32, ptr %var_i32.var, align 4, !dbg !58
// CHECK:STDOUT:   %F.call.loc40 = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %.loc40_5), !dbg !59
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %var_f64.var), !dbg !62
// CHECK:STDOUT:   store double 0.000000e+00, ptr %var_f64.var, align 8, !dbg !62
// CHECK:STDOUT:   %.loc42_5 = load double, ptr %var_f64.var, align 8, !dbg !64
// CHECK:STDOUT:   %F.call.loc42 = call double @_CF.Main.cbc454b0d16ff0bd(double %.loc42_5), !dbg !65
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %_.var), !dbg !68
// CHECK:STDOUT:   %F.call.loc44 = call %type.28 @_CF.Main.42749e446ad0e500(%type.28 zeroinitializer), !dbg !70
// CHECK:STDOUT:   ret void, !dbg !71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CF.Main.0c003240050f2e63(ptr %x) #0 !dbg !72 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call ptr @_CG.Main.0c003240050f2e63(ptr %x), !dbg !78
// CHECK:STDOUT:   ret ptr %G.call, !dbg !79
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x) #0 !dbg !99 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x), !dbg !105
// CHECK:STDOUT:   ret i32 %G.call, !dbg !106
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CF.Main.cbc454b0d16ff0bd(double %x) #0 !dbg !108 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call double @_CG.Main.cbc454b0d16ff0bd(double %x), !dbg !114
// CHECK:STDOUT:   ret double %G.call, !dbg !115
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.28 @_CF.Main.42749e446ad0e500(%type.28 %x) #0 !dbg !117 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call %type.28 @_CG.Main.42749e446ad0e500(%type.28 %x), !dbg !123
// CHECK:STDOUT:   ret %type.28 %G.call, !dbg !124
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CG.Main.0c003240050f2e63(ptr %x) #0 !dbg !126 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !131
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !131
// CHECK:STDOUT:   %C.Cfn.call = call ptr @_CCfn.C.Main.0c003240050f2e63(ptr %c.var, ptr %x), !dbg !133
// CHECK:STDOUT:   ret ptr %C.Cfn.call, !dbg !137
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x) #0 !dbg !161 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !166
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !166
// CHECK:STDOUT:   %C.Cfn.call = call i32 @_CCfn.C.Main.c1e78edb0fdb70ce(ptr %c.var, i32 %x), !dbg !168
// CHECK:STDOUT:   ret i32 %C.Cfn.call, !dbg !172
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CG.Main.cbc454b0d16ff0bd(double %x) #0 !dbg !174 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !179
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !179
// CHECK:STDOUT:   %C.Cfn.call = call double @_CCfn.C.Main.cbc454b0d16ff0bd(ptr %c.var, double %x), !dbg !181
// CHECK:STDOUT:   ret double %C.Cfn.call, !dbg !185
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.28 @_CG.Main.42749e446ad0e500(%type.28 %x) #0 !dbg !187 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c.var = alloca {}, align 1, !dbg !192
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !192
// CHECK:STDOUT:   %C.Cfn.call = call %type.28 @_CCfn.C.Main.42749e446ad0e500(ptr %c.var, %type.28 %x), !dbg !194
// CHECK:STDOUT:   ret %type.28 %C.Cfn.call, !dbg !196
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CCfn.C.Main.0c003240050f2e63(ptr %self, ptr %x) #0 !dbg !198 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret ptr %x, !dbg !206
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CCfn.C.Main.c1e78edb0fdb70ce(ptr %self, i32 %x) #0 !dbg !228 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret i32 %x, !dbg !236
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CCfn.C.Main.cbc454b0d16ff0bd(ptr %self, double %x) #0 !dbg !238 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double %x, !dbg !246
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr %type.28 @_CCfn.C.Main.42749e446ad0e500(ptr %self, %type.28 %x) #0 !dbg !248 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret %type.28 %x, !dbg !256
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 1, 2, 3, 9, 8, 7, 6, 5, 4 }
// CHECK:STDOUT: uselistorder ptr @_CF.Main.0c003240050f2e63, { 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!35}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !34 = !DIFile(filename: "call_specific_in_class.carbon", directory: "")
// CHECK:STDOUT: !35 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !34, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !36 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !37 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !38 = !{null}
// CHECK:STDOUT: !39 = !DISubroutineType(types: !38)
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !34, line: 32, type: !39, spFlags: DISPFlagDefinition, unit: !35)
// CHECK:STDOUT: !41 = !DILocation(line: 33, column: 3, scope: !40)
// CHECK:STDOUT: !43 = !DILocation(line: 34, column: 5, scope: !40)
// CHECK:STDOUT: !44 = !DILocation(line: 34, column: 3, scope: !40)
// CHECK:STDOUT: !45 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !46 = !{!45, !45}
// CHECK:STDOUT: !47 = !DISubroutineType(types: !46)
// CHECK:STDOUT: !48 = !DILocation(line: 35, column: 3, scope: !40)
// CHECK:STDOUT: !50 = !DILocation(line: 36, column: 5, scope: !40)
// CHECK:STDOUT: !51 = !DILocation(line: 36, column: 3, scope: !40)
// CHECK:STDOUT: !52 = !DILocation(line: 37, column: 3, scope: !40)
// CHECK:STDOUT: !54 = !DILocation(line: 38, column: 5, scope: !40)
// CHECK:STDOUT: !55 = !DILocation(line: 38, column: 3, scope: !40)
// CHECK:STDOUT: !56 = !DILocation(line: 39, column: 3, scope: !40)
// CHECK:STDOUT: !58 = !DILocation(line: 40, column: 5, scope: !40)
// CHECK:STDOUT: !59 = !DILocation(line: 40, column: 3, scope: !40)
// CHECK:STDOUT: !60 = !{!36, !36}
// CHECK:STDOUT: !61 = !DISubroutineType(types: !60)
// CHECK:STDOUT: !62 = !DILocation(line: 41, column: 3, scope: !40)
// CHECK:STDOUT: !64 = !DILocation(line: 42, column: 5, scope: !40)
// CHECK:STDOUT: !65 = !DILocation(line: 42, column: 3, scope: !40)
// CHECK:STDOUT: !66 = !{!37, !37}
// CHECK:STDOUT: !67 = !DISubroutineType(types: !66)
// CHECK:STDOUT: !68 = !DILocation(line: 43, column: 3, scope: !40)
// CHECK:STDOUT: !70 = !DILocation(line: 44, column: 3, scope: !40)
// CHECK:STDOUT: !71 = !DILocation(line: 32, column: 1, scope: !40)
// CHECK:STDOUT: !72 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.0c003240050f2e63", scope: null, file: !34, line: 28, type: !47, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !80)
// CHECK:STDOUT: !73 = !DILocalVariable(arg: 1, scope: !72, type: !45)
// CHECK:STDOUT: !78 = !DILocation(line: 29, column: 10, scope: !72)
// CHECK:STDOUT: !79 = !DILocation(line: 29, column: 3, scope: !72)
// CHECK:STDOUT: !80 = !{!73}
// CHECK:STDOUT: !99 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.c1e78edb0fdb70ce", scope: null, file: !34, line: 28, type: !61, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !107)
// CHECK:STDOUT: !100 = !DILocalVariable(arg: 1, scope: !99, type: !36)
// CHECK:STDOUT: !105 = !DILocation(line: 29, column: 10, scope: !99)
// CHECK:STDOUT: !106 = !DILocation(line: 29, column: 3, scope: !99)
// CHECK:STDOUT: !107 = !{!100}
// CHECK:STDOUT: !108 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.cbc454b0d16ff0bd", scope: null, file: !34, line: 28, type: !67, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !116)
// CHECK:STDOUT: !109 = !DILocalVariable(arg: 1, scope: !108, type: !37)
// CHECK:STDOUT: !114 = !DILocation(line: 29, column: 10, scope: !108)
// CHECK:STDOUT: !115 = !DILocation(line: 29, column: 3, scope: !108)
// CHECK:STDOUT: !116 = !{!109}
// CHECK:STDOUT: !117 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.42749e446ad0e500", scope: null, file: !34, line: 28, type: !47, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !125)
// CHECK:STDOUT: !118 = !DILocalVariable(arg: 1, scope: !117, type: !45)
// CHECK:STDOUT: !123 = !DILocation(line: 29, column: 10, scope: !117)
// CHECK:STDOUT: !124 = !DILocation(line: 29, column: 3, scope: !117)
// CHECK:STDOUT: !125 = !{!118}
// CHECK:STDOUT: !126 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.0c003240050f2e63", scope: null, file: !34, line: 23, type: !47, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !138)
// CHECK:STDOUT: !127 = !DILocalVariable(arg: 1, scope: !126, type: !45)
// CHECK:STDOUT: !131 = !DILocation(line: 24, column: 3, scope: !126)
// CHECK:STDOUT: !133 = !DILocation(line: 25, column: 10, scope: !126)
// CHECK:STDOUT: !135 = !{!45, !45, !45}
// CHECK:STDOUT: !136 = !DISubroutineType(types: !135)
// CHECK:STDOUT: !137 = !DILocation(line: 25, column: 3, scope: !126)
// CHECK:STDOUT: !138 = !{!127}
// CHECK:STDOUT: !161 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.c1e78edb0fdb70ce", scope: null, file: !34, line: 23, type: !61, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !173)
// CHECK:STDOUT: !162 = !DILocalVariable(arg: 1, scope: !161, type: !36)
// CHECK:STDOUT: !166 = !DILocation(line: 24, column: 3, scope: !161)
// CHECK:STDOUT: !168 = !DILocation(line: 25, column: 10, scope: !161)
// CHECK:STDOUT: !170 = !{!36, !45, !36}
// CHECK:STDOUT: !171 = !DISubroutineType(types: !170)
// CHECK:STDOUT: !172 = !DILocation(line: 25, column: 3, scope: !161)
// CHECK:STDOUT: !173 = !{!162}
// CHECK:STDOUT: !174 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.cbc454b0d16ff0bd", scope: null, file: !34, line: 23, type: !67, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !186)
// CHECK:STDOUT: !175 = !DILocalVariable(arg: 1, scope: !174, type: !37)
// CHECK:STDOUT: !179 = !DILocation(line: 24, column: 3, scope: !174)
// CHECK:STDOUT: !181 = !DILocation(line: 25, column: 10, scope: !174)
// CHECK:STDOUT: !183 = !{!37, !45, !37}
// CHECK:STDOUT: !184 = !DISubroutineType(types: !183)
// CHECK:STDOUT: !185 = !DILocation(line: 25, column: 3, scope: !174)
// CHECK:STDOUT: !186 = !{!175}
// CHECK:STDOUT: !187 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.42749e446ad0e500", scope: null, file: !34, line: 23, type: !47, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !197)
// CHECK:STDOUT: !188 = !DILocalVariable(arg: 1, scope: !187, type: !45)
// CHECK:STDOUT: !192 = !DILocation(line: 24, column: 3, scope: !187)
// CHECK:STDOUT: !194 = !DILocation(line: 25, column: 10, scope: !187)
// CHECK:STDOUT: !196 = !DILocation(line: 25, column: 3, scope: !187)
// CHECK:STDOUT: !197 = !{!188}
// CHECK:STDOUT: !198 = distinct !DISubprogram(name: "Cfn", linkageName: "_CCfn.C.Main.0c003240050f2e63", scope: null, file: !34, line: 18, type: !136, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !207)
// CHECK:STDOUT: !199 = !DILocalVariable(arg: 1, scope: !198, type: !45)
// CHECK:STDOUT: !200 = !DILocalVariable(arg: 2, scope: !198, type: !45)
// CHECK:STDOUT: !206 = !DILocation(line: 19, column: 5, scope: !198)
// CHECK:STDOUT: !207 = !{!199, !200}
// CHECK:STDOUT: !228 = distinct !DISubprogram(name: "Cfn", linkageName: "_CCfn.C.Main.c1e78edb0fdb70ce", scope: null, file: !34, line: 18, type: !171, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !237)
// CHECK:STDOUT: !229 = !DILocalVariable(arg: 1, scope: !228, type: !45)
// CHECK:STDOUT: !230 = !DILocalVariable(arg: 2, scope: !228, type: !36)
// CHECK:STDOUT: !236 = !DILocation(line: 19, column: 5, scope: !228)
// CHECK:STDOUT: !237 = !{!229, !230}
// CHECK:STDOUT: !238 = distinct !DISubprogram(name: "Cfn", linkageName: "_CCfn.C.Main.cbc454b0d16ff0bd", scope: null, file: !34, line: 18, type: !184, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !247)
// CHECK:STDOUT: !239 = !DILocalVariable(arg: 1, scope: !238, type: !45)
// CHECK:STDOUT: !240 = !DILocalVariable(arg: 2, scope: !238, type: !37)
// CHECK:STDOUT: !246 = !DILocation(line: 19, column: 5, scope: !238)
// CHECK:STDOUT: !247 = !{!239, !240}
// CHECK:STDOUT: !248 = distinct !DISubprogram(name: "Cfn", linkageName: "_CCfn.C.Main.42749e446ad0e500", scope: null, file: !34, line: 18, type: !136, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !257)
// CHECK:STDOUT: !249 = !DILocalVariable(arg: 1, scope: !248, type: !45)
// CHECK:STDOUT: !250 = !DILocalVariable(arg: 2, scope: !248, type: !45)
// CHECK:STDOUT: !256 = !DILocation(line: 19, column: 5, scope: !248)
// CHECK:STDOUT: !257 = !{!249, !250}
// CHECK:STDOUT:
