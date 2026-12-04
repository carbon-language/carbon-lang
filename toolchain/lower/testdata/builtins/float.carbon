// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/builtins/float.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/builtins/float.carbon

// --- basic.carbon

library "[[@TEST_NAME]]";

fn Negate(a: f64) -> f64 = "float.negate";
fn TestNegate(a: f64) -> f64 { return Negate(a); }

fn Add(a: f64, b: f64) -> f64 = "float.add";
fn TestAdd(a: f64, b: f64) -> f64 { return Add(a, b); }

fn Sub(a: f64, b: f64) -> f64 = "float.sub";
fn TestSub(a: f64, b: f64) -> f64 { return Sub(a, b); }

fn Mul(a: f64, b: f64) -> f64 = "float.mul";
fn TestMul(a: f64, b: f64) -> f64 { return Mul(a, b); }

fn Div(a: f64, b: f64) -> f64 = "float.div";
fn TestDiv(a: f64, b: f64) -> f64 { return Div(a, b); }

fn Eq(a: f64, b: f64) -> bool = "float.eq";
fn TestEq(a: f64, b: f64) -> bool { return Eq(a, b); }

fn Neq(a: f64, b: f64) -> bool = "float.neq";
fn TestNeq(a: f64, b: f64) -> bool { return Neq(a, b); }

fn Less(a: f64, b: f64) -> bool = "float.less";
fn TestLess(a: f64, b: f64) -> bool { return Less(a, b); }

fn LessEq(a: f64, b: f64) -> bool = "float.less_eq";
fn TestLessEq(a: f64, b: f64) -> bool { return LessEq(a, b); }

fn Greater(a: f64, b: f64) -> bool = "float.greater";
fn TestGreater(a: f64, b: f64) -> bool { return Greater(a, b); }

fn GreaterEq(a: f64, b: f64) -> bool = "float.greater_eq";
fn TestGreaterEq(a: f64, b: f64) -> bool { return GreaterEq(a, b); }

// --- compound_assign.carbon

library "[[@TEST_NAME]]";

fn Add(ref a: f64, b: f64) = "float.add_assign";
fn TestAdd(ref a: f64, b: f64) { Add(ref a, b); }

fn Sub(ref a: f64, b: f64) = "float.sub_assign";
fn TestSub(ref a: f64, b: f64) { Sub(ref a, b); }

fn Mul(ref a: f64, b: f64) = "float.mul_assign";
fn TestMul(ref a: f64, b: f64) { Mul(ref a, b); }

fn Div(ref a: f64, b: f64) = "float.div_assign";
fn TestDiv(ref a: f64, b: f64) { Div(ref a, b); }

// --- types.carbon

library "[[@TEST_NAME]]";

fn F16(a: f16, b: f16) -> f16 = "float.add";
fn TestF16(a: f16, b: f16) -> f16 { return F16(a, b); }

fn F32(a: f32, b: f32) -> f32 = "float.add";
fn TestF32(a: f32, b: f32) -> f32 { return F32(a, b); }

fn F64(a: f64, b: f64) -> f64 = "float.add";
fn TestF64(a: f64, b: f64) -> f64 { return F64(a, b); }

fn Mixed(unused single: f32, double: f64, unused integer: i32) -> f64 {
  return double;
}

fn F128(a: f128, b: f128) -> f128 = "float.add";
fn TestF128(a: f128, b: f128) -> f128 { return F128(a, b); }

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'basic.carbon'
// CHECK:STDOUT: source_filename = "basic.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestNegate.Main(double %a) #0 !dbg !44 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Negate.call = fneg double %a, !dbg !50
// CHECK:STDOUT:   ret double %Negate.call, !dbg !51
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestAdd.Main(double %a, double %b) #0 !dbg !53 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Add.call = fadd double %a, %b, !dbg !62
// CHECK:STDOUT:   ret double %Add.call, !dbg !63
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestSub.Main(double %a, double %b) #0 !dbg !65 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Sub.call = fsub double %a, %b, !dbg !74
// CHECK:STDOUT:   ret double %Sub.call, !dbg !75
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestMul.Main(double %a, double %b) #0 !dbg !77 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Mul.call = fmul double %a, %b, !dbg !86
// CHECK:STDOUT:   ret double %Mul.call, !dbg !87
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestDiv.Main(double %a, double %b) #0 !dbg !89 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Div.call = fdiv double %a, %b, !dbg !98
// CHECK:STDOUT:   ret double %Div.call, !dbg !99
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestEq.Main(double %a, double %b) #0 !dbg !101 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Eq.call = fcmp oeq double %a, %b, !dbg !110
// CHECK:STDOUT:   ret i1 %Eq.call, !dbg !111
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestNeq.Main(double %a, double %b) #0 !dbg !113 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Neq.call = fcmp one double %a, %b, !dbg !122
// CHECK:STDOUT:   ret i1 %Neq.call, !dbg !123
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestLess.Main(double %a, double %b) #0 !dbg !125 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Less.call = fcmp olt double %a, %b, !dbg !134
// CHECK:STDOUT:   ret i1 %Less.call, !dbg !135
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestLessEq.Main(double %a, double %b) #0 !dbg !137 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %LessEq.call = fcmp ole double %a, %b, !dbg !146
// CHECK:STDOUT:   ret i1 %LessEq.call, !dbg !147
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestGreater.Main(double %a, double %b) #0 !dbg !149 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Greater.call = fcmp ogt double %a, %b, !dbg !158
// CHECK:STDOUT:   ret i1 %Greater.call, !dbg !159
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i1 @_CTestGreaterEq.Main(double %a, double %b) #0 !dbg !161 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %GreaterEq.call = fcmp oge double %a, %b, !dbg !170
// CHECK:STDOUT:   ret i1 %GreaterEq.call, !dbg !171
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!35}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !34 = !DIFile(filename: "basic.carbon", directory: "")
// CHECK:STDOUT: !35 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !34, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !36 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !37 = !{!36, !36}
// CHECK:STDOUT: !38 = !DISubroutineType(types: !37)
// CHECK:STDOUT: !39 = !{!36, !36, !36}
// CHECK:STDOUT: !40 = !DISubroutineType(types: !39)
// CHECK:STDOUT: !41 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !42 = !{!41, !36, !36}
// CHECK:STDOUT: !43 = !DISubroutineType(types: !42)
// CHECK:STDOUT: !44 = distinct !DISubprogram(name: "TestNegate", linkageName: "_CTestNegate.Main", scope: null, file: !34, line: 5, type: !38, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !52)
// CHECK:STDOUT: !45 = !DILocalVariable(arg: 1, scope: !44, type: !36)
// CHECK:STDOUT: !50 = !DILocation(line: 5, column: 39, scope: !44)
// CHECK:STDOUT: !51 = !DILocation(line: 5, column: 32, scope: !44)
// CHECK:STDOUT: !52 = !{!45}
// CHECK:STDOUT: !53 = distinct !DISubprogram(name: "TestAdd", linkageName: "_CTestAdd.Main", scope: null, file: !34, line: 8, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !64)
// CHECK:STDOUT: !54 = !DILocalVariable(arg: 1, scope: !53, type: !36)
// CHECK:STDOUT: !55 = !DILocalVariable(arg: 2, scope: !53, type: !36)
// CHECK:STDOUT: !62 = !DILocation(line: 8, column: 44, scope: !53)
// CHECK:STDOUT: !63 = !DILocation(line: 8, column: 37, scope: !53)
// CHECK:STDOUT: !64 = !{!54, !55}
// CHECK:STDOUT: !65 = distinct !DISubprogram(name: "TestSub", linkageName: "_CTestSub.Main", scope: null, file: !34, line: 11, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !76)
// CHECK:STDOUT: !66 = !DILocalVariable(arg: 1, scope: !65, type: !36)
// CHECK:STDOUT: !67 = !DILocalVariable(arg: 2, scope: !65, type: !36)
// CHECK:STDOUT: !74 = !DILocation(line: 11, column: 44, scope: !65)
// CHECK:STDOUT: !75 = !DILocation(line: 11, column: 37, scope: !65)
// CHECK:STDOUT: !76 = !{!66, !67}
// CHECK:STDOUT: !77 = distinct !DISubprogram(name: "TestMul", linkageName: "_CTestMul.Main", scope: null, file: !34, line: 14, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !88)
// CHECK:STDOUT: !78 = !DILocalVariable(arg: 1, scope: !77, type: !36)
// CHECK:STDOUT: !79 = !DILocalVariable(arg: 2, scope: !77, type: !36)
// CHECK:STDOUT: !86 = !DILocation(line: 14, column: 44, scope: !77)
// CHECK:STDOUT: !87 = !DILocation(line: 14, column: 37, scope: !77)
// CHECK:STDOUT: !88 = !{!78, !79}
// CHECK:STDOUT: !89 = distinct !DISubprogram(name: "TestDiv", linkageName: "_CTestDiv.Main", scope: null, file: !34, line: 17, type: !40, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !100)
// CHECK:STDOUT: !90 = !DILocalVariable(arg: 1, scope: !89, type: !36)
// CHECK:STDOUT: !91 = !DILocalVariable(arg: 2, scope: !89, type: !36)
// CHECK:STDOUT: !98 = !DILocation(line: 17, column: 44, scope: !89)
// CHECK:STDOUT: !99 = !DILocation(line: 17, column: 37, scope: !89)
// CHECK:STDOUT: !100 = !{!90, !91}
// CHECK:STDOUT: !101 = distinct !DISubprogram(name: "TestEq", linkageName: "_CTestEq.Main", scope: null, file: !34, line: 20, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !112)
// CHECK:STDOUT: !102 = !DILocalVariable(arg: 1, scope: !101, type: !36)
// CHECK:STDOUT: !103 = !DILocalVariable(arg: 2, scope: !101, type: !36)
// CHECK:STDOUT: !110 = !DILocation(line: 20, column: 44, scope: !101)
// CHECK:STDOUT: !111 = !DILocation(line: 20, column: 37, scope: !101)
// CHECK:STDOUT: !112 = !{!102, !103}
// CHECK:STDOUT: !113 = distinct !DISubprogram(name: "TestNeq", linkageName: "_CTestNeq.Main", scope: null, file: !34, line: 23, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !124)
// CHECK:STDOUT: !114 = !DILocalVariable(arg: 1, scope: !113, type: !36)
// CHECK:STDOUT: !115 = !DILocalVariable(arg: 2, scope: !113, type: !36)
// CHECK:STDOUT: !122 = !DILocation(line: 23, column: 45, scope: !113)
// CHECK:STDOUT: !123 = !DILocation(line: 23, column: 38, scope: !113)
// CHECK:STDOUT: !124 = !{!114, !115}
// CHECK:STDOUT: !125 = distinct !DISubprogram(name: "TestLess", linkageName: "_CTestLess.Main", scope: null, file: !34, line: 26, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !136)
// CHECK:STDOUT: !126 = !DILocalVariable(arg: 1, scope: !125, type: !36)
// CHECK:STDOUT: !127 = !DILocalVariable(arg: 2, scope: !125, type: !36)
// CHECK:STDOUT: !134 = !DILocation(line: 26, column: 46, scope: !125)
// CHECK:STDOUT: !135 = !DILocation(line: 26, column: 39, scope: !125)
// CHECK:STDOUT: !136 = !{!126, !127}
// CHECK:STDOUT: !137 = distinct !DISubprogram(name: "TestLessEq", linkageName: "_CTestLessEq.Main", scope: null, file: !34, line: 29, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !148)
// CHECK:STDOUT: !138 = !DILocalVariable(arg: 1, scope: !137, type: !36)
// CHECK:STDOUT: !139 = !DILocalVariable(arg: 2, scope: !137, type: !36)
// CHECK:STDOUT: !146 = !DILocation(line: 29, column: 48, scope: !137)
// CHECK:STDOUT: !147 = !DILocation(line: 29, column: 41, scope: !137)
// CHECK:STDOUT: !148 = !{!138, !139}
// CHECK:STDOUT: !149 = distinct !DISubprogram(name: "TestGreater", linkageName: "_CTestGreater.Main", scope: null, file: !34, line: 32, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !160)
// CHECK:STDOUT: !150 = !DILocalVariable(arg: 1, scope: !149, type: !36)
// CHECK:STDOUT: !151 = !DILocalVariable(arg: 2, scope: !149, type: !36)
// CHECK:STDOUT: !158 = !DILocation(line: 32, column: 49, scope: !149)
// CHECK:STDOUT: !159 = !DILocation(line: 32, column: 42, scope: !149)
// CHECK:STDOUT: !160 = !{!150, !151}
// CHECK:STDOUT: !161 = distinct !DISubprogram(name: "TestGreaterEq", linkageName: "_CTestGreaterEq.Main", scope: null, file: !34, line: 35, type: !43, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !172)
// CHECK:STDOUT: !162 = !DILocalVariable(arg: 1, scope: !161, type: !36)
// CHECK:STDOUT: !163 = !DILocalVariable(arg: 2, scope: !161, type: !36)
// CHECK:STDOUT: !170 = !DILocation(line: 35, column: 51, scope: !161)
// CHECK:STDOUT: !171 = !DILocation(line: 35, column: 44, scope: !161)
// CHECK:STDOUT: !172 = !{!162, !163}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'compound_assign.carbon'
// CHECK:STDOUT: source_filename = "compound_assign.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTestAdd.Main(ptr %a, double %b) #0 !dbg !177 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Add.call = load double, ptr %a, align 8, !dbg !185
// CHECK:STDOUT:   %Add.call1 = fadd double %Add.call, %b, !dbg !185
// CHECK:STDOUT:   store double %Add.call1, ptr %a, align 8, !dbg !185
// CHECK:STDOUT:   ret void, !dbg !186
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTestSub.Main(ptr %a, double %b) #0 !dbg !188 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Sub.call = load double, ptr %a, align 8, !dbg !196
// CHECK:STDOUT:   %Sub.call1 = fsub double %Sub.call, %b, !dbg !196
// CHECK:STDOUT:   store double %Sub.call1, ptr %a, align 8, !dbg !196
// CHECK:STDOUT:   ret void, !dbg !197
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTestMul.Main(ptr %a, double %b) #0 !dbg !199 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Mul.call = load double, ptr %a, align 8, !dbg !207
// CHECK:STDOUT:   %Mul.call1 = fmul double %Mul.call, %b, !dbg !207
// CHECK:STDOUT:   store double %Mul.call1, ptr %a, align 8, !dbg !207
// CHECK:STDOUT:   ret void, !dbg !208
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTestDiv.Main(ptr %a, double %b) #0 !dbg !210 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Div.call = load double, ptr %a, align 8, !dbg !218
// CHECK:STDOUT:   %Div.call1 = fdiv double %Div.call, %b, !dbg !218
// CHECK:STDOUT:   store double %Div.call1, ptr %a, align 8, !dbg !218
// CHECK:STDOUT:   ret void, !dbg !219
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!174}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !36 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !173 = !DIFile(filename: "compound_assign.carbon", directory: "")
// CHECK:STDOUT: !174 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !173, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !175 = !{null, !36, !36}
// CHECK:STDOUT: !176 = !DISubroutineType(types: !175)
// CHECK:STDOUT: !177 = distinct !DISubprogram(name: "TestAdd", linkageName: "_CTestAdd.Main", scope: null, file: !173, line: 5, type: !176, spFlags: DISPFlagDefinition, unit: !174, retainedNodes: !187)
// CHECK:STDOUT: !178 = !DILocalVariable(arg: 1, scope: !177, type: !36)
// CHECK:STDOUT: !179 = !DILocalVariable(arg: 2, scope: !177, type: !36)
// CHECK:STDOUT: !185 = !DILocation(line: 5, column: 34, scope: !177)
// CHECK:STDOUT: !186 = !DILocation(line: 5, column: 1, scope: !177)
// CHECK:STDOUT: !187 = !{!178, !179}
// CHECK:STDOUT: !188 = distinct !DISubprogram(name: "TestSub", linkageName: "_CTestSub.Main", scope: null, file: !173, line: 8, type: !176, spFlags: DISPFlagDefinition, unit: !174, retainedNodes: !198)
// CHECK:STDOUT: !189 = !DILocalVariable(arg: 1, scope: !188, type: !36)
// CHECK:STDOUT: !190 = !DILocalVariable(arg: 2, scope: !188, type: !36)
// CHECK:STDOUT: !196 = !DILocation(line: 8, column: 34, scope: !188)
// CHECK:STDOUT: !197 = !DILocation(line: 8, column: 1, scope: !188)
// CHECK:STDOUT: !198 = !{!189, !190}
// CHECK:STDOUT: !199 = distinct !DISubprogram(name: "TestMul", linkageName: "_CTestMul.Main", scope: null, file: !173, line: 11, type: !176, spFlags: DISPFlagDefinition, unit: !174, retainedNodes: !209)
// CHECK:STDOUT: !200 = !DILocalVariable(arg: 1, scope: !199, type: !36)
// CHECK:STDOUT: !201 = !DILocalVariable(arg: 2, scope: !199, type: !36)
// CHECK:STDOUT: !207 = !DILocation(line: 11, column: 34, scope: !199)
// CHECK:STDOUT: !208 = !DILocation(line: 11, column: 1, scope: !199)
// CHECK:STDOUT: !209 = !{!200, !201}
// CHECK:STDOUT: !210 = distinct !DISubprogram(name: "TestDiv", linkageName: "_CTestDiv.Main", scope: null, file: !173, line: 14, type: !176, spFlags: DISPFlagDefinition, unit: !174, retainedNodes: !220)
// CHECK:STDOUT: !211 = !DILocalVariable(arg: 1, scope: !210, type: !36)
// CHECK:STDOUT: !212 = !DILocalVariable(arg: 2, scope: !210, type: !36)
// CHECK:STDOUT: !218 = !DILocation(line: 14, column: 34, scope: !210)
// CHECK:STDOUT: !219 = !DILocation(line: 14, column: 1, scope: !210)
// CHECK:STDOUT: !220 = !{!211, !212}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'types.carbon'
// CHECK:STDOUT: source_filename = "types.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define half @_CTestF16.Main(half %a, half %b) #0 !dbg !235 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %F16.call = fadd half %a, %b, !dbg !244
// CHECK:STDOUT:   ret half %F16.call, !dbg !245
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define float @_CTestF32.Main(float %a, float %b) #0 !dbg !247 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %F32.call = fadd float %a, %b, !dbg !256
// CHECK:STDOUT:   ret float %F32.call, !dbg !257
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CTestF64.Main(double %a, double %b) #0 !dbg !259 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %F64.call = fadd double %a, %b, !dbg !268
// CHECK:STDOUT:   ret double %F64.call, !dbg !269
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define double @_CMixed.Main(float %single, double %double, i32 %integer) #0 !dbg !271 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double %double, !dbg !281
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define fp128 @_CTestF128.Main(fp128 %a, fp128 %b) #0 !dbg !283 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %F128.call = fadd fp128 %a, %b, !dbg !292
// CHECK:STDOUT:   ret fp128 %F128.call, !dbg !293
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!222}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !36 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !39 = !{!36, !36, !36}
// CHECK:STDOUT: !40 = !DISubroutineType(types: !39)
// CHECK:STDOUT: !221 = !DIFile(filename: "types.carbon", directory: "")
// CHECK:STDOUT: !222 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !221, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !223 = !DIBasicType(name: "f16", size: 16, encoding: DW_ATE_float)
// CHECK:STDOUT: !224 = !DIBasicType(name: "f32", size: 32, encoding: DW_ATE_float)
// CHECK:STDOUT: !225 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !226 = !DIBasicType(name: "f128", size: 128, encoding: DW_ATE_float)
// CHECK:STDOUT: !227 = !{!223, !223, !223}
// CHECK:STDOUT: !228 = !DISubroutineType(types: !227)
// CHECK:STDOUT: !229 = !{!224, !224, !224}
// CHECK:STDOUT: !230 = !DISubroutineType(types: !229)
// CHECK:STDOUT: !231 = !{!36, !224, !36, !225}
// CHECK:STDOUT: !232 = !DISubroutineType(types: !231)
// CHECK:STDOUT: !233 = !{!226, !226, !226}
// CHECK:STDOUT: !234 = !DISubroutineType(types: !233)
// CHECK:STDOUT: !235 = distinct !DISubprogram(name: "TestF16", linkageName: "_CTestF16.Main", scope: null, file: !221, line: 5, type: !228, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !246)
// CHECK:STDOUT: !236 = !DILocalVariable(arg: 1, scope: !235, type: !223)
// CHECK:STDOUT: !237 = !DILocalVariable(arg: 2, scope: !235, type: !223)
// CHECK:STDOUT: !244 = !DILocation(line: 5, column: 44, scope: !235)
// CHECK:STDOUT: !245 = !DILocation(line: 5, column: 37, scope: !235)
// CHECK:STDOUT: !246 = !{!236, !237}
// CHECK:STDOUT: !247 = distinct !DISubprogram(name: "TestF32", linkageName: "_CTestF32.Main", scope: null, file: !221, line: 8, type: !230, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !258)
// CHECK:STDOUT: !248 = !DILocalVariable(arg: 1, scope: !247, type: !224)
// CHECK:STDOUT: !249 = !DILocalVariable(arg: 2, scope: !247, type: !224)
// CHECK:STDOUT: !256 = !DILocation(line: 8, column: 44, scope: !247)
// CHECK:STDOUT: !257 = !DILocation(line: 8, column: 37, scope: !247)
// CHECK:STDOUT: !258 = !{!248, !249}
// CHECK:STDOUT: !259 = distinct !DISubprogram(name: "TestF64", linkageName: "_CTestF64.Main", scope: null, file: !221, line: 11, type: !40, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !270)
// CHECK:STDOUT: !260 = !DILocalVariable(arg: 1, scope: !259, type: !36)
// CHECK:STDOUT: !261 = !DILocalVariable(arg: 2, scope: !259, type: !36)
// CHECK:STDOUT: !268 = !DILocation(line: 11, column: 44, scope: !259)
// CHECK:STDOUT: !269 = !DILocation(line: 11, column: 37, scope: !259)
// CHECK:STDOUT: !270 = !{!260, !261}
// CHECK:STDOUT: !271 = distinct !DISubprogram(name: "Mixed", linkageName: "_CMixed.Main", scope: null, file: !221, line: 13, type: !232, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !282)
// CHECK:STDOUT: !272 = !DILocalVariable(arg: 1, scope: !271, type: !224)
// CHECK:STDOUT: !273 = !DILocalVariable(arg: 2, scope: !271, type: !36)
// CHECK:STDOUT: !274 = !DILocalVariable(arg: 3, scope: !271, type: !225)
// CHECK:STDOUT: !281 = !DILocation(line: 14, column: 3, scope: !271)
// CHECK:STDOUT: !282 = !{!272, !273, !274}
// CHECK:STDOUT: !283 = distinct !DISubprogram(name: "TestF128", linkageName: "_CTestF128.Main", scope: null, file: !221, line: 18, type: !234, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !294)
// CHECK:STDOUT: !284 = !DILocalVariable(arg: 1, scope: !283, type: !226)
// CHECK:STDOUT: !285 = !DILocalVariable(arg: 2, scope: !283, type: !226)
// CHECK:STDOUT: !292 = !DILocation(line: 18, column: 48, scope: !283)
// CHECK:STDOUT: !293 = !DILocation(line: 18, column: 41, scope: !283)
// CHECK:STDOUT: !294 = !{!284, !285}
// CHECK:STDOUT:
