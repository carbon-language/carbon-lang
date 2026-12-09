// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/struct/reorder_fields.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/struct/reorder_fields.carbon

class C {
  var a: i32;
  var b: i32;
}

base class V {
  virtual fn F(unused self) {}
  var a: i32;
  var b: i32;
}

// Each value must be stored into the field it names, regardless of the order
// in which the fields are written in the literal.
fn InitStruct(n: i32) -> i32 {
  var s: {.a: i32, .b: i32} = {.b = 1, .a = n};
  return s.a;
}

fn InitClass(n: i32) -> i32 {
  var c: C = {.b = 1, .a = n};
  return c.a;
}

fn InitClassWithVptr(n: i32) -> i32 {
  var v: V = {.b = 1, .a = n};
  return v.a;
}

fn ConvertStruct(n: i32) -> i32 {
  var s: {.b: i32, .a: i32} = {.b = 1, .a = n};
  var t: {.a: i32, .b: i32} = s;
  return t.a;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'reorder_fields.carbon'
// CHECK:STDOUT: source_filename = "reorder_fields.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @"_CV.Main.$vtable" = unnamed_addr constant [1 x i32] [i32 trunc (i64 sub (i64 ptrtoint (ptr @_CF.V.Main to i64), i64 ptrtoint (ptr @"_CV.Main.$vtable" to i64)) to i32)]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CF.V.Main(ptr %self) #0 !dbg !28 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !31
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CInitStruct.Main(i32 %n) #0 !dbg !33 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %s.var = alloca { i32, i32 }, align 4, !dbg !38
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var), !dbg !38
// CHECK:STDOUT:   %.loc27_46.2.a = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !40
// CHECK:STDOUT:   store i32 %n, ptr %.loc27_46.2.a, align 4, !dbg !40
// CHECK:STDOUT:   %.loc27_46.5.b = getelementptr inbounds nuw i8, ptr %s.var, i64 4, !dbg !40
// CHECK:STDOUT:   store i32 1, ptr %.loc27_46.5.b, align 4, !dbg !40
// CHECK:STDOUT:   %.loc28_11.1.a = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !42
// CHECK:STDOUT:   %.loc28_11.2 = load i32, ptr %.loc28_11.1.a, align 4, !dbg !42
// CHECK:STDOUT:   ret i32 %.loc28_11.2, !dbg !43
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CInitClass.Main(i32 %n) #0 !dbg !45 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c.var = alloca { i32, i32 }, align 4, !dbg !50
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c.var), !dbg !50
// CHECK:STDOUT:   %.loc32_29.2.a = getelementptr inbounds nuw i8, ptr %c.var, i64 0, !dbg !52
// CHECK:STDOUT:   store i32 %n, ptr %.loc32_29.2.a, align 4, !dbg !52
// CHECK:STDOUT:   %.loc32_29.5.b = getelementptr inbounds nuw i8, ptr %c.var, i64 4, !dbg !52
// CHECK:STDOUT:   store i32 1, ptr %.loc32_29.5.b, align 4, !dbg !52
// CHECK:STDOUT:   %.loc33_11.1.a = getelementptr inbounds nuw i8, ptr %c.var, i64 0, !dbg !54
// CHECK:STDOUT:   %.loc33_11.2 = load i32, ptr %.loc33_11.1.a, align 4, !dbg !54
// CHECK:STDOUT:   ret i32 %.loc33_11.2, !dbg !55
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CInitClassWithVptr.Main(i32 %n) #0 !dbg !57 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %v.var = alloca { ptr, i32, i32 }, align 8, !dbg !62
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %v.var), !dbg !62
// CHECK:STDOUT:   %.loc37_29.2.vptr = getelementptr inbounds nuw i8, ptr %v.var, i64 0, !dbg !64
// CHECK:STDOUT:   %.loc37_29.4.a = getelementptr inbounds nuw i8, ptr %v.var, i64 8, !dbg !64
// CHECK:STDOUT:   store i32 %n, ptr %.loc37_29.4.a, align 4, !dbg !64
// CHECK:STDOUT:   %.loc37_29.7.b = getelementptr inbounds nuw i8, ptr %v.var, i64 12, !dbg !64
// CHECK:STDOUT:   store ptr @"_CV.Main.$vtable", ptr %.loc37_29.2.vptr, align 8, !dbg !64
// CHECK:STDOUT:   store i32 1, ptr %.loc37_29.7.b, align 4, !dbg !64
// CHECK:STDOUT:   %.loc38_11.1.a = getelementptr inbounds nuw i8, ptr %v.var, i64 8, !dbg !66
// CHECK:STDOUT:   %.loc38_11.2 = load i32, ptr %.loc38_11.1.a, align 4, !dbg !66
// CHECK:STDOUT:   ret i32 %.loc38_11.2, !dbg !67
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CConvertStruct.Main(i32 %n) #0 !dbg !69 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %s.var = alloca { i32, i32 }, align 4, !dbg !74
// CHECK:STDOUT:   %t.var = alloca { i32, i32 }, align 4, !dbg !78
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var), !dbg !74
// CHECK:STDOUT:   %.loc42_46.3.b = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !76
// CHECK:STDOUT:   %.loc42_46.5.a = getelementptr inbounds nuw i8, ptr %s.var, i64 4, !dbg !76
// CHECK:STDOUT:   store i32 %n, ptr %.loc42_46.5.a, align 4, !dbg !76
// CHECK:STDOUT:   store i32 1, ptr %.loc42_46.3.b, align 4, !dbg !76
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %t.var), !dbg !78
// CHECK:STDOUT:   %.loc43_31.1.a = getelementptr inbounds nuw i8, ptr %s.var, i64 4, !dbg !79
// CHECK:STDOUT:   %.loc43_31.2 = load i32, ptr %.loc43_31.1.a, align 4, !dbg !79
// CHECK:STDOUT:   %.loc43_31.3.a = getelementptr inbounds nuw i8, ptr %t.var, i64 0, !dbg !79
// CHECK:STDOUT:   store i32 %.loc43_31.2, ptr %.loc43_31.3.a, align 4, !dbg !79
// CHECK:STDOUT:   %.loc43_31.5.b = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !79
// CHECK:STDOUT:   %.loc43_31.6 = load i32, ptr %.loc43_31.5.b, align 4, !dbg !79
// CHECK:STDOUT:   %.loc43_31.7.b = getelementptr inbounds nuw i8, ptr %t.var, i64 4, !dbg !79
// CHECK:STDOUT:   store i32 %.loc43_31.6, ptr %.loc43_31.7.b, align 4, !dbg !79
// CHECK:STDOUT:   %.loc44_11.1.a = getelementptr inbounds nuw i8, ptr %t.var, i64 0, !dbg !81
// CHECK:STDOUT:   %.loc44_11.2 = load i32, ptr %.loc44_11.1.a, align 4, !dbg !81
// CHECK:STDOUT:   ret i32 %.loc44_11.2, !dbg !82
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 4, 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!21}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !20 = !DIFile(filename: "reorder_fields.carbon", directory: "")
// CHECK:STDOUT: !21 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !20, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !22 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !24 = !{null, !23}
// CHECK:STDOUT: !25 = !DISubroutineType(types: !24)
// CHECK:STDOUT: !26 = !{!22, !22}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "F", linkageName: "_CF.V.Main", scope: null, file: !20, line: 19, type: !25, spFlags: DISPFlagDefinition, unit: !21, retainedNodes: !32)
// CHECK:STDOUT: !29 = !DILocalVariable(arg: 1, scope: !28, type: !23)
// CHECK:STDOUT: !31 = !DILocation(line: 19, column: 3, scope: !28)
// CHECK:STDOUT: !32 = !{!29}
// CHECK:STDOUT: !33 = distinct !DISubprogram(name: "InitStruct", linkageName: "_CInitStruct.Main", scope: null, file: !20, line: 26, type: !27, spFlags: DISPFlagDefinition, unit: !21, retainedNodes: !44)
// CHECK:STDOUT: !34 = !DILocalVariable(arg: 1, scope: !33, type: !22)
// CHECK:STDOUT: !38 = !DILocation(line: 27, column: 3, scope: !33)
// CHECK:STDOUT: !40 = !DILocation(line: 27, column: 31, scope: !33)
// CHECK:STDOUT: !42 = !DILocation(line: 28, column: 10, scope: !33)
// CHECK:STDOUT: !43 = !DILocation(line: 28, column: 3, scope: !33)
// CHECK:STDOUT: !44 = !{!34}
// CHECK:STDOUT: !45 = distinct !DISubprogram(name: "InitClass", linkageName: "_CInitClass.Main", scope: null, file: !20, line: 31, type: !27, spFlags: DISPFlagDefinition, unit: !21, retainedNodes: !56)
// CHECK:STDOUT: !46 = !DILocalVariable(arg: 1, scope: !45, type: !22)
// CHECK:STDOUT: !50 = !DILocation(line: 32, column: 3, scope: !45)
// CHECK:STDOUT: !52 = !DILocation(line: 32, column: 14, scope: !45)
// CHECK:STDOUT: !54 = !DILocation(line: 33, column: 10, scope: !45)
// CHECK:STDOUT: !55 = !DILocation(line: 33, column: 3, scope: !45)
// CHECK:STDOUT: !56 = !{!46}
// CHECK:STDOUT: !57 = distinct !DISubprogram(name: "InitClassWithVptr", linkageName: "_CInitClassWithVptr.Main", scope: null, file: !20, line: 36, type: !27, spFlags: DISPFlagDefinition, unit: !21, retainedNodes: !68)
// CHECK:STDOUT: !58 = !DILocalVariable(arg: 1, scope: !57, type: !22)
// CHECK:STDOUT: !62 = !DILocation(line: 37, column: 3, scope: !57)
// CHECK:STDOUT: !64 = !DILocation(line: 37, column: 14, scope: !57)
// CHECK:STDOUT: !66 = !DILocation(line: 38, column: 10, scope: !57)
// CHECK:STDOUT: !67 = !DILocation(line: 38, column: 3, scope: !57)
// CHECK:STDOUT: !68 = !{!58}
// CHECK:STDOUT: !69 = distinct !DISubprogram(name: "ConvertStruct", linkageName: "_CConvertStruct.Main", scope: null, file: !20, line: 41, type: !27, spFlags: DISPFlagDefinition, unit: !21, retainedNodes: !83)
// CHECK:STDOUT: !70 = !DILocalVariable(arg: 1, scope: !69, type: !22)
// CHECK:STDOUT: !74 = !DILocation(line: 42, column: 3, scope: !69)
// CHECK:STDOUT: !76 = !DILocation(line: 42, column: 31, scope: !69)
// CHECK:STDOUT: !78 = !DILocation(line: 43, column: 3, scope: !69)
// CHECK:STDOUT: !79 = !DILocation(line: 43, column: 31, scope: !69)
// CHECK:STDOUT: !81 = !DILocation(line: 44, column: 10, scope: !69)
// CHECK:STDOUT: !82 = !DILocation(line: 44, column: 3, scope: !69)
// CHECK:STDOUT: !83 = !{!70}
// CHECK:STDOUT:
