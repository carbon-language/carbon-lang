// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/class/constant_aggregate.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/class/constant_aggregate.carbon
// In-place copies of constants store the nested class inline.
class Element {
  var value: i32;
}

fn TupleValues() -> (i32, i32) {
  var t: (Element, i32) = ({.value = 3} as Element, 4);
  return (t.0.value, t.1);
}

fn StructValues() -> (i32, i32) {
  var s: {.scalar: i32, .item: Element} = {
      .scalar = 5, .item = {.value = 6} as Element};
  return (s.item.value, s.scalar);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'constant_aggregate.carbon'
// CHECK:STDOUT: source_filename = "constant_aggregate.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @tuple.344.loc18_3 = internal constant { { i32 }, i32 } { { i32 } { i32 3 }, i32 4 }
// CHECK:STDOUT: @struct.4a9.loc23_3 = internal constant { i32, { i32 } } { i32 5, { i32 } { i32 6 } }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTupleValues.Main(ptr sret({ i32, i32 }) %return) #0 !dbg !24 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %t.var = alloca { { i32 }, i32 }, align 4, !dbg !27
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %t.var), !dbg !27
// CHECK:STDOUT:   %tuple.elem0.loc18.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 0, !dbg !28
// CHECK:STDOUT:   %.loc18_39.3.value = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc18.tuple.elem, i64 0, !dbg !29
// CHECK:STDOUT:   %tuple.elem1.loc18.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 4, !dbg !28
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %t.var, ptr align 4 @tuple.344.loc18_3, i64 8, i1 false), !dbg !27
// CHECK:STDOUT:   %tuple.elem0.loc19_12.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 0, !dbg !31
// CHECK:STDOUT:   %.loc19_14.1.value = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc19_12.tuple.elem, i64 0, !dbg !31
// CHECK:STDOUT:   %tuple.elem1.loc19_23.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 4, !dbg !32
// CHECK:STDOUT:   %.loc19_14.2 = load i32, ptr %.loc19_14.1.value, align 4, !dbg !31
// CHECK:STDOUT:   %tuple.elem0.loc19_25.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !33
// CHECK:STDOUT:   store i32 %.loc19_14.2, ptr %tuple.elem0.loc19_25.tuple.elem, align 4, !dbg !33
// CHECK:STDOUT:   %.loc19_23 = load i32, ptr %tuple.elem1.loc19_23.tuple.elem, align 4, !dbg !32
// CHECK:STDOUT:   %tuple.elem1.loc19_25.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !33
// CHECK:STDOUT:   store i32 %.loc19_23, ptr %tuple.elem1.loc19_25.tuple.elem, align 4, !dbg !33
// CHECK:STDOUT:   ret void, !dbg !34
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CStructValues.Main(ptr sret({ i32, i32 }) %return) #0 !dbg !35 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %s.var = alloca { i32, { i32 } }, align 4, !dbg !38
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var), !dbg !38
// CHECK:STDOUT:   %.loc24_51.1.item = getelementptr inbounds nuw i8, ptr %s.var, i64 4, !dbg !39
// CHECK:STDOUT:   %.loc24_39.3.value = getelementptr inbounds nuw i8, ptr %.loc24_51.1.item, i64 0, !dbg !40
// CHECK:STDOUT:   %.loc24_51.4.scalar = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !39
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %s.var, ptr align 4 @struct.4a9.loc23_3, i64 8, i1 false), !dbg !38
// CHECK:STDOUT:   %.loc25_12.item = getelementptr inbounds nuw i8, ptr %s.var, i64 4, !dbg !42
// CHECK:STDOUT:   %.loc25_17.1.value = getelementptr inbounds nuw i8, ptr %.loc25_12.item, i64 0, !dbg !42
// CHECK:STDOUT:   %.loc25_26.1.scalar = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !43
// CHECK:STDOUT:   %.loc25_17.2 = load i32, ptr %.loc25_17.1.value, align 4, !dbg !42
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !44
// CHECK:STDOUT:   store i32 %.loc25_17.2, ptr %tuple.elem0.tuple.elem, align 4, !dbg !44
// CHECK:STDOUT:   %.loc25_26.2 = load i32, ptr %.loc25_26.1.scalar, align 4, !dbg !43
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !44
// CHECK:STDOUT:   store i32 %.loc25_26.2, ptr %tuple.elem1.tuple.elem, align 4, !dbg !44
// CHECK:STDOUT:   ret void, !dbg !45
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!19}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "constant_aggregate.carbon", directory: "")
// CHECK:STDOUT: !19 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !18, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !21 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !22 = !{!21}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !24 = distinct !DISubprogram(name: "TupleValues", linkageName: "_CTupleValues.Main", scope: null, file: !18, line: 17, type: !23, spFlags: DISPFlagDefinition, unit: !19)
// CHECK:STDOUT: !27 = !DILocation(line: 18, column: 3, scope: !24)
// CHECK:STDOUT: !28 = !DILocation(line: 18, column: 27, scope: !24)
// CHECK:STDOUT: !29 = !DILocation(line: 18, column: 28, scope: !24)
// CHECK:STDOUT: !31 = !DILocation(line: 19, column: 11, scope: !24)
// CHECK:STDOUT: !32 = !DILocation(line: 19, column: 22, scope: !24)
// CHECK:STDOUT: !33 = !DILocation(line: 19, column: 10, scope: !24)
// CHECK:STDOUT: !34 = !DILocation(line: 19, column: 3, scope: !24)
// CHECK:STDOUT: !35 = distinct !DISubprogram(name: "StructValues", linkageName: "_CStructValues.Main", scope: null, file: !18, line: 22, type: !23, spFlags: DISPFlagDefinition, unit: !19)
// CHECK:STDOUT: !38 = !DILocation(line: 23, column: 3, scope: !35)
// CHECK:STDOUT: !39 = !DILocation(line: 23, column: 43, scope: !35)
// CHECK:STDOUT: !40 = !DILocation(line: 24, column: 28, scope: !35)
// CHECK:STDOUT: !42 = !DILocation(line: 25, column: 11, scope: !35)
// CHECK:STDOUT: !43 = !DILocation(line: 25, column: 25, scope: !35)
// CHECK:STDOUT: !44 = !DILocation(line: 25, column: 10, scope: !35)
// CHECK:STDOUT: !45 = !DILocation(line: 25, column: 3, scope: !35)
// CHECK:STDOUT:
