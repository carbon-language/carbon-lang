// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/call/constant_aggregate_param.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/call/constant_aggregate_param.carbon

class Item {
  var n: i32;
}

fn TupleFields(t: (Item, i32)) -> (i32, i32) {
  return (t.0.n, t.1);
}

fn StructFields(s: {.item: Item, .marker: i32}) -> (i32, i32) {
  return (s.item.n, s.marker);
}

fn SingleTupleField(t: (Item,)) -> i32 {
  return t.0.n;
}

fn SingleStructField(s: {.item: Item}) -> i32 {
  return s.item.n;
}

let Global: {.item: Item, .marker: i32} =
    {.item = {.n = 8} as Item, .marker = 9};

fn Main() {
  var unused stored: (Item, i32) = ({.n = 3} as Item, 7);
  TupleFields(({.n = 3} as Item, 7));
  let by_value: {.item: Item, .marker: i32} =
      {.item = {.n = 4} as Item, .marker = 9};
  StructFields(by_value);
  StructFields(Global);
  var unused single: (Item,) = ({.n = 5} as Item,);
  SingleTupleField(({.n = 5} as Item,));
  SingleStructField({.item = {.n = 6} as Item});
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'constant_aggregate_param.carbon'
// CHECK:STDOUT: source_filename = "constant_aggregate_param.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Item.val.7fc = internal constant { i32 } { i32 8 }
// CHECK:STDOUT: @Item.val.d90 = internal constant { i32 } { i32 3 }
// CHECK:STDOUT: @Item.val.b59 = internal constant { i32 } { i32 4 }
// CHECK:STDOUT: @Item.val.655 = internal constant { i32 } { i32 5 }
// CHECK:STDOUT: @Item.val.cec = internal constant { i32 } { i32 6 }
// CHECK:STDOUT: @_CGlobal.Main = constant <{ ptr, i32 }> <{ ptr @Item.val.7fc.Global, i32 9 }>, align 8
// CHECK:STDOUT: @Item.val.7fc.Global = internal constant { i32 } { i32 8 }
// CHECK:STDOUT: @tuple.006.loc37_3 = internal constant { { i32 }, i32 } { { i32 } { i32 3 }, i32 7 }
// CHECK:STDOUT: @Item.val.d90.loc38_35.4 = internal constant { i32 } { i32 3 }
// CHECK:STDOUT: @tuple.006.loc38_35.4 = internal constant <{ ptr, i32 }> <{ ptr @Item.val.d90.loc38_35.4, i32 7 }>, align 8
// CHECK:STDOUT: @Item.val.b59.loc40_45.4 = internal constant { i32 } { i32 4 }
// CHECK:STDOUT: @struct.dee.loc40_45.4 = internal constant <{ ptr, i32 }> <{ ptr @Item.val.b59.loc40_45.4, i32 9 }>, align 8
// CHECK:STDOUT: @Item.val.655.loc44_38.2 = internal constant { i32 } { i32 5 }
// CHECK:STDOUT: @Item.val.cec.loc45_46.2 = internal constant { i32 } { i32 6 }
// CHECK:STDOUT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @_C__global_init.Main, ptr null }]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTupleFields.Main(ptr sret({ i32, i32 }) %return, ptr %t) #0 !dbg !28 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %tuple.elem0.loc18_12.tuple.elem = getelementptr inbounds nuw i8, ptr %t, i64 0, !dbg !33
// CHECK:STDOUT:   %tuple.elem0.loc18_12.tuple.elem.load = load ptr, ptr %tuple.elem0.loc18_12.tuple.elem, align 8, !dbg !33
// CHECK:STDOUT:   %.loc18_14.1.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc18_12.tuple.elem.load, i64 0, !dbg !33
// CHECK:STDOUT:   %.loc18_14.2 = load i32, ptr %.loc18_14.1.n, align 4, !dbg !33
// CHECK:STDOUT:   %tuple.elem1.loc18_19.tuple.elem = getelementptr inbounds nuw i8, ptr %t, i64 8, !dbg !34
// CHECK:STDOUT:   %tuple.elem1.loc18_19.tuple.elem.load = load i32, ptr %tuple.elem1.loc18_19.tuple.elem, align 4, !dbg !34
// CHECK:STDOUT:   %tuple.elem0.loc18_21.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !35
// CHECK:STDOUT:   store i32 %.loc18_14.2, ptr %tuple.elem0.loc18_21.tuple.elem, align 4, !dbg !35
// CHECK:STDOUT:   %tuple.elem1.loc18_21.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !35
// CHECK:STDOUT:   store i32 %tuple.elem1.loc18_19.tuple.elem.load, ptr %tuple.elem1.loc18_21.tuple.elem, align 4, !dbg !35
// CHECK:STDOUT:   ret void, !dbg !36
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CStructFields.Main(ptr sret({ i32, i32 }) %return, ptr %s) #0 !dbg !38 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc22_12.item = getelementptr inbounds nuw i8, ptr %s, i64 0, !dbg !43
// CHECK:STDOUT:   %.loc22_12.item.load = load ptr, ptr %.loc22_12.item, align 8, !dbg !43
// CHECK:STDOUT:   %.loc22_17.1.n = getelementptr inbounds nuw i8, ptr %.loc22_12.item.load, i64 0, !dbg !43
// CHECK:STDOUT:   %.loc22_17.2 = load i32, ptr %.loc22_17.1.n, align 4, !dbg !43
// CHECK:STDOUT:   %.loc22_22.marker = getelementptr inbounds nuw i8, ptr %s, i64 8, !dbg !44
// CHECK:STDOUT:   %.loc22_22.marker.load = load i32, ptr %.loc22_22.marker, align 4, !dbg !44
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !45
// CHECK:STDOUT:   store i32 %.loc22_17.2, ptr %tuple.elem0.tuple.elem, align 4, !dbg !45
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !45
// CHECK:STDOUT:   store i32 %.loc22_22.marker.load, ptr %tuple.elem1.tuple.elem, align 4, !dbg !45
// CHECK:STDOUT:   ret void, !dbg !46
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSingleTupleField.Main({ ptr } %t) #0 !dbg !48 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = extractvalue { ptr } %t, 0, !dbg !53
// CHECK:STDOUT:   %.loc26_13.1.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.tuple.elem, i64 0, !dbg !53
// CHECK:STDOUT:   %.loc26_13.2 = load i32, ptr %.loc26_13.1.n, align 4, !dbg !53
// CHECK:STDOUT:   ret i32 %.loc26_13.2, !dbg !54
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSingleStructField.Main({ ptr } %s) #0 !dbg !56 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc30_11.item = extractvalue { ptr } %s, 0, !dbg !61
// CHECK:STDOUT:   %.loc30_16.1.n = getelementptr inbounds nuw i8, ptr %.loc30_11.item, i64 0, !dbg !61
// CHECK:STDOUT:   %.loc30_16.2 = load i32, ptr %.loc30_16.1.n, align 4, !dbg !61
// CHECK:STDOUT:   ret i32 %.loc30_16.2, !dbg !62
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMain.Main() #0 !dbg !64 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %stored.var = alloca { { i32 }, i32 }, align 4, !dbg !65
// CHECK:STDOUT:   %.loc38_23.3.temp = alloca { i32 }, align 4, !dbg !69
// CHECK:STDOUT:   %.loc38_36.1.temp = alloca { i32, i32 }, align 4, !dbg !70
// CHECK:STDOUT:   %.loc40_23.3.temp = alloca { i32 }, align 4, !dbg !71
// CHECK:STDOUT:   %.loc41_24.1.temp = alloca { i32, i32 }, align 4, !dbg !75
// CHECK:STDOUT:   %.loc42_22.1.temp = alloca { i32, i32 }, align 4, !dbg !77
// CHECK:STDOUT:   %single.var = alloca { { i32 } }, align 4, !dbg !78
// CHECK:STDOUT:   %.loc44_28.3.temp = alloca { i32 }, align 4, !dbg !82
// CHECK:STDOUT:   %.loc45_37.3.temp = alloca { i32 }, align 4, !dbg !84
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %stored.var), !dbg !65
// CHECK:STDOUT:   %tuple.elem0.loc37.tuple.elem = getelementptr inbounds nuw i8, ptr %stored.var, i64 0, !dbg !66
// CHECK:STDOUT:   %.loc37_44.3.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc37.tuple.elem, i64 0, !dbg !67
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %stored.var, i64 4, !dbg !66
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %stored.var, ptr align 4 @tuple.006.loc37_3, i64 8, i1 false), !dbg !65
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc38_23.3.temp), !dbg !69
// CHECK:STDOUT:   %.loc38_23.4.n = getelementptr inbounds nuw i8, ptr %.loc38_23.3.temp, i64 0, !dbg !69
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc38_36.1.temp), !dbg !70
// CHECK:STDOUT:   call void @_CTupleFields.Main(ptr %.loc38_36.1.temp, ptr @tuple.006.loc38_35.4), !dbg !70
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc40_23.3.temp), !dbg !71
// CHECK:STDOUT:   %.loc40_23.4.n = getelementptr inbounds nuw i8, ptr %.loc40_23.3.temp, i64 0, !dbg !71
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc41_24.1.temp), !dbg !75
// CHECK:STDOUT:   call void @_CStructFields.Main(ptr %.loc41_24.1.temp, ptr @struct.dee.loc40_45.4), !dbg !75
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc42_22.1.temp), !dbg !77
// CHECK:STDOUT:   call void @_CStructFields.Main(ptr %.loc42_22.1.temp, ptr @_CGlobal.Main), !dbg !77
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %single.var), !dbg !78
// CHECK:STDOUT:   %tuple.elem0.loc43.tuple.elem = getelementptr inbounds nuw i8, ptr %single.var, i64 0, !dbg !79
// CHECK:STDOUT:   %.loc43_40.3.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc43.tuple.elem, i64 0, !dbg !80
// CHECK:STDOUT:   store { { i32 } } { { i32 } { i32 5 } }, ptr %single.var, align 4, !dbg !78
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc44_28.3.temp), !dbg !82
// CHECK:STDOUT:   %.loc44_28.4.n = getelementptr inbounds nuw i8, ptr %.loc44_28.3.temp, i64 0, !dbg !82
// CHECK:STDOUT:   %SingleTupleField.call = call i32 @_CSingleTupleField.Main({ ptr } { ptr @Item.val.655.loc44_38.2 }), !dbg !83
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc45_37.3.temp), !dbg !84
// CHECK:STDOUT:   %.loc45_37.4.n = getelementptr inbounds nuw i8, ptr %.loc45_37.3.temp, i64 0, !dbg !84
// CHECK:STDOUT:   %SingleStructField.call = call i32 @_CSingleStructField.Main({ ptr } { ptr @Item.val.cec.loc45_46.2 }), !dbg !85
// CHECK:STDOUT:   ret void, !dbg !86
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define internal void @_C__global_init.Main() #0 !dbg !87 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc34_21.3.temp = alloca { i32 }, align 4, !dbg !88
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc34_21.3.temp), !dbg !88
// CHECK:STDOUT:   %.loc34_21.4.n = getelementptr inbounds nuw i8, ptr %.loc34_21.3.temp, i64 0, !dbg !88
// CHECK:STDOUT:   ret void, !dbg !89
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder { i32 } { i32 3 }, { 0, 2, 1 }
// CHECK:STDOUT: uselistorder { i32 } { i32 5 }, { 2, 0, 1 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 9, 8, 7, 6, 5, 4, 3, 2, 1 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!19}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "constant_aggregate_param.carbon", directory: "")
// CHECK:STDOUT: !19 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !18, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !20 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !21 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !22 = !{!21, !21}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !24 = !{!20, !21}
// CHECK:STDOUT: !25 = !DISubroutineType(types: !24)
// CHECK:STDOUT: !26 = !{null}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "TupleFields", linkageName: "_CTupleFields.Main", scope: null, file: !18, line: 17, type: !23, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !37)
// CHECK:STDOUT: !29 = !DILocalVariable(arg: 1, scope: !28, type: !21)
// CHECK:STDOUT: !33 = !DILocation(line: 18, column: 11, scope: !28)
// CHECK:STDOUT: !34 = !DILocation(line: 18, column: 18, scope: !28)
// CHECK:STDOUT: !35 = !DILocation(line: 18, column: 10, scope: !28)
// CHECK:STDOUT: !36 = !DILocation(line: 18, column: 3, scope: !28)
// CHECK:STDOUT: !37 = !{!29}
// CHECK:STDOUT: !38 = distinct !DISubprogram(name: "StructFields", linkageName: "_CStructFields.Main", scope: null, file: !18, line: 21, type: !23, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !47)
// CHECK:STDOUT: !39 = !DILocalVariable(arg: 1, scope: !38, type: !21)
// CHECK:STDOUT: !43 = !DILocation(line: 22, column: 11, scope: !38)
// CHECK:STDOUT: !44 = !DILocation(line: 22, column: 21, scope: !38)
// CHECK:STDOUT: !45 = !DILocation(line: 22, column: 10, scope: !38)
// CHECK:STDOUT: !46 = !DILocation(line: 22, column: 3, scope: !38)
// CHECK:STDOUT: !47 = !{!39}
// CHECK:STDOUT: !48 = distinct !DISubprogram(name: "SingleTupleField", linkageName: "_CSingleTupleField.Main", scope: null, file: !18, line: 25, type: !25, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !55)
// CHECK:STDOUT: !49 = !DILocalVariable(arg: 1, scope: !48, type: !21)
// CHECK:STDOUT: !53 = !DILocation(line: 26, column: 10, scope: !48)
// CHECK:STDOUT: !54 = !DILocation(line: 26, column: 3, scope: !48)
// CHECK:STDOUT: !55 = !{!49}
// CHECK:STDOUT: !56 = distinct !DISubprogram(name: "SingleStructField", linkageName: "_CSingleStructField.Main", scope: null, file: !18, line: 29, type: !25, spFlags: DISPFlagDefinition, unit: !19, retainedNodes: !63)
// CHECK:STDOUT: !57 = !DILocalVariable(arg: 1, scope: !56, type: !21)
// CHECK:STDOUT: !61 = !DILocation(line: 30, column: 10, scope: !56)
// CHECK:STDOUT: !62 = !DILocation(line: 30, column: 3, scope: !56)
// CHECK:STDOUT: !63 = !{!57}
// CHECK:STDOUT: !64 = distinct !DISubprogram(name: "Main", linkageName: "_CMain.Main", scope: null, file: !18, line: 36, type: !27, spFlags: DISPFlagDefinition, unit: !19)
// CHECK:STDOUT: !65 = !DILocation(line: 37, column: 3, scope: !64)
// CHECK:STDOUT: !66 = !DILocation(line: 37, column: 36, scope: !64)
// CHECK:STDOUT: !67 = !DILocation(line: 37, column: 37, scope: !64)
// CHECK:STDOUT: !69 = !DILocation(line: 38, column: 16, scope: !64)
// CHECK:STDOUT: !70 = !DILocation(line: 38, column: 3, scope: !64)
// CHECK:STDOUT: !71 = !DILocation(line: 40, column: 16, scope: !64)
// CHECK:STDOUT: !75 = !DILocation(line: 41, column: 3, scope: !64)
// CHECK:STDOUT: !77 = !DILocation(line: 42, column: 3, scope: !64)
// CHECK:STDOUT: !78 = !DILocation(line: 43, column: 3, scope: !64)
// CHECK:STDOUT: !79 = !DILocation(line: 43, column: 32, scope: !64)
// CHECK:STDOUT: !80 = !DILocation(line: 43, column: 33, scope: !64)
// CHECK:STDOUT: !82 = !DILocation(line: 44, column: 21, scope: !64)
// CHECK:STDOUT: !83 = !DILocation(line: 44, column: 3, scope: !64)
// CHECK:STDOUT: !84 = !DILocation(line: 45, column: 30, scope: !64)
// CHECK:STDOUT: !85 = !DILocation(line: 45, column: 3, scope: !64)
// CHECK:STDOUT: !86 = !DILocation(line: 36, column: 1, scope: !64)
// CHECK:STDOUT: !87 = distinct !DISubprogram(name: "__global_init", linkageName: "_C__global_init.Main", scope: null, file: !18, type: !27, spFlags: DISPFlagDefinition, unit: !19)
// CHECK:STDOUT: !88 = !DILocation(line: 34, column: 14, scope: !87)
// CHECK:STDOUT: !89 = !DILocation(line: 0, scope: !87)
// CHECK:STDOUT:
