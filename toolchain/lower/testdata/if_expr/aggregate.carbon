// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/if_expr/aggregate.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/if_expr/aggregate.carbon

fn Select(b: bool, x: (i32, i32), y: (i32, i32)) -> i32 {
  return (if b then x else y).1;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'aggregate.carbon'
// CHECK:STDOUT: source_filename = "aggregate.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSelect.Main(i1 %b, ptr %x, ptr %y) #0 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   br i1 %b, label %if.expr.then, label %if.expr.else, !dbg !50
// CHECK:STDOUT:
// CHECK:STDOUT: if.expr.then:                                     ; preds = %entry
// CHECK:STDOUT:   br label %if.expr.result, !dbg !50
// CHECK:STDOUT:
// CHECK:STDOUT: if.expr.else:                                     ; preds = %entry
// CHECK:STDOUT:   br label %if.expr.result, !dbg !50
// CHECK:STDOUT:
// CHECK:STDOUT: if.expr.result:                                   ; preds = %if.expr.else, %if.expr.then
// CHECK:STDOUT:   %0 = phi ptr [ %x, %if.expr.then ], [ %y, %if.expr.else ]
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %0, i64 4, !dbg !53
// CHECK:STDOUT:   %tuple.elem1.tuple.elem.load = load i32, ptr %tuple.elem1.tuple.elem, align 4, !dbg !53
// CHECK:STDOUT:   ret i32 %tuple.elem1.tuple.elem.load, !dbg !54
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!36}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !35 = !DIFile(filename: "aggregate.carbon", directory: "")
// CHECK:STDOUT: !36 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !35, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !37 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !38 = !{!6, !37, !37, !37}
// CHECK:STDOUT: !39 = !DISubroutineType(types: !38)
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "Select", linkageName: "_CSelect.Main", scope: null, file: !35, line: 13, type: !39, spFlags: DISPFlagDefinition, unit: !36, retainedNodes: !55)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 1, scope: !40, type: !37)
// CHECK:STDOUT: !42 = !DILocalVariable(arg: 2, scope: !40, type: !37)
// CHECK:STDOUT: !43 = !DILocalVariable(arg: 3, scope: !40, type: !37)
// CHECK:STDOUT: !50 = !DILocation(line: 14, column: 11, scope: !40)
// CHECK:STDOUT: !53 = !DILocation(line: 14, column: 10, scope: !40)
// CHECK:STDOUT: !54 = !DILocation(line: 14, column: 3, scope: !40)
// CHECK:STDOUT: !55 = !{!41, !42, !43}
// CHECK:STDOUT:
