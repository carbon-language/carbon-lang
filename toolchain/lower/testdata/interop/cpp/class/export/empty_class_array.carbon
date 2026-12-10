// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/class/export/empty_class_array.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/class/export/empty_class_array.carbon

// --- todo_local.carbon
library "[[@TEST_NAME]]";


import Cpp;


class D {
  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}


inline Cpp '''
// TODO: This should destroy two objects. The loop below stops after one,
// because the address of the element it destroyed equals the address of the
// start of the array. Carbon exports empty classes as having zero size,
// and C++ walks an array by comparing element addresses, and all elements
// of an array of an exported Carbon empty class have the same address, so
// C++ code visits the wrong number of elements.
void F() { Carbon::D a[2]; }
''';


// --- todo_delete.carbon
library "[[@TEST_NAME]]";


import Cpp;


class D {
  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}


inline Cpp '''
// TODO: `delete[]` should destroy every element. It destroys none: the end
// of the array equals its start, so the array is treated as empty. Carbon
// exports empty classes as having zero size, and C++ walks an array by
// comparing element addresses, and all elements of an array of an exported
// Carbon empty class have the same address, so C++ code visits the wrong
// number of elements.
void F(Carbon::D* p) { delete[] p; }
''';

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'todo_local.carbon'
// CHECK:STDOUT: source_filename = "todo_local.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::D" = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1DD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress nounwind uwtable
// CHECK:STDOUT: define dso_local void @_Z1Fv() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %a = alloca [2 x %"class.Carbon::Main::D"], align 1
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %a)
// CHECK:STDOUT:   %array.begin = getelementptr inbounds [2 x %"class.Carbon::Main::D"], ptr %a, i32 0, i32 0
// CHECK:STDOUT:   %0 = getelementptr inbounds %"class.Carbon::Main::D", ptr %array.begin, i64 2
// CHECK:STDOUT:   br label %arraydestroy.body
// CHECK:STDOUT:
// CHECK:STDOUT: arraydestroy.body:                                ; preds = %arraydestroy.body, %entry
// CHECK:STDOUT:   %arraydestroy.elementPast = phi ptr [ %0, %entry ], [ %arraydestroy.element, %arraydestroy.body ]
// CHECK:STDOUT:   %arraydestroy.element = getelementptr inbounds %"class.Carbon::Main::D", ptr %arraydestroy.elementPast, i64 -1
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1DD2Ev(ptr noundef nonnull align 1 %arraydestroy.element) #4
// CHECK:STDOUT:   %arraydestroy.done = icmp eq ptr %arraydestroy.element, %array.begin
// CHECK:STDOUT:   br i1 %arraydestroy.done, label %arraydestroy.done1, label %arraydestroy.body
// CHECK:STDOUT:
// CHECK:STDOUT: arraydestroy.done1:                               ; preds = %arraydestroy.body
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT:   uselistorder ptr %arraydestroy.element, { 1, 2, 0 }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1DD2Ev(ptr noundef nonnull align 1 %this) unnamed_addr #2 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !4
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.D.Main"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.D.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.D.Main"(ptr %self) #3 !dbg !22 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.D.Main:DestroyImpl.Core"(ptr %self), !dbg !24
// CHECK:STDOUT:   ret void, !dbg !24
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { inlinehint likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { alwaysinline nounwind }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!18}
// CHECK:STDOUT: !llvm.module.flags = !{!27, !28, !29, !30, !7, !8}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!33}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !1 = !{!"omnipotent char", !0, i64 0}
// CHECK:STDOUT: !2 = !{!"any pointer", !1, i64 0}
// CHECK:STDOUT: !3 = !{!"p1 _ZTSN6Carbon4Main1DE", !2, i64 0}
// CHECK:STDOUT: !4 = !{!3, !3, i64 0}
// CHECK:STDOUT: !7 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !8 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !17 = !DIFile(filename: "todo_local.carbon", directory: "")
// CHECK:STDOUT: !18 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !17, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !19 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !20 = !{null, !19}
// CHECK:STDOUT: !21 = !DISubroutineType(types: !20)
// CHECK:STDOUT: !22 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.D.Main", scope: null, file: !17, line: 7, type: !21, spFlags: DISPFlagDefinition, unit: !18, retainedNodes: !25)
// CHECK:STDOUT: !23 = !DILocalVariable(arg: 1, scope: !22, type: !19)
// CHECK:STDOUT: !24 = !DILocation(line: 7, column: 1, scope: !22)
// CHECK:STDOUT: !25 = !{!23}
// CHECK:STDOUT: !27 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !28 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !29 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !30 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !31 = !{!"int", !1, i64 0}
// CHECK:STDOUT: !32 = !{!"__libc_errno", !31, i64 0}
// CHECK:STDOUT: !33 = !{!32, !31, i64 0}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'todo_delete.carbon'
// CHECK:STDOUT: source_filename = "todo_delete.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::D.0" = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1DD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress nounwind uwtable
// CHECK:STDOUT: define dso_local void @_Z1FPN6Carbon4Main1DE(ptr noundef %p) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %p.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %p, ptr %p.addr, align 8, !tbaa !4
// CHECK:STDOUT:   %0 = load ptr, ptr %p.addr, align 8, !tbaa !4
// CHECK:STDOUT:   %isnull = icmp eq ptr %0, null
// CHECK:STDOUT:   br i1 %isnull, label %delete.end2, label %delete.notnull
// CHECK:STDOUT:
// CHECK:STDOUT: delete.notnull:                                   ; preds = %entry
// CHECK:STDOUT:   %1 = getelementptr inbounds i8, ptr %0, i64 -8
// CHECK:STDOUT:   %2 = load i64, ptr %1, align 1
// CHECK:STDOUT:   %delete.end = getelementptr inbounds %"class.Carbon::Main::D.0", ptr %0, i64 %2
// CHECK:STDOUT:   %arraydestroy.isempty = icmp eq ptr %0, %delete.end
// CHECK:STDOUT:   br i1 %arraydestroy.isempty, label %arraydestroy.done1, label %arraydestroy.body
// CHECK:STDOUT:
// CHECK:STDOUT: arraydestroy.body:                                ; preds = %arraydestroy.body, %delete.notnull
// CHECK:STDOUT:   %arraydestroy.elementPast = phi ptr [ %delete.end, %delete.notnull ], [ %arraydestroy.element, %arraydestroy.body ]
// CHECK:STDOUT:   %arraydestroy.element = getelementptr inbounds %"class.Carbon::Main::D.0", ptr %arraydestroy.elementPast, i64 -1
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1DD2Ev(ptr noundef nonnull align 1 %arraydestroy.element) #4
// CHECK:STDOUT:   %arraydestroy.done = icmp eq ptr %arraydestroy.element, %0
// CHECK:STDOUT:   br i1 %arraydestroy.done, label %arraydestroy.done1, label %arraydestroy.body
// CHECK:STDOUT:
// CHECK:STDOUT: arraydestroy.done1:                               ; preds = %arraydestroy.body, %delete.notnull
// CHECK:STDOUT:   %3 = mul i64 0, %2
// CHECK:STDOUT:   %4 = add i64 %3, 8
// CHECK:STDOUT:   call void @_ZdaPvm(ptr allocptr noundef %1, i64 noundef %4) #5
// CHECK:STDOUT:   br label %delete.end2
// CHECK:STDOUT:
// CHECK:STDOUT: delete.end2:                                      ; preds = %arraydestroy.done1, %entry
// CHECK:STDOUT:   ret void
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT:   uselistorder ptr %arraydestroy.element, { 1, 2, 0 }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1DD2Ev(ptr noundef nonnull align 1 %this) unnamed_addr #1 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !4
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.D.Main"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nobuiltin nounwind
// CHECK:STDOUT: declare void @_ZdaPvm(ptr allocptr noundef, i64 noundef) #2
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @"_COp.D.Main:DestroyImpl.Core"(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.D.Main"(ptr %self) #3 !dbg !36 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.D.Main:DestroyImpl.Core"(ptr %self), !dbg !38
// CHECK:STDOUT:   ret void, !dbg !38
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { inlinehint likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #2 = { nobuiltin nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { alwaysinline nounwind }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT: attributes #5 = { builtin nounwind allockind("free") "alloc-family"="_Znam" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!35}
// CHECK:STDOUT: !llvm.module.flags = !{!27, !28, !29, !30, !7, !8}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!33}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !1 = !{!"omnipotent char", !0, i64 0}
// CHECK:STDOUT: !2 = !{!"any pointer", !1, i64 0}
// CHECK:STDOUT: !3 = !{!"p1 _ZTSN6Carbon4Main1DE", !2, i64 0}
// CHECK:STDOUT: !4 = !{!3, !3, i64 0}
// CHECK:STDOUT: !7 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !8 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !19 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !20 = !{null, !19}
// CHECK:STDOUT: !21 = !DISubroutineType(types: !20)
// CHECK:STDOUT: !27 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !28 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !29 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !30 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !31 = !{!"int", !1, i64 0}
// CHECK:STDOUT: !32 = !{!"__libc_errno", !31, i64 0}
// CHECK:STDOUT: !33 = !{!32, !31, i64 0}
// CHECK:STDOUT: !34 = !DIFile(filename: "todo_delete.carbon", directory: "")
// CHECK:STDOUT: !35 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !34, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !36 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.D.Main", scope: null, file: !34, line: 7, type: !21, spFlags: DISPFlagDefinition, unit: !35, retainedNodes: !39)
// CHECK:STDOUT: !37 = !DILocalVariable(arg: 1, scope: !36, type: !19)
// CHECK:STDOUT: !38 = !DILocation(line: 7, column: 1, scope: !36)
// CHECK:STDOUT: !39 = !{!37}
// CHECK:STDOUT:
