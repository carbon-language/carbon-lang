// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/function/export/generic_class_constructor.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/function/export/generic_class_constructor.carbon

import Cpp;

class A {}
class B {}

class C(T: type) {
  fn C(p: T*) -> Self {
    return {.p = p};
  }
  var p: T*;
}

inline Cpp '''
void F() {
  Carbon::A a;
  Carbon::C<Carbon::A> ca(&a);
  Carbon::B b;
  Carbon::C<Carbon::B> cb(&b);
}
''';

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'generic_class_constructor.carbon'
// CHECK:STDOUT: source_filename = "generic_class_constructor.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::A" = type {}
// CHECK:STDOUT: %"class.Carbon::Main::C" = type { ptr }
// CHECK:STDOUT: %"class.Carbon::Main::B" = type {}
// CHECK:STDOUT: %"class.Carbon::Main::C.0" = type { ptr }
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1BD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1AD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress uwtable
// CHECK:STDOUT: define dso_local void @_Z1Fv() #0 personality ptr @__gxx_personality_v0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %a = alloca %"class.Carbon::Main::A", align 1
// CHECK:STDOUT:   %ca = alloca %"class.Carbon::Main::C", align 8
// CHECK:STDOUT:   %exn.slot = alloca ptr, align 8
// CHECK:STDOUT:   %ehselector.slot = alloca i32, align 4
// CHECK:STDOUT:   %b = alloca %"class.Carbon::Main::B", align 1
// CHECK:STDOUT:   %cb = alloca %"class.Carbon::Main::C.0", align 8
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %a)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ca)
// CHECK:STDOUT:   invoke void @_ZN6Carbon4Main1CINS0_1AEEC2EPS2_(ptr noundef nonnull align 8 dereferenceable(8) %ca, ptr noundef %a)
// CHECK:STDOUT:           to label %invoke.cont unwind label %lpad
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont:                                      ; preds = %entry
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %cb)
// CHECK:STDOUT:   invoke void @_ZN6Carbon4Main1CINS0_1BEEC2EPS2_(ptr noundef nonnull align 8 dereferenceable(8) %cb, ptr noundef %b)
// CHECK:STDOUT:           to label %invoke.cont2 unwind label %lpad1
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont2:                                     ; preds = %invoke.cont
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %cb)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 1 %b) #6
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %b)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ca)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 1 %a) #6
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT:
// CHECK:STDOUT: lpad:                                             ; preds = %entry
// CHECK:STDOUT:   %0 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %1 = extractvalue { ptr, i32 } %0, 0
// CHECK:STDOUT:   store ptr %1, ptr %exn.slot, align 8
// CHECK:STDOUT:   %2 = extractvalue { ptr, i32 } %0, 1
// CHECK:STDOUT:   store i32 %2, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   br label %ehcleanup
// CHECK:STDOUT:
// CHECK:STDOUT: lpad1:                                            ; preds = %invoke.cont
// CHECK:STDOUT:   %3 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %4 = extractvalue { ptr, i32 } %3, 0
// CHECK:STDOUT:   store ptr %4, ptr %exn.slot, align 8
// CHECK:STDOUT:   %5 = extractvalue { ptr, i32 } %3, 1
// CHECK:STDOUT:   store i32 %5, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %cb)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 1 %b) #6
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %b)
// CHECK:STDOUT:   br label %ehcleanup
// CHECK:STDOUT:
// CHECK:STDOUT: ehcleanup:                                        ; preds = %lpad1, %lpad
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ca)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 1 %a) #6
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   br label %eh.resume
// CHECK:STDOUT:
// CHECK:STDOUT: eh.resume:                                        ; preds = %ehcleanup
// CHECK:STDOUT:   %exn = load ptr, ptr %exn.slot, align 8
// CHECK:STDOUT:   %sel = load i32, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   %lpad.val = insertvalue { ptr, i32 } poison, ptr %exn, 0
// CHECK:STDOUT:   %lpad.val5 = insertvalue { ptr, i32 } %lpad.val, i32 %sel, 1
// CHECK:STDOUT:   resume { ptr, i32 } %lpad.val5
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT:   uselistorder ptr %a, { 0, 2, 1, 3, 4, 5 }
// CHECK:STDOUT:   uselistorder ptr %b, { 0, 2, 1, 3, 4, 5 }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZN6Carbon4Main1CINS0_1AEEC2EPS2_(ptr noundef nonnull align 8 dereferenceable(8) %this, ptr noundef %0) unnamed_addr #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !69
// CHECK:STDOUT:   store ptr %0, ptr %.addr, align 8, !tbaa !70
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CC:cpp_thunk.C.Main.bd4fb75a414fe858"(ptr noundef nonnull align 8 dereferenceable(8) %this1, ptr noundef nonnull align 8 dereferenceable(8) %.addr)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @__gxx_personality_v0(...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZN6Carbon4Main1CINS0_1BEEC2EPS2_(ptr noundef nonnull align 8 dereferenceable(8) %this, ptr noundef %0) unnamed_addr #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !72
// CHECK:STDOUT:   store ptr %0, ptr %.addr, align 8, !tbaa !73
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CC:cpp_thunk.C.Main.a6a60dfee2d7d273"(ptr noundef nonnull align 8 dereferenceable(8) %this1, ptr noundef nonnull align 8 dereferenceable(8) %.addr)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 1 %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !73
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.B.Main"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 1 %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !70
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.A.Main"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.A.Main"(ptr %self) #4 !dbg !30 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !32
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CC:cpp_thunk.C.Main.bd4fb75a414fe858"(ptr noundef nonnull align 8 dereferenceable(8) %_, ptr noundef nonnull align 8 dereferenceable(8) %_1) unnamed_addr #5 !dbg !34 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc19_23.3 = load ptr, ptr %_1, align 8, !dbg !37
// CHECK:STDOUT:   call void @_CC.C.Main.bd4fb75a414fe858(ptr %_, ptr %.loc19_23.3), !dbg !37
// CHECK:STDOUT:   ret void, !dbg !37
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.B.Main"(ptr %self) #4 !dbg !41 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !43
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CC:cpp_thunk.C.Main.a6a60dfee2d7d273"(ptr noundef nonnull align 8 dereferenceable(8) %_, ptr noundef nonnull align 8 dereferenceable(8) %_1) unnamed_addr #5 !dbg !45 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc19_23.3 = load ptr, ptr %_1, align 8, !dbg !48
// CHECK:STDOUT:   call void @_CC.C.Main.bd4fb75a414fe858(ptr %_, ptr %.loc19_23.3), !dbg !48
// CHECK:STDOUT:   ret void, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CC.C.Main.bd4fb75a414fe858(ptr sret({ ptr }) %return, ptr %p) #6 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc20_19.2.p = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !56
// CHECK:STDOUT:   store ptr %p, ptr %.loc20_19.2.p, align 8, !dbg !56
// CHECK:STDOUT:   ret void, !dbg !57
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.end.p0, { 7, 5, 3, 1, 6, 4, 2, 0 }
// CHECK:STDOUT: uselistorder ptr @_CC.C.Main.bd4fb75a414fe858, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { inlinehint likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { alwaysinline nounwind }
// CHECK:STDOUT: attributes #5 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #6 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!24}
// CHECK:STDOUT: !llvm.module.flags = !{!74, !75, !76, !77, !11, !12}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!80}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !1 = !{!"omnipotent char", !0, i64 0}
// CHECK:STDOUT: !2 = !{!"any pointer", !1, i64 0}
// CHECK:STDOUT: !3 = !{!"p1 _ZTSN6Carbon4Main1AE", !2, i64 0}
// CHECK:STDOUT: !6 = !{!"p1 _ZTSN6Carbon4Main1BE", !2, i64 0}
// CHECK:STDOUT: !11 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !12 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !23 = !DIFile(filename: "generic_class_constructor.carbon", directory: "")
// CHECK:STDOUT: !24 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !23, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !26 = !{null, !25}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = !{null, !25, !25}
// CHECK:STDOUT: !29 = !DISubroutineType(types: !28)
// CHECK:STDOUT: !30 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.A.Main", scope: null, file: !23, line: 15, type: !27, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !33)
// CHECK:STDOUT: !31 = !DILocalVariable(arg: 1, scope: !30, type: !25)
// CHECK:STDOUT: !32 = !DILocation(line: 15, column: 1, scope: !30)
// CHECK:STDOUT: !33 = !{!31}
// CHECK:STDOUT: !34 = distinct !DISubprogram(name: "C", linkageName: "_CC:cpp_thunk.C.Main.bd4fb75a414fe858", scope: null, file: !23, line: 19, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !40)
// CHECK:STDOUT: !35 = !DILocalVariable(arg: 1, scope: !34, type: !25)
// CHECK:STDOUT: !36 = !DILocalVariable(arg: 2, scope: !34, type: !25)
// CHECK:STDOUT: !37 = !DILocation(line: 19, column: 3, scope: !34)
// CHECK:STDOUT: !38 = !{!25, !25}
// CHECK:STDOUT: !39 = !DISubroutineType(types: !38)
// CHECK:STDOUT: !40 = !{!35, !36}
// CHECK:STDOUT: !41 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.B.Main", scope: null, file: !23, line: 16, type: !27, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !44)
// CHECK:STDOUT: !42 = !DILocalVariable(arg: 1, scope: !41, type: !25)
// CHECK:STDOUT: !43 = !DILocation(line: 16, column: 1, scope: !41)
// CHECK:STDOUT: !44 = !{!42}
// CHECK:STDOUT: !45 = distinct !DISubprogram(name: "C", linkageName: "_CC:cpp_thunk.C.Main.a6a60dfee2d7d273", scope: null, file: !23, line: 19, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !49)
// CHECK:STDOUT: !46 = !DILocalVariable(arg: 1, scope: !45, type: !25)
// CHECK:STDOUT: !47 = !DILocalVariable(arg: 2, scope: !45, type: !25)
// CHECK:STDOUT: !48 = !DILocation(line: 19, column: 3, scope: !45)
// CHECK:STDOUT: !49 = !{!46, !47}
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "C", linkageName: "_CC.C.Main.bd4fb75a414fe858", scope: null, file: !23, line: 19, type: !39, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !58)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !25)
// CHECK:STDOUT: !56 = !DILocation(line: 20, column: 12, scope: !50)
// CHECK:STDOUT: !57 = !DILocation(line: 20, column: 5, scope: !50)
// CHECK:STDOUT: !58 = !{!51}
// CHECK:STDOUT: !68 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1AEEE", !2, i64 0}
// CHECK:STDOUT: !69 = !{!68, !68, i64 0}
// CHECK:STDOUT: !70 = !{!3, !3, i64 0}
// CHECK:STDOUT: !71 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1BEEE", !2, i64 0}
// CHECK:STDOUT: !72 = !{!71, !71, i64 0}
// CHECK:STDOUT: !73 = !{!6, !6, i64 0}
// CHECK:STDOUT: !74 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !75 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !76 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !77 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !78 = !{!"int", !1, i64 0}
// CHECK:STDOUT: !79 = !{!"__libc_errno", !78, i64 0}
// CHECK:STDOUT: !80 = !{!79, !78, i64 0}
// CHECK:STDOUT:
