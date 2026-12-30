
// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic_destroy.carbon
import Cpp;
inline Cpp '''
struct M {
  ~M();
};
''';
class C(T: type) {
  var m: Cpp.M;
  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}
inline Cpp '''
struct A {};
struct B {};
// Each specific of `C` has its own destructor. It runs the `DestroyImpl.Op` of
// that specific through a thunk for that specific, and then destroys `m`.
void F() {
  Carbon::C<A> a;
  Carbon::C<B> b;
}
''';

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'generic_destroy.carbon'
// CHECK:STDOUT: source_filename = "generic_destroy.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::C" = type {}
// CHECK:STDOUT: %"class.Carbon::Main::C.0" = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1CI1BED2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1CI1AED2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress nounwind uwtable
// CHECK:STDOUT: define dso_local void @_Z1Fv() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %a = alloca %"class.Carbon::Main::C", align 1
// CHECK:STDOUT:   %b = alloca %"class.Carbon::Main::C.0", align 1
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %a)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CI1BED2Ev(ptr noundef nonnull align 1 dead_on_return(1) %b) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %b)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CI1AED2Ev(ptr noundef nonnull align 1 dead_on_return(1) %a) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1CI1BED2Ev(ptr noundef nonnull align 1 dead_on_return(1) %this) unnamed_addr #2 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !18
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @_ZN1MD1Ev(ptr noundef nonnull align 1 dereferenceable(1) %this1) #4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1CI1AED2Ev(ptr noundef nonnull align 1 dead_on_return(1) %this) unnamed_addr #2 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !22
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @_ZN1MD1Ev(ptr noundef nonnull align 1 dereferenceable(1) %this1) #4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: declare void @_ZN1MD1Ev(ptr noundef nonnull align 1 dereferenceable(1)) unnamed_addr #3
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.end.p0, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZN1MD1Ev, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { inlinehint likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!13}
// CHECK:STDOUT: !llvm.module.flags = !{!24, !25, !26, !27, !2, !3}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!30}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !12 = !DIFile(filename: "generic_destroy.carbon", directory: "")
// CHECK:STDOUT: !13 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !12, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !14 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !15 = !{!"omnipotent char", !14, i64 0}
// CHECK:STDOUT: !16 = !{!"any pointer", !15, i64 0}
// CHECK:STDOUT: !17 = !{!"p1 _ZTSN6Carbon4Main1CI1BEE", !16, i64 0}
// CHECK:STDOUT: !18 = !{!17, !17, i64 0}
// CHECK:STDOUT: !21 = !{!"p1 _ZTSN6Carbon4Main1CI1AEE", !16, i64 0}
// CHECK:STDOUT: !22 = !{!21, !21, i64 0}
// CHECK:STDOUT: !24 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !25 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !26 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !27 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !28 = !{!"int", !15, i64 0}
// CHECK:STDOUT: !29 = !{!"__libc_errno", !28, i64 0}
// CHECK:STDOUT: !30 = !{!29, !28, i64 0}
// CHECK:STDOUT:
