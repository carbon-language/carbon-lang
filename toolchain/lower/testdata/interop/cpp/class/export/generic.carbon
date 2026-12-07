// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic.carbon

// --- generic_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

class C(T: type) {
  var t: T;
}

inline Cpp '''
class A {};
class B {};

void F() {
  Carbon::C<A> c1;
  c1.t = A();
  Carbon::C<B> c2;
  c2.t = B();
}
''';

fn Run() {
  Cpp.F();
}

// --- generic_class_method_call.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A;

class C(T: type) {
  fn F(unused ref self) {}
}

inline Cpp '''
void G() {
  Carbon::C<Carbon::A> c;
  c.F();
}
''';

fn Run() {
  Cpp.G();
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'generic_class.carbon'
// CHECK:STDOUT: source_filename = "generic_class.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::C" = type {}
// CHECK:STDOUT: %class.A = type { i8 }
// CHECK:STDOUT: %"class.Carbon::Main::C.0" = type {}
// CHECK:STDOUT: %class.B = type { i8 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress nounwind uwtable
// CHECK:STDOUT: define dso_local void @_Z1Fv() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c1 = alloca %"class.Carbon::Main::C", align 1
// CHECK:STDOUT:   %ref.tmp = alloca %class.A, align 1
// CHECK:STDOUT:   %c2 = alloca %"class.Carbon::Main::C.0", align 1
// CHECK:STDOUT:   %ref.tmp1 = alloca %class.B, align 1
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c1)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ref.tmp)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ref.tmp)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c2)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ref.tmp1)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ref.tmp1)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %c2)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %c1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #2 !dbg !26 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Fv(), !dbg !27
// CHECK:STDOUT:   ret i32 0, !dbg !28
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.end.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!20}
// CHECK:STDOUT: !llvm.module.flags = !{!29, !30, !31, !32, !7, !8}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!37}
// CHECK:STDOUT:
// CHECK:STDOUT: !7 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !8 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !19 = !DIFile(filename: "generic_class.carbon", directory: "")
// CHECK:STDOUT: !20 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !19, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !21 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !22 = !{!21}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !26 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !19, line: 20, type: !23, spFlags: DISPFlagDefinition, unit: !20)
// CHECK:STDOUT: !27 = !DILocation(line: 21, column: 3, scope: !26)
// CHECK:STDOUT: !28 = !DILocation(line: 20, column: 1, scope: !26)
// CHECK:STDOUT: !29 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !30 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !31 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !32 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !33 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !34 = !{!"omnipotent char", !33, i64 0}
// CHECK:STDOUT: !35 = !{!"int", !34, i64 0}
// CHECK:STDOUT: !36 = !{!"__libc_errno", !35, i64 0}
// CHECK:STDOUT: !37 = !{!36, !35, i64 0}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'generic_class_method_call.carbon'
// CHECK:STDOUT: source_filename = "generic_class_method_call.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::C.1" = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress uwtable
// CHECK:STDOUT: define dso_local void @_Z1Gv() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c = alloca %"class.Carbon::Main::C.1", align 1
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c)
// CHECK:STDOUT:   call void @_ZNR6Carbon4Main1CINS0_1AEE1FEv(ptr noundef nonnull align 1 %c)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %c)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZNR6Carbon4Main1CINS0_1AEE1FEv(ptr noundef nonnull align 1 %this) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !57
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @_CF__carbon_thunk.C.Main(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF__carbon_thunk.C.Main(ptr noundef nonnull align 1 %self) #3 !dbg !43 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CF.C.Main.bd4fb75a414fe858(ptr %self), !dbg !45
// CHECK:STDOUT:   ret void, !dbg !45
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #4 !dbg !47 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Gv(), !dbg !48
// CHECK:STDOUT:   ret i32 0, !dbg !49
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.C.Main.bd4fb75a414fe858(ptr %self) #4 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !53
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!39}
// CHECK:STDOUT: !llvm.module.flags = !{!29, !30, !31, !32, !7, !8}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!37}
// CHECK:STDOUT:
// CHECK:STDOUT: !7 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !8 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !21 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !22 = !{!21}
// CHECK:STDOUT: !23 = !DISubroutineType(types: !22)
// CHECK:STDOUT: !29 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !30 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !31 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !32 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !33 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !34 = !{!"omnipotent char", !33, i64 0}
// CHECK:STDOUT: !35 = !{!"int", !34, i64 0}
// CHECK:STDOUT: !36 = !{!"__libc_errno", !35, i64 0}
// CHECK:STDOUT: !37 = !{!36, !35, i64 0}
// CHECK:STDOUT: !38 = !DIFile(filename: "generic_class_method_call.carbon", directory: "")
// CHECK:STDOUT: !39 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !38, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !40 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !41 = !{null, !40}
// CHECK:STDOUT: !42 = !DISubroutineType(types: !41)
// CHECK:STDOUT: !43 = distinct !DISubprogram(name: "F__carbon_thunk", linkageName: "_CF__carbon_thunk.C.Main", scope: null, file: !38, line: 7, type: !42, spFlags: DISPFlagDefinition, unit: !39, retainedNodes: !46)
// CHECK:STDOUT: !44 = !DILocalVariable(arg: 1, scope: !43, type: !40)
// CHECK:STDOUT: !45 = !DILocation(line: 7, column: 3, scope: !43)
// CHECK:STDOUT: !46 = !{!44}
// CHECK:STDOUT: !47 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !38, line: 17, type: !23, spFlags: DISPFlagDefinition, unit: !39)
// CHECK:STDOUT: !48 = !DILocation(line: 18, column: 3, scope: !47)
// CHECK:STDOUT: !49 = !DILocation(line: 17, column: 1, scope: !47)
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "F", linkageName: "_CF.C.Main.bd4fb75a414fe858", scope: null, file: !38, line: 7, type: !42, spFlags: DISPFlagDefinition, unit: !39, retainedNodes: !54)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !40)
// CHECK:STDOUT: !53 = !DILocation(line: 7, column: 3, scope: !50)
// CHECK:STDOUT: !54 = !{!51}
// CHECK:STDOUT: !55 = !{!"any pointer", !34, i64 0}
// CHECK:STDOUT: !56 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1AEEE", !55, i64 0}
// CHECK:STDOUT: !57 = !{!56, !56, i64 0}
// CHECK:STDOUT:
