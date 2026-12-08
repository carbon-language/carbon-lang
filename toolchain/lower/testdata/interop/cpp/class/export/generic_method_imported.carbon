// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic_method_imported.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/class/export/generic_method_imported.carbon

// --- lib.carbon
library "lib";

class C(T: Core.Copy) {
  var x: T;
  fn Get(self) -> T {
    return self.x;
  }
}

class TemplateC(template T: type) {
  fn M(unused ref self) {}
}

// --- use.carbon
library "[[@TEST_NAME]]";
import library "lib";
import Cpp;

inline Cpp '''
void F() {
  Carbon::C<int> c;
  int x = c.Get();
  (void)x;

  Carbon::TemplateC<int> tc;
  tc.M();
}
''';

fn Run() {
  Cpp.F();
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'lib.carbon'
// CHECK:STDOUT: source_filename = "lib.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!25}
// CHECK:STDOUT: !llvm.module.flags = !{!8, !9}
// CHECK:STDOUT:
// CHECK:STDOUT: !8 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !9 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !24 = !DIFile(filename: "lib.carbon", directory: "")
// CHECK:STDOUT: !25 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !24, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'use.carbon'
// CHECK:STDOUT: source_filename = "use.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::C" = type { i32 }
// CHECK:STDOUT: %"class.Carbon::Main::TemplateC" = type {}
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress uwtable
// CHECK:STDOUT: define dso_local void @_Z1Fv() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %c = alloca %"class.Carbon::Main::C", align 4
// CHECK:STDOUT:   %x = alloca i32, align 4
// CHECK:STDOUT:   %tc = alloca %"class.Carbon::Main::TemplateC", align 1
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %c)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %x)
// CHECK:STDOUT:   %call = call noundef i32 @_ZNK6Carbon4Main1CIiE3GetEv(ptr noundef nonnull align 4 dereferenceable(4) %c)
// CHECK:STDOUT:   store i32 %call, ptr %x, align 4, !tbaa !4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %tc)
// CHECK:STDOUT:   call void @_ZNR6Carbon4Main9TemplateCIiE1MEv(ptr noundef nonnull align 1 %tc)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %tc)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %x)
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %c)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK6Carbon4Main1CIiE3GetEv(ptr noundef nonnull align 4 dereferenceable(4) %this) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval = alloca i32, align 4
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !67
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CGet:cpp_thunk.C.Main.c1e78edb0fdb70ce"(ptr noundef nonnull align 4 dereferenceable(4) %this1, ptr noundef nonnull align 4 dereferenceable(4) %retval)
// CHECK:STDOUT:   %0 = load i32, ptr %retval, align 4
// CHECK:STDOUT:   ret i32 %0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZNR6Carbon4Main9TemplateCIiE1MEv(ptr noundef nonnull align 1 %this) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !69
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CM:cpp_thunk.TemplateC.Main.55456748a8a2eb70"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CGet:cpp_thunk.C.Main.c1e78edb0fdb70ce"(ptr noundef nonnull align 4 dereferenceable(4) %self, ptr noundef nonnull align 4 dereferenceable(4) %_) #3 !dbg !38 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %C.Get.call = call i32 @_CGet.C.Main.c1e78edb0fdb70ce(ptr %self), !dbg !41
// CHECK:STDOUT:   store i32 %C.Get.call, ptr %_, align 4, !dbg !41
// CHECK:STDOUT:   ret void, !dbg !41
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CM:cpp_thunk.TemplateC.Main.55456748a8a2eb70"(ptr noundef nonnull align 1 %self) #3 !dbg !45 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CM.TemplateC.Main.55456748a8a2eb70(ptr %self), !dbg !47
// CHECK:STDOUT:   ret void, !dbg !47
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #4 !dbg !49 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Fv(), !dbg !50
// CHECK:STDOUT:   ret i32 0, !dbg !51
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CGet.C.Main.c1e78edb0fdb70ce(ptr %self) #4 !dbg !52 {
// CHECK:STDOUT:   %x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !57
// CHECK:STDOUT:   %1 = load i32, ptr %x, align 4, !dbg !57
// CHECK:STDOUT:   ret i32 %1, !dbg !58
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CM.TemplateC.Main.55456748a8a2eb70(ptr %self) #4 !dbg !60 {
// CHECK:STDOUT:   ret void, !dbg !63
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.end.p0, { 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!27}
// CHECK:STDOUT: !llvm.module.flags = !{!70, !71, !72, !73, !8, !9}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!75}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !1 = !{!"omnipotent char", !0, i64 0}
// CHECK:STDOUT: !2 = !{!"int", !1, i64 0}
// CHECK:STDOUT: !4 = !{!2, !2, i64 0}
// CHECK:STDOUT: !8 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !9 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !24 = !DIFile(filename: "lib.carbon", directory: "")
// CHECK:STDOUT: !26 = !DIFile(filename: "use.carbon", directory: "")
// CHECK:STDOUT: !27 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !26, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !28 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !29 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !30 = !{null, !29, !28}
// CHECK:STDOUT: !31 = !DISubroutineType(types: !30)
// CHECK:STDOUT: !32 = !{null, !29}
// CHECK:STDOUT: !33 = !DISubroutineType(types: !32)
// CHECK:STDOUT: !34 = !{!28}
// CHECK:STDOUT: !35 = !DISubroutineType(types: !34)
// CHECK:STDOUT: !38 = distinct !DISubprogram(name: "Get", linkageName: "_CGet:cpp_thunk.C.Main.c1e78edb0fdb70ce", scope: null, file: !24, line: 5, type: !31, spFlags: DISPFlagDefinition, unit: !27, retainedNodes: !44)
// CHECK:STDOUT: !39 = !DILocalVariable(arg: 1, scope: !38, type: !29)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 2, scope: !38, type: !28)
// CHECK:STDOUT: !41 = !DILocation(line: 5, column: 3, scope: !38)
// CHECK:STDOUT: !42 = !{!28, !29}
// CHECK:STDOUT: !43 = !DISubroutineType(types: !42)
// CHECK:STDOUT: !44 = !{!39, !40}
// CHECK:STDOUT: !45 = distinct !DISubprogram(name: "M", linkageName: "_CM:cpp_thunk.TemplateC.Main.55456748a8a2eb70", scope: null, file: !24, line: 11, type: !33, spFlags: DISPFlagDefinition, unit: !27, retainedNodes: !48)
// CHECK:STDOUT: !46 = !DILocalVariable(arg: 1, scope: !45, type: !29)
// CHECK:STDOUT: !47 = !DILocation(line: 11, column: 3, scope: !45)
// CHECK:STDOUT: !48 = !{!46}
// CHECK:STDOUT: !49 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !26, line: 16, type: !35, spFlags: DISPFlagDefinition, unit: !27)
// CHECK:STDOUT: !50 = !DILocation(line: 17, column: 3, scope: !49)
// CHECK:STDOUT: !51 = !DILocation(line: 16, column: 1, scope: !49)
// CHECK:STDOUT: !52 = distinct !DISubprogram(name: "Get", linkageName: "_CGet.C.Main.c1e78edb0fdb70ce", scope: null, file: !24, line: 5, type: !43, spFlags: DISPFlagDefinition, unit: !27, retainedNodes: !59)
// CHECK:STDOUT: !53 = !DILocalVariable(arg: 1, scope: !52, type: !29)
// CHECK:STDOUT: !57 = !DILocation(line: 6, column: 12, scope: !52)
// CHECK:STDOUT: !58 = !DILocation(line: 6, column: 5, scope: !52)
// CHECK:STDOUT: !59 = !{!53}
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "M", linkageName: "_CM.TemplateC.Main.55456748a8a2eb70", scope: null, file: !24, line: 11, type: !33, spFlags: DISPFlagDefinition, unit: !27, retainedNodes: !64)
// CHECK:STDOUT: !61 = !DILocalVariable(arg: 1, scope: !60, type: !29)
// CHECK:STDOUT: !63 = !DILocation(line: 11, column: 3, scope: !60)
// CHECK:STDOUT: !64 = !{!61}
// CHECK:STDOUT: !65 = !{!"any pointer", !1, i64 0}
// CHECK:STDOUT: !66 = !{!"p1 _ZTSN6Carbon4Main1CIiEE", !65, i64 0}
// CHECK:STDOUT: !67 = !{!66, !66, i64 0}
// CHECK:STDOUT: !68 = !{!"p1 _ZTSN6Carbon4Main9TemplateCIiEE", !65, i64 0}
// CHECK:STDOUT: !69 = !{!68, !68, i64 0}
// CHECK:STDOUT: !70 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !71 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !72 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !73 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !74 = !{!"__libc_errno", !2, i64 0}
// CHECK:STDOUT: !75 = !{!74, !2, i64 0}
// CHECK:STDOUT:
