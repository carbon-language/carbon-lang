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

// --- generic_class_multiple_specializations.carbon
library "[[@TEST_NAME]]";
import Cpp;

class Empty {}

class A {
  var a: Empty*;
  impl as Core.Copy {
    fn Op(self) -> Self {
      return {.a = self.a};
    }
  }
}

class B {
  var a: Empty*;
  var b: Empty*;
  impl as Core.Copy {
    fn Op(self) -> Self {
      return {.a = self.a, .b = self.b};
    }
  }
}

class C(T: Core.Copy) {
  var x: T;
  fn Get(self) -> T {
    return self.x;
  }
  fn Set(ref self, x: T) {
    self.x = x;
  }
}

inline Cpp '''
void G() {
  Carbon::A a = {};
  Carbon::C<Carbon::A> ca;
  ca.Set(a);
  Carbon::A ra = ca.Get();
  (void)ra;

  Carbon::B b = {};
  Carbon::C<Carbon::B> cb;
  cb.Set(b);
  Carbon::B rb = cb.Get();
  (void)rb;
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
// CHECK:STDOUT: define i32 @main() #2 !dbg !40 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Fv(), !dbg !41
// CHECK:STDOUT:   ret i32 0, !dbg !42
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
// CHECK:STDOUT: !llvm.dbg.cu = !{!34}
// CHECK:STDOUT: !llvm.module.flags = !{!43, !44, !45, !46, !21, !22}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!49}
// CHECK:STDOUT:
// CHECK:STDOUT: !5 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !6 = !{!"omnipotent char", !5, i64 0}
// CHECK:STDOUT: !21 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !22 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !33 = !DIFile(filename: "generic_class.carbon", directory: "")
// CHECK:STDOUT: !34 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !33, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !35 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !36 = !{!35}
// CHECK:STDOUT: !37 = !DISubroutineType(types: !36)
// CHECK:STDOUT: !40 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !33, line: 20, type: !37, spFlags: DISPFlagDefinition, unit: !34)
// CHECK:STDOUT: !41 = !DILocation(line: 21, column: 3, scope: !40)
// CHECK:STDOUT: !42 = !DILocation(line: 20, column: 1, scope: !40)
// CHECK:STDOUT: !43 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !44 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !45 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !46 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !47 = !{!"int", !6, i64 0}
// CHECK:STDOUT: !48 = !{!"__libc_errno", !47, i64 0}
// CHECK:STDOUT: !49 = !{!48, !47, i64 0}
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
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !68
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CF:cpp_thunk.C.Main.bd4fb75a414fe858"(ptr noundef nonnull align 1 %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CF:cpp_thunk.C.Main.bd4fb75a414fe858"(ptr noundef nonnull align 1 %self) #3 !dbg !55 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CF.C.Main.bd4fb75a414fe858(ptr %self), !dbg !57
// CHECK:STDOUT:   ret void, !dbg !57
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #4 !dbg !59 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Gv(), !dbg !60
// CHECK:STDOUT:   ret i32 0, !dbg !61
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CF.C.Main.bd4fb75a414fe858(ptr %self) #4 !dbg !62 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !65
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!51}
// CHECK:STDOUT: !llvm.module.flags = !{!43, !44, !45, !46, !21, !22}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!49}
// CHECK:STDOUT:
// CHECK:STDOUT: !5 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !6 = !{!"omnipotent char", !5, i64 0}
// CHECK:STDOUT: !7 = !{!"any pointer", !6, i64 0}
// CHECK:STDOUT: !21 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !22 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !35 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !36 = !{!35}
// CHECK:STDOUT: !37 = !DISubroutineType(types: !36)
// CHECK:STDOUT: !43 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !44 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !45 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !46 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !47 = !{!"int", !6, i64 0}
// CHECK:STDOUT: !48 = !{!"__libc_errno", !47, i64 0}
// CHECK:STDOUT: !49 = !{!48, !47, i64 0}
// CHECK:STDOUT: !50 = !DIFile(filename: "generic_class_method_call.carbon", directory: "")
// CHECK:STDOUT: !51 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !50, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !52 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !53 = !{null, !52}
// CHECK:STDOUT: !54 = !DISubroutineType(types: !53)
// CHECK:STDOUT: !55 = distinct !DISubprogram(name: "F", linkageName: "_CF:cpp_thunk.C.Main.bd4fb75a414fe858", scope: null, file: !50, line: 7, type: !54, spFlags: DISPFlagDefinition, unit: !51, retainedNodes: !58)
// CHECK:STDOUT: !56 = !DILocalVariable(arg: 1, scope: !55, type: !52)
// CHECK:STDOUT: !57 = !DILocation(line: 7, column: 3, scope: !55)
// CHECK:STDOUT: !58 = !{!56}
// CHECK:STDOUT: !59 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !50, line: 17, type: !37, spFlags: DISPFlagDefinition, unit: !51)
// CHECK:STDOUT: !60 = !DILocation(line: 18, column: 3, scope: !59)
// CHECK:STDOUT: !61 = !DILocation(line: 17, column: 1, scope: !59)
// CHECK:STDOUT: !62 = distinct !DISubprogram(name: "F", linkageName: "_CF.C.Main.bd4fb75a414fe858", scope: null, file: !50, line: 7, type: !54, spFlags: DISPFlagDefinition, unit: !51, retainedNodes: !66)
// CHECK:STDOUT: !63 = !DILocalVariable(arg: 1, scope: !62, type: !52)
// CHECK:STDOUT: !65 = !DILocation(line: 7, column: 3, scope: !62)
// CHECK:STDOUT: !66 = !{!63}
// CHECK:STDOUT: !67 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1AEEE", !7, i64 0}
// CHECK:STDOUT: !68 = !{!67, !67, i64 0}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'generic_class_multiple_specializations.carbon'
// CHECK:STDOUT: source_filename = "generic_class_multiple_specializations.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Main::A" = type { ptr }
// CHECK:STDOUT: %"class.Carbon::Main::C.2" = type { %"class.Carbon::Main::A" }
// CHECK:STDOUT: %"class.Carbon::Main::B" = type { ptr, ptr }
// CHECK:STDOUT: %"class.Carbon::Main::C.3" = type { %"class.Carbon::Main::B" }
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1AD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1BD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1CINS0_1BEED2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon4Main1CINS0_1AEED2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress uwtable
// CHECK:STDOUT: define dso_local void @_Z1Gv() #0 personality ptr @__gxx_personality_v0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %a = alloca %"class.Carbon::Main::A", align 8
// CHECK:STDOUT:   %ca = alloca %"class.Carbon::Main::C.2", align 8
// CHECK:STDOUT:   %agg.tmp = alloca %"class.Carbon::Main::A", align 8
// CHECK:STDOUT:   %exn.slot = alloca ptr, align 8
// CHECK:STDOUT:   %ehselector.slot = alloca i32, align 4
// CHECK:STDOUT:   %ra = alloca %"class.Carbon::Main::A", align 8
// CHECK:STDOUT:   %b = alloca %"class.Carbon::Main::B", align 8
// CHECK:STDOUT:   %cb = alloca %"class.Carbon::Main::C.3", align 8
// CHECK:STDOUT:   %agg.tmp7 = alloca %"class.Carbon::Main::B", align 8
// CHECK:STDOUT:   %rb = alloca %"class.Carbon::Main::B", align 8
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %a)
// CHECK:STDOUT:   %a1 = getelementptr inbounds nuw %"class.Carbon::Main::A", ptr %a, i32 0, i32 0
// CHECK:STDOUT:   store ptr null, ptr %a1, align 8, !tbaa !10
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ca)
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 8 %agg.tmp, ptr align 8 %a, i64 8, i1 false), !tbaa.struct !13
// CHECK:STDOUT:   %coerce.dive = getelementptr inbounds nuw %"class.Carbon::Main::A", ptr %agg.tmp, i32 0, i32 0
// CHECK:STDOUT:   %0 = load ptr, ptr %coerce.dive, align 8
// CHECK:STDOUT:   invoke void @_ZNR6Carbon4Main1CINS0_1AEE3SetES2_(ptr noundef nonnull align 8 dereferenceable(8) %ca, ptr %0)
// CHECK:STDOUT:           to label %invoke.cont unwind label %lpad
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont:                                      ; preds = %entry
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %agg.tmp) #4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ra)
// CHECK:STDOUT:   %call = invoke ptr @_ZNK6Carbon4Main1CINS0_1AEE3GetEv(ptr noundef nonnull align 8 dereferenceable(8) %ca)
// CHECK:STDOUT:           to label %invoke.cont3 unwind label %lpad2
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont3:                                     ; preds = %invoke.cont
// CHECK:STDOUT:   %coerce.dive4 = getelementptr inbounds nuw %"class.Carbon::Main::A", ptr %ra, i32 0, i32 0
// CHECK:STDOUT:   store ptr %call, ptr %coerce.dive4, align 8
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b)
// CHECK:STDOUT:   %a5 = getelementptr inbounds nuw %"class.Carbon::Main::B", ptr %b, i32 0, i32 0
// CHECK:STDOUT:   store ptr null, ptr %a5, align 8, !tbaa !15
// CHECK:STDOUT:   %b6 = getelementptr inbounds nuw %"class.Carbon::Main::B", ptr %b, i32 0, i32 1
// CHECK:STDOUT:   store ptr null, ptr %b6, align 8, !tbaa !16
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %cb)
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 8 %agg.tmp7, ptr align 8 %b, i64 16, i1 false), !tbaa.struct !18
// CHECK:STDOUT:   %1 = getelementptr inbounds nuw { ptr, ptr }, ptr %agg.tmp7, i32 0, i32 0
// CHECK:STDOUT:   %2 = load ptr, ptr %1, align 8
// CHECK:STDOUT:   %3 = getelementptr inbounds nuw { ptr, ptr }, ptr %agg.tmp7, i32 0, i32 1
// CHECK:STDOUT:   %4 = load ptr, ptr %3, align 8
// CHECK:STDOUT:   invoke void @_ZNR6Carbon4Main1CINS0_1BEE3SetES2_(ptr noundef nonnull align 8 dereferenceable(16) %cb, ptr %2, ptr %4)
// CHECK:STDOUT:           to label %invoke.cont9 unwind label %lpad8
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont9:                                     ; preds = %invoke.cont3
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %agg.tmp7) #4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %rb)
// CHECK:STDOUT:   %call12 = invoke { ptr, ptr } @_ZNK6Carbon4Main1CINS0_1BEE3GetEv(ptr noundef nonnull align 8 dereferenceable(16) %cb)
// CHECK:STDOUT:           to label %invoke.cont11 unwind label %lpad10
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont11:                                    ; preds = %invoke.cont9
// CHECK:STDOUT:   %5 = getelementptr inbounds nuw { ptr, ptr }, ptr %rb, i32 0, i32 0
// CHECK:STDOUT:   %6 = extractvalue { ptr, ptr } %call12, 0
// CHECK:STDOUT:   store ptr %6, ptr %5, align 8
// CHECK:STDOUT:   %7 = getelementptr inbounds nuw { ptr, ptr }, ptr %rb, i32 0, i32 1
// CHECK:STDOUT:   %8 = extractvalue { ptr, ptr } %call12, 1
// CHECK:STDOUT:   store ptr %8, ptr %7, align 8
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %rb) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %rb)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CINS0_1BEED2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %cb) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %cb)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %b) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %b)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %ra) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ra)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CINS0_1AEED2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %ca) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ca)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %a) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT:
// CHECK:STDOUT: lpad:                                             ; preds = %entry
// CHECK:STDOUT:   %9 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %10 = extractvalue { ptr, i32 } %9, 0
// CHECK:STDOUT:   store ptr %10, ptr %exn.slot, align 8
// CHECK:STDOUT:   %11 = extractvalue { ptr, i32 } %9, 1
// CHECK:STDOUT:   store i32 %11, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %agg.tmp) #4
// CHECK:STDOUT:   br label %ehcleanup18
// CHECK:STDOUT:
// CHECK:STDOUT: lpad2:                                            ; preds = %invoke.cont
// CHECK:STDOUT:   %12 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %13 = extractvalue { ptr, i32 } %12, 0
// CHECK:STDOUT:   store ptr %13, ptr %exn.slot, align 8
// CHECK:STDOUT:   %14 = extractvalue { ptr, i32 } %12, 1
// CHECK:STDOUT:   store i32 %14, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   br label %ehcleanup17
// CHECK:STDOUT:
// CHECK:STDOUT: lpad8:                                            ; preds = %invoke.cont3
// CHECK:STDOUT:   %15 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %16 = extractvalue { ptr, i32 } %15, 0
// CHECK:STDOUT:   store ptr %16, ptr %exn.slot, align 8
// CHECK:STDOUT:   %17 = extractvalue { ptr, i32 } %15, 1
// CHECK:STDOUT:   store i32 %17, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %agg.tmp7) #4
// CHECK:STDOUT:   br label %ehcleanup
// CHECK:STDOUT:
// CHECK:STDOUT: lpad10:                                           ; preds = %invoke.cont9
// CHECK:STDOUT:   %18 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup
// CHECK:STDOUT:   %19 = extractvalue { ptr, i32 } %18, 0
// CHECK:STDOUT:   store ptr %19, ptr %exn.slot, align 8
// CHECK:STDOUT:   %20 = extractvalue { ptr, i32 } %18, 1
// CHECK:STDOUT:   store i32 %20, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %rb)
// CHECK:STDOUT:   br label %ehcleanup
// CHECK:STDOUT:
// CHECK:STDOUT: ehcleanup:                                        ; preds = %lpad10, %lpad8
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CINS0_1BEED2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %cb) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %cb)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %b) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %b)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %ra) #4
// CHECK:STDOUT:   br label %ehcleanup17
// CHECK:STDOUT:
// CHECK:STDOUT: ehcleanup17:                                      ; preds = %ehcleanup, %lpad2
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ra)
// CHECK:STDOUT:   br label %ehcleanup18
// CHECK:STDOUT:
// CHECK:STDOUT: ehcleanup18:                                      ; preds = %ehcleanup17, %lpad
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1CINS0_1AEED2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %ca) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %ca)
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %a) #4
// CHECK:STDOUT:   call void @llvm.lifetime.end.p0(ptr %a)
// CHECK:STDOUT:   br label %eh.resume
// CHECK:STDOUT:
// CHECK:STDOUT: eh.resume:                                        ; preds = %ehcleanup18
// CHECK:STDOUT:   %exn = load ptr, ptr %exn.slot, align 8
// CHECK:STDOUT:   %sel = load i32, ptr %ehselector.slot, align 4
// CHECK:STDOUT:   %lpad.val = insertvalue { ptr, i32 } poison, ptr %exn, 0
// CHECK:STDOUT:   %lpad.val22 = insertvalue { ptr, i32 } %lpad.val, i32 %sel, 1
// CHECK:STDOUT:   resume { ptr, i32 } %lpad.val22
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT:   uselistorder ptr %a, { 0, 2, 1, 3, 4, 5, 6 }
// CHECK:STDOUT:   uselistorder ptr %ca, { 0, 2, 1, 3, 4, 5, 6 }
// CHECK:STDOUT:   uselistorder ptr %ra, { 0, 2, 1, 3, 4, 5 }
// CHECK:STDOUT:   uselistorder ptr %b, { 0, 2, 1, 3, 4, 5, 6, 7 }
// CHECK:STDOUT:   uselistorder ptr %cb, { 0, 2, 1, 3, 4, 5, 6 }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZNR6Carbon4Main1CINS0_1AEE3SetES2_(ptr noundef nonnull align 8 dereferenceable(8) %this, ptr %.coerce) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %0 = alloca %"class.Carbon::Main::A", align 8
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %coerce.dive = getelementptr inbounds nuw %"class.Carbon::Main::A", ptr %0, i32 0, i32 0
// CHECK:STDOUT:   store ptr %.coerce, ptr %coerce.dive, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !68
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CSet:cpp_thunk.C.Main.629541006a32228c"(ptr noundef nonnull align 8 dereferenceable(8) %this1, ptr noundef nonnull align 8 dereferenceable(8) %0)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @__gxx_personality_v0(...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !160
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.A.Main"(ptr noundef nonnull align 8 dereferenceable(8) %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal ptr @_ZNK6Carbon4Main1CINS0_1AEE3GetEv(ptr noundef nonnull align 8 dereferenceable(8) %this) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval = alloca %"class.Carbon::Main::A", align 8
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %nrvo = alloca i1, align 1
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !68
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   store i1 false, ptr %nrvo, align 1
// CHECK:STDOUT:   call void @"_CGet:cpp_thunk.C.Main.629541006a32228c"(ptr noundef nonnull align 8 dereferenceable(8) %this1, ptr noundef nonnull align 8 dereferenceable(8) %retval)
// CHECK:STDOUT:   store i1 true, ptr %nrvo, align 1
// CHECK:STDOUT:   %nrvo.val = load i1, ptr %nrvo, align 1
// CHECK:STDOUT:   br i1 %nrvo.val, label %nrvo.skipdtor, label %nrvo.unused
// CHECK:STDOUT:
// CHECK:STDOUT: nrvo.unused:                                      ; preds = %entry
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %retval) #4
// CHECK:STDOUT:   br label %nrvo.skipdtor
// CHECK:STDOUT:
// CHECK:STDOUT: nrvo.skipdtor:                                    ; preds = %nrvo.unused, %entry
// CHECK:STDOUT:   %coerce.dive = getelementptr inbounds nuw %"class.Carbon::Main::A", ptr %retval, i32 0, i32 0
// CHECK:STDOUT:   %0 = load ptr, ptr %coerce.dive, align 8
// CHECK:STDOUT:   ret ptr %0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal void @_ZNR6Carbon4Main1CINS0_1BEE3SetES2_(ptr noundef nonnull align 8 dereferenceable(16) %this, ptr %.coerce0, ptr %.coerce1) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %0 = alloca %"class.Carbon::Main::B", align 8
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %1 = getelementptr inbounds nuw { ptr, ptr }, ptr %0, i32 0, i32 0
// CHECK:STDOUT:   store ptr %.coerce0, ptr %1, align 8
// CHECK:STDOUT:   %2 = getelementptr inbounds nuw { ptr, ptr }, ptr %0, i32 0, i32 1
// CHECK:STDOUT:   store ptr %.coerce1, ptr %2, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !162
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_CSet:cpp_thunk.C.Main.131dc4d951dcc868"(ptr noundef nonnull align 8 dereferenceable(16) %this1, ptr noundef nonnull align 8 dereferenceable(16) %0)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !164
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.B.Main"(ptr noundef nonnull align 8 dereferenceable(16) %this1)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define internal { ptr, ptr } @_ZNK6Carbon4Main1CINS0_1BEE3GetEv(ptr noundef nonnull align 8 dereferenceable(16) %this) #2 align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval = alloca %"class.Carbon::Main::B", align 8
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %nrvo = alloca i1, align 1
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !162
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   store i1 false, ptr %nrvo, align 1
// CHECK:STDOUT:   call void @"_CGet:cpp_thunk.C.Main.131dc4d951dcc868"(ptr noundef nonnull align 8 dereferenceable(16) %this1, ptr noundef nonnull align 8 dereferenceable(16) %retval)
// CHECK:STDOUT:   store i1 true, ptr %nrvo, align 1
// CHECK:STDOUT:   %nrvo.val = load i1, ptr %nrvo, align 1
// CHECK:STDOUT:   br i1 %nrvo.val, label %nrvo.skipdtor, label %nrvo.unused
// CHECK:STDOUT:
// CHECK:STDOUT: nrvo.unused:                                      ; preds = %entry
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %retval) #4
// CHECK:STDOUT:   br label %nrvo.skipdtor
// CHECK:STDOUT:
// CHECK:STDOUT: nrvo.skipdtor:                                    ; preds = %nrvo.unused, %entry
// CHECK:STDOUT:   %0 = load { ptr, ptr }, ptr %retval, align 8
// CHECK:STDOUT:   ret { ptr, ptr } %0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.end.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1CINS0_1BEED2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !162
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   %x = getelementptr inbounds nuw %"class.Carbon::Main::C.3", ptr %this1, i32 0, i32 0
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1BD2Ev(ptr noundef nonnull align 8 dead_on_return(16) dereferenceable(16) %x) #4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: inlinehint likely_module_local mustprogress nounwind uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon4Main1CINS0_1AEED2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %this) unnamed_addr #3 comdat align 2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !68
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   %x = getelementptr inbounds nuw %"class.Carbon::Main::C.2", ptr %this1, i32 0, i32 0
// CHECK:STDOUT:   call void @_ZN6Carbon4Main1AD2Ev(ptr noundef nonnull align 8 dead_on_return(8) dereferenceable(8) %x) #4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.A.Main:Copy.Core"(ptr sret({ ptr }) %return, ptr %self) #4 !dbg !75 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc10_24.1.a = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !80
// CHECK:STDOUT:   %.loc10_24.2 = load ptr, ptr %.loc10_24.1.a, align 8, !dbg !80
// CHECK:STDOUT:   %.loc10_26.2.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !81
// CHECK:STDOUT:   store ptr %.loc10_24.2, ptr %.loc10_26.2.a, align 8, !dbg !81
// CHECK:STDOUT:   ret void, !dbg !82
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.B.Main:Copy.Core"(ptr sret({ ptr, ptr }) %return, ptr %self) #4 !dbg !84 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc20_24.1.a = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !89
// CHECK:STDOUT:   %.loc20_24.2 = load ptr, ptr %.loc20_24.1.a, align 8, !dbg !89
// CHECK:STDOUT:   %.loc20_37.1.b = getelementptr inbounds nuw i8, ptr %self, i64 8, !dbg !90
// CHECK:STDOUT:   %.loc20_37.2 = load ptr, ptr %.loc20_37.1.b, align 8, !dbg !90
// CHECK:STDOUT:   %.loc20_39.2.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !91
// CHECK:STDOUT:   store ptr %.loc20_24.2, ptr %.loc20_39.2.a, align 8, !dbg !91
// CHECK:STDOUT:   %.loc20_39.4.b = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !91
// CHECK:STDOUT:   store ptr %.loc20_37.2, ptr %.loc20_39.4.b, align 8, !dbg !91
// CHECK:STDOUT:   ret void, !dbg !92
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.A.Main"(ptr %self) #5 !dbg !94 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !96
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CSet:cpp_thunk.C.Main.629541006a32228c"(ptr noundef nonnull align 8 dereferenceable(8) %self, ptr noundef nonnull align 8 dereferenceable(8) %_) #6 !dbg !98 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CSet.C.Main.629541006a32228c(ptr %self, ptr %_), !dbg !101
// CHECK:STDOUT:   ret void, !dbg !101
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CGet:cpp_thunk.C.Main.629541006a32228c"(ptr noundef nonnull align 8 dereferenceable(8) %self, ptr noundef nonnull align 8 dereferenceable(8) %_) #6 !dbg !103 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CGet.C.Main.629541006a32228c(ptr %_, ptr %self), !dbg !106
// CHECK:STDOUT:   ret void, !dbg !106
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.B.Main"(ptr %self) #5 !dbg !108 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret void, !dbg !110
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CSet:cpp_thunk.C.Main.131dc4d951dcc868"(ptr noundef nonnull align 8 dereferenceable(16) %self, ptr noundef nonnull align 8 dereferenceable(16) %_) #6 !dbg !112 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CSet.C.Main.131dc4d951dcc868(ptr %self, ptr %_), !dbg !115
// CHECK:STDOUT:   ret void, !dbg !115
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @"_CGet:cpp_thunk.C.Main.131dc4d951dcc868"(ptr noundef nonnull align 8 dereferenceable(16) %self, ptr noundef nonnull align 8 dereferenceable(16) %_) #6 !dbg !117 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CGet.C.Main.131dc4d951dcc868(ptr %_, ptr %self), !dbg !120
// CHECK:STDOUT:   ret void, !dbg !120
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @main() #4 !dbg !122 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_Z1Gv(), !dbg !123
// CHECK:STDOUT:   ret i32 0, !dbg !124
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSet.C.Main.629541006a32228c(ptr %self, ptr %x) #4 !dbg !125 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc31_9.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !130
// CHECK:STDOUT:   call void @"_COp.A.Main:Copy.Core"(ptr %.loc31_9.1.x, ptr %x), !dbg !131
// CHECK:STDOUT:   ret void, !dbg !132
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CGet.C.Main.629541006a32228c(ptr sret({ ptr }) %return, ptr %self) #4 !dbg !134 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc28_16.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !139
// CHECK:STDOUT:   call void @"_COp.A.Main:Copy.Core"(ptr %return, ptr %.loc28_16.1.x), !dbg !139
// CHECK:STDOUT:   ret void, !dbg !140
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSet.C.Main.131dc4d951dcc868(ptr %self, ptr %x) #4 !dbg !142 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc31_9.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !147
// CHECK:STDOUT:   call void @"_COp.B.Main:Copy.Core"(ptr %.loc31_9.1.x, ptr %x), !dbg !148
// CHECK:STDOUT:   ret void, !dbg !149
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CGet.C.Main.131dc4d951dcc868(ptr sret({ ptr, ptr }) %return, ptr %self) #4 !dbg !151 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc28_16.1.x = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !156
// CHECK:STDOUT:   call void @"_COp.B.Main:Copy.Core"(ptr %return, ptr %.loc28_16.1.x), !dbg !156
// CHECK:STDOUT:   ret void, !dbg !157
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZN6Carbon4Main1AD2Ev, { 7, 6, 0, 2, 4, 1, 3, 5 }
// CHECK:STDOUT: uselistorder ptr @_ZN6Carbon4Main1BD2Ev, { 6, 5, 0, 2, 3, 1, 4 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.end.p0, { 11, 9, 7, 5, 3, 1, 10, 8, 6, 4, 2, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { inlinehint likely_module_local mustprogress nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { nounwind }
// CHECK:STDOUT: attributes #5 = { alwaysinline nounwind }
// CHECK:STDOUT: attributes #6 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!70}
// CHECK:STDOUT: !llvm.module.flags = !{!43, !44, !45, !46, !21, !22}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!49}
// CHECK:STDOUT:
// CHECK:STDOUT: !5 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !6 = !{!"omnipotent char", !5, i64 0}
// CHECK:STDOUT: !7 = !{!"any pointer", !6, i64 0}
// CHECK:STDOUT: !8 = !{!"p1 _ZTSN6Carbon4Main5EmptyE", !7, i64 0}
// CHECK:STDOUT: !9 = !{!"_ZTSN6Carbon4Main1AE", !8, i64 0}
// CHECK:STDOUT: !10 = !{!9, !8, i64 0}
// CHECK:STDOUT: !12 = !{!8, !8, i64 0}
// CHECK:STDOUT: !13 = !{i64 0, i64 8, !12}
// CHECK:STDOUT: !14 = !{!"_ZTSN6Carbon4Main1BE", !8, i64 0, !8, i64 8}
// CHECK:STDOUT: !15 = !{!14, !8, i64 0}
// CHECK:STDOUT: !16 = !{!14, !8, i64 8}
// CHECK:STDOUT: !18 = !{i64 0, i64 8, !12, i64 8, i64 8, !12}
// CHECK:STDOUT: !21 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !22 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !35 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !36 = !{!35}
// CHECK:STDOUT: !37 = !DISubroutineType(types: !36)
// CHECK:STDOUT: !43 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !44 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !45 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !46 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !47 = !{!"int", !6, i64 0}
// CHECK:STDOUT: !48 = !{!"__libc_errno", !47, i64 0}
// CHECK:STDOUT: !49 = !{!48, !47, i64 0}
// CHECK:STDOUT: !52 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !53 = !{null, !52}
// CHECK:STDOUT: !54 = !DISubroutineType(types: !53)
// CHECK:STDOUT: !67 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1AEEE", !7, i64 0}
// CHECK:STDOUT: !68 = !{!67, !67, i64 0}
// CHECK:STDOUT: !69 = !DIFile(filename: "generic_class_multiple_specializations.carbon", directory: "")
// CHECK:STDOUT: !70 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !69, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !71 = !{!52, !52}
// CHECK:STDOUT: !72 = !DISubroutineType(types: !71)
// CHECK:STDOUT: !73 = !{null, !52, !52}
// CHECK:STDOUT: !74 = !DISubroutineType(types: !73)
// CHECK:STDOUT: !75 = distinct !DISubprogram(name: "Op", linkageName: "_COp.A.Main:Copy.Core", scope: null, file: !69, line: 9, type: !72, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !83)
// CHECK:STDOUT: !76 = !DILocalVariable(arg: 1, scope: !75, type: !52)
// CHECK:STDOUT: !80 = !DILocation(line: 10, column: 20, scope: !75)
// CHECK:STDOUT: !81 = !DILocation(line: 10, column: 14, scope: !75)
// CHECK:STDOUT: !82 = !DILocation(line: 10, column: 7, scope: !75)
// CHECK:STDOUT: !83 = !{!76}
// CHECK:STDOUT: !84 = distinct !DISubprogram(name: "Op", linkageName: "_COp.B.Main:Copy.Core", scope: null, file: !69, line: 19, type: !72, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !93)
// CHECK:STDOUT: !85 = !DILocalVariable(arg: 1, scope: !84, type: !52)
// CHECK:STDOUT: !89 = !DILocation(line: 20, column: 20, scope: !84)
// CHECK:STDOUT: !90 = !DILocation(line: 20, column: 33, scope: !84)
// CHECK:STDOUT: !91 = !DILocation(line: 20, column: 14, scope: !84)
// CHECK:STDOUT: !92 = !DILocation(line: 20, column: 7, scope: !84)
// CHECK:STDOUT: !93 = !{!85}
// CHECK:STDOUT: !94 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.A.Main", scope: null, file: !69, line: 6, type: !54, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !97)
// CHECK:STDOUT: !95 = !DILocalVariable(arg: 1, scope: !94, type: !52)
// CHECK:STDOUT: !96 = !DILocation(line: 6, column: 1, scope: !94)
// CHECK:STDOUT: !97 = !{!95}
// CHECK:STDOUT: !98 = distinct !DISubprogram(name: "Set", linkageName: "_CSet:cpp_thunk.C.Main.629541006a32228c", scope: null, file: !69, line: 30, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !102)
// CHECK:STDOUT: !99 = !DILocalVariable(arg: 1, scope: !98, type: !52)
// CHECK:STDOUT: !100 = !DILocalVariable(arg: 2, scope: !98, type: !52)
// CHECK:STDOUT: !101 = !DILocation(line: 30, column: 3, scope: !98)
// CHECK:STDOUT: !102 = !{!99, !100}
// CHECK:STDOUT: !103 = distinct !DISubprogram(name: "Get", linkageName: "_CGet:cpp_thunk.C.Main.629541006a32228c", scope: null, file: !69, line: 27, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !107)
// CHECK:STDOUT: !104 = !DILocalVariable(arg: 1, scope: !103, type: !52)
// CHECK:STDOUT: !105 = !DILocalVariable(arg: 2, scope: !103, type: !52)
// CHECK:STDOUT: !106 = !DILocation(line: 27, column: 3, scope: !103)
// CHECK:STDOUT: !107 = !{!104, !105}
// CHECK:STDOUT: !108 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.B.Main", scope: null, file: !69, line: 15, type: !54, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !111)
// CHECK:STDOUT: !109 = !DILocalVariable(arg: 1, scope: !108, type: !52)
// CHECK:STDOUT: !110 = !DILocation(line: 15, column: 1, scope: !108)
// CHECK:STDOUT: !111 = !{!109}
// CHECK:STDOUT: !112 = distinct !DISubprogram(name: "Set", linkageName: "_CSet:cpp_thunk.C.Main.131dc4d951dcc868", scope: null, file: !69, line: 30, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !116)
// CHECK:STDOUT: !113 = !DILocalVariable(arg: 1, scope: !112, type: !52)
// CHECK:STDOUT: !114 = !DILocalVariable(arg: 2, scope: !112, type: !52)
// CHECK:STDOUT: !115 = !DILocation(line: 30, column: 3, scope: !112)
// CHECK:STDOUT: !116 = !{!113, !114}
// CHECK:STDOUT: !117 = distinct !DISubprogram(name: "Get", linkageName: "_CGet:cpp_thunk.C.Main.131dc4d951dcc868", scope: null, file: !69, line: 27, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !121)
// CHECK:STDOUT: !118 = !DILocalVariable(arg: 1, scope: !117, type: !52)
// CHECK:STDOUT: !119 = !DILocalVariable(arg: 2, scope: !117, type: !52)
// CHECK:STDOUT: !120 = !DILocation(line: 27, column: 3, scope: !117)
// CHECK:STDOUT: !121 = !{!118, !119}
// CHECK:STDOUT: !122 = distinct !DISubprogram(name: "Run", linkageName: "main", scope: null, file: !69, line: 51, type: !37, spFlags: DISPFlagDefinition, unit: !70)
// CHECK:STDOUT: !123 = !DILocation(line: 52, column: 3, scope: !122)
// CHECK:STDOUT: !124 = !DILocation(line: 51, column: 1, scope: !122)
// CHECK:STDOUT: !125 = distinct !DISubprogram(name: "Set", linkageName: "_CSet.C.Main.629541006a32228c", scope: null, file: !69, line: 30, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !133)
// CHECK:STDOUT: !126 = !DILocalVariable(arg: 1, scope: !125, type: !52)
// CHECK:STDOUT: !127 = !DILocalVariable(arg: 2, scope: !125, type: !52)
// CHECK:STDOUT: !130 = !DILocation(line: 31, column: 5, scope: !125)
// CHECK:STDOUT: !131 = !DILocation(line: 31, column: 14, scope: !125)
// CHECK:STDOUT: !132 = !DILocation(line: 30, column: 3, scope: !125)
// CHECK:STDOUT: !133 = !{!126, !127}
// CHECK:STDOUT: !134 = distinct !DISubprogram(name: "Get", linkageName: "_CGet.C.Main.629541006a32228c", scope: null, file: !69, line: 27, type: !72, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !141)
// CHECK:STDOUT: !135 = !DILocalVariable(arg: 1, scope: !134, type: !52)
// CHECK:STDOUT: !139 = !DILocation(line: 28, column: 12, scope: !134)
// CHECK:STDOUT: !140 = !DILocation(line: 28, column: 5, scope: !134)
// CHECK:STDOUT: !141 = !{!135}
// CHECK:STDOUT: !142 = distinct !DISubprogram(name: "Set", linkageName: "_CSet.C.Main.131dc4d951dcc868", scope: null, file: !69, line: 30, type: !74, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !150)
// CHECK:STDOUT: !143 = !DILocalVariable(arg: 1, scope: !142, type: !52)
// CHECK:STDOUT: !144 = !DILocalVariable(arg: 2, scope: !142, type: !52)
// CHECK:STDOUT: !147 = !DILocation(line: 31, column: 5, scope: !142)
// CHECK:STDOUT: !148 = !DILocation(line: 31, column: 14, scope: !142)
// CHECK:STDOUT: !149 = !DILocation(line: 30, column: 3, scope: !142)
// CHECK:STDOUT: !150 = !{!143, !144}
// CHECK:STDOUT: !151 = distinct !DISubprogram(name: "Get", linkageName: "_CGet.C.Main.131dc4d951dcc868", scope: null, file: !69, line: 27, type: !72, spFlags: DISPFlagDefinition, unit: !70, retainedNodes: !158)
// CHECK:STDOUT: !152 = !DILocalVariable(arg: 1, scope: !151, type: !52)
// CHECK:STDOUT: !156 = !DILocation(line: 28, column: 12, scope: !151)
// CHECK:STDOUT: !157 = !DILocation(line: 28, column: 5, scope: !151)
// CHECK:STDOUT: !158 = !{!152}
// CHECK:STDOUT: !159 = !{!"p1 _ZTSN6Carbon4Main1AE", !7, i64 0}
// CHECK:STDOUT: !160 = !{!159, !159, i64 0}
// CHECK:STDOUT: !161 = !{!"p1 _ZTSN6Carbon4Main1CINS0_1BEEE", !7, i64 0}
// CHECK:STDOUT: !162 = !{!161, !161, i64 0}
// CHECK:STDOUT: !163 = !{!"p1 _ZTSN6Carbon4Main1BE", !7, i64 0}
// CHECK:STDOUT: !164 = !{!163, !163, i64 0}
// CHECK:STDOUT:
