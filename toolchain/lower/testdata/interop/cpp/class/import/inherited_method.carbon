// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
// EXTRA-ARGS: --no-debug-info
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/class/import/inherited_method.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/class/import/inherited_method.carbon

import Cpp inline '''
struct Base {
  Base(const Base&) = delete;
  int Read() const;
  void Write(int);
  virtual int Dynamic() const;
};
struct Left : virtual Base {};
struct Right : virtual Base {};
struct Prefix { virtual void Anchor(); };
struct Secondary : Prefix, Base {};
Left& GetLeft();
''';

fn FromLeft(ref l: Cpp.Left) -> i32 {
  l.Write(l.Read());
  return l.Dynamic();
}

// The same method requires a different receiver adjustment thunk.
fn FromRight(ref r: Cpp.Right) -> i32 { return r.Read(); }

fn FromReferenceResult() -> i32 { return Cpp.GetLeft().Read(); }

// Base is a non-primary, nonvirtual base with a fixed offset.
fn FromSecondary(ref d: Cpp.Secondary) -> i32 { return d.Read(); }

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'inherited_method.carbon'
// CHECK:STDOUT: source_filename = "inherited_method.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTV4Left = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTV5Right = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTV9Secondary = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTT4Left = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTI4Left = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTS4Left = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTT5Right = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTI5Right = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTS5Right = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTI9Secondary = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZTS9Secondary = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: @_ZTV4Left = linkonce_odr dso_local constant { [5 x ptr] } { [5 x ptr] [ptr null, ptr null, ptr null, ptr @_ZTI4Left, ptr @_ZNK4Base7DynamicEv] }, comdat, align 8
// CHECK:STDOUT: @_ZTV5Right = linkonce_odr dso_local constant { [5 x ptr] } { [5 x ptr] [ptr null, ptr null, ptr null, ptr @_ZTI5Right, ptr @_ZNK4Base7DynamicEv] }, comdat, align 8
// CHECK:STDOUT: @_ZTV9Secondary = linkonce_odr dso_local constant { [3 x ptr], [3 x ptr] } { [3 x ptr] [ptr null, ptr @_ZTI9Secondary, ptr @_ZN6Prefix6AnchorEv], [3 x ptr] [ptr inttoptr (i64 -8 to ptr), ptr @_ZTI9Secondary, ptr @_ZNK4Base7DynamicEv] }, comdat, align 8
// CHECK:STDOUT: @_ZTV4Base = available_externally constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr @_ZTI4Base, ptr @_ZNK4Base7DynamicEv] }, align 8
// CHECK:STDOUT: @_ZTV6Prefix = available_externally constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr @_ZTI6Prefix, ptr @_ZN6Prefix6AnchorEv] }, align 8
// CHECK:STDOUT: @_ZTT4Left = linkonce_odr dso_local unnamed_addr constant [2 x ptr] [ptr getelementptr inbounds inrange(-32, 8) (i8, ptr @_ZTV4Left, i64 32), ptr getelementptr inbounds inrange(-32, 8) (i8, ptr @_ZTV4Left, i64 32)], comdat, align 8
// CHECK:STDOUT: @_ZTI4Left = linkonce_odr dso_local constant { ptr, ptr, i32, i32, ptr, i64 } { ptr getelementptr inbounds (i8, ptr @_ZTVN10__cxxabiv121__vmi_class_type_infoE, i64 16), ptr @_ZTS4Left, i32 0, i32 1, ptr @_ZTI4Base, i64 -8189 }, comdat, align 8
// CHECK:STDOUT: @_ZTVN10__cxxabiv121__vmi_class_type_infoE = external global [0 x ptr]
// CHECK:STDOUT: @_ZTS4Left = linkonce_odr dso_local constant [6 x i8] c"4Left\00", comdat, align 1
// CHECK:STDOUT: @_ZTI4Base = external constant ptr
// CHECK:STDOUT: @_ZTT5Right = linkonce_odr dso_local unnamed_addr constant [2 x ptr] [ptr getelementptr inbounds inrange(-32, 8) (i8, ptr @_ZTV5Right, i64 32), ptr getelementptr inbounds inrange(-32, 8) (i8, ptr @_ZTV5Right, i64 32)], comdat, align 8
// CHECK:STDOUT: @_ZTI5Right = linkonce_odr dso_local constant { ptr, ptr, i32, i32, ptr, i64 } { ptr getelementptr inbounds (i8, ptr @_ZTVN10__cxxabiv121__vmi_class_type_infoE, i64 16), ptr @_ZTS5Right, i32 0, i32 1, ptr @_ZTI4Base, i64 -8189 }, comdat, align 8
// CHECK:STDOUT: @_ZTS5Right = linkonce_odr dso_local constant [7 x i8] c"5Right\00", comdat, align 1
// CHECK:STDOUT: @_ZTI9Secondary = linkonce_odr dso_local constant { ptr, ptr, i32, i32, ptr, i64, ptr, i64 } { ptr getelementptr inbounds (i8, ptr @_ZTVN10__cxxabiv121__vmi_class_type_infoE, i64 16), ptr @_ZTS9Secondary, i32 0, i32 2, ptr @_ZTI6Prefix, i64 2, ptr @_ZTI4Base, i64 2050 }, comdat, align 8
// CHECK:STDOUT: @_ZTS9Secondary = linkonce_odr dso_local constant [11 x i8] c"9Secondary\00", comdat, align 1
// CHECK:STDOUT: @_ZTI6Prefix = external constant ptr
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CFromLeft.Main(ptr %l) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Read__carbon_thunk.call = call i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS4Left._(ptr %l)
// CHECK:STDOUT:   call void @_ZN4Base5WriteEi.carbon_thunk._ZTS4Left.r_(ptr %l, i32 %Read__carbon_thunk.call)
// CHECK:STDOUT:   %Dynamic__carbon_thunk.call = call i32 @_ZNK4Base7DynamicEv.carbon_thunk._ZTS4Left._(ptr %l)
// CHECK:STDOUT:   ret i32 %Dynamic__carbon_thunk.call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK4Base7DynamicEv.carbon_thunk._(ptr noundef nonnull align 8 dereferenceable(8) %this) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !16
// CHECK:STDOUT:   %0 = load ptr, ptr %this.addr, align 8, !tbaa !16, !nonnull !18, !align !19
// CHECK:STDOUT:   %vtable = load ptr, ptr %0, align 8, !tbaa !21
// CHECK:STDOUT:   %vfn = getelementptr inbounds ptr, ptr %vtable, i64 0
// CHECK:STDOUT:   %1 = load ptr, ptr %vfn, align 8
// CHECK:STDOUT:   %call = call noundef i32 %1(ptr noundef nonnull align 8 dereferenceable(8) %0)
// CHECK:STDOUT:   ret i32 %call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS4Left._(ptr noundef nonnull align 8 dereferenceable(8) %this) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !23
// CHECK:STDOUT:   %0 = load ptr, ptr %this.addr, align 8, !tbaa !23, !nonnull !18, !align !19
// CHECK:STDOUT:   %vtable = load ptr, ptr %0, align 8, !tbaa !21
// CHECK:STDOUT:   %vbase.offset.ptr = getelementptr i8, ptr %vtable, i64 -32
// CHECK:STDOUT:   %vbase.offset = load i64, ptr %vbase.offset.ptr, align 8
// CHECK:STDOUT:   %add.ptr = getelementptr inbounds i8, ptr %0, i64 %vbase.offset
// CHECK:STDOUT:   %call = call noundef i32 @_ZNK4Base4ReadEv(ptr noundef nonnull align 8 dereferenceable(8) %add.ptr)
// CHECK:STDOUT:   ret i32 %call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal void @_ZN4Base5WriteEi.carbon_thunk._ZTS4Left.r_(ptr noundef nonnull align 8 dereferenceable(8) %this, i32 noundef %0) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   %.addr = alloca i32, align 4
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !23
// CHECK:STDOUT:   store i32 %0, ptr %.addr, align 4, !tbaa !26
// CHECK:STDOUT:   %1 = load ptr, ptr %this.addr, align 8, !tbaa !23, !nonnull !18, !align !19
// CHECK:STDOUT:   %vtable = load ptr, ptr %1, align 8, !tbaa !21
// CHECK:STDOUT:   %vbase.offset.ptr = getelementptr i8, ptr %vtable, i64 -32
// CHECK:STDOUT:   %vbase.offset = load i64, ptr %vbase.offset.ptr, align 8
// CHECK:STDOUT:   %add.ptr = getelementptr inbounds i8, ptr %1, i64 %vbase.offset
// CHECK:STDOUT:   %2 = load i32, ptr %.addr, align 4, !tbaa !26
// CHECK:STDOUT:   call void @_ZN4Base5WriteEi(ptr noundef nonnull align 8 dereferenceable(8) %add.ptr, i32 noundef %2)
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK4Base7DynamicEv.carbon_thunk._ZTS4Left._(ptr noundef nonnull align 8 dereferenceable(8) %this) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !23
// CHECK:STDOUT:   %0 = load ptr, ptr %this.addr, align 8, !tbaa !23, !nonnull !18, !align !19
// CHECK:STDOUT:   %vtable = load ptr, ptr %0, align 8, !tbaa !21
// CHECK:STDOUT:   %vbase.offset.ptr = getelementptr i8, ptr %vtable, i64 -32
// CHECK:STDOUT:   %vbase.offset = load i64, ptr %vbase.offset.ptr, align 8
// CHECK:STDOUT:   %add.ptr = getelementptr inbounds i8, ptr %0, i64 %vbase.offset
// CHECK:STDOUT:   %vtable1 = load ptr, ptr %add.ptr, align 8, !tbaa !21
// CHECK:STDOUT:   %vfn = getelementptr inbounds ptr, ptr %vtable1, i64 0
// CHECK:STDOUT:   %1 = load ptr, ptr %vfn, align 8
// CHECK:STDOUT:   %call = call noundef i32 %1(ptr noundef nonnull align 8 dereferenceable(8) %add.ptr)
// CHECK:STDOUT:   ret i32 %call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CFromRight.Main(ptr %r) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Read__carbon_thunk.call = call i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS5Right._(ptr %r)
// CHECK:STDOUT:   ret i32 %Read__carbon_thunk.call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS5Right._(ptr noundef nonnull align 8 dereferenceable(8) %this) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !28
// CHECK:STDOUT:   %0 = load ptr, ptr %this.addr, align 8, !tbaa !28, !nonnull !18, !align !19
// CHECK:STDOUT:   %vtable = load ptr, ptr %0, align 8, !tbaa !21
// CHECK:STDOUT:   %vbase.offset.ptr = getelementptr i8, ptr %vtable, i64 -32
// CHECK:STDOUT:   %vbase.offset = load i64, ptr %vbase.offset.ptr, align 8
// CHECK:STDOUT:   %add.ptr = getelementptr inbounds i8, ptr %0, i64 %vbase.offset
// CHECK:STDOUT:   %call = call noundef i32 @_ZNK4Base4ReadEv(ptr noundef nonnull align 8 dereferenceable(8) %add.ptr)
// CHECK:STDOUT:   ret i32 %call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CFromReferenceResult.Main() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %GetLeft.call = call ptr @_Z7GetLeftv()
// CHECK:STDOUT:   %Read__carbon_thunk.call = call i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS4Left._(ptr %GetLeft.call)
// CHECK:STDOUT:   ret i32 %Read__carbon_thunk.call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare noundef nonnull align 8 dereferenceable(8) ptr @_Z7GetLeftv() #2
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CFromSecondary.Main(ptr %d) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Read__carbon_thunk.call = call i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS9Secondary._(ptr %d)
// CHECK:STDOUT:   ret i32 %Read__carbon_thunk.call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_ZN6Prefix6AnchorEv(ptr noundef nonnull align 8 dereferenceable(8)) unnamed_addr #2
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline mustprogress uwtable
// CHECK:STDOUT: define internal noundef i32 @_ZNK4Base4ReadEv.carbon_thunk._ZTS9Secondary._(ptr noundef nonnull align 8 dereferenceable(16) %this) #1 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8, !tbaa !31
// CHECK:STDOUT:   %0 = load ptr, ptr %this.addr, align 8, !tbaa !31, !nonnull !18, !align !19
// CHECK:STDOUT:   %add.ptr = getelementptr inbounds i8, ptr %0, i64 8
// CHECK:STDOUT:   %call = call noundef i32 @_ZNK4Base4ReadEv(ptr noundef nonnull align 8 dereferenceable(8) %add.ptr)
// CHECK:STDOUT:   ret i32 %call
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare noundef i32 @_ZNK4Base7DynamicEv(ptr noundef nonnull align 8 dereferenceable(8)) unnamed_addr #2
// CHECK:STDOUT:
// CHECK:STDOUT: declare noundef i32 @_ZNK4Base4ReadEv(ptr noundef nonnull align 8 dereferenceable(8)) #2
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_ZN4Base5WriteEi(ptr noundef nonnull align 8 dereferenceable(8), i32 noundef) #2
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @_ZTI4Base, { 1, 2, 0, 3 }
// CHECK:STDOUT: uselistorder ptr @_ZTI9Secondary, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZN6Prefix6AnchorEv, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZNK4Base7DynamicEv, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_ZNK4Base4ReadEv, { 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { alwaysinline mustprogress uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #2 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.module.flags = !{!34, !35, !36, !37}
// CHECK:STDOUT: !llvm.errno.tbaa = !{!39}
// CHECK:STDOUT:
// CHECK:STDOUT: !12 = !{!"Simple C++ TBAA"}
// CHECK:STDOUT: !13 = !{!"omnipotent char", !12, i64 0}
// CHECK:STDOUT: !14 = !{!"any pointer", !13, i64 0}
// CHECK:STDOUT: !15 = !{!"p1 _ZTS4Base", !14, i64 0}
// CHECK:STDOUT: !16 = !{!15, !15, i64 0}
// CHECK:STDOUT: !18 = !{}
// CHECK:STDOUT: !19 = !{i64 8}
// CHECK:STDOUT: !20 = !{!"vtable pointer", !12, i64 0}
// CHECK:STDOUT: !21 = !{!20, !20, i64 0}
// CHECK:STDOUT: !22 = !{!"p1 _ZTS4Left", !14, i64 0}
// CHECK:STDOUT: !23 = !{!22, !22, i64 0}
// CHECK:STDOUT: !25 = !{!"int", !13, i64 0}
// CHECK:STDOUT: !26 = !{!25, !25, i64 0}
// CHECK:STDOUT: !27 = !{!"p1 _ZTS5Right", !14, i64 0}
// CHECK:STDOUT: !28 = !{!27, !27, i64 0}
// CHECK:STDOUT: !30 = !{!"p1 _ZTS9Secondary", !14, i64 0}
// CHECK:STDOUT: !31 = !{!30, !30, i64 0}
// CHECK:STDOUT: !34 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !35 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !36 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !37 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !38 = !{!"__libc_errno", !25, i64 0}
// CHECK:STDOUT: !39 = !{!38, !25, i64 0}
// CHECK:STDOUT:
