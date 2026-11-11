// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Checks importing a named library in a package (`package ... library "..."`)
// and instantiating a Carbon generic function from C++.
//
// ARGS: clang --carbon-input=shapes.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -O0 -Qn -o - main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_named_library_and_generic.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_named_library_and_generic.cpp

// --- shapes.carbon

package Geometry library "shapes";

fn Identity[T: type](x: T*) -> T* {
  return x;
}

// --- main.cpp

int* PassThrough(int* p) {
  return Carbon::Geometry::Identity(p);
}

// CHECK:STDOUT: ; ModuleID = 'main.cpp'
// CHECK:STDOUT: source_filename = "main.cpp"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef ptr @_Z11PassThroughPi(ptr noundef %p) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca ptr, align 8
// CHECK:STDOUT:   %.addr.i = alloca ptr, align 8
// CHECK:STDOUT:   %p.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %p, ptr %p.addr, align 8
// CHECK:STDOUT:   %0 = load ptr, ptr %p.addr, align 8
// CHECK:STDOUT:   store ptr %0, ptr %.addr.i, align 8
// CHECK:STDOUT:   call void @_CIdentity__carbon_thunk.0f104dc3f7614a32.Geometry(ptr noundef nonnull align 8 dereferenceable(8) %.addr.i, ptr noundef nonnull align 8 dereferenceable(8) %retval.i)
// CHECK:STDOUT:   %1 = load ptr, ptr %retval.i, align 8
// CHECK:STDOUT:   ret ptr %1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CIdentity__carbon_thunk.0f104dc3f7614a32.Geometry(ptr noundef nonnull align 8 dereferenceable(8) %_, ptr noundef nonnull align 8 dereferenceable(8) %_1) #1 {
// CHECK:STDOUT:   %1 = load ptr, ptr %_, align 8
// CHECK:STDOUT:   %2 = call ptr @_CIdentity.Geometry.55456748a8a2eb70(ptr %1)
// CHECK:STDOUT:   store ptr %2, ptr %_1, align 8
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr ptr @_CIdentity.Geometry.55456748a8a2eb70(ptr %x) #2 {
// CHECK:STDOUT:   ret ptr %x
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress noinline optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { noinline nounwind optnone "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #2 = { noinline nounwind optnone }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.module.flags = !{!0, !1, !2, !3, !4}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !1 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !2 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !3 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !4 = !{i32 7, !"frame-pointer", i32 2}
