// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -O0 -Qn -o - main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input.cpp

// --- geometry.carbon

package Geometry;

class Point {
  var x: i32;
  var y: i32;
}

fn ManhattanLength(p: Point*) -> i32 {
  return p->x + p->y;
}

fn Square(n: i32) -> i32 {
  return n * n;
}

// --- main.cpp

int UsePoint(Carbon::Geometry::Point* p) {
  return Carbon::Geometry::ManhattanLength(p);
}

int UseSquare() {
  return Carbon::Geometry::Square(7);
}

// CHECK:STDOUT: ; ModuleID = 'main.cpp'
// CHECK:STDOUT: source_filename = "main.cpp"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef i32 @_Z8UsePointPN6Carbon8Geometry5PointE(ptr noundef %p) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca i32, align 4
// CHECK:STDOUT:   %.addr.i = alloca ptr, align 8
// CHECK:STDOUT:   %p.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %p, ptr %p.addr, align 8
// CHECK:STDOUT:   %0 = load ptr, ptr %p.addr, align 8
// CHECK:STDOUT:   store ptr %0, ptr %.addr.i, align 8
// CHECK:STDOUT:   call void @_CManhattanLength__carbon_thunk.Geometry(ptr noundef nonnull align 8 dereferenceable(8) %.addr.i, ptr noundef nonnull align 4 dereferenceable(4) %retval.i)
// CHECK:STDOUT:   %1 = load i32, ptr %retval.i, align 4
// CHECK:STDOUT:   ret i32 %1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef i32 @_Z9UseSquarev() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca i32, align 4
// CHECK:STDOUT:   %.addr.i = alloca i32, align 4
// CHECK:STDOUT:   store i32 7, ptr %.addr.i, align 4
// CHECK:STDOUT:   call void @_CSquare__carbon_thunk.Geometry(ptr noundef nonnull align 4 dereferenceable(4) %.addr.i, ptr noundef nonnull align 4 dereferenceable(4) %retval.i)
// CHECK:STDOUT:   %0 = load i32, ptr %retval.i, align 4
// CHECK:STDOUT:   ret i32 %0
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @_CManhattanLength.Geometry(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CManhattanLength__carbon_thunk.Geometry(ptr noundef nonnull align 8 dereferenceable(8) %_, ptr noundef nonnull align 4 dereferenceable(4) %_1) #1 {
// CHECK:STDOUT:   %1 = load ptr, ptr %_, align 8
// CHECK:STDOUT:   %2 = call i32 @_CManhattanLength.Geometry(ptr %1)
// CHECK:STDOUT:   store i32 %2, ptr %_1, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @_CSquare.Geometry(i32)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CSquare__carbon_thunk.Geometry(ptr noundef nonnull align 4 dereferenceable(4) %_, ptr noundef nonnull align 4 dereferenceable(4) %_1) #1 {
// CHECK:STDOUT:   %1 = load i32, ptr %_, align 4
// CHECK:STDOUT:   %2 = call i32 @_CSquare.Geometry(i32 %1)
// CHECK:STDOUT:   store i32 %2, ptr %_1, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress noinline optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { noinline nounwind optnone "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.module.flags = !{!0, !1, !2, !3, !4}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !1 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !2 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !3 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !4 = !{i32 7, !"frame-pointer", i32 2}
