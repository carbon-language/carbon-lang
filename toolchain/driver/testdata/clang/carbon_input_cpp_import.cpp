// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: clang --carbon-input=geo.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -O0 -Qn -o - main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_cpp_import.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_cpp_import.cpp

// --- vec.h

#pragma once

struct Vec {
  int x;
  int y;
};

inline auto Dot(const Vec& a, const Vec& b) -> int {
  return a.x * b.x + a.y * b.y;
}

// --- geo.carbon

package Geo;

import Cpp library "vec.h";

fn LengthSquared(v: Cpp.Vec) -> i32 {
  return Cpp.Dot(v, v);
}

// --- main.cpp

#include "vec.h"

int Use() {
  Vec v = {3, 4};
  return Carbon::Geo::LengthSquared(v);
}

// CHECK:STDOUT: ; ModuleID = 'main.cpp'
// CHECK:STDOUT: source_filename = "main.cpp"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %struct.Vec = type { i32, i32 }
// CHECK:STDOUT:
// CHECK:STDOUT: @__const._Z3Usev.v = private unnamed_addr constant %struct.Vec { i32 3, i32 4 }, align 4
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef i32 @_Z3Usev() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca i32, align 4
// CHECK:STDOUT:   %0 = alloca %struct.Vec, align 4
// CHECK:STDOUT:   %v = alloca %struct.Vec, align 4
// CHECK:STDOUT:   %agg.tmp = alloca %struct.Vec, align 4
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %v, ptr align 4 @__const._Z3Usev.v, i64 8, i1 false)
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %agg.tmp, ptr align 4 %v, i64 8, i1 false)
// CHECK:STDOUT:   %1 = load i64, ptr %agg.tmp, align 4
// CHECK:STDOUT:   store i64 %1, ptr %0, align 4
// CHECK:STDOUT:   call void @_CLengthSquared__carbon_thunk.Geo(ptr noundef nonnull align 4 dereferenceable(8) %0, ptr noundef nonnull align 4 dereferenceable(4) %retval.i)
// CHECK:STDOUT:   %2 = load i32, ptr %retval.i, align 4
// CHECK:STDOUT:   ret i32 %2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @_CLengthSquared.Geo(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CLengthSquared__carbon_thunk.Geo(ptr noundef nonnull align 4 dereferenceable(8) %_, ptr noundef nonnull align 4 dereferenceable(4) %_1) #2 {
// CHECK:STDOUT:   %1 = call i32 @_CLengthSquared.Geo(ptr %_)
// CHECK:STDOUT:   store i32 %1, ptr %_1, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress noinline optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { noinline nounwind optnone "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.module.flags = !{!0, !1, !2, !3, !4}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !1 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !2 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !3 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !4 = !{i32 7, !"frame-pointer", i32 2}
