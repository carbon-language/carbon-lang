// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Checks that Carbon's global constructor (used to initialize exported default
// argument storage) and Clang's C++ dynamic global initializers are combined
// into a single `@llvm.global_ctors` variable.
//
// ARGS: clang --carbon-input=math.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -O0 -Qn -o - main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_default_arg_and_global_init.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_default_arg_and_global_init.cpp

// --- math.carbon

package Math;

fn Add(x: i32, delta: i32 = 10) -> i32 {
  return x + delta;
}

// --- main.cpp

int InitGlobal();
int cpp_global = InitGlobal();

int CallWithDefault(int x) {
  return Carbon::Math::Add(x);
}

// CHECK:STDOUT: ; ModuleID = 'main.cpp'
// CHECK:STDOUT: source_filename = "main.cpp"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: @cpp_global = dso_local global i32 0, align 4
// CHECK:STDOUT: @_C__carbon_default_value__CAdd.Math_1.Main = global i32 0, align 4
// CHECK:STDOUT: @llvm.global_ctors = appending global [2 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @__carbon_register._C__global_init.Main, ptr null }, { i32, ptr, ptr } { i32 65535, ptr @_GLOBAL__sub_I_main.cpp, ptr null }]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline uwtable
// CHECK:STDOUT: define internal void @__cxx_global_var_init() #0 section ".text.startup" {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %call = call noundef i32 @_Z10InitGlobalv()
// CHECK:STDOUT:   store i32 %call, ptr @cpp_global, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare noundef i32 @_Z10InitGlobalv() #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef i32 @_Z15CallWithDefaulti(i32 noundef %x) #2 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca i32, align 4
// CHECK:STDOUT:   %.addr.i = alloca i32, align 4
// CHECK:STDOUT:   %.addr1.i = alloca i32, align 4
// CHECK:STDOUT:   %x.addr = alloca i32, align 4
// CHECK:STDOUT:   store i32 %x, ptr %x.addr, align 4
// CHECK:STDOUT:   %0 = load i32, ptr %x.addr, align 4
// CHECK:STDOUT:   %1 = load i32, ptr @_C__carbon_default_value__CAdd.Math_1.Main, align 4
// CHECK:STDOUT:   store i32 %0, ptr %.addr.i, align 4
// CHECK:STDOUT:   store i32 %1, ptr %.addr1.i, align 4
// CHECK:STDOUT:   call void @_CAdd__carbon_thunk.Math(ptr noundef nonnull align 4 dereferenceable(4) %.addr.i, ptr noundef nonnull align 4 dereferenceable(4) %.addr1.i, ptr noundef nonnull align 4 dereferenceable(4) %retval.i)
// CHECK:STDOUT:   %2 = load i32, ptr %retval.i, align 4
// CHECK:STDOUT:   ret i32 %2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @_CAdd.Math(i32, i32)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CAdd__carbon_thunk.Math(ptr noundef nonnull align 4 dereferenceable(4) %_, ptr noundef nonnull align 4 dereferenceable(4) %_1, ptr noundef nonnull align 4 dereferenceable(4) %_2) #3 {
// CHECK:STDOUT:   %1 = load i32, ptr %_, align 4
// CHECK:STDOUT:   %2 = load i32, ptr %_1, align 4
// CHECK:STDOUT:   %3 = call i32 @_CAdd.Math(i32 %1, i32 %2)
// CHECK:STDOUT:   store i32 %3, ptr %_2, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define internal void @_C__global_init.Main() #3 {
// CHECK:STDOUT:   store i32 10, ptr @_C__carbon_default_value__CAdd.Math_1.Main, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline nounwind optnone uwtable
// CHECK:STDOUT: define internal void @__carbon_register._C__global_init.Main() #4 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_C__global_init.Main() #5
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline uwtable
// CHECK:STDOUT: define internal void @_GLOBAL__sub_I_main.cpp() #0 section ".text.startup" {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @__cxx_global_var_init()
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { noinline uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #2 = { mustprogress noinline optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { noinline nounwind optnone "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #4 = { mustprogress noinline nounwind optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #5 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.module.flags = !{!0, !1, !2, !3, !4}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !1 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !2 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !3 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !4 = !{i32 7, !"frame-pointer", i32 2}
