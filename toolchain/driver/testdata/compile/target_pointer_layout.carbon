// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// ARGS: compile --target=x86_64-unknown-linux-gnu --clang-arg=-m32 --phase=lower --dump-llvm-ir --no-debug-info --exclude-dump-file-prefix=%{core} %s
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/compile/target_pointer_layout.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/compile/target_pointer_layout.carbon

// On i386 each pointer occupies four bytes, including in an array element.
fn Second(p: array({.pointer: i32*, .tag: i32}, 2)*) -> i32 {
  return (*p)[1].tag;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'target_pointer_layout.carbon'
// CHECK:STDOUT: source_filename = "target_pointer_layout.carbon"
// CHECK:STDOUT: target datalayout = "e-m:e-p:32:32-p270:32:32-p271:32:32-p272:64:64-i128:128-f64:32:64-f80:32-n8:16:32-S128"
// CHECK:STDOUT: target triple = "i386-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSecond.Main(ptr %p) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc15_16.array.index = getelementptr inbounds i8, ptr %p, i32 8
// CHECK:STDOUT:   %.loc15_17.1.tag = getelementptr inbounds nuw i8, ptr %.loc15_16.array.index, i32 4
// CHECK:STDOUT:   %.loc15_17.2 = load i32, ptr %.loc15_17.1.tag, align 4
// CHECK:STDOUT:   ret i32 %.loc15_17.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
