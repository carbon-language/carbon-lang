// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
// EXTRA-ARGS: --no-debug-info
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/class/constant_aggregate.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/class/constant_aggregate.carbon
// In-place copies of constants store the nested class inline.
class Element {
  var value: i32;
}

fn TupleValues() -> (i32, i32) {
  var t: (Element, i32) = ({.value = 3} as Element, 4);
  return (t.0.value, t.1);
}

fn StructValues() -> (i32, i32) {
  var s: {.scalar: i32, .item: Element} = {
      .scalar = 5, .item = {.value = 6} as Element};
  return (s.item.value, s.scalar);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'constant_aggregate.carbon'
// CHECK:STDOUT: source_filename = "constant_aggregate.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @tuple.344.loc19_3 = internal constant { { i32 }, i32 } { { i32 } { i32 3 }, i32 4 }
// CHECK:STDOUT: @struct.4a9.loc24_3 = internal constant { i32, { i32 } } { i32 5, { i32 } { i32 6 } }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTupleValues.Main(ptr sret({ i32, i32 }) %return) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %t.var = alloca { { i32 }, i32 }, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %t.var)
// CHECK:STDOUT:   %tuple.elem0.loc19.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 0
// CHECK:STDOUT:   %.loc19_39.3.value = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc19.tuple.elem, i64 0
// CHECK:STDOUT:   %tuple.elem1.loc19.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 4
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %t.var, ptr align 4 @tuple.344.loc19_3, i64 8, i1 false)
// CHECK:STDOUT:   %tuple.elem0.loc20_12.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 0
// CHECK:STDOUT:   %.loc20_14.1.value = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc20_12.tuple.elem, i64 0
// CHECK:STDOUT:   %tuple.elem1.loc20_23.tuple.elem = getelementptr inbounds nuw i8, ptr %t.var, i64 4
// CHECK:STDOUT:   %.loc20_14.2 = load i32, ptr %.loc20_14.1.value, align 4
// CHECK:STDOUT:   %tuple.elem0.loc20_25.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0
// CHECK:STDOUT:   store i32 %.loc20_14.2, ptr %tuple.elem0.loc20_25.tuple.elem, align 4
// CHECK:STDOUT:   %.loc20_23 = load i32, ptr %tuple.elem1.loc20_23.tuple.elem, align 4
// CHECK:STDOUT:   %tuple.elem1.loc20_25.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4
// CHECK:STDOUT:   store i32 %.loc20_23, ptr %tuple.elem1.loc20_25.tuple.elem, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CStructValues.Main(ptr sret({ i32, i32 }) %return) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %s.var = alloca { i32, { i32 } }, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var)
// CHECK:STDOUT:   %.loc25_51.1.item = getelementptr inbounds nuw i8, ptr %s.var, i64 4
// CHECK:STDOUT:   %.loc25_39.3.value = getelementptr inbounds nuw i8, ptr %.loc25_51.1.item, i64 0
// CHECK:STDOUT:   %.loc25_51.4.scalar = getelementptr inbounds nuw i8, ptr %s.var, i64 0
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %s.var, ptr align 4 @struct.4a9.loc24_3, i64 8, i1 false)
// CHECK:STDOUT:   %.loc26_12.item = getelementptr inbounds nuw i8, ptr %s.var, i64 4
// CHECK:STDOUT:   %.loc26_17.1.value = getelementptr inbounds nuw i8, ptr %.loc26_12.item, i64 0
// CHECK:STDOUT:   %.loc26_26.1.scalar = getelementptr inbounds nuw i8, ptr %s.var, i64 0
// CHECK:STDOUT:   %.loc26_17.2 = load i32, ptr %.loc26_17.1.value, align 4
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0
// CHECK:STDOUT:   store i32 %.loc26_17.2, ptr %tuple.elem0.tuple.elem, align 4
// CHECK:STDOUT:   %.loc26_26.2 = load i32, ptr %.loc26_26.1.scalar, align 4
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4
// CHECK:STDOUT:   store i32 %.loc26_26.2, ptr %tuple.elem1.tuple.elem, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
