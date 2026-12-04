// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
// EXTRA-ARGS: --no-debug-info
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/call/constant_aggregate_param.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/call/constant_aggregate_param.carbon

class Item {
  var n: i32;
}

fn TupleFields(t: (Item, i32)) -> (i32, i32) {
  return (t.0.n, t.1);
}

fn StructFields(s: {.item: Item, .marker: i32}) -> (i32, i32) {
  return (s.item.n, s.marker);
}

fn SingleTupleField(t: (Item,)) -> i32 {
  return t.0.n;
}

fn SingleStructField(s: {.item: Item}) -> i32 {
  return s.item.n;
}

let Global: {.item: Item, .marker: i32} =
    {.item = {.n = 8} as Item, .marker = 9};

fn Main() {
  var unused stored: (Item, i32) = ({.n = 3} as Item, 7);
  TupleFields(({.n = 3} as Item, 7));
  let by_value: {.item: Item, .marker: i32} =
      {.item = {.n = 4} as Item, .marker = 9};
  StructFields(by_value);
  StructFields(Global);
  var unused single: (Item,) = ({.n = 5} as Item,);
  SingleTupleField(({.n = 5} as Item,));
  SingleStructField({.item = {.n = 6} as Item});
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'constant_aggregate_param.carbon'
// CHECK:STDOUT: source_filename = "constant_aggregate_param.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Item.val.7fc = internal constant { i32 } { i32 8 }
// CHECK:STDOUT: @Item.val.d90 = internal constant { i32 } { i32 3 }
// CHECK:STDOUT: @Item.val.b59 = internal constant { i32 } { i32 4 }
// CHECK:STDOUT: @Item.val.655 = internal constant { i32 } { i32 5 }
// CHECK:STDOUT: @Item.val.cec = internal constant { i32 } { i32 6 }
// CHECK:STDOUT: @_CGlobal.Main = constant <{ ptr, i32 }> <{ ptr @Item.val.7fc.Global, i32 9 }>, align 8
// CHECK:STDOUT: @Item.val.7fc.Global = internal constant { i32 } { i32 8 }
// CHECK:STDOUT: @tuple.006.loc38_3 = internal constant { { i32 }, i32 } { { i32 } { i32 3 }, i32 7 }
// CHECK:STDOUT: @Item.val.d90.loc39_35.4 = internal constant { i32 } { i32 3 }
// CHECK:STDOUT: @tuple.006.loc39_35.4 = internal constant <{ ptr, i32 }> <{ ptr @Item.val.d90.loc39_35.4, i32 7 }>, align 8
// CHECK:STDOUT: @Item.val.b59.loc41_45.4 = internal constant { i32 } { i32 4 }
// CHECK:STDOUT: @struct.dee.loc41_45.4 = internal constant <{ ptr, i32 }> <{ ptr @Item.val.b59.loc41_45.4, i32 9 }>, align 8
// CHECK:STDOUT: @Item.val.655.loc45_38.2 = internal constant { i32 } { i32 5 }
// CHECK:STDOUT: @Item.val.cec.loc46_46.2 = internal constant { i32 } { i32 6 }
// CHECK:STDOUT: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @_C__global_init.Main, ptr null }]
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTupleFields.Main(ptr sret({ i32, i32 }) %return, ptr %t) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %tuple.elem0.loc19_12.tuple.elem = getelementptr inbounds nuw i8, ptr %t, i64 0
// CHECK:STDOUT:   %tuple.elem0.loc19_12.tuple.elem.load = load ptr, ptr %tuple.elem0.loc19_12.tuple.elem, align 8
// CHECK:STDOUT:   %.loc19_14.1.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc19_12.tuple.elem.load, i64 0
// CHECK:STDOUT:   %.loc19_14.2 = load i32, ptr %.loc19_14.1.n, align 4
// CHECK:STDOUT:   %tuple.elem1.loc19_19.tuple.elem = getelementptr inbounds nuw i8, ptr %t, i64 8
// CHECK:STDOUT:   %tuple.elem1.loc19_19.tuple.elem.load = load i32, ptr %tuple.elem1.loc19_19.tuple.elem, align 4
// CHECK:STDOUT:   %tuple.elem0.loc19_21.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0
// CHECK:STDOUT:   store i32 %.loc19_14.2, ptr %tuple.elem0.loc19_21.tuple.elem, align 4
// CHECK:STDOUT:   %tuple.elem1.loc19_21.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4
// CHECK:STDOUT:   store i32 %tuple.elem1.loc19_19.tuple.elem.load, ptr %tuple.elem1.loc19_21.tuple.elem, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CStructFields.Main(ptr sret({ i32, i32 }) %return, ptr %s) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc23_12.item = getelementptr inbounds nuw i8, ptr %s, i64 0
// CHECK:STDOUT:   %.loc23_12.item.load = load ptr, ptr %.loc23_12.item, align 8
// CHECK:STDOUT:   %.loc23_17.1.n = getelementptr inbounds nuw i8, ptr %.loc23_12.item.load, i64 0
// CHECK:STDOUT:   %.loc23_17.2 = load i32, ptr %.loc23_17.1.n, align 4
// CHECK:STDOUT:   %.loc23_22.marker = getelementptr inbounds nuw i8, ptr %s, i64 8
// CHECK:STDOUT:   %.loc23_22.marker.load = load i32, ptr %.loc23_22.marker, align 4
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 0
// CHECK:STDOUT:   store i32 %.loc23_17.2, ptr %tuple.elem0.tuple.elem, align 4
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %return, i64 4
// CHECK:STDOUT:   store i32 %.loc23_22.marker.load, ptr %tuple.elem1.tuple.elem, align 4
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSingleTupleField.Main({ ptr } %t) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %tuple.elem0.tuple.elem = extractvalue { ptr } %t, 0
// CHECK:STDOUT:   %.loc27_13.1.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.tuple.elem, i64 0
// CHECK:STDOUT:   %.loc27_13.2 = load i32, ptr %.loc27_13.1.n, align 4
// CHECK:STDOUT:   ret i32 %.loc27_13.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CSingleStructField.Main({ ptr } %s) #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc31_11.item = extractvalue { ptr } %s, 0
// CHECK:STDOUT:   %.loc31_16.1.n = getelementptr inbounds nuw i8, ptr %.loc31_11.item, i64 0
// CHECK:STDOUT:   %.loc31_16.2 = load i32, ptr %.loc31_16.1.n, align 4
// CHECK:STDOUT:   ret i32 %.loc31_16.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMain.Main() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %stored.var = alloca { { i32 }, i32 }, align 4
// CHECK:STDOUT:   %.loc39_23.3.temp = alloca { i32 }, align 4
// CHECK:STDOUT:   %.loc39_36.1.temp = alloca { i32, i32 }, align 4
// CHECK:STDOUT:   %.loc41_23.3.temp = alloca { i32 }, align 4
// CHECK:STDOUT:   %.loc42_24.1.temp = alloca { i32, i32 }, align 4
// CHECK:STDOUT:   %.loc43_22.1.temp = alloca { i32, i32 }, align 4
// CHECK:STDOUT:   %single.var = alloca { { i32 } }, align 4
// CHECK:STDOUT:   %.loc45_28.3.temp = alloca { i32 }, align 4
// CHECK:STDOUT:   %.loc46_37.3.temp = alloca { i32 }, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %stored.var)
// CHECK:STDOUT:   %tuple.elem0.loc38.tuple.elem = getelementptr inbounds nuw i8, ptr %stored.var, i64 0
// CHECK:STDOUT:   %.loc38_44.3.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc38.tuple.elem, i64 0
// CHECK:STDOUT:   %tuple.elem1.tuple.elem = getelementptr inbounds nuw i8, ptr %stored.var, i64 4
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %stored.var, ptr align 4 @tuple.006.loc38_3, i64 8, i1 false)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc39_23.3.temp)
// CHECK:STDOUT:   %.loc39_23.4.n = getelementptr inbounds nuw i8, ptr %.loc39_23.3.temp, i64 0
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc39_36.1.temp)
// CHECK:STDOUT:   call void @_CTupleFields.Main(ptr %.loc39_36.1.temp, ptr @tuple.006.loc39_35.4)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc41_23.3.temp)
// CHECK:STDOUT:   %.loc41_23.4.n = getelementptr inbounds nuw i8, ptr %.loc41_23.3.temp, i64 0
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc42_24.1.temp)
// CHECK:STDOUT:   call void @_CStructFields.Main(ptr %.loc42_24.1.temp, ptr @struct.dee.loc41_45.4)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc43_22.1.temp)
// CHECK:STDOUT:   call void @_CStructFields.Main(ptr %.loc43_22.1.temp, ptr @_CGlobal.Main)
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %single.var)
// CHECK:STDOUT:   %tuple.elem0.loc44.tuple.elem = getelementptr inbounds nuw i8, ptr %single.var, i64 0
// CHECK:STDOUT:   %.loc44_40.3.n = getelementptr inbounds nuw i8, ptr %tuple.elem0.loc44.tuple.elem, i64 0
// CHECK:STDOUT:   store { { i32 } } { { i32 } { i32 5 } }, ptr %single.var, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc45_28.3.temp)
// CHECK:STDOUT:   %.loc45_28.4.n = getelementptr inbounds nuw i8, ptr %.loc45_28.3.temp, i64 0
// CHECK:STDOUT:   %SingleTupleField.call = call i32 @_CSingleTupleField.Main({ ptr } { ptr @Item.val.655.loc45_38.2 })
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc46_37.3.temp)
// CHECK:STDOUT:   %.loc46_37.4.n = getelementptr inbounds nuw i8, ptr %.loc46_37.3.temp, i64 0
// CHECK:STDOUT:   %SingleStructField.call = call i32 @_CSingleStructField.Main({ ptr } { ptr @Item.val.cec.loc46_46.2 })
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define internal void @_C__global_init.Main() #0 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc35_21.3.temp = alloca { i32 }, align 4
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc35_21.3.temp)
// CHECK:STDOUT:   %.loc35_21.4.n = getelementptr inbounds nuw i8, ptr %.loc35_21.3.temp, i64 0
// CHECK:STDOUT:   ret void
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder { i32 } { i32 3 }, { 0, 2, 1 }
// CHECK:STDOUT: uselistorder { i32 } { i32 5 }, { 2, 0, 1 }
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 9, 8, 7, 6, 5, 4, 3, 2, 1 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
