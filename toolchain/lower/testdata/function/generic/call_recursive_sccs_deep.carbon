// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// EXTRA-ARGS: --include-carbon-core
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_recursive_sccs_deep.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_recursive_sccs_deep.carbon

import Core library "io";
fn A[T: Core.Copy](x: T, count: i32) -> T;
fn B[T: Core.Copy](x: T, count: i32);
fn C[T: Core.Copy](x: T, count: i32);
fn D[T: Core.Copy](x: T, count: i32) -> T;
fn E[T: Core.Copy](x: T, count: i32) -> T;
fn F[T: Core.Copy](x: T, count: i32) -> T;

// Builds on `call_recursive_mutual.carbon` and `call_recursive_diamond.carbon`
// B-C form a mutually recursive SCC (strongly connected component), D-E-F-G
// form a diamond SCC.
// The two specifics for each of A, B, C, D, E, F, G with a pointer type could
// be deduplicated.
// E and F are also equivalent in the diamond, even though they are different
// generics. There is potential front-end ICF (identical code folding)
// optimization here, if the function fingerprint may infer deduplication
// when not including the two different generic_ids.

fn A[T: Core.Copy](x: T, count: i32) -> T {
  B(x, count);
  return D(x, count);
}

fn B[T: Core.Copy](x: T, count: i32) {
  C(x, count);
}

fn C[T: Core.Copy](x: T, count: i32) {
  if (count <= 2) {
    Core.Print(count);
    B(x, count + 1);
  }
}

fn D[T: Core.Copy](x: T, count: i32) -> T {
  if (count > 4) {
    return x;
  }
  if (count % 2 == 0) {
    return E(x, count);
  } else {
    return F(x, count);
  }
}

fn G[T: Core.Copy](x: T, count: i32) -> T;

fn E[T: Core.Copy](x: T, count: i32) -> T {
  return G(x, count);
}

fn F[T: Core.Copy](x: T, count: i32) -> T {
  return G(x, count);
}

fn G[T: Core.Copy](x: T, count: i32) -> T {
  return D(x, count + 1);
}


fn M() {
  var n: i32 = 0;
  var m: f64 = 1.0;
  var ptr_i32 : i32* = &n;
  var ptr_f64 : f64* = &m;

  A(n, 0);
  A(m, 0);
  A(ptr_i32, 0);
  A(ptr_f64, 0);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_recursive_sccs_deep.carbon'
// CHECK:STDOUT: source_filename = "call_recursive_sccs_deep.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @printf.int.format = private unnamed_addr constant [4 x i8] c"%d\0A\00", align 1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !10 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %n.var = alloca i32, align 4, !dbg !11
// CHECK:STDOUT:   %m.var = alloca double, align 8, !dbg !13
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !15
// CHECK:STDOUT:   %ptr_f64.var = alloca ptr, align 8, !dbg !19
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %n.var), !dbg !11
// CHECK:STDOUT:   store i32 0, ptr %n.var, align 4, !dbg !11
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %m.var), !dbg !13
// CHECK:STDOUT:   store double 1.000000e+00, ptr %m.var, align 8, !dbg !13
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !15
// CHECK:STDOUT:   store ptr %n.var, ptr %ptr_i32.var, align 8, !dbg !15
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_f64.var), !dbg !19
// CHECK:STDOUT:   store ptr %m.var, ptr %ptr_f64.var, align 8, !dbg !19
// CHECK:STDOUT:   %.loc80_5 = load i32, ptr %n.var, align 4, !dbg !23
// CHECK:STDOUT:   %A.call.loc80 = call i32 @_CA.Main.c1e78edb0fdb70ce(i32 %.loc80_5, i32 0), !dbg !24
// CHECK:STDOUT:   %.loc81_5 = load double, ptr %m.var, align 8, !dbg !27
// CHECK:STDOUT:   %A.call.loc81 = call double @_CA.Main.cbc454b0d16ff0bd(double %.loc81_5, i32 0), !dbg !28
// CHECK:STDOUT:   %.loc82_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !31
// CHECK:STDOUT:   %A.call.loc82 = call ptr @_CA.Main.0c003240050f2e63(ptr %.loc82_5, i32 0), !dbg !32
// CHECK:STDOUT:   %.loc83_5 = load ptr, ptr %ptr_f64.var, align 8, !dbg !36
// CHECK:STDOUT:   %A.call.loc83 = call ptr @_CA.Main.0c003240050f2e63(ptr %.loc83_5, i32 0), !dbg !37
// CHECK:STDOUT:   ret void, !dbg !38
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CA.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CB.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !48
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !53
// CHECK:STDOUT:   ret i32 %D.call, !dbg !54
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CA.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !56 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CB.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !65
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !70
// CHECK:STDOUT:   ret double %D.call, !dbg !71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CA.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !73 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CB.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !82
// CHECK:STDOUT:   %D.call = call ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !87
// CHECK:STDOUT:   ret ptr %D.call, !dbg !88
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !105 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CC.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !112
// CHECK:STDOUT:   ret void, !dbg !113
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !115 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !122
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc49, label %if.else.loc49, !dbg !123
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   ret i32 %x, !dbg !125
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !126
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !126
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc52, label %if.else.loc52, !dbg !127
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %E.call = call i32 @_CE.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !130
// CHECK:STDOUT:   ret i32 %E.call, !dbg !131
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !134
// CHECK:STDOUT:   ret i32 %F.call, !dbg !135
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !137 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CC.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !144
// CHECK:STDOUT:   ret void, !dbg !145
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !147 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !154
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc49, label %if.else.loc49, !dbg !155
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   ret double %x, !dbg !157
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !158
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !158
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc52, label %if.else.loc52, !dbg !159
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %E.call = call double @_CE.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !162
// CHECK:STDOUT:   ret double %E.call, !dbg !163
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %F.call = call double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !166
// CHECK:STDOUT:   ret double %F.call, !dbg !167
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CB.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !169 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CC.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !176
// CHECK:STDOUT:   ret void, !dbg !177
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !179 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 4, !dbg !186
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then.loc49, label %if.else.loc49, !dbg !187
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   ret ptr %x, !dbg !189
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc49:                                    ; preds = %entry
// CHECK:STDOUT:   %Int.as.ModWith.impl.Op.call = srem i32 %count, 2, !dbg !190
// CHECK:STDOUT:   %Int.as.EqWith.impl.Equal.call = icmp eq i32 %Int.as.ModWith.impl.Op.call, 0, !dbg !190
// CHECK:STDOUT:   br i1 %Int.as.EqWith.impl.Equal.call, label %if.then.loc52, label %if.else.loc52, !dbg !191
// CHECK:STDOUT:
// CHECK:STDOUT: if.then.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %E.call = call ptr @_CE.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !194
// CHECK:STDOUT:   ret ptr %E.call, !dbg !195
// CHECK:STDOUT:
// CHECK:STDOUT: if.else.loc52:                                    ; preds = %if.else.loc49
// CHECK:STDOUT:   %F.call = call ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !198
// CHECK:STDOUT:   ret ptr %F.call, !dbg !199
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CC.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !233 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.LessOrEquivalent.call = icmp sle i32 %count, 2, !dbg !238
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.LessOrEquivalent.call, label %if.then, label %if.else, !dbg !239
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 %count), !dbg !241
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !243
// CHECK:STDOUT:   call void @_CB.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !244
// CHECK:STDOUT:   br label %if.else, !dbg !245
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %if.then, %entry
// CHECK:STDOUT:   ret void, !dbg !246
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CE.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !248 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !257
// CHECK:STDOUT:   ret i32 %G.call, !dbg !258
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !260 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x, i32 %count), !dbg !269
// CHECK:STDOUT:   ret i32 %G.call, !dbg !270
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CC.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !272 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.LessOrEquivalent.call = icmp sle i32 %count, 2, !dbg !277
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.LessOrEquivalent.call, label %if.then, label %if.else, !dbg !278
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 %count), !dbg !280
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !282
// CHECK:STDOUT:   call void @_CB.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !283
// CHECK:STDOUT:   br label %if.else, !dbg !284
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %if.then, %entry
// CHECK:STDOUT:   ret void, !dbg !285
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CE.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !287 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call double @_CG.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !296
// CHECK:STDOUT:   ret double %G.call, !dbg !297
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CF.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !299 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call double @_CG.Main.cbc454b0d16ff0bd(double %x, i32 %count), !dbg !308
// CHECK:STDOUT:   ret double %G.call, !dbg !309
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CC.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !311 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.LessOrEquivalent.call = icmp sle i32 %count, 2, !dbg !316
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.LessOrEquivalent.call, label %if.then, label %if.else, !dbg !317
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   %Print.call = call i32 (ptr, ...) @printf(ptr @printf.int.format, i32 %count), !dbg !319
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !321
// CHECK:STDOUT:   call void @_CB.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !322
// CHECK:STDOUT:   br label %if.else, !dbg !323
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %if.then, %entry
// CHECK:STDOUT:   ret void, !dbg !324
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CE.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !326 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call ptr @_CG.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !335
// CHECK:STDOUT:   ret ptr %G.call, !dbg !336
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CF.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !338 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %G.call = call ptr @_CG.Main.0c003240050f2e63(ptr %x, i32 %count), !dbg !347
// CHECK:STDOUT:   ret ptr %G.call, !dbg !348
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @printf(ptr, ...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CG.Main.c1e78edb0fdb70ce(i32 %x, i32 %count) #0 !dbg !389 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !397
// CHECK:STDOUT:   %D.call = call i32 @_CD.Main.c1e78edb0fdb70ce(i32 %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !398
// CHECK:STDOUT:   ret i32 %D.call, !dbg !399
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @_CG.Main.cbc454b0d16ff0bd(double %x, i32 %count) #0 !dbg !401 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !409
// CHECK:STDOUT:   %D.call = call double @_CD.Main.cbc454b0d16ff0bd(double %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !410
// CHECK:STDOUT:   ret double %D.call, !dbg !411
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CG.Main.0c003240050f2e63(ptr %x, i32 %count) #0 !dbg !413 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !421
// CHECK:STDOUT:   %D.call = call ptr @_CD.Main.0c003240050f2e63(ptr %x, i32 %Int.as.AddWith.impl.Op.call), !dbg !422
// CHECK:STDOUT:   ret ptr %D.call, !dbg !423
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CA.Main.0c003240050f2e63, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @printf, { 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CG.Main.c1e78edb0fdb70ce, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CG.Main.cbc454b0d16ff0bd, { 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CG.Main.0c003240050f2e63, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "call_recursive_sccs_deep.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !8 = !{null}
// CHECK:STDOUT: !9 = !DISubroutineType(types: !8)
// CHECK:STDOUT: !10 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 74, type: !9, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !11 = !DILocation(line: 75, column: 3, scope: !10)
// CHECK:STDOUT: !13 = !DILocation(line: 76, column: 3, scope: !10)
// CHECK:STDOUT: !15 = !DILocation(line: 77, column: 3, scope: !10)
// CHECK:STDOUT: !19 = !DILocation(line: 78, column: 3, scope: !10)
// CHECK:STDOUT: !23 = !DILocation(line: 80, column: 5, scope: !10)
// CHECK:STDOUT: !24 = !DILocation(line: 80, column: 3, scope: !10)
// CHECK:STDOUT: !25 = !{!6, !6, !6}
// CHECK:STDOUT: !26 = !DISubroutineType(types: !25)
// CHECK:STDOUT: !27 = !DILocation(line: 81, column: 5, scope: !10)
// CHECK:STDOUT: !28 = !DILocation(line: 81, column: 3, scope: !10)
// CHECK:STDOUT: !29 = !{!7, !7, !6}
// CHECK:STDOUT: !30 = !DISubroutineType(types: !29)
// CHECK:STDOUT: !31 = !DILocation(line: 82, column: 5, scope: !10)
// CHECK:STDOUT: !32 = !DILocation(line: 82, column: 3, scope: !10)
// CHECK:STDOUT: !33 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !34 = !{!33, !33, !6}
// CHECK:STDOUT: !35 = !DISubroutineType(types: !34)
// CHECK:STDOUT: !36 = !DILocation(line: 83, column: 5, scope: !10)
// CHECK:STDOUT: !37 = !DILocation(line: 83, column: 3, scope: !10)
// CHECK:STDOUT: !38 = !DILocation(line: 74, column: 1, scope: !10)
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 32, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !55)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 1, scope: !39, type: !6)
// CHECK:STDOUT: !41 = !DILocalVariable(arg: 2, scope: !39, type: !6)
// CHECK:STDOUT: !48 = !DILocation(line: 33, column: 3, scope: !39)
// CHECK:STDOUT: !49 = !{null, !6, !6}
// CHECK:STDOUT: !50 = !DISubroutineType(types: !49)
// CHECK:STDOUT: !53 = !DILocation(line: 34, column: 10, scope: !39)
// CHECK:STDOUT: !54 = !DILocation(line: 34, column: 3, scope: !39)
// CHECK:STDOUT: !55 = !{!40, !41}
// CHECK:STDOUT: !56 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 32, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !72)
// CHECK:STDOUT: !57 = !DILocalVariable(arg: 1, scope: !56, type: !7)
// CHECK:STDOUT: !58 = !DILocalVariable(arg: 2, scope: !56, type: !6)
// CHECK:STDOUT: !65 = !DILocation(line: 33, column: 3, scope: !56)
// CHECK:STDOUT: !66 = !{null, !7, !6}
// CHECK:STDOUT: !67 = !DISubroutineType(types: !66)
// CHECK:STDOUT: !70 = !DILocation(line: 34, column: 10, scope: !56)
// CHECK:STDOUT: !71 = !DILocation(line: 34, column: 3, scope: !56)
// CHECK:STDOUT: !72 = !{!57, !58}
// CHECK:STDOUT: !73 = distinct !DISubprogram(name: "A", linkageName: "_CA.Main.0c003240050f2e63", scope: null, file: !4, line: 32, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !89)
// CHECK:STDOUT: !74 = !DILocalVariable(arg: 1, scope: !73, type: !33)
// CHECK:STDOUT: !75 = !DILocalVariable(arg: 2, scope: !73, type: !6)
// CHECK:STDOUT: !82 = !DILocation(line: 33, column: 3, scope: !73)
// CHECK:STDOUT: !83 = !{null, !33, !6}
// CHECK:STDOUT: !84 = !DISubroutineType(types: !83)
// CHECK:STDOUT: !87 = !DILocation(line: 34, column: 10, scope: !73)
// CHECK:STDOUT: !88 = !DILocation(line: 34, column: 3, scope: !73)
// CHECK:STDOUT: !89 = !{!74, !75}
// CHECK:STDOUT: !105 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 37, type: !50, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !114)
// CHECK:STDOUT: !106 = !DILocalVariable(arg: 1, scope: !105, type: !6)
// CHECK:STDOUT: !107 = !DILocalVariable(arg: 2, scope: !105, type: !6)
// CHECK:STDOUT: !112 = !DILocation(line: 38, column: 3, scope: !105)
// CHECK:STDOUT: !113 = !DILocation(line: 37, column: 1, scope: !105)
// CHECK:STDOUT: !114 = !{!106, !107}
// CHECK:STDOUT: !115 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 48, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !136)
// CHECK:STDOUT: !116 = !DILocalVariable(arg: 1, scope: !115, type: !6)
// CHECK:STDOUT: !117 = !DILocalVariable(arg: 2, scope: !115, type: !6)
// CHECK:STDOUT: !122 = !DILocation(line: 49, column: 7, scope: !115)
// CHECK:STDOUT: !123 = !DILocation(line: 49, column: 6, scope: !115)
// CHECK:STDOUT: !125 = !DILocation(line: 50, column: 5, scope: !115)
// CHECK:STDOUT: !126 = !DILocation(line: 52, column: 7, scope: !115)
// CHECK:STDOUT: !127 = !DILocation(line: 52, column: 6, scope: !115)
// CHECK:STDOUT: !130 = !DILocation(line: 53, column: 12, scope: !115)
// CHECK:STDOUT: !131 = !DILocation(line: 53, column: 5, scope: !115)
// CHECK:STDOUT: !134 = !DILocation(line: 55, column: 12, scope: !115)
// CHECK:STDOUT: !135 = !DILocation(line: 55, column: 5, scope: !115)
// CHECK:STDOUT: !136 = !{!116, !117}
// CHECK:STDOUT: !137 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 37, type: !67, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !146)
// CHECK:STDOUT: !138 = !DILocalVariable(arg: 1, scope: !137, type: !7)
// CHECK:STDOUT: !139 = !DILocalVariable(arg: 2, scope: !137, type: !6)
// CHECK:STDOUT: !144 = !DILocation(line: 38, column: 3, scope: !137)
// CHECK:STDOUT: !145 = !DILocation(line: 37, column: 1, scope: !137)
// CHECK:STDOUT: !146 = !{!138, !139}
// CHECK:STDOUT: !147 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 48, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !168)
// CHECK:STDOUT: !148 = !DILocalVariable(arg: 1, scope: !147, type: !7)
// CHECK:STDOUT: !149 = !DILocalVariable(arg: 2, scope: !147, type: !6)
// CHECK:STDOUT: !154 = !DILocation(line: 49, column: 7, scope: !147)
// CHECK:STDOUT: !155 = !DILocation(line: 49, column: 6, scope: !147)
// CHECK:STDOUT: !157 = !DILocation(line: 50, column: 5, scope: !147)
// CHECK:STDOUT: !158 = !DILocation(line: 52, column: 7, scope: !147)
// CHECK:STDOUT: !159 = !DILocation(line: 52, column: 6, scope: !147)
// CHECK:STDOUT: !162 = !DILocation(line: 53, column: 12, scope: !147)
// CHECK:STDOUT: !163 = !DILocation(line: 53, column: 5, scope: !147)
// CHECK:STDOUT: !166 = !DILocation(line: 55, column: 12, scope: !147)
// CHECK:STDOUT: !167 = !DILocation(line: 55, column: 5, scope: !147)
// CHECK:STDOUT: !168 = !{!148, !149}
// CHECK:STDOUT: !169 = distinct !DISubprogram(name: "B", linkageName: "_CB.Main.0c003240050f2e63", scope: null, file: !4, line: 37, type: !84, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !178)
// CHECK:STDOUT: !170 = !DILocalVariable(arg: 1, scope: !169, type: !33)
// CHECK:STDOUT: !171 = !DILocalVariable(arg: 2, scope: !169, type: !6)
// CHECK:STDOUT: !176 = !DILocation(line: 38, column: 3, scope: !169)
// CHECK:STDOUT: !177 = !DILocation(line: 37, column: 1, scope: !169)
// CHECK:STDOUT: !178 = !{!170, !171}
// CHECK:STDOUT: !179 = distinct !DISubprogram(name: "D", linkageName: "_CD.Main.0c003240050f2e63", scope: null, file: !4, line: 48, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !200)
// CHECK:STDOUT: !180 = !DILocalVariable(arg: 1, scope: !179, type: !33)
// CHECK:STDOUT: !181 = !DILocalVariable(arg: 2, scope: !179, type: !6)
// CHECK:STDOUT: !186 = !DILocation(line: 49, column: 7, scope: !179)
// CHECK:STDOUT: !187 = !DILocation(line: 49, column: 6, scope: !179)
// CHECK:STDOUT: !189 = !DILocation(line: 50, column: 5, scope: !179)
// CHECK:STDOUT: !190 = !DILocation(line: 52, column: 7, scope: !179)
// CHECK:STDOUT: !191 = !DILocation(line: 52, column: 6, scope: !179)
// CHECK:STDOUT: !194 = !DILocation(line: 53, column: 12, scope: !179)
// CHECK:STDOUT: !195 = !DILocation(line: 53, column: 5, scope: !179)
// CHECK:STDOUT: !198 = !DILocation(line: 55, column: 12, scope: !179)
// CHECK:STDOUT: !199 = !DILocation(line: 55, column: 5, scope: !179)
// CHECK:STDOUT: !200 = !{!180, !181}
// CHECK:STDOUT: !233 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 41, type: !50, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !247)
// CHECK:STDOUT: !234 = !DILocalVariable(arg: 1, scope: !233, type: !6)
// CHECK:STDOUT: !235 = !DILocalVariable(arg: 2, scope: !233, type: !6)
// CHECK:STDOUT: !238 = !DILocation(line: 42, column: 7, scope: !233)
// CHECK:STDOUT: !239 = !DILocation(line: 42, column: 6, scope: !233)
// CHECK:STDOUT: !241 = !DILocation(line: 43, column: 5, scope: !233)
// CHECK:STDOUT: !243 = !DILocation(line: 44, column: 10, scope: !233)
// CHECK:STDOUT: !244 = !DILocation(line: 44, column: 5, scope: !233)
// CHECK:STDOUT: !245 = !DILocation(line: 42, column: 3, scope: !233)
// CHECK:STDOUT: !246 = !DILocation(line: 41, column: 1, scope: !233)
// CHECK:STDOUT: !247 = !{!234, !235}
// CHECK:STDOUT: !248 = distinct !DISubprogram(name: "E", linkageName: "_CE.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 61, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !259)
// CHECK:STDOUT: !249 = !DILocalVariable(arg: 1, scope: !248, type: !6)
// CHECK:STDOUT: !250 = !DILocalVariable(arg: 2, scope: !248, type: !6)
// CHECK:STDOUT: !257 = !DILocation(line: 62, column: 10, scope: !248)
// CHECK:STDOUT: !258 = !DILocation(line: 62, column: 3, scope: !248)
// CHECK:STDOUT: !259 = !{!249, !250}
// CHECK:STDOUT: !260 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 65, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !271)
// CHECK:STDOUT: !261 = !DILocalVariable(arg: 1, scope: !260, type: !6)
// CHECK:STDOUT: !262 = !DILocalVariable(arg: 2, scope: !260, type: !6)
// CHECK:STDOUT: !269 = !DILocation(line: 66, column: 10, scope: !260)
// CHECK:STDOUT: !270 = !DILocation(line: 66, column: 3, scope: !260)
// CHECK:STDOUT: !271 = !{!261, !262}
// CHECK:STDOUT: !272 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 41, type: !67, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !286)
// CHECK:STDOUT: !273 = !DILocalVariable(arg: 1, scope: !272, type: !7)
// CHECK:STDOUT: !274 = !DILocalVariable(arg: 2, scope: !272, type: !6)
// CHECK:STDOUT: !277 = !DILocation(line: 42, column: 7, scope: !272)
// CHECK:STDOUT: !278 = !DILocation(line: 42, column: 6, scope: !272)
// CHECK:STDOUT: !280 = !DILocation(line: 43, column: 5, scope: !272)
// CHECK:STDOUT: !282 = !DILocation(line: 44, column: 10, scope: !272)
// CHECK:STDOUT: !283 = !DILocation(line: 44, column: 5, scope: !272)
// CHECK:STDOUT: !284 = !DILocation(line: 42, column: 3, scope: !272)
// CHECK:STDOUT: !285 = !DILocation(line: 41, column: 1, scope: !272)
// CHECK:STDOUT: !286 = !{!273, !274}
// CHECK:STDOUT: !287 = distinct !DISubprogram(name: "E", linkageName: "_CE.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 61, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !298)
// CHECK:STDOUT: !288 = !DILocalVariable(arg: 1, scope: !287, type: !7)
// CHECK:STDOUT: !289 = !DILocalVariable(arg: 2, scope: !287, type: !6)
// CHECK:STDOUT: !296 = !DILocation(line: 62, column: 10, scope: !287)
// CHECK:STDOUT: !297 = !DILocation(line: 62, column: 3, scope: !287)
// CHECK:STDOUT: !298 = !{!288, !289}
// CHECK:STDOUT: !299 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 65, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !310)
// CHECK:STDOUT: !300 = !DILocalVariable(arg: 1, scope: !299, type: !7)
// CHECK:STDOUT: !301 = !DILocalVariable(arg: 2, scope: !299, type: !6)
// CHECK:STDOUT: !308 = !DILocation(line: 66, column: 10, scope: !299)
// CHECK:STDOUT: !309 = !DILocation(line: 66, column: 3, scope: !299)
// CHECK:STDOUT: !310 = !{!300, !301}
// CHECK:STDOUT: !311 = distinct !DISubprogram(name: "C", linkageName: "_CC.Main.0c003240050f2e63", scope: null, file: !4, line: 41, type: !84, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !325)
// CHECK:STDOUT: !312 = !DILocalVariable(arg: 1, scope: !311, type: !33)
// CHECK:STDOUT: !313 = !DILocalVariable(arg: 2, scope: !311, type: !6)
// CHECK:STDOUT: !316 = !DILocation(line: 42, column: 7, scope: !311)
// CHECK:STDOUT: !317 = !DILocation(line: 42, column: 6, scope: !311)
// CHECK:STDOUT: !319 = !DILocation(line: 43, column: 5, scope: !311)
// CHECK:STDOUT: !321 = !DILocation(line: 44, column: 10, scope: !311)
// CHECK:STDOUT: !322 = !DILocation(line: 44, column: 5, scope: !311)
// CHECK:STDOUT: !323 = !DILocation(line: 42, column: 3, scope: !311)
// CHECK:STDOUT: !324 = !DILocation(line: 41, column: 1, scope: !311)
// CHECK:STDOUT: !325 = !{!312, !313}
// CHECK:STDOUT: !326 = distinct !DISubprogram(name: "E", linkageName: "_CE.Main.0c003240050f2e63", scope: null, file: !4, line: 61, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !337)
// CHECK:STDOUT: !327 = !DILocalVariable(arg: 1, scope: !326, type: !33)
// CHECK:STDOUT: !328 = !DILocalVariable(arg: 2, scope: !326, type: !6)
// CHECK:STDOUT: !335 = !DILocation(line: 62, column: 10, scope: !326)
// CHECK:STDOUT: !336 = !DILocation(line: 62, column: 3, scope: !326)
// CHECK:STDOUT: !337 = !{!327, !328}
// CHECK:STDOUT: !338 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.0c003240050f2e63", scope: null, file: !4, line: 65, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !349)
// CHECK:STDOUT: !339 = !DILocalVariable(arg: 1, scope: !338, type: !33)
// CHECK:STDOUT: !340 = !DILocalVariable(arg: 2, scope: !338, type: !6)
// CHECK:STDOUT: !347 = !DILocation(line: 66, column: 10, scope: !338)
// CHECK:STDOUT: !348 = !DILocation(line: 66, column: 3, scope: !338)
// CHECK:STDOUT: !349 = !{!339, !340}
// CHECK:STDOUT: !389 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.c1e78edb0fdb70ce", scope: null, file: !4, line: 69, type: !26, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !400)
// CHECK:STDOUT: !390 = !DILocalVariable(arg: 1, scope: !389, type: !6)
// CHECK:STDOUT: !391 = !DILocalVariable(arg: 2, scope: !389, type: !6)
// CHECK:STDOUT: !397 = !DILocation(line: 70, column: 15, scope: !389)
// CHECK:STDOUT: !398 = !DILocation(line: 70, column: 10, scope: !389)
// CHECK:STDOUT: !399 = !DILocation(line: 70, column: 3, scope: !389)
// CHECK:STDOUT: !400 = !{!390, !391}
// CHECK:STDOUT: !401 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.cbc454b0d16ff0bd", scope: null, file: !4, line: 69, type: !30, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !412)
// CHECK:STDOUT: !402 = !DILocalVariable(arg: 1, scope: !401, type: !7)
// CHECK:STDOUT: !403 = !DILocalVariable(arg: 2, scope: !401, type: !6)
// CHECK:STDOUT: !409 = !DILocation(line: 70, column: 15, scope: !401)
// CHECK:STDOUT: !410 = !DILocation(line: 70, column: 10, scope: !401)
// CHECK:STDOUT: !411 = !DILocation(line: 70, column: 3, scope: !401)
// CHECK:STDOUT: !412 = !{!402, !403}
// CHECK:STDOUT: !413 = distinct !DISubprogram(name: "G", linkageName: "_CG.Main.0c003240050f2e63", scope: null, file: !4, line: 69, type: !35, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !424)
// CHECK:STDOUT: !414 = !DILocalVariable(arg: 1, scope: !413, type: !33)
// CHECK:STDOUT: !415 = !DILocalVariable(arg: 2, scope: !413, type: !6)
// CHECK:STDOUT: !421 = !DILocation(line: 70, column: 15, scope: !413)
// CHECK:STDOUT: !422 = !DILocation(line: 70, column: 10, scope: !413)
// CHECK:STDOUT: !423 = !DILocation(line: 70, column: 3, scope: !413)
// CHECK:STDOUT: !424 = !{!414, !415}
// CHECK:STDOUT:
