// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/call_recursive_reorder_more.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/call_recursive_reorder_more.carbon

// Builds on `call_recursive_reorder.carbon`.

fn F[T: type, U: type, V: type](x: T, y: U, z: V, count: i32) -> i32 {
  if (count > 2) {
    return count;
  }
  return F(x, z, y, count + 1);
}

fn M() {
  var val_i16 : i16;
  var val_i32 : i32;
  var val_i64 : i64;
  var val_f64 : f64;
  var val_bool : bool;

  var ptr_i16 : i16* = &val_i16;
  var ptr_i32 : i32* = &val_i32;
  var ptr_i64 : i64* = &val_i64;
  var ptr_bool : bool* = &val_bool;

  // Insert noise: non equivalent with the second set of calls.
  // (4*2 + 1 functions generated; first 3 coalesce with each other - self
  // recursion - , 4th remains as 2 specifics, 5th is already self recursion.
  // Start: 9 functions. End: 6 functions.
  F(val_i16, ptr_i32, ptr_bool, 0);
  F(val_i32, ptr_bool, ptr_i64, 0);
  F(val_bool, ptr_bool, ptr_i16, 0);
  F(val_i64, val_bool, ptr_bool, 0);
  F(val_f64, ptr_bool, ptr_bool, 0);

  // All equivalent (6*2 + 1 generated initially, coalesced to one)
  // Start: 13 functions. End: 1 function.
  F(ptr_bool, ptr_i16, ptr_i32, 0);
  F(ptr_bool, ptr_i16, ptr_i64, 0);
  F(ptr_i32, ptr_bool, ptr_i16, 0);
  F(ptr_i32, ptr_bool, ptr_i64, 0);
  F(ptr_i16, ptr_i32, ptr_i64, 0);
  F(ptr_i64, ptr_bool, ptr_i16, 0);
  F(ptr_bool, ptr_bool, ptr_bool, 0);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'call_recursive_reorder_more.carbon'
// CHECK:STDOUT: source_filename = "call_recursive_reorder_more.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CM.Main() #0 !dbg !12 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %val_i16.var = alloca i16, align 2, !dbg !13
// CHECK:STDOUT:   %val_i32.var = alloca i32, align 4, !dbg !15
// CHECK:STDOUT:   %val_i64.var = alloca i64, align 8, !dbg !17
// CHECK:STDOUT:   %val_f64.var = alloca double, align 8, !dbg !19
// CHECK:STDOUT:   %val_bool.var = alloca i1, align 1, !dbg !21
// CHECK:STDOUT:   %ptr_i16.var = alloca ptr, align 8, !dbg !23
// CHECK:STDOUT:   %ptr_i32.var = alloca ptr, align 8, !dbg !27
// CHECK:STDOUT:   %ptr_i64.var = alloca ptr, align 8, !dbg !31
// CHECK:STDOUT:   %ptr_bool.var = alloca ptr, align 8, !dbg !35
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %val_i16.var), !dbg !13
// CHECK:STDOUT:   store i16 poison, ptr %val_i16.var, align 2, !dbg !13
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %val_i32.var), !dbg !15
// CHECK:STDOUT:   store i32 poison, ptr %val_i32.var, align 4, !dbg !15
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %val_i64.var), !dbg !17
// CHECK:STDOUT:   store i64 poison, ptr %val_i64.var, align 8, !dbg !17
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %val_f64.var), !dbg !19
// CHECK:STDOUT:   store double poison, ptr %val_f64.var, align 8, !dbg !19
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %val_bool.var), !dbg !21
// CHECK:STDOUT:   store i8 poison, ptr %val_bool.var, align 1, !dbg !21
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i16.var), !dbg !23
// CHECK:STDOUT:   store ptr %val_i16.var, ptr %ptr_i16.var, align 8, !dbg !23
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i32.var), !dbg !27
// CHECK:STDOUT:   store ptr %val_i32.var, ptr %ptr_i32.var, align 8, !dbg !27
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_i64.var), !dbg !31
// CHECK:STDOUT:   store ptr %val_i64.var, ptr %ptr_i64.var, align 8, !dbg !31
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %ptr_bool.var), !dbg !35
// CHECK:STDOUT:   store ptr %val_bool.var, ptr %ptr_bool.var, align 8, !dbg !35
// CHECK:STDOUT:   %.loc38_5 = load i16, ptr %val_i16.var, align 2, !dbg !39
// CHECK:STDOUT:   %.loc38_14 = load ptr, ptr %ptr_i32.var, align 8, !dbg !40
// CHECK:STDOUT:   %.loc38_23 = load ptr, ptr %ptr_bool.var, align 8, !dbg !41
// CHECK:STDOUT:   %F.call.loc38 = call i32 @_CF.Main.5b94c215f01213ad(i16 %.loc38_5, ptr %.loc38_14, ptr %.loc38_23, i32 0), !dbg !42
// CHECK:STDOUT:   %.loc39_5 = load i32, ptr %val_i32.var, align 4, !dbg !46
// CHECK:STDOUT:   %.loc39_14 = load ptr, ptr %ptr_bool.var, align 8, !dbg !47
// CHECK:STDOUT:   %.loc39_24 = load ptr, ptr %ptr_i64.var, align 8, !dbg !48
// CHECK:STDOUT:   %F.call.loc39 = call i32 @_CF.Main.54596334ff7c3bae(i32 %.loc39_5, ptr %.loc39_14, ptr %.loc39_24, i32 0), !dbg !49
// CHECK:STDOUT:   %.loc40_5 = load i8, ptr %val_bool.var, align 1, !dbg !52
// CHECK:STDOUT:   %.loc40_51 = trunc i8 %.loc40_5 to i1, !dbg !52
// CHECK:STDOUT:   %.loc40_15 = load ptr, ptr %ptr_bool.var, align 8, !dbg !53
// CHECK:STDOUT:   %.loc40_25 = load ptr, ptr %ptr_i16.var, align 8, !dbg !54
// CHECK:STDOUT:   %F.call.loc40 = call i32 @_CF.Main.17ab41db4fbdd09e(i1 %.loc40_51, ptr %.loc40_15, ptr %.loc40_25, i32 0), !dbg !55
// CHECK:STDOUT:   %.loc41_5 = load i64, ptr %val_i64.var, align 8, !dbg !58
// CHECK:STDOUT:   %.loc41_14 = load i8, ptr %val_bool.var, align 1, !dbg !59
// CHECK:STDOUT:   %.loc41_142 = trunc i8 %.loc41_14 to i1, !dbg !59
// CHECK:STDOUT:   %.loc41_24 = load ptr, ptr %ptr_bool.var, align 8, !dbg !60
// CHECK:STDOUT:   %F.call.loc41 = call i32 @_CF.Main.4870fabf59aefef9(i64 %.loc41_5, i1 %.loc41_142, ptr %.loc41_24, i32 0), !dbg !61
// CHECK:STDOUT:   %.loc42_5 = load double, ptr %val_f64.var, align 8, !dbg !64
// CHECK:STDOUT:   %.loc42_14 = load ptr, ptr %ptr_bool.var, align 8, !dbg !65
// CHECK:STDOUT:   %.loc42_24 = load ptr, ptr %ptr_bool.var, align 8, !dbg !66
// CHECK:STDOUT:   %F.call.loc42 = call i32 @_CF.Main.e20e13691da7edc2(double %.loc42_5, ptr %.loc42_14, ptr %.loc42_24, i32 0), !dbg !67
// CHECK:STDOUT:   %.loc46_5 = load ptr, ptr %ptr_bool.var, align 8, !dbg !70
// CHECK:STDOUT:   %.loc46_15 = load ptr, ptr %ptr_i16.var, align 8, !dbg !71
// CHECK:STDOUT:   %.loc46_24 = load ptr, ptr %ptr_i32.var, align 8, !dbg !72
// CHECK:STDOUT:   %F.call.loc46 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc46_5, ptr %.loc46_15, ptr %.loc46_24, i32 0), !dbg !73
// CHECK:STDOUT:   %.loc47_5 = load ptr, ptr %ptr_bool.var, align 8, !dbg !74
// CHECK:STDOUT:   %.loc47_15 = load ptr, ptr %ptr_i16.var, align 8, !dbg !75
// CHECK:STDOUT:   %.loc47_24 = load ptr, ptr %ptr_i64.var, align 8, !dbg !76
// CHECK:STDOUT:   %F.call.loc47 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc47_5, ptr %.loc47_15, ptr %.loc47_24, i32 0), !dbg !77
// CHECK:STDOUT:   %.loc48_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !78
// CHECK:STDOUT:   %.loc48_14 = load ptr, ptr %ptr_bool.var, align 8, !dbg !79
// CHECK:STDOUT:   %.loc48_24 = load ptr, ptr %ptr_i16.var, align 8, !dbg !80
// CHECK:STDOUT:   %F.call.loc48 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc48_5, ptr %.loc48_14, ptr %.loc48_24, i32 0), !dbg !81
// CHECK:STDOUT:   %.loc49_5 = load ptr, ptr %ptr_i32.var, align 8, !dbg !82
// CHECK:STDOUT:   %.loc49_14 = load ptr, ptr %ptr_bool.var, align 8, !dbg !83
// CHECK:STDOUT:   %.loc49_24 = load ptr, ptr %ptr_i64.var, align 8, !dbg !84
// CHECK:STDOUT:   %F.call.loc49 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc49_5, ptr %.loc49_14, ptr %.loc49_24, i32 0), !dbg !85
// CHECK:STDOUT:   %.loc50_5 = load ptr, ptr %ptr_i16.var, align 8, !dbg !86
// CHECK:STDOUT:   %.loc50_14 = load ptr, ptr %ptr_i32.var, align 8, !dbg !87
// CHECK:STDOUT:   %.loc50_23 = load ptr, ptr %ptr_i64.var, align 8, !dbg !88
// CHECK:STDOUT:   %F.call.loc50 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc50_5, ptr %.loc50_14, ptr %.loc50_23, i32 0), !dbg !89
// CHECK:STDOUT:   %.loc51_5 = load ptr, ptr %ptr_i64.var, align 8, !dbg !90
// CHECK:STDOUT:   %.loc51_14 = load ptr, ptr %ptr_bool.var, align 8, !dbg !91
// CHECK:STDOUT:   %.loc51_24 = load ptr, ptr %ptr_i16.var, align 8, !dbg !92
// CHECK:STDOUT:   %F.call.loc51 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc51_5, ptr %.loc51_14, ptr %.loc51_24, i32 0), !dbg !93
// CHECK:STDOUT:   %.loc52_5 = load ptr, ptr %ptr_bool.var, align 8, !dbg !94
// CHECK:STDOUT:   %.loc52_15 = load ptr, ptr %ptr_bool.var, align 8, !dbg !95
// CHECK:STDOUT:   %.loc52_25 = load ptr, ptr %ptr_bool.var, align 8, !dbg !96
// CHECK:STDOUT:   %F.call.loc52 = call i32 @_CF.Main.1a6874a49ac98b64(ptr %.loc52_5, ptr %.loc52_15, ptr %.loc52_25, i32 0), !dbg !97
// CHECK:STDOUT:   ret void, !dbg !98
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.5b94c215f01213ad(i16 %x, ptr %y, ptr %z, i32 %count) #0 !dbg !99 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !110
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !111
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !113
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !117
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.5b94c215f01213ad(i16 %x, ptr %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !118
// CHECK:STDOUT:   ret i32 %F.call, !dbg !119
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.54596334ff7c3bae(i32 %x, ptr %y, ptr %z, i32 %count) #0 !dbg !121 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !132
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !133
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !135
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !139
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.54596334ff7c3bae(i32 %x, ptr %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !140
// CHECK:STDOUT:   ret i32 %F.call, !dbg !141
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.17ab41db4fbdd09e(i1 %x, ptr %y, ptr %z, i32 %count) #0 !dbg !143 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !154
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !155
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !157
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !161
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.17ab41db4fbdd09e(i1 %x, ptr %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !162
// CHECK:STDOUT:   ret i32 %F.call, !dbg !163
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.4870fabf59aefef9(i64 %x, i1 %y, ptr %z, i32 %count) #0 !dbg !165 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !176
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !177
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !179
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !183
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.9687df6c12a8eb01(i64 %x, ptr %z, i1 %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !184
// CHECK:STDOUT:   ret i32 %F.call, !dbg !185
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.e20e13691da7edc2(double %x, ptr %y, ptr %z, i32 %count) #0 !dbg !187 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !198
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !199
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !201
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !205
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.e20e13691da7edc2(double %x, ptr %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !206
// CHECK:STDOUT:   ret i32 %F.call, !dbg !207
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.1a6874a49ac98b64(ptr %x, ptr %y, ptr %z, i32 %count) #0 !dbg !209 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !220
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !221
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !223
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !227
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.1a6874a49ac98b64(ptr %x, ptr %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !228
// CHECK:STDOUT:   ret i32 %F.call, !dbg !229
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CF.Main.9687df6c12a8eb01(i64 %x, ptr %y, i1 %z, i32 %count) #0 !dbg !429 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Int.as.OrderedWith.impl.Greater.call = icmp sgt i32 %count, 2, !dbg !440
// CHECK:STDOUT:   br i1 %Int.as.OrderedWith.impl.Greater.call, label %if.then, label %if.else, !dbg !441
// CHECK:STDOUT:
// CHECK:STDOUT: if.then:                                          ; preds = %entry
// CHECK:STDOUT:   ret i32 %count, !dbg !443
// CHECK:STDOUT:
// CHECK:STDOUT: if.else:                                          ; preds = %entry
// CHECK:STDOUT:   %Int.as.AddWith.impl.Op.call = add i32 %count, 1, !dbg !447
// CHECK:STDOUT:   %F.call = call i32 @_CF.Main.4870fabf59aefef9(i64 %x, i1 %z, ptr %y, i32 %Int.as.AddWith.impl.Op.call), !dbg !448
// CHECK:STDOUT:   ret i32 %F.call, !dbg !449
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 8, 7, 6, 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CF.Main.1a6874a49ac98b64, { 5, 7, 6, 4, 0, 1, 2, 3 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "call_recursive_reorder_more.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !7 = !DIBasicType(name: "int", size: 16, encoding: DW_ATE_signed)
// CHECK:STDOUT: !8 = !DIBasicType(name: "int", size: 64, encoding: DW_ATE_signed)
// CHECK:STDOUT: !9 = !DIBasicType(name: "f64", size: 64, encoding: DW_ATE_float)
// CHECK:STDOUT: !10 = !{null}
// CHECK:STDOUT: !11 = !DISubroutineType(types: !10)
// CHECK:STDOUT: !12 = distinct !DISubprogram(name: "M", linkageName: "_CM.Main", scope: null, file: !4, line: 22, type: !11, spFlags: DISPFlagDefinition, unit: !5)
// CHECK:STDOUT: !13 = !DILocation(line: 23, column: 3, scope: !12)
// CHECK:STDOUT: !15 = !DILocation(line: 24, column: 3, scope: !12)
// CHECK:STDOUT: !17 = !DILocation(line: 25, column: 3, scope: !12)
// CHECK:STDOUT: !19 = !DILocation(line: 26, column: 3, scope: !12)
// CHECK:STDOUT: !21 = !DILocation(line: 27, column: 3, scope: !12)
// CHECK:STDOUT: !23 = !DILocation(line: 29, column: 3, scope: !12)
// CHECK:STDOUT: !27 = !DILocation(line: 30, column: 3, scope: !12)
// CHECK:STDOUT: !31 = !DILocation(line: 31, column: 3, scope: !12)
// CHECK:STDOUT: !35 = !DILocation(line: 32, column: 3, scope: !12)
// CHECK:STDOUT: !39 = !DILocation(line: 38, column: 5, scope: !12)
// CHECK:STDOUT: !40 = !DILocation(line: 38, column: 14, scope: !12)
// CHECK:STDOUT: !41 = !DILocation(line: 38, column: 23, scope: !12)
// CHECK:STDOUT: !42 = !DILocation(line: 38, column: 3, scope: !12)
// CHECK:STDOUT: !43 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !44 = !{!6, !7, !43, !43, !6}
// CHECK:STDOUT: !45 = !DISubroutineType(types: !44)
// CHECK:STDOUT: !46 = !DILocation(line: 39, column: 5, scope: !12)
// CHECK:STDOUT: !47 = !DILocation(line: 39, column: 14, scope: !12)
// CHECK:STDOUT: !48 = !DILocation(line: 39, column: 24, scope: !12)
// CHECK:STDOUT: !49 = !DILocation(line: 39, column: 3, scope: !12)
// CHECK:STDOUT: !50 = !{!6, !6, !43, !43, !6}
// CHECK:STDOUT: !51 = !DISubroutineType(types: !50)
// CHECK:STDOUT: !52 = !DILocation(line: 40, column: 5, scope: !12)
// CHECK:STDOUT: !53 = !DILocation(line: 40, column: 15, scope: !12)
// CHECK:STDOUT: !54 = !DILocation(line: 40, column: 25, scope: !12)
// CHECK:STDOUT: !55 = !DILocation(line: 40, column: 3, scope: !12)
// CHECK:STDOUT: !56 = !{!6, !43, !43, !43, !6}
// CHECK:STDOUT: !57 = !DISubroutineType(types: !56)
// CHECK:STDOUT: !58 = !DILocation(line: 41, column: 5, scope: !12)
// CHECK:STDOUT: !59 = !DILocation(line: 41, column: 14, scope: !12)
// CHECK:STDOUT: !60 = !DILocation(line: 41, column: 24, scope: !12)
// CHECK:STDOUT: !61 = !DILocation(line: 41, column: 3, scope: !12)
// CHECK:STDOUT: !62 = !{!6, !8, !43, !43, !6}
// CHECK:STDOUT: !63 = !DISubroutineType(types: !62)
// CHECK:STDOUT: !64 = !DILocation(line: 42, column: 5, scope: !12)
// CHECK:STDOUT: !65 = !DILocation(line: 42, column: 14, scope: !12)
// CHECK:STDOUT: !66 = !DILocation(line: 42, column: 24, scope: !12)
// CHECK:STDOUT: !67 = !DILocation(line: 42, column: 3, scope: !12)
// CHECK:STDOUT: !68 = !{!6, !9, !43, !43, !6}
// CHECK:STDOUT: !69 = !DISubroutineType(types: !68)
// CHECK:STDOUT: !70 = !DILocation(line: 46, column: 5, scope: !12)
// CHECK:STDOUT: !71 = !DILocation(line: 46, column: 15, scope: !12)
// CHECK:STDOUT: !72 = !DILocation(line: 46, column: 24, scope: !12)
// CHECK:STDOUT: !73 = !DILocation(line: 46, column: 3, scope: !12)
// CHECK:STDOUT: !74 = !DILocation(line: 47, column: 5, scope: !12)
// CHECK:STDOUT: !75 = !DILocation(line: 47, column: 15, scope: !12)
// CHECK:STDOUT: !76 = !DILocation(line: 47, column: 24, scope: !12)
// CHECK:STDOUT: !77 = !DILocation(line: 47, column: 3, scope: !12)
// CHECK:STDOUT: !78 = !DILocation(line: 48, column: 5, scope: !12)
// CHECK:STDOUT: !79 = !DILocation(line: 48, column: 14, scope: !12)
// CHECK:STDOUT: !80 = !DILocation(line: 48, column: 24, scope: !12)
// CHECK:STDOUT: !81 = !DILocation(line: 48, column: 3, scope: !12)
// CHECK:STDOUT: !82 = !DILocation(line: 49, column: 5, scope: !12)
// CHECK:STDOUT: !83 = !DILocation(line: 49, column: 14, scope: !12)
// CHECK:STDOUT: !84 = !DILocation(line: 49, column: 24, scope: !12)
// CHECK:STDOUT: !85 = !DILocation(line: 49, column: 3, scope: !12)
// CHECK:STDOUT: !86 = !DILocation(line: 50, column: 5, scope: !12)
// CHECK:STDOUT: !87 = !DILocation(line: 50, column: 14, scope: !12)
// CHECK:STDOUT: !88 = !DILocation(line: 50, column: 23, scope: !12)
// CHECK:STDOUT: !89 = !DILocation(line: 50, column: 3, scope: !12)
// CHECK:STDOUT: !90 = !DILocation(line: 51, column: 5, scope: !12)
// CHECK:STDOUT: !91 = !DILocation(line: 51, column: 14, scope: !12)
// CHECK:STDOUT: !92 = !DILocation(line: 51, column: 24, scope: !12)
// CHECK:STDOUT: !93 = !DILocation(line: 51, column: 3, scope: !12)
// CHECK:STDOUT: !94 = !DILocation(line: 52, column: 5, scope: !12)
// CHECK:STDOUT: !95 = !DILocation(line: 52, column: 15, scope: !12)
// CHECK:STDOUT: !96 = !DILocation(line: 52, column: 25, scope: !12)
// CHECK:STDOUT: !97 = !DILocation(line: 52, column: 3, scope: !12)
// CHECK:STDOUT: !98 = !DILocation(line: 22, column: 1, scope: !12)
// CHECK:STDOUT: !99 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.5b94c215f01213ad", scope: null, file: !4, line: 15, type: !45, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !120)
// CHECK:STDOUT: !100 = !DILocalVariable(arg: 1, scope: !99, type: !7)
// CHECK:STDOUT: !101 = !DILocalVariable(arg: 2, scope: !99, type: !43)
// CHECK:STDOUT: !102 = !DILocalVariable(arg: 3, scope: !99, type: !43)
// CHECK:STDOUT: !103 = !DILocalVariable(arg: 4, scope: !99, type: !6)
// CHECK:STDOUT: !110 = !DILocation(line: 16, column: 7, scope: !99)
// CHECK:STDOUT: !111 = !DILocation(line: 16, column: 6, scope: !99)
// CHECK:STDOUT: !113 = !DILocation(line: 17, column: 5, scope: !99)
// CHECK:STDOUT: !117 = !DILocation(line: 19, column: 21, scope: !99)
// CHECK:STDOUT: !118 = !DILocation(line: 19, column: 10, scope: !99)
// CHECK:STDOUT: !119 = !DILocation(line: 19, column: 3, scope: !99)
// CHECK:STDOUT: !120 = !{!100, !101, !102, !103}
// CHECK:STDOUT: !121 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.54596334ff7c3bae", scope: null, file: !4, line: 15, type: !51, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !142)
// CHECK:STDOUT: !122 = !DILocalVariable(arg: 1, scope: !121, type: !6)
// CHECK:STDOUT: !123 = !DILocalVariable(arg: 2, scope: !121, type: !43)
// CHECK:STDOUT: !124 = !DILocalVariable(arg: 3, scope: !121, type: !43)
// CHECK:STDOUT: !125 = !DILocalVariable(arg: 4, scope: !121, type: !6)
// CHECK:STDOUT: !132 = !DILocation(line: 16, column: 7, scope: !121)
// CHECK:STDOUT: !133 = !DILocation(line: 16, column: 6, scope: !121)
// CHECK:STDOUT: !135 = !DILocation(line: 17, column: 5, scope: !121)
// CHECK:STDOUT: !139 = !DILocation(line: 19, column: 21, scope: !121)
// CHECK:STDOUT: !140 = !DILocation(line: 19, column: 10, scope: !121)
// CHECK:STDOUT: !141 = !DILocation(line: 19, column: 3, scope: !121)
// CHECK:STDOUT: !142 = !{!122, !123, !124, !125}
// CHECK:STDOUT: !143 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.17ab41db4fbdd09e", scope: null, file: !4, line: 15, type: !57, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !164)
// CHECK:STDOUT: !144 = !DILocalVariable(arg: 1, scope: !143, type: !43)
// CHECK:STDOUT: !145 = !DILocalVariable(arg: 2, scope: !143, type: !43)
// CHECK:STDOUT: !146 = !DILocalVariable(arg: 3, scope: !143, type: !43)
// CHECK:STDOUT: !147 = !DILocalVariable(arg: 4, scope: !143, type: !6)
// CHECK:STDOUT: !154 = !DILocation(line: 16, column: 7, scope: !143)
// CHECK:STDOUT: !155 = !DILocation(line: 16, column: 6, scope: !143)
// CHECK:STDOUT: !157 = !DILocation(line: 17, column: 5, scope: !143)
// CHECK:STDOUT: !161 = !DILocation(line: 19, column: 21, scope: !143)
// CHECK:STDOUT: !162 = !DILocation(line: 19, column: 10, scope: !143)
// CHECK:STDOUT: !163 = !DILocation(line: 19, column: 3, scope: !143)
// CHECK:STDOUT: !164 = !{!144, !145, !146, !147}
// CHECK:STDOUT: !165 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.4870fabf59aefef9", scope: null, file: !4, line: 15, type: !63, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !186)
// CHECK:STDOUT: !166 = !DILocalVariable(arg: 1, scope: !165, type: !8)
// CHECK:STDOUT: !167 = !DILocalVariable(arg: 2, scope: !165, type: !43)
// CHECK:STDOUT: !168 = !DILocalVariable(arg: 3, scope: !165, type: !43)
// CHECK:STDOUT: !169 = !DILocalVariable(arg: 4, scope: !165, type: !6)
// CHECK:STDOUT: !176 = !DILocation(line: 16, column: 7, scope: !165)
// CHECK:STDOUT: !177 = !DILocation(line: 16, column: 6, scope: !165)
// CHECK:STDOUT: !179 = !DILocation(line: 17, column: 5, scope: !165)
// CHECK:STDOUT: !183 = !DILocation(line: 19, column: 21, scope: !165)
// CHECK:STDOUT: !184 = !DILocation(line: 19, column: 10, scope: !165)
// CHECK:STDOUT: !185 = !DILocation(line: 19, column: 3, scope: !165)
// CHECK:STDOUT: !186 = !{!166, !167, !168, !169}
// CHECK:STDOUT: !187 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.e20e13691da7edc2", scope: null, file: !4, line: 15, type: !69, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !208)
// CHECK:STDOUT: !188 = !DILocalVariable(arg: 1, scope: !187, type: !9)
// CHECK:STDOUT: !189 = !DILocalVariable(arg: 2, scope: !187, type: !43)
// CHECK:STDOUT: !190 = !DILocalVariable(arg: 3, scope: !187, type: !43)
// CHECK:STDOUT: !191 = !DILocalVariable(arg: 4, scope: !187, type: !6)
// CHECK:STDOUT: !198 = !DILocation(line: 16, column: 7, scope: !187)
// CHECK:STDOUT: !199 = !DILocation(line: 16, column: 6, scope: !187)
// CHECK:STDOUT: !201 = !DILocation(line: 17, column: 5, scope: !187)
// CHECK:STDOUT: !205 = !DILocation(line: 19, column: 21, scope: !187)
// CHECK:STDOUT: !206 = !DILocation(line: 19, column: 10, scope: !187)
// CHECK:STDOUT: !207 = !DILocation(line: 19, column: 3, scope: !187)
// CHECK:STDOUT: !208 = !{!188, !189, !190, !191}
// CHECK:STDOUT: !209 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.1a6874a49ac98b64", scope: null, file: !4, line: 15, type: !57, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !230)
// CHECK:STDOUT: !210 = !DILocalVariable(arg: 1, scope: !209, type: !43)
// CHECK:STDOUT: !211 = !DILocalVariable(arg: 2, scope: !209, type: !43)
// CHECK:STDOUT: !212 = !DILocalVariable(arg: 3, scope: !209, type: !43)
// CHECK:STDOUT: !213 = !DILocalVariable(arg: 4, scope: !209, type: !6)
// CHECK:STDOUT: !220 = !DILocation(line: 16, column: 7, scope: !209)
// CHECK:STDOUT: !221 = !DILocation(line: 16, column: 6, scope: !209)
// CHECK:STDOUT: !223 = !DILocation(line: 17, column: 5, scope: !209)
// CHECK:STDOUT: !227 = !DILocation(line: 19, column: 21, scope: !209)
// CHECK:STDOUT: !228 = !DILocation(line: 19, column: 10, scope: !209)
// CHECK:STDOUT: !229 = !DILocation(line: 19, column: 3, scope: !209)
// CHECK:STDOUT: !230 = !{!210, !211, !212, !213}
// CHECK:STDOUT: !429 = distinct !DISubprogram(name: "F", linkageName: "_CF.Main.9687df6c12a8eb01", scope: null, file: !4, line: 15, type: !63, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !450)
// CHECK:STDOUT: !430 = !DILocalVariable(arg: 1, scope: !429, type: !8)
// CHECK:STDOUT: !431 = !DILocalVariable(arg: 2, scope: !429, type: !43)
// CHECK:STDOUT: !432 = !DILocalVariable(arg: 3, scope: !429, type: !43)
// CHECK:STDOUT: !433 = !DILocalVariable(arg: 4, scope: !429, type: !6)
// CHECK:STDOUT: !440 = !DILocation(line: 16, column: 7, scope: !429)
// CHECK:STDOUT: !441 = !DILocation(line: 16, column: 6, scope: !429)
// CHECK:STDOUT: !443 = !DILocation(line: 17, column: 5, scope: !429)
// CHECK:STDOUT: !447 = !DILocation(line: 19, column: 21, scope: !429)
// CHECK:STDOUT: !448 = !DILocation(line: 19, column: 10, scope: !429)
// CHECK:STDOUT: !449 = !DILocation(line: 19, column: 3, scope: !429)
// CHECK:STDOUT: !450 = !{!430, !431, !432, !433}
// CHECK:STDOUT:
