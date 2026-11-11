// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Checks that debug info for Carbon code lowered into Clang's module, such as
// thunks, is emitted consistently with Clang's own debug info. DWARF 4 is used
// to avoid file checksums, which would change whenever this test is updated.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -S -emit-llvm -O0 -gdwarf-4 -Qn -o - main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_debug_info.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_debug_info.cpp

// --- geometry.carbon

package Geometry;

class Point {
  var x: i32;
  var y: i32;
}

fn ManhattanLength(p: Point) -> i32 {
  return p.x + p.y;
}

// --- main.cpp

int UsePoint(Carbon::Geometry::Point p) {
  return Carbon::Geometry::ManhattanLength(p);
}

// CHECK:STDOUT: ; ModuleID = 'main.cpp'
// CHECK:STDOUT: source_filename = "main.cpp"
// CHECK:STDOUT: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// CHECK:STDOUT: target triple = "x86_64-unknown-linux-gnu"
// CHECK:STDOUT:
// CHECK:STDOUT: %"class.Carbon::Geometry::Point" = type { i32, i32 }
// CHECK:STDOUT:
// CHECK:STDOUT: $_ZN6Carbon8Geometry5PointD2Ev = comdat any
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline optnone uwtable
// CHECK:STDOUT: define dso_local noundef i32 @_Z8UsePointN6Carbon8Geometry5PointE(i64 %p.coerce) #0 personality ptr @__gxx_personality_v0 !dbg !10 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %retval.i = alloca i32, align 4
// CHECK:STDOUT:   %0 = alloca %"class.Carbon::Geometry::Point", align 4
// CHECK:STDOUT:   %p = alloca %"class.Carbon::Geometry::Point", align 4
// CHECK:STDOUT:   %agg.tmp = alloca %"class.Carbon::Geometry::Point", align 4
// CHECK:STDOUT:   %exn.slot = alloca ptr, align 8
// CHECK:STDOUT:   %ehselector.slot = alloca i32, align 4
// CHECK:STDOUT:   store i64 %p.coerce, ptr %p, align 4
// CHECK:STDOUT:     #dbg_declare(ptr %p, !23, !DIExpression(), !24)
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %agg.tmp, ptr align 4 %p, i64 8, i1 false), !dbg !25
// CHECK:STDOUT:   %1 = load i64, ptr %agg.tmp, align 4, !dbg !26
// CHECK:STDOUT:   store i64 %1, ptr %0, align 4
// CHECK:STDOUT:     #dbg_declare(ptr %0, !27, !DIExpression(), !31)
// CHECK:STDOUT:     #dbg_declare(ptr %retval.i, !33, !DIExpression(), !31)
// CHECK:STDOUT:   call void @_CManhattanLength__carbon_thunk.Geometry(ptr noundef nonnull align 4 dereferenceable(8) %0, ptr noundef nonnull align 4 dereferenceable(4) %retval.i), !dbg !31
// CHECK:STDOUT:   %2 = load i32, ptr %retval.i, align 4, !dbg !31
// CHECK:STDOUT:   br label %invoke.cont, !dbg !31
// CHECK:STDOUT:
// CHECK:STDOUT: invoke.cont:                                      ; preds = %entry
// CHECK:STDOUT:   call void @_ZN6Carbon8Geometry5PointD2Ev(ptr noundef nonnull align 4 dead_on_return(8) dereferenceable(8) %agg.tmp) #5, !dbg !34
// CHECK:STDOUT:   ret i32 %2, !dbg !34
// CHECK:STDOUT:
// CHECK:STDOUT: lpad:                                             ; No predecessors!
// CHECK:STDOUT:   %3 = landingpad { ptr, i32 }
// CHECK:STDOUT:           cleanup, !dbg !35
// CHECK:STDOUT:   %4 = extractvalue { ptr, i32 } %3, 0, !dbg !35
// CHECK:STDOUT:   store ptr %4, ptr %exn.slot, align 8, !dbg !35
// CHECK:STDOUT:   %5 = extractvalue { ptr, i32 } %3, 1, !dbg !35
// CHECK:STDOUT:   store i32 %5, ptr %ehselector.slot, align 4, !dbg !35
// CHECK:STDOUT:   call void @_ZN6Carbon8Geometry5PointD2Ev(ptr noundef nonnull align 4 dead_on_return(8) dereferenceable(8) %agg.tmp) #5, !dbg !34
// CHECK:STDOUT:   br label %eh.resume, !dbg !34
// CHECK:STDOUT:
// CHECK:STDOUT: eh.resume:                                        ; preds = %lpad
// CHECK:STDOUT:   %exn = load ptr, ptr %exn.slot, align 8, !dbg !34
// CHECK:STDOUT:   %sel = load i32, ptr %ehselector.slot, align 4, !dbg !34
// CHECK:STDOUT:   %lpad.val = insertvalue { ptr, i32 } poison, ptr %exn, 0, !dbg !34
// CHECK:STDOUT:   %lpad.val1 = insertvalue { ptr, i32 } %lpad.val, i32 %sel, 1, !dbg !34
// CHECK:STDOUT:   resume { ptr, i32 } %lpad.val1, !dbg !34
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @__gxx_personality_v0(...)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: mustprogress noinline nounwind optnone uwtable
// CHECK:STDOUT: define linkonce_odr dso_local void @_ZN6Carbon8Geometry5PointD2Ev(ptr noundef nonnull align 4 dead_on_return(8) dereferenceable(8) %this) unnamed_addr #2 comdat align 2 !dbg !36 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %this.addr = alloca ptr, align 8
// CHECK:STDOUT:   store ptr %this, ptr %this.addr, align 8
// CHECK:STDOUT:     #dbg_declare(ptr %this.addr, !41, !DIExpression(), !43)
// CHECK:STDOUT:   %this1 = load ptr, ptr %this.addr, align 8
// CHECK:STDOUT:   call void @"_C__destroy_thunk:thunk.Point.Geometry"(ptr noundef nonnull align 4 dereferenceable(8) %this1), !dbg !44
// CHECK:STDOUT:   ret void, !dbg !44
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define weak_odr void @"_C__destroy_thunk:thunk.Point.Geometry"(ptr %self) #3 !dbg !45 {
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.9bec951110469d38(ptr %self), !dbg !51
// CHECK:STDOUT:   ret void, !dbg !51
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define weak_odr void @"_COp.d8c271b64a9e6f5b:core.SubobjectDestroy.Core"(ptr %self) #3 !dbg !52 {
// CHECK:STDOUT:   %y = getelementptr inbounds nuw { i32, i32 }, ptr %self, i32 0, i32 1, !dbg !55
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.f127f30143696d51(ptr %y), !dbg !55
// CHECK:STDOUT:   %x = getelementptr inbounds nuw { i32, i32 }, ptr %self, i32 0, i32 0, !dbg !55
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.f127f30143696d51(ptr %x), !dbg !55
// CHECK:STDOUT:   ret void, !dbg !55
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define weak_odr void @"_COp.ae01a68f1a92ee86:core.SubobjectDestroy.Core"(ptr %self) #3 !dbg !56 {
// CHECK:STDOUT:   %y = getelementptr inbounds nuw { i32, i32 }, ptr %self, i32 0, i32 1, !dbg !59
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.f127f30143696d51(ptr %y), !dbg !59
// CHECK:STDOUT:   %x = getelementptr inbounds nuw { i32, i32 }, ptr %self, i32 0, i32 0, !dbg !59
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.f127f30143696d51(ptr %x), !dbg !59
// CHECK:STDOUT:   ret void, !dbg !59
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare i32 @_CManhattanLength.Geometry(ptr)
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CManhattanLength__carbon_thunk.Geometry(ptr noundef nonnull align 4 dereferenceable(8) %_, ptr noundef nonnull align 4 dereferenceable(4) %_1) #4 !dbg !60 {
// CHECK:STDOUT:   %1 = call i32 @_CManhattanLength.Geometry(ptr %_), !dbg !66
// CHECK:STDOUT:   store i32 %1, ptr %_1, align 4, !dbg !66
// CHECK:STDOUT:   ret void, !dbg !66
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.9bec951110469d38(ptr %t) #3 !dbg !67 {
// CHECK:STDOUT:   call void @"_COp.ae01a68f1a92ee86:core.SubobjectDestroy.Core"(ptr %t), !dbg !71
// CHECK:STDOUT:   ret void, !dbg !72
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: noinline nounwind optnone
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.f127f30143696d51(ptr %t) #3 !dbg !73 {
// CHECK:STDOUT:   ret void, !dbg !78
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { mustprogress noinline optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { mustprogress noinline nounwind optnone uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #3 = { noinline nounwind optnone }
// CHECK:STDOUT: attributes #4 = { noinline nounwind optnone "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
// CHECK:STDOUT: attributes #5 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!0, !2}
// CHECK:STDOUT: !llvm.module.flags = !{!3, !4, !5, !6, !7, !8, !9}
// CHECK:STDOUT:
// CHECK:STDOUT: !0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
// CHECK:STDOUT: !1 = !DIFile(filename: "main.cpp", directory: "")
// CHECK:STDOUT: !2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !3 = !{i32 7, !"Dwarf Version", i32 4}
// CHECK:STDOUT: !4 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !5 = !{i32 2, !"debugger-tuning", !"gdb"}
// CHECK:STDOUT: !6 = !{i32 8, !"PIC Level", i32 2}
// CHECK:STDOUT: !7 = !{i32 7, !"PIE Level", i32 2}
// CHECK:STDOUT: !8 = !{i32 7, !"uwtable", i32 2}
// CHECK:STDOUT: !9 = !{i32 7, !"frame-pointer", i32 2}
// CHECK:STDOUT: !10 = distinct !DISubprogram(name: "UsePoint", linkageName: "_Z8UsePointN6Carbon8Geometry5PointE", scope: !1, file: !1, line: 2, type: !11, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !22)
// CHECK:STDOUT: !11 = !DISubroutineType(types: !12)
// CHECK:STDOUT: !12 = !{!13, !14}
// CHECK:STDOUT: !13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !14 = !DIDerivedType(tag: DW_TAG_typedef, name: "Point", scope: !16, file: !15, line: 4, baseType: !18)
// CHECK:STDOUT: !15 = !DIFile(filename: "geometry.carbon", directory: "")
// CHECK:STDOUT: !16 = !DINamespace(name: "Geometry", scope: !17)
// CHECK:STDOUT: !17 = !DINamespace(name: "Carbon", scope: null)
// CHECK:STDOUT: !18 = distinct !DICompositeType(tag: DW_TAG_class_type, name: "Point", scope: !16, file: !15, line: 4, size: 64, flags: DIFlagTypePassByValue | DIFlagNonTrivial, elements: !19, identifier: "_ZTSN6Carbon8Geometry5PointE")
// CHECK:STDOUT: !19 = !{!20, !21}
// CHECK:STDOUT: !20 = !DIDerivedType(tag: DW_TAG_member, name: "x", scope: !18, file: !15, line: 5, baseType: !13, size: 32, flags: DIFlagPublic)
// CHECK:STDOUT: !21 = !DIDerivedType(tag: DW_TAG_member, name: "y", scope: !18, file: !15, line: 6, baseType: !13, size: 32, offset: 32, flags: DIFlagPublic)
// CHECK:STDOUT: !22 = !{}
// CHECK:STDOUT: !23 = !DILocalVariable(name: "p", arg: 1, scope: !10, file: !1, line: 2, type: !14)
// CHECK:STDOUT: !24 = !DILocation(line: 2, column: 38, scope: !10)
// CHECK:STDOUT: !25 = !DILocation(line: 3, column: 44, scope: !10)
// CHECK:STDOUT: !26 = !DILocation(line: 3, column: 10, scope: !10)
// CHECK:STDOUT: !27 = !DILocalVariable(arg: 1, scope: !28, file: !15, line: 9, type: !18)
// CHECK:STDOUT: !28 = distinct !DISubprogram(name: "ManhattanLength", linkageName: "_ZN6Carbon8GeometryL15ManhattanLengthENS0_5PointE", scope: !16, file: !15, line: 9, type: !29, scopeLine: 9, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0, retainedNodes: !22)
// CHECK:STDOUT: !29 = !DISubroutineType(types: !30)
// CHECK:STDOUT: !30 = !{!13, !18}
// CHECK:STDOUT: !31 = distinct !DILocation(line: 9, column: 37, scope: !28, inlinedAt: !32)
// CHECK:STDOUT: !32 = distinct !DILocation(line: 3, column: 10, scope: !10)
// CHECK:STDOUT: !33 = !DILocalVariable(name: "return_storage", scope: !28, file: !15, line: 9, type: !13)
// CHECK:STDOUT: !34 = !DILocation(line: 3, column: 3, scope: !10)
// CHECK:STDOUT: !35 = !DILocation(line: 4, column: 1, scope: !10)
// CHECK:STDOUT: !36 = distinct !DISubprogram(name: "~Point", linkageName: "_ZN6Carbon8Geometry5PointD2Ev", scope: !18, file: !15, line: 4, type: !37, scopeLine: 4, flags: DIFlagArtificial | DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, declaration: !40, retainedNodes: !22)
// CHECK:STDOUT: !37 = !DISubroutineType(types: !38)
// CHECK:STDOUT: !38 = !{null, !39}
// CHECK:STDOUT: !39 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !18, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
// CHECK:STDOUT: !40 = !DISubprogram(name: "~Point", linkageName: "_ZN6Carbon8Geometry5PointD4Ev", scope: !18, type: !37, flags: DIFlagPublic | DIFlagArtificial | DIFlagPrototyped, spFlags: 0)
// CHECK:STDOUT: !41 = !DILocalVariable(name: "this", arg: 1, scope: !36, type: !42, flags: DIFlagArtificial | DIFlagObjectPointer)
// CHECK:STDOUT: !42 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !18, size: 64)
// CHECK:STDOUT: !43 = !DILocation(line: 0, scope: !36)
// CHECK:STDOUT: !44 = !DILocation(line: 4, column: 13, scope: !36)
// CHECK:STDOUT: !45 = distinct !DISubprogram(name: "__destroy_thunk", linkageName: "_C__destroy_thunk:thunk.Point.Geometry", scope: null, file: !15, line: 4, type: !46, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !49)
// CHECK:STDOUT: !46 = !DISubroutineType(types: !47)
// CHECK:STDOUT: !47 = !{null, !48}
// CHECK:STDOUT: !48 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !49 = !{!50}
// CHECK:STDOUT: !50 = !DILocalVariable(arg: 1, scope: !45, type: !48)
// CHECK:STDOUT: !51 = !DILocation(line: 4, column: 1, scope: !45)
// CHECK:STDOUT: !52 = distinct !DISubprogram(name: "Op", linkageName: "_COp.d8c271b64a9e6f5b:core.SubobjectDestroy.Core", scope: null, file: !15, line: 4, type: !46, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !53)
// CHECK:STDOUT: !53 = !{!54}
// CHECK:STDOUT: !54 = !DILocalVariable(arg: 1, scope: !52, type: !48)
// CHECK:STDOUT: !55 = !DILocation(line: 4, column: 1, scope: !52)
// CHECK:STDOUT: !56 = distinct !DISubprogram(name: "Op", linkageName: "_COp.ae01a68f1a92ee86:core.SubobjectDestroy.Core", scope: null, file: !15, line: 4, type: !46, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !57)
// CHECK:STDOUT: !57 = !{!58}
// CHECK:STDOUT: !58 = !DILocalVariable(arg: 1, scope: !56, type: !48)
// CHECK:STDOUT: !59 = !DILocation(line: 4, column: 1, scope: !56)
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "ManhattanLength__carbon_thunk", linkageName: "_CManhattanLength__carbon_thunk.Geometry", scope: null, file: !15, line: 9, type: !61, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !63)
// CHECK:STDOUT: !61 = !DISubroutineType(types: !62)
// CHECK:STDOUT: !62 = !{null, !48, !13}
// CHECK:STDOUT: !63 = !{!64, !65}
// CHECK:STDOUT: !64 = !DILocalVariable(arg: 1, scope: !60, type: !48)
// CHECK:STDOUT: !65 = !DILocalVariable(arg: 2, scope: !60, type: !13)
// CHECK:STDOUT: !66 = !DILocation(line: 9, column: 1, scope: !60)
// CHECK:STDOUT: !67 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.9bec951110469d38", scope: null, file: !68, line: 36, type: !46, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !69)
// CHECK:STDOUT: !68 = !DIFile(filename: "{{.*}}/prelude/destroy.carbon", directory: "")
// CHECK:STDOUT: !69 = !{!70}
// CHECK:STDOUT: !70 = !DILocalVariable(arg: 1, scope: !67, type: !48)
// CHECK:STDOUT: !71 = !DILocation(line: 38, column: 5, scope: !67)
// CHECK:STDOUT: !72 = !DILocation(line: 36, column: 1, scope: !67)
// CHECK:STDOUT: !73 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.f127f30143696d51", scope: null, file: !68, line: 36, type: !74, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !76)
// CHECK:STDOUT: !74 = !DISubroutineType(types: !75)
// CHECK:STDOUT: !75 = !{null, !13}
// CHECK:STDOUT: !76 = !{!77}
// CHECK:STDOUT: !77 = !DILocalVariable(arg: 1, scope: !73, type: !13)
// CHECK:STDOUT: !78 = !DILocation(line: 36, column: 1, scope: !73)
