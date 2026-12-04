// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/parts/form.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/function/generic/import_call.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/function/generic/import_call.carbon

// Test calls in generics and templates where the caller, specific, and/or
// resolved callee are in different files, covering expression category
// computation, return storage slot lookup, and call lowering.

// --- lib_form.carbon
library "[[@TEST_NAME]]";

import Core library "prelude/parts/form";

class Big {
  var a: i32;
  var b: i32;
  var c: i32;
}

fn FreeGetVal(generic T: type, x: T) ->? form(val T) {
  return x;
}

fn FreeGetRef(generic T: type, p: T*) -> ref T {
  return *p;
}

interface Source {
  fn GetVal(self) ->? form(val i32);
  fn GetRef(self) -> ref i32;
  fn GetBig(self) -> Big;
  fn GetGeneric(self, generic U: type, p: U*) -> ref U;
}

fn FreeGetVar(generic T: Source, x: T) -> Big {
  return x.GetBig();
}

fn ForwardVal(generic T: Source, x: T) -> i32 {
  return x.GetVal();
}

fn ForwardRef(generic T: Source, x: T) -> ref i32 {
  return x.GetRef();
}

fn ForwardBig(generic T: Source, x: T) -> Big {
  return x.GetBig();
}

fn ForwardGeneric(generic T: Source, generic U: type, x: T, p: U*) -> ref U {
  return x.GetGeneric(U, p);
}

// --- use_form.carbon
library "[[@TEST_NAME]]";

import library "lib_form";

fn ForwardFreeVal(template T: type, x: T) -> T {
  return FreeGetVal(T, x);
}

fn ForwardFreeRef(template T: type, p: T*) -> ref T {
  return FreeGetRef(T, p);
}

fn ForwardFreeVar(template T: type, x: T) -> Big {
  return FreeGetVar(T, x);
}

class MySource {
  var p: i32*;
  impl as Source {
    fn GetVal(self) ->? form(val i32) { return *self.p; }
    fn GetRef(self) -> ref i32 { return *self.p; }
    fn GetBig(self) -> Big {
      return {.a = *self.p, .b = 2, .c = 3};
    }
    fn GetGeneric(unused self, generic U: type, q: U*) -> ref U {
      return *q;
    }
  }
}

fn TestForms() -> i32 {
  var target: i32 = ForwardFreeVal(i32, 1);
  let ref r: i32 = ForwardFreeRef(i32, &target);

  var s: MySource = {.p = &target};
  var b1: Big = ForwardFreeVar(MySource, s);
  let v2: i32 = ForwardVal(MySource, s);
  ForwardRef(MySource, s) = r;
  var b2: Big = ForwardBig(MySource, s);
  ForwardGeneric(MySource, i32, s, &b2.a) = v2;

  return b1.a;
}

// --- base_init.carbon
library "[[@TEST_NAME]]";

class Big {
  var a: i32;
  var b: i32;
  var c: i32;
}

interface ValSource {
  fn Get(self) -> i32;
}

eval fn MakeImportedConstBig() -> Big {
  return {.a = 10, .b = 20, .c = 30};
}

fn MakeGenericBig(unused generic U: type, x: i32) -> Big {
  return {.a = x, .b = 2, .c = 3};
}

class ImportedMaker {
  var v: i32;
  fn MakeFromSource(self, generic V: ValSource, src: V) -> Big {
    return {.a = self.v, .b = src.Get(), .c = 3};
  }
  eval fn MakeStaticConst() -> Big {
    return {.a = 70, .b = 80, .c = 90};
  }
}

// --- lib_init.carbon
library "[[@TEST_NAME]]";

import library "base_init";

class Outer {
  var runtime_val: i32;
  var const_big: Big;
}

eval fn MakeLocalConstBig() -> Big {
  return {.a = 40, .b = 50, .c = 60};
}

fn BuildOuter(generic T: ValSource, x: T) -> Outer {
  return {.runtime_val = x.Get(), .const_big = MakeImportedConstBig()};
}

fn BuildOuterLocal(generic T: ValSource, x: T) -> Outer {
  return {.runtime_val = x.Get(), .const_big = MakeLocalConstBig()};
}

// --- use_init.carbon
library "[[@TEST_NAME]]";

import library "base_init";
import library "lib_init";

class Maker {
  var v: i32;
  impl as ValSource {
    fn Get(self) -> i32 { return self.v; }
  }
}

fn ReturnTemplateDest(template Dest: type, x: i32) -> Dest {
  return MakeGenericBig(i32, x);
}

fn CallTemplateMethod(template T: type, generic U: ValSource, x: T, y: U) -> Big {
  return x.MakeFromSource(U, y);
}

fn BuildTemplateOuter(template T: type, x: i32) -> Outer {
  return {.runtime_val = x, .const_big = T.MakeStaticConst()};
}

fn TestInit(x: i32) -> i32 {
  var m: Maker = {.v = x};
  var im: ImportedMaker = {.v = x};
  var o1: Outer = BuildOuter(Maker, m);
  var o2: Outer = BuildOuterLocal(Maker, m);
  var b1: Big = ReturnTemplateDest(Big, o1.const_big.a);
  var b2: Big = CallTemplateMethod(ImportedMaker, Maker, im, m);
  var o3: Outer = BuildTemplateOuter(ImportedMaker, o2.const_big.c);
  b2.b = b1.a;
  return o3.const_big.a;
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'lib_form.carbon'
// CHECK:STDOUT: source_filename = "lib_form.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!19}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "lib_form.carbon", directory: "")
// CHECK:STDOUT: !19 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !18, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'use_form.carbon'
// CHECK:STDOUT: source_filename = "use_form.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @"_CGetVal.MySource.Main:Source.Main"(ptr %self) #0 !dbg !30 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc20_53.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !35
// CHECK:STDOUT:   %.loc20_53.2 = load ptr, ptr %.loc20_53.1.p, align 8, !dbg !35
// CHECK:STDOUT:   %.loc20_48.2 = load i32, ptr %.loc20_53.2, align 4, !dbg !36
// CHECK:STDOUT:   ret i32 %.loc20_48.2, !dbg !37
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define ptr @"_CGetRef.MySource.Main:Source.Main"(ptr %self) #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc21_46.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !44
// CHECK:STDOUT:   %.loc21_46.2 = load ptr, ptr %.loc21_46.1.p, align 8, !dbg !44
// CHECK:STDOUT:   ret ptr %.loc21_46.2, !dbg !46
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CGetBig.MySource.Main:Source.Main"(ptr sret({ i32, i32, i32 }) %return, ptr %self) #0 !dbg !48 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc23_25.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !53
// CHECK:STDOUT:   %.loc23_25.2 = load ptr, ptr %.loc23_25.1.p, align 8, !dbg !53
// CHECK:STDOUT:   %.loc23_20.2 = load i32, ptr %.loc23_25.2, align 4, !dbg !54
// CHECK:STDOUT:   %.loc23_43.2.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !55
// CHECK:STDOUT:   store i32 %.loc23_20.2, ptr %.loc23_43.2.a, align 4, !dbg !55
// CHECK:STDOUT:   %.loc23_43.5.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !55
// CHECK:STDOUT:   %.loc23_43.8.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !55
// CHECK:STDOUT:   store i32 2, ptr %.loc23_43.5.b, align 4, !dbg !55
// CHECK:STDOUT:   store i32 3, ptr %.loc23_43.8.c, align 4, !dbg !55
// CHECK:STDOUT:   ret void, !dbg !56
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CTestForms.Main() #0 !dbg !58 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %target.var = alloca i32, align 4, !dbg !61
// CHECK:STDOUT:   %s.var = alloca { ptr }, align 8, !dbg !71
// CHECK:STDOUT:   %b1.var = alloca { i32, i32, i32 }, align 4, !dbg !76
// CHECK:STDOUT:   %b2.var = alloca { i32, i32, i32 }, align 4, !dbg !87
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %target.var), !dbg !61
// CHECK:STDOUT:   %ForwardFreeVal.call = call i32 @_CForwardFreeVal.Main.55456748a8a2eb70(i32 1), !dbg !62
// CHECK:STDOUT:   store i32 %ForwardFreeVal.call, ptr %target.var, align 4, !dbg !61
// CHECK:STDOUT:   %ForwardFreeRef.call = call ptr @_CForwardFreeRef.Main.55456748a8a2eb70(ptr %target.var), !dbg !68
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var), !dbg !71
// CHECK:STDOUT:   %.loc35_34.2.p = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !74
// CHECK:STDOUT:   store ptr %target.var, ptr %.loc35_34.2.p, align 8, !dbg !74
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b1.var), !dbg !76
// CHECK:STDOUT:   call void @_CForwardFreeVar.Main.0a0992ca8c4e9c06(ptr %b1.var, ptr %s.var), !dbg !78
// CHECK:STDOUT:   %ForwardVal.call = call i32 @_CForwardVal.Main.a51a15b96cd4d0ea(ptr %s.var), !dbg !81
// CHECK:STDOUT:   %ForwardRef.call = call ptr @_CForwardRef.Main.a51a15b96cd4d0ea(ptr %s.var), !dbg !85
// CHECK:STDOUT:   %.loc38_29 = load i32, ptr %ForwardFreeRef.call, align 4, !dbg !86
// CHECK:STDOUT:   store i32 %.loc38_29, ptr %ForwardRef.call, align 4, !dbg !85
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b2.var), !dbg !87
// CHECK:STDOUT:   call void @_CForwardBig.Main.a51a15b96cd4d0ea(ptr %b2.var, ptr %s.var), !dbg !89
// CHECK:STDOUT:   %.loc40_39.a = getelementptr inbounds nuw i8, ptr %b2.var, i64 0, !dbg !92
// CHECK:STDOUT:   %ForwardGeneric.call = call ptr @_CForwardGeneric.Main.eaf9a7fdece77f4d(ptr %s.var, ptr %.loc40_39.a), !dbg !94
// CHECK:STDOUT:   store i32 %ForwardVal.call, ptr %ForwardGeneric.call, align 4, !dbg !94
// CHECK:STDOUT:   %.loc42_12.1.a = getelementptr inbounds nuw i8, ptr %b1.var, i64 0, !dbg !98
// CHECK:STDOUT:   %.loc42_12.2 = load i32, ptr %.loc42_12.1.a, align 4, !dbg !98
// CHECK:STDOUT:   ret i32 %.loc42_12.2, !dbg !99
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CForwardFreeVal.Main.55456748a8a2eb70(i32 %x) #0 !dbg !100 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %FreeGetVal.call = call i32 @_CFreeGetVal.Main.55456748a8a2eb70(i32 %x), !dbg !106
// CHECK:STDOUT:   ret i32 %FreeGetVal.call, !dbg !107
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardFreeRef.Main.55456748a8a2eb70(ptr %p) #0 !dbg !109 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %FreeGetRef.call = call ptr @_CFreeGetRef.Main.55456748a8a2eb70(ptr %p), !dbg !115
// CHECK:STDOUT:   ret ptr %FreeGetRef.call, !dbg !116
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CForwardFreeVar.Main.0a0992ca8c4e9c06(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !118 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CFreeGetVar.Main.a51a15b96cd4d0ea(ptr %return, ptr %x), !dbg !124
// CHECK:STDOUT:   ret void, !dbg !125
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CForwardVal.Main.a51a15b96cd4d0ea(ptr %x) #0 !dbg !127 {
// CHECK:STDOUT:   %1 = call i32 @"_CGetVal.MySource.Main:Source.Main"(ptr %x), !dbg !132
// CHECK:STDOUT:   ret i32 %1, !dbg !133
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardRef.Main.a51a15b96cd4d0ea(ptr %x) #0 !dbg !135 {
// CHECK:STDOUT:   %1 = call ptr @"_CGetRef.MySource.Main:Source.Main"(ptr %x), !dbg !140
// CHECK:STDOUT:   ret ptr %1, !dbg !141
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CForwardBig.Main.a51a15b96cd4d0ea(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !143 {
// CHECK:STDOUT:   call void @"_CGetBig.MySource.Main:Source.Main"(ptr %return, ptr %x), !dbg !148
// CHECK:STDOUT:   ret void, !dbg !149
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardGeneric.Main.eaf9a7fdece77f4d(ptr %x, ptr %p) #0 !dbg !151 {
// CHECK:STDOUT:   %1 = call ptr @"_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70"(ptr %x, ptr %p), !dbg !158
// CHECK:STDOUT:   ret ptr %1, !dbg !160
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CFreeGetVal.Main.55456748a8a2eb70(i32 %x) #0 !dbg !162 {
// CHECK:STDOUT:   ret i32 %x, !dbg !168
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CFreeGetRef.Main.55456748a8a2eb70(ptr %p) #0 !dbg !170 {
// CHECK:STDOUT:   ret ptr %p, !dbg !177
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CFreeGetVar.Main.a51a15b96cd4d0ea(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !179 {
// CHECK:STDOUT:   call void @"_CGetBig.MySource.Main:Source.Main"(ptr %return, ptr %x), !dbg !184
// CHECK:STDOUT:   ret void, !dbg !185
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @"_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70"(ptr %self, ptr %q) #0 !dbg !187 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret ptr %q, !dbg !196
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!22}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !18 = !DIFile(filename: "lib_form.carbon", directory: "")
// CHECK:STDOUT: !20 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !21 = !DIFile(filename: "use_form.carbon", directory: "")
// CHECK:STDOUT: !22 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !21, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !24 = !{!20, !23}
// CHECK:STDOUT: !25 = !DISubroutineType(types: !24)
// CHECK:STDOUT: !26 = !{!23, !23}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = !{!20}
// CHECK:STDOUT: !29 = !DISubroutineType(types: !28)
// CHECK:STDOUT: !30 = distinct !DISubprogram(name: "GetVal", linkageName: "_CGetVal.MySource.Main:Source.Main", scope: null, file: !21, line: 20, type: !25, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !38)
// CHECK:STDOUT: !31 = !DILocalVariable(arg: 1, scope: !30, type: !23)
// CHECK:STDOUT: !35 = !DILocation(line: 20, column: 49, scope: !30)
// CHECK:STDOUT: !36 = !DILocation(line: 20, column: 48, scope: !30)
// CHECK:STDOUT: !37 = !DILocation(line: 20, column: 41, scope: !30)
// CHECK:STDOUT: !38 = !{!31}
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "GetRef", linkageName: "_CGetRef.MySource.Main:Source.Main", scope: null, file: !21, line: 21, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !47)
// CHECK:STDOUT: !40 = !DILocalVariable(arg: 1, scope: !39, type: !23)
// CHECK:STDOUT: !44 = !DILocation(line: 21, column: 42, scope: !39)
// CHECK:STDOUT: !46 = !DILocation(line: 21, column: 34, scope: !39)
// CHECK:STDOUT: !47 = !{!40}
// CHECK:STDOUT: !48 = distinct !DISubprogram(name: "GetBig", linkageName: "_CGetBig.MySource.Main:Source.Main", scope: null, file: !21, line: 22, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !57)
// CHECK:STDOUT: !49 = !DILocalVariable(arg: 1, scope: !48, type: !23)
// CHECK:STDOUT: !53 = !DILocation(line: 23, column: 21, scope: !48)
// CHECK:STDOUT: !54 = !DILocation(line: 23, column: 20, scope: !48)
// CHECK:STDOUT: !55 = !DILocation(line: 23, column: 14, scope: !48)
// CHECK:STDOUT: !56 = !DILocation(line: 23, column: 7, scope: !48)
// CHECK:STDOUT: !57 = !{!49}
// CHECK:STDOUT: !58 = distinct !DISubprogram(name: "TestForms", linkageName: "_CTestForms.Main", scope: null, file: !21, line: 31, type: !29, spFlags: DISPFlagDefinition, unit: !22)
// CHECK:STDOUT: !61 = !DILocation(line: 32, column: 3, scope: !58)
// CHECK:STDOUT: !62 = !DILocation(line: 32, column: 21, scope: !58)
// CHECK:STDOUT: !63 = !{!20, !20}
// CHECK:STDOUT: !64 = !DISubroutineType(types: !63)
// CHECK:STDOUT: !68 = !DILocation(line: 33, column: 20, scope: !58)
// CHECK:STDOUT: !71 = !DILocation(line: 35, column: 3, scope: !58)
// CHECK:STDOUT: !74 = !DILocation(line: 35, column: 21, scope: !58)
// CHECK:STDOUT: !76 = !DILocation(line: 36, column: 3, scope: !58)
// CHECK:STDOUT: !78 = !DILocation(line: 36, column: 17, scope: !58)
// CHECK:STDOUT: !81 = !DILocation(line: 37, column: 17, scope: !58)
// CHECK:STDOUT: !85 = !DILocation(line: 38, column: 3, scope: !58)
// CHECK:STDOUT: !86 = !DILocation(line: 38, column: 29, scope: !58)
// CHECK:STDOUT: !87 = !DILocation(line: 39, column: 3, scope: !58)
// CHECK:STDOUT: !89 = !DILocation(line: 39, column: 17, scope: !58)
// CHECK:STDOUT: !92 = !DILocation(line: 40, column: 37, scope: !58)
// CHECK:STDOUT: !94 = !DILocation(line: 40, column: 3, scope: !58)
// CHECK:STDOUT: !95 = !{!23, !23, !23}
// CHECK:STDOUT: !96 = !DISubroutineType(types: !95)
// CHECK:STDOUT: !98 = !DILocation(line: 42, column: 10, scope: !58)
// CHECK:STDOUT: !99 = !DILocation(line: 42, column: 3, scope: !58)
// CHECK:STDOUT: !100 = distinct !DISubprogram(name: "ForwardFreeVal", linkageName: "_CForwardFreeVal.Main.55456748a8a2eb70", scope: null, file: !21, line: 5, type: !64, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !108)
// CHECK:STDOUT: !101 = !DILocalVariable(arg: 1, scope: !100, type: !20)
// CHECK:STDOUT: !106 = !DILocation(line: 6, column: 10, scope: !100)
// CHECK:STDOUT: !107 = !DILocation(line: 6, column: 3, scope: !100)
// CHECK:STDOUT: !108 = !{!101}
// CHECK:STDOUT: !109 = distinct !DISubprogram(name: "ForwardFreeRef", linkageName: "_CForwardFreeRef.Main.55456748a8a2eb70", scope: null, file: !21, line: 9, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !117)
// CHECK:STDOUT: !110 = !DILocalVariable(arg: 1, scope: !109, type: !23)
// CHECK:STDOUT: !115 = !DILocation(line: 10, column: 10, scope: !109)
// CHECK:STDOUT: !116 = !DILocation(line: 10, column: 3, scope: !109)
// CHECK:STDOUT: !117 = !{!110}
// CHECK:STDOUT: !118 = distinct !DISubprogram(name: "ForwardFreeVar", linkageName: "_CForwardFreeVar.Main.0a0992ca8c4e9c06", scope: null, file: !21, line: 13, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !126)
// CHECK:STDOUT: !119 = !DILocalVariable(arg: 1, scope: !118, type: !23)
// CHECK:STDOUT: !124 = !DILocation(line: 14, column: 10, scope: !118)
// CHECK:STDOUT: !125 = !DILocation(line: 14, column: 3, scope: !118)
// CHECK:STDOUT: !126 = !{!119}
// CHECK:STDOUT: !127 = distinct !DISubprogram(name: "ForwardVal", linkageName: "_CForwardVal.Main.a51a15b96cd4d0ea", scope: null, file: !18, line: 30, type: !25, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !134)
// CHECK:STDOUT: !128 = !DILocalVariable(arg: 1, scope: !127, type: !23)
// CHECK:STDOUT: !132 = !DILocation(line: 31, column: 10, scope: !127)
// CHECK:STDOUT: !133 = !DILocation(line: 31, column: 3, scope: !127)
// CHECK:STDOUT: !134 = !{!128}
// CHECK:STDOUT: !135 = distinct !DISubprogram(name: "ForwardRef", linkageName: "_CForwardRef.Main.a51a15b96cd4d0ea", scope: null, file: !18, line: 34, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !142)
// CHECK:STDOUT: !136 = !DILocalVariable(arg: 1, scope: !135, type: !23)
// CHECK:STDOUT: !140 = !DILocation(line: 35, column: 10, scope: !135)
// CHECK:STDOUT: !141 = !DILocation(line: 35, column: 3, scope: !135)
// CHECK:STDOUT: !142 = !{!136}
// CHECK:STDOUT: !143 = distinct !DISubprogram(name: "ForwardBig", linkageName: "_CForwardBig.Main.a51a15b96cd4d0ea", scope: null, file: !18, line: 38, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !150)
// CHECK:STDOUT: !144 = !DILocalVariable(arg: 1, scope: !143, type: !23)
// CHECK:STDOUT: !148 = !DILocation(line: 39, column: 10, scope: !143)
// CHECK:STDOUT: !149 = !DILocation(line: 39, column: 3, scope: !143)
// CHECK:STDOUT: !150 = !{!144}
// CHECK:STDOUT: !151 = distinct !DISubprogram(name: "ForwardGeneric", linkageName: "_CForwardGeneric.Main.eaf9a7fdece77f4d", scope: null, file: !18, line: 42, type: !96, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !161)
// CHECK:STDOUT: !152 = !DILocalVariable(arg: 1, scope: !151, type: !23)
// CHECK:STDOUT: !153 = !DILocalVariable(arg: 2, scope: !151, type: !23)
// CHECK:STDOUT: !158 = !DILocation(line: 43, column: 10, scope: !151)
// CHECK:STDOUT: !160 = !DILocation(line: 43, column: 3, scope: !151)
// CHECK:STDOUT: !161 = !{!152, !153}
// CHECK:STDOUT: !162 = distinct !DISubprogram(name: "FreeGetVal", linkageName: "_CFreeGetVal.Main.55456748a8a2eb70", scope: null, file: !18, line: 11, type: !64, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !169)
// CHECK:STDOUT: !163 = !DILocalVariable(arg: 1, scope: !162, type: !20)
// CHECK:STDOUT: !168 = !DILocation(line: 12, column: 3, scope: !162)
// CHECK:STDOUT: !169 = !{!163}
// CHECK:STDOUT: !170 = distinct !DISubprogram(name: "FreeGetRef", linkageName: "_CFreeGetRef.Main.55456748a8a2eb70", scope: null, file: !18, line: 15, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !178)
// CHECK:STDOUT: !171 = !DILocalVariable(arg: 1, scope: !170, type: !23)
// CHECK:STDOUT: !177 = !DILocation(line: 16, column: 3, scope: !170)
// CHECK:STDOUT: !178 = !{!171}
// CHECK:STDOUT: !179 = distinct !DISubprogram(name: "FreeGetVar", linkageName: "_CFreeGetVar.Main.a51a15b96cd4d0ea", scope: null, file: !18, line: 26, type: !27, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !186)
// CHECK:STDOUT: !180 = !DILocalVariable(arg: 1, scope: !179, type: !23)
// CHECK:STDOUT: !184 = !DILocation(line: 27, column: 10, scope: !179)
// CHECK:STDOUT: !185 = !DILocation(line: 27, column: 3, scope: !179)
// CHECK:STDOUT: !186 = !{!180}
// CHECK:STDOUT: !187 = distinct !DISubprogram(name: "GetGeneric", linkageName: "_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70", scope: null, file: !21, line: 25, type: !96, spFlags: DISPFlagDefinition, unit: !22, retainedNodes: !197)
// CHECK:STDOUT: !188 = !DILocalVariable(arg: 1, scope: !187, type: !23)
// CHECK:STDOUT: !189 = !DILocalVariable(arg: 2, scope: !187, type: !23)
// CHECK:STDOUT: !196 = !DILocation(line: 26, column: 7, scope: !187)
// CHECK:STDOUT: !197 = !{!188, !189}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'base_init.carbon'
// CHECK:STDOUT: source_filename = "base_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Big.val.561.loc14_37 = internal constant { i32, i32, i32 } { i32 10, i32 20, i32 30 }
// CHECK:STDOUT: @Big.val.b90.loc27_39 = internal constant { i32, i32, i32 } { i32 70, i32 80, i32 90 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeImportedConstBig.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !202 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc14_36.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !205
// CHECK:STDOUT:   %.loc14_36.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !205
// CHECK:STDOUT:   %.loc14_36.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !205
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.561.loc14_37, i64 12, i1 false), !dbg !206
// CHECK:STDOUT:   ret void, !dbg !206
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeStaticConst.ImportedMaker.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !207 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc27_38.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !210
// CHECK:STDOUT:   %.loc27_38.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !210
// CHECK:STDOUT:   %.loc27_38.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !210
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.b90.loc27_39, i64 12, i1 false), !dbg !211
// CHECK:STDOUT:   ret void, !dbg !211
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.memcpy.p0.p0.i64, { 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!199}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !198 = !DIFile(filename: "base_init.carbon", directory: "")
// CHECK:STDOUT: !199 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !198, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !200 = !{!23}
// CHECK:STDOUT: !201 = !DISubroutineType(types: !200)
// CHECK:STDOUT: !202 = distinct !DISubprogram(name: "MakeImportedConstBig", linkageName: "_CMakeImportedConstBig.Main", scope: null, file: !198, line: 13, type: !201, spFlags: DISPFlagDefinition, unit: !199)
// CHECK:STDOUT: !205 = !DILocation(line: 14, column: 10, scope: !202)
// CHECK:STDOUT: !206 = !DILocation(line: 14, column: 3, scope: !202)
// CHECK:STDOUT: !207 = distinct !DISubprogram(name: "MakeStaticConst", linkageName: "_CMakeStaticConst.ImportedMaker.Main", scope: null, file: !198, line: 26, type: !201, spFlags: DISPFlagDefinition, unit: !199)
// CHECK:STDOUT: !210 = !DILocation(line: 27, column: 12, scope: !207)
// CHECK:STDOUT: !211 = !DILocation(line: 27, column: 5, scope: !207)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'lib_init.carbon'
// CHECK:STDOUT: source_filename = "lib_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Big.val.loc11_37 = internal constant { i32, i32, i32 } { i32 40, i32 50, i32 60 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeLocalConstBig.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !214 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc11_36.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !217
// CHECK:STDOUT:   %.loc11_36.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !217
// CHECK:STDOUT:   %.loc11_36.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !217
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.loc11_37, i64 12, i1 false), !dbg !218
// CHECK:STDOUT:   ret void, !dbg !218
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeImportedConstBig.Main(ptr sret({ i32, i32, i32 }))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!213}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !200 = !{!23}
// CHECK:STDOUT: !201 = !DISubroutineType(types: !200)
// CHECK:STDOUT: !212 = !DIFile(filename: "lib_init.carbon", directory: "")
// CHECK:STDOUT: !213 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !212, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !214 = distinct !DISubprogram(name: "MakeLocalConstBig", linkageName: "_CMakeLocalConstBig.Main", scope: null, file: !212, line: 10, type: !201, spFlags: DISPFlagDefinition, unit: !213)
// CHECK:STDOUT: !217 = !DILocation(line: 11, column: 10, scope: !214)
// CHECK:STDOUT: !218 = !DILocation(line: 11, column: 3, scope: !214)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'use_init.carbon'
// CHECK:STDOUT: source_filename = "use_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @const.anon = internal constant { i32, i32, i32 } { i32 40, i32 50, i32 60 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %self) #0 !dbg !221 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc9_38.1.v = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !226
// CHECK:STDOUT:   %.loc9_38.2 = load i32, ptr %.loc9_38.1.v, align 4, !dbg !226
// CHECK:STDOUT:   ret i32 %.loc9_38.2, !dbg !227
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CTestInit.Main(i32 %x) #0 !dbg !229 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %m.var = alloca { i32 }, align 4, !dbg !234
// CHECK:STDOUT:   %im.var = alloca { i32 }, align 4, !dbg !238
// CHECK:STDOUT:   %o1.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !242
// CHECK:STDOUT:   %o2.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !246
// CHECK:STDOUT:   %b1.var = alloca { i32, i32, i32 }, align 4, !dbg !250
// CHECK:STDOUT:   %b2.var = alloca { i32, i32, i32 }, align 4, !dbg !256
// CHECK:STDOUT:   %o3.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !261
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %m.var), !dbg !234
// CHECK:STDOUT:   %.loc26_25.2.v = getelementptr inbounds nuw i8, ptr %m.var, i64 0, !dbg !236
// CHECK:STDOUT:   store i32 %x, ptr %.loc26_25.2.v, align 4, !dbg !236
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %im.var), !dbg !238
// CHECK:STDOUT:   %.loc27_34.2.v = getelementptr inbounds nuw i8, ptr %im.var, i64 0, !dbg !240
// CHECK:STDOUT:   store i32 %x, ptr %.loc27_34.2.v, align 4, !dbg !240
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o1.var), !dbg !242
// CHECK:STDOUT:   call void @_CBuildOuter.Main.426281d6347fcc18(ptr %o1.var, ptr %m.var), !dbg !244
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o2.var), !dbg !246
// CHECK:STDOUT:   call void @_CBuildOuterLocal.Main.426281d6347fcc18(ptr %o2.var, ptr %m.var), !dbg !248
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b1.var), !dbg !250
// CHECK:STDOUT:   %.loc30_43.const_big = getelementptr inbounds nuw i8, ptr %o1.var, i64 4, !dbg !251
// CHECK:STDOUT:   %.loc30_53.1.a = getelementptr inbounds nuw i8, ptr %.loc30_43.const_big, i64 0, !dbg !251
// CHECK:STDOUT:   %.loc30_53.2 = load i32, ptr %.loc30_53.1.a, align 4, !dbg !251
// CHECK:STDOUT:   call void @_CReturnTemplateDest.Main.4e7cc8e2f5e96e27(ptr %b1.var, i32 %.loc30_53.2), !dbg !252
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b2.var), !dbg !256
// CHECK:STDOUT:   call void @_CCallTemplateMethod.Main.359d5660580969b5(ptr %b2.var, ptr %im.var, ptr %m.var), !dbg !259
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o3.var), !dbg !261
// CHECK:STDOUT:   %.loc32_55.const_big = getelementptr inbounds nuw i8, ptr %o2.var, i64 4, !dbg !262
// CHECK:STDOUT:   %.loc32_65.1.c = getelementptr inbounds nuw i8, ptr %.loc32_55.const_big, i64 8, !dbg !262
// CHECK:STDOUT:   %.loc32_65.2 = load i32, ptr %.loc32_65.1.c, align 4, !dbg !262
// CHECK:STDOUT:   call void @_CBuildTemplateOuter.Main.e2f71c3e03c0c53b(ptr %o3.var, i32 %.loc32_65.2), !dbg !263
// CHECK:STDOUT:   %.loc33_5.b = getelementptr inbounds nuw i8, ptr %b2.var, i64 4, !dbg !265
// CHECK:STDOUT:   %.loc33_12.1.a = getelementptr inbounds nuw i8, ptr %b1.var, i64 0, !dbg !266
// CHECK:STDOUT:   %.loc33_12.2 = load i32, ptr %.loc33_12.1.a, align 4, !dbg !266
// CHECK:STDOUT:   store i32 %.loc33_12.2, ptr %.loc33_5.b, align 4, !dbg !265
// CHECK:STDOUT:   %.loc34_12.const_big = getelementptr inbounds nuw i8, ptr %o3.var, i64 4, !dbg !267
// CHECK:STDOUT:   %.loc34_22.1.a = getelementptr inbounds nuw i8, ptr %.loc34_12.const_big, i64 0, !dbg !267
// CHECK:STDOUT:   %.loc34_22.2 = load i32, ptr %.loc34_22.1.a, align 4, !dbg !267
// CHECK:STDOUT:   ret i32 %.loc34_22.2, !dbg !268
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeStaticConst.ImportedMaker.Main(ptr sret({ i32, i32, i32 }))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildOuter.Main.426281d6347fcc18(ptr sret({ i32, { i32, i32, i32 } }) %return, ptr %x) #0 !dbg !270 {
// CHECK:STDOUT:   %1 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %x), !dbg !275
// CHECK:STDOUT:   %const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !276
// CHECK:STDOUT:   call void @_CMakeImportedConstBig.Main(ptr %const_big), !dbg !277
// CHECK:STDOUT:   %runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !276
// CHECK:STDOUT:   store i32 %1, ptr %runtime_val, align 4, !dbg !276
// CHECK:STDOUT:   ret void, !dbg !278
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildOuterLocal.Main.426281d6347fcc18(ptr sret({ i32, { i32, i32, i32 } }) %return, ptr %x) #0 !dbg !280 {
// CHECK:STDOUT:   %1 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %x), !dbg !285
// CHECK:STDOUT:   %const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !286
// CHECK:STDOUT:   %runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !286
// CHECK:STDOUT:   store i32 %1, ptr %runtime_val, align 4, !dbg !286
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %const_big, ptr align 4 @const.anon, i64 12, i1 false), !dbg !286
// CHECK:STDOUT:   ret void, !dbg !287
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CReturnTemplateDest.Main.4e7cc8e2f5e96e27(ptr sret({ i32, i32, i32 }) %return, i32 %x) #0 !dbg !289 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CMakeGenericBig.Main.55456748a8a2eb70(ptr %return, i32 %x), !dbg !296
// CHECK:STDOUT:   ret void, !dbg !295
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CCallTemplateMethod.Main.359d5660580969b5(ptr sret({ i32, i32, i32 }) %return, ptr %x, ptr %y) #0 !dbg !298 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18(ptr %return, ptr %x, ptr %y), !dbg !305
// CHECK:STDOUT:   ret void, !dbg !307
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildTemplateOuter.Main.e2f71c3e03c0c53b(ptr sret({ i32, { i32, i32, i32 } }) %return, i32 %x) #0 !dbg !309 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.15a388.1.const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !316
// CHECK:STDOUT:   call void @_CMakeStaticConst.ImportedMaker.Main(ptr %.15a388.1.const_big), !dbg !315
// CHECK:STDOUT:   %.loc22_61.2.runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !316
// CHECK:STDOUT:   store i32 %x, ptr %.loc22_61.2.runtime_val, align 4, !dbg !316
// CHECK:STDOUT:   ret void, !dbg !317
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeLocalConstBig.Main(ptr sret({ i32, i32, i32 }))
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeImportedConstBig.Main(ptr sret({ i32, i32, i32 }))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CMakeGenericBig.Main.55456748a8a2eb70(ptr sret({ i32, i32, i32 }) %return, i32 %x) #0 !dbg !319 {
// CHECK:STDOUT:   %a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !325
// CHECK:STDOUT:   store i32 %x, ptr %a, align 4, !dbg !325
// CHECK:STDOUT:   %b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !325
// CHECK:STDOUT:   %c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !325
// CHECK:STDOUT:   store i32 2, ptr %b, align 4, !dbg !325
// CHECK:STDOUT:   store i32 3, ptr %c, align 4, !dbg !325
// CHECK:STDOUT:   ret void, !dbg !326
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18(ptr sret({ i32, i32, i32 }) %return, ptr %self, ptr %src) #0 !dbg !328 {
// CHECK:STDOUT:   %v = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !335
// CHECK:STDOUT:   %1 = load i32, ptr %v, align 4, !dbg !335
// CHECK:STDOUT:   %2 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %src), !dbg !336
// CHECK:STDOUT:   %a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !337
// CHECK:STDOUT:   store i32 %1, ptr %a, align 4, !dbg !337
// CHECK:STDOUT:   %b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !337
// CHECK:STDOUT:   store i32 %2, ptr %b, align 4, !dbg !337
// CHECK:STDOUT:   %c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !337
// CHECK:STDOUT:   store i32 3, ptr %c, align 4, !dbg !337
// CHECK:STDOUT:   ret void, !dbg !338
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 6, 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!220}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !20 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !24 = !{!20, !23}
// CHECK:STDOUT: !25 = !DISubroutineType(types: !24)
// CHECK:STDOUT: !26 = !{!23, !23}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !63 = !{!20, !20}
// CHECK:STDOUT: !64 = !DISubroutineType(types: !63)
// CHECK:STDOUT: !95 = !{!23, !23, !23}
// CHECK:STDOUT: !96 = !DISubroutineType(types: !95)
// CHECK:STDOUT: !198 = !DIFile(filename: "base_init.carbon", directory: "")
// CHECK:STDOUT: !212 = !DIFile(filename: "lib_init.carbon", directory: "")
// CHECK:STDOUT: !219 = !DIFile(filename: "use_init.carbon", directory: "")
// CHECK:STDOUT: !220 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !219, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !221 = distinct !DISubprogram(name: "Get", linkageName: "_CGet.Maker.Main:ValSource.Main", scope: null, file: !219, line: 9, type: !25, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !228)
// CHECK:STDOUT: !222 = !DILocalVariable(arg: 1, scope: !221, type: !23)
// CHECK:STDOUT: !226 = !DILocation(line: 9, column: 34, scope: !221)
// CHECK:STDOUT: !227 = !DILocation(line: 9, column: 27, scope: !221)
// CHECK:STDOUT: !228 = !{!222}
// CHECK:STDOUT: !229 = distinct !DISubprogram(name: "TestInit", linkageName: "_CTestInit.Main", scope: null, file: !219, line: 25, type: !64, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !269)
// CHECK:STDOUT: !230 = !DILocalVariable(arg: 1, scope: !229, type: !20)
// CHECK:STDOUT: !234 = !DILocation(line: 26, column: 3, scope: !229)
// CHECK:STDOUT: !236 = !DILocation(line: 26, column: 18, scope: !229)
// CHECK:STDOUT: !238 = !DILocation(line: 27, column: 3, scope: !229)
// CHECK:STDOUT: !240 = !DILocation(line: 27, column: 27, scope: !229)
// CHECK:STDOUT: !242 = !DILocation(line: 28, column: 3, scope: !229)
// CHECK:STDOUT: !244 = !DILocation(line: 28, column: 19, scope: !229)
// CHECK:STDOUT: !246 = !DILocation(line: 29, column: 3, scope: !229)
// CHECK:STDOUT: !248 = !DILocation(line: 29, column: 19, scope: !229)
// CHECK:STDOUT: !250 = !DILocation(line: 30, column: 3, scope: !229)
// CHECK:STDOUT: !251 = !DILocation(line: 30, column: 41, scope: !229)
// CHECK:STDOUT: !252 = !DILocation(line: 30, column: 17, scope: !229)
// CHECK:STDOUT: !253 = !{!23, !20}
// CHECK:STDOUT: !254 = !DISubroutineType(types: !253)
// CHECK:STDOUT: !256 = !DILocation(line: 31, column: 3, scope: !229)
// CHECK:STDOUT: !259 = !DILocation(line: 31, column: 17, scope: !229)
// CHECK:STDOUT: !261 = !DILocation(line: 32, column: 3, scope: !229)
// CHECK:STDOUT: !262 = !DILocation(line: 32, column: 53, scope: !229)
// CHECK:STDOUT: !263 = !DILocation(line: 32, column: 19, scope: !229)
// CHECK:STDOUT: !265 = !DILocation(line: 33, column: 3, scope: !229)
// CHECK:STDOUT: !266 = !DILocation(line: 33, column: 10, scope: !229)
// CHECK:STDOUT: !267 = !DILocation(line: 34, column: 10, scope: !229)
// CHECK:STDOUT: !268 = !DILocation(line: 34, column: 3, scope: !229)
// CHECK:STDOUT: !269 = !{!230}
// CHECK:STDOUT: !270 = distinct !DISubprogram(name: "BuildOuter", linkageName: "_CBuildOuter.Main.426281d6347fcc18", scope: null, file: !212, line: 14, type: !27, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !279)
// CHECK:STDOUT: !271 = !DILocalVariable(arg: 1, scope: !270, type: !23)
// CHECK:STDOUT: !275 = !DILocation(line: 15, column: 26, scope: !270)
// CHECK:STDOUT: !276 = !DILocation(line: 15, column: 10, scope: !270)
// CHECK:STDOUT: !277 = !DILocation(line: 15, column: 48, scope: !270)
// CHECK:STDOUT: !278 = !DILocation(line: 15, column: 3, scope: !270)
// CHECK:STDOUT: !279 = !{!271}
// CHECK:STDOUT: !280 = distinct !DISubprogram(name: "BuildOuterLocal", linkageName: "_CBuildOuterLocal.Main.426281d6347fcc18", scope: null, file: !212, line: 18, type: !27, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !288)
// CHECK:STDOUT: !281 = !DILocalVariable(arg: 1, scope: !280, type: !23)
// CHECK:STDOUT: !285 = !DILocation(line: 19, column: 26, scope: !280)
// CHECK:STDOUT: !286 = !DILocation(line: 19, column: 10, scope: !280)
// CHECK:STDOUT: !287 = !DILocation(line: 19, column: 3, scope: !280)
// CHECK:STDOUT: !288 = !{!281}
// CHECK:STDOUT: !289 = distinct !DISubprogram(name: "ReturnTemplateDest", linkageName: "_CReturnTemplateDest.Main.4e7cc8e2f5e96e27", scope: null, file: !219, line: 13, type: !254, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !297)
// CHECK:STDOUT: !290 = !DILocalVariable(arg: 1, scope: !289, type: !20)
// CHECK:STDOUT: !295 = !DILocation(line: 14, column: 3, scope: !289)
// CHECK:STDOUT: !296 = !DILocation(line: 14, column: 10, scope: !289)
// CHECK:STDOUT: !297 = !{!290}
// CHECK:STDOUT: !298 = distinct !DISubprogram(name: "CallTemplateMethod", linkageName: "_CCallTemplateMethod.Main.359d5660580969b5", scope: null, file: !219, line: 17, type: !96, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !308)
// CHECK:STDOUT: !299 = !DILocalVariable(arg: 1, scope: !298, type: !23)
// CHECK:STDOUT: !300 = !DILocalVariable(arg: 2, scope: !298, type: !23)
// CHECK:STDOUT: !305 = !DILocation(line: 18, column: 10, scope: !298)
// CHECK:STDOUT: !307 = !DILocation(line: 18, column: 3, scope: !298)
// CHECK:STDOUT: !308 = !{!299, !300}
// CHECK:STDOUT: !309 = distinct !DISubprogram(name: "BuildTemplateOuter", linkageName: "_CBuildTemplateOuter.Main.e2f71c3e03c0c53b", scope: null, file: !219, line: 21, type: !254, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !318)
// CHECK:STDOUT: !310 = !DILocalVariable(arg: 1, scope: !309, type: !20)
// CHECK:STDOUT: !315 = !DILocation(line: 22, column: 42, scope: !309)
// CHECK:STDOUT: !316 = !DILocation(line: 22, column: 10, scope: !309)
// CHECK:STDOUT: !317 = !DILocation(line: 22, column: 3, scope: !309)
// CHECK:STDOUT: !318 = !{!310}
// CHECK:STDOUT: !319 = distinct !DISubprogram(name: "MakeGenericBig", linkageName: "_CMakeGenericBig.Main.55456748a8a2eb70", scope: null, file: !198, line: 17, type: !254, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !327)
// CHECK:STDOUT: !320 = !DILocalVariable(arg: 1, scope: !319, type: !20)
// CHECK:STDOUT: !325 = !DILocation(line: 18, column: 10, scope: !319)
// CHECK:STDOUT: !326 = !DILocation(line: 18, column: 3, scope: !319)
// CHECK:STDOUT: !327 = !{!320}
// CHECK:STDOUT: !328 = distinct !DISubprogram(name: "MakeFromSource", linkageName: "_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18", scope: null, file: !198, line: 23, type: !96, spFlags: DISPFlagDefinition, unit: !220, retainedNodes: !339)
// CHECK:STDOUT: !329 = !DILocalVariable(arg: 1, scope: !328, type: !23)
// CHECK:STDOUT: !330 = !DILocalVariable(arg: 2, scope: !328, type: !23)
// CHECK:STDOUT: !335 = !DILocation(line: 24, column: 18, scope: !328)
// CHECK:STDOUT: !336 = !DILocation(line: 24, column: 31, scope: !328)
// CHECK:STDOUT: !337 = !DILocation(line: 24, column: 12, scope: !328)
// CHECK:STDOUT: !338 = !DILocation(line: 24, column: 5, scope: !328)
// CHECK:STDOUT: !339 = !{!329, !330}
// CHECK:STDOUT:
