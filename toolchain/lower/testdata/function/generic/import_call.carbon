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
// CHECK:STDOUT: !llvm.dbg.cu = !{!21}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !20 = !DIFile(filename: "lib_form.carbon", directory: "")
// CHECK:STDOUT: !21 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !20, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'use_form.carbon'
// CHECK:STDOUT: source_filename = "use_form.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @"_CGetVal.MySource.Main:Source.Main"(ptr %self) #0 !dbg !32 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc20_53.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !37
// CHECK:STDOUT:   %.loc20_53.2 = load ptr, ptr %.loc20_53.1.p, align 8, !dbg !37
// CHECK:STDOUT:   %.loc20_48.2 = load i32, ptr %.loc20_53.2, align 4, !dbg !38
// CHECK:STDOUT:   ret i32 %.loc20_48.2, !dbg !39
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define ptr @"_CGetRef.MySource.Main:Source.Main"(ptr %self) #0 !dbg !41 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc21_46.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !46
// CHECK:STDOUT:   %.loc21_46.2 = load ptr, ptr %.loc21_46.1.p, align 8, !dbg !46
// CHECK:STDOUT:   ret ptr %.loc21_46.2, !dbg !48
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_CGetBig.MySource.Main:Source.Main"(ptr sret({ i32, i32, i32 }) %return, ptr %self) #0 !dbg !50 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc23_25.1.p = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !55
// CHECK:STDOUT:   %.loc23_25.2 = load ptr, ptr %.loc23_25.1.p, align 8, !dbg !55
// CHECK:STDOUT:   %.loc23_20.2 = load i32, ptr %.loc23_25.2, align 4, !dbg !56
// CHECK:STDOUT:   %.loc23_43.2.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !57
// CHECK:STDOUT:   store i32 %.loc23_20.2, ptr %.loc23_43.2.a, align 4, !dbg !57
// CHECK:STDOUT:   %.loc23_43.5.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !57
// CHECK:STDOUT:   %.loc23_43.8.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !57
// CHECK:STDOUT:   store i32 2, ptr %.loc23_43.5.b, align 4, !dbg !57
// CHECK:STDOUT:   store i32 3, ptr %.loc23_43.8.c, align 4, !dbg !57
// CHECK:STDOUT:   ret void, !dbg !58
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CTestForms.Main() #0 !dbg !60 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %target.var = alloca i32, align 4, !dbg !63
// CHECK:STDOUT:   %s.var = alloca { ptr }, align 8, !dbg !73
// CHECK:STDOUT:   %b1.var = alloca { i32, i32, i32 }, align 4, !dbg !78
// CHECK:STDOUT:   %b2.var = alloca { i32, i32, i32 }, align 4, !dbg !89
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %target.var), !dbg !63
// CHECK:STDOUT:   %ForwardFreeVal.call = call i32 @_CForwardFreeVal.Main.55456748a8a2eb70(i32 1), !dbg !64
// CHECK:STDOUT:   store i32 %ForwardFreeVal.call, ptr %target.var, align 4, !dbg !63
// CHECK:STDOUT:   %ForwardFreeRef.call = call ptr @_CForwardFreeRef.Main.55456748a8a2eb70(ptr %target.var), !dbg !70
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %s.var), !dbg !73
// CHECK:STDOUT:   %.loc35_34.2.p = getelementptr inbounds nuw i8, ptr %s.var, i64 0, !dbg !76
// CHECK:STDOUT:   store ptr %target.var, ptr %.loc35_34.2.p, align 8, !dbg !76
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b1.var), !dbg !78
// CHECK:STDOUT:   call void @_CForwardFreeVar.Main.0a0992ca8c4e9c06(ptr %b1.var, ptr %s.var), !dbg !80
// CHECK:STDOUT:   %ForwardVal.call = call i32 @_CForwardVal.Main.a51a15b96cd4d0ea(ptr %s.var), !dbg !83
// CHECK:STDOUT:   %ForwardRef.call = call ptr @_CForwardRef.Main.a51a15b96cd4d0ea(ptr %s.var), !dbg !87
// CHECK:STDOUT:   %.loc38_29 = load i32, ptr %ForwardFreeRef.call, align 4, !dbg !88
// CHECK:STDOUT:   store i32 %.loc38_29, ptr %ForwardRef.call, align 4, !dbg !87
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b2.var), !dbg !89
// CHECK:STDOUT:   call void @_CForwardBig.Main.a51a15b96cd4d0ea(ptr %b2.var, ptr %s.var), !dbg !91
// CHECK:STDOUT:   %.loc40_39.a = getelementptr inbounds nuw i8, ptr %b2.var, i64 0, !dbg !94
// CHECK:STDOUT:   %ForwardGeneric.call = call ptr @_CForwardGeneric.Main.eaf9a7fdece77f4d(ptr %s.var, ptr %.loc40_39.a), !dbg !96
// CHECK:STDOUT:   store i32 %ForwardVal.call, ptr %ForwardGeneric.call, align 4, !dbg !96
// CHECK:STDOUT:   %.loc42_12.1.a = getelementptr inbounds nuw i8, ptr %b1.var, i64 0, !dbg !100
// CHECK:STDOUT:   %.loc42_12.2 = load i32, ptr %.loc42_12.1.a, align 4, !dbg !100
// CHECK:STDOUT:   ret i32 %.loc42_12.2, !dbg !101
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CForwardFreeVal.Main.55456748a8a2eb70(i32 %x) #0 !dbg !102 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %FreeGetVal.call = call i32 @_CFreeGetVal.Main.55456748a8a2eb70(i32 %x), !dbg !108
// CHECK:STDOUT:   ret i32 %FreeGetVal.call, !dbg !109
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardFreeRef.Main.55456748a8a2eb70(ptr %p) #0 !dbg !111 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %FreeGetRef.call = call ptr @_CFreeGetRef.Main.55456748a8a2eb70(ptr %p), !dbg !117
// CHECK:STDOUT:   ret ptr %FreeGetRef.call, !dbg !118
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CForwardFreeVar.Main.0a0992ca8c4e9c06(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !120 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CFreeGetVar.Main.a51a15b96cd4d0ea(ptr %return, ptr %x), !dbg !126
// CHECK:STDOUT:   ret void, !dbg !127
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CForwardVal.Main.a51a15b96cd4d0ea(ptr %x) #0 !dbg !129 {
// CHECK:STDOUT:   %1 = call i32 @"_CGetVal.MySource.Main:Source.Main"(ptr %x), !dbg !134
// CHECK:STDOUT:   ret i32 %1, !dbg !135
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardRef.Main.a51a15b96cd4d0ea(ptr %x) #0 !dbg !137 {
// CHECK:STDOUT:   %1 = call ptr @"_CGetRef.MySource.Main:Source.Main"(ptr %x), !dbg !142
// CHECK:STDOUT:   ret ptr %1, !dbg !143
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CForwardBig.Main.a51a15b96cd4d0ea(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !145 {
// CHECK:STDOUT:   call void @"_CGetBig.MySource.Main:Source.Main"(ptr %return, ptr %x), !dbg !150
// CHECK:STDOUT:   ret void, !dbg !151
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CForwardGeneric.Main.eaf9a7fdece77f4d(ptr %x, ptr %p) #0 !dbg !153 {
// CHECK:STDOUT:   %1 = call ptr @"_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70"(ptr %x, ptr %p), !dbg !160
// CHECK:STDOUT:   ret ptr %1, !dbg !162
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CFreeGetVal.Main.55456748a8a2eb70(i32 %x) #0 !dbg !164 {
// CHECK:STDOUT:   ret i32 %x, !dbg !170
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @_CFreeGetRef.Main.55456748a8a2eb70(ptr %p) #0 !dbg !172 {
// CHECK:STDOUT:   ret ptr %p, !dbg !179
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CFreeGetVar.Main.a51a15b96cd4d0ea(ptr sret({ i32, i32, i32 }) %return, ptr %x) #0 !dbg !181 {
// CHECK:STDOUT:   call void @"_CGetBig.MySource.Main:Source.Main"(ptr %return, ptr %x), !dbg !186
// CHECK:STDOUT:   ret void, !dbg !187
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr ptr @"_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70"(ptr %self, ptr %q) #0 !dbg !189 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret ptr %q, !dbg !198
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!24}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !20 = !DIFile(filename: "lib_form.carbon", directory: "")
// CHECK:STDOUT: !22 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !23 = !DIFile(filename: "use_form.carbon", directory: "")
// CHECK:STDOUT: !24 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !23, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !26 = !{!22, !25}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = !{!25, !25}
// CHECK:STDOUT: !29 = !DISubroutineType(types: !28)
// CHECK:STDOUT: !30 = !{!22}
// CHECK:STDOUT: !31 = !DISubroutineType(types: !30)
// CHECK:STDOUT: !32 = distinct !DISubprogram(name: "GetVal", linkageName: "_CGetVal.MySource.Main:Source.Main", scope: null, file: !23, line: 20, type: !27, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !40)
// CHECK:STDOUT: !33 = !DILocalVariable(arg: 1, scope: !32, type: !25)
// CHECK:STDOUT: !37 = !DILocation(line: 20, column: 49, scope: !32)
// CHECK:STDOUT: !38 = !DILocation(line: 20, column: 48, scope: !32)
// CHECK:STDOUT: !39 = !DILocation(line: 20, column: 41, scope: !32)
// CHECK:STDOUT: !40 = !{!33}
// CHECK:STDOUT: !41 = distinct !DISubprogram(name: "GetRef", linkageName: "_CGetRef.MySource.Main:Source.Main", scope: null, file: !23, line: 21, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !49)
// CHECK:STDOUT: !42 = !DILocalVariable(arg: 1, scope: !41, type: !25)
// CHECK:STDOUT: !46 = !DILocation(line: 21, column: 42, scope: !41)
// CHECK:STDOUT: !48 = !DILocation(line: 21, column: 34, scope: !41)
// CHECK:STDOUT: !49 = !{!42}
// CHECK:STDOUT: !50 = distinct !DISubprogram(name: "GetBig", linkageName: "_CGetBig.MySource.Main:Source.Main", scope: null, file: !23, line: 22, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !59)
// CHECK:STDOUT: !51 = !DILocalVariable(arg: 1, scope: !50, type: !25)
// CHECK:STDOUT: !55 = !DILocation(line: 23, column: 21, scope: !50)
// CHECK:STDOUT: !56 = !DILocation(line: 23, column: 20, scope: !50)
// CHECK:STDOUT: !57 = !DILocation(line: 23, column: 14, scope: !50)
// CHECK:STDOUT: !58 = !DILocation(line: 23, column: 7, scope: !50)
// CHECK:STDOUT: !59 = !{!51}
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "TestForms", linkageName: "_CTestForms.Main", scope: null, file: !23, line: 31, type: !31, spFlags: DISPFlagDefinition, unit: !24)
// CHECK:STDOUT: !63 = !DILocation(line: 32, column: 3, scope: !60)
// CHECK:STDOUT: !64 = !DILocation(line: 32, column: 21, scope: !60)
// CHECK:STDOUT: !65 = !{!22, !22}
// CHECK:STDOUT: !66 = !DISubroutineType(types: !65)
// CHECK:STDOUT: !70 = !DILocation(line: 33, column: 20, scope: !60)
// CHECK:STDOUT: !73 = !DILocation(line: 35, column: 3, scope: !60)
// CHECK:STDOUT: !76 = !DILocation(line: 35, column: 21, scope: !60)
// CHECK:STDOUT: !78 = !DILocation(line: 36, column: 3, scope: !60)
// CHECK:STDOUT: !80 = !DILocation(line: 36, column: 17, scope: !60)
// CHECK:STDOUT: !83 = !DILocation(line: 37, column: 17, scope: !60)
// CHECK:STDOUT: !87 = !DILocation(line: 38, column: 3, scope: !60)
// CHECK:STDOUT: !88 = !DILocation(line: 38, column: 29, scope: !60)
// CHECK:STDOUT: !89 = !DILocation(line: 39, column: 3, scope: !60)
// CHECK:STDOUT: !91 = !DILocation(line: 39, column: 17, scope: !60)
// CHECK:STDOUT: !94 = !DILocation(line: 40, column: 37, scope: !60)
// CHECK:STDOUT: !96 = !DILocation(line: 40, column: 3, scope: !60)
// CHECK:STDOUT: !97 = !{!25, !25, !25}
// CHECK:STDOUT: !98 = !DISubroutineType(types: !97)
// CHECK:STDOUT: !100 = !DILocation(line: 42, column: 10, scope: !60)
// CHECK:STDOUT: !101 = !DILocation(line: 42, column: 3, scope: !60)
// CHECK:STDOUT: !102 = distinct !DISubprogram(name: "ForwardFreeVal", linkageName: "_CForwardFreeVal.Main.55456748a8a2eb70", scope: null, file: !23, line: 5, type: !66, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !110)
// CHECK:STDOUT: !103 = !DILocalVariable(arg: 1, scope: !102, type: !22)
// CHECK:STDOUT: !108 = !DILocation(line: 6, column: 10, scope: !102)
// CHECK:STDOUT: !109 = !DILocation(line: 6, column: 3, scope: !102)
// CHECK:STDOUT: !110 = !{!103}
// CHECK:STDOUT: !111 = distinct !DISubprogram(name: "ForwardFreeRef", linkageName: "_CForwardFreeRef.Main.55456748a8a2eb70", scope: null, file: !23, line: 9, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !119)
// CHECK:STDOUT: !112 = !DILocalVariable(arg: 1, scope: !111, type: !25)
// CHECK:STDOUT: !117 = !DILocation(line: 10, column: 10, scope: !111)
// CHECK:STDOUT: !118 = !DILocation(line: 10, column: 3, scope: !111)
// CHECK:STDOUT: !119 = !{!112}
// CHECK:STDOUT: !120 = distinct !DISubprogram(name: "ForwardFreeVar", linkageName: "_CForwardFreeVar.Main.0a0992ca8c4e9c06", scope: null, file: !23, line: 13, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !128)
// CHECK:STDOUT: !121 = !DILocalVariable(arg: 1, scope: !120, type: !25)
// CHECK:STDOUT: !126 = !DILocation(line: 14, column: 10, scope: !120)
// CHECK:STDOUT: !127 = !DILocation(line: 14, column: 3, scope: !120)
// CHECK:STDOUT: !128 = !{!121}
// CHECK:STDOUT: !129 = distinct !DISubprogram(name: "ForwardVal", linkageName: "_CForwardVal.Main.a51a15b96cd4d0ea", scope: null, file: !20, line: 30, type: !27, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !136)
// CHECK:STDOUT: !130 = !DILocalVariable(arg: 1, scope: !129, type: !25)
// CHECK:STDOUT: !134 = !DILocation(line: 31, column: 10, scope: !129)
// CHECK:STDOUT: !135 = !DILocation(line: 31, column: 3, scope: !129)
// CHECK:STDOUT: !136 = !{!130}
// CHECK:STDOUT: !137 = distinct !DISubprogram(name: "ForwardRef", linkageName: "_CForwardRef.Main.a51a15b96cd4d0ea", scope: null, file: !20, line: 34, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !144)
// CHECK:STDOUT: !138 = !DILocalVariable(arg: 1, scope: !137, type: !25)
// CHECK:STDOUT: !142 = !DILocation(line: 35, column: 10, scope: !137)
// CHECK:STDOUT: !143 = !DILocation(line: 35, column: 3, scope: !137)
// CHECK:STDOUT: !144 = !{!138}
// CHECK:STDOUT: !145 = distinct !DISubprogram(name: "ForwardBig", linkageName: "_CForwardBig.Main.a51a15b96cd4d0ea", scope: null, file: !20, line: 38, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !152)
// CHECK:STDOUT: !146 = !DILocalVariable(arg: 1, scope: !145, type: !25)
// CHECK:STDOUT: !150 = !DILocation(line: 39, column: 10, scope: !145)
// CHECK:STDOUT: !151 = !DILocation(line: 39, column: 3, scope: !145)
// CHECK:STDOUT: !152 = !{!146}
// CHECK:STDOUT: !153 = distinct !DISubprogram(name: "ForwardGeneric", linkageName: "_CForwardGeneric.Main.eaf9a7fdece77f4d", scope: null, file: !20, line: 42, type: !98, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !163)
// CHECK:STDOUT: !154 = !DILocalVariable(arg: 1, scope: !153, type: !25)
// CHECK:STDOUT: !155 = !DILocalVariable(arg: 2, scope: !153, type: !25)
// CHECK:STDOUT: !160 = !DILocation(line: 43, column: 10, scope: !153)
// CHECK:STDOUT: !162 = !DILocation(line: 43, column: 3, scope: !153)
// CHECK:STDOUT: !163 = !{!154, !155}
// CHECK:STDOUT: !164 = distinct !DISubprogram(name: "FreeGetVal", linkageName: "_CFreeGetVal.Main.55456748a8a2eb70", scope: null, file: !20, line: 11, type: !66, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !171)
// CHECK:STDOUT: !165 = !DILocalVariable(arg: 1, scope: !164, type: !22)
// CHECK:STDOUT: !170 = !DILocation(line: 12, column: 3, scope: !164)
// CHECK:STDOUT: !171 = !{!165}
// CHECK:STDOUT: !172 = distinct !DISubprogram(name: "FreeGetRef", linkageName: "_CFreeGetRef.Main.55456748a8a2eb70", scope: null, file: !20, line: 15, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !180)
// CHECK:STDOUT: !173 = !DILocalVariable(arg: 1, scope: !172, type: !25)
// CHECK:STDOUT: !179 = !DILocation(line: 16, column: 3, scope: !172)
// CHECK:STDOUT: !180 = !{!173}
// CHECK:STDOUT: !181 = distinct !DISubprogram(name: "FreeGetVar", linkageName: "_CFreeGetVar.Main.a51a15b96cd4d0ea", scope: null, file: !20, line: 26, type: !29, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !188)
// CHECK:STDOUT: !182 = !DILocalVariable(arg: 1, scope: !181, type: !25)
// CHECK:STDOUT: !186 = !DILocation(line: 27, column: 10, scope: !181)
// CHECK:STDOUT: !187 = !DILocation(line: 27, column: 3, scope: !181)
// CHECK:STDOUT: !188 = !{!182}
// CHECK:STDOUT: !189 = distinct !DISubprogram(name: "GetGeneric", linkageName: "_CGetGeneric.MySource.Main:Source.Main.55456748a8a2eb70", scope: null, file: !23, line: 25, type: !98, spFlags: DISPFlagDefinition, unit: !24, retainedNodes: !199)
// CHECK:STDOUT: !190 = !DILocalVariable(arg: 1, scope: !189, type: !25)
// CHECK:STDOUT: !191 = !DILocalVariable(arg: 2, scope: !189, type: !25)
// CHECK:STDOUT: !198 = !DILocation(line: 26, column: 7, scope: !189)
// CHECK:STDOUT: !199 = !{!190, !191}
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'base_init.carbon'
// CHECK:STDOUT: source_filename = "base_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Big.val.561.loc14_37 = internal constant { i32, i32, i32 } { i32 10, i32 20, i32 30 }
// CHECK:STDOUT: @Big.val.b90.loc27_39 = internal constant { i32, i32, i32 } { i32 70, i32 80, i32 90 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeImportedConstBig.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !204 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc14_36.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !207
// CHECK:STDOUT:   %.loc14_36.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !207
// CHECK:STDOUT:   %.loc14_36.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !207
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.561.loc14_37, i64 12, i1 false), !dbg !208
// CHECK:STDOUT:   ret void, !dbg !208
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeStaticConst.ImportedMaker.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !209 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc27_38.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !212
// CHECK:STDOUT:   %.loc27_38.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !212
// CHECK:STDOUT:   %.loc27_38.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !212
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.b90.loc27_39, i64 12, i1 false), !dbg !213
// CHECK:STDOUT:   ret void, !dbg !213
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
// CHECK:STDOUT: !llvm.dbg.cu = !{!201}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !200 = !DIFile(filename: "base_init.carbon", directory: "")
// CHECK:STDOUT: !201 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !200, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !202 = !{!25}
// CHECK:STDOUT: !203 = !DISubroutineType(types: !202)
// CHECK:STDOUT: !204 = distinct !DISubprogram(name: "MakeImportedConstBig", linkageName: "_CMakeImportedConstBig.Main", scope: null, file: !200, line: 13, type: !203, spFlags: DISPFlagDefinition, unit: !201)
// CHECK:STDOUT: !207 = !DILocation(line: 14, column: 10, scope: !204)
// CHECK:STDOUT: !208 = !DILocation(line: 14, column: 3, scope: !204)
// CHECK:STDOUT: !209 = distinct !DISubprogram(name: "MakeStaticConst", linkageName: "_CMakeStaticConst.ImportedMaker.Main", scope: null, file: !200, line: 26, type: !203, spFlags: DISPFlagDefinition, unit: !201)
// CHECK:STDOUT: !212 = !DILocation(line: 27, column: 12, scope: !209)
// CHECK:STDOUT: !213 = !DILocation(line: 27, column: 5, scope: !209)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'lib_init.carbon'
// CHECK:STDOUT: source_filename = "lib_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @Big.val.loc11_37 = internal constant { i32, i32, i32 } { i32 40, i32 50, i32 60 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CMakeLocalConstBig.Main(ptr sret({ i32, i32, i32 }) %return) #0 !dbg !216 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc11_36.3.a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !219
// CHECK:STDOUT:   %.loc11_36.6.b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !219
// CHECK:STDOUT:   %.loc11_36.9.c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !219
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %return, ptr align 4 @Big.val.loc11_37, i64 12, i1 false), !dbg !220
// CHECK:STDOUT:   ret void, !dbg !220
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
// CHECK:STDOUT: !llvm.dbg.cu = !{!215}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !202 = !{!25}
// CHECK:STDOUT: !203 = !DISubroutineType(types: !202)
// CHECK:STDOUT: !214 = !DIFile(filename: "lib_init.carbon", directory: "")
// CHECK:STDOUT: !215 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !214, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !216 = distinct !DISubprogram(name: "MakeLocalConstBig", linkageName: "_CMakeLocalConstBig.Main", scope: null, file: !214, line: 10, type: !203, spFlags: DISPFlagDefinition, unit: !215)
// CHECK:STDOUT: !219 = !DILocation(line: 11, column: 10, scope: !216)
// CHECK:STDOUT: !220 = !DILocation(line: 11, column: 3, scope: !216)
// CHECK:STDOUT:
// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'use_init.carbon'
// CHECK:STDOUT: source_filename = "use_init.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: @const.anon = internal constant { i32, i32, i32 } { i32 40, i32 50, i32 60 }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %self) #0 !dbg !223 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc9_38.1.v = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !228
// CHECK:STDOUT:   %.loc9_38.2 = load i32, ptr %.loc9_38.1.v, align 4, !dbg !228
// CHECK:STDOUT:   ret i32 %.loc9_38.2, !dbg !229
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define i32 @_CTestInit.Main(i32 %x) #0 !dbg !231 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %m.var = alloca { i32 }, align 4, !dbg !236
// CHECK:STDOUT:   %im.var = alloca { i32 }, align 4, !dbg !240
// CHECK:STDOUT:   %o1.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !244
// CHECK:STDOUT:   %o2.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !248
// CHECK:STDOUT:   %b1.var = alloca { i32, i32, i32 }, align 4, !dbg !252
// CHECK:STDOUT:   %b2.var = alloca { i32, i32, i32 }, align 4, !dbg !258
// CHECK:STDOUT:   %o3.var = alloca { i32, { i32, i32, i32 } }, align 4, !dbg !263
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %m.var), !dbg !236
// CHECK:STDOUT:   %.loc26_25.2.v = getelementptr inbounds nuw i8, ptr %m.var, i64 0, !dbg !238
// CHECK:STDOUT:   store i32 %x, ptr %.loc26_25.2.v, align 4, !dbg !238
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %im.var), !dbg !240
// CHECK:STDOUT:   %.loc27_34.2.v = getelementptr inbounds nuw i8, ptr %im.var, i64 0, !dbg !242
// CHECK:STDOUT:   store i32 %x, ptr %.loc27_34.2.v, align 4, !dbg !242
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o1.var), !dbg !244
// CHECK:STDOUT:   call void @_CBuildOuter.Main.426281d6347fcc18(ptr %o1.var, ptr %m.var), !dbg !246
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o2.var), !dbg !248
// CHECK:STDOUT:   call void @_CBuildOuterLocal.Main.426281d6347fcc18(ptr %o2.var, ptr %m.var), !dbg !250
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b1.var), !dbg !252
// CHECK:STDOUT:   %.loc30_43.const_big = getelementptr inbounds nuw i8, ptr %o1.var, i64 4, !dbg !253
// CHECK:STDOUT:   %.loc30_53.1.a = getelementptr inbounds nuw i8, ptr %.loc30_43.const_big, i64 0, !dbg !253
// CHECK:STDOUT:   %.loc30_53.2 = load i32, ptr %.loc30_53.1.a, align 4, !dbg !253
// CHECK:STDOUT:   call void @_CReturnTemplateDest.Main.4e7cc8e2f5e96e27(ptr %b1.var, i32 %.loc30_53.2), !dbg !254
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %b2.var), !dbg !258
// CHECK:STDOUT:   call void @_CCallTemplateMethod.Main.359d5660580969b5(ptr %b2.var, ptr %im.var, ptr %m.var), !dbg !261
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %o3.var), !dbg !263
// CHECK:STDOUT:   %.loc32_55.const_big = getelementptr inbounds nuw i8, ptr %o2.var, i64 4, !dbg !264
// CHECK:STDOUT:   %.loc32_65.1.c = getelementptr inbounds nuw i8, ptr %.loc32_55.const_big, i64 8, !dbg !264
// CHECK:STDOUT:   %.loc32_65.2 = load i32, ptr %.loc32_65.1.c, align 4, !dbg !264
// CHECK:STDOUT:   call void @_CBuildTemplateOuter.Main.e2f71c3e03c0c53b(ptr %o3.var, i32 %.loc32_65.2), !dbg !265
// CHECK:STDOUT:   %.loc33_5.b = getelementptr inbounds nuw i8, ptr %b2.var, i64 4, !dbg !267
// CHECK:STDOUT:   %.loc33_12.1.a = getelementptr inbounds nuw i8, ptr %b1.var, i64 0, !dbg !268
// CHECK:STDOUT:   %.loc33_12.2 = load i32, ptr %.loc33_12.1.a, align 4, !dbg !268
// CHECK:STDOUT:   store i32 %.loc33_12.2, ptr %.loc33_5.b, align 4, !dbg !267
// CHECK:STDOUT:   %.loc34_12.const_big = getelementptr inbounds nuw i8, ptr %o3.var, i64 4, !dbg !269
// CHECK:STDOUT:   %.loc34_22.1.a = getelementptr inbounds nuw i8, ptr %.loc34_12.const_big, i64 0, !dbg !269
// CHECK:STDOUT:   %.loc34_22.2 = load i32, ptr %.loc34_22.1.a, align 4, !dbg !269
// CHECK:STDOUT:   ret i32 %.loc34_22.2, !dbg !270
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: declare void @_CMakeStaticConst.ImportedMaker.Main(ptr sret({ i32, i32, i32 }))
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildOuter.Main.426281d6347fcc18(ptr sret({ i32, { i32, i32, i32 } }) %return, ptr %x) #0 !dbg !272 {
// CHECK:STDOUT:   %1 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %x), !dbg !277
// CHECK:STDOUT:   %const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !278
// CHECK:STDOUT:   call void @_CMakeImportedConstBig.Main(ptr %const_big), !dbg !279
// CHECK:STDOUT:   %runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !278
// CHECK:STDOUT:   store i32 %1, ptr %runtime_val, align 4, !dbg !278
// CHECK:STDOUT:   ret void, !dbg !280
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildOuterLocal.Main.426281d6347fcc18(ptr sret({ i32, { i32, i32, i32 } }) %return, ptr %x) #0 !dbg !282 {
// CHECK:STDOUT:   %1 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %x), !dbg !287
// CHECK:STDOUT:   %const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !288
// CHECK:STDOUT:   %runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !288
// CHECK:STDOUT:   store i32 %1, ptr %runtime_val, align 4, !dbg !288
// CHECK:STDOUT:   call void @llvm.memcpy.p0.p0.i64(ptr align 4 %const_big, ptr align 4 @const.anon, i64 12, i1 false), !dbg !288
// CHECK:STDOUT:   ret void, !dbg !289
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CReturnTemplateDest.Main.4e7cc8e2f5e96e27(ptr sret({ i32, i32, i32 }) %return, i32 %x) #0 !dbg !291 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CMakeGenericBig.Main.55456748a8a2eb70(ptr %return, i32 %x), !dbg !298
// CHECK:STDOUT:   ret void, !dbg !297
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CCallTemplateMethod.Main.359d5660580969b5(ptr sret({ i32, i32, i32 }) %return, ptr %x, ptr %y) #0 !dbg !300 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18(ptr %return, ptr %x, ptr %y), !dbg !307
// CHECK:STDOUT:   ret void, !dbg !309
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CBuildTemplateOuter.Main.e2f71c3e03c0c53b(ptr sret({ i32, { i32, i32, i32 } }) %return, i32 %x) #0 !dbg !311 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.15a388.1.const_big = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !318
// CHECK:STDOUT:   call void @_CMakeStaticConst.ImportedMaker.Main(ptr %.15a388.1.const_big), !dbg !317
// CHECK:STDOUT:   %.loc22_61.2.runtime_val = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !318
// CHECK:STDOUT:   store i32 %x, ptr %.loc22_61.2.runtime_val, align 4, !dbg !318
// CHECK:STDOUT:   ret void, !dbg !319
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
// CHECK:STDOUT: define linkonce_odr void @_CMakeGenericBig.Main.55456748a8a2eb70(ptr sret({ i32, i32, i32 }) %return, i32 %x) #0 !dbg !321 {
// CHECK:STDOUT:   %a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !327
// CHECK:STDOUT:   store i32 %x, ptr %a, align 4, !dbg !327
// CHECK:STDOUT:   %b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !327
// CHECK:STDOUT:   %c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !327
// CHECK:STDOUT:   store i32 2, ptr %b, align 4, !dbg !327
// CHECK:STDOUT:   store i32 3, ptr %c, align 4, !dbg !327
// CHECK:STDOUT:   ret void, !dbg !328
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18(ptr sret({ i32, i32, i32 }) %return, ptr %self, ptr %src) #0 !dbg !330 {
// CHECK:STDOUT:   %v = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !337
// CHECK:STDOUT:   %1 = load i32, ptr %v, align 4, !dbg !337
// CHECK:STDOUT:   %2 = call i32 @"_CGet.Maker.Main:ValSource.Main"(ptr %src), !dbg !338
// CHECK:STDOUT:   %a = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !339
// CHECK:STDOUT:   store i32 %1, ptr %a, align 4, !dbg !339
// CHECK:STDOUT:   %b = getelementptr inbounds nuw i8, ptr %return, i64 4, !dbg !339
// CHECK:STDOUT:   store i32 %2, ptr %b, align 4, !dbg !339
// CHECK:STDOUT:   %c = getelementptr inbounds nuw i8, ptr %return, i64 8, !dbg !339
// CHECK:STDOUT:   store i32 3, ptr %c, align 4, !dbg !339
// CHECK:STDOUT:   ret void, !dbg !340
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 6, 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!222}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !22 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
// CHECK:STDOUT: !25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !26 = !{!22, !25}
// CHECK:STDOUT: !27 = !DISubroutineType(types: !26)
// CHECK:STDOUT: !28 = !{!25, !25}
// CHECK:STDOUT: !29 = !DISubroutineType(types: !28)
// CHECK:STDOUT: !65 = !{!22, !22}
// CHECK:STDOUT: !66 = !DISubroutineType(types: !65)
// CHECK:STDOUT: !97 = !{!25, !25, !25}
// CHECK:STDOUT: !98 = !DISubroutineType(types: !97)
// CHECK:STDOUT: !200 = !DIFile(filename: "base_init.carbon", directory: "")
// CHECK:STDOUT: !214 = !DIFile(filename: "lib_init.carbon", directory: "")
// CHECK:STDOUT: !221 = !DIFile(filename: "use_init.carbon", directory: "")
// CHECK:STDOUT: !222 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !221, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !223 = distinct !DISubprogram(name: "Get", linkageName: "_CGet.Maker.Main:ValSource.Main", scope: null, file: !221, line: 9, type: !27, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !230)
// CHECK:STDOUT: !224 = !DILocalVariable(arg: 1, scope: !223, type: !25)
// CHECK:STDOUT: !228 = !DILocation(line: 9, column: 34, scope: !223)
// CHECK:STDOUT: !229 = !DILocation(line: 9, column: 27, scope: !223)
// CHECK:STDOUT: !230 = !{!224}
// CHECK:STDOUT: !231 = distinct !DISubprogram(name: "TestInit", linkageName: "_CTestInit.Main", scope: null, file: !221, line: 25, type: !66, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !271)
// CHECK:STDOUT: !232 = !DILocalVariable(arg: 1, scope: !231, type: !22)
// CHECK:STDOUT: !236 = !DILocation(line: 26, column: 3, scope: !231)
// CHECK:STDOUT: !238 = !DILocation(line: 26, column: 18, scope: !231)
// CHECK:STDOUT: !240 = !DILocation(line: 27, column: 3, scope: !231)
// CHECK:STDOUT: !242 = !DILocation(line: 27, column: 27, scope: !231)
// CHECK:STDOUT: !244 = !DILocation(line: 28, column: 3, scope: !231)
// CHECK:STDOUT: !246 = !DILocation(line: 28, column: 19, scope: !231)
// CHECK:STDOUT: !248 = !DILocation(line: 29, column: 3, scope: !231)
// CHECK:STDOUT: !250 = !DILocation(line: 29, column: 19, scope: !231)
// CHECK:STDOUT: !252 = !DILocation(line: 30, column: 3, scope: !231)
// CHECK:STDOUT: !253 = !DILocation(line: 30, column: 41, scope: !231)
// CHECK:STDOUT: !254 = !DILocation(line: 30, column: 17, scope: !231)
// CHECK:STDOUT: !255 = !{!25, !22}
// CHECK:STDOUT: !256 = !DISubroutineType(types: !255)
// CHECK:STDOUT: !258 = !DILocation(line: 31, column: 3, scope: !231)
// CHECK:STDOUT: !261 = !DILocation(line: 31, column: 17, scope: !231)
// CHECK:STDOUT: !263 = !DILocation(line: 32, column: 3, scope: !231)
// CHECK:STDOUT: !264 = !DILocation(line: 32, column: 53, scope: !231)
// CHECK:STDOUT: !265 = !DILocation(line: 32, column: 19, scope: !231)
// CHECK:STDOUT: !267 = !DILocation(line: 33, column: 3, scope: !231)
// CHECK:STDOUT: !268 = !DILocation(line: 33, column: 10, scope: !231)
// CHECK:STDOUT: !269 = !DILocation(line: 34, column: 10, scope: !231)
// CHECK:STDOUT: !270 = !DILocation(line: 34, column: 3, scope: !231)
// CHECK:STDOUT: !271 = !{!232}
// CHECK:STDOUT: !272 = distinct !DISubprogram(name: "BuildOuter", linkageName: "_CBuildOuter.Main.426281d6347fcc18", scope: null, file: !214, line: 14, type: !29, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !281)
// CHECK:STDOUT: !273 = !DILocalVariable(arg: 1, scope: !272, type: !25)
// CHECK:STDOUT: !277 = !DILocation(line: 15, column: 26, scope: !272)
// CHECK:STDOUT: !278 = !DILocation(line: 15, column: 10, scope: !272)
// CHECK:STDOUT: !279 = !DILocation(line: 15, column: 48, scope: !272)
// CHECK:STDOUT: !280 = !DILocation(line: 15, column: 3, scope: !272)
// CHECK:STDOUT: !281 = !{!273}
// CHECK:STDOUT: !282 = distinct !DISubprogram(name: "BuildOuterLocal", linkageName: "_CBuildOuterLocal.Main.426281d6347fcc18", scope: null, file: !214, line: 18, type: !29, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !290)
// CHECK:STDOUT: !283 = !DILocalVariable(arg: 1, scope: !282, type: !25)
// CHECK:STDOUT: !287 = !DILocation(line: 19, column: 26, scope: !282)
// CHECK:STDOUT: !288 = !DILocation(line: 19, column: 10, scope: !282)
// CHECK:STDOUT: !289 = !DILocation(line: 19, column: 3, scope: !282)
// CHECK:STDOUT: !290 = !{!283}
// CHECK:STDOUT: !291 = distinct !DISubprogram(name: "ReturnTemplateDest", linkageName: "_CReturnTemplateDest.Main.4e7cc8e2f5e96e27", scope: null, file: !221, line: 13, type: !256, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !299)
// CHECK:STDOUT: !292 = !DILocalVariable(arg: 1, scope: !291, type: !22)
// CHECK:STDOUT: !297 = !DILocation(line: 14, column: 3, scope: !291)
// CHECK:STDOUT: !298 = !DILocation(line: 14, column: 10, scope: !291)
// CHECK:STDOUT: !299 = !{!292}
// CHECK:STDOUT: !300 = distinct !DISubprogram(name: "CallTemplateMethod", linkageName: "_CCallTemplateMethod.Main.359d5660580969b5", scope: null, file: !221, line: 17, type: !98, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !310)
// CHECK:STDOUT: !301 = !DILocalVariable(arg: 1, scope: !300, type: !25)
// CHECK:STDOUT: !302 = !DILocalVariable(arg: 2, scope: !300, type: !25)
// CHECK:STDOUT: !307 = !DILocation(line: 18, column: 10, scope: !300)
// CHECK:STDOUT: !309 = !DILocation(line: 18, column: 3, scope: !300)
// CHECK:STDOUT: !310 = !{!301, !302}
// CHECK:STDOUT: !311 = distinct !DISubprogram(name: "BuildTemplateOuter", linkageName: "_CBuildTemplateOuter.Main.e2f71c3e03c0c53b", scope: null, file: !221, line: 21, type: !256, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !320)
// CHECK:STDOUT: !312 = !DILocalVariable(arg: 1, scope: !311, type: !22)
// CHECK:STDOUT: !317 = !DILocation(line: 22, column: 42, scope: !311)
// CHECK:STDOUT: !318 = !DILocation(line: 22, column: 10, scope: !311)
// CHECK:STDOUT: !319 = !DILocation(line: 22, column: 3, scope: !311)
// CHECK:STDOUT: !320 = !{!312}
// CHECK:STDOUT: !321 = distinct !DISubprogram(name: "MakeGenericBig", linkageName: "_CMakeGenericBig.Main.55456748a8a2eb70", scope: null, file: !200, line: 17, type: !256, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !329)
// CHECK:STDOUT: !322 = !DILocalVariable(arg: 1, scope: !321, type: !22)
// CHECK:STDOUT: !327 = !DILocation(line: 18, column: 10, scope: !321)
// CHECK:STDOUT: !328 = !DILocation(line: 18, column: 3, scope: !321)
// CHECK:STDOUT: !329 = !{!322}
// CHECK:STDOUT: !330 = distinct !DISubprogram(name: "MakeFromSource", linkageName: "_CMakeFromSource.ImportedMaker.Main.426281d6347fcc18", scope: null, file: !200, line: 23, type: !98, spFlags: DISPFlagDefinition, unit: !222, retainedNodes: !341)
// CHECK:STDOUT: !331 = !DILocalVariable(arg: 1, scope: !330, type: !25)
// CHECK:STDOUT: !332 = !DILocalVariable(arg: 2, scope: !330, type: !25)
// CHECK:STDOUT: !337 = !DILocation(line: 24, column: 18, scope: !330)
// CHECK:STDOUT: !338 = !DILocation(line: 24, column: 31, scope: !330)
// CHECK:STDOUT: !339 = !DILocation(line: 24, column: 12, scope: !330)
// CHECK:STDOUT: !340 = !DILocation(line: 24, column: 5, scope: !330)
// CHECK:STDOUT: !341 = !{!331, !332}
// CHECK:STDOUT:
