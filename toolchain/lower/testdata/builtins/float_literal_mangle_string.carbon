// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// EXTRA-ARGS: --mangle-string-fingerprint
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/builtins/float_literal_mangle_string.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/builtins/float_literal_mangle_string.carbon

fn NegateLiteral(a: Core.FloatLiteral) -> Core.FloatLiteral = "float.negate";

class Box(V: Core.FloatLiteral) {
  fn F() -> f64 { return V; }
}

fn CallAll() {
  Box(0.0).F();
  Box(NegateLiteral(0.0)).F();
  Box(0xFFFF_FFFF_FFFF_FFF.0p-60).F();
  Box(0xF_FFFF_FFFF_FFFF_FFF.0p-60).F();
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'float_literal_mangle_string.carbon'
// CHECK:STDOUT: source_filename = "float_literal_mangle_string.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCallAll.Main() #0 !dbg !39 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %Box.F.call.loc22 = call double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,0}}"(), !dbg !40
// CHECK:STDOUT:   %Box.F.call.loc23 = call double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,1}}"(), !dbg !44
// CHECK:STDOUT:   %Box.F.call.loc24 = call double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},18446744073709551600,-64,0,0}}"(), !dbg !45
// CHECK:STDOUT:   %Box.F.call.loc25 = call double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},295147905179352825840,-64,0,0}}"(), !dbg !46
// CHECK:STDOUT:   ret void, !dbg !47
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,0}}"() #0 !dbg !48 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double 0.000000e+00, !dbg !51
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,1}}"() #0 !dbg !52 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double -0.000000e+00, !dbg !55
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},18446744073709551600,-64,0,0}}"() #0 !dbg !56 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double 1.000000e+00, !dbg !59
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr double @"_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},295147905179352825840,-64,0,0}}"() #0 !dbg !60 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   ret double 1.600000e+01, !dbg !63
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!36}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !35 = !DIFile(filename: "float_literal_mangle_string.carbon", directory: "")
// CHECK:STDOUT: !36 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !35, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !37 = !{null}
// CHECK:STDOUT: !38 = !DISubroutineType(types: !37)
// CHECK:STDOUT: !39 = distinct !DISubprogram(name: "CallAll", linkageName: "_CCallAll.Main", scope: null, file: !35, line: 21, type: !38, spFlags: DISPFlagDefinition, unit: !36)
// CHECK:STDOUT: !40 = !DILocation(line: 22, column: 3, scope: !39)
// CHECK:STDOUT: !41 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !42 = !{!41}
// CHECK:STDOUT: !43 = !DISubroutineType(types: !42)
// CHECK:STDOUT: !44 = !DILocation(line: 23, column: 3, scope: !39)
// CHECK:STDOUT: !45 = !DILocation(line: 24, column: 3, scope: !39)
// CHECK:STDOUT: !46 = !DILocation(line: 25, column: 3, scope: !39)
// CHECK:STDOUT: !47 = !DILocation(line: 21, column: 1, scope: !39)
// CHECK:STDOUT: !48 = distinct !DISubprogram(name: "F", linkageName: "_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,0}}", scope: null, file: !35, line: 18, type: !43, spFlags: DISPFlagDefinition, unit: !36)
// CHECK:STDOUT: !51 = !DILocation(line: 18, column: 19, scope: !48)
// CHECK:STDOUT: !52 = distinct !DISubprogram(name: "F", linkageName: "_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},0,-1,1,1}}", scope: null, file: !35, line: 18, type: !43, spFlags: DISPFlagDefinition, unit: !36)
// CHECK:STDOUT: !55 = !DILocation(line: 18, column: 19, scope: !52)
// CHECK:STDOUT: !56 = distinct !DISubprogram(name: "F", linkageName: "_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},18446744073709551600,-64,0,0}}", scope: null, file: !35, line: 18, type: !43, spFlags: DISPFlagDefinition, unit: !36)
// CHECK:STDOUT: !59 = !DILocation(line: 18, column: 19, scope: !56)
// CHECK:STDOUT: !60 = distinct !DISubprogram(name: "F", linkageName: "_CF.Box.Main.{1,{float_literal_value,{Core.FloatLiteral},295147905179352825840,-64,0,0}}", scope: null, file: !35, line: 18, type: !43, spFlags: DISPFlagDefinition, unit: !36)
// CHECK:STDOUT: !63 = !DILocation(line: 18, column: 19, scope: !60)
// CHECK:STDOUT:
