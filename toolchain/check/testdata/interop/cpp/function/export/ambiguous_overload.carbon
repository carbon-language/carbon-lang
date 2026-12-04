// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/ambiguous_overload.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/ambiguous_overload.carbon

// --- geometry.carbon

package Geometry;
fn Square(_: i32) -> i32 { return 0; }

// --- fail_ambiguous_inline.carbon

library "[[@TEST_NAME]]";

import Geometry;
import Cpp inline '''
using Carbon::Geometry::Square;
int Square(short n);
// CHECK:STDERR:        ╭─┤ fail_ambiguous_inline.carbon:[[@LINE+16]]:27
// CHECK:STDERR:        │ int Square(short n);
// CHECK:STDERR:        ·     ┬
// CHECK:STDERR:        ·     ╰──┤ candidate function [CppInteropParseNote]
// CHECK:STDERR:        ┆
// CHECK:STDERR: ->     │ int CallSquare() { return Square(5L); }
// CHECK:STDERR:        ·                           ━━━┳━━
// CHECK:STDERR:        ·                              ┗━━┫ error: call to 'Square' is ambiguous
// CHECK:STDERR:        ·                                 ┃        [CppInteropParseError]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ geometry.carbon
// CHECK:STDERR:        │ fn Square(_: i32) -> i32 { return 0; }
// CHECK:STDERR:        ·                          ┬
// CHECK:STDERR:        ·                          ╰──┤ candidate function [CppInteropParseNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
int CallSquare() { return Square(5L); }
''';

// --- ambiguous.h

int Square(short n);

// --- fail_ambiguous_header.carbon

library "[[@TEST_NAME]]";

import Geometry;
import Cpp library "ambiguous.h";

inline Cpp '''
using Carbon::Geometry::Square;
// CHECK:STDERR:        ╭─┤ fail_ambiguous_header.carbon:[[@LINE+17]]:27
// CHECK:STDERR: ->     │ int CallSquare() { return Square(5L); }
// CHECK:STDERR:        ·                           ━━━┳━━
// CHECK:STDERR:        ·                              ┗━━┫ error: call to 'Square' is ambiguous
// CHECK:STDERR:        ·                                 ┃        [CppInteropParseError]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ ./ambiguous.h
// CHECK:STDERR:        │ int Square(short n);
// CHECK:STDERR:        ·     ┬
// CHECK:STDERR:        ·     ╰──┤ candidate function [CppInteropParseNote]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ geometry.carbon
// CHECK:STDERR:        │ fn Square(_: i32) -> i32 { return 0; }
// CHECK:STDERR:        ·                          ┬
// CHECK:STDERR:        ·                          ╰──┤ candidate function [CppInteropParseNote]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
int CallSquare() { return Square(5L); }
''';
