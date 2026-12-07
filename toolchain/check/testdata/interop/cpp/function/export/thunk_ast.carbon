// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
// EXTRA-ARGS: --dump-cpp-ast --target=x86_64-linux-gnu
// SET-CHECK-SUBSET
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/thunk_ast.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/thunk_ast.carbon
// CHECK:STDOUT: TranslationUnitDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc>
// CHECK:STDOUT: |-EmptyDecl {{0x[a-f0-9]+}} <<carbon Cpp imports>:1:1> col:1
// CHECK:STDOUT: |-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> Carbon external-linkage
// CHECK:STDOUT: | `-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> Main external-linkage

// --- thunk_with_args_and_return.carbon

library "[[@TEST_NAME]]";

import Cpp;

// The two wide integers and the pointer use the simple ABI. The narrow
// integer, reference, and return storage still pass indirectly.
fn F(i: i32, wide: i64, narrow: i16, ptr: i32*, ref out: i32) -> i32 {
// CHECK:STDOUT: |   `-FunctionDecl {{0x[a-f0-9]+}} <thunk_with_args_and_return.carbon:[[@LINE-1]]:70> col:70 used F 'int (int, long, short, int * _Nonnull, int &)' inline internal-linkage
// CHECK:STDOUT: |     |-ParmVarDecl {{0x[a-f0-9]+}} <col:70> col:70 used 'int'
// CHECK:STDOUT: |     |-ParmVarDecl {{0x[a-f0-9]+}} <col:70> col:70 used 'long'
// CHECK:STDOUT: |     |-ParmVarDecl {{0x[a-f0-9]+}} <col:70> col:70 used 'short'
// CHECK:STDOUT: |     |-ParmVarDecl {{0x[a-f0-9]+}} <col:70> col:70 used 'int * _Nonnull':'int *'
// CHECK:STDOUT: |     |-ParmVarDecl {{0x[a-f0-9]+}} <col:70> col:70 used 'int &'
// CHECK:STDOUT: |     |-CompoundStmt {{0x[a-f0-9]+}} <col:70>
// CHECK:STDOUT: |     | |-DeclStmt {{0x[a-f0-9]+}} <col:70>
// CHECK:STDOUT: |     | | `-VarDecl {{0x[a-f0-9]+}} <col:70> col:70 used return_storage 'int' nrvo
// CHECK:STDOUT: |     | |-CallExpr {{0x[a-f0-9]+}} <col:70> 'void'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'void (*)(int, long, const short &, int * _Nonnull, const int &, const int &)' <FunctionToPointerDecay>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'void (int, long, const short &, int * _Nonnull, const int &, const int &)' Function {{0x[a-f0-9]+}} 'F__carbon_thunk' 'void (int, long, const short &, int * _Nonnull, const int &, const int &)'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'int' <LValueToRValue>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'int' lvalue ParmVar {{0x[a-f0-9]+}} depth 0 index 0 'int'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'long' <LValueToRValue>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'long' lvalue ParmVar {{0x[a-f0-9]+}} depth 0 index 0 'long'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'const short' lvalue <NoOp>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'short' lvalue ParmVar {{0x[a-f0-9]+}} depth 0 index 0 'short'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'int * _Nonnull':'int *' <LValueToRValue>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'int * _Nonnull':'int *' lvalue ParmVar {{0x[a-f0-9]+}} depth 0 index 0 'int * _Nonnull':'int *'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'const int' lvalue <NoOp>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'int' lvalue ParmVar {{0x[a-f0-9]+}} depth 0 index 0 'int &'
// CHECK:STDOUT: |     | | `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'const int' lvalue <NoOp>
// CHECK:STDOUT: |     | |   `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'int' lvalue Var {{0x[a-f0-9]+}} 'return_storage' 'int'
// CHECK:STDOUT: |     | `-ReturnStmt {{0x[a-f0-9]+}} <col:70> nrvo_candidate(Var {{0x[a-f0-9]+}} 'return_storage' 'int')
// CHECK:STDOUT: |     |   `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:70> 'int' <LValueToRValue>
// CHECK:STDOUT: |     |     `-DeclRefExpr {{0x[a-f0-9]+}} <col:70> 'int' lvalue Var {{0x[a-f0-9]+}} 'return_storage' 'int'
// CHECK:STDOUT: |     |-AlwaysInlineAttr {{0x[a-f0-9]+}} <<invalid sloc>> Implicit always_inline
// CHECK:STDOUT: |     `-InternalLinkageAttr {{0x[a-f0-9]+}} <<invalid sloc>> Implicit
// CHECK:STDOUT: |-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> referenced Carbon external-linkage
// CHECK:STDOUT: |-FunctionDecl {{0x[a-f0-9]+}} <line:69:1, line:71:1> line:69:5 in thunk_with_args_and_return.carbon hidden G 'int (int, long long, short, int * _Nonnull, int &)' external-linkage
// CHECK:STDOUT: | |-ParmVarDecl {{0x[a-f0-9]+}} <col:7, col:11> col:11 in thunk_with_args_and_return.carbon hidden used i 'int'
// CHECK:STDOUT: | |-ParmVarDecl {{0x[a-f0-9]+}} <col:14, col:24> col:24 in thunk_with_args_and_return.carbon hidden used wide 'long long'
// CHECK:STDOUT: | |-ParmVarDecl {{0x[a-f0-9]+}} <col:30, col:36> col:36 in thunk_with_args_and_return.carbon hidden used narrow 'short'
// CHECK:STDOUT: | |-ParmVarDecl {{0x[a-f0-9]+}} <col:44, col:58> col:58 in thunk_with_args_and_return.carbon hidden used ptr 'int * _Nonnull':'int *'
// CHECK:STDOUT: | |-ParmVarDecl {{0x[a-f0-9]+}} <col:63, col:68> col:68 in thunk_with_args_and_return.carbon hidden used out 'int &'
// CHECK:STDOUT: | `-CompoundStmt {{0x[a-f0-9]+}} <col:73, line:71:1>
// CHECK:STDOUT: |   `-ReturnStmt {{0x[a-f0-9]+}} <line:70:3, col:45>
// CHECK:STDOUT: |     `-CallExpr {{0x[a-f0-9]+}} <col:10, col:45> 'int'
// CHECK:STDOUT: |       |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:10, col:18> 'int (*)(int, long, short, int * _Nonnull, int &)' <FunctionToPointerDecay>
// CHECK:STDOUT: |       | `-DeclRefExpr {{0x[a-f0-9]+}} <col:10, col:18> 'int (int, long, short, int * _Nonnull, int &)' lvalue Function {{0x[a-f0-9]+}} 'F' 'int (int, long, short, int * _Nonnull, int &)'
// CHECK:STDOUT: |       |   `-NestedNameSpecifier Namespace {{0x[a-f0-9]+}} 'Carbon'
// CHECK:STDOUT: |       |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:20> 'int' <LValueToRValue>
// CHECK:STDOUT: |       | `-DeclRefExpr {{0x[a-f0-9]+}} <col:20> 'int' lvalue ParmVar {{0x[a-f0-9]+}} 'i' 'int'
// CHECK:STDOUT: |       |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:23> 'long' <IntegralCast>
// CHECK:STDOUT: |       | `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:23> 'long long' <LValueToRValue>
// CHECK:STDOUT: |       |   `-DeclRefExpr {{0x[a-f0-9]+}} <col:23> 'long long' lvalue ParmVar {{0x[a-f0-9]+}} 'wide' 'long long'
// CHECK:STDOUT: |       |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:29> 'short' <LValueToRValue>
// CHECK:STDOUT: |       | `-DeclRefExpr {{0x[a-f0-9]+}} <col:29> 'short' lvalue ParmVar {{0x[a-f0-9]+}} 'narrow' 'short'
// CHECK:STDOUT: |       |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:37> 'int * _Nonnull':'int *' <LValueToRValue>
// CHECK:STDOUT: |       | `-DeclRefExpr {{0x[a-f0-9]+}} <col:37> 'int * _Nonnull':'int *' lvalue ParmVar {{0x[a-f0-9]+}} 'ptr' 'int * _Nonnull':'int *'
// CHECK:STDOUT: |       `-DeclRefExpr {{0x[a-f0-9]+}} <col:42> 'int' lvalue ParmVar {{0x[a-f0-9]+}} 'out' 'int &'
// CHECK:STDOUT: `-ImportDecl {{0x[a-f0-9]+}} <line:72:4> col:4 in thunk_with_args_and_return.carbon implicit thunk_with_args_and_return.carbon
  wide;
  narrow;
  out = *ptr;
  return i;
}

inline Cpp '''
int G(int i, long long wide, short narrow, int* _Nonnull ptr, int& out) {
  return Carbon::F(i, wide, narrow, ptr, out);
}
''';
