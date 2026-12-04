// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
// EXTRA-ARGS: --clang-arg=-Wlifetime-safety-return-stack-addr
// EXTRA-ARGS: --dump-cpp-ast
// SET-CHECK-SUBSET
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/class/export/return.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/class/export/return.carbon
// CHECK:STDOUT: TranslationUnitDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc>
// CHECK:STDOUT: |-EmptyDecl {{0x[a-f0-9]+}} <<carbon Cpp imports>:1:1> col:1
// CHECK:STDOUT: |-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> Carbon external-linkage
// CHECK:STDOUT: | `-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> Main external-linkage

// --- return_move_constructor.carbon
library "[[@TEST_NAME]]";
import Cpp;

class C {};
// CHECK:STDOUT: |   |-CXXRecordDecl {{0x[a-f0-9]+}} <return_move_constructor.carbon:[[@LINE-1]]:9> col:9 class C definition external-linkage
// CHECK:STDOUT: |   | |-DefinitionData pass_in_registers empty aggregate standard_layout pod has_constexpr_non_copy_move_ctor can_const_default_init
// CHECK:STDOUT: |   | | |-DefaultConstructor exists trivial constexpr defaulted_is_constexpr
// CHECK:STDOUT: |   | | |-CopyConstructor simple trivial has_const_param implicit_has_const_param
// CHECK:STDOUT: |   | | |-MoveConstructor exists simple trivial
// CHECK:STDOUT: |   | | |-CopyAssignment simple trivial has_const_param implicit_has_const_param
// CHECK:STDOUT: |   | | |-MoveAssignment exists simple trivial
// CHECK:STDOUT: |   | | `-Destructor simple non_trivial
// CHECK:STDOUT: |   | |-FinalAttr {{0x[a-f0-9]+}} <col:9> final
// CHECK:STDOUT: |   | |-CXXDestructorDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit used ~C 'void () noexcept' inline external-linkage
// CHECK:STDOUT: |   | | `-CallExpr {{0x[a-f0-9]+}} <col:9> 'void'
// CHECK:STDOUT: |   | |   |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:9> 'void (*)(const Carbon::Main::C &)' <FunctionToPointerDecay>
// CHECK:STDOUT: |   | |   `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:9> 'const Carbon::Main::C' lvalue <NoOp>
// CHECK:STDOUT: |   | |     `-UnaryOperator {{0x[a-f0-9]+}} <col:9> 'Carbon::Main::C' lvalue prefix '*' cannot overflow
// CHECK:STDOUT: |   | |       `-CXXThisExpr {{0x[a-f0-9]+}} <col:9> 'Carbon::Main::C *' implicit this
// CHECK:STDOUT: |   | |-CXXConstructorDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit constexpr C 'void ()' inline default trivial noexcept-unevaluated {{0x[a-f0-9]+}} external-linkage
// CHECK:STDOUT: |   | |-CXXConstructorDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit constexpr C 'void (const C &)' inline default trivial noexcept-unevaluated {{0x[a-f0-9]+}} external-linkage
// CHECK:STDOUT: |   | | `-ParmVarDecl {{0x[a-f0-9]+}} <col:9> col:9 'const C &'
// CHECK:STDOUT: |   | |-CXXMethodDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit operator= 'C &(const C &)' inline default trivial noexcept-unevaluated {{0x[a-f0-9]+}} external-linkage
// CHECK:STDOUT: |   | | `-ParmVarDecl {{0x[a-f0-9]+}} <col:9> col:9 'const C &'
// CHECK:STDOUT: |   | |-CXXConstructorDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit constexpr C 'void (C &&)' inline default trivial noexcept-unevaluated {{0x[a-f0-9]+}} external-linkage
// CHECK:STDOUT: |   | | `-ParmVarDecl {{0x[a-f0-9]+}} <col:9> col:9 'C &&'
// CHECK:STDOUT: |   | `-CXXMethodDecl {{0x[a-f0-9]+}} <col:9> col:9 implicit operator= 'C &(C &&)' inline default trivial noexcept-unevaluated {{0x[a-f0-9]+}} external-linkage
// CHECK:STDOUT: |   |   `-ParmVarDecl {{0x[a-f0-9]+}} <col:9> col:9 'C &&'
// CHECK:STDOUT: |   `-FunctionDecl {{0x[a-f0-9]+}} <line:54:16> col:16 used Make 'Carbon::Main::C ()' inline internal-linkage
// CHECK:STDOUT: |     |-CompoundStmt {{0x[a-f0-9]+}} <col:16>
// CHECK:STDOUT: |     | |-DeclStmt {{0x[a-f0-9]+}} <col:16>
// CHECK:STDOUT: |     | | `-VarDecl {{0x[a-f0-9]+}} <col:16> col:16 used return_storage 'Carbon::Main::C' nrvo destroyed
// CHECK:STDOUT: |     | |-CallExpr {{0x[a-f0-9]+}} <col:16> 'void'
// CHECK:STDOUT: |     | | |-ImplicitCastExpr {{0x[a-f0-9]+}} <col:16> 'void (*)(const Carbon::Main::C &)' <FunctionToPointerDecay>
// CHECK:STDOUT: |     | | | `-DeclRefExpr {{0x[a-f0-9]+}} <col:16> 'void (const Carbon::Main::C &)' Function {{0x[a-f0-9]+}} 'Make__carbon_thunk' 'void (const Carbon::Main::C &)'
// CHECK:STDOUT: |     | | `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:16> 'const Carbon::Main::C' lvalue <NoOp>
// CHECK:STDOUT: |     | |   `-DeclRefExpr {{0x[a-f0-9]+}} <col:16> 'Carbon::Main::C' lvalue Var {{0x[a-f0-9]+}} 'return_storage' 'Carbon::Main::C'
// CHECK:STDOUT: |     | `-ReturnStmt {{0x[a-f0-9]+}} <col:16> nrvo_candidate(Var {{0x[a-f0-9]+}} 'return_storage' 'Carbon::Main::C')
// CHECK:STDOUT: |     |   `-CXXConstructExpr {{0x[a-f0-9]+}} <col:16> 'Carbon::Main::C' 'void (C &&)' elidable
// CHECK:STDOUT: |     |     `-DeclRefExpr {{0x[a-f0-9]+}} <col:16> 'Carbon::Main::C' lvalue Var {{0x[a-f0-9]+}} 'return_storage' 'Carbon::Main::C'
// CHECK:STDOUT: |     |-AlwaysInlineAttr {{0x[a-f0-9]+}} <<invalid sloc>> Implicit always_inline
// CHECK:STDOUT: |     `-InternalLinkageAttr {{0x[a-f0-9]+}} <<invalid sloc>> Implicit
// CHECK:STDOUT: |-NamespaceDecl {{0x[a-f0-9]+}} <<invalid sloc>> <invalid sloc> referenced Carbon external-linkage
// CHECK:STDOUT: |-FunctionDecl {{0x[a-f0-9]+}} <line:59:1, line:61:1> line:59:6 in return_move_constructor.carbon hidden F 'void ()' external-linkage
// CHECK:STDOUT: | `-CompoundStmt {{0x[a-f0-9]+}} <col:10, line:61:1>
// CHECK:STDOUT: |   `-ExprWithCleanups {{0x[a-f0-9]+}} <line:60:3, col:16> 'Carbon::Main::C'
// CHECK:STDOUT: |     `-CXXBindTemporaryExpr {{0x[a-f0-9]+}} <col:3, col:16> 'Carbon::Main::C' (CXXTemporary {{0x[a-f0-9]+}})
// CHECK:STDOUT: |       `-CallExpr {{0x[a-f0-9]+}} <col:3, col:16> 'Carbon::Main::C'
// CHECK:STDOUT: |         `-ImplicitCastExpr {{0x[a-f0-9]+}} <col:3, col:11> 'Carbon::Main::C (*)()' <FunctionToPointerDecay>
// CHECK:STDOUT: |           `-DeclRefExpr {{0x[a-f0-9]+}} <col:3, col:11> 'Carbon::Main::C ()' lvalue Function {{0x[a-f0-9]+}} 'Make' 'Carbon::Main::C ()'
// CHECK:STDOUT: |             `-NestedNameSpecifier Namespace {{0x[a-f0-9]+}} 'Carbon'
// CHECK:STDOUT: `-ImportDecl {{0x[a-f0-9]+}} <line:62:4> col:4 in return_move_constructor.carbon implicit return_move_constructor.carbon

fn Make() -> C {
    return {};
}

inline Cpp '''
void F() {
  Carbon::Make();
}
''';
