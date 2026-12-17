// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/alias.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/alias.carbon

// --- alias_identical_address.carbon
library "[[@TEST_NAME]]";

import Cpp;

fn F();
alias G = F;

inline Cpp '''
static_assert(&Carbon::F == &Carbon::G);
''';

// --- alias_same_class_method.carbon
library "[[@TEST_NAME]]";
import Cpp;

class C(T: type) {
  fn F(unused x: T) {}
  alias M = F;
}

inline Cpp '''
void F() {
  Carbon::C<int>::M(42);
}
''';

// --- fail_todo_alias_generic_fn_in_multi_param_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

fn Free[U: type](unused x: U) {}

class C(T1: type, T2: type) {
  alias M = Free;
}

inline Cpp '''
void F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_in_multi_param_class.carbon:[[@LINE+17]]:24
  // CHECK:STDERR: ->     │   Carbon::C<int, int>::M(42);
  // CHECK:STDERR:        ·                        ┳
  // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: semantics TODO:
  // CHECK:STDERR:        · ┃        `interop with class member alias to entity from another scope`
  // CHECK:STDERR:        · ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_in_multi_param_class.carbon:[[@LINE+8]]:24
  // CHECK:STDERR: ->     │   Carbon::C<int, int>::M(42);
  // CHECK:STDERR:        ·                        ┳
  // CHECK:STDERR:        ·                        ┗━━┫ error: no member named 'M' in 'Carbon::Main::C<int,
  // CHECK:STDERR:        ·                           ┃        int>'
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<int, int>::M(42);
}
''';

// --- fail_todo_alias_generic_fn_same_arity.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}

fn Free[T: type](unused x: T) {}

class C(T: type) {
  alias M = Free;
}

inline Cpp '''
void F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_same_arity.carbon:[[@LINE+16]]:19
  // CHECK:STDERR: ->     │   Carbon::C<int>::M(42);
  // CHECK:STDERR:        ·                   ┳
  // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: semantics TODO:
  // CHECK:STDERR:        · ┃        `interop with class member alias to entity from another scope`
  // CHECK:STDERR:        · ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_same_arity.carbon:[[@LINE+7]]:19
  // CHECK:STDERR: ->     │   Carbon::C<int>::M(42);
  // CHECK:STDERR:        ·                   ┳
  // CHECK:STDERR:        ·                   ┗━━┫ error: no member named 'M' in 'Carbon::Main::C<int>'
  // CHECK:STDERR:        ·                      ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<int>::M(42);
  Carbon::A a;
  Carbon::Free(a);
}
''';

// --- fail_todo_alias_generic_fn_larger_arity.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}

fn Free2[A: type, B: type](unused a: A, unused b: B) {}

class C(T: type) {
  alias M = Free2;
}

inline Cpp '''
void F() {
  Carbon::A a;
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_larger_arity.carbon:[[@LINE+16]]:19
  // CHECK:STDERR: ->     │   Carbon::C<int>::M(a, 2);
  // CHECK:STDERR:        ·                   ┳
  // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: semantics TODO:
  // CHECK:STDERR:        · ┃        `interop with class member alias to entity from another scope`
  // CHECK:STDERR:        · ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_alias_generic_fn_larger_arity.carbon:[[@LINE+7]]:19
  // CHECK:STDERR: ->     │   Carbon::C<int>::M(a, 2);
  // CHECK:STDERR:        ·                   ┳
  // CHECK:STDERR:        ·                   ┗━━┫ error: no member named 'M' in 'Carbon::Main::C<int>'
  // CHECK:STDERR:        ·                      ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<int>::M(a, 2);
}
''';
