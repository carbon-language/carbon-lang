// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/constructor.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/constructor.carbon

// --- call_constructor.carbon
library "[[@TEST_NAME]]";

import Cpp;

class OneArg {
  fn OneArg(i: i32) -> Self;
}

inline Cpp '''
void CallOneArg() {
  Carbon::OneArg a(42);
}
''';

// --- fail_factory_is_method.carbon
library "[[@TEST_NAME]]";

import Cpp;

class FactoryIsMethod {
  fn FactoryIsMethod(self, i: i32) -> Self;
}

inline Cpp '''
void CallFactoryIsMethod() {
  // CHECK:STDERR:        ╭─┤ fail_factory_is_method.carbon:[[@LINE+24]]:27
  // CHECK:STDERR:        │ class FactoryIsMethod {
  // CHECK:STDERR:        ·                       ┬
  // CHECK:STDERR:        ·                       ╰──┤ candidate constructor (the implicit copy constructor)
  // CHECK:STDERR:        ·                       │  │ not viable: no known conversion from 'int' to 'const
  // CHECK:STDERR:        ·                       │  │ FactoryIsMethod' for 1st argument
  // CHECK:STDERR:        ·                       │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                       ╰────┤ candidate constructor (the implicit move
  // CHECK:STDERR:        ·                       │    │ constructor) not viable: no known conversion from
  // CHECK:STDERR:        ·                       │    │ 'int' to 'FactoryIsMethod' for 1st argument
  // CHECK:STDERR:        ·                       │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                       ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                              │ constructor) not viable: requires 0 arguments,
  // CHECK:STDERR:        ·                              │ but 1 was provided
  // CHECK:STDERR:        ·                              │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::FactoryIsMethod a(42);
  // CHECK:STDERR:        ·                           ┳ ━━
  // CHECK:STDERR:        ·                           ┗━━┫ error: no matching constructor for initialization
  // CHECK:STDERR:        ·                              ┃        of 'Carbon::FactoryIsMethod' (aka
  // CHECK:STDERR:        ·                              ┃        'Carbon::Main::FactoryIsMethod')
  // CHECK:STDERR:        ·                              ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::FactoryIsMethod a(42);
}
''';

// --- fail_factory_doesnt_return_self.carbon
library "[[@TEST_NAME]]";

import Cpp;

class FactoryDoesntReturnSelf {
  fn FactoryDoesntReturnSelf(i: i32) -> i32;
}

inline Cpp '''
void CallFactoryDoesntReturnSelf() {
  // CHECK:STDERR:        ╭─┤ fail_factory_doesnt_return_self.carbon:[[@LINE+27]]:35
  // CHECK:STDERR:        │ class FactoryDoesntReturnSelf {
  // CHECK:STDERR:        ·                               ┬
  // CHECK:STDERR:        ·                               ╰──┤ candidate constructor (the implicit copy
  // CHECK:STDERR:        ·                               │  │ constructor) not viable: no known conversion
  // CHECK:STDERR:        ·                               │  │ from 'int' to 'const FactoryDoesntReturnSelf'
  // CHECK:STDERR:        ·                               │  │ for 1st argument
  // CHECK:STDERR:        ·                               │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                               ╰────┤ candidate constructor (the implicit move
  // CHECK:STDERR:        ·                               │    │ constructor) not viable: no known
  // CHECK:STDERR:        ·                               │    │ conversion from 'int' to
  // CHECK:STDERR:        ·                               │    │ 'FactoryDoesntReturnSelf' for 1st argument
  // CHECK:STDERR:        ·                               │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                               ╰──────┤ candidate constructor (the implicit
  // CHECK:STDERR:        ·                                      │ default constructor) not viable: requires
  // CHECK:STDERR:        ·                                      │ 0 arguments, but 1 was provided
  // CHECK:STDERR:        ·                                      │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::FactoryDoesntReturnSelf a(42);
  // CHECK:STDERR:        ·                                   ┳ ━━
  // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: no matching constructor for initialization of
  // CHECK:STDERR:        · ┃        'Carbon::FactoryDoesntReturnSelf' (aka
  // CHECK:STDERR:        · ┃        'Carbon::Main::FactoryDoesntReturnSelf')
  // CHECK:STDERR:        · ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::FactoryDoesntReturnSelf a(42);
}
''';

// --- fail_factory_returns_by_ref.carbon
library "[[@TEST_NAME]]";

import Cpp;

class FactoryReturnsByRef {
  fn FactoryReturnsByRef(i: i32) -> ref Self;
}

inline Cpp '''
void CallFactoryReturnsByRef() {
  // CHECK:STDERR:        ╭─┤ fail_factory_returns_by_ref.carbon:[[@LINE+27]]:31
  // CHECK:STDERR:        │ class FactoryReturnsByRef {
  // CHECK:STDERR:        ·                           ┬
  // CHECK:STDERR:        ·                           ╰──┤ candidate constructor (the implicit copy
  // CHECK:STDERR:        ·                           │  │ constructor) not viable: no known conversion from
  // CHECK:STDERR:        ·                           │  │ 'int' to 'const FactoryReturnsByRef' for 1st
  // CHECK:STDERR:        ·                           │  │ argument
  // CHECK:STDERR:        ·                           │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                           ╰────┤ candidate constructor (the implicit move
  // CHECK:STDERR:        ·                           │    │ constructor) not viable: no known conversion
  // CHECK:STDERR:        ·                           │    │ from 'int' to 'FactoryReturnsByRef' for 1st
  // CHECK:STDERR:        ·                           │    │ argument
  // CHECK:STDERR:        ·                           │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                           ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                                  │ constructor) not viable: requires 0
  // CHECK:STDERR:        ·                                  │ arguments, but 1 was provided
  // CHECK:STDERR:        ·                                  │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::FactoryReturnsByRef a(42);
  // CHECK:STDERR:        ·                               ┳ ━━
  // CHECK:STDERR:        ·                               ┗━━┫ error: no matching constructor for
  // CHECK:STDERR:        ·                                  ┃        initialization of
  // CHECK:STDERR:        ·                                  ┃        'Carbon::FactoryReturnsByRef' (aka
  // CHECK:STDERR:        ·                                  ┃        'Carbon::Main::FactoryReturnsByRef')
  // CHECK:STDERR:        ·                                  ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::FactoryReturnsByRef a(42);
}
''';

// --- fail_factory_no_return_type.carbon
library "[[@TEST_NAME]]";

import Cpp;

class FactoryNoReturnType {
  fn FactoryNoReturnType(i: i32);
}

inline Cpp '''
void CallFactoryNoReturnType() {
  // CHECK:STDERR:        ╭─┤ fail_factory_no_return_type.carbon:[[@LINE+27]]:31
  // CHECK:STDERR:        │ class FactoryNoReturnType {
  // CHECK:STDERR:        ·                           ┬
  // CHECK:STDERR:        ·                           ╰──┤ candidate constructor (the implicit copy
  // CHECK:STDERR:        ·                           │  │ constructor) not viable: no known conversion from
  // CHECK:STDERR:        ·                           │  │ 'int' to 'const FactoryNoReturnType' for 1st
  // CHECK:STDERR:        ·                           │  │ argument
  // CHECK:STDERR:        ·                           │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                           ╰────┤ candidate constructor (the implicit move
  // CHECK:STDERR:        ·                           │    │ constructor) not viable: no known conversion
  // CHECK:STDERR:        ·                           │    │ from 'int' to 'FactoryNoReturnType' for 1st
  // CHECK:STDERR:        ·                           │    │ argument
  // CHECK:STDERR:        ·                           │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                           ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                                  │ constructor) not viable: requires 0
  // CHECK:STDERR:        ·                                  │ arguments, but 1 was provided
  // CHECK:STDERR:        ·                                  │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::FactoryNoReturnType a(42);
  // CHECK:STDERR:        ·                               ┳ ━━
  // CHECK:STDERR:        ·                               ┗━━┫ error: no matching constructor for
  // CHECK:STDERR:        ·                                  ┃        initialization of
  // CHECK:STDERR:        ·                                  ┃        'Carbon::FactoryNoReturnType' (aka
  // CHECK:STDERR:        ·                                  ┃        'Carbon::Main::FactoryNoReturnType')
  // CHECK:STDERR:        ·                                  ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::FactoryNoReturnType a(42);
}
''';

// --- fail_todo_call_generic_constructor.carbon
library "[[@TEST_NAME]]";

import Cpp;

class GenericConstructor {
  // CHECK:STDERR:        ╭─┤ fail_todo_call_generic_constructor.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   fn GenericConstructor[T: type](_: T) -> Self {
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: semantics TODO: `support exporting generic member functions`
  // CHECK:STDERR:        ·            ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  fn GenericConstructor[T: type](_: T) -> Self {
    return {};
  }
}

inline Cpp '''
void CallGenericConstructor() {
  // CHECK:STDERR:        ╭─┤ fail_todo_call_generic_constructor.carbon:[[@LINE+27]]:30
  // CHECK:STDERR:        │ class GenericConstructor {
  // CHECK:STDERR:        ·                          ┬
  // CHECK:STDERR:        ·                          ╰──┤ candidate constructor (the implicit copy
  // CHECK:STDERR:        ·                          │  │ constructor) not viable: no known conversion from
  // CHECK:STDERR:        ·                          │  │ 'int' to 'const GenericConstructor' for 1st
  // CHECK:STDERR:        ·                          │  │ argument
  // CHECK:STDERR:        ·                          │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                          ╰────┤ candidate constructor (the implicit move
  // CHECK:STDERR:        ·                          │    │ constructor) not viable: no known conversion
  // CHECK:STDERR:        ·                          │    │ from 'int' to 'GenericConstructor' for 1st
  // CHECK:STDERR:        ·                          │    │ argument
  // CHECK:STDERR:        ·                          │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                          ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                                 │ constructor) not viable: requires 0 arguments,
  // CHECK:STDERR:        ·                                 │ but 1 was provided
  // CHECK:STDERR:        ·                                 │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::GenericConstructor b(0);
  // CHECK:STDERR:        ·                              ┳ ━
  // CHECK:STDERR:        ·                              ┗━━┫ error: no matching constructor for
  // CHECK:STDERR:        ·                                 ┃        initialization of
  // CHECK:STDERR:        ·                                 ┃        'Carbon::GenericConstructor' (aka
  // CHECK:STDERR:        ·                                 ┃        'Carbon::Main::GenericConstructor')
  // CHECK:STDERR:        ·                                 ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::GenericConstructor b(0);
}
''';

// --- call_generic_class_constructor.carbon
library "[[@TEST_NAME]]";

import Cpp;

class A {}
class B {}

class C(T: type) {
  fn C(_: T) -> Self {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::A a;
  Carbon::C<Carbon::A> ca(a);
  Carbon::B b;
  Carbon::C<Carbon::B> cb(b);
}
''';

// --- fail_generic_class_factory_doesnt_return_self.carbon
library "[[@TEST_NAME]]";

import Cpp;

class A {}
class B {}

class C(T: type) {
  fn C(_: T) -> package.C(A) {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::B b;
  // CHECK:STDERR:        ╭─┤ fail_generic_class_factory_doesnt_return_self.carbon:[[@LINE+26]]:24
  // CHECK:STDERR:        │ class C(T: type) {
  // CHECK:STDERR:        ·                  ┬
  // CHECK:STDERR:        ·                  ╰──┤ candidate constructor (the implicit copy constructor) not
  // CHECK:STDERR:        ·                  │  │ viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │  │ 'Carbon::Main::B') to 'const C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │  │ argument
  // CHECK:STDERR:        ·                  │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰────┤ candidate constructor (the implicit move constructor)
  // CHECK:STDERR:        ·                  │    │ not viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │    │ 'Carbon::Main::B') to 'C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │    │ argument
  // CHECK:STDERR:        ·                  │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                         │ constructor) not viable: requires 0 arguments, but 1
  // CHECK:STDERR:        ·                         │ was provided
  // CHECK:STDERR:        ·                         │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::B> c(b);
  // CHECK:STDERR:        ·                        ┳ ━
  // CHECK:STDERR:        ·                        ┗━━┫ error: no matching constructor for initialization of
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::B>' (aka
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::Main::B>')
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::B> c(b);
}
''';

// --- fail_todo_generic_class_constructor_additional_generic_param.carbon
library "[[@TEST_NAME]]";

import Cpp;

class A {}
class B {}

class C(T: type) {
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor_additional_generic_param.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   fn C[U: type](_: U) -> Self {
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: semantics TODO: `support exporting generic member functions`
  // CHECK:STDERR:        ·            ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  fn C[U: type](_: U) -> Self {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::B b;
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor_additional_generic_param.carbon:[[@LINE+26]]:24
  // CHECK:STDERR:        │ class C(T: type) {
  // CHECK:STDERR:        ·                  ┬
  // CHECK:STDERR:        ·                  ╰──┤ candidate constructor (the implicit copy constructor) not
  // CHECK:STDERR:        ·                  │  │ viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │  │ 'Carbon::Main::B') to 'const C<Carbon::Main::A>' for 1st
  // CHECK:STDERR:        ·                  │  │ argument
  // CHECK:STDERR:        ·                  │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰────┤ candidate constructor (the implicit move constructor)
  // CHECK:STDERR:        ·                  │    │ not viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │    │ 'Carbon::Main::B') to 'C<Carbon::Main::A>' for 1st
  // CHECK:STDERR:        ·                  │    │ argument
  // CHECK:STDERR:        ·                  │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                         │ constructor) not viable: requires 0 arguments, but 1
  // CHECK:STDERR:        ·                         │ was provided
  // CHECK:STDERR:        ·                         │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A> c(b);
  // CHECK:STDERR:        ·                        ┳ ━
  // CHECK:STDERR:        ·                        ┗━━┫ error: no matching constructor for initialization of
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::A>' (aka
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::Main::A>')
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::A> c(b);
}
''';

// --- fail_todo_generic_class_constructor_additional_generic_param_same_arg.carbon
library "[[@TEST_NAME]]";

import Cpp;

class B {}

class C(T: type) {
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor_additional_generic_param_same_arg.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   fn C[U: type](_: U) -> Self {
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: semantics TODO: `support exporting generic member functions`
  // CHECK:STDERR:        ·            ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  fn C[U: type](_: U) -> Self {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::B b;
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor_additional_generic_param_same_arg.carbon:[[@LINE+26]]:24
  // CHECK:STDERR:        │ class C(T: type) {
  // CHECK:STDERR:        ·                  ┬
  // CHECK:STDERR:        ·                  ╰──┤ candidate constructor (the implicit copy constructor) not
  // CHECK:STDERR:        ·                  │  │ viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │  │ 'Carbon::Main::B') to 'const C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │  │ argument
  // CHECK:STDERR:        ·                  │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰────┤ candidate constructor (the implicit move constructor)
  // CHECK:STDERR:        ·                  │    │ not viable: no known conversion from 'Carbon::B' (aka
  // CHECK:STDERR:        ·                  │    │ 'Carbon::Main::B') to 'C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │    │ argument
  // CHECK:STDERR:        ·                  │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                         │ constructor) not viable: requires 0 arguments, but 1
  // CHECK:STDERR:        ·                         │ was provided
  // CHECK:STDERR:        ·                         │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::B> c(b);
  // CHECK:STDERR:        ·                        ┳ ━
  // CHECK:STDERR:        ·                        ┗━━┫ error: no matching constructor for initialization of
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::B>' (aka
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::Main::B>')
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::B> c(b);
}
''';
