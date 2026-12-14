// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/interop/cpp/function/export/fail_todo_generic_class_constructor.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/interop/cpp/function/export/fail_todo_generic_class_constructor.carbon

import Cpp;

class A {}
class B {}

class C(T: type) {
  fn C(p: T*) -> Self {
    return {.p = p};
  }
  var p: T*;
}

inline Cpp '''
void F() {
  Carbon::A a;
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor.carbon:[[@LINE+26]]:24
  // CHECK:STDERR:        │ class C(T: type) {
  // CHECK:STDERR:        ·                  ┬
  // CHECK:STDERR:        ·                  ╰──┤ candidate constructor (the implicit copy constructor) not
  // CHECK:STDERR:        ·                  │  │ viable: no known conversion from 'Carbon::A *' (aka
  // CHECK:STDERR:        ·                  │  │ 'Carbon::Main::A *') to 'const C<Carbon::Main::A>' for 1st
  // CHECK:STDERR:        ·                  │  │ argument
  // CHECK:STDERR:        ·                  │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰────┤ candidate constructor (the implicit move constructor)
  // CHECK:STDERR:        ·                  │    │ not viable: no known conversion from 'Carbon::A *' (aka
  // CHECK:STDERR:        ·                  │    │ 'Carbon::Main::A *') to 'C<Carbon::Main::A>' for 1st
  // CHECK:STDERR:        ·                  │    │ argument
  // CHECK:STDERR:        ·                  │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                         │ constructor) not viable: requires 0 arguments, but 1
  // CHECK:STDERR:        ·                         │ was provided
  // CHECK:STDERR:        ·                         │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A> ca(&a);
  // CHECK:STDERR:        ·                        ┳  ━━
  // CHECK:STDERR:        ·                        ┗━━┫ error: no matching constructor for initialization of
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::A>' (aka
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::Main::A>')
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::A> ca(&a);
  Carbon::B b;
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_constructor.carbon:[[@LINE+26]]:24
  // CHECK:STDERR:        │ class C(T: type) {
  // CHECK:STDERR:        ·                  ┬
  // CHECK:STDERR:        ·                  ╰──┤ candidate constructor (the implicit copy constructor) not
  // CHECK:STDERR:        ·                  │  │ viable: no known conversion from 'Carbon::B *' (aka
  // CHECK:STDERR:        ·                  │  │ 'Carbon::Main::B *') to 'const C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │  │ argument
  // CHECK:STDERR:        ·                  │  │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰────┤ candidate constructor (the implicit move constructor)
  // CHECK:STDERR:        ·                  │    │ not viable: no known conversion from 'Carbon::B *' (aka
  // CHECK:STDERR:        ·                  │    │ 'Carbon::Main::B *') to 'C<Carbon::Main::B>' for 1st
  // CHECK:STDERR:        ·                  │    │ argument
  // CHECK:STDERR:        ·                  │    │ [CppInteropParseNote]
  // CHECK:STDERR:        ·                  ╰──────┤ candidate constructor (the implicit default
  // CHECK:STDERR:        ·                         │ constructor) not viable: requires 0 arguments, but 1
  // CHECK:STDERR:        ·                         │ was provided
  // CHECK:STDERR:        ·                         │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::B> cb(&b);
  // CHECK:STDERR:        ·                        ┳  ━━
  // CHECK:STDERR:        ·                        ┗━━┫ error: no matching constructor for initialization of
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::B>' (aka
  // CHECK:STDERR:        ·                           ┃        'Carbon::C<Carbon::Main::B>')
  // CHECK:STDERR:        ·                           ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::B> cb(&b);
}
''';
