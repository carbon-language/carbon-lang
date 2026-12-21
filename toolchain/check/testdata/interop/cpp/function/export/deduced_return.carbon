// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/function/export/deduced_return.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/function/export/deduced_return.carbon

// --- non_generic.carbon
library "[[@TEST_NAME]]";

import Cpp;

fn F() -> auto { return 1 as i32; }

inline Cpp '''
int CallF() { return Carbon::F(); }
''';

// --- generic.carbon
library "[[@TEST_NAME]]";

import Cpp;

fn PointerId[T: type](p: T*) -> auto { return p; }

inline Cpp '''
int CallPointerId() {
  int x = 0;
  int* _Nonnull p = &x;
  return *Carbon::PointerId(p);
}
''';

// --- generic_definition_return_type.carbon
library "[[@TEST_NAME]]";
import Cpp;

class Box(T: type) {}

fn Wrap[T: type](unused x: T) -> auto {
  return {} as Box(T);
}

inline Cpp '''
Carbon::Box<int> CallWrap() {
  return Carbon::Wrap(1);
}
''';

// --- generic_class_method.carbon
library "[[@TEST_NAME]]";
import Cpp;

class Box(T: type) {}

class C(T: Core.Copy) {
  var x: T;
  fn Make() -> auto {
    return {} as Box(T);
  }
  fn Get(self) -> auto {
    return self.x;
  }
}

inline Cpp '''
void CallC() {
  Carbon::Box<int> b = Carbon::C<int>::Make();
  (void)b;
  Carbon::C<int> c;
  c.x = 1;
  int x = c.Get();
  (void)x;
}
''';

// --- fail_todo_generic_class_generic_method.carbon
library "[[@TEST_NAME]]";
import Cpp;

class Box(T: type) {}

class C(T: type) {
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_generic_method.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   fn M[U: type](unused x: T, unused y: U) -> auto {
  // CHECK:STDERR:        ·   ━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·         ┗━━┫ error: semantics TODO: `support exporting generic member functions`
  // CHECK:STDERR:        ·            ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  fn M[U: type](unused x: T, unused y: U) -> auto {
    return {} as Box(U);
  }
}

inline Cpp '''
void CallM() {
  // CHECK:STDERR:        ╭─┤ fail_todo_generic_class_generic_method.carbon:[[@LINE+7]]:19
  // CHECK:STDERR: ->     │   Carbon::C<int>::M(1, 2);
  // CHECK:STDERR:        ·                   ┳
  // CHECK:STDERR:        ·                   ┗━━┫ error: no member named 'M' in 'Carbon::Main::C<int>'
  // CHECK:STDERR:        ·                      ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<int>::M(1, 2);
}
''';
