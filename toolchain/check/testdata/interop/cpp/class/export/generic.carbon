// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/class/export/generic.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/class/export/generic.carbon

// --- generic_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

class GenericClass(T: type) {
  var t: T;
}

inline Cpp '''
void FGeneric() {
  Carbon::GenericClass<int> c;
  c.t = 123;
}
''';

// --- specific_alias.carbon
library "[[@TEST_NAME]]";
import Cpp;

class SpecificClass(T: type) {
  var t: T;
}
alias AliasInt = SpecificClass(i32);

inline Cpp '''
void FSpecific() {
  Carbon::AliasInt a;
  a.t = 123;
}
''';

// --- fail_unsupported_specific_arg.carbon
library "[[@TEST_NAME]]";
import Cpp;

// CHECK:STDERR:        ╭─┤ fail_unsupported_specific_arg.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ class UnsupportedClass(T: type) {
// CHECK:STDERR:        · ━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·             ┗━━┫ error: semantics TODO: `failed to map specific type arg to C++`
// CHECK:STDERR:        ·                ┃        [SemanticsTodo]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
class UnsupportedClass(T: type) {
  var t: T;
}
alias AliasEmptyTuple = UnsupportedClass(());

inline Cpp '''
void FUnsupported() {
  // CHECK:STDERR:        ╭─┤ fail_unsupported_specific_arg.carbon:[[@LINE+14]]:11
  // CHECK:STDERR: ->     │   Carbon::AliasEmptyTuple a;
  // CHECK:STDERR:        ·           ┳
  // CHECK:STDERR:        ·           ┗━━┫ error: semantics TODO: `interop with unsupported type`
  // CHECK:STDERR:        ·              ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_unsupported_specific_arg.carbon:[[@LINE+7]]:11
  // CHECK:STDERR: ->     │   Carbon::AliasEmptyTuple a;
  // CHECK:STDERR:        ·   ━━━━━━━╸╻
  // CHECK:STDERR:        ·           ┗━━┫ error: no type named 'AliasEmptyTuple' in namespace 'Carbon'
  // CHECK:STDERR:        ·              ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::AliasEmptyTuple a;
  a.t = 123;
}
''';

// --- generic_class_method_call.carbon
library "[[@TEST_NAME]]";
import Cpp;

class ClassWithMethod(T: type) {
  fn M(unused ref self) {}
}

inline Cpp '''
void FMethodCall() {
  Carbon::ClassWithMethod<int> c;
  c.M();
}
''';

// --- generic_class_method_with_generic_return.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}

class C(T: type) {
  fn Make() -> C(T) {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::C<Carbon::A>::Make();
}
''';

// --- generic_class_multiple_specializations_distinct_methods.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}
class B {}

class C(T: type) {
  fn F(unused ref self) {}
  fn G(unused ref self) {}
}

inline Cpp '''
void F() {
  Carbon::C<Carbon::A> a;
  a.F();
  Carbon::C<Carbon::B> b;
  b.G();
}
''';

// --- generic_class_multiple_specializations_same_method.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {
  var n: i32;
  impl as Core.Copy {
    fn Op(self) -> Self {
      return {.n = self.n};
    }
  }
}

class C(T: Core.Copy) {
  var x: T;
  fn Get(self) -> T {
    return self.x;
  }
  fn Set(ref self, v: T) {
    self.x = v;
  }
}

inline Cpp '''
void F() {
  Carbon::C<int> a;
  a.Set(1);
  int x = a.Get();
  (void)x;

  Carbon::C<Carbon::A> b;
  Carbon::A v;
  v.n = 2;
  b.Set(v);
  Carbon::A r = b.Get();
  (void)r;
}
''';

// --- generic_class_multiple_specializations_static_method.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}
class B {}

class C(T: type) {
  fn Make() -> C(T) {
    return {};
  }
}

inline Cpp '''
void F() {
  Carbon::C<Carbon::A> a = Carbon::C<Carbon::A>::Make();
  Carbon::C<Carbon::B> b = Carbon::C<Carbon::B>::Make();
  (void)a;
  (void)b;
}
''';

// --- generic_class_with_generic_member_alias.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}
class B {}

class C(T: type) {
  alias Elem = T;
}

inline Cpp '''
void F() {
  Carbon::C<Carbon::A>::Elem a = Carbon::A();
  Carbon::C<Carbon::B>::Elem b = Carbon::B();
  (void)a;
  (void)b;
}
''';

// --- fail_nested_generic_class_in_generic_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}

class C(T: type) {
  class N(U: type) {}
}

inline Cpp '''
void F() {
  // CHECK:STDERR:        ╭─┤ fail_nested_generic_class_in_generic_class.carbon:[[@LINE+32]]:25
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A>::N<Carbon::A> n;
  // CHECK:STDERR:        ·                         ┳
  // CHECK:STDERR:        · ┏━━━━━━━━━━━━━━━━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: semantics TODO: `interop with generic class nested in generic scope`
  // CHECK:STDERR:        · ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_nested_generic_class_in_generic_class.carbon:[[@LINE+24]]:25
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A>::N<Carbon::A> n;
  // CHECK:STDERR:        ·                         ┳
  // CHECK:STDERR:        ·                         ┗━━┫ error: no member named 'N' in
  // CHECK:STDERR:        ·                            ┃        'Carbon::Main::C<Carbon::Main::A>'
  // CHECK:STDERR:        ·                            ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_nested_generic_class_in_generic_class.carbon:[[@LINE+16]]:36
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A>::N<Carbon::A> n;
  // CHECK:STDERR:        ·                           ━━━━━━━━╸╻
  // CHECK:STDERR:        ·                                    ┗━━┫ error: expected '(' for function-style
  // CHECK:STDERR:        ·                                       ┃        cast or type construction
  // CHECK:STDERR:        ·                                       ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_nested_generic_class_in_generic_class.carbon:[[@LINE+8]]:38
  // CHECK:STDERR: ->     │   Carbon::C<Carbon::A>::N<Carbon::A> n;
  // CHECK:STDERR:        ·                                      ┳
  // CHECK:STDERR:        ·                                      ┗━━┫ error: use of undeclared identifier
  // CHECK:STDERR:        ·                                         ┃        'n'
  // CHECK:STDERR:        ·                                         ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::C<Carbon::A>::N<Carbon::A> n;
}
''';

// --- nested_class_in_generic_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}
class B {}

class C(T: type) {
  class N {
    var t: T;
    fn F(ref self) -> T* {
      return &self.t;
    }
  }
}

inline Cpp '''
void G() {
  Carbon::C<Carbon::A>::N a;
  Carbon::C<Carbon::B>::N b;
  Carbon::A* a_t = a.F();
  Carbon::B* b_t = b.F();
  (void)a_t;
  (void)b_t;
}
''';

// --- nested_class_in_generic_class_multilevel.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {}
class B {}

class C(T: type) {
  class M {
    class N {
      var t: T;
    }
  }
}

inline Cpp '''
void F() {
  Carbon::C<Carbon::A>::M::N a;
  Carbon::A a_t = a.t;
  Carbon::C<Carbon::B>::M::N b;
  Carbon::B b_t = b.t;
  (void)a_t;
  (void)b_t;
}
''';

// --- fail_todo_nested_non_generic_parameterized_class.carbon
library "[[@TEST_NAME]]";
import Cpp;

class A {
  // CHECK:STDERR:        ╭─┤ fail_todo_nested_non_generic_parameterized_class.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   class B() {}
  // CHECK:STDERR:        ·   ━━━━┳━━━━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: semantics TODO: `interop with non-generic parameterized class`
  // CHECK:STDERR:        ·          ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  class B() {}
}

inline Cpp '''
void F() {
  // CHECK:STDERR:        ╭─┤ fail_todo_nested_non_generic_parameterized_class.carbon:[[@LINE+7]]:14
  // CHECK:STDERR: ->     │   Carbon::A::B b;
  // CHECK:STDERR:        ·   ━━━━━━━━━━╸╻
  // CHECK:STDERR:        ·              ┗━━┫ error: no type named 'B' in 'Carbon::Main::A'
  // CHECK:STDERR:        ·                 ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Carbon::A::B b;
}
''';
