// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/class/export/function_local.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/class/export/function_local.carbon

// --- fail_todo_function_local_class.carbon
library "[[@TEST_NAME]]";

import Cpp;

inline Cpp '''
template <typename T> void Accept(T) {}
''';

fn TryExport() {
  // CHECK:STDERR:        ╭─┤ fail_todo_function_local_class.carbon:[[@LINE+7]]:3
  // CHECK:STDERR: ->     │   class Local {}
  // CHECK:STDERR:        ·   ━━━━┳━━━━━━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: semantics TODO: `exporting function-local declarations to C++`
  // CHECK:STDERR:        ·          ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  class Local {}
  // CHECK:STDERR:        ╭─┤ fail_todo_function_local_class.carbon:[[@LINE+7]]:14
  // CHECK:STDERR: ->     │   Cpp.Accept({} as Local);
  // CHECK:STDERR:        ·              ━━━━━┳━━━━━
  // CHECK:STDERR:        ·                   ┗━━┫ error: call argument of type `Local` is not supported
  // CHECK:STDERR:        ·                      ┃        [CppCallArgTypeNotSupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Cpp.Accept({} as Local);
}

// --- fail_todo_function_local_nested_class.carbon
library "[[@TEST_NAME]]";

import Cpp;

inline Cpp '''
template <typename T> void Accept(T) {}
''';

fn TryExportNested() {
  class Local {
    // CHECK:STDERR:        ╭─┤ fail_todo_function_local_nested_class.carbon:[[@LINE+7]]:5
    // CHECK:STDERR: ->     │     class Nested {}
    // CHECK:STDERR:        ·     ━━┳━━━━━━━━━━━
    // CHECK:STDERR:        ·       ┗━━┫ error: semantics TODO: `exporting function-local declarations to C++`
    // CHECK:STDERR:        ·          ┃        [SemanticsTodo]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    class Nested {}
  }
  // CHECK:STDERR:        ╭─┤ fail_todo_function_local_nested_class.carbon:[[@LINE+7]]:14
  // CHECK:STDERR: ->     │   Cpp.Accept({} as Local.Nested);
  // CHECK:STDERR:        ·              ━━━━━━━━┳━━━━━━━━━
  // CHECK:STDERR:        ·                      ┗━━┫ error: call argument of type `Nested` is not supported
  // CHECK:STDERR:        ·                         ┃        [CppCallArgTypeNotSupported]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Cpp.Accept({} as Local.Nested);
}
