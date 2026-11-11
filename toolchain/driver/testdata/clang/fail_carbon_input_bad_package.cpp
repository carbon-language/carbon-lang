// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// ARGS: --include-diagnostic-kind clang --carbon-input=fail_main_package.carbon --carbon-input=fail_main_library.carbon --carbon-input=fail_cpp_package.carbon -- --target=x86_64-unknown-linux-gnu -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/fail_carbon_input_bad_package.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/fail_carbon_input_bad_package.cpp

// --- fail_main_package.carbon
// CHECK:STDERR: fail_main_package.carbon: error: library in `Main` package used from C++; add a `package` declaration [CppHostImportFromMainPackage]
// CHECK:STDERR:

fn F() {}

// --- fail_main_library.carbon

// CHECK:STDERR:        ╭─┤ fail_main_library.carbon:[[@LINE+7]]:1
// CHECK:STDERR: ->     │ library "lib";
// CHECK:STDERR:        · ┳━━━━━━━━━━━━━
// CHECK:STDERR:        · ┗━━┫ error: library in `Main` package used from C++; add a `package` declaration
// CHECK:STDERR:        ·    ┃        [CppHostImportFromMainPackage]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
library "lib";

fn G() {}

// --- fail_cpp_package.carbon

// CHECK:STDERR:        ╭─┤ fail_cpp_package.carbon:[[@LINE+9]]:1
// CHECK:STDERR: ->     │ package Cpp;
// CHECK:STDERR:        · ━━━━━━┳━━━━━
// CHECK:STDERR:        ·       ┗━━┫ error: `Cpp` cannot be used by a `package` declaration
// CHECK:STDERR:        ·          ┃        [CppPackageDeclaration]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
// CHECK:STDERR: error: compilation of Carbon code failed
// CHECK:STDERR: 1 error generated.
package Cpp;

fn H() {}

// --- main.cpp

void UsesCarbon() {
  Carbon::F();
  Carbon::G();
  Carbon::Cpp::H();
}
