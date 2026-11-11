// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// clang-format off
//
// Checks that Carbon's internal Clang modules don't collide with Clang module
// maps, and that an identifier named `module` at the start of a C++20 file
// isn't mistaken for a module declaration.
//
// ARGS: clang --carbon-input=geometry.carbon -- --target=x86_64-unknown-linux-gnu -std=c++20 -fmodules -fmodules-cache-path=module_cache -fmodule-map-file=module.modulemap -I . -include mymod.h -fsyntax-only main.cpp
//
// SET-CAPTURE-CONSOLE-OUTPUT
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/driver/testdata/clang/carbon_input_clang_modules.cpp
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/driver/testdata/clang/carbon_input_clang_modules.cpp

// --- module.modulemap

module MyMod {
  header "mymod.h"
  export *
}

// --- mymod.h

#ifndef MYMOD_H
#define MYMOD_H
namespace module {
using Type = int;
}  // namespace module
#endif

// --- MyMod

inline int FromMyModHeader() { return 5; }

// --- geometry.carbon

package Geometry;

import Cpp library "MyMod";

fn SquarePlusFive(n: i32) -> i32 {
  return n * n + Cpp.FromMyModHeader();
}

// --- main.cpp

module::Type Result = Carbon::Geometry::SquarePlusFive(4);
