// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/var/const_destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/var/const_destroy.carbon

// --- types.carbon

library "[[@TEST_NAME]]";

class HasNonTrivialDestruction {
  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}

class HasTrivialDestruction {}

// --- const_class.carbon

library "[[@TEST_NAME]]";
import library "types";

fn MakeConst() -> const HasNonTrivialDestruction;

fn Test() {
  MakeConst();
}

// --- const_class_with_field.carbon

library "[[@TEST_NAME]]";
import library "types";

class Outer {
  var x: HasNonTrivialDestruction;

  impl as Core.DestroyImpl {
    fn Op(ref self);
  }
}

fn MakeConst() -> const Outer;

fn Test() {
  MakeConst();
}

// --- nontrivial_const_generic.carbon

library "[[@TEST_NAME]]";
import library "types";

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.SelfDestruct` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.SelfDestruct(ref x);
}

fn Test(ref x: const HasNonTrivialDestruction) {
  DestroyGeneric(ref x);
}

// --- trivial_const_generic.carbon

library "[[@TEST_NAME]]";
import library "types";

fn DestroyGeneric[T: Core.Destroy](ref x: T) {
  // Explicitly call `Core.SelfDestruct` so destruction happens inside the
  // generic body through the `T: Core.Destroy` witness rather than at the
  // concrete call site (as happens for a `var` parameter).
  Core.SelfDestruct(ref x);
}

fn Test(ref x: const HasTrivialDestruction) {
  DestroyGeneric(ref x);
}
