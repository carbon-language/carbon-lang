// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/class/export/generic_method_imported.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/class/export/generic_method_imported.carbon

// --- lib.carbon
library "lib";

class C(T: Core.Copy) {
  var x: T;
  fn Get(self) -> T {
    return self.x;
  }
}

class TemplateC(template T: type) {
  fn M(unused ref self) {}
}

// --- use.carbon
library "[[@TEST_NAME]]";
import library "lib";
import Cpp;

inline Cpp '''
void F() {
  Carbon::C<int> c;
  int x = c.Get();
  (void)x;

  Carbon::TemplateC<int> tc;
  tc.M();
}
''';
