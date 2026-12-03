// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/destroy.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/patterns/unused_raii.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/patterns/unused_raii.carbon

// --- types.carbon
library "[[@TEST_NAME]]";

class Guard {
  impl as Core.DestroyImpl {
    fn Op(unused ref self) {}
  }
}

class Trivial {}

// --- local_bindings.carbon
library "[[@TEST_NAME]]";

import library "types";

fn Fallthrough() {
  var guard: Guard = {};
  // CHECK:STDERR:        ╭─┤ local_bindings.carbon:[[@LINE+6]]:7
  // CHECK:STDERR: ->     │   var trivial: Trivial = {};
  // CHECK:STDERR:        ·       ━━━━━━━━┳━━━━━━━
  // CHECK:STDERR:        ·               ┗━━┫ warning: binding `trivial` unused [UnusedBinding]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var trivial: Trivial = {};
}

fn EarlyReturn() {
  var guard: Guard = {};
  return;
}

// CHECK:STDERR:        ╭─┤ local_bindings.carbon:[[@LINE+6]]:13
// CHECK:STDERR: ->     │ fn Borrowed(ref guard: Guard) {}
// CHECK:STDERR:        ·             ━━━━━━━━┳━━━━━━━
// CHECK:STDERR:        ·                     ┗━━┫ warning: binding `guard` unused [UnusedBinding]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
fn Borrowed(ref guard: Guard) {}

fn Alias() {
  var guard: Guard = {};
  // CHECK:STDERR:        ╭─┤ local_bindings.carbon:[[@LINE+6]]:7
  // CHECK:STDERR: ->     │   let ref borrowed: Guard = guard;
  // CHECK:STDERR:        ·       ━━━━━━━━━┳━━━━━━━━━
  // CHECK:STDERR:        ·                ┗━━┫ warning: binding `borrowed` unused [UnusedBinding]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let ref borrowed: Guard = guard;
}

// --- fail_use_of_explicitly_unused_guard.carbon
library "[[@TEST_NAME]]";

import library "types";

fn Inspect(unused ref guard: Guard) {}

fn Use() {
  // CHECK:STDERR:        ╭─┤ fail_use_of_explicitly_unused_guard.carbon:[[@LINE+10]]:14
  // CHECK:STDERR: ->     │   var unused guard: Guard = {};
  // CHECK:STDERR:        ·              ━━━━━━┳━━━━━
  // CHECK:STDERR:        ·                    ┗━━┫ error: binding `guard` marked `unused` but used
  // CHECK:STDERR:        ·                       ┃        [UnusedButUsed]
  // CHECK:STDERR:        │   Inspect(ref guard);
  // CHECK:STDERR:        ·               ──┬──
  // CHECK:STDERR:        ·                 ╰──┤ usage here [UnusedButUsedHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused guard: Guard = {};
  Inspect(ref guard);
}
