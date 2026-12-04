// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/array.carbon
//
// NOAUTOUPDATE
// SET-CHECK-SUBSET

var X: i32;
alias Records = array({.p: i32*, .n: i32}, 2);

fn Take(_: Records);
fn TakeRef(ref _: Records);

fn Test() {
  // Materialize the value global before initializing an object from it.
  let a: Records = ({.p = &X, .n = 1}, {.p = &X, .n = 2});
  Take(a);
  var unused first: Records = ({.p = &X, .n = 1}, {.p = &X, .n = 2});

  // Materialize the object first, then use the same constant as a value.
  var unused second: Records = ({.p = &X, .n = 3}, {.p = &X, .n = 4});
  Take(({.p = &X, .n = 3}, {.p = &X, .n = 4}) as Records);

  // The ref argument denotes a constant temporary with its own storage.
  TakeRef(ref (({.p = &X, .n = 5}, {.p = &X, .n = 6}) as Records));
}

// LLVM's packed array element type has ABI alignment 1. Both shared globals
// and the reference temporary must support Carbon's 8-byte accesses.
// CHECK:STDOUT: @array.{{[0-9a-f]+}}.loc{{[^ ]+}} = internal constant {{.*}}i32 1{{.*}}i32 2{{.*}}, align 8
// CHECK:STDOUT: @array.{{[0-9a-f]+}}.loc{{[^ ]+}} = internal constant {{.*}}i32 3{{.*}}i32 4{{.*}}, align 8
// CHECK:STDOUT: @array.{{[0-9a-f]+}} = internal constant {{.*}}i32 5{{.*}}i32 6{{.*}}, align 8
// CHECK:STDOUT:   call void @_CTakeRef.Main(ptr @array.{{[0-9a-f]+}}), {{.*}}
