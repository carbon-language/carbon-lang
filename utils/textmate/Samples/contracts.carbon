// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

package Sample library "contracts";

import Lean;

verify fn Spec(n: i32) -> bool = extern Lean "MyPkg.Spec";

verify fn Lemma(n: i32)
    pre (n >= 0)
    post (Spec(n))
    decreases (n) = inline Lean '''
  by omega
''';

cold noinline fn ByteAt(w: u64, j: i64) -> MyType pre (0 <= j) {
  return Make(w, j);
}

class Window {
  verify invariant (self.len >= 0);

  fn Clamp(ref self, n: i32) -> i32
      unproven debug pre (n < 100)
      unsafe unproven assume pre (n != 7)
      post (return >= old(self.len))
      decreases (n)
      verify (proven) {
    assert (n >= 0);
    debug assert (n != 8);
    unsafe assume (n >= 0);
    verify {
      todo;
    }
    var i: i32 = 0;
    while (i < n) invariant (0 <= i) verify invariant (i <= n)
        decreases (n - i) {
      i += 1;
    }
    return n;
  }

  private var len: i32;
  private verify var ghost_epoch: i32;
}

verify fn Quant(m: T, s: U)
    pre (forall (k: u64 in m) (k >= 0))
    post (exists (i: u64 in s) (i >= 0) and exists (r#in: u64 in s) (r#in > 0)) {
  var exists: bool = true;
  if (exists(m) and table.exists(s) and table.exists(i: u64)) {}
}

fn RawIds(x: r#pre) -> r#verify {
  var r#pre: r#verify = r#old;
  return x;
}
