// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
package Core library "prelude/destroy";

import library "prelude/operators/as";
import library "prelude/operators/bitwise";

interface SubobjectDestroy {
  fn Op(ref self);
}

// TODO: rename to `Destroy` when `require impls` adds a witness table entry.
interface DestroyImpl {
  // TODO: uncomment when `require impls` adds a witness table entry.
  // require impls SubobjectDestroy;

  // TODO: change `Self` to `partial Self`.
  fn Op(ref self);
}

constraint Destroy {
  extend require impls SubobjectDestroy & DestroyImpl;
}

fn SelfDestruct[T: Destroy](ref t: T) {
    t.(DestroyImpl.Op)();
    t.(SubobjectDestroy.Op)();
}

// TODO: rename to `TrivialDestroy` when `require impls` adds a witness table entry.
interface TrivialDestroyImpl {}

constraint TrivialDestroy {
  extend require impls TrivialDestroyImpl;
  require impls Destroy;
}

// All types implementing `SubobjectDestroy` also implement `Destroy`. The core
// library provides a default impl for types without custom destruction logic.
//
// It also provides special cases for `const T` and `partial T`, which require
// unwrapping before they can be destroyed.
match_first {
  // Blanket impl for all `const`-qualified types with trivial destruction so
  // the `const`-qualified type also has trivial destruction.
  //
  // A unified special-case for all const-qualified types would mean that
  // `const T` has non-trivial destruction, even when `T` has trivial
  // destruction.
  impl forall [T: TrivialDestroy] const T as DestroyImpl {
    fn Op(ref self) = "no_op";
  }

  // Blanket impl for all `const`-qualified types without trivial destruction so
  // `const T` is destroyed using identical logic as `T`.
  //
  // The toolchain automatically calls `Core.SelfDestruct[const T]` for constant
  // objects with non-trivial destruction. Its call to `t.(Core.Destroy.Op)()`
  // matches against `const T as Destroy`. This blanket impl provides users with
  // an automatic passthrough from `const T` to `T`. Removing it causes all
  // `const`-qualified types to use the default blanket impl, meaning `const T`
  // would have trivial destruction, even when `T` does not.
  impl forall [T: Destroy] const T as DestroyImpl {
    fn Op(ref self) {
      (&self unsafe as T*)->(DestroyImpl.Op)();
    }
  }

  // TODO: uncomment when `partial` can be applied to all types.
  //
  // impl forall [T: SubobjectDestroy] partial T as Destroy {
  //   alias Op = T.Op;
  // }

  // Default blanket impl for all types that implement `SubobjectDestroy`.
  impl forall [T: SubobjectDestroy] T as DestroyImpl {
    fn Op(ref self) = "no_op";
  }
}
