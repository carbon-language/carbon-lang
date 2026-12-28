# Safety: Mutability and `const`

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Terminology: `const`, immutability, permissions, and capabilities](#terminology-const-immutability-permissions-and-capabilities)
-   [Mutability on place sets](#mutability-on-place-sets)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Carbon restricts mutation in two ways. A `const` [place set](places.md) forbids
writes through one pointer or reference, which protects read-only memory such as
string literals and interoperates with C++ `const`. It does not by itself
restrict writes through other pointers or references to the same object. An
_immutable borrow_ instead arises from
[value acquisition](/docs/design/values.md#value-acquisition) when a value
references an object rather than copying it. That borrow forbids writes to the
object through any overlapping path while the borrow is active, as introduced in
[the safety overview](README.md#protecting-immutable-borrows-from-mutation).

## Terminology: `const`, immutability, permissions, and capabilities

We distinguish four related terms across Carbon's safety design:

-   _Immutable_ means an object will not change by any means in safe code.
    Immutability is a property of places, the objects themselves.
-   _`const`_ means an object will not change _through this path_, while still
    allowing changes through other paths. `const` is a property of a place set.
-   _Permissions_ are the read, write, and invalidation access rights on places
    and place sets. Static capabilities carry permissions across function
    boundaries and class fields. Flow-sensitive tracking then refines them
    inside a function body, for example by revoking write permission during an
    immutable borrow or revoking read and write permissions on invalidation.
-   _Capabilities_ are the static guarantees carried by a type or by a _handle_,
    meaning a pointer or reference, while the object or handle exists. Examples
    include `const` on a place set and place-set parameters on a type.

## Mutability on place sets

Unlike C++'s `const T`, Carbon attaches mutability to place sets rather than to
[object types](/docs/design/values.md#const-qualified-types), so `const` does
not affect `impl` lookup for the type of the object being referenced. This
matches C++'s meaning of `const` as preventing writes through one path while
avoiding C++'s non-assignable structs with `const` fields and redundant
`let x: T` versus `let x: const T` bindings.

`const` is written as a prefix, as described in
[prefix `const` and `^` syntax](places.md#prefix-const-and--syntax). Place-set
mutability follows these rules:

-   A mutable place set permits reads and writes through pointers and references
    that use it. An immutable borrow blocks writes through any such pointer or
    reference whose place set may overlap the borrowed place.
-   A `const` place set forbids writes through pointers and references that use
    it. It does not revoke write permission through other mutable handles to the
    same object.
-   Converting a mutable place set to `const` on the same place set is safe and
    implicit: `^A T*` converts to `const ^A T*`, and mutable `^A ref T` converts
    to `const ^A ref T`. Converting `const` back to mutable is forbidden in safe
    code.
-   In a place-set union `^(A, B)`, if either constituent is `const`, the union
    is `const`. For example, `^(const A, B)` simplifies to `const ^(A, B)`.

```carbon
fn Mutate(ref x: i32) { x += 1; }
fn Read(const ref x: i32) -> i32 { return x; }

fn ConstPointerAndRef() {
  var x: i32 = 1;

  // `p` is `const`: cannot write through `p`, yet `x` stays mutable and `*p`
  // observes changes to `x`.
  var p: const ^x i32* = &x;
  x = 2;
  Core.Assert(*p == 2);
  Core.Assert(Read(ref *p) == 2);

  // ❌ Error: cannot write through `const` pointer `p`.
  *p = 3;
  // ❌ Error: cannot bind mutable `ref` parameter to `const` reference `*p`.
  Mutate(ref *p);
}
```

## Alternatives considered

-   [Ante-inspired Rust-like model with non-exclusive mutable borrows](/proposals/p008118-memory-safety-intro.md#ante-inspired-rust-like-model-with-non-exclusive-mutable-borrows)
-   [Safety-effects model with flow-sensitive checking](/proposals/p008118-memory-safety-intro.md#safety-effects-model-with-flow-sensitive-checking)
-   [Keep `const` on object types](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#keep-const-on-object-types)
-   [Merge `const` and immutable into one concept](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#merge-const-and-immutable-into-one-concept)
-   [Use a single term for permissions and capabilities](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#use-a-single-term-for-permissions-and-capabilities)

## References

-   Proposal
    [#8118: Memory safety intro](https://github.com/carbon-language/carbon-lang/pull/8118)
-   Proposal
    [#8369: Safety: Core places, const on place sets, and place-set argument syntax](https://github.com/carbon-language/carbon-lang/pull/8369)
