# Type operators

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Details](#details)
    -   [`typeof`](#typeof)
    -   [Precedence](#precedence)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Carbon provides the following operators to transform or produce types:

-   `*` as a postfix unary operator produces a pointer _type_ to some other
    type, optionally preceded by an ordered `[const] [<place-expr>]` prefix (see
    [prefix `const` and `^` syntax](/docs/design/safety/places.md#prefix-const-and--syntax)).
-   `partial` as a prefix unary operator produces a
    [partial class type](/docs/design/classes.md#partial-class-type).
-   [`typeof(x)`](#typeof) produces the static type of the expression `x`.

`const` applies to place sets on pointers, `ref` bindings and returns, and
place-set arguments rather than forming standalone `const`-qualified object
types; see
[mutability on place sets](/docs/design/safety/mutability.md#mutability-on-place-sets).

For operations on pointer values, see
[pointer operators](pointer_operators.md).

## Details

The semantic details of pointer types are provided in
[pointers](/docs/design/values.md#pointers).

The syntax of these operators tries to mimic the most common appearance of
pointer types, including pointers to `const`, in C++.

### `typeof`

We provisionally define `typeof(x)` to give the static type of the expression
`x` without any runtime evaluation of `x`.

`typeof(x)` has no runtime side effects, and produces a compile-time result.
This may involve compile-time evaluation, but all runtime effects from that
evaluation are discarded before code generation, as if the code is in an
`if (false)` block. For example:

```carbon
musteval fn P(T: type) -> type {
  return T*;
}

fn F[template T: type](ref x: T) -> P(T) {
  x += 1;
  return &x;
}

fn Call() {
  var y: i32 = 0;
  // Involves the compile-time evaluation of `P(i32)`,
  // and forming a specific instance of `F`. However,
  // `F(ref y)` is not called at runtime.
  StaticAssert(typeof(F(ref y)) == i32*);
  Assert(y == 0);
}
```

### Precedence

Because these are type operators, they don't have many precedence relationship
with non-type operators.

-   `partial` is non-repeating and binds more tightly than
    `[const] [<place-expr>]`.
-   `[const] [<place-expr>]` parses as a non-repeating ordered prefix sequence
    binding more tightly than repeating postfix `*` (see
    [prefix `const` and `^` syntax](/docs/design/safety/places.md#prefix-const-and--syntax)).
    -   This allows `const i32*`, which is intended to be familiar to C++
        developers, as well as `const ^A i32*` and `const ^A partial Base*`.
    -   Unparenthesized repetition such as `const const T*` or
        `^B const ^A T**` is rejected; nested pointer types use parentheses to
        group an inner pointer type: `^B (const ^A i32*)*`.
-   All type operators bind more tightly than `as` so they can be used in its
    type operand.
    -   This also allows a desirable transitive precedence with `if`:
        `if condition then T* else U*`.

## Alternatives considered

-   [Alternative pointer syntaxes](/proposals/p002006-values-variables-pointers-and-references.md#alternative-pointer-syntaxes)
-   [Alternative syntaxes for locals](/proposals/p002006-values-variables-pointers-and-references.md#alternative-syntaxes-for-locals)
-   [Make `const` a postfix rather than prefix operator](/proposals/p002006-values-variables-pointers-and-references.md#make-const-a-postfix-rather-than-prefix-operator)
-   [Keep `const` on object types](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#keep-const-on-object-types)
-   [Alternative place-set argument and union syntaxes](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#alternative-place-set-argument-and-union-syntaxes)

## References

-   [Proposal #2006: Values, variables, and pointers](/proposals/p002006-values-variables-pointers-and-references.md)
-   [Proposal #7697: Updates to member access](/proposals/p007697-updates-to-member-access.md)
-   [Proposal #8369: Safety: Core places, const on place sets, and place-set argument syntax](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md)
