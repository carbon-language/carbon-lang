# `as` expressions

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Precedence and associativity](#precedence-and-associativity)
-   [Built-in types](#built-in-types)
    -   [Data types](#data-types)
    -   [Compatible types](#compatible-types)
-   [`unsafe as` expressions](#unsafe-as-expressions)
-   [Extensibility](#extensibility)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

An expression of one type can be explicitly cast to another type by using an
`as` expression:

```
var n: i32 = Get();
var f: f32 = n as f32;
```

An `as` expression can be used to perform any implicit conversion, either when
the context does not imply a destination type or when it is valuable to a reader
of the code to make the conversion explicit. In addition, `as` expressions can
perform safe conversions that nonetheless should not be performed implicitly,
such as lossy conversions or conversions that lose capabilities or change the
way a type would be interpreted.

As guidelines, an `as` conversion should be permitted when:

-   The conversion is _complete_: it produces a well-defined output value for
    each input value.
-   The conversion is _unsurprising_: the resulting value is the expected value
    in the destination type.

For example:

-   A conversion from `fM` to `iN` is not complete, because it is not defined
    for input values that are out of the range of the destination type, such as
    infinities or, if `N` is too small, large finite values.
-   A conversion from `iM` to `iN`, where `N` < `M`, is either not complete or
    not unsurprising, because there is more than one possible expected behavior
    for an input value that is not within the destination type, and those
    behaviors are not substantially the same -- we could perform two's
    complement wrapping, saturate, or produce undefined behavior analogous to
    arithmetic overflow.
-   A conversion from `iM` to `fN` can be unsurprising, because even though
    there may be a choice of which way to round, the possible values are
    substantially the same.

It is possible for user-defined types to [extend](#extensibility) the set of
valid explicit casts that can be performed by `as`. Such extensions are expected
to follow these guidelines.

## Precedence and associativity

`as` and `unsafe as` expressions are non-associative and have the same
precedence.

```
var b: bool = true;
// OK
var n: i32 = (b as i1) as i32;
var m: auto = b as (bool as Hashable);
// Error, ambiguous
var m: auto = b as T as U;
```

**Note:** `b as (bool as Hashable)` is valid but not useful, because
[the second operand of `as` is implicitly converted to type `type`](#extensibility).
This expression therefore has the same interpretation as `b as bool`.

**TODO:** We should consider making `as` expressions left-associative now that
facet types have been removed from the language.

The `as` operator has lower precedence than operators that visually bind
tightly:

-   prefix symbolic operators
    -   dereference (`*a`)
    -   negation (`-a`)
    -   complement (`~a`)
-   postfix symbolic operators
    -   pointer type formation (`T*`),
    -   function call (`a(...)`),
    -   array indexing (`a[...]`), and
    -   member access (`a.m`).

The `as` operator has higher precedence than assignment and comparison. It is
unordered with respect to binary arithmetic, bitwise operators, and unary `not`.

```
// OK
var x: i32* as Eq;
// OK, `x as (U*)` not `(x as U)*`.
var y: auto = x as U*;

var a: i32;
var b: i32;
// OK, `(a as i64) < ((*x) as i64)`.
if (a as i64 < *x as i64) {}
// Ambiguous: `(a + b) as i64` or `a + (b as i64)`?
var c: i32 = a + b as i64;
// Ambiguous: `(a as i64) + b` or `a as (i64 + b)`?
var d: i32 = a as i64 + b;

// OK, `(-a) as f64`, not `-(a as f64)`.
// Unfortunately, the former is undefined if `a` is `i32.MinValue()`;
// the latter is not.
var u: f64 = -a as f64;

// OK, `i32 as (GetType())`, not `(i32 as GetType)()`.
var e: i32 as GetType();
```

## Built-in types

### Data types

In addition to the
[implicit conversions](implicit_conversions.md#numeric-types), the following
numeric conversions are supported by `as`:

-   `iN`, `uN`, or `fN` -> `fM`, for any `N` and `M`. Values that cannot be
    exactly represented are suitably rounded to one of the two nearest
    representable values. Very large finite values may be rounded to an
    infinity. NaN values are converted to NaN values.

-   `bool` -> `iN` or `uN`. `false` converts to `0` and `true` converts to `1`
    (or to `-1` for `i1`).

Conversions from numeric types to `bool` are not supported with `as`; instead of
using `as bool`, such conversions can be performed with `!= 0`.

Lossy conversions between `iN` or `uN` and `iM` or `uM` are not supported with
`as`, and similarly conversions from `fN` to `iM` are not supported.

**Future work:** Add mechanisms to perform these conversions.

### Compatible types

The following conversion is supported by `as`:

-   `T` -> `U` if `T` is
    [compatible](/docs/design/classes.md#compatible-types) with `U`.

An [unsafe adapter](/docs/design/classes.md#unsafe-adapters) produces
_unsafe-compatible_ types instead: any built-in adapter conversion that crosses
at least one `unsafe adapt` declaration is only available with
[`unsafe as`](#unsafe-as-expressions) (unless `As` or `ImplicitAs` is explicitly
implemented).

## `unsafe as` expressions

Some conversions can violate a type's invariants or lead to undefined behavior
if their preconditions are not met. These are written with `unsafe as`:

```
var p: const i32* = Get();
// Removing `const` is an unsafe conversion.
var q: i32* = p unsafe as i32*;
```

An `unsafe as` expression can perform any conversion that `as` can, as well as
conversions across an [`unsafe adapt`](/docs/design/classes.md#unsafe-adapters),
pointer reinterpretation (`T* unsafe as U*`), and a same-type `x unsafe as T`
that bypasses the
[flow-sensitive initialization check](/docs/design/values.md#using-an-object-that-might-be-unformed)
on a non-`MaybeUnformed` place `x` of static type `T` (preserving its expression
category and storage without changing `x`'s flow state to _definitely
initialized_). It can also gain mutable access to a read-only `StructT` field on
`Core.MaybeUnformed(T)` (exact syntax provisional pending place-set mutability)
and unwrap `const`,
[`partial`](/docs/design/classes.md#partial-class-type), and
[`Core.MaybeUnformed`](/docs/design/values.md#using-an-object-that-might-be-unformed)
(treating `const` as a type qualifier in this section is provisional pending the
memory safety design's place-set mutability rules). Adding `const` or `partial`
is always a safe conversion, and converting `T` to `Core.MaybeUnformed(T)` (when
`T` implements `Core.UnformedInit`) is safe for initializing expressions,
read-only (`const`) references and pointers, non-escaping mutable reference
function-call arguments referring to tracked places whose underlying declared
type (resolved through any local `let ref` aliases and safe-adapter casts)
implements `Core.UnformedInit` (transitioning the place to _maybe unformed_
unless the callee declares an initialization safety effect for a
non-`MaybeUnformed` `T`), and value expressions that are copyable
(`T: Core.Copy`) or whose value representation preserves all bits of the object
representation. Removing `const` or `partial`, unwrapping
`Core.MaybeUnformed(T)` to `T`, forming a mutable `Core.MaybeUnformed(T)*`
pointer from `T` (including `&(x unsafe as Core.MaybeUnformed(T))` and `T*` ->
`Core.MaybeUnformed(T)*`), binding a local mutable `ref Core.MaybeUnformed(T)`
alias to `T`, converting a mutable reference whose underlying tracked place's
declared type does not implement `Core.UnformedInit` (such as a safe adapter
with a custom `Core.Destroy`, including through local `let ref` aliases or
chained safe adapters), or converting an untracked mutable reference (such as
`*p` or a reference returned by indexing a formed container) to a mutable
`Core.MaybeUnformed(T)` requires `unsafe as` unless one of the following
exceptions applies:

-   Removing `const` requires `unsafe as` when the result is still a reference
    expression. When the conversion produces a value or initializing expression,
    removing `const` is safe because the result does not allow modification of
    the original object.
-   Removing `partial` requires `unsafe as` for a non-initializing expression
    when the class is not `final`. It is safe when the class is `final` (per
    leads issue
    [#6161](https://github.com/carbon-language/carbon-lang/issues/6161)) or for
    an initializing expression of a non-abstract class, because the virtual
    pointer is initialized as part of that conversion.
-   Unwrapping `Core.MaybeUnformed(T)` to `T` is only available for a value or
    reference expression. `Core.MaybeUnformed(T)` provides built-in
    `unsafe as T` (and implements `Core.UnsafeAs(T)` for copyable `T`) and does
    not implement `Core.As(T)`; built-in `as T` strips only a single outer
    `Core.MaybeUnformed` layer and is permitted if and only if the operand is a
    tracked place that flow-sensitive checking proves is _definitely
    initialized_ (compile-time error otherwise, without changing its static
    type, deduction, or overload resolution). Because _definitely initialized_
    proves only a formed value of `T` (one outer `Core.MaybeUnformed` layer),
    whenever `T` is itself `Core.MaybeUnformed(U)` the resulting
    `Core.MaybeUnformed(U)` expression starts _maybe unformed_ (never inheriting
    the outer place's _definitely initialized_ state). Any other conversion to
    `T` requires `unsafe as T`; see
    [Using an object that might be unformed](/docs/design/values.md#using-an-object-that-might-be-unformed).

The same rule applies through a pointer: converting `T*` to `U*` requires
`unsafe as` whenever the `const`/`partial` qualifiers or `Core.MaybeUnformed`
wrapping on `T` and `U` do not permit a safe reference conversion from `T` to
`U`. Because pointers are untracked, unwrapping `Core.MaybeUnformed` through a
pointer (`Core.MaybeUnformed(T)*` -> `T*`) always requires `unsafe as`.

## Extensibility

Explicit casts can be defined for user-defined types such as
[classes](/docs/design/classes.md) by implementing the `As` interface, and
unsafe casts by implementing `UnsafeAs`:

```
interface UnsafeAs(Dest: type) {
  fn Convert(self) -> Dest;
}

interface As(Dest: type) {
  extend final impl as UnsafeAs(Dest);
}
```

The expression `x as U` is rewritten to `x.(As(U).Convert)()`, and
`x unsafe as U` to `x.(UnsafeAs(U).Convert)()`. Until `unsafe` functions are
introduced, naming or calling `Core.UnsafeAs(...).Convert` directly outside the
`unsafe as` rewrite and `extend unsafe impl` is a compile-time error. Because
`As` extends `UnsafeAs`, implementing `As` also makes the conversion available
with `unsafe as`. Built-in conversions between compatible or unsafe-compatible
types and qualifier conversions preserve the operand's expression category and
continue to refer to the same storage; they are available for all types, whereas
synthesized `Core.UnsafeAs` implementations for `unsafe adapt` and
`Core.MaybeUnformed(T)` require `Core.Copy` pending category-preserving
primitive conversion interfaces (such as a future `Core.UnsafeAsPrimitive`
building on
[#5389](https://github.com/carbon-language/carbon-lang/pull/5389)).

**Note:** This rewrite causes the expression `U` to be implicitly converted to
type `type`. The program is invalid if this conversion is not possible.

## Alternatives considered

-   [Allow `as` to perform some unsafe conversions](/proposals/p000845-as-expressions.md#allow-as-to-perform-some-unsafe-conversions)
-   [Allow `as` to perform two's complement truncation](/proposals/p000845-as-expressions.md#allow-as-to-perform-twos-complement-truncation)
-   [`as` only performs implicit conversions](/proposals/p000845-as-expressions.md#as-only-performs-implicit-conversions)
-   [Integer to bool conversions](/proposals/p000845-as-expressions.md#integer-to-bool-conversions)
-   [Bool to integer conversions](/proposals/p000845-as-expressions.md#bool-to-integer-conversions)
-   [Spelling unsafe conversions as `unsafe_as`](/proposals/p007640-reworking-unformed-state.md#spelling-unsafe-conversions-as-unsafe_as)

## References

-   [Implicit conversions in C++](https://en.cppreference.com/w/cpp/language/implicit_conversion)
-   Proposal
    [#845: `as` expressions](https://github.com/carbon-language/carbon-lang/pull/845).
-   Proposal
    [#7640: Reworking unformed state](https://github.com/carbon-language/carbon-lang/pull/7640).
