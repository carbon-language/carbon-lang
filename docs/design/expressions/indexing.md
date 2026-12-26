# Indexing

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Details](#details)
    -   [Examples](#examples)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Carbon supports indexing using the conventional `a[i]` subscript syntax. When
`a` is a
[durable reference expression](/docs/design/values.md#durable-reference-expressions),
the result of subscripting is also a durable reference expression, but when `a`
is a [value expression](/docs/design/values.md#value-expressions), the result
can be a durable reference expression or a value expression, depending on which
interface the type implements:

-   If subscripting a value expression produces a value expression, as with an
    array, the type should implement `IndexWith`.
-   If subscripting a value expression produces a durable reference expression,
    as with C++'s `std::span`, the type should implement `IndirectIndexWith`.

`IndirectIndexWith` is a subtype of `IndexWith`, and subscript expressions are
rewritten to method calls on `IndirectIndexWith` if the type is known to
implement that interface, or to method calls on `IndexWith` otherwise.

`IndirectIndexWith` provides a final blanket `impl` of `IndexWith`, so a type
can implement at most one of those two interfaces.

The `Ref` methods of these interfaces, which are used to form durable reference
expressions on indexing, must return by `ref`.

## Details

A subscript expression has the form "_lhs_ `[` _index_ `]`". As in C++, this
syntax has the same precedence as `.`, `->`, and function calls, and associates
left-to-right with all of them.

Its semantics are defined in terms of the following interfaces:

```
interface IndexWith(SubscriptType: type) {
  let ElementType: type;
  fn At(self, subscript: SubscriptType) -> val ElementType;
  fn Ref(ref self, subscript: SubscriptType) -> ref ElementType;
}

interface IndirectIndexWith(SubscriptType: type) {
  require Self impls IndexWith(SubscriptType);
  fn Ref(self, subscript: SubscriptType) -> ref ElementType;
}
```

A subscript expression where _lhs_ has type `T` and _index_ has type `I` is
rewritten based on the expression category of _lhs_ and whether `T` is known to
implement `IndirectIndexWith(I)`:

-   If `T` implements `IndirectIndexWith(I)`, the expression is rewritten to
    "`(` _lhs_ `).(IndirectIndexWith(I).Ref)(` _index_ `)`".
-   Otherwise, if _lhs_ is a
    [_durable reference expression_](/docs/design/values.md#durable-reference-expressions),
    the expression is rewritten to "`(` _lhs_ `).(IndexWith(I).Ref)(` _index_
    `)`".
-   Otherwise, the expression is rewritten to "`(` _lhs_ `).(IndexWith(I).At)(`
    _index_ `)`".

> **TODO:** Support subscripting `const` durable references (such as outside
> bindings inside contract conditions) without failing on `IndexWith.Ref`,
> either by falling back to `IndexWith.At` or adding a `ref self: const Self`
> indexing path
> ([contracts](/docs/design/contracts.md#read-only-references-and-safety-modes)),
> as noted in
> [#8364](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md).

`IndirectIndexWith` provides a blanket `final impl` for `IndexWith`:

```
final impl forall
    [SubscriptType: type, T: IndirectIndexWith(SubscriptType)]
    T as IndexWith(SubscriptType) {
  where ElementType = T.(IndirectIndexWith(SubscriptType).ElementType);
  fn At(self, subscript: SubscriptType) -> val ElementType {
    return self.(IndirectIndexWith(SubscriptType).Ref)(index);
  }
  fn Ref(ref self, subscript: SubscriptType) -> ref ElementType {
    return self.(IndirectIndexWith(SubscriptType).Ref)(index);
  }
}
```

Thus, a type that implements `IndirectIndexWith` need not, and cannot, provide
its own definitions of `IndexWith.At` and `IndexWith.Ref`.

### Examples

An array type could implement subscripting like so:

```
class Array(template T: type, template N: i64) {
  impl as IndexWith(like i64) {
    let ElementType: type = T;
    fn At(self, subscript: i64) -> val T;
    fn Ref(ref self, subscript: i64) -> ref T;
  }
}
```

And a type such as `std::span` could look like this:

```
class Span(T: type) {
  impl as IndirectIndexWith(like i64) {
    let ElementType: type = T;
    fn Ref(ref self, subscript: i64) -> ref T;
  }
}
```

## Alternatives considered

-   [Different subscripting syntaxes](/proposals/p002274-subscript-syntax-and-semantics.md#different-subscripting-syntaxes)
-   [Multiple indices](/proposals/p002274-subscript-syntax-and-semantics.md#multiple-indices)
-   [Read-only subscripting](/proposals/p002274-subscript-syntax-and-semantics.md#read-only-subscripting)
-   [Rvalue-only subscripting](/proposals/p002274-subscript-syntax-and-semantics.md#rvalue-only-subscripting)
-   [Map-like subscripting](/proposals/p002274-subscript-syntax-and-semantics.md#map-like-subscripting)

## References

-   Proposal
    [#2274: Subscript syntax and semantics](https://github.com/carbon-language/carbon-lang/pull/2274)
-   Proposal
    [#2006: Values, variables, and pointers](https://github.com/carbon-language/carbon-lang/pull/2006)
-   Proposal
    [#5434: `ref` parameters, arguments, returns and `val` returns](https://github.com/carbon-language/carbon-lang/pull/5434)
-   Proposal
    [#8110: Remove `bound`](https://github.com/carbon-language/carbon-lang/pull/8110)
