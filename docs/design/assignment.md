# Assignment

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Syntax](#syntax)
-   [Simple assignment semantics](#simple-assignment-semantics)
-   [Compound assignment semantics](#compound-assignment-semantics)
-   [Built-in types](#built-in-types)
-   [Tuples, structs, choice types, and data classes](#tuples-structs-choice-types-and-data-classes)
-   [Extensibility](#extensibility)
    -   [Simple assignment](#simple-assignment)
    -   [Arithmetic](#arithmetic)
    -   [Bitwise and bit-shift](#bitwise-and-bit-shift)
    -   [Defaults](#defaults)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Values can be assigned to variables using the `=` operator:

```
var a: i32 = 5;
a = 6;
```

For each binary [arithmetic](expressions/arithmetic.md) or
[bitwise](expressions/bitwise.md) operator `$`, a corresponding compound
assignment `$=` is provided that performs the operation in-place:

```
// Same as `a = a + 1;`
a += 1;
// Same as `a = a << 3;`
a <<= 3;
```

In addition, increment and decrement operators are provided:

```
// Same as `a = a + 1;`
++a;
// Same as `a = a - 1;`
--a;
```

These simple assignment, compound assignment, increment, and decrement operators
can only be used as complete statements, not as subexpressions of other
operators, even when parenthesized:

```
var n: i32;
// Error, assignment is not permitted as a subexpression.
if (F() and (n = GetValue()) > 5) {
}
```

User-defined types can define the meaning of these operations by
[implementing an interface](#extensibility) provided as part of the Carbon
standard library.

## Syntax

The operands of these operators can be any [expression](expressions/README.md).
However, the first operand must be modifiable because it is passed to a
`(ref self: Self)` parameter, which disallows most expression forms other than:

-   The name of a `var` binding.
-   A dereference of a pointer.
-   Array indexing that produces a modifiable result.
-   Member access naming a field, where the object is one of these expressions.

## Simple assignment semantics

A simple assignment statement to an unformed variable is intended to mirror the
semantics of initialization. When `T` does not implement `Core.Default` (so that
`var v: T;` leaves `v` in an
[unformed state](/docs/design/values.md#unformed-state)), the following two code
snippets are intended to have the same meaning when they are both valid and
assignment is equivalent to initialization:

```
// Declare and initialize.
var v: T = init;
```

```
// Declare separately from initialization.
// Requires that `T` has a default value or an unformed state.
var v: T;
v = init;
```

When a type implements `Core.UnformedInit`, `Core.AssignWith(U)` always takes a
formed target with fixed signature `fn Op(ref self: Self, other: U);`, while
uniform assignment that works on both unformed and formed targets (such as for
`Int(N)`, composites, assignable C++ types with a synthesized unformed state,
and custom `Core.UnformedNoop` types with custom assignment logic) is expressed
by implementing safe `Core.AssignUnformedWith(U)` (which takes
`ref self: Core.MaybeUnformed(Self)` and leaves `self` initialized; an `impl`
whose `Self` is or can be instantiated to `Core.MaybeUnformed(...)` is rejected
at its declaration).
Non-`final` `match_first` blankets in `Core` supply `T as Core.AssignWith(U)`
from `Core.AssignUnformedWith` (for exact `U` or `U: Core.ImplicitAs(T)`; any
specialized formed `Core.AssignWith(U)` must have equivalent observable behavior
on formed targets to whichever `Core.AssignUnformedWith` path applies). Two
compiler-sealed interfaces in `Core` -- `Core.AssignToUnformedWith(U)` and
`Core.AssignDefaultOrUnformedWith(U)` -- dispatch initializing assignment to
unformed, maybe-unformed, or `Core.MaybeUnformed(T)` targets (leaving
`Core.AssignWith` on `Core.MaybeUnformed(T)` with no special role, and omitting
unformed-to-unformed assignment).

Simple assignment `lhs = rhs;` (with `rhs: U`) resolves its witnesses statically
during type checking and uses two cases in flow-sensitive checking:

-   When `lhs` has static type `T` and is _definitely initialized_: assignment
    calls `lhs.(T.impl(Core.AssignWith(U).Op))(rhs)`.
-   Otherwise -- when `lhs` has static type `T` and is _definitely unformed_,
    _maybe unformed_, or static-only _uninitialized_, or when `lhs` has static
    type `Core.MaybeUnformed(T)`:
    -   The right-hand side `rhs` is evaluated and materialized strictly before
        inspecting `lhs`, and assignment dispatches through the compiler-sealed
        `T as Core.AssignToUnformedWith(U)` witness (or, when `lhs` is in the
        static-only _uninitialized_ state, executes per specific through
        `Core.AssignDefaultOrUnformedWith(U)`, using `Core.AssignWith(U)` when
        concrete `T` selects `Core.Default` and `Core.AssignToUnformedWith(U)`
        otherwise):
        -   If `T` implements `Core.AssignUnformedWith(U)`, it calls
            `Core.AssignUnformedWith(U).Op` uniformly.
        -   Otherwise, if `T` implements `Core.AssignUnformed` and
            `U impls Core.ImplicitAs(T)`, it converts `rhs` to `T` and calls
            `Core.AssignUnformedWith(T).Op`.
        -   Otherwise, if `T` implements `Core.IsUnformed` and
            `Core.AssignWith(U)` and `U impls Core.ImplicitAs(T)` (including
            `U == T` when `T: Core.Copy`), it tests `Core.IsUnformed` and
            directly initializes `lhs` from `rhs as T` when unformed, calling
            `T.impl(Core.AssignWith(U).Op)` otherwise.
        -   Otherwise, if `T` implements `Core.UnformedNoop` and
            `Core.AssignWith(U)` and `U impls Core.ImplicitAs(T)`, it destroys
            `lhs` (a no-op when unformed) and initializes `lhs` from the
            materialized `rhs as T` (a type whose formed `Core.AssignWith(U)` is
            not observably equivalent to destroy-then-initialize from `rhs as T`
            must implement `Core.AssignUnformedWith(U)` instead).
        -   Otherwise, the assignment is invalid.
    -   A successful assignment leaves a tracked target place _definitely
        initialized_. On a concrete place that is _definitely unformed_ (and did
        not select `Core.Default` through `Core.DefaultOrUnformed`), skipping
        `Core.IsUnformed` or no-op destruction, or replacing a
        compiler-synthesized `Core.AssignUnformedWith` call (not a user-defined
        one), and directly initializing `lhs` from `rhs` (skipping temporary
        copy/destruction or constructing a returned object in place) is a
        permitted elision; it is unspecified whether this elision occurs.

In generic code constrained to `T: Core.UnformedInit`, assigning to an unformed
or maybe-unformed target requires `T impls Core.AssignToUnformedWith(U)` (and
for `T: Core.DefaultOrUnformed`, requires
`T impls Core.AssignDefaultOrUnformedWith(U)`). Concrete `T`'s selected
`Core.DefaultOrUnformed` arm determines the variable's initial run-time flow
state (_definitely initialized_ when `Core.Default` is selected, after which
normal flow transitions still apply).

> **Future work:** Move-only assignment (including consuming `var` parameters
> and moving assignments such as `*p = ~x;`) and unformed-to-unformed assignment
> will be specified alongside move semantics; see
> [#7640: Reworking unformed state](/proposals/p007640-reworking-unformed-state.md#assignment-and-destruction).

For example, when direct initialization applies, a returned variable can be
constructed directly in the target variable's storage:

```
class C { ... }
fn F() -> C {
  returned var c: C = {...};
  // `&c` here is `&x` for the first call to `F()`.
  // `&c` here can be `&y` for the second call  to `F()`.
  return var;
}
fn G() {
  var x: C = F();
  var y: C;
  y = F();
}
```

## Compound assignment semantics

The syntax `a $= b;` is intended to be syntactic sugar for `a = a $ b;`, except
as follows:

-   A type might be able to provide a more efficient implementation for the
    compound assignment form than for the uncombined form.
-   A type might not be able to, or might not want to, provide the uncombined
    form at all, for example because creating a new instance requires additional
    resources that might not be available, such as a context object or an
    allocator.

The syntactic sugar is implemented by a [default implementation](#defaults) of
`$=` in terms of `$` and `=`.

In contrast, `++a;` and `--a;` are not simply syntactic sugar for `a = a + 1;`
and `a = a - 1;`. Instead, we interpret these operators as meaning "move to the
next value" and "move to the previous value". These operations may be available
and meaningful in cases where adding an integer is not a desirable operation,
such as for an iterator into a linked list, and may not be available in cases
where adding an integer is meaningful, such as for a type representing a
rational number.

## Built-in types

Integers and floating-point types, `bool`, and pointer types support simple
assignment with `=`. The right-hand operand is implicitly converted to the type
of the left-hand operand, and the converted value replaces the value of that
operand.

Compound assignment `$=` for integer and floating point types is
[provided automatically](#defaults) for each supported operator `$`.

For integer types, `++n;` and `--n;` behave the same as `n += 1;` and `n -= 1;`
respectively. For floating-point types, these operators are not provided.

## Tuples, structs, choice types, and data classes

_TODO_: Describe the rules for assignment in these cases.

See leads issue
[#686: Operation order in struct/class assignment/initialization](https://github.com/carbon-language/carbon-lang/issues/686)

## Extensibility

Assignment operators can be provided for user-defined types by implementing the
following families of interfaces. Implementations of these interfaces are
provided for built-in types as necessary to give the semantics described above.

### Simple assignment

```carbon
package Core;

// Simple `=` for formed targets.
interface AssignWith(U: type) {
  fn Op(ref self: Self, other: U);
}
constraint Assign { extend require impls AssignWith(Self); }

// Uniform `=` valid for both unformed and formed targets, leaving `self`
// definitely initialized (using placeholder effect syntax). An `impl` whose
// `Self` is or can be instantiated to `Core.MaybeUnformed(...)` is rejected at
// its declaration.
interface AssignUnformedWith(U: type) {
  require impls UnformedInit;
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}
constraint AssignUnformed { extend require impls AssignUnformedWith(Self); }

// One-way non-`final` blankets supplying `T as AssignWith(U)` from
// `AssignUnformedWith`.
match_first {
  impl forall [U: type, T: AssignUnformedWith(U)] T as AssignWith(U) {
    fn Op(ref self: Self, other: U) {
      (self as MaybeUnformed(Self))
          .(Self.impl(AssignUnformedWith(U).Op))(other);
    }
  }

  impl forall [T: AssignUnformed, U: ImplicitAs(T)] T as AssignWith(U) {
    fn Op(ref self: Self, other: U) {
      (self as MaybeUnformed(Self))
          .(Self.impl(AssignUnformedWith(Self).Op))(other as Self);
    }
  }
}

// Compiler-sealed interface (no implementations outside the `final match_first`
// block below) for assigning a `U` to an unformed or maybe-unformed `Self` (or
// a place of static type `Core.MaybeUnformed(Self)`).
interface AssignToUnformedWith(U: type) {
  require impls UnformedInit & AssignWith(U);
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}

final match_first {
  impl forall [U: type, T: AssignUnformedWith(U)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      self.(T.impl(AssignUnformedWith(U).Op))(other);
    }
  }

  impl forall [T: AssignUnformed, U: ImplicitAs(T)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      self.(T.impl(AssignUnformedWith(T).Op))(other as T);
    }
  }

  impl forall [U: type, T: IsUnformed & AssignWith(U)
               where U impls ImplicitAs(.Self)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      if (self.(T.impl(IsUnformed.Op))()) {
        // Directly initialize `self`'s storage from `other as T`.
        ...
      } else {
        (self unsafe as T).(T.impl(AssignWith(U).Op))(other);
      }
    }
  }

  impl forall [U: type, T: UnformedNoop & AssignWith(U)
               where U impls ImplicitAs(.Self)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      // Materialize `new_val: T = other as T;`, destroy `self` (a no-op when
      // unformed), and initialize `self`'s storage from `new_val`.
      ...
    }
  }
}

// Compiler-sealed interface (no implementations outside the `final match_first`
// block below) for assigning a `U` to an uninitialized `var x: T;` in generics
// constrained only to `Core.DefaultOrUnformed`.
interface AssignDefaultOrUnformedWith(U: type) {
  require impls DefaultOrUnformed & AssignWith(U);
}

final match_first {
  impl forall [U: type, T: Default & AssignWith(U)]
      T as AssignDefaultOrUnformedWith(U) {}

  impl forall [U: type, T: AssignToUnformedWith(U)]
      T as AssignDefaultOrUnformedWith(U) {}
}
```

Given `var x: T` and `y: U`:

-   When `x` has static type `T` and is _definitely initialized_, the statement
    `x = y;` is rewritten to `x.(T.impl(Core.AssignWith(U).Op))(y);`.
-   When `x` is _definitely unformed_, _maybe unformed_, or static-only
    _uninitialized_ (or has static type `Core.MaybeUnformed(T)`), `x = y;`
    dispatches through the compiler-sealed `T as Core.AssignToUnformedWith(U)`
    (or `T as Core.AssignDefaultOrUnformedWith(U)` in `Core.DefaultOrUnformed`
    generics) as described in
    [Simple assignment semantics](#simple-assignment-semantics).

### Arithmetic

```
// Compound `+=`.
interface AddAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint AddAssign { extend AddAssignWith(Self); }
```

```
// Compound `-=`.
interface SubAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint SubAssign { extend SubAssignWith(Self); }
```

```
// Compound `*=`.
interface MulAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint MulAssign { extend MulAssignWith(Self); }
```

```
// Compound `/=`.
interface DivAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint DivAssign { extend DivAssignWith(Self); }
```

```
// Compound `%=`.
interface ModAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint ModAssign { extend ModAssignWith(Self); }
```

```
// Increment `++`.
interface Inc { fn Op(ref self); }
// Decrement `++`.
interface Dec { fn Op(ref self); }
```

Given `var x: T` and `y: U`:

-   The statement `x += y;` is rewritten to `x.(AddAssignWith(U).Op)(y);`.
-   The statement `x -= y;` is rewritten to `x.(SubAssignWith(U).Op)(y);`.
-   The statement `x *= y;` is rewritten to `x.(MulAssignWith(U).Op)(y);`.
-   The statement `x /= y;` is rewritten to `x.(DivAssignWith(U).Op)(y);`.
-   The statement `x %= y;` is rewritten to `x.(ModAssignWith(U).Op)(y);`.
-   The statement `++x;` is rewritten to `x.(Inc.Op)();`.
-   The statement `--x;` is rewritten to `x.(Dec.Op)();`.

### Bitwise and bit-shift

```
// Compound `&=`.
interface BitAndAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint BitAndAssign { extend BitAndAssignWith(Self); }
```

```
// Compound `|=`.
interface BitOrAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint BitOrAssign { extend BitOrAssignWith(Self); }
```

```
// Compound `^=`.
interface BitXorAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint BitXorAssign { extend BitXorAssignWith(Self); }
```

```
// Compound `<<=`.
interface LeftShiftAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint LeftShiftAssign { extend LeftShiftAssignWith(Self); }
```

```
// Compound `>>=`.
interface RightShiftAssignWith(U: type) {
  fn Op(ref self, other: U);
}
constraint RightShiftAssign { extend RightShiftAssignWith(Self); }
```

Given `var x: T` and `y: U`:

-   The statement `x &= y;` is rewritten to `x.(BitAndAssignWith(U).Op)(y);`.
-   The statement `x |= y;` is rewritten to `x.(BitOrAssignWith(U).Op)(y);`.
-   The statement `x ^= y;` is rewritten to `x.(BitXorAssignWith(U).Op)(y);`.
-   The statement `x <<= y;` is rewritten to
    `x.(LeftShiftAssignWith(U).Op)(y);`.
-   The statement `x >>= y;` is rewritten to
    `x.(RightShiftAssignWith(U).Op)(y)`;.

Implementations of these interfaces are provided for built-in types as necessary
to give the semantics described above.

### Defaults

When a type provides both an assignment and a binary operator `$`, so that
`a = a $ b;` is valid, Carbon provides a default `$=` implementation so that
`a $= b;` is valid and has the same meaning as `a = a $ b;`.

This defaulting is accomplished by a parameterized implementation of
`OpAssignWith(U)` defined in terms of `AssignWith` and `OpWith`:

```
impl forall [U: type, T: OpWith(U) where .Self impls AssignWith(.Self.Result)]
    T as OpAssignWith(U) {
  fn Op(ref self, other: U) {
    // Here, `$` is the operator described by `OpWith`.
    *self = *self $ other;
  }
}
```

If a more efficient form of compound assignment is possible for a type, a more
specific `impl` can be provided:

```
impl like MyString as AddWith(like MyString) {
  // Allocate new memory and perform addition.
}

impl MyString as AddAssignWith(like MyString) {
  // Reuse existing storage where possible.
}
```

## Alternatives considered

-   [Allow assignment as a subexpression](/proposals/p002511-assignment-statements.md#allow-assignment-as-a-subexpression)
-   [Allow chained assignment](/proposals/p002511-assignment-statements.md#allow-chained-assignment)
-   [Do not provide increment and decrement](/proposals/p002511-assignment-statements.md#do-not-provide-increment-and-decrement)
-   [Treat increment as syntactic sugar for adding `1`](/proposals/p002511-assignment-statements.md#treat-increment-as-syntactic-sugar-for-adding-1)
-   [Define `$` in terms of `$=`](/proposals/p002511-assignment-statements.md#define--in-terms-of-)
-   [Do not allow overloading the behavior of `=`](/proposals/p002511-assignment-statements.md#do-not-allow-overloading-the-behavior-of-)
-   [Treat the left hand side of `=` as a pattern](/proposals/p002511-assignment-statements.md#treat-the-left-hand-side-of--as-a-pattern)
-   [Different names for interfaces](/proposals/p002511-assignment-statements.md#different-names-for-interfaces)
-   [Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`](/proposals/p007640-reworking-unformed-state.md#opting-into-coremaybeunformedself-on-coreassignwith)
-   [Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`](/proposals/p007640-reworking-unformed-state.md#implementing-coreassignwith-on-coremaybeunformedt)

## References

-   Leads issue
    [#451: Do we want variable-arity operators?](https://github.com/carbon-language/carbon-lang/issues/451)
-   Proposal
    [#257: Initialization of memory and variables](https://github.com/carbon-language/carbon-lang/pull/257)
-   Proposal
    [#1083: Arithmetic](https://github.com/carbon-language/carbon-lang/pull/1083)
-   Proposal
    [#1178: Rework operator interfaces](https://github.com/carbon-language/carbon-lang/pull/1178)
-   Proposal
    [#1191: Bitwise and shift operators](https://github.com/carbon-language/carbon-lang/pull/1191)
-   Proposal
    [#2511: Assignment statements](https://github.com/carbon-language/carbon-lang/pull/2511)
-   Proposal
    [#7640: Reworking unformed state](https://github.com/carbon-language/carbon-lang/pull/7640)
