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
// Declare a local variable separately from initialization.
// Requires that `T` has a default value or an unformed state.
var v: T;
v = init;
```

When a type implements `Core.UnformedInit`, `Core.AssignWith(U)` always takes a
formed target with fixed signature `fn Op(ref self: Self, other: U);`, while
uniform assignment that works on both unformed and formed targets (such as for
`Core.Int(N)`, composites, assignable C++ types with a synthesized unformed
state, and custom `Core.UnformedNoop` types with custom assignment logic) is
expressed by implementing the safe interface `Core.AssignUnformedWith(U)` (which
takes `ref self: Core.MaybeUnformed(Self)`, leaves `self` initialized, and must
not let any mutable `Core.MaybeUnformed(Self)` pointer or reference derived from
`self` escape the call, enforced by the memory safety model's non-escaping
place-set rules alongside `[[init(^self)]]`; the evaluated
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration)
of `Self`, after stripping any leading `const`/`partial` qualifiers, must have a
concrete non-`Core.MaybeUnformed` root type -- rejecting a type parameter `?`,
associated type, or `Core.MaybeUnformed(...)` at its declaration, a restriction
that may be relaxed once `[[init(^self)]]` semantics and the interaction with
the `final` forwarding `Core.AssignWith` `impl` are specified). Non-`final`
blanket `impl`s in a `match_first` block in `Core` supply `T as
Core.AssignWith(U)` from `Core.AssignUnformedWith` (for exact `U` or `U:
Core.ImplicitAs(T)`; sound even when `self` is an untracked place such as `*p`
or a reference returned by indexing a formed container because `self` starts
formed, cannot escape as a mutable `Core.MaybeUnformed(Self)`, and is formed on
return; any specialized formed `Core.AssignWith(U)` must have equivalent
observable behavior on formed targets to whichever `Core.AssignUnformedWith`
`impl` applies). Two interfaces in `Core` --
`Core.AssignToUnformedWith(U)` and `Core.AssignDefaultOrUnformedWith(U)` (any
`impl` of either outside its `final match_first` block in `Core` is an error) --
dispatch initializing assignment to unformed, maybe-unformed, or
`Core.MaybeUnformed(T)` targets, and only to targets in the _uninitialized_ flow
state (used only when checking generics constrained only to
`Core.DefaultOrUnformed`), respectively. `Core.AssignWith` on
`Core.MaybeUnformed(T)` has no initialization safety effect, and
unformed-to-unformed assignment is not supported. In addition, a `final`
forwarding `impl` provides `Core.MaybeUnformed(T) as Core.AssignWith(U)`
whenever `T: Core.AssignToUnformedWith(U)`: under the `final impl` priority
rules
([#5337](/proposals/p005337-interface-extension-and-final-impl-update.md)), it
takes priority over overlapping non-`final` blanket `impl`s (without subsuming
them) and rejects subsumed concrete `impl`s, so generic `=` and concrete
`m = u;` never both compile and execute different implementations (while
keeping lookup acyclic and terminating because matching `Core.MaybeUnformed(T)`
strictly decreases the `Core.MaybeUnformed` base-type count and
`Core.MaybeUnformed(...)` never satisfies `Core.AssignToUnformedWith`).

Simple assignment `lhs = rhs;` (with `rhs: U`) resolves its witnesses statically
during type checking (a static `Core.MaybeUnformed(T)` target requires
`T as Core.AssignToUnformedWith(U)`; an untracked non-`MaybeUnformed` `T` target
such as `*p = rhs;` or a reference returned by indexing a formed container
resolves only `T as Core.AssignWith(U)`; and a statically tracked
non-`MaybeUnformed` `T` target resolves `T as Core.AssignWith(U)` and optionally
resolves `T as Core.AssignToUnformedWith(U)` when `T` statically satisfies
`Core.UnformedInit`, or `T as Core.AssignDefaultOrUnformedWith(U)` when `T`
statically satisfies `Core.DefaultOrUnformed` without statically satisfying
`Core.Default` or `Core.UnformedInit`, without error when absent -- both the
guard queries (`Core.Default`, `Core.UnformedInit`, `Core.DefaultOrUnformed`)
and the optional witness lookups poison later `impl`s in the same file on both
present and absent results under the
[`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations)),
evaluates `lhs`'s place and evaluates `rhs` before selecting and executing the
assignment, and uses two cases in flow-sensitive checking based on `lhs`'s
**post-`rhs`** flow state:

-   When `lhs` has static type `T` and is either untracked (and so always
    formed) or has post-`rhs` flow state _definitely initialized_: assignment
    calls `lhs.(T.impl(Core.AssignWith(U).Op))(rhs)`.
-   Otherwise -- when `lhs` has static type `T` and its post-`rhs` flow state is
    _definitely unformed_, _maybe unformed_, or _uninitialized_, or when `lhs`
    has static type `Core.MaybeUnformed(T)`:
    -   The right-hand side `rhs` is materialized before inspecting `lhs`, and
        assignment dispatches through the `T as Core.AssignToUnformedWith(U)`
        witness -- or, only when `lhs` is in the _uninitialized_ state (never
        _definitely unformed_ or _maybe unformed_, such as a moved-from place),
        through `T.impl(Core.AssignDefaultOrUnformedWith(U).Op)` (using
        `Core.AssignWith(U)` when concrete `T` selects `Core.Default` and
        `Core.AssignToUnformedWith(U)` otherwise):
        -   If `T` implements `Core.AssignUnformedWith(U)`, it calls
            `Core.AssignUnformedWith(U).Op` uniformly.
        -   Otherwise, if `T` implements `Core.AssignUnformed` and
            `U impls Core.ImplicitAs(T)`, it converts `rhs` to `T` and calls
            `Core.AssignUnformedWith(T).Op`.
        -   Otherwise, if `T` implements `Core.IsUnformed`, `Core.Destroy`,
            `Core.Copy`, and `Core.AssignWith(U)` and
            `U impls Core.ImplicitAs(T)` (including `U == T`), it tests
            `Core.IsUnformed`. When unformed, it materializes
            `new_val: T = rhs as T;`, re-checks `Core.IsUnformed` (destroying
            `lhs` if conversion initialized it through an alias), and
            initializes `lhs`'s storage from `new_val` (eliding the temporary
            and re-check only when `rhs` is already a non-overlapping
            initializing expression of `T` or a bitwise copy, never when
            user-defined `Core.ImplicitAs` or `Core.Copy.Op` runs). When formed,
            it calls `T.impl(Core.AssignWith(U).Op)`.
        -   Otherwise, if `T` implements `Core.UnformedNoop`, `Core.Destroy`,
            `Core.Copy`, and `Core.AssignWith(U)` and
            `U impls Core.ImplicitAs(T)`, it materializes
            `new_val: T = rhs as T;`, destroys `lhs` (a no-op when unformed),
            and initializes `lhs` from `new_val` (a type whose formed
            `Core.AssignWith(U)` is not observably equivalent to
            destroy-then-initialize from `rhs as T`, or a non-movable,
            non-copyable type, must implement `Core.AssignUnformedWith(U)`
            directly instead).
        -   Otherwise, the assignment is invalid.
    -   A successful assignment leaves a tracked target place _definitely
        initialized_. On a place whose post-`rhs` flow state is _definitely
        unformed_, skipping `Core.IsUnformed` or no-op destruction, or replacing
        a transitively synthesized `Core.AssignUnformedWith` call that performs
        only built-in, trivial, or bitwise member initialization (never a
        user-defined `Core.AssignUnformedWith`, a composite with a custom member
        `Core.AssignUnformedWith`, or a non-trivial C++ `operator=`), and
        directly initializing `lhs` from `rhs` (skipping temporary
        copy/destruction) is a permitted elision; it is unspecified whether this
        elision occurs. Constructing a returned object directly in `lhs`'s
        storage is permitted only when `lhs` is _definitely unformed_ and `rhs`
        cannot read or write any place overlapping `lhs` (not even read-only,
        such as reading a participating `StructT` field through a read-only
        `Core.MaybeUnformed(T)` reference or pointer); otherwise `rhs` must be
        materialized into a separate temporary first.

In generic code constrained to `T: Core.UnformedInit`, assigning to an unformed
or maybe-unformed target requires `T impls Core.AssignToUnformedWith(U)` (and,
only for places in the _uninitialized_ state in `T: Core.DefaultOrUnformed`
generics, requires `T impls Core.AssignDefaultOrUnformedWith(U)`). The
`Core.DefaultOrUnformed` `impl` selected for a concrete `T` determines the
variable's initial state for that instantiation (_definitely initialized_ when
`Core.Default` is selected, after which normal flow transitions still apply).

> **Future work:** Moving assignment and assignment of non-copyable types
> (including consuming `var` parameters, moving assignments such as `*p = ~x;`,
> and generalizing the `Core.Copy` constraint in the `Core.IsUnformed` and
> `Core.UnformedNoop` fallback `impl`s to `Core.Move` or `Core.Copy`) and
> unformed-to-unformed assignment will be specified alongside move semantics;
> see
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
// definitely initialized (using placeholder safety effect syntax). `Op` must
// not let any mutable `MaybeUnformed(Self)` pointer or reference derived from
// `self` escape the call (enforced by the memory safety model's non-escaping
// place-set rules alongside `[[init(^self)]]`). After stripping any leading
// `const`/`partial` qualifiers, the evaluated type structure of `Self` must
// have a concrete non-`MaybeUnformed` root type (a type parameter, associated
// type, or `MaybeUnformed(...)` is rejected at its declaration).
interface AssignUnformedWith(U: type) {
  require impls UnformedInit;
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}
constraint AssignUnformed { extend require impls AssignUnformedWith(Self); }

// Non-`final` blanket `impl`s supplying `T as AssignWith(U)` from
// `AssignUnformedWith`.
match_first {
  impl forall [U: type, T: AssignUnformedWith(U)] T as AssignWith(U) {
    fn Op(ref self: Self, other: U) {
      // `self` may be untracked (such as `*p` or a reference returned by
      // indexing a formed container), so the conversion uses `unsafe as`. Sound
      // because `self` starts formed, `AssignUnformedWith.Op` cannot let a
      // mutable `MaybeUnformed(Self)` derived from `self` escape, and
      // `[[init(^self)]]` leaves `self` formed on return.
      (self unsafe as MaybeUnformed(Self))
          .(Self.impl(AssignUnformedWith(U).Op))(other);
    }
  }

  impl forall [T: AssignUnformed, U: ImplicitAs(T)] T as AssignWith(U) {
    fn Op(ref self: Self, other: U) {
      (self unsafe as MaybeUnformed(Self))
          .(Self.impl(AssignUnformedWith(Self).Op))(other as Self);
    }
  }
}

// Assigns a `U` to an unformed or maybe-unformed `Self` (or a place of static
// type `MaybeUnformed(Self)`). It is an error to implement this interface
// outside the `final match_first` block below.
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

  impl forall [U: type, T: IsUnformed & Destroy & Copy & AssignWith(U)
               where U impls ImplicitAs(.Self)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      if (self.(T.impl(IsUnformed.Op))()) {
        // Materialize `new_val: T = other as T;`, re-check
        // `if (not self.(T.impl(IsUnformed.Op))()) { destroy(self); }`, and
        // initialize `self`'s storage from `new_val` (eliding the temporary
        // and re-check only when `other` is already a non-overlapping
        // initializing expression of `T` or a bitwise copy, never when
        // user-defined `ImplicitAs` or `Copy.Op` runs).
        ...
      } else {
        (self unsafe as T).(T.impl(AssignWith(U).Op))(other);
      }
    }
  }

  impl forall [U: type, T: UnformedNoop & Destroy & Copy & AssignWith(U)
               where U impls ImplicitAs(.Self)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      // Materialize `new_val: T = other as T;`, destroy `self` (a no-op when
      // unformed), and initialize `self`'s storage from `new_val`.
      ...
    }
  }
}

// Makes generic `AssignWith` on `MaybeUnformed(T)` match concrete `m = u;`
// whenever `T` implements `AssignToUnformedWith(U)` (as a `final impl`, takes
// priority over overlapping non-`final` blanket `impl`s and rejects subsumed
// concrete `impl`s, without giving `AssignWith.Op` an `[[init(^self)]]`
// effect).
final impl forall [U: type, T: AssignToUnformedWith(U)]
    MaybeUnformed(T) as AssignWith(U) {
  fn Op(ref self: MaybeUnformed(T), other: U) {
    self.(T.impl(AssignToUnformedWith(U).Op))(other);
  }
}

// Assigns a `U` only to a place in the _uninitialized_ state in generics
// constrained only to `DefaultOrUnformed` (never to a _definitely unformed_ or
// _maybe unformed_ place). It is an error to implement this interface outside
// the `final match_first` block below.
interface AssignDefaultOrUnformedWith(U: type) {
  require impls DefaultOrUnformed & AssignWith(U);
  fn Op(ref self: Self.impl(DefaultOrUnformed.ResultT), other: U)
      [[init(^self)]];
}

final match_first {
  impl forall [U: type, T: Default & Destroy & AssignWith(U)]
      T as AssignDefaultOrUnformedWith(U) {
    fn Op(ref self: T, other: U) [[init(^self)]] {
      self.(T.impl(AssignWith(U).Op))(other);
    }
  }

  impl forall [U: type, T: AssignToUnformedWith(U) & Destroy]
      T as AssignDefaultOrUnformedWith(U) {
    // In a `final match_first` block, `T.impl(DefaultOrUnformed.ResultT)`
    // remains symbolic here because this `impl` overlaps the higher-priority
    // `Default` `impl`; whenever this `impl` is selected, `T` does not
    // implement `Default` (since `AssignToUnformedWith(U)` requires
    // `AssignWith(U)` and this `impl` requires `Destroy`), so `ResultT` is
    // `MaybeUnformed(T)`.
    fn Op(ref self: T.impl(DefaultOrUnformed.ResultT), other: U)
        [[init(^self)]] {
      (&self unsafe as MaybeUnformed(T)*)
          ->(T.impl(AssignToUnformedWith(U).Op))(other);
    }
  }
}
```

Given `var x: T` and `y: U`, after evaluating `x`'s place and `y`:

-   When `x` has static type `T` and its post-`y` flow state is _definitely
    initialized_, the statement `x = y;` is rewritten to
    `x.(T.impl(Core.AssignWith(U).Op))(y);`.
-   When `x`'s post-`y` flow state is _definitely unformed_ or _maybe unformed_
    (or `x` has static type `Core.MaybeUnformed(T)`), `x = y;` dispatches
    through `T as Core.AssignToUnformedWith(U)`; only when `x`'s post-`y` flow
    state is _uninitialized_, it dispatches through
    `T.impl(Core.AssignDefaultOrUnformedWith(U).Op)`, as described in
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
// Decrement `--`.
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
