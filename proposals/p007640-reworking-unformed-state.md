# Reworking unformed state

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/7640)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Goals and use cases](#goals-and-use-cases)
-   [Proposal](#proposal)
    -   [Unsafe conversions](#unsafe-conversions)
    -   [Unsafe adapters](#unsafe-adapters)
    -   [Unsafe interfaces and implementations](#unsafe-interfaces-and-implementations)
    -   [`Core.MaybeUnformed(T)`](#coremaybeunformedt)
    -   [Initializing a variable with no initializer](#initializing-a-variable-with-no-initializer)
    -   [Declaring an unformed state for a type](#declaring-an-unformed-state-for-a-type)
    -   [Detecting the unformed state](#detecting-the-unformed-state)
    -   [Assignment and destruction](#assignment-and-destruction)
    -   [Hardening the unformed state](#hardening-the-unformed-state)
    -   [Flow-sensitive restrictions on objects that might be unformed](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
    -   [Putting all this together for our use cases](#putting-all-this-together-for-our-use-cases)
-   [C++ interop](#c-interop)
    -   [C++ types and unformed state](#c-types-and-unformed-state)
        -   [C++ standard library types](#c-standard-library-types)
    -   [Passing unformed objects into C++ code](#passing-unformed-objects-into-c-code)
-   [Further details](#further-details)
    -   [Expected standard type behavior](#expected-standard-type-behavior)
    -   [Class types with a vtable](#class-types-with-a-vtable)
    -   [Comparison to `MaybeUninit` from Rust](#comparison-to-maybeuninit-from-rust)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Keeping `UnformedInit` as a marker interface](#keeping-unformedinit-as-a-marker-interface)
    -   [Requiring the first `ref` call to initialize](#requiring-the-first-ref-call-to-initialize)
    -   [Making the unformed state a property of the type](#making-the-unformed-state-a-property-of-the-type)
    -   [Bit-mask based unformed state](#bit-mask-based-unformed-state)
    -   [Conversion oriented API design](#conversion-oriented-api-design)
    -   [Switching to one of the simpler alternatives discussed in #257](#switching-to-one-of-the-simpler-alternatives-discussed-in-257)
    -   [Folding the hardened value into `UnformedInvalid` and `UnformedNoop`](#folding-the-hardened-value-into-unformedinvalid-and-unformednoop)
    -   [Deriving the hardened value from the build configuration](#deriving-the-hardened-value-from-the-build-configuration)
    -   [Using `private adapt` instead of `unsafe adapt`](#using-private-adapt-instead-of-unsafe-adapt)
    -   [Defining `Core.MaybeUnformed(T)` for all types](#defining-coremaybeunformedt-for-all-types)
    -   [Making `Core.MaybeUnformed(T)` idempotent](#making-coremaybeunformedt-idempotent)
    -   [Spelling `MaybeUnformed` as a keyword qualifier](#spelling-maybeunformed-as-a-keyword-qualifier)
    -   [Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`](#opting-into-coremaybeunformedself-on-coreassignwith)
    -   [Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`](#implementing-coreassignwith-on-coremaybeunformedt)
    -   [Synthesizing `Core.IsUnformed` with `match_first` blanket `impl`s on `Core.Eq`](#synthesizing-coreisunformed-with-match_first-blanket-impls-on-coreeq)
    -   [Forwarding `Core.IsUnformed` through `Core.MaybeUnformed(T)`](#forwarding-coreisunformed-through-coremaybeunformedt)
    -   [Implicit run-time `Core.IsUnformed` checks in strict Carbon](#implicit-run-time-coreisunformed-checks-in-strict-carbon)
    -   [Spelling unsafe conversions as `unsafe_as`](#spelling-unsafe-conversions-as-unsafe_as)
    -   [Placing the `unsafe` declaration modifier earlier](#placing-the-unsafe-declaration-modifier-earlier)

<!-- tocstop -->

## Abstract

Introduce a formal model for how unformed state is defined and checked for
types. This includes:

-   Defining `unsafe as` and `Core.UnsafeAs` for unsafe conversions between
    types.
-   Adding `unsafe adapt` for adapters where converting to or from the adapted
    type is unsafe, along with `extend impl` (and `extend unsafe impl`) within
    an `impl` so an adapter can expose safe conversions in specific directions
    or under specific conditions.
-   Adding `unsafe interface` and `unsafe impl` for interfaces whose
    implementations must uphold unchecked safety invariants.
-   Defining `Core.MaybeUnformed(T)` for types `T` with an unformed state, the
    type of an object that might be unformed, and restricting its API to
    read-only access to the fields initialized in the unformed state and member
    functions that take `Core.MaybeUnformed(Self)`.
-   Defining the semantics of a local `var` declaration with no initializer
    using `Core.DefaultOrUnformed` (requiring `Core.Default`, an explicit
    initializer, or an explicit `Core.MaybeUnformed(T)` type for non-local
    variables).
-   Defining the members of `Core.UnformedInit` (including provisional rules for
    `private` interface members) and adding `Core.UnformedInvalid`,
    `Core.UnformedNoop`, `Core.IsUnformed`, `Core.UnformedHardenInit`, and
    `Core.UnformedHarden` as unsafe interfaces.
-   Rules for assignment (introducing `Core.AssignUnformedWith` for uniform
    unformed/formed assignment alongside `Core.AssignToUnformedWith` and
    `Core.AssignDefaultOrUnformedWith`), destruction, and hardening of objects
    that might be unformed.
-   Flow-sensitive rules for tracking when maybe-unformed objects become
    initialized, integrated with Carbon's memory safety model.
-   Rules for synthesizing an unformed state for C++ types, and for calling C++
    APIs that initialize an output parameter.

This proposal also updates the design documentation and incorporates the
decisions from leads issues
[#5930](https://github.com/carbon-language/carbon-lang/issues/5930),
[#6161](https://github.com/carbon-language/carbon-lang/issues/6161), and
[#6739](https://github.com/carbon-language/carbon-lang/issues/6739). An earlier
version of this proposal was reviewed in
[#5913](https://github.com/carbon-language/carbon-lang/pull/5913).

## Problem

Carbon is trying to bring a rigorous model to handle complex initialization
scenarios from C++ in a way that maximizes reliability (through bug-detection),
soundness, efficiency, and ergonomics.

Our initial design is detailed in
[proposal \#257: "Initialization of memory and variables"](/proposals/p000257-initialization-of-memory-and-variables.md).
While that direction remains promising, the specific mechanics suggested there
are incomplete and/or don't seem to achieve the desired result. For example,
that proposal suggests that objects in an unformed state can only be _assigned_
or _destroyed_, and any other operation is invalid. But that leads to a problem:
how does one _implement_ either the assignment or destructor in a way that
doesn't perform an invalid operation? Any access to a field would be just such
an invalid operation, but accessing a field seems like a necessity in this
model. Similarly, how does one establish an unformed state for a new object?
Whatever operation is used seems like it would inherently violate the
constraints trying to be enforced, even returning an object in unformed state is
declared an error in
[#257](/proposals/p000257-initialization-of-memory-and-variables.md).

In the current prelude, `Core.UnformedInit` is an empty marker interface:
implementing it indicates that a type supports an unformed state, and the
toolchain leaves variables of that type with no initializer uninitialized. This
has several limitations:

-   A type with an invalid representation (such as a null pointer for `T*`)
    cannot specify that representation as its unformed state or expose a query
    for it. For example, `Optional(T*)` in `core/prelude/types/optional.carbon`
    uses dedicated builtins to create and test for a null pointer and uses
    `unsafe as` for every value access.
-   A type with a non-trivial destructor cannot specify which of its fields are
    initialized in the unformed state, or have the language skip destruction
    when the object is unformed.
-   Member functions cannot declare that they accept a maybe-unformed `self`
    parameter, leaving `Core.MaybeUnformed(T)` with no safe operations.
-   Composite types do not automatically derive an unformed state from their
    members, requiring boilerplate `impl as Core.UnformedInit {}` declarations
    across the prelude and `examples/` to support uninitialized locals and
    `returned var` declarations.

The design documentation also does not yet cover unformed state in detail,
`Core.MaybeUnformed(T)`, `unsafe as` (leads issue
[#5930](https://github.com/carbon-language/carbon-lang/issues/5930)), or the
interaction between `Core.Default` and `Core.UnformedInit` for variables
declared without an initializer (leads issue
[#6739](https://github.com/carbon-language/carbon-lang/issues/6739)), a gap
tracked by [#1993](https://github.com/carbon-language/carbon-lang/issues/1993).

## Background

-   [Proposal \#257: "Initialization of memory and variables"](/proposals/p000257-initialization-of-memory-and-variables.md)
    and its
    [Background](/proposals/p000257-initialization-of-memory-and-variables.md#background)
    section
-   Rust's
    [`MaybeUninit`](https://doc.rust-lang.org/std/mem/union.MaybeUninit.html)
-   Carbon's [safety design](/docs/design/safety/README.md), including
    [initialization safety](/docs/design/safety/terminology.md#initialization-safety),
    [strict and permissive Carbon](/docs/design/safety/README.md#safety-modes),
    and [build modes](/docs/design/safety/README.md#build-modes)
-   Prior review and discussion on pull request
    [#5913](https://github.com/carbon-language/carbon-lang/pull/5913)
-   Leads issues
    [#5930](https://github.com/carbon-language/carbon-lang/issues/5930),
    [#6161](https://github.com/carbon-language/carbon-lang/issues/6161), and
    [#6739](https://github.com/carbon-language/carbon-lang/issues/6739)

## Goals and use cases

The goal of _unformed state_ is to provide for better balance between safety and
ergonomics prior to initialization and (once we add move semantics to Carbon)
after moves. For example, consider this motivating example control flow:

```carbon
var x: SomeType;

for (item: auto in SomeLoopKnownNonEmpty()) {
  x = MakeSomeValue(...);
  ...
}

UseSomeValue(x);
```

Where we assign to a variable inside the loop, and it is beneficial to leave it
unformed until that point as we have no meaningful value prior and we always
enter the loop. Rather than needing a separate operation for the first iteration
compared to all subsequent ones, or needing to manufacture a meaningless value,
unformed state lets us assign in all iterations uniformly. After the loop, using
the now fully formed value `x` is accepted at compile time when control flow is
statically known to initialize `x` on every path. When the compiler cannot prove
the loop runs at least once (as above, leaving `x` _maybe unformed_), strict
Carbon rejects a bare `UseSomeValue(x)` and requires an explicit
`unsafe as SomeType` -- with future work to support a safe, explicit fail-stop
assertion querying `Core.IsUnformed` that updates `x`'s flow state to
initialized when `SomeType` has a detectable invalid unformed state -- while
permissive Carbon allows `UseSomeValue(x)` without `unsafe as`, guarding it with
an implicit local fail-stop check when `SomeType` statically implements
`Core.IsUnformed` and otherwise relying on initialization hardening.

The idea is to leverage either of two flexibilities that frequently are
available in the design of a type, and expose those to the language so that it
can automatically synthesize the necessary behavior for this pattern.

Specifically:

-   Types which have a detectable invalid state (such as null for a non-null
    pointer)
-   Types for which there are states that make the destructor a no-op

For types that _do_ support unformed state, they may do so in three broad
categories based on the specific combination of the above properties they have:

-   **Invalid state with trivial destruction**: Types where there is an invalid
    state that can be used as the unformed state, and it can _optionally_ be
    queried, while the destructor is a no-op without checking for that state.
-   **Invalid state with checked destruction**: Types where there is an invalid
    state that can be used as the unformed state, and destruction must _check_
    for that invalid state and skip meaningful logic to remain correct for
    objects in that state.
-   **Valid no-op state**: Types that have a valid state with a no-op destructor
    that they reuse when unformed. These cannot support querying whether they
    are unformed.

These different categories also result in tradeoffs in the capabilities and
implementation approach for unformed state. Types may be able to support more
than one of these strategies, and will have to select which one they use based
on which tradeoffs are right for that specific type.

Types may alternatively _not_ have unformed state, either by necessity or
choice. Types with neither of the above properties are the simple case as they
_cannot support unformed state_. Other types may choose to not support an
unformed state even when they are capable, as that may result in a better API
design despite the ergonomic tradeoffs in the absence of an unformed state.

We will illustrate the design of unformed state with examples in each of the
three categories that support unformed state. We will also use multiple examples
within a category to surface interesting choices about how to approach unformed
state in that category.

Our examples for the _invalid state with trivial destruction_ category are two
important primitive types: a non-owning pointer `T*` and `bool`. For the
non-owning pointer `T*`, Carbon expects the null value to be invalid. And for
`bool` objects, we expect to have an entire byte of state, and so have a great
deal of flexibility as only two states are valid.

For the _invalid state with checked destruction_ category, the canonical example
is an owning pointer type similar to C++'s `std::unique_ptr`:

```carbon
// Original type, prior to adding support for unformed state.
class Box(T: type) {
  var ptr: T*;

  // Per #6161 and #7362, user-defined `Core.Destroy.Op` runs before
  // `Core.SubobjectDestroy.Op` destroys members.
  impl as Core.Destroy {
    fn Op(ref self: partial Self) {
      // Note: we don't want to do this if `self` is unformed.
      SomeDeallocationFunction(self.ptr);
    }
  }
}
```

Here, because we are building on top of the more primitive `T*`, we will also
illustrate _re-using_ unformed state of a member to implement a containing
type's unformed state.

And lastly, for the _valid no-op state_ category, we consider both the primitive
type `i32` with a trivial destructor for all states, and something like an
`Optional(Box(T))` (ignoring niche optimizations) with an interesting destructor
in some states.

## Proposal

The largest constraint for how to model this comes from the checking we want to
perform when a place of static type `T` is used as a formed value.
Flow-sensitive checking tracks each place as _definitely initialized_,
_definitely unformed_, or _maybe unformed_ (plus an _uninitialized_ flow state
used only when checking generics constrained only to `Core.DefaultOrUnformed`,
since each concrete instantiation starts either _definitely initialized_ or
_definitely unformed_), and resolves each direct formed use in three cases:

1.  **Compile-time flow check for definite and _uninitialized_ states**: If
    flow-sensitive checking proves the place is _definitely initialized_, the
    use is valid with no run-time check. If flow-sensitive checking proves the
    place is _definitely unformed_ (or _uninitialized_), the use is a
    compile-time error unless explicitly bypassed with `unsafe as T` (where
    syntactically applicable; see `return var;` below) or, for a _definitely
    unformed_ place in permissive Carbon, passed to an explicit non-`const` C++
    `T&` or `T*` parameter (never the object parameter `self` / `this`, treated
    as a potential [output parameter](#passing-unformed-objects-into-c-code)).
2.  **Uniform compile-time error for _maybe unformed_ in strict Carbon**:
    Otherwise, the place is _maybe unformed_ (for example, initialized on some
    incoming paths and unformed on others, including paths that are dynamically
    unreachable when the compiler cannot prove them unreachable, transitioned to
    _maybe unformed_ by a call that may leave it unformed, or a symbolic
    `T: Core.UnformedInit` local without statically satisfying `Core.Default`).
    In [strict Carbon](/docs/design/safety/README.md#safety-modes), using it
    directly as a formed `T` is a compile-time error for **all** types --
    regardless of whether `T` implements `Core.IsUnformed` -- unless explicitly
    bypassed with `unsafe as T` (see
    [alternatives](#implicit-run-time-coreisunformed-checks-in-strict-carbon)).
    Safe explicit dynamic checks when `T` implements `Core.IsUnformed` (such as
    a fail-stop assertion with an initialization safety effect that updates a
    tracked place to _definitely initialized_, or `if let` to bind a formed
    value) are left as future work.
3.  **Permissive Carbon for _maybe unformed_**: In
    [permissive Carbon](/docs/design/safety/README.md#safety-modes), a direct
    formed use of a _maybe unformed_ place itself (as opposed to letting a
    temporarily unformed `T` field escape) is permitted without `unsafe as T`
    for all types, so whether code compiles during C++ migration does not depend
    on whether `T` implements `Core.IsUnformed`. When `T impls Core.IsUnformed`
    holds statically, the use is guarded by an implicit local fail-stop
    `Core.IsUnformed` check (unless that use is bypassed with `unsafe as T` or
    passed to an explicit non-`const` C++ `T&` or `T*`
    [parameter](#passing-unformed-objects-into-c-code) -- never the object
    parameter `self` / `this` -- which skips the check beforehand); a passing
    implicit check does not change the flow state.
    Permissive Carbon includes this check because `Core.IsUnformed` has no side
    effects and the check is local to the function, making it easy to optimize
    and expected to be cheap in practice. When `T impls Core.IsUnformed` does
    not hold statically, the use is unchecked and relies on initialization
    hardening below (whereas in strict Carbon, `x unsafe as T` is required and
    skips any check; a safe checked equivalent is left to the future explicit
    assertion).

In either safety mode, whenever an unformed, maybe-unformed, or _uninitialized_
place can escape, reach an explicit `unsafe as` cast, or reach an unchecked
formed use in permissive Carbon, the compiler applies initialization hardening
at the unformed initialization sites that can reach it (uses in permissive
Carbon guarded by a fail-stop `Core.IsUnformed` check are checked, not
unchecked).

Achieving (1) and (2) suggests modeling unformed values in the type system,
while avoiding _flow-sensitive typing_, where the static type of a variable or
expression changes across control flow (for example, `x` having type
`Core.MaybeUnformed(SomeType)` before the loop and `SomeType` after). Making
static types flow-sensitive would cause overload resolution, argument deduction,
`impl` lookup, and `auto` deduction to depend on control-flow analysis,
introducing significant complexity across the language. Instead, we keep flow
sensitivity out of the type system: static types, overload resolution, argument
deduction, and interface witnesses are resolved before any flow-sensitive
checking. _Flow-sensitive checking_ then runs afterward as part of Carbon's
memory safety model, tracking per-place initialization state across control flow
to check validity, choose between the assignment witnesses for formed and
unformed targets (which are required to have equivalent observable behavior on
formed targets), insert run-time `Core.IsUnformed` checks (for destruction and,
in permissive Carbon, for direct formed uses of _maybe unformed_ places), and
enable permitted elisions (direct initialization and destructor elision) --
without changing any static type, overload resolution, or argument deduction
result.

The sections below build on each other in order: unsafe conversions and the
adapters that use them, then the type for an object that might be unformed, then
the interfaces a type implements to have an unformed state, and finally the
flow-sensitive rules for when such an object may be used.

### Unsafe conversions

Working with an object that might be unformed requires a conversion for cases
where the developer relies on an invariant that the compiler cannot verify, such
as converting a maybe-unformed object back to its formed type or accessing its
underlying storage. This proposal introduces _unsafe conversions_ into the
design, using the `unsafe as` spelling decided in leads issue
[#5930](https://github.com/carbon-language/carbon-lang/issues/5930) (see
[alternatives](#spelling-unsafe-conversions-as-unsafe_as) below).

Unsafe conversions are written `<expr> unsafe as T`. They add a third and
least restrictive layer to the conversion model:

```carbon
package Core;

interface UnsafeAs(Dest: type) {
  fn Convert(self) -> Dest;
}

interface As(Dest: type) {
  extend final impl as UnsafeAs(Dest);
}

interface ImplicitAs(Dest: type) {
  extend final impl as As(Dest);
}
```

Much as implicit conversions use `ImplicitAs` and explicit conversions with the
`as` keyword use `As`, unsafe conversions use `UnsafeAs`. Because each interface
extends the one below it, any conversion that `as` can perform is also available
through `unsafe as`. For built-in conversions between compatible or
unsafe-compatible types and qualifier conversions, `as` and `unsafe as` preserve
the operand's expression category (including durable reference expressions) and
refer to the same underlying storage.

> **Note:** The prelude currently writes these two extensions as separate
> blanket `impl`s until
> [proposal #5337](/proposals/p005337-interface-extension-and-final-impl-update.md)
> is implemented in the toolchain.

Beyond what it inherits from `As`, `unsafe as` can perform pointer
reinterpretation (`T* unsafe as U*`), can bypass the
[flow-sensitive initialization check](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
on a non-`MaybeUnformed` place `x` of static type `T` by writing `x unsafe as T`
(preserving `x`'s expression category and storage without changing `x`'s flow
state to _definitely initialized_), can gain mutable access to a read-only
`StructT` field on `Core.MaybeUnformed(T)` (exact syntax provisional pending
place-set mutability), and can unwrap `const`, `partial`, and
[`Core.MaybeUnformed`](#coremaybeunformedt) where `as` cannot (treating `const`
as a type qualifier here is provisional pending the memory safety design's
place-set mutability rules). Adding `const` or `partial` is always a safe
conversion, and converting `T` to `Core.MaybeUnformed(T)` (when `T` implements
`Core.UnformedInit`) is safe for initializing expressions, value expressions
(when `T`'s value representation preserves all bits of its object representation
or `T` implements `Core.Copy`), read-only (`const`) references and pointers, and
**non-escaping** mutable reference function-call arguments referring to places
tracked by
[flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
whose underlying declared type (resolved through any local `let ref` aliases and
safe-adapter casts) implements `Core.UnformedInit` (transitioning the tracked
place to _maybe unformed_ unless the callee declares an initialization effect
for a non-`MaybeUnformed` `T`). Removing `const` or `partial`, unwrapping
`Core.MaybeUnformed(T)` to `T`, forming a mutable `Core.MaybeUnformed(T)*`
pointer from `T` (including `&(x unsafe as Core.MaybeUnformed(T))` and `T*` ->
`Core.MaybeUnformed(T)*`), binding a local mutable `ref Core.MaybeUnformed(T)`
alias to `T`, converting a mutable reference whose underlying tracked place's
declared type does not implement `Core.UnformedInit` (such as a safe adapter
with a custom `Core.Destroy`, including through local `let ref` aliases or
chained safe adapters), or converting an untracked mutable reference such as
`*p` or a reference returned by indexing a formed container to a mutable
`Core.MaybeUnformed(T)` requires `unsafe as` unless one of the following
exceptions applies:

-   Removing `const` requires `unsafe as` when the result is still a reference
    expression. When the conversion converts a reference expression to a value
    or initializing expression, removing `const` is safe because the result does
    not allow modification of the original object.
-   Removing `partial` requires `unsafe as` for a non-initializing expression
    when the class is not `final`. It is safe when the class is `final` (per
    [#6161](https://github.com/carbon-language/carbon-lang/issues/6161)) or for
    an initializing expression of a non-abstract class, because the virtual
    pointer is initialized as part of that conversion.
-   Unwrapping `Core.MaybeUnformed(T)` to `T` is only available for a value or
    reference expression (an initializing expression has not yet initialized an
    object, so `Core.MaybeUnformed` cannot be unwrapped from one).
    `Core.MaybeUnformed(T)` provides a built-in `unsafe as T` reference/value
    conversion (and implements `Core.UnsafeAs(T)` when `T: Core.Copy`), and
    does **not** implement `Core.As(T)` (so generic code constrained by
    `Core.As(T)` cannot bypass initialization checking). Safe `as T` is a
    built-in conversion that strips only a single outer `Core.MaybeUnformed`
    layer and is permitted if and only if the operand is a tracked place that
    [flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
    proves is _definitely initialized_ (without changing the place's static
    type, overload resolution, or deduction; when `T` is itself
    `Core.MaybeUnformed(U)`, the resulting `Core.MaybeUnformed(U)` expression
    starts _maybe unformed_ rather than inheriting the outer place's _definitely
    initialized_ state); any other conversion to `T` requires `unsafe as T`.

The same rule applies through a pointer: converting `T*` to `U*` requires
`unsafe as` whenever the `const`/`partial` qualifiers or `Core.MaybeUnformed`
wrapping on `T` and `U` do not permit a safe reference conversion from `T` to
`U`. Because pointers are untracked, unwrapping `Core.MaybeUnformed` through a
pointer (`Core.MaybeUnformed(T)*` -> `T*`) always requires `unsafe as`.

Removing `const` corresponds to C++'s `const_cast`. Requiring `unsafe as` keeps
unsafe conversions
[scoped to individual conversion expressions](/docs/design/safety/README.md#safe-and-unsafe-code).

Leads issue [#6161](https://github.com/carbon-language/carbon-lang/issues/6161)
noted that `UnsafeAs.Convert` (written `UnsafeAs.Op` in
[#6161](https://github.com/carbon-language/carbon-lang/issues/6161)) should
itself be marked as an unsafe function so that direct calls require the same
`unsafe` marking as `unsafe as`, while `As.Convert` and `ImplicitAs.Convert`
remain safe functions. Until `unsafe` functions are introduced, naming or
calling `Core.UnsafeAs(...).Convert` directly outside the `unsafe as` rewrite
and `extend unsafe impl` is a compile-time error, so safe code cannot bypass
`unsafe as` by invoking `Core.UnsafeAs(T).Convert` directly. Once `unsafe`
functions are introduced, Carbon will keep `As.Convert` safe either by extending
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md) to
allow an extending interface to expose an `unsafe` member as safe, or by
defining the `final impl` from `As(Dest)` to `UnsafeAs(Dest)` separately from
`As`'s safe `fn Convert` declaration.

> **Future work:** How `unsafe` functions are declared and called is left to a
> future safety proposal.

### Unsafe adapters

We combine unsafe conversions with the concept of
[adapting a type](/docs/design/generics/details.md#adapting-types) by modifying
the `adapt` declaration with the `unsafe` keyword. Two types connected only by
normal `adapt` declarations are _compatible_ and can be safely cast in either
direction with `as`. When the chain of adapter declarations between two types
crosses at least one `unsafe adapt` declaration (or crosses the boundary between
`Core.MaybeUnformed(T)` and `T`, since `Core.MaybeUnformed(T)` behaves like an
unsafe adapter of `T`), the types
are instead _unsafe-compatible_: they still share the same object
representation, do not satisfy `CompatibleWith`, and any built-in adapter
conversion between them requires `unsafe as`. Unsafe adapters can then
explicitly implement `As` or
`ImplicitAs`, potentially doing so _conditionally_ or imposing other
restrictions such as only allowing conversion in one direction.

To make that possible, when an `interface` uses `extend impl` (directly or
transitively across an `extend impl` chain), we propose that an `impl` of that
interface can also write `extend impl` within its `impl`. Doing so requires that
a visible `impl` of the extended interface exist (resolved excluding the
enclosing `impl`'s own implied `extend impl` blanket `impl`, preventing
self-recursion), and incorporates that existing `impl` into the newly defined
`impl` rather than requiring it to be duplicated. This `extend impl` ends with a
semicolon `;`, instead of a definition block in curly braces `{`...`}`, and
supplies the definitions of the members inherited from the extended interface.
To work with
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md),
`unsafe adapt A;` synthesizes non-`final` `Core.UnsafeAs` implementations when
`A: Core.Copy` (because `Core.UnsafeAs.Convert` takes `self` as a value binding
without consuming it and returns a new `Dest`, so synthesizing it for
non-copyable types such as `Box(i32)` could duplicate values that own resources;
built-in category-preserving `unsafe as` conversions for references,
initializing expressions, value expressions whose type's value representation
preserves all bits of its object representation, and pointers are available for
all `A`, including types that do not implement `Core.Copy`). An existing
non-`final` `impl` that is incorporated in this way is not rejected by
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md)'s
subsumption rule against the extending interface's `final` blanket `impl` (since
that blanket `impl` forwards identically to it; under the
[`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations),
an out-of-line extending `impl` must still be forward-declared before any
earlier query of the extended interface in the same file).

When incorporating an existing `impl` inside an `impl` body exposes an unsafe
conversion or function from the extended interface as safe on the extending
interface, the declaration must be written `extend unsafe impl` so the unchecked
safety requirement is marked for auditing. In this proposal, that rule applies
to reusing `Core.UnsafeAs` to implement `Core.As` or `Core.ImplicitAs`
(transitively through `Core.As`); generalizing it to arbitrary `unsafe` member
functions is left to the future `unsafe` function proposal. (By contrast, inside
an `unsafe impl` body, incorporating an existing `unsafe impl` of an extended
`unsafe interface` whose member functions are already safe uses
`extend impl as ...;`.)
This allows adapters to extend which layer of these kinds of interface
hierarchies they implement without breaking coherence:

```carbon
class A {
  impl as Core.Copy {
    fn Op(self) -> Self { return {}; }
  }
}
class B {
  // Provides non-`final` definitions of `B as Core.UnsafeAs(A)` and
  // `A as Core.UnsafeAs(B)` because `A` implements `Core.Copy` (built-in
  // category-preserving `unsafe as` works for all adapted types).
  unsafe adapt A;
}

// Explicit conversion from B -> A
impl B as Core.As(A) {
  // Uses the definition of `B as Core.UnsafeAs(A)` provided
  // by `unsafe adapt A;` in the definition of `class B`.
  extend unsafe impl as Core.UnsafeAs(A);
}
// No implicit conversion from B -> A.

// Implicit conversion from A -> B
impl A as Core.ImplicitAs(B) {
  // Uses the definition of `A as Core.UnsafeAs(B)` provided
  // by `unsafe adapt A;` in the definition of `class B`.
  extend unsafe impl as Core.UnsafeAs(B);

  // Note that we don't need to mention `Core.As(B)` here, because we'll use the
  // normal blanket impl for that one.
}
```

Safe adapters therefore behave like unsafe adapters that also add `Core.As`
implementations incorporating `Core.UnsafeAs`, along with `CompatibleWith` and
unformed-state inheritance. Because a safe adapter
(`adapt T;` or `extend adapt T;`) shares the exact same valid value set as `T`,
it inherits `T`'s exact unformed and hardened state automatically **when it
declares no custom `Core.Destroy` implementation** (and is `final` with no
vtable), and cannot define a conflicting custom unformed state. A safe adapter
that declares a custom `Core.Destroy` implementation does not inherit `T`'s
unformed state (since `T`'s no-op destruction guarantee does not extend to the
new destructor, and converting a reference `b as T` -- including through local
`let ref` aliases or chained safe adapters -- to a mutable
`ref Core.MaybeUnformed(T)` requires `unsafe as` because the underlying tracked
place's declared type does not implement `Core.UnformedInit`); customizing
unformed or hardened state differently from `T` requires `unsafe adapt T;` (or
`extend unsafe adapt T;`, neither of which automatically inherits `T`'s unformed
state).

> **Open question:** How does `extend impl` within an `impl` interact with
> `final`? Should we require writing `extend final impl` in an `impl` when the
> interface uses `extend final impl`? Should we require the extending `impl` to
> be a `final impl`?

One important use case we imagine for these semantics is working with the raw,
underlying storage of an object by defining an unsafe adapter for its type. This
proposal doesn't try to define the specifics of this, that is expected to be
part of a subsequent proposal that covers both storage and initialization of
storage.

> **Future work:** Once pending proposal
> [#5389: Generic across extended types](https://github.com/carbon-language/carbon-lang/pull/5389)
> introduces category-preserving primitive conversion interfaces
> (`Core.AsPrimitive`, `Core.ImplicitAsPrimitive`), generalizing `Core.UnsafeAs`
> to a category-preserving `Core.UnsafeAsPrimitive` (with `fwd self` and a `fwd`
> return) will remove the `Core.Copy` restriction on synthesized `unsafe adapt`
> and `Core.MaybeUnformed(T)` conversion `impl`s, with `impl`s of `AsPrimitive`
> and `ImplicitAsPrimitive` incorporating it using `extend unsafe impl`.

> **Future work:** Fully define how raw storage is represented for objects and
> the relevant operations on it.

### Unsafe interfaces and implementations

Some interfaces impose semantic invariants on their implementations that the
compiler cannot check, while language rules or safe library code rely on those
invariants for soundness. For example, the language skips a non-trivial
destructor when `Core.IsUnformed` returns `true` and treats destruction as a
valid no-op for `Core.UnformedNoop`; an incorrect implementation of either could
cause undefined behavior in safe code that contains no `unsafe` operations of
its own.

We propose marking such interfaces as `unsafe interface`, and requiring every
implementation of an `unsafe interface` to be marked as `unsafe impl` (matching
across forward declarations and redeclarations). As a declaration modifier,
`unsafe` is placed last, immediately before the introducer keyword -- after
access, `extern`, `extend`, modifiers such as `abstract`, `base`, `default`,
`final`, `override`, and `virtual`, `static`, and `eval`/`musteval` (adding a
trailing `Unsafe` group to `ModifierOrder` in
`toolchain/check/keyword_modifier_set.h`).
This produces `extend unsafe impl`, `final unsafe impl`,
`extend final unsafe impl`, `private unsafe adapt`, `extend unsafe adapt`, and
`private extern unsafe interface` (and, in future proposals, forms such as
`extend unsafe base` and `private virtual unsafe fn`); see
[alternatives](#placing-the-unsafe-declaration-modifier-earlier):

```carbon
unsafe interface TrustedInvariant {
  fn Check(self) -> bool;
}

class Widget {
  unsafe impl as TrustedInvariant {
    fn Check(self) -> bool { ... }
  }
}
```

Conversely, writing `unsafe impl` to implement a safe interface is an error, and
a safe `interface` cannot `extend impl` an `unsafe interface` (since doing so
would allow implementing the `unsafe interface` without writing `unsafe impl`).

Constraining a generic parameter with an `unsafe interface` or calling its safe
member functions does not require `unsafe`, because the `unsafe impl` must
satisfy the interface's safety invariants. This complements safe interfaces that
declare `unsafe` member functions, such as `Core.UnsafeAs`: implementing
`Core.UnsafeAs` is safe because safe code cannot call `UnsafeAs.Convert`
(direct calls outside `unsafe as` and `extend unsafe impl` are disallowed until
`unsafe` functions are introduced), whereas performing the conversion requires
`unsafe`. Note the two distinct
contexts for `extend unsafe impl`: inside a `class` definition,
`extend unsafe impl as UnsafeIface { ... }` extends the class's API with an
`unsafe impl` of an `unsafe interface`; inside an `impl` body,
`extend unsafe impl as BaseIface;` (ending with `;`) incorporates an existing
`impl` of an extended interface (such as safe `Core.UnsafeAs`) whose `unsafe`
member functions are being exposed as safe functions.

### `Core.MaybeUnformed(T)`

`Core.MaybeUnformed(T)` is the type of an object of type `T` that might be in an
unformed state. It is only defined for types `T` that have an unformed state
(`T: Core.UnformedInit`), and is a generic class in `Core` adapting a
compiler-internal representation with
[unsafe adapter](#unsafe-adapters) semantics:

```carbon
package Core;

unsafe interface UnformedInit;

private fn MakeMaybeUnformed(t: type) -> type = "maybe_unformed.make_type";

// Non-idempotent unsafe adapter representing an object of type `T` that might
// be in an unformed state.
class MaybeUnformed(T: UnformedInit) {
  unsafe adapt MakeMaybeUnformed(T);
}
```

As an ordinary generic class, `Core.MaybeUnformed` is non-idempotent
(`Core.MaybeUnformed(Core.MaybeUnformed(T))` is a distinct nested class,
unsafe-compatible with `Core.MaybeUnformed(T)` and `T`), so `Core.MaybeUnformed`
is injective and naturally places `T` in a deducible position in `impl forall`
declarations and generic function signatures without breaking checked-generic
substitution. (This proposal does not specify a `Core.MaybeUnformed(const T)`
normalization rule, because `const` mutability is being moved from object types
to place sets in the memory safety design, and C++ `const` subobjects must not
acquire `Core.UnformedInit`.) In the prelude library graph, `UnformedInit` and
`MaybeUnformed` belong in a lower prelude library imported by
`prelude/operators/as`, `prelude/destroy`, and `prelude/default` (separate from
`DefaultOrUnformed`), avoiding import cycles.

> **Open question:** Spelling `Core.MaybeUnformed` as a non-idempotent generic
> class is provisional; a future proposal could revisit spelling it as a keyword
> qualifier. See
> [alternatives](#spelling-maybeunformed-as-a-keyword-qualifier).

Like an unsafe adapter, `Core.MaybeUnformed(T)` has the same object
representation as `T`, and converting a reference between `T` and
`Core.MaybeUnformed(T)` is a no-op at run time. Its value representation must
preserve all bits of the object representation (including bit patterns that are
invalid for `T`, such as a non-0/1 byte in `bool`, or uninitialized bytes), so
when `T`'s value representation does not preserve all object bits,
`Core.MaybeUnformed(T)` uses a pointer to the original object (like `const ref`)
as its value representation instead. Types without an unformed state cannot form
`Core.MaybeUnformed(T)`; uninitialized storage for arbitrary types (such as in
containers) is represented using raw storage instead (see
[alternatives](#defining-coremaybeunformedt-for-all-types)).

> **Note:** The prelude currently defines `Core.MaybeUnformed(T)` with
> `T: Destroy` and `adapt` in `core/prelude/types/maybe_unformed.carbon` (not
> yet constrained to `Core.UnformedInit`, using `unsafe adapt`, or split below
> `prelude/operators/as` and `prelude/destroy`); migrating will also update
> `core/prelude/default.carbon`, `core/prelude/destroy.carbon` (for
> `Core.MaybeUnformed(T)`'s `final match_first` `Core.Destroy` `impl`s),
> `core/prelude/operators/as.carbon`, `core/prelude/types/cpp/nullptr.carbon`,
> and `core/prelude/types/optional.carbon`.

`Core.MaybeUnformed(T)` exposes only:

-   The fields of `T` that participate in its unformed state (those named by
    `UnformedInit.StructT` below, with their types from `StructT`), preserving
    `T`'s `private`/`protected` access control and exposed as **read-only**
    (non-modifiable without `unsafe as`, rather than given `const`-qualified
    field types) for both `UnformedInvalid` and `UnformedNoop` types (mutating a
    participating field on `Core.MaybeUnformed(T)` requires using `unsafe as` to
    gain mutable access to the read-only field, with exact syntax provisional
    pending place-set mutability, preventing safe code from
    overwriting a sentinel or discriminator field on an unformed object while
    non-participating fields remain uninitialized).
-   Member functions of `T` that opt in by declaring their `self` parameter with
    type `Core.MaybeUnformed(Self)`.

This mirrors the
[partial class type](/docs/design/classes.md#partial-class-type), where only
methods that take the partial class type may be called on an object under
construction.

> **Open question:** Whether `impl` lookup falls back between `T` and its
> qualified forms (`Core.MaybeUnformed(T)`, `const T`, or `partial T`) is
> tracked in leads issue
> [#6068](https://github.com/carbon-language/carbon-lang/issues/6068). Requiring
> an explicit `impl` or `self` parameter type here is forward-compatible with
> either resolution of
> [#6068](https://github.com/carbon-language/carbon-lang/issues/6068), since a
> fallback can be added later without breaking existing code.

A formed `T` is valid wherever `Core.MaybeUnformed(T)` is expected:

-   Whenever `T` implements `Core.UnformedInit`, the compiler provides a
    built-in category-preserving conversion from `T` to `Core.MaybeUnformed(T)`
    for initializing expressions, read-only (`const`) references, non-escaping
    mutable reference function-call arguments referring to tracked places whose
    underlying declared type (resolved through any local `let ref` aliases and
    safe-adapter casts) implements `Core.UnformedInit`, and value expressions
    where `T`'s value representation preserves all bits of its object
    representation (without copying, referring to the same storage for
    references). Forming a mutable `Core.MaybeUnformed(T)*` pointer from `T`,
    binding a local mutable `ref Core.MaybeUnformed(T)` alias to `T`, converting
    a mutable reference whose underlying tracked place's declared type does not
    implement `Core.UnformedInit` (such as a safe adapter with a custom
    `Core.Destroy`, including through local `let ref` aliases or chained safe
    adapters), or converting an untracked mutable reference (such as `*p` or a
    reference returned by indexing a formed container) to a mutable
    `Core.MaybeUnformed(T)` requires `unsafe as`, so an escaped mutable
    `Core.MaybeUnformed(T)` pointer or reference cannot later leave a `T`
    unformed while it is treated as _definitely initialized_ in safe code (or
    run a custom `Core.Destroy` on unformed storage).
-   For copyable types (`T: Core.Copy & Core.UnformedInit`), `Core` also
    provides a `final` blanket
    `final impl forall [T: Copy & UnformedInit] T as ImplicitAs(MaybeUnformed(T))`
    in `core/prelude/operators/as.carbon`. Because `Core.MaybeUnformed` is
    non-idempotent, `T as ImplicitAs(MaybeUnformed(T))` does not match identity
    `MaybeUnformed(U) as ImplicitAs(MaybeUnformed(U))`, so identity
    `T as ImplicitAs(T)` in `core/prelude/operators/as.carbon` stays non-`final`
    (not subsumed by the `final` blanket, and avoiding `#5337` cross-file
    `final impl` conflicts with existing prelude `final impl`s of `ImplicitAs`
    in `core/prelude/types/{int,uint,cpp/int}.carbon`, whose destinations are
    concrete numeric types and do not overlap
    `? as ImplicitAs(MaybeUnformed(?))`), while marking
    `T as ImplicitAs(MaybeUnformed(T))` `final` prevents user specializations
    from returning an unformed value (preserving checked-generic soundness for
    `var y: Core.MaybeUnformed(T) = expr;` and `OptionalStorage.Some`).
    Requiring `T: Core.Copy` on `ImplicitAs` mirrors identity
    `T as ImplicitAs(T)` in `core/prelude/operators/as.carbon` and prevents
    duplicating a non-copyable owning object such as `Box(T)` through
    `ImplicitAs.Convert(self) -> MaybeUnformed(T)`.

> **Note:** The toolchain currently provides this conversion as a built-in
> conversion on reference expressions.

Converting an expression of static type `Core.MaybeUnformed(T)` to `T` is a
safe built-in `as T` conversion (stripping only a single outer
`Core.MaybeUnformed` layer) if and only if the operand is a tracked place that
[flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
proves is _definitely initialized_, and requires
[`unsafe as`](#unsafe-conversions) otherwise (`Core.MaybeUnformed(T)` does not
implement `Core.As(T)`). When `T` is itself `Core.MaybeUnformed(U)`, the
resulting `Core.MaybeUnformed(U)` expression starts _maybe unformed_ (never
inheriting the outer place's _definitely initialized_ state). `unsafe as` is
also used to convert an unformed object to its raw storage type in order to
initialize a new value into it without running a destructor. Both conversions
preserve reference expressions and refer to the same underlying storage, and the
`unsafe as` conversions also apply to pointers to these types.

> **Future work:** We should consider adding `impl`s to `Core.MaybeUnformed(T)`
> when `IsUnformed` is implemented, ideally matching those used for optional
> types, so that it participates in the language-level affordances we provide
> for optional types. A key goal should be using `Core.MaybeUnformed(T)` without
> any unsafe operations through tools like `if let`, alongside explicit
> flow-state-updating assertions (see
> [below](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)).

### Initializing a variable with no initializer

Per leads issue
[#6739](https://github.com/carbon-language/carbon-lang/issues/6739), a local
variable `var x: T;` declared inside a function body without an initializer
prefers `Core.Default` when `T` implements it and falls back to
`Core.UnformedInit` otherwise. To express that priority coherently across both
concrete and generic types while keeping `Core.MaybeUnformed(T)` constrained to
`T: Core.UnformedInit`, we define `Core.DefaultOrUnformed` in the prelude with
an associated `ResultT` type and a `final match_first` block:

```carbon
package Core;

// Produces a formed default value of `Self`. After stripping any leading
// `const`/`partial` qualifiers, the evaluated type structure of `Self` must
// have a concrete non-`MaybeUnformed` root type (a type parameter, associated
// type, or `MaybeUnformed(...)` is rejected at its declaration).
interface Default {
  fn Op() -> Self;
}

// Selects `Default` if implemented, otherwise `UnformedInit`, for local
// uninitialized `var` declarations. It is an error to implement this interface
// outside the `final match_first` block below; user-defined types customize
// uninitialized `var` declarations by implementing `Default` or `UnformedInit`.
interface DefaultOrUnformed {
  require impls Destroy;
  let ResultT: Destroy;
  fn Op() -> ResultT;
}

final match_first {
  impl forall [T: Default & Destroy] T as DefaultOrUnformed {
    where ResultT = T;
    fn Op() -> T { return T.impl(Default.Op)(); }
  }

  impl forall [T: UnformedInit & Destroy] T as DefaultOrUnformed {
    where ResultT = MaybeUnformed(T);
    fn Op() -> MaybeUnformed(T) { return T.impl(UnformedInit.Op)(); }
  }
}
```

It is an error to implement `Core.DefaultOrUnformed` outside that
`final match_first` block in `Core`; `final match_first` alone does not reject
such implementations, since
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md) only
rejects subsumed non-`final` `impl`s and overlapping cross-file `final` `impl`s.
As a result, `T.impl(Core.DefaultOrUnformed.ResultT)` is always either `T` or
`Core.MaybeUnformed(T)`, both of which have the same object representation as
`T`. Because the `Default` `impl` sets `ResultT = T`, it never forms
`Core.MaybeUnformed(T)` for types that implement `Core.Default` without
`Core.UnformedInit`. Requiring every `impl` of `Core.Default` -- after stripping
any leading `const`/`partial` qualifiers -- to have an evaluated
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration)
for `Self` with a concrete non-`Core.MaybeUnformed` root type (rejecting a type
parameter `?`, associated type, or `Core.MaybeUnformed(...)` as the root of
`Self` at its declaration) prevents safe code from implementing
`Core.MaybeUnformed(MyBox) as Core.Default` (or
`const Core.MaybeUnformed(MyBox) as Core.Default`) to return
`MyBox.impl(Core.UnformedInit.Op)()`, which would start
`var y: Core.MaybeUnformed(MyBox);` as _definitely initialized_; because
`Core.Default` has no extra type parameters, the orphan rule already prohibits
blanket `impl`s with type structure `impl ? as Core.Default` in other libraries,
so this rejects no valid blanket `impl`s. Because `Core.DefaultOrUnformed` is
used only for local `var x: T;` declarations (which must be destructible at
scope exit), it declares `require impls Destroy;` and constrains
`let ResultT: Destroy;` directly (leaving `Core.Default` and `Core.UnformedInit`
themselves without a `Core.Destroy` requirement, and relying on
`Core.MaybeUnformed(T)` implementing `Core.Destroy` whenever
`T: Core.UnformedInit & Core.Destroy`). That gives a generic function such as
`fn G(generic T: Core.DefaultOrUnformed) { var x: T; }` an ordinary
`Core.Destroy` witness for `ResultT` -- running formed `T`'s `Core.Destroy` in
the `Core.Default` `impl` and `Core.MaybeUnformed(T)`'s `Core.Destroy` (which
handles unformed objects) in the `Core.UnformedInit` `impl` -- to destroy `x` if
it exits scope while still in the _uninitialized_ state without forming
`Core.MaybeUnformed(T)` or needing a separate, special-case destruction witness
(and `T`'s `Core.Destroy` once `x` is _definitely initialized_).

> **Note:** `core/prelude/default.carbon` currently defines
> `Core.DefaultOrUnformed` returning `Self` without `ResultT` or
> `require impls Destroy`; updating it to the definition above keeps
> `Core.MaybeUnformed(T)` constrained to `T: Core.UnformedInit`. In addition,
> `toolchain/check/handle_let_and_var.cpp` currently applies
> `Core.DefaultOrUnformed` to all non-field `var` declarations; it will need to
> restrict the `Core.UnformedInit` fallback to local variables inside function
> bodies as specified below.

The `Core.DefaultOrUnformed` fallback to `Core.UnformedInit` applies only to
**local** `var x: T;` declarations inside function bodies (including
`returned var`), where flow-sensitive checking tracks initialization before use.
Package-scope global variables and `static var` member variables have no
function-local control-flow graph (and may be accessed across functions or
threads), so a non-local `var g: T;` without an initializer requires
`T impls Core.Default` -- otherwise it must provide an explicit initializer or
be declared explicitly as `Core.MaybeUnformed(T)` (when `T: Core.UnformedInit`,
initialized with `T.impl(Core.UnformedInit.Op)()` plus hardening when enabled,
so all readers see its static `Core.MaybeUnformed(T)` type and cannot convert it
to `T` without `unsafe as`).

When a local variable `var x: T;` is declared inside a function body without an
initializer:

-   If `T` (after stripping any leading `const`/`partial` qualifiers) has the
    form `Core.MaybeUnformed(U)`, `x` always invokes
    `U.impl(Core.UnformedInit.Op)()` (or `Core.UnformedHardenInit.Op()` plus any
    automatic fill when [hardening](#hardening-the-unformed-state) applies),
    never `Core.Default`, and starts in the _definitely unformed_ flow state.
-   Otherwise, type checking requires `T impls Core.DefaultOrUnformed`
    (otherwise the declaration is invalid), and initializes `x`'s storage in
    place by calling `T.impl(Core.DefaultOrUnformed.Op)()` -- except that when
    the `UnformedInit` `impl` is selected and
    [hardening](#hardening-the-unformed-state) applies, the compiler initializes
    `x` with `Core.UnformedHardenInit.Op()` (if implemented) plus any automatic
    fill instead.
-   For static flow-sensitive checking of a non-`MaybeUnformed` local
    `var x: T;`:
    -   If `T impls Core.Default` holds statically, `x` starts in the
        _definitely initialized_ flow state.
    -   If `T` is a concrete type that implements `Core.UnformedInit` and does
        not implement `Core.Default`, `x` starts in the _definitely unformed_
        flow state and may convert to `Core.MaybeUnformed(T)`.
    -   If `T` is a symbolic (generic or dependent) type that statically
        satisfies `Core.UnformedInit` without statically satisfying
        `Core.Default`, `x` starts in the _maybe unformed_ flow state (because a
        concrete instantiation may also implement `Core.Default` and initialize
        `x` to a formed value at run time) and may convert to
        `Core.MaybeUnformed(T)`.
    -   If only `T impls Core.DefaultOrUnformed` holds statically, `x` starts in
        the _uninitialized_ flow state, which rejects direct formed uses until
        `x` is assigned (without `unsafe as T`) and cannot convert to
        `Core.MaybeUnformed(T)`.

Resolving leads issue
[#6739](https://github.com/carbon-language/carbon-lang/issues/6739)'s question
about generic parameters, an unconstrained `T: type` does not satisfy
`Core.DefaultOrUnformed` and is rejected, whereas `T: Core.Default &
Core.Destroy`, `T: Core.UnformedInit & Core.Destroy`, and
`T: Core.DefaultOrUnformed` (which implies `Core.Destroy`) are all accepted:

-   With `T: Core.Default & Core.Destroy`, the first `impl` of
    `final match_first` matches unconditionally (`ResultT = T`), and `x` starts
    _definitely initialized_.
-   With `T: Core.UnformedInit & Core.Destroy` (without statically satisfying
    `Core.Default`) or `T: Core.DefaultOrUnformed` (without statically
    satisfying `Core.Default` or `Core.UnformedInit`), `ResultT` is symbolic
    because the `Default` `impl` has higher priority than the `UnformedInit`
    `impl` in `final match_first`. Flow-sensitive checking uses the _maybe
    unformed_ (for `T: Core.UnformedInit`) or _uninitialized_ (for
    `T: Core.DefaultOrUnformed`) start state, avoiding any contradiction when a
    concrete instantiation implements `Core.Default` (so _definitely unformed_
    always means unformed at run time, while direct formed uses before
    initialization -- by assignment or, for `T: Core.UnformedInit`, an
    initialization effect -- remain compile-time errors in strict Carbon even
    when `T: Core.IsUnformed`, and for _uninitialized_ in permissive Carbon as
    well; in permissive Carbon, a _maybe unformed_ symbolic
    `T: Core.UnformedInit` local follows the permissive Carbon rule below,
    fail-stopping on non-`Default` instantiations when `T impls Core.IsUnformed`
    holds statically and otherwise running unchecked with initialization
    hardening). Assigning `x = rhs;` before `x` is known to be formed requires
    `T impls Core.AssignToUnformedWith(U)` when `T: Core.UnformedInit`, or
    `T impls Core.AssignDefaultOrUnformedWith(U)` only when `x` is in the
    _uninitialized_ state (both are defined in
    [Assignment and destruction](#assignment-and-destruction), directly require
    `Core.AssignWith(U)`, and cannot be implemented outside their
    `final match_first` blocks in `Core`).
-   For **both** `T: Core.UnformedInit` (without statically satisfying
    `Core.Default`) and `T: Core.DefaultOrUnformed`, the
    `Core.DefaultOrUnformed` `impl` selected for a concrete `T` determines `x`'s
    **initial** state for that instantiation: instantiating either generic with
    a concrete type that implements `Core.Default` initializes `x` with
    `Core.Default.Op()` in the _definitely initialized_ state (running `T`'s
    `AssignWith` and destructor as formed while `x` remains initialized, and
    applying normal _maybe unformed_ assignment and destruction if `x` later
    transitions to _maybe unformed_, for example by passing
    `ref Core.MaybeUnformed(T)` without an initialization effect).
    Instantiating it with a `Core.UnformedInit`-only type initializes `x` in the
    _definitely unformed_ state and executes the unformed assignment and
    destruction paths (with _definitely unformed_ elisions permitted where
    applicable).

### Declaring an unformed state for a type

We give `UnformedInit` two members: the subset of the object that participates
in the unformed state, and a way of producing that state. Because the language
relies on a type's unformed-state invariants for sound destruction, assignment,
and field access in safe code, `UnformedInit` and its helper interfaces are
declared as [`unsafe interface`s](#unsafe-interfaces-and-implementations). For
types whose unformed state is an invalid representation, `UnformedInvalid` also
requires `IsUnformed` (defined in
[Detecting the unformed state](#detecting-the-unformed-state) below), which
tests at run time whether a `Core.MaybeUnformed(Self)` holds an unformed
representation.

```carbon
package Core;

// Produces an unformed representation of `Self`, initializing the fields in
// `StructT`.
unsafe interface UnformedInit {
  private let StructT: type;
  fn Op() -> MaybeUnformed(Self);
}

unsafe interface IsUnformed;

// Specifies a constant unformed representation that is not a valid value of
// `Self` and can be detected by `IsUnformed`.
unsafe interface UnformedInvalid {
  require impls IsUnformed;
  private let StructT: type;
  private let Value: StructT;
}

// Specifies a constant unformed representation that has a no-op destructor.
unsafe interface UnformedNoop {
  require impls UnformedInit;
  private let StructT: type;
  private let Value: StructT;
}

// A type may not implement both `UnformedInvalid` and `UnformedNoop`.
// Rather than declaring blanket `impl`s in `Core`, at the first declaration of
// each `UnformedInvalid` or `UnformedNoop` `impl`, the compiler declares a
// synthesized `UnformedInit` `impl` for that implementing type and defines it
// at its definition, inheriting its `final` modifier, `forall` clause, and
// `match_first` block membership and order (so
// `UnformedNoop.StructT` and the synthesized `Op` resolve statically for
// parameterized types rather than staying symbolic because of a higher-priority
// `UnformedInvalid` `impl` under #5337, `require impls UnformedInit` is
// satisfied immediately, and direct `UnformedInit` `impl`s in other libraries
// do not conflict with a `final` blanket `impl` in `Core`), equivalent to:
//
//   unsafe impl forall [T: UnformedInvalid] T as UnformedInit {
//     where StructT = T.impl(UnformedInvalid.StructT);
//     fn Op() -> MaybeUnformed(Self) {
//       return T.impl(UnformedInvalid.Value) unsafe as MaybeUnformed(Self);
//     }
//   }
//
//   unsafe impl forall [T: UnformedNoop] T as UnformedInit {
//     where StructT = T.impl(UnformedNoop.StructT);
//     fn Op() -> MaybeUnformed(Self) {
//       return T.impl(UnformedNoop.Value) unsafe as MaybeUnformed(Self);
//     }
//   }
```

When `UnformedInit` (or `UnformedHardenInit`) is synthesized from a constant
`UnformedInvalid`, `UnformedNoop`, or `UnformedHarden` implementation, its `Op`
can be evaluated at compile time (allowing outer types such as `Box(T)` and
`OptionalBox(T)` to invoke it inside `where Value = ...;`); a direct custom
`UnformedInit.Op` (such as for a C++ type with a non-trivial default
constructor) may only be evaluable at run time.

The `StructT` associated type of `UnformedInit` is a struct type with a subset
of the field names of `Self`, where each field's type is either _compatible_ or
_unsafe-compatible_ with the corresponding field type of `Self`. It specifies
which fields of `Self` are initialized in the unformed state; any other fields
are not guaranteed to be initialized. Producing an unformed object initializes
those fields in
place from the corresponding fields of a `StructT` value (for example,
initializing a `Ptr(T)` field of `Box(T)` from a `Core.MaybeUnformed(Ptr(T))`
field in `StructT`). An `unsafe impl` must ensure that every value a
participating field can hold in a formed or unformed `Self` is a valid
representation of its corresponding `StructT` field type.

Allowing unsafe-compatible field types in `StructT` does not let safe code
treat an unformed value as formed without `unsafe`:

-   `Core.MaybeUnformed(T)` exposes each participating field with its type from
    `StructT` rather than its declared type in `T`, preserving `T`'s access
    control and exposing those fields as **read-only** (non-modifiable without
    `unsafe as`, rather than given `const`-qualified field types; mutating a
    participating field on `Core.MaybeUnformed(T)` requires using `unsafe as` to
    gain mutable access to the read-only field, with exact syntax provisional
    pending place-set mutability). Reading a
    `Core.MaybeUnformed(Ptr(T))` field from `Core.MaybeUnformed(Box(T))` still
    yields a read-only `Core.MaybeUnformed(Ptr(T))` and requires `unsafe as` to
    convert to `Ptr(T)`. For `UnformedInvalid`, any participating field whose
    `StructT` type is compatible with its declared type in `T` must be `private`
    (so safe code outside `T` cannot write the sentinel value onto a formed
    object).
-   Converting between `T.impl(UnformedInit.StructT)` and
    `Core.MaybeUnformed(T)` (or from `Core.MaybeUnformed(T)` to `T`) requires
    `unsafe as`, preventing safe code from bypassing private field encapsulation
    or constructing a representation outside `T`'s unformed representation set.
    Safe code outside the prelude obtains an unformed `T` by calling
    `T.impl(Core.UnformedInit.Op)()`, which only ever writes the type's own
    nominated `Value` (or runs its own `Op`).
-   Defining `StructT` (or a custom `IsUnformed`) itself requires writing an
    `unsafe impl`.

None of `UnformedInit`, `UnformedInvalid`, or `UnformedNoop` provides default
member definitions (because `Value` has type `StructT`, a `default let Value:
StructT = {};` would not type-check in a checked-generic interface where
`StructT` is an overridable associated type, and a `default fn Op()` returning
`{}` would only work when `StructT` is `{}`). A type that implements
`UnformedNoop` (or `UnformedInit` directly without `IsUnformed`) must have a
no-op destructor for every representation whose `StructT` fields equal `Value`
(or are produced by `UnformedInit.Op`) and whose remaining bytes are arbitrary;
uniform assignment on unformed and maybe-unformed targets is provided
separately through `Core.AssignUnformedWith` below, where the type system checks
it, rather than as an unchecked requirement on `Core.AssignWith`
implementations. A type may not
implement both `UnformedNoop` and `IsUnformed`. Because `Core.StaticDestroy`
always runs `Core.SubobjectDestroy.Op` after a class's `Core.Destroy.Op` body,
the compiler enforces structural destruction checks on these implementations:

-   For `UnformedNoop` (or direct `UnformedInit` without `IsUnformed`), every
    non-participating field (and any non-polymorphic base subobject, or the
    adapted type of an `unsafe adapt T;`) must have a trivial destructor so
    unconditional member destruction never destroys uninitialized bytes, and
    every participating field's **declared type on `Self`** (not only its
    `StructT` type) must be a `Core.MaybeUnformed` type, implement
    `Core.UnformedNoop` (or direct `UnformedInit` without `IsUnformed`,
    excluding member-wise synthesized composites that contain non-trivial
    `Core.IsUnformed` members), or have a trivial destructor. In particular,
    giving a non-trivially destructible `IsUnformed` field such as
    `var b: Box(i32);` type `Core.MaybeUnformed(Box(i32))` in
    `UnformedNoop.StructT` is
    rejected because unconditional member destruction would destroy `self.b` as
    a formed `Box(i32)`. With `StructT = {}` and `Value = {}`, `Self` must have
    a trivial destructor (no custom `Core.Destroy` implementation), leaving all
    fields uninitialized (migrating existing `impl as Core.UnformedInit {}`
    declarations where member-wise synthesis does not already replace them; a
    future shorthand or empty-state helper interface could allow omitting `{}`
    if desired).

-   For `UnformedInvalid` (and direct `UnformedInit` with `IsUnformed`):
    -   `StructT` must be non-empty and have non-zero size (with zero bytes
        initialized, even a custom `IsUnformed` could not distinguish unformed
        objects from formed values).
    -   Every constant non-`MaybeUnformed` participating field in `StructT` (and
        in `UnformedHarden.StructT` when present) must have a trivial destructor
        (since destroying an unformed `UnformedInvalid` object skips member
        destructors).

    Note that a wrapper such as `OptionalBox` whose only field is declared
    `Core.MaybeUnformed(...)` uses `UnformedNoop` rather than `UnformedInvalid`
    because a formed `OptionalBox` can already hold that field unformed, and
    `Core.MaybeUnformed(...)` fields disable synthesized `IsUnformed` (requiring
    an explicit `unsafe impl` of `IsUnformed` whose contract keeps unformed and
    formed representations disjoint).

For composite types that do not customize `UnformedInit` -- tuples, structs,
arrays, and `final`
[nominal data classes](/docs/design/classes.md#nominal-data-classes) with no
vtable and no custom `Core.Destroy` implementation -- an unformed state is
synthesized member-wise (or element-wise) by the compiler when all members
implement `Core.UnformedInit`, initializing each member in place with its own
`UnformedInit.Op()` (and member-wise `UnformedHardenInit` when any member has
hardening):

-   Empty structs `{}`, empty tuples `()`, and zero-length arrays `array(T, 0)`
    always automatically implement `UnformedNoop` (and
    `Core.AssignUnformedWith`).
-   Non-empty composites whose members all have no-op unformed destruction
    (implement `UnformedNoop`, have trivial destructors, or have direct no-op
    `UnformedInit` without `IsUnformed`) automatically get a no-op unformed
    state: `UnformedNoop` when every member's unformed value is a compile-time
    constant (such as `UnformedNoop` or trivially destructible `UnformedInvalid`
    members), otherwise direct `UnformedInit` without `IsUnformed` (for example,
    when a member has a C++ default constructor that can only run at run time).
    Otherwise (when at least one member has non-trivial `IsUnformed`-checked
    destruction, or is itself such a member-wise composite), the compiler
    synthesizes a member-wise `UnformedInit` `impl` without whole-object
    `IsUnformed`, and destroying the composite destroys each member according to
    its own rule.
-   Eligible non-empty composites (without self-referential member
    relationships) also automatically implement `Core.AssignUnformedWith(Self)`
    member-wise whenever every member `M` implements
    `Core.AssignToUnformedWith(M)` and `Core.Copy` (generalizing to `Core.Move`
    or `Core.Copy` once move semantics are specified), so _maybe unformed_
    member-wise composites without whole-object `IsUnformed` or `UnformedNoop`
    remain assignable through `Core.AssignToUnformedWith`.
-   `Core.MaybeUnformed(Composite)` exposes read-only `Core.MaybeUnformed(M)`
    access uniformly for every member `M` (by field name for structs/data
    classes, or by element access for tuples/arrays), preserving checked-generic
    substitution (nominal classes wanting unnested `Core.MaybeUnformed(U)`
    access declare an explicit `StructT`, as `OptionalBox` does below).

Because this synthesis only combines member implementations that already uphold
their unformed-state invariants, those composite types do not need
`unsafe impl`. Safe adapters (`adapt T;` or `extend adapt T;`) that are `final`,
have no vtable, and declare no custom `Core.Destroy` implementation inherit
`T`'s exact unformed and hardened state automatically and cannot define a
conflicting custom unformed state; safe adapters with a custom `Core.Destroy`
implementation do not inherit `T`'s unformed state, and customizing unformed
state on an adapter requires `unsafe adapt T;`.
Custom implementations of the unformed-state interfaces are restricted initially
to `final` classes without a vtable (`base` classes, `abstract` classes, and
classes with a vtable are disallowed to prevent leaving a base subobject
unformed through a `base` pointer and virtual dispatch through an uninitialized
vtable; see
[Class types with a vtable](#class-types-with-a-vtable)).

`StructT` and `Value` are declared `private` so that implementing an unformed
state does not expose the names, types, or sentinel values of private fields
outside the prelude and language implementation. We give `private` on an
`interface` member the following provisional semantics (analogous to
[`private virtual` and `private abstract` class methods](/docs/design/classes.md#private-access)):

-   Any `impl` of the interface (including `impl`s in other libraries) may, and
    when there is no `default` must, define the `private` member (using
    `where Name = ...;` inside the `impl` body for associated constants, per
    [#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md),
    or a member definition inside the `impl` body).
-   Outside of defining the member in an `impl`, a `private` interface member is
    accessible only within the library that declares the `interface` (and to
    operations synthesized by the compiler for `Core` interfaces). Code outside
    that library cannot look up, read, call, or constrain on a `private`
    interface member, and extending the interface (`extend impl` or
    `extend require impls`) does not expose `private` members in the extending
    scope's API.

> **Future work:** A dedicated generics access-control proposal may refine the
> exact visibility scope of `private` interface members (for example, `friend`
> declarations on interfaces versus library-wide access) or introduce separate
> syntax for members that `impl`s in other libraries can define without reading.

While the language dispatches through `UnformedInit`, most types implement
either `UnformedInvalid` or `UnformedNoop` to specify a constant `Value` rather
than a function. Implementations of all six unformed-state interfaces
(`UnformedInit`, `UnformedInvalid`, `UnformedNoop`, `IsUnformed`,
`UnformedHardenInit`, and `UnformedHarden`) are restricted to the libraries
permitted for
[`final` impl declarations](/docs/design/generics/details.md#libraries-that-can-contain-a-final-impl)
-- the library defining the root of `Self`, or `Core` (for built-in types such
as `bool`, `T*`, and `i32`). As a result, implementing both `UnformedInvalid`
and `UnformedNoop` on the same type is always locally diagnosable as an error,
and other libraries cannot add hardening implementations that violate a
synthesized `IsUnformed` check. Generic code should constrain
parameters with `Core.UnformedInit` or `Core.IsUnformed`, rather than
`Core.UnformedInvalid` or `Core.UnformedNoop`. Both _invalid state_ categories
above (trivial destruction and checked destruction) use `UnformedInvalid`
(differing only in whether skipping destruction when `IsUnformed` returns `true`
is an optimization or required for correctness), while the _valid no-op state_
category uses `UnformedNoop`.

> **Future work:** We should probably provide default implementations of most of
> these interfaces when the members have implementations. Spelling that out and
> picking the specific default options isn't handled here and is future work.

> **Future work:** Defining a new invalid sentinel bit pattern (such as `0` for
> `Ptr(T)` or `-1` for `Bool`) or asserting no-op destruction for a custom
> destructor requires `unsafe`, whereas _delegating_ a class's unformed state to
> a field that already defines one can be checked by the compiler and is safe
> (for example, `Box(T)` delegating `UnformedInvalid`, `UnformedHarden`, and
> `IsUnformed` to its non-`MaybeUnformed` `private var ptr: Ptr(T)`, or
> `OptionalBox(T)` delegating `UnformedNoop` to
> `ptr: Core.MaybeUnformed(Box(T))` when it has no custom destructor or
> assignment). A future proposal (using safe field-level annotations attached to
> `var` declarations or reflection) could provide concise, non-`unsafe` syntax
> for these delegating cases as syntactic sugar over the interfaces here.

> **Future work:** Eventually, we should design a more comprehensive system to
> expose invalid states, bit patterns, and so on, in order to facilitate
> stashing more bits into types for discriminants and other tools. At that
> point, we can look at more powerful ways of expressing both the basic invalid
> state and any invalid+hardened state.

### Detecting the unformed state

A type whose unformed state is an invalid representation implements `IsUnformed`
to test whether an object is currently in an unformed state:

```carbon
package Core;

// Tests whether `self` is in an unformed representation of `Self`.
unsafe interface IsUnformed {
  require impls UnformedInit;
  fn Op(self: MaybeUnformed(Self)) -> bool;
}
```

Note that `Op` takes its `self` parameter as `Core.MaybeUnformed(Self)`, the
opt-in described above. `IsUnformed` is an `unsafe interface` because the
language and safe library code rely on `Op` having no side effects (so the
compiler may elide or duplicate calls, such as when skipping a trivial
destructor) and returning `true` for every representation in the type's unformed
representation set and `false` for every formed value (for example, when
skipping non-trivial destructors, selecting initialization versus assignment,
guarding formed uses in permissive Carbon, and reusing unformed representations
in types such as `Core.Optional` or future explicit checks); an implementation
that violates this contract causes undefined behavior.

For a type implementing `UnformedInvalid` that does not forward-declare a custom
`IsUnformed` implementation beforehand (matching the `UnformedInvalid` `impl`'s
full header before `as` -- both `forall` clause and `Self` type with matching
parameter correspondence, after normalizing an omitted inline `Self` to the
enclosing class type), the compiler declares a synthesized `IsUnformed`
implementation at the first declaration of the `UnformedInvalid` `impl`,
inheriting its `final` modifier, `forall` clause, and `match_first` block
membership and order (satisfying the
[`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations)
so queries in the same file after `UnformedInvalid`'s first declaration never
poison `IsUnformed` lookup, and supporting classes declared in implementation
files as well as API files), provided that:

-   `UnformedInvalid.StructT` is non-empty and has non-zero size,
-   every field of `UnformedInvalid.StructT` has a unique object representation,
    uses built-in or synthesized `Core.Eq` (with no user-defined `Core.Eq`
    implementation on the field or transitively on its members), and
    has neither `Core.MaybeUnformed(...)` nor raw storage as either its
    `StructT` type or its declared field type on `Self`, and
-   any hardening implementation for the type also qualifies for synthesis (see
    [Hardening the unformed state](#hardening-the-unformed-state) for the
    hardening synthesis rules and ordering requirements).

Requiring unique object representations per field (rather than across `StructT`
as a whole) permits multi-field structs such as `{.tag: u8, .id: u64}` without
reading inter-field padding, while disabling synthesis for floating-point types
(avoiding `NaN != NaN` and `-0.0 == +0.0` hazards) and padded types. Excluding
user-defined `Core.Eq` ensures the synthesized comparison has no side effects,
is reflexive and deterministic, and compares representations bit for bit (so
eliding `IsUnformed` on trivial destructors is unobservable and custom equality
cannot return `true` for a formed value). The
synthesized `IsUnformed.Op` compares
`(self unsafe as UnformedInvalid.StructT) == UnformedInvalid.Value`
[field-wise](/docs/design/classes.md#data-classes) (and combines any hardened
constant with mandatory left-to-right short-circuiting `or`; see
[Hardening the unformed state](#hardening-the-unformed-state)). Projecting
`self` to `StructT` using `unsafe as` is sound because `StructT` names only the
fields initialized in the unformed state and every formed or unformed value of
those fields is valid at its `StructT` type.

Types can implement `IsUnformed` directly with `unsafe impl` (forward-declaring
it before `UnformedInvalid`, and must do so whenever synthesis is disabled --
including when any field of `StructT` lacks a unique object representation, uses
a user-defined `Core.Eq`, or does not implement `Core.Eq`, or when hardening
prevents synthesis -- since `UnformedInvalid` requires `IsUnformed`). Any custom
implementation must have no side effects and return `true` for every
representation in the type's unformed representation set, not only the
representation written by `UnformedInit.Op`.

`Core.MaybeUnformed(T)` intentionally does **not** implement `Core.IsUnformed`:
an unformed representation of `T` is a _valid_ value of `Core.MaybeUnformed(T)`
(just as an unformed `Box(T)` is the valid empty state of `OptionalBox(T)`). If
`Core.MaybeUnformed(T)` forwarded `Core.IsUnformed`, generic code such as
`Core.Optional(Core.MaybeUnformed(T))` would select the
`Core.IsUnformed`-based `OptionalStorage` implementation and make
`.Some(unformed)` indistinguishable from `.None`. Instead,
`Core.MaybeUnformed(T)` implements `Core.UnformedInit` (whose destructor is a
no-op on unformed `T` representations, delegating initialization and hardening
to `T`), and callers holding a `value: Core.MaybeUnformed(T)` query `T`'s
implementation directly by calling `value.(T.impl(Core.IsUnformed.Op))()`.

### Assignment and destruction

Under the destructor design from leads issue
[#6161](https://github.com/carbon-language/carbon-lang/issues/6161) and
[#7362](/proposals/p007362-regularise-carbon-destructors.md), the signature of
`Core.Destroy.Op` is fixed and complete-object destruction
(`Core.StaticDestroy`) is synthesized by the language rather than customized
against `Core.MaybeUnformed(Self)`. Instead, the language handles destruction of
unformed and maybe-unformed objects based on the object's flow state and the
type's unformed-state interfaces:

-   When an object is _maybe unformed_:
    -   If the type implements `IsUnformed` (including every type using
        `UnformedInvalid`), the language tests `IsUnformed` before destroying
        the object and skips destruction when the test succeeds (when the type's
        destructor is trivial, skipping it has no effect and `IsUnformed.Op` has
        no side effects, so both the `IsUnformed` test -- even if non-trivial,
        such as `b > 1` for `bool` -- and the destructor can be elided).
    -   For a composite type whose unformed state is synthesized member-wise
        without whole-object `IsUnformed`, destroying an unformed or
        maybe-unformed object destroys each member according to its own rule.
    -   Otherwise (for `UnformedNoop` or direct `UnformedInit` without
        `IsUnformed`), destruction runs unconditionally (and is a no-op if the
        object is unformed).
-   When an object is _definitely unformed_: as a permitted elision of the
    _maybe unformed_ rule above, destruction is skipped unconditionally for
    `IsUnformed` types (without calling `IsUnformed` or the destructor), may
    either run or be skipped for `UnformedNoop` or direct no-op `UnformedInit`
    types without `IsUnformed`, and applies per member for member-wise
    synthesized composites.

Because `Core.MaybeUnformed(T)` requires `T: Core.UnformedInit`, destroying an
object of static type `Core.MaybeUnformed(T)` (which is not stripped as a
qualifier in `Core.SubobjectDestroy.Op`; instead, `SubobjectDestroy.Op` is a
no-op for `Core.MaybeUnformed(T)` and its `Core.Destroy.Op` executes the check)
always follows the _maybe unformed_ rule above, so
a variable or field of type `Core.MaybeUnformed(T)` is destroyed automatically
as long as it holds either a formed `T` or a representation in `T`'s unformed
representation set. `Core.MaybeUnformed(T)` itself implements
`Core.UnformedInit` directly (and `Core.UnformedHardenInit` when `T` does) by
delegating to `T`, and provides `Core.Destroy` through a `final match_first`
block in `Core` with a `"no_op"` arm for
`T: Core.UnformedInit & Core.TrivialDestroy` ahead of the
`T: Core.UnformedInit & Core.Destroy` arm (matching `const T`, so
`Core.MaybeUnformed(T)` has trivial destruction whenever `T` does, and otherwise
follows the _maybe unformed_ destruction rule above). It does not implement
`Core.IsUnformed`, `Core.UnformedInvalid`, or `Core.UnformedNoop`, and because
the root of `Core.MaybeUnformed(T)` is declared in `Core`, other libraries
cannot implement any of the six unformed-state interfaces for it. Containers
that
manage element lifetimes externally (such as `Core.Optional(T)` for arbitrary
`T`, or growable buffers) use raw storage rather than `Core.MaybeUnformed(T)`.

> **Note:** `DefaultOptionalStorage` in `core/prelude/types/optional.carbon`
> currently stores its payload as `var value: MaybeUnformed(T);` for arbitrary
> `T: Copy & Destroy`. Constraining `Core.MaybeUnformed(T)` to
> `T: Core.UnformedInit` requires moving that field to raw storage (or a
> compiler-internal storage type until Carbon's raw storage mechanism is
> designed).

For assignment, `Core.AssignWith(U)` always takes a formed target with fixed
signature `fn Op(ref self: Self, other: U);` (mirroring `Destroy.Op` and
avoiding special-case interface signature matching). To express uniform
assignment that works on both unformed and formed targets -- needed for types
without `Core.IsUnformed` such as `Core.Int(N)`, custom `UnformedNoop` types
with custom assignment logic, and any `Core.IsUnformed` type opting into a
custom branch-free implementation -- we introduce a safe interface
`Core.AssignUnformedWith(U)` (with the named constraint `Core.AssignUnformed`),
paired with two interfaces in `Core` that cannot be implemented outside their
`final match_first` blocks below (as with `Core.DefaultOrUnformed`):
`Core.AssignToUnformedWith(U)` (for assigning to unformed, maybe-unformed, or
`Core.MaybeUnformed(T)` targets) and `Core.AssignDefaultOrUnformedWith(U)` (for
assigning to uninitialized `var x: T;` targets in generics constrained only to
`Core.DefaultOrUnformed`). Not treating `Core.AssignWith` on
`Core.MaybeUnformed(T)` as initializing the target preserves substitution in
checked generics for blanket `impl`s of `AssignWith` over `T: type` while
preventing safe code from treating unformed targets as formed values; a `final`
`impl` forwards `Core.MaybeUnformed(T) as Core.AssignWith(U)` to
`T as Core.AssignToUnformedWith(U)` whenever the latter holds:

```carbon
package Core;

// Existing simple assignment for formed targets (unchanged).
interface AssignWith(U: type) {
  fn Op(ref self: Self, other: U);
}
constraint Assign { extend require impls AssignWith(Self); }

// Uniform assignment valid for both unformed and formed targets, leaving `self`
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
// `AssignUnformedWith`. A type may still specialize formed-target
// `AssignWith(U)` provided its observable behavior on formed targets is
// equivalent to whichever `AssignUnformedWith` `impl` applies.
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
// outside the `final match_first` block below; user-defined types customize
// unformed assignment through `AssignUnformedWith`.
interface AssignToUnformedWith(U: type) {
  require impls UnformedInit & AssignWith(U);
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}

final match_first {
  // 1. Direct uniform assignment (`Int(N)`, composites, assignable C++ types
  // with a synthesized unformed state, custom `UnformedNoop`, or `IsUnformed`
  // types opting into a custom branch-free implementation).
  impl forall [U: type, T: AssignUnformedWith(U)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      self.(T.impl(AssignUnformedWith(U).Op))(other);
    }
  }

  // 2. Cross-type uniform assignment when `U` implicitly converts to `T` (for
  // example, `var i: i32; i = 0;`).
  impl forall [T: AssignUnformed, U: ImplicitAs(T)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      self.(T.impl(AssignUnformedWith(T).Op))(other as T);
    }
  }

  // 3. `IsUnformed` fallback when `U` implicitly converts to `T` (including
  // `U == T` through `Core`'s identity `T as ImplicitAs(T)`). `other` is
  // evaluated before testing `IsUnformed(self)`. (`Copy` generalizes to `Move`
  // or `Copy` once move semantics are specified.)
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

  // 4. `UnformedNoop` fallback when `U` implicitly converts to `T`. Evaluates
  // and materializes `other as T` before destroying `self` (a no-op when
  // unformed) and initializing `self` from the materialized `T`. (`Copy`
  // generalizes to `Move` or `Copy` once move semantics are specified.) Types
  // whose formed `AssignWith(U)` is not observably equivalent to
  // destroy-then-initialize from `other as T` must implement
  // `AssignUnformedWith(U)` (matched in `impl` 1).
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
// whenever `T` implements `AssignToUnformedWith(U)` (under #5337, takes
// priority over overlapping non-`final` blanket `impl`s and rejects subsumed
// concrete `impl`s, without giving `AssignWith.Op` an `[[init(^self)]]`
// effect).
final impl forall [U: type, T: AssignToUnformedWith(U)]
    MaybeUnformed(T) as AssignWith(U) {
  fn Op(ref self: MaybeUnformed(T), other: U) {
    self.(T.impl(AssignToUnformedWith(U).Op))(other);
  }
}

// Assigns a `U` only to a place in the _uninitialized_ state (under
// `DefaultOrUnformed`), never to a _definitely unformed_ or _maybe unformed_
// (such as moved-from) place. It is an error to implement this interface
// outside the `final match_first` block below.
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
    // Under #5337, `T.impl(DefaultOrUnformed.ResultT)` remains symbolic here
    // because this `impl` overlaps the higher-priority `Default` `impl`;
    // whenever this `impl` is selected, `T` does not implement `Default` (since
    // `AssignToUnformedWith(U)` requires `AssignWith(U)` and this `impl`
    // requires `Destroy`), so `ResultT` is `MaybeUnformed(T)`.
    fn Op(ref self: T.impl(DefaultOrUnformed.ResultT), other: U)
        [[init(^self)]] {
      (&self unsafe as MaybeUnformed(T)*)
          ->(T.impl(AssignToUnformedWith(U).Op))(other);
    }
  }
}
```

`Core.AssignUnformedWith(U)` is a safe interface (after stripping any leading
`const`/`partial` qualifiers, the evaluated
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration)
of `Self` must have
a concrete non-`Core.MaybeUnformed` root type -- rejecting a type parameter `?`,
associated type, or `Core.MaybeUnformed(...)` as the root of `Self` at its
declaration, including blanket `impl`s over `T: Core.UnformedInit`, so
substitution in checked generics is preserved without proving that a constraint
can never hold for `Core.MaybeUnformed(...)`; this restriction is conservative
and can be relaxed in the future once `[[init(^self)]]` semantics and the
interaction with the `final` forwarding `Core.AssignWith` `impl` are specified):
its `self` parameter has static type `Core.MaybeUnformed(Self)`, so the type
system prevents the body from reading uninitialized non-`StructT` fields or
mutating `StructT` fields without using `unsafe as` to gain mutable access to a
read-only field (exact syntax provisional pending place-set mutability), and
verifies that `self` is initialized before returning (`[[init(^self)]]`). In
addition, `Core.AssignUnformedWith(U).Op` must not let any mutable
`Core.MaybeUnformed(Self)` pointer or reference derived from `self` escape the
call (enforced by the memory safety model's place-set and non-escaping rules
alongside `[[init(^self)]]`). That contract makes the `Core.AssignWith` blanket
`impl` sound even when called on an untracked `ref self: Self` (such as `*p` or
a reference returned by indexing a formed container): `self` starts formed,
cannot escape as a mutable
`Core.MaybeUnformed(Self)` pointer or reference, and is formed again on return
(while transitioning `self` to unformed during the call remains governed by the
pointer-invalidation rules below). Because it is an error to implement
`Core.AssignToUnformedWith(U)` outside those four `impl`s in `Core` (none of
which matches `U = Core.MaybeUnformed(T)` unless `T` explicitly implements safe
`AssignUnformedWith` verifying `[[init(^self)]]`), safe code cannot implement a
no-op initializing assignment or produce a formed `T` from an unformed
`Core.MaybeUnformed(T)` (even if another library defines a blanket `impl` such
as `impl forall [T: type] T as Core.AssignWith(Tag)` for a type `Tag` declared
in that library). In `impl` 3, materializing `new_val: T = other as T;` and
re-checking `Core.IsUnformed` before initializing `self` prevents initializing
`self` twice (and leaking the first value) if a user-defined `Core.ImplicitAs`
or `Core.Copy.Op` initializes `self` through an aliased pointer or reference;
the temporary and re-check may be elided only when `other` is already a
non-overlapping initializing expression of `T` or a bitwise copy. Both `impl`s 3
and 4 require `Core.Destroy & Core.Copy` (generalizing to `Core.Move` or
`Core.Copy` once move semantics are specified) because they may destroy `self`
and initialize `self` from a materialized temporary `new_val`; non-movable,
non-copyable types (such as self-referential types) must implement
`Core.AssignUnformedWith(U)` directly (matched in `impl` 1) to initialize `self`
in place. For a `Core.UnformedNoop` type that relies on `impl` 4, its formed
`Core.AssignWith(U)` must be observably equivalent to destroy-then-initialize
from `other as T`; otherwise the type must implement
`Core.AssignUnformedWith(U)` directly (matched in `impl` 1). Finally,
`Core.AssignDefaultOrUnformedWith(U)` is restricted to places in the
_uninitialized_ state, never _definitely unformed_ or _maybe unformed_ (such as
moved-from) places: if a concrete `T` implements both `Core.Default` and
`Core.UnformedInvalid`, the `Default` `impl` is selected, so calling it on a
moved-from place would invoke formed `Core.AssignWith` on an unformed `T`.

The dependencies among these blanket `impl`s are acyclic and terminating for
`impl` queries: for a non-`MaybeUnformed` type `T`, `AssignUnformedWith` is used
to satisfy both `T as AssignWith` and `T as AssignToUnformedWith`,
`T as AssignWith` is used to satisfy `T as AssignToUnformedWith` and
`T as AssignDefaultOrUnformedWith`, and `T as AssignToUnformedWith` is used to
satisfy both `T as AssignDefaultOrUnformedWith` and the `final` forwarding
`MaybeUnformed(T) as AssignWith`. Because matching `Core.MaybeUnformed(T)`
against `Core.MaybeUnformed(X)` strictly decreases the `Core.MaybeUnformed`
base-type count under Carbon's
[termination rule](/docs/design/generics/details.md#termination-rule), and
because `Core.MaybeUnformed(...)` itself never implements `AssignUnformedWith`,
`IsUnformed`, or `UnformedNoop` (so it can never satisfy
`AssignToUnformedWith`), the `final` forwarding `impl` terminates cleanly for
nested `Core.MaybeUnformed(...)` types as well; nor does it overlap `final impl`
declarations of `Core.AssignWith` on a user-defined type `MyType`, or subsume
non-`final` blanket `impl`s such as
`impl forall [T: type] T as Core.AssignWith(Tag)` under
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md). In
addition, `require impls` directly supplies `T impls AssignWith(U)` in checked
generics with no special constraint inference. Built-in types (`Core.Int(N)`,
floats, pointers, `bool`), copy-assignable C++ types with a synthesized unformed
state, and eligible composite types (tuples, structs, arrays, and `final`
nominal data classes with no vtable, no custom `Core.Destroy` implementation,
and no self-referential member relationships) whose every member `M` implements
`Core.AssignToUnformedWith(M)` and `Core.Copy` (generalizing to `Core.Move` or
`Core.Copy` once move semantics are specified) automatically implement
`Core.AssignUnformedWith(Self)`.

Because `other: T` in `AssignWith(T)` is a value binding (which does not consume
its argument), the `IsUnformed` and `UnformedNoop` fallback `impl`s above
require `U impls ImplicitAs(.Self)` (which for `U == T` holds when `T: Copy`).
Assignment for non-copyable, movable types (such as `Box(T)` and
`OptionalBox(T)`, or moving assignments such as `*p = ~x;`) will follow the same
pattern -- evaluating and materializing the right-hand side before testing
`IsUnformed(self)` or destroying `self` -- once consuming `var` assignment
parameters and move semantics are specified in separate proposals. Similarly,
`Core.MaybeUnformed(T)` does not support assigning another
`Core.MaybeUnformed(T)` in this proposal (preserving
[#257](/proposals/p000257-initialization-of-memory-and-variables.md#allow-assigning-an-unformed-object-to-another-unformed-object)'s
restriction on unformed-to-unformed assignment until move semantics are
specified).

With these interfaces, simple assignment `lhs = rhs;` (with `rhs: U`) resolves
its witnesses statically during type checking, evaluates `lhs`'s place and
evaluates `rhs` before selecting and executing the assignment, and uses two
cases in flow-sensitive checking based on `lhs`'s **post-`rhs`** flow state (so,
for example, `b = TakeAndMake(ref b);` does not call formed `Core.AssignWith`
after `rhs` leaves `b` unformed, and `y = InitAndMake(ref y);` does not directly
overwrite a `y` that `rhs` just initialized; see
[simple assignment semantics](/docs/design/assignment.md)):

-   When `lhs` has static type `T` and is either untracked (and so always
    formed) or has post-`rhs` flow state _definitely initialized_: calls
    `lhs.(T.impl(Core.AssignWith(U).Op))(rhs)` (which uses the blanket `impl`
    from `Core.AssignUnformedWith` unless `T` provides an observably equivalent
    specialized `Core.AssignWith(U)`).
-   Otherwise -- when `lhs` has static type `T` and its post-`rhs` flow state is
    _definitely unformed_, _maybe unformed_, or _uninitialized_, or when `lhs`
    has static type `Core.MaybeUnformed(T)`: materializes `rhs` before
    inspecting `lhs` (so an aliased move cannot leave `lhs` unformed after
    `IsUnformed` has already been tested), and dispatches through the
    `T as Core.AssignToUnformedWith(U)` witness -- or, only when `lhs` is in the
    _uninitialized_ state, through
    `T.impl(Core.AssignDefaultOrUnformedWith(U).Op)` (using `Core.AssignWith(U)`
    when concrete `T` selects `Core.Default` and `Core.AssignToUnformedWith(U)`
    when it selects `Core.UnformedInit`). The assignment is invalid if no `impl`
    matches (such as an `IsUnformed` or `UnformedNoop` type whose
    `AssignWith(U)` takes a `U` that cannot initialize `T`, such as
    `AssignWith(StringView)`). A successful assignment leaves a tracked target
    place _definitely initialized_. On a place whose post-`rhs` flow state is
    _definitely unformed_, skipping `Core.IsUnformed` or no-op destruction, or
    replacing a transitively synthesized `Core.AssignUnformedWith` call that
    performs only built-in, trivial, or bitwise member initialization (never a
    user-defined `Core.AssignUnformedWith`, a composite with a custom member
    `Core.AssignUnformedWith`, or a non-trivial C++ `operator=`), and directly
    initializing `lhs` from `rhs` (skipping the temporary copy and destruction)
    is a permitted elision; it is unspecified whether this elision occurs.
    Constructing a returned object directly in `lhs`'s storage is permitted only
    when `lhs` is _definitely unformed_ and `rhs` cannot read or write any place
    overlapping `lhs` (not even read-only, such as reading a participating
    `StructT` field through a read-only `Core.MaybeUnformed(T)` reference or
    pointer); otherwise `rhs` must be materialized into a separate temporary
    first.

In generic code constrained to `T: Core.UnformedInit` (without
`Core.IsUnformed`), destruction selects for each instantiation among the
`Core.IsUnformed` path, the member-wise composite path, and the
`Core.UnformedNoop`/direct no-op `Core.UnformedInit` path (using _definitely
initialized_ as the initial state for that instantiation when concrete `T`
selected `Core.Default` through `Core.DefaultOrUnformed`, with normal flow
transitions still applying afterward), while assignment to an unformed or
maybe-unformed target requires `T impls Core.AssignToUnformedWith(U)` (or
`T impls Core.AssignDefaultOrUnformedWith(U)` only for places in the
_uninitialized_ state in generics constrained only to `Core.DefaultOrUnformed`)
and dispatches through its interface witness.

> **Note:** In the toolchain today, assignment is a built-in operation rather
> than `Core.AssignWith`, `Core.AssignUnformedWith`,
> `Core.AssignToUnformedWith`, and `Core.AssignDefaultOrUnformedWith`. When
> `Core.AssignWith` is added to the prelude, these interfaces and blanket
> implementations will be added alongside it.

### Hardening the unformed state

In [build modes](/docs/design/safety/README.md#build-modes) with hardening
enabled (such as the release build mode), the compiler applies baseline
initialization hardening automatically. A type can also specify a dedicated
representation to use when hardening an unformed object, similar to how the
[partial class type](/docs/design/classes.md#partial-class-type) can initialize
an unformed virtual pointer to a null or poison vtable depending on the build
mode.

We distinguish three concepts for a type with an unformed state:

-   The _unformed representation set_ is the set of representations an object of
    the type may hold while unformed.
-   The _unformed value_ is the representation written by `UnformedInit`.
-   The _hardened unformed value_ is the representation written by
    `UnformedHardenInit` when hardening is enabled.

`IsUnformed` tests for membership in the unformed representation set rather than
equality with a single unformed value, so it recognizes both the normal and
hardened unformed values. Because whether hardening is applied can vary across
packages, libraries, or source files within the same program (or across sites in
a function), `IsUnformed` must recognize both values regardless of the build
mode of the code performing the check.

```carbon
package Core;

// Produces a hardened unformed representation of `Self`, initializing the
// fields in `StructT`.
unsafe interface UnformedHardenInit {
  require impls UnformedInit;
  private let StructT: type;
  fn Op() -> MaybeUnformed(Self);
}

// Specifies a constant hardened unformed representation of `Self`.
unsafe interface UnformedHarden {
  require impls UnformedInit;
  private let StructT: type;
  private let Value: StructT;
}

// Declared by the compiler for each implementing type at the first declaration
// of each `UnformedHarden` `impl` and defined at `UnformedHarden`'s definition,
// inheriting its `final` modifier, `forall` clause, and `match_first` block
// membership and order (just as the compiler synthesizes `UnformedInit` `impl`s
// from `UnformedInvalid` and `UnformedNoop`, so direct `UnformedHardenInit`
// `impl`s in other libraries do not conflict with a `final` blanket `impl` in
// `Core` under #5337):
//
//   unsafe impl forall [T: UnformedHarden] T as UnformedHardenInit {
//     where StructT = T.impl(UnformedHarden.StructT);
//     fn Op() -> MaybeUnformed(Self) {
//       return T.impl(UnformedHarden.Value) unsafe as MaybeUnformed(Self);
//     }
//   }
```

`UnformedHardenInit.StructT` (and `UnformedHarden.StructT`) has the same
restrictions (including the trivial-destructor requirement on constant
non-`MaybeUnformed` participating fields for `UnformedInvalid` types) and
built-in `unsafe as` conversion with `Core.MaybeUnformed(Self)` as
`UnformedInit.StructT`, and must also be a superset of
`UnformedInit.StructT`'s fields, since hardening may initialize more of the
object but never less. Neither `UnformedHardenInit` nor `UnformedHarden`
provides defaults, since customizing hardening only makes sense when specifying
a concrete hardened state. _Hardening_ an unformed object when the language
leaves it unformed means setting those fields to the result of
`UnformedHardenInit.Op`, along with any additional initialization (such as zero-
or pattern-filling) the compiler performs for security in the face of unsafe
code. Any automatic compiler fill must leave every byte of the resulting object
storage deterministically initialized -- including padding and any bytes inside
`StructT` fields that `Value` or `Op` leaves indeterminate (such as an
uninitialized `Core.MaybeUnformed` subobject or a trivially default-constructed
C++ member) -- and must never overwrite any byte initialized by `Value` or `Op`,
regardless of how `Op`'s result is returned (for example, pre-filling target
storage before constructing in place), so that `IsUnformed` continues to
recognize the object and `Op`'s invariants are preserved. Hardening happens only
when the language leaves an object unformed or uninitialized (never to fully
formed objects, and without replacing explicit calls to `UnformedInit.Op` in
user or library code), and there is no restriction on whether both
`UnformedInit.Op` and `UnformedHardenInit.Op` are called or only one.

The hardened value must be consistent with the type's unformed-state category:

-   A type implementing `UnformedInvalid` must harden to an invalid
    representation that is in its unformed representation set and recognized by
    `IsUnformed`.
-   A type implementing `UnformedNoop` must harden to a representation whose
    destruction is also a valid no-op (and compatible with any
    `AssignUnformedWith` implementation).

When a type implements `UnformedInvalid` without a prior custom `IsUnformed`
declaration (matching the `UnformedInvalid` `impl`'s full header before `as` --
both `forall` clause and `Self` type with matching parameter correspondence,
after normalizing an omitted inline `Self` to the enclosing class type), the
compiler declares `T as Core.IsUnformed` immediately at the first declaration of
the `UnformedInvalid` `impl`, inheriting its `final` modifier, `forall` clause,
and `match_first` block membership and order (satisfying the
[`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations)
so queries in the same file after `UnformedInvalid`'s first declaration never
poison lookup, and working the same way for classes declared in implementation
files). Any `UnformedHarden` or `UnformedHardenInit` implementation for a type
relying on synthesized `IsUnformed` (along with the `UnformedInvalid` definition
itself) must be both declared and defined in the **same file** as the type
declaration (for any type declared in an API file, whether public or `private`,
that same API file and never an implementation file (`.impl.carbon`), matching
[`impl` access rules](/docs/design/generics/details.md#access) so importing
files never observe a synthesized `IsUnformed` that misses a hardening `impl` or
its `StructT`/`Value`). Any `UnformedHarden` definition must appear after
`UnformedInvalid`'s first declaration (which provides the synthesized
`UnformedInit` `impl`; forward-declaring `UnformedHarden` earlier in the same
file is permitted per
[#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md),
declaring its synthesized `UnformedHardenInit` there and defining it when
`UnformedHarden` is defined), and both a forward-declared `UnformedInvalid`'s
own definition and any `UnformedHarden` definition must appear before
`IsUnformed` synthesis completes -- the earlier of the first point where
`IsUnformed.Op`'s definition is required (such as compile-time evaluation) and
the end of the declaring file, for both inline and out-of-line `UnformedInvalid`
`impl`s. (Because `Core.IsUnformed` has no associated constants and is already
forward-declared at `UnformedInvalid`'s first declaration, optional witness
lookup before flow-sensitive checking does not complete synthesis, keeping this
point identical in strict and permissive Carbon.) A later hardening declaration
(or deferred definition) in the defining library is an error, and other
libraries cannot declare hardening because all six unformed-state interfaces are
restricted to the defining library or `Core`:

-   If `UnformedInvalid.StructT` is non-empty with non-zero size, every field of
    `UnformedInvalid.StructT` has a unique object representation, uses built-in
    or synthesized `Core.Eq` (no user-defined `Core.Eq` on the field or
    transitively on its members), and has neither `Core.MaybeUnformed(...)` nor
    raw storage as either its `StructT` type or its declared field type on
    `Self`, and no overlapping hardening implementation exists for the type,
    synthesized `IsUnformed.Op` checks
    `(self unsafe as UnformedInvalid.StructT) == UnformedInvalid.Value`.
-   If `UnformedInvalid.StructT` meets those requirements and there is a single
    overlapping `UnformedHarden` implementation (matching the `UnformedInvalid`
    `impl`'s full header before `as` -- same `forall` clause and `Self` type
    with matching parameter correspondence, after normalizing an omitted inline
    `Self` -- and no overlapping direct `UnformedHardenInit` implementation)
    whose `StructT` fields also all meet those same requirements (including
    checking both each field's `StructT` type and its declared field type on
    `Self` against `Core.MaybeUnformed(...)` and raw storage), synthesized
    `IsUnformed.Op` checks both values
    (`UnformedInvalid.Value` and `UnformedHarden.Value`) using mandatory
    left-to-right short-circuiting `or`, evaluating the `UnformedInvalid` check
    before the `UnformedHarden` check. Within the `UnformedHarden` check, fields
    belonging to `UnformedInvalid.StructT` are compared before any
    hardened-only fields (present in `UnformedHarden.StructT` but not
    `UnformedInvalid.StructT`) with mandatory left-to-right short-circuiting
    `and` (rather than an unordered struct `==` or byte-wise comparison).
    Together, these short-circuiting rules ensure a hardened-only field is read
    only after the normal check returned `false` and the
    `UnformedInvalid.StructT` fields matched `UnformedHarden.Value`.
-   Otherwise -- including when any participating field of
    `UnformedInvalid.StructT` or `UnformedHarden.StructT` lacks a unique object
    representation, uses a user-defined `Core.Eq`, does not implement `Core.Eq`,
    or has `Core.MaybeUnformed(...)` or raw storage as either its `StructT` type
    or its declared field type on `Self` (preventing reads of uninitialized
    inactive fields on a formed object when `StructT` names an
    unsafe-compatible type such as `u64` for a `Core.MaybeUnformed(u64)` field),
    or when any overlapping (including conditional or more specialized)
    `UnformedHarden` or `UnformedHardenInit` implementation does not meet the
    requirements above -- synthesis is disabled (rather than calling a
    user-defined `Core.Eq` or missing a hardened representation), so
    `UnformedInvalid`'s `require impls IsUnformed` requires an explicit
    `unsafe impl` of `IsUnformed` forward-declared before `UnformedInvalid`.

Because `IsUnformed`, `UnformedHardenInit`, and `UnformedHarden` are all
`unsafe interface`s, maintaining consistency between custom implementations is
an unchecked safety requirement of the `unsafe impl` whose violation causes
undefined behavior (though the compiler may still diagnose violations on a
best-effort basis when `IsUnformed.Op(UnformedHardenInit.Op())` can be evaluated
at compile time).

We expect some code to fall back to unsafe initialization, especially around C++
interop or during a migration from existing C++ API designs. In these cases we
expect the compiler to do some amount of hardening automatically, to prevent any
bugs in that unsafe code from being as easily exploited, for example
[Clang's trivial auto variable initialization](https://clang.llvm.org/docs/ClangCommandLineReference.html#cmdoption-clang-ftrivial-auto-var-init).

When an unformed, maybe-unformed, or _uninitialized_ place escapes the scope
that tracks its initialization state (through a pointer, reference, or escaping
`Core.MaybeUnformed(T)` initializer), or reaches any `unsafe as` cast (including
`unsafe as T` casts on `Core.IsUnformed` types, so hardened unformed values such
as `0xAAAA_AAAA_AAAA_AAAA` and non-participating field fills are still written
when a bug reaches that cast in a release build), an explicit non-`const` C++
`T&`/`T*` call in permissive Carbon, or another unchecked formed use in
permissive Carbon, the compiler cannot know at the
escape, cast, or unchecked formed-use site whether the object is already formed
and cannot mutate a possibly formed object there. Instead, initialization
hardening is applied at the unformed initialization sites (such as `var x: T;`)
that can reach such an escape, unchecked cast, or unchecked formed use, so that
if the object is still unformed when accessed, its storage holds a deterministic
hardened representation.

> **Future work:** Specify how the compiler determines which unformed
> initialization sites require initialization hardening (both within a function
> and across call boundaries, including whether runtime explicit calls to
> `T.impl(Core.UnformedInit.Op)()` should participate in flow-sensitive
> hardening while compile-time `Value` constants remain unhardened) once the
> memory safety model's flow-sensitive checking and safety effects are
> finalized.

### Flow-sensitive restrictions on objects that might be unformed

A local variable declared inside a function body without an explicit initializer
starts out _definitely unformed_ when its type is `Core.MaybeUnformed(...)` or a
concrete type implementing `Core.UnformedInit` without `Core.Default`, _maybe
unformed_ when its type is a symbolic (generic or dependent) type implementing
`Core.UnformedInit` without statically implementing `Core.Default`, or in the
_uninitialized_ state in generic code constrained only to
`Core.DefaultOrUnformed`:

```carbon
var object: SomeType;
```

> **Future work:** We also expect to add operations to Carbon that put objects
> into this state without a declaration, as we would like to use unformed state
> for non-destructively-moved-from objects as well, but those will come in
> subsequent proposals.

Carbon's memory safety model is planned to include flow-sensitive checking, and
this proposal states its unformed-state rules in that model's terms, leaving the
model itself to a proposal focused on safety. We expect the details, and
particularly the syntax, to change.

Every object has a _place_. Alongside properties of a place that are fixed, such
as its static type, a place carries state that varies from one point in a
function to the next, including whether it is initialized. At each program
point, a place is in one of three primary states -- _definitely initialized_,
_definitely unformed_, or _maybe unformed_ -- plus the _uninitialized_ state
used only when checking generic `var x: T;` constrained only to
`Core.DefaultOrUnformed`. Where control flow merges two distinct primary states,
the result is _maybe unformed_ (merging _uninitialized_ with _definitely
initialized_ remains _uninitialized_ until assigned on all paths). Any operation
that creates an untracked mutable alias or performs a partial write on a place
whose declared type implements `Core.UnformedInit` also transitions the place to
_maybe unformed_ -- including mutating a place that is
not _definitely initialized_ through `x unsafe as T`, forming a mutable
`Core.MaybeUnformed(T)*` pointer or local mutable `ref Core.MaybeUnformed(T)`
alias with `unsafe as`, passing a non-escaping `ref Core.MaybeUnformed(T)`
argument without an initialization effect, or mutating a participating `StructT`
field on a `Core.MaybeUnformed(T)` place after using `unsafe as` to gain mutable
access to the read-only field -- so that a newly initialized object cannot have
its destructor skipped and a formed place written with an unformed field cannot
safely convert back with `as T`. (As an exception, mutating or forming an
escaping mutable pointer or reference to a place in the _uninitialized_ state
through `x unsafe as T` keeps its flow state _uninitialized_ during generic
checking -- since `T` is not statically known to implement `Core.UnformedInit`,
so `Core.MaybeUnformed(T)` cannot be formed and a `ref T` is not permitted to
leave a `Core.Default`-initialized `T` unformed -- while transitioning the
run-time initialization state of a `Core.UnformedInit`-only instantiation from
_definitely unformed_ to _maybe unformed_, disabling _definitely unformed_
destructor-skip and direct-initialization elisions.) When `unsafe as` is used on
a tracked place whose own declared type does not implement `Core.UnformedInit`
(such as a safe adapter with a custom `Core.Destroy`), the place remains
_definitely initialized_ (since it has no unformed destruction or
`Core.AssignToUnformedWith` rule) and restoring it to a formed value before any
observation or destruction is part of `unsafe as`'s unchecked safety
requirement. When a mutable `Core.MaybeUnformed(T)` pointer, reference, or alias
is formed with `unsafe as`
(including from an untracked `T*` or by removing `const` from a read-only
`Core.MaybeUnformed(T)` pointer or reference), the caller must not use it to
leave the underlying place (whether a tracked or untracked `T`, or a tracked
`Core.MaybeUnformed(T)`) unformed **while** that place is treated as _definitely
initialized_ (whether already formed or later transitioned to _definitely
initialized_ by re-initialization or an initialization effect), nor to
initialize it while it is still treated as _definitely unformed_ (for example,
after removing `const` without transitioning the place to _maybe unformed_). For
a place `y` of static type `Core.MaybeUnformed(T)`, safely forming a mutable
`Core.MaybeUnformed(T)*` pointer (such as `&y`) or mutable `ref` alias, or
passing `ref y` to an escaping `ref Core.MaybeUnformed(T)` parameter, is
governed by the memory safety model's place-set and alias tracking rules: `y`
must either be treated as untracked while that mutable alias may be live
(resuming as _maybe unformed_ once it is no longer live), or be transitioned to
_maybe unformed_ across any operation that may write through the alias, so an
aliased write cannot leave `y` unformed while `y` is treated as _definitely
initialized_ (or initialize `y` while `y` is treated as _definitely unformed_).

Flow-sensitive state is computed after type checking, so it cannot participate
in static types, overload resolution, or argument deduction. For simple
assignment, type checking resolves `T as Core.AssignToUnformedWith(U)`
(required) when the target has static type `Core.MaybeUnformed(T)`, resolves
only `T as Core.AssignWith(U)` for an untracked non-`MaybeUnformed` `T` target
(such as `*p = rhs;` or a reference returned by indexing a formed container),
and for a statically tracked non-`MaybeUnformed` `T` target resolves
`T as Core.AssignWith(U)` and optionally resolves
`T as Core.AssignToUnformedWith(U)` (when `T` statically satisfies
`Core.UnformedInit`) or `T as Core.AssignDefaultOrUnformedWith(U)` (when `T`
statically satisfies `Core.DefaultOrUnformed` without statically satisfying
`Core.Default` or `Core.UnformedInit`) without error when absent; likewise, any
statically available `Core.IsUnformed` witness that may be needed for
destruction or implicit fail-stop checks in permissive Carbon is resolved
optionally (without error when absent, and without completing deferred
`IsUnformed.Op` synthesis; see
[Hardening the unformed state](#hardening-the-unformed-state)) before
flow-sensitive checking. Both the guard queries (`Core.Default`,
`Core.UnformedInit`, `Core.DefaultOrUnformed`) and the optional pre-flow witness
lookups (`AssignToUnformedWith`, `AssignDefaultOrUnformedWith`, `IsUnformed`)
poison later `impl`s in the same file on both present and absent results under
the
[`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations)
(so out-of-line `Default`, `UnformedInit`, `UnformedNoop`, `UnformedInvalid`,
`IsUnformed`, and `AssignUnformedWith` `impl`s must be forward-declared before
earlier statically tracked assignments or destructions in the same file,
including inline method bodies; note that `toolchain/check/impl_lookup.cpp`
currently poisons only present results and will need absent-result poisoning
for these queries). Destruction in `T:
Core.UnformedInit` or `Core.DefaultOrUnformed` generics without statically
satisfying `Core.IsUnformed` selects for each instantiation, independent of
flow-sensitive checking. Flow-sensitive checking then selects between the
assignment witnesses, inserts any required `Core.IsUnformed` checks, and
diagnoses invalid uses:

-   A place declared with a non-`MaybeUnformed` type `T` has static type `T`
    throughout its lifetime. Direct formed uses of such a place include reading
    its value, passing it as a `ref T` argument, taking its address `&x`, and
    executing `return var;` on a `returned var` of non-`MaybeUnformed` type `T`
    (note that because `return var;` takes no expression and returning an
    expression is disallowed while a `returned var` is in scope per
    [`returned var`](/docs/design/control_flow/return.md#returned-var),
    `return var;` cannot be bypassed directly with `unsafe as T`; when
    disallowed below, copyable -- or, once supported, movable -- types must
    instead use a plain `var` and `return r unsafe as T;`, while non-copyable
    types must be initialized on all paths or wait for a future
    flow-state-updating assertion, initialization safety effect, or `unsafe`
    return/assumption form):
    -   When its flow state is _definitely initialized_, it may be used directly
        as a `T` with no run-time check.
    -   When its flow state is _definitely unformed_ (or _uninitialized_), using
        it directly as a formed `T` is always a
        compile-time error (unless explicitly bypassed with `unsafe as T`, or,
        for a _definitely unformed_ place in permissive Carbon, passed to an
        explicit non-`const` C++ `T&` or `T*`
        [parameter](#passing-unformed-objects-into-c-code) -- never the object
        parameter `self` / `this`).
    -   When its flow state is _maybe unformed_, using it directly as a formed
        `T` is a compile-time error in
        [strict Carbon](/docs/design/safety/README.md#safety-modes) for **all**
        types -- regardless of whether `T` implements `Core.IsUnformed` --
        unless explicitly bypassed with `unsafe as T` (see
        [alternatives](#implicit-run-time-coreisunformed-checks-in-strict-carbon)).
        This uniformly rejects missing-branch initialization, uses after a
        `[[move_from(...)]]` call (see below), and uninitialized uses of
        symbolic `T: Core.IsUnformed` locals (such as `fn F(generic T:
        Core.IsUnformed & Core.Destroy) { var x: T; Use(x); }`).
    -   In [permissive Carbon](/docs/design/safety/README.md#safety-modes),
        using a _maybe unformed_ place directly as a formed `T` is permitted
        without `unsafe as T` for all types. This applies only to direct formed
        uses of the place itself within the current function (including reads
        such as `Use(self.f)`, `ref T` arguments, `&x`, and `return var;`), not
        to implicitly letting a temporarily unformed `T` field become observable
        on return or through a call with transitive access to its enclosing
        object. When `T impls Core.IsUnformed` holds statically, the use is
        guarded by an implicit local fail-stop `Core.IsUnformed` check (unless
        that use is bypassed with `unsafe as T`, or passed to an explicit
        non-`const` C++ `T&` or `T*`
        [parameter](#passing-unformed-objects-into-c-code) -- never the object
        parameter `self` / `this` -- which skips the check beforehand). A
        passing implicit check does not change
        the flow state; the place remains _maybe unformed_ (so flow state,
        assignment, and destruction remain unaffected, and moving the code to
        strict Carbon still requires `unsafe as T` or a future explicit check).
        Permissive Carbon includes this implicit check because `Core.IsUnformed`
        has no side effects and the check is local to the function, so it is
        expected to be cheap in practice and optimizers may elide redundant
        checks when no intervening operation can modify the place (including
        through an alias). When `T impls Core.IsUnformed` does not hold
        statically (including member-wise composites without whole-object
        `Core.IsUnformed`), the use is unchecked and triggers initialization
        hardening at the unformed initialization sites that can reach it. Note
        that a symbolic or dependent local statically satisfying
        `Core.UnformedInit` without statically satisfying `Core.Default` (such
        as `T` or `T*`) starts _maybe unformed_ and therefore compiles in
        permissive Carbon if used before initialization, fail-stopping on
        non-`Default` instantiations when `T impls Core.IsUnformed` holds
        statically and otherwise executing unchecked with initialization
        hardening.
    -   While _definitely unformed_ or _maybe unformed_ without `unsafe as`, the
        place may be assigned to (when `T impls Core.AssignToUnformedWith(U)`,
        making it _definitely initialized_), destroyed, or converted from `T` to
        `Core.MaybeUnformed(T)` using the built-in reference conversion (a
        read-only reference, including to bind a `Core.MaybeUnformed(T)` value
        parameter, or a non-escaping mutable `ref` call argument whose
        underlying tracked place's declared type (through any local `let ref`
        aliases and safe-adapter casts) implements `Core.UnformedInit` -- never
        `Core.ImplicitAs` or forming a `T` value expression, which require a
        formed `T`) so that it is restricted to `Core.MaybeUnformed(T)`'s safe
        API. When a place is _definitely unformed_ (not _maybe unformed_) and
        its type is a member-wise synthesized composite (tuple, struct, array
        with built-in constant-index element tracking, or `final` nominal data
        class with no vtable and no custom `Core.Destroy` implementation), it
        may also be initialized member-by-member with independent per-member
        flow tracking and per-member early-exit destruction (becoming
        _definitely initialized_ once all members are initialized; whole-object
        `Core.MaybeUnformed(T)` conversion is disallowed while members have
        mixed states because a composite `Core.MaybeUnformed(T)` place cannot
        express per-member tracking). Classes with a custom `UnformedInit` do
        not allow safe member-by-member initialization while unformed.
-   A place whose _static type_ is `Core.MaybeUnformed(T)` (such as a local,
    field, parameter, or dereferenced `Core.MaybeUnformed(T)*` pointer) is
    always usable at type `Core.MaybeUnformed(T)` regardless of its flow state.
    The _definitely initialized_ state proves only that a place holds a formed
    value of its declared type with at most one outer `Core.MaybeUnformed` layer
    removed:
    -   A local `var y: Core.MaybeUnformed(T);` without an initializer always
        invokes `T.impl(Core.UnformedInit.Op)()` (plus hardening when enabled,
        never `Core.Default`) and starts _definitely unformed_.
    -   A local `var y: Core.MaybeUnformed(T) = expr;` starts _definitely
        initialized_ **only** when `expr` initializes a formed `T` converted
        through the built-in `T -> Core.MaybeUnformed(T)` conversion or `Core`'s
        `final` `T: Core.Copy & Core.UnformedInit`
        `Core.ImplicitAs(Core.MaybeUnformed(T))` blanket `impl` (never a
        user-defined `Core.ImplicitAs`, which could return an unformed value),
        or when `expr` is a tracked _definitely initialized_
        `Core.MaybeUnformed(T)` transferred without invoking a user-defined
        `Core.Copy` or `Core.ImplicitAs` (preventing a safe user-defined
        `impl Core.MaybeUnformed(T) as Core.Copy` from returning an unformed
        value while `y` is treated as _definitely initialized_). It starts
        _definitely unformed_ when initialized directly from
        `T.impl(Core.UnformedInit.Op)()` (or
        `T.impl(Core.UnformedHardenInit.Op)()`), and _maybe unformed_ otherwise.
        A `var` or `ref` parameter of static type `Core.MaybeUnformed(T)` starts
        _maybe unformed_.
    -   Any `Core.MaybeUnformed(U)` place reached through another place --
        including a field or element declared `Core.MaybeUnformed(U)` on a
        formed object (such as `self.ptr` on `OptionalBox`), a safe-adapter cast
        from an adapter of `Core.MaybeUnformed(U)` to `Core.MaybeUnformed(U)`,
        or the result of safe `as Core.MaybeUnformed(U)` on a _definitely
        initialized_ `Core.MaybeUnformed(Core.MaybeUnformed(U))` -- starts
        _maybe unformed_ (never inheriting the outer place's _definitely
        initialized_ state) unless that inner place has itself been
        independently initialized with a formed `U`; any operation that may
        write an overlapping outer place (including passing it to a mutable
        `ref` parameter or writing through an alias) invalidates all deeper
        per-place initialization proofs.
    -   Assigning a formed value `rhs: U` through
        `T as Core.AssignToUnformedWith(U)` leaves a tracked place _definitely
        initialized_.
    -   `Core.MaybeUnformed(T)` does not implement `Core.As(T)`, and built-in
        `as T` strips only a single outer `Core.MaybeUnformed` layer and is
        permitted if and only if the operand is a tracked place that
        flow-sensitive checking proves is _definitely initialized_ (compile-time
        error otherwise in both strict and permissive Carbon, even when `T`
        implements `Core.IsUnformed`, without changing the operand's static
        type, overload resolution, or deduction; when `T` is itself
        `Core.MaybeUnformed(U)`, the resulting `Core.MaybeUnformed(U)`
        expression starts _maybe unformed_). Any conversion of a _definitely
        unformed_, _maybe unformed_, or untracked `Core.MaybeUnformed(T)` to `T`
        requires `unsafe as T`.

A function that initializes an argument or leaves a formed argument unformed
declares that effect in its signature. Safe conversion of a mutable `ref T` to
`ref Core.MaybeUnformed(T)` is restricted to **non-escaping** function-call
arguments referring to tracked places whose underlying declared type (resolved
through any local `let ref` aliases and safe-adapter casts) implements
`Core.UnformedInit` (leaving the exact place-set and safety effect enforcement
of non-escaping and `move_from` to future memory safety proposals). An
initialization safety effect on a `ref Core.MaybeUnformed(T)` parameter proves
only a formed `T` (one outer `Core.MaybeUnformed` layer): passing a tracked
argument whose static type is `Core.MaybeUnformed(T)` directly transitions it to
_definitely initialized_ if the callee declares an initialization effect on it
(invalidating any deeper proofs on inner `Core.MaybeUnformed` layers), and
_maybe unformed_ otherwise; passing a tracked argument of static type `T`
converted to `ref Core.MaybeUnformed(T)` transitions it to _definitely
initialized_ if the callee declares an initialization effect on it and `T` is
not a `Core.MaybeUnformed` type, and leaves it _maybe unformed_ otherwise
(including when `T` is itself `Core.MaybeUnformed(U)`, since a formed
`Core.MaybeUnformed(U)` may hold an unformed `U`). Taking the address `&x` of a
variable `x` of static type `T` always has static type `T*` (so it follows the
formed-use rules above when `x` is not _definitely initialized_). Forming a
mutable
`Core.MaybeUnformed(T)*` pointer from `T` (including `&(x unsafe as
Core.MaybeUnformed(T))` and `T*` -> `Core.MaybeUnformed(T)*`), binding a local
mutable `ref Core.MaybeUnformed(T)` alias to `T`, converting a mutable reference
whose underlying tracked place's declared type does not implement
`Core.UnformedInit` (such as a safe adapter with a custom `Core.Destroy`,
including through local `let ref` aliases or chained safe adapters), or
converting an untracked mutable reference (such as `*p` for `p: T*` or a
reference returned by indexing a formed container) to a mutable
`Core.MaybeUnformed(T)` all require `unsafe as` (and, on a tracked place `x`
whose declared type implements `Core.UnformedInit`, transition `x` to _maybe
unformed_; a tracked place whose own declared type lacks `Core.UnformedInit`
stays _definitely initialized_ and must be restored to a formed value before
observation or destruction), because under non-exclusive mutable pointers a safe
escaped `Core.MaybeUnformed(T)*` could otherwise leave `x` unformed again while
`x` is treated as _definitely initialized_ (or run a custom `Core.Destroy` on
unformed storage). Using a placeholder syntax for declared effects:

```carbon
// Definitely initializes the place `i` refers to.
fn Init(ref i: Core.MaybeUnformed(i32)) [[init(^i)]];

// May leave the place `i` refers to unformed.
fn MoveFrom(ref i: i32) [[move_from(^i)]];

fn Run() {
  var i: i32;
  // ❌ Error: `^i` is definitely unformed.
  i += 1;
  Init(ref i);
  // ✅ `^i` is definitely initialized.
  i += 1;
  MoveFrom(ref i);
  // ❌ Error in strict Carbon: `^i` is maybe unformed.
  i += 1;
  i = 0;
  // ✅ Simple assignment also makes `^i` definitely initialized.
  i += 1;
}
```

> **Future work:** Extend safety effects to support conditional initialization
> (for example, a function that initializes an output parameter only when it
> returns `true`). Until conditional initialization effects are supported,
> callers of such functions must use `unsafe as` in strict Carbon (or to convert
> a place of static type `Core.MaybeUnformed(T)` to `T` in either mode).
>
> **Future work:** Introduce a safe way to use an explicit assertion to update a
> tracked place's flow state -- for example, asserting that a place is not
> unformed using `Core.IsUnformed` (testing that `Core.IsUnformed.Op` returns
> `false`) so that the assertion has the `[[init(^x)]]` effect and transitions
> the place to _definitely initialized_ (both for a _maybe unformed_ local
> `x: T`, including a `returned var` or a variable initialized in a loop known
> to be non-empty or a correlated-flag branch, and for a tracked
> `Core.MaybeUnformed(T)`, enabling subsequent `as T` without `unsafe as`). To
> be sound in safe code, such an assertion must remain an active fail-stop check
> in all build modes, including release builds (unlike a debug-only assertion),
> and follow the same tracked-place, non-escaping, and alias tracking rules as
> `[[init(^x)]]` -- in particular, a `Core.MaybeUnformed(T)` (or read-only)
> place cannot remain _definitely initialized_ across a potentially aliasing
> mutable write that could leave it unformed. Whether this is spelled as a
> language-level assertion form or a library helper with `[[init(^x)]]` -- along
> with deduction on `T` versus `Core.MaybeUnformed(T)`, how a library helper
> satisfies `[[init(^x)]]` (through a built-in or `unsafe` flow-state operation
> relying on `Core.IsUnformed`'s contract), whether it can operate on read-only
> places without requiring a mutable `ref`, and whether _definitely unformed_
> inputs are rejected at compile time or fail-stop unconditionally -- is left to
> a future proposal alongside dynamic branching forms such as `if let`.

When the compiler cannot prove that an object is initialized, `unsafe as` serves
as the explicit escape hatch, either bypassing the flow check on an unformed or
maybe-unformed place of type `T` (`x unsafe as T`) or converting an expression
of static type `Core.MaybeUnformed(T)` to `T` (including for references and
pointers). When the object was left unformed by the language (as opposed to an
explicit call to `Core.UnformedInit.Op`) and is still unformed at run time,
[hardening](#hardening-the-unformed-state) ensures its storage holds a
deterministic hardened representation.

This results in a restrictive model in strict Carbon that requires either
initialization, explicit code handling unformed values with
`Core.MaybeUnformed`, or `unsafe`. We suggest treating that as _experimental_
and revisiting it based on experience, as we expect to add explicit safe
run-time checks (such as the flow-state-updating assertion above) and may also
consider relaxing the rule in more cases, especially around C++ interop.

These rules also constrain fields and concurrent access:

-   A field whose type is `T` may be temporarily unformed only within a window
    that no other code can observe, which means it must be formed again before
    calling anything with transitive access to it and before the function
    returns. A field that can be observed while unformed must be declared as
    `Core.MaybeUnformed(T)` instead.
-   An atomic type must not have an unformed state at all. No local analysis can
    establish that another thread did not observe the object while it was
    unformed, so such a type must not implement these interfaces.

Under Carbon's memory safety model, transitioning a formed place to unformed
**permanently** invalidates all existing pointers, references, and immutable
borrows overlapping that place (including pointers into owned data such as heap
allocations and local pointers tracked by flow-sensitive checking), so an
aliased `T*` cannot observe an unformed object as formed; re-initializing the
place later does not make previously invalidated pointers or references valid
again.

> **Note:** Carbon's principle on
> [low context sensitivity](/docs/project/principles/low_context_sensitivity.md#flow-sensitive-typing)
> sets a high bar for flow-sensitive typing, on the grounds that the type of a
> name changing based on surrounding `if` statements is too subtle.
> Flow-sensitive initialization tracking does not change the static type of a
> variable: a variable declared with type `T` has static type `T` throughout its
> scope, and the flow state only determines validity along with choosing between
> the pre-resolved assignment witnesses for formed and unformed targets,
> run-time `Core.IsUnformed` checks (for destruction and, in permissive Carbon,
> direct formed uses of _maybe unformed_ places), and permitted elisions (direct
> initialization and destructor elision).

### Putting all this together for our use cases

For `bool` and `T*`, the following examples use class types with private integer
fields for illustration; in practice, these types are provided by the toolchain:

```carbon
// Imagined pseudo-implementation of `bool` for illustration.
class Bool {
  fn True() -> Bool { return {.value = 1}; }
  fn False() -> Bool { return {.value = 0}; }

  private var value: i8;

  unsafe impl as Core.UnformedInvalid {
    where StructT = {.value: i8};
    where Value = {.value = -1};
  }
}

// Imagined pseudo-implementation of `T*` for illustration.
class Ptr(T: type) {
  private var value: u64;

  // Parameterized types mark unformed-state `impl`s `final` so their
  // associated `StructT` is statically known rather than symbolic.
  final unsafe impl as Core.UnformedInvalid {
    where StructT = {.value: u64};
    where Value = {.value = 0};
  }

  // For illustration, we also give pointers a hardened constant, using the
  // `0xAAAA_AAAA_AAAA_AAAA` pattern from LLVM's pattern initialization.
  final unsafe impl as Core.UnformedHarden {
    where StructT = {.value: u64};
    where Value = {.value = 0xAAAA_AAAA_AAAA_AAAA};
  }
}
```

`Box(T)` builds on `Ptr(T)` above, adding a non-trivial destructor:

```carbon
class Box(T: type) {
  private var ptr: Ptr(T);

  // Forward-declare `IsUnformed` before `UnformedInvalid` (which requires it),
  // since a `Core.MaybeUnformed` field disables `IsUnformed` synthesis.
  final unsafe impl as Core.IsUnformed;

  // With reflection, we could potentially provide an automatic
  // way of delegating to a member, but spelling it out for now.
  final unsafe impl as Core.UnformedInvalid {
    where StructT = {.ptr: Core.MaybeUnformed(Ptr(T))};
    where Value = {.ptr = Ptr(T).impl(Core.UnformedInit.Op)()};
  }

  final unsafe impl as Core.UnformedHarden {
    where StructT = {.ptr: Core.MaybeUnformed(Ptr(T))};
    where Value = {.ptr = Ptr(T).impl(Core.UnformedHardenInit.Op)()};
  }

  // Delegating to the member's own test is both necessary and cheaper.
  final unsafe impl as Core.IsUnformed {
    fn Op(self: Core.MaybeUnformed(Self)) -> bool {
      // `self.ptr` has type `Core.MaybeUnformed(Ptr(T))`, so we invoke
      // `Ptr(T)`'s `Core.IsUnformed.Op` directly.
      return self.ptr.(Ptr(T).impl(Core.IsUnformed.Op))();
    }
  }

  fn Reset(ref self: Core.MaybeUnformed(Self), var rhs: Box(T))
      [[init(^self)]] {
    if (not self.(Self.impl(Core.IsUnformed.Op))()) {
      // This is a fully formed object, so it has to be destroyed before its
      // storage is reused. Manually calling `Core.StaticDestroy` (#7362;
      // currently spelled `Core.SelfDestruct` in `core/prelude/destroy.carbon`)
      // is itself an unsafe operation.
      Core.StaticDestroy(ref (self unsafe as Self));
    }

    // Imagined syntax to directly re-initialize storage, not part of this
    // proposal. `~rhs` moves out of `rhs`, leaving it unformed.
    let ref storage: ??? = self unsafe as ???;
    raw_init storage = ~rhs;
  }

  // The destructor says nothing about unformed state. The language
  // tests `IsUnformed` before destroying and skips this when it holds.
  impl as Core.Destroy {
    fn Op(ref self: partial Self) {
      SomeDeallocationFunction(self.ptr);
    }
  }
}
```

An integer type `Int(N)` has no unused bit pattern to test for an unformed
state, so it implements `Core.UnformedNoop` instead (shown here with a private
field rather than an adapter to make the struct conversions explicit):

```carbon
class Int(N: Core.IntLiteral) {
  // Prelude-internal integer representation.
  private var value: MakeInt(N);

  // The unformed state writes no fields, because our destructor is trivial.
  final unsafe impl as Core.UnformedNoop {
    where StructT = {};
    where Value = {};
  }

  // But we might harden the integer to zero.
  final unsafe impl as Core.UnformedHarden {
    where StructT = {.value: MakeInt(N)};
    where Value = {.value = (0 as Int(N)).value};
  }

  // Implementing `Core.AssignUnformedWith(Int(N))` provides uniform
  // assignment for both unformed and formed targets (and automatically supplies
  // `Int(N) as Core.AssignWith(Int(N))` through the prelude blanket `impl`).
  // Nothing needs destroying first, as the destructor is always trivial.
  impl as Core.AssignUnformedWith(Int(N)) {
    fn Op(ref self: Core.MaybeUnformed(Self), other: Int(N)) [[init(^self)]] {
      // Imagined syntax to directly re-initialize storage, not part of
      // this proposal.
      let ref storage: ??? = self unsafe as ???;
      raw_init storage = {.value = other.value};
    }
  }
}
```

`OptionalBox(T)` uses the unformed state of `Box(T)` to represent its empty
state. Because that bit pattern is a valid value of `OptionalBox(T)`,
`OptionalBox(T)` cannot implement `Core.UnformedInvalid`, and instead implements
`Core.UnformedNoop`:

```carbon
class OptionalBox(T: type) {
  fn Make(var ptr: Box(T)) -> Self {
    return {.ptr = ~ptr};
  }
  fn MakeEmpty() -> Self {
    // Works for any type with an unformed state, not just `Box(T)`.
    return {.ptr = Box(T).impl(Core.UnformedInit.Op)()};
  }

  private alias PtrT = Core.MaybeUnformed(Box(T));

  private var ptr: PtrT;

  // Note that this isn't invalid, just a noop.
  final unsafe impl as Core.UnformedNoop {
    where StructT = {.ptr: PtrT};
    where Value = {.ptr = Box(T).impl(Core.UnformedInit.Op)()};
  }

  // No destructor is needed. The `ptr` member has type
  // `Core.MaybeUnformed(Box(T))`, so destroying it already tests whether it
  // holds a formed pointer. Move-based assignment (such as `AssignUnformedWith`
  // taking a consuming `var` parameter) is left to Carbon's move-assignment
  // design.
}
```

For example, `Optional(T*)` in `core/prelude/types/optional.carbon` currently
uses compiler builtins to construct and test for a null pointer:

```carbon
// Current implementation in `core/prelude/types/optional.carbon`.
package Core library "prelude/types/optional";

private fn PointerIsNull[T: type](value: MaybeUnformed(T*)) -> bool
    = "pointer.is_null";
private fn MakeUninitializedOptionalPointer(generic T: type)
    -> MaybeUnformed(T*) = "make_uninitialized";

final impl forall [T: type] T* as OptionalStorage
    where .Type = MaybeUnformed(T*) {
  fn None() -> MaybeUnformed(T*) = "pointer.make_null";
  fn Some(self) -> MaybeUnformed(T*) {
    returned var result: MaybeUnformed(T*) =
        MakeUninitializedOptionalPointer(T);
    result unsafe as T* = self;
    return var;
  }
  fn Has(value: MaybeUnformed(T*)) -> bool {
    return not PointerIsNull(value);
  }
  fn Get(value: MaybeUnformed(T*)) -> T* {
    return value unsafe as T*;
  }
  fn Copy(value: MaybeUnformed(T*)) -> MaybeUnformed(T*) = "primitive_copy";
}
```

Once types such as `T*` and `bool` implement `UnformedInvalid` (and thus
`UnformedInit` and `IsUnformed`), `OptionalStorage` no longer needs
pointer-specific builtins -- a single implementation reusing the unformed state
generalizes to every `T: Copy & IsUnformed` (prioritized ahead of the default
discriminator storage in `match_first`):

```carbon
package Core library "prelude/types/optional";

impl forall [T: Copy & IsUnformed] T as OptionalStorage {
  where Type = MaybeUnformed(T);
  fn None() -> MaybeUnformed(T) {
    return T.impl(UnformedInit.Op)();
  }
  // Relies on `Core`'s `final` `ImplicitAs` blanket from `T`.
  fn Some(self) -> MaybeUnformed(T) { return self; }
  fn Has(value: MaybeUnformed(T)) -> bool {
    return not value.(T.impl(IsUnformed.Op))();
  }
  fn Get(value: MaybeUnformed(T)) -> T {
    return value unsafe as T;
  }
  fn Copy(value: MaybeUnformed(T)) -> MaybeUnformed(T) {
    if (value.(T.impl(IsUnformed.Op))()) {
      return T.impl(UnformedInit.Op)();
    }
    return (value unsafe as T).(package.Copy.Op)();
  }
}
```

Only `Get` and the formed branch of `Copy` still require `unsafe as`, because
the precondition that `Has` returned `true` (or `IsUnformed` returned `false`)
is not tracked in the type system.

Several of the examples above also depend on operations that will be specified
in separate proposals:

-   Invoking the destructor on objects
-   Moving objects (including consuming `var` parameters for assignment of
    non-copyable, movable types)
-   Turning an object into raw storage
-   Initializing raw storage with a new value

## C++ interop

### C++ types and unformed state

Providing an unformed state for non-polymorphic C++ types (those without virtual
functions or virtual bases), where safe, allows them to be used in uninitialized
local variable declarations and composite unformed states. Because the compiler
cannot automatically identify an unused bit pattern for an arbitrary C++ type,
default synthesis for C++ types never implements `IsUnformed`, and polymorphic
C++ classes (which have a vtable) do not synthesize an unformed state (matching
the Carbon vtable restriction). In addition, C++ classes that transitively
contain any `const`-qualified or reference (`T&` or `T&&`) non-static data
member (including in base classes) are excluded from all `Core.UnformedInit`
synthesis (including row 4 below, where a non-trivial default constructor and
trivial destructor leave assignment implicitly deleted), avoiding pre-C++20
`[basic.life]/8` transparent-replacement hazards on in-place reconstruction
(while noting C++20 `P1971R0` relaxed that restriction for `const` and reference
subobjects, though not `const` complete objects) and matching Carbon's interop
treatment of `const` C++ fields as not implementing `Core.UnformedInit`.

Default initialization and unformed-state synthesis for a non-polymorphic
imported C++ type depend on its C++ special member functions (with the "Unformed
state" column restricted to types without transitive `const` or reference
non-static data members, and where "unless value-init" reflects the open C++
interop question of whether Carbon synthesizes `Core.Default` as C++
value-initialization `{}` for trivially default-constructible C++ types):

| Default ctor | Destructor | Assignment | `Core.Default` | Unformed state |
| --- | --- | --- | --- | --- |
| Trivial | Trivial | Trivial | No (unless value-init) | `UnformedNoop` (`StructT = {}`) |
| Trivial | Trivial | Non-trivial / deleted | No (unless value-init) | None |
| Trivial | Non-trivial / deleted | Any | No (unless value-init) | None |
| Non-trivial | Trivial | Any | Yes (default ctor) | `UnformedInit` (`StructT = {}`, `Op` default-constructs) |
| Non-trivial | Non-trivial / deleted | Any | Yes (default ctor) | None |
| None / deleted | Any | Any | No | None |

In this table, "Trivial" assignment means trivially copy-assignable with no
non-trivial move assignment operator (a non-trivial copy or move assignment
operator expects an initialized target and may differ from
destroy-then-initialize, and deleted copy assignment prevents copy-based
assignment in Carbon). In the first row, a trivially default-constructible C++
type is known from its type traits to initialize no members, so Carbon withholds
`Core.Default` (unless `Core.Default` performs value-initialization) and `var x:
Cpp.SomeType;` uses the synthesized `UnformedNoop` and synthesized
`Core.AssignUnformedWith(Self)`. Rows 2 and 3 conservatively synthesize no
unformed state because a non-trivial or deleted C++ destructor cannot run on
uninitialized bytes (row 3), while for row 2 a non-trivial C++ assignment
operator expects an initialized target and may have observable behavior that
differs from destroy-then-initialize (and a deleted assignment operator prevents
declaring a variable and assigning to it later). In rows 4 and 5, C++ interop
maps a non-trivial C++ default constructor to `Core.Default` (which takes
priority for `var x: Cpp.SomeType;`, leaving any safety boundary for imported
C++ constructors that leave members uninitialized to C++ interop's safety
model). In row 4, the synthesized `UnformedInit` uses `StructT = {}` (because a
non-trivial C++ default constructor may still leave some members uninitialized
and `StructT` does not model C++ base subobjects, anonymous unions, or
bit-fields; row 4's trivial destructor satisfies the `StructT = {}` rule) and is
used directly rather than `UnformedNoop` because a non-trivial C++ default
constructor is not a compile-time constant `Value` (while still having a no-op
destructor; also synthesizing `Core.AssignUnformedWith(Self)` when the type is
copy-assignable), allowing containing Carbon types to synthesize a member-wise
unformed state. Row 5 synthesizes no unformed state because its destructor is
non-trivial or deleted and is not guaranteed to be a no-op.

To preserve the orphan rule and defining-library restriction on the six
unformed-state interfaces, customizing unformed state for specific C++ types is
done either on a Carbon adapter class (`unsafe adapt Cpp.SomeType;`) or
through future C++-interop customization attributes synthesized in `package
Cpp`.

#### C++ standard library types

Widely used C++ standard library vocabulary types should define unformed states
for ergonomic interop. For example, per
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md), non-null C++
pointers (`T* _Nonnull`) map directly to Carbon pointers (`T*`) and inherit
their `UnformedInvalid` state, while nullable C++ pointers map to
`Core.Optional(T*)` (using `T*`'s unformed state to represent the empty state);
other standard library types can customize unformed state through Carbon
adapters or `package Cpp` synthesis.

### Passing unformed objects into C++ code

C++ APIs that expect to initialize output parameters passed by explicit
non-`const` reference or pointer (`T&` or `T*`) won't have the Carbon
`Core.MaybeUnformed` type to identify them. We propose that in
[permissive Carbon](/docs/design/safety/README.md#safety-modes) there is an
implicit `unsafe` escape only for such explicit non-`const` `T&` and `T*`
arguments -- covering both `T* _Nonnull` (mapped to `T*`) and unannotated
nullable C++ `T*` (mapped to `Core.Optional(T*)` per
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md), where `&x`
converts to `Core.Optional(T*)`), and never the object parameter (`self` /
`this`, which requires a formed object) or `const T&`, `const T*`, or by-value
`T` parameters (which cannot initialize the object) -- so that these APIs can be
called with an unformed or maybe-unformed object (without emitting an implicit
`Core.IsUnformed` fail-stop check beforehand when the object is _maybe
unformed_). Skipping the prior check lets fallback initialization such as
`if (not Cpp.TryMake(&x)) { Cpp.InitFallback(&x); }` proceed without
fail-stopping before the fallback runs; because C++ signatures do not
distinguish output parameters from input/output parameters, a C++ callee taking
an input/output parameter that reads `x` before writing is likewise unchecked
and relies on initialization hardening.
[Initialization hardening](#hardening-the-unformed-state) is applied at the
unformed initialization sites that can reach the call (rather than mutating a
possibly formed object at the call site itself). After the call, permissive
Carbon transitions the object to _maybe unformed_ for **all** types (rather than
marking it _definitely initialized_). Because permissive Carbon already permits
direct formed uses of _maybe unformed_ places without `unsafe as T`, no separate
post-call diagnostic rule is needed:

-   When `T impls Core.IsUnformed` holds statically, subsequent direct formed
    uses are guarded by permissive Carbon's implicit local fail-stop
    `Core.IsUnformed` check (without changing the flow state).
-   When `T impls Core.IsUnformed` does not hold statically, subsequent direct
    formed uses are permitted without `unsafe as T`, unchecked and relying on
    initialization hardening (while still disallowing a temporarily unformed `T`
    field from escaping).

In both cases, keeping the flow state _maybe unformed_ ensures that a subsequent
assignment (such as `if (not Cpp.TryMake(&h)) { h = fallback; }`) still
dispatches through `Core.AssignToUnformedWith` instead of calling formed
`Core.AssignWith` on an unformed object, keeps destruction treating the object
as possibly unformed if a conditional C++ API returns `false` without
initializing it, and keeps the use an error without `unsafe as T` when moved to
strict Carbon.

We expect [strict Carbon](/docs/design/safety/README.md#safety-modes) to reject
these without an _explicit_ `unsafe` operation, so that unsafe initialization is
gradually all marked in the source. In strict Carbon, callers write `unsafe as`
directly to bypass the flow check (here `t` and `t2` start _definitely
unformed_, and passing the cast reference or pointer transitions them to _maybe
unformed_, so subsequent formed uses in strict Carbon also require
`unsafe as Cpp.T` until a future output-parameter annotation or, for
`Core.IsUnformed` types, a flow-state-updating assertion is available):

```carbon
var t: Cpp.T;
// Casting `t` to its own type to bypass the flow check (for `T&`).
Cpp.T.Init(ref (t unsafe as Cpp.T));

var t2: Cpp.T;
// Or, for a pointer output parameter (`T*`).
Cpp.T.InitPtr(&(t2 unsafe as Cpp.T));
```

> **Future work:** A more concise helper or C++ interop annotation for C++
> output parameters in strict Carbon (avoiding repeating `Cpp.T` and marking `t`
> initialized only _after_ the C++ call succeeds) is deferred until `unsafe`
> functions, place sets, and initialization safety effects are designed. A
> helper function returning `-> ref T` with `[[init(^x)]]` is not sufficient on
> its own: `[[init(^x)]]` would take effect when the helper returned, _before_
> the C++ initializer ran (allowing standalone or sibling-argument reads of
> unformed `t`), and returning an escaping `ref T` would also require `unsafe`
> at the call site.

## Further details

### Expected standard type behavior

We expect Core types in Carbon to provide an unformed state whenever there is a
reasonable implementation strategy, and pointers and `bool` specifically to
implement `IsUnformed`, so that types built on them can reuse it.

### Class types with a vtable

> **Future work:** It would be very nice to allow types to reuse the
> vtable-pointer field to implement their unformed state, sharing the machinery
> `partial` already has for that field. This is left as future work to address
> how types control opting in and out of the behavior, and how it should work
> across inheritance.

### Comparison to `MaybeUninit` from Rust

Carbon's `Core.MaybeUnformed(T)` and Rust's `MaybeUninit<T>` have several
similarities:

-   Both have the same size, alignment, and object representation as `T`, while
    preserving bit patterns (including uninitialized bytes or invalid
    representations) that would be invalid for a formed `T`.
-   Both allow a formed `T` to convert safely into the wrapper, while converting
    an arbitrary `Core.MaybeUnformed(T)` or `MaybeUninit<T>` to a formed `T` is
    an `unsafe` operation (`unsafe as T` versus `assume_init`) requiring the
    caller to uphold initialization invariants.
-   When `T` has a trivial destructor and leaves all bytes uninitialized in its
    unformed state (`UnformedNoop` with `StructT = {}`),
    `Core.MaybeUnformed(T)` has the same representation and zero-overhead
    initialization and destruction as `MaybeUninit<T>`.

They also differ in important ways:

-   **Constrained to types with an unformed state**: `Core.MaybeUnformed(T)` is
    only defined when `T` implements `Core.UnformedInit`, whereas
    `MaybeUninit<T>` is defined for every `Sized` type `T`. Uninitialized
    storage for arbitrary types (such as in `Core.Optional(T)` or growable
    buffers) uses Carbon's raw storage mechanism rather than
    `Core.MaybeUnformed(T)`.
-   **Initialized fields and run-time queries**: Producing an unformed `T` calls
    `UnformedInit.Op()` to initialize the fields in `StructT` (such as setting a
    pointer to null) and may apply hardening, and types implementing
    `IsUnformed` allow testing whether a `Core.MaybeUnformed(T)` is unformed in
    safe code. Rust's `MaybeUninit<T>::uninit()` writes nothing and cannot be
    inspected in safe code.
-   **Automatic destruction**: Destroying a `Core.MaybeUnformed(T)`
    automatically destroys a formed value and skips (or safely no-ops on) an
    unformed one, whereas `MaybeUninit<T>` never runs `T`'s destructor
    automatically and requires manual `assume_init_drop`.
-   **Safe API subset and flow tracking**: `Core.MaybeUnformed(T)` exposes
    read-only access to the fields in `StructT` and methods opting into
    `Core.MaybeUnformed(Self)`, and integrates with flow-sensitive
    initialization checking to support `var x: T;`, assignment, and C++
    partially formed idioms in safe code.

## Rationale

-   [Performance-critical software](/docs/project/goals.md#performance-critical-software)
    -   Customizing the exact hardening approach gives added per-type control to
        library authors to get their desired cost/benefit tradeoff between
        performance and security.
    -   Exposing an unformed state can reduce the branching required to
        represent objects whose initialization is control dependent.
    -   Strict handling of unformed state can reduce the need for initialization
        hardening of objects, providing the developer control over the costs of
        their code without loss of safety.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
    -   The unformed state models common idioms used in C++ where types can
        model an otherwise-invalid state that still supports assignment and
        destruction to simplify initialization and moving code patterns.
    -   Making incorrect usage of objects in this state explicit in the language
        and type system allows better and earlier error messages during
        development.
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms)
    -   Supports both existing C++ idioms when mapped into Carbon without
        regressing safety and provides a clear path to increase initialization
        safety.
    -   `unsafe as`, `unsafe adapt`, and `unsafe impl` keep the conversions and
        invariant assertions that cannot be checked narrow and auditable, not
        regions of unchecked code.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code)
    -   Non-polymorphic C++ types with non-trivial default constructors keep
        working unchanged (and synthesize `UnformedInit` when trivially
        destructible and without transitive `const` or reference fields so
        containing types can form composite unformed states); non-polymorphic
        trivially default-constructible, trivially destructible, trivially
        assignable C++ types (also without transitive `const` or reference
        fields) synthesize `UnformedNoop` for uninitialized local declarations
        and composite unformed states; and other non-polymorphic C++ types can
        customize unformed state through Carbon adapter classes (`unsafe adapt`)
        or future `package Cpp` synthesis while participating in Carbon's
        initialization checking and hardening.
    -   The permissive and strict modes give migrated code a path from calling
        C++ output parameter APIs freely to marking each such call (and
        subsequent use, pending output-parameter annotations) explicitly.

## Alternatives considered

### Keeping `UnformedInit` as a marker interface

We could keep `Core.UnformedInit` as an empty marker interface, where a type
implements it to indicate that it supports an unformed state, the compiler
leaves such objects uninitialized, and hardened builds zero-initialize them.

Advantages:

-   Simpler interface with no associated types or constants to specify.
-   Automatic zero-fill in hardened builds does not require type-specific
    annotations.

Disadvantages:

-   Types with an existing invalid representation (such as a null pointer)
    cannot use it as their unformed state or expose `IsUnformed` so containing
    types can query or compose it.
-   Types with non-trivial destructors cannot specify which fields are
    initialized in the unformed state or have destruction skipped when unformed.

We reject this alternative because supporting types with non-trivial destructors
and composable invalid states is a primary goal of Carbon's unformed state
model.

### Requiring the first `ref` call to initialize

An earlier version of this proposal
([#5913](https://github.com/carbon-language/carbon-lang/pull/5913), revised in
response to its
[review discussion](https://github.com/carbon-language/carbon-lang/pull/5913#discussion_r2442738894))
allowed an unformed variable of type `T` to be passed as a
`ref Core.MaybeUnformed(T)` argument and assumed that the first such call
initialized the variable, without requiring safety effects on function
declarations. Similarly,
[#257](/proposals/p000257-initialization-of-memory-and-variables.md#address-of-and-escape)
allowed passing `&x` as `T*` to initialize or move from `x` without an explicit
effect, and one could alternatively infer initialization or move-from
transitions from passing a `ref` argument to a `T` parameter.

Advantages:

-   Does not require safety effects on function declarations.

Disadvantages:

-   Places an initialization obligation on the callee that is not expressed in
    the callee's signature, so the compiler cannot verify it when checking the
    callee.
-   Cannot distinguish functions that initialize a `ref` argument from functions
    that leave a `ref` argument unformed or only inspect it.

Whether a function initializes a `ref` parameter or leaves it unformed is part
of the function's contract and should be declared in its signature; passing a
`ref` argument to a `T` parameter does not implicitly change initialization
state without a declared effect, and passing a `ref Core.MaybeUnformed(T)`
argument without an initialization effect conservatively leaves the place _maybe
unformed_.

### Making the unformed state a property of the type

Instead of tracking initialization state per place, we could refine the static
type of a partially initialized object to record which of its fields are
unformed, such as `Thing | {x.f unformed}`.

Advantages:

-   Field granularity, rather than the whole-object granularity of
    `Core.MaybeUnformed(T)`.
-   No separate flow-sensitive state to specify.

Disadvantages:

-   Such a type names variable identifiers, so it cannot easily escape the scope
    of those names (for example, in fields, return types, or lambdas) without a
    significant extension to the type system.
-   It requires flow-sensitive typing, which conflicts with Carbon's
    [low context sensitivity](/docs/project/principles/low_context_sensitivity.md#flow-sensitive-typing)
    principle.

`Core.MaybeUnformed(T)` composes with the rest of the type system without
depending on local variable names. Per-field unformed state is instead handled
either locally within a scope or by declaring a field with type
`Core.MaybeUnformed(T)`.

### Bit-mask based unformed state

Rather than using a subset of the fields of an object, we could instead define a
bitmask of the object that is initialized in the unformed state.

Advantages:

-   Significantly finer granularity of initialization and querying of the
    object.
-   Potential to use invalid bit patterns that are not represented as fields.

Disadvantages:

-   We don't yet have a design for bit-fields in Carbon, which would likely
    intersect with this in many ways.
-   More complex model than using fields.

The suggestion is to not pursue this initially, but to revisit when fully
introducing bit-fields and thinking more holistically about bit-oriented type
layouts. That seems like the place where this would become most desirable and a
collection of design that any bit-oriented solution would need to integrate
cleanly with.

### Conversion oriented API design

Initially, this proposal pursued an API design for working with unformed values
by converting them to different types in order to access the fields available in
the unformed state.

The proposal shifted to the current direction because the resulting code with
conversions was complicated and difficult to understand. The model of an API
subset was much more easily understood, explained, and used in practice.

### Switching to one of the simpler alternatives discussed in #257

Fleshing out these details does raise the question of whether we should switch
Carbon to one of the alternatives to unformed state more generally. The set of
options here has not materially changed since
[#257](/proposals/p000257-initialization-of-memory-and-variables.md) and so we
don't duplicate that list and analysis here.

Fundamentally, this proposal suggests that there is still a good motivation to
try and match the idioms across C++ code where types have this "partially
formed" (what we're calling "unformed") state that is used for deferred
initialization and potentially moved-from states. This pattern continues to be
prevalent and well liked in C++. Relative to
[#257](/proposals/p000257-initialization-of-memory-and-variables.md), this
proposal revises a few specific choices to make the model work end-to-end: it
introduces `Core.MaybeUnformed(T)` so functions and fields can explicitly accept
or store possibly-unformed objects, exposes `Core.IsUnformed` so the language
and containing types can query invalid unformed states, and integrates
flow-sensitive place checking from Carbon's memory safety design rather than
allowing untracked address-of or use of unformed variables in strict Carbon.

### Folding the hardened value into `UnformedInvalid` and `UnformedNoop`

Rather than defining separate `UnformedHarden` and `UnformedHardenInit`
interfaces, `UnformedInvalid` and `UnformedNoop` could each include an optional
second `StructT` and `Value` pair for the hardened representation (since
hardening may initialize a strict superset of `UnformedInit.StructT`, as in the
`Int(N)` example above where `UnformedNoop` initializes `{}` while hardening
initializes `{.value: MakeInt(N)}` to `0`).

Advantages:

-   Two fewer interfaces in the prelude.
-   Automatically ensures that a type's hardened value uses the same semantic
    category (`UnformedInvalid` versus `UnformedNoop`) as its unformed value.

Disadvantages:

-   Duplicates optional hardening `StructT` and `Value` members across both
    `UnformedInvalid` and `UnformedNoop` (and runs into the same
    checked-generics difficulty with overridable dependent defaults if they are
    optional).
-   Does not generalize to custom non-constant `UnformedHardenInit` functions or
    to types implementing `UnformedInit` directly.

Keeping `UnformedHarden` and `UnformedHardenInit` separate lets types opt into
customizing their hardened `StructT` and value without complicating the common
unformed-state interfaces.

### Deriving the hardened value from the build configuration

Rather than a type specifying separate normal and hardened values,
`UnformedInvalid` could specify a single `Value` whose definition depends on the
build configuration.

Advantages:

-   One interface and one constant, with no possibility of the two disagreeing.
-   No need for `IsUnformed` to test for more than one representation.

Disadvantages:

-   Makes `IsUnformed` check different representations depending on the build
    configuration, breaking separate compilation when a program links libraries
    or source files built in different modes (an object created unformed in a
    hardened library would not be recognized by `IsUnformed` in an unhardened
    caller or destructor, and conversely).
-   Provides no way to express both a cheap unformed value and a more expensive
    hardened value simultaneously across different sites in the same program.

We reject this alternative because `IsUnformed` must agree across libraries and
source files regardless of how each file is built.

### Using `private adapt` instead of `unsafe adapt`

The class design already notes `private adapt` as future work for restricting
adapter conversions to the defining library. We could use `private adapt`
instead of introducing `unsafe adapt`.

Advantages:

-   Reuses an existing concept without adding `unsafe adapt`.

Disadvantages:

-   Conflates access control with memory safety: converting an unformed
    `Core.MaybeUnformed(T)` to `T` or accessing raw storage has safety
    preconditions even inside the defining library, and should be marked with
    `unsafe` for auditing.

Access control and safety are orthogonal, and a type may combine both as
`private unsafe adapt`.

### Defining `Core.MaybeUnformed(T)` for all types

Rather than constraining `Core.MaybeUnformed(T)` to `T: Core.UnformedInit`, we
could allow `Core.MaybeUnformed(T)` for every `T: type`. There are two main
ways to specify its behavior when `T` does not implement `Core.UnformedInit`:

1.  `Core.MaybeUnformed(T)` implements `Core.UnformedInit` for every `T`
    (leaving storage uninitialized when `T` has no `Core.UnformedInit`), with a
    no-op destructor when `T` does not implement `Core.UnformedInit`.
2.  `Core.MaybeUnformed(T)` is a valid type for every `T`, but only implements
    `Core.UnformedInit` when `T` does.

Advantages:

-   Generic code can mention `Core.MaybeUnformed(T)` without constraining `T` to
    `Core.UnformedInit`.
-   Under option (1), a single type could serve both for unformed state and for
    uninitialized container storage (matching Rust's `MaybeUninit<T>`), or let a
    container such as a growable buffer store elements of type
    `Core.MaybeUnformed(T)` to get unformed or hardened initialization for
    unused capacity.

Disadvantages:

-   Under option (1), destruction for a type `T` with a non-trivial destructor
    and no `Core.UnformedInit` implementation cannot be made sound and uniform.
    Running `T`'s destructor unconditionally would execute it on uninitialized
    bytes when an object was created with `Core.MaybeUnformed(T)`'s
    `UnformedInit`. Skipping `T`'s destructor instead means safe code can
    implicitly convert a formed `T` to `Core.MaybeUnformed(T)` and let it go out
    of scope without running `T`'s destructor, violating the guarantee that
    non-leaked values are destroyed and giving `Core.MaybeUnformed(T)`
    different destruction semantics in generic code depending on whether `T`
    implements `Core.UnformedInit`.
-   Even for types that implement `Core.UnformedInit`, a growable buffer does
    not want allocation or growth to initialize spare capacity with
    `UnformedInit` or `UnformedHardenInit`, because writing to the unused tail
    of an allocation faults in physical pages and increases resident memory when
    callers rely on unused capacity remaining untouched virtual address space.
    Containers instead want raw uninitialized storage on growth, and only want
    to write an unformed or hardened representation when shrinking (such as
    `PopBack`), which can be expressed on raw storage using a helper specialized
    on whether `T` has an unformed or hardened state.
-   Under option (2), when `T` does not implement `Core.UnformedInit`, safe code
    can only construct `Core.MaybeUnformed(T)` from a formed `T`, so the type
    provides nothing beyond permitting `unsafe as T` while obscuring whether `T`
    supports an unformed state.

Constraining `Core.MaybeUnformed(T)` to `T: Core.UnformedInit` keeps its
initialization and destruction semantics uniform and separates unformed state
from raw uninitialized storage. Starting with the constrained definition is also
forward-compatible: relaxing the constraint later if generic use cases motivate
it is non-breaking, whereas adding a constraint later would break existing code.

### Making `Core.MaybeUnformed(T)` idempotent

We considered making `Core.MaybeUnformed(T)` idempotent (so
`Core.MaybeUnformed(Core.MaybeUnformed(T))` collapses to
`Core.MaybeUnformed(T)`).

Advantages:

-   Avoids nested `Core.MaybeUnformed(Core.MaybeUnformed(T))` types when
    generic code applies `Core.MaybeUnformed(U)` to a `U` that is already a
    `Core.MaybeUnformed` type.

Disadvantages:

-   Breaks checked-generic substitution whenever `Core.MaybeUnformed(T)`
    satisfies `Core.UnformedInit` and an `impl` matches `Core.MaybeUnformed(T)`.
    For example, given `interface Same(V: type)` with a general blanket
    `impl forall [X: type, Y: type] X as Same(Y)` and a more specific
    `final impl forall [U: Core.UnformedInit] Core.MaybeUnformed(U) as Same(U)`,
    a checked generic `fn Check[T: Core.UnformedInit]()` querying
    `Core.MaybeUnformed(T) as Same(T)` selects the `final`
    `Core.MaybeUnformed(U)` `impl` (and may rely on its associated constants),
    whereas instantiating `T = Core.MaybeUnformed(i32)` collapses the query to
    `Core.MaybeUnformed(i32) as Same(Core.MaybeUnformed(i32))` and requires
    resolving a different witness under structural deduction (matching
    `Core.MaybeUnformed(U)` binds `U = i32`, so `Same(Core.MaybeUnformed(i32))`
    no longer matches `Same(i32)`). The same conflict arises on
    `Core.ImplicitAs` for any type `MyType: Core.UnformedInit` whose
    `Core.MaybeUnformed(MyType)` implements `Core.Copy`, where identity
    `T as Core.ImplicitAs(T)` and `T as Core.ImplicitAs(Core.MaybeUnformed(T))`
    in `core/prelude/operators/as.carbon` cannot be put in a `final match_first`
    block without conflicting under
    [#5337](/proposals/p005337-interface-extension-and-final-impl-update.md)
    with existing prelude `final impl`s of `Core.ImplicitAs` in other prelude
    files.
-   Prevents deducing `T` unambiguously from `Core.MaybeUnformed(T)` in
    `impl forall` declarations and generic signatures because
    `Core.MaybeUnformed` is no longer injective.

We keep `Core.MaybeUnformed(T)` non-idempotent as an ordinary generic class in
`Core` (paired with single-layer initialization tracking so nested wrappers
cannot reuse an outer initialization proof).

### Spelling `MaybeUnformed` as a keyword qualifier

`Core.MaybeUnformed(T)` could be written as a keyword qualifier, such as
`unformed T`, matching `const T` and `partial T`.

Advantages:

-   Syntactically consistent with `const T` and `partial T`.
-   Shorter to write in parameter and field declarations.

Disadvantages:

-   Adds a new keyword and type-expression grammar form for a construct used far
    less frequently than `const`.
-   Parameterized class syntax composes uniformly with library types, argument
    deduction, and generic constraints (`T: Core.UnformedInit`) in the type
    grammar and constraint checker.
-   Does not by itself solve idempotence (the checked-generic substitution and
    `Core.ImplicitAs` overlap issues above would still apply unless deduction,
    `Core.UnformedInit` conformance, or `Core.ImplicitAs` overlap rules also
    changed).

We keep `Core.MaybeUnformed(T)` as a non-idempotent generic class in `Core`
(leaving a keyword qualifier as future work).

### Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`

Instead of introducing `Core.AssignUnformedWith(U)`, we could let an
implementation of `Core.AssignWith(U)` opt in to handling unformed and
maybe-unformed targets by declaring `ref self: Core.MaybeUnformed(Self)` (and
require `Core.UnformedNoop` types without an opt-in to support formed
`AssignWith` on unformed bytes).

Advantages:

-   Fewer interfaces in `Core`.

Disadvantages:

-   Requires a special-case rule in interface matching allowing an `impl` to
    declare `ref self: Core.MaybeUnformed(Self)` for a `ref self: Self`
    parameter, which does not fit witness-table dispatch in checked generics.
-   For `Core.UnformedNoop` types that do not opt in, passes unformed storage to
    an `AssignWith` implementation whose `self` parameter has static type
    `Self`, so the type system cannot prevent safe reads of uninitialized
    fields.
-   Does not provide a dedicated initializing-assignment interface
    (`Core.AssignToUnformedWith(U)`) for assigning directly to a place of static
    type `Core.MaybeUnformed(T)` or to generic `Core.UnformedInit` /
    `Core.DefaultOrUnformed` variables.

Introducing safe `Core.AssignUnformedWith(U)` (alongside
`Core.AssignToUnformedWith(U)` and `Core.AssignDefaultOrUnformedWith(U)`, which
cannot be implemented outside `Core`'s `final match_first` blocks) keeps
`Core.AssignWith(U)` fixed at `ref self: Self`, gives uniform assignment
type-safe access to `Core.MaybeUnformed(Self)`, provides
destroy-then-initialize assignment for `Core.UnformedNoop` types by default, and
prevents blanket `impl`s of `Core.AssignWith` from causing unformed targets to
be treated as _definitely initialized_.

### Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`

We could instead dispatch unformed and maybe-unformed assignment through
`Core.MaybeUnformed(T) as Core.AssignWith(U)` in a `final match_first` block in
`Core` (and disallow implementations of `Core.AssignWith` for
`Core.MaybeUnformed(T)` outside `Core`), rather than introducing dedicated
`Core.AssignToUnformedWith(U)` and `Core.AssignDefaultOrUnformedWith(U)`
interfaces with `Self = T` that cannot be implemented outside `Core`'s
`final match_first` blocks.

Advantages:

-   Two fewer interfaces in `Core`, reusing `Core.AssignWith` directly for
    `Core.MaybeUnformed(T)` and `Core.DefaultOrUnformed.ResultT`.

Disadvantages:

-   `Core.AssignWith` can be implemented by other libraries, so implementations
    outside `Core` cannot be disallowed for just one family of `Self` types
    without breaking substitution in checked generics: another library can write
    a safe blanket `impl forall [T: type] T as Core.AssignWith(Tag)` for a type
    `Tag` declared in that library. Allowing `Core.MaybeUnformed(Box(i32))` to
    select that blanket `impl` lets safe code treat an unformed `Box(i32)` as
    _definitely initialized_ without initializing it, while blocking it causes a
    checked generic `fn F[T: type](ref x: T, t: Tag) { x = t; }` to fail when
    instantiated with `T = Core.MaybeUnformed(Box(i32))`.
-   `Core.AssignWith.Op` does not have the `[[init(^self)]]` effect, so the
    requirement to initialize `self` would not be expressed in the interface
    signature.
-   Deducing `T impls Core.AssignWith(U)` (and
    `T.impl(Core.DefaultOrUnformed.ResultT) impls Core.AssignWith(U)`) from
    `Core.MaybeUnformed(T) impls Core.AssignWith(U)` would require a
    special-case compiler rule rather than ordinary `require impls`.

Dedicated `Core.AssignToUnformedWith(U)` and
`Core.AssignDefaultOrUnformedWith(U)` interfaces with `Self = T` (with
implementations disallowed outside their `final match_first` blocks in `Core`)
avoid all three problems without treating `Core.AssignWith` on
`Core.MaybeUnformed(T)` as initializing.

This design reflects a three-way tradeoff for `=` on `Core.MaybeUnformed(T)` --
a design cannot simultaneously provide all three of:

1.  Blanket `impl`s such as
    `impl forall [T: MyInterface] T as Core.AssignWith(MyTag)` (since under
    separate compilation another library can implement `MyInterface` for
    `Core.MaybeUnformed(Foo)`),
2.  Concrete `m = u;` on static `Core.MaybeUnformed(T)` always dispatching to
    initializing `T as Core.AssignToUnformedWith(U)`, and
3.  Generic-versus-concrete substitution equivalence for `=` on
    `Core.MaybeUnformed(T)`.

This proposal chooses (1) and (2) at the cost of (3), narrowed by adding the
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md) `final`
forwarding `impl` of `Core.MaybeUnformed(T) as Core.AssignWith(U)` for
`T: Core.AssignToUnformedWith(U)`. Under
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md),
non-`final` blanket `impl`s such as
`impl forall [T: type] T as Core.AssignWith(Tag)` are not subsumed and remain
valid, while on the overlap (whenever `T impls Core.AssignToUnformedWith(U)`)
the `final` forwarding `impl` takes priority and any conflicting concrete
user-defined `impl Core.MaybeUnformed(MyBox) as Core.AssignWith(MyBox)` is
subsumed and rejected as an error. As a result, a generic
`fn F[T: type](ref x: T, t: Tag) { x = t; }` and concrete `m = t;` on
`m: Core.MaybeUnformed(Box(i32))` can never both compile and execute different
implementations: whenever `Box(i32) impls AssignToUnformedWith(Tag)`, both
execute `AssignToUnformedWith(Tag).Op` (though `F` has no `[[init(^x)]]` effect
and therefore does not transition `m` to _definitely initialized_). The
remaining divergence is only when `T` does not implement
`Core.AssignToUnformedWith(U)`: `F(ref m, t)` (or a generic calling a
non-subsumed `impl Core.MaybeUnformed(MyBox) as Core.AssignWith(U)`) compiles
and runs `Core.AssignWith(U).Op` without treating `m` as formed, whereas
concrete `m = t;` fails to compile. As noted in
[Assignment and destruction](#assignment-and-destruction), lookup stays acyclic
and terminating because matching `Core.MaybeUnformed(T)` strictly decreases the
`Core.MaybeUnformed` base-type count under Carbon's
[termination rule](/docs/design/generics/details.md#termination-rule) and
`Core.MaybeUnformed(...)` never satisfies `Core.AssignToUnformedWith`.

For the same reason under separate compilation, `Core.AssignUnformedWith`'s
evaluated
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration)
rule (requiring a concrete non-`Core.MaybeUnformed`
root type on `Self` after stripping any leading `const`/`partial` qualifiers at
its declaration, rejecting a type parameter `?`, associated type, or
`Core.MaybeUnformed(...)`) also rejects blanket `impl`s such as
`impl forall [T: Core.UnformedInit & MyInitInterface] T as
Core.AssignUnformedWith(MyTag)`, keeping `Core.MaybeUnformed(...)` from ever
being `Self` of `AssignUnformedWith` without proving that a constraint can never
hold for `Core.MaybeUnformed(...)` (whereas `Core.Default` has no extra type
parameter, so the same restriction rejects no valid blanket `impl`s in other
libraries under the orphan rule). That restriction is conservative and
forward-compatible: relaxing it later to permit such blanket `impl`s of
`Core.AssignUnformedWith` is non-breaking once `[[init(^self)]]` semantics and
the interaction with the `final` forwarding `Core.AssignWith` `impl` are
specified.

### Synthesizing `Core.IsUnformed` with `match_first` blanket `impl`s on `Core.Eq`

We could instead provide `Core.IsUnformed` using a `match_first` block of
blanket `impl`s constrained on `UnformedInvalid.StructT impls Core.Eq` (and
`UnformedHarden.StructT impls Core.Eq`), without restricting `Core.Eq` or unique
object representations.

Advantages:

-   Expressed purely in library `impl` declarations without compiler synthesis.

Disadvantages:

-   Misses hardened representations when `UnformedHarden.StructT` does not
    implement `Core.Eq`, because lookup selects the later `impl` checking only
    `UnformedInvalid.Value` without an error.
-   Allowing arbitrary `Core.Eq` and non-unique object representations breaks on
    floating-point unformed values (`NaN != NaN` and `-0.0 == +0.0`) and permits
    user-defined `Core.Eq` that has side effects or treats distinct object
    representations as equal to run during destruction, assignment, and implicit
    fail-stop checks in permissive Carbon.

Synthesizing `Core.IsUnformed` only when each participating field has a unique
object representation and a built-in or synthesized `Core.Eq` avoids both
problems.

### Forwarding `Core.IsUnformed` through `Core.MaybeUnformed(T)`

We could provide a forwarding `unsafe impl forall [T: IsUnformed]
MaybeUnformed(T) as IsUnformed` so callers holding a `Core.MaybeUnformed(T)`
could write `value.(Core.IsUnformed.Op)()`.

Advantages:

-   Slightly shorter call syntax when inspecting a `Core.MaybeUnformed(T)`.

Disadvantages:

-   An unformed `T` is a _valid_ value of `Core.MaybeUnformed(T)`; making
    `Core.MaybeUnformed(T)` implement `Core.IsUnformed` causes generic code such
    as `Core.Optional(Core.MaybeUnformed(T))` to select the
    `Core.IsUnformed`-based `OptionalStorage` implementation and make
    `.Some(unformed)` indistinguishable from `.None`.

Omitting the forwarding `impl` keeps `Core.MaybeUnformed(T)`'s own unformed
semantics sound while still allowing direct calls through
`value.(T.impl(Core.IsUnformed.Op))()`.

### Implicit run-time `Core.IsUnformed` checks in strict Carbon

We could permit direct formed uses of a _maybe unformed_ place of static type
`T` in strict Carbon whenever `T` implements `Core.IsUnformed`, guarding each
such use with an implicit local fail-stop `Core.IsUnformed` check (while keeping
_definitely unformed_ uses and non-`Core.IsUnformed` types as compile-time
errors).

Advantages:

-   Allows correlated-flag and known-non-empty-loop idioms for
    `Core.IsUnformed` types without refactoring to `Core.Optional`, writing an
    explicit flow-state-updating check (future work), or using `unsafe as`.
-   Remains memory-safe because unformed accesses fail-stop at run time.

Disadvantages:

-   Introduces unmarked run-time fail-stop checks and implicit branches or calls
    in release builds on ordinary variable uses (including reads, `&x`, and
    `return var;`) with no indication in the source, so missing-`else` bugs
    (such as `var b: bool; if (c) { b = true; } if (b) { ... }`) and uses after
    `[[move_from(...)]]` compile in strict Carbon instead of failing at compile
    time.
-   Makes validity depend on the type in a way that does not compose: identical
    code fails to compile for `i32`, `OptionalBox(i32)`, composites (which do
    not synthesize whole-object `Core.IsUnformed`, even for `(bool, bool)` or
    `(Box(i32), Box(i32))`), and default-synthesized imported C++ types, yet
    compiles and may fail-stop for `bool`, `T*`, and `Box(i32)`. Removing
    `Core.IsUnformed` on a library type becomes a source-breaking change (and
    adding it begins accepting previously rejected code, turning compile-time
    errors into potential fail-stops at run time) for callers in strict Carbon
    that never name `Core.IsUnformed` or `Core.MaybeUnformed`.
-   Interacts poorly with starting symbolic `T: Core.UnformedInit` locals (not
    statically satisfying `Core.Default`) in the _maybe unformed_ state:
    `fn F(generic T: Core.IsUnformed & Core.Destroy) { var x: T; Use(x); }`
    would compile in strict Carbon and fail-stop unconditionally on
    non-`Default` instantiations unless an extra flow state were added (note
    that permissive Carbon, which allows _maybe unformed_ direct formed uses
    without `unsafe as`, accepts symbolic and dependent `Core.UnformedInit`
    locals before initialization, fail-stopping on non-`Default` instantiations
    when `Core.IsUnformed` holds statically and otherwise relying on
    initialization hardening).
-   Is asymmetric with static `Core.MaybeUnformed(T)`, where explicit `y as T`
    is a compile-time error unless `y` is _definitely initialized_.
-   Is harder to reverse later: tightening from implicit checks to a
    compile-time error later would break existing strict Carbon code, whereas
    relaxing from a compile-time error later is backwards-compatible.

We therefore reject implicit run-time checks on _maybe unformed_ formed uses in
strict Carbon, keeping `Core.IsUnformed` focused on destruction, assignment,
reusing unformed representations in types such as `Core.Optional`, and explicit
queries. Permissive Carbon instead allows direct formed uses of _maybe unformed_
places without `unsafe as` for all types (avoiding that type-dependent
difference during C++ migration), while inserting an implicit local fail-stop
check when `Core.IsUnformed` holds statically because `Core.IsUnformed` has no
side effects and the check is local to the function, so it is easy to optimize
and expected to be cheap in practice (without changing the flow state). For
strict Carbon, we plan as future work to support explicit safe fail-stop
assertions that test `Core.IsUnformed` and transition the place's flow state to
_definitely initialized_ (alongside `if let`), keeping run-time checks visible
in strict Carbon source while preserving the option to relax later.

### Spelling unsafe conversions as `unsafe_as`

The main alternative syntax considered was avoiding the two keywords in sequence
with `unsafe_as`. It also looked at `try as` or `try_as` for comparison.

Advantages of `unsafe_as`:

-   Lexically simpler as it is a single word.
-   Many other languages use underscores for compound keywords.
    -   But Python at least does provide precedent with `not in` for omitting
        the underscore.
-   The separate keywords don't work for all cases we could imagine, see below.

Disadvantages of `unsafe_as`:

-   Unclear how composition with `try_as` would work.
-   Makes the use of `unsafe` for auditing unsafe constructs more difficult.

The issue also examined whether we want this to be _specific_ to `unsafe`, but
that continued to pose compositional challenges.

The leads decided on `unsafe as`: separate modifier keywords, but specifically
where they are meaningfully modifiers, meaning there is a hierarchy of
operations with a core keyword whose variations the modifiers select, and the
keywords read well in isolation without changing meaning confusingly when
composed. A modifier structure highlights the relationship between the
operations and supports auditing on either component. We could imagine other
compound words that would struggle to meet both criteria, such as `raw_init`,
and this decision doesn't implicate those one way or the other. When we come to
such a keyword, we'll need to decide whether to have both forms at the same
time, or make some other adjustment.

### Placing the `unsafe` declaration modifier earlier

Carbon's declaration modifiers are currently ordered
`Access -> Extern -> Extend -> Decl -> Static -> Evaluation` (in
`toolchain/check/keyword_modifier_set.h`). Because `unsafe` must combine with
`Decl` modifiers such as `final` (and, in future proposals, `virtual`,
`override`, `abstract`, and `default`), it requires its own modifier group. This
proposal places `unsafe` last, immediately before the introducer keyword (for
example,
`extend final unsafe impl`, `extend unsafe adapt`,
`private extern unsafe interface`, and future `extend unsafe base` or
`private static eval unsafe fn`). We considered two earlier positions:

1.  **After `Access` and `Extern`, before `Extend`** (for example,
    `unsafe extend final impl`, `unsafe final impl`, `unsafe extend adapt`,
    `private extern unsafe interface`, and future `unsafe extend base` or
    `private unsafe virtual fn`).
2.  **First, before `Access`** (for example, `unsafe private interface`,
    `unsafe extend final impl`, and future `unsafe private virtual fn`).

Advantages of placing `unsafe` earlier:

-   Makes `unsafe` more prominent near the start of a declaration (and always at
    the start of the declaration under option 2) rather than behind
    `extend final` or `private static eval`.
-   Reads more naturally when the safety requirement applies to `extend` rather
    than the introducer itself, such as
    `unsafe extend impl as Core.UnsafeAs(A);` inside an `impl` body (exposing an
    unsafe member function of a safe interface as safe) or a future
    `unsafe extend base`.
-   Option 1 still preserves Carbon's `Access`-first rule.

Disadvantages of placing `unsafe` earlier:

-   Splits the contiguous `unsafe <introducer>` pair (`unsafe impl`,
    `unsafe interface`, `unsafe adapt`, and future `unsafe fn`) whenever
    `extend`, `final`, `virtual`, `static`, or `eval` is present, conflicting
    with the modifier-plus-core-keyword structure chosen for `unsafe as` and
    Carbon's outer-to-inner modifier ordering (access control, linkage, and
    scope extension outside; entity kind closest to the introducer).
-   Option 2 also breaks Carbon's rule that access modifiers (`private` and
    `protected`) always come first.

We place `unsafe` immediately before the introducer to keep
`unsafe <introducer>` contiguous and consistent with `unsafe as` (as well as
Rust's `pub const unsafe fn` and `pub unsafe trait`), preserve `Access`-first
and `extend final`, and follow outer-to-inner modifier ordering, accepting the
mid-line position and `extend unsafe ...` phrasing.
