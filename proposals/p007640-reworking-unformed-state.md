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
    -   [Spelling `MaybeUnformed` as a keyword qualifier](#spelling-maybeunformed-as-a-keyword-qualifier)
    -   [Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`](#opting-into-coremaybeunformedself-on-coreassignwith)
    -   [Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`](#implementing-coreassignwith-on-coremaybeunformedt)
    -   [Synthesizing `Core.IsUnformed` with a `match_first` blanket on `Core.Eq`](#synthesizing-coreisunformed-with-a-match_first-blanket-on-coreeq)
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
    unformed/formed assignment alongside compiler-sealed
    `Core.AssignToUnformedWith` and `Core.AssignDefaultOrUnformedWith`),
    destruction, and hardening of objects that might be unformed.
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
-   Member functions cannot declare that they accept a maybe-unformed receiver,
    leaving `Core.MaybeUnformed(T)` with no safe operations.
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
`Core.IsUnformed` and otherwise relying on defensive hardening.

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
_definitely unformed_, or _maybe unformed_ (plus a static-only _uninitialized_
state for `Core.DefaultOrUnformed`-only generics), and resolves each direct
formed use in three cases:

1.  **Compile-time flow check for definite and static-only _uninitialized_
    states**: If flow analysis proves the place is _definitely initialized_, the
    use is valid with no run-time check. If flow analysis proves the place is
    _definitely unformed_ (or static-only _uninitialized_), the use is a
    compile-time error unless explicitly bypassed with `unsafe as T` (where
    syntactically applicable; see `return var;` below) or, for a _definitely
    unformed_ place in permissive Carbon, passed to a non-`const` C++ `T&` or
    `T*` parameter (treated as a potential
    [output parameter](#passing-unformed-objects-into-c-code)).
2.  **Uniform compile-time error for _maybe unformed_ in strict Carbon**:
    Otherwise, the place is _maybe unformed_ (for example, initialized on some
    incoming paths and unformed on others, including paths that are dynamically
    unreachable when the compiler cannot prove them unreachable, demoted by a
    call that may leave it unformed, or a symbolic `T: Core.UnformedInit` local
    without static `Core.Default`). In
    [strict Carbon](/docs/design/safety/README.md#safety-modes), using it
    directly as a formed `T` is a compile-time error for **all** types --
    regardless of whether `T` implements `Core.IsUnformed` -- unless explicitly
    bypassed with `unsafe as T` (see
    [alternatives](#implicit-run-time-coreisunformed-checks-in-strict-carbon)).
    Safe explicit dynamic checks when `T` implements `Core.IsUnformed` (such as
    a fail-stop assertion carrying an initialization effect that promotes a
    tracked place, or `if let` to bind a formed value) are left as future work.
3.  **Permissive Carbon for _maybe unformed_**: In
    [permissive Carbon](/docs/design/safety/README.md#safety-modes), a direct
    formed use of a _maybe unformed_ place itself (as opposed to letting a
    temporarily unformed `T` field escape) is permitted without `unsafe as T`
    for all types, avoiding a type-dependent `Core.IsUnformed` cliff during C++
    migration. When `T impls Core.IsUnformed` holds statically, the use is
    guarded by an implicit local fail-stop `Core.IsUnformed` check (unless that
    use is bypassed with `unsafe as T` or passed to a non-`const` C++ `T&` or
    `T*` [parameter](#passing-unformed-objects-into-c-code), which skips the
    check beforehand); a passing implicit check does not refine the flow state,
    and is retained in permissive mode because being pure and local to the
    function makes it optimizer-friendly and expected to be cheap in practice.
    When `T impls Core.IsUnformed` does not hold statically, the use is
    unchecked and relies on defensive hardening below (whereas in strict Carbon,
    `x unsafe as T` is required and skips any check; a safe checked equivalent
    awaits the future explicit assertion).

In either safety mode, whenever an unformed, maybe-unformed, or static-only
_uninitialized_ place can reach an explicit `unsafe as T` or a permissive-mode
unchecked escape or unchecked formed use, the compiler applies defensive
initialization hardening at the unformed initialization sites that can reach it
(permissive-mode uses guarded by a fail-stop `Core.IsUnformed` check are
checked, not unchecked).

Achieving (1) and (2) suggests modeling unformed values in the type system,
while avoiding _flow-sensitive typing_, where the static type of a variable or
expression changes across control flow (for example, `x` having type
`Core.MaybeUnformed(SomeType)` before the loop and `SomeType` after). Making
static types flow-sensitive would cause overload resolution, generic deduction,
`impl` lookup, and `auto` deduction to depend on control-flow analysis,
introducing significant complexity across the language. Instead, we keep flow
sensitivity out of the type system: static types, overload resolution, generic
deduction, and interface witnesses are resolved prior to any flow analysis.
_Flow-sensitive checking_ then runs afterward as part of Carbon's memory safety
model, tracking per-place initialization state across control flow to check
validity, choose between the formed and unformed-initializing assignment
witnesses (which are required to have equivalent observable behavior on formed
targets), insert run-time `Core.IsUnformed` checks (for destruction and, in
permissive Carbon, for direct formed uses of _maybe unformed_ places), and
enable permitted elisions (direct initialization and destructor elision) --
without changing any static type, overload resolution, or generic deduction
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
on a non-`MaybeUnformed` place `x` of static type `T` through an identity-type
`x unsafe as T` (preserving `x`'s expression category and storage without
promoting `x` to _definitely initialized_), and can remove type qualifiers that
`as` cannot (`const`, `partial`, and [`MaybeUnformed`](#coremaybeunformedt);
treating `const` as a type qualifier here is provisional pending the memory
safety design's place-set mutability rules). Adding `const` or `partial` is
always a safe conversion, and adding `MaybeUnformed` (when `T` implements
`Core.UnformedInit`) is safe for initializing expressions, value expressions
(when `T` has a bit-preserving value representation or implements `Core.Copy`),
read-only (`const`) references and pointers, and **non-escaping** mutable
reference function-call arguments referring to places tracked by
[flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
(demoting the tracked place to _maybe unformed_ unless the callee declares an
initialization effect). Removing a qualifier -- or forming a mutable
`Core.MaybeUnformed(T)*` pointer from `T` (including `&(x unsafe as
Core.MaybeUnformed(T))` and `T*` -> `Core.MaybeUnformed(T)*`), binding a local
mutable `ref Core.MaybeUnformed(T)` alias to `T`, or converting an untracked
mutable reference such as `*p` or a container element to a mutable
`Core.MaybeUnformed(T)` -- requires `unsafe as` unless one of the following
exceptions applies:

-   Removing `const` requires `unsafe as` when the result is still a reference
    expression. When the conversion converts a reference expression to a value
    or initializing expression, removing `const` is safe because the result does
    not allow modification of the original object.
-   Removing `partial` requires `unsafe as` for a non-initializing expression
    when the class is not `final`. It is safe when the class is `final` (per
    [#6161](https://github.com/carbon-language/carbon-lang/issues/6161)) or for
    an initializing expression of a non-abstract class, because the vtable
    pointer is initialized as part of that conversion.
-   Removing `MaybeUnformed` from an expression of static type
    `Core.MaybeUnformed(T)` is only available for a value or reference
    expression (an initializing expression has not yet initialized an object, so
    `MaybeUnformed` cannot be removed from one). `Core.MaybeUnformed(T)`
    provides a built-in `unsafe as T` reference/value conversion (and implements
    `Core.UnsafeAs(T)` when `T: Core.Copy`), and does **not** implement
    `Core.As(T)` (so generic code constrained by `Core.As(T)` cannot bypass
    initialization checking). Safe `as T` is a built-in conversion permitted if
    and only if the operand is a tracked place that
    [flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
    proves is _definitely initialized_ (without changing the place's static
    type, overload resolution, or deduction); any other conversion to `T`
    requires `unsafe as T`.

The same rule applies through a pointer: converting `T*` to `U*` requires
`unsafe as` whenever the qualifiers on `T` and `U` do not permit a safe
reference conversion from `T` to `U`. Because pointers are untracked, removing
`MaybeUnformed` through a pointer (`Core.MaybeUnformed(T)*` -> `T*`) always
requires `unsafe as`.

Removing `const` corresponds to C++'s `const_cast`. Requiring `unsafe as` keeps
each unsafe conversion
[semantically narrow](/docs/design/safety/README.md#safe-and-unsafe-code).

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
allow an extending interface to narrow an `unsafe` member to safe, or by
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
crosses at least one `unsafe adapt` declaration, the types are instead
_unsafe-compatible_: they still share the same object representation, do not
satisfy `CompatibleWith`, and any built-in adapter conversion between them
requires `unsafe as`. Unsafe adapters can then explicitly implement `As` or
`ImplicitAs`, potentially doing so _conditionally_ or imposing other
restrictions such as only allowing conversion in one direction.

To make that possible, when an `interface` uses `extend impl` (directly or
transitively across an `extend impl` chain), we propose that an `impl` of that
interface can also write `extend impl` within its `impl`. Doing so requires that
a visible `impl` of the extended interface exist (resolved excluding the
enclosing `impl`'s own generated `extend impl` blanket, preventing
self-recursion), and incorporates that existing `impl` into the newly defined
`impl` rather than requiring it to be duplicated. This `extend impl` ends with a
semicolon `;`, instead of a definition block in curly braces `{`...`}`, and
supplies the definitions of the members inherited from the extended interface.
To integrate cleanly with
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md),
`unsafe adapt A;` generates non-`final` `Core.UnsafeAs` implementations when
`A: Core.Copy` (because `Core.UnsafeAs.Convert` takes a non-consuming `self` and
returns a new `Dest`, so synthesizing it for non-`Copy` types such as `Box(i32)`
would duplicate owning values; built-in category-preserving `unsafe as`
conversions for references, initializing expressions, bit-preserving value
expressions, and pointers remain available for all `A`, including non-`Copy`
types). An existing non-`final` `impl` that is incorporated in this way is
exempt from
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md)'s
overlap diagnostic against the extending interface's `final` blanket (since that
blanket forwards identically to it).

When incorporating an existing `impl` inside an `impl` body exposes an unsafe
conversion or function from the extended interface as safe on the extending
interface, the declaration must be written `extend unsafe impl` so the safety
obligation is marked for auditing. In this proposal, that rule applies to
reusing `Core.UnsafeAs` to implement `Core.As` or `Core.ImplicitAs`
(transitively through `Core.As`); generalizing it to arbitrary `unsafe` member
functions awaits the future `unsafe` function proposal. (By contrast, inside an
`unsafe impl` body, incorporating an existing `unsafe impl` of an extended
`unsafe interface` whose methods are already safe uses `extend impl as ...;`.)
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

Thus safe adapters are largely syntactic sugar around unsafe adapters (adding
`Core.As` implementations that incorporate `Core.UnsafeAs`, along with
`CompatibleWith` and unformed-state inheritance). Because a safe adapter
(`adapt T;` or `extend adapt T;`) shares the exact same valid value set as `T`,
it inherits `T`'s exact unformed and hardened state automatically **when it
declares no custom `Core.Destroy` implementation** (and is `final` with no
vtable), and cannot define a conflicting custom unformed state. A safe adapter
that declares a custom `Core.Destroy` implementation does not inherit `T`'s
unformed state (since `T`'s no-op destruction guarantee does not extend to the
new destructor); customizing
unformed or hardened state differently from `T` requires `unsafe adapt T;`
(which does not automatically inherit `T`'s unformed state).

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
> and `Core.MaybeUnformed(T)` conversion `impl`s, with `AsPrimitive` and
> `ImplicitAsPrimitive` incorporating it by way of `extend unsafe impl`.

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
access, `extern`, `extend`, declaration-kind (`final`, `virtual`, and so on),
`static`, and evaluation (`eval`/`must_eval`) modifiers (adding a trailing
`Unsafe` slot to `ModifierOrder` in `toolchain/check/keyword_modifier_set.h`).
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
member functions does not require `unsafe`, because the safety obligation is
discharged when writing `unsafe impl`. This complements safe interfaces that
declare `unsafe` member functions, such as `Core.UnsafeAs`: implementing
`Core.UnsafeAs` is safe because safe code cannot call `UnsafeAs.Convert`
(direct calls outside `unsafe as` and `extend unsafe impl` are disallowed until
`unsafe` functions are introduced), whereas performing the conversion requires
`unsafe`. Note the two distinct
contexts for `extend unsafe impl`: inside a `class` definition,
`extend unsafe impl as UnsafeIface { ... }` extends the class's API with an
`unsafe impl` of an `unsafe interface`; inside an `impl` body,
`extend unsafe impl as BaseIface;` (ending with `;`) incorporates an existing
`impl` of a base interface (such as safe `Core.UnsafeAs`) whose `unsafe` member
functions are being exposed as safe functions.

### `Core.MaybeUnformed(T)`

`Core.MaybeUnformed(T)` is the type of an object of type `T` that might be in an
unformed state. It is only defined for types `T` that have an unformed state
(`T: Core.UnformedInit`), and is a built-in type qualifier spelled as a
compiler-recognized, builtin-backed type constructor with
[unsafe adapter](#unsafe-adapters) semantics:

```carbon
package Core;

unsafe interface UnformedInit;

// Built-in type qualifier spelled as a compiler-recognized type constructor
// with unsafe-adapter semantics; idempotent so
// `MaybeUnformed(MaybeUnformed(T))` is `MaybeUnformed(T)`.
fn MaybeUnformed(generic T: UnformedInit) -> type = "maybe_unformed.make_type";
```

Because a plain library adapter class (`class MaybeUnformed(T: UnformedInit) {
unsafe adapt T; }`) would not be idempotent (`MaybeUnformed(MaybeUnformed(T))`
would be a distinct class), `Core.MaybeUnformed` is a compiler-recognized type
constructor backed by a builtin that collapses nested applications so
`Core.MaybeUnformed(Core.MaybeUnformed(T))` is the same type as
`Core.MaybeUnformed(T)`, matching `partial`. (This proposal does not specify a
`Core.MaybeUnformed(const T)` normalization rule, because `const` mutability is
being moved from object types to place sets in the memory safety design, and
C++ `const` subobjects must not acquire `Core.UnformedInit`.) Because it is
compiler-recognized,
`Core.MaybeUnformed(T)` may be named inside incomplete `Core.UnformedInit` and
acts as a deducible type pattern in `impl forall` declarations and generic
function signatures: matching `Core.MaybeUnformed(T)` against a
`Core.MaybeUnformed`-qualified type unwraps the outer qualifier and binds `T` to
the underlying non-`MaybeUnformed` type (failing deduction against a
non-`MaybeUnformed` type unless converted).

> **Open question:** Whether `Core.MaybeUnformed` should remain a builtin-backed
> idempotent type constructor, switch to a keyword qualifier, or adopt an
> alternative non-idempotent design is provisional and will be revisited in a
> follow-up design exploration; see
> [alternatives](#spelling-maybeunformed-as-a-keyword-qualifier).

Like an unsafe adapter, `Core.MaybeUnformed(T)` has the same object
representation as `T`, and converting a reference between `T` and
`Core.MaybeUnformed(T)` is a no-op at run time. Its value representation must
preserve all bits of the object representation (including bit patterns that are
invalid for `T`, such as a non-0/1 byte in `bool`, or uninitialized bytes), so
when `T`'s value representation does not preserve all object bits,
`Core.MaybeUnformed(T)` uses a pointer value representation instead. Types
without an unformed state cannot form `Core.MaybeUnformed(T)`; uninitialized
backing memory for arbitrary types (such as in containers) is represented using
raw storage instead (see
[alternatives](#defining-coremaybeunformedt-for-all-types)).

> **Note:** The prelude currently defines `Core.MaybeUnformed(T)` with
> `T: Destroy` as a class adapting a compiler builtin type, which is not yet
> idempotent or constrained to `Core.UnformedInit`.

`Core.MaybeUnformed(T)` exposes only:

-   The fields of `T` that participate in its unformed state (those named by
    `UnformedInit.StructT` below, with their types from `StructT`), preserving
    `T`'s `private`/`protected` access control and exposed as **read-only**
    (non-modifiable without `unsafe as`, rather than given `const`-qualified
    field types) for both `UnformedInvalid` and `UnformedNoop` types (mutating a
    participating field on `Core.MaybeUnformed(T)` requires using `unsafe as` to
    gain mutable access to the read-only field, preventing safe code from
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
> an explicit `impl` or receiver type here is forward-compatible with either
> resolution of
> [#6068](https://github.com/carbon-language/carbon-lang/issues/6068), since a
> fallback can be added later without breaking existing code.

A formed `T` is valid wherever `Core.MaybeUnformed(T)` is expected:

-   Whenever `T` implements `Core.UnformedInit`, the compiler provides a
    built-in category-preserving qualifier conversion from `T` to
    `Core.MaybeUnformed(T)` for initializing expressions, read-only (`const`)
    references, non-escaping mutable reference function-call arguments referring
    to tracked places, and value expressions whose `T` has a bit-preserving
    value representation (zero copy, referring to the same storage for
    references). Forming a mutable `Core.MaybeUnformed(T)*` pointer from `T`,
    binding a local mutable `ref Core.MaybeUnformed(T)` alias to `T`, or
    converting an untracked mutable reference (such as `*p` or a container
    element) to a mutable `Core.MaybeUnformed(T)` requires `unsafe as`, so an
    escaped mutable `Core.MaybeUnformed(T)` handle cannot later leave a `T`
    unformed while it is treated as _definitely initialized_ in safe code.
-   For copyable types (`T: Core.Copy & Core.UnformedInit`), `Core` also
    provides `impl forall [T: Copy & UnformedInit] T as
    ImplicitAs(MaybeUnformed(T))` (prioritized behind identity
    `T as ImplicitAs(T)` in a `final match_first` block in `Core`, so
    declaration order takes precedence over type-structure specificity without a
    negative constraint). Requiring `T: Core.Copy` on `ImplicitAs` mirrors
    identity `T as ImplicitAs(T)` in `core/prelude/operators/as.carbon` and
    prevents duplicating a non-copyable owning object such as `Box(T)` through
    `ImplicitAs.Convert(self) -> MaybeUnformed(T)`.

> **Note:** The toolchain currently provides this conversion as a built-in
> conversion on reference expressions.

Converting an expression of static type `Core.MaybeUnformed(T)` to `T` is a
safe built-in `as T` conversion if and only if the operand is a tracked place
that
[flow-sensitive checking](#flow-sensitive-restrictions-on-objects-that-might-be-unformed)
proves is _definitely initialized_, and requires
[`unsafe as`](#unsafe-conversions) otherwise (`Core.MaybeUnformed(T)` does not
implement `Core.As(T)`). `unsafe as` is also used to convert an unformed object
to its raw storage type in order to initialize a new value into it without
running a destructor. Both conversions preserve reference expressions and refer
to the same underlying storage, and the `unsafe as` conversions also apply to
pointers to these types.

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

// An `impl` of `Default` whose `Self` is or can be instantiated to
// `Core.MaybeUnformed(...)` is rejected at its declaration.
interface Default {
  fn Op() -> Self;
}

// Compiler-enforced sealing to the two blanket implementations below; user
// types customize uninitialized `var` declarations by implementing `Default` or
// `UnformedInit`.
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

Disallowing implementations of `Core.DefaultOrUnformed` outside that `final
match_first` block in `Core` is a compiler-enforced rule (not enforced by `final
match_first` alone, since
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md) only
rejects overlapping `impl`s for types already matching `Default & Destroy` or
`UnformedInit & Destroy`). Consequently,
`T.impl(Core.DefaultOrUnformed.ResultT)` is always either `T` or
`Core.MaybeUnformed(T)`, both of which have the same object representation as
`T`. Because the `Default` arm sets `ResultT = T`, it never forms
`Core.MaybeUnformed(T)` for types that implement `Core.Default` without
`Core.UnformedInit`. Rejecting any `impl` of `Core.Default` whose `Self` is or
can be instantiated to `Core.MaybeUnformed(...)` prevents safe code from
implementing `Core.MaybeUnformed(MyBox) as Core.Default` to return
`MyBox.impl(Core.UnformedInit.Op)()` and thereby starting `var y:
Core.MaybeUnformed(MyBox);` as _definitely initialized_; because `Core.Default`
has no extra type parameters, the orphan rule already prohibits downstream open
blankets, so this rejects no valid blanket `impl`s. Because
`Core.DefaultOrUnformed` is used strictly for local `var x: T;` declarations
(which must be destructible at scope exit), it declares `require impls Destroy;`
and constrains `let ResultT: Destroy;` directly (leaving `Core.Default` and
`Core.UnformedInit` themselves free of a `Core.Destroy` requirement, and relying
on `Core.MaybeUnformed(T)` implementing `Core.Destroy` whenever `T:
Core.UnformedInit & Core.Destroy`). That gives a generic function such as `fn
G(generic T: Core.DefaultOrUnformed) { var x: T; }` an ordinary `Core.Destroy`
witness for `ResultT` -- running formed `T`'s `Core.Destroy` in the
`Core.Default` arm and `Core.MaybeUnformed(T)`'s unformed-safe `Core.Destroy` in
the `Core.UnformedInit` arm -- to destroy `x` if it exits scope while still in
the static-only _uninitialized_ state without forming `Core.MaybeUnformed(T)` or
needing a bespoke compiler-sealed destruction witness (and `T`'s `Core.Destroy`
once `x` is _definitely initialized_).

> **Note:** `core/prelude/default.carbon` currently defines
> `Core.DefaultOrUnformed` returning `Self` without `ResultT` or
> `require impls Destroy`; updating it to the definition above keeps
> `Core.MaybeUnformed(T)` constrained to `T: Core.UnformedInit`. In addition,
> `toolchain/check/handle_let_and_var.cpp` currently applies
> `Core.DefaultOrUnformed` to all non-field `var` declarations; it will need to
> restrict the `Core.UnformedInit` fallback to local variables inside function
> bodies as specified below.

The `Core.DefaultOrUnformed` fallback to `Core.UnformedInit` applies strictly to
**local** `var x: T;` declarations inside function bodies (including
`returned var`), where flow-sensitive checking tracks initialization before use.
Package-scope globals and `static var` class variables have no function-local
control-flow graph (and may be accessed across functions or threads), so a
non-local `var g: T;` without an initializer requires `T impls Core.Default` --
otherwise it must provide an explicit initializer or be declared explicitly as
`Core.MaybeUnformed(T)` (when `T: Core.UnformedInit`, initialized with
`T.impl(Core.UnformedInit.Op)()` plus hardening when enabled, so all readers see
its static `Core.MaybeUnformed(T)` type and cannot unwrap it without
`unsafe as`).

When a local variable `var x: T;` is declared inside a function body without an
initializer:

-   If `T` has the form `Core.MaybeUnformed(U)`, `x` always invokes
    `U.impl(Core.UnformedInit.Op)()` (or `Core.UnformedHardenInit.Op()` plus any
    automatic fill when [hardening](#hardening-the-unformed-state) applies),
    never `Core.Default`, and starts in the _definitely unformed_ flow state.
-   Otherwise, type checking requires `T impls Core.DefaultOrUnformed`
    (otherwise the declaration is invalid), and initializes `x`'s storage in
    place by calling `T.impl(Core.DefaultOrUnformed.Op)()` -- except that when
    the `UnformedInit` arm is selected and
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
        a static-only _uninitialized_ flow state that rejects direct formed uses
        until `x` is assigned (absent `unsafe as T`) and cannot convert to
        `Core.MaybeUnformed(T)`.

Resolving leads issue
[#6739](https://github.com/carbon-language/carbon-lang/issues/6739)'s question
about generic parameters, an unconstrained `T: type` does not satisfy
`Core.DefaultOrUnformed` and is rejected, whereas `T: Core.Default &
Core.Destroy`, `T: Core.UnformedInit & Core.Destroy`, and
`T: Core.DefaultOrUnformed` (which implies `Core.Destroy`) are all accepted:

-   With `T: Core.Default & Core.Destroy`, the first arm of `final match_first`
    matches unconditionally (`ResultT = T`), and `x` starts _definitely
    initialized_.
-   With `T: Core.UnformedInit & Core.Destroy` (without static `Core.Default`)
    or `T: Core.DefaultOrUnformed` (without static `Core.Default` or
    `Core.UnformedInit`), `ResultT` is symbolic because the `Default` arm has
    higher priority than the `UnformedInit` arm in `final match_first`. Static
    flow checking uses the _maybe unformed_ (for `T: Core.UnformedInit`) or
    static-only _uninitialized_ (for `T: Core.DefaultOrUnformed`) start state,
    avoiding any contradiction when a concrete instantiation implements
    `Core.Default` (so _definitely unformed_ always means genuinely unformed at
    run time, while direct formed uses before initialization -- by assignment
    or, for `T: Core.UnformedInit`, an initialization effect -- remain
    compile-time errors in strict Carbon even when `T: Core.IsUnformed`, and for
    static-only _uninitialized_ in permissive Carbon as well; in permissive
    Carbon, a _maybe unformed_ symbolic `T: Core.UnformedInit` local follows the
    permissive-mode rule below, fail-stopping on non-`Default` instantiations
    when `T impls Core.IsUnformed` holds statically and otherwise running
    unchecked with defensive hardening). Assigning `x = rhs;` before `x` is
    known to be formed requires
    `T impls Core.AssignToUnformedWith(U)` when `T: Core.UnformedInit`, or
    `T impls Core.AssignDefaultOrUnformedWith(U)` strictly when `x` is in the
    static-only _uninitialized_ state (both are compiler-sealed interfaces
    defined in [Assignment and destruction](#assignment-and-destruction) that
    directly require `Core.AssignWith(U)`).
-   For **both** `T: Core.UnformedInit` (without static `Core.Default`) and `T:
    Core.DefaultOrUnformed`, the `Core.DefaultOrUnformed` arm concrete `T`
    actually selects determines `x`'s **initial** run-time flow state:
    instantiating either generic with a concrete type that implements
    `Core.Default` initializes `x` with `Core.Default.Op()` in the _definitely
    initialized_ state (running `T`'s `AssignWith` and destructor as formed
    while `x` remains initialized, and applying normal _maybe unformed_
    assignment and destruction if `x` is subsequently demoted, for example by
    passing `ref Core.MaybeUnformed(T)` without an initialization effect).
    Instantiating it with a `Core.UnformedInit`-only type initializes `x` in the
    _definitely unformed_ state and executes the unformed assignment and
    destruction paths (where skipping destruction or `Core.IsUnformed`, or
    replacing assignment with direct initialization on a _definitely unformed_
    place, is a permitted elision).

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
// Conceptually bridged as follows; at the first declaration of each
// `UnformedInvalid` or `UnformedNoop` `impl`, the compiler declares and
// synthesizes the matching `UnformedInit` `impl` per implementing type,
// inheriting its `final` modifier and generic `forall` header (so
// `UnformedNoop.StructT` and bridged `Op` resolve statically for parameterized
// types rather than staying symbolic behind `UnformedInvalid` under #5337,
// `require impls UnformedInit` is satisfied immediately, and direct
// `UnformedInit` `impl`s in user libraries do not collide with a cross-file
// `final` blanket):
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

When `UnformedInit` (or `UnformedHardenInit`) is bridged from a constant
`UnformedInvalid`, `UnformedNoop`, or `UnformedHarden` implementation, its `Op`
is compile-time evaluable (allowing outer types such as `Box(T)` and
`OptionalBox(T)` to invoke it inside `where Value = ...;`); a direct custom
`UnformedInit.Op` (such as for a C++ type with a non-trivial default
constructor) may be runtime-only.

The `StructT` associated type of `UnformedInit` is a struct type with a subset
of the field names of `Self`, where each field's type is either _compatible_ or
_unsafe-compatible_ with the corresponding field type of `Self`. It specifies
which fields of `Self` are initialized in the unformed state; any other fields
are left uninitialized. Producing an unformed object initializes those fields in
place from the corresponding fields of a `StructT` value (for example,
initializing a `Ptr(T)` field of `Box(T)` from a `Core.MaybeUnformed(Ptr(T))`
field in `StructT`). It is an unchecked safety precondition of `unsafe impl`
that every value a participating field can hold in a formed or unformed `Self`
is a valid representation of its corresponding `StructT` field type.

Allowing unsafe-compatible field types in `StructT` does not let safe code
treat an unformed value as formed without `unsafe`:

-   `Core.MaybeUnformed(T)` exposes each participating field with its type from
    `StructT` rather than its declared type in `T`, preserving `T`'s access
    control and exposing those fields as **read-only** (non-modifiable without
    `unsafe as`, rather than given `const`-qualified field types; mutating a
    participating field on `Core.MaybeUnformed(T)` requires using `unsafe as` to
    gain mutable access to the read-only field). Reading a
    `Core.MaybeUnformed(Ptr(T))` field from `Core.MaybeUnformed(Box(T))` still
    yields a read-only `Core.MaybeUnformed(Ptr(T))` and requires `unsafe as` to
    convert to `Ptr(T)`. For `UnformedInvalid`, any participating field whose
    `StructT` type is compatible with its declared type in `T` must be `private`
    (so external safe code cannot write the sentinel value onto a formed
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
`StructT` is an overridable associated type). A type that implements
`UnformedNoop` (or `UnformedInit` directly without `IsUnformed`) must have a
no-op destructor for every representation whose `StructT` fields equal `Value`
(or are produced by `UnformedInit.Op`) and whose remaining bytes are arbitrary;
uniform assignment on unformed and maybe-unformed targets is provided
separately and type-safely through `Core.AssignUnformedWith` below rather than
as an unchecked precondition on formed `Core.AssignWith`. A type may not
implement both `UnformedNoop` and `IsUnformed`. Because `Core.StaticDestroy`
always runs `Core.SubobjectDestroy.Op` after a class's `Core.Destroy.Op` body,
the compiler enforces structural destruction checks on these implementations:

-   For `UnformedNoop` (or direct `UnformedInit` without `IsUnformed`), every
    non-participating field (and any non-polymorphic base subobject, or the
    adapted type of an `unsafe adapt T;`) must have a trivial destructor so
    unconditional member destruction never destroys uninitialized bytes, and
    every participating field's **declared type on `Self`** (not merely its
    widened `StructT` type) must be a `Core.MaybeUnformed` type, implement
    `Core.UnformedNoop` (or direct `UnformedInit` without `IsUnformed`,
    excluding member-wise synthesized composites that contain non-trivial
    `Core.IsUnformed` members), or have a trivial destructor. In particular,
    widening a non-trivially destructible `IsUnformed` field such as `var b:
    Box(i32);` to `Core.MaybeUnformed(Box(i32))` in `UnformedNoop.StructT` is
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
        (since abandoning an unformed `UnformedInvalid` object skips member
        destructors).
    -   An `UnformedInvalid` implementation whose participating fields are all
        declared with `Core.MaybeUnformed(...)` types on `Self` (such as
        `OptionalBox`'s `ptr` field, where a formed `Self` can already hold
        those fields unformed) is rejected unless a non-`MaybeUnformed` field or
        custom `IsUnformed` distinguishes unformed representations from formed
        values.

For composite types that do not customize `UnformedInit` -- tuples, structs,
arrays, and `final`, non-vtable
[nominal data classes](/docs/design/classes.md#nominal-data-classes)
(`impl as Core.Data {}` with all-public fields and no custom `Core.Destroy`
implementation) -- an unformed state is synthesized member-wise (or
element-wise) by the compiler when all members implement `Core.UnformedInit`,
initializing each member in place with its own `UnformedInit.Op()` (and
member-wise `UnformedHardenInit` when any member has hardening):

-   Empty structs `{}`, empty tuples `()`, and zero-length arrays `array(T, 0)`
    always synthesize `UnformedNoop` (and `Core.AssignUnformedWith`).
-   Non-empty composites whose members all have no-op unformed destruction
    (implement `UnformedNoop`, have trivial destructors, or have direct no-op
    `UnformedInit` without `IsUnformed`) synthesize a no-op unformed state:
    `UnformedNoop` when every member's unformed value is a compile-time constant
    (such as `UnformedNoop` or trivially destructible `UnformedInvalid`
    members), otherwise direct `UnformedInit` without `IsUnformed` (for example,
    when a member has a runtime-only C++ default constructor). Otherwise (when
    at least one member has non-trivial `IsUnformed`-checked destruction, or is
    itself such a member-wise composite), the composite synthesizes member-wise
    `UnformedInit` without whole-object `IsUnformed`, and destroying the
    composite destroys each member according to its own rule.
-   Eligible non-empty composites (without self-referential member
    relationships) also synthesize member-wise `Core.AssignUnformedWith(Self)`
    whenever every member `M` implements `Core.AssignToUnformedWith(M)` and
    `Core.Copy` (generalizing to `Core.Move` or `Core.Copy` once move semantics
    land), so _maybe unformed_ member-wise composites without whole-object
    `IsUnformed` or `UnformedNoop` remain assignable through
    `Core.AssignToUnformedWith`.
-   `Core.MaybeUnformed(Composite)` exposes read-only `Core.MaybeUnformed`
    access to each member (by field name for structs/data classes, or by element
    access for tuples/arrays).

Because this synthesis only combines member implementations that already uphold
their unformed-state invariants, user composite types do not write
`unsafe impl`. Safe adapters (`adapt T;` or `extend adapt T;`) that are `final`,
have no vtable, and declare no custom `Core.Destroy` implementation inherit
`T`'s exact unformed and hardened state automatically and cannot define a
conflicting custom unformed state; safe adapters with a custom `Core.Destroy`
implementation do not inherit `T`'s unformed state, and customizing unformed
state on an adapter requires `unsafe adapt T;`.
Custom implementations of the unformed-state interfaces are restricted initially
to `final` classes without a vtable (`base`, `abstract`, and vtable-bearing
classes are disallowed to prevent leaving a base subobject unformed through a
`base` pointer and virtual dispatch through an uninitialized vtable; see
[Class types with a vtable](#class-types-with-a-vtable)).

`StructT` and `Value` are declared `private` so that implementing an unformed
state does not expose the names, types, or sentinel values of private fields
outside the prelude and language implementation. We give `private` on an
`interface` member the following provisional semantics (analogous to
[`private virtual` and `private abstract` class methods](/docs/design/classes.md#private-access)):

-   Any `impl` of the interface (including `impl`s in external libraries) may,
    and when there is no `default` must, define the `private` member (using
    `where Name = ...;` inside the `impl` body for associated constants, per
    [#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md),
    or a member definition inside the `impl` body).
-   Outside of defining the member in an `impl`, a `private` interface member is
    accessible only within the library that declares the `interface` (and to
    language-synthesized operations for `Core` interfaces). External code cannot
    look up, read, call, or constrain on a `private` interface member, and
    extending the interface (`extend impl` or `extend require impls`) does not
    expose `private` members in the extending scope's API.

> **Future work:** A dedicated generics access-control proposal may refine the
> exact visibility scope of `private` interface members (for example, `friend`
> declarations on interfaces versus library-wide access) or introduce separate
> syntax for members that external `impl`s can define without reading.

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
and downstream libraries cannot add unseen hardening implementations that
violate a synthesized `IsUnformed` check. Generic code should constrain
parameters with `Core.UnformedInit` or `Core.IsUnformed`, rather than
`Core.UnformedInvalid` or `Core.UnformedNoop`. Both _invalid state_ categories
above (trivial destruction and checked destruction) use `UnformedInvalid`
(differing only in whether skipping destruction when `IsUnformed` returns `true`
is an optimization or required for correctness), while the _valid no-op state_
category uses `UnformedNoop`.

> **Future work:** We should probably provide default implementations of most of
> these interfaces when the members have implementations. Spelling that out and
> picking the specific default options isn't handled here and is future work.

> **Future work:** Minting a new invalid sentinel bit pattern (such as `0` for
> `Ptr(T)` or `-1` for `Bool`) or asserting no-op destruction for a custom
> destructor genuinely requires `unsafe`, whereas _delegating_ a class's
> unformed state to a field that already defines one is compiler-verifiable and
> safe (for example, `Box(T)` delegating `UnformedInvalid`, `UnformedHarden`,
> and `IsUnformed` to its non-`MaybeUnformed` `private var ptr: Ptr(T)`, or
> `OptionalBox(T)` delegating `UnformedNoop` to
> `ptr: Core.MaybeUnformed(Box(T))` when it has no custom destructor or
> assignment). A future proposal (using safe field-level annotations attached to
> `var` declarations or reflection) could provide concise, non-`unsafe` syntax
> for these compiler-verifiable delegating cases as sugar over the interfaces
> here.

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

Note that `Op` takes its object parameter as `Core.MaybeUnformed(Self)`, the
opt-in described above. `IsUnformed` is an `unsafe interface` because the
language and safe library code rely on `Op` being pure (side-effect-free, so the
compiler may elide or duplicate calls, such as when skipping a trivial
destructor) and returning `true` for every representation in the type's unformed
representation set and `false` for every formed value (for example, when
skipping non-trivial destructors, selecting initialization versus assignment,
guarding permissive-mode formed uses, and implementing niche storage or future
explicit checks); an implementation that violates this contract causes undefined
behavior.

For a type implementing `UnformedInvalid` that does not forward-declare a custom
`IsUnformed` implementation beforehand, the compiler declares a synthesized
`IsUnformed` implementation at the first declaration of the `UnformedInvalid`
`impl`, inheriting its `final` modifier and generic `forall` header (satisfying
[#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md)
so intra-file queries never poison `IsUnformed` lookup, and supporting private
classes in `impl` files as well as API files), provided that:

-   `UnformedInvalid.StructT` is non-empty and has non-zero size,
-   every field of `UnformedInvalid.StructT` has a unique object representation,
    uses built-in or compiler-synthesized `Core.Eq` (with no user-defined
    `Core.Eq` implementation on the field or transitively on its members), and
    has neither `Core.MaybeUnformed(...)` nor raw storage as either its
    `StructT` type or its declared field type on `Self`, and
-   any hardening implementation for the type also qualifies for synthesis (see
    [Hardening the unformed state](#hardening-the-unformed-state) for the
    hardening synthesis rules and ordering requirements).

Requiring unique object representations per field (rather than across `StructT`
as a whole) permits multi-field structs such as `{.tag: u8, .id: u64}` without
reading inter-field padding, while disabling synthesis for floating-point types
(avoiding `NaN != NaN` and `-0.0 == +0.0` hazards) and padded types. Excluding
user-defined `Core.Eq` ensures the synthesized comparison is pure, reflexive,
deterministic, and bit-exact (so eliding `IsUnformed` on trivial destructors is
unobservable and custom equality cannot misfire on formed values). The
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
implementation must be pure and return `true` for every representation in the
type's unformed representation set, not only the representation written by
`UnformedInit.Op`.

`Core.MaybeUnformed(T)` intentionally does **not** implement `Core.IsUnformed`:
an unformed representation of `T` is a _valid_ value of `Core.MaybeUnformed(T)`
(just as an unformed `Box(T)` is the valid empty state of `OptionalBox(T)`). If
`Core.MaybeUnformed(T)` forwarded `Core.IsUnformed`, generic code such as
`Core.Optional(Core.MaybeUnformed(T))` would select the niche `OptionalStorage`
implementation and silently conflate `.Some(unformed)` with `.None`. Instead,
`Core.MaybeUnformed(T)` implements `Core.UnformedInit` (whose destructor is a
no-op on unformed `T` representations, delegating initialization and hardening
to `T`), and callers holding a `value: Core.MaybeUnformed(T)` query `T`'s
implementation directly by way of `value.(T.impl(Core.IsUnformed.Op))()`.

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
        destructor is trivial, skipping it has no effect, so both the
        `IsUnformed` test -- even if non-trivial, such as `b > 1` for `bool` --
        and the destructor can be elided).
    -   For a composite type whose unformed state is synthesized member-wise
        without whole-object `IsUnformed`, destroying an unformed or
        maybe-unformed object destroys each member according to its own rule.
    -   Otherwise (for `UnformedNoop` or direct `UnformedInit` without
        `IsUnformed`), destruction runs unconditionally (and is a no-op if the
        object happens to be unformed).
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
delegating to `T`, and implements `Core.Destroy` whenever `T: Core.Destroy`
(following the _maybe unformed_ destruction rule above). It implements neither
`Core.IsUnformed`, `Core.UnformedInvalid`, nor `Core.UnformedNoop`, and because
the root of `Core.MaybeUnformed(T)` is declared in `Core`, user libraries cannot
implement any of the six unformed-state interfaces for it. Containers that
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
without `Core.IsUnformed` such as `Int(N)`, custom `UnformedNoop` types with
custom assignment logic, and any `Core.IsUnformed` type opting into a custom
branch-free path -- we introduce a safe interface `Core.AssignUnformedWith(U)`
(with convenience constraint `Core.AssignUnformed`), paired with two
compiler-sealed dispatch interfaces in `Core`: `Core.AssignToUnformedWith(U)`
(for assigning to unformed, maybe-unformed, or `Core.MaybeUnformed(T)` targets)
and `Core.AssignDefaultOrUnformedWith(U)` (for assigning to uninitialized
`var x: T;` targets in `Core.DefaultOrUnformed`-only generics). Leaving
`Core.AssignWith` on `Core.MaybeUnformed(T)` with no special initializing role
preserves checked-generics substitution for open `T: type` `AssignWith` blankets
while preventing safe code from forging formed values out of unformed targets; a
`final` forwarding `impl` aligns `Core.MaybeUnformed(T) as Core.AssignWith(U)`
with `T as Core.AssignToUnformedWith(U)` whenever the latter holds:

```carbon
package Core;

// Existing simple assignment for formed targets (unchanged).
interface AssignWith(U: type) {
  fn Op(ref self: Self, other: U);
}
constraint Assign { extend require impls AssignWith(Self); }

// Uniform assignment valid for both unformed and formed targets, leaving `self`
// definitely initialized (using placeholder effect syntax). `Op` must not
// escape any mutable `MaybeUnformed(Self)` pointer or reference derived from
// `self` out of the call (enforced by the memory safety model's non-escaping
// place-set rules alongside `[[init(^self)]]`). An `impl` whose `Self` is or
// can be instantiated to `Core.MaybeUnformed(...)` is rejected at its
// declaration.
interface AssignUnformedWith(U: type) {
  require impls UnformedInit;
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}
constraint AssignUnformed { extend require impls AssignUnformedWith(Self); }

// One-way non-`final` blankets supplying `T as AssignWith(U)` from
// `AssignUnformedWith`. A type may still specialize formed-target
// `AssignWith(U)` provided its observable behavior on formed targets is
// equivalent to whichever `AssignUnformedWith` path applies.
match_first {
  impl forall [U: type, T: AssignUnformedWith(U)] T as AssignWith(U) {
    fn Op(ref self: Self, other: U) {
      // `self` may be untracked (such as `*p` or a container element), so the
      // conversion uses `unsafe as`. Sound because `self` starts formed,
      // `AssignUnformedWith.Op` cannot escape a mutable `MaybeUnformed(Self)`
      // derived from `self`, and `[[init(^self)]]` leaves `self` formed on
      // return.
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

// Compiler-sealed interface (no implementations outside the `final match_first`
// block below) for assigning a `U` to an unformed or maybe-unformed `Self` (or
// a place of static type `Core.MaybeUnformed(Self)`). User types customize
// unformed assignment through `Core.AssignUnformedWith`.
interface AssignToUnformedWith(U: type) {
  require impls UnformedInit & AssignWith(U);
  fn Op(ref self: MaybeUnformed(Self), other: U) [[init(^self)]];
}

final match_first {
  // 1. Direct uniform assignment (`Int(N)`, composites, assignable C++ types
  // with a synthesized unformed state, custom `UnformedNoop`, or `IsUnformed`
  // types opting into a custom branch-free path).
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
  // `U == T` by way of `Core`'s identity `T as ImplicitAs(T)`). `other` is
  // evaluated strictly before testing `IsUnformed(self)`. (`Copy` generalizes
  // to `Move` or `Copy` once move semantics land.)
  impl forall [U: type, T: IsUnformed & Destroy & Copy & AssignWith(U)
               where U impls ImplicitAs(.Self)]
      T as AssignToUnformedWith(U) {
    fn Op(ref self: MaybeUnformed(T), other: U) [[init(^self)]] {
      if (self.(T.impl(IsUnformed.Op))()) {
        // Materialize `new_val: T = other as T;`, re-check
        // `if (not self.(T.impl(IsUnformed.Op))()) { destroy(self); }`, and
        // initialize `self`'s storage from `new_val` (eliding the temporary
        // and re-check only when `other` is already a non-overlapping
        // initializing expression of `T` or a pure bitwise copy, never when
        // user-defined `ImplicitAs` or `Copy.Op` runs).
        ...
      } else {
        (self unsafe as T).(T.impl(AssignWith(U).Op))(other);
      }
    }
  }

  // 4. `UnformedNoop` fallback when `U` implicitly converts to `T`. Evaluates
  // and materializes `other as T` strictly before destroying `self` (a no-op
  // when unformed) and initializing `self` from the materialized `T`. (`Copy`
  // generalizes to `Move` or `Copy` once move semantics land.) Types whose
  // formed `AssignWith(U)` is not observably equivalent to
  // destroy-then-initialize from `other as T` must implement
  // `AssignUnformedWith(U)` (matched in arm 1).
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

// Aligns generic `AssignWith` on `MaybeUnformed(T)` with concrete `m = u;`
// whenever `T` implements `AssignToUnformedWith(U)` (under #5337, takes
// priority over overlapping non-`final` blankets and rejects subsumed concrete
// `impl`s, without giving `AssignWith.Op` an `[[init(^self)]]` effect).
final impl forall [U: type, T: AssignToUnformedWith(U)]
    MaybeUnformed(T) as AssignWith(U) {
  fn Op(ref self: MaybeUnformed(T), other: U) {
    self.(T.impl(AssignToUnformedWith(U).Op))(other);
  }
}

// Compiler-sealed interface (no implementations outside the `final match_first`
// block below) for assigning a `U` strictly to a place in the static-only
// _uninitialized_ state (under `Core.DefaultOrUnformed`), never to a
// _definitely unformed_ or _maybe unformed_ (such as moved-from) place.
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
    // because this arm overlaps the higher-priority `Default` arm; whenever
    // this arm is selected, `T` does not implement `Default` (since
    // `AssignToUnformedWith(U)` requires `AssignWith(U)` and this arm requires
    // `Destroy`), so `ResultT` is `MaybeUnformed(T)`.
    fn Op(ref self: T.impl(DefaultOrUnformed.ResultT), other: U)
        [[init(^self)]] {
      (&self unsafe as MaybeUnformed(T)*)
          ->(T.impl(AssignToUnformedWith(U).Op))(other);
    }
  }
}
```

`Core.AssignUnformedWith(U)` is a safe interface (an `impl` whose `Self` is
`Core.MaybeUnformed(...)`, or can be instantiated to `Core.MaybeUnformed(...)`
such as a blanket over `T: Core.UnformedInit`, is rejected at its declaration so
checked-generics substitution is preserved; this restriction is conservative and
can be relaxed in the future once `[[init(^self)]]` semantics and the
interaction with `Core.MaybeUnformed` idempotence and the `final` forwarding
`Core.AssignWith` `impl` are specified): its receiver has static type
`Core.MaybeUnformed(Self)`, so the type system prevents the body from reading
uninitialized non-`StructT` fields or mutating `StructT` fields without using
`unsafe as` to gain mutable access to a read-only field, and verifies that
`self` is initialized before returning (`[[init(^self)]]`). In addition,
`Core.AssignUnformedWith(U).Op` must not escape any mutable
`Core.MaybeUnformed(Self)` pointer or reference derived from `self` out of the
call (enforced by the memory safety model's place-set and non-escaping rules
alongside `[[init(^self)]]`). That contract makes the `Core.AssignWith` blanket
sound even when called on an untracked `ref self: Self` (such as `*p` or a
container element): `self` starts formed, cannot escape as a mutable
`Core.MaybeUnformed(Self)` handle, and is formed again on return (while
transitioning `self` to unformed during the call remains governed by the
pointer-invalidation rules below). Because `Core.AssignToUnformedWith(U)` is
compiler-sealed strictly to those four `Core` arms (none of which matches
`U = Core.MaybeUnformed(T)` unless `T` explicitly implements safe
`AssignUnformedWith` verifying `[[init(^self)]]`), safe code cannot implement a
no-op initializing assignment or forge a formed `T` from an unformed
`Core.MaybeUnformed(T)` (even in the presence of an open downstream
`impl forall [T: type] T as Core.AssignWith(Tag)` blanket for a downstream type
`Tag`). In arm 3, materializing `new_val: T = other as T;` and re-checking
`Core.IsUnformed` before initializing `self` prevents a time-of-check to
time-of-use double-initialization (and leak) if a user-defined `Core.ImplicitAs`
or `Core.Copy.Op` initializes `self` through an aliased handle; the temporary
and re-check may be elided only when `other` is already a non-overlapping
initializing expression of `T` or a pure bitwise copy. Both arms 3 and 4 require
`Core.Destroy & Core.Copy` (generalizing to `Core.Move` or `Core.Copy` once move
semantics land) because they may destroy `self` and initialize `self` from a
materialized temporary `new_val`; pinned, non-movable, non-copyable types (such
as self-referential types) must implement `Core.AssignUnformedWith(U)` directly
(matched in arm 1) to initialize `self` in place. For a `Core.UnformedNoop` type
that relies on arm 4, its formed `Core.AssignWith(U)` must be observably
equivalent to destroy-then-initialize from `other as T`; otherwise the type must
implement `Core.AssignUnformedWith(U)` directly (matched in arm 1). Finally,
`Core.AssignDefaultOrUnformedWith(U)` is restricted strictly to places in the
static-only _uninitialized_ state, never _definitely unformed_ or _maybe
unformed_ (such as moved-from) places: if a concrete `T` implements both
`Core.Default` and `Core.UnformedInvalid`, arm 1 is selected, so calling it on a
moved-from place would invoke formed `Core.AssignWith` on an unformed `T`.

The blanket dependencies are acyclic and terminating at the query level: for a
non-`MaybeUnformed` type `T`, `AssignUnformedWith` feeds both `T as AssignWith`
and `T as AssignToUnformedWith`, `T as AssignWith` feeds
`T as AssignToUnformedWith` and `T as AssignDefaultOrUnformedWith`, and
`T as AssignToUnformedWith` feeds both `T as AssignDefaultOrUnformedWith` and
the `final` forwarding `MaybeUnformed(T) as AssignWith`. Because matching the
pattern `Core.MaybeUnformed(T)` against `Core.MaybeUnformed(X)` always binds `T`
to the unwrapped non-`MaybeUnformed` type `X` (strictly decreasing the
`Core.MaybeUnformed` base-type count under Carbon's
[termination rule](/docs/design/generics/details.md#termination-rule)), and
because `Core.MaybeUnformed(...)` itself never implements `AssignUnformedWith`,
`IsUnformed`, or `UnformedNoop` (so it can never satisfy
`AssignToUnformedWith`), the `final` forwarding `impl` cannot cycle through
`MaybeUnformed` idempotence; nor does it overlap `final impl` declarations of
`Core.AssignWith` on user types `MyType`, or subsume open non-`final` blankets
such as `impl forall [T: type] T as Core.AssignWith(Tag)` under
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md). In
addition, `require impls` directly supplies `T impls AssignWith(U)` in checked
generics with no special constraint inference. Built-in types
(`Int(N)`, floats, pointers, `bool`), assignable C++ types with a synthesized
unformed state, and eligible composite types (tuples, structs, arrays, and
`final`, non-vtable, custom-destructor-free nominal `Core.Data` classes without
self-referential member relationships) whose every member `M` implements
`Core.AssignToUnformedWith(M)` and `Core.Copy` (generalizing to `Core.Move` or
`Core.Copy` once move semantics land) synthesize
`Core.AssignUnformedWith(Self)` automatically.

Because `other: T` in `AssignWith(T)` is a non-consuming value binding, the
`IsUnformed` and `UnformedNoop` fallback arms above require `U impls
ImplicitAs(.Self)` (which for `U == T` holds when `T: Copy`). Move-only
assignment (for types such as `Box(T)` and `OptionalBox(T)`, or moving
assignments such as `*p = ~x;`) will follow the same sealed pattern --
evaluating and materializing the right-hand side strictly before testing
`IsUnformed(self)` or destroying `self` -- once consuming `var` assignment
parameters and move semantics are specified in separate proposals. Similarly,
`Core.MaybeUnformed(T)` does not support assigning another
`Core.MaybeUnformed(T)` in this proposal (preserving
[#257](/proposals/p000257-initialization-of-memory-and-variables.md#allow-assigning-an-unformed-object-to-another-unformed-object)'s
restriction on unformed-to-unformed assignment until move semantics are
specified).

With these interfaces, simple assignment `lhs = rhs;` (with `rhs: U`) resolves
its witnesses statically during type checking, evaluates `lhs`'s place and
evaluates `rhs` strictly before selecting and executing the assignment, and uses
two cases in flow-sensitive checking based on `lhs`'s **post-`rhs`** flow state
(so, for example, `b = TakeAndMake(ref b);` does not call formed
`Core.AssignWith` after `rhs` leaves `b` unformed, and
`y = InitAndMake(ref y);` does not directly overwrite a `y` that `rhs` just
initialized; see [simple assignment semantics](/docs/design/assignment.md)):

-   When `lhs` has static type `T` and its post-`rhs` flow state is _definitely
    initialized_: calls `lhs.(T.impl(Core.AssignWith(U).Op))(rhs)` (which uses
    the blanket from `Core.AssignUnformedWith` unless `T` provides an observably
    equivalent specialized `Core.AssignWith(U)`).
-   Otherwise -- when `lhs` has static type `T` and its post-`rhs` flow state is
    _definitely unformed_, _maybe unformed_, or static-only _uninitialized_, or
    when `lhs` has static type `Core.MaybeUnformed(T)`: materializes `rhs`
    strictly before inspecting `lhs` (so an aliased move cannot leave `lhs`
    unformed after `IsUnformed` has already been tested), and dispatches through
    the compiler-sealed `T as Core.AssignToUnformedWith(U)` witness -- or,
    strictly when `lhs` is in the static-only _uninitialized_ state, through
    `T.impl(Core.AssignDefaultOrUnformedWith(U).Op)` (using `Core.AssignWith(U)`
    when concrete `T` selects `Core.Default` and `Core.AssignToUnformedWith(U)`
    when it selects `Core.UnformedInit`). The assignment is invalid if no arm
    matches (such as an `IsUnformed` or `UnformedNoop` type whose
    `AssignWith(U)` takes a `U` that cannot initialize `T`, such as
    `AssignWith(StringView)`). A successful assignment leaves a tracked target
    place _definitely initialized_. On a place whose post-`rhs` flow state is
    _definitely unformed_, skipping `Core.IsUnformed` or no-op destruction, or
    replacing a compiler-synthesized `Core.AssignUnformedWith` call (not a
    user-defined one), and directly initializing `lhs` from `rhs` (skipping the
    temporary copy and destruction) is a permitted elision; it is unspecified
    whether this elision occurs. Constructing a returned object directly in
    `lhs`'s storage (return-slot initialization) is permitted only when `lhs` is
    _definitely unformed_ and `rhs` cannot read or write any place overlapping
    `lhs` (not even read-only, such as reading a participating `StructT` field
    through a read-only `Core.MaybeUnformed(T)` reference or pointer); otherwise
    `rhs` must be materialized into a fresh disjoint temporary first.

In generic code constrained to `T: Core.UnformedInit` (without
`Core.IsUnformed`), destruction selects per specific among the `Core.IsUnformed`
path, the member-wise composite path, and the `Core.UnformedNoop`/direct no-op
`Core.UnformedInit` path (using _definitely initialized_ as the initial
run-time flow state when concrete `T` selected `Core.Default` through
`Core.DefaultOrUnformed`, with normal flow transitions still applying
afterward), while assignment to an unformed or maybe-unformed target requires
`T impls Core.AssignToUnformedWith(U)` (or
`T impls Core.AssignDefaultOrUnformedWith(U)` strictly for static-only
_uninitialized_ places in `Core.DefaultOrUnformed`-only generics) and dispatches
cleanly through its sealed interface witness.

> **Note:** In the toolchain today, assignment is a built-in operation rather
> than `Core.AssignWith`, `Core.AssignUnformedWith`,
> `Core.AssignToUnformedWith`, and `Core.AssignDefaultOrUnformedWith`. When
> `Core.AssignWith` is added to the prelude, these companion interfaces and
> blanket implementations will be added alongside it.

### Hardening the unformed state

In [build modes](/docs/design/safety/README.md#build-modes) with hardening
enabled (such as the release build mode), the compiler applies baseline
initialization hardening automatically. A type can also specify a dedicated
representation to use when hardening an unformed object, similar to how the
[partial class type](/docs/design/classes.md#partial-class-type) can initialize
an unformed vtable pointer to a null or poison vtable depending on the build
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
packages or compilation units within the same program (or across sites in a
function), `IsUnformed` must recognize both values regardless of the build mode
of the code performing the check.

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

// Compiler-bridged per implementing type at the first declaration of each
// `UnformedHarden` `impl`, inheriting its `final` modifier and generic `forall`
// header (just as `UnformedInvalid` and `UnformedNoop` bridge to
// `UnformedInit`, so direct `UnformedHardenInit` `impl`s in user libraries do
// not collide with a cross-file `final` blanket under #5337):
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
`UnformedInit.StructT`, and must additionally be a superset of
`UnformedInit.StructT`'s fields, since hardening may initialize more of the
object but never less. Neither `UnformedHardenInit` nor `UnformedHarden`
provides defaults, since customizing hardening only makes sense when specifying
a concrete hardened state. _Hardening_ an unformed object when the language
leaves it unformed means setting those fields to the result of
`UnformedHardenInit.Op`, along with any additional initialization (such as zero-
or pattern-filling) the compiler performs for security in the face of unsafe
code. Any automatic compiler fill is applied before (or only to bytes outside)
the `StructT` fields written by `UnformedInit.Op` or `UnformedHardenInit.Op`, so
that the fields participating in the unformed state are never overwritten and
`IsUnformed` continues to recognize the object. Hardening happens only when the
language leaves an object unformed or uninitialized (never to fully formed
objects, and without replacing explicit calls to `UnformedInit.Op` in user or
library code), and there is no restriction on whether both `UnformedInit.Op` and
`UnformedHardenInit.Op` are called or only one.

The hardened value must be consistent with the type's unformed-state category:

-   A type implementing `UnformedInvalid` must harden to an invalid
    representation that is in its unformed representation set and recognized by
    `IsUnformed`.
-   A type implementing `UnformedNoop` must harden to a representation whose
    destruction is also a valid no-op (and compatible with any
    `AssignUnformedWith` implementation).

When a type implements `UnformedInvalid` without a prior custom `IsUnformed`
declaration, the compiler declares `T as Core.IsUnformed` immediately at the
first declaration of the `UnformedInvalid` `impl`, inheriting its `final`
modifier and generic `forall` header (satisfying
[#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md)
so intra-file queries never poison lookup, and working equally for private
classes in `impl` files). Any `UnformedHarden` or `UnformedHardenInit`
implementation for a type relying on synthesized `IsUnformed` (along with the
`UnformedInvalid` definition itself) must be both declared and defined in the
**same file** as the type declaration (for any type declared in an API file,
whether public or `private`, that same API file and never an `.impl.carbon`
file, matching [`impl` access rules](/docs/design/generics/details.md#access) so
importers never observe a synthesized `IsUnformed` that misses a hardening
`impl` or its `StructT`/`Value`), after `UnformedInvalid`'s first declaration
(which supplies the bridged `UnformedInit` requirement), and before `IsUnformed`
synthesis completes -- no later than the end of the class body for an in-class
`UnformedInvalid`, or the earlier of the first point where `IsUnformed.Op`'s
definition is required (such as compile-time evaluation) and the end of the
declaring file for an out-of-class `UnformedInvalid`. (Because `Core.IsUnformed`
has no associated constants and is already forward-declared at
`UnformedInvalid`'s first declaration, optional witness lookup prior to flow
checking does not complete synthesis, keeping this cutoff identical in strict
and permissive Carbon.) A later hardening declaration (or deferred definition)
in the defining library is an error, and downstream libraries cannot declare
hardening because all six unformed-state interfaces are restricted to the
defining library or `Core`:

-   If `UnformedInvalid.StructT` is non-empty with non-zero size, every field of
    `UnformedInvalid.StructT` has a unique object representation, uses built-in
    or compiler-synthesized `Core.Eq` (no user-defined `Core.Eq` on the field or
    transitively on its members), and has neither `Core.MaybeUnformed(...)` nor
    raw storage as either its `StructT` type or its declared field type on
    `Self`, and no overlapping `UnformedHardenInit` implementation exists for
    the type, synthesized `IsUnformed.Op` checks
    `(self unsafe as UnformedInvalid.StructT) == UnformedInvalid.Value`.
-   If `UnformedInvalid.StructT` meets those requirements and every overlapping
    hardening implementation is an `UnformedHarden` implementation (matching the
    same type structure) whose `StructT` fields also all meet those same
    requirements (including checking both each field's `StructT` type and its
    declared field type on `Self` against `Core.MaybeUnformed(...)` and raw
    storage), synthesized `IsUnformed.Op` checks both values
    (`UnformedInvalid.Value` and `UnformedHarden.Value`) using mandatory
    left-to-right short-circuiting `or`, evaluating the `UnformedInvalid` check
    before the `UnformedHarden` check. Within the `UnformedHarden` check, fields
    belonging to `UnformedInvalid.StructT` are compared strictly before any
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
    or when any overlapping (including conditional or narrower-specialization)
    `UnformedHarden` or `UnformedHardenInit` implementation cannot itself
    synthesize a covering `IsUnformed` -- synthesis is disabled (rather than
    silently calling user `Eq` or missing a hardened representation), so
    `UnformedInvalid`'s `require impls IsUnformed` requires an explicit
    `unsafe impl` of `IsUnformed` forward-declared before `UnformedInvalid`.

Because `IsUnformed`, `UnformedHardenInit`, and `UnformedHarden` are all
`unsafe interface`s, maintaining consistency between custom implementations is
an unchecked safety precondition of `unsafe impl` whose violation causes
undefined behavior (though the compiler may still diagnose violations on a
best-effort basis when `IsUnformed.Op(UnformedHardenInit.Op())` can be evaluated
at compile time).

We expect some code to fall back to unsafe initialization, especially around C++
interop or during a migration from existing C++ API designs. In these cases we
expect the compiler to do some amount of hardening automatically, to prevent any
bugs in that unsafe code from being as easily exploited, for example
[Clang's trivial auto variable initialization](https://clang.llvm.org/docs/ClangCommandLineReference.html#cmdoption-clang-ftrivial-auto-var-init).

When an unformed, maybe-unformed, or static-only _uninitialized_ place escapes
the scope that tracks its initialization state (through a pointer, reference, or
escaping `Core.MaybeUnformed(T)` initializer), or reaches any `unsafe as` cast
(including `unsafe as T` casts on `Core.IsUnformed` types, so hardened sentinels
such as `0xAAAA_AAAA_AAAA_AAAA` and non-participating field fills are still
written on release bug paths), a permissive non-`const` C++ `T&`/`T*` call, or
another permissive-mode unchecked formed use, the compiler cannot know at the
escape, cast, or unchecked formed-use site whether the object is already formed
-- and for types without `IsUnformed`, it cannot test at run time or mutate a
possibly-formed object. Instead, defensive hardening is applied at the unformed
initialization sites (such as `var x: T;`) that can reach such an escape,
unchecked cast, or unchecked formed use, so that if the object is still unformed
when accessed, its storage holds a deterministic hardened representation.

> **Future work:** Specify the exact flow-analysis rules determining which
> unformed initialization sites require defensive hardening once the memory
> safety model's flow analysis and function effect annotations are finalized.

### Flow-sensitive restrictions on objects that might be unformed

A local variable declared inside a function body without an explicit initializer
starts out _definitely unformed_ when its type is `Core.MaybeUnformed(...)` or a
concrete type implementing `Core.UnformedInit` without `Core.Default`, _maybe
unformed_ when its type is a symbolic (generic or dependent) type implementing
`Core.UnformedInit` without statically implementing `Core.Default`, or in the
static-only _uninitialized_ state in generic code constrained only to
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
_definitely unformed_, or _maybe unformed_ -- plus the static-only
_uninitialized_ state for generic `var x: T;` constrained only to
`Core.DefaultOrUnformed`. Where control flow merges two distinct primary states,
the result is _maybe unformed_ (merging static-only _uninitialized_ with
_definitely initialized_ remains _uninitialized_ until assigned on all paths).
Any untracked mutable escape or partial write also demotes a place to _maybe
unformed_ -- including mutating a non-formed place through `x unsafe as T`,
forming a mutable `Core.MaybeUnformed(T)*` pointer or local mutable `ref
Core.MaybeUnformed(T)` alias with `unsafe as`, passing a non-escaping `ref
Core.MaybeUnformed(T)` argument without an initialization effect, or mutating a
participating `StructT` field on a `Core.MaybeUnformed(T)` place after using
`unsafe as` to gain mutable access to the read-only field -- so that a newly
initialized object cannot have its destructor skipped and a formed place written
with an unformed field cannot safely convert back with `as T`. (As an exception,
mutating or forming a mutable escape of a static-only _uninitialized_ place
through `x unsafe as T` keeps its _static_ flow state _uninitialized_ -- since
`T` is not statically known to implement `Core.UnformedInit`, so
`Core.MaybeUnformed(T)` cannot be formed and a `ref T` cannot legally leave a
`Core.Default`-initialized `T` unformed -- while transitioning the per-specific
run-time state of a `Core.UnformedInit`-only instantiation from _definitely
unformed_ to _maybe unformed_, disabling _definitely unformed_ destructor-skip
and direct-initialization elisions.) When a mutable `Core.MaybeUnformed(T)`
pointer, reference, or alias is formed with `unsafe as` (including from an
untracked `T*` or by removing `const` from a read-only `Core.MaybeUnformed(T)`
pointer or reference), it is the caller's `unsafe` obligation not to use it to
leave the underlying place (whether a tracked or untracked `T`, or a tracked
`Core.MaybeUnformed(T)`) unformed **while** that place is treated as _definitely
initialized_ (whether already formed or subsequently promoted by
re-initialization or an initialization effect), nor to initialize it while it is
still treated as _definitely unformed_ (for example, after removing `const`
without demoting the place). For a place `y` of static type
`Core.MaybeUnformed(T)`, safely forming a mutable `Core.MaybeUnformed(T)*`
pointer (such as `&y`) or mutable `ref` alias, or passing `ref y` to an escaping
`ref Core.MaybeUnformed(T)` parameter, is governed by the memory safety model's
place-set and aliasing rules: `y` must either be treated as untracked while that
mutable alias may be live (resuming as _maybe unformed_ once it is no longer
live), or be demoted to _maybe unformed_ across any operation that may write
through the alias, so an aliased write cannot leave `y` unformed while `y` is
treated as _definitely initialized_ (or initialize `y` while `y` is treated as
_definitely unformed_).

Flow-sensitive state is computed after type checking, so it cannot participate
in static types, overload resolution, or generic deduction. For simple
assignment, type checking resolves both the formed and unformed-initializing
witnesses up front; likewise, any statically available `Core.IsUnformed` witness
that may be needed for destruction or permissive-mode implicit fail-stop checks
is resolved optionally (without error when absent, and without completing
deferred `IsUnformed.Op` synthesis; see
[Hardening the unformed state](#hardening-the-unformed-state)) prior to flow
checking, while destruction in `T: Core.UnformedInit` or
`Core.DefaultOrUnformed` generics without static `Core.IsUnformed` continues to
select per specific, independent of flow checking. Flow checking then selects
between the assignment witnesses, inserts any required `Core.IsUnformed` checks,
and diagnoses invalid uses:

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
    types must be initialized on all paths or await a future flow-state-updating
    assertion, initialization-effect annotation, or `unsafe` return/assumption
    form):
    -   When its flow state is _definitely initialized_, it may be used directly
        as a `T` with no run-time check.
    -   When its flow state is _definitely unformed_ (or static-only
        _uninitialized_), using it directly as a formed `T` is always a
        compile-time error (unless explicitly bypassed with `unsafe as T`, or,
        for a _definitely unformed_ place in permissive Carbon, passed to a
        non-`const` C++ `T&` or `T*`
        [parameter](#passing-unformed-objects-into-c-code)).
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
        that use is bypassed with `unsafe as T`, or passed to a non-`const` C++
        `T&` or `T*` [parameter](#passing-unformed-objects-into-c-code), which
        skips the check beforehand). A passing implicit check does not refine or
        promote the flow state; the place remains _maybe unformed_ (so flow
        state, assignment, and destruction remain unaffected, and moving the
        code to strict Carbon still requires `unsafe as T` or a future explicit
        check). This check is kept in permissive Carbon despite being implicit
        because `Core.IsUnformed` is pure and the check is local to the
        function, so it is expected to be cheap in practice and optimizers may
        elide redundant checks when no intervening operation can modify the
        place (including through an alias). When `T impls Core.IsUnformed` does
        not hold statically (including member-wise composites without
        whole-object `Core.IsUnformed`), the use is unchecked and triggers
        defensive hardening at the unformed initialization sites that can reach
        it. Note that a symbolic or dependent local statically satisfying
        `Core.UnformedInit` without static `Core.Default` (such as `T` or `T*`)
        starts _maybe unformed_ and therefore compiles in permissive Carbon if
        used before initialization, fail-stopping on non-`Default`
        instantiations when `T impls Core.IsUnformed` holds statically and
        otherwise executing unchecked with defensive hardening.
    -   While _definitely unformed_ or _maybe unformed_ without `unsafe as`, the
        place may be assigned to (when `T impls Core.AssignToUnformedWith(U)`,
        making it _definitely initialized_), destroyed, or converted from `T` to
        `Core.MaybeUnformed(T)` by way of the built-in reference conversion (a
        read-only reference, including to bind a `Core.MaybeUnformed(T)` value
        parameter, or a non-escaping mutable `ref` call argument -- never
        `Core.ImplicitAs` or forming a `T` value expression, which require a
        formed `T`) so that it is restricted to `Core.MaybeUnformed(T)`'s safe
        API. When a place is _definitely unformed_ (not _maybe unformed_) and
        its type is a member-wise synthesized composite (tuple, struct, array,
        or `final`, non-vtable, custom-destructor-free nominal data class), it
        may also be initialized member-by-member with independent per-member
        flow tracking and per-member early-exit destruction (becoming
        _definitely initialized_ once all members are initialized; whole-object
        `Core.MaybeUnformed(T)` conversion is disallowed while members have
        mixed states because a composite `Core.MaybeUnformed(T)` place cannot
        express per-member tracking). Classes with a custom `UnformedInit` do
        not allow safe member-by-member initialization while unformed.
-   A place whose _static type_ is `Core.MaybeUnformed(T)` (such as a local,
    field, parameter, or dereferenced `Core.MaybeUnformed(T)*` pointer) is
    always usable at type `Core.MaybeUnformed(T)` regardless of its flow state:
    -   A local `var y: Core.MaybeUnformed(T);` without an initializer always
        invokes `T.impl(Core.UnformedInit.Op)()` (plus hardening when enabled,
        never `Core.Default`) and starts _definitely unformed_.
    -   A local `var y: Core.MaybeUnformed(T) = expr;` starts _definitely
        initialized_ **only** when `expr` initializes a formed `T` converted
        through the built-in `T -> Core.MaybeUnformed(T)` conversion or `Core`'s
        `final` `T: Core.Copy & Core.UnformedInit`
        `Core.ImplicitAs(Core.MaybeUnformed(T))` blanket (never a user-defined
        `Core.ImplicitAs`, which could return an unformed value), or when `expr`
        is a tracked _definitely initialized_ `Core.MaybeUnformed(T)`
        transferred without invoking a user-defined `Core.Copy` or
        `Core.ImplicitAs` (preventing a safe user
        `impl Core.MaybeUnformed(T) as Core.Copy` from returning an unformed
        value and forging a formed `y`). It starts _definitely unformed_ when
        initialized directly from `T.impl(Core.UnformedInit.Op)()` (or
        `T.impl(Core.UnformedHardenInit.Op)()`), and _maybe unformed_ otherwise.
        A `var` or `ref` parameter of static type `Core.MaybeUnformed(T)` starts
        _maybe unformed_.
    -   Assigning a formed value `rhs: U` through the compiler-sealed
        `T as Core.AssignToUnformedWith(U)` leaves a tracked place _definitely
        initialized_.
    -   `Core.MaybeUnformed(T)` does not implement `Core.As(T)`, and built-in
        `as T` is permitted if and only if the operand is a tracked place that
        flow analysis proves is _definitely initialized_ (compile-time error
        otherwise in both strict and permissive Carbon, even when `T` implements
        `Core.IsUnformed`, without changing the operand's static type, overload
        resolution, or deduction). Any conversion of a _definitely unformed_,
        _maybe unformed_, or untracked `Core.MaybeUnformed(T)` to `T` requires
        `unsafe as T`.

A function that initializes an argument or leaves a formed argument unformed
declares that effect in its signature. Safe conversion of a mutable `ref T` to
`ref Core.MaybeUnformed(T)` is restricted to **non-escaping** function-call
arguments referring to tracked places (leaving the exact place-set and effect
enforcement of non-escaping and `move_from` to follow-on memory safety
proposals). Passing a tracked place of type `T` or `Core.MaybeUnformed(T)` as a
non-escaping mutable `ref Core.MaybeUnformed(T)` argument leaves the place
_definitely initialized_ if the callee declares an initialization effect on it,
and _maybe unformed_ otherwise (since a callee accepting `ref
Core.MaybeUnformed(T)` is otherwise permitted to leave it unformed). Taking the
address `&x` of a variable `x` of static type `T` always has static type `T*`
(so it follows the formed-use rules above when `x` is not _definitely
initialized_). Forming a mutable `Core.MaybeUnformed(T)*` pointer from `T`
(including `&(x unsafe as Core.MaybeUnformed(T))` and `T*` ->
`Core.MaybeUnformed(T)*`), binding a local mutable `ref Core.MaybeUnformed(T)`
alias to `T`, or converting an untracked mutable reference (such as `*p` for `p:
T*` or a container element) to a mutable `Core.MaybeUnformed(T)` all require
`unsafe as` (and, on a tracked place `x`, demote `x` to _maybe unformed_),
because under non-exclusive mutable pointers a safe escaped
`Core.MaybeUnformed(T)*` could otherwise leave `x` unformed again while `x` is
treated as _definitely initialized_. Using a placeholder syntax for declared
effects:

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

Passing a `ref` argument to a `T` parameter therefore does not implicitly change
an object's initialization state; transitions come from declared effects in
either direction (see
[alternatives](#requiring-the-first-ref-call-to-initialize)).

> **Future work:** Extend the effect annotations to support conditional
> initialization (for example, a function that initializes an output parameter
> only when it returns `true`). Until conditional initialization effects are
> supported, callers of such functions must use `unsafe as` in strict Carbon
> (or to unwrap a place of static type `Core.MaybeUnformed(T)` in either mode).
>
> **Future work:** Introduce a safe way to use an explicit assertion to mutate a
> tracked place's flow state -- for example, asserting that a place is not
> unformed using `Core.IsUnformed` (testing that `Core.IsUnformed.Op` returns
> `false`) so that the assertion has the `[[init(^x)]]` effect and transitions
> the place to _definitely initialized_ (both for a _maybe unformed_ local
> `x: T`, including a `returned var` or a variable initialized in a loop known
> to be non-empty or a correlated-flag branch, and for a tracked
> `Core.MaybeUnformed(T)`, enabling subsequent `as T` without `unsafe as`). To
> be sound in safe code, such an assertion must remain an active fail-stop check
> in all build modes, including release builds (unlike a debug-only assertion),
> and obey the same tracked-place, non-escaping, and aliasing rules as
> `[[init(^x)]]` -- in particular, a `Core.MaybeUnformed(T)` (or read-only)
> place cannot remain promoted across a potentially aliasing mutable write that
> could leave it unformed. Whether this is spelled as a language-level assertion
> form or a library helper carrying `[[init(^x)]]` -- along with deduction on
> `T` versus `Core.MaybeUnformed(T)`, how a library helper discharges
> `[[init(^x)]]` (through a builtin or `unsafe` flow-state primitive backed by
> `Core.IsUnformed`'s contract), whether it can operate on read-only places
> without requiring a mutable `ref`, and whether _definitely unformed_ inputs
> are rejected at compile time or trap unconditionally -- is left to a future
> proposal alongside dynamic branching forms such as `if let`.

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
**permanently** invalidates all existing pointers, references, and active
borrows overlapping that place (including pointers into owned storage such as
heap allocations, whether static or flow-tracked locals), so an aliased `T*`
cannot observe an unformed object as formed; re-initializing the place later
does not resurrect previously invalidated pointers or references.

> **Note:** Carbon's principle on
> [low context sensitivity](/docs/project/principles/low_context_sensitivity.md#flow-sensitive-typing)
> sets a high bar for flow-sensitive typing, on the grounds that the type of a
> name changing based on surrounding `if` statements is too subtle.
> Flow-sensitive initialization tracking does not change the static type of a
> variable: a variable declared with type `T` has static type `T` throughout its
> scope, and the flow state only determines validity along with choosing between
> the pre-resolved formed and unformed-initializing assignment witnesses,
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
  // `Int(N) as Core.AssignWith(Int(N))` through the prelude blanket). Nothing
  // needs destroying first, as the destructor is always trivial.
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
  // taking a consuming `var` parameter) awaits Carbon's move-assignment design.
}
```

For example, `Optional(T*)` in `core/prelude/types/optional.carbon` currently
uses compiler builtins to construct and test for a null pointer:

```carbon
// Current implementation in `core/prelude/types/optional.carbon`.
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
pointer-specific builtins -- a single niche-storage implementation generalizes
to every `T: Copy & IsUnformed` (prioritized ahead of the default discriminant
storage in `match_first`):

```carbon
package Core library "prelude/types/optional";

impl forall [T: Copy & IsUnformed] T as OptionalStorage {
  where Type = MaybeUnformed(T);
  fn None() -> MaybeUnformed(T) {
    return T.impl(UnformedInit.Op)();
  }
  // Relies on the implicit conversion from `T`.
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
-   Moving objects (including consuming `var` parameters for move-only
    assignment)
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
imported C++ type depend on its C++ special member traits (with the "Unformed
state" column restricted to types without transitive `const` or reference
non-static data members, and where "unless value-init" reflects the open C++
interop question of whether Carbon synthesizes `Core.Default` as C++
value-initialization `{}` for trivially default-constructible C++ types):

| Default ctor | Destructor | Assignment | `Core.Default` | Unformed state |
| --- | --- | --- | --- | --- |
| Trivial | Trivial | Trivial | No (unless value-init) | `UnformedNoop` (`StructT = {}`) |
| Trivial | Trivial | Non-trivial / deleted | No (unless value-init) | None |
| Trivial | Non-trivial | Any | No (unless value-init) | None |
| Non-trivial | Trivial | Any | Yes (default ctor) | `UnformedInit` (`Op` default-constructs) |
| Non-trivial | Non-trivial | Any | Yes (default ctor) | None |
| None / deleted | Any | Any | No | None |

In the first row, a trivially default-constructible C++ type whose default
constructor leaves fields uninitialized cannot produce a formed object with
indeterminate member values in strict Carbon, so `var x: Cpp.SomeType;` uses the
synthesized `UnformedNoop` and synthesized `Core.AssignUnformedWith(Self)`
(unless `Core.Default` performs value-initialization). Rows 2 and 3
conservatively synthesize no unformed state because a non-trivial C++ destructor
cannot run on uninitialized bytes (row 3), while for row 2 a non-trivial C++
assignment operator expects an initialized target and may have observable
behavior that differs from destroy-then-initialize (and a deleted assignment
operator precludes declare-then-assign). In row 4, `Core.Default` takes priority
for `var x: Cpp.SomeType;`, while the synthesized `UnformedInit` (used directly
rather than `UnformedNoop` because a non-trivial C++ default constructor is not
a compile-time constant `Value`, while still having a no-op destructor; also
synthesizing `Core.AssignUnformedWith(Self)` when the type is assignable) allows
containing Carbon types to synthesize a member-wise unformed state.

To preserve the orphan rule and defining-library restriction on the six
unformed-state interfaces, customizing unformed state for specific C++ types is
done either on a Carbon wrapper adapter class (`unsafe adapt Cpp.SomeType;`) or
through future C++-interop customization attributes synthesized in `package
Cpp`.

#### C++ standard library types

Widely used C++ standard library vocabulary types should define unformed states
for ergonomic interop. For example, per
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md), non-null C++
pointers (`T* _Nonnull`) map directly to Carbon pointers (`T*`) and inherit
their `UnformedInvalid` state, while nullable C++ pointers map to
`Core.Optional(T*)` (using `T*`'s unformed state as niche storage); other
standard library types can customize unformed state through Carbon wrapper
adapters or `package Cpp` synthesis.

### Passing unformed objects into C++ code

C++ APIs that expect to initialize output parameters passed by non-`const`
reference or pointer (`T&` or `T*`) won't have the Carbon `Core.MaybeUnformed`
type to identify them. We propose that in
[permissive Carbon](/docs/design/safety/README.md#safety-modes) there is an
implicit `unsafe` escape strictly for such non-`const` `T&` and `T*` arguments
-- covering both `T* _Nonnull` (mapped to `T*`) and unannotated nullable C++
`T*` (mapped to `Core.Optional(T*)` per
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md), where `&x`
converts to `Core.Optional(T*)`), and never `const T&`, `const T*`, or by-value
`T` parameters, which cannot legitimately initialize the object -- so that these
APIs can be called with an unformed or maybe-unformed object (without emitting
an implicit `Core.IsUnformed` fail-stop check beforehand when the object is
_maybe unformed_). Skipping the prior check lets fallback initialization such as
`if (not Cpp.TryMake(&x)) { Cpp.InitFallback(&x); }` proceed without trapping
prematurely; because C++ signatures do not distinguish output parameters from
in-out parameters, an in-out C++ callee that reads `x` before writing is
likewise unchecked and relies on defensive hardening. Defensive hardening is
applied at the unformed initialization sites that can reach the call (rather
than mutating a possibly-formed object at the call site itself). After the call,
permissive Carbon transitions the object to _maybe unformed_ for **all** types
(rather than forging a _definitely initialized_ flow state). Because permissive
Carbon already permits direct formed uses of _maybe unformed_ places without
`unsafe as T`, no separate post-call diagnostic rule is needed:

-   When `T impls Core.IsUnformed` holds statically, subsequent direct formed
    uses are guarded by permissive Carbon's implicit local fail-stop
    `Core.IsUnformed` check (without refining the flow state).
-   When `T impls Core.IsUnformed` does not hold statically, subsequent direct
    formed uses are permitted without `unsafe as T`, unchecked and backed by
    defensive hardening (while still disallowing a temporarily unformed `T`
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

> **Future work:** A more concise helper or C++ interop annotation for
> strict-mode C++ output parameters (avoiding repeating `Cpp.T` and marking `t`
> initialized only _after_ the C++ call succeeds) is deferred until `unsafe`
> functions, place sets, and initialization effects are designed. An earlier
> draft proposed a `Core.AssumeFormed` helper returning `-> ref T` with
> `[[init(^x)]]`, which was dropped because it relied on the removed `bound`
> keyword ([#8110](https://github.com/carbon-language/carbon-lang/pull/8110)),
> fired `[[init(^x)]]` when `AssumeFormed` returned _before_ the C++ initializer
> ran (allowing standalone or sibling-argument reads of unformed `t`), and
> lacked `unsafe` at call sites while returning an escaping `ref T`.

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
    preserving bit patterns (including uninitialized bytes or invalid niche
    values) that would be invalid for a formed `T`.
-   Both allow a formed `T` to convert safely into the wrapper, while converting
    an arbitrary `Core.MaybeUnformed(T)` or `MaybeUninit<T>` to a formed `T` is
    an `unsafe` operation (`unsafe as T` versus `assume_init`) requiring the
    caller to uphold initialization invariants.
-   When `T` has a trivial destructor and leaves all bytes uninitialized in its
    unformed state (`StructT = {}`), `Core.MaybeUnformed(T)` has the same
    representation and zero-overhead initialization and destruction as
    `MaybeUninit<T>`.

They also differ in important ways:

-   **Constrained to types with an unformed state**: `Core.MaybeUnformed(T)` is
    only defined when `T` implements `Core.UnformedInit`, whereas
    `MaybeUninit<T>` is defined for every `Sized` type `T`. Uninitialized
    backing memory for arbitrary types (such as in `Core.Optional(T)` or
    growable buffers) uses Carbon's raw storage mechanism rather than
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
    -   Strict handling of unformed state can reduce the need for defensive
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
        regressing safety and provides a clear path to increase safety in the
        space of initialization.
    -   `unsafe as`, `unsafe adapt`, and `unsafe impl` keep the conversions and
        invariant assertions that cannot be checked narrow and auditable, not
        regions of unchecked code.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code)
    -   Non-polymorphic C++ types with non-trivial default constructors keep
        working unchanged (and synthesize `UnformedInit` when trivially
        destructible and free of transitive `const` or reference fields so
        containing types can form composite unformed states); non-polymorphic
        trivially default-constructible, trivially destructible, trivially
        assignable C++ types (also free of transitive `const` or reference
        fields) synthesize `UnformedNoop` for uninitialized local declarations
        and composite unformed states; and other C++ types can customize
        unformed state through Carbon wrapper adapter classes (`unsafe adapt`)
        or future `package Cpp` synthesis while participating in Carbon's
        initialization checking and hardening.
    -   The permissive and strict modes give migrated code a path from calling
        C++ output parameter APIs freely to marking each such call explicitly.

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

An earlier draft of this proposal
([#5913](https://github.com/carbon-language/carbon-lang/pull/5913)) allowed an
unformed variable of type `T` to be passed as a `ref Core.MaybeUnformed(T)`
argument and assumed that the first such call initialized the variable, without
requiring effect annotations on function declarations.

Advantages:

-   Does not require effect annotations on function declarations.

Disadvantages:

-   Places an initialization obligation on the callee that is not expressed in
    the callee's signature, so the compiler cannot verify it when checking the
    callee.
-   Cannot distinguish functions that initialize a `ref` argument from functions
    that leave a `ref` argument unformed or only inspect it.

Whether a function initializes a `ref` parameter or leaves it unformed is part
of the function's contract and should be declared in its signature.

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
    of those names (for example, in fields, return types, or closures) without a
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
hardening often initializes a strict superset of `UnformedInit.StructT`, as in
`Int(N)` where `UnformedNoop` initializes `{}` while hardening initializes
`{.value: MakeInt(N)}` to `0`).

Advantages:

-   Two fewer interfaces in the prelude.
-   Automatically ensures that a type's hardened value uses the same semantic
    category (`UnformedInvalid` versus `UnformedNoop`) as its unformed value.

Disadvantages:

-   Duplicates optional hardening `StructT` and `Value` members across both
    `UnformedInvalid` and `UnformedNoop` (and runs into the same
    checked-generics difficulty with overridable dependent defaults if they are
    optional).
-   Does not generalize cleanly to custom non-constant `UnformedHardenInit`
    functions or to types implementing `UnformedInit` directly.

Keeping `UnformedHarden` and `UnformedHardenInit` separate lets types opt into
customizing their hardened `StructT` and value cleanly without complicating the
common unformed-state interfaces.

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
    or compilation units built in different modes (an object created unformed in
    a hardened library would not be recognized by `IsUnformed` in an unhardened
    caller or destructor, and conversely).
-   Provides no way to express both a cheap unformed value and a more expensive
    hardened value simultaneously across different sites in the same program.

We reject this alternative because `IsUnformed` must agree across compilation
units regardless of how each unit is built.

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
    actually supports an unformed state.

Constraining `Core.MaybeUnformed(T)` to `T: Core.UnformedInit` keeps its
initialization and destruction semantics uniform and separates unformed state
from raw uninitialized storage. Starting with the constrained definition is also
forward-compatible: relaxing the constraint later if generic use cases motivate
it is non-breaking, whereas adding a constraint later would break existing code.

### Spelling `MaybeUnformed` as a keyword qualifier

`Core.MaybeUnformed(T)` could be written as a keyword qualifier, such as
`unformed T`, matching `const T` and `partial T`.

Advantages:

-   Syntactically consistent with `const T` and `partial T`, which are already
    idempotent built-in type qualifiers.
-   Avoids relying on compiler-recognized idempotence for a type constructor
    spelled like a library declaration in `Core`.
-   Shorter to write in parameter and field declarations.

Disadvantages:

-   Adds a new keyword and type-expression grammar form for a construct used far
    less frequently than `const`.
-   Parameterized type syntax composes uniformly with library types and generic
    constraints (`T: Core.UnformedInit`) without special-casing a constrained
    qualifier in the type grammar and constraint checker.

We retain the `Core.MaybeUnformed(T)` spelling provisionally as a
compiler-recognized, builtin-backed type constructor, and plan to revisit both
the spelling and whether `MaybeUnformed` should be an idempotent qualifier
versus an alternative design in a follow-up design exploration.

### Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`

Instead of introducing `Core.AssignUnformedWith(U)`, we could let an
implementation of `Core.AssignWith(U)` opt in to handling unformed and
maybe-unformed targets by declaring `ref self: Core.MaybeUnformed(Self)` (and
require `Core.UnformedNoop` types without an opt-in to support formed
`AssignWith` on unformed bytes).

Advantages:

-   Fewer interfaces in `Core`.

Disadvantages:

-   Requires a special-case receiver-narrowing rule in interface matching that
    does not fit witness-table dispatch cleanly in checked generics.
-   For `Core.UnformedNoop` types that do not opt in, passes unformed storage to
    an `AssignWith` implementation whose receiver has static type `Self`, so the
    type system cannot prevent safe reads of uninitialized fields.
-   Does not provide a sealed initializing-assignment interface
    (`Core.AssignToUnformedWith(U)`) for assigning directly to a place of static
    type `Core.MaybeUnformed(T)` or to generic `Core.UnformedInit` /
    `Core.DefaultOrUnformed` variables.

Introducing safe `Core.AssignUnformedWith(U)` (alongside the compiler-sealed
`Core.AssignToUnformedWith(U)` and `Core.AssignDefaultOrUnformedWith(U)`
dispatch interfaces) keeps `Core.AssignWith(U)` fixed at `ref self: Self`, gives
uniform assignment type-safe access to `Core.MaybeUnformed(Self)`, provides
destroy-then-initialize assignment for `Core.UnformedNoop` types by default, and
prevents open `AssignWith` blankets from forging formed values out of unformed
targets.

### Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`

An earlier draft dispatched unformed and maybe-unformed assignment through
`Core.MaybeUnformed(T) as Core.AssignWith(U)` in a `final match_first` block in
`Core` (attempting to prohibit external implementations of `Core.AssignWith` for
`Core.MaybeUnformed(T)`), rather than introducing dedicated compiler-sealed
`Core.AssignToUnformedWith(U)` and `Core.AssignDefaultOrUnformedWith(U)`
interfaces on `Self = T`.

Advantages:

-   Two fewer interfaces in `Core`, reusing `Core.AssignWith` directly for
    `Core.MaybeUnformed(T)` and `Core.DefaultOrUnformed.ResultT`.

Disadvantages:

-   `Core.AssignWith` is an open interface, so it cannot be sealed for one
    family of `Self` types without breaking checked-generics substitution: a
    downstream library can legally write a safe blanket
    `impl forall [T: type] T as Core.AssignWith(Tag)` for a local type `Tag`.
    Allowing `Core.MaybeUnformed(Box(i32))` to fall through to that blanket lets
    safe code forge a formed `Box(i32)` from an unformed one, while blocking it
    causes a checked generic `fn F[T: type](ref x: T, t: Tag) { x = t; }` to
    fail when instantiated with `T = Core.MaybeUnformed(Box(i32))`.
-   `Core.AssignWith.Op` does not carry the `[[init(^self)]]` effect, so the
    initializing contract had to live outside the interface signature.
-   Deducing `T impls Core.AssignWith(U)` (and
    `T.impl(Core.DefaultOrUnformed.ResultT) impls Core.AssignWith(U)`) from
    `Core.MaybeUnformed(T) impls Core.AssignWith(U)` required bespoke compiler
    inference rather than ordinary `require impls`.

Dedicated compiler-sealed `Core.AssignToUnformedWith(U)` and
`Core.AssignDefaultOrUnformedWith(U)` interfaces keyed on `Self = T` avoid all
three problems while leaving `Core.AssignWith` on `Core.MaybeUnformed(T)` with
no special initializing role.

This design reflects an inherent three-way trade-off for `=` on
`Core.MaybeUnformed(T)` -- a design cannot simultaneously provide all three of:

1.  Open generic blankets such as
    `impl forall [T: MyInterface] T as Core.AssignWith(LocalTag)` (since under
    separate compilation another library can implement `MyInterface` for
    `Core.MaybeUnformed(Foo)`),
2.  Concrete `m = u;` on static `Core.MaybeUnformed(T)` unconditionally routing
    to initializing `T as Core.AssignToUnformedWith(U)`, and
3.  Generic-versus-concrete substitution equivalence for `=` on
    `Core.MaybeUnformed(T)`.

This proposal chooses (1) and (2) at the cost of (3), narrowed by adding the
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md) `final`
forwarding `impl` of `Core.MaybeUnformed(T) as Core.AssignWith(U)` for
`T: Core.AssignToUnformedWith(U)`. Under
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md), open
non-`final` blankets such as `impl forall [T: type] T as Core.AssignWith(Tag)`
are not subsumed and remain valid, while on the overlap (whenever
`T impls Core.AssignToUnformedWith(U)`) the `final` forwarding `impl` takes
priority and any conflicting concrete user
`impl Core.MaybeUnformed(MyBox) as Core.AssignWith(MyBox)` is subsumed and
rejected as an error. As a result, a generic
`fn F[T: type](ref x: T, t: Tag) { x = t; }` and concrete `m = t;` on
`m: Core.MaybeUnformed(Box(i32))` can never both compile and silently execute
different implementations: whenever `Box(i32) impls AssignToUnformedWith(Tag)`,
both execute `AssignToUnformedWith(Tag).Op` (though `F` has no `[[init(^x)]]`
effect and therefore does not promote `m` to _definitely initialized_). The
remaining divergence is strictly when `T` does not implement
`Core.AssignToUnformedWith(U)`: `F(ref m, t)` (or a generic calling a
non-subsumed `impl Core.MaybeUnformed(MyBox) as Core.AssignWith(U)`) compiles
and runs `Core.AssignWith(U).Op` without treating `m` as formed, whereas
concrete `m = t;` fails to compile. As noted in
[Assignment and destruction](#assignment-and-destruction), lookup stays acyclic
and terminating because matching `Core.MaybeUnformed(T)` strips the wrapper to
the unwrapped non-`MaybeUnformed` type and `Core.MaybeUnformed(...)` never
satisfies `Core.AssignToUnformedWith`.

By the same open-world reasoning, `Core.AssignUnformedWith`'s declaration-time
rejection of any `impl` whose `Self` is or can be instantiated to
`Core.MaybeUnformed(...)` also rejects open blankets such as
`impl forall [T: Core.UnformedInit & MyInitTrait] T as
Core.AssignUnformedWith(MyTag)`, trading away open `AssignUnformedWith` blankets
to keep `Core.MaybeUnformed(...)` from ever acting as `Self` of
`AssignUnformedWith` (whereas `Core.Default` has no extra type parameter, so its
matching ban rejects no legal downstream blankets under the orphan rule). That
ban is conservative and forward-compatible: relaxing it later to permit open
`Core.AssignUnformedWith` blankets is non-breaking once `[[init(^self)]]`
semantics and the interaction with `Core.MaybeUnformed` idempotence and the
`final` forwarding `Core.AssignWith` `impl` are worked out.

### Synthesizing `Core.IsUnformed` with a `match_first` blanket on `Core.Eq`

An earlier draft synthesized `Core.IsUnformed` using a `match_first` block of
blanket `impl`s constrained on `UnformedInvalid.StructT impls Core.Eq` (and
`UnformedHarden.StructT impls Core.Eq`), without restricting `Core.Eq` or unique
object representations.

Advantages:

-   Expressed purely in library `impl` declarations without compiler synthesis.

Disadvantages:

-   Fragile when `UnformedHarden.StructT` does not implement `Core.Eq` (silently
    falling through to an arm checking only `UnformedInvalid.Value` and missing
    hardened representations).
-   Allowing arbitrary `Core.Eq` and non-unique object representations breaks on
    floating-point sentinels (`NaN != NaN` and `-0.0 == +0.0`) and permits
    impure or lossy user-defined `Core.Eq` to run on destructor, assignment, and
    permissive-mode implicit fail-stop paths.

Compiler synthesis gated on per-field unique object representations and
built-in/compiler-synthesized `Core.Eq` avoids both failure modes cleanly.

### Forwarding `Core.IsUnformed` through `Core.MaybeUnformed(T)`

An earlier draft provided a forwarding `unsafe impl forall [T: IsUnformed]
MaybeUnformed(T) as IsUnformed` so callers holding a `Core.MaybeUnformed(T)`
could write `value.(Core.IsUnformed.Op)()`.

Advantages:

-   Slightly shorter call syntax when inspecting a `Core.MaybeUnformed(T)`.

Disadvantages:

-   An unformed `T` is a _valid_ value of `Core.MaybeUnformed(T)`; making
    `Core.MaybeUnformed(T)` implement `Core.IsUnformed` causes generic code such
    as `Core.Optional(Core.MaybeUnformed(T))` to select the niche
    `OptionalStorage` implementation and silently conflate `.Some(unformed)`
    with `.None`.

Omitting the forwarding `impl` keeps `Core.MaybeUnformed(T)`'s own unformed
semantics sound while still allowing direct calls through
`value.(T.impl(Core.IsUnformed.Op))()`.

### Implicit run-time `Core.IsUnformed` checks in strict Carbon

An earlier draft permitted direct formed uses of a _maybe unformed_ place of
static type `T` in strict Carbon whenever `T` implements `Core.IsUnformed`,
guarding each such use with an implicit local fail-stop `Core.IsUnformed` check
(while keeping _definitely unformed_ uses and non-`Core.IsUnformed` types as
compile-time errors).

Advantages:

-   Allows correlated-flag and known-non-empty-loop idioms for
    `Core.IsUnformed` types without refactoring to `Core.Optional`, writing an
    explicit flow-state-updating check (future work), or using `unsafe as`.
-   Remains memory-safe because unformed accesses fail-stop at run time.

Disadvantages:

-   Introduces unmarked run-time traps and hidden release-mode branches or calls
    on ordinary variable uses (including reads, `&x`, and `return var;`) with no
    syntactic signal, so missing-`else` bugs (such as
    `var b: bool; if (c) { b = true; } if (b) { ... }`) and uses after
    `[[move_from(...)]]` compile in strict Carbon instead of failing at compile
    time.
-   Creates a sharp, non-compositional type-dependent cliff: identical code
    fails to compile for `i32`, `OptionalBox(i32)`, composites (which do not
    synthesize whole-object `Core.IsUnformed`, even for `(bool, bool)` or
    `(Box(i32), Box(i32))`), and default-synthesized imported C++ types, yet
    compiles and may trap for `bool`, `T*`, and `Box(i32)`. Removing
    `Core.IsUnformed` on a library type becomes a source-breaking change (and
    adding it silently begins accepting previously rejected code, turning
    compile-time errors into potential run-time traps) for strict-mode callers
    that never name `Core.IsUnformed` or `Core.MaybeUnformed`.
-   Interacts poorly with starting symbolic `T: Core.UnformedInit` locals (with
    no static `Core.Default`) in the _maybe unformed_ state:
    `fn F(generic T: Core.IsUnformed & Core.Destroy) { var x: T; Use(x); }`
    would compile in strict Carbon and trap unconditionally on non-`Default`
    instantiations unless an extra flow state were added (note that permissive
    Carbon, which allows _maybe unformed_ direct formed uses without
    `unsafe as`, still accepts symbolic and dependent `Core.UnformedInit` locals
    before initialization, fail-stopping on non-`Default` instantiations when
    `Core.IsUnformed` holds statically and otherwise relying on defensive
    hardening).
-   Is asymmetric with static `Core.MaybeUnformed(T)`, where explicit `y as T`
    is a compile-time error unless `y` is _definitely initialized_.
-   Is a one-way compatibility choice: tightening from implicit checks to a
    compile-time error later would break existing strict-mode code, whereas
    relaxing from a compile-time error later is backwards-compatible.

We therefore reject implicit run-time checks on _maybe unformed_ formed uses in
strict Carbon, keeping `Core.IsUnformed` focused on destruction, assignment,
niche storage, and explicit queries. Permissive Carbon instead allows direct
formed uses of _maybe unformed_ places without `unsafe as` for all types (so it
also avoids the type-dependent cliff during C++ migration), while retaining the
implicit local fail-stop check when `Core.IsUnformed` holds statically because
its purity and function-local scope make it optimizer-friendly and expected to
be cheap in practice (without refining the flow state). For strict Carbon, we
plan as future work to
support explicit safe fail-stop assertions that test `Core.IsUnformed` and
mutate the place's flow state to _definitely initialized_ (alongside `if let`),
keeping run-time checks visible in strict-mode source while preserving the
option to relax later.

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
`override`, `abstract`, and `default`), it requires its own slot. This proposal
places `unsafe` last, immediately before the introducer keyword (for example,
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

-   Makes `unsafe` more prominent near the start of a declaration (and strictly
    at the left margin under option 2) rather than behind `extend final` or
    `private static eval`.
-   Reads more naturally when the safety obligation applies to `extend` rather
    than the introducer itself, such as
    `unsafe extend impl as Core.UnsafeAs(A);` inside an `impl` body (promoting
    an unsafe method of a safe interface) or a future `unsafe extend base`.
-   Option 1 still preserves Carbon's `Access`-first rule.

Disadvantages of placing `unsafe` earlier:

-   Splits the contiguous `unsafe <introducer>` pair (`unsafe impl`,
    `unsafe interface`, `unsafe adapt`, and future `unsafe fn`) whenever
    `extend`, `final`, `virtual`, `static`, or `eval` is present, cutting
    against the modifier-plus-core-keyword structure chosen for `unsafe as` and
    Carbon's outer-to-inner modifier layering (visibility, linkage, and scope
    extension outside; entity kind closest to the introducer).
-   Option 2 additionally breaks Carbon's invariant that access modifiers
    (`private` and `protected`) always come first.

We place `unsafe` immediately before the introducer to keep
`unsafe <introducer>` contiguous and consistent with `unsafe as` (as well as
Rust's `pub const unsafe fn` and `pub unsafe trait`), preserve `Access`-first
and `extend final`, and follow outer-to-inner modifier layering, accepting the
mid-line position and `extend unsafe ...` phrasing.
