# Class parameter defaults

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8378)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Proposal](#proposal)
-   [Details](#details)
    -   [Eligible declarations and parameter lists](#eligible-declarations-and-parameter-lists)
    -   [Dependent defaults and compile-time checking](#dependent-defaults-and-compile-time-checking)
    -   [Referencing `Self` in `interface` and `constraint` parameter defaults](#referencing-self-in-interface-and-constraint-parameter-defaults)
    -   [Default expansion in `impl` declarations, type deduction, and type equality](#default-expansion-in-impl-declarations-type-deduction-and-type-equality)
    -   [Redeclarations, forward declarations, and qualified out-of-line scopes](#redeclarations-forward-declarations-and-qualified-out-of-line-scopes)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Requiring dependent defaults to satisfy constraints at declaration time](#requiring-dependent-defaults-to-satisfy-constraints-at-declaration-time)
    -   [Deferring member name lookup on checked earlier parameters](#deferring-member-name-lookup-on-checked-earlier-parameters)
    -   [Supplying defaults on a later declaration before use](#supplying-defaults-on-a-later-declaration-before-use)

<!-- tocstop -->

## Abstract

We extend the explicit parameter default syntax and rules from pending proposal
[#7521: Default values for function arguments](https://github.com/carbon-language/carbon-lang/pull/7521)
to type declarations, with the following rules:

-   `()` is still required after a parameterized type, even when all parameters
    have defaults.
-   Default expressions may reference earlier parameters.
-   Constraint and impl checks for a default that depends on an earlier
    parameter happen on use, not when checking the declaration itself.

## Problem

Parameterized types, interfaces, and named constraints often take optional
customization parameters -- such as allocators, hashers, comparators, or
secondary operand types -- that most callers want to leave at a standard
default. Pending proposal
[#7521: Default values for function arguments](https://github.com/carbon-language/carbon-lang/pull/7521)
limits parameter defaults to function declarations and concrete constant
expressions, leaving `class`, `choice`, `interface`, and `constraint` parameter
lists unspecified.

Without parameter defaults on these declarations:

-   Callers must repeat policy arguments at every use, or libraries must define
    separate wrapper names for the common case, and adding a new optional
    parameter breaks existing callers.
-   C++ class templates with default template arguments referencing earlier
    parameters, such as `std::vector<T, Allocator = std::allocator<T>>` and
    `std::unordered_map<K, V, Hash = std::hash<K>>`, have no direct Carbon
    equivalent.
-   Existing design docs already sketch parameter defaults -- such as
    `interface Add(Right: type = Self)` in
    [interface defaults](/docs/design/generics/details.md#interface-defaults)
    and the second parameter of the built-in facet type
    [`CompatibleWith`](/docs/design/generics/details.md#same-implementation-restriction)
    -- without specifying dependent checking, `impl` expansion, or
    redeclaration rules.

## Proposal

We extend the explicit parameter default syntax and matching rules from pending
proposal [#7521](https://github.com/carbon-language/carbon-lang/pull/7521) to
`class`, `choice`, `interface`, and `constraint` declarations, adding four
rules:

-   Compile-time defaults may reference earlier bindings (including `Self` on
    `interface` and `constraint` declarations). Dependent constraints and
    `impl` lookups are checked at use sites, while member lookup on checked
    parameters stays early.
-   `()` remains required whenever non-`Self` parameters exist, even if all
    have defaults.
-   Omitted arguments expand uniformly before type equality, type deduction,
    `impl` type structures, orphan checks, and specialization.
-   The first owning declaration specifies defaults. Subsequent owning
    redeclarations and qualified out-of-line scope prefixes repeat written
    defaults verbatim or use `= _`; `extern library` declarations spell out
    semantically matching defaults.

Full living-documentation updates are deferred until pending prerequisites
([#7521](https://github.com/carbon-language/carbon-lang/pull/7521) and
[#5389](https://github.com/carbon-language/carbon-lang/pull/5389)) land; this PR
adds `TODO` callouts to
[`/docs/design/generics/details.md`](/docs/design/generics/details.md) and
[`/docs/design/declaring_entities.md`](/docs/design/declaring_entities.md).

## Details

### Eligible declarations and parameter lists

Parameter defaults may appear in the explicit `(`...`)` parameter list of any
`class`, `choice`, `interface`, or `constraint` declaration. They reuse #7521's
tuple- and struct-pattern default syntax, right-to-left tuple elision,
out-of-order struct elision, and single-default-per-element rule. Following
leads issue [#7529](https://github.com/carbon-language/carbon-lang/issues/7529),
if at least one subpattern of a tuple or struct pattern has a default, and that
pattern can match an empty tuple or struct, then that pattern has an implied
default of `()` or `{}` respectively. Implied defaults and explicit defaults
cannot coexist; it is an error if the same pattern has both. Precedence between
`where` constraints and a trailing `=` is left to #7521 (see
[discussion in #7530](https://github.com/carbon-language/carbon-lang/issues/7530#issuecomment-5485349700)).
Generic function parameters are outside this proposal and remain governed by
proposal #7521.

For `choice` declarations, this applies only to the `choice` type's
compile-time parameter list, such as
`choice Result(T: type, E: type = DefaultError)`, not to individual alternative
parameter lists.

Defaults are disallowed in two positions:

-   Deduced `[`...`]` parameter lists, because callers have no syntax to pass
    deduced arguments explicitly
    ([deduced parameters](/docs/design/generics/overview.md#deduced-parameters)).
-   The `Self` parameter of an `interface` or `constraint`, because `Self` is
    always bound by the `impl` or facet-type subject rather than passed as an
    argument.

Whenever an entity declares at least one non-`Self` parameter, parentheses `()`
are still required to instantiate it even if every parameter has a default. The
bare name continues to refer to the parameterized entity itself, matching
[interface defaults](/docs/design/generics/details.md#interface-defaults):

```carbon
class Buffer(T: type = u8) {}

var bytes: Buffer() = {};     // ✅ Valid: `T` defaults to `u8`.
var ints: Buffer(i32) = {};   // ✅ Valid: overrides the default.
var bad: Buffer = {};         // ❌ Error: `Buffer` is not a type.
```

By contrast, a subject-only `interface` or `constraint` -- such as
`interface Callback(Self: Core.ExtType)` in pending proposal
[#5389](https://github.com/carbon-language/carbon-lang/pull/5389) -- has no
non-`Self` parameters and takes no `()`.

### Dependent defaults and compile-time checking

Every parameter of a `class`, `choice`, `interface`, or `constraint` is a
compile-time parameter, so every default expression must be a compile-time
constant expression. Unlike #7521's concrete-constant restriction, a default
expression may be a symbolic or template constant referencing earlier bindings
declared to its left in the same parameter list (including inside nested
patterns) and compile-time entities in enclosing scopes. References to later
bindings or any binding within the pattern being defaulted are rejected,
preserving left-to-right declaration order and
[information accumulation](/docs/project/principles/information_accumulation.md).

A default is _dependent_ if its expression or its target pattern's type depends
on an earlier binding of the entity or an enclosing `template` parameter. A
dependent default need not satisfy every constraint or `impl` requirement for
all valid values of those parameters; those checks happen only where the
argument is omitted.

**At the declaration site:**

-   Unqualified names in the default expression resolve in the declaration's
    scope, never the caller's scope.
-   Member lookup on a checked earlier parameter runs at declaration time,
    against the parameter's declared type (a facet type, for a facet
    parameter). Lookup into a `template` earlier parameter follows Carbon's
    [template-dependent lookup rules](/proposals/p002200-template-generics.md#template-dependent),
    deferring names not resolved by its declared constraint until use.
-   Non-dependent defaults are fully type-checked at declaration time.
-   A default never adds
    [implied constraints](/docs/design/generics/details.md#implied-constraints)
    to earlier parameters of the entity being declared.

**At each use site:**

-   Defaults for omitted arguments are substituted in declaration order --
    including within nested tuple or struct patterns such as
    `class C({T: type = i32, U: type = T}) {}` -- using earlier bindings'
    converted values (supplied or already defaulted).
-   When a dependent default is used, constraint satisfaction, `impl` lookup,
    conversion to the target pattern's type, and any deferred
    `template`-dependent member lookups are checked in the use site's context.
-   In a generic signature, expanding a default participates in
    [implied constraints](/docs/design/generics/details.md#implied-constraints)
    and
    [`where`...`impls type` constraints](/docs/design/generics/details.md#must-be-legal-type-argument-constraints)
    just as if the default had been written explicitly.
-   Checked-generic callers type-check substituted defaults once at the
    caller's definition site, preserving
    [complete definition checking](/docs/design/generics/terminology.md#complete-definition-checking)
    for both the entity and its callers.
-   When a caller supplies an argument explicitly, its default is neither
    evaluated nor checked at that use site.

```carbon
interface Hashable {}
interface Hasher(K: type) {}
class DefaultHasher(K: Hashable) {
  extend impl as Hasher(K) {}
}
class CustomHasher(K: type) {
  extend impl as Hasher(K) {}
}
class HashableKey {
  impl as Hashable {}
}
class NonHashableKey {}

// ✅ Valid: `K` is unconstrained (`K: type`), so `HashMap` hashes keys only
// through `H`. `DefaultHasher(K)` is checked only when `H` is omitted.
class HashMap(K: type, V: type, H: Hasher(K) = DefaultHasher(K)) {}

// ✅ Valid: `HashableKey` implements `Hashable`, so
// `DefaultHasher(HashableKey)` is valid.
var m1: HashMap(HashableKey, i32) = {};
// ❌ Error at use site: `NonHashableKey` does not implement `Hashable`.
var m2: HashMap(NonHashableKey, i32) = {};
// ✅ Valid: `H` is explicit, so `DefaultHasher` is not used.
var m3: HashMap(NonHashableKey, i32, CustomHasher(NonHashableKey)) = {};

// ✅ Valid: `HashMap(T, i64)` must be a valid type, so `DefaultHasher(T)`
// must be valid, so implied constraints require `T impls Hashable`.
fn Count[T: type](b: buf(T), ref out: HashMap(T, i64));

fn MaxCountBroken[T: type](b: buf(T)) -> i64 {
  // ❌ Error at `MaxCountBroken`'s definition: `DefaultHasher(T)` is not
  // known to be a valid type (`T` is not constrained to `Hashable`).
  var h: HashMap(T, i64) = {};
  // ...
}

fn MaxCountWorks[T: type where HashMap(.Self, i64) impls type]
    (b: buf(T)) -> i64 {
  // ✅ Valid: `HashMap(.Self, i64) impls type` ensures `T impls Hashable`.
  var h: HashMap(T, i64) = {};
  // ...
}

// ✅ Valid: `T` is `template`, deferring member lookup `T.Inner` to use sites.
class Wrapper(template T: type, U: type = T.Inner) {}
var w1: Wrapper(i32, bool) = {};  // ✅ Valid: `i32.Inner` is not evaluated.
var w2: Wrapper(i32) = {};        // ❌ Error: `i32` has no member `Inner`.

// ❌ Error at declaration time: `T` is checked, and `type` has no `Inner`.
class BadWrapper(T: type, U: type = T.Inner) {}
```

For example, chained defaults expand left to right:

```carbon
interface Allocator(T: type) {}
class DefaultAllocator(T: type) {
  extend impl as Allocator(T) {}
}
class Box(T: type = u8, Alloc: Allocator(T) = DefaultAllocator(T)) {}

// `Box()` expands to `Box(u8, DefaultAllocator(u8))`.
// `Box(i32)` expands to `Box(i32, DefaultAllocator(i32))`.
```

### Referencing `Self` in `interface` and `constraint` parameter defaults

Under pending proposal
[#5389](https://github.com/carbon-language/carbon-lang/pull/5389), `Self` is
the first parameter in `(`...`)` of every `interface` and `constraint` --
implicitly `Self: type` when omitted, or explicitly `Self: type` or
`Self: Core.ExtType`. `Self` is omitted from argument lists when referencing
the interface or constraint. Because `Self` precedes all other parameters,
later defaults may reference `Self` like any earlier parameter, analogous to
Rust's `trait Add<Rhs = Self>`:

```carbon
interface Add(Right: type = Self) {
  default let Result: type = Self;
  fn Op(self, right: Right) -> Result;
}
```

When an omitted argument's default references `Self`:

-   In an `impl` declaration, `Self` binds to the implementing type (or extended
    type), whether written before `as` or implied for a class-scoped `impl`:
    `impl String as Add()` resolves `Add()` to `Add(String)`, and
    `impl forall [T: type] Box(T) as Add()` resolves `Add()` to `Add(Box(T))`.
-   In a facet-type context -- such as `fn F[T: Add()]`, `require impls Add()`,
    `Add() & Copy`, or `let template C: type = Add();` -- `Add()` evaluates to a
    facet type binding the omitted argument to the facet type's `.Self`,
    equivalent to `constraint AddDefault { extend require impls Add(Self); }`
    (see
    [interface defaults](/docs/design/generics/details.md#interface-defaults)).
-   In compound member access (`x.(Add().Op)(y)`) and `impl` member access
    (`T.impl(Add().Op)`), `Self` is determined from the lookup operand
    (`typeof(x)` and `T` as a type, respectively) per
    [`impl` lookup](/docs/design/expressions/member_access.md#impl-lookup).
-   In a direct associated-function call such as `Add().Op(x, y)`,
    `Self`-referencing defaults are substituted symbolically before deducing
    `Self` from the call arguments
    ([associated functions](/docs/design/generics/details.md#associated-functions)),
    matching `AddDefault.Op(x, y)` so both `self` and `right` participate in
    deducing `Self`.

In a `class` or `choice` declaration, the entity's own `Self` is not a parameter
in `(`...`)` and is not in scope in its parameter list.

### Default expansion in `impl` declarations, type deduction, and type equality

Omitting a defaulted argument is semantically equivalent to supplying the
substituted default expression, with names resolved in the declaration's scope,
in every instantiation context. In particular, `Box(i32)` and
`Box(i32, DefaultAllocator(i32))` are the same type.

In an `impl` declaration, defaults in the implementing type and the facet type
after `as` expand before forming the `impl`'s
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration),
checking the [orphan rule](/docs/design/generics/details.md#orphan-rule), and
applying specialization rules. This is consistent with
[proposal #7140](/proposals/p007140-orphan-rule-for-scopes.md#interaction-with-evaluation),
which applies the orphan rule after evaluation.

Because defaults expand first, writing `Box(T)` in an `impl` applies only to
`Box` with its default allocator, not as a wildcard across all allocators:

```carbon
interface Printable {
  fn Print(self);
}

// Applies only when `Alloc` is `DefaultAllocator(T)`
// (type structure `impl Box(?, DefaultAllocator(?)) as Printable`):
impl forall [T: Printable] Box(T) as Printable {
  fn Print(self) { ... }
}

// Applies for any `Alloc` (type structure `impl Box(?, ?) as Printable`):
impl forall [T: Printable, Alloc: Allocator(T)]
    Box(T, Alloc) as Printable {
  fn Print(self) { ... }
}
```

The declarations `impl Box(i32) as Printable;` and
`impl Box(i32, DefaultAllocator(i32)) as Printable;` are distinct `impl`s,
because `impl` redeclarations match syntactically
([matching redeclarations](/docs/design/generics/details.md#matching-redeclarations)).
Defaults expand to give them the same type structure, so if both are declared
they must appear in the same
[prioritization block](/docs/design/generics/details.md#prioritization-rule).
The same applies to `impl String as Add();` and `impl String as Add(String);`.

In type deduction, `b: Box(T)` in `fn F[T: type](b: Box(T))` expands to
`b: Box(T, DefaultAllocator(T))`: calling `F` with an argument of type
`Box(i32)` deduces `T = i32`, whereas calling `F` with an argument of type
`Box(i32, CustomAllocator(i32))` (for another `Allocator(i32)` implementation)
fails because `CustomAllocator(i32)` does not match `DefaultAllocator(i32)`.
Accepting any allocator requires
`fn F[T: type, Alloc: Allocator(T)](b: Box(T, Alloc))`.

### Redeclarations, forward declarations, and qualified out-of-line scopes

Parameter defaults must be specified on the first owning declaration -- the
forward declaration if one exists, otherwise the definition (see
[Alternatives considered](#supplying-defaults-on-a-later-declaration-before-use)).
Subsequent owning redeclarations follow #7521's syntactic rule: either repeat
all written defaults verbatim, or write `= _` in every written defaulted
position. Do not write `= _` for an implied `()` or `{}` default.

Under
[syntactic matching and scopes](/docs/design/declaring_entities.md#syntactic-matching-and-scopes),
each parameterized scope segment in a qualified out-of-line member or `impl`
declaration must be a valid redeclaration of that scope, so it must likewise
repeat written defaults verbatim or write `= _`:

```carbon
class Box(T: type = u8, Alloc: Allocator(T) = DefaultAllocator(T));

// ✅ Valid: `= _` matches each written default from the first declaration.
class Box(T: type = _, Alloc: Allocator(T) = _) {
  fn IsEmpty(self) -> bool;
  fn Size(self) -> i64;
  impl as Printable;
}

// ✅ Valid: out-of-line member and `impl` definitions use `= _` (or repeat
// defaults verbatim).
fn Box(T: type = _, Alloc: Allocator(T) = _).IsEmpty(self) -> bool {
  return false;
}
impl Box(T: type = _, Alloc: Allocator(T) = _).(as Printable) {
  fn Print(self) {}
}

// ❌ Error: omits defaults without `= _`.
fn Box(T: type, Alloc: Allocator(T)).Size(self) -> i64 {
  return 0;
}
```

Non-owning `extern library` declarations match the owning declaration
semantically rather than syntactically
([`extern` and `extern library`](/docs/design/declaring_entities.md#extern-and-extern-library)).
An `extern library` declaration of an entity with defaults must spell out
semantically matching defaults for the same explicitly defaulted subpatterns,
never `= _`, so callers importing only the `extern library` declaration observe
the same defaults. When comparing dependent defaults, corresponding earlier
parameters are equated.

## Rationale

-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
    and
    [progressive disclosure](/docs/project/principles/progressive_disclosure.md):
    Common uses of generic types stay concise while callers can still override
    policy parameters without switching type names. Requiring `()` for
    non-`Self` parameters and expanding defaults uniformly in `impl`s and
    deduction add small syntactic costs to preserve
    [low context-sensitivity](/docs/project/principles/low_context_sensitivity.md).
-   [Software and language evolution](/docs/project/goals.md#software-and-language-evolution):
    Optional trailing parameters can be added to parameterized types and
    constraints without breaking existing argument lists.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    Dependent compile-time defaults match default template arguments in C++
    class templates such as `std::vector` and `std::unordered_map`.

## Alternatives considered

Alternatives to the inherited syntax and pattern-matching rules are covered in
pending proposal
[#7521: Default values for function arguments](https://github.com/carbon-language/carbon-lang/pull/7521)
and leads issues
[#7529](https://github.com/carbon-language/carbon-lang/issues/7529) and
[#7530](https://github.com/carbon-language/carbon-lang/issues/7530).

### Requiring dependent defaults to satisfy constraints at declaration time

We considered requiring every non-`template` dependent default to satisfy all
constraints and `impl` lookups at the entity's declaration site. That would
catch broken default expressions before any caller omits the argument, but it
breaks common parameterized types such as `HashMap`: forcing
`class HashMap(K: Hashable, V: type, H: Hasher(K) = DefaultHasher(K))` imposes
two hashing mechanisms on `K` and prevents instantiating `HashMap` with a
non-`Hashable` key and an explicit `H`. Checking constraints and `impl`s at use
sites avoids over-constraining earlier parameters while keeping checked-generic
bodies and callers definition-checked.

### Deferring member name lookup on checked earlier parameters

Because dependent defaults already defer constraint and `impl` checking to use
sites, we also considered treating all references to earlier parameters inside a
default expression as template-dependent -- deferring member name lookup as well
as `impl` lookup. That would reuse Carbon's existing template-dependent checking
rules without distinguishing deferred constraint checks from early member
lookup, allowing defaults such as
`class Wrapper(T: type, U: type = T.Inner)` while keeping `T` a checked
parameter in `Wrapper`'s body. We prefer keeping member name lookup early on
checked parameters so that `template` remains the explicit marker for deferred
member lookup in Carbon and invalid member accesses such as `T.Inner` on
`T: type` are diagnosed at declaration time.

### Supplying defaults on a later declaration before use

In leads issue
[#7664](https://github.com/carbon-language/carbon-lang/issues/7664#issuecomment-5431350675),
the leads decided in favor of allowing function defaults to be supplied on a
later declaration, before first use of the default and by the definition, to
support delayed end-of-class parsing for method defaults and declaration
reordering. They left open as non-blocking future work whether to drop delayed
parsing and then require defaults on the first owning declaration to simplify
the toolchain implementation.

Delayed end-of-class parsing does not apply to a `class`, `choice`, `interface`,
or `constraint` declaration's own parameter list. Allowing defaults on a later
declaration would help break narrow mutual-recursion cycles where a
non-dependent default policy type defines an inline `impl` naming the
forward-declared class. However, it adds a region before the definition where
callers cannot omit the argument, risks defaults supplied only in an `impl`
file being invisible to importers, and complicates declaration merging. We start
by requiring defaults on the first owning declaration to gain experience with
whether the simpler toolchain implementation is sufficient; relaxing that
restriction later would be backwards-compatible.
