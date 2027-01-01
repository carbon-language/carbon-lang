# Safety: Core places, const on place sets, and place-set argument syntax

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8369)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Keep `const` on object types](#keep-const-on-object-types)
    -   [Merge `const` and immutable into one concept](#merge-const-and-immutable-into-one-concept)
    -   [Use a single term for permissions and capabilities](#use-a-single-term-for-permissions-and-capabilities)
    -   [Use alternative terminology for place sets](#use-alternative-terminology-for-place-sets)
    -   [Keep place sets outside types as layered annotations](#keep-place-sets-outside-types-as-layered-annotations)
    -   [Equate place-set types using scope facts or constraints](#equate-place-set-types-using-scope-facts-or-constraints)
    -   [Give every class an implicit storage place-set parameter](#give-every-class-an-implicit-storage-place-set-parameter)
    -   [Alternative place-set argument and union syntaxes](#alternative-place-set-argument-and-union-syntaxes)
    -   [Alternative operand-delimiting rules for the places-of operator](#alternative-operand-delimiting-rules-for-the-places-of-operator)
    -   [Contextual keywords or alternative spellings for special place-set roots](#contextual-keywords-or-alternative-spellings-for-special-place-set-roots)
    -   [Forbid untyped place sets in pointer types](#forbid-untyped-place-sets-in-pointer-types)
    -   [Couple place-set type compatibility with conversions](#couple-place-set-type-compatibility-with-conversions)
    -   [Express `VoidBase*` widening as `Core.ImplicitAs` `impl`s](#express-voidbase-widening-as-coreimplicitas-impls)

<!-- tocstop -->

## Abstract

This proposal specifies the foundational syntax and core type-system rules for
places, place sets, and `const` on place sets in Carbon's memory safety design:

-   Makes place-set parameters part of types.
-   Defines simplification-based type equality for place-set types.
-   Moves `const` from object types onto place sets.
-   Introduces `const`-West prefix syntax for pointers, `ref` bindings and
    returns, and place-set arguments.
-   Defines place-set expression syntax starting with `^` and taking no
    top-level whitespace, along with `^(A, B)` for unions and `^A.(as T)` for
    selecting places compatible with type `T`.
-   Defines untyped `^A*` pointers to `Core.CppCompat.VoidBase` and
    qualifier-preserving pointer widening from `^A T*` to
    `^A Core.CppCompat.VoidBase*`.

## Problem

[Proposal #8118](/proposals/p008118-memory-safety-intro.md) established the
high-level architecture of Carbon's hybrid memory safety model, which relies on
places, place sets, and `const` capabilities to enforce compile-time safety
without garbage collection or Rust-style exclusive mutable borrows. It left
concrete rules and syntax to later proposals. The rest of the model depends on
first settling:

-   what places and place sets are, how they participate in types and type
    equality, and what terminology separates `const`, immutability,
    permissions, and capabilities;
-   where `const` lives in the type system, resolving how the earlier
    `const`-qualified object types `const T` interact with `impl` lookup,
    pointers, and references;
-   concise, unambiguous syntax for place-set arguments, unions, and the
    places-of operator `^` that composes with Carbon's expression and type
    grammar; and
-   how typed and untyped place sets interact with adapters, inheritance, and
    `Core.CppCompat.VoidBase*` without stripping `const`.

## Background

Two accepted proposals define the `const` and `ref` syntax that this proposal
changes.
[Proposal #2006: Values, variables, pointers, and references](/proposals/p002006-values-variables-pointers-and-references.md)
introduced `const`-qualified object types `const T` and postfix pointer syntax
`T*`.
[Proposal #5434: `ref` parameters, arguments, returns, and `val` returns](/proposals/p005434-ref-parameters-arguments-returns-and-val-returns.md)
added `ref` bindings and returns, where a read-only binding puts `const` on the
object type, as in `ref x: const T`.

[Proposal #6357: C++ Interop: Mapping pointer types](/proposals/p006357-c-interop-mapping-pointer-types.md)
introduced `Core.CppCompat.VoidBase`, the type that represents C++ `void` as a
pointee, as in `void*`.

Pending
[proposal #8133: Tripled bitwise operators](https://github.com/carbon-language/carbon-lang/pull/8133)
would free the `^` token from bitwise complement and bitwise xor. This proposal
assumes that change or an equivalent resolution. Because the two proposals are
drafted independently against `trunk`, this pull request replaces the unary `^`
bitwise complement entry in
[expressions](/docs/design/expressions/README.md) with places-of `^` and leaves
the remaining bitwise `^` entries unchanged until #8133 lands.

## Proposal

We propose adding the foundational specifications for places, place sets, and
`const` on place sets in
[`/docs/design/safety/places.md`](/docs/design/safety/places.md) and
[`/docs/design/safety/mutability.md`](/docs/design/safety/mutability.md), and
updating Carbon's core design documents to match:

-   **Places, place sets, and type equality:** Define _place_, _place set_,
    _external_/_field_/_owned_ place sets, and the empty place set `^none`.
    Make explicit place-set parameters part of class and pointer types, so
    `C(^A)` and `C(^B)` are different types when `^A` and `^B` differ. Define
    type equality by simplifying place-set expressions, keeping aliasing
    relationships and flow-sensitive facts out of type identity and `impl`
    selection.

-   **`const` on place sets:** Move `const` from object types `const T` onto
    place sets, which can be named or omitted:

    ```carbon
    // Before: `const` qualifies the object type.
    fn F(p: const Point*, ref q: const Point);

    // After: `const` qualifies the place set.
    fn F[^A](p: const ^A Point*, const ^A ref q: Point);
    // After, with place sets omitted.
    fn F(p: const Point*, const ref q: Point);
    ```

    Distinguish `const`, meaning read-only through one pointer or reference,
    from immutability, meaning unchanged by any means in safe code, and separate
    _permissions_ from _capabilities_.

-   **`const`-West prefix syntax and `^` grammar:** Parse
    `[const] [<place-expr>]` as an ordered prefix sequence binding tighter than
    postfix `*`, and parse `[const] [<place-expr>] ref` on `ref` bindings and
    returns. Use tuple syntax `^(A, B)` for unions in the lexical scope's single
    namespace, and delimit `^`'s operand as a unary expression with no top-level
    whitespace, excluding postfix `*`. Reserve `none` as a global keyword.

-   **Untyped place sets, type compatibility, and conversions:** Treat untyped
    `^A` as having type `Core.CppCompat.VoidBase`, supporting `^A*` and
    `const ^A*`. Separate place-set type compatibility, including `^A T*` and
    `^A.(as T)`, from value, reference, and pointer conversions. Define
    same-place-set `^A T*` to `^A Core.CppCompat.VoidBase*` as a built-in
    qualifier-preserving pointer conversion, with
    [restrictions on mutable targets](/docs/design/expressions/implicit_conversions.md#pointer-conversions).

This proposal leaves the rest of the model to later proposals, including the
full rules for place-set parameters and their defaults, alias tracking, flow
sensitivity, erasure, ownership, and safety effects.

## Details

The full design is in the living design documents added and updated in this pull
request:

-   [Places and place sets](/docs/design/safety/places.md), including
    [terminology](/docs/design/safety/places.md#terminology),
    [place sets in types](/docs/design/safety/places.md#place-sets-in-types),
    and
    [place-set argument syntax](/docs/design/safety/places.md#place-set-argument-syntax).
-   [Mutability and `const`](/docs/design/safety/mutability.md), including
    [terminology](/docs/design/safety/mutability.md#terminology-const-immutability-permissions-and-capabilities)
    and
    [mutability on place sets](/docs/design/safety/mutability.md#mutability-on-place-sets).
-   Core design documents, updated to match. The main changes are to
    [`const`-qualified types](/docs/design/values.md#const-qualified-types),
    [type operators](/docs/design/expressions/type_operators.md),
    [expression precedence](/docs/design/expressions/README.md#precedence), and
    [pointer conversions](/docs/design/expressions/implicit_conversions.md#pointer-conversions).

## Rationale

-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms):
    Making place-set parameters part of types preserves safety relationships
    across checked generics without adding more kinds of pointers. Moving
    `const` onto place sets and keeping it non-strippable across adapter
    compatibility and `Core.CppCompat.VoidBase*` widening provide the
    compile-time foundation for mutation and alias checking.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    Writing out place sets makes types longer, but `const`-West prefix syntax
    keeps them visually apart from the pointee type, as in `const ^A i32*`. When
    place sets are omitted, the syntax reduces to familiar forms such as
    `const i32*` and `const ref`, supporting
    [progressive disclosure](/docs/project/principles/progressive_disclosure.md).
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    Placing `const` on place sets matches C++'s read-only-path semantics without
    C++'s non-assignable `const`-field structs, while `const`-West syntax and
    untyped `^A*` pointers align with C++ `const T*` and `void*`. As a tradeoff,
    moving `const` off object types means that C++ `const` fields and `const`
    template arguments need a dedicated C++ interoperability type constructor.
-   [Low context-sensitivity](/docs/project/principles/low_context_sensitivity.md):
    Defining place-set type equality by algebraic simplification keeps aliasing
    constraints and flow-sensitive state out of type identity and `impl`
    selection. The no-top-level-whitespace unary rule for `^` keeps parsing
    local and unambiguous.

## Alternatives considered

[Proposal #8118](/proposals/p008118-memory-safety-intro.md#alternatives-considered)
already settled two broader questions that this proposal builds on. It reserved
exclusivity for single ownership instead of
[adding pointer kinds for combinations of mutability, exclusivity, and thread-sharing](/proposals/p008118-memory-safety-intro.md#ante-inspired-rust-like-model-with-non-exclusive-mutable-borrows).
It also chose `const` capabilities over
[`write` effects](/proposals/p008118-memory-safety-intro.md#safety-effects-model-with-flow-sensitive-checking),
so callers can limit what generic code mutates. Whether to add first-class
immutable borrows, which could help interoperability with Rust's shared
references, is a separate open question in leads issue
[#8149](https://github.com/carbon-language/carbon-lang/issues/8149).

The alternatives below are specific to this proposal. They were explored in
discussions and in numbered Safety Units, which are collected in
[the "Memory safety" folder in Carbon's Google Drive](https://drive.google.com/drive/folders/1Wenw_38k-dKKk81feVzhsbaRYDrOvJag).

### Keep `const` on object types

Instead of moving `const` onto place sets, Carbon could keep the
`const`-qualified object types `const T` from
[proposal #2006](/proposals/p002006-values-variables-pointers-and-references.md),
as in C++, and decide whether all or some interfaces implemented by object types
should be sensitive to `const`. This was evaluated in
[Safety Unit No. 31](https://docs.google.com/document/d/11uPz2JFcq72v7pA8WnPvs98ntTDdfYO59ezygZbLwrE/edit?tab=t.0),
the
[2026-01-05](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.el6ev16yvd9v),
[2026-01-06 to 2026-01-07](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.1j0j60hx0kfg),
and
[2026-01-12](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.8n9plkozvre9)
discussions, and open leads issue
[#6068](https://github.com/carbon-language/carbon-lang/issues/6068).

Several sub-options for `const` on object types were evaluated:

-   Making `impl` lookup sensitive to `const T`, allowing `impl const C as I`
    separately from `impl C as I` so a generic `fn G[T: I](ref x: T)` can
    accept `const C` when `const C` implements `I`.
-   Splitting interfaces into `const`-sensitive `QTypeIface` versus
    `const`-insensitive `UTypeIface` interfaces, or adding a `ConstI`
    sub-interface extending `I` with `const ref self` methods.
-   Preserving `const` while pairing a qualified type with an unqualified
    witness.

Advantages:

-   Maps directly onto C++ `const` fields and `const` template arguments. With
    `const` on place sets, these need a dedicated C++ interoperability type,
    which this proposal does not specify.
-   Allows `const` overloading on interfaces implemented by object types,
    including interfaces that are logically read-only while permitting hidden
    lazy caching.

Disadvantages:

-   Every `impl` must decide whether to implement for `T`, `const T`, or both.
    Making `impl`s `const`-sensitive requires separate witnesses for `const T`
    and `T`, while letting value-taking generics such as
    `fn UseGet[T: I](x: T)` silently dispatch to different `impl`s for `C`
    versus `const C` even though values do not distinguish `const`.
-   Adding a `ConstI` sub-interface still prevents `T: I` from accepting
    `const C`, forcing generic functions to require `ConstI` or duplicate
    constraints.
-   Splitting `const`-sensitive and `const`-insensitive interfaces makes
    recovering the underlying type from combined constraints ambiguous: it is
    unclear whether `((const C) as (UTypeIface & QTypeIface)) as type` strips
    `const` to `C` or preserves `const C`.
-   Pairing a `const` type with an unqualified witness is unsound whenever the
    interface contains a mutating `ref self` method.
-   Preserves C++'s non-assignable structs with `const` fields and redundant
    `let x: T` versus `let x: const T` bindings, contrary to
    [one way to do a given thing](/docs/project/principles/one_way.md).
-   Separates `const` from place sets. This complicates APIs that link input and
    return mutability, and complicates borrowing an object together with its
    fields.

Decision: Move `const` onto place sets, so there is no object type `const T` and
`const` does not affect `impl` lookup for the type of the object being
referenced. `ref`-based extended types can still carry `const` on their place
set. This resolves only the `const` part of #6068; the rest stays open.

### Merge `const` and immutable into one concept

The July 2025 summit document,
[Temporal memory safety (2025 summit)](https://docs.google.com/document/d/1ta7ttfezNxsYdNmxx_cE7t5oMEfGgAN8jkoA_rZBfsc/edit?tab=t.0),
noted merging `const` and _immutable_ into a single concept as a possible
simplification. This option was later evaluated in
[Safety Unit No. 31](https://docs.google.com/document/d/11uPz2JFcq72v7pA8WnPvs98ntTDdfYO59ezygZbLwrE/edit?tab=t.0)
and the
[2026-11-19](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.uvyw2c4zrz9e#heading=h.gcf7yqjm4b14)
and
[2026-12-04](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.6un82re27krq#heading=h.u4ps3cecezvt)
discussions.

Advantages:

-   Reduces vocabulary by one term.

Disadvantages:

-   Conflates two distinct properties that Carbon's non-exclusive mutable
    pointer model must separate. A `const` pointer or reference guarantees no
    writes _through that path_, matching C++ `const`. An _immutable_ place
    guarantees no writes _through any path_ in safe code, as during an immutable
    borrow.
-   Makes it harder to explain why `*p` can observe writes through another
    mutable pointer even though `p` is `const`. This harms
    [understandability](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
    and
    [C++ familiarity](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code).

Decision: Keep `const` distinct from _immutable_. The cost is that Carbon's
`const` differs from Rust's `const` keyword, which Rust uses for compile-time
constants and const generics.

### Use a single term for permissions and capabilities

Earlier safety documents used one term, either "permissions" or "capabilities",
for both flow-sensitive access rights and static guarantees.

Advantages:

-   Developers learn one term instead of two.
-   "Permissions" avoids suggesting an object-capability model for `^A`, since
    `^A` is not itself used to perform accesses. It also fits flow-sensitive
    revocation of read and write access.

Disadvantages:

-   "Capabilities" alone blurs static guarantees with flow-sensitive access
    state. For example, an immutable borrow can revoke write permission without
    changing the static type of a pointer.
-   "Permissions" alone leaves no clear term for static guarantees, such as
    `const` on a pointer or reference and place-set parameters on a type.

Decision: Use both terms, as
[defined in the design](/docs/design/safety/mutability.md#terminology-const-immutability-permissions-and-capabilities),
to support
[clear specification](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write).
The meaning of _permissions_ follows the
[2026-02-10 discussion](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.rqzlfn8r9nep#heading=h.b1zq5ir8exkn),
and the meaning of _capabilities_ follows the
[2026-12-04 discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.6un82re27krq#heading=h.u4ps3cecezvt).

### Use alternative terminology for place sets

Four other naming choices were evaluated alongside "place", "place set", and
"place-set parameter":

-   **"Alias set" or "object alias set":** Used as a placeholder in
    [Temporal memory safety (2025 summit)](https://docs.google.com/document/d/1ta7ttfezNxsYdNmxx_cE7t5oMEfGgAN8jkoA_rZBfsc/edit?tab=t.0)
    until semantics stabilized. It emphasizes aliasing relationships, but can be
    confused with Carbon's `alias` declarations, which can name place sets. That
    hurts
    [clarity](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write).
-   **"Region":** Considered in the
    [2025-11-03 discussion](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.1ji9ixn9bbnn#heading=h.qeqr45nxfm7q)
    as an established term from region-based memory management. However, it
    carries inconsistent meanings across that literature.
-   **"Place group":** Suggested in
    [#naming on Discord](https://discord.com/channels/655572317891461132/963846118964350976/1484974247917916350).
    It avoids the repeated "s" sound in "place set", which can sound like "play
    set" when spoken.
-   **"Place parameter" instead of "place-set parameter":** Raised in
    [Safety Unit No. 42](https://docs.google.com/document/d/1WnEMJCXTDex1OEmlafHDomJ7FYb5EGOgLHlKXb0haRY/edit?tab=t.0)
    for brevity. However, the
    [2026-12-04 discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.6un82re27krq#heading=h.u4ps3cecezvt)
    noted that Carbon may later want to distinguish single-place parameters,
    which carry stronger ownership capabilities such as destruction or coroutine
    frames, from place-set parameters.

Decision: Keep "place" for a single runtime object location, "place set" for a
compile-time set of places, and "place-set parameter" for parameters taking
place sets. "Place set" matches
[proposal #8118](/proposals/p008118-memory-safety-intro.md) and Safety Unit No.
42, although it is harder to say than "place group". Keeping "place-set
parameter" over the shorter "place parameter" reserves "place parameter" in case
Carbon later distinguishes single-place parameters.

### Keep place sets outside types as layered annotations

Carbon could layer place sets on top of types, instead of making `C(^A)` and
`C(^B)` distinct types whenever `^A` and `^B` differ. Place sets could live in
expression forms, `impl`-body effects, or refinement and facet constraints. This
option was explored in
[Safety Unit No. 28](https://docs.google.com/document/d/1YFDgTB0ADN3MPkaExqK8mBrXq7vaKK0IvsOZn20d_F4/edit?tab=t.0)
and the
[2025-12-01](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.6k7rnspkx3mh#heading=h.r4he4drtdgtx),
[2025-12-02](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.6k7rnspkx3mh#heading=h.ss4ddytvtu1v),
and
[2025-12-03](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.6k7rnspkx3mh#heading=h.zfoeypvogeq)
discussions.

Advantages:

-   Keeps surface type names such as `Pair` simpler by omitting place-set
    parameters, and avoids multiplying distinct static types for different
    place-set arguments. Brevity matters most on types, less on constraints, and
    least on `impl`s.
-   Decouples type checking from place-set checking.

Disadvantages:

-   Cannot preserve place-set relationships automatically across checked
    generics. When an interface method returns `Self`, such as
    `interface J { fn F(self) -> Self; }`, the compiler would either lose
    precision across generic calls or need complex `call`-effect constraints on
    interfaces, which
    [proposal #8118](/proposals/p008118-memory-safety-intro.md#safety-effects-model-with-flow-sensitive-checking)
    rejected. That weakens
    [practical safety](/docs/project/goals.md#practical-safety-and-testing-mechanisms).
-   Prevents specializing on place sets unless they are explicitly
    parameterized.
-   Place sets cannot simultaneously act as flow-sensitive annotations and as
    inputs to type checking.

Decision: Make place-set parameters part of types, so checked generics preserve
place-set relationships through ordinary type equality, as in `Self` returns. To
limit the cost to readability, contextual defaults and flow-sensitive local
place sets reduce how often developers write place sets explicitly, as described
in the [overview of places](/docs/design/safety/places.md#overview).

### Equate place-set types using scope facts or constraints

An earlier draft in
[Safety Unit No. 28](https://docs.google.com/document/d/1YFDgTB0ADN3MPkaExqK8mBrXq7vaKK0IvsOZn20d_F4/edit?tab=t.0)
considered treating two types `C(^X)` and `C(^Y)` as equal whenever facts or
constraints in scope -- including flow-inferred facts or mutual subset
constraints -- proved `^X` and `^Y` equivalent.

Advantages:

-   Matches semantic equivalence more closely when constraints or control flow
    establish that two place sets contain the same runtime places.

Disadvantages:

-   Makes type identity and `impl` selection depend on surrounding control flow
    and constraints, contrary to
    [low context-sensitivity](/docs/project/principles/low_context_sensitivity.md#flow-sensitive-typing).

Decision: Define place-set type equality only by
[simplifying place-set expressions](/docs/design/safety/places.md#type-equality),
which does not depend on facts in scope. As a result, two types can remain
distinct even where their place sets are known to contain the same places.

### Give every class an implicit storage place-set parameter

The July 2025 summit design in
[Temporal memory safety (2025 summit)](https://docs.google.com/document/d/1ta7ttfezNxsYdNmxx_cE7t5oMEfGgAN8jkoA_rZBfsc/edit?tab=t.0)
gave every class an implicit `PlaceSet` parameter `A` representing the storage
location of the variable holding it. Each field `f` received `A.f`, while
pointer members carried independent place sets.

Advantages:

-   Uniformly models both an object's own storage and its external references
    as type parameters, directly encoding parent-child field overlap between `c`
    and `c.d` and sibling non-overlap between `c.d` and `c.e` inside the type.

Disadvantages:

-   Parameterizes even plain value classes that hold no pointers, such as
    `Point`. This makes every class type depend on where an instance is stored
    and complicates copying, moving, and generic instantiation across variables
    in different places. That conflicts with
    [code simplicity](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
    and
    [progressive disclosure](/docs/project/principles/progressive_disclosure.md).

Decision: Give classes explicit place-set parameters only for external unowned
references, following
[Safety Unit No. 28](https://docs.google.com/document/d/1YFDgTB0ADN3MPkaExqK8mBrXq7vaKK0IvsOZn20d_F4/edit?tab=t.0)
and
[Safety Unit No. 33](https://docs.google.com/document/d/198w8Zr6ZaLT7sTzp2zIb5mB_jRNYbP0Girhwqfnt85Y/edit?tab=t.0).
An object's own place and the places of its fields, such as `^pair`, `^pair.a`,
and `^pair.b`, derive from the `var` or `ref` binding where the object lives.

### Alternative place-set argument and union syntaxes

Before adopting `const`-West prefix syntax and tuple unions `^(A, B)`, Carbon
evaluated several other syntaxes:

-   **`|`...`|` pipe delimiters and `^A + ^B` unions:** Forms such as
    `MyType|^A|` and `i32*|^A + ^B|` visually separated place-set parameters and
    allowed omitting them, but nested poorly inside compound types such as a
    slice of a slice and precluded infix `|`. Once pipe delimiters were dropped
    for prefix syntax, keeping `^A + ^B` unions was also ruled out because `+`
    is not lexically distinct from adjacent type expressions.
-   **East / infix placement before `*`:** Forms such as `x: i32 const ^A*` and
    `ref x: i32 const ^A` kept `const` adjacent to the pointee type and allowed
    taking the address of `ref x` by appending `*`. However, they separated `*`
    far from the type, placed `ref`'s place set maximally far from `ref`, and
    needed awkward spacing between `^A` and `*`.
-   **Postfix after `*`:** Forms such as `x: i32* const ^A` and
    `ref x: (i32* const ^A) ^B` read as if the pointer variable itself were
    `const`, and created ambiguity on `ref x: i32* ^A` when omitting one of the
    two place sets. Moving `^A` after `ref` as `ref ^A x: i32*` avoided that
    ambiguity at the cost of a larger edit distance when switching between
    pointer and `ref` parameters.
-   **Prefix `*`:** Forms such as `x: * const ^A i32` avoided parentheses and
    gave small edit distance between `ref` and pointer bindings, but diverged
    sharply from C++ pointer syntax and moved safety annotations earlier than
    desired.
-   **`^A const` ordering:** Forms such as `x: ^A const i32*` and
    `^A const ref x: i32` let readers skip `^A` directly into C++ `const` West,
    but used an extra space compared to the possible spelling `const^A`.
-   **Other rejected notation details:** Using `'` instead of `^` was ambiguous
    with character literals when multiple place sets appeared together.
    Placeholder forms using `*` to mark where a place set applies, such as
    `slice(slice(i32, *), *)`, were rejected, as were trailing stacked
    annotations such as `i32** ^A ^B` and `i32** @ ^A ^B`. Requiring `const` on
    each union member, as in `^(const A, const B)`, was also rejected in favor
    of allowing an outer `const ^(A, B)`.

These options were evaluated in
[Safety Unit No. 24](https://docs.google.com/document/d/1sAMSF7rC9XqX2HtoieswvVygjcyzTcVmc4Bsg4XUtuU/edit?tab=t.0),
[Safety Unit No. 30](https://docs.google.com/document/d/1Hjr98zpZMz5FSku_IJfPLV8qs7RmrzmFjTB5oGScNgM/edit?tab=t.0),
[Safety Unit No. 32](https://docs.google.com/document/d/1d0Vi6M72wemy2UWk10-QrZ_Gt9zf0lR1iXS-A2PH_S8/edit?tab=t.0),
and the
[2025-12-01](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.6k7rnspkx3mh#heading=h.r4he4drtdgtx),
[2026-01-07](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.7q4mbviescdu),
[2026-01-08](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.xq8k1d4m1jyk),
[2026-01-12](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.vk6mryk88drq),
and
[2026-01-20](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.t0arjrn0n81z)
discussions.

Decision: Adopt `const`-West prefix syntax `[const] [<place-expr>] [<type>] *`
and `[const] [<place-expr>] ref` with tuple unions `^(A, B)`, as proposed in
Safety Unit No. 32. This syntax separates safety annotations from the rest of
the type and adds little punctuation, supporting
[readability](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write).
It also looks like C++ when place sets are omitted, supporting
[C++ familiarity](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code).
The costs are giving up `^` for bitwise complement and xor, and needing a rule
for where a place set ends and the type after it begins. Whether `const^A` may
omit the space is an
[open question](/docs/design/safety/places.md#prefix-const-and--syntax) in the
design.

### Alternative operand-delimiting rules for the places-of operator

Because a place-set prefix sits directly before a type expression, allowing `^`
to take an arbitrary Carbon expression creates two ambiguities:

-   `^A (i32, i32)*` could parse as the call `A(i32, i32)` or as a pointer to
    the tuple type `(i32, i32)`.
-   `^A .T*` could parse as member access `A.T` or as contextual `.Self.T` in a
    `where` requirement, including across line breaks.

Five alternatives were evaluated alongside the adopted no-top-level-whitespace
unary rule:

1.  **Forbid whitespace before `(` in all function calls:** Resolves
    `^A (i32, i32)*` and helps error recovery, but does not solve the `^A .T*`
    leading-dot ambiguity.
2.  **Allow only `^word` or `^(expr)`:** Simplest delimiter, but forces outer
    parentheses on common paths such as `^(pair.a)` and `^(A.m)`.
3.  **Parse `^A .T` as `^(A.T)` or distinguish horizontal versus vertical
    whitespace:** Makes contextual `.T` in `where` clauses surprising and
    introduces a one-off horizontal-versus-vertical whitespace rule.
4.  **Replace leading-`.` contextual lookup `.T` with a keyword or sigil:**
    Forms such as `ctx.T`, `_.T`, or mandatory `.Self.T` break fluent `.`
    conventions, collide conceptually with `_` discarded bindings, or add
    verbosity across non-safety code.
5.  **Allow only `^word(.word)*` without whitespace, requiring `^(`...`)` for
    everything else:** Solves both ambiguities for plain paths, but duplicates
    grammar between unparenthesized and parenthesized operands. It also forces
    outer parentheses around common forms such as `^(*p)`, `^(A.(as T))`, and
    `^((A, B).f)`.

Options 2 through 5 and the adopted rule were discussed on Discord in the
[2026-12-16 #syntax](https://discord.com/channels/655572317891461132/709488742942900284/1582799210770726993),
[2026-12-16 dotted-path #syntax](https://discord.com/channels/655572317891461132/709488742942900284/1582842618050511102),
and 2026-12-17 #syntax threads.

Decision: End the operand of `^` at top-level whitespace, and otherwise use
Carbon's unary and postfix precedence for a restricted set of forms, excluding
postfix pointer `*`. This one rule resolves both ambiguities, leaves syntax
outside `^` expressions unchanged, and keeps frequent forms
[easy to read and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
without outer parentheses. The cost is that whitespace becomes significant. For
example, `^(A, B).f` projects a field of a union, whereas `^(A, B) .T*` ends the
place set before `.T`. Similarly, `^A(i32, i32)*` without a space parses as a
call.

### Contextual keywords or alternative spellings for special place-set roots

Carbon could recognize special place-set roots such as `none` only inside `^`
expressions, as contextual keywords. It could also give them distinct syntax or
less common names.

Advantages:

-   Contextual keywords avoid requiring `r#none` when `none` is used as a
    variable or field name outside `^` expressions.
-   Alternative syntax such as `^()` for the empty set, a sigil prefix inside
    `^`, or qualifying under `Core` avoids reserving common identifiers
    globally. Longer keywords collide with fewer identifiers.

Disadvantages:

-   Contextual keywords violate Carbon's
    [namespace cleanliness principle](/docs/project/principles/namespace_cleanliness.md),
    complicate parsing and syntax highlighting, and conflict with Carbon's rule
    that `word` and `r#word` are identical for non-keywords, preventing
    `^r#none` from escaping a colliding name cleanly.
-   Each alternative has its own cost. A sigil prefix adds punctuation to common
    forms, `^()` adds parentheses inside argument lists, and qualifying under
    `Core` or using longer keywords is verbose.

Decision: Reserve `none` as a global keyword. This preserves `r#` raw
identifiers uniformly and prevents silent shadowing inside `^` expressions. The
spelling, and whether to use distinct syntax instead, remain open in leads issue
[#8347](https://github.com/carbon-language/carbon-lang/issues/8347).

### Forbid untyped place sets in pointer types

[Safety Unit No. 32](https://docs.google.com/document/d/1d0Vi6M72wemy2UWk10-QrZ_Gt9zf0lR1iXS-A2PH_S8/edit?tab=t.0)
originally proposed rejecting `^A*` when `^A` is an untyped place set,
requiring an explicit pointee type such as `^A Core.CppCompat.VoidBase*`. This
was reconsidered in the
[2026-01-29 open discussion](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.l2zcu4m5ni3p#heading=h.6jfwdp24l4a1)
and
[Safety Unit No. 33](https://docs.google.com/document/d/198w8Zr6ZaLT7sTzp2zIb5mB_jRNYbP0Girhwqfnt85Y/edit?tab=t.0).

Advantages:

-   Immediately diagnoses an accidentally omitted pointee type at the pointer
    type declaration rather than later on dereference or type mismatch.

Disadvantages:

-   Adds an arbitrary special-case restriction diverging from modeling untyped
    `^A` as `Core.CppCompat.VoidBase` and prevents concise `^A*` and
    `const ^A*` spellings for type-erased `void*`-style pointers.

Decision: Allow `^A*` and `const ^A*` for untyped `^A` as pointers to
`Core.CppCompat.VoidBase`, but do not allow `VoidBase` to be used to deduce a
type parameter. This aligns with Carbon's goal to
[encourage appropriate usage rather than restricting misuse](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write),
since accidental omission is still caught on dereference or type mismatch.

### Couple place-set type compatibility with conversions

The type compatibility rule in
[Safety Unit No. 32](https://docs.google.com/document/d/1d0Vi6M72wemy2UWk10-QrZ_Gt9zf0lR1iXS-A2PH_S8/edit?tab=t.0)
lets a typed place set combine with any type connected to its own by adapter or
inheritance conversions, in either direction. The same rule could also decide
which value, reference, and pointer conversions are allowed.

Advantages:

-   Needs one rule instead of two.

Disadvantages:

-   Compatibility is symmetric, but some conversions are safe in only one
    direction. For example, a place set of type `Base` can combine with type
    `Derived`, but a `Base*` might not point to a `Derived` object.
-   Restricted or `const`-enforcing adapters could lose their invariants or
    strip `const` without an explicit safety check, undermining
    [practical safety](/docs/project/goals.md#practical-safety-and-testing-mechanisms).

Decision: Keep place-set type compatibility separate from conversions.
Converting a value, reference, or pointer must also satisfy the rules for `as`
or `Core.ImplicitAs`.

### Express `VoidBase*` widening as `Core.ImplicitAs` `impl`s

The prelude's [`void.carbon`](/core/prelude/types/cpp/void.carbon) declares two
`Core.ImplicitAs` `impl`s for `T*`. One targets `Core.CppCompat.VoidBase*`, and
the other targets `const Core.CppCompat.VoidBase*`. Carbon could extend both to
`^A T*` for all `T: type`.

Advantages:

-   Reuses ordinary `Core.ImplicitAs` declarations without a dedicated built-in
    pointer conversion rule.
-   Lets checked generics widen a mutable `^A T*` to a mutable `VoidBase*` for
    any `T: type`.

Disadvantages:

-   The two `impl`s collide once place sets and `const` are erased before
    lowering.
-   A checked-generic `T` could stand for a type that enforces C++ `const`.
    Accepting it for a mutable target would leave the `const`-correctness
    problem described by a `TODO` in `void.carbon` unsolved, undermining
    [practical safety](/docs/project/goals.md#practical-safety-and-testing-mechanisms).

Decision: Make same-place-set `^A T*` to `^A Core.CppCompat.VoidBase*` a
built-in, qualifier-preserving pointer conversion paralleling `^A Derived*` to
`^A Base*`, with compiler-synthesized `Core.ImplicitAs` witnesses. It accepts
all `T: type` for `const` targets, but for now restricts mutable targets to
mutable sources whose pointee type is concrete and contains no symbolic
checked-generic types.
