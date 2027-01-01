# Safety: Places and place sets

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Terminology](#terminology)
    -   [Kinds of place sets](#kinds-of-place-sets)
-   [Place sets in types](#place-sets-in-types)
    -   [Type equality](#type-equality)
-   [Place-set argument syntax](#place-set-argument-syntax)
    -   [Prefix `const` and `^` syntax](#prefix-const-and--syntax)
    -   [Place-set expressions](#place-set-expressions)
    -   [Type compatibility and `^A.(as T)`](#type-compatibility-and-aas-t)
    -   [Single namespace and unions](#single-namespace-and-unions)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Carbon uses _places_ and _place sets_ to give compile-time names to runtime
object locations and track what the compiler knows about them -- including
[mutability and `const`](mutability.md), initialization, ownership, and
validity. Place-set parameters are part of a type, so distinct place sets
produce distinct types. Contextual defaults let unannotated function signatures
read like ordinary Carbon or C++. As outlined in
[compile-time enforcement](README.md#compile-time-enforcement), local variables
may omit place sets for flow-sensitive tracking, and the compiler erases all
place-set parameters before lowering.

In syntax templates throughout this document, `[foo]` marks an optional grammar
element rather than Carbon's `[`...`]` deduced parameter list, `<desc>` names a
syntax production, and all other code-font tokens are literal.

## Terminology

Consider this pointer variable declaration:

```carbon
var p: ^A i32*;
```

-   `^p` is a _place_: a single runtime memory address together with
    compile-time state such as its type, initialization status, and mutability.
    Every `var` and `ref` binding has a place, as does every value binding whose
    type has a non-copying
    [value representation](/docs/design/values.md#value-representation-and-customization).
    Every field of a place is also a place. Two places overlap when their memory
    overlaps, as with an object and its subobjects.
-   `^A` is a _place set_: the set of places `p` may point to. A place set has a
    type when all of its places share that type. Developers can use a single
    place wherever a place set is expected, forming a singleton set.
-   `^` is the _places-of_ operator: it takes a place operand and produces the
    place or place set that the operand names. Examples include individual
    places such as `^p`, field paths such as `^pair.a`, unions such as
    `^(A, B)`, and the empty place set `^none`.
-   A place set carries its mutability. A _mutable_ place set allows writes
    through pointers and references that use it, as long as every place in the
    set is writable. A _`const`_ place set forbids writes through them (see
    [mutability and `const`](mutability.md)).

### Kinds of place sets

An object can expose three kinds of related place sets:

-   An _external_ place set is a place-set parameter of the object's type. It
    lets the object hold unowned pointers to outside objects with independent
    lifetimes. Those pointers do not own their pointees.
-   A _field_ place set is the place of a subobject storing a field. Fields
    share fate with their containing object, become invalid when it does, and
    overlap its place.
-   An _owned_ place set holds places whose lifetimes can end when the object
    is mutated, as introduced in
    [compile-time enforcement](README.md#compile-time-enforcement). Mutating an
    object leaves its fields valid, whereas mutating a container or sum type can
    deallocate heap elements or replace an active alternative.

```carbon
// `^A` is an external place set.
class Ptr(T: type, ^A) {
  var p: ^A T*;
}

class IntPair {
  var a: i32;
  var b: i32;
}
var pair: IntPair = {.a = 1, .b = 2};
// `^pair.a` and `^pair.b` are field places; `^pair.(a, b)` names both fields.
```

## Place sets in types

Place-set parameters are part of a type, so distinct place sets produce distinct
types: when `^A` and `^B` differ, `C(^A)` and `C(^B)` are different types.
Integrating place sets directly into types lets checked generics preserve
place-set relationships automatically -- for example, when an interface method
returns `Self`, type equality preserves input place sets in the return without
extra constraints.

Any nominal class that holds unowned pointers, other than through its type
parameters, declares at least one explicit place-set parameter in `(`...`)`,
such as `class C(^A)` or `class C(T: type, ^A)`. A function can declare deduced
place-set parameters in `[`...`]`. Symbolic generic types, such as `T` in
`fn F[T: type](x: T)`, do not carry explicit place-set parameters.

Wherever a concrete type appears, its place-set arguments come from one of three
sources:

-   explicit arguments, which are required on class fields;
-   contextual defaults in function signatures; or
-   flow-sensitive tracking on local variables inside function bodies.

For brevity, examples elsewhere in the design omit place-set parameters and
arguments when memory safety is not the point of the example.

```carbon
class C(T: type, ^P) {
  //             ^ declares `^P`
  var t: ^P T*;
  //     ^ binds the field to `^P`
}

fn F[^A](p: ^A i32*) -> C(i32, ^A) {
  // ^ declares deduced `^A`   ^ explicit place-set argument
  return {.t = p};
}

fn Use() {
  var x: i32 = 1;
  var c: C(i32, ^x) = F(&x);
}
```

### Type equality

> **Invariant (Place-set type identity):** Two types that differ only in their
> place-set arguments, such as `C(^X)` and `C(^Y)`, are the same type if and
> only if those well-typed arguments simplify to the same place-set expression
> after resolving any omitted pointee type. Aliasing relationships and
> flow-sensitive facts never equate distinct types or affect `impl` selection.
> Instead, they inform alias tracking, implicit widening, and safety checking.

Simplification applies the following rules:

| Category | Equivalence or simplification |
| :--- | :--- |
| `->` desugaring | `^p->`... and `^(*p).`... |
| Projection-list expansion | `^pair.(a, b)` and `^(pair.a, pair.b)` |
| Single-element grouping | `^(A)` and `^A`; `^(const A)` and `const ^A` |
| Set-union order, grouping, and duplicates | `^(A, B)` and `^(B, A)`; `^((A, B), C)` and `^(A, B, C)`; `^(A, A)` and `^A` |
| Empty elements in non-empty unions | `^(A, none)` simplifies to `^A`; `^(A, const none)` simplifies to `const ^A` |
| `const` idempotence | `const ^(const A)` and `const ^CA` (for `alias ^CA = const ^A;`) simplify to `const ^A` |
| Union qualifier normalization | `const ^(A, B)`, `^(const A, B)`, and `^(const A, const B)` all normalize to `const ^(A, B)` under the single combined mutability rule |
| Distribution over unions | Applies to field `.f`, compound field access `.(Base.f)`, tuple-index `.0`, `.base`, `.(as T)`, and built-in pointer `*` / `->`: `^(A, B).f` and `^(A.f, B.f)`; `^*(p, q)` and `^(*p, *q)` |
| Sub-object `const` lifting | `^(const A).f` simplifies to `const ^A.f` for field, compound-field, tuple-index, `.base`, and `.(as T)` projections, after expanding any projection list |
| Shallow built-in pointer dereference | For built-in pointers, `^*(const p)` simplifies to `^*p` and `^(const p)->f` simplifies to `^p->f` |
| Empty-set absorption | `^none.(as T)` and well-typed sub-object projections or built-in pointer dereferences on `^none` or `const ^none` simplify to `^none` or `const ^none`, matching the static qualifier of the result |
| `alias` expansion | Place-set aliases such as `alias ^Coords = ^pair.(a, b);` and `alias ^CA = const ^A;` expand to their definitions |

Three notes clarify edge cases across these rules:

-   Standalone `const ^none` stays distinct from `^none`.
-   Shallow pointer dereference applies only to built-in pointers, not to
    [customized dereferences](/docs/design/values.md#dereferencing-customization).
    It drops `const` on the pointer place itself, so `^(const p)->f` simplifies
    to `^p->f` rather than `const ^p->f`. `const` on a pointer place forbids
    rebinding the pointer rather than mutating its pointee.
-   Empty-set absorption runs after resolving any omitted pointee type and
    covers projections or built-in pointer dereferences on `^none` or
    `const ^none` arising during simplification, such as `^none.(as S).f` or
    those produced by union distribution. As a result, `^none.(as i32)*` equals
    `^none i32*` while staying distinct from `^none*`. Dereferencing keeps the
    pointee's `const`, so `^none.(as (const ^A IntPair*))->a*` equals
    `const ^none i32*`.

## Place-set argument syntax

### Prefix `const` and `^` syntax

Matching the C++ "`const` West" convention, where `const` precedes the type it
qualifies rather than following it, Carbon writes `const` before the `^`
expression, if any. In pointer types and on `ref`, both precede the pointee type
or `ref`:

-   Pointer type: `[const] [<place-expr>] [<pointee type>] *`
-   `ref` [binding](/docs/design/pattern_matching.md#name-binding-patterns) or
    [return](/docs/design/values.md#function-calls-and-returns):
    `[const] [<place-expr>] ref <id>: <type>`,
    `-> [const] [<place-expr>] ref <type>`, or
    `[const] [<place-expr>] ref self` on methods
-   Non-pointer place-set argument, such as `C(const ^A)`:
    `[const] <place-expr>`

In Carbon's type-operator precedence, `partial` is a non-repeating prefix
modifier that binds tighter than `[const] [<place-expr>]`. In turn,
`[const] [<place-expr>]` parses as a non-repeating ordered prefix sequence
binding tighter than repeating postfix `*`. This rejects `const const T*` and
`^B const ^A T**` and lets `const ^A partial Base*` omit parentheses, while
nested pointer types use parentheses to group an inner pointer type as in
`^B (const ^A i32*)*`. Likewise, `[const] [<place-expr>] ref` parses as a
dedicated ordered prefix sequence in return forms and binding patterns rather
than through ordinary expression precedence between `const` and `ref`.

```carbon
// Pointer types:
x: const ^A i32*
x: ^B (const ^A i32*)*  // Pointer to a pointer.
x: ^A (i32, i32)*       // Pointer to a tuple.
x: const ^A*            // Uses `^A`'s type, or `VoidBase` if untyped.

// `ref` bindings and a `ref` return:
const ^A ref x: i32
ref x: const ^A i32*    // Reference to a pointer.
^B ref x: const ^A i32*
-> const ^B ref const ^A i32*
```

This layout separates safety annotations from the underlying type, and
`const ref` matches the spoken "const reference". When place-set arguments are
omitted, it reduces to `const ref x: i32` and the C++-like `const i32*`.

> **Open question:** Should a space be required between `const` and `^`,
> accepting only `const ^A i32*` rather than allowing `const^A i32*`?

For `ref` bindings and returns, the place set and its `const` qualifier belong
to the binding's or return's
[extended type](/docs/design/values.md#extended-types) rather than its object
`type`.

### Place-set expressions

The expression to the left of `*` in a pointer type is a _typed place-set
expression_ with optional prefix components in order: `const`, a
`<place-expr>`, and a type expression. At least one component must appear,
subject to two context rules:

-   In contexts with no default place set, such as class fields, the `^`
    component is required.
-   In a typed place-set expression that omits the `^` component, the type
    expression is required.

An untyped place set such as `^A` behaves like a typed place set of type
`Core.CppCompat.VoidBase`, the notional base class of all object types, except
that `VoidBase` cannot be used to deduce a type parameter. Both `^A*` and
`const ^A*` are therefore valid pointers to `Core.CppCompat.VoidBase`, analogous
to `void*` in C++. Accidental omission of a pointee type is still diagnosed on
dereference or type mismatch.

Combining these rules for pointer types:

-   `i32*` and `const i32*` are valid where a default place set exists.
-   `^A*` and `const ^A*` are valid, using `^A`'s type, or
    `Core.CppCompat.VoidBase` if `^A` is untyped.
-   `^A i32*` and `const ^A i32*` are valid even where no default place set
    exists, as long as `^A` is untyped or its type is
    [compatible](#type-compatibility-and-aas-t) with `i32`.
-   `const*` is rejected because `const` cannot appear alone directly before
    `*`.

Before `ref`, only the leading `const` and `<place-expr>` components may appear,
and both are optional where defaults apply. Where the default place set is
untyped, `const` alone can precede `ref`, as in `const ref x: i32`.

### Type compatibility and `^A.(as T)`

Combining a typed place set with an explicit type expression, such as `^A i32*`
or `^A ref x: i32`, yields a place set with the explicit type when the two types
are identical or connected by one of three conversion sequences:

-   [adapter](/docs/design/classes.md#adapters) conversions,
-   derived-to-base and adapter conversions, or
-   base-to-derived and adapter conversions.

These sequences include `adapt` chains and `Core.CppCompat.VoidBase`. All other
combinations are rejected, including unrelated types and types related only by a
common base.

The subset operator `^A.(as T)` selects the places in `^A` whose types are
compatible with `T` under these rules, yielding a place set of type `T`. It
supports adapter narrowing, as well as widening to `Core.CppCompat.VoidBase` to
drop a specific element type, for example in untyped pools or arenas.

> **Invariant (Type compatibility versus conversion authorization):** Place-set
> type compatibility governs only which types can inhabit a place set for type
> deduction, omitted pointee types, direct compatibility checks, and member
> projections. On its own, it never proves non-overlap, authorizes safe value,
> reference, or pointer conversions, or filters out incompatible-type places
> outside an explicit `^A.(as T)`. Any such conversion, such as between
> `^A U*` and `^A T*` or between `^A ref U` and `^A ref T`, must also satisfy
> the underlying [`as`](/docs/design/expressions/as_expressions.md) or
> [`Core.ImplicitAs`](/docs/design/expressions/implicit_conversions.md) rules.

Specifically:

-   Adapter types remain symmetric under explicit `as` without an implicit
    conversion, while preserving place-set mutability.

-   Widening `^A T*` to `^A Core.CppCompat.VoidBase*` is a built-in,
    qualifier-preserving pointer conversion paralleling `^A Derived*` to
    `^A Base*`. It satisfies `Core.ImplicitAs` constraints in generic code and
    preserves the pointer's representation. `const` is never stripped:

    | Target | Accepted sources |
    | :--- | :--- |
    | `const ^A Core.CppCompat.VoidBase*` | `^A T*` or `const ^A T*` for any `T: type`, including checked-generic `T` |
    | Mutable `^A Core.CppCompat.VoidBase*` | Mutable `^A T*`, never `const ^A T*`, where `T` is a concrete type containing no symbolic checked-generic types |

    The concrete-type requirement excludes unconstrained and constrained
    checked-generic type parameters, symbolic associated types such as
    `U.Assoc`, and aliases resolving to them. It also excludes compound or
    parameterized types containing them, such as `Wrapper(T)`, `(T, i32)`,
    `{.x: T}`, or `array(T, 4)`. This is because a checked-generic type could
    stand for a type that enforces C++ `const`.

### Single namespace and unions

Place-set names live in the same lexical namespace as other names in scope.
Introducing `^A` as a parameter or through `alias ^A = [const] <place-expr>;`
reserves `A` in that lexical scope, preventing a parameter or local with the
same name, and introduces a notional `A` representing an arbitrary object in
`^A`. Referencing notional `A` outside `^` expressions, including in
`typeof(A)`, is an error.

> **Open question:** Should place-set aliases keep the `alias` introducer and
> the `^` before the declared name? (Tracked in
> [#8344](https://github.com/carbon-language/carbon-lang/issues/8344).)

Syntactically, `^` takes a dedicated `place-unary-expr` operand with **no
top-level whitespace** anywhere in `place-expr`. The operand excludes postfix
pointer `*`. Forms outside `place-unary-expr`, such as `^&x`, `^-x`, and
`^a[i]`, and calls such as `^A(i32, i32)` are rejected during parsing or
semantic checking. The grammar for `place-expr` is:

```ebnf
place-expr           ::= '^' place-unary-expr            // no top-level whitespace anywhere in place-expr
place-unary-expr     ::= '*'* place-primary place-postfix*
place-primary        ::= path-root | dollar-int-literal
                       | 'each' identifier               // requires outer '(...)' due to whitespace after 'each'
                       | '(' place-expr-list ')'         // ordinary whitespace rules inside '(...)'
place-postfix        ::= ('.' | '->') path-segment
                       | ('.' | '->') '(' projection-list ')'
                       | ('.' | '->') '(' type-expr '.' identifier ')'
                       | ('.' | '->') '(' 'as' type ')'
                       | '(' expr-list? ')'              // parsed as a suffix call; checked semantically
path-root            ::= identifier | 'self' | 'Self' | 'base'
                       | 'Core' | 'Cpp' | 'package' | 'none'
word-segment         ::= identifier | 'base'
path-segment         ::= word-segment | integer-literal
place-expr-list      ::= place-item (',' place-item)* ','?
place-item           ::= 'const'? place-unary-expr
projection-list      ::= projection-path ',' projection-path
                         (',' projection-path)* ','?
projection-path      ::= word-segment (('.' | '->') path-segment)*
                       | integer-literal
```

-   **No top-level whitespace:**
    -   Matches Carbon's
        [symbolic unary-operator whitespace rule](/docs/design/lexical_conventions/symbolic_tokens.md#overview):
        prefix `^` takes no whitespace before its operand.
    -   Top-level whitespace means whitespace outside parentheses `(`...`)`
        within `place-expr`. A `^` expression nested inside enclosing grouping
        delimiters (such as `(`...`)` or `[`...`]`) starts its own top-level
        scope.
    -   Top-level whitespace terminates `place-unary-expr`. Adjacent
        parenthesized or tuple types as in `^B (const ^A i32*)*` and
        `^A (i32, i32)*` therefore do not parse as calls. Likewise, leading `.`
        designators preceded by whitespace, including across line breaks, do not
        parse as member access. This covers `^A .T*` and `^(A, B) .T*` naming
        `.Self.T` in a `where` requirement.
    -   Whitespace after `.` as in `^A. B*`, inside an
        [each-name](/docs/design/variadics.md#packs-and-each-names) as in
        `^each x each T*`, or after symbolic prefix `*` as in `^* p` (rejected
        by Carbon's operator-fixity rule) is an error. Each-names must be
        parenthesized as `^(each x) each T*`.
    -   Inside `(`...`)`, Carbon's ordinary whitespace and operator-fixity rules
        apply: `^(pair . a)` and `^(const A, B)` allow whitespace, while
        `^(* p)` remains a parse error under Carbon's symbolic prefix-operator
        fixity rule.

-   **Separating whitespace before a type or category:** Required between
    `<place-expr>` and a following `<pointee type>` or `ref`, and omitted
    before outer postfix pointer `*`. Because postfix `*` is excluded from
    `place-unary-expr`, `^A*`, `^(A, B)*`, `^(p1, p2).a*`, and
    `^packet.(header.a, body.a)*` keep `*` as the pointer type. Writing
    `^A(i32, i32)*` without separating whitespace parses `A(i32, i32)` as a
    suffix call inside `^` rather than splitting before `(`. Semantic checking
    then rejects the call.

-   **Parentheses only where needed:** Whitespace-free unary forms need no outer
    parentheses, including:
    -   dotted and arrow paths: `^pair.a`, `^p->a`
    -   numeric tuple projections and
        [positional parameters](/docs/design/functions.md#positional-parameters):
        `^t.0`, `^t.0.1`, `^$0`, `^$0.a`
    -   prefix dereference: `^*p`, `^*a.b`
    -   type subsets and compound member access: `^A.(as T)`, `^d.(Base.m)`
    -   multi-member projection lists and projections on parenthesized unions:
        `^pair.(a, b)`, `^packet.(header.a, body.a)`, `^(A, B).f`, `^(p1, p2).a`

    Unions such as `^(A, B)` and forms containing top-level whitespace require
    outer parentheses.

-   **Segments and projection lists:**
    -   `path-segment` includes the `base` keyword and `integer-literal` for
        tuple element projections, where indices stay integer literals
        immediately after `.` or `->`.
    -   `projection-list` requires at least two comma-separated paths so a
        single compound member access `^d.(Base.m)` parses unambiguously as
        `('.' | '->') '(' type-expr '.' identifier ')'`.
    -   To avoid ambiguity with real literals, which are suppressed only
        immediately after `.` or `->`, a `projection-path` starting with an
        `integer-literal` cannot chain `.` inside a `projection-list`. Write
        `^(tuple.0.a, tuple.1.a)` rather than `^tuple.(0.a, 1.a)`.

-   **Precedence:** Postfix `.` and `->` bind tighter than prefix `*`, matching
    Carbon's ordinary
    [expression precedence](/docs/design/expressions/README.md#precedence):
    `^*a.b` dereferences field `a.b`, while accessing a member on a pointee
    writes `^p->f`, equivalent to `^(*p).f`.

-   **Global keywords:** Like `self`, `Self`, `base`, `Core`, and `package`, the
    special place-set root `none` is a global keyword rather than a contextual
    keyword, so
    [raw identifiers](/docs/design/lexical_conventions/words.md#raw-identifiers)
    work uniformly. This prevents local variables or struct fields from silently
    shadowing `^none`. Fields and variables sharing that name use `r#` raw
    identifiers everywhere, as in `x.r#none`, `^x.r#none`, and `^r#none`.

> **Open question:** Reserving common words such as `none`, as well as future
> special roots or projections, as global keywords causes identifier collisions.
> Should we choose less collision-prone keyword spellings, or move special roots
> and projections to distinct syntax such as `^^none` or `^x.^<projection>`?
> (Tracked in
> [#8347](https://github.com/carbon-language/carbon-lang/issues/8347).)

Tuple syntax forms place-set unions: `^(A, B)` is the union of `^A` and `^B`,
where `(A, B)` is an ordinary tuple of the notional objects `A` and `B`. Each
item can have its own `const`, as in `^(const A, B)`.

If `^A` and `^B` have the same type, `^(A, B)` has that type. Untyped `^none`
and `const ^none`, as well as unions of only those, are ignored when determining
a union's type. If at least one constituent remains and all remaining
constituents share a type, the union has that type. Thus
`^(none.(as i32), none)` has type `i32`, while standalone `^none`,
`^(none, const none)`, and unions of distinct explicit types such as
`^(none.(as f32), none.(as i32))` remain untyped.

> **Invariant (Explicit union qualifier collapse):** Every explicit place-set
> union `^(A, B)` collapses to a single combined mutability: if either
> constituent is `const`, the union is `const`; otherwise it is mutable.

## Alternatives considered

-   [Use alternative terminology for place sets](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#use-alternative-terminology-for-place-sets)
-   [Keep place sets outside types as layered annotations](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#keep-place-sets-outside-types-as-layered-annotations)
-   [Equate place-set types using scope facts or constraints](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#equate-place-set-types-using-scope-facts-or-constraints)
-   [Give every class an implicit storage place-set parameter](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#give-every-class-an-implicit-storage-place-set-parameter)
-   [Alternative place-set argument and union syntaxes](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#alternative-place-set-argument-and-union-syntaxes)
-   [Alternative operand-delimiting rules for the places-of operator](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#alternative-operand-delimiting-rules-for-the-places-of-operator)
-   [Contextual keywords or alternative spellings for special place-set roots](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#contextual-keywords-or-alternative-spellings-for-special-place-set-roots)
-   [Forbid untyped place sets in pointer types](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#forbid-untyped-place-sets-in-pointer-types)
-   [Couple place-set type compatibility with conversions](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#couple-place-set-type-compatibility-with-conversions)
-   [Express `VoidBase*` widening as `Core.ImplicitAs` `impl`s](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#express-voidbase-widening-as-coreimplicitas-impls)

## References

-   Proposal
    [#6357: C++ Interop: Mapping pointer types](https://github.com/carbon-language/carbon-lang/pull/6357)
-   Proposal
    [#8118: Memory safety intro](https://github.com/carbon-language/carbon-lang/pull/8118)
-   Proposal
    [#8369: Safety: Core places, const on place sets, and place-set argument syntax](https://github.com/carbon-language/carbon-lang/pull/8369)
-   Leads question
    [#8344: Place set declaration and definition syntax in scopes](https://github.com/carbon-language/carbon-lang/issues/8344)
-   Leads question
    [#8347: Keywords for place-set expressions](https://github.com/carbon-language/carbon-lang/issues/8347)
