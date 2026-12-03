# Generic across extended types: Overview and design direction

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8210)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
    -   [Summary of the design](#summary-of-the-design)
    -   [Key interfaces and examples](#key-interfaces-and-examples)
        -   [Primitive call interface and `call`](#primitive-call-interface-and-call)
        -   [Primitive operator interfaces and progressive disclosure](#primitive-operator-interfaces-and-progressive-disclosure)
        -   [Forwarding](#forwarding)
-   [Future work](#future-work)
    -   [Compile-time calls](#compile-time-calls)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Decoupling type from the rest of the extended type](#decoupling-type-from-the-rest-of-the-extended-type)
    -   [Don't have types that represent all binding information](#dont-have-types-that-represent-all-binding-information)
    -   [Represent all extended type information in ordinary types](#represent-all-extended-type-information-in-ordinary-types)
    -   [Different kinds of extended types for parameters and returns](#different-kinds-of-extended-types-for-parameters-and-returns)
    -   [Implicit conversion from `type` to `Core.ExtType`](#implicit-conversion-from-type-to-coreexttype)
    -   [Support implicit conversions in impls](#support-implicit-conversions-in-impls)
    -   [Separate template and symbolic phases in `Core.ExtType`](#separate-template-and-symbolic-phases-in-coreexttype)

<!-- tocstop -->

## Abstract

This proposal sets out the high-level overview, architecture, and cross-cutting
design direction for making Carbon generic across extended types. Exact syntax,
detailed semantics, open questions, and living design updates are deferred to
follow-up detail proposals.

We propose:

-   Special type `Core.ExtType` whose values describe the extended type
    (category, phase, and so on) of parameters or returns in the signature of
    functions.
-   An `exttype(`...`)` literal syntax for writing values of `Core.ExtType`.
-   Extended type facet types for expressing constraints on extended types,
    which may be composed using `&`.
-   `fwd` binding modifier and return syntax parameterized by an extended type
    value.
-   Extended type versions of interfaces, facets, and facet types.
-   Use these new extended type facet types to create new "primitive" versions
    of the operator interfaces, like `Core.CallPrimitive`, that allow control
    over the extended type of the parameters and return.
-   A `call(`...`)` syntax for concisely and naturally writing facet types of
    the `Core.CallPrimitive` interface.
-   Impl lookup will allow some conversions between `Core.ExtType` values in
    interface arguments and associated constants, when specified by the
    interface, replacing the existing mechanism where `impl`s use `like` to
    allow implicit conversions in arguments.
-   A number of increased capabilities for named constraints.

Together these changes will allow:

-   the operator interfaces to support Carbon's full range of function
    semantics, particularly in the `Core.CallPrimitive` extended type interface;
-   preserving the existing type-oriented constraints like `Core.Call` and
    `Core.AddWith`, now implemented as named constraints in terms of the
    extended-type-oriented primitive interfaces, for common-case uses that don't
    need to deal with extended types;
-   a new, more capable definition of `alias`, along with a shorthand `using`;
-   full-fidelity forwarding of function parameters; and
-   a syntax for a compile-time parameter that is equal to a specified value.

## Problem

The `Core.Call` interface defined in
[proposal #2875](https://github.com/carbon-language/carbon-lang/pull/2875) does
not support all of the features of function calls:

-   `var` and `ref` parameters;
-   mutation of the callable object using `ref self`;
-   compile-time parameters, as designated by `generic`, `template`, or deduced
    `[`...`]` parameter lists; and
-   compile-time parameters that are mentioned elsewhere in the signature.

In addition, we want to be able to express these aspects of parameters in other
contexts:

-   Some interfaces, such as operators, should support `impl`s specifying these
    aspects for the parameters of the interface's member functions. For example,
    a type should be able to implement `Core.AddWith` in a way that uses `var`
    or compile-time parameters.
-   We would like there to be a way to forward arguments passed to one function
    to another function it calls, preserving those aspects. For example, there
    should be a way to write
    [`Apply`](https://en.wikipedia.org/wiki/Function_application) that takes a
    function and arguments to call it with and performs the call (so
    `Apply(F, x)` returns `F(x)`).
-   Some conversions, such as adapter conversions, can return a reference to the
    original object with a new type. Right now, that is only possible for
    built-in conversions, since the conversion interface always returns an
    initializing expression.

Ideally, our call operator interface would support:

-   **Uniformity**: ("consistent and universal") Ordinary functions, lambdas,
    and bound methods are all values of types that implement the call operator
    interface with the relevant signature. This is to enable a single constraint
    on a parameter to accept any of these. This also implies that implementing
    the call operator interface is sufficient to express the full range of
    function signatures, including `var` and `ref` parameters.
-   **Functors**: Types may implement the interface to be callable using the
    normal function-calling syntax, like implementing `operator()` in C++. A
    closure is syntactic sugar for declaring and creating a value of such a
    type.
-   **Overloading**: There is a relatively convenient way to define a function
    value whose type has multiple implementations of the "call operator"
    interface.
-   **Dispatch**: There is a method of matching actual call invocations to
    implementations of the "call operator." It should be as similar as possible
    to other cases of `impl` selection, including supporting the same
    `match_first` `impl` prioritization system (or whatever we replace that
    with). However, it also needs to be able to support the expected implicit
    conversions from the arguments values to the parameter types.
-   **Subsumption**: An overload set containing two functions, one accepting a
    `bool` and one accepting an `i32`, should be able to be passed as an
    argument to a function requiring a callable accepting a `bool`. This same
    mechanism should allow a generic function with signature that could accept a
    `bool`, such as `fn F[T: type](x: T)`, to be passed to the function
    requiring a callable accepting a `bool`, using the instantiation with
    `T == bool`.
-   **Closed**: There is a way to say "just these implementations and no
    others." This should be the default when defining ordinary functions and
    function overloads.

However, fully addressing the last four of these properties is out of scope of
this proposal, since it won't address declaring overloaded functions and `impl`
prioritization. We still would like the decisions in this proposal to be
consistent with a future solution that achieves those properties.

[Leads issue #5028: More powerful aliasing feature](https://github.com/carbon-language/carbon-lang/issues/5028)
documents our desires to improve the shortcomings of our current definition of
the `alias` construct. Leads issues
[#996: Generic let with auto?](https://github.com/carbon-language/carbon-lang/issues/996)
and
[#1371: Is let referentially transparent?](https://github.com/carbon-language/carbon-lang/issues/1371)
considered whether `let` could be combined with `auto` to make something
[referentially transparent](https://en.wikipedia.org/wiki/Referential_transparency),
as you would want from an `alias` construct, and concluded the answer was no. A
solution to the above problems about capturing information beyond type might
also allow us to define semantics for a referentially transparent `alias`
feature without its current shortcomings.

## Background

This overview proposal was split out of
[proposal #5389](https://github.com/carbon-language/carbon-lang/pull/5389);
earlier revision and review history may be found in that pull request. This
proposal has no dependencies on pending proposals.

This proposal builds upon these prior issues and proposals:

-   [Leads issue #578: Value patterns as function parameters](https://github.com/carbon-language/carbon-lang/issues/578)
    decided that we would not have refutable patterns in function signatures,
    and discusses workarounds where this is helpful to work around ordering
    constraints on compile-time parameters.
-   [Proposal #2875: Functions, function types, and function calls](https://github.com/carbon-language/carbon-lang/pull/2875)
    defines the `Call` interface, with its current restriction to value
    parameters and initializing returns.
-   [Proposal #5434: `ref` parameters, arguments, returns and `val` returns](https://github.com/carbon-language/carbon-lang/pull/5434)
    expands the set of categories for parameters and returns, increasing the
    need for a way to represent them.
-   [Proposal #5545: Expression form basics](https://github.com/carbon-language/carbon-lang/pull/5545)
    introduces extended types (originally called "forms") as capturing aspects
    of bindings and returns beyond their type.
-   [Proposal #7254: Replace `:!` and `:?` with keywords and contextual defaults](p007254-replace-and-with-keywords-and-contextual-defaults.md)
    adopts the "extended type" terminology, `Core.ExtType`, `exttype(...)`, and
    the `fwd` keyword direction from
    [leads issue #6932](https://github.com/carbon-language/carbon-lang/issues/6932).

Some of the thinking that led to this proposal:

-   [Function overloading document](https://docs.google.com/document/d/1rTsDJ_ZNENH0mhi5E64MGjKJ29OYiI_dzBRz2GzYySU/edit?resourcekey=0-z6_xQ9xuJ5CZ6qJqiuSxuw&tab=t.0)
    with the initial ideas on how to support function overloading in Carbon, and
    links to early discussions on this topic.
-   [Suggestion on leads issue #5261 to support parameterizing bindings with categories](https://github.com/carbon-language/carbon-lang/issues/5261#issuecomment-2790947831).
-   [Idea in open discussion on 2025-05-07 to allow parameterizing interfaces by extended types](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.4zbo49wg5rmk).

## Proposal

This proposal approves the overall design direction and cross-cutting
architectural decisions summarized below, together with a stub
[Extended types](/docs/design/extended_types.md) design document. Exact syntax,
detailed semantics, corner cases, open questions, and updates to existing design
documents are provisional here and will be decided in follow-up detail
proposals.

### Summary of the design

In short, this design direction introduces:

-   a type `Core.ExtType` of extended type values, which describe the type and
    non-type aspects of bindings and returns. Values of this type can be created
    as generic parameters of type `Core.ExtType`, or using:
    -   Primitive extended type literal syntax `exttype(val T)`,
        `exttype(ref T)`, and `exttype(var T)` for value, reference, and
        initializing extended types respectively.
    -   `exttypeof(`_expression_`)` gives the extended type of the _expression_
        without any runtime evaluation.
    -   `(`_et1_`,` _et2_`,` _et3_`) as Core.ExtType` creates a compound tuple
        extended type value.
    -   `{.a = `_et1_`, .b =` _et2_`} as Core.ExtType` creates a compound struct
        extended type value.
-   that extended type values have a `.type` property that gives the unqualified
    (without `partial` or `const` modifiers) version of the type associated with
    the extended type (and `Core.ExtType where .type = T` /
    `where .type impls C` express "any extended type with this type").
-   extended type facet types that are restricted versions of `Core.ExtType`,
    such as `Core.NoValExtType`.
-   a `fwd` binding modifier `fwd `_name_`: `_extended type value_, where the
    extended type of the binding is determined by the _extended type value_,
    along with a `fwd` marker on call arguments with generic extended type.
-   a `fwd` return tag `fwd `_extended type value_ (usable anywhere `val`,
    `ref`, or `var` is allowed in a `->` return clause), where the extended type
    of that part of the return is determined by the _extended type value_.
-   extended type interfaces, where the `Self` is of type `Core.ExtType` or an
    extended type facet type instead of `type`.
-   that an `impl` of an extended type interface, or an interface with extended
    type parameters, uses the `.type` property of extended type arguments to
    determine the type to use for the orphan rule.
-   some uses of `extend` that previously assumed `Self` and didn't allow it to
    be specified, now allow `Self` or an extended type using `Self` to be
    specified.
-   `Core.ValSelf`, `Core.RefSelf`, and `Core.VarSelf` functions that take a
    `Core.ExtType` facet type and return an ordinary `type` facet type with the
    specified category used for `Self`.
-   `Core.ConvertsInto(PET: Core.ExtType)` and
    `Core.ConvertsFrom(RET: Core.ExtType)` which are `Core.ExtType` constraints:
    `ConvertsInto(PET)` matches all extended types that can be converted to a
    parameter with extended type `PET`, and `ConvertsFrom(RET)` matches all
    extended types that can be converted from a return with extended type `RET`.
-   `implicit_into` which may be used to mark `Core.ExtType` interface
    parameters, including the `Self` parameter of an extended type interface.
    Those parameters are called "variant", specifically "contravariant." The
    arguments to a query in that position may be converted, and are described by
    the `Core.ConvertsInto` constraint.
    -   An `impl` of such an interface can have multiple type structures,
        depending on whether the types in the query match or need to be
        converted.
    -   An `impl` may use `anchor` or `exact` to limit the conversions allowed,
        which can be needed to satisfy the orphan rule.
    -   Implied constraints are not added for variant parameters.
    -   When normally we would create a facet of the argument type for the
        interface, if that interface has variant parameters, we instead create
        an adapter for the argument type that implements the interface. This
        adapter performs the conversion between the argument and parameter
        extended types, and allows the implementations of the interface to
        differ from the original type without introducing coherence concerns.
-   `implicit_from` which similarly may be used to mark an interface parameter
    or associated constant. These parameters are also "variant," specifically
    "covariant." These allow conversions in the opposite direction as
    `implicit_into`, and are described by the `Core.ConvertsFrom` constraint.
-   updates to named constraints to support extended types.
    -   We add support for associated constants in named constraints. Their
        values must be deducible from an `impl` of an interface required by the
        named constraint.
    -   A named constraint can contain a `match_first` block to prioritize
        between requirements that overlap.
-   a change to the ...`(`...`)` function call operator. It now uses the
    `Core.CallPrimitive` extended type interface, instead of the `Core.Call`
    interface.
    -   A `call` sugar syntax makes it easier to specify a specific
        `Core.CallPrimitive` with a syntax similar to a function declaration
        instead of using extended type literals.
    -   The `Core.Call` interface is changed to a named constraint that uses
        types to specify the call as the interface did before.
-   a change to the ...`[`...`]` indexing operator. It now uses the
    `Core.IndexWithPrimitive` extended type interface instead of a combination
    of `Core.IndexWith` and `Core.IndirectIndexWith` type interface.
    -   `Core.IndirectIndexWith` becomes a named constraint that requires
        `Core.IndexWithPrimitive`.
    -   `Core.IndexWith` becomes a named constraint that requires both
        `Core.IndexValWith` and `Core.IndexRefWith`. `Core.IndexWith` can't be
        implemented directly, implement `Core.IndexValWith` and
        `Core.IndexRefWith` separately instead.
-   a change to the
    [member binding interfaces](/docs/design/expressions/member_access.md#member-binding-interfaces)
    (introduced in
    [proposal #3720](https://github.com/carbon-language/carbon-lang/pull/3720)
    and updated in
    [proposal #7697](https://github.com/carbon-language/carbon-lang/pull/7697)).
    Those type interfaces are replaced with named constraints that
    `extend require` `MemberBind`, a single interface using extended types that
    is used for all cases (and handles implicit conversions of `self` when
    binding methods).
-   extended type interfaces `Core.AsPrimitive` and `Core.ImplicitAsPrimitive`
    that replace type interfaces `Core.As` and `Core.ImplicitAs`. This gives
    `impl`s the ability to control the resulting category. `Core.As` and
    `Core.ImplicitAs` become named constraints requiring the corresponding
    primitive extended type interfaces.
    -   With this greater control, we define how the conversions with `partial`-
        and `const`-qualified types interact with expression category.
-   new `Primitive` extended type interfaces for other operators that allow
    control over extended type, not just type (including allowing `ref` operands
    for C++ interop, such as `std::ostream& operator<<`). The previous interface
    names are replaced with named constraints that allow you to continue to use
    types.
-   `auto` may now be used to deduce an extended type in a `fwd` extended type
    binding or `-> fwd` extended type return.
    -   This is used implicitly for positional parameters.
    -   This is used to give a new definition of the `alias` construct, along
        with a shorthand `using`.
    -   This new `alias` construct doesn't apply to namespaces, so a new
        namespace aliasing facility is introduced.

### Key interfaces and examples

The following excerpts illustrate how the pieces above compose in the target
design (exact syntax and details are left to the follow-up proposals).

#### Primitive call interface and `call`

Combining extended types with variadics allows us to represent a more general
version of the `Call` interface that allows specifying extended types:

```carbon
package Core;

interface CallPrimitive(
    implicit_into anchor Self: ExtType,
    ... implicit_into each Param: ExtType) {
  let implicit_from ResultExtType: ExtType;
  fn Op(fwd self: Self, ... fwd each args: each Param)
      -> fwd ResultExtType;
}
```

Note that `Self` is variant, since we want to allow a `val T` `impl` to be used
for a `ref T` object. The variance uses the `anchor` modifier on `implicit_into`
so the _type_ of `Self` is not variant (implicit conversions of `self` on
methods happen during member binding by way of `MemberBind`), just the other
aspects of the extended type.

It can be cumbersome to write out extended type values for the arguments to this
interface, though, and we expect this to be the most common use case that would
otherwise require writing extended type values. So we introduce a `call(`...`)`
convenience syntax for writing a facet type of the `Core.CallPrimitive`
interface (such as `call(_: i32) -> bool` or `call[val](_: i32) -> bool`).

#### Primitive operator interfaces and progressive disclosure

In general, operator interfaces are replaced with a named constraint to a new
interface with a `Primitive` suffix. The new interface uses `Core.ExtType` where
appropriate for parameters and associated constants describing returns.
Operators are rewritten to these new "Primitive" interfaces instead.

For example, `a + b` is rewritten to `a.(AddWithPrimitive(exttypeof(b)).Op)(b)`,
where `AddWithPrimitive` is defined like so:

```carbon
package Core;

interface AddWithPrimitive(
    implicit_into Self: ExtType,
    implicit_into P: ExtType) {
  let implicit_from ResultExtType: ExtType;
  fn Op(fwd self: Self, fwd rhs: P) -> fwd ResultExtType;
}
```

For
[progressive disclosure](/docs/project/principles/progressive_disclosure.md), we
continue to provide `Core.AddWith` that uses types instead of extended types,
but it is now a named constraint using an associated constant:

```carbon
constraint AddWith(T: type) {
  let Result: type;

  extend require impls ValSelf(
      AddWithPrimitive(exttype(val T))
          where .ResultExtType = exttype(var Result));
}
```

#### Forwarding

Forwarding is where an argument is passed along generically, including aspects
of its extended type like category and phase. Input-to-input forwarding is where
the arguments passed to one function become the arguments passed to another. For
example, this `Apply` function takes a callable object and argument expressions
to call it with and performs the call:

```carbon
fn Apply[... each ArgET: Core.ExtType,
         FNT: call(... fwd _: each ArgET)]
        (fwd f: FNT,
         ... fwd each arg: each ArgET)
        -> fwd FNT.ResultExtType {
  return (~f)(... fwd ~each arg);
}
```

## Future work

### Compile-time calls

A function executed at compile time has a return value that will be determined
at compile time. This is a statement about the extended type of the function's
return. Ideally Carbon will support functions that can be executed either at
compile or run time (like C++'s
[`constexpr`](https://en.cppreference.com/w/cpp/language/constexpr.html)), and
compile-time functions (like C++'s
[`consteval`](https://en.cppreference.com/w/cpp/language/consteval.html)) that
aren't instantiated for every distinct compile-time input argument.

This was
[discussed on 2025-06-03](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.hdj6hk4bwd2z).
In short, we expect:

-   To introduce another phase that represents values that are constant, in the
    sense of having a value determined at compile time, but where the value is
    unavailable for typechecking.
-   We will rename "runtime" to "execute time," to include the values of
    functions whether they are executed at compile time or runtime.

## Rationale

This advances [Carbon's goals](/docs/project/goals.md):

-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    This proposal allows some programs and APIs to be written that couldn't
    otherwise be expressed in Carbon.
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms):
    The increased expressivity of extended types allows us to prevent some bugs.
    For example, limiting conversion of `partial` types to initializing
    expressions avoids misuses of those values.

It does this while adhering to [Carbon's principles](/docs/project/principles):

-   [Principle: All APIs are library APIs](/docs/project/principles/library_apis_only.md):
    This machinery allows many more constructs to be expressed within the
    language as opposed to being special capabilities only available to
    built-ins. This includes abilities like how conversion to an adapter type
    can preserve category.
-   [Principle: Progressive disclosure](/docs/project/principles/progressive_disclosure.md):
    Developers don't need to be aware of this machinery unless they are engaged
    in code that needs these advanced features.

## Alternatives considered

### Decoupling type from the rest of the extended type

The goal of this approach was to avoid introducing extended type interfaces.
Instead, the non-type parts of the extended type could be passed in as a
separate parameter to supplement the `Self` type. This ran into a few problems
though:

-   It didn't support compound extended types well, and as a result had trouble
    supporting some forwarding use cases.
-   For the compile-time value extended type `exttypeof(N)`, the additional
    information beyond the type includes a value of that type. As a result, the
    additional information was parameterized by the type, which was complex and
    introduced dependency cycles in some cases.

There are cases where we still would like to separately specify type from the
rest of the extended type, but we do that without a representation for the rest
of the extended type, using `Core.ExtType where .type = T` and
`where .type impls C` (see [the summary](#summary-of-the-design)).

See also the
["Mixed expression categories" alternative in proposal #5545](p005545-expression-form-basics.md#mixed-expression-categories)
for a related discussion of keeping types and expression categories separate in
general.

This was discussed on
[2025-05-07](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.4zbo49wg5rmk)
and
[2025-06-11](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.rebuyhkgncpq).

### Don't have types that represent all binding information

We could have aspects of bindings without reflecting them into the type system.
For example, Swift has reference bindings, but does not represent references in
its type system. This means no way to do perfect forwarding. More significantly
to Carbon, it would mean we wouldn't have a way to represent calls using an
interface. This was
[discussed on 2025-05-28](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.9pvtvm7atpo5).

### Represent all extended type information in ordinary types

We could represent the additional information present in extended types in
ordinary types. This would avoid splitting constructs, such as different kinds
of interfaces for types and extended types. The concern is that there are cases
where we want to consider type separate from the other aspects of extended type.
Further, we want the rules for extended types to be different than types. For
example, category and phase are independent, not ordered like type composition.
Also, different categories are mutually exclusive.

Additionally, having extended types separate from ordinary types means we can
hide some complexity from people learning the language under
[progressive disclosure](/docs/project/principles/progressive_disclosure.md).

This was
[discussed on 2025-05-28](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.9pvtvm7atpo5).

### Different kinds of extended types for parameters and returns

We originally considered using different types for the extended types used in
parameters and returns. This allowed some modelling of the differences, for
example between `var` parameters and initializing returns, see the discussions
on
[2025-05-14](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.52tb7l2he343)
and
[2025-05-13](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.bdznj2d0by2g).
Ultimately this led to a proliferation of different extended type kinds,
increasing complexity in an area that is already quite complex. Merging has some
downsides, for example that compile-time value information is only currently
used for parameters, but in
[a discussion on 2025-06-03](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.hdj6hk4bwd2z)
we determined that is expected to change once we support
[functions executed at compile-time](#compile-time-calls).

The additional type information couldn't be used to determine the variance of an
extended type parameter, since extended types in `fwd` bindings can appear in
positions with different variance, as
[discussed on 2025-06-24](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.dqgfbeb33txh).

Example:

```carbon
interface CallbackRegistry(PET: Core.ExtType) {
  fn Register[T: CallPrimitive(PET)](fwd f: T);
}

class CR { }
impl CR as CallbackRegistry(exttype(val i32)) {
  fn Register[T: call(_: i32)](fwd f: T) {
    let i: i32 = 999999;
    f(i);
  }
}

fn F(x: i16);

fn G(generic U: CallbackRegistry(_: i16)) {
  U.Register(F);
}

// Type error: calling `F` with an `i32` value.
G(CR);
```

In this next example, `PET` needs to be invariant, since it is used in both
covariant and contravariant positions:

```carbon
interface J(PET: Core.ExtType) {
  fn F(c: C(PET));
  fn G() -> C(PET);
}
```

### Implicit conversion from `type` to `Core.ExtType`

We originally defined an implicit conversion from type to extended type, for
example in
[discussion on 2025-05-08](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.vdognq1upsf5).
Originally this would result in a value extended type, which would allow briefer
specification of the parameters or return for `CallPrimitive`. However, in
[discussion on 2025-05-14](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.52tb7l2he343)
we decided against having any implicit conversion, for a few reasons:

-   The natural default for parameter extended types (value) is different from
    extended return types (initializing). Picking one would lead to confusion
    when using the other. Making it different somehow using contextual
    information would lead to inconsistencies that were also expected to be
    confusing.
-   It did not allow you to deal only in types instead of using extended types
    in any use case we foresaw.
-   Extended types are an advanced feature that is expected to be used rarely.
    As a result, brevity is not as valuable, and readers are less likely to be
    familiar with which default would be used. The `CallPrimitive` use case is
    already well supported by using
    [`call` sugar](#primitive-call-interface-and-call) instead.
-   Using the implicit conversion for specifying arguments to `CallPrimitive`
    could lead to ambiguity. For example `CallPrimitive((T, U))` could be
    equivalent to `call((_: T, _: U))` or `call(_: (T, U))`.

### Support implicit conversions in impls

The support for implicit conversions prior to this proposal was provided by
parameterizing an `impl` so that it also applied to types that could be
implicitly converted from. This had the downside that the following code is an
error:

```carbon
fn F[T: call[val](_: i32)->bool](f: T) -> bool {
  // Error: `T` supports `i32` arguments, not
  // `Core.IntLiteral`.
  return f(7);
}
```

Given Carbon's reliance on implicit conversions in various contexts, this was
considered important to address. We did not see a path to addressing this by
adding `forall` requirements that the impls providing the implicit conversions
exist. The issue is that those would be very hard to satisfy in the presence of
specialization. In addition, a `forall` constraint would preclude being called
with an overload set with overlap in arities. In general, the concern is that
there is nothing preventing the creation of a new library with a new type that
implicitly converts to the parameter types of both members of the overload set.
This would be an evolution hazard.

This was
[discussed on 2025-05-28](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.0#heading=h.9pvtvm7atpo5).

### Separate template and symbolic phases in `Core.ExtType`

We considered distinguishing `"template"` and `"symbolic"` phases in
`Core.ExtType`, matching the three phases (`"runtime"`, `"symbolic"`, and
`"template"`) of
[extended types of expressions](/docs/design/values.md#extended-types). We chose
a single `"compile time"` phase instead for three reasons:

-   Under
    [leads issue #2153](https://github.com/carbon-language/carbon-lang/issues/2153),
    a checked-generic function `fn Sym(generic T: C)` accepts template constants
    such as `Sym(i32)`, and a template function `fn Tmpl(template T: C)` accepts
    symbolic constants such as `Tmpl(U)` for `generic U: C`. If `exttypeof(T)`
    had `"symbolic"` phase in `Sym`'s
    [`CallPrimitive`](#primitive-call-interface-and-call) implementation and
    `"template"` phase in `Tmpl`'s, `ConvertsInto` would have to convert
    `"template"` extended types to `"symbolic"` extended types for `Sym(i32)`
    and `"symbolic"` extended types to `"template"` extended types for `Tmpl(U)`
    (including when forwarding through `Apply`). Converting in both directions
    would prevent `Core.ExtType` constraints from distinguishing the two phases
    anyway, whereas allowing implicit `"symbolic"` to `"template"` expression
    conversions in general would silently make checked-generic expressions
    template-dependent without an explicit `template` binding.
-   Substituting a concrete constant such as `i32` for a symbolic parameter `T`
    turns `exttypeof(T)` into `exttypeof(i32)`. Keeping `"symbolic"` and
    `"template"` as distinct `Core.ExtType` phases for equal constants would
    complicate substitution and `impl` coherence.
-   Whether a compile-time constant is concrete, template-dependent, or
    checked-symbolic is already carried by the constant itself, so a single
    `"compile time"` phase still preserves `"template"` and `"symbolic"`
    expression phases across `fwd` bindings, `alias`, and forwarding.

This was discussed in
[a suggestion thread on PR #5389](https://github.com/carbon-language/carbon-lang/pull/5389#discussion_r2337766010).
