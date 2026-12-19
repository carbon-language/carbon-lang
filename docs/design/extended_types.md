# Extended types

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [TODO](#todo)
-   [Overview](#overview)
-   [`Core.ExtType` values](#coreexttype-values)
    -   [Primitive extended type literals](#primitive-extended-type-literals)
    -   [`exttypeof`](#exttypeof)
    -   [Compound extended type values](#compound-extended-type-values)
    -   [The `.type` property](#the-type-property)
-   [Extended type facet types](#extended-type-facet-types)
-   [`fwd` bindings, arguments, and returns](#fwd-bindings-arguments-and-returns)
    -   [`fwd` bindings](#fwd-bindings)
    -   [`fwd` call arguments and operator operands](#fwd-call-arguments-and-operator-operands)
    -   [`fwd` return tags](#fwd-return-tags)
    -   [`auto` extended types](#auto-extended-types)
-   [Extended type conversion constraints](#extended-type-conversion-constraints)
-   [Deducing extended type values](#deducing-extended-type-values)
-   [Forwarding](#forwarding)
-   [References](#references)

<!-- tocstop -->

## TODO

> **TODO:** Fill in this design document to reflect
> [proposal #8210: Generic across extended types: Overview and design direction](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md)
> and its follow-up detail proposals.

This is a stub document for the design of first-class extended types
(`Core.ExtType`), `fwd`, and forwarding. For the underlying model of expression
categories, phases, and extended types of expressions, see
[Values, variables, and pointers](values.md#extended-types). For extended type
interfaces, named extended type constraints, and interface variance, see
[Generics: Details](generics/details.md).

## Overview

> **TODO:** Summarize how `Core.ExtType` values reify the
> [extended type](values.md#extended-types) (type, category, phase, and
> compile-time value) of bindings, returns, and expressions as compile-time
> values, and explain how this relates to
> [expression extended types](values.md#extended-types) (including why
> `Core.ExtType` uses a single `"compile time"` phase rather than separate
> `"template"` and `"symbolic"` phases). See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## `Core.ExtType` values

### Primitive extended type literals

> **TODO:** Document `exttype(val T)`, `exttype(ref T)`, and `exttype(var T)`
> literals for runtime primitive `Core.ExtType` values. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### `exttypeof`

> **TODO:** Document `exttypeof(expression)` for computing the `Core.ExtType` of
> an expression without runtime evaluation, including capturing compile-time
> phase and value. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### Compound extended type values

> **TODO:** Document constructing compound tuple and struct `Core.ExtType`
> values by way of `as Core.ExtType` (and implicit conversion in `fwd` binding
> and return positions), including nesting. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### The `.type` property

> **TODO:** Document `<exttype_value>.type` producing the unqualified type
> (stripping `const` and `partial` qualifiers, recursively for tuple and struct
> extended types), and its use in constraints and the orphan rule. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## Extended type facet types

> **TODO:** Document extended type facet types (`Core.NoValExtType`,
> `Core.NoRefExtType`, `Core.NoVarExtType`, `Core.NoCompileTimeExtType`,
> `Core.NoRunTimeExtType`), combining them with `&`, conversion rules between
> extended type facet types, constraining with `where .type = T` and
> `where .type impls C`, and converting to ordinary type facet types by way of
> `Core.ValSelf`, `Core.RefSelf`, `Core.VarSelf`, named constraints, or
> `where ... impls`. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## `fwd` bindings, arguments, and returns

### `fwd` bindings

> **TODO:** Document `fwd n: B` and anonymous `fwd _: B` binding patterns,
> implicit conversion of `B` to `Core.ExtType`, allowed nesting (tuple, struct,
> pack expansion `fwd each`, `unused`), disallowed combinations with other
> keyword binding modifiers (`ref`, `generic`, `template`, `runtime`) and
> pattern operators (such as `var`), and overriding contextual default phases.
> See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### `fwd` call arguments and operator operands

> **TODO:** Document marking call arguments and operator operands that have a
> symbolic extended type with `fwd` (for example `F(fwd ~y)` and
> `(fwd self) == (fwd u)`), ordering with `~`, and omission on method receivers
> and function call callees. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### `fwd` return tags

> **TODO:** Document `-> fwd R`, `-> fwd auto`, and nested `fwd` inside tuple
> and struct extended return types (anywhere `val`, `ref`, or `var` is allowed).
> See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

### `auto` extended types

> **TODO:** Document `auto` in `Core.ExtType` positions: referentially
> transparent `let fwd x: auto = y;` bindings, `-> fwd auto` returns (and why
> `=>` is unchanged), positional parameters (`fn F(... fwd _: auto)`), and the
> relationship to [`alias`](aliases.md). See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## Extended type conversion constraints

> **TODO:** Document `Core.ConvertsInto(PET: ExtType)` and
> `Core.ConvertsFrom(RET: ExtType)`, their definitions in terms of forwarding
> parameters (`F(fwd ~y)`) and returns (`return F();`), their non-implementable
> constraint nature, and how they differ from `Core.ImplicitAsPrimitive` and
> extended type facet type conversions. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## Deducing extended type values

> **TODO:** Document deducing `Core.ExtType` parameters from argument
> expressions (compile-time, `var`, `ref`, `val`), category conversion when
> deducing restricted extended type facet types (`Core.No*ExtType`), the
> requirement that `ref` or `fwd` be written at the call site to deduce a `ref`
> extended type, deducing types through `where .type = ...`, exact-value
> compile-time parameters (`fwd _: exttypeof(V)`), and exact type matching
> (`[fwd T: exttypeof(bool)](x: T)`). See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#summary-of-the-design).

## Forwarding

> **TODO:** Document input-to-input forwarding (such as `Apply` and multi-call
> `Apply2` with `Core.NoVarExtType`), input-to-output forwarding (such as `Id`),
> and forwarding tuple parameters. See
> [proposal #8210](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md#forwarding).

## References

-   Proposal
    [#8210: Generic across extended types: Overview and design direction](/proposals/p008210-generic-across-extended-types-overview-and-design-direction.md)
-   Proposal
    [#5434: `ref` parameters, arguments, returns and `val` returns](/proposals/p005434-ref-parameters-arguments-returns-and-val-returns.md)
-   Proposal
    [#5545: Expression form basics](/proposals/p005545-expression-form-basics.md)
-   Proposal
    [#7254: Replace `:!` and `:?` with keywords and contextual defaults](/proposals/p007254-replace-and-with-keywords-and-contextual-defaults.md)
-   Leads issue
    [#6932: Replace `:!` and `:?` with keywords and contextual defaults](https://github.com/carbon-language/carbon-lang/issues/6932)
