# C++ interop for overloaded functions and function templates

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/6825)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
-   [Rationale](#rationale)
-   [Future work](#future-work)
-   [Alternatives considered](#alternatives-considered)
    -   [Use the Carbon rules alone](#use-the-carbon-rules-alone)
        -   [For template argument deduction](#for-template-argument-deduction)
        -   [For viability of overload candidates](#for-viability-of-overload-candidates)
        -   [For ranking overload candidates](#for-ranking-overload-candidates)
    -   [Use the C++ rules alone](#use-the-c-rules-alone)

<!-- tocstop -->

## Abstract

Establish rules determining how to call C++ overloaded functions and function
templates from Carbon.

When calling a C++ overload set from Carbon, the rules that decide exactly which
overload to call and how to initialize the parameters are shared between Carbon
and C++, and the work to implement those rules are shared between the Carbon
toolchain and Clang. The C++ side determines _what_ is called, and the Carbon
side determines _how_ it is called.

## Problem

C++ has complex rules for overload resolution, involving function templates,
partial ordering, and implicit conversion sequences. Carbon aims to interoperate
seamlessly with C++, which includes the ability to call overloaded C++
functions. However, Carbon's own rules for overload resolution and implicit
conversions differ from C++'s. We need to determine how to resolve calls to C++
overload sets from Carbon in a way that is predictable, preserves the semantics
of the C++ API, and respects Carbon's safety guarantees (such as avoiding lossy
implicit conversions).

## Background

For background on
[overload sets](/docs/design/interoperability/overload_resolution.md#overload-sets)
and
[implicit conversion sequences in C++ overload resolution](/docs/design/interoperability/overload_resolution.md#implicit-conversion-sequences-in-c-overload-resolution),
see the
[background section of the C++ overload resolution design](/docs/design/interoperability/overload_resolution.md#background).

Related docs:

-   [Carbon: Interop - Using C++](https://docs.google.com/document/d/1mJk92JUPzPNr4LSDUUvfhL9-9i0Dh707uKCCuw3LncU/edit?tab=t.0#heading=h.6dyyhz5krl9v):
    High-level design doc.
-   [Carbon: C++ Interop for constructors](https://docs.google.com/document/d/1_bD_WWkWaikPCxpZnzp8PAf-BFWkcTH-GJpw1GZt17E/edit?tab=t.0):
    Design for interop with constructors in particular.

## Proposal

When an overloaded C++ function is called from Carbon, the overload is resolved
by Clang, using the C++ rules. This includes:

-   Performing template argument deduction and template instantiation.
-   Forming implicit conversion sequences.
-   Ranking the overload candidates and picking the best viable function.

Then, the selected function is converted into a Carbon function signature, and
called using the Carbon rules for performing a function call, including argument
conversions.

## Details

See the
[C++ overload resolution design](/docs/design/interoperability/overload_resolution.md#detailed-design)
(linked from the
[interoperability overview](/docs/design/interoperability/README.md#overload-resolution)),
including:

-   An [example](/docs/design/interoperability/overload_resolution.md#example)
    illustrating how C++ overload resolution and Carbon call checking interact.
-   Discussion of
    [viability versus validity of making a call](/docs/design/interoperability/overload_resolution.md#viability-versus-validity-of-making-a-call)
    when C++ implicit conversion sequences and Carbon implicit conversions
    diverge.
-   Handling of
    [non-overloaded functions](/docs/design/interoperability/overload_resolution.md#non-overloaded-functions).

## Rationale

This proposal effectively advances Carbon's goals by verifying that C++ interop
behaves predictably and safely.

-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    By using C++ rules for overload resolution, we ensure that the function
    selected is the one the C++ API author intended, maintaining compatibility
    with existing C++ libraries and idioms.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    By applying Carbon's rules for the actual call (for example argument
    validity), we maintain Carbon's stricter safety model (for example no
    implicit narrowing conversions), avoiding "surprising" behavior where C++
    interop might allow unsafe operations that Carbon native code would reject.

## Future work

See the
[future work section of the C++ overload resolution design](/docs/design/interoperability/overload_resolution.md#future-work),
including modeling a C++ overload set with an
[implementation of the `Call` interface](/docs/design/interoperability/overload_resolution.md#implementation-of-the-call-interface).

## Alternatives considered

### Use the Carbon rules alone

#### For template argument deduction

When calls are made from Carbon to C++ overload sets including function
templates, the alternatives are to mirror the template into a Carbon template or
use the C++ rules for argument deduction and substitution.

Producing a Carbon template that exactly matches a C++ template is extremely
difficult due to the exact semantics of C++ being exposed in its template
machinery, such as through SFINAE and complex interpretations of syntax like
`T(args...)` (constructor call, conversion function, C-style cast, no-op, or
value initialization). Producing an identical Carbon template is infeasible with
current language constructs.

Therefore, the only feasible option is to perform function template argument
deduction and substitution using the C++ rules.

#### For viability of overload candidates

Using Carbon rules for overload resolution would not preserve the behavior of
the C++ API when used from Carbon.

In an example where C++ code calls `F(n: int32_t)` for an `int64_t n`
(truncating `n`), an equivalent Carbon function using Carbon's hypothetical
overload rules could end up calling a different overload, such as one taking a
`class C` (if an `impl i64 as ImplicitAs(C)` exists), because the `i32` overload
might not be viable in Carbon.

To preserve the behavior of C++ interfaces, their use from Carbon should not be
given a different valid meaning than they had in C++.

#### For ranking overload candidates

Using Carbon rules to select a function from a set of viable C++ candidates is
rejected because:

-   C++ code does not have a Carbon-like ranking mechanism, so ordering would
    require making an arbitrary choice.
-   Selecting a different candidate than C++ would select would give surprising
    outcomes that may cause unexpected behavior in the C++ code.

### Use the C++ rules alone

Using the C++ rules alone for both overload selection and building the call
would involve marshalling argument expressions from Carbon into C++, asking the
C++ compiler to form the call, and marshalling the result back. This seems to
provide unsurprising results, as C++ API uses would have the C++ meaning.

However, this gives undesirable outcomes for simple cases. For example, a call
to a non-overloaded C++ function `void F(int32_t n)` with an `i64` argument is
valid in C++ (truncates `n`), but should not be valid in Carbon because Carbon
should not implicitly convert from `i64` to `i32`.

It is important that simple C++ functions have essentially the same call
behavior when called from Carbon as corresponding Carbon functions. Therefore,
the argument conversions for the call should be performed using the Carbon
rules.
