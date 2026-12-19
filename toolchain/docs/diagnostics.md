# Diagnostics

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Emitters](#emitters)
-   [Consumers](#consumers)
    -   [SortingConsumer](#sortingconsumer)
-   [Producing diagnostics](#producing-diagnostics)
-   [Attaching labels](#attaching-labels)
    -   [Diagnosers](#diagnosers)
    -   [Context scopes](#context-scopes)
-   [Diagnostic registry](#diagnostic-registry)
-   [CARBON_DIAGNOSTIC placement](#carbon_diagnostic-placement)
-   [Choosing locations and labels](#choosing-locations-and-labels)
-   [Locating lexer and parser diagnostics](#locating-lexer-and-parser-diagnostics)
-   [Diagnostic parameter types](#diagnostic-parameter-types)
-   [Diagnostic message style guide](#diagnostic-message-style-guide)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

The diagnostic code is used by the toolchain to produce output.

This document covers how a diagnostic is produced and worded.
[Diagnostics rendering](/toolchain/docs/diagnostics_rendering.md) covers what a
diagnostic is made of and how one is drawn on a terminal.

## Emitters

[`Emitter`s](/toolchain/diagnostics/emitter.h) handle the main formatting of a
message. It's parameterized on a location type, which `ConvertLoc` translates
into a standardized DiagnosticLocation of file, line, and column.

When emitting, the resulting formatted message is passed to a `Consumer`.

## Consumers

`Consumer`s handle output of diagnostic messages after they've been formatted by
an Emitter. Important consumers are:

-   [ConsoleConsumer](/toolchain/diagnostics/stream_consumer.cpp): prints
    diagnostics to console.

-   [ErrorTrackingConsumer](/toolchain/diagnostics/consumer.h): counts the
    number of errors produced, particularly so that it can be determined whether
    any errors were encountered.

-   [SortingConsumer](/toolchain/diagnostics/sorting_consumer.h): buffers and
    sorts diagnostics to provide a more human-understandable order while
    maintaining causal consistency.

### SortingConsumer

`SortingConsumer` is used by default by `carbon compile`. To see the actual
emitted order, use `carbon compile --stream-errors`.

The current `SortingConsumer` implementation sorts diagnostics based on the
`last_byte_offset`, which represents the latest token handled by the phase
emitting the diagnostic. This maintains the causal order of the toolchain's
traversal.

We expect cases where multiple diagnostics are emitted at the same offset,
particularly when they're emitted at the end of a scope. These can have attached
locations earlier in the scope, such as variable declarations. In these cases,
we put non-on-scope diagnostics first, and then sort on-scope diagnostics by
their start position (line and column).

Diagnostic sorting is stable, so that diagnostics from earlier phases are
printed first if all else is equal.

The sorting approach balances several competing needs:

-   **Causal order**: Developers generally want to fix errors in the order they
    are printed. If fixing error A could also fix error B, A should be printed
    first.

-   **Human-understandable order**: A human expects diagnostics to follow the
    flow of the file. If all parse errors in a file are printed before any
    semantic check errors, the developer may find it confusing to jump back and
    forth through the file.

-   **Performance where possible**: On fully correct code with no diagnostics,
    which is our performance priority, this has negligible overhead. When there
    are diagnostics, we try to only sort within the `SortingConsumer`. When
    sorting is not desired (such as tools and IDEs that provide their own
    ordering), it's easy to disable.

## Producing diagnostics

Diagnostics are used to surface issues from compilation. A simple diagnostic
looks like:

```cpp
CARBON_DIAGNOSTIC(InvalidCode, Error, "code is invalid");
emitter.Emit(location, InvalidCode);
```

Here, `CARBON_DIAGNOSTIC` defines a static instance of a diagnostic named
`InvalidCode` with the associated severity (`Error` or `Warning`).

The `Emit` call produces a single instance of the diagnostic. When emitted,
`"code is invalid"` will be the message used. The type of `location` depends on
the `DiagnosticEmitter`.

A diagnostic with an argument looks like:

```cpp
CARBON_DIAGNOSTIC(InvalidCharacter, Error, "invalid character {0}", char);
emitter.Emit(location, InvalidCharacter, invalid_char);
```

Here, the additional `char` argument to `CARBON_DIAGNOSTIC` specifies the type
of an argument to expect for message formatting. The `invalid_char` argument to
`Emit` provides the matching value. It's then passed along with the diagnostic
message format to `llvm::formatv` to produce the final diagnostic message.

An on-scope diagnostic uses `CARBON_DIAGNOSTIC_ON_SCOPE` which is identical
other than the macro name. For example:

```cpp
CARBON_DIAGNOSTIC_ON_SCOPE(InvalidInScope, Error, "error inside scope");
emitter.Emit(location, InvalidInScope);
```

## Attaching labels

A label is a range of source attached to a diagnostic, with optional text saying
what that range has to do with the problem. It is declared with
`CARBON_DIAGNOSTIC_LABEL` and attached with `Attach`:

```cpp
CARBON_DIAGNOSTIC(CallArgCountMismatch, Error,
                  "{0} argument{0:s} passed to function expecting "
                  "{1} argument{1:s}",
                  IntAsSelect, IntAsSelect);
CARBON_DIAGNOSTIC_LABEL(InCallToFunction, "calling function declared here");
context.emitter()
    .Build(call_parse_node, CallArgCountMismatch,
           arg_refs.size(), param_refs.size())
    .Attach(param_parse_node, InCallToFunction)
    .Emit();
```

A label has a format and arguments of its own, validated the way a message's
are, so it says only what it needs to about the source it is attached to. It has
no level, because the message it is attached to has one. A label explains the
problem; code that is part of the problem is one of the message's ranges.

In the framed form, the message's text is placed under the range at its
location, or under one of its ranges that contains that location. Word it to
read correctly there and by itself: the sentence under `Run0(1);` is the same
one that follows `foo.carbon:4:3-9: error:` in a build log. A label on that
range that restates the message adds nothing.

The message's location is one range; `ExtraRange` adds another range the
problem covers, with no text:

```cpp
emitter.Build(loc, InvalidCode).ExtraRange(operand_loc).Emit();
```

Text in a diagnostic that isn't read against the code it names is not a label:
it is the message, or a step of the path the message's location was reached by,
declared with `CARBON_DIAGNOSTIC_LOCATION_INFO`.

Attach every label at a location that reaches source: one that converts to only
a filename -- an invalid node, code the compiler generated -- leaves its words
on a row of their own with nothing to point at. Some diagnostics still do that
today; the goal is to restructure them until none do, and to give a diagnostic
genuinely about a file as a whole a start-of-file or end-of-file location with
a rendering of its own.

### Diagnosers

Some code detects a problem without being able to state it in the reader's
terms. Type completion finds that a class is incomplete, but not whether the
class was needed for a binding's type, a base class, or a call. The caller
states the problem by passing a `Diagnoser`: a callback that builds the
diagnostic with the caller's own `CARBON_DIAGNOSTIC`. The callee calls it,
attaches its own labels, and emits the result:

```cpp
RequireCompleteType(context, base_type_id, node_id, [&] {
  CARBON_DIAGNOSTIC(IncompleteTypeInBaseDecl, Error,
                    "base {0} is an incomplete type", InstIdAsType);
  return context.emitter().Build(node_id, IncompleteTypeInBaseDecl,
                                 base_type_inst_id);
});
```

The kind and the message are the caller's; `class was forward declared here` is
a label the callee attaches. A callee that accepts a null diagnoser emits
nothing without one, as `TryToCompleteType` does, or emits a generic diagnostic
of its own, as `BuildBinaryOperator` does.

### Context scopes

A caller running an operation, such as checking a call or monomorphizing a
specific, can label every diagnostic emitted while it runs. A `ContextScope`
attaches that label to each one and leaves the message to the emitting code,
which is the code that found the problem:

```cpp
Diagnostics::ContextScope diagnostic_context(
    &context.emitter(), [&](auto& builder) {
      CARBON_DIAGNOSTIC_LABEL(ResolvingSpecificHere,
                              "in monomorphization of {0} here",
                              SemIR::SpecificId);
      builder.Attach(loc_id, ResolvingSpecificHere, specific_id);
    });
```

Scopes nest, and a diagnostic emitted inside several gets each one's label,
innermost first. Word the label as one, read together with the code it is
attached to, rather than as a sentence about the failure.

## Diagnostic registry

There is a [registry](/toolchain/diagnostics/kind.def) which all diagnostics
must be added to. Each diagnostic has a line like:

```cpp
CARBON_DIAGNOSTIC_KIND(InvalidCode)
```

This produces a central enumeration of all diagnostics. The eventual intent is
to require tests for every diagnostic that can be produced, but that isn't
currently implemented.

Labels and location info are not registered. Each is declared where it is
attached and nowhere else, so there is nothing for a registry to make unique
and no code elsewhere that needs to refer to one. Each still has its own name,
so `--include-diagnostic-kind` shows which one produced a line and a test can
match on it as it does on a kind.

What the registry does for a diagnostic is done for those by
`check_diagnostics.py`, which reads the declarations and the testdata directly.
In the list below, `label` means either:

-   Every declared label is attached somewhere. The compiler warns about most of
    these, but not about one declared in a header.
-   Every label is exercised by a `file_test`, which is what `coverage_test`
    does for kinds. `UNCOVERED_LABELS` is the exemption list, and an entry that
    gains a test has to come back out of it. A label with no text is never
    named in output, so it goes on that list too.
-   Every name a test matches on is a kind or a label that exists, so renaming
    one doesn't leave a test matching nothing.

Being attached does not imply being covered, which is why both are checked. A
label attached only on a branch no test takes is referenced by the code and
reached by no test, and the kind of the diagnostic it is attached to can be
covered while the branch never runs.

## CARBON_DIAGNOSTIC placement

Idiomatically, `CARBON_DIAGNOSTIC` will be adjacent to the `Emit` call. However,
this is only because many diagnostics can only be produced in one code location.
If they can be produced in multiple locations, they will be at a higher scope so
that multiple `Emit` calls can reference them. When in a function,
`CARBON_DIAGNOSTIC` should be placed as close as possible to the usage so that
it's easier to see the associated output.

## Choosing locations and labels

A message's location is underlined across the range it covers, so a diagnostic
with no label still shows the reader something. What it shows is whatever
location the code emitting it happened to have, which is usually the whole
construct the diagnostic was raised on -- and the part that is actually wrong is
often narrower.

So for each diagnostic, choose where its message is located and what labels it
attaches:

-   Where the message's own location is what the reader should look at, leave it
    alone. An extra range equal to it adds nothing.

-   Put an extra range on the message's own line, where it shows what else the
    problem covers: the operand of an `&` that has no address to take.

-   Where something narrower is what went wrong, narrow the message's location
    to it, such as one argument instead of the whole call. An extra range
    inside the message's own range adds nothing.

-   Give a label text when it shows where part of the message came from,
    somewhere other than the message's location, and leave it without text
    otherwise. `CallArgCountMismatch` states both counts in the message, which
    is located at the call, and the declaration's label is only
    `calling function declared here`, which shows where the other count came
    from.

-   A label that only locates a declaration is attached to its name. `previously
    declared here` on `class Shape {}` is attached to `Shape`; the rest of the
    line is in view. `LocIdForDiagnostics::DeclaredName` names what a location
    declares, in that declaration's own file, and falls back to the whole
    location where nothing is declared: an `impl`, a pattern. A label whose text
    is about some other part of the declaration is attached to that part: the
    parameter list for `previously declared with parameter count of 2`, the
    modifiers for ``previously declared with `extern library` here``, and the
    pattern for `initializing this variable`, since the declared type that the
    failure is usually about is written there.

-   Where the right range isn't reachable, attach the closest one that is and
    leave a TODO saying which range it should be and what would make it
    available. A diagnostic located at its whole call because nothing names its
    argument list is better than one with no location, but the gap is worth
    recording where the next person will find it.

-   A label that only restates the message is redundant; a label that locates
    a specific fact of it is not, and the test is whether the labeled source
    could show the fact itself. A type can't be seen in the source, so an
    operation whose operands don't match labels each operand with the type it
    contributed: the message names both types, and the labels say which side
    was which. The caller passes `BuildBinaryOperator` a `MissingImplDiagnoser`
    that builds the message with those labels, because the diagnostic is
    emitted deeper in the call stack, where only one operand is still available.

    Word the labels for each syntax, not for the helper they share. `a * b` has
    a left and a right operand, `a[i]` has an object and an index, and
    `for (x in r)` has only a range, so each names its own labels rather than
    everything that reaches `BuildBinaryOperator` saying "left" and "right". A
    range the message is located at gets no label: the `for` loop's one range
    and `a[i]`'s index.

    With the operands labeled, the message is located at what remains of the
    expression. For an infix operator that is the operator itself, which
    `LocIdForDiagnostics::TokenOnly` names since the parse node's token is the
    operator. For `a[i]` the parse node's token is the closing bracket, so the
    message is located at the index, the operand the object failed to accept,
    and only the object gets a label. For `x as T` it is located at the
    operator and the type, `LocIdForDiagnostics::OperatorAndRhs`, and `x` gets
    a label with its type. When `x` is a type converted to a facet type, the
    message names `x` itself, so the label is attached only when `x` is a facet
    with constraints.

-   Locate the message at the syntax that required the `impl`. Which interface
    a piece of syntax needs is a language rule the reader may not know, and the
    message names the interface, so locating it at the operator connects the
    two.

    A message reporting the same missing `impl` twice for one construct is
    worse than either half of it. A `for` loop looks up `Iterate` to make its
    cursor and again to advance it, so the second is diagnosed only when the
    first succeeded.

-   Say what the developer wrote, not what it desugared to. Impl lookup for
    `a * b` runs through member access, and reporting that a member of
    `Core.MulWith` can't be accessed describes code nobody typed. Where a
    caller passes a `MissingImplDiagnoser` down to
    `PerformCompoundMemberAccess`, the message drops to the part the syntax
    can't say: which type failed to implement the interface.

-   Don't write a label that restates the code it is attached to. `` `var`
    nested within another `var` `` is located at the keyword, and a label
    reading ``the invalid `var` keyword`` repeats both the source and the
    message while saying nothing about where anything came from. Most parse
    diagnostics are like this: the message already names the token, so its
    location needs no label.

Some ranges cannot be attached at all, and the reason is worth knowing before
trying. A label can only be attached to source that exists and that the code
emitting the diagnostic can still locate, and several layers discard that
location before then:

-   **Desugaring drops where each operand was written.** An operator becomes a
    call whose arguments are conversion insts created at the operator's
    location, so a diagnostic raised while evaluating that call -- division by
    zero, integer overflow, a shift out of range -- can name the operation but
    not the operand. `SemIR::Converted` keeps an `original_id` for tooling, but
    the argument on this path is not a `Converted`, so following it does not
    reach the operand. `Convert` works around the same gap for
    `ConversionFailure` by holding the expression it was given. Closing it
    properly means the desugaring recording where each operand was written.

-   **Some scopes have no declaration.** The file scope's package namespace is
    implicit, so a declaration at file scope has no enclosing declaration to
    attach a label to. A code block has no scope instruction, but a declaration
    in one is still written in its function, which
    `ScopeStack::PeekInnermostInstId` finds.

Where a range exists but can't be reached, attach no label and leave a TODO
saying which range it should be and what would make it available. A label whose
location names a file but no line refers to no source, which is worse than the
message alone. `check-toolchain-diagnostics` fails a label no testdata reaches,
which is how to find one whose location never resolves.

The obvious source being a dead end is not the same as no source existing, and
it is worth one more look before writing the TODO. Deduction's inputs are
substituted insts with no source, but the argument each one descended from can
be carried alongside it. `UsedBeforeInitialization` is handed an `InitTombstone`
rather than the binding, but the binding is still on `FullPatternStack`. In both
cases the range is somewhere else on a stack that has not been unwound yet.

Until a diagnostic is migrated its message location supplies the range, which is
usually the one column an editor would put a cursor on and rarely an extent
worth looking at.

## Locating lexer and parser diagnostics

A lexer or parser diagnostic is about text the developer is about to edit, so
its message is located where they would put the cursor to start fixing it:

-   Something missing is located at the point where it would be inserted. A
    point covers no text: it is a `Diagnostics::Loc` with a `length` of zero. A
    missing token is inserted just past the token before it, so a missing `;`
    at the end of a line is located at the end of that line rather than at the
    first token of the next. An opening bracket is inserted against the token
    after it when that token is on the same line, so `expected braced code
    block` in `if (x) return;` is located just before `return`.

-   Something present but wrong is located at the tokens it covers. A word
    that can't be a name, such as a keyword, in a name's position and followed
    by a token that can follow the name, is taken as the name: the message
    covers it and suggests `r#`.

-   Something missing at the start of a construct is located at the token
    found in its place. The token before the point belongs to another
    construct, possibly on another line, so an expression statement that starts
    with `=` is reported at the `=` rather than at the end of the statement
    before it.

-   Inside a token, the lexer locates the message at the point to fix and adds
    the range of what is malformed with `ExtraRange`, which the snippet
    underlines instead. An unterminated string literal is located where its
    terminator goes and underlines the literal; a `\x` escape without two digits
    is located at the digit that is missing or wrong and underlines the escape.

In the lexer, a location is a `Lex::SourceLoc`. A `const char*` into the source
buffer converts to the one character it points at, `SourceLoc::Before` makes a
point, and `SourceLoc::Range` makes any other range. A range is never made from
a bare `const char*`, because converting one to `llvm::StringRef` scans for a
null byte, and a source buffer isn't guaranteed to have one.

In the parser, a location is a `Parse::DiagnosticLoc`. A token converts to one,
`DiagnosticLoc::Tokens` covers a run of tokens, and `Before` and `After` make
the points on either side of a token. `Context::PointAfterPreviousToken` and
`Context::OpeningBracketInsertionPoint` locate most missing tokens.

## Diagnostic parameter types

Diagnostic parameters should have informative types. We rely on three different
methods for formatting arguments:

-   Builtin
    [llvm::formatv](https://llvm.org/doxygen/FormatVariadic_8h_source.html)
    support.
    -   This includes `char` and integer types (`int`, `int32_t`, and so on).
    -   String types can be added as needed, but stringifying values using the
        methods noted below is preferred.
        -   Use `std::string` when allocations are required.
        -   `llvm::StringRef` is disallowed due to lifetime issues.
        -   `llvm::StringLiteral` is disallowed because format providers such as
            `BoolAsSelect` should work in cases where a `StringLiteral` could be
            used, and because string literal parameters tend to make the
            resulting diagnostics hard to translate.
-   `llvm::format_provider<...>` specializations.
    -   `BoolAsSelect` and `IntAsSelect` from
        [format_providers.h](/toolchain/diagnostics/format_providers.h) are
        recommended for many cases, because they allow putting the output string
        in the format.
        -   `IntAsSelect` can also be used to support pluralization.
    -   Custom providers can also be added for non-translated values. For
        example, `Lex::TokenKind` refers to syntax elements, and so can safely
        have its own format provider.
-   `DiagnosticConverter::ConvertArg` overrides.
    -   This can provide additional context to a formatter.
    -   For example, formatting `SemIR::NameId` accesses the IR's name list.

For `Check`, a custom diagnostic converter is provided that can convert some
common argument types. This includes some types defined in
[`check/diagnostic_helpers.h`](/toolchain/check/diagnostic_helpers.h) that exist
solely to be used as diagnostic parameter types. The types specifically
supported in `Check` diagnostics are:

-   For formatting names:
    -   `NameId` for a general name. This automatically uses raw identifier
        syntax for names that would collide with keywords.
    -   `LibraryNameId` for a library name string, which is formatted as either
        `default library` or `library "foo"`.

-   For formatting types, use the following, in order of preference:

    -   A `TypeOfInstId` parameter takes an `InstId` and formats the type of
        that instruction.
    -   An `InstIdAsType` parameter takes an `InstId` for a type expression and
        formats that type expression.
    -   A `TypeId` parameter is formatted as a canonical description of the
        type. This should be avoided when possible: `TypeId` has no context
        information, so any information about how the type was written in the
        source program will be lost.

    The above all include enclosing `` ` ``s around the formatted types. They
    may also include additional information about the type, such as the names
    bound to any aliases in the type, although at present they do not.

    When a type is formatted within a larger snippet of Carbon code, it can be
    desirable to instead just format the type itself; for this, `*AsRawType`
    parameter types are supported:

    -   `InstIdAsRawType`
    -   `TypeIdAsRawType`

-   For integer constants, `TypedInt` can be used to format an `APInt` given its
    type. The type is used to determine the signedness to use for the value.

## Diagnostic message style guide

We want Carbon's diagnostics to be helpful for developers when they run into an
error, and phrased consistently across diagnostics. In addition, Carbon
diagnostics may be mixed with Clang diagnostics when compiling interoperable
code, so we are borrowing some features of Clang's
[Diagnostic Wording](https://clang.llvm.org/docs/InternalsManual.html#diagnostic-wording).
Carbon's diagnostic style aims to balance these concerns. Our style is:

-   Start diagnostics with a lower case letter or quoted code, and omit trailing
    periods.

-   Quoted code should be enclosed in backticks, for example: ``"`{0}` is bad"``

-   Phrase diagnostics as bullet points rather than full sentences. Leave out
    articles unless they're necessary for clarity.

    -   Semicolons can be used to separate sentence fragments.

-   Diagnostics should describe the situation the toolchain observed. The
    language rule violated can be mentioned if it wouldn't otherwise be clear.
    For example:

    -   `"redeclaration of X"` describes the situation and implies that
        redeclarations are not permitted.

    -   ``"`self` declared in invalid context; can only be declared in implicit
        parameter list"`` describes the language rule.

    -   It's OK for a diagnostic to guess at the developer's intent and provide
        a hint after explaining the situation and the rule, but not as a
        substitute for that. For example, ``"add `as String` to convert `i32` to
        `String`"`` is not sufficient as an error message, but ``"cannot
        implicitly convert `i32` to `String`; add `as String` for explicit
        conversion"`` could be acceptable.

-   Use "cannot" if needed, but try to use phrasing that doesn't require it.
    Avoid "allowed", "legal", "permitted", "valid", and related wording. For
    example:

    -   ``"`export` in `impl` file"`` rather than
        ``"`export` is only allowed in API files"``.
    -   ``"`extern library` specifies current library"`` rather than
        `` "`extern library` cannot specify the current library"``.

-   Try to structure diagnostics such that inputs can be extracted without
    string parsing; prefer [typed parameters](#diagnostic-parameter-types). We
    would like to keep a path for diagnostics to be an API. There can be
    exceptions where this is particularly difficult.

-   TODO: Should diagnostics be atemporal and non-sequential ("multiple
    declarations of X", "additional declaration here"), present tense but
    sequential ("redeclaration of X", "previous declaration is here"), or
    temporal ("redeclaration of X", "previous declaration was here")? We could
    try to sidestep difference between the latter two by avoiding verbs with
    tense ("previously declared here", "Y declared here", with no is/was).

-   TODO: When do we put identifiers or expressions in diagnostics, versus
    requiring labels pointing at relevant code? Is it only avoided for values,
    or only allowed for types?

-   TODO: Lots more things to decide, give examples.

## Alternatives considered

-   [Don't sort diagnostics](/proposals/p006699-diagnostic-sorting.md#dont-sort-diagnostics)
-   [Sort by line and column](/proposals/p006699-diagnostic-sorting.md#sort-by-line-and-column)
-   [Sort by last processed token](/proposals/p006699-diagnostic-sorting.md#sort-by-last-processed-token)

## References

-   Proposal
    [#6699: Sort diagnostics](https://github.com/carbon-language/carbon-lang/pull/6699)
