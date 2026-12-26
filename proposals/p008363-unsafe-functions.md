# Unsafe functions

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8363)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
    -   [Living design specification](#living-design-specification)
    -   [Coordination with related proposals](#coordination-with-related-proposals)
-   [Future work](#future-work)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Make unsafe function bodies unsafe blocks](#make-unsafe-function-bodies-unsafe-blocks)
    -   [Allow unsafe blocks or unsafe on arbitrary expressions](#allow-unsafe-blocks-or-unsafe-on-arbitrary-expressions)
    -   [Prefix-only syntax for all unsafe calls](#prefix-only-syntax-for-all-unsafe-calls)
    -   [Have Call extend UnsafeCall directly instead of a final blanket impl](#have-call-extend-unsafecall-directly-instead-of-a-final-blanket-impl)
    -   [Keep the Core.UnsafeAs conversion method safe](#keep-the-coreunsafeas-conversion-method-safe)
    -   [Allow reusing unsafe functions without a forwarding declaration](#allow-reusing-unsafe-functions-without-a-forwarding-declaration)
    -   [Forbid safe implementations or overrides of unsafe declarations](#forbid-safe-implementations-or-overrides-of-unsafe-declarations)
    -   [Require an export marker for C++ calls to unsafe Carbon functions](#require-an-export-marker-for-c-calls-to-unsafe-carbon-functions)
    -   [Do not encode unsafe in symbol mangling](#do-not-encode-unsafe-in-symbol-mangling)

<!-- tocstop -->

## Abstract

This proposal aims to add a building block of our `unsafe` operations: `unsafe`
functions and calls to them. Because so many operations rewrite to calls to a
method on an interface, we are already imagining this in existing proposal
[#7640](https://github.com/carbon-language/carbon-lang/pull/7640) for unformed
state and proposal
[#8364](https://github.com/carbon-language/carbon-lang/pull/8364) for contracts.

This allows you to declare functions, methods, lambdas, and interface functions
as `unsafe fn` -- marking them unsafe _to call_ without making their bodies
`unsafe` blocks (unsafe operations inside still require their own `unsafe`
markers). Calling them uses prefix `unsafe` on non-member primary calls and
`.unsafe` or `->unsafe` on member calls for easy postfix chaining, with each
`unsafe` only applying to that single call. Examples:

```carbon
unsafe fn UncheckedFunction() -> i32;

interface I {
  unsafe fn UncheckedOp(self) -> i32;
}

class C {
  unsafe fn UncheckedMethod(self) -> i32;

  extend impl as I {
    unsafe fn UncheckedOp(self) -> i32 {
      return self.unsafe UncheckedMethod();
    }
  }

  // ...
}

fn Test[T: I](ref c: C, p: T*) -> i32 {
  let x1: i32 = unsafe UncheckedFunction();
  let x2: i32 = c.unsafe UncheckedMethod();
  let x3: i32 = c.unsafe UncheckedOp();
  let x4: i32 = p->unsafe UncheckedOp();

  return x1 + x2 + x3 + x4;
}
```

For indirect calls and conversions, this also adds `Core.UnsafeCall` (with
`unsafe fn Op` and a `final` blanket `impl` from `Core.Call`, so safe callable
types satisfy `UnsafeCall` while `unsafe` callable types cannot satisfy `Call`)
and marks `Core.UnsafeAs`'s conversion method `unsafe fn` (with a `final`
blanket `impl` from `Core.As`), closing the bypass where calling the interface
method directly skips `x unsafe as T`.

## Problem

Carbon's [safety design](/docs/design/safety/README.md#safe-and-unsafe-code)
requires every unsafe construct to be semantically narrow, syntactically narrow,
and marked with `unsafe` for auditing, without `unsafe` blocks. Today, however,
Carbon has no way to declare a function that is unsafe to call when its callers
must uphold safety obligations the compiler cannot verify.

Three concrete needs motivate adding `unsafe` functions now:

-   **Unsafe conversions**: Pending proposal
    [#7640: Reworking unformed state](https://github.com/carbon-language/carbon-lang/pull/7640)
    introduces `unsafe as` conversions and the `Core.UnsafeAs` interface for
    operations such as converting a fully initialized `Core.MaybeUnformed(T)`
    back to `T` or performing raw pointer casts. In
    `core/prelude/operators/as.carbon`, `Core.UnsafeAs` currently declares a
    plain safe `fn Convert` matching `Core.As` (some discussions refer to that
    method as `Op`). Because that method is not marked `unsafe`, Strict Carbon
    code can call `x.(Core.UnsafeAs(T).Convert)()` directly and execute an
    unsafe conversion without writing `unsafe`.
-   **Low-level library APIs**: Unchecked container access such as
    `UncheckedAt`, raw pointer arithmetic, manual destruction, and thin wrappers
    over unsafe C++ APIs all rely on caller preconditions that types alone do
    not enforce. Without `unsafe fn` and `UnsafeCall`, these functions have no
    language-level boundary requiring `unsafe` at call sites or preventing them
    from passing into safe generic algorithms constrained by `Call`.
-   **Assumed contracts**: The companion contracts proposal,
    [#8364: Contracts: `pre`, `post`, `assert`, and `unsafe assume`](https://github.com/carbon-language/carbon-lang/pull/8364),
    needs `unsafe fn` so functions carrying unchecked `assume pre` or
    `assume post` clauses require `unsafe` on every call and cannot satisfy safe
    `Call` constraints or safe interfaces.

## Background

-   **Safe and unsafe code**: Carbon's
    [safety design](/docs/design/safety/README.md#safe-and-unsafe-code) avoids
    `unsafe` blocks and parallel unsafe dialects, focusing instead on narrow
    unsafe constructs carrying the `unsafe` keyword. It also defines Strict
    Carbon and Permissive Carbon
    [safety modes](/docs/design/safety/README.md#safety-modes) for C++
    migration.
-   **Keyword reservation**: `unsafe` is already reserved in Carbon's lexer for
    `x unsafe as T`, though it is not yet listed in
    [`/docs/design/lexical_conventions/words.md`](/docs/design/lexical_conventions/words.md).
-   **Callable and conversion interfaces**: Function types and bound method
    types implement
    [`Core.Call`](/docs/design/functions.md#indirect-calls-and-the-call-interface)
    for run-time argument lists a direct call accepts, currently limited to
    value parameters and initializing returns. In
    `core/prelude/operators/as.carbon`, `As` currently reaches `UnsafeAs`
    through a non-`final` blanket `impl` marked as a workaround, while
    `core/prelude/types/float.carbon` declares three `final impl`s of
    `UnsafeAs`.
-   **Final implementation coherence**: Under proposal
    [#5337](https://github.com/carbon-language/carbon-lang/pull/5337), a
    `final impl` wins on overlap with a non-`final` `impl`, an `impl` subsumed
    by a `final impl` is an error, and non-subsumed non-`final` `impl`s may
    coexist across files. Within a single file, `final match_first` orders
    overlapping `final` entries; an entry shadowed by an earlier overlapping
    entry cannot be definitely selected during checked-generic lookup.
-   **Thunks and overrides**: An `impl` member whose signature matches its
    interface member
    [is used directly](/docs/design/generics/details.md#impl-members-vs-interface-members);
    otherwise the compiler generates a language-level thunk (which is an error
    around a `var` parameter). Under Carbon's
    [override rules](/docs/design/classes.md#signature-differences-in-overrides),
    every call to a virtual function resolves to the introducing `virtual` or
    `abstract` declaration rather than an `override`.
-   **Non-owning external declarations**: Under proposal
    [#3980](https://github.com/carbon-language/carbon-lang/pull/3980), an
    `extern library` declaration matches semantically and is not guaranteed to
    be compared against its owning declaration when both libraries are imported
    independently.
-   **Other languages**: Rust separates safe `fn` from `unsafe fn` and allows
    coercing safe `fn` to `unsafe fn` pointers but not the reverse. Rust 2024
    also adopted `unsafe_op_in_unsafe_fn` by default so declaring a function
    `unsafe fn` marks calling it as unsafe without treating its body as an
    `unsafe` block.

## Proposal

We propose adding `unsafe` functions to Carbon as an auditable call boundary,
integrated directly into
[`/docs/design/functions.md`](/docs/design/functions.md#unsafe-functions):

-   **Unsafe function declarations**: Placing `unsafe` immediately before `fn`
    declares a named function, method, lambda, positional-parameter function,
    built-in, interface member, or virtual function as unsafe to call, while
    keeping its body safe by default. The program entry point `Main.Run` cannot
    be declared `unsafe fn`.
-   **Calling unsafe functions**: Calling an `unsafe fn` uses post-dot `.unsafe`
    or `->unsafe` on member calls (`buf.unsafe UncheckedAt(i)`,
    `ptr->unsafe UncheckedAt(i)`, `Ns.unsafe UncheckedFn(x)`,
    `x.unsafe (I.Op)(args)`) and primary prefix `unsafe` on non-member calls
    (`unsafe F(args)`, `unsafe callback(args)`, `unsafe (GetCallback())(x)`),
    authorizing only that single call so chains read left-to-right without extra
    parentheses (`F().unsafe G()`, `unsafe F().G()`, `unsafe F().unsafe G()`,
    `buf.unsafe UncheckedAt(i).Value()`). Primary prefix calls parse as primary
    expressions and `.unsafe` / `->unsafe` member calls sit in the
    suffix-operator precedence group (binding tighter than unary `*`, `&`,
    `not`, `const`, `partial`, and binary operators), preserving the call's
    extended type and return-slot forwarding. This choice is tracked in
    [leads issue #8365](https://github.com/carbon-language/carbon-lang/issues/8365).
-   **Unsafe indirect calls**: A new `Core.UnsafeCall` interface with
    `unsafe fn Op` and a `final` blanket `impl` from `Core.Call` handles unsafe
    indirect calls and overloaded unsafe call operators. `unsafe` functions,
    lambdas, and bound methods receive non-`final` compiler-generated
    `UnsafeCall` implementations declaring `unsafe fn Op`, and do not implement
    `Call`.
-   **Unsafe conversions**: `Core.UnsafeAs`'s conversion method becomes an
    `unsafe fn` with a `final` blanket `impl` from `Core.As`. Non-built-in
    `x unsafe as T` conversions (when no built-in unsafe conversion applies)
    rewrite to an `unsafe`-marked call to that method.
-   **Redeclarations, interfaces, virtuals, and C++ interop**: `unsafe` must
    match across owning and `extern library` declarations and is encoded in
    symbol mangling for non-entry-point Carbon functions. Safe interface and
    virtual declarations cannot be implemented or overridden by `unsafe fn`,
    while safe `fn` may implement or override `unsafe` declarations. Reusing an
    `unsafe fn` without a forwarding `fn` declaration as an interface `impl`
    member is disallowed. C++ calls exported `unsafe` Carbon functions directly,
    and converting an `unsafe` Carbon callable to a C++ function pointer (where
    supported) requires `unsafe as`.

## Details

### Living design specification

See [`/docs/design/functions.md`](/docs/design/functions.md#unsafe-functions),
updated in this pull request, for the complete normative specification:

-   [Declaring unsafe functions](/docs/design/functions.md#declaring-unsafe-functions):
    placing `unsafe` immediately before `fn` on named functions, lambdas,
    positional-parameter functions, built-ins, interface members, and virtual
    functions, disallowing `unsafe fn` on `Main.Run`, and keeping bodies,
    parameter types, return types, and function-field initializers safe by
    default.
-   [Calling unsafe functions](/docs/design/functions.md#calling-unsafe-functions):
    post-dot `.unsafe` / `->unsafe` member calls and primary prefix `unsafe`
    calls, single-call authorization and left-to-right chaining
    (`F().unsafe G()`, `unsafe F().G()`, `buf.unsafe UncheckedAt(i).Value()`),
    requiring immediate `(...)` arguments (no standalone `.unsafe` member
    values), preserving extended type and return-slot forwarding, exact
    one-token parser disambiguation, primary and suffix-operator precedence,
    allowing `unsafe` on safe callees, and Strict versus Permissive Carbon
    safety modes.
-   [Indirect calls and the unsafe call interface](/docs/design/functions.md#indirect-calls-and-the-unsafe-call-interface):
    `Core.UnsafeCall` with `unsafe fn Op`, the `final` blanket `impl` from
    `Core.Call`, non-`final` compiler-generated `UnsafeCall` implementations
    with `unsafe fn Op`, indirect call translation, and overloading `unsafe`
    call syntax.
-   [Redeclarations and external declarations](/docs/design/functions.md#redeclarations-and-external-declarations):
    matching `unsafe` across owning and `extern library` declarations and
    encoding `unsafe` in symbol mangling for all non-entry-point Carbon
    functions.
-   [Interfaces, virtual functions, and unsafe conversions](/docs/design/functions.md#interfaces-virtual-functions-and-unsafe-conversions):
    rules for `final` and non-`final` interface members, safe-implements-unsafe
    and definite `final impl` selection (excluding shadowed `final match_first`
    entries), `extend [final] impl as I;` member copying, thunk `unsafe`
    status, disallowing non-`fn`-declaration reuse of `unsafe` functions as
    `impl` members, virtual and `abstract` override rules, and `Core.UnsafeAs`
    handling non-built-in `x unsafe as T` conversions.
-   [C++ interoperability](/docs/design/functions.md#c-interoperability): direct
    C++ calls to exported `unsafe` Carbon functions, `unsafe as` for C++
    function pointers and pointers-to-member-functions where supported, C++
    overrides of Carbon `virtual unsafe fn`, three-level
    Carbon-to-C++-to-Carbon overrides, and requiring safe `override fn` for
    Carbon overrides of C++-introduced virtual functions.

### Coordination with related proposals

-   **Calling syntax leads issue**:
    [Leads issue #8365](https://github.com/carbon-language/carbon-lang/issues/8365)
    tracks the choice between post-dot `.unsafe` / `->unsafe` member calls
    paired with primary prefix `unsafe` calls (proposed here) and prefix-only
    `unsafe` calls (discussed in
    [alternatives considered](#prefix-only-syntax-for-all-unsafe-calls)).
-   **Pending proposal**
    [#7640: Reworking unformed state](https://github.com/carbon-language/carbon-lang/pull/7640):
    In `core/prelude/operators/as.carbon`, `Core.UnsafeAs` currently names its
    conversion method `Convert`, matching `Core.As` in
    [`/docs/design/expressions/as_expressions.md`](/docs/design/expressions/as_expressions.md#extensibility).
    If proposal #7640 or a follow-up renames `Core.UnsafeAs`'s method to `Op`,
    matching `Call`, `Destroy`, and Carbon's other operator interfaces, the same
    `unsafe fn` declaration, `final` blanket `impl` from `As`, and non-built-in
    `x unsafe as T` rewrite apply identically. Updates to
    `/docs/design/expressions/as_expressions.md` are coordinated with proposal
    #7640.
-   **Companion contracts proposal**: The companion proposal,
    [#8364: Contracts: `pre`, `post`, `assert`, and `unsafe assume`](https://github.com/carbon-language/carbon-lang/pull/8364),
    builds directly on this design. It requires `unsafe fn` for `assume pre` and
    `assume post`, adds `unsafe assume (c);` as a keyword-introduced `unsafe`
    statement alongside `unsafe fn`, and layers contract-specific rules onto the
    `extern`, interface, and virtual rules specified here (such as restricting
    safe implementations or overrides when an `unsafe` interface or virtual
    function declares `assume post`).

## Future work

-   **Assumed contracts**: Requiring `unsafe fn` for `assume pre` and
    `assume post` in the companion proposal,
    [#8364: Contracts: `pre`, `post`, `assert`, and `unsafe assume`](https://github.com/carbon-language/carbon-lang/pull/8364).
-   **Generalized callable interfaces**: Extending both `Call` and `UnsafeCall`
    beyond value parameters and initializing returns once generalized callable
    interfaces are designed.
-   **Other unsafe prelude interfaces and helpers**: Evaluating whether
    `Core.StaticDestroy` (currently noted as unsafe to call manually in
    [`/docs/design/values.md`](/docs/design/values.md#corestaticdestroy)) and
    `CppUnsafeDeref.Op` (`core/prelude/operators/deref.carbon`) should become
    `unsafe fn` under the lifetime and C++ safety-interoperability designs.
-   **C++ safety interoperability**: Deciding whether imported C++ functions
    require `unsafe` in Strict Carbon and whether they implement `Call` or
    `UnsafeCall`.
-   **Explicit unsafe aliases in adapter thunks**: Evaluating whether an
    explicit `unsafe`-marked alias syntax is worth adding if forwarding
    `unsafe fn` wrappers prove verbose in practice.
-   **Permissive Carbon syntax**: Finalizing how Permissive Carbon is enabled
    per file or per function body in `/docs/design/safety/README.md`.

## Rationale

Ordered by
[Carbon's language goal priorities](/docs/project/goals.md#language-goals-and-priorities):

-   [Performance-critical software](/docs/project/goals.md#performance-critical-software):
    `unsafe fn` adds zero run-time cost on direct calls and lets libraries
    expose unchecked fast paths (such as `UncheckedAt` or `UnsafeAs`) separated
    from checked safe defaults.
-   [Software and language evolution](/docs/project/goals.md#software-and-language-evolution):
    Keeping `unsafe` functions standalone lets libraries strengthen an `unsafe`
    interface implementation or virtual override into a safe one without
    breaking callers, and preserves one-token disambiguation for future
    keyword-introduced `unsafe` statements such as `unsafe assume`.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    Post-dot `.unsafe` / `->unsafe` places `unsafe` directly on the unsafe
    member call in chains (`F().unsafe G()`, `unsafe F().G()`,
    `buf.unsafe UncheckedAt(i).Value()`) without visual ambiguity or extra
    parentheses, and keeping `unsafe fn` bodies safe by default makes every
    internal unsafe step visible in review.
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms):
    Requiring `unsafe` at every call site, separating `UnsafeCall` from `Call`,
    marking `Core.UnsafeAs`'s method `unsafe fn`, disallowing non-`fn` reuse of
    `unsafe fn` as an `impl` member, forbidding `unsafe fn` on `Main.Run`, and
    encoding `unsafe` in symbol mangling close bypasses in Strict Carbon without
    introducing `unsafe` blocks.
-   [Fast and scalable development](/docs/project/goals.md#fast-and-scalable-development):
    Call-site checking depends only on the resolved declaration, and mangling
    `unsafe` enforces `extern library` consistency at link time without
    whole-program analysis.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    C++ calls exported `unsafe` Carbon functions directly without extra export
    markers, while forming C++ function pointers (where supported) from `unsafe`
    Carbon callables still requires `unsafe as` on the Carbon side.

Known costs and tradeoffs:

-   Unsafe call syntax uses two surface positions: post-dot `.unsafe` or
    `->unsafe` for member calls -- including namespace- and type-qualified calls
    such as `Math.unsafe UncheckedHalve(x)` and `T.unsafe Make(x)` because
    Carbon uses `.` uniformly for member access -- and primary prefix `unsafe`
    for primary callees (such as unqualified names, `self`, positional
    parameters, brace literals, and parenthesized expressions).
-   Calling an `unsafe` callable returned by a suffix chain (such as a function
    call or subscript) requires parenthesizing the callee
    (`unsafe (GetCallback())(x)` or `unsafe (callbacks[i])(x)`), because
    `unsafe GetCallback()(x)` authorizes `GetCallback()` rather than the outer
    call.
-   Immediately invoking an `unsafe` lambda requires parentheses around the
    lambda: `unsafe (unsafe fn (x: i32) => x)(1)`.
-   Forwarding an `unsafe` interface function to an existing `unsafe fn`
    requires a forwarding `unsafe fn` rather than `alias` or `let` reuse.
-   Because `UnsafeCall` implementations outside `UnsafeCall`'s defining file
    must be non-`final` under proposal
    [#5337](https://github.com/carbon-language/carbon-lang/pull/5337), checked
    generics constraining a type to `UnsafeCall` cannot auto-project `.Result`
    from an external `UnsafeCall` implementation without a `where .Result = ...`
    constraint.
-   Encoding `unsafe` in symbol mangling for all non-entry-point Carbon
    functions means changing a function between safe `fn` and `unsafe fn` is an
    ABI break for Carbon symbols, even when changing `unsafe fn` to `fn` is
    source-compatible at call sites.

## Alternatives considered

### Make unsafe function bodies unsafe blocks

Following Rust's original `unsafe fn` rule, declaring a function `unsafe fn`
could allow unsafe operations inside its body without local `unsafe` markers.

-   **Advantages**: Shorter bodies when an `unsafe fn` performs multiple unsafe
    operations internally.
-   **Disadvantages**:
    -   Contradicts Carbon's
        [safety design](/docs/design/safety/README.md#safe-and-unsafe-code),
        which avoids `unsafe` blocks so every unsafe operation stays
        syntactically narrow and individually auditable.
    -   Conflates two distinct facts: whether calling the function imposes
        unchecked safety obligations, and which operations inside the body are
        unsafe. Rust itself moved away from this default with
        `unsafe_op_in_unsafe_fn` in Rust 2024.
-   **Decision**: `unsafe fn` marks only calling the function as unsafe; unsafe
    operations inside its body still require their own `unsafe` markers.

### Allow unsafe blocks or unsafe on arbitrary expressions

Instead of restricting `unsafe` call syntax to a single call expression, Carbon
could allow `unsafe { ... }` blocks or `unsafe (expr)` subexpressions that
authorize all unsafe operations inside them.

-   **Advantages**: Reduces repetition when a block performs several unsafe
    calls and conversions together.
-   **Disadvantages**:
    -   Violates Carbon's narrow-unsafe principles in
        [`/docs/design/safety/README.md`](/docs/design/safety/README.md#safe-and-unsafe-code)
        by obscuring which specific operations inside a block are unsafe.
    -   Allows newly added unsafe calls in nested expressions or arguments to
        slip into an existing `unsafe` region unnoticed during review.
-   **Decision**: Authorize only the single call expression immediately marked
    by `.unsafe`, `->unsafe`, or primary prefix `unsafe`.

### Prefix-only syntax for all unsafe calls

Instead of post-dot `buf.unsafe UncheckedAt(i)` and `ptr->unsafe UncheckedAt(i)`
for member calls paired with primary prefix `unsafe F(x)`, Carbon could use a
single prefix `unsafe` operator at lower precedence than suffix operators (and
higher precedence than unary pointer, `not`, and type-qualifier operators) for
all calls (`unsafe buf.UncheckedAt(i)`, `unsafe Math.UncheckedHalve(x)`,
`unsafe callbacks[i](x)`, `unsafe GetCallback()(x)`), always authorizing only
the outermost call.

-   **Advantages**:
    -   Uses one uniform prefix call syntax across free calls, namespace calls,
        method calls, pointer calls, subscripted callables, and returned
        callables.
    -   Requires no changes to member-access grammar in
        [`/docs/design/expressions/member_access.md`](/docs/design/expressions/member_access.md).
    -   Leaves post-dot `x.unsafe M()` unused if Carbon ever wants it
        exclusively for the value-address escape hatch sketched in
        [the values design](/docs/design/values.md#escape-hatches-for-value-addresses-in-carbon).
-   **Disadvantages**:
    -   Creates visual ambiguity in call chains: in `unsafe F().G()`, `unsafe`
        sits directly next to `F()` even though it authorizes `.G()` and
        requires `F()` to be safe.
    -   Requires parentheses whenever another method or suffix operation is
        chained onto an unsafe call's result: `(unsafe F()).G()`,
        `unsafe (unsafe F()).G()`, and `(unsafe buf.UncheckedAt(i)).Value()`.
    -   Adds a new precedence level between suffix operators and unary `*`, `&`,
        `const`, `partial`, and `not` in
        [`/docs/design/expressions/README.md`](/docs/design/expressions/README.md#precedence).
-   **Decision**: Use post-dot `.unsafe` / `->unsafe` for member calls paired
    with primary prefix `unsafe` for non-member calls so call chains read
    left-to-right without parentheses or visual ambiguity, tracked in
    [leads issue #8365](https://github.com/carbon-language/carbon-lang/issues/8365).

### Have Call extend UnsafeCall directly instead of a final blanket impl

`Core.Call` could declare `extend final impl as UnsafeCall(... each Arg);` (and
`Core.As` could pursue `// TODO: extend UnsafeAs(Dest);` in
`core/prelude/operators/as.carbon`) instead of connecting them through a `final`
blanket `impl`.

-   **Advantages**: States the subset relationship directly inside `Call`'s and
    `As`'s interface definitions.
-   **Disadvantages**:
    -   Because `UnsafeCall.Op` and `UnsafeAs.Convert` are `unsafe fn` while
        `Call.Op` and `As.Convert` are safe `fn`, copying the extended
        interface's member into `Call` or `As` would either make `Call.Op` and
        `As.Convert` `unsafe` or split the member names.
    -   A `final` blanket `impl` in the interface's defining file keeps
        `Call.Op` and `As.Convert` safe and canonical, gives every `Call` or
        `As` type `UnsafeCall` or `UnsafeAs` automatically with identical
        `.Result`, prevents a `Call` or `As` type from overriding the unsafe
        interface with different behavior, and lets non-`final` implementations
        in other files coexist under proposal
        [#5337](https://github.com/carbon-language/carbon-lang/pull/5337).
-   **Decision**: Connect `Call` to `UnsafeCall` and `As` to `UnsafeAs` with a
    `final` blanket `impl` in each interface's defining file.

### Keep the Core.UnsafeAs conversion method safe

`Core.UnsafeAs`'s conversion method could remain a plain `fn`, relying solely on
the `unsafe` keyword in `x unsafe as T` syntax.

-   **Advantages**: Requires no prelude updates to `Core.UnsafeAs` or numeric
    conversion implementations.
-   **Disadvantages**: Leaves a direct soundness hole in Strict Carbon: any code
    can call `x.(Core.UnsafeAs(T).Convert)()` directly and execute an unsafe
    conversion without writing `unsafe`.
-   **Decision**: Mark `Core.UnsafeAs`'s conversion method `unsafe fn` and
    rewrite non-built-in `x unsafe as T` conversions to an `unsafe`-marked call
    to it.

### Allow reusing unsafe functions without a forwarding declaration

An `impl` of an `unsafe` interface function could allow
`alias F = ExistingUnsafe;` or `let F: auto = ExistingUnsafe;`, or introduce a
new `unsafe alias` form, to reuse an existing `unsafe fn` directly.

-   **Advantages**: Avoids writing a one-line forwarding `unsafe fn` wrapper
    when reusing an existing `unsafe` helper.
-   **Disadvantages**:
    -   Plain `alias` or `let` reuse wires an `unsafe fn` into an interface
        without any `unsafe` marker at the reuse site and can silently expose
        the reused function's stricter safety obligations to interface callers
        who cannot know about them.
    -   Adding a dedicated `unsafe alias` form expands declaration grammar for a
        specific case already handled by a forwarding `unsafe fn`.
-   **Decision**: Disallow non-`fn`-declaration reuse of `unsafe` functions as
    `impl` members; require a forwarding `unsafe fn` whose body calls
    `unsafe ExistingUnsafe(...)`.

### Forbid safe implementations or overrides of unsafe declarations

Implementing an `unsafe` interface function or overriding an `unsafe` virtual
function could require the implementation or override itself to be `unsafe fn`.

-   **Advantages**: Syntactic symmetry between declaration and implementation.
-   **Disadvantages**:
    -   Forces safe implementations -- such as the `final` blanket `impl`s from
        `Call` to `UnsafeCall` and from `As` to `UnsafeAs`, or a concrete class
        whose override requires no unchecked preconditions -- to declare
        themselves `unsafe fn` unnecessarily, making direct concrete calls
        require `unsafe` when the implementation is completely safe.
-   **Decision**: Allow a safe `fn` to implement an `unsafe` interface function
    or override an `unsafe` virtual function while still forbidding an
    `unsafe fn` from implementing or overriding a safe declaration.

### Require an export marker for C++ calls to unsafe Carbon functions

Exporting an `unsafe fn` to C++ could be rejected unless the Carbon declaration
adds an explicit opt-in marker, or C++ callers use a generated wrapper name.

-   **Advantages**: Highlights every unsafe Carbon API reachable from C++ during
    migration audits.
-   **Disadvantages**:
    -   C++ is already outside Carbon's safety boundary and has no `unsafe` call
        syntax; C++ callers can already perform arbitrary unsafe operations
        without markers.
    -   Adding a separate export marker or wrapper name breaks transparent C++
        interoperability and complicates migrating C++ APIs with unchecked
        preconditions into Carbon.
-   **Decision**: Allow C++ to call exported `unsafe` Carbon functions directly
    with normal C++ call syntax while keeping `unsafe` required on every Carbon
    call site.

### Do not encode unsafe in symbol mangling

`extern` and `extern library` declarations could check `unsafe` matching only
when both declarations are visible in the same compilation unit, without
encoding `unsafe` in symbol mangling.

-   **Advantages**: Changing a function between `fn` and `unsafe fn` would not
    change its mangled Carbon symbol name.
-   **Disadvantages**: Under proposal
    [#3980](https://github.com/carbon-language/carbon-lang/pull/3980), an
    independently imported non-owning `extern library` declaration is not
    guaranteed to be checked against its owning declaration at compile time, so
    dropping `unsafe` on an `extern library` declaration would let callers
    invoke an `unsafe fn` safely without a compile-time or link-time error.
-   **Decision**: Encode `unsafe` in symbol mangling for all non-entry-point
    Carbon functions so mismatched `extern` and `extern library` declarations
    fail at link time.
