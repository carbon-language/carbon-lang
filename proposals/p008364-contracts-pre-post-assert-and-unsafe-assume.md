# Contracts: `pre`, `post`, `assert`, and `unsafe assume`

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8364)

<!--
TODO: Merge this PR after the companion unsafe functions PR (#8363), and add
the `#5606` `TODO:` callouts inside `/docs/design/functions.md#unsafe-functions`
before merging.
-->

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
    -   [Design specification](#design-specification)
    -   [Keyword collision measurements](#keyword-collision-measurements)
    -   [Dependencies and implementation status](#dependencies-and-implementation-status)
-   [Future work](#future-work)
    -   [Static verification](#static-verification)
    -   [Contracts on callable constraints](#contracts-on-callable-constraints)
    -   [Other extensions](#other-extensions)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)
    -   [Check preconditions only at direct call sites](#check-preconditions-only-at-direct-call-sites)
    -   [Use contracts in name lookup, impl selection, and deduction](#use-contracts-in-name-lookup-impl-selection-and-deduction)
    -   [Require an explicit conversion for checked preconditions now](#require-an-explicit-conversion-for-checked-preconditions-now)
    -   [Combine override preconditions with or instead of and](#combine-override-preconditions-with-or-instead-of-and)
    -   [Decide compatibility by logical implication](#decide-compatibility-by-logical-implication)
    -   [Provide library functions instead of keywords](#provide-library-functions-instead-of-keywords)
    -   [Select contract behavior with build options](#select-contract-behavior-with-build-options)
    -   [Allow assume without unsafe](#allow-assume-without-unsafe)
    -   [Repeat unsafe on assume clauses or allow assume post on safe functions](#repeat-unsafe-on-assume-clauses-or-allow-assume-post-on-safe-functions)
    -   [Forbid unsafe operations in conditions](#forbid-unsafe-operations-in-conditions)
    -   [Require pure conditions and suspend nested checks](#require-pure-conditions-and-suspend-nested-checks)
    -   [Restrict public conditions to caller-visible names](#restrict-public-conditions-to-caller-visible-names)
    -   [Alternative keyword spellings](#alternative-keyword-spellings)
    -   [Make the new words contextual keywords](#make-the-new-words-contextual-keywords)
    -   [Put preconditions after the return clause](#put-preconditions-after-the-return-clause)
    -   [Put postconditions after a shorthand return expression](#put-postconditions-after-a-shorthand-return-expression)
    -   [Disallow contract clauses on lambdas, positional-parameter functions, and built-ins](#disallow-contract-clauses-on-lambdas-positional-parameter-functions-and-built-ins)
    -   [Check member conditions where they are written](#check-member-conditions-where-they-are-written)
    -   [State clauses only on the first declaration](#state-clauses-only-on-the-first-declaration)
    -   [Allow contract clauses on extern and extern library declarations](#allow-contract-clauses-on-extern-and-extern-library-declarations)
    -   [Bind a name for the result](#bind-a-name-for-the-result)
    -   [Forbid added preconditions on implementations](#forbid-added-preconditions-on-implementations)
    -   [Check inherited clauses only at dispatch boundaries](#check-inherited-clauses-only-at-dispatch-boundaries)
    -   [Refuse a thunk when the interface function has clauses](#refuse-a-thunk-when-the-interface-function-has-clauses)
    -   [Export Carbon virtual functions using the non-virtual interface pattern](#export-carbon-virtual-functions-using-the-non-virtual-interface-pattern)
    -   [Catchable contract failures for in-process testing](#catchable-contract-failures-for-in-process-testing)

<!-- tocstop -->

## Abstract

This proposes a design for runtime contracts, assertions, and assumptions.
Checks come in three forms with this proposal, each one established by the
syntax used, not a build mode:

-   Always checked at runtime.
-   Checked at runtime in debug builds, unchecked and unassumed in other builds.
-   _Unsafe_ assumptions when optimizing, and optionally checked at runtime in
    debug builds.

These checks can form _preconditions_ and _postconditions_ on function
signatures as well as direct statement forms.

Assumptions always cause the operation to require `unsafe`, marking the fact
that they may undermine the safety model. Assumption statements are marked
directly, while assumption pre- and postconditions require declaring the
function itself `unsafe fn` (building on
[#8363](https://github.com/carbon-language/carbon-lang/pull/8363)).

Beyond the direct motivation around providing language integration and support
for assertions, another major motivation is providing a path towards deep formal
verification integration by making contracts, both dynamically enforced ones and
in the future formally verified ones, a core part of the language.

Example:

```carbon
class Buffer {
  // Always-checked postcondition (`return` names the result).
  fn Size(self) -> i64 post (return >= 0);

  fn IsSorted(self) -> bool;

  // Always-checked precondition.
  fn At(self, i: i64)
      pre (0 <= i and i < self.Size())
      -> i32;

  // Assumed precondition; requires `unsafe fn`.
  unsafe fn UncheckedAt(self, i: i64)
      assume pre (0 <= i and i < self.Size())
      -> i32;
  // ...
}

// Debug-only precondition and postcondition.
fn LowerBound(b: Buffer, key: i32)
    debug pre (b.IsSorted())
    -> i64
       debug post (0 <= return and return <= b.Size()) {
  var lo: i64 = 0;
  var hi: i64 = b.Size();
  while (lo < hi) {
    let mid: i64 = lo + (hi - lo) / 2;
    // Always-checked assertion statement.
    assert (0 <= mid and mid < b.Size());
    if (b.unsafe UncheckedAt(mid) < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  // Debug-only assertion statement.
  debug assert (lo == hi);
  return lo;
}

// Always-checked `pre` with assumed `pre` and `post` (`unsafe fn`).
unsafe fn UncheckedLookup(b: Buffer, key: i32)
    pre (b.Size() > 0)
    assume pre (b.IsSorted())
    -> i32
       assume post (return >= b.At(0)) {
  var i: i64 = LowerBound(b, key);
  if (i == b.Size()) { i = b.Size() - 1; }
  // Assumed statement; requires `unsafe`.
  unsafe assume (0 <= i and i < b.Size());
  return b.unsafe UncheckedAt(i);
}
```

## Problem

Carbon has no way for a function to declare what it requires from callers or
what it guarantees when it returns. Today, design examples call an undeclared
`Assert` function, and requirements such as bounds preconditions live only in
comments. Carbon's [safety design](/docs/design/safety/README.md#spatial-safety)
keeps bounds checks enabled in release builds for standard library containers,
but developer-defined APIs cannot declare equivalent checks.

Experience with C++ shows the drawbacks of macros, build options, and unmarked
assumptions:

-   **Hidden checks**: Assertions inside a function body are invisible to
    callers and tools reading the declaration.
-   **Build-option behavior**: Whether a C++ macro checks in production, checks
    only in debug builds, or treats the condition as an unchecked assumption
    depends on macro definitions and build options. C++26 contracts
    ([P2900](https://wg21.link/p2900)) add declaration syntax, but build options
    can still switch the same contract among `ignore`, `observe`, `enforce`, and
    `quick-enforce`.
-   **Unmarked assumptions**: `[[assume]]` and `__builtin_assume` introduce
    undefined behavior without an `unsafe` marker.

Unsafe Carbon APIs have the same gap: their preconditions live only in comments.
Checking contracts only at direct calls also misses calls through generic
algorithms, interfaces, and virtual dispatch, where callers know least about the
callee. Safe checks, debug-only checks, and unsafe assumptions all express the
same kinds of conditions on the same declarations, so handling them with
separate mechanisms splits both syntax and semantics.

Declaration-level contracts are also a foundation for future formal
verification. Attaching preconditions and postconditions directly to function
declarations gives future verification tools machine-checked specifications in
the same language as the code, so they can statically prove invariants, prove
that checked contracts hold to eliminate redundant run-time checks, and verify
that callers satisfy unsafe preconditions instead of trusting comments. Formal
verification itself is left to future work, but establishing declaration syntax
now avoids splitting verification into a separate specification language
disconnected from run-time checks and `unsafe` boundaries.

## Background

-   **Safe and unsafe code**: Carbon's
    [safety design](/docs/design/safety/README.md#safe-and-unsafe-code) requires
    unsafe constructs to be narrow and to include `unsafe` for auditing, without
    `unsafe` blocks. It also defines Strict Carbon and Permissive Carbon
    [safety modes](/docs/design/safety/README.md#safety-modes) for C++
    migration.
-   **Unsafe functions**: The companion proposal,
    [#8363: Unsafe functions](https://github.com/carbon-language/carbon-lang/pull/8363),
    defines `unsafe fn` (unsafe to call without making the body unsafe),
    `unsafe` call expressions, `Core.UnsafeCall` with its `final` blanket
    `impl` from `Core.Call`, `Core.UnsafeAs`, `unsafe` symbol mangling, and
    safe/unsafe rules for interfaces, virtual overrides, and C++ interop.
-   **Memory safety model**: Proposal
    [#8118](https://github.com/carbon-language/carbon-lang/pull/8118) defines
    [Carbon's memory safety model](/docs/design/safety/README.md#carbons-memory-safety-model):
    spatial safety uses run-time checks in release builds, safety effects
    annotate function returns, and compile-time safety annotations are erased
    before lowering.
-   **Build modes**: Carbon defines
    [debug and release builds](/docs/design/safety/README.md#build-modes).
    Release builds keep baseline run-time hardening; debug builds also turn
    detectable undefined behavior into
    [fail-stop](/docs/design/safety/terminology.md#fail-stop) behavior.
-   **Read-only references**: Carbon's
    [`const` design](/docs/design/values.md#const-qualified-types) defines
    `const T` for every type `T`. A `const T` reference expression converts
    automatically to a `T` value expression, taking its address `&x` produces
    `const T*`, and mutation or binding to a non-`const` `ref` parameter is
    rejected.
-   **Destructors**: Under proposal
    [#7362](https://github.com/carbon-language/carbon-lang/pull/7362), object
    destruction is an interface implementation using
    [`Core.Destroy`](/docs/design/values.md#coredestroy), and manual
    implementations are non-trivial. `Core.TrivialDestroy` applies only to the
    default implementation.
-   **Direct use and thunks**: An `impl` function with the same parameter and
    return types and categories as its interface function
    [is used directly](/docs/design/generics/details.md#impl-members-vs-interface-members).
    Otherwise the compiler generates a language-level wrapper called a _thunk_,
    which is an error when wrapping a function with a `var` parameter. An
    `override` follows the
    [same rule](/docs/design/classes.md#signature-differences-in-overrides),
    with `self` typed as the overriding class.
-   **Non-owning external declarations**: Under proposal
    [#3980](https://github.com/carbon-language/carbon-lang/pull/3980),
    non-owning `extern library` declarations match semantically, and independent
    imports of the owning and declaring libraries are not guaranteed to be
    compared.
-   **Other languages**: Eiffel, Ada 2012, and D support preconditions and
    postconditions, combining override preconditions with logical `or` and
    postconditions with logical `and`. C++26 adds `pre`, `post`, and
    `contract_assert`, treats variables declared outside the contract as `const`
    lvalues, defers contracts on virtual functions, and evaluates postconditions
    before parameters are destroyed. Swift separates always-checked
    `precondition` from debug-only `assert`, with `-Ounchecked` turning checks
    into assumptions. Rust separates `assert!`, `debug_assert!`, and unsafe
    [`core::hint::assert_unchecked`](https://doc.rust-lang.org/core/hint/fn.assert_unchecked.html).
-   **Pending Carbon work**: Follow-up proposals will specify callable
    constraints, return-position safety effects, and potentially multiple return
    clauses with distinct return types and effects.

## Proposal

We propose adding always-checked, debug-only, and assumed contracts -- as
statements, preconditions, and postconditions -- building on the companion
proposal,
[#8363: Unsafe functions](https://github.com/carbon-language/carbon-lang/pull/8363).
The complete design and introductory examples are added in
[`/docs/design/contracts.md`](/docs/design/contracts.md#overview).

| Behavior       | Statement            | Precondition     | Postcondition     |
| :------------- | :------------------- | :--------------- | :---------------- |
| Always checked | `assert (c);`        | `pre (c)`        | `post (c)`        |
| Debug only     | `debug assert (c);`  | `debug pre (c)`  | `debug post (c)`  |
| Assumed        | `unsafe assume (c);` | `assume pre (c)` | `assume post (c)` |

Always-checked forms evaluate in every build and fail-stop if false; `debug`
forms evaluate at run time only in debug builds and are never treated as
contract-level assumptions by later code or the optimizer; assumed forms are not
required to run and have undefined behavior if false, allowing later code and
the optimizer to treat them as true.

Key design points:

-   **Source-fixed behavior and uniform checking**: Each form's behavior is
    fixed in source code, every form is type-checked in every build, and checked
    contracts run on every call path (direct calls, function values, interfaces,
    virtual dispatch -- including Carbon calls reaching C++ overrides of Carbon
    virtual functions -- and calls from C++), other than C++-dispatched calls
    directly to a C++ override and calls through a C++
    pointer-to-member-function invoking a Carbon virtual function on a C++
    override.
-   **Assumed clauses build on unsafe functions**: `assume pre` and
    `assume post` require the function or lambda itself to be declared
    `unsafe fn` without repeating `unsafe` on the clause, inheriting call-site
    `unsafe`, `UnsafeCall`, interface, and virtual rules from the companion
    unsafe functions proposal.
-   **No contracts on external declarations**: Functions with contract clauses
    cannot be declared `extern` or redeclared with `extern library`, ensuring
    any visible declaration with clauses is an owning declaration whose visible
    checked and assumed postconditions callers can rely on uniformly.

This pull request makes the following repository changes:

-   Adds [`/docs/design/contracts.md`](/docs/design/contracts.md) with the full
    specification and links it from
    [`/docs/design/README.md`](/docs/design/README.md#safety) and
    [`/docs/design/functions.md`](/docs/design/functions.md#functions-in-other-features).
-   Updates the
    [exceptions](/docs/project/principles/library_apis_only.md#exceptions) and
    [alternatives considered](/docs/project/principles/library_apis_only.md#alternatives-considered)
    sections of the library APIs principle, and the
    [exceptions](/docs/project/principles/information_accumulation.md#exceptions)
    and
    [alternatives considered](/docs/project/principles/information_accumulation.md#alternatives-considered)
    sections of the information accumulation principle.
-   Adds `TODO:` comments to the 11 affected existing design documents under
    proposal [#5606](https://github.com/carbon-language/carbon-lang/pull/5606).

Static verification, contracts on callable constraints, `old(...)` entry values,
and checked arithmetic inside conditions are left to
[future work](#future-work).

## Details

### Design specification

See [`/docs/design/contracts.md`](/docs/design/contracts.md), added in this pull
request, for the full normative specification:

-   [Syntax](/docs/design/contracts.md#syntax): contract statements, `pre`
    before `->` and `post` nested under `->` on named functions, lambdas,
    positional-parameter functions, and built-ins, intentional `post` before
    `=>` placement, requiring `unsafe fn` for `assume` clauses, and global
    reservation of the five new keywords.
-   [Conditions](/docs/design/contracts.md#conditions): `if`-matching `bool`
    conversion, declaration-scope access for private invariants, `return` and
    parameter bindings (including deduced returns), `const` non-entire durable
    references, safety modes, and deferred member-clause checking.
-   [Evaluation and build modes](/docs/design/contracts.md#evaluation-and-build-modes):
    entry and exit order, fail-stop semantics with out-of-process failure
    testing, build-mode behavior, and uniform postcondition reliance.
-   [Callable interfaces and unsafe functions](/docs/design/contracts.md#callable-interfaces-and-unsafe-functions):
    how contracts interact with `Call` and `UnsafeCall` from the companion
    unsafe functions proposal.
-   [Declarations and redeclarations](/docs/design/contracts.md#declarations-and-redeclarations):
    token-for-token owning redeclarations and disallowing contract clauses on
    `extern` and `extern library` declarations.
-   [Interfaces and their implementations](/docs/design/contracts.md#interfaces-and-their-implementations)
    and
    [virtual functions and overrides](/docs/design/contracts.md#virtual-functions-and-overrides):
    clause inheritance, inner-first postconditions, thunks, safe implementations
    and overrides of contracted `unsafe` declarations, and the `UnsafeCall.Op`
    and `UnsafeAs` precondition exemption.
-   [Generics and compile-time evaluation](/docs/design/contracts.md#generics-and-compile-time-evaluation):
    checked generics, templates, and compile-time evaluation of every form in
    constant contexts, `musteval` functions, and compile-time-only built-ins.
-   [C++ interoperability](/docs/design/contracts.md#c-interoperability):
    enforcing Carbon contracts on calls from C++, preserving C++ `override`
    syntax while enforcing introducing virtual clauses on Carbon calls, Carbon
    overrides of C++-introduced virtual functions, synthesized core
    implementations, and exception boundaries.

### Keyword collision measurements

Aside from the C `assert` macro that Carbon's `assert` replaces, every proposed
keyword falls within the collision range of keywords Carbon already reserves
globally. We measured identifier frequency in Clang, LLVM, and a large
production C++ monorepo to evaluate reserving `assert`, `assume`, `debug`,
`pre`, and `post` globally alongside `unsafe`:

| Keyword  | Status   | Clang tokens (files / public headers) | LLVM tokens (files / public headers) | Monorepo headers with decls |
| :------- | :------- | :------------------------------------ | :----------------------------------- | :-------------------------- |
| `assert` | proposed | 15,611 (1,067 / 207)                  | 33,130 (2,800 / 597)                 | ~4 (<0.001%, excl. macro)   |
| `assume` | proposed | 166 (64 / 4)                          | 61 (43 / 2)                          | ~400 (~0.02%)               |
| `debug`  | proposed | 4 (2 / 0)                             | 21 (5 / 3)                           | ~10,000 (~0.4%)             |
| `pre`    | proposed | 8 (1 / 0)                             | 7 (1 / 0)                            | ~130 (~0.006%)              |
| `post`   | proposed | 0 (0 / 0)                             | 0 (0 / 0)                            | ~460 (~0.02%)               |
| `unsafe` | reserved | 0 (0 / 0)                             | 5 (1 / 0)                            | ~28 (<0.002%)               |
| `ref`    | baseline | 40 (12 / 1)                           | 110 (18 / 3)                         | ~47,000 (~2%)               |
| `impl`   | baseline | 61 (23 / 2)                           | 111 (14 / 3)                         | ~17,000 (~0.7%)             |
| `base`   | baseline | 551 (67 / 23)                         | 176 (38 / 12)                        | ~13,000 (~0.6%)             |
| `alias`  | baseline | 63 (10 / 2)                           | 125 (50 / 8)                         | ~10,000 (~0.4%)             |
| `var`    | baseline | 423 (42 / 7)                          | 41 (16 / 2)                          | ~3,400 (~0.15%)             |
| `val`    | baseline | 583 (71 / 25)                         | 318 (55 / 13)                        | ~2,400 (~0.1%)              |
| `match`  | baseline | 216 (59 / 19)                         | 5,595 (202 / 15)                     | ~1,300 (~0.06%)             |
| `fn`     | baseline | 606 (41 / 7)                          | 83 (11 / 3)                          | ~1,200 (~0.05%)             |

Methodology and scope (measured 2026-12-24):

-   **Clang and LLVM**: Identifier tokens counted after stripping comments and
    string literals across `clang/include` and `clang/lib` (about 2,600 files
    and 2 million lines, including 840 public headers under `clang/include`) and
    `llvm/include` and `llvm/lib` (about 6,650 files and 3.6 million lines,
    including about 2,290 public headers under `llvm/include`) from an upstream
    LLVM `main` snapshot. Public header counts cover `include/` only; total file
    counts cover both `include/` and `lib/`. Nearly all `assert` hits are calls
    to the C `assert` macro, which Carbon's `assert` replaces.
-   **Large C++ monorepo**: Count of distinct first-party C++ headers containing
    at least one indexed symbol declaration (function, variable, field,
    parameter, type, or namespace) across roughly 2.3 million headers spanning
    server, infrastructure, and library code. Nearly all `assert` occurrences in
    those headers are likewise the C macro rather than declared symbols.
-   **Carbon codebase**: Zero non-comment identifier collisions across `core/`,
    `examples/`, and the toolchain's `.carbon` file-test suite.

In the monorepo headers, `debug` is the most frequent proposed keyword at
roughly 0.4% of headers -- matching `alias` (~10,000) and lower than `base`
(~13,000), `impl` (~17,000), and `ref` (~47,000), though more common than `var`,
`val`, `match`, and `fn`. `post` (~460) and `assume` (~400) are roughly 3x rarer
than `fn` and `match`, `pre` (~130) is nearly 10x rarer, and `unsafe` (~28) is
over 40x rarer. In Clang and LLVM, `assume` appears in more source files than
`fn` (64 versus 41 in Clang; 43 versus 11 in LLVM) but in fewer public headers
than `fn` in both trees (4 versus 7 in Clang; 2 versus 3 in LLVM). Global
reservation therefore stays within the migration impact of existing Carbon
keywords while avoiding contextual-keyword complexity.

### Dependencies and implementation status

None of this proposal is implemented in the upstream toolchain yet. An early
prototype informed this design, covering redeclaration matching, direct
inheritance, generated reuse and signature-mismatch thunks, and compile-time
evaluation.

Sweeping existing undeclared `Assert` calls across `/docs/design/` is deferred
to a follow-up tracking issue; compile-time `StaticAssert` is out of scope.

Several upstream pieces gate parts of the full implementation:

-   **Unsafe functions**: This pull request merges after the companion proposal,
    [#8363: Unsafe functions](https://github.com/carbon-language/carbon-lang/pull/8363),
    whose implementation of `unsafe fn`, `unsafe` call expressions,
    `Core.UnsafeCall`, `Core.UnsafeAs`, and interface and virtual `unsafe` rules
    gates `assume pre` and `assume post`. Once `#8363` lands in
    `/docs/design/functions.md`, this pull request must also add `#5606` `TODO:`
    callouts inside `/docs/design/functions.md#unsafe-functions` noting the
    contract-specific restrictions on `extern` declarations, safe
    implementations of contracted `unsafe` interface functions, safe overrides
    of `unsafe` virtual functions carrying `assume post`, and the directly-used
    `Core.UnsafeCall.Op` and `Core.UnsafeAs` `assume pre` exemption, and update
    the placeholder links in `/docs/design/contracts.md` to point to
    `/docs/design/functions.md#unsafe-functions` and its subsections.
-   **Cross-file clause import and matching**: Imported declarations do not yet
    compare redeclared clauses token for token across API and implementation
    files, nor import clause bodies across files. Exporting and importing
    contract clauses is required for cross-file redeclaration matching,
    cross-file clause inheritance, compile-time evaluation of imported
    functions, and letting callers treat postconditions as true.
-   **Const-reference indexing and pointer equality**: Subscripting a `const`
    durable reference on types implementing `IndexWith`, such as arrays and
    `Vector`, requires updating
    [the indexing design](/docs/design/expressions/indexing.md) and array
    indexing in the toolchain so `const` durable references do not fail on
    `IndexWith.Ref`. Pointer identity checks such as `&return == &a` and
    `return == &global_default` require pointer `EqWith` in `Core` for both
    matching and mixed `T*` / `const T*` pointers, which is not yet implemented.
-   **Positional parameters**: Positional parameters are not yet implemented in
    the toolchain, gating contract clauses on positional-parameter functions.

## Future work

> **Note:** Nothing in this section is proposed. It records tentative directions
> so this proposal can be evaluated against them. All syntax here is
> illustrative.

### Static verification

Each proposed form maps directly to a future proof tool:

-   An always-checked or `debug` condition is a proof obligation; once proved
    for a call site or path, an always-checked condition's run-time check may be
    eliminated on that path when it has no side effects and terminates.
-   An `assume pre` clause is a proof obligation at each call site, allowing a
    tool to verify the caller's `unsafe` assumption without removing the
    required `unsafe` marker.
-   An `assume post` clause or `unsafe assume` statement is accepted without
    proof and reported as an assumption.

We expect verification to add erased, verifier-only forms that never change
compiled code, matching how memory-safety annotations erase before lowering,
plus a marker for claims not yet proved:

```carbon
// Tentative. Never evaluated; exists only to be proved.
fn BinarySearch(s: Slice(i32), key: i32)
    verify pre (IsSorted(s))
    -> i64
       post (0 <= return and return <= s.Size());

// Tentative. Checked at run time; verifier does not require a proof yet.
fn Legacy(x: i32)
    unproven pre (x > 0)
    -> i32;
```

This proposal avoids two conflicts with a future verifier: outside durable
references are `const` inside conditions, and program validity never depends on
proofs, so adding a verifier cannot change whether existing code compiles or
what it means. A verifier will also need side-effect-free function annotations,
class and loop invariants, and specifications of which memory a function may
modify, none of which this proposal adds.

### Contracts on callable constraints

Once callable constraints can state clauses, converting a callable to a
constraint with a different contract will need rules. The expected direction is:

-   **Compatible contracts convert implicitly**: A callable may be used
    implicitly where the constraint requires at least as much from callers
    (stronger preconditions) and guarantees no more to callers (weaker
    postconditions).
-   **Adding checked preconditions requires an explicit conversion**: Using a
    callable with a checked precondition where a contract-carrying constraint
    omits it is safe because the precondition still runs, but callers against
    that constraint can no longer rule out a fail-stop; an explicit conversion
    makes that added fail-stop risk visible.
-   **Unchecked assumptions remain unsafe**: Passing a callable with
    `assume pre` or `assume post` where the constraint does not enforce that
    precondition or relies on that postcondition requires `unsafe`, matching
    this proposal's rule that `assume` clauses require `unsafe fn`.

The explicit rule would apply only to constraints that state clauses, so
clause-free constraints keep this proposal's behavior permanently; see
[the alternative](#require-an-explicit-conversion-for-checked-preconditions-now).
Compatibility would use redeclaration matching rather than a prover; a verifier
could note when an explicit conversion is unnecessary without making it
optional. Who evaluates a constraint's own precondition is left to that
follow-up proposal. Letting a higher-order function forward a callback's
contract to its own callers belongs together with memory-safety effects for
higher-order functions.

### Other extensions

-   **Multiple return clauses and safety effects**: Proposal
    [#8118](https://github.com/carbon-language/carbon-lang/pull/8118) places
    safety effects on a function's return without finalizing their syntax, and
    future work may allow multiple return clauses with distinct return types and
    effects. Attaching `post` to the return clause lets each return clause carry
    its own postconditions; the follow-up syntax proposal will settle ordering
    between return-clause safety effects and `post` clauses, as well as how
    effects that release locks or invalidate places interact with `post`.
-   **Checked arithmetic in conditions**: Overflow in a condition such as
    `x + 1 > x` currently follows build rules and can defeat the check in builds
    that do not check overflow; a follow-up may enforce overflow checks on
    built-in operations directly inside conditions.
-   **Values on entry**: An `old(e)` expression lets postconditions compare
    return state with entry state, including `ref` parameters, raising copy and
    capture questions left to a follow-up.
-   **Failure reporting**: Optional failure messages and configurable diagnostic
    reporting before fail-stop can build on the required parentheses without
    changing clause syntax.

## Rationale

Ordered by
[Carbon's language goal priorities](/docs/project/goals.md#language-goals-and-priorities):

-   [Performance-critical software](/docs/project/goals.md#performance-critical-software):
    The safety design
    [cites evidence](/docs/design/safety/README.md#build-modes) that always-on
    bounds checks have low overhead. `debug` handles costlier checks,
    `unsafe assume` and `assume` clauses give developers an explicit `unsafe`
    way to provide optimizer facts without requiring a run-time check, and
    callers across direct, interface, and virtual calls can rely uniformly on
    visible checked and assumed postconditions.
-   [Software and language evolution](/docs/project/goals.md#software-and-language-evolution):
    Keeping contract conditions out of lookup, `impl` selection, and deduction
    lets developers promote a body `assert` into a `pre` clause on non-`extern`
    functions without breaking direct or higher-order callers; only owning
    forward declarations must be updated. Preserving normal C++ `virtual` and
    `override` syntax means adding clauses to a Carbon virtual function never
    breaks existing C++ subclasses. Required parentheses leave room for future
    failure messages, and attaching `post` to `->` leaves room for multiple
    return clauses.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    Contracts appear in the declaration and state directly whether they are
    always checked, debug-only, or assumed rather than hiding that choice in
    build options, matching Carbon's
    [low context-sensitivity principle](/docs/project/principles/low_context_sensitivity.md).
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms):
    Always-checked contracts extend release-mode fail-stop checks to
    developer-defined invariants, complementing recoverable error values under
    Carbon's
    [error handling principle](/docs/project/principles/error_handling.md).
    Requiring `unsafe fn` for `assume` clauses keeps unchecked assumptions
    auditable, `debug` contracts check expensive invariants in tests, and
    declaration-level contracts give future formal verification tools
    specifications attached directly to APIs.
-   [Fast and scalable development](/docs/project/goals.md#fast-and-scalable-development):
    Keeping contract conditions out of lookup, `impl` selection, and deduction
    avoids theorem proving during type checking and preserves modular
    compilation.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    The three forms map directly to always-on checks, debug checks, and
    assumptions for migrated code, and C++ subclasses keep normal `override`
    syntax. Real migration friction remains. C++ `assert` or `DCHECK` macros
    using `#ifndef NDEBUG` helpers fail always-on type checking, and C++23
    `[[assume]]` is guaranteed unevaluated while Carbon's assumed forms may
    evaluate in debug builds. C++26 P2900 clauses also omit a check mode from
    source code and allow `observe` mode, so migrated code must choose `pre` or
    `debug pre`.

Known costs and tradeoffs:

-   Generic code cannot yet inspect or rely on a callable's contract until a
    future generalized call interface adds
    [callable constraints](#contracts-on-callable-constraints).
-   Five new global keywords require `r#` escaping for colliding C++ identifiers
    such as `debug`, appearing in roughly 0.4% of headers in the large-monorepo
    sample; see
    [keyword collision measurements](#keyword-collision-measurements). Keyword
    statements also add an exception to the
    [library APIs principle](/docs/project/principles/library_apis_only.md#exceptions),
    and deferred member-clause checking adds an exception to the
    [information accumulation principle](/docs/project/principles/information_accumulation.md#exceptions).
-   Disallowing contract clauses on `extern` and `extern library` declarations
    means functions with contracts cannot be forward-declared across libraries
    to break dependency cycles and must be imported from their owning library.
-   Enforcing introducing virtual clauses on Carbon calls to C++ overrides
    requires an internal virtual-dispatch entry point on Carbon overrides or
    equivalent lowering to avoid double-checking. C++-dispatched calls directly
    to a C++ override and calls through a C++ pointer-to-member-function
    invoking a Carbon virtual function on a C++ override bypass Carbon contract
    checks.
-   Adding a non-constant clause, even `debug`, to an `eval` function breaks
    compile-time callers. Adding a clause to an interface can also turn an
    existing non-`fn` reuse (such as `alias` or `let`) of a `var`-parameter
    function into an error until replaced by a forwarding function.
-   Repeating clauses token for token adds boilerplate when editing signatures
    across API and implementation files.
-   An implementation's added checked precondition can fail-stop callers through
    an interface that omits it.
-   A function with a postcondition evaluated in the current build cannot use
    implicit tail-call optimization.
-   Side effects in a `debug` condition, or in an assumed condition that a debug
    build chooses to evaluate, make debug and release builds behave differently.
-   An optimizer can rely on an assumed condition without evaluating it only
    when it can establish that it terminates and has no side effects --
    typically built-in operations or inlined pure helpers. Calls it cannot see
    through may yield no optimization.
-   Because failures fail-stop and cannot be caught in-process, testing that a
    contract fires requires out-of-process death tests in test frameworks.

## Alternatives considered

### Check preconditions only at direct call sites

The compiler could require precondition checks only at direct call sites,
skipping them across indirect calls, interfaces, virtual dispatch, or calls from
C++.

-   **Advantages**:
    -   Failures point directly at the call site.
    -   Callers can eliminate redundant checks using caller-local facts without
        inlining the callee.
-   **Disadvantages**:
    -   Checks disappear across function values, interfaces, virtual dispatch,
        and calls from C++ unless every callable type encodes contracts or
        exposes a second entry point.
-   **Decision**: Require checked contracts to run on every call path. Compilers
    remain free to emit checks in the callee, hoist or inline them at direct
    call sites, or split entry points, and debug diagnostics with stack traces
    still report caller locations.

### Use contracts in name lookup, impl selection, and deduction

Contract clauses could participate directly in name lookup, `impl` selection, or
type deduction today, rather than waiting for callable constraints.

-   **Advantages**: Generic code could observe and rely on a callable's contract
    immediately without waiting for callable constraints.
-   **Disadvantages**: Type identity and `impl` selection would depend on
    comparing arbitrary expressions or proving logical implication, coupling
    type checking to verification.
-   **Decision**: Keep contract conditions out of name lookup, `impl` selection,
    and deduction, and defer contract-carrying constraints to a future
    generalized call interface.

### Require an explicit conversion for checked preconditions now

A function with a checked `pre` could be excluded from `Call` unless the caller
explicitly adapted or converted it.

-   **Advantages**:
    -   Highlights hidden fail-stop points at higher-order call sites.
    -   Matches the future rule for contract-carrying constraints.
-   **Disadvantages**:
    -   Has no run-time effect when contracts are already checked on every call
        path.
    -   Promoting a body `assert` to `pre` would break every higher-order
        caller, encouraging developers to keep checks hidden in bodies.
    -   Breaks the rule that indirect calls match direct calls, which we
        otherwise break only for `unsafe` functions to prevent undefined
        behavior.
-   **Decision**: Allow checked preconditions in `Call` while constraints cannot
    state clauses.

### Combine override preconditions with or instead of and

Following Eiffel (`require else`), D (`in`), and Ada 2012 (`Pre'Class`), an
override's or implementation's precondition could be combined with inherited
preconditions using logical `or` rather than logical `and`, allowing overrides
to accept a wider set of inputs while keeping checks computable without a
prover.

-   **Advantages**: Matches behavioral subtyping directly: an override can
    accept more inputs than the base class or interface without violating
    callers written against the base or interface type.
-   **Disadvantages**:
    -   Widening a precondition on one override is invisible to callers working
        through the base or interface type and can silently mask caller bugs
        when the dynamic type happens to be that override.
    -   Complicates reasoning about inherited postconditions that assume the
        base precondition held.
    -   Breaks the equivalence between an override's `pre` and an `assert` at
        body entry.
-   **Decision**: Combine inherited and own preconditions with `and` so base and
    interface preconditions always hold on entry, matching an explicit `assert`
    at body entry.

### Decide compatibility by logical implication

An overriding or implementing function could be allowed to replace an inherited
contract with any logically weaker precondition or stronger postcondition
verified by the compiler.

-   **Advantages**: Lets overrides restate a more concise equivalent or weaker
    contract instead of repeating inherited checks.
-   **Disadvantages**: Logical implication is undecidable in general, and even a
    decidable solver subset ties program validity to solver completeness across
    compiler versions.
-   **Decision**: Implementations inherit clauses instead; a future verifier can
    prove redundant checks away without changing whether the program compiles.

### Provide library functions instead of keywords

`assert`, `debug assert`, and `unsafe assume` could be declared as library
functions in `Core` rather than built-in statements, possibly aliased by
keywords under the
[library APIs principle](/docs/project/principles/library_apis_only.md).

-   **Advantages**: Adds fewer core language statements and keeps APIs in
    `Core`.
-   **Disadvantages**:
    -   Carbon evaluates function call arguments eagerly, so an ordinary library
        call cannot skip evaluating `debug assert` arguments in release builds
        or leave `unsafe assume` conditions unevaluated without lazy parameter
        syntax.
    -   Library calls cannot apply the `const`-reference rule to their argument
        expressions.
    -   Splitting statement forms from `pre` and `post` declaration keywords
        creates two different mechanisms for one feature.
-   **Decision**: Use keywords for all contract forms and record an exception in
    the
    [library APIs principle](/docs/project/principles/library_apis_only.md#exceptions).

### Select contract behavior with build options

A single syntax could describe all contracts, with build options choosing their
run-time behavior: either among safe modes such as C++26 P2900's `ignore`,
`observe`, `enforce`, and `quick-enforce`, or with an additional unchecked
assumption mode such as Swift's `-Ounchecked`.

-   **Advantages**:
    -   Gives developers one contract syntax and global cost tuning without
        editing source files.
    -   Under P2900's safe model, `observe` mode supports incremental production
        rollout by logging violations before enforcing them, and lets
        application builders, rather than library authors, choose between
        crashing and logging violations.
-   **Disadvantages**:
    -   Readers can no longer tell from the code what a contract does without
        inspecting build options.
    -   Continuing after a violation in `observe` or `ignore` mode undermines
        fail-stop safety guarantees and stops callers and the optimizer from
        treating checked conditions as true.
    -   An assumption mode like `-Ounchecked` silently turns checks not marked
        `unsafe` into undefined behavior. Even the safety design's unsupported
        benchmark switch for release hardening cannot turn off checked contracts
        without breaking code that treats them as true.
-   **Decision**: Write whether a contract is always checked, debug-only, or
    assumed directly in source code. Among checked forms, only `debug` forms are
    skipped in release builds, and they are never assumed.

### Allow assume without unsafe

Assumptions could be written `assume (c);` as a statement, or `assume pre (c)`
and `assume post (c)` on safe functions, without any `unsafe` marker.

-   **Advantages**: Shorter syntax at each use site.
-   **Disadvantages**: Violates Carbon's
    [safety design](/docs/design/safety/README.md#safe-and-unsafe-code) by
    introducing undefined behavior with no `unsafe` marker for auditing.
-   **Decision**: Require `unsafe assume (c);` on statements, and require the
    function or lambda itself to be declared `unsafe fn` whenever it has
    `assume pre` or `assume post`.

### Repeat unsafe on assume clauses or allow assume post on safe functions

Assumed clauses could repeat `unsafe` (`unsafe assume pre (c)` and
`unsafe assume post (c)`), and `unsafe assume post` could be permitted on
safe-to-call functions.

-   **Advantages**:
    -   Keeps `unsafe` next to every assumed clause.
    -   Lets a safe function advertise an unchecked postcondition without making
        callers mark calls `unsafe`.
-   **Disadvantages**:
    -   Repeats `unsafe` on an already `unsafe fn`.
    -   Requires peeking one token past `unsafe` after `-> ReturnType` to
        distinguish `-> T unsafe as type` from `-> T unsafe assume post`.
    -   Allows an unchecked assumption to leak into a safe function's public
        contract instead of staying confined to an auditable `unsafe fn` or an
        internal `unsafe assume (c);` statement in the body.
-   **Decision**: Require `unsafe fn` on the function itself for both
    `assume pre` and `assume post`, and omit `unsafe` on the clause.

### Forbid unsafe operations in conditions

Contract conditions could ban all unsafe operations regardless of safety mode,
preventing `unsafe as` or unsafe calls inside any clause or assertion.

-   **Advantages**: Guarantees that evaluating a contract condition in debug
    builds or compile-time evaluation cannot execute an inline unsafe operation
    or introduce undefined behavior that fires only in debug builds.
-   **Disadvantages**:
    -   Conflicts with Permissive Carbon, where migrated C++ assertions
        frequently dereference pointers or call imported C++ functions without
        `unsafe` keywords.
    -   Adds little protection over Carbon's normal safety modes, because a
        condition can still call a safe helper whose body contains `unsafe`,
        hiding the `unsafe` marker behind a wrapper function.
-   **Decision**: Let conditions follow the enclosing declaration's or block's
    safety mode, forbidding only nested `unsafe assume` statements and `assume`
    clauses inside conditions.

### Require pure conditions and suspend nested checks

Conditions could be required to be side-effect-free, and, as in Eiffel,
evaluating a condition could dynamically suspend further contract checks to
prevent infinite recursion.

-   **Advantages**: Guarantees conditions cannot mutate program state or diverge
    between debug and release builds, and prevents mutually recursive accessors
    from recursing infinitely.
-   **Disadvantages**: Carbon has no purity system yet, so blocking contracts on
    purity delays the feature indefinitely. Suspending checks dynamically adds
    hidden thread-local state and branch overhead on every checked call.
-   **Decision**: Treat outside durable references as `const` inside conditions
    and avoid dynamic check suspension; revisit purity annotations with
    [static verification](#static-verification).

### Restrict public conditions to caller-visible names

Public function declarations could be restricted so their `pre` and `post`
conditions may name only entities visible to callers, forbidding private member
access inside a class's API file.

-   **Advantages**: Every caller reading the public declaration can interpret
    and replicate every condition expression using only the public API.
-   **Disadvantages**:
    -   Prevents a class from stating internal invariants -- such as buffer
        capacity fields or private state checks -- on its public methods without
        exposing those fields or adding redundant public accessors.
    -   Treats the condition expression itself as part of the caller-visible
        signature even though, on named-parameter functions, only `assume`
        clauses affect call-site type checking.
-   **Decision**: Evaluate conditions in the declaration's access scope so
    public declarations can check private invariants directly.

### Alternative keyword spellings

We considered three spelling variations for the contract keywords:

-   **Spell always-checked `assert` differently**: Because C and C++ `assert` is
    disabled when `NDEBUG` is defined, Carbon could reserve `assert` for
    debug-only checks (like Swift) and use a longer name such as `precondition`,
    `check`, or C++26's `contract_assert` for always-on checks. That avoids
    surprising C and C++ developers who expect `assert` to disappear in release
    builds, but it makes the safer default longer to write than the debug-only
    variant and breaks the uniform pattern across `assert` / `debug assert`,
    `pre` / `debug pre`, and `post` / `debug post`. Rust already establishes
    `assert!` as always-on and `debug_assert!` as debug-only.
-   **Spell the clauses `requires` and `ensures`**: Dafny and Verus use
    `requires` and `ensures`, and earlier C++20 drafts used `expects` and
    `ensures`, which are familiar to developers coming from verification tools.
    However, `require` is already a keyword in Carbon interfaces and named
    constraints, and C++ `requires` introduces compile-time generic constraints
    rather than run-time preconditions.
-   **Spell assumed forms without `assume`**: Writing `unsafe pre (c)`,
    `unsafe post (c)`, and `unsafe assert (c)` saves one keyword, but makes
    `unsafe` flip a check into an assumption instead of only marking an unsafe
    construct, makes `unsafe assert` look like a check rather than undefined
    behavior, and prevents omitting `unsafe` on clauses of an already
    `unsafe fn`.

We keep `assert`, `pre`, `post`, `debug`, and `assume` so the safe default is
concise, `pre` and `post` match C++26 without colliding with `require`, and
`assume` states unchecked assumptions directly.

### Make the new words contextual keywords

`assert`, `assume`, `debug`, `pre`, and `post` could be recognized only in
contract positions instead of being reserved globally.

-   **Advantages**: Avoids `r#` raw-identifier escaping for C++ names such as
    `debug`, `pre`, and `post` (for example, `Cpp.http.r#post`) and avoids
    renaming locals, fields, and methods in migrated C++ code. C++26 P2900 made
    `pre` and `post` contextual for this exact reason, reserving only
    `contract_assert` globally.
-   **Disadvantages**: Carbon avoids contextual keywords globally under its
    [low context-sensitivity principle](/docs/project/principles/low_context_sensitivity.md)
    to keep single-pass parsing and tooling predictable, and `assert (` at
    statement start would also be ambiguous with a call expression.
-   **Decision**: Reserve all five words globally. As shown in the
    [keyword collision measurements](#keyword-collision-measurements), aside
    from the C `assert` macro Carbon replaces, every proposed keyword stays
    within the collision range of existing global Carbon keywords: `debug`
    matches `alias` at roughly 0.4% of headers, and `pre`, `post`, and `assume`
    are each 0.02% or less.

### Put preconditions after the return clause

Both preconditions and postconditions could appear after `-> ReturnType`,
keeping the parameter list and return clause visually adjacent.

-   **Advantages**: Keeps `fn Name(params) -> ReturnType` uninterrupted and
    groups all contract clauses together in one trailing block.
-   **Disadvantages**: Conflicts with modeling postconditions as effects
    attached to a return clause, especially if Carbon later supports multiple
    return clauses with distinct return types, effects, and postconditions while
    preconditions still apply once on entry.
-   **Decision**: Put preconditions before `-> ReturnType` and nest
    postconditions under `-> ReturnType`.

### Put postconditions after a shorthand return expression

On shorthand `=>` definitions such as `fn Double(x: i32) => x * 2;`,
postconditions could appear after the return expression to mirror
`-> T post (...)`.

-   **Advantages**: Places `post` after the return specification uniformly for
    both `->` and `=>`.
-   **Disadvantages**:
    -   A `=>` expression can be an arbitrary expression, including nested
        lambdas or `if` expressions, so placing `post (...)` afterward would
        require extra delimiters to separate the postcondition from the return
        expression, especially inside larger expressions.
    -   Unlike `->`, shorthand `=>` always has a single return expression and
        cannot carry multiple return clauses.
-   **Decision**: Intentionally place `post` before `=>` _expression_ on
    shorthand definitions.

### Disallow contract clauses on lambdas, positional-parameter functions, and built-ins

Contract clauses could be restricted to ordinary named functions with explicit
parameter lists, rejecting them on lambdas, positional-parameter functions, and
built-in `= "builtin.name"` declarations.

-   **Advantages**: Smaller initial parser and checker surface, and built-in
    declarations would not need to emit wrapper checks around intrinsic
    operations.
-   **Disadvantages**:
    -   Breaks Carbon's uniformity between named functions and lambdas, which
        share parameter, capture, and return syntax in the
        [functions design](/docs/design/functions.md#syntax).
    -   Prevents stating declaration-level contracts on callbacks, `=>`
        functions, and `Core` built-in operations (such as division or pointer
        operations), forcing extra wrapper functions around built-ins.
    -   Adds arbitrary restrictions despite unambiguous keyword syntax.
-   **Decision**: Allow contract clauses uniformly on named functions, lambdas,
    positional-parameter functions, and built-in declarations.

### Check member conditions where they are written

Contract clauses on member functions could follow strict top-down
[information accumulation](/docs/project/principles/information_accumulation.md)
and resolve names at the point of declaration instead of at the end of the
enclosing class, interface, or `impl`.

-   **Advantages**: Keeps one lookup rule across the entire member declaration
    and requires no new exception to the information accumulation principle.
-   **Disadvantages**: Prevents member clauses from reading fields or calling
    helper methods declared later in the class, forcing awkward declaration
    orderings and breaking parity with inline member bodies and C++26 contracts.
-   **Decision**: Defer type checking of member contract clauses to the end of
    the outermost enclosing class, interface, or `impl`, in declaration order
    alongside inline bodies, and record the exception in the
    [information accumulation principle](/docs/project/principles/information_accumulation.md#exceptions).

### State clauses only on the first declaration

Forward declarations could state contract clauses once, with definitions and
later redeclarations omitting them.

-   **Advantages**: Less repetition between API and implementation files.
-   **Disadvantages**: Hides contracts when reading the function definition and
    diverges from Carbon's token-for-token
    [redeclaration rule](/docs/design/functions.md#redeclaration-matching).
-   **Decision**: Repeat clauses on every owning declaration so both
    declarations and definitions are self-contained.

### Allow contract clauses on extern and extern library declarations

Owning `extern` declarations and non-owning `extern library` declarations could
repeat `pre` and `post` clauses and match them semantically across libraries.

-   **Advantages**: Lets libraries forward-declare contracted functions from
    another library without importing that library's API file, preserving
    dependency-cycle workarounds.
-   **Disadvantages**:
    -   Under proposal
        [#3980](https://github.com/carbon-language/carbon-lang/pull/3980),
        Carbon does not guarantee comparing an `extern library` declaration
        against its owning declaration when both libraries are imported
        independently, so an unchecked non-owning declaration could misstate a
        postcondition or omit an `assume` clause.
    -   Requires specifying and implementing cross-library structural expression
        matching for arbitrary conditions, including template-dependent ones,
        and still fails whenever a condition names private invariants.
-   **Decision**: Disallow contract clauses on both `extern` and
    `extern library` declarations so callers import the owning library (while
    contract-free `extern unsafe fn` declarations remain governed by the
    companion unsafe functions proposal).

### Bind a name for the result

Postconditions could introduce an explicit result binding, such as
`post (r: r >= 0)`, instead of reusing `return`.

-   **Advantages**:
    -   Matches C++26 and D and avoids giving the `return` keyword an expression
        meaning.
    -   Allows a nested lambda inside a postcondition to capture the result
        directly by name without a function field.
    -   Supports destructuring tuple or struct return values.
-   **Disadvantages**: Adds binding syntax to a construct that otherwise
    introduces no names, and forces developers to invent a throwaway name on
    every postcondition even for common scalar checks like `return >= 0`.
-   **Decision**: Use `return`, keeping common postconditions concise and
    name-free, similar to Eiffel's `Result` and Ada's `F'Result`.

### Forbid added preconditions on implementations

Interface implementations and virtual overrides could be forbidden from adding
their own `pre` or `debug pre` clauses.

-   **Advantages**: Interface and base-class callers can never fail-stop on a
    precondition absent from the interface or base declaration.
-   **Disadvantages**:
    -   Any implementation can bypass the restriction by writing an `assert` at
        the top of its body, pushing real requirements out of declarations.
    -   Blocks domain-specific preconditions on generic interfaces such as
        indexing where valid inputs depend on the implementing type.
-   **Decision**: Allow added always-checked and `debug` preconditions on
    implementations and overrides while forbidding added `assume pre` outside
    directly-used `Core.UnsafeCall.Op` and `Core.UnsafeAs` conversion
    implementations.

### Check inherited clauses only at dispatch boundaries

Inherited interface or virtual clauses could always be checked in a generated
thunk at the dispatch boundary rather than inherited by directly-used
implementations and overrides.

-   **Advantages**: One uniform thunk rule tied strictly to the interface or
    base signature.
-   **Disadvantages**: Forces thunks even when signatures match, which is
    disallowed around `var` parameters, and drops interface checks on direct
    concrete calls to the implementing method.
-   **Decision**: Have directly-used implementations and overrides inherit the
    clauses so they are checked on both direct concrete calls and dispatched
    calls, and use a thunk when signatures differ, a safe function is reused for
    a contracted interface function, or a safe function implements a contracted
    `unsafe` interface function.

### Refuse a thunk when the interface function has clauses

Instead of generating a thunk that evaluates interface clauses when signatures
differ, a safe function is reused for a contracted interface function, or a safe
function implements a contracted `unsafe` interface function, the compiler could
reject those implementations.

-   **Advantages**: Inherited clauses would always live in the implementing
    function, with no thunk-only semantics.
-   **Disadvantages**: Every implementation of a contracted interface would have
    to match the interface signature verbatim and could never reuse an existing
    safe function without a forwarding `fn` declaration (such as with `alias` or
    `let`).
-   **Decision**: Evaluate interface clauses in the thunk when one is needed,
    extending Carbon's existing thunk model.

### Export Carbon virtual functions using the non-virtual interface pattern

To enforce Carbon virtual contracts even on C++-to-C++ calls that directly
invoke a C++ override, Carbon could export a `virtual fn` using C++'s
Non-Virtual Interface (NVI) pattern, exporting a non-virtual C++ entry point
that checks contracts and calls a separate C++ virtual hook.

-   **Advantages**: Enforces Carbon's introducing virtual contracts on both
    Carbon callers and C++-to-C++ callers of C++ overrides.
-   **Disadvantages**:
    -   Breaks standard C++ `override` syntax: C++ subclasses could no longer
        override the public method name, and adding a contract clause to an
        existing Carbon `virtual fn` would break every existing C++ subclass.
    -   Diverges from Carbon's C++ virtual export model.
-   **Decision**: Preserve standard C++ `virtual` and `override` syntax, enforce
    introducing virtual clauses on every Carbon call to a virtual function
    introduced by a Carbon `virtual` or `abstract` declaration -- allowing
    uniform Carbon caller reliance on postconditions -- and document that
    C++-dispatched calls directly invoking a C++ override and calls through C++
    pointers-to-member-functions invoking a Carbon virtual function on a C++
    override use standard C++ dispatch.

### Catchable contract failures for in-process testing

Contract failures could throw an error, invoke a configurable violation handler,
or unwind to a test harness so unit tests can assert that a precondition fires
in-process.

-   **Advantages**: Lets tests check contract violations in-process with faster
    execution and simpler test-framework setup than spawning subprocesses.
-   **Disadvantages**:
    -   Violates Carbon's fail-stop safety model and value-based error handling,
        leaving program state corrupted if execution resumes after a violated
        invariant.
    -   Forces every checked contract to maintain an unwinding or handler path
        in release builds, hurting code size and performance.
-   **Decision**: Keep contract failures strictly fail-stop and test that
    contracts fire out-of-process, such as with death tests in a separate
    process, using test-framework support.
