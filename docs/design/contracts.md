# Contracts

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!--
TODO: Once the companion unsafe functions PR (#8363) lands, replace the nine
prose `pull/8363` links in this document with `/docs/design/functions.md`
sub-anchors (`#unsafe-functions`, `#calling-unsafe-functions`,
`#indirect-calls-and-the-unsafe-call-interface`,
`#redeclarations-and-external-declarations`,
`#interfaces-virtual-functions-and-unsafe-conversions`, and
`#c-interoperability`).
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Syntax](#syntax)
    -   [Statements](#statements)
    -   [Function and lambda clauses](#function-and-lambda-clauses)
    -   [Keywords](#keywords)
-   [Conditions](#conditions)
    -   [Results and parameter bindings in postconditions](#results-and-parameter-bindings-in-postconditions)
    -   [Read-only references and safety modes](#read-only-references-and-safety-modes)
    -   [Lifetimes, checking order, and recursion](#lifetimes-checking-order-and-recursion)
-   [Evaluation and build modes](#evaluation-and-build-modes)
    -   [Evaluation order and failure behavior](#evaluation-order-and-failure-behavior)
    -   [Build modes](#build-modes)
    -   [When conditions are treated as true](#when-conditions-are-treated-as-true)
-   [Callable interfaces and unsafe functions](#callable-interfaces-and-unsafe-functions)
-   [Declarations and redeclarations](#declarations-and-redeclarations)
-   [Interfaces and their implementations](#interfaces-and-their-implementations)
-   [Virtual functions and overrides](#virtual-functions-and-overrides)
-   [Generics and compile-time evaluation](#generics-and-compile-time-evaluation)
-   [C++ interoperability](#c-interoperability)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

Carbon provides preconditions, postconditions, and assertion statements in three
forms:

| Behavior       | Statement            | Precondition     | Postcondition     |
| :------------- | :------------------- | :--------------- | :---------------- |
| Always checked | `assert (c);`        | `pre (c)`        | `post (c)`        |
| Debug only     | `debug assert (c);`  | `debug pre (c)`  | `debug post (c)`  |
| Assumed        | `unsafe assume (c);` | `assume pre (c)` | `assume post (c)` |

-   **Always checked**: `assert`, `pre`, and `post` evaluate in every build. A
    false condition [fail-stops](/docs/design/safety/terminology.md#fail-stop)
    the program.
-   **Debug only**: `debug assert`, `debug pre`, and `debug post` evaluate at
    run time only in debug builds. Later code and the optimizer never treat them
    as a contract-level assumption.
-   **Assumed**: `unsafe assume`, `assume pre`, and `assume post` are never
    required to run. A false condition is undefined behavior, so later code and
    the optimizer may treat the condition as true. Using `assume pre` or
    `assume post` requires declaring the function or lambda itself as an
    [unsafe function](https://github.com/carbon-language/carbon-lang/pull/8363)
    (`unsafe fn`), which makes calling it require `unsafe`.

```carbon
class Buffer {
  fn Size(self) -> i64;

  // Checked in every build; fail-stops if out of bounds.
  fn At(self, i: i64)
      pre (0 <= i and i < self.Size())
      -> u8;

  // Not a check; caller guarantees the precondition and marks the call unsafe.
  unsafe fn UncheckedAt(self, i: i64)
      assume pre (0 <= i and i < self.Size())
      -> u8;
}

// `pre` precedes `->`; `post` aligns under the return type and names the
// result `return`.
fn Clamp(x: i32, lo: i32, hi: i32)
    pre (lo <= hi)
    -> i32
       post (lo <= return and return <= hi) {
  if (x < lo) { return lo; }
  if (x > hi) { return hi; }
  return x;
}

// Checked at run time only in debug builds; never treated as true later.
fn Find(sorted: array(i32, 64), key: i32)
    debug pre (IsSorted(sorted))
    -> i32;
```

Five core rules govern Carbon's contracts:

1.  **Source code fixes the behavior**: No build option disables an
    always-checked contract, turns a check into an assumption, or lets later
    code treat a `debug` check as a contract-level assumption. Among checked
    forms, only `debug` forms are skipped in release builds; `assume` forms are
    never required to run, though debug builds may evaluate them to detect
    undefined behavior. Unlike C++26 contracts
    ([P2900](https://wg21.link/p2900)), where build options switch one syntax
    among `ignore`, `observe`, `enforce`, and `quick-enforce`, or Swift's
    `-Ounchecked`, which turns checks into assumptions, Carbon keeps each
    contract's behavior visible directly in source code.
2.  **Every form is type-checked in every build**: Whether a program compiles
    never depends on build mode.
3.  **Contracts apply on every call path**: Checked contracts run on direct
    calls, calls through `Call` and `UnsafeCall`, interface calls, virtual
    dispatch (including Carbon calls to a virtual function introduced by a
    Carbon `virtual` or `abstract` declaration that dynamically dispatch to a
    C++ override), and calls from C++ into Carbon functions. The only exceptions
    are C++-dispatched calls directly to a C++ override and calls through a C++
    pointer-to-member-function that invoke a Carbon virtual function on a C++
    override.
4.  **Contracts do not participate in lookup or deduction**: Contract conditions
    never affect name lookup, `impl` selection, or type deduction. Contracts can
    still affect which callable interfaces a callable implements because
    `assume` clauses require `unsafe fn` (which implements `UnsafeCall` rather
    than `Call`), and clauses on lambdas or positional-parameter functions can
    add captures or raise minimum arity.
5.  **Assumptions require an unsafe marker**: Unlike C++'s `[[assume]]`, which
    introduces undefined behavior with no audit marker, assumed statements are
    written `unsafe assume (c);`, and `assume pre` and `assume post` require
    that function or lambda itself, not an outer enclosing function, to be
    declared `unsafe fn`. This follows the same separation as Rust's `assert!`,
    `debug_assert!`, and `unsafe`
    [`core::hint::assert_unchecked`](https://doc.rust-lang.org/core/hint/fn.assert_unchecked.html).

Declaration-level contracts also serve as the specification syntax for future
formal verification tools, keeping machine-checked invariants in the same
language as run-time checks and `unsafe` boundaries.

## Syntax

### Statements

The three contract statement forms are:

-   `assert (` _condition_ `);`
-   `debug assert (` _condition_ `);`
-   `unsafe assume (` _condition_ `);`

Parentheses around _condition_ are required, leaving room for future arguments
such as a failure message. At statement start, one token of lookahead
distinguishes `unsafe assume` (an assumed contract statement) from `unsafe fn`
(a local `unsafe` function declaration) and primary prefix `unsafe` call
expressions.

### Function and lambda clauses

Named functions, lambdas, positional-parameter functions
([functions syntax](/docs/design/functions.md#syntax)), and built-in
declarations using `= "builtin.name"` all accept contract clauses with the same
syntax:

-   **Preconditions**: `pre`, `debug pre`, and `assume pre` appear after the
    explicit parameter list and before any `->` return clause, postcondition
    clause, body, `;`, `= "builtin.name"`, or `=>`. When the parameter list is
    omitted for positional parameters, preconditions appear after the implicit
    parameter list if present, otherwise directly after the function name or
    `fn` keyword.
-   **Postconditions**: `post`, `debug post`, and `assume post` attach to the
    `->` return clause, appearing after the extended return type and before `{`,
    `;`, or `= "builtin.name"`. When there is no `->` return clause, as on
    procedures returning `()`, built-in procedures, or shorthand `=>`
    definitions, postconditions appear after any preconditions and before `{`,
    `;`, `= "builtin.name"`, or `=>`.

Multiple `pre` or `post` clauses are formatted one per line. Postconditions
attached to `->` are indented to align vertically with the return type, showing
their nesting within the return clause:

```carbon
unsafe fn Name(parameters)
    pre (c1)
    debug pre (c2)
    assume pre (c3)
    -> ReturnType
       post (c4)
       debug post (c5)
       assume post (c6);

// Built-in declarations accept clauses directly before `= "builtin.name";`:
unsafe fn UncheckedUDiv(a: u32, b: u32)
    assume pre (b != 0)
    -> u32
       assume post (return <= a) = "int.udiv";

// Lambdas and positional-parameter functions use the same clause syntax:
let positive_id: auto = fn (x: i32)
    pre (x > 0)
    -> i32
       post (return == x) {
  return x;
};

let inc_positive: auto = fn
    pre ($0 > 0)
    post (return > $0)
    => $0 + 1;
```

Putting `pre` before `->` and nesting `post` under `->` reflects that
preconditions apply on entry while postconditions act as effects on a return
clause. If Carbon later supports multiple return clauses with distinct return
types and effects, each return clause can carry its own postconditions directly.

Placing `post` _before_ `=>` _expression_ on shorthand definitions is an
intentional divergence from placing `post` _after_ `->` _return-type_. A `=>`
shorthand always has exactly one return expression rather than multiple return
clauses, and placing `post` after `=>` _expression_ would require extra
delimiters to separate the postcondition from the return expression, especially
when a `=>` lambda appears inside a larger expression.

Both `assume pre (c)` and `assume post (c)` require that function or lambda
itself, not an outer enclosing function, to be declared `unsafe fn`. See the
[unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363)
for `unsafe fn` declaration, `unsafe` call, and `UnsafeCall` rules.
Omitting `unsafe` on the function or lambda is an error, and writing
`unsafe assume pre` or `unsafe assume post` is an error because `unsafe` belongs
on the `fn` declaration rather than the clause. A safe `fn` needing an unchecked
assumption internally without making its API unsafe writes `unsafe assume (c);`
inside its body instead. Because `unsafe` never appears directly after
`-> ReturnType`, there is no parsing ambiguity with `-> T unsafe as type`.

### Keywords

Contracts reserve five keywords globally -- `assert`, `assume`, `debug`, `pre`,
and `post` -- alongside the existing `unsafe` keyword. Carbon reserves these
keywords globally rather than contextually to keep single-pass parsing and
tooling predictable under the
[low context-sensitivity principle](/docs/project/principles/low_context_sensitivity.md).
C++ identifiers that collide with them use raw identifiers such as
`Cpp.http.r#post`.

## Conditions

A condition converts to a `bool` value in the same way as the condition of an
[`if` statement](/docs/design/control_flow/conditionals.md), matching
[`if` expressions](/docs/design/expressions/if.md) and
[logical operators](/docs/design/expressions/logical_operators.md#conversions).

A contract clause is type-checked in the declaration's access and name-lookup
scope after the parameters are declared. A contract statement (`assert`,
`debug assert`, or `unsafe assume`) uses its enclosing block scope. A clause can
name the function itself, its parameters, `self`, and anything accessible from
the enclosing scope, including private members of an enclosing class. On
named-parameter functions, the _existence_ of `assume` clauses affects how
callers type-check calls to the function because they require `unsafe fn`,
whereas the exact condition expression is not part of the caller-visible
signature and may check private invariants. Owning redeclarations still repeat
every clause token for token. A condition introduces no names.

Naming a parameter in a function's own clause, including `debug` and `assume`
clauses, counts as a use of that parameter in every build mode. Inherited
interface or virtual clauses do not count as uses of the implementing or
overriding function's parameter names, so `unused` and `_` parameters remain
valid while inherited clauses still evaluate against the corresponding
arguments.

On a local function or lambda, a condition can name only what the body can name:
its parameters, its captures and function fields, and names that need no
capture. Naming an enclosing local under a default capture mode captures it in
every build mode. Positional parameters such as `$0` and `$1` in any clause --
including on a nested function with explicit `()` capturing an enclosing
function's positional parameter -- follow the same enclosing-function scope,
capture, and minimum-arity rules as in the body, and are type-checked on
instantiation. They count toward the minimum required argument count in every
build mode. In postconditions, positional parameters follow the value-parameter
rule, or the rule for their deduced category if positional parameters are
extended later.

### Results and parameter bindings in postconditions

In a postcondition, `return` names the function's result:

-   **Reference returns**: For `-> ref T`, `return` is a `const T`
    [non-entire durable reference expression](/docs/design/values.md#durable-reference-expressions)
    referring to the returned object, preventing destructive moves. Its address
    `&return` has type `const T*` and can be compared with other addresses such
    as `&a` for a `ref` parameter `a`.
-   **Value and initializing returns**: For `-> T`, `-> var T`, or `-> val T`,
    `return` is a value expression of type `T`.
-   **Composite extended returns**: For a tuple or struct composite extended
    return type such as `(val i32, ref i32)` or `{.a: val i32, .b: ref i32}`,
    the rules apply recursively. Each `ref` part is a `const` non-entire durable
    reference expression that reads its referent only when accessed, and each
    value or initializing part is a value expression. `return` itself is not a
    durable reference, so `&return` is an error while `&return.1` or `&return.b`
    produces a `const` pointer.

`return` as an expression names only the result of the innermost enclosing
postcondition's function. Inside a nested lambda or local function, using
`return` as an expression is an error outside a `post` clause of that nested
lambda or local function -- covering its parameter types, return clause, `pre`
clauses, and body, while `return` statements keep their normal meaning. A
lambda's function-field initializer written directly in a postcondition, such as
`fn [r: auto = return]() => r`, evaluates in the enclosing postcondition and may
use `return`.

When a function deduces its return type with `=>` or an `auto` return clause
(`-> auto`, `-> val auto`, `-> ref auto`, or `-> var auto`), Carbon requires a
body rather than a forward declaration, and the return clause fixes the return
category: `-> ref auto` returns a non-entire durable reference, `-> val auto`
returns a value, and `-> auto`, `-> var auto`, and `=>` are initializing
returns. Preconditions are type-checked before the body, so they cannot call the
function recursively before deduction finishes.

Postconditions on deduced-return functions are type-checked after the body
deduces the return type `T`, remaining in the declaration's name-lookup scope so
body locals and local types cannot be named by identifier. If return-type
deduction fails, postconditions are not checked against a placeholder type.
Otherwise `return` follows the preceding rules for `T` and the return clause's
fixed category, whether `T` is concrete, depends on checked generic parameters,
or is instantiated in a template or positional-parameter function. Using
`return` in a postcondition is an error when the function omits both `->` and
`=>`, because that declares a procedure with an implicit `()` return where
`return` statements take no expression. Both `=>` and an explicit `-> ()`
declare a return value and allow `return`.

```carbon
// `-> ref` returns and `ref` params are `const` durable references in `post`.
fn Select(ref a: i32, ref b: i32, pick_a: bool)
    -> ref i32
       post (&return == &a or &return == &b) {
  if (pick_a) { return a; }
  return b;
}

// Deduced return (`=>` or `-> auto`): `post` checks against the deduced type.
fn Double(x: i32)
    pre (x >= 0)
    post (return == x * 2)
    => x * 2;
```

Parameter and capture bindings in a postcondition behave by category:

-   **Value parameters**: Parameters such as `x: T` and `self` are immutable
    value expressions referring to their entry values.
-   **Reference parameters**: Parameters such as `ref x: T` and `ref self` are
    `const T` non-entire durable reference expressions reflecting the referent's
    state at return time. Taking `&x` produces `const T*`, and reading `x` or
    calling value methods converts the `const` reference to a value as usual.
    Reading a `ref` parameter or `ref` return, calling `ref self: const Self`
    methods on it, or taking its address obeys Carbon's normal
    initialization-safety and capability rules without exemptions. A `ref`
    out-parameter that is unformed on entry cannot be read as a formed value in
    `pre`, a `ref` parameter left unformed on exit cannot be read as a formed
    value in `post`, and taking `&x` on an unformed or `Core.MaybeUnformed`
    binding follows the same rules as in normal code.
-   **Consuming parameters**: Bindings declared inside a `var` parameter pattern
    must not be named in a postcondition. This covers `var x: T`, `var self`,
    and `var` bindings inside destructured tuple or struct patterns, because the
    body may have mutated or moved from them and owned `var` parameters are
    destroyed before postconditions run.
-   **Local function captures and fields**: `var` captures and `var` or `ref`
    function fields on a local function or lambda outlive a single call and are
    `const` non-entire durable reference expressions in both preconditions and
    postconditions. `let` captures and value function fields remain value
    expressions.

### Read-only references and safety modes

Within a condition, every durable reference expression naming a binding declared
outside the condition is treated as a `const` non-entire durable reference
expression. This covers `ref` parameters, `var` parameters in preconditions,
local `var` and `let ref` bindings in statement forms, `var` captures, `var` and
`ref` function fields, `static var` members, namespace-scoped variables, and
`ref` parts of `return` in postconditions. Treating these bindings as non-entire
prevents destructive moves from `var` bindings, and adding `const` to an
already-`const` binding is idempotent without emitting a repeated-`const`
warning. Under Carbon's
[`const` rules](/docs/design/values.md#const-qualified-types):

-   Taking `&x` produces `const T*`, allowing pointer-identity checks such as
    `&return == &a` and `return == &global_default` for a pointer return.
-   Accessing a field `x.f` produces a `const` durable reference to the field,
    allowing both `&x.f == &return` and `ref self: const Self` methods.
-   Reading `x` or calling `self` methods converts the `const` reference to a
    value expression.
-   Assigning to `x`, moving from `x`, or binding `x` to a non-`const` `ref`
    parameter, including `ref self`, is an error.

This rule also applies inside the body of a lambda or local function written in
the condition, except to names declared inside that lambda or local function.
Value parameters, non-`ref` `let` bindings, `let` captures, value function
fields, and non-`ref` returns remain value expressions.

> **TODO:** Under Carbon's current
> [indexing design](/docs/design/expressions/indexing.md), types such as arrays
> and `Vector` implement `IndexWith` rather than `IndirectIndexWith`, so
> subscripting a durable reference rewrites to `IndexWith.Ref`, which takes a
> non-`const` `ref self`. Supporting `a[i]` on `const` durable references
> requires falling back to `IndexWith.At`, and supporting `&v[i]` requires a
> `ref self: const Self` indexing path.

Ordinary function calls are allowed so conditions can call accessors and
comparison operators. Making outside durable references `const` mirrors C++26's
conversion of outside names to `const` lvalues and blocks direct mutation
without waiting for a purity system. It does not prevent indirect side effects
through non-`const` pointers, durable references returned by calls or
`IndirectIndexWith` indexing, types with safe interior mutability such as
atomics and mutexes, `unsafe as` casts that strip `const`, or helper functions
that mutate non-local state. Side effects in a condition never cause undefined
behavior by themselves.

Contract conditions follow the enclosing safety mode rather than banning all
unsafe operations. Clauses use the safety mode of the enclosing declaration
rather than any body-only override, because forward declarations have no body
and repeated clauses must be valid on every declaration. If an API file and an
implementation file of the same library have different per-file safety modes, a
repeated clause that is invalid under either file's mode is rejected. An
inherited clause keeps the safety mode of the declaration that states it, and
statement forms use the safety mode of their surrounding block. Writing an
`unsafe assume` statement or an `assume pre` or `assume post` clause inside a
condition, including inside a nested lambda or local function, is always an
error: a nested assumption could let a checked condition assume the very thing
it is supposed to check, and has no clear meaning inside a `debug` or `assume`
condition.

```carbon
var global_ticks: i32 = 0;

class Counter {
  var value: i32;
  fn Read(self) -> i32 { return self.value; }
  fn Bump(ref self) { self.value += 1; }
  fn BumpAndCheck(ref self) -> bool { self.value += 1; return true; }
}

fn Update(ref c: Counter, var tmp: i32)
    pre (tmp >= 0)                       // ✅ `var` allowed in `pre`.
    -> i32
       post (return >= 0 and c.Read() > 0) {  // ✅ `const` ref reads as value.
  assert (c.Read() >= 0);                // ✅ Value method call allowed.
  c.Bump();
  return c.Read() + tmp;
}

// Rejected condition forms:
fn BadVarInPost(var tmp: i32)
    -> i32
       post (tmp >= 0);                  // ❌ `var` parameter named in `post`.

fn BadRefCall(ref c: Counter)
    pre (c.BumpAndCheck())               // ❌ `c` is `const`; cannot bind.
    -> i32;

fn BadLambdaMut()
    -> i32
       post ((fn () -> bool {
         global_ticks += 1;              // ❌ Outer `var` is `const` here.
         return true;
       })());

fn BadNestedAssume(x: i32)
    pre ((fn [x]() -> bool {
      unsafe assume (x > 0);             // ❌ `unsafe assume` in condition.
      return true;
    })())
    -> i32;
```

### Lifetimes, checking order, and recursion

A temporary created while evaluating a condition is destroyed at the end of that
condition. For an assumed condition, whether temporaries are constructed and
destroyed depends on whether the build evaluates it.

Contract clauses on member functions inside a class, interface, or `impl`,
including bodiless declarations, are type-checked in declaration order alongside
inline function bodies after the outermost enclosing class, interface, or `impl`
completes. This is an explicit exception to Carbon's
[information accumulation principle](/docs/project/principles/information_accumulation.md#exceptions),
matching inline member bodies and C++26 contracts. Parameter and return types
still resolve top-down, while deferred `pre` and `post` clauses resolve against
the complete enclosing class, interface, or `impl`, even though `pre` appears
before `->`. Checking clauses and bodies together in declaration order lets a
clause call an earlier `=>` or `-> auto` accessor whose return type has already
been deduced, while still rejecting calls to a later member with a deduced
return type. It also ensures interfaces and base classes declared earlier have
their clauses checked before implementing or overriding bodies and thunks.

```carbon
fn Limit() -> i32 { return 10; }

class Bounded {
  // Parameter types resolve top-down; `pre` resolves after `class Bounded`
  // completes and calls member `Bounded.Limit()`, not file-scope `Limit()`.
  fn Set(ref self, x: i32)
      pre (0 <= x and x <= Limit());
  fn Limit() -> i32 { return 100; }
}
```

A function called from a condition has its contract checked as usual, so
mutually recursive contracts do not terminate at run time and hit the
evaluator's limits at compile time. Unlike Eiffel, Carbon does not dynamically
suspend nested contract checks; state a relation between two accessors on only
one of them.

## Evaluation and build modes

### Evaluation order and failure behavior

Precondition clauses run in declaration order after the parameters are
initialized and before the body runs. A precondition naming a `var` parameter
reads the function's own parameter object after it has been initialized from the
argument.

Postcondition clauses run in declaration order after the body produces its
result and destroys its local variables and owned `var` parameters, before
control returns to the caller. A `returned var` returned by `return var;` is not
destroyed before postconditions run. Unlike C++26, which evaluates
postconditions before destroying parameters, destroying owned `var` parameters
first prevents postconditions from observing moved-from or mutated consuming
parameters. Because any postcondition evaluated at run time runs after the
result is determined, a function cannot use implicit tail-call optimization in a
build that evaluates a postcondition on it. A future explicit tail call is
rejected on any function with a postcondition regardless of form, and on any
function with inherited postconditions, so program validity does not depend on
build mode.

`assert` runs where it appears, and `debug assert` runs where it appears in
debug builds. Reaching an `unsafe assume` statement is undefined behavior unless
its condition would evaluate to `true`; later code and the optimizer may treat
the condition as true from that point on.

If a checked condition evaluates to `false`, the program
[fail-stops](/docs/design/safety/terminology.md#fail-stop); the failure cannot
be caught or resumed in-process. Diagnostic output is left to the implementation
and build mode, with debug builds expected to report the location and condition
text. Because contract failures cannot be caught in-process, testing that a
contract fires uses out-of-process testing, such as death tests running the call
in a separate process, provided by test frameworks.

Evaluating a condition follows the build mode's normal expression rules,
including arithmetic overflow behavior. For an assumed form, the behavior is
undefined unless evaluating the condition would produce `true`.

### Build modes

| Form                            | Run-time evaluation                | If false           | Treated as true afterward |
| :------------------------------ | :--------------------------------- | :----------------- | :------------------------ |
| `assert`, `pre`, `post`         | every build                        | fail-stop          | yes                       |
| `debug` forms                   | debug builds                       | fail-stop in debug | no, not assumed           |
| `unsafe assume`, `assume` forms | skipped in release; optional debug | undefined behavior | yes                       |

At run time, every build evaluates each always-checked clause and each reached
`assert` statement once per execution.
[Debug builds](/docs/design/safety/README.md#build-modes) and build modes
extending debug evaluate each `debug` clause and each reached `debug assert`
once; release builds and build modes extending release skip them. No build
option changes whether a contract is always checked, debug-only, or assumed.
This includes the unsupported switch for benchmarking without release hardening.

A build is never required to evaluate an assumed condition at run time. Release
builds and build modes extending release do not evaluate assumed conditions;
debug builds and build modes extending debug may evaluate them and fail-stop to
detect undefined behavior. During
[compile-time evaluation](#generics-and-compile-time-evaluation) in any context
requiring a constant expression, and on every call to a `musteval` function or
compile-time-only built-in, every form is evaluated in every build mode.

### When conditions are treated as true

After an always-checked condition passes or an assumed condition is reached,
later code and the optimizer may treat the condition as true at that point. In
practice, an optimizer can exploit an unevaluated assumed condition only when it
can establish that the condition terminates and has no side effects; opaque
calls still compile without error but may yield no optimization.

-   **Inside the callee**: Later preconditions and the body may treat earlier
    checked or assumed preconditions as true; later postconditions may treat
    earlier checked or assumed postconditions as true; later statements in the
    body may treat earlier checked or assumed statements as true.
-   **At a call site**: Callers and the optimizer may treat any checked or
    assumed postcondition carried by the resolved function (see
    [interfaces and their implementations](#interfaces-and-their-implementations)
    and [virtual functions and overrides](#virtual-functions-and-overrides)) as
    true on every Carbon call whenever its owning declaration is visible. This
    covers direct calls, calls through interfaces including unspecialized
    generic code, and calls through Carbon `virtual` or `abstract` functions
    even when dynamically dispatched to a C++ override (other than calls through
    a C++ pointer-to-member-function invoking a Carbon virtual function on a C++
    override). Because `extern` functions cannot carry contract clauses, any
    visible declaration with clauses is an owning declaration, and Carbon
    enforces introducing virtual clauses on every Carbon call to a virtual
    function introduced by a Carbon `virtual` or `abstract` declaration.

Neither developers nor the optimizer may treat a `debug` condition as a
contract-level assumption in any build mode, including at call sites in debug
builds where a caller might invoke a release-compiled callee. Inside a debug
build, ordinary control-flow analysis may still use the fact that an actually
executed or inlined `debug` check did not fail-stop.

## Callable interfaces and unsafe functions

Contract conditions do not participate in `impl` lookup. Only the callable's
`unsafe` status from the
[unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363),
along with any captures or positional-parameter minimum arity introduced by
clauses, affects its `Call` and `UnsafeCall` implementations:

-   A safe Carbon function, lambda, or bound method with always-checked or
    `debug` clauses implements `Call` (and therefore `UnsafeCall`), and its
    contract runs whenever it is called through `Call` or `UnsafeCall`.
-   A function, lambda, or bound method with `assume pre` or `assume post` must
    be declared `unsafe fn`, so it implements `UnsafeCall` and does not
    implement `Call`. Wrapping it in a safe lambda whose body marks the call
    `unsafe` adapts it for a `Call` constraint when the caller guarantees its
    safety obligations.

| Callable kind or clause                | Passed to `Call`                            | Passed to `UnsafeCall` |
| :------------------------------------- | :------------------------------------------ | :--------------------- |
| Safe with checked/`debug` `post`       | Allowed; generic callers cannot rely on it  | Allowed                |
| Safe with checked/`debug` `pre`        | Allowed; checked on call                    | Allowed; checked       |
| `unsafe fn` (with or without `assume`) | Rejected; wrap in a lambda calling `unsafe` | Allowed                |

```carbon
fn Transform[F: Call(i32) where .Result = i32](f: F, x: i32) -> i32;
unsafe fn UnsafeTransform[F: UnsafeCall(i32) where .Result = i32](
    f: F, x: i32) -> i32;

fn Halve(x: i32) pre (x % 2 == 0) -> i32;
unsafe fn UncheckedHalve(x: i32) assume pre (x % 2 == 0) -> i32;

fn Example(x: i32) pre (x % 2 == 0) {
  Transform(Halve, x);                       // ✅ Checked `pre` runs on call.
  Transform(UncheckedHalve, x);              // ❌ Does not implement `Call`.
  unsafe UnsafeTransform(UncheckedHalve, x); // ✅ Marked `unsafe`.
  // ✅ Caller wraps the `unsafe` call (valid if `Transform` preserves `x`).
  Transform(fn (y: i32) -> i32 { return unsafe UncheckedHalve(y); }, x);
}
```

## Declarations and redeclarations

Contract clauses belong to a function's declaration, and every owning
[redeclaration](/docs/design/functions.md#redeclaration-matching) repeats them:

-   **Owning redeclarations**: Forward declarations and definitions in the same
    library must repeat all contract clauses token for token, like the rest of
    the declaration.
-   **External declarations**: Functions with any contract clause (`pre`,
    `post`, `debug`, or `assume` forms) cannot be declared `extern` or
    redeclared with `extern library`; callers must import the owning library.
    Rejecting clauses on owning `extern fn` declarations as well as on
    non-owning `extern library` declarations prevents an independently imported
    clause-free `extern library` declaration from diverging from a contracted
    owner, avoids cross-library structural expression matching, and stays
    compatible with private invariants in conditions. Contract-free `unsafe fn`
    declarations continue to follow the `extern` and symbol-mangling rules in
    the
    [unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363).

```carbon
// In library "math" API file:
fn Rem(a: u32, b: u32) pre (b != 0) -> u32;
// ❌ Owning `extern fn` cannot declare contract clauses:
// extern fn Div(a: u32, b: u32) pre (b != 0) -> u32;

// In library "math" impl file:
// ✅ Exact owning match.
fn Rem(a: u32, b: u32) pre (b != 0) -> u32 { return a % b; }
// ❌ Missing `pre` clause on owning definition:
// fn Rem(a: u32, b: u32) -> u32 { return a % b; }

// In another library:
// ❌ `extern library` cannot declare contract clauses:
// extern library "math" fn Div(a: u32, b: u32) pre (b != 0) -> u32;
```

An implementing function or an override repeats only the clauses it states
itself, and an `abstract` redeclaration in a derived class states none. None of
them repeats clauses inherited from an interface or base class.

When a non-interface, non-virtual function or an `override` has a definition,
its own clauses are evaluated from the definition; clauses on its other
declarations are only compared with them. For any interface function, including
`default` and `final` functions, or any introducing `virtual` or `abstract`
declaration, its clauses are the ones inherited or evaluated in a thunk, whether
or not it has a definition. An out-of-line definition of a `virtual`, `default`,
`final`, or `override` function evaluates its own repeated clauses once per
call, never twice.

Clauses are exported with the owning declaration so importing libraries can
enforce redeclaration matching and cross-file clause inheritance, evaluate
imported functions at compile time, and let callers treat postconditions as
true. Contract conditions do not participate in name lookup, `impl` selection,
or deduction; two declarations differing only in clauses are a mismatched
redeclaration.

## Interfaces and their implementations

Both safe and `unsafe` interface functions, including `default` and `final`
functions, may declare contract clauses:

-   **Safe interface functions**: `fn`, `default fn`, and `final fn` may have
    always-checked and `debug` clauses and must not have `assume pre` or
    `assume post`. Under the
    [unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363),
    safe interface functions cannot be implemented by an `unsafe fn`, covering
    `Core.Destroy` and `Call` automatically. Manual `Core.Destroy`
    implementations with clauses remain non-trivial under `Core.TrivialDestroy`
    and are not skipped.
-   **Unsafe interface functions**: `unsafe fn`, `default unsafe fn`, and
    `final unsafe fn` may have always-checked, `debug`, `assume pre`, and
    `assume post` clauses.

An implementing function declared directly inside an `impl` is used directly and
_inherits_ the interface function's clauses (subject to the following rules for
`unsafe` interface functions) when its parameter and return types and categories
match the interface function -- and, when the interface function has contract
clauses, its destructured parameter pattern structure matches as well. On entry,
inherited preconditions run before the implementing function's own
preconditions. On return, the implementing function's own postconditions run
before inherited postconditions, inner before outer, matching the order a thunk
imposes. Each inherited condition keeps its meaning in the interface, with
`Self`, interface parameters, associated constants, and `require` or `extend`
constraints substituted from the implementation, and implicit and explicit
parameters mapped by position and destructured pattern structure.

When an interface `J` extends another interface `I` using `extend impl as I;` or
`extend final impl as I;`, `J`'s copied members receive `I`'s contract clauses
alongside its `unsafe` modifiers, and the compiler-generated blanket `impl` (or
`final impl`) `forall [U: J] U as I` forwards directly to `U.impl(J.F)` without
generating a clause-rechecking thunk, preserving once-per-execution checking and
`var` parameters.

```carbon
interface Stack {
  let ElementType: type;
  fn IsEmpty(self) -> bool;
  fn Pop(ref self)
      pre (not self.IsEmpty())
      -> ElementType;
}

class IntStack {
  var size: i32;
  var data: array(i32, 64);

  extend impl as Stack where .ElementType = i32 {
    fn IsEmpty(self) -> bool { return self.size == 0; }

    // Inherits `pre (not self.IsEmpty())`, checked on entry.
    fn Pop(ref self) -> i32 {
      self.size -= 1;
      return self.data[self.size];
    }
  }
}
```

Because a matching implementation is used directly, generic code calling through
`Stack` and concrete code calling `s.Pop()` on an `IntStack` run the same
checks.

When an `impl` uses an interface's `default` function without overriding it,
calls to it check the interface function's clauses directly. When an `impl`
overrides a `default` function, it inherits or wraps the `default` function's
clauses like any other interface function. A `final` function in an interface
cannot be overridden, so its clauses are checked whenever it is called.

Implementing an `unsafe` interface function adds three contract-specific rules
on top of the
[unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363):

-   **Unsafe implementations**: An `unsafe fn` implementing an `unsafe`
    interface function inherits all of the interface function's clauses --
    always-checked, `debug`, `assume pre`, and `assume post` -- when used
    directly, or has them applied in a thunk when signatures or patterns differ.
    It may add its own always-checked and `debug` clauses and its own
    `assume post` clauses, which are visible to callers resolving directly to
    that function rather than through the interface or a generated thunk. Except
    for directly-used implementations of `Core.UnsafeCall.Op` and
    `Core.UnsafeAs`'s conversion method -- whose contracts delegate to the
    concrete callable's or conversion's own requirements -- an implementation
    must **not** impose unchecked preconditions beyond the interface's, neither
    by adding an `assume pre` clause nor by relying on unwritten caller
    requirements. When a signature or pattern mismatch forces a thunk, the thunk
    carries the interface's `assume pre` on the interface's parameter types; the
    wrapped function may not add an `assume pre` clause and writes
    `unsafe assume (c);` in its body if it needs that fact internally.
-   **Safe implementations**: A safe `fn` may implement an `unsafe` interface
    function **only** when the interface function has no `assume post` clauses,
    because implementing an `assume post` takes responsibility for an unchecked
    guarantee. A safe `fn` inherits **none** of the `unsafe` interface
    function's clauses, preventing a safe call from ever running a checked or
    `debug` clause that relies on the interface's written or unwritten unchecked
    requirements. If the `unsafe` interface function has any contract clause
    (`pre`, `post`, `debug`, or `assume pre`), Carbon generates an `unsafe`
    thunk for the `impl` member that evaluates all of the interface's clauses
    once in declaration order around the call to the safe `fn` (subject to
    Carbon's existing `var`-parameter thunk rule). If the `unsafe` interface
    function has no contract clauses and signatures match, the safe `fn` is used
    directly with no thunk.
-   **Obligations and postconditions on the resolved function**: Following the
    resolved-function rule in the
    [unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363),
    the single resolved function after name lookup and `impl` lookup governs
    which `assume pre` obligations the caller must uphold and which checked or
    assumed postconditions the caller may rely on. Lookup resolves to the
    interface function when `impl` lookup does not definitely select a single
    `impl` with a non-symbolic witness (such as a checked-generic `Self` without
    an unshadowed `final impl`, including shadowed `final match_first` entries),
    to the implementing function on direct use, or to the generated thunk when
    wrapped. Calling a wrapped function by its own name resolves to that
    function with only its own clauses.

Carbon generates a language-level _thunk_ for an `impl` member in three cases:

1.  **Signature or pattern mismatch**: The implementing function's parameter or
    return types or categories differ from the interface function's under
    Carbon's
    [signature-matching rule](/docs/design/generics/details.md#impl-members-vs-interface-members)
    (such as an interface taking `i32` and an implementation taking `i64`), or
    -- when the interface function has contract clauses -- its destructured
    parameter pattern structure differs (such as differing tuple or struct
    parameter destructuring).
2.  **Safe function reuse with clauses**: The implementation reuses an existing
    safe function without a `fn` declaration -- such as `alias F = Other;` or
    `let F: auto = Other;`, even when `Other` is declared in the same `impl` --
    and the interface function has any contract clause (`pre`, `post`, `debug`,
    or `assume pre`; it cannot have `assume post` because `Other` is safe).
    Reusing a safe function for a clause-free interface function with matching
    signature uses `Other` directly with no thunk. Reusing an `unsafe fn` as an
    `impl` member without a forwarding `fn` declaration is disallowed by the
    [unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363).
3.  **Safe implementation of a contracted unsafe interface function**: A safe
    `fn` implements an `unsafe` interface function that has any contract clause
    (`pre`, `post`, `debug`, or `assume pre`).

When a thunk is generated in any of these cases, it is `unsafe` if and only if
the interface function is `unsafe fn`, and all of the interface function's
clauses belong to that thunk and run there on the interface's types in
declaration order: the thunk evaluates the interface's preconditions before
calling the implementing function, and evaluates the interface's postconditions
after the implementing function finishes its own postconditions. The
implementing function does not inherit those clauses, its body may rely only on
its own clauses, and other callers of a reused function are unaffected. Whether
an `impl` member is used directly or wrapped by a thunk follows the preceding
three rules, regardless of whether a compiler emits an internal dispatch adapter
in code generation. Under Carbon's existing `var` thunk rule, generating a thunk
around an implementing function with a `var` parameter is an error; in that case
the implementation must declare a forwarding function (matching the signature
and `unsafe` modifier when needed).

```carbon
interface Positive {
  fn Run(x: i32) pre (x > 0) -> i32;
  fn Consume(var x: i32) pre (x > 0) -> i32;
}

fn Raw(x: i32) -> i32 { return x; }
fn RawConsume(var x: i32) -> i32 { return x; }

impl i32 as Positive {
  // ✅ Generates a thunk checking `x > 0`; calls to `Raw` stay unchecked.
  alias Run = Raw;
  // ❌ Existing thunk rule rejects wrapping a `var` parameter.
  alias Consume = RawConsume;
}
```

Any implementing function may add its own always-checked and `debug`
preconditions and postconditions:

-   **Added preconditions**: Generic interfaces such as indexing cover types
    with different valid inputs, and an added `pre` acts like an `assert` at
    body entry while remaining visible in the declaration.
-   **Added postconditions**: Added `post` and `debug post` clauses -- and
    `assume post` on an `unsafe fn` implementing an `unsafe` interface function
    -- apply according to their build-mode rules when the implementation
    returns, though callers using the interface do not see or rely on them.

## Virtual functions and overrides

Both safe and `unsafe` virtual functions (`virtual`, `abstract`, and `override`)
may declare contract clauses. Under Carbon's
[override lookup rule](/docs/design/classes.md#signature-differences-in-overrides),
every Carbon call to a virtual function resolves to the introducing `virtual` or
`abstract` declaration (or, when called through an interface, to the resolved
interface function or thunk), never to an override. Caller `assume pre`
obligations and caller-visible postconditions therefore come from that single
resolved function: either the introducing declaration (including only interface
clauses it directly inherits, not clauses held in a separate `impl` thunk) or
the resolved interface function or thunk, never an override.

-   **Safe virtual functions**: A safe `virtual`, `abstract`, or `override`
    function may declare always-checked and `debug` clauses and must not state
    `assume pre` or `assume post`.
-   **Unsafe virtual functions**: An introducing `virtual unsafe fn` or
    `abstract unsafe fn` may declare always-checked, `debug`, `assume pre`, and
    `assume post` clauses. It may be overridden by an `override unsafe fn`, or
    by a safe `override fn` when the introducing virtual declaration neither
    states an `assume post`, nor inherits one, nor implements -- even through a
    generated `impl` thunk -- an `unsafe` interface function that has an
    `assume post` clause. A matching safe `override fn` inherits the introducing
    declaration's clauses directly without a thunk because callers cannot
    resolve directly to an override and always call through the introducing
    declaration.
-   **Added override clauses**: An override may add always-checked and `debug`
    preconditions and postconditions of its own, which apply according to their
    build-mode rules when that override executes and are not inherited further.
    An override must not add `assume pre` or impose unwritten unchecked
    requirements beyond the introducing declaration. An override also must not
    add `assume post`, because no Carbon caller can bind to the override to
    observe it; internal assumptions use `unsafe assume (c);` in the override's
    body.
-   **Abstract redeclarations**: An `abstract` declaration that redeclares an
    inherited virtual function must not state contract clauses, because it is
    neither the introducing declaration nor an override with a body.

The clauses of the introducing virtual declaration, plus any interface clauses
it inherited in an `impl`, apply to every override down the inheritance chain.
When a virtual function also implements an interface, those interface clauses
are evaluated once per call, never duplicated. Entry preconditions run outer to
inner: interface-inherited preconditions first, then introducing virtual
preconditions, then the override's own preconditions. Return postconditions run
inner to outer: the override's own postconditions first, then introducing
virtual postconditions, then interface-inherited postconditions.

Where inherited clauses run follows Carbon's
[override signature rule](/docs/design/classes.md#signature-differences-in-overrides):

-   **Direct use**: The override inherits the introducing declaration's clauses
    when its declared parameter and return types and categories match the
    introducing declaration under Carbon's override signature rule
    (distinguishing `ref` from `var`, with `self` typed as the overriding class)
    and, when the introducing declaration has contract clauses, its destructured
    parameter pattern structure matches as well. This holds even if a compiler
    lowers virtual dispatch through an internal dispatch adapter.
-   **Thunk**: Otherwise, the compiler generates a language-level thunk (which
    is `unsafe` if and only if the introducing declaration is `unsafe fn`) that
    evaluates the inherited preconditions before calling the override and the
    inherited postconditions after the override's own postconditions. The
    override's body may rely only on its own clauses. As with interface thunks,
    wrapping an override with a `var` parameter is an error.

In an introducing declaration's clause, `Self` names the introducing class,
enclosing generic base-class parameters are substituted from the derived class's
base type, `self` is the receiver converted to that class, and the remaining
parameters map by position and destructured pattern structure.

```carbon
base class Shape {
  virtual fn Scale(ref self, factor: i32)
      pre (factor > 0)
      -> i32
         post (return >= 0);
}

class Square {
  extend base: Shape;
  var side: i32;

  // ✅ Entry: checks inherited `factor > 0`, then `factor <= 100`.
  //    Return: checks inherited `return >= 0`.
  override fn Scale(ref self, factor: i32)
      pre (factor <= 100)
      -> i32 {
    self.side *= factor;
    return self.side;
  }
}
```

## Generics and compile-time evaluation

In a checked generic function, clauses are type-checked once against its
parameters' constraints. When a checked generic function is also
compile-time-evaluable, clauses referencing its generic compile-time parameters
are evaluated on concrete instantiation rather than rejected as non-constant
during definition checking. A condition depending on a `template` parameter or
positional parameter is checked on instantiation, like the body, including the
`const` reference rule for outside bindings and the ban on nested
`unsafe assume` statements and `assume` clauses. Both rules apply only to
expressions written in the condition itself, not to ordinary template helpers it
calls.

```carbon
interface Signed { fn IsPositive(self) -> bool; }

// Checked generic: `pre` is type-checked once against `Signed`.
fn CheckedDouble[T: Signed](x: T) pre (x.IsPositive()) -> T;

// Template: `pre` is type-checked on each concrete instantiation.
fn TemplateDouble[template T: type](x: T) pre (x > 0) -> T;
```

Only compile-time-evaluable functions -- `eval fn`, `musteval fn`, and
compile-time-evaluable built-in declarations (`= "builtin.name"`) -- are
evaluated at compile time; this document uses the current toolchain syntax
`eval fn` and `musteval fn`. During compile-time evaluation in any context
requiring a constant expression, and on every call to a `musteval` function or
compile-time-only built-in, every clause and every reached statement form is
evaluated in every build mode, including `debug` and `assume` forms, and a false
or non-constant condition is a compile-time error. Helpers evaluated by a clause
during a compile-time call to an `eval`, `musteval`, or compile-time-evaluable
built-in function must therefore also be compile-time-evaluable. In a `musteval`
function or compile-time-only built-in, all three forms have the same evaluation
behavior because every call runs at compile time; `assume pre` and `assume post`
still require the function and its calls to be `unsafe`. In a run-time context,
a call to an `eval` function or a built-in usable at run time follows ordinary
run-time build rules and never fails compilation on a false, `debug`, or
non-constant condition.

```carbon
eval fn Half(x: i32)
    debug pre (x % 2 == 0)
    -> i32
       post (return * 2 == x) {
  return x / 2;
}

// ✅ Evaluates both clauses at compile time in every build mode.
var ok_buf: array(i32, Half(6)) = (0, 0, 0);
// ❌ Compile-time error in every build mode (`Half(5)` violates `debug pre`).
var bad_buf: array(i32, Half(5)) = (0, 0);
```

## C++ interoperability

Contracts interoperate with C++ as follows. See the
[unsafe functions design](https://github.com/carbon-language/carbon-lang/pull/8363)
for C++ calls to exported `unsafe` Carbon functions and `unsafe as` for C++
function pointers.

-   **Calling Carbon from C++**: A Carbon function's always-checked and `debug`
    contracts (on both safe and `unsafe` functions, plus optional debug checking
    of `assume` clauses) are enforced when called from C++ according to Carbon's
    build mode, regardless of C++ build options or `NDEBUG`.
-   **C++ function-pointer conversions**: Where Carbon supports converting
    Carbon functions and methods to C++ function pointers and
    pointers-to-member-functions, contract checks continue to run on every call
    except when a C++ pointer-to-member-function invokes a Carbon virtual
    function on a C++ override.
-   **C++ overrides of Carbon virtual functions**:
    -   Exported Carbon `virtual` and `abstract` functions keep normal C++
        `virtual` and `override` syntax, so adding contract clauses to a Carbon
        virtual function never breaks existing C++ subclasses.
    -   On every call originating in Carbon other than through a C++
        pointer-to-member-function -- dynamic virtual dispatch, bound methods,
        interface calls, and static or devirtualized calls through a C++
        subclass type -- Carbon enforces the introducing declaration's checked
        contracts and any inherited interface clauses once per call, even when
        the dynamic target is a C++ override.
    -   Compilers can avoid double-checking Carbon overrides by checking
        introducing clauses around Carbon-originated virtual dispatch while
        giving Carbon overrides an internal virtual-dispatch entry point that
        checks only the override's own clauses. Statically dispatched calls on a
        final Carbon class, C++ qualified calls such as `Base::F()`, and C++
        vtable calls to a Carbon override run both inherited and own clauses
        once.
    -   A Carbon class deriving from a C++ class that derives from a Carbon base
        class follows the same override rules for the introducing Carbon virtual
        declaration as a direct Carbon override.
    -   On C++-to-C++ calls where C++ code directly invokes a C++ override of a
        Carbon virtual function, standard C++ dispatch runs without Carbon
        contract checks. A C++ class overriding a Carbon `virtual unsafe fn` or
        `abstract unsafe fn` is responsible for upholding any `assume post`
        clauses, and debug builds may check `assume` clauses on
        Carbon-originated calls.
-   **Carbon overrides of C++-introduced virtual functions**: A Carbon class
    overriding a C++-introduced virtual function must declare a safe
    `override fn` and cannot declare `assume` clauses. Its always-checked and
    `debug` clauses run even when dispatched through C++.
-   **Synthesized core implementations**: When Carbon uses a C++ function to
    implement a core interface function that has clauses, it calls that C++
    function through a thunk that evaluates the interface function's clauses.
-   **C++ exceptions and imported contracts**: Pure Carbon's value-based error
    model avoids C++26's exception-exit rules for postconditions. If an imported
    C++ function called inside a contract condition throws, it follows Carbon's
    existing
    [C++ exception rules](/docs/design/interoperability/philosophy_and_goals.md#support-for-c-exceptions-without-bridge-code),
    which do not support C++ exceptions crossing into Carbon. Contracts on
    imported C++ functions, including C++26 contracts, are not mapped into
    Carbon contracts.

## Alternatives considered

-   [Check preconditions only at direct call sites](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#check-preconditions-only-at-direct-call-sites)
-   [Use contracts in name lookup, impl selection, and deduction](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#use-contracts-in-name-lookup-impl-selection-and-deduction)
-   [Require an explicit conversion for checked preconditions now](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#require-an-explicit-conversion-for-checked-preconditions-now)
-   [Combine override preconditions with or instead of and](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#combine-override-preconditions-with-or-instead-of-and)
-   [Decide compatibility by logical implication](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#decide-compatibility-by-logical-implication)
-   [Provide library functions instead of keywords](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#provide-library-functions-instead-of-keywords)
-   [Select contract behavior with build options](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#select-contract-behavior-with-build-options)
-   [Allow assume without unsafe](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#allow-assume-without-unsafe)
-   [Repeat unsafe on assume clauses or allow assume post on safe functions](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#repeat-unsafe-on-assume-clauses-or-allow-assume-post-on-safe-functions)
-   [Forbid unsafe operations in conditions](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#forbid-unsafe-operations-in-conditions)
-   [Require pure conditions and suspend nested checks](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#require-pure-conditions-and-suspend-nested-checks)
-   [Restrict public conditions to caller-visible names](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#restrict-public-conditions-to-caller-visible-names)
-   [Alternative keyword spellings](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#alternative-keyword-spellings)
-   [Make the new words contextual keywords](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#make-the-new-words-contextual-keywords)
-   [Put preconditions after the return clause](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#put-preconditions-after-the-return-clause)
-   [Put postconditions after a shorthand return expression](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#put-postconditions-after-a-shorthand-return-expression)
-   [Disallow contract clauses on lambdas, positional-parameter functions, and built-ins](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#disallow-contract-clauses-on-lambdas-positional-parameter-functions-and-built-ins)
-   [Check member conditions where they are written](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#check-member-conditions-where-they-are-written)
-   [State clauses only on the first declaration](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#state-clauses-only-on-the-first-declaration)
-   [Allow contract clauses on extern and extern library declarations](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#allow-contract-clauses-on-extern-and-extern-library-declarations)
-   [Bind a name for the result](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#bind-a-name-for-the-result)
-   [Forbid added preconditions on implementations](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#forbid-added-preconditions-on-implementations)
-   [Check inherited clauses only at dispatch boundaries](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#check-inherited-clauses-only-at-dispatch-boundaries)
-   [Refuse a thunk when the interface function has clauses](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#refuse-a-thunk-when-the-interface-function-has-clauses)
-   [Export Carbon virtual functions using the non-virtual interface pattern](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#export-carbon-virtual-functions-using-the-non-virtual-interface-pattern)
-   [Catchable contract failures for in-process testing](/proposals/p008364-contracts-pre-post-assert-and-unsafe-assume.md#catchable-contract-failures-for-in-process-testing)

## References

-   [C++26 Contracts (P2900)](https://wg21.link/p2900)
-   [Rust `core::hint::assert_unchecked`](https://doc.rust-lang.org/core/hint/fn.assert_unchecked.html)
-   (Pending) proposal
    [#8363: Unsafe functions](https://github.com/carbon-language/carbon-lang/pull/8363)
-   Proposal
    [#8364: Contracts: `pre`, `post`, `assert`, and `unsafe assume`](https://github.com/carbon-language/carbon-lang/pull/8364)
