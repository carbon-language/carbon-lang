# Values, variables, and pointers

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Values, objects, and expressions](#values-objects-and-expressions)
    -   [Expression categories](#expression-categories)
        -   [Value acquisition](#value-acquisition)
        -   [Direct initialization](#direct-initialization)
        -   [Copy initialization](#copy-initialization)
        -   [Temporary materialization](#temporary-materialization)
-   [Object destruction](#object-destruction)
    -   [`Core.Destroy`](#coredestroy)
        -   [`Core.StaticDestroy`](#corestaticdestroy)
    -   [`Core.SubobjectDestroy`](#coresubobjectdestroy)
    -   [Trivial destruction](#trivial-destruction)
    -   [Dynamic destruction](#dynamic-destruction)
        -   [`<static_destroy>` vtable entry](#static_destroy-vtable-entry)
    -   [Proposals](#proposals)
-   [Binding patterns and local variables with `let` and `var`](#binding-patterns-and-local-variables-with-let-and-var)
    -   [Local variables](#local-variables)
    -   [Consuming function parameters](#consuming-function-parameters)
-   [Reference expressions](#reference-expressions)
    -   [Entire reference expressions](#entire-reference-expressions)
    -   [Durable reference expressions](#durable-reference-expressions)
    -   [Ephemeral reference expressions](#ephemeral-reference-expressions)
-   [Value expressions](#value-expressions)
    -   [Comparison to C++ parameters](#comparison-to-c-parameters)
    -   [Polymorphic types](#polymorphic-types)
    -   [Interop with C++ `const &` and `const` methods](#interop-with-c-const--and-const-methods)
    -   [Escape hatches for value addresses in Carbon](#escape-hatches-for-value-addresses-in-carbon)
-   [Initializing expressions](#initializing-expressions)
    -   [Function calls and returns](#function-calls-and-returns)
        -   [Deferred initialization from values and references](#deferred-initialization-from-values-and-references)
        -   [Declared `returned` variable](#declared-returned-variable)
-   [Unformed state](#unformed-state)
    -   [Declaring an unformed state](#declaring-an-unformed-state)
    -   [Detecting an unformed state](#detecting-an-unformed-state)
    -   [Hardening an unformed state](#hardening-an-unformed-state)
    -   [Declaring a variable with no initializer](#declaring-a-variable-with-no-initializer)
    -   [Using an object that might be unformed](#using-an-object-that-might-be-unformed)
        -   [Target formed type and flow-state updates](#target-formed-type-and-flow-state-updates)
        -   [Exact-unformed-state check](#exact-unformed-state-check)
-   [Extended types](#extended-types)
    -   [Initializing results](#initializing-results)
    -   [Extended type conversions](#extended-type-conversions)
        -   [Type conversions](#type-conversions)
        -   [Category conversions](#category-conversions)
-   [Pointers](#pointers)
    -   [Reference types](#reference-types)
    -   [Pointer syntax](#pointer-syntax)
    -   [Dereferencing customization](#dereferencing-customization)
-   [`const`-qualified types](#const-qualified-types)
-   [Lifetime overloading](#lifetime-overloading)
-   [Value representation and customization](#value-representation-and-customization)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Values, objects, and expressions

Carbon has both abstract _values_ and concrete _objects_. Carbon _values_ are
things like `42`, `true`, and `i32` (a type value). Carbon _objects_ have
_storage_ where values can be read and written. Storage also allows taking the
address of an object in memory in Carbon.

Both objects and values can be nested within each other. For example
`(true, true)` is both a value and also contains two sub-values. When a
two-tuple is stored somewhere, it is both a tuple-typed object and contains two
subobjects.

These terms are important components in the describing the semantics of Carbon
code, but they aren't sufficient. We also need to explicitly and precisely talk
about the Carbon _expressions_ that produce or reference values and objects.
Categorizing the expressions themselves allows us to be more precise and
articulate important differences not captured without looking at the expression
itself.

### Expression categories

There are three primary expression categories in Carbon:

-   [_Value expressions_](#value-expressions) produce abstract, read-only
    _values_ that cannot be modified or have their address taken.
-   [_Reference expressions_](#reference-expressions) refer to _objects_ with
    _storage_ where a value may be read or written and the object's address can
    be taken.
-   [_Initializing expressions_](#initializing-expressions) require a result
    location to be provided implicitly when evaluating the expression. The
    expression then initializes an object in that location. These are used to
    model function returns, which can construct the returned value directly in
    the caller's storage.

Expressions in one category can be implicitly converted to any other primary
category when needed. The primitive conversion steps used are:

-   [_Value acquisition_](#value-acquisition) forms a value expression from the
    current value of the object referenced by a reference expression.
-   [_Direct initialization_](#direct-initialization) converts a value
    expression into an initializing expression.
-   [_Copy initialization_](#copy-initialization) converts a reference
    expression into an initializing expression.
-   [_Temporary materialization_](#temporary-materialization) converts an
    initializing expression into a reference expression.

These conversion steps combine to provide the transitive conversion table:

|               From: | value                     | reference | initializing          |
| ------------------: | ------------------------- | --------- | --------------------- |
|        to **value** | ==                        | acquire   | materialize + acquire |
|    to **reference** | direct init + materialize | ==        | materialize           |
| to **initializing** | direct init               | copy init | ==                    |

Reference expressions are divided into 2x2 sub-categories: they can be either
[_ephemeral_](#ephemeral-reference-expressions) or
[_durable_](#durable-reference-expressions), and either _entire_ or
_non-entire_.

Ephemeral reference expressions are formed through temporary materialization,
and have restrictions on how they are used. In contrast, durable reference
expressions refer to storage that outlives the expression, and typically has a
declared name. Entire reference expressions can only refer to complete objects,
whereas non-entire reference expressions can refer to both complete objects and
sub-objects (such as class fields and base class sub-objects). As a consequence,
only entire reference expressions can be destructively moved.

> **Future work:** This means that pointer-dereference expressions are
> non-entire, but we will presumably want to be able to destructively move from
> them. We need to figure out how to support that without violating the
> invariant that a live object has live fields.

Value acquisition and copy initialization can be applied to any reference
expression, but materialization only produces ephemeral entire reference
expressions. An entire reference expression can be implicitly converted to
non-entire; this has no run-time effect because it merely discards static
object-completeness information. Non-entire reference expressions can only be
converted to entire reference expressions by round-tripping through
copy-initialization and materialization. Non-durable-reference expressions
cannot be implicitly converted to durable reference expressions at all.

> **TODO:** Determine how these reference sub-categories relate to memory-safety
> properties like uniqueness, and make sure their names are aligned with
> memory-safety terminology.

#### Value acquisition

We call forming a value expression from a reference expression _value
acquisition_. This forms a value expression that will evaluate to the value of
the object in the referenced storage of the reference expression. It may do this
by eagerly reading that value into a machine register, lazily reading that value
on-demand into a machine register, or in some other way modeling that abstract
value.

See the [value expressions](#value-expressions) section for more details on the
semantics of value expressions.

#### Direct initialization

This is the first way we have of initializing storage of an object. There may
not be storage for the source of this initialization, as the value expression
used for the initialization may be in a machine register or simply be abstractly
modeled like a source literal. A canonical example here is zeroing an object.

#### Copy initialization

This initializes storage for an object based on some other object which already
has initialized storage. A classic example here are types which can be copied
trivially and where this is implemented as a `memcpy` of their underlying bytes.

#### Temporary materialization

We use temporary materialization when we need to initialize an object by way of
storage, but weren't provided dedicated storage and can simply acquire the
result as a value afterward.

> **Open question:** The lifetimes of temporaries is not yet specified.

## Object destruction

An object will eventually be destroyed provided its type implements
[`Core.Destroy`](#coredestroy). The toolchain provides a default implementation
for most types. Users may provide an alternative implementation if necessary.
Similarly, the toolchain automatically destroys objects by default. Users
may---under very rare circumstances---manually destroy objects by calling
[`Core.StaticDestroy`](#corestaticdestroy).

Carbon also provides [support for detecting whether destroying an object results
in computation](#trivial-destruction), and [support for dispatching to a dynamic
type's `Core.Destroy` implementation](#dynamic-destruction).

The following subsections describe five core entities:

1.  [`Core.Destroy`](#coredestroy)
2.  [`Core.StaticDestroy`](#corestaticdestroy)
3.  [`Core.SubobjectDestroy`](#coresubobjectdestroy)
4.  [`Core.TrivialDestroy`](#trivial-destruction)
5.  [`Core.DynamicDestroy`](#dynamic-destruction)

### `Core.Destroy`

The interface `Core.Destroy` describes how a type is destroyed. An object is
_destructible_ if its type implements `Core.Destroy`. Note that this implies
that all of its subobjects are also destructible, or for a base class `Base`,
that `partial Base` is destructible.

```carbon
interface Destroy {
  require impls SubobjectDestroy;
  private fn Op(ref self: partial Self) = "no_op";
}

final match_first {
  impl forall [T: TrivialDestroy] const T as Destroy {
    fn Op(ref self) = "no_op";
  }

  impl forall [T: Destroy] const T as Destroy {
    fn Op(ref self) {
      (&self unsafe as T*)->(DestroyImpl.Op)();
    }
  }

  impl forall [T: Destroy] partial T as Destroy {
    alias Op = T.Op;
  }
}
```

`Destroy.Op` describes how an object performs clean-up and resource
deallocation. The operation tears down a single object that implements the
interface. Subobjects and lifetime management are unaffected. Only
`Core.StaticDestroy` is allowed to call `Destroy.Op`.

The toolchain implements `Destroy.Op` as a built-in operation for all types that
use the default implementiation for `Destroy`. This built-in does no work. Types
only need to manually implement `Core.Destroy` if they have a need for custom
destruction rules. For example, a vector type that acquires storage needs to
release those resources during destruction:

```carbon
class Vector(T) {
  private var data: T*;
  private var size: i64;
  private var capacity: i64;

  fn StartWithSize(n: i64) -> Vector(T) {
    return {.data = Cpp.std.malloc(n as u64) unsafe as T*,
            .size = n, .capacity = capacity};
  }

  impl Destroy {
    private fn Op(ref self) {
      Cpp.std.free(self.data);
    }
  }
}
```

#### `Core.StaticDestroy`

`Core.StaticDestroy` destroys a complete object, including all subobjects, and
ends their lifetimes. `Core.StaticDestroy(x)` calls `x.(Destroy.Op)`, then calls
`x.(SubobjectDestroy.Op)`. `StaticDestroy` may omit calling `Destroy.Op` if
`x`'s type does not manually implement `Destroy`.

```carbon
fn StaticDestroy[T: Destroy](ref x: T) {
  x.(Destroy.Op)();
  x.(SubobjectDestroy.Op)();
}
```

The behavior for `StaticDestroy` cannot be customized. Types requiring control
over how their subobjects are destroyed must use a raw storage type for their
subobjects.

The toolchain automatically calls `StaticDestroy` for all destructible objects
that go out of scope. For example, the toolchain treats the first `F` as if it
were the second in the snippet below:

```carbon
// What the user writes
fn F() {
  var v: Vector(i32) = RandomVector();
  if (v.Len() == 56) {
    var exaggerated_length: i64 = v.Len() * 2;
    v.Push(exaggerated_length);
  }
}
```

```carbon
// How the toolchain sees what the user wrote.
fn F() {
  var v: Vector(i32) = RandomVector();
  if (v.Len() == 56) {
    var exaggerated_length: i64 = v.Len() * 2;
    v.Push(exaggerated_length);

    // The toolchain inserts this on behalf of the user.
    Core.StaticDestroy(exaggerated_length);
  }

  Core.StaticDestroy(v); // The toolchain inserts this on behalf of the user.
}
```

Users may manually call `Core.StaticDestroy`. Users should only manually call
`Core.StaticDestroy` when explicit lifetime management is necessary. For
example, a vector type manages its elements' lifetimes in addition to its
storage. We rewrite the above vector implementation to account for this:

```carbon
// TODO: change to use a raw storage type, and perform correct explicit object
// creation.
class Vector(T: Core.Destroy) {
  private var data: T*;
  private var size: i64;
  private var capacity: i64;

  fn StartWithSize(n: i64) -> Vector(T) {
    let data: T* = Cpp.std.malloc(n as u64) unsafe as T*;
    Core.Create(T*).DefaultInitializeRange(data, n);
    return {.data = data, .size = n, .capacity = n};
  }

  impl as Core.Destroy {
    fn Op(ref self) {
      for (i: i64 in Range(0, size)) {
        Core.StaticDestroy(self[i]);
      }

      Cpp.std.free(self.data);
    }
  }
}
```

The lifetime of an object ends after the call to `Core.StaticDestroy`. In cases
where `Core.StaticDestroy` is not called, then the object's lifetime ends at the
point where it would have been called. It is an error to use an object after the
end of its lifetime.

> [!WARNING]
Manually calling `Core.StaticDestroy` is unsafe.

### `Core.SubobjectDestroy`

The interface `SubobjectDestroy` is a toolchain-implemented interface that
`Core.StaticDestroy` calls to destroy an object's subobjects. Types
automatically implement `SubobjectDestroy` unless they:

-   are abstract and not partial; or
-   have a subobject that cannot be destroyed; or
-   have explicitly opted out from being destructible (see
    [Future work](/proposals/p007362-regularise-carbon-destructors.md#future-work)).

```carbon
private interface SubobjectDestroy {
  private final fn Op(ref self: partial Self) = "destroy.subobjects";
  friend Destroy;
}
```

`SubobjectDestroy.Op` behaves uniformly for all types other than
[`Core.MaybeUnformed(T)`](#using-an-object-that-might-be-unformed):

1.  Remove `const` and `partial` qualifiers from the `Self` type (never
    `Core.MaybeUnformed`).
2.  Calls `Core.StaticDestroy` on each subobject of `self`. The toolchain adds
    the `partial` qualifier to `.base` before calling `StaticDestroy`. Fields
    and bases are destroyed in the reverse order of their construction order.

For `Core.MaybeUnformed(T)`, `SubobjectDestroy.Op` is a no-op gated on
`T: Core.UnformedInit & Core.Destroy` (so `Core.MaybeUnformed(T)` does not
acquire `Core.Destroy` for non-destructible `T`). Its `Core.Destroy.Op` is
provided by a `final match_first` block in `Core` with a `"no_op"` arm for
`T: Core.UnformedInit & Core.TrivialDestroy` ahead of the
`T: Core.UnformedInit & Core.Destroy` arm (matching `const T` above), which
performs complete-object destruction according to the
[_maybe unformed_ destruction rule](#detecting-an-unformed-state) so
`Core.StaticDestroy` never destroys uninitialized subobjects of an unformed
object; `Core.MaybeUnformed(T)` also implements `Core.TrivialDestroy` whenever
`T: Core.UnformedInit & Core.TrivialDestroy` (including in checked generics).

> [!NOTE]
`SubobjectDestroy.Op` destroys subobjects in the same order as C++ destruction
so that both languages destroy Carbon objects with consistent behaviour.

### Trivial destruction

A type has _trivial destruction_ if, and only if, the type and all of its
subobjects use the default implementation for `Core.Destroy`. Types with trivial
destruction do not need to call `StaticDestroy` at the end of their lifetime.
The toolchain does not automatically call `StaticDestroy` for types with trivial
destruction.

> [!WARNING]
The toolchain omits automatic calls to `Core.StaticDestroy` as an optimisation.
The lifetime of an object with trivial destruction ends at the point where
`Core.StaticDestroy` would have been called, regardless of whether it is called
in practice.

The interface `TrivialDestroy` represents types that have trivial destruction.

```carbon
interface TrivialDestroy {
}
```

Types with trivial destruction automatically implement this interface. It is an
error for users to implement `TrivialDestroy`.

### Dynamic destruction

A type has _dynamic destruction_ if it:

-   is final and implements `Core.Destroy`, or
-   is not imported from C++ and has a virtual pointer, or
-   is imported from C++ and has a virtual destructor.

Dynamic destruction dispatches destruction to the object that is being pointed
to. Dynamic destruction is the Carbon analogue for C++ [virtual destructors].

> [!NOTE]
A type can implement both `TrivialDestroy` and `DynamicDestroy`.

The interface `Core.DynamicDestroy` represents types that have dynamic
destruction.

```carbon
interface DynamicDestroy {
  final fn Op(ref self) = "destroy.dynamic";
}
```

`DynamicDestroy.Op` is defined by the toolchain. Types that have dynamic
destruction automatically implement this interface. It is an error for users to
maunally implement `DynamicDestroy`.

`DynamicDestroy.Op`'s behaviour:

-   For final types: `DynamicDestroy.Op` calls `Core.StaticDestroy` directly.
-   For types with a virtual pointer: `DynamicDestroy.Op` makes a virtual call
    to the `<static_destroy>` entry in the type's vtable.

> [!NOTE]
Calling `DynamicDestroy.Op` is safe.

#### `<static_destroy>` vtable entry

The toolchain automatically adds `<static_destroy>` to all non-final types with
a virtual pointer's Carbon vtable, provided the type implements `Core.Destroy`.
The entry can only be called by `Core.DynamicDestroy.Op`, and is equivalent to
the following:

```carbon
protected virtual fn <static_destroy>(ref self) {
  Core.StaticDestroy(ref self);
}
```

> [!NOTE]
The toolchain uses a special name as its name to avoid clashing with a
user-defined name. The toolchain is **not** required to use `<static_destroy>`
specifically.

### Proposals

-   Implements: [P007362]
-   Replaces: [P001154]

<!-- Links for object destruction -->
[p001154]: https://github.com/carbon-language/carbon-lang/pull/1154
[p007362]: https://github.com/carbon-language/carbon-lang/pull/7362
[virtual destructors]: https://en.wikipedia.org/wiki/Virtual_function#Virtual_destructors

## Binding patterns and local variables with `let` and `var`

A [_value binding pattern_](/docs/design/README.md#binding-patterns) introduces
a name that is a [_value expression_](#value-expressions) and is called a _value
binding_. This is the desired default for many pattern contexts, especially
function parameters. Values are a good model for "input" function parameters
which are the dominant and default style of function parameters:

```carbon
fn Sum(x: i32, y: i32) -> i32 {
  // `x` and `y` are value expressions here. We can use their value, but not
  // modify them or take their address.
  return x + y;
}
```

Value bindings require the matched expression to be a _value expression_,
converting it into one as necessary.

A _variable pattern_ is introduced with the `var` keyword. The matched
expression must be an ephemeral entire reference expression (which typically
requires the matched expression to be materialized); the `var` pattern takes
ownership of the newly-allocated temporary storage it refers to, which extends
its lifetime to the end of the enclosing scope. The subpattern is then matched
against a _durable_ entire reference expression to the object in that storage.

> **Open question:** This implies that `var field: T = F().field;` doesn't
> perform any copies or moves on `T`. This, in turn, implies that the storage
> for `field` must be laid out as part of a complete `typeof(F())` object
> layout, which is initialized by the call to `F()`. All other members of that
> layout are immediately destroyed, and their storage is theoretically reusable
> after that point, but it's unclear if this is the right default, or how to
> enable user code to override that default when it's the wrong tradeoff.

A _reference binding pattern_ is a binding pattern that is nested under a `var`
pattern. It introduces a name called a _reference binding_ that is a
[durable reference expression](#durable-reference-expressions) to an object
within the variable pattern's storage.

```carbon
fn MutateThing(ptr: i64*);

fn Example() {
  // `1` starts as a value expression, which is what a value binding expects.
  let x: i64 = 1;

  // `2` also starts as a value expression, but the variable pattern requires it
  // to be converted to an ephemeral entire reference expression by using the
  // value `2` to initialize temporary storage, which the variable pattern
  // takes ownership of. The reference binding pattern is then bound to a
  // durable reference to the newly-initialized object.
  var y: i64 = 2;

  // Allowed to take the address and mutate `y` as it is a durable reference
  // expression.
  MutateThing(&y);

  // ❌ This would be an error though due to trying to take the address of the
  // value expression `x`.
  MutateThing(&x);
}
```

### Local variables

A local binding pattern can be introduced with either the `let` or `var`
keyword. The `let` introducer begins a value pattern which works the same as the
default patterns in other contexts. The `var` introducer immediately begins a
variable pattern.

-   `let` _identifier_`:` _( expression |_ `auto` _)_ `=` _value_`;`
-   `var` _identifier_`:` _( expression |_ `auto` _) [_ `=` _value ]_`;`

These are just simple examples of binding patterns used directly in local
declarations. Local `let` and `var` declarations build on Carbon's general
[pattern matching](/docs/design/pattern_matching.md) design. `var` declarations
implicitly start off within a `var` pattern. `let` declarations introduce
patterns that bind values by default, the same as function parameters and most
other pattern contexts.

The general pattern matching model also allows nesting `var` sub-patterns within
a larger pattern that defaults to matching values. For example, we can combine
the two local declarations above into one destructuring declaration with an
inner `var` pattern here:

```carbon
fn DestructuringExample() {
  // Both `1` and `2` start as value expressions. The `x` binding directly
  // matches `1`. For `2`, the variable pattern requires it to be converted to
  // an ephemeral entire reference expression by using the value `2` to
  // initialize temporary storage, which the variable pattern takes ownership
  // of. The reference binding `y` is then bound to a durable reference to the
  // newly-initialized object.
  let (x: i64, var y: i64) = (1, 2);

  // Just like above, we can take the address and mutate `y`:
  MutateThing(&y);

  // ❌ And this remains an error:
  MutateThing(&x);
}
```

If `auto` is used in place of the type for a local binding pattern,
[type inference](type_inference.md) is used to automatically determine the
variable's type.

These local bindings introduce names scoped to the code block in which they
occur, which will typically be marked by an open brace (`{`) and close brace
(`}`).

### Consuming function parameters

Just as part of a `let` declaration can use a `var` prefix to become a variable
pattern and bind names that will form reference expressions to the variable's
storage, so can function parameters:

```carbon
fn Consume(var x: SomeData) {
  // We can mutate and use variable that `x` refers to here.
}
```

This allows us to model an important special case of function inputs -- those
that are _consumed_ by the function, either through local processing or being
moved into some persistent storage. Marking these in the pattern and thus
signature of the function changes the expression category required for arguments
in the caller. These arguments are required to be _ephemeral entire reference
expressions_, potentially being converted into such an expression if necessary,
whose storage will be dedicated-to and owned-by the function parameter.

This pattern serves the same purpose as C++'s pass-by-value when used with types
that have non-trivial resources attached to pass ownership into the function and
consume the resource. But rather than that being the seeming _default_, Carbon
makes this a use case that requires a special marking on the declaration.

## Reference expressions

_Reference expressions_ refer to _objects_ with _storage_ where a value may be
read or written and the object's address can be taken.

Reference expressions can be either _durable_ or _ephemeral_. These refine the
_lifetime_ of the underlying storage and provide safety restrictions reflecting
that lifetime. Reference expressions can also be either _entire_ or
_non-entire_, depending on whether the referenced object is known to be complete
(rather than a sub-object of another object).

### Entire reference expressions

An _entire reference expression_ is one that is statically known to refer to a
complete object. Other references are _non-entire_. Durable and ephemeral
reference expressions can both be either entire or non-entire (although
non-entire ephemeral references are rare). Unless otherwise specified, an
expression or operation that produces a reference produces a non-entire
reference.

Note that a non-entire reference expression still _might_ refer to a complete
object; the language rules just don't _guarantee_ that is does. As a result, an
entire reference can be implicitly converted to a non-entire reference (with the
same durability), because this merely discards the knowledge that the object is
complete. By the same token, there is no context that requires a non-entire
reference; only contexts that accept both, that accept only entire references,
or that don't accept references at all.

Currently, the only context that requires an entire reference is the scrutinee
of a `var` pattern, which is required to be an entire ephemeral reference (and
is [converted](#category-conversions) to that category if necessary).

> **Note:** This extends the lifetime of the reference, so it must be possible
> to determine _which_ temporary an ephemeral entire reference refers to, so
> that the implementation knows which lifetime to extend. Under the current
> language rules, this can be done statically.

> **Open question:** Should we extend the language in ways that would force that
> determination to be dynamic? For example, should we allow
> `if c then r1 else r2` to be an entire ephemeral reference expression if `r1`
> and `r2` are? As a more extreme example, should we support functions that take
> and return entire ephemeral references?

There are several kinds of expressions that produce entire references. For
example:

-   The name of an object introduced with a
    [variable binding pattern](pattern_matching.md#name-binding-patterns) (in
    other words, a name that was declared with `var <name> : <type>`) is a
    durable entire reference.
-   a member access expression `x.member` or `x.(member)` is an entire reference
    if `x` is an initializing or entire ephemeral reference expression with a
    struct or tuple type.
-   The result of materialization is an entire ephemeral reference.
-   When a [tuple pattern](pattern_matching.md#tuple-patterns) or
    [struct pattern](pattern_matching.md#struct-patterns) is matched with an
    ephemeral entire reference scrutinee, that scrutinee is destructured into
    ephemeral entire references to its elements, which are then matched with the
    corresponding subpatterns.

### Durable reference expressions

_Durable reference expressions_ are those where the object's storage outlives
the full expression and the address could be meaningfully propagated out of it
as well.

There are several contexts where durable reference expressions are required. For
example:

-   [Assignment statements](/docs/design/assignment.md) require the
    left-hand-side of the `=` to be a durable reference. This stronger
    requirement is enforced before the expression is rewritten to dispatch into
    the `Carbon.Assign.Op` interface method.
-   [Address-of expressions](#pointer-syntax) require their operand to be a
    durable reference and compute the address of the referenced object.
-   [`ref` binding patterns](pattern_matching.md#name-binding-patterns) require
    their scrutinee to be a durable reference.
-   If a function's [extended return type](#function-calls-and-returns) contains
    `ref` tags, `return` statements require the corresponding parts of the
    operand to be durable reference expressions.

There are also several kinds of expressions that produce durable references. For
example:

-   Names of objects introduced with a
    [reference binding](#binding-patterns-and-local-variables-with-let-and-var):
    `x`
-   Dereferenced [pointers](#pointers): `*p`
-   Names of subobjects through member access to some other durable reference
    expression: `x.member` or `p->member`
-   [Indexing](/docs/design/expressions/indexing.md) into a type similar to
    C++'s `std::span` that implements `IndirectIndexWith`, or indexing into any
    type with a durable reference expression such as `local_array[i]`.
-   Calls to functions whose
    [extended return types](#function-calls-and-returns) contain `ref`.

Durable reference expressions can only be produced _directly_ by one of these
expressions. They are never produced by converting one of the other expression
categories into a reference expression.

### Ephemeral reference expressions

We call the reference expressions formed through
[temporary materialization](#temporary-materialization) _ephemeral reference
expressions_. They still refer to an object with storage, but it may be storage
that will not outlive the full expression, and so it can't be used where a
durable reference is expected.

> **Future work:** The current design does not support mutating ephemeral
> references (or initializing expressions): assigning to an ephemeral reference
> is disallowed directly, and invoking mutating methods is disallowed because
> the `ref self` parameter can only bind to a durable reference. In C++ it's
> unusual but not rare to intentionally mutate a temporary, such as in a
> builder-style method chain (for example `MakeFoo().SetBar().AddBaz()`), so
> Carbon will need to provide some interop and migration target for that kind of
> code.

There is one context that requires an ephemeral reference expression in Carbon:
the scrutinee of a
[`var` pattern](#binding-patterns-and-local-variables-with-let-and-var) (which
also requires the reference to be entire).

There are only a few ways to produce an ephemeral reference expression. Most
notably:

-   The result of materialization is an entire ephemeral reference.
-   A member access expression `x.member` or `x.(member)` is an ephemeral
    reference if `x` is an initializing or ephemeral reference.
-   When a [tuple pattern](pattern_matching.md#tuple-patterns) or
    [struct pattern](pattern_matching.md#struct-patterns) is matched with an
    initializing or ephemeral reference scrutinee, that scrutinee is
    destructured into ephemeral references to its elements, which are then
    matched with the corresponding subpatterns.

## Value expressions

A value cannot be mutated, cannot have its address taken, and may not have
storage at all or a stable address of storage. Values are abstract constructs
like function input parameters and constants. They can be formed in two ways --
a literal expression like `42`, or by reading the value of some stored object.

A core goal of values in Carbon is to provide a single model that can get both
the efficiency of passing by value when working with small types such as those
that fit into a machine register, but also the efficiency of minimal copies when
working with types where a copy would require extra allocations or other costly
resources. This directly helps programmers by providing a simpler model to
select the mechanism of passing function inputs. But it is also important to
enable generic code that needs a single type model that will have consistently
good performance.

When forming a value expression from a reference expression, Carbon
[acquires](#value-acquisition) the value of the referenced object. This allows
immediately reading from the object's storage into a machine register or a copy
if desired, but does not require that. The read of the underlying object can
also be deferred until the value expression itself is used. Once an object is
bound to a value expression in this way, any mutation to the object or its
storage ends the lifetime of the value binding, and makes any use of the value
expression an error.

> Note: this is _not_ intended to ever become "undefined behavior", but instead
> just "erroneous". We want to be able to detect and report such code as having
> a bug, but do not want unbounded UB and are not aware of important
> optimizations that this would inhibit.
>
> _Open issue:_ We need a common definition of erroneous behavior that we can
> use here (and elsewhere). Once we have that, we should cite it here.

> Note: this restriction is also **experimental** -- we may want to strengthen
> or weaken it based on experience, especially with C++ interop and a more
> complete memory safety story.

Even with these restrictions, we expect to make values in Carbon useful in
roughly the same places as `const &`s in C++, but with added efficiency in the
case where the values can usefully be kept in machine registers. We also
specifically encourage a mental model of a `const &` with extra efficiency.

The actual _representation_ of a value when bound, especially across function
boundaries, is [customizable](#value-representation-and-customization) by the
type. The defaults are based around preserving the baseline efficiency of C++'s
`const &`, but potentially reading the value when that would be both correct and
reliably more efficient, such as into a machine register.

### Comparison to C++ parameters

While these are called "values" in Carbon, they are not related to "by-value"
parameters as they exist in C++. The semantics of C++'s by-value parameters are
defined to create a new local copy of the argument, although it may move into
this copy.

Carbon's values are much closer to a `const &` in C++ with extra restrictions
such as allowing copies under "as-if" and preventing taking the address.
Combined, these restrictions allow implementation strategies such as in-register
parameters.

### Polymorphic types

Value expressions and value bindings can be used with
[polymorphic types](/docs/design/classes.md#inheritance), for example:

```carbon
base class MyBase { ... }

fn UseBase(b: MyBase) { ... }

class Derived {
  extend base: MyBase;
  ...
}

fn PassDerived() {
  var d: Derived = ...;
  // Allowed to pass `d` here:
  UseBase(d);
}
```

This is still allowed to create a copy or to move, but it must not _slice_. Even
if a copy is created, it must be a `Derived` object, even though this may limit
the available implementation strategies.

> **Future work:** The interaction between a
> [custom value representation](#value-representation-and-customization) and a
> value expression used with a polymorphic type needs to be fully captured.
> Either it needs to restrict to a `const ref` style representation (to prevent
> slicing) or it needs to have a model for the semantics when a different value
> representation is used.

### Interop with C++ `const &` and `const` methods

While value expressions cannot have their address taken in Carbon, they should
be interoperable with C++ `const &`s and C++ `const`-qualified methods. This
will in-effect "pin" some object (potentially a copy or temporary) into memory
and allow C++ to take its address. Without supporting this, values would likely
create an untenable interop ergonomic barrier. However, this does create some
additional constraints on value expressions and a way that their addresses can
escape unexpectedly.

Despite interop requiring an address to implement, C++ allows `const &`
parameters to bind to temporary objects where that address doesn't have much
meaning and might not be valid once the called function returns. As a
consequence, we don't expect C++ interfaces using a `const &` to misbehave in
practice.

> **Future work:** when a type customizes its
> [value representation](#value-representation-and-customization), as currently
> specified this will break the use of `const &` C++ APIs with such a value. We
> should extend the rules around value representation customization to require
> that either the representation type can be converted to (a copy) of the
> customized type, or implements an interop-specific interface to compute a
> `const` pointer to the original object used to form the representation object.
> This will allow custom representations to either create copies for interop or
> retain a pointer to the original object and expose that for interop as
> desired.

Another risk is exposing Carbon's value expressions to `const &` parameters in
this way, as C++ allows casting away `const`. However, in the absence of
`mutable` members, casting away `const` does not make it safe to _mutate_
through a `const &` parameter (or a `const`-qualified method). C++ allows
`const &` parameters and `const` member functions to access objects that are
_declared_ `const`. These objects cannot be mutated, even if `const` is removed,
exactly the same as Carbon value expressions. In fact, these kinds of mutations
[break in real implementations](https://cpp.compiler-explorer.com/z/KMhTondaK).
The result is that Carbon's value expressions will work similarly to
`const`-declared objects in C++, and will interop with C++ code similarly well.

### Escape hatches for value addresses in Carbon

**Open question:** It may be necessary to provide some amount of escape hatch
for taking the address of values. The
[C++ interop](#interop-with-c-const--and-const-methods) above already takes
their address functionally. Currently, this is the extent of an escape hatch to
the restrictions on values.

If a further escape hatch is needed, this kind of fundamental weakening of the
semantic model would be a good case for some syntactic marker like Rust's
`unsafe`, although rather than a region, it would seem better to tie it directly
to the operation in question. For example:

```carbon
class S {
  fn ValueMemberFunction(self);
  fn RefMemberFunction(ref self: const Self);
}

fn F(s_value: S) {
  // This is fine.
  s_value.ValueMemberFunction();

  // This requires an unsafe marker in the syntax.
  s_value.unsafe RefMemberFunction();
}
```

The specific tradeoff here is covered in a proposal
[alternative](/proposals/p002006-values-variables-pointers-and-references.md#value-expression-escape-hatches).

## Initializing expressions

Storage in Carbon is initialized using _initializing expressions_. Their
evaluation takes a _result location_ as an implicit input, and produces an
initialized object at that location, although that object may still be
[unformed](#unformed-state).

The simplest form of initializing expressions are value or durable reference
expressions that are converted into an initializing expression. Value
expressions are written directly into the storage to form a new object.
Reference expressions have the object they refer to copied into a new object in
the provided storage.

**Future work:** The design should be expanded to fully cover how copying is
managed and linked to from here.

There are no syntactic contexts in Carbon that always require an initializing
expression, and no expression syntax that always produces an initializing
expression. By default, function call expressions are initializing expressions,
and correspondingly the operand of `return` is required to be an initializing
expression, but this default can be overridden by the
[function signature](#function-calls-and-returns).

Initializing expressions can also be created implicitly, when attempting to
convert an expression into an ephemeral entire reference expression
(particularly to match a `var` pattern): the expression is first converted to an
initializing expression if necessary, and then temporary storage is materialized
to act as its output, and as the referent of the resulting ephemeral reference
expression.

### Function calls and returns

The [result](#extended-types) of a function call can have an almost arbitrary
extended type. The return clause of a function signature consists of `->`
followed by an _extended return type_, an expression-like syntax that specifies
not only the type component but also the extended type of the function call's
result. `return` expressions in the function body are expected to have that
extended type, and are converted to it if necessary. When a function is declared
without a return clause, it behaves from the caller's point of view as if the
return clause were `-> ()`, but `return` statements in the function body don't
take operands (and can be omitted at the end of the function).

In the common case, the extended return type is a type expression, in which case
calls are modeled directly as initializing expressions -- they require storage
as an input and when evaluated cause that storage to be initialized with an
object. This means that when a function call is used to initialize some variable
pattern as here:

```carbon
fn CreateMyObject() -> MyType {
  return <return-expression>;
}

var x: MyType = CreateMyObject();
```

The `<return-expression>` in the `return` statement actually initializes the
storage provided for `x`. There is no "copy" or other step.

In the body of such a function, all `return` statement expressions are required
to be initializing expressions and in fact initialize the storage provided to
the function's call expression. This in turn causes the property to hold
_transitively_ across an arbitrary number of function calls and returns. The
storage is forwarded at each stage and initialized exactly once.

More generally, the syntax and semantics of an extended return type are as
follows:

-   _return-clause_ ::= `->` _extended-return-type_
-   _extended-return-type_ ::= _nesting-extended-return-type_ |
    _auto-extended-return-type_
-   _nesting-extended-return-type_ ::= _expression-extended-return-type_ |
    _proper-extended-return-type_

Extended return types can usually be nested, but syntaxes involving `auto` can
only occur at top level. We further divide nesting extended return types into
expressions and "proper" extended return types, but this is just a technical
means of avoiding formal ambiguity in the grammar; it has no greater
significance.

-   _category-tag_ ::= `val` | `ref` | `var`

These tags are used to specify "value", "non-entire durable reference", or
"initializing" expression category (respectively). Note that there is no way to
express an entire or ephemeral reference category in an extended return type.

-   _auto-extended-return-type_ ::= _category-tag_? `auto`

This denotes a primitive extended type with runtime phase and a deduced type
component. The category is determined by _category-tag_ if present, or
"initializing" otherwise.

-   _proper-extended-return-type_ ::= _category-tag_ _expression_

This denotes a primitive extended type with runtime phase, category
_category-tag_, and type "_expression_ `as type`".

-   _expression-extended-return-type_ ::= _expression_

An expression with no _category-tag_ is equivalent to "`var` _expression_".

-   _proper-extended-return-type_ ::= `(` [_expression-extended-return-type_
    `,`]\* _proper-extended-return-type_ [`,` _nesting-extended-return-type_]\*
    `,`? `)`

A tuple literal of extended return types denotes a tuple extended type whose
sub-extended-types are specified by the comma-separated elements. To avoid
formal ambiguity, this grammar rule requires at least one of the
sub-extended-types to be proper.

-   _expression-field-extended-type_ ::= _designator_ `:`
    _expression-extended-return-type_
-   _proper-field-extended-type_ ::= _designator_ `:`
    _proper-extended-return-type_
-   _field-extended-type_ ::= _field-decl_
-   _field-extended-type_ ::= _proper-field-extended-type_
-   _proper-extended-return-type_ ::= `{` [_expression-field-extended-type_
    `,`]\* _proper-extended-type_ [`,` _field-extended-type_]\* `}`

A struct literal of extended return types denotes a struct extended type whose
field names and their extended types are specified by the comma-separated field
extended types. To avoid formal ambiguity, this grammar rule requires at least
one of the field extended types to be proper.

> **Open question:** Should there be a way to specify symbolic or template phase
> in extended return types?

#### Deferred initialization from values and references

TODO: This section needs to be updated to reflect the addition of `-> val`
returns in
[proposal #5434](/proposals/p005434-ref-parameters-arguments-returns-and-val-returns.md).
This section could be replaced by a statement that initializing returns may be
replaced by value returns when that is safe and correct, moving much of this
content into a description of how value returns works.

Carbon also makes the evaluation of function calls and return statements tightly
linked in order to enable more efficiency improvements. It allows the actual
initialization performed by the `return` statement with its expression to be
deferred from within the body of the function to the caller initializer
expression if it can simply propagate a value or reference expression to the
caller that is guaranteed to be alive and available to the caller.

Consider the following code:

```carbon
fn SelectSecond(first: Point, second: Point, third: Point) -> Point {
  return second;
}

fn UsePoint(p: Point);

fn F(p1: Point, p2: Point) {
  UsePoint(SelectSecond(p2, p1, p2));
}
```

The call to `SelectSecond` must provide storage for a `Point` that can be
initialized. However, Carbon allows an implementation of the actual
`SelectSecond` function to not initialize this storage when it reaches
`return second`. The expression `second` is a name bound to the call's argument
value expression, and that value expression is necessarily valid in the caller.
Carbon in this case allows the implementation to merely communicate that the
returned expression is a name bound to a specific value expression argument to
the call, and the caller _if necessary_ should initialize the temporary storage.
This in turn allows the caller `F` to recognize that the value expression
argument (`p1`) is already valid to pass as the argument to `UsePoint` without
initializing the temporary storage from it and reading it back out of that
storage.

None of this impacts the type system and so an implementation can freely select
specific strategies here based on concrete types without harming generic code.
Even if generics were to be implemented without monomorphization, for example
dynamic dispatch of object-safe interfaces, there is a conservatively correct
strategy that will work for any type.

This freedom mirrors that of [input values](#value-expressions) where might be
implemented as either a reference or a copy without breaking genericity. Here
too, many small types will not need to be lazy and simply eagerly initialize the
temporary which is implemented as an actual machine register. But for large
types or ones with associated allocated storage, this can reliably avoid
extraneous memory allocations and other costs.

Note that this flexibility doesn't avoid the call expression materializing
temporary storage and providing it to the function. Whether the function needs
this storage is an implementation detail. It simply allows deferring an
important case of initializing that storage from a value or reference expression
already available in the caller to the caller so that it can identify cases
where that initialization is not necessary.

**References:** This addresses an issue-for-leads about
[reducing the potential copies incurred by returns](https://github.com/carbon-language/carbon-lang/issues/828).

#### Declared `returned` variable

The model of initialization of returns also facilitates the use of
[`returned var` declarations](control_flow/return.md#returned-var). These
directly observe the storage provided for initialization of a function's return.

## Unformed state

An object is _unformed_ when it has been given storage and initialized only to
an unformed representation rather than a meaningful value. A type supports an
unformed state by implementing `Core.UnformedInit` (typically through
`Core.UnformedInvalid`, `Core.UnformedNoop`, or a synthesized composite
unformed state). Aside from _delegating types_ -- `Core.MaybeUnformed(T)` and
safe adapters inheriting its state, which delegate their unformed representation
set and destruction to `T` -- an unformed state falls into one of three
categories:

-   _Invalid_ (`Core.UnformedInvalid`, or implementing `Core.UnformedInit`
    directly with `Core.IsUnformed`): the unformed representation is not a valid
    value of the type and can be detected with `Core.IsUnformed`. When an object
    is _maybe unformed_, the language tests `Core.IsUnformed` before destruction
    (skipping destruction when unformed) and evaluates the right-hand side
    before dispatching through `T as Core.AssignToUnformedWith(U)`. When an
    object is _definitely unformed_, destruction is skipped, and the
    `Core.IsUnformed` test may be skipped as well.
-   _No-op_ (`Core.UnformedNoop`, or implementing `Core.UnformedInit` directly
    without `Core.IsUnformed` for a non-composite, non-delegating type): every
    representation whose participating fields match the specified unformed value
    (with any remaining bytes arbitrary) has no-op destruction. When an object
    is _definitely unformed_, destruction may run or be skipped without changing
    program behavior or leaking resources; when it is _maybe unformed_,
    destruction runs unconditionally. Uniform assignment is provided through
    `Core.AssignUnformedWith` (synthesized for built-in types, eligible
    composites, and copy-assignable C++ types with a synthesized unformed
    state), with a destroy-then-initialize fallback in
    `Core.AssignToUnformedWith` for `Core.UnformedNoop` types.
-   _Member-wise composite_ (a composite whose unformed state is synthesized
    member-wise without whole-object `Core.IsUnformed` because at least one
    member has non-trivial `Core.IsUnformed`-checked destruction, or is itself
    such a member-wise composite): destroying an unformed or maybe-unformed
    composite destroys each member according to its own rule.

For permitted direct-initialization elisions when assigning to a _definitely
unformed_ target, see
[Simple assignment semantics](/docs/design/assignment.md#simple-assignment-semantics).

For flow-sensitive initialization checking, each place is tracked at every
program point as _definitely initialized_, _definitely unformed_, or _maybe
unformed_ (merging distinct states across control flow to _maybe unformed_),
with an _uninitialized_ flow state used only when checking generics constrained
only to `Core.DefaultOrUnformed` (in any concrete instantiation, the variable
starts either _definitely initialized_ or _definitely unformed_; merging
_uninitialized_ with _definitely initialized_ yields _uninitialized_); see
[Using an object that might be unformed](#using-an-object-that-might-be-unformed).

A type may have more than one in-memory representation for an unformed object,
and those representations may also be valid values of the type. For example,
every representation is a valid unformed representation for a type with trivial
destruction such as `i32`. Operating on an unformed object as a formed
value is an error even when its representation is that of a valid value for the
type.

The _unformed representation set_ of a type is the set of representations an
object of the type may hold while unformed. This includes both the _unformed
value_ written by `Core.UnformedInit` and the _hardened unformed value_ written
by `Core.UnformedHardenInit` when hardening is enabled.

### Declaring an unformed state

Because the language relies on a type's unformed-state invariants for sound
destruction, assignment, and field access in safe code, `Core.UnformedInit` and
the other unformed-state interfaces are declared as
[`unsafe interface`s](/docs/design/generics/details.md#unsafe-interfaces-and-implementations)
and implemented with `unsafe impl`:

```carbon
package Core;

unsafe interface UnformedInit;
class MaybeUnformed(T: UnformedInit);

// Produces an unformed representation of `Self`, initializing the fields in
// `StructT`.
unsafe interface UnformedInit {
  private let StructT: type;
  fn Op() -> MaybeUnformed(Self);
}

unsafe interface IsUnformed;

// Specifies a constant unformed representation that is not a valid value of
// `Self` and can be detected by `IsUnformed`.
unsafe interface UnformedInvalid {
  require impls IsUnformed;
  private let StructT: type;
  private let Value: StructT;
}

// Specifies a constant unformed representation that has a no-op destructor.
unsafe interface UnformedNoop {
  require impls UnformedInit;
  private let StructT: type;
  private let Value: StructT;
}
```

`StructT` is a struct type whose field names are a subset of `Self`'s, and whose
field types are either [compatible](/docs/design/classes.md#compatible-types) or
[unsafe-compatible](/docs/design/classes.md#unsafe-adapters) with the
corresponding fields of `Self`. It specifies which fields of `Self` are
initialized in the unformed state; any other fields are not guaranteed to be
initialized. `Op`
produces an unformed object by initializing those fields in place (using a
built-in `unsafe as` conversion from `StructT` to `Core.MaybeUnformed(Self)`).
An `unsafe impl` must ensure that every formed or unformed value of a
participating field is valid at its `StructT` type. Because
`Core.MaybeUnformed(Self)` exposes participating fields as read-only
(non-modifiable without `unsafe as`; exact syntax provisional pending place-set
mutability) with their types from `StructT`, and both
converting between `StructT` and `Core.MaybeUnformed(Self)` and defining
`StructT` require `unsafe`, allowing unsafe-compatible field types in `StructT`
cannot expose an unformed value as formed in safe code.

For composite types that do not customize `Core.UnformedInit` -- tuples,
structs, arrays, and `final`
[nominal data classes](/docs/design/classes.md#nominal-data-classes) with no
vtable and no custom `Core.Destroy` implementation -- an unformed state is
synthesized member-wise by the compiler when all members implement
`Core.UnformedInit` (and member-wise `Core.UnformedHardenInit` when any member
has hardening), without requiring `unsafe impl`:

-   Empty structs `{}`, empty tuples `()`, and zero-length arrays `array(T, 0)`
    always automatically implement `Core.UnformedNoop` (and
    `Core.AssignUnformedWith`).
-   Non-empty composites whose members all have no-op unformed destruction
    (implement `Core.UnformedNoop`, are delegating types, have trivial
    destruction, or have direct no-op `Core.UnformedInit` without
    `Core.IsUnformed`) automatically get a no-op unformed state:
    `Core.UnformedNoop` when every member's unformed value is a compile-time
    constant (such as `Core.UnformedNoop`, delegating types whose underlying
    `UnformedInit.Op` is constant, or `Core.UnformedInvalid` members with
    trivial destruction), otherwise direct `Core.UnformedInit` without
    `Core.IsUnformed`. Otherwise (when at least one member has non-trivial
    `Core.IsUnformed`-checked destruction, or is itself such a member-wise
    composite), the compiler synthesizes a member-wise `Core.UnformedInit`
    `impl` without whole-object `Core.IsUnformed`, and destroying the composite
    destroys each member according to its own rule.
-   Eligible non-empty composites (without self-referential member
    relationships) also automatically implement `Core.AssignUnformedWith(Self)`
    member-wise whenever every member `M` implements
    `Core.AssignToUnformedWith(M)` and `Core.Copy` (generalizing to `Core.Move`
    or `Core.Copy` once move semantics are specified), so _maybe unformed_
    member-wise composites without whole-object `Core.IsUnformed` or
    `Core.UnformedNoop` remain assignable through `Core.AssignToUnformedWith`.
-   `Core.MaybeUnformed(Composite)` exposes read-only `Core.MaybeUnformed(M)`
    access uniformly for every member `M` (preserving checked-generic
    substitution; nominal classes wanting unnested `Core.MaybeUnformed(U)`
    access declare an explicit `StructT`).

Safe adapters (`adapt T;` or `extend adapt T;`) that are `final`, have no
vtable, and declare no custom `Core.Destroy` implementation inherit `T`'s exact
unformed and hardened state automatically and cannot define a conflicting custom
unformed state; safe adapters with a custom `Core.Destroy` implementation do not
inherit `T`'s unformed state, and customizing unformed state on an adapter
requires `unsafe adapt T;`.
Custom implementations of the unformed-state interfaces are restricted to
`final` classes without a vtable (`base` classes, `abstract` classes, and
classes with a vtable are disallowed).

`StructT` (along with `Value` on `Core.UnformedInvalid` and `Core.UnformedNoop`)
is a
[`private` interface member](/docs/design/generics/details.md#private-interface-members):
implementing types in any library can define it in an `unsafe impl`, while
outside the library declaring the interface it is not exposed in name lookup,
`where` constraints, or `extend` declarations, keeping private field names,
types, and unformed values encapsulated.

Most types implement one of the two mutually exclusive interfaces
`Core.UnformedInvalid` or `Core.UnformedNoop` (types cannot mix overlapping
`Core.UnformedNoop` type structures with `Core.UnformedInvalid` or
`Core.IsUnformed`; use direct `Core.UnformedInit` with consistent
`Core.IsUnformed` on any overlap, or disjoint type structures, instead). At the
first declaration of each `Core.UnformedInvalid` or `Core.UnformedNoop` `impl`,
the compiler declares a synthesized `Core.UnformedInit` `impl` and completes it
at the triggering `impl`'s closing `}` (any user `unsafe impl ... as
Core.UnformedInit` matching that normalized header is a conflict, not a
redeclaration or definition). It inherits `final` and `forall`, joins the same
enclosing
`[final] match_first` block at the triggering arm's position (matching
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md)'s
out-of-line timing and allowing mixed synthesized and direct arms), and
provides a compile-time-evaluable `Op` returning
`Value unsafe as Core.MaybeUnformed(Self)` (synthesizing per type avoids
conflicts with direct `Core.UnformedInit` `impl`s and keeps `StructT` static for
parameterized types):

-   `Core.UnformedInvalid` (and direct `Core.UnformedInit` with
    `Core.IsUnformed`) specifies a representation that is not a valid value of
    the type and can be detected by `Core.IsUnformed`. `StructT` must be
    non-empty and have non-zero size; every constant non-`MaybeUnformed`
    participating field in `StructT` (and in `Core.UnformedHarden.StructT` when
    present) must have trivial destruction; and any participating field whose
    `StructT` type is compatible (rather than only unsafe-compatible) with its
    declared type on `Self` must be `private`.
-   `Core.UnformedNoop` (and direct `Core.UnformedInit` without
    `Core.IsUnformed`, excluding delegating types) specifies a representation
    whose destruction is a no-op. The compiler enforces that every
    non-participating field, any non-polymorphic base subobject, and the adapted
    type of an `unsafe adapt T;` declaration has trivial destruction, and that
    every participating field's declared type on `Self` (not only its `StructT`
    type) is a delegating type, implements `Core.UnformedNoop` (or direct
    `Core.UnformedInit` without `Core.IsUnformed`, excluding member-wise
    synthesized composites containing non-trivial `Core.IsUnformed` members), or
    has trivial destruction (with `StructT = {}` and `Value = {}`, `Self` must
    have trivial destruction and no custom `Core.Destroy`). All interface
    queries performed by these structural checks, member-wise composite
    synthesis, safe-adapter inheritance, and `Core.IsUnformed` synthesis are
    poisoned on both present and absent results (for both concrete and symbolic
    queries, including present-to-absent transitions) under the
    [`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations).
    Uniform assignment on unformed and maybe-unformed targets is provided
    through
    [`Core.AssignUnformedWith`](/docs/design/assignment.md#simple-assignment-semantics).

Implementations of all six unformed-state interfaces (`Core.UnformedInit`,
`Core.UnformedInvalid`, `Core.UnformedNoop`, `Core.IsUnformed`,
`Core.UnformedHardenInit`, and `Core.UnformedHarden`) must be
[anchored](/docs/design/generics/details.md#orphan-rule) by the root of `Self`,
never only by a type argument (or, for a built-in root type, declared in a
single `Core` file). As a result, overlapping `Core.UnformedNoop` with
`Core.UnformedInvalid` or `Core.IsUnformed` is locally diagnosed in one file,
and other files cannot add hardening implementations; generic code should
constrain parameters with `Core.UnformedInit` or `Core.IsUnformed` rather than
`Core.UnformedInvalid` or `Core.UnformedNoop`.

### Detecting an unformed state

A type whose unformed state is an invalid representation implements
`Core.IsUnformed` to test whether an object is currently unformed:

```carbon
package Core;

// Tests whether `self` is in an unformed representation of `Self`.
unsafe interface IsUnformed {
  require impls UnformedInit;
  fn Op(self: MaybeUnformed(Self)) -> bool;
}
```

`Op` takes its `self` parameter as `Core.MaybeUnformed(Self)` so that it can be
called on an object that might be unformed. It tests for membership in the
unformed representation set rather than equality with a single unformed value,
so it recognizes both the normal and hardened unformed values.

Synthesis of `Core.IsUnformed` for a root type (the class or built-in type
constructor at the root of `Self`) is all-or-nothing:

-   If any prior visible custom `Core.IsUnformed` `impl` exists for that root
    type, synthesis is suppressed for that root type (every
    `Core.UnformedInvalid` `impl` on it must satisfy `require impls IsUnformed;`
    through custom `impl`s, whose `unsafe impl` contract includes matching
    `UnformedInit`'s priority across overlapping `impl`s).
-   Otherwise, at the first declaration of each `Core.UnformedInvalid` `impl`,
    the compiler declares a synthesized `Core.IsUnformed` `impl` with the same
    `final` modifier, `forall` clause, and enclosing `[final] match_first` arm
    position (paralleling synthesized `Core.UnformedInit`). Declaring any custom
    `Core.IsUnformed` `impl` for that root type later in the file, or having any
    direct `Core.UnformedInit` `impl` that overlaps a `Core.UnformedInvalid`
    `impl` with synthesized `Core.IsUnformed`, is a compile-time error.

For a type relying on synthesized `Core.IsUnformed`, the `Core.UnformedInvalid`
and any `Core.UnformedHarden` or `Core.UnformedHardenInit` definitions must also
appear in the file that declares the root type (never deferred to an
`.impl.carbon` file). Any
`Core.UnformedHarden` definition must appear after `Core.UnformedInvalid`'s
first declaration (forward-declaring `Core.UnformedHarden` earlier in the file
is permitted per
[#5168](/proposals/p005168-forward-impl-declaration-of-an-incomplete-interface.md)),
and all definitions must complete before `Core.IsUnformed` synthesis completes
-- the earlier of the first point where `Core.IsUnformed.Op`'s definition is
required (such as compile-time evaluation) and the end of the declaring file
(optional pre-flow witness lookup does not complete synthesis). A later
overlapping hardening declaration or deferred definition in the file is an
error. Synthesis eligibility is verified when those `impl`s complete and
succeeds only when:

-   `Core.UnformedInvalid.StructT` is non-empty and has non-zero size,
-   every field of `Core.UnformedInvalid.StructT` has a unique object
    representation (no padding bits and bitwise value equivalence), uses
    built-in or synthesized `Core.Eq` (no user-defined `Core.Eq` transitively),
    and has neither `Core.MaybeUnformed(...)` nor raw storage as either its
    `StructT` type or its declared field type on `Self`, and
-   either no hardening `impl` overlaps the `Core.UnformedInvalid` `impl`, or a
    single overlapping `Core.UnformedHarden` `impl` matches its normalized
    header before `as` (including enclosing generic class parameters and
    equivalent `forall` constraints, with no overlapping direct
    `Core.UnformedHardenInit` `impl`) and its `StructT` fields meet the same
    requirements.

The synthesized `Core.IsUnformed.Op` compares
`(self unsafe as UnformedInvalid.StructT) == UnformedInvalid.Value`
[field-wise](/docs/design/classes.md#data-classes); when a qualifying
`Core.UnformedHarden` `impl` is present, it checks `UnformedInvalid.Value`
before `UnformedHarden.Value` using mandatory left-to-right short-circuiting
`or`, and within the hardened check compares `UnformedInvalid.StructT` fields
before hardened-only fields using mandatory left-to-right short-circuiting
`and`. In any ineligible case -- including floats, padded types,
`Core.MaybeUnformed` or raw-storage fields, missing or user-defined `Core.Eq`,
or ineligible hardening -- synthesis fails with a compile-time error, and the
type must forward-declare a custom `Core.IsUnformed` before the root type's
first `Core.UnformedInvalid`, and define it with `unsafe impl`.
`Core.MaybeUnformed(T)` itself does not implement `Core.IsUnformed` (because an
unformed `T` is a valid value of `Core.MaybeUnformed(T)`, so forwarding
`Core.IsUnformed` would make `.Some(unformed)` indistinguishable from `.None`
in `Core.Optional(Core.MaybeUnformed(T))`); callers holding a
`value: Core.MaybeUnformed(T)` call `value.(T.impl(Core.IsUnformed.Op))()`.
Having no side effects (so the compiler may elide or duplicate calls) and
returning `true` for every representation in the unformed representation set and
`false` for every formed value are safety requirements of the `unsafe impl`;
violating them causes undefined behavior.

When destroying an object that is not statically known to be formed:

-   When the object is _maybe unformed_:
    -   If the type implements `Core.IsUnformed`, destruction is skipped when
        `Core.IsUnformed` returns `true` (when the type has trivial destruction,
        skipping it has no effect and `Core.IsUnformed.Op` has no side effects,
        so both the `Core.IsUnformed` test -- even if non-trivial -- and
        destruction can be elided).
    -   For a composite type whose unformed state is synthesized member-wise
        without whole-object `Core.IsUnformed`, destruction destroys each member
        according to its own rule.
    -   Otherwise (for `Core.UnformedNoop` or direct `Core.UnformedInit` without
        `Core.IsUnformed`), destruction runs unconditionally.
-   When the object is _definitely unformed_: as a permitted elision of the
    _maybe unformed_ rule above, destruction is skipped unconditionally for
    `Core.IsUnformed` types (without calling `Core.IsUnformed` or destroying the
    object), may either run or be skipped for `Core.UnformedNoop` or direct
    no-op `Core.UnformedInit` types without `Core.IsUnformed`, and applies per
    member for member-wise synthesized composites.
-   For an object of static type `Core.MaybeUnformed(T)` (which requires
    `T: Core.UnformedInit`), destruction always follows the _maybe unformed_
    rule above, as long as the object holds either a formed `T` or a
    representation in `T`'s unformed representation set.

In generic code constrained only to `Core.UnformedInit` (without
`Core.IsUnformed`), destruction selects for each instantiation among the
`Core.IsUnformed` path, the member-wise composite path, and the
`Core.UnformedNoop`/direct no-op `Core.UnformedInit` path (using _definitely
initialized_ as the initial state for that instantiation when concrete `T`
selected `Core.Default` through `Core.DefaultOrUnformed`, with normal flow
transitions still applying afterward), while assignment on unformed or
maybe-unformed targets dispatches through `T as Core.AssignToUnformedWith(U)`.

### Hardening an unformed state

In [build modes](/docs/design/safety/README.md#build-modes) with hardening
enabled (such as the release build mode), the compiler applies baseline
initialization hardening to objects left unformed by the language. A type can
also customize the representation used when hardening by implementing the
`unsafe interface` `Core.UnformedHarden` or `Core.UnformedHardenInit`, which
parallel `Core.UnformedInvalid` and `Core.UnformedInit` (with each
`Core.UnformedHarden` `impl` synthesizing a `Core.UnformedHardenInit` `impl`
with the same timing, user-conflict, `final`, `forall`, and enclosing
`[final] match_first` arm-position rules as synthesized `Core.UnformedInit`
above):

```carbon
package Core;

// Produces a hardened unformed representation of `Self`, initializing the
// fields in `StructT`.
unsafe interface UnformedHardenInit {
  require impls UnformedInit;
  private let StructT: type;
  fn Op() -> MaybeUnformed(Self);
}

// Specifies a constant hardened unformed representation of `Self`.
unsafe interface UnformedHarden {
  require impls UnformedInit;
  private let StructT: type;
  private let Value: StructT;
}
```

The hardened `StructT` has the same restrictions (including trivial destruction
on constant non-`MaybeUnformed` participating fields for `Core.UnformedInvalid`
types) and built-in `unsafe as` conversion with `Core.MaybeUnformed(Self)` as
`UnformedInit.StructT`, and must be a superset of `UnformedInit.StructT`'s
fields (for every overlapping same-file `Core.UnformedInit` `impl` selectable on
a shared instantiation, verified once both `impl`s are complete), since
hardening may initialize additional fields, never fewer. Any automatic fill
performed by the compiler must leave every byte of the resulting object storage
deterministically initialized -- including padding and bytes that `Value` or
`Op` leaves indeterminate -- without overwriting any byte initialized by `Value`
or `Op`, so `Core.IsUnformed` still recognizes the object and `Op`'s invariants
hold. For Carbon-defined runtime `Op` (including out-of-line definitions and
synthesized
[C++ `UnformedInit.Op`](/proposals/p007640-reworking-unformed-state.md#c-types-and-unformed-state)),
hardened unformed initialization invokes a hardened entry point or lowering that
pre-fills target storage and preserves pre-filled bytes across all indeterminate
stores, copies, and returns (including by copy or in registers); bytes written
inside a separately compiled opaque C++ constructor require an equivalent
guarantee from that C++ translation unit (for example, matching initialization
hardening where applicable). Hardening applies only when the language leaves an
object unformed or uninitialized, not to fully formed objects or to explicit
calls to `Core.UnformedInit.Op`.

Maintaining consistency between the hardened value and the type's unformed-state
category is a safety requirement of the `unsafe impl` (with undefined behavior
if violated, though violations detectable during compile-time evaluation may be
diagnosed on a best-effort basis):

-   A type implementing `Core.UnformedInvalid` must harden to an invalid
    representation that is in the unformed representation set and recognized by
    `Core.IsUnformed` (in every build mode, since hardening may vary across
    packages, libraries, or source files in the same program).
-   A type implementing `Core.UnformedNoop` must harden to a representation
    whose destruction is also a valid no-op (and compatible with any
    `Core.AssignUnformedWith` implementation).

When an unformed, maybe-unformed, or _uninitialized_ place can escape (through a
pointer, reference, or escaping `Core.MaybeUnformed(T)` initializer) or reach
any `unsafe as` cast, an explicit non-`const` C++ `T&`/`T*` call in permissive
Carbon, or another unchecked formed use in permissive Carbon, initialization
hardening is applied at the reaching unformed
initialization sites rather than mutating a possibly formed object at the
escape, cast, or use site.

> **Future work:** Specify how the compiler determines which unformed
> initialization sites require initialization hardening (both within a function
> and across call boundaries, including whether runtime explicit calls to
> `T.impl(Core.UnformedInit.Op)()` should participate in flow-sensitive
> hardening while compile-time `Value` constants remain unhardened) once the
> memory safety model's flow-sensitive checking and safety effects are
> finalized.

### Declaring a variable with no initializer

The prelude defines `Core.DefaultOrUnformed` to select between default
initialization and unformed initialization without forming
`Core.MaybeUnformed(T)` when `T` implements only `Core.Default`. It is an error
to implement `Core.DefaultOrUnformed` outside its `final match_first` block in
`Core`:

```carbon
package Core;

// Produces a formed default value of `Self`. After stripping any leading
// `const`/`partial` qualifiers, the evaluated type structure of `Self` must
// have a concrete non-`MaybeUnformed` root type (a type parameter, associated
// type, or `MaybeUnformed(...)` is rejected at its declaration).
interface Default {
  fn Op() -> Self;
}

// Selects `Default` if implemented, otherwise `UnformedInit`, for local
// uninitialized `var` declarations.
interface DefaultOrUnformed {
  require impls Destroy;
  let ResultT: Destroy;
  fn Op() -> ResultT;
}

final match_first {
  impl forall [T: Default & Destroy] T as DefaultOrUnformed {
    where ResultT = T;
    fn Op() -> T { return T.impl(Default.Op)(); }
  }

  impl forall [T: UnformedInit & Destroy] T as DefaultOrUnformed {
    where ResultT = MaybeUnformed(T);
    fn Op() -> MaybeUnformed(T) { return T.impl(UnformedInit.Op)(); }
  }
}
```

After stripping any leading `const`/`partial` qualifiers, the evaluated
[type structure](/docs/design/generics/details.md#type-structure-of-an-impl-declaration)
of `Self` on any `impl` of `Core.Default` must have a concrete
non-`Core.MaybeUnformed` root type (rejecting a type parameter `?`, associated
type, or `Core.MaybeUnformed(...)` as the root of `Self` at its declaration;
because `Core.Default` has no extra type parameters, the orphan rule already
prohibits blanket `impl`s with type structure `impl ? as Core.Default` in other
libraries, so this rejects no valid blanket `impl`s). Because
`Core.DefaultOrUnformed` is used only
for local `var x: T;` declarations, it declares `require impls Destroy;` and
constrains `let ResultT: Destroy;` directly (leaving `Core.Default` and
`Core.UnformedInit` themselves without a `Core.Destroy` requirement, and relying
on `Core.MaybeUnformed(T)` implementing `Core.Destroy` when
`T: Core.UnformedInit & Core.Destroy`). A generic function constrained to
`Core.DefaultOrUnformed` therefore destroys a local variable that exits scope
while still in the _uninitialized_ state through `ResultT`'s `Core.Destroy`
witness -- running formed `T`'s `Core.Destroy` in the `Core.Default` `impl` and
`Core.MaybeUnformed(T)`'s `Core.Destroy` (which handles unformed objects) in the
`Core.UnformedInit` `impl` -- without forming `Core.MaybeUnformed(T)` (and uses
`T`'s `Core.Destroy` once _definitely initialized_).

The `Core.DefaultOrUnformed` fallback to `Core.UnformedInit` applies only to
**local** `var x: T;` declarations inside function bodies (including
`returned var`), where flow-sensitive checking tracks initialization before use.
Non-local variables (package-scope global variables and `static var` member
variables) without an initializer require `T impls Core.Default`; otherwise they
must
provide an explicit initializer or be declared explicitly as
`Core.MaybeUnformed(T)` (when `T: Core.UnformedInit`, initialized with
`T.impl(Core.UnformedInit.Op)()` plus hardening when enabled, so all readers see
the static `Core.MaybeUnformed(T)` type).

When a local `var x: T;` declaration inside a function body omits its
initializer:

-   If `T` (after stripping any leading `const`/`partial` qualifiers) has the
    form `Core.MaybeUnformed(U)`, `x` always invokes
    `U.impl(Core.UnformedInit.Op)()` (or `Core.UnformedHardenInit.Op()` plus any
    automatic fill when [hardening](#hardening-an-unformed-state) applies),
    never `Core.Default`, and starts in the _definitely unformed_ state.
-   Otherwise, type checking requires `T impls Core.DefaultOrUnformed`
    (otherwise the declaration is invalid), and initializes `x`'s storage in
    place by calling `T.impl(Core.DefaultOrUnformed.Op)()` -- except that when
    the `UnformedInit` `impl` is selected and
    [hardening](#hardening-an-unformed-state) applies, the compiler initializes
    `x` with `Core.UnformedHardenInit.Op()` (if implemented) plus any automatic
    fill instead.
-   For flow-sensitive initialization checking of a non-`MaybeUnformed` local
    `var x: T;`: if `T impls Core.Default` holds statically, `x` starts in the
    _definitely initialized_ state; if `T` is a concrete type implementing
    `Core.UnformedInit` without `Core.Default`, `x` starts in the _definitely
    unformed_ state; if `T` is a symbolic (generic or dependent) type that
    statically satisfies `Core.UnformedInit` without statically satisfying
    `Core.Default`, `x` starts in the _maybe unformed_ state (since a concrete
    instantiation may implement `Core.Default`); and if only
    `T impls Core.DefaultOrUnformed` holds statically, `x` starts in the
    _uninitialized_ state.

When `T` is a generic parameter, unconstrained `T: type` is rejected, whereas
`T: Core.Default & Core.Destroy`, `T: Core.UnformedInit & Core.Destroy`, and
`T: Core.DefaultOrUnformed` (which implies `Core.Destroy`) are accepted. When
`T` is constrained to `Core.UnformedInit & Core.Destroy` (without statically
satisfying `Core.Default`) or only to `Core.DefaultOrUnformed`, flow-sensitive
checking uses the _maybe unformed_ or _uninitialized_ start state -- where
_maybe unformed_ rejects direct formed uses until initialized (by assignment or
an initialization safety effect) in strict Carbon even when `T: Core.IsUnformed`
(without `unsafe as T`), while permissive Carbon permits them without
`unsafe as T` (guarded by an implicit fail-stop check when
`T impls Core.IsUnformed` holds statically, and otherwise unchecked with
initialization hardening), and _uninitialized_ rejects direct formed uses in
both modes (without `unsafe as T`) until assigned and cannot convert to
`Core.MaybeUnformed(T)` -- and requires `T impls Core.AssignToUnformedWith(U)`
(for `T: Core.UnformedInit`) or `T impls Core.AssignDefaultOrUnformedWith(U)`
(only when `x` is in the _uninitialized_ state) for assignment before `x` is
known to be formed. For **both** `T: Core.UnformedInit` (without statically
satisfying `Core.Default`) and `T: Core.DefaultOrUnformed`, the
`Core.DefaultOrUnformed` `impl` selected for a concrete `T` determines `x`'s
**initial** state for that instantiation: instantiating either generic with a
concrete type that implements `Core.Default` initializes `x` with
`Core.Default.Op()` in the _definitely initialized_ state (running `T`'s
`AssignWith` and destruction as formed while `x` remains initialized, and
applying normal _maybe unformed_ rules if `x` later transitions to _maybe
unformed_), while instantiating it with a `Core.UnformedInit`-only type
initializes `x` in the _definitely unformed_ state and executes the unformed
assignment and destruction paths (with _definitely unformed_ elisions
permitted).

### Using an object that might be unformed

`Core.MaybeUnformed(T)` is the type of an object of type `T` that might be in an
unformed state, and is only valid when `T` implements `Core.UnformedInit`
(uninitialized storage for arbitrary types uses raw storage instead). It is a
generic class in `Core` (`class MaybeUnformed(T: UnformedInit)`) adapting a
compiler-internal representation with
[unsafe adapter](/docs/design/classes.md#unsafe-adapters) semantics, so it has
the same object representation as `T`, while using a value representation that
preserves all bits of the object representation (such as a pointer to the
original object, like `const ref`, when `T`'s value representation does not). As
a normal generic class, `Core.MaybeUnformed` is non-idempotent (`Core.MaybeUnformed(Core.MaybeUnformed(T))`
is a distinct nested class) and places `T` in a deducible position in `impl
forall` declarations and generic signatures without breaking checked-generic
substitution. `Core.MaybeUnformed(T)` provides `final` implementations of
`Core.UnformedInit` (with `StructT = {}`, exposing no fields directly on
`Core.MaybeUnformed(Core.MaybeUnformed(T))`) and `Core.UnformedHardenInit` (when
`T` does, also with `StructT = {}`) by delegating to `T`; its `Core.Destroy`,
`Core.SubobjectDestroy`, and `Core.TrivialDestroy` implementations are defined
in [`Core.SubobjectDestroy`](#coresubobjectdestroy). It does not implement
`Core.IsUnformed`, `Core.UnformedInvalid`, or `Core.UnformedNoop`, and because
its root is declared in `Core`, other files cannot implement any of the six
unformed-state interfaces for it.

Two types _share an exact unformed state_ when they are related by the
equivalence relation generated by identical types, `final` safe adapters without
a vtable or custom `Core.Destroy` (inheriting the same unformed and hardened
state), built-in pointers to
[compatible](/docs/design/classes.md#compatible-types) types, and compatible
`Core.MaybeUnformed` types. Two `Core.MaybeUnformed` types
`Core.MaybeUnformed(X)` and `Core.MaybeUnformed(Y)` are compatible if and only
if `X` and `Y` share an exact unformed state.

> **Open question:** Spelling `Core.MaybeUnformed` as a non-idempotent generic
> class is provisional; a future proposal could revisit spelling it as a keyword
> qualifier. See
> [#7640: Reworking unformed state](/proposals/p007640-reworking-unformed-state.md#coremaybeunformedt).

`Core.MaybeUnformed(T)` exposes only the fields that participate in the unformed
state (preserving access control, with their types from `StructT` as read-only
fields, non-modifiable without `unsafe as` rather than `const`-qualified field
types -- mutating them requires using `unsafe as` to gain mutable access to a
read-only field, with exact syntax provisional pending place-set mutability --
for both `Core.UnformedInvalid` and `Core.UnformedNoop`
types) and member functions that opt in by declaring `self` with type
`Core.MaybeUnformed(Self)`, matching the opt-in model of the
[partial class type](/docs/design/classes.md#partial-class-type).

When `T` implements `Core.UnformedInit`, the language provides a built-in
category-preserving conversion from `T` to `Core.MaybeUnformed(T)` for
initializing expressions, value expressions when `T`'s value representation
preserves all bits of its object representation, read-only (`const`) references,
and non-escaping mutable reference function-call arguments (the latter two
subject to the [exact-unformed-state check](#exact-unformed-state-check)).
Forming a mutable `Core.MaybeUnformed(T)*` pointer from `T` (including
`&(x unsafe as Core.MaybeUnformed(T))` and `T*` -> `Core.MaybeUnformed(T)*`),
binding a local mutable `ref Core.MaybeUnformed(T)` alias to `T`, or converting
any untracked or ineligible mutable reference to `Core.MaybeUnformed(T)`
requires `unsafe as`. For copyable types (`T: Core.Copy & Core.UnformedInit`,
avoiding duplicating non-copyable values), `Core` also provides a `final`
`T as Core.ImplicitAs(Core.MaybeUnformed(T))` blanket `impl` (leaving identity
`T as Core.ImplicitAs(T)` non-`final` and, per
[#5337](/proposals/p005337-interface-extension-and-final-impl-update.md),
precluding cross-file `final impl` declarations of `Core.ImplicitAs` whose
destination overlaps `Core.MaybeUnformed(?)`).

Static types, overload resolution, argument deduction, and interface witness
resolution are all performed before any flow-sensitive initialization checking:

-   Simple assignment resolves `T as Core.AssignToUnformedWith(U)` (required)
    for static `Core.MaybeUnformed(T)`, only `T as Core.AssignWith(U)` for
    untracked non-`MaybeUnformed` `T` targets, and `T as Core.AssignWith(U)`
    plus an optional lookup (without error when absent) of
    `T as Core.AssignToUnformedWith(U)` (when `T` statically satisfies
    `Core.UnformedInit`) or `T as Core.AssignDefaultOrUnformedWith(U)` (when `T`
    statically satisfies `Core.DefaultOrUnformed` without statically satisfying
    `Core.Default` or `Core.UnformedInit`) for statically tracked
    non-`MaybeUnformed` `T` targets.
-   Any statically available `Core.IsUnformed` witness (for destruction or
    permissive Carbon fail-stop checks) is resolved optionally (without error
    when absent, and without completing deferred `Core.IsUnformed.Op` synthesis)
    before flow checking; similarly, compiler unformed-initialization sites
    unconditionally perform an optional pre-flow lookup of
    `Core.UnformedHardenInit` (without error when absent) regardless of build
    mode so hardened and unhardened builds accept and reject the same files.
-   Both the guard queries (`Core.Default`, `Core.UnformedInit`,
    `Core.DefaultOrUnformed`) and these optional pre-flow lookups poison later
    `impl`s in the same file on both present and absent results (for both
    concrete and symbolic queries, including present-to-absent transitions)
    under the
    [`impl` declaration coherence rules](/docs/design/generics/details.md#declaring-implementations)
    (so out-of-line unformed-state, `Default`, and `AssignUnformedWith` `impl`s
    must be forward-declared before earlier statically tracked operations in the
    same file, including inline method bodies).

Destruction (without statically satisfying `Core.IsUnformed`) and hardening
(when enabled, selecting concrete `T`'s `Core.UnformedHardenInit` if present) in
`T: Core.UnformedInit` or `Core.DefaultOrUnformed` generics select for each
instantiation, independent of flow-sensitive checking. Flow-sensitive checking
then selects between the assignment witnesses, inserts any required
`Core.IsUnformed` checks, and diagnoses invalid uses. A variable declared with a
non-`MaybeUnformed` type `T` has static type `T` throughout its scope; direct
formed uses include reading its value, passing it as a `ref T` argument, taking
its address `&x` (which always has static type `T*`), and executing `return
var;` on a `returned var` of non-`MaybeUnformed` type `T` (which cannot be
bypassed directly with `unsafe as T` per
[`returned var`](/docs/design/control_flow/return.md#returned-var)):

-   When flow-sensitive checking proves the place is _definitely initialized_,
    it may be used directly as a `T` with no runtime check.
-   When flow-sensitive checking proves the place is _definitely unformed_ (or
    _uninitialized_), using it directly as a formed `T` is a compile-time error
    unless bypassed with
    [`unsafe as T`](/docs/design/expressions/as_expressions.md#unsafe-as-expressions)
    (or, for a _definitely unformed_ place in
    [permissive Carbon](/docs/design/safety/README.md#safety-modes), passed to
    an explicit non-`const` C++ `T&` or `T*`
    [parameter](/proposals/p007640-reworking-unformed-state.md#passing-unformed-objects-into-c-code)
    -- never the object parameter `self` / `this` -- treated as a potential
    output parameter).
-   When the place is _maybe unformed_, using it directly as a formed `T` is a
    compile-time error in
    [strict Carbon](/docs/design/safety/README.md#safety-modes) for all types --
    regardless of whether `T` implements `Core.IsUnformed` -- unless bypassed
    with `unsafe as T`. In permissive Carbon, a direct formed use of the place
    itself within the current function (including reads such as `Use(self.f)`,
    `ref T` arguments, `&x`, and `return var;`, as opposed to implicitly letting
    a temporarily unformed `T` field become observable on return or through a
    call with transitive access to its enclosing object) is permitted without
    `unsafe as T` for all types. When `T impls Core.IsUnformed` holds
    statically, the use is guarded by an implicit local fail-stop
    `Core.IsUnformed` check (unless bypassed with `unsafe as T` or passed to an
    explicit non-`const` C++ `T&` or `T*` parameter -- never `self` / `this` --
    which skips the check beforehand). A passing implicit check does not change
    the flow state; the place remains _maybe unformed_. Permissive Carbon
    includes this implicit check because `Core.IsUnformed` has no side effects
    and the check is local to the function, so optimizers may elide redundant
    checks when no intervening operation can modify the place (including through
    an alias). When `T impls Core.IsUnformed` does not hold statically
    (including member-wise composites without whole-object `Core.IsUnformed`),
    the use is unchecked and relies on initialization hardening at the unformed
    initialization sites that can reach it.
-   While _definitely unformed_ or _maybe unformed_, the place may be assigned
    to (when `T impls Core.AssignToUnformedWith(U)`), destroyed, converted to
    `Core.MaybeUnformed(T)` using the built-in reference conversion (read-only,
    including to bind a `Core.MaybeUnformed(T)` value parameter, or a
    non-escaping mutable `ref` call argument, subject to the
    [exact-unformed-state check](#exact-unformed-state-check) -- never
    `Core.ImplicitAs` or forming a `T` value expression, which require a formed
    `T`), or cast to a [compatible](/docs/design/classes.md#compatible-types)
    type either: (a) sharing an exact unformed state with the place, solely as
    the operand of such an assignment or `Core.MaybeUnformed` conversion (not
    `&` or formed reads), or (b) to `Core.MaybeUnformed(X)` from a delegating
    safe adapter (or generic `Core.DefaultOrUnformed` type, also permitted when
    _uninitialized_) compatible with `Core.MaybeUnformed(X)` (where read-only
    uses preserve the place's state and mutable uses transition it to
    _definitely initialized_ per
    [Target formed type and flow-state updates](#target-formed-type-and-flow-state-updates)).
    Safe member-by-member initialization is permitted only on a
    _definitely unformed_ place of a member-wise synthesized composite (tuples,
    structs, arrays with built-in constant-index element tracking, and `final`
    nominal data classes with no vtable and no custom `Core.Destroy`
    implementation), with per-member early-exit destruction and disallowing
    whole-object `Core.MaybeUnformed(T)` conversion while members have mixed
    states.

Any operation that creates an untracked mutable alias or performs a partial
write on a place whose declared type implements `Core.UnformedInit` (such as
mutating a place that is not _definitely initialized_ through `x unsafe as T`,
forming a mutable `Core.MaybeUnformed(T)*` pointer or local mutable `ref
Core.MaybeUnformed(T)` alias with `unsafe as`, passing a non-escaping `ref
Core.MaybeUnformed(T)` argument without an initialization effect, or mutating a
participating `StructT` field on a `Core.MaybeUnformed(T)` place after using
`unsafe as` to gain mutable access to a read-only field) transitions the place
to _maybe unformed_ (except in the adapter case in
[Target formed type and flow-state updates](#target-formed-type-and-flow-state-updates))
-- and mutating or forming an escaping mutable pointer or reference to a place
in the _uninitialized_ state through `x unsafe as T` keeps its flow state
_uninitialized_ during generic checking while transitioning a
`Core.UnformedInit`-only instantiation's runtime initialization state to _maybe
unformed_ (disabling _definitely unformed_ elisions). When `unsafe as` is used
on a tracked place whose own declared type does not implement
`Core.UnformedInit` (such as a safe adapter with a custom `Core.Destroy`), the
place remains _definitely initialized_ and restoring it to a formed value before
any observation or destruction is part of `unsafe as`'s unchecked safety
requirement. When a mutable `Core.MaybeUnformed(T)` pointer, reference, or alias
is formed with `unsafe as` (including from an untracked `T*` or by removing
`const` from a read-only `Core.MaybeUnformed(T)` pointer or reference), the
caller must ensure it is not used to leave the underlying place (whether a
tracked or untracked `T`, or a tracked `Core.MaybeUnformed(T)`) unformed while
it is treated as _definitely initialized_ (already formed or later transitioned
to _definitely initialized_ by re-initialization or an initialization effect),
nor to initialize it while it is still treated as _definitely unformed_. For a
place `y` of static type `Core.MaybeUnformed(T)`, safely forming a mutable
`Core.MaybeUnformed(T)*` pointer (such as `&y`) or mutable `ref` alias, or
passing `ref y` to an escaping `ref Core.MaybeUnformed(T)` parameter, requires
the memory safety model's place-set and alias tracking rules either to treat `y`
as untracked while the alias may be live (resuming as _maybe unformed_ once it
is no longer live) or to transition `y` to _maybe unformed_ across any operation
that may write through the alias. A field of type `T` may be temporarily
unformed only while no other code can observe it (otherwise declare the field as
`Core.MaybeUnformed(T)`), atomic types must not implement `Core.UnformedInit`,
and transitioning a formed place to unformed permanently invalidates all
existing pointers, references, and immutable borrows overlapping that place
(including pointers into owned data and local pointers tracked by flow-sensitive
checking); re-initializing the place later does not make them valid again.

#### Target formed type and flow-state updates

For an expression whose static type is `Core.MaybeUnformed(T)`, the place is
always usable at `Core.MaybeUnformed(T)` without checking whether it is formed.
Each tracked place `P` has a _target formed type_ `F(P)`: `U` when `P`'s type
(after stripping any leading `const`/`partial` qualifiers) is
`Core.MaybeUnformed(U)`, and `D` when `P`'s type `D` is not a
`Core.MaybeUnformed` type. The _definitely initialized_ state on `P` proves only
that `P` holds a formed value of `F(P)`:

-   A `var` or `ref` parameter of static type `Core.MaybeUnformed(T)` starts
    _maybe unformed_.
-   Any `Core.MaybeUnformed(U)` place reached through another place -- including
    a field or element declared `Core.MaybeUnformed(U)` on a formed object, a
    compatible cast from an adapter of `Core.MaybeUnformed(U)` to
    `Core.MaybeUnformed(U)`, or the result of safe `as Core.MaybeUnformed(U)` on
    a _definitely initialized_ `Core.MaybeUnformed(Core.MaybeUnformed(U))` --
    starts _maybe unformed_ (never inheriting the outer place's _definitely
    initialized_ state) unless that inner place has itself been independently
    initialized with a formed `U`; any operation that may write an overlapping
    outer place (including passing it to a mutable `ref` parameter or writing
    through an alias) invalidates all deeper per-place initialization proofs
    (and follows the unformed pointer-invalidation rules).
-   A local `var y: Core.MaybeUnformed(T);` without an initializer always
    invokes `T.impl(Core.UnformedInit.Op)()` (plus hardening when enabled, never
    `Core.Default`) and starts _definitely unformed_.
-   A local `var y: Core.MaybeUnformed(T) = expr;` starts _definitely
    initialized_ only when `expr` initializes a formed `T` converted through the
    built-in `T -> Core.MaybeUnformed(T)` conversion or `Core`'s `final`
    `T: Core.Copy & Core.UnformedInit`
    `Core.ImplicitAs(Core.MaybeUnformed(T))` blanket `impl` (never a
    user-defined `Core.ImplicitAs`), or when `expr` is a tracked _definitely
    initialized_ `Core.MaybeUnformed(T)` transferred without invoking a
    user-defined `Core.Copy` or `Core.ImplicitAs`; it starts _definitely
    unformed_ when initialized directly from `T.impl(Core.UnformedInit.Op)()`
    (or `T.impl(Core.UnformedHardenInit.Op)()`), and _maybe unformed_ otherwise.
-   For a mutable operation (`=`, an initialization safety effect on
    `ref Core.MaybeUnformed(X)`, a non-initializing mutable `ref` call, a
    mutable `let ref` alias, or taking a mutable pointer `&`) whose target
    operand has static type `X` (or `Core.MaybeUnformed(X)` for an `=` or
    initialization effect proving a formed `X`), resolve the innermost tracked
    place `P` through any local `let ref` aliases and same-layer compatible
    casts (stopping at the inner `Core.MaybeUnformed` place reached by an
    adapter cast or safe `as V` unwrap, except that direct operations on an
    adapter cast `w as Core.MaybeUnformed(X)` resolve to `w` in the second case
    below):
    -   If `X` is [compatible](/docs/design/classes.md#compatible-types) with
        `F(P)`: an `=` or initialization safety effect transitions `P` to
        _definitely initialized_ (invalidating any deeper proofs on inner
        `Core.MaybeUnformed` layers); other mutable operations follow the alias
        and partial-write rules above.
    -   If `F(P)` is compatible with `Core.MaybeUnformed(X)` (a direct operation
        on a compatible cast such as `self as Core.MaybeUnformed(bool)` for a
        safe adapter of `Core.MaybeUnformed(bool)`): `P` transitions to
        _definitely initialized_ (since every `Core.MaybeUnformed(X)` value is a
        formed `F(P)`, so a previously _definitely unformed_ adapter must not
        have its destructor skipped), while the inner `Core.MaybeUnformed(X)`
        place becomes _definitely initialized_ on `=` or an initialization
        effect, _maybe unformed_ on a mutable `ref Core.MaybeUnformed(X)` call
        without an initialization effect, or alias-tracked on a mutable
        `let ref` alias or `&`.
    -   If `X` wraps `F(P)` in one or more `Core.MaybeUnformed` layers --
        including mutable operations through a reverse compatible cast such as
        `m as WrapMaybe` on `m: Core.MaybeUnformed(U)` (where `WrapMaybe` adapts
        `Core.MaybeUnformed(U)`; `m as WrapMaybe` is always a formed
        `WrapMaybe`), or passing `ref m` converted to
        `ref Core.MaybeUnformed(Core.MaybeUnformed(U))` -- the operation never
        marks `P` _definitely initialized_; instead, it transitions `P` to
        _maybe unformed_ (following the unformed transition,
        pointer-invalidation, and alias-tracking rules above).

Assigning a formed value `rhs: U` through `T as Core.AssignToUnformedWith(U)`
updates the tracked place according to the three-way rule above
(unformed-to-unformed assignment is not supported). `Core.MaybeUnformed(T)` does
not implement `Core.As(T)`, and built-in `as T` strips only a single outer
`Core.MaybeUnformed` layer and is permitted if and only if the operand is a
tracked place that flow-sensitive checking proves is _definitely initialized_
(compile-time error otherwise in both strict and permissive Carbon, even when
`T` implements `Core.IsUnformed`, without changing its static type, deduction,
or overload resolution; when `T` is itself `Core.MaybeUnformed(U)`, the
resulting `Core.MaybeUnformed(U)` expression starts _maybe unformed_). Any
conversion of a _definitely unformed_, _maybe unformed_, or untracked
`Core.MaybeUnformed(T)` to `T` requires `unsafe as T`.

#### Exact-unformed-state check

In safe code, each of these operations on a reference expression of static type
`T` can read an unformed place as a `T`, or leave one unformed as a `T`:

-   converting it to `Core.MaybeUnformed(T)`, either as a non-escaping mutable
    `ref` argument, or read-only when the place is tracked and not _definitely
    initialized_;
-   assigning to it when its post-`rhs` flow state is _definitely unformed_ or
    _maybe unformed_; or
-   passing it as a mutable `ref T` argument to a callee declaring a move-from
    safety effect.

Each one requires an innermost tracked underlying place `P` (resolved through
any local `let ref` aliases and same-layer compatible casts, stepping across at
most a single safe `as V` unwrap to the `Core.MaybeUnformed(V)` place being
unwrapped, and never past another `Core.MaybeUnformed` unwrap or adapter cast)
whose type implements `Core.UnformedInit`. `T` must also share an exact unformed
state (as defined [above](#using-an-object-that-might-be-unformed)) with `P`'s
type or `F(P)`. This excludes untracked places (such as `*p` or container
references), generic-parameter compatibility across distinct types (such as
`C(A)` versus `C(B)`), and safe adapters with a custom `Core.Destroy` (assigning
through `x as C(B)` when `x` is _definitely initialized_ uses formed
`Core.AssignWith` and remains allowed).

This check does not apply to:

-   assigning to a place whose static type is already `Core.MaybeUnformed(T)`,
    or passing it directly to a `ref Core.MaybeUnformed(T)` parameter (including
    an untracked `*p` or an adapter cast `g as Core.MaybeUnformed(T)`);
-   assigning through a reverse compatible cast such as `m as WrapMaybe` (or a
    local `let ref` alias of one), which is always formed; or
-   assigning to a place in the _uninitialized_ state, which instead requires
    `lhs` to have `P`'s declared type (no cross-type cast) and dispatches
    through `Core.AssignDefaultOrUnformedWith(U)`.

> **Future work:** Flow-sensitive initialization checking, tracked places,
> non-escaping enforcement for mutable `ref Core.MaybeUnformed(T)` arguments,
> and safety effects for initialization are part of the memory safety model and
> will be specified in a future proposal; see
> [#7640: Reworking unformed state](/proposals/p007640-reworking-unformed-state.md#flow-sensitive-restrictions-on-objects-that-might-be-unformed).
>
> **Future work:** Introduce a safe way to use an explicit assertion (remaining
> an active fail-stop check in all build modes, including release builds) to
> update a tracked place's flow state -- for example, asserting that
> `Core.IsUnformed.Op` returns `false` with an initialization effect so the
> place becomes _definitely initialized_, following the same tracked-place,
> non-escaping, and alias tracking rules so a `Core.MaybeUnformed(T)` or
> read-only place cannot remain _definitely initialized_ across a potentially
> aliasing mutable write that could leave it unformed -- alongside dynamic
> branching forms such as `if let`; see
> [#7640: Reworking unformed state](/proposals/p007640-reworking-unformed-state.md#flow-sensitive-restrictions-on-objects-that-might-be-unformed).
>
> **TODO:** Integrate C++ unformed-state synthesis and permissive C++
> output-parameter rules from
> [#7640: Reworking unformed state](/proposals/p007640-reworking-unformed-state.md#c-interop)
> into the C++ interop design documentation.

## Extended types

We typically treat the category and type of an expression as independent
properties. However, in some cases we need to deal with them as an integrated
whole. The _extended type_ of an expression captures all of the information
about it that is visible to the type system, while abstracting away all other
information about it. Thus, extended types are a generalization of types: what
we conventionally call "types" are really the types of objects and values,
whereas extended types are the types of expressions and patterns. The type
`Core.ExtType` represents the type of an extended type constant, just as `type`
represents the type of an object type constant.

A _primitive extended type_ currently consists of a type, an expression
category, an expression phase, and optionally a constant value (which is present
if and only if the expression phase is not "runtime"). When dealing with
primitive extended types, which is the common case, we can treat each of those
properties as independent. For convenience, in this section we will use the
notation `<T, C, P, V>` to represent a primitive extended type with type `T`,
category `C`, phase `P` and value `V`, but this is not Carbon syntax.

Other extended types are called _composite extended types_, and there are two
kinds:

A _tuple extended type_ can be thought of as a tuple of extended types, just as
a tuple type can be thought of as a tuple of types. The extended type of a tuple
literal is a tuple extended type, whose elements are the extended types of the
literal elements.

> **TODO:** Extend this to support variadic extended types.

A _struct extended type_ can be thought of as a struct whose fields are extended
types, just as a struct type can be thought of as a struct whose fields are
types. The extended type of a struct literal is a struct extended type with the
same field names, whose values are the extended types of the corresponding
fields of the struct literal.

The _type component_ of an extended type is defined as follows:

-   The type component of a primitive extended type `<T, C, P, V>` is `T`.
-   The type component of a tuple extended type is a tuple of the type
    components of its elements.
-   The type component of a struct extended type is a struct whose field names
    are the field names of the struct extended type and whose field types are
    the type components of the corresponding elements.

The _category component_ and _phase component_ of an extended type are defined
likewise. The category component of a struct extended type is called a _struct
category_, and the category component of a tuple extended type is called a
_tuple category_.

The type of an expression is the type component of the expression's extended
type.

Evaluating an expression produces a _result_. It can be defined recursively in
terms of the expression's extended type:

-   The result of an initializing expression is an
    [initializing result](#initializing-results).
-   The result of a value expression is a value.
-   The result of a reference expression is a reference of the same kind.
-   The result of an expression with tuple extended type is a tuple of results.
-   The result of an expression with struct extended type is a struct of
    results.

An expression and its result always have the same extended type.

The code that accesses the result of an expression is said to _consume_ that
result, and every primitive-extended-type result is consumed exactly once
(except in certain narrow contexts where the result is known not to be
initializing). If a result isn't explicitly accessed, such as when the
expression is used as a statement, it is said to be _discarded_, which consumes
it in the absence of an explicit consumer. Discarding an initializing result
materializes and then immediately destroys it. Discarding an entire ephemeral
reference destroys the object it refers to. Discarding a value or any other kind
of reference is a no-op.

### Initializing results

As discussed earlier, evaluation of an initializing expression takes as an input
the result location that it initializes, which is implicitly provided by the
context in which the evaluation takes place. In some cases, the context may
obtain the location from its own context, and so on. For example:

```carbon
class C {
  private var i: i32;

  fn Make() -> C {
    return {.i = 0};
  }
}

fn F() -> C {
  return C.Make();
}

fn G() {
  var c: C = F();
}
```

By default, a function call is an initializing expression, and a `return`
statement initializes the call's result location (which is passed as a hidden
output parameter). So when the declaration of `c` is evaluated, its storage is
implicitly passed into `F()` as an output parameter, which is initialized by the
`return` statement inside `F`. When that `return` statement is evaluated to
initialize the result location, it likewise implicitly passes the storage into
`C.Make()` as an output parameter, which is initialized by the `return`
statement inside `C.Make`. Finally, that `return` statement initializes the
result location (which is still the location of `c`'s storage) by
[direct initialization](#direct-initialization) from the value expression
`{.i = 0}`.

Notice that the implicit storage parameter propagates "backwards", into an
expression from the code that uses its result. In order to simplify the
description of the language, we usually won't explicitly discuss the result
locations of initializing expressions, or how they're propagated. Instead, this
propagation is encapsulated inside the _initializing result_, which is the
notional result of an initializing expression.

Whenever an initializing result is consumed, that implicitly means that the
consumer passes a result location into the evaluation of the initializing
expression. The source of that location depends on the consumer:

-   If the consumer is a temporary materialization conversion, the result
    location is newly-allocated temporary storage (which the consumer may
    subsequently lifetime-extend to durable storage).
-   If the consumer is a `return` statement, and the initializing result
    corresponds to an initializing sub-extended-type of the function's return
    extended type, the result location is the implicit output parameter
    corresponding to that initializing sub-extended-type.

### Extended type conversions

A conversion between extended types can be broken down into up to three steps:
type conversion, category conversion, and phase conversion. These convert the
extended type to a particular target type, category, and phase component
(respectively). These steps aren't fully orthogonal: type conversions can change
the category and phase components as a byproduct, and category conversions can
change the phase component. However, category conversions can't change the type
component, and phase conversions can't change either of the other two, so
converting the type, then category, then phase, ensures that we converge on the
desired result.

Any of these steps may be omitted, depending on whether the context imposes
requirements on the corresponding component. Most commonly, an operand position
requires its operand to have a primitive extended type with a particular
category, usually with a particular type, and sometimes with a particular phase.

Phase conversions cannot change the extended type structure; they can only apply
primitive phase conversions to primitive sub-extended-types. Type and category
conversions are more complex, and are covered in the next two sections.

Note that these rules will implicitly convert between primitive and composite
extended types in both directions (except that a composite containing references
cannot be converted to a primitive extended type). As a result, although the
difference between primitive and composite extended types is observable by way
of overloading, it can't reliably carry any higher-level meaning, and should be
used only as an optimization tool.

Note that this section describes the _logical structure_ of extended type
conversions. As such, it primarily describes them "breadth-first", as a sequence
of operations that each applies to the whole expression by recursively operating
on its parts. However, the _physical execution_ of these conversions is actually
depth-first, applying as many operations as possible to a minimal subexpression
before moving on to the next one. The details of that process are described
[here](pattern_matching.md#evaluation-order).

#### Type conversions

See [here](expressions/implicit_conversions.md) for overall information about
type conversions. Conversions involving struct, tuple, and array types are
described here because of their unique interactions with extended types of
expressions.

> **TODO:** A forthcoming proposal is expected to update the type conversion
> interfaces to permit user-defined conversions to depend on the extended type
> of the input, and customize the extended type of the output. Once that is
> done, these "built in" conversions should be presented as implementations of
> those interfaces, possibly with some "magic" for things like introspecting on
> struct field names.

Each of the conversions described in this section is explicit if and only if it
invokes another explicit type conversion. Otherwise, it is implicit.

A type conversion of an expression with primitive extended type to a
[compatible type](classes.md#compatible-types) just re-interprets
the expression's result with a new type, so it requires no run-time work, and
has the same category as the input expression.

A result `source` that has a struct type can be converted to a struct type
`Dest` if they have the same set of field names:

-   If the type of `source` is `Dest`, return `source`.
-   If `source` is a struct result, for each field name `F` in `Dest`,
    type-convert `source.F` to `Dest.F`. Return a struct result where each field
    `F` is set to the result of the corresponding conversion.
-   If `source` is a primitive result, convert it to a struct result by
    [extended type decomposition](#category-conversions), and then type-convert
    the result to `Dest` and return the result.

Note that the sub-conversions invoked here are not necessarily defined; if so,
the conversion itself is not defined.

There is a conversion to a class type `Dest` from a result `source` that has a
struct type, if there is a conversion from `source` to a struct type that has
the same field names as `Dest` (including a `.base` field if `Dest` is a derived
class), with the same types, in the same order. The conversion type-converts
`source` to that struct type, category-converts that to an initializing
expression of the struct type, and then reinterprets it as an initializing
expression of `Dest` (which is layout-compatible with the struct type by
construction).

Note that some fields of an object may be initialized directly by the evaluation
of the source expression, while others may be initialized by the conversions
described here. The conversions initialize fields in their declaration order,
but the evaluation of the source expression always happens before any of the
conversions, and happens in the source expression's lexical order, so the fields
of an object are not necessarily initialized in declaration order.

Conversions between tuple types are defined in the same way, treating tuples as
structs that have fields named `.0`, `.1`, etc, in numerical order.

There is a conversion to `array(T, N)` from any expression with a tuple extended
type of exactly `N` elements, whose type components are convertible to `T`. The
conversion is an initializing expression, which type-converts each source
element to `T`, and initializes the corresponding array element from the result
of that conversion.

#### Category conversions

_Extended type composition_ converts an expression of composite extended type
with consistent category to a primitive extended type as follows (where `min` as
applied to phases uses the ordering "runtime" < "symbolic" < "template"):

-   An expression of tuple extended type
    `(<T1, C, P1, V1>, <T2, C, P2, V2>, ... <TN, C, PN, VN>)` can be converted
    to a primitive extended type
    `<(T1, T2, ..., TN), C, min(P1, P2, ..., PN), (V1, V2, ... VN)>`.
-   An expression of struct extended type `{.a = <Ta, C, Pa, Va>, .b = <Tb, C,
    Pb, Vb>, ... .z = <Tz, C, Pz, Vz>}` can be converted to a primitive extended
    type `<{.a = Ta, .b = Tb, ... .z = Tz}, C, min(Pa, Pb, ... Pz), {.a = Va,
    .b = Vb, ... .z = Vz}>`.

When `C` is "value", composition forms a value representation of the aggregate
from value representations of the elements. When `C` is "initializing", it
transforms initializing expressions for each element into a single initializing
expression that initializes the whole aggregate. `C` cannot be a reference
category, because an aggregate of references to independent objects can't be
replaced by a reference to a single aggregate object in a single step.

_Extended type decomposition_ is the inverse of extended type composition. It
converts an expression with primitive extended type to a composite extended type
as follows:

-   An expression with primitive extended type `<(T0, T1, ..., TN), C, P, V>`
    can be converted to a tuple extended type
    `(<T0, CC, P, V.0>, <T1, CC, P, V.1>, ... <TN, CC, P, V.N>)`.
-   An expression with primitive extended type
    `<{.a = Ta, .b = Tb, ... .z = Tz}, C, P, V>` can be converted to a struct
    extended type
    `{.a = <Ta, CC, P, V.a>, .b = <Tb, CC, P, V.b>, ... .z = <Tz, CC, P, V.z>}`.

The category `CC` of the resulting sub-extended-types is the same as `C`, with
two exceptions:

-   If `C` is "durable entire reference", `CC` will be "durable non-entire
    reference", because the sub-extended-types don't refer to complete objects.
    This doesn't apply to ephemeral entire references, because in that case
    extended type decomposition implicitly ends the lifetime of the original
    aggregate, promoting its elements to complete objects with independent
    lifetimes.
-   If `C` is "initializing", the original expression is materialized before it
    is decomposed, so `CC` will be "ephemeral entire reference".

By convention, extended type decomposition is a no-op when applied to an
expression with struct or tuple extended type.

_Category conversion_ converts an expression to have a given category component
without changing its type component. The conversion works by combining extended
type composition and decomposition with primitive category conversions, and is
defined recursively:

-   If the target category component is a tuple, the source extended type must
    have a type component that is a tuple type with the same arity. Convert the
    source to a tuple extended type by extended type decomposition, and then
    category-convert each source sub-extended-type to the corresponding target
    sub-category.
-   If the target category component is a struct, the source extended type must
    have a type component that is a struct type with the same set of field names
    in the same order. Convert the source to a struct extended type by extended
    type decomposition, and then category-convert each source sub-extended-type
    to the corresponding target sub-category.
-   If the target category is a primitive category `C`:
    -   If the source extended type is primitive, convert to `C` by applying
        primitive category conversions.
    -   If the source extended type is composite and `C` is a reference
        category, category-convert the source extended type to "initializing",
        and then convert the result to `C` by applying primitive category
        conversions.
    -   If the source extended type is composite and `C` is not a reference
        category, category-convert each source sub-extended-type to `C`, and
        then convert the aggregate result of these conversions to `C` by
        extended type composition.

## Pointers

Pointers in Carbon are the primary mechanism for _indirect access_ to storage
containing some value. Dereferencing a pointer is one of the primary ways to
form a [_durable reference expression_](#durable-reference-expressions).

Carbon pointers are heavily restricted compared to C++ pointers -- they cannot
be null and they cannot be indexed or have pointer arithmetic performed on them.
In some ways, this makes them more similar to references in C++, but they retain
the essential aspect of a pointer that they syntactically distinguish between
the point*er* and the point*ee*.

Carbon will still have mechanisms to achieve the equivalent behaviors as C++
pointers. Optional pointers are expected to serve nullable use cases. Slice or
view style types are expected to provide access to indexable regions. And even
raw pointer arithmetic is expected to be provided at some point, but through
specialized constructs given the specialized nature of these operations.

**Future work:** Add explicit designs for these use cases and link to them here.

### Reference types

TODO: This section needs to be updated to reflect
[proposal #5434](/proposals/p005434-ref-parameters-arguments-returns-and-val-returns.md)
and [proposal #8110](/proposals/p008110-remove-bound.md).

Unlike C++, Carbon does not currently have reference types. The only form of
indirect access are pointers. There are a few aspects to this decision that need
to be separated carefully from each other as the motivations and considerations
are different.

First, Carbon has only a single fundamental construct for indirection because
this gives it a single point that needs extension and configuration if and when
we want to add more powerful controls to the indirect type system such as
lifetime annotations or other safety or optimization mechanisms. The designs
attempts to identify a single, core indirection tool and then layer other
related use cases on top. This is motivated by keeping the language scalable as
it evolves and reducing the huge explosion of complexity that C++ sees due to
having a large space here. For example, when there are N > 1 ways to express
indirection equivalently and APIs want to accept any one of them across M
different parameters they can end up with N \* M combinations.

Second, with pointers, Carbon's indirection mechanism retains the ability to
refer distinctly to the point*er* and the point*ee* when needed. This ends up
critical for supporting rebinding and so without this property more permutations
of indirection would likely emerge.

Third, Carbon doesn't provide a straightforward way to avoid the syntactic
distinction between indirect access and direct access.

For a full discussion of the tradeoffs of these design decisions, see the
alternatives considered section of [P2006]:

-   [References in addition to pointers](/proposals/p002006-values-variables-pointers-and-references.md#references-in-addition-to-pointers)
-   [Syntax-free or automatic dereferencing](/proposals/p002006-values-variables-pointers-and-references.md#syntax-free-or-automatic-dereferencing)
-   [Exclusively using references](/proposals/p002006-values-variables-pointers-and-references.md#exclusively-using-references)

### Pointer syntax

The type of a pointer to a type `T` is written with a postfix `*` as in `T*`.
Dereferencing a pointer is a [_reference expression_] and is written with a
prefix `*` as in `*p`:

```carbon
var i: i32 = 42;
var p: i32* = &i;

// Form a reference expression `*p` and assign `13` to the referenced storage.
*p = 13;
```

This syntax is chosen specifically to remain as similar as possible to C++
pointer types as they are commonly written in code and are expected to be
extremely common and a key anchor of syntactic similarity between the languages.
The different alternatives and tradeoffs for this syntax issue were discussed
extensively in [#523] and are summarized in the
[proposal](/proposals/p002006-values-variables-pointers-and-references.md#alternative-pointer-syntaxes).

[#523]: https://github.com/carbon-language/carbon-lang/issues/523

Carbon also supports an infix `->` operation, much like C++. However, Carbon
directly defines this as an exact rewrite to `*` and `.` so that `p->member`
becomes `(*p).member` for example. This means there is no overloaded or
customizable `->` operator in Carbon the way there is in C++. Instead,
customizing the behavior of `*p` in turn customizes the behavior of `p->`.

**Future work:** As [#523] discusses, one of the primary challenges of the C++
syntax is the composition of a prefix dereference operation and other postfix or
infix operations, especially when chained together such as a classic C++
frustrations of mixes of dereference and indexing: `(*(*p)[42])[13]`. Where
these compositions are sufficiently common to create ergonomic problems, the
plan is to introduce custom syntax analogous to `->` that rewrites down to the
grouped dereference. However, nothing beyond `->` itself is currently provided.
Extending this, including the exact design and scope of extension desired, is a
future work area.

### Dereferencing customization

Carbon should support user-defined pointer-like types such as _smart pointers_
using a similar pattern as operator overloading or other expression syntax. That
is, it should rewrite the expression into a member function call on an
interface. Types can then implement this interface to expose pointer-like
_user-defined dereference_ syntax.

The interface might look like:

```carbon
interface Pointer {
  let ValueT: Type;
  fn Dereference(self) -> ValueT*;
}
```

Here is an example using a hypothetical `TaggedPtr` that carries some extra
integer tag next to the pointer it emulates:

```carbon
class TaggedPtr(T: Type) {
  var tag: Int32;
  var ptr: T*;
}
external impl [T: Type] TaggedPtr(T) as Pointer {
  let ValueT: T;
  fn Dereference(self) -> T* { return self.ptr; }
}

fn Test(arg: TaggedPtr(T), dest: TaggedPtr(TaggedPtr(T))) {
  **dest = *arg;
  *dest = arg;
}
```

There is one tricky aspect of this. The function in the interface which
implements a pointer-like dereference must return a raw pointer which the
language then actually dereferences to form a reference expression similar to
that formed by `var` declarations. This interface is implemented for normal
pointers as a no-op:

```carbon
impl [T: Type] T* as Pointer {
  let ValueT: Type = T;
  fn Dereference(self) -> T* { return self; }
}
```

Dereference expressions such as `*x` are syntactically rewritten to use this
interface to get a raw pointer and then that raw pointer is dereferenced. If we
imagine this language level dereference to form a reference expression as a
unary `deref` operator, then `(*x)` becomes
`(deref (x.(Pointer.Dereference)()))`.

Carbon will also use a simple syntactic rewrite for implementing `x->Method()`
as `(*x).Method()` without separate or different customization.

## `const`-qualified types

Carbon provides the ability to qualify a type `T` with the keyword `const` to
get a `const`-qualified type: `const T`. This is exclusively an API-subsetting
feature in Carbon -- for more fundamentally "immutable" use cases, value
expressions and bindings should be used instead. Pointers to `const`-qualified
types in Carbon provide access to an object with an API subset that can help
model important requirements like ensuring usage is exclusively by way of a
_thread-safe_ interface subset of an otherwise _thread-compatible_ type.

Note that `const T` is a type qualification and is generally orthogonal to
expression categories or what form of pattern is used, including for object
parameters. Notionally, it can occur both with `ref` and value object
parameters. However, on value patterns, it is redundant as there is no
meaningful distinction between a value expression of type `T` and type
`const T`. For example, given a type and methods:

```carbon
class X {
  fn Method(self);
  fn ConstMethod(self: const Self);
  fn RefMethod(ref self);
  fn RefConstMethod(ref self: const Self);
}
```

The methods can be called on different kinds of expressions according to the
following table:

| Expression category: | `let x: X` <br/> (value) | `let x: const X` <br/> (const value) | `var x: X` <br/> (reference) | `var x: const X` <br/> (const reference) |
| -------------------: | ------------------------ | ------------------------------------ | ---------------------------- | ---------------------------------------- |
|        `x.Method();` | ✅                       | ✅                                   | ✅                           | ✅                                       |
|   `x.ConstMethod();` | ✅                       | ✅                                   | ✅                           | ✅                                       |
|     `x.RefMethod();` | ❌                       | ❌                                   | ✅                           | ❌                                       |
| `x.RefConstMethod()` | ❌                       | ❌                                   | ✅                           | ✅                                       |

The `const T` type has the same representation as `T` with the same field names,
but all of its field types are also `const`-qualified. Other than fields, all
other members `T` are also members of `const T`, and impl lookup ignores the
`const` qualification. There is an implicit conversion from `T` to `const T`,
but not the reverse. Conversion of reference expressions to value expressions is
defined in terms of `const T` reference expressions to `T` value expressions.

It is expected that `const T` will largely occur as part of a
[pointer](#pointers), as the express purpose is to form reference expressions.
The precedence rules are even designed for this common case, `const T*` means
`(const T)*`, or a pointer-to-const. Carbon will support conversions between
pointers to `const`-qualified types that follow the same rules as used in C++ to
avoid inadvertent loss of `const`-qualification.

The syntax details of `const` are also covered in the
[type operators](/docs/design/expressions/type_operators.md) documentation.

## Lifetime overloading

One potential use case that is not obviously or fully addressed by these designs
in Carbon is overloading function calls by observing the lifetime of arguments.
The use case here would be selecting different implementation strategies for the
same function or operation based on whether an argument lifetime happens to be
ending and viable to move-from.

Carbon currently intentionally leaves this use case unaddressed. There is a
fundamental scaling problem in this style of overloading: it creates a
combinatorial explosion of possible overloads similar to other permutations of
indirection models. Consider a function with N parameters that would benefit
from lifetime overloading. If each parameter benefits _independently_ from the
others, as is commonly the case, we would need 2<sup>N</sup> overloads to
express all the possibilities.

Carbon will initially see if code can be designed without this facility. Some of
the tools needed to avoid it are suggested above such as the
[consuming](#consuming-function-parameters) input pattern. But it is possible
that more will be needed in practice. It would be good to identify the specific
and realistic Carbon code patterns that cannot be expressed with the tools in
this proposal in order to motivate a minimal extension. Some candidates based on
functionality already proposed here or for [classes](/docs/design/classes.md):

-   Allow overloading between `ref self` and `self` in methods. This is among
    the most appealing as it _doesn't_ have the combinatorial explosion. But it
    is also very limited as it only applies to the implicit object parameter.
-   Allow overloading between `var` and non-`var` parameters.
-   Allow overloading between `ref` and non-`ref` parameters in general.

Perhaps more options will emerge as well. Again, the goal isn't to completely
preclude pursuing this direction, but instead to try to ensure it is only
pursued based on a real and concrete need, and the minimal extension is adopted.

## Value representation and customization

The representation of a value expression is especially important because it
forms the calling convention used for the vast majority of function parameters
-- function inputs. Given this importance, it's important that it is predictable
and customizable by the value's type. Similarly, while Carbon code must be
correct with either a copy or a reference-based implementation, we want which
implementation strategy is used to be a predictable and customizable property of
the type of a value.

A type can optionally control its value representation with a custom syntax
using the keyword `value_rep` that can appear where a member declaration would
be valid within the type:

```carbon
class SomeType {
  value_rep = RepresentationType;
}
```

**Open question:** The syntax for this is just placeholder, using a placeholder
keyword. It isn't final at all and likely will need to change to read well.

The provided representation type must be one of the following:

-   `const Self` -- this forces the use of a _copy_ of the object.
-   `const ref` -- this forces the use of a [_pointer_](#pointers) to the
    original object, but with the `const` API subset.
-   A custom type that is not `Self`, `const Self`, or a pointer to either.

If the representation is `const Self` or `const ref`, then the type fields will
be accessible as [_value expressions_](#value-expressions) using the normal
member access syntax for value expressions of a type. These will be implemented
by either accessing a copy of the object in the non-pointer case or a pointer to
the original object in the pointer case. A representation of `const Self`
requires copying to be valid for the type. This provides the builtin
functionality but allows explicitly controlling which representation should be
used.

If no customization is provided, the implementation will select one based on a
set of heuristics. Some examples:

-   Non-copyable types and polymorphic types would use a `const ref`.
-   Small objects that are trivially copied in a machine register would use
    `const Self`.

When a custom type is provided, it must not be `Self`, `const Self`, or a
pointer to either. The type provided will be used on function call boundaries
and as the implementation representation for value bindings and other value
expressions referencing an object of the type. A specifier of `value_rep = T;`
will require that the type containing that specifier satisfies the constraint
`impls ReferenceImplicitAs where .T = T` using the following interface:

```carbon
interface ReferenceImplicitAs {
  let T: type;
  fn Convert(ref self: const Self) -> T;
}
```

Converting a reference expression into a value expression for such a type calls
this customization point to form a representation object from the original
reference expression.

When using a custom representation type in this way, no fields are accessible
through a value expression. Instead, only methods can be called using member
access, as they simply bind the value expression to the `self` parameter.
However, one important method can be called -- `.(ImplicitAs(T).Convert)()`.
This implicitly converting a value expression for the type into its custom
representation type. The customization of the representation above and
`impls ReferenceImplicitAs where .T = T` causes the class to have a builtin
`impl as ImplicitAs(T)` which converts to the representation type as a no-op,
exposing the object created by calling `ReferenceImplicitAs.Convert` on the
original reference expression, and preserved as a representation of the value
expression.

Here is a more complete example of code using these features:

```carbon
class StringView {
  private var data_ptr: Char*;
  private var size: i64;

  fn Make(data_ptr: Char*, size: i64) -> StringView {
    return {.data_ptr = data_ptr, .size = size};
  }

  // A typical readonly view of a string API...
  fn ExampleMethod(self) { ... }
}

class String {
  // Customize the value representation to be `StringView`.
  value_rep = StringView;

  private var data_ptr: Char*;
  private var size: i64;

  private var capacity: i64;

  impl as ReferenceImplicitAs where .T = StringView {
    fn Op(ref self: const Self) -> StringView {
      // Because this is called on the String object prior to it becoming
      // a value, we can access an SSO buffer or other interior pointers
      // of `self`.
      return StringView.Make(self.data_ptr, self.size);
    }
  }

  // We can directly declare methods that take `self` as a `StringView` which
  // will cause the caller to implicitly convert value expressions to
  // `StringView` prior to calling.
  fn ExampleMethod(self: StringView) { self.ExampleMethod(); }

  // Or we can use a value binding for `self` much like normal, but the
  // implementation will be constrained because of the custom value rep.
  fn ExampleMethod2(self: String) {
    // Error due to custom value rep:
    self.data_ptr;

    // Fine, this uses the builtin `ImplicitAs(StringView)`.
    (self as StringView).ExampleMethod();
  }

  // Note that even though the `Self` type is `const` qualified here, this
  // cannot be called on a `String` value! That would require us to convert to a
  // `StringView` that does not track the extra data member.
  fn Capacity(ref self: const Self) -> i64 {
    return self.capacity;
  }
}
```

It is important to note that the _representation_ type of a value expression is
just its representation and does not impact the name lookup or type. Name lookup
and `impl` search occur for the same type regardless of the expression category.
But once a particular method or function is selected, an implicit conversion can
occur from the original type to the representation type as part of the parameter
or receiver type. In fact, this conversion is the _only_ operation that can
occur for a value whose type has a customized value representation.

The example above also demonstrates the fundamental tradeoff made by customizing
the value representation of a type in this way. While it provides a great deal
of control, it may result in some surprising limitations. Above, a method that
is classically available on a C++ `const std::string&` like querying the
capacity cannot be implemented with the customized value representation because
it loses access to this additional state. Carbon allows type authors to make an
explicit choice about whether they want to work with a restricted API and
leverage a custom value representation or not.

**Open question:** Beyond the specific syntax used where we currently have a
placeholder `value_rep = T;`, we need to explore exactly what the best
relationship is with the customization point. For example, should this syntax
immediately forward declare `impl as ReferenceImplicitAs where .T = T`, thereby
allowing an out-of-line definition of the `Convert` method and `... where _` to
pick up the associated constant from the syntax. Alternatively, the syntactic
marker might be integrated into the `impl` declaration for `ReferenceImplicitAs`
itself.

## Alternatives considered

-   [No `var` introducer keyword](/proposals/p000339-var-statement.md#no-var-introducer-keyword)
-   [Name of the `var` statement introducer](/proposals/p000339-var-statement.md#name-of-the-var-statement-introducer)
-   [Colon between type and identifier](/proposals/p000339-var-statement.md#colon-between-type-and-identifier)
-   [Type elision](/proposals/p000339-var-statement.md#type-elision)
-   [Type ordering](/proposals/p000618-var-ordering.md#type-ordering)
-   [Elide the type instead of using `auto`](/proposals/p000851-variable-type-inference.md#elide-the-type-instead-of-using-auto)
-   [Value expression escape hatches](/proposals/p002006-values-variables-pointers-and-references.md#value-expression-escape-hatches)
-   [References in addition to pointers](/proposals/p002006-values-variables-pointers-and-references.md#references-in-addition-to-pointers)
-   [Syntax-free or automatic dereferencing](/proposals/p002006-values-variables-pointers-and-references.md#syntax-free-or-automatic-dereferencing)
-   [Exclusively using references](/proposals/p002006-values-variables-pointers-and-references.md#exclusively-using-references)
-   [Alternative pointer syntaxes](/proposals/p002006-values-variables-pointers-and-references.md#alternative-pointer-syntaxes)
-   [Alternative syntaxes for locals](/proposals/p002006-values-variables-pointers-and-references.md#alternative-syntaxes-for-locals)
-   [Mixed expression categories](/proposals/p005545-expression-form-basics.md#mixed-expression-categories)
-   [Don't implicitly convert to less-primitive forms](/proposals/p005545-expression-form-basics.md#dont-implicitly-convert-to-less-primitive-forms)
-   [Use `exprtype` and `expr` keywords](/proposals/p007254-replace-and-with-keywords-and-contextual-defaults.md#use-exprtype-and-expr-keywords)
-   [Keeping `UnformedInit` as a marker interface](/proposals/p007640-reworking-unformed-state.md#keeping-unformedinit-as-a-marker-interface)
-   [Requiring the first `ref` call to initialize](/proposals/p007640-reworking-unformed-state.md#requiring-the-first-ref-call-to-initialize)
-   [Making the unformed state a property of the type](/proposals/p007640-reworking-unformed-state.md#making-the-unformed-state-a-property-of-the-type)
-   [Bit-mask based unformed state](/proposals/p007640-reworking-unformed-state.md#bit-mask-based-unformed-state)
-   [Conversion oriented API design](/proposals/p007640-reworking-unformed-state.md#conversion-oriented-api-design)
-   [Folding the hardened value into `UnformedInvalid` and `UnformedNoop`](/proposals/p007640-reworking-unformed-state.md#folding-the-hardened-value-into-unformedinvalid-and-unformednoop)
-   [Deriving the hardened value from the build configuration](/proposals/p007640-reworking-unformed-state.md#deriving-the-hardened-value-from-the-build-configuration)
-   [Defining `Core.MaybeUnformed(T)` for all types](/proposals/p007640-reworking-unformed-state.md#defining-coremaybeunformedt-for-all-types)
-   [Making `Core.MaybeUnformed(T)` idempotent](/proposals/p007640-reworking-unformed-state.md#making-coremaybeunformedt-idempotent)
-   [Spelling `MaybeUnformed` as a keyword qualifier](/proposals/p007640-reworking-unformed-state.md#spelling-maybeunformed-as-a-keyword-qualifier)
-   [Opting into `Core.MaybeUnformed(Self)` on `Core.AssignWith`](/proposals/p007640-reworking-unformed-state.md#opting-into-coremaybeunformedself-on-coreassignwith)
-   [Implementing `Core.AssignWith` on `Core.MaybeUnformed(T)`](/proposals/p007640-reworking-unformed-state.md#implementing-coreassignwith-on-coremaybeunformedt)
-   [Synthesizing `Core.IsUnformed` with `match_first` blanket `impl`s on `Core.Eq`](/proposals/p007640-reworking-unformed-state.md#synthesizing-coreisunformed-with-match_first-blanket-impls-on-coreeq)
-   [Forwarding `Core.IsUnformed` through `Core.MaybeUnformed(T)`](/proposals/p007640-reworking-unformed-state.md#forwarding-coreisunformed-through-coremaybeunformedt)
-   [Implicit run-time `Core.IsUnformed` checks in strict Carbon](/proposals/p007640-reworking-unformed-state.md#implicit-run-time-coreisunformed-checks-in-strict-carbon)

## References

-   [Proposal #257: Initialization of memory and values][#257]
-   [Proposal #339: `var` statement][#339]
-   [Proposal #618: `var` ordering][#618]
-   [Proposal #851: auto keyword for vars][#851]
-   [Proposal #2006: Values, variables, and pointers][#2006]
-   [Proposal #5545: Expression form basics][#5545]
-   [Proposal #7254: Replace `:!` and `:?` with keywords and contextual
    defaults][#7254]
-   [Proposal #7640: Reworking unformed state][#7640]

[#257]: /proposals/p000257-initialization-of-memory-and-variables.md
[#339]: /proposals/p000339-var-statement.md
[#618]: /proposals/p000618-var-ordering.md
[#851]: /proposals/p000851-variable-type-inference.md
[#2006]: /proposals/p002006-values-variables-pointers-and-references.md
[#5545]: /proposals/p005545-expression-form-basics.md
[#7254]: /proposals/p007254-replace-and-with-keywords-and-contextual-defaults.md
[#7640]: /proposals/p007640-reworking-unformed-state.md
