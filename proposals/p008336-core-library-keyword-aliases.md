# `Core` library keyword aliases

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/8336)

<!-- toc -->

## Table of contents

-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
    -   [Keyword alias semantics](#keyword-alias-semantics)
    -   [Single-object heap ownership: `box`](#single-object-heap-ownership-box)
    -   [Hash containers: `hashmap` and `hashset`](#hash-containers-hashmap-and-hashset)
    -   [Concern: types that allocate on the heap](#concern-types-that-allocate-on-the-heap)
-   [Rationale](#rationale)
-   [Future work](#future-work)
-   [Alternatives considered](#alternatives-considered)
    -   [Keep heap-allocated types and hash maps out of `Core`](#keep-heap-allocated-types-and-hash-maps-out-of-core)
    -   [`Core.String` and `Core.StringBuf` instead of `Core.Str` and `Core.StrBuf`](#corestring-and-corestringbuf-instead-of-corestr-and-corestrbuf)
    -   [`str_buf` instead of `strbuf`](#str_buf-instead-of-strbuf)
    -   [Other names for `buf` (`Core.Buf`)](#other-names-for-buf-corebuf)
    -   [`map` and `set` instead of `hashmap` and `hashset`](#map-and-set-instead-of-hashmap-and-hashset)
    -   [`hmap` and `hset` instead of `hashmap` and `hashset`](#hmap-and-hset-instead-of-hashmap-and-hashset)

<!-- tocstop -->

## Abstract

This proposal adds six keywords as aliases for types in the `Core` prelude.
Three from leads issue
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969):

-   `str` alias for `Core.Str`
-   `strbuf` alias for `Core.StrBuf`
-   `buf` alias for `Core.Buf`

It also adds:

-   `box`, an alias for `Core.Box`, which owns a single object on the heap. This
    is like `std::unique_ptr` except never empty.
-   `hashmap` alias for `Core.HashMap` and `hashset` alias for `Core.HashSet`,
    hash containers.

It overrides the restriction that we don't include allocating types in the
prelude from leads issue
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113). Exact APIs
and implementation details are left to future proposals.

## Problem

Several common vocabulary types in `Core` lack standardized keywords, `Core`
names, or basic expectations:

-   Leads issue
    [#5969](https://github.com/carbon-language/carbon-lang/issues/5969) decided
    on `str` (`Core.Str`), `strbuf` (`Core.StrBuf`), and `buf` (`Core.Buf`), and
    design documents and proposals already use `str`, `strbuf`, and `buf`, but
    no proposal has formalized them.
    [`/docs/design/lexical_conventions/words.md`](/docs/design/lexical_conventions/words.md)
    does not list them, and the toolchain still implements `str` as an alias for
    `Core.String`.
-   Single-object heap ownership (`Core.Box`, used as a placeholder in
    [#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md))
    does not yet have a standardized keyword, `Core` name, or basic semantics.
-   We want Carbon's standard library to have hash containers, and they
    currently don't have standardized keywords, `Core` names, or basic semantics
    needed by ongoing memory safety and C++ interoperability design work.
-   Leads issue
    [#2113](https://github.com/carbon-language/carbon-lang/issues/2113) stated
    that `Core` should not contain heap-allocated types or hash maps, while also
    stating that developers should not need an explicit `import` to use language
    syntax. Adding keyword aliases for these types requires revising that
    boundary.

## Background

Carbon defines fundamental and vocabulary types as library APIs in `Core`
([#1280](/proposals/p001280-principle-all-apis-are-library-apis.md)) and has no
predeclared identifiers
([#4864](/proposals/p004864-no-predeclared-identifiers-core-is-a-keyword.md)),
using raw identifiers (`r#<word>`,
[#3797](/proposals/p003797-raw-identifier-syntax.md)) so every identifier name
remains available. Prelude types written unqualified use lowercase keyword
aliases or type literals
([#2113](https://github.com/carbon-language/carbon-lang/issues/2113)), such as
`bool`, `char` ([#6710](/proposals/p006710-char-redesign.md)), `iN`/`uN`/`fN`
([#2015](/proposals/p002015-numeric-type-literal-syntax.md)), and `array`
([#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md)).

Proposal
[#6177](/proposals/p006177-c-interop-mapping-std-string-view-to-core-str.md)
maps C++ `std::string_view` directly to `Core.Str`, and
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md) maps nullable C++
`T*` to `Core.Optional(T*)` and non-null `T* _Nonnull` to `T*`.

## Proposal

We propose adding six keywords aliasing types in the `Core` prelude:

| Keyword   | `Core` type    | Role                                         |
| --------- | -------------- | -------------------------------------------- |
| `str`     | `Core.Str`     | Non-owning string view                       |
| `strbuf`  | `Core.StrBuf`  | Owning, resizable string buffer              |
| `buf`     | `Core.Buf`     | Owning, resizable contiguous buffer          |
| `box`     | `Core.Box`     | Non-null, singly owned heap-allocated object |
| `hashmap` | `Core.HashMap` | Unordered hash map                           |
| `hashset` | `Core.HashSet` | Unordered hash set                           |

All six types live in the `Core` prelude, revising
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113) so every
type keyword works without an explicit `import`. For `str`, `strbuf`, and `buf`,
this formalizes
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969) and renames
the toolchain's provisional `Core.String` to `Core.Str`.

This proposal establishes only these keywords, `Core` type names, prelude
placement, and the roles and basic guarantees below. Exact APIs, type parameter
lists, representations, and remaining C++ interoperability rules are left to
future proposals.

## Details

### Keyword alias semantics

Each keyword evaluates directly to the corresponding `Core` prelude entity and
uses standard call syntax for type arguments, so `buf(T)` and `Core.Buf(T)` name
the same type, and likewise for `box`, `hashmap`, and `hashset`.

```carbon
// Keyword aliases and qualified `Core` names denote the same types.
fn Process(label: str, items: buf(i32), counts: hashmap(str, i32),
           seen: hashset(i32)) -> (strbuf, box(i32));

// Equivalent signature using qualified `Core` names:
fn Process(label: Core.Str, items: Core.Buf(i32),
           counts: Core.HashMap(Core.Str, i32), seen: Core.HashSet(i32))
    -> (Core.StrBuf, Core.Box(i32));
```

As keywords, these words cannot be shadowed, while raw identifiers such as
`r#buf` or `r#box` remain available whenever an ordinary identifier with one of
these spellings is needed
([#3797](/proposals/p003797-raw-identifier-syntax.md),
[#4864](/proposals/p004864-no-predeclared-identifiers-core-is-a-keyword.md)).

### Single-object heap ownership: `box`

`box(T)` (`Core.Box(T)`) represents single ownership of a heap-allocated object
of type `T`, corresponding to C++'s `std::unique_ptr<T>` just as `str`
corresponds to `std::string_view` and `array` corresponds to `std::array`.

Like Carbon's non-nullable pointer `T*`, a formed `box(T)` is always non-null.
The null pointer representation serves as `box(T)`'s
[unformed state](/docs/design/README.md#unformed-state) and `Core.Optional`
niche, allowing `Core.Optional(box(T))` to share the single-pointer
representation of `std::unique_ptr<T>` (with default deleter). Paralleling
[#6357](/proposals/p006357-c-interop-mapping-pointer-types.md), nullable C++
`std::unique_ptr<T>` is expected to map to `Core.Optional(box(T))` and non-null
`std::unique_ptr<T>` to `box(T)`.

```carbon
class TreeNode {
  var value: i32;
  // Nullable owning child pointers use `Core.Optional(box(TreeNode))`.
  var left: Core.Optional(box(TreeNode));
  var right: Core.Optional(box(TreeNode));
}

// Non-null single ownership of a heap-allocated `TreeNode`.
fn MakeRoot(value: i32) -> box(TreeNode);
```

### Hash containers: `hashmap` and `hashset`

`hashmap` (`Core.HashMap`) and `hashset` (`Core.HashSet`) are Carbon's unordered
hash map and hash set types:

-   **Weak invalidation guarantees**: To allow implementations to evolve, any
    structural mutation (insertion or removal) invalidates all existing handles
    into the container. Updating the mapped value of an existing entry in a
    `hashmap` is not a structural mutation and does not invalidate handles. Keys
    cannot be mutated in place; modifying a key requires an operation that
    counts as removal and insertion.
-   **Default hasher parameter**: Both types accept a hasher parameter that
    defaults to a fast, weak (non-cryptographic) hash and can be overridden when
    stronger or custom hashing is needed.
-   **Toolchain model**: Their API and implementation are expected to closely
    resemble the Carbon toolchain's hash containers
    ([`/common/map.h`](/common/map.h), [`/common/set.h`](/common/set.h),
    [`/common/raw_hashtable.h`](/common/raw_hashtable.h), and
    [`/common/hashing.h`](/common/hashing.h)), except that `Core.HashMap` and
    `Core.HashSet` disallow in-place key mutation.

### Concern: types that allocate on the heap

Putting heap-allocating types in the `Core` prelude raises the question of how
Carbon supports
[bare-metal](/docs/project/principles/success_criteria.md#os-platforms) and
other environments without a default heap allocator
([#2113](https://github.com/carbon-language/carbon-lang/issues/2113),
[2026-12-17 discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?pli=1&tab=t.6un82re27krq#heading=h.axqy1r59v5cs)).

We expect types in `Core` that allocate on the heap to take an allocator
parameter with a default global allocator. Simply declaring these types in the
prelude does not introduce a dependency on a heap allocator when they are not
used with that default. When building a bare-metal binary without a default heap
allocator, uses of the default allocator will fail to link, preventing
accidental reliance on a default heap (similar to
[Rust's `no_std`](https://docs.rust-embedded.org/book/intro/no-std.html)).
Bare-metal code can still use these types by providing an explicit allocator
(such as an arena or fixed-buffer allocator, similar to Zig). The allocator
interface and parameter details are left to future proposals.

## Rationale

-   [Performance-critical software](/docs/project/goals.md#performance-critical-software):
    Weak invalidation guarantees and a fast, overridable default hasher avoid
    forcing node-based layouts or cryptographic hashing by default, and null as
    `box(T)`'s unformed state avoids space overhead in `Core.Optional(box(T))`.
-   [Software and language evolution](/docs/project/goals.md#software-and-language-evolution):
    Weak guarantees allow `Core.HashMap` and `Core.HashSet` implementations to
    evolve over time.
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    Concise lowercase keywords reduce noise for frequent vocabulary types and
    support
    [progressive disclosure](/docs/project/principles/progressive_disclosure.md).
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms):
    Non-null `box(T)` avoids null dereferences by default, disallowing in-place
    key mutation protects hash table invariants, and explicit handle
    invalidation aligns with compile-time invalidation checking
    ([#8118](/proposals/p008118-memory-safety-intro.md)).
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    Formalizes `str` for `std::string_view`
    ([#6177](/proposals/p006177-c-interop-mapping-std-string-view-to-core-str.md))
    and establishes `box` and `Core.Optional(box(T))` to match
    `std::unique_ptr`, alongside concise counterparts for other common C++
    vocabulary types.

## Future work

-   Full APIs, type parameters, and representations for `Core.Str`,
    `Core.StrBuf`, `Core.Buf`, `Core.Box`, `Core.HashMap`, and `Core.HashSet`.
-   C++ interoperability rules for `strbuf`, `buf`, `box`, `hashmap`, and
    `hashset` (including mapping `std::unique_ptr` to `Core.Optional(box(T))`
    and `box(T)`).
-   Avoiding C++ imports from the `Core` prelude when implementing prelude types
    such as `str` and `strbuf`, and supporting environments without heap
    allocation.
-   Memory-safety integration for ownership and invalidation effects
    ([#8118](/proposals/p008118-memory-safety-intro.md)).

## Alternatives considered

Implicitly importing `Core` names as predeclared identifiers was previously
considered and rejected in
[#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#implicitly-importing-corearrayt-n-to-the-file-scope)
and
[#4864](/proposals/p004864-no-predeclared-identifiers-core-is-a-keyword.md#have-both-predeclared-identifiers-and-keywords);
omitting a keyword alias for `Core.Array` was similarly rejected in
[#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#just-the-corearrayt-n-library-type).

### Keep heap-allocated types and hash maps out of `Core`

Leads issue [#2113](https://github.com/carbon-language/carbon-lang/issues/2113)
(decided in
[chandlerc's closing comment](https://github.com/carbon-language/carbon-lang/issues/2113#issuecomment-1301589247))
stated that `Core` should not contain types dependent on heap memory allocation,
hash maps, or other higher-level containers. In the
[2026-05-04 open discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.3ifnhz83n73d#heading=h.p45zfugbmdih),
a concern was also raised about importing C++ from the prelude given that `str`
is implemented with `std::string_view` and `strbuf` with `std::string`.

However, #2113 also stated that developers should not need an explicit `import`
to use language syntax. Placing `strbuf`, `buf`, `box`, `hashmap`, and `hashset`
in the `Core` prelude keeps all type keywords usable without explicit imports;
see
[Concern: types that allocate on the heap](#concern-types-that-allocate-on-the-heap)
for how bare-metal binaries without a default heap allocator are supported.

### `Core.String` and `Core.StringBuf` instead of `Core.Str` and `Core.StrBuf`

In [#5969](https://github.com/carbon-language/carbon-lang/issues/5969) (see
[chandlerc's rationale](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045)
and the
[leads decision](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3417773935)),
spelling the `Core` names `Core.String` and `Core.StringBuf` /
`Core.StringBuffer` was considered. `Core.String` was rejected for the
non-owning view type due to its similarity to owning `std::string`; treating
`str` / `Core.Str` as a concise term of art keeps the keyword and library name
aligned, and the extra characters in `Core.StringBuf` did not add enough value
once `str` is in the lexicon.

### `str_buf` instead of `strbuf`

In [#5969](https://github.com/carbon-language/carbon-lang/issues/5969), the
initial issue suggested `str_buf`, and
[danakj](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3246115418)
proposed `strbuf`.
[chandlerc](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247249993)
preferred `strbuf` to read as a single word in keyword form (while keeping
`Core.StrBuf` for the library name,
[comment](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045)).
The leads
[decided](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3417773935)
on `strbuf`, noting this was primarily an aesthetic preference and one of the
easier choices to change later if necessary.

### Other names for `buf` (`Core.Buf`)

The
[2025-07 Carbon summit brainstorming document](https://docs.google.com/document/d/1PxlIwxGFWX0UzOizmuVXDjDU9c8XGw_Z3gq9_T-6FSc/edit?tab=t.0)
(linked from
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969)) considered
`Buffer`, `Vec`, `Vector`, `ArrayList`, `DynArray`, `HeapArray`, `List`, and
`Array` for dynamically resizable contiguous storage:

-   `Vector` makes it surprising where the API does not match `std::vector`, and
    both `Vector` and `Vec` collide with mathematical and graphics vectors (also
    discussed in
    [#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#avoiding-confusion-with-other-domains);
    `Buffer` and `Vec` were rejected in the summit document without further
    recorded rationale).
-   `ArrayList` and `List` are ambiguous because C++ uses `list` for linked
    lists, `Array` is already used for fixed-size direct storage
    ([#4682](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md)),
    `DynArray` uses an adjective and already exists in C++, and `HeapArray` is
    ambiguous.
-   The summit document noted that `Buf` could suggest a fixed-size array that
    may overflow, but preferred `Buf` (`buf`) for conveying extensible size and
    avoiding graphics vector collisions, and
    [#5969](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045)
    adopted `buf` (`Core.Buf`) as the term of art for an owning, growable
    contiguous container.

### `map` and `set` instead of `hashmap` and `hashset`

We originally considered `map` and `set` as the most natural names for the
hashing containers since they are expected to be used quite often.
[Discussion on 2026-12-17](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?pli=1&tab=t.6un82re27krq#heading=h.axqy1r59v5cs)
raised concerns about those names colliding with common variable and method
names. For example, games might have a "map" describing the layout of a level.
In
[#naming on Discord on 2026-12-21](https://discord.com/channels/655572317891461132/963846118964350976/1584692676308107396),
it was also noted that we may want `set` as a keyword for declaring and defining
custom class properties.

### `hmap` and `hset` instead of `hashmap` and `hashset`

Discussion in
[#naming on Discord on 2026-12-18](https://discord.com/channels/655572317891461132/963846118964350976/1583577001699315796)
supported using `hmap` and `hset` to avoid colliding with `map` and `set`.
However, in
[#naming on Discord on 2026-12-21](https://discord.com/channels/655572317891461132/963846118964350976/1584692676308107396),
concerns were raised that `hmap` and `hset` are not very pronounceable, which is
a particular concern for screen readers. In that discussion, chandlerc suggested
`hashmap` and `hashset`, noting that the extra three characters are not
bothersome and make the names much clearer, leaving less to teach.
