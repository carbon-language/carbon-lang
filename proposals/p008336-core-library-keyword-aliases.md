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
    -   [Keep heap-allocated types and hash maps out of the `Core` prelude](#keep-heap-allocated-types-and-hash-maps-out-of-the-core-prelude)
    -   [`Core.String` and `Core.StringBuf` instead of `Core.Str` and `Core.StrBuf`](#corestring-and-corestringbuf-instead-of-corestr-and-corestrbuf)
    -   [`str_buf` instead of `strbuf`](#str_buf-instead-of-strbuf)
    -   [Other names for `buf`](#other-names-for-buf)
    -   [`own` or `owned` instead of `box`](#own-or-owned-instead-of-box)
    -   [Omit keyword aliases for `Core.HashMap` and `Core.HashSet`](#omit-keyword-aliases-for-corehashmap-and-corehashset)
    -   [`map` and `set` instead of `hashmap` and `hashset`](#map-and-set-instead-of-hashmap-and-hashset)
    -   [`hmap` and `hset` instead of `hashmap` and `hashset`](#hmap-and-hset-instead-of-hashmap-and-hashset)

<!-- tocstop -->

## Abstract

This proposal adds six keywords as aliases for types in the `Core` prelude.
Three are from leads issue
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969):

-   `str` alias for `Core.Str`
-   `strbuf` alias for `Core.StrBuf`
-   `buf` alias for `Core.Buf`

It also adds:

-   `box` alias for `Core.Box`, which owns a single object on the heap. This
    is like `std::unique_ptr` except never empty.
-   `hashmap` alias for `Core.HashMap` and `hashset` alias for `Core.HashSet`,
    hash containers.

It overrides the restriction that we don't include heap-allocating types and
hash maps in the prelude from leads issue
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113). Exact APIs
and most implementation details are left to future proposals.

## Problem

Several common vocabulary types are missing a standardized keyword, `Core` name,
or baseline semantics:

-   Leads issue
    [#5969](https://github.com/carbon-language/carbon-lang/issues/5969) decided
    on `str`, `strbuf`, and `buf`. Proposal
    [#6177](https://github.com/carbon-language/carbon-lang/pull/6177) already
    established `Core.Str` for C++ `std::string_view` where representations
    match (initially on compatible 64-bit targets), and design documents and
    proposals such as
    [#6710](https://github.com/carbon-language/carbon-lang/pull/6710) already
    use `str`. However, no proposal has formalized all three keyword aliases or
    `Core.StrBuf` and `Core.Buf`. Before this proposal, the
    [keyword list](https://github.com/carbon-language/carbon-lang/blob/e8faa20ae27258cc58717bd617a92c38bc589132/docs/design/lexical_conventions/words.md#keywords)
    omitted them, and the toolchain resolved `str` to
    [`Core.String`](https://github.com/carbon-language/carbon-lang/blob/e8faa20ae27258cc58717bd617a92c38bc589132/toolchain/check/literal.cpp#L229-L238).
-   Proposal [#4682](https://github.com/carbon-language/carbon-lang/pull/4682)
    uses `Core.Box` only as a placeholder for single-object heap ownership.
-   We want Carbon's standard library to have hash containers. They have no
    names or baseline semantics, which memory safety and C++ interoperability
    design work depend on.

Adding keywords for these types also conflicts with leads issue
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113), which
excluded heap-allocating types and hash maps from the `Core` prelude while
requiring types with dedicated syntax to be in it.

## Background

Carbon defines fundamental and vocabulary types as
[library APIs](/docs/project/principles/library_apis_only.md) in `Core` and has
[no predeclared identifiers](/docs/project/principles/namespace_cleanliness.md).
Instead, the language provides lowercase keywords and type literals as shorthand
for some prelude types. Existing examples include `bool`,
[numeric type literals](/docs/design/expressions/literals.md#numeric-type-literals)
like `i32`,
[`char`](/docs/design/expressions/literals.md#character-type-literals), and
[`array`](/docs/design/README.md#arrays-and-buffers).

Many languages provide a map type without an explicit import. Go, Python,
JavaScript, Ruby, Perl, PHP, Lua, and D build one into the language, and Swift,
Kotlin, and Dart supply one from a prelude. By contrast, C++ provides
`std::unordered_map` in `<unordered_map>`. Rust's `HashMap` is in
`std::collections`, not its standard prelude.

## Proposal

We propose adding six keywords aliasing types in the `Core` prelude:

| Keyword   | `Core` type    | Role                                           |
| --------- | -------------- | ---------------------------------------------- |
| `str`     | `Core.Str`     | Non-owning string view                         |
| `strbuf`  | `Core.StrBuf`  | Owning, resizable string buffer                |
| `buf`     | `Core.Buf`     | Owning, resizable contiguous buffer            |
| `box`     | `Core.Box`     | Non-null sole owner of a heap-allocated object |
| `hashmap` | `Core.HashMap` | Unordered hash map                             |
| `hashset` | `Core.HashSet` | Unordered hash set                             |

All six types live in the `Core` prelude, revising leads issue
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113) so their
keyword aliases work without an explicit `import`. For `str`, `strbuf`, and
`buf`, this formalizes the names decided in
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969), and the
toolchain's provisional `Core.String` becomes `Core.Str`.

This proposal establishes only these keywords, `Core` type names, prelude
placement, and the roles and baseline guarantees below; other design details are
left to [future work](#future-work).

Full design documentation updates are deferred to follow-up pull requests; this
pull request adds `TODO` callouts and references in the affected design
documents.

## Details

### Keyword alias semantics

Each keyword evaluates directly to the corresponding `Core` prelude entity.
Parameterized aliases use ordinary call syntax for type arguments, so `buf(T)`
and `Core.Buf(T)` name the same type, and likewise for `box`, `hashmap`, and
`hashset`.

```carbon
fn Process(label: str, items: buf(i32), counts: hashmap(str, i32),
           seen: hashset(i32)) -> (strbuf, box(i32));

// `ProcessQualified` has the same parameter and return types as `Process`.
fn ProcessQualified(label: Core.Str, items: Core.Buf(i32),
                    counts: Core.HashMap(Core.Str, i32),
                    seen: Core.HashSet(i32))
    -> (Core.StrBuf, Core.Box(i32));
```

As keywords, these words cannot be shadowed. Per
[#4864](https://github.com/carbon-language/carbon-lang/pull/4864), developers
can still write
[raw identifiers](/docs/design/lexical_conventions/words.md#raw-identifiers)
whenever an ordinary identifier with one of these spellings is needed:

```carbon
// Error: `buf` is a keyword, so it cannot name a parameter.
fn Checksum(buf: buf(u8)) -> u32;

// OK: `r#buf` is an ordinary identifier.
fn ChecksumRaw(r#buf: buf(u8)) -> u32;
```

### Single-object heap ownership: `box`

A `box(T)` (`Core.Box(T)`) is the sole owner of one heap-allocated object of
type `T`. It is Carbon's counterpart to C++'s `std::unique_ptr<T>`, except that
a formed `box(T)` is never null, like Carbon's pointer type `T*`.

A null pointer represents both the
[unformed state](/docs/design/README.md#unformed-state) of `box(T)` and the
empty state of `Core.Optional(box(T))`. This lets `Core.Optional(box(T))` match
the usual single-pointer representation of a `std::unique_ptr<T>` with the
default deleter. Paralleling
[#6357](https://github.com/carbon-language/carbon-lang/pull/6357), which maps
nullable C++ object pointers `T*` to `Core.Optional(T*)` and non-null
`T* _Nonnull` to `T*`, we expect a future C++ interoperability proposal to map
nullable `std::unique_ptr<T>` to `Core.Optional(box(T))` and non-null
`std::unique_ptr<T> _Nonnull` to `box(T)`.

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
hash map and hash set types, with these baseline properties:

-   **Weak invalidation guarantees**: Any operation that inserts, removes, or
    reallocates entries invalidates all existing pointers, references, and
    iterators into the container. This leaves implementations free to evolve.
    Updating the mapped value of an existing entry in a `hashmap` does not
    invalidate pointers, references, or iterators to map entries.
-   **Immutable keys**: Keys cannot be mutated in place. Changing a key requires
    an operation that counts as removing one entry and inserting another.
-   **Default hasher parameter**: Both types accept a hasher parameter that
    defaults to a fast, weak, non-cryptographic hash and can be overridden when
    stronger or custom hashing is needed.

We expect their API and implementation to closely resemble the Carbon
toolchain's C++ hash containers in [`/common/map.h`](/common/map.h),
[`/common/set.h`](/common/set.h),
[`/common/raw_hashtable.h`](/common/raw_hashtable.h), and
[`/common/hashing.h`](/common/hashing.h), except that `Core.HashMap` and
`Core.HashSet` forbid even key mutations that preserve hashing and equality.

### Concern: types that allocate on the heap

Putting heap-allocating types in the `Core` prelude raises the question of how
Carbon supports
[bare-metal](/docs/project/principles/success_criteria.md#os-platforms) and
other environments without a default heap allocator. This came up in the
[2026-12-17 discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.6un82re27krq#heading=h.axqy1r59v5cs).

We expect heap-allocating types in `Core` to accept an allocator parameter that
defaults to a global allocator. Declaring these types in the prelude does not by
itself create a dependency on a heap allocator. A bare-metal build can omit the
default heap allocator, as in
[Rust's `no_std`](https://docs.rust-embedded.org/book/intro/no-std.html)
environments. In such a Carbon build, we expect uses of the default allocator to
fail to link. Bare-metal code can still use these types with an explicit
allocator, such as an arena or fixed-buffer allocator. Zig handles this by
having everything that allocates take an allocator parameter.

## Rationale

-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write):
    Common vocabulary types get concise names that work in every file without an
    explicit import or a `Core.` prefix. This extends proposal #4682's principle
    that
    [the most common types should have the shortest names](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#privileging-the-most-common-type-names)
    to `box`, `hashmap`, and `hashset`, and supports
    [progressive disclosure](/docs/project/principles/progressive_disclosure.md):
    developers can use `buf(i32)` before learning about `Core` or the prelude.
    As a tradeoff, reserving six words as keywords means ordinary identifiers
    with those spellings must use `r#` under the
    [namespace cleanliness](/docs/project/principles/namespace_cleanliness.md)
    principle.
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code):
    This proposal establishes concise Carbon counterparts for common C++
    vocabulary types, including non-null `box` and `Core.Optional(box(T))` to
    parallel `std::unique_ptr`, alongside `str` for `std::string_view` from
    [#6177](https://github.com/carbon-language/carbon-lang/pull/6177). As a
    tradeoff, inserting or removing an entry in a `hashmap` or `hashset`
    invalidates pointers and references to its other entries, unlike
    `std::unordered_map` and `std::unordered_set`; C++ code that relies on
    pointer stability must change before switching to `hashmap` or `hashset`.
-   [Performance-critical software](/docs/project/goals.md#performance-critical-software):
    Weak invalidation guarantees leave `Core.HashMap` and `Core.HashSet` free to
    use layouts that move entries instead of node-based storage, and the default
    hasher favors speed. Representing the empty state of `Core.Optional(box(T))`
    as a null pointer avoids space overhead.

## Future work

-   Full APIs, type parameter lists, and remaining representation details for
    all six types; for strings, see open leads issue
    [#2065: Ownership and string representation](https://github.com/carbon-language/carbon-lang/issues/2065).
-   C++ interoperability mappings for the five types other than `str`.
-   How a type declares its unformed representation and how `Core.Optional`
    reuses it, which `box` relies on. Pending proposal
    [#7640: Reworking unformed state](https://github.com/carbon-language/carbon-lang/pull/7640)
    covers declaring an unformed representation and illustrates reusing it in an
    `OptionalBox(T)` example, while generic `Core.Optional` integration remains
    future work.
-   The allocator interface and how each heap-allocating type accepts an
    allocator parameter. Once `Core.StrBuf` has defaulted parameters, we expect
    `strbuf` to alias `Core.StrBuf()` so `strbuf` remains written without a type
    argument list.
-   Default arguments for class parameters, if the default hasher and allocator
    are provided that way: Carbon has
    [defaults for interface parameters](/docs/design/generics/details.md#interface-defaults),
    and pending proposal
    [#7521: Default values for function arguments](https://github.com/carbon-language/carbon-lang/pull/7521)
    covers only functions.
-   Avoiding C++ imports from the `Core` prelude when implementing prelude
    types. The
    [2026-05-04 open discussion](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.3ifnhz83n73d#heading=h.p45zfugbmdih)
    raised this concern for implementing `str` in terms of `std::string_view`
    and `strbuf` in terms of `std::string`.
-   Memory-safety integration for ownership and invalidation effects, building
    on [#8118](https://github.com/carbon-language/carbon-lang/pull/8118).

## Alternatives considered

Implicitly importing `Core` names as predeclared identifiers was previously
considered and rejected in proposal #4682
([Implicitly importing `Core.Array(T, N)` to the file scope](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#implicitly-importing-corearrayt-n-to-the-file-scope))
and proposal #4864
([Have both predeclared identifiers and keywords](/proposals/p004864-no-predeclared-identifiers-core-is-a-keyword.md#have-both-predeclared-identifiers-and-keywords)).
For the same frequency rationale applied here, proposal #4682 also rejected
omitting a keyword alias for `Core.Array`
([Just the `Core.Array(T, N)` library type](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#just-the-corearrayt-n-library-type)).

### Keep heap-allocated types and hash maps out of the `Core` prelude

Leads issue
[#2113](https://github.com/carbon-language/carbon-lang/issues/2113) excluded
types dependent on heap memory allocation, hash maps, and other higher-level
containers from `Core`, and the leads
[adopted](https://github.com/carbon-language/carbon-lang/issues/2113#issuecomment-1301589247)
that scope for the prelude. Keeping that exclusion would avoid bare-metal
questions about default heap allocators. It would also avoid
[importing C++ from the prelude](#future-work) if `strbuf` is implemented in
terms of `std::string`.

However, #2113 also included "all the types we give dedicated language syntax"
in `Core`. Its reasons were that developers should not need an explicit `import`
to use language syntax, and that language syntax should not reach unimported
names. It described the initial scope as "a safe place to start" that could
expand in the future. Giving `strbuf`, `buf`, `box`, `hashmap`, and `hashset`
keyword aliases therefore requires placing them in the `Core` prelude.
[Concern: types that allocate on the heap](#concern-types-that-allocate-on-the-heap)
describes how bare-metal builds without a default heap allocator remain
supported.

### `Core.String` and `Core.StringBuf` instead of `Core.Str` and `Core.StrBuf`

Leads issue
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969) considered
spelling the library types out in full as `Core.String` and `Core.StringBuf` or
`Core.StringBuffer`. In the
[rationale](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045)
adopted by the
[leads decision](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3417773935),
`Core.String` was rejected for the non-owning view type because of its
similarity to C++'s owning `std::string`, and proposal
[#6177](https://github.com/carbon-language/carbon-lang/pull/6177) already
adopted `Core.Str` for that reason. Treating `str` and `Core.Str` as a concise
term of art suggests string-like operations without implying ownership, keeps
the keyword and library name aligned, and sets a high bar for any longer
keyword to justify its extra verbosity. Once `str` is in Carbon's lexicon and
`buf` names an owning, growable contiguous container, combining them into
`strbuf` (`Core.StrBuf`) makes the extra characters in `Core.StringBuf` add
little value.

### `str_buf` instead of `strbuf`

In [#5969](https://github.com/carbon-language/carbon-lang/issues/5969), the
initial issue suggested `str_buf`, while later discussion
[proposed `strbuf`](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3246115418)
and
[preferred it](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247249993)
so the keyword reads as a single word rather than a two-word construct, while
still
[keeping `Core.StrBuf` for the library name](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045).
The leads
[decided](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3417773935)
on `strbuf`, noting this was primarily an aesthetic
[painter](/docs/project/evolution.md#painter) decision and one of the easier
choices to change later if necessary.

### Other names for `buf`

The
[2025-07 Carbon summit brainstorming document](https://docs.google.com/document/d/1PxlIwxGFWX0UzOizmuVXDjDU9c8XGw_Z3gq9_T-6FSc/edit?tab=t.0),
linked from
[#5969](https://github.com/carbon-language/carbon-lang/issues/5969), considered
other `Core` type-name candidates for dynamically resizable contiguous storage:

| Name                | Reason not chosen                                                                                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Vector`            | Surprising where the API does not match `std::vector`, and collides with mathematical and graphics vectors                                                                                                         |
| `Vec`               | None recorded in the summit notes; proposal #4682 notes the [clash with math vectors](/proposals/p004682-the-core-array-type-for-direct-storage-immutably-sized-buffers.md#avoiding-confusion-with-other-domains)  |
| `Buffer`            | None recorded                                                                                                                                                                                                      |
| `ArrayList`, `List` | Ambiguous, because C++ uses `list` for linked lists                                                                                                                                                                |
| `DynArray`          | Uses an adjective, and the summit notes cited a C++ namesake                                                                                                                                                       |
| `HeapArray`         | Ambiguous                                                                                                                                                                                                          |
| `Array`             | Already used for fixed-size direct storage in [#4682](https://github.com/carbon-language/carbon-lang/pull/4682)                                                                                                    |

The summit document noted that `Buf` could suggest a fixed-size array that may
overflow, but preferred `Buf` for conveying extensible size, avoiding collisions
with graphics vectors, and following the Rust pattern (as in `Path` and
`PathBuf`) of using the base name for a view and adding `buf` for the owning
form. Based on the
[rationale in #5969](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3247263045),
which also noted that Carbon wants to steer developers toward contiguous
containers whenever they apply, the leads
[adopted](https://github.com/carbon-language/carbon-lang/issues/5969#issuecomment-3417773935)
`buf` (`Core.Buf`) as the term of art for an owning, growable contiguous
container.

### `own` or `owned` instead of `box`

In the
[2026-02-24 memory safety discussion](https://docs.google.com/document/d/1Yt-i5AmF76LSvD4TrWRIAE_92kii6j5yFiW-S7ahzlg/edit?tab=t.rqzlfn8r9nep#heading=h.rs549xyhshh0),
`own` and `owned` were considered because they might make more sense to C++
developers. However, those names do not convey heap allocation, whereas `box`
specifically denotes an owned object in allocated memory and can also be used as
a verb.

### Omit keyword aliases for `Core.HashMap` and `Core.HashSet`

In
[#naming on Discord on 2026-12-23 and 2026-12-24](https://discord.com/channels/655572317891461132/963846118964350976/1585318473393774673),
a concern was raised over whether hash containers should get keywords. Built-in
hash containers are common mostly in less performance-sensitive languages where
one implementation is good enough for almost everyone. As a rule of thumb,
types should not get built-in syntax when choosing them involves meaningful
performance tradeoffs.

However, we now have a hash table implementation that is broadly efficient
without needing specialized variants such as a string-specific hash table.
Offering many containers with different performance tradeoffs has been a
significant usability problem because developers often pick the wrong one. By
contrast, ordered containers still lack a single obvious default, leaving them
ineligible for keywords.

### `map` and `set` instead of `hashmap` and `hashset`

We originally considered `map` and `set` as the most natural names for the hash
containers since they are expected to be used quite often.
[Discussion on 2026-12-17](https://docs.google.com/document/d/1mjllGO3ZCL4qGt9uJHUtcxKoHAGEY7Y999ie4EtBWB8/edit?tab=t.6un82re27krq#heading=h.axqy1r59v5cs)
raised concerns about those names colliding with common variable and method
names, a factor weighed under
[namespace cleanliness](/docs/project/principles/namespace_cleanliness.md#principle).
For example, games might have a "map" describing the layout of a level. In
[#naming on Discord on 2026-12-21](https://discord.com/channels/655572317891461132/963846118964350976/1584692676308107396),
it was also noted that we may want `set` as a keyword for declaring and defining
custom class properties.

### `hmap` and `hset` instead of `hashmap` and `hashset`

Discussion in
[#naming on Discord on 2026-12-18](https://discord.com/channels/655572317891461132/963846118964350976/1583577001699315796)
favored `hmap` and `hset` to leave `map` and `set` available as identifiers.
However, in
[#naming on Discord on 2026-12-21](https://discord.com/channels/655572317891461132/963846118964350976/1584692676308107396),
concerns were raised that `hmap` and `hset` are hard to pronounce, which is a
particular concern for developers who use screen readers. Instead, `hashmap` and
`hashset` were chosen because three extra characters are not bothersome and the
clearer names leave less to teach.
