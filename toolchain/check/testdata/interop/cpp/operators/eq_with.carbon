// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
// EXTRA-ARGS: --target=x86_64-linux-gnu --clang-arg=-std=c++20
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/operators/eq_with.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/operators/eq_with.carbon

// --- returns_bool.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct EqualityComparable {
  auto operator==(EqualityComparable const&) const -> bool;
  auto operator!=(EqualityComparable const&) const -> bool;
};
''';

fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  //@dump-sem-ir-begin
  x == y;
  x != y;
  //@dump-sem-ir-end
}

fn Test(equality_comparable: Cpp.EqualityComparable) {
  EqWith(equality_comparable, equality_comparable);
}

// --- cross_type_equality.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct B1;
struct A1 {
  auto operator==(B1) const -> bool;
  auto operator!=(B1) const -> bool;
};
struct B1 {
  auto operator==(A1) const -> bool;
  auto operator!=(A1) const -> bool;
};

struct B2;
struct A2 {
};
struct B2 {
  auto operator==(A2) const -> bool;
  auto operator!=(A2) const -> bool;
};

struct B3;
struct A3 {
  auto operator==(B3) const -> bool;
  friend auto operator==(B3, A3) -> bool;
};
struct B3 {
  auto operator!=(A3) const -> bool;
  friend auto operator!=(A3, B3) -> bool;
};
''';

fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  //@dump-sem-ir-begin
  x == y;
  x != y;
  //@dump-sem-ir-end
}

fn Test(a1: Cpp.A1, b1: Cpp.B1,
        a2: Cpp.A2, b2: Cpp.B2,
        a3: Cpp.A3, b3: Cpp.B3) {
  EqWith(a1, b1);
  EqWith(b1, a1);

  EqWith(b2, a2);

  EqWith(a3, b3);
  EqWith(b3, a3);
}

// --- fail_todo_returns_boolish.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct NeqBoolish {
  auto operator==(NeqBoolish) const -> bool;
  // CHECK:STDERR:        ╭─┤ fail_todo_returns_boolish.carbon:[[@LINE+21]]:8
  // CHECK:STDERR: ->     │   auto operator!=(NeqBoolish) const -> int;
  // CHECK:STDERR:        ·        ┳
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot implicitly convert expression of type `i32` to `bool`
  // CHECK:STDERR:        ·           ┃        [ConversionFailure]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/operators/comparison.carbon
  // CHECK:STDERR:        │   default fn NotEqual(self, other: Other) -> bool {
  // CHECK:STDERR:        ·   ────────────────────────┬──────────────────┬─────
  // CHECK:STDERR:        ·                           ╰─────────────────────┤ while building thunk to match
  // CHECK:STDERR:        ·                                              │  │ the signature of this function
  // CHECK:STDERR:        ·                                              │  │ [ThunkSignature]
  // CHECK:STDERR:        ·                                              ╰────┤ return type declared here
  // CHECK:STDERR:        ·                                                   │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  auto operator!=(NeqBoolish) const -> int;
};

struct EqBoolish {
  // CHECK:STDERR:        ╭─┤ fail_todo_returns_boolish.carbon:[[@LINE+22]]:8
  // CHECK:STDERR: ->     │   auto operator==(EqBoolish) const -> int*;
  // CHECK:STDERR:        ·        ┳
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot implicitly convert expression of type
  // CHECK:STDERR:        ·           ┃        `Core.Optional(i32* as Core.OptionalStorage)` to `bool`
  // CHECK:STDERR:        ·           ┃        [ConversionFailure]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/operators/comparison.carbon
  // CHECK:STDERR:        │   fn Equal(self, other: Other) -> bool;
  // CHECK:STDERR:        ·   ──────────────────┬─────────────┬────
  // CHECK:STDERR:        ·                     ╰────────────────┤ while building thunk to match the
  // CHECK:STDERR:        ·                                   │  │ signature of this function
  // CHECK:STDERR:        ·                                   │  │ [ThunkSignature]
  // CHECK:STDERR:        ·                                   ╰────┤ return type declared here
  // CHECK:STDERR:        ·                                        │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  auto operator==(EqBoolish) const -> int*;
  auto operator!=(EqBoolish) const -> bool;
};

struct BothBoolish {
  enum Result {
    False,
    True,
  };
  // CHECK:STDERR:        ╭─┤ fail_todo_returns_boolish.carbon:[[@LINE+22]]:8
  // CHECK:STDERR: ->     │   auto operator==(BothBoolish) const -> Result;
  // CHECK:STDERR:        ·        ┳
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot implicitly convert expression of type `Cpp.Result` to
  // CHECK:STDERR:        ·           ┃        `bool`
  // CHECK:STDERR:        ·           ┃        [ConversionFailure]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/operators/comparison.carbon
  // CHECK:STDERR:        │   fn Equal(self, other: Other) -> bool;
  // CHECK:STDERR:        ·   ──────────────────┬─────────────┬────
  // CHECK:STDERR:        ·                     ╰────────────────┤ while building thunk to match the
  // CHECK:STDERR:        ·                                   │  │ signature of this function
  // CHECK:STDERR:        ·                                   │  │ [ThunkSignature]
  // CHECK:STDERR:        ·                                   ╰────┤ return type declared here
  // CHECK:STDERR:        ·                                        │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  auto operator==(BothBoolish) const -> Result;
  // CHECK:STDERR:        ╭─┤ fail_todo_returns_boolish.carbon:[[@LINE+22]]:8
  // CHECK:STDERR: ->     │   auto operator!=(BothBoolish) const -> Result;
  // CHECK:STDERR:        ·        ┳
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot implicitly convert expression of type `Cpp.Result` to
  // CHECK:STDERR:        ·           ┃        `bool`
  // CHECK:STDERR:        ·           ┃        [ConversionFailure]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/operators/comparison.carbon
  // CHECK:STDERR:        │   default fn NotEqual(self, other: Other) -> bool {
  // CHECK:STDERR:        ·   ────────────────────────┬──────────────────┬─────
  // CHECK:STDERR:        ·                           ╰─────────────────────┤ while building thunk to match
  // CHECK:STDERR:        ·                                              │  │ the signature of this function
  // CHECK:STDERR:        ·                                              │  │ [ThunkSignature]
  // CHECK:STDERR:        ·                                              ╰────┤ return type declared here
  // CHECK:STDERR:        ·                                                   │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  auto operator!=(BothBoolish) const -> Result;
};
''';

fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  x == y;
  x != y;
}

fn Test(neq_boolish: Cpp.NeqBoolish,
        eq_boolish: Cpp.EqBoolish,
        both_boolish: Cpp.BothBoolish) {
  EqWith(neq_boolish, neq_boolish);

  EqWith(eq_boolish, eq_boolish);

  EqWith(both_boolish, both_boolish);
}

// --- fail_todo_comparison_rewrites.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct DefaultEqOnly {
public:
  auto operator==(const DefaultEqOnly&) const -> bool = default;
};

struct OnlyEqDeclared {
public:
  auto operator==(OnlyEqDeclared) const -> bool;
};
''';

fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  x == y;
  x != y;
}

fn Test(default_eq_only: Cpp.DefaultEqOnly,
        // CHECK:STDERR:        ╭─┤ fail_todo_comparison_rewrites.carbon:[[@LINE+8]]:33
        // CHECK:STDERR: ->     │         default_spaceship_only: Cpp.DefaultSpaceshipOnly,
        // CHECK:STDERR:        ·                                 ┳━━━━━━━━━━━━━━━━━━━━━━━
        // CHECK:STDERR:        ·                                 ┗━━┫ error: member name `DefaultSpaceshipOnly`
        // CHECK:STDERR:        ·                                    ┃        not found in `Cpp`
        // CHECK:STDERR:        ·                                    ┃        [MemberNameNotFoundInInstScope]
        // CHECK:STDERR:        ╰────
        // CHECK:STDERR:
        default_spaceship_only: Cpp.DefaultSpaceshipOnly,
        only_eq_declared: Cpp.OnlyEqDeclared) {
  // CHECK:STDERR:        ╭─┤ fail_todo_comparison_rewrites.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(default_eq_only, default_eq_only);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: semantics TODO:
  // CHECK:STDERR:        ·      ┃        `Rewriting operator!= using operator== is not supported`
  // CHECK:STDERR:        ·      ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(default_eq_only, default_eq_only);

  EqWith(default_spaceship_only, default_spaceship_only);

  // CHECK:STDERR:        ╭─┤ fail_todo_comparison_rewrites.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(only_eq_declared, only_eq_declared);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: semantics TODO:
  // CHECK:STDERR:        ·      ┃        `Rewriting operator!= using operator== is not supported`
  // CHECK:STDERR:        ·      ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(only_eq_declared, only_eq_declared);
}

// --- fail_never_valid.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct OnlyNeq {
  auto operator!=(OnlyNeq) const -> bool;
};

struct NoRelevantMembers {};

struct EqReturnsVoid {
  auto operator==(EqReturnsVoid) const -> void;
  auto operator!=(EqReturnsVoid) const -> bool;
};

struct NeqReturnsVoid {
  auto operator==(NeqReturnsVoid) const -> bool;
  auto operator!=(NeqReturnsVoid) const -> void;
};

struct DeletedNeq {
  auto operator==(DeletedNeq) const -> bool;
  auto operator!=(DeletedNeq) const -> bool = delete;
};

struct NonConstEq {
  auto operator==(NonConstEq) -> bool;
  auto operator!=(NonConstEq) const -> bool;
};

struct A2 {};
struct B2 {
  auto operator==(A2) const -> bool;
  auto operator!=(A2) const -> bool;
};
''';

fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  x == y;
  x != y;
}

fn Test(only_neq: Cpp.OnlyNeq,
        no_relevant_members: Cpp.NoRelevantMembers,
        eq_returns_void: Cpp.EqReturnsVoid,
        neq_returns_void: Cpp.NeqReturnsVoid,
        deleted_neq: Cpp.DeletedNeq,
        non_const_eq: Cpp.NonConstEq,
        a2: Cpp.A2, b2: Cpp.B2) {
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(only_neq, only_neq);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.OnlyNeq` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.EqWith(Cpp.OnlyNeq)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(only_neq, only_neq);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+16]]:10
  // CHECK:STDERR: ->     │   EqWith(only_non_default_spaceship, only_non_default_spaceship);
  // CHECK:STDERR:        ·          ━━━━━━━━━━━━━┳━━━━━━━━━━━━
  // CHECK:STDERR:        ·                       ┗━━┫ error: name `only_non_default_spaceship` not found
  // CHECK:STDERR:        ·                          ┃        [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+9]]:38
  // CHECK:STDERR: ->     │   EqWith(only_non_default_spaceship, only_non_default_spaceship);
  // CHECK:STDERR:        ·                                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                                      ┗━━┫ error: name
  // CHECK:STDERR:        ·                                         ┃        `only_non_default_spaceship`
  // CHECK:STDERR:        ·                                         ┃        not found
  // CHECK:STDERR:        ·                                         ┃        [NameNotFound]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(only_non_default_spaceship, only_non_default_spaceship);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(no_relevant_members, no_relevant_members);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoRelevantMembers` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.EqWith(Cpp.NoRelevantMembers)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(no_relevant_members, no_relevant_members);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(eq_returns_void, eq_returns_void);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.EqReturnsVoid` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.EqWith(Cpp.EqReturnsVoid)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(eq_returns_void, eq_returns_void);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(neq_returns_void, neq_returns_void);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NeqReturnsVoid` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.EqWith(Cpp.NeqReturnsVoid)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(neq_returns_void, neq_returns_void);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+20]]:34
  // CHECK:STDERR:        │   auto operator==(DeletedNeq) const -> bool;
  // CHECK:STDERR:        ·        ┬
  // CHECK:STDERR:        ·        ╰──┤ candidate function [CppInteropParseNote]
  // CHECK:STDERR:        │   auto operator!=(DeletedNeq) const -> bool = delete;
  // CHECK:STDERR:        ·        ┬
  // CHECK:STDERR:        ·        ╰──┤ candidate function has been explicitly deleted [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(deleted_neq, deleted_neq);
  // CHECK:STDERR:        ·                                  ┳
  // CHECK:STDERR:        ·                                  ┗━━┫ error: overload resolution selected
  // CHECK:STDERR:        ·                                     ┃        deleted operator '!='
  // CHECK:STDERR:        ·                                     ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(deleted_neq, deleted_neq);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(non_const_eq, non_const_eq);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: semantics TODO:
  // CHECK:STDERR:        ·      ┃        `Rewriting operator!= using operator== is not supported`
  // CHECK:STDERR:        ·      ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(non_const_eq, non_const_eq);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn EqWith[U: type, T: Core.EqWith(U)](x: T, y: U) {
  // CHECK:STDERR:        ·    ───┬──
  // CHECK:STDERR:        ·       ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·          │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   EqWith(a2, b2);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.A2` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.EqWith(Cpp.B2)`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  EqWith(a2, b2);
}

// CHECK:STDOUT: --- returns_bool.carbon = $returns_bool
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %EqWith.type.c96fb1.1: type = facet_type <@EqWith.1, @EqWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.98a86a.1: %EqWith.type.c96fb1.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %EqWith.assoc_type.92e927.1: type = assoc_entity_type @EqWith.1, @EqWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.866a15.1: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%Other, %Self.98a86a.1) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.ad6265.1: %EqWith.WithSelf.NotEqual.type.866a15.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.740d4f.1: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%Other, %Self.98a86a.1) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.c66506.1: %EqWith.WithSelf.Equal.type.740d4f.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %EqWith.type.c96fb1.2: type = facet_type <@EqWith.1, @EqWith.1(%U)> [symbolic]
// CHECK:STDOUT:   %pattern_type.054: type = pattern_type %EqWith.type.c96fb1.2 [symbolic]
// CHECK:STDOUT:   %T.patt.1b1: %pattern_type.054 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T: %EqWith.type.c96fb1.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T [symbolic]
// CHECK:STDOUT:   %pattern_type.0a2c1d.2: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %x.param_patt.386: %pattern_type.0a2c1d.2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.d56: %pattern_type.0a2c1d.2 = wrapper_binding_pattern x, %x.param_patt.386 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d1c4.2: type = pattern_type %U [symbolic]
// CHECK:STDOUT:   %y.param_patt.be3: %pattern_type.51d1c4.2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.678: %pattern_type.51d1c4.2 = wrapper_binding_pattern y, %y.param_patt.be3 [symbolic]
// CHECK:STDOUT:   %EqWith.assoc_type.92e927.2: type = assoc_entity_type @EqWith.1, @EqWith.1(%U) [symbolic]
// CHECK:STDOUT:   %assoc0.8ae9dc.2: %EqWith.assoc_type.92e927.2 = assoc_entity element0, imports.%Core.import_ref.73d [symbolic]
// CHECK:STDOUT:   %assoc1.304cf0.2: %EqWith.assoc_type.92e927.2 = assoc_entity element1, imports.%Core.import_ref.7f3 [symbolic]
// CHECK:STDOUT:   %require_complete.629f15.2: <witness> = require_complete_type %EqWith.type.c96fb1.2 [symbolic]
// CHECK:STDOUT:   %assoc0.1aa893.3: %EqWith.assoc_type.92e927.1 = assoc_entity element0, imports.%Core.import_ref.743162.3 [symbolic]
// CHECK:STDOUT:   %EqWith.lookup_impl_witness.65a356.2: <witness> = lookup_impl_witness %T, @EqWith.1, @EqWith.1(%U) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.740d4f.3: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%U, %T) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.866a15.3: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%U, %T) [symbolic]
// CHECK:STDOUT:   %.c553c7.2: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.740d4f.3, %T [symbolic]
// CHECK:STDOUT:   %impl.elem0.c0c0be.2: %.c553c7.2 = impl_witness_access %EqWith.lookup_impl_witness.65a356.2, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d86e02.2: <specific function> = specific_impl_function %impl.elem0.c0c0be.2, @EqWith.WithSelf.Equal(%U, %T) [symbolic]
// CHECK:STDOUT:   %assoc1.724baa.2: %EqWith.assoc_type.92e927.1 = assoc_entity element1, imports.%Core.import_ref.7b0c14.2 [symbolic]
// CHECK:STDOUT:   %.e35: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.866a15.3, %T [symbolic]
// CHECK:STDOUT:   %impl.elem1: %.e35 = impl_witness_access %EqWith.lookup_impl_witness.65a356.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.f51: <specific function> = specific_impl_function %impl.elem1, @EqWith.WithSelf.NotEqual(%U, %T) [symbolic]
// CHECK:STDOUT:   %EqualityComparable: type = class_type @EqualityComparable [concrete]
// CHECK:STDOUT:   %pattern_type.73b: type = pattern_type %EqualityComparable [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %EqWith.type.8d3: type = facet_type <@EqWith.1, @EqWith.1(%EqualityComparable)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.fed: type = assoc_entity_type @EqWith.1, @EqWith.1(%EqualityComparable) [concrete]
// CHECK:STDOUT:   %assoc0.0df: %EqWith.assoc_type.fed = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.a14: %EqWith.assoc_type.fed = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %EqualityComparable.Equal.type: type = fn_type @EqualityComparable.Equal [concrete]
// CHECK:STDOUT:   %EqualityComparable.Equal: %EqualityComparable.Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %EqualityComparable.NotEqual.type: type = fn_type @EqualityComparable.NotEqual [concrete]
// CHECK:STDOUT:   %EqualityComparable.NotEqual: %EqualityComparable.NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5bf: <witness> = custom_witness (%EqualityComparable.Equal, %EqualityComparable.NotEqual), @EqWith.1, @EqWith.1(%EqualityComparable) [concrete]
// CHECK:STDOUT:   %EqWith.facet.325: %EqWith.type.8d3 = facet_value %EqualityComparable, (%custom_witness.5bf) [concrete]
// CHECK:STDOUT:   %pattern_type.4ea: type = pattern_type %EqWith.type.8d3 [concrete]
// CHECK:STDOUT:   %T.patt.466: %pattern_type.4ea = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.427: %pattern_type.73b = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.e43: %pattern_type.73b = wrapper_binding_pattern x, %x.param_patt.427 [concrete]
// CHECK:STDOUT:   %y.param_patt.464: %pattern_type.73b = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.522: %pattern_type.73b = wrapper_binding_pattern y, %y.param_patt.464 [concrete]
// CHECK:STDOUT:   %complete_type.688: <witness> = complete_type_witness %EqWith.type.8d3 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.ce3: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%EqualityComparable, %EqWith.facet.325) [concrete]
// CHECK:STDOUT:   %.d0c: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.ce3, %EqWith.facet.325 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.2b2: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%EqualityComparable, %EqWith.facet.325) [concrete]
// CHECK:STDOUT:   %.b23: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.2b2, %EqWith.facet.325 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.fc7: @EqWith.WithSelf.%EqWith.assoc_type (%EqWith.assoc_type.92e927.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%assoc0 (constants.%assoc0.1aa893.3)]
// CHECK:STDOUT:   %Core.import_ref.74a: @EqWith.WithSelf.%EqWith.assoc_type (%EqWith.assoc_type.92e927.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%assoc1 (constants.%assoc1.724baa.2)]
// CHECK:STDOUT:   %Core.import_ref.7f3: @EqWith.WithSelf.%EqWith.WithSelf.NotEqual.type (%EqWith.WithSelf.NotEqual.type.866a15.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%EqWith.WithSelf.NotEqual (constants.%EqWith.WithSelf.NotEqual.ad6265.1)]
// CHECK:STDOUT:   %Core.import_ref.73d: @EqWith.WithSelf.%EqWith.WithSelf.Equal.type (%EqWith.WithSelf.Equal.type.740d4f.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%EqWith.WithSelf.Equal (constants.%EqWith.WithSelf.Equal.c66506.1)]
// CHECK:STDOUT:   %Core.import_ref.743162.3 = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.7b0c14.2 = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @EqWith.loc11(%U.loc11_12.2: type, %T.loc11_21.2: @EqWith.loc11.%EqWith.type.loc11_36.1 (%EqWith.type.c96fb1.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc13: <witness> = require_complete_type %EqWith.type.loc11_36.1 [symbolic = %require_complete.loc13 (constants.%require_complete.629f15.2)]
// CHECK:STDOUT:   %EqWith.assoc_type: type = assoc_entity_type @EqWith.1, @EqWith.1(%U.loc11_12.1) [symbolic = %EqWith.assoc_type (constants.%EqWith.assoc_type.92e927.2)]
// CHECK:STDOUT:   %assoc0: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = assoc_entity element0, imports.%Core.import_ref.73d [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%U.loc11_12.1, %T.loc11_21.1) [symbolic = %EqWith.WithSelf.Equal.type (constants.%EqWith.WithSelf.Equal.type.740d4f.3)]
// CHECK:STDOUT:   %.loc13_5.2: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type, %T.loc11_21.1 [symbolic = %.loc13_5.2 (constants.%.c553c7.2)]
// CHECK:STDOUT:   %EqWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc11_21.1, @EqWith.1, @EqWith.1(%U.loc11_12.1) [symbolic = %EqWith.lookup_impl_witness (constants.%EqWith.lookup_impl_witness.65a356.2)]
// CHECK:STDOUT:   %impl.elem0.loc13_5.2: @EqWith.loc11.%.loc13_5.2 (%.c553c7.2) = impl_witness_access %EqWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc13_5.2 (constants.%impl.elem0.c0c0be.2)]
// CHECK:STDOUT:   %specific_impl_fn.loc13_5.2: <specific function> = specific_impl_function %impl.elem0.loc13_5.2, @EqWith.WithSelf.Equal(%U.loc11_12.1, %T.loc11_21.1) [symbolic = %specific_impl_fn.loc13_5.2 (constants.%specific_impl_fn.d86e02.2)]
// CHECK:STDOUT:   %assoc1: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = assoc_entity element1, imports.%Core.import_ref.7f3 [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%U.loc11_12.1, %T.loc11_21.1) [symbolic = %EqWith.WithSelf.NotEqual.type (constants.%EqWith.WithSelf.NotEqual.type.866a15.3)]
// CHECK:STDOUT:   %.loc14_5.2: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type, %T.loc11_21.1 [symbolic = %.loc14_5.2 (constants.%.e35)]
// CHECK:STDOUT:   %impl.elem1.loc14_5.2: @EqWith.loc11.%.loc14_5.2 (%.e35) = impl_witness_access %EqWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc14_5.2 (constants.%impl.elem1)]
// CHECK:STDOUT:   %specific_impl_fn.loc14_5.2: <specific function> = specific_impl_function %impl.elem1.loc14_5.2, @EqWith.WithSelf.NotEqual(%U.loc11_12.1, %T.loc11_21.1) [symbolic = %specific_impl_fn.loc14_5.2 (constants.%specific_impl_fn.f51)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: @EqWith.loc11.%T.as_type.loc11_42.1 (%T.as_type), %y.param: @EqWith.loc11.%U.loc11_12.1 (%U)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref.loc13: @EqWith.loc11.%T.as_type.loc11_42.1 (%T.as_type) = name_ref x, %x
// CHECK:STDOUT:     %y.ref.loc13: @EqWith.loc11.%U.loc11_12.1 (%U) = name_ref y, %y
// CHECK:STDOUT:     %EqWith.type.loc13: type = facet_type <@EqWith.1, @EqWith.1(constants.%U)> [symbolic = %EqWith.type.loc11_36.1 (constants.%EqWith.type.c96fb1.2)]
// CHECK:STDOUT:     %.loc13_5.1: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = specific_constant imports.%Core.import_ref.fc7, @EqWith.WithSelf(constants.%U, constants.%Self.98a86a.1) [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:     %Equal.ref: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = name_ref Equal, %.loc13_5.1 [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:     %impl.elem0.loc13_5.1: @EqWith.loc11.%.loc13_5.2 (%.c553c7.2) = impl_witness_access constants.%EqWith.lookup_impl_witness.65a356.2, element0 [symbolic = %impl.elem0.loc13_5.2 (constants.%impl.elem0.c0c0be.2)]
// CHECK:STDOUT:     %bound_method.loc13_5.1: <bound method> = bound_method %x.ref.loc13, %impl.elem0.loc13_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc13_5.1: <specific function> = specific_impl_function %impl.elem0.loc13_5.1, @EqWith.WithSelf.Equal(constants.%U, constants.%T) [symbolic = %specific_impl_fn.loc13_5.2 (constants.%specific_impl_fn.d86e02.2)]
// CHECK:STDOUT:     %bound_method.loc13_5.2: <bound method> = bound_method %x.ref.loc13, %specific_impl_fn.loc13_5.1
// CHECK:STDOUT:     %EqWith.WithSelf.Equal.call: init bool = call %bound_method.loc13_5.2(%x.ref.loc13, %y.ref.loc13)
// CHECK:STDOUT:     %x.ref.loc14: @EqWith.loc11.%T.as_type.loc11_42.1 (%T.as_type) = name_ref x, %x
// CHECK:STDOUT:     %y.ref.loc14: @EqWith.loc11.%U.loc11_12.1 (%U) = name_ref y, %y
// CHECK:STDOUT:     %EqWith.type.loc14: type = facet_type <@EqWith.1, @EqWith.1(constants.%U)> [symbolic = %EqWith.type.loc11_36.1 (constants.%EqWith.type.c96fb1.2)]
// CHECK:STDOUT:     %.loc14_5.1: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = specific_constant imports.%Core.import_ref.74a, @EqWith.WithSelf(constants.%U, constants.%Self.98a86a.1) [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:     %NotEqual.ref: @EqWith.loc11.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = name_ref NotEqual, %.loc14_5.1 [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:     %impl.elem1.loc14_5.1: @EqWith.loc11.%.loc14_5.2 (%.e35) = impl_witness_access constants.%EqWith.lookup_impl_witness.65a356.2, element1 [symbolic = %impl.elem1.loc14_5.2 (constants.%impl.elem1)]
// CHECK:STDOUT:     %bound_method.loc14_5.1: <bound method> = bound_method %x.ref.loc14, %impl.elem1.loc14_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc14_5.1: <specific function> = specific_impl_function %impl.elem1.loc14_5.1, @EqWith.WithSelf.NotEqual(constants.%U, constants.%T) [symbolic = %specific_impl_fn.loc14_5.2 (constants.%specific_impl_fn.f51)]
// CHECK:STDOUT:     %bound_method.loc14_5.2: <bound method> = bound_method %x.ref.loc14, %specific_impl_fn.loc14_5.1
// CHECK:STDOUT:     %EqWith.WithSelf.NotEqual.call: init bool = call %bound_method.loc14_5.2(%x.ref.loc14, %y.ref.loc14)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc11(constants.%U, constants.%T) {
// CHECK:STDOUT:   %U.patt.loc11_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc11_12.1 => constants.%U
// CHECK:STDOUT:   %EqWith.type.loc11_36.1 => constants.%EqWith.type.c96fb1.2
// CHECK:STDOUT:   %pattern_type.loc11_21 => constants.%pattern_type.054
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.1b1
// CHECK:STDOUT:   %T.loc11_21.1 => constants.%T
// CHECK:STDOUT:   %T.as_type.loc11_42.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type.loc11_40 => constants.%pattern_type.0a2c1d.2
// CHECK:STDOUT:   %x.param_patt.loc11_40.2 => constants.%x.param_patt.386
// CHECK:STDOUT:   %x.patt.loc11_40.2 => constants.%x.patt.d56
// CHECK:STDOUT:   %pattern_type.loc11_46 => constants.%pattern_type.51d1c4.2
// CHECK:STDOUT:   %y.param_patt.loc11_46.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc11_46.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc11(constants.%EqualityComparable, constants.%EqWith.facet.325) {
// CHECK:STDOUT:   %U.patt.loc11_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc11_12.1 => constants.%EqualityComparable
// CHECK:STDOUT:   %EqWith.type.loc11_36.1 => constants.%EqWith.type.8d3
// CHECK:STDOUT:   %pattern_type.loc11_21 => constants.%pattern_type.4ea
// CHECK:STDOUT:   %T.patt.loc11_21.2 => constants.%T.patt.466
// CHECK:STDOUT:   %T.loc11_21.1 => constants.%EqWith.facet.325
// CHECK:STDOUT:   %T.as_type.loc11_42.1 => constants.%EqualityComparable
// CHECK:STDOUT:   %pattern_type.loc11_40 => constants.%pattern_type.73b
// CHECK:STDOUT:   %x.param_patt.loc11_40.2 => constants.%x.param_patt.427
// CHECK:STDOUT:   %x.patt.loc11_40.2 => constants.%x.patt.e43
// CHECK:STDOUT:   %pattern_type.loc11_46 => constants.%pattern_type.73b
// CHECK:STDOUT:   %y.param_patt.loc11_46.2 => constants.%y.param_patt.464
// CHECK:STDOUT:   %y.patt.loc11_46.2 => constants.%y.patt.522
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc11_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc11_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc13 => constants.%complete_type.688
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.fed
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.0df
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.ce3
// CHECK:STDOUT:   %.loc13_5.2 => constants.%.d0c
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.5bf
// CHECK:STDOUT:   %impl.elem0.loc13_5.2 => constants.%EqualityComparable.Equal
// CHECK:STDOUT:   %specific_impl_fn.loc13_5.2 => constants.%EqualityComparable.Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a14
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.2b2
// CHECK:STDOUT:   %.loc14_5.2 => constants.%.b23
// CHECK:STDOUT:   %impl.elem1.loc14_5.2 => constants.%EqualityComparable.NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc14_5.2 => constants.%EqualityComparable.NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- cross_type_equality.carbon = $cross_type_equality
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %U.patt: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %EqWith.type.c96fb1.1: type = facet_type <@EqWith.1, @EqWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.98a86a.1: %EqWith.type.c96fb1.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %EqWith.assoc_type.92e927.1: type = assoc_entity_type @EqWith.1, @EqWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.866a15.1: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%Other, %Self.98a86a.1) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.ad6265.1: %EqWith.WithSelf.NotEqual.type.866a15.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.740d4f.1: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%Other, %Self.98a86a.1) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.c66506.1: %EqWith.WithSelf.Equal.type.740d4f.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %EqWith.type.c96fb1.2: type = facet_type <@EqWith.1, @EqWith.1(%U)> [symbolic]
// CHECK:STDOUT:   %pattern_type.054: type = pattern_type %EqWith.type.c96fb1.2 [symbolic]
// CHECK:STDOUT:   %T.patt.1b1: %pattern_type.054 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T: %EqWith.type.c96fb1.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type: type = facet_access_type %T [symbolic]
// CHECK:STDOUT:   %pattern_type.0a2c1d.2: type = pattern_type %T.as_type [symbolic]
// CHECK:STDOUT:   %x.param_patt.386: %pattern_type.0a2c1d.2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.d56: %pattern_type.0a2c1d.2 = wrapper_binding_pattern x, %x.param_patt.386 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d1c4.2: type = pattern_type %U [symbolic]
// CHECK:STDOUT:   %y.param_patt.be3: %pattern_type.51d1c4.2 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.678: %pattern_type.51d1c4.2 = wrapper_binding_pattern y, %y.param_patt.be3 [symbolic]
// CHECK:STDOUT:   %EqWith.assoc_type.92e927.2: type = assoc_entity_type @EqWith.1, @EqWith.1(%U) [symbolic]
// CHECK:STDOUT:   %assoc0.8ae9dc.2: %EqWith.assoc_type.92e927.2 = assoc_entity element0, imports.%Core.import_ref.73d [symbolic]
// CHECK:STDOUT:   %assoc1.304cf0.2: %EqWith.assoc_type.92e927.2 = assoc_entity element1, imports.%Core.import_ref.7f3 [symbolic]
// CHECK:STDOUT:   %require_complete.629f15.2: <witness> = require_complete_type %EqWith.type.c96fb1.2 [symbolic]
// CHECK:STDOUT:   %assoc0.1aa893.3: %EqWith.assoc_type.92e927.1 = assoc_entity element0, imports.%Core.import_ref.743162.3 [symbolic]
// CHECK:STDOUT:   %EqWith.lookup_impl_witness.65a356.2: <witness> = lookup_impl_witness %T, @EqWith.1, @EqWith.1(%U) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.740d4f.3: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%U, %T) [symbolic]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.866a15.3: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%U, %T) [symbolic]
// CHECK:STDOUT:   %.c553c7.2: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.740d4f.3, %T [symbolic]
// CHECK:STDOUT:   %impl.elem0.c0c0be.2: %.c553c7.2 = impl_witness_access %EqWith.lookup_impl_witness.65a356.2, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d86e02.2: <specific function> = specific_impl_function %impl.elem0.c0c0be.2, @EqWith.WithSelf.Equal(%U, %T) [symbolic]
// CHECK:STDOUT:   %assoc1.724baa.2: %EqWith.assoc_type.92e927.1 = assoc_entity element1, imports.%Core.import_ref.7b0c14.2 [symbolic]
// CHECK:STDOUT:   %.e35: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.866a15.3, %T [symbolic]
// CHECK:STDOUT:   %impl.elem1: %.e35 = impl_witness_access %EqWith.lookup_impl_witness.65a356.2, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.f51: <specific function> = specific_impl_function %impl.elem1, @EqWith.WithSelf.NotEqual(%U, %T) [symbolic]
// CHECK:STDOUT:   %A1: type = class_type @A1 [concrete]
// CHECK:STDOUT:   %pattern_type.3b4: type = pattern_type %A1 [concrete]
// CHECK:STDOUT:   %B1: type = class_type @B1 [concrete]
// CHECK:STDOUT:   %pattern_type.5b2: type = pattern_type %B1 [concrete]
// CHECK:STDOUT:   %A2: type = class_type @A2 [concrete]
// CHECK:STDOUT:   %pattern_type.9f0: type = pattern_type %A2 [concrete]
// CHECK:STDOUT:   %B2: type = class_type @B2 [concrete]
// CHECK:STDOUT:   %pattern_type.d1e: type = pattern_type %B2 [concrete]
// CHECK:STDOUT:   %A3: type = class_type @A3 [concrete]
// CHECK:STDOUT:   %pattern_type.7fe: type = pattern_type %A3 [concrete]
// CHECK:STDOUT:   %B3: type = class_type @B3 [concrete]
// CHECK:STDOUT:   %pattern_type.2dd: type = pattern_type %B3 [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %EqWith.type.253: type = facet_type <@EqWith.1, @EqWith.1(%B1)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.d5f: type = assoc_entity_type @EqWith.1, @EqWith.1(%B1) [concrete]
// CHECK:STDOUT:   %assoc0.6f5: %EqWith.assoc_type.d5f = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.e82: %EqWith.assoc_type.d5f = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %A1.Equal.type: type = fn_type @A1.Equal [concrete]
// CHECK:STDOUT:   %A1.Equal: %A1.Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %A1.NotEqual.type: type = fn_type @A1.NotEqual [concrete]
// CHECK:STDOUT:   %A1.NotEqual: %A1.NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.908: <witness> = custom_witness (%A1.Equal, %A1.NotEqual), @EqWith.1, @EqWith.1(%B1) [concrete]
// CHECK:STDOUT:   %EqWith.facet.391: %EqWith.type.253 = facet_value %A1, (%custom_witness.908) [concrete]
// CHECK:STDOUT:   %pattern_type.d3f: type = pattern_type %EqWith.type.253 [concrete]
// CHECK:STDOUT:   %T.patt.634: %pattern_type.d3f = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.c7f: %pattern_type.3b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.efd: %pattern_type.3b4 = wrapper_binding_pattern x, %x.param_patt.c7f [concrete]
// CHECK:STDOUT:   %y.param_patt.9d7: %pattern_type.5b2 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.9fc: %pattern_type.5b2 = wrapper_binding_pattern y, %y.param_patt.9d7 [concrete]
// CHECK:STDOUT:   %EqWith.type.4f1: type = facet_type <@EqWith.1, @EqWith.1(%A1)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.e22: type = assoc_entity_type @EqWith.1, @EqWith.1(%A1) [concrete]
// CHECK:STDOUT:   %assoc0.2d1: %EqWith.assoc_type.e22 = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.334: %EqWith.assoc_type.e22 = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %B1.Equal.type: type = fn_type @B1.Equal [concrete]
// CHECK:STDOUT:   %B1.Equal: %B1.Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %B1.NotEqual.type: type = fn_type @B1.NotEqual [concrete]
// CHECK:STDOUT:   %B1.NotEqual: %B1.NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.abd: <witness> = custom_witness (%B1.Equal, %B1.NotEqual), @EqWith.1, @EqWith.1(%A1) [concrete]
// CHECK:STDOUT:   %EqWith.facet.e9f: %EqWith.type.4f1 = facet_value %B1, (%custom_witness.abd) [concrete]
// CHECK:STDOUT:   %pattern_type.be9: type = pattern_type %EqWith.type.4f1 [concrete]
// CHECK:STDOUT:   %T.patt.584: %pattern_type.be9 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.bff: %pattern_type.5b2 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.033: %pattern_type.5b2 = wrapper_binding_pattern x, %x.param_patt.bff [concrete]
// CHECK:STDOUT:   %y.param_patt.257: %pattern_type.3b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.ab9: %pattern_type.3b4 = wrapper_binding_pattern y, %y.param_patt.257 [concrete]
// CHECK:STDOUT:   %EqWith.type.23a: type = facet_type <@EqWith.1, @EqWith.1(%A2)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.491: type = assoc_entity_type @EqWith.1, @EqWith.1(%A2) [concrete]
// CHECK:STDOUT:   %assoc0.074: %EqWith.assoc_type.491 = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.49a: %EqWith.assoc_type.491 = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %B2.Equal.type: type = fn_type @B2.Equal [concrete]
// CHECK:STDOUT:   %B2.Equal: %B2.Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %B2.NotEqual.type: type = fn_type @B2.NotEqual [concrete]
// CHECK:STDOUT:   %B2.NotEqual: %B2.NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b31: <witness> = custom_witness (%B2.Equal, %B2.NotEqual), @EqWith.1, @EqWith.1(%A2) [concrete]
// CHECK:STDOUT:   %EqWith.facet.a8c: %EqWith.type.23a = facet_value %B2, (%custom_witness.b31) [concrete]
// CHECK:STDOUT:   %pattern_type.077: type = pattern_type %EqWith.type.23a [concrete]
// CHECK:STDOUT:   %T.patt.f1c: %pattern_type.077 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.0e6: %pattern_type.d1e = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.d0b: %pattern_type.d1e = wrapper_binding_pattern x, %x.param_patt.0e6 [concrete]
// CHECK:STDOUT:   %y.param_patt.a4f: %pattern_type.9f0 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.a96: %pattern_type.9f0 = wrapper_binding_pattern y, %y.param_patt.a4f [concrete]
// CHECK:STDOUT:   %EqWith.type.ef6: type = facet_type <@EqWith.1, @EqWith.1(%B3)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.a72: type = assoc_entity_type @EqWith.1, @EqWith.1(%B3) [concrete]
// CHECK:STDOUT:   %assoc0.5ea: %EqWith.assoc_type.a72 = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.240: %EqWith.assoc_type.a72 = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %A3.Equal.type: type = fn_type @A3.Equal [concrete]
// CHECK:STDOUT:   %A3.Equal: %A3.Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.910: <witness> = custom_witness (%A3.Equal, %NotEqual), @EqWith.1, @EqWith.1(%B3) [concrete]
// CHECK:STDOUT:   %EqWith.facet.ed8: %EqWith.type.ef6 = facet_value %A3, (%custom_witness.910) [concrete]
// CHECK:STDOUT:   %pattern_type.3c2: type = pattern_type %EqWith.type.ef6 [concrete]
// CHECK:STDOUT:   %T.patt.b5f: %pattern_type.3c2 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.429: %pattern_type.7fe = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.39e: %pattern_type.7fe = wrapper_binding_pattern x, %x.param_patt.429 [concrete]
// CHECK:STDOUT:   %y.param_patt.b51: %pattern_type.2dd = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.e2b: %pattern_type.2dd = wrapper_binding_pattern y, %y.param_patt.b51 [concrete]
// CHECK:STDOUT:   %EqWith.type.fdd: type = facet_type <@EqWith.1, @EqWith.1(%A3)> [concrete]
// CHECK:STDOUT:   %EqWith.assoc_type.532: type = assoc_entity_type @EqWith.1, @EqWith.1(%A3) [concrete]
// CHECK:STDOUT:   %assoc0.c1c: %EqWith.assoc_type.532 = assoc_entity element0, imports.%Core.import_ref.73d [concrete]
// CHECK:STDOUT:   %assoc1.828: %EqWith.assoc_type.532 = assoc_entity element1, imports.%Core.import_ref.7f3 [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %B3.NotEqual.type: type = fn_type @B3.NotEqual [concrete]
// CHECK:STDOUT:   %B3.NotEqual: %B3.NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.7d4: <witness> = custom_witness (%Equal, %B3.NotEqual), @EqWith.1, @EqWith.1(%A3) [concrete]
// CHECK:STDOUT:   %EqWith.facet.8cc: %EqWith.type.fdd = facet_value %B3, (%custom_witness.7d4) [concrete]
// CHECK:STDOUT:   %pattern_type.c27: type = pattern_type %EqWith.type.fdd [concrete]
// CHECK:STDOUT:   %T.patt.135: %pattern_type.c27 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.param_patt.074: %pattern_type.2dd = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.9ae: %pattern_type.2dd = wrapper_binding_pattern x, %x.param_patt.074 [concrete]
// CHECK:STDOUT:   %y.param_patt.d86: %pattern_type.7fe = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.426: %pattern_type.7fe = wrapper_binding_pattern y, %y.param_patt.d86 [concrete]
// CHECK:STDOUT:   %complete_type.b62: <witness> = complete_type_witness %EqWith.type.253 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.3db: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%B1, %EqWith.facet.391) [concrete]
// CHECK:STDOUT:   %.3d1: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.3db, %EqWith.facet.391 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.f68: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%B1, %EqWith.facet.391) [concrete]
// CHECK:STDOUT:   %.bec: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.f68, %EqWith.facet.391 [concrete]
// CHECK:STDOUT:   %complete_type.69c: <witness> = complete_type_witness %EqWith.type.4f1 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.945: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%A1, %EqWith.facet.e9f) [concrete]
// CHECK:STDOUT:   %.3b8: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.945, %EqWith.facet.e9f [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.873: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%A1, %EqWith.facet.e9f) [concrete]
// CHECK:STDOUT:   %.1cc: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.873, %EqWith.facet.e9f [concrete]
// CHECK:STDOUT:   %complete_type.89a: <witness> = complete_type_witness %EqWith.type.23a [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.8d1: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%A2, %EqWith.facet.a8c) [concrete]
// CHECK:STDOUT:   %.b4b: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.8d1, %EqWith.facet.a8c [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.59e: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%A2, %EqWith.facet.a8c) [concrete]
// CHECK:STDOUT:   %.ab8: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.59e, %EqWith.facet.a8c [concrete]
// CHECK:STDOUT:   %complete_type.e44: <witness> = complete_type_witness %EqWith.type.ef6 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.f6a: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%B3, %EqWith.facet.ed8) [concrete]
// CHECK:STDOUT:   %.fbb: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.f6a, %EqWith.facet.ed8 [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.fc1: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%B3, %EqWith.facet.ed8) [concrete]
// CHECK:STDOUT:   %.77f: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.fc1, %EqWith.facet.ed8 [concrete]
// CHECK:STDOUT:   %complete_type.3b9: <witness> = complete_type_witness %EqWith.type.fdd [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type.282: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%A3, %EqWith.facet.8cc) [concrete]
// CHECK:STDOUT:   %.14a: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type.282, %EqWith.facet.8cc [concrete]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type.37c: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%A3, %EqWith.facet.8cc) [concrete]
// CHECK:STDOUT:   %.989: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type.37c, %EqWith.facet.8cc [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.fc7: @EqWith.WithSelf.%EqWith.assoc_type (%EqWith.assoc_type.92e927.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%assoc0 (constants.%assoc0.1aa893.3)]
// CHECK:STDOUT:   %Core.import_ref.74a: @EqWith.WithSelf.%EqWith.assoc_type (%EqWith.assoc_type.92e927.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%assoc1 (constants.%assoc1.724baa.2)]
// CHECK:STDOUT:   %Core.import_ref.7f3: @EqWith.WithSelf.%EqWith.WithSelf.NotEqual.type (%EqWith.WithSelf.NotEqual.type.866a15.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%EqWith.WithSelf.NotEqual (constants.%EqWith.WithSelf.NotEqual.ad6265.1)]
// CHECK:STDOUT:   %Core.import_ref.73d: @EqWith.WithSelf.%EqWith.WithSelf.Equal.type (%EqWith.WithSelf.Equal.type.740d4f.1) = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, loaded [symbolic = @EqWith.WithSelf.%EqWith.WithSelf.Equal (constants.%EqWith.WithSelf.Equal.c66506.1)]
// CHECK:STDOUT:   %Core.import_ref.743162.3 = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.7b0c14.2 = import_ref Core//prelude/operators/comparison, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @EqWith.loc34(%U.loc34_12.2: type, %T.loc34_21.2: @EqWith.loc34.%EqWith.type.loc34_36.1 (%EqWith.type.c96fb1.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc36: <witness> = require_complete_type %EqWith.type.loc34_36.1 [symbolic = %require_complete.loc36 (constants.%require_complete.629f15.2)]
// CHECK:STDOUT:   %EqWith.assoc_type: type = assoc_entity_type @EqWith.1, @EqWith.1(%U.loc34_12.1) [symbolic = %EqWith.assoc_type (constants.%EqWith.assoc_type.92e927.2)]
// CHECK:STDOUT:   %assoc0: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = assoc_entity element0, imports.%Core.import_ref.73d [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type: type = fn_type @EqWith.WithSelf.Equal, @EqWith.WithSelf(%U.loc34_12.1, %T.loc34_21.1) [symbolic = %EqWith.WithSelf.Equal.type (constants.%EqWith.WithSelf.Equal.type.740d4f.3)]
// CHECK:STDOUT:   %.loc36_5.2: type = fn_type_with_self_type %EqWith.WithSelf.Equal.type, %T.loc34_21.1 [symbolic = %.loc36_5.2 (constants.%.c553c7.2)]
// CHECK:STDOUT:   %EqWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc34_21.1, @EqWith.1, @EqWith.1(%U.loc34_12.1) [symbolic = %EqWith.lookup_impl_witness (constants.%EqWith.lookup_impl_witness.65a356.2)]
// CHECK:STDOUT:   %impl.elem0.loc36_5.2: @EqWith.loc34.%.loc36_5.2 (%.c553c7.2) = impl_witness_access %EqWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc36_5.2 (constants.%impl.elem0.c0c0be.2)]
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2: <specific function> = specific_impl_function %impl.elem0.loc36_5.2, @EqWith.WithSelf.Equal(%U.loc34_12.1, %T.loc34_21.1) [symbolic = %specific_impl_fn.loc36_5.2 (constants.%specific_impl_fn.d86e02.2)]
// CHECK:STDOUT:   %assoc1: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = assoc_entity element1, imports.%Core.import_ref.7f3 [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type: type = fn_type @EqWith.WithSelf.NotEqual, @EqWith.WithSelf(%U.loc34_12.1, %T.loc34_21.1) [symbolic = %EqWith.WithSelf.NotEqual.type (constants.%EqWith.WithSelf.NotEqual.type.866a15.3)]
// CHECK:STDOUT:   %.loc37_5.2: type = fn_type_with_self_type %EqWith.WithSelf.NotEqual.type, %T.loc34_21.1 [symbolic = %.loc37_5.2 (constants.%.e35)]
// CHECK:STDOUT:   %impl.elem1.loc37_5.2: @EqWith.loc34.%.loc37_5.2 (%.e35) = impl_witness_access %EqWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc37_5.2 (constants.%impl.elem1)]
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2: <specific function> = specific_impl_function %impl.elem1.loc37_5.2, @EqWith.WithSelf.NotEqual(%U.loc34_12.1, %T.loc34_21.1) [symbolic = %specific_impl_fn.loc37_5.2 (constants.%specific_impl_fn.f51)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: @EqWith.loc34.%T.as_type.loc34_42.1 (%T.as_type), %y.param: @EqWith.loc34.%U.loc34_12.1 (%U)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref.loc36: @EqWith.loc34.%T.as_type.loc34_42.1 (%T.as_type) = name_ref x, %x
// CHECK:STDOUT:     %y.ref.loc36: @EqWith.loc34.%U.loc34_12.1 (%U) = name_ref y, %y
// CHECK:STDOUT:     %EqWith.type.loc36: type = facet_type <@EqWith.1, @EqWith.1(constants.%U)> [symbolic = %EqWith.type.loc34_36.1 (constants.%EqWith.type.c96fb1.2)]
// CHECK:STDOUT:     %.loc36_5.1: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = specific_constant imports.%Core.import_ref.fc7, @EqWith.WithSelf(constants.%U, constants.%Self.98a86a.1) [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:     %Equal.ref: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = name_ref Equal, %.loc36_5.1 [symbolic = %assoc0 (constants.%assoc0.8ae9dc.2)]
// CHECK:STDOUT:     %impl.elem0.loc36_5.1: @EqWith.loc34.%.loc36_5.2 (%.c553c7.2) = impl_witness_access constants.%EqWith.lookup_impl_witness.65a356.2, element0 [symbolic = %impl.elem0.loc36_5.2 (constants.%impl.elem0.c0c0be.2)]
// CHECK:STDOUT:     %bound_method.loc36_5.1: <bound method> = bound_method %x.ref.loc36, %impl.elem0.loc36_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc36_5.1: <specific function> = specific_impl_function %impl.elem0.loc36_5.1, @EqWith.WithSelf.Equal(constants.%U, constants.%T) [symbolic = %specific_impl_fn.loc36_5.2 (constants.%specific_impl_fn.d86e02.2)]
// CHECK:STDOUT:     %bound_method.loc36_5.2: <bound method> = bound_method %x.ref.loc36, %specific_impl_fn.loc36_5.1
// CHECK:STDOUT:     %EqWith.WithSelf.Equal.call: init bool = call %bound_method.loc36_5.2(%x.ref.loc36, %y.ref.loc36)
// CHECK:STDOUT:     %x.ref.loc37: @EqWith.loc34.%T.as_type.loc34_42.1 (%T.as_type) = name_ref x, %x
// CHECK:STDOUT:     %y.ref.loc37: @EqWith.loc34.%U.loc34_12.1 (%U) = name_ref y, %y
// CHECK:STDOUT:     %EqWith.type.loc37: type = facet_type <@EqWith.1, @EqWith.1(constants.%U)> [symbolic = %EqWith.type.loc34_36.1 (constants.%EqWith.type.c96fb1.2)]
// CHECK:STDOUT:     %.loc37_5.1: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = specific_constant imports.%Core.import_ref.74a, @EqWith.WithSelf(constants.%U, constants.%Self.98a86a.1) [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:     %NotEqual.ref: @EqWith.loc34.%EqWith.assoc_type (%EqWith.assoc_type.92e927.2) = name_ref NotEqual, %.loc37_5.1 [symbolic = %assoc1 (constants.%assoc1.304cf0.2)]
// CHECK:STDOUT:     %impl.elem1.loc37_5.1: @EqWith.loc34.%.loc37_5.2 (%.e35) = impl_witness_access constants.%EqWith.lookup_impl_witness.65a356.2, element1 [symbolic = %impl.elem1.loc37_5.2 (constants.%impl.elem1)]
// CHECK:STDOUT:     %bound_method.loc37_5.1: <bound method> = bound_method %x.ref.loc37, %impl.elem1.loc37_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc37_5.1: <specific function> = specific_impl_function %impl.elem1.loc37_5.1, @EqWith.WithSelf.NotEqual(constants.%U, constants.%T) [symbolic = %specific_impl_fn.loc37_5.2 (constants.%specific_impl_fn.f51)]
// CHECK:STDOUT:     %bound_method.loc37_5.2: <bound method> = bound_method %x.ref.loc37, %specific_impl_fn.loc37_5.1
// CHECK:STDOUT:     %EqWith.WithSelf.NotEqual.call: init bool = call %bound_method.loc37_5.2(%x.ref.loc37, %y.ref.loc37)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%U, constants.%T) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%U
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.c96fb1.2
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.054
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.1b1
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%T
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%T.as_type
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.0a2c1d.2
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.386
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.d56
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.51d1c4.2
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%B1, constants.%EqWith.facet.391) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%B1
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.253
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.d3f
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.634
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%EqWith.facet.391
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%A1
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.3b4
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.c7f
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.efd
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.5b2
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.9d7
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.9fc
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc34_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc34_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc36 => constants.%complete_type.b62
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.d5f
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.6f5
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.3db
// CHECK:STDOUT:   %.loc36_5.2 => constants.%.3d1
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.908
// CHECK:STDOUT:   %impl.elem0.loc36_5.2 => constants.%A1.Equal
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2 => constants.%A1.Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e82
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.f68
// CHECK:STDOUT:   %.loc37_5.2 => constants.%.bec
// CHECK:STDOUT:   %impl.elem1.loc37_5.2 => constants.%A1.NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2 => constants.%A1.NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%A1, constants.%EqWith.facet.e9f) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%A1
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.4f1
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.be9
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.584
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%EqWith.facet.e9f
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%B1
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.5b2
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.bff
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.033
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.3b4
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.257
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.ab9
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc34_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc34_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc36 => constants.%complete_type.69c
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.e22
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.2d1
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.945
// CHECK:STDOUT:   %.loc36_5.2 => constants.%.3b8
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.abd
// CHECK:STDOUT:   %impl.elem0.loc36_5.2 => constants.%B1.Equal
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2 => constants.%B1.Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.334
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.873
// CHECK:STDOUT:   %.loc37_5.2 => constants.%.1cc
// CHECK:STDOUT:   %impl.elem1.loc37_5.2 => constants.%B1.NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2 => constants.%B1.NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%A2, constants.%EqWith.facet.a8c) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%A2
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.23a
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.077
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.f1c
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%EqWith.facet.a8c
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%B2
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.d1e
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.0e6
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.d0b
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.9f0
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.a4f
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.a96
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc34_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc34_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc36 => constants.%complete_type.89a
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.491
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.074
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.8d1
// CHECK:STDOUT:   %.loc36_5.2 => constants.%.b4b
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.b31
// CHECK:STDOUT:   %impl.elem0.loc36_5.2 => constants.%B2.Equal
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2 => constants.%B2.Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.49a
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.59e
// CHECK:STDOUT:   %.loc37_5.2 => constants.%.ab8
// CHECK:STDOUT:   %impl.elem1.loc37_5.2 => constants.%B2.NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2 => constants.%B2.NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%B3, constants.%EqWith.facet.ed8) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%B3
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.ef6
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.3c2
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.b5f
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%EqWith.facet.ed8
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%A3
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.7fe
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.429
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.39e
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.2dd
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.b51
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.e2b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc34_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc34_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc36 => constants.%complete_type.e44
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.a72
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5ea
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.f6a
// CHECK:STDOUT:   %.loc36_5.2 => constants.%.fbb
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.910
// CHECK:STDOUT:   %impl.elem0.loc36_5.2 => constants.%A3.Equal
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2 => constants.%A3.Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.240
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.fc1
// CHECK:STDOUT:   %.loc37_5.2 => constants.%.77f
// CHECK:STDOUT:   %impl.elem1.loc37_5.2 => constants.%NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2 => constants.%NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @EqWith.loc34(constants.%A3, constants.%EqWith.facet.8cc) {
// CHECK:STDOUT:   %U.patt.loc34_12.2 => constants.%U.patt
// CHECK:STDOUT:   %U.loc34_12.1 => constants.%A3
// CHECK:STDOUT:   %EqWith.type.loc34_36.1 => constants.%EqWith.type.fdd
// CHECK:STDOUT:   %pattern_type.loc34_21 => constants.%pattern_type.c27
// CHECK:STDOUT:   %T.patt.loc34_21.2 => constants.%T.patt.135
// CHECK:STDOUT:   %T.loc34_21.1 => constants.%EqWith.facet.8cc
// CHECK:STDOUT:   %T.as_type.loc34_42.1 => constants.%B3
// CHECK:STDOUT:   %pattern_type.loc34_40 => constants.%pattern_type.2dd
// CHECK:STDOUT:   %x.param_patt.loc34_40.2 => constants.%x.param_patt.074
// CHECK:STDOUT:   %x.patt.loc34_40.2 => constants.%x.patt.9ae
// CHECK:STDOUT:   %pattern_type.loc34_46 => constants.%pattern_type.7fe
// CHECK:STDOUT:   %y.param_patt.loc34_46.2 => constants.%y.param_patt.d86
// CHECK:STDOUT:   %y.patt.loc34_46.2 => constants.%y.patt.426
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc34_40 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc34_46 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc36 => constants.%complete_type.3b9
// CHECK:STDOUT:   %EqWith.assoc_type => constants.%EqWith.assoc_type.532
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.c1c
// CHECK:STDOUT:   %EqWith.WithSelf.Equal.type => constants.%EqWith.WithSelf.Equal.type.282
// CHECK:STDOUT:   %.loc36_5.2 => constants.%.14a
// CHECK:STDOUT:   %EqWith.lookup_impl_witness => constants.%custom_witness.7d4
// CHECK:STDOUT:   %impl.elem0.loc36_5.2 => constants.%Equal
// CHECK:STDOUT:   %specific_impl_fn.loc36_5.2 => constants.%Equal
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.828
// CHECK:STDOUT:   %EqWith.WithSelf.NotEqual.type => constants.%EqWith.WithSelf.NotEqual.type.37c
// CHECK:STDOUT:   %.loc37_5.2 => constants.%.989
// CHECK:STDOUT:   %impl.elem1.loc37_5.2 => constants.%B3.NotEqual
// CHECK:STDOUT:   %specific_impl_fn.loc37_5.2 => constants.%B3.NotEqual
// CHECK:STDOUT: }
// CHECK:STDOUT:
