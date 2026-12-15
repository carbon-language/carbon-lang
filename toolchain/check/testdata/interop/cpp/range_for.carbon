// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// EXTRA-ARGS: --clang-arg=-std=c++20
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/range_for.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/range_for.carbon

// --- methods_return_same_type.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
class MutableRange {
  struct Iterator {
    auto operator*() const -> int&;
    auto operator++() -> Iterator&;
    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };
public:
  auto begin() -> Iterator;
  auto end() -> Iterator;
};

class ConstRange {
  struct Iterator {
    auto operator*() const -> const int&;
    auto operator++() -> Iterator&;
    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };
public:
  auto begin() const -> Iterator;
  auto end() const -> Iterator;
};
''';

fn TestIterate[R: Core.Iterate where .ElementType = i32](r: R) {
  var sum: i32 = 0;

  //@dump-sem-ir-begin
  for (i: i32 in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(var m: Cpp.MutableRange, c: Cpp.ConstRange) {
  TestIterate(m);
  TestIterate(c);
}

fn TestRangeFor(var m: Cpp.MutableRange, c: Cpp.ConstRange) {
  var sum: i32 = 0;

  //@dump-sem-ir-begin
  for (i: i32 in m) {
    sum += i;
  }
  //@dump-sem-ir-end

  //@dump-sem-ir-begin
  for (i: i32 in c) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- methods_return_different_types.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct DiffValueType {
  auto operator+=(const DiffValueType&) -> DiffValueType&;
};

class DiffMutableRange {
  struct Iterator {
    auto operator*() const -> DiffValueType&;
    auto operator++() -> Iterator&;
  };

  struct Sentinel {
    friend auto operator==(Iterator, Sentinel) -> bool;
    friend auto operator!=(Iterator, Sentinel) -> bool;
  };
public:
  auto begin() -> Iterator;
  auto end() -> Sentinel;
};

class DiffConstRange {
  struct Iterator {
    auto operator*() const -> DiffValueType;
    auto operator++() -> Iterator&;
  };

  struct Sentinel {
    friend auto operator==(Iterator, Sentinel) -> bool;
    friend auto operator!=(Iterator, Sentinel) -> bool;
  };
public:
  auto begin() const -> Iterator;
  auto end() -> Sentinel;
};
''';

fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffValueType](var r: R) {
  var sum: Cpp.DiffValueType = Cpp.DiffValueType.DiffValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.DiffValueType in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(var m: Cpp.DiffMutableRange, c: Cpp.DiffConstRange) {
  TestIterate(m);
  TestIterate(c);
}

fn TestRangeFor(var m: Cpp.DiffMutableRange, c: Cpp.DiffConstRange) {
  var sum: Cpp.DiffValueType = Cpp.DiffValueType.DiffValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.DiffValueType in m) {
    sum += i;
  }

  for (i: Cpp.DiffValueType in c) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- method_overloads.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
struct OverloadValueType {};

class Range {
  template<typename T>
  struct Iterator {
    auto operator*() const -> T&;
    auto operator++() -> Iterator&;
    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };

public:
  auto begin() const -> Iterator<const OverloadValueType>;
  auto end() const -> Iterator<const OverloadValueType>;

  auto begin() -> Iterator<OverloadValueType>;
  auto end() -> Iterator<OverloadValueType>;
};
''';

fn TestIterate[R: Core.Iterate where .ElementType = Cpp.OverloadValueType](var r: R) {
  //@dump-sem-ir-begin
  for (_: Cpp.OverloadValueType in r) {}
  //@dump-sem-ir-end
}

fn TestIterateDriver(r: Cpp.Range) {
  TestIterate(r);
}

fn TestRangeFor(var r: Cpp.Range) {
  //@dump-sem-ir-begin
  for (_: Cpp.OverloadValueType in r) {}
  //@dump-sem-ir-end
}

// --- adl_return_same_types.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
namespace N {
class ConstRange {
  struct Iterator {
    auto operator*() const -> const double&;
    auto operator++() -> Iterator&;
    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };
public:
  friend auto begin(const ConstRange&) -> Iterator;
  friend auto end(const ConstRange&) -> Iterator;
};
} // namespace N
''';

fn TestIterate[R: Core.Iterate where .ElementType = f64](r: R) {
  var sum: f64 = 0.0;

  //@dump-sem-ir-begin
  for (i: f64 in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(c: Cpp.N.ConstRange) {
  TestIterate(c);
}

fn TestRangeFor(c: Cpp.N.ConstRange) {
  var sum: f64 = 0;

  //@dump-sem-ir-begin
  for (i: f64 in c) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- fail_todo_adl_returns_same_types_mutable.carbon

// TODO: merge with adl_returns_same_types.carbon when passing.

library "[[@TEST_NAME]]";

import Cpp inline '''c++
namespace N {
class MutableRange {
  struct Iterator {
    auto operator*() const -> double&;
    auto operator++() -> Iterator&;
    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };
public:
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_same_types_mutable.carbon:[[@LINE+21]]:15
  // CHECK:STDERR: ->     │   friend auto begin(MutableRange&) -> Iterator;
  // CHECK:STDERR:        ·               ┳                  ┬
  // CHECK:STDERR:        ·               ┗━━━━━━━━━━━━━━━━━━━━━┫ error: value expression passed to
  // CHECK:STDERR:        ·                                  │  ┃        reference parameter
  // CHECK:STDERR:        ·                                  │  ┃        [ValueForRefParam]
  // CHECK:STDERR:        ·                                  ╰────┤ initializing function parameter
  // CHECK:STDERR:        ·                                       │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = f64](r: R) {
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
  // CHECK:STDERR:        │   fn Begin(self) -> Iterator;
  // CHECK:STDERR:        ·   ─────────────┬─────────────
  // CHECK:STDERR:        ·                ╰──┤ while building thunk to match the signature of this function
  // CHECK:STDERR:        ·                   │ [ThunkSignature]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  friend auto begin(MutableRange&) -> Iterator;
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_same_types_mutable.carbon:[[@LINE+21]]:15
  // CHECK:STDERR: ->     │   friend auto end(MutableRange&) -> Iterator;
  // CHECK:STDERR:        ·               ┳                ┬
  // CHECK:STDERR:        ·               ┗━━━━━━━━━━━━━━━━━━━┫ error: value expression passed to reference
  // CHECK:STDERR:        ·                                │  ┃        parameter
  // CHECK:STDERR:        ·                                │  ┃        [ValueForRefParam]
  // CHECK:STDERR:        ·                                ╰────┤ initializing function parameter
  // CHECK:STDERR:        ·                                     │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = f64](r: R) {
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
  // CHECK:STDERR:        │   fn End(self) -> Sentinel;
  // CHECK:STDERR:        ·   ────────────┬────────────
  // CHECK:STDERR:        ·               ╰──┤ while building thunk to match the signature of this function
  // CHECK:STDERR:        ·                  │ [ThunkSignature]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  friend auto end(MutableRange&) -> Iterator;
};
} // namespace N
''';

fn TestIterate[R: Core.Iterate where .ElementType = f64](r: R) {
  var sum: f64 = 0.0;

  //@dump-sem-ir-begin
  for (i: f64 in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(var m: Cpp.N.MutableRange) {
  TestIterate(m);
}

fn TestRangeFor(var m: Cpp.N.MutableRange) {
  var sum: f64 = 0;

  //@dump-sem-ir-begin
  for (i: f64 in m) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- adl_returns_different_types.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
namespace DiffADL {
struct ValueType {
  auto operator+=(const ValueType& other) -> ValueType&;
};

class ConstRange {
  struct Iterator {
    auto operator*() const -> ValueType;
    auto operator++() -> Iterator&;
  };

  struct Sentinel {
    friend auto operator==(Iterator, Sentinel) -> bool;
    friend auto operator!=(Iterator, Sentinel) -> bool;
  };
public:
  friend auto begin(const ConstRange&) -> Iterator;
  friend auto end(const ConstRange&) -> Sentinel;
};
} // namespace DiffADL
''';

fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffADL.ValueType](r: R) {
  var sum: Cpp.DiffADL.ValueType = Cpp.DiffADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.DiffADL.ValueType in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(c: Cpp.DiffADL.ConstRange) {
  TestIterate(c);
}

fn TestRangeFor(c: Cpp.DiffADL.ConstRange) {
  var sum: Cpp.DiffADL.ValueType = Cpp.DiffADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.DiffADL.ValueType in c) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- fail_todo_adl_returns_different_types_mutable.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
namespace DiffMutableADL {
struct ValueType {
  auto operator+=(const ValueType& other) -> ValueType&;
};

class MutableRange {
  struct Iterator {
    auto operator*() const -> ValueType&;
    auto operator++() -> Iterator&;
  };

  struct Sentinel {
    friend auto operator==(Sentinel, Iterator) -> bool;
    friend auto operator!=(Sentinel, Iterator) -> bool;
  };
public:
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_different_types_mutable.carbon:[[@LINE+21]]:15
  // CHECK:STDERR: ->     │   friend auto begin(MutableRange&) -> Iterator;
  // CHECK:STDERR:        ·               ┳                  ┬
  // CHECK:STDERR:        ·               ┗━━━━━━━━━━━━━━━━━━━━━┫ error: value expression passed to
  // CHECK:STDERR:        ·                                  │  ┃        reference parameter
  // CHECK:STDERR:        ·                                  │  ┃        [ValueForRefParam]
  // CHECK:STDERR:        ·                                  ╰────┤ initializing function parameter
  // CHECK:STDERR:        ·                                       │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffMutableADL.Val...
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
  // CHECK:STDERR:        │   fn Begin(self) -> Iterator;
  // CHECK:STDERR:        ·   ─────────────┬─────────────
  // CHECK:STDERR:        ·                ╰──┤ while building thunk to match the signature of this function
  // CHECK:STDERR:        ·                   │ [ThunkSignature]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  friend auto begin(MutableRange&) -> Iterator;
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_different_types_mutable.carbon:[[@LINE+21]]:15
  // CHECK:STDERR: ->     │   friend auto end(MutableRange&) -> Sentinel;
  // CHECK:STDERR:        ·               ┳                ┬
  // CHECK:STDERR:        ·               ┗━━━━━━━━━━━━━━━━━━━┫ error: value expression passed to reference
  // CHECK:STDERR:        ·                                │  ┃        parameter
  // CHECK:STDERR:        ·                                │  ┃        [ValueForRefParam]
  // CHECK:STDERR:        ·                                ╰────┤ initializing function parameter
  // CHECK:STDERR:        ·                                     │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffMutableADL.Val...
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
  // CHECK:STDERR:        │   fn End(self) -> Sentinel;
  // CHECK:STDERR:        ·   ────────────┬────────────
  // CHECK:STDERR:        ·               ╰──┤ while building thunk to match the signature of this function
  // CHECK:STDERR:        ·                  │ [ThunkSignature]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  friend auto end(MutableRange&) -> Sentinel;
};
}
''';

fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffMutableADL.ValueType](r: R) {
  var sum: Cpp.DiffMutableADL.ValueType = Cpp.DiffMutableADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.DiffMutableADL.ValueType in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(var m: Cpp.DiffMutableADL.MutableRange) {
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_different_types_mutable.carbon:[[@LINE+28]]:3
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffMutableADL.Val...
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   TestIterate(m);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: semantics TODO:
  // CHECK:STDERR:        ·      ┃        `Rewriting operator== using operator== is not supported`
  // CHECK:STDERR:        ·      ┃        [SemanticsTodo]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_different_types_mutable.carbon:[[@LINE+15]]:3
  // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.DiffMutableADL.Val...
  // CHECK:STDERR:        ·    ─────┬─────
  // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·            │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   TestIterate(m);
  // CHECK:STDERR:        ·   ━━━━━━━┳━━━━━━
  // CHECK:STDERR:        · ┏━━━━━━━━┛
  // CHECK:STDERR:        · ┃ error: cannot convert type `Cpp.DiffMutableADL.MutableRange` into type
  // CHECK:STDERR:        · ┃        implementing
  // CHECK:STDERR:        · ┃        `Core.Iterate where .(Core.Iterate.ElementType) = Cpp.DiffMutableADL.ValueType as Core.Copy & Core.Destroy`
  // CHECK:STDERR:        · ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TestIterate(m);
}

fn TestRangeFor(var m: Cpp.DiffMutableADL.MutableRange) {
  var sum: Cpp.DiffMutableADL.ValueType = Cpp.DiffMutableADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_adl_returns_different_types_mutable.carbon:[[@LINE+9]]:7
  // CHECK:STDERR: ->     │   for (i: Cpp.DiffMutableADL.ValueType in m) {
  // CHECK:STDERR:        ·       ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: cannot access member of interface `Core.Iterate` in type
  // CHECK:STDERR:        ·          ┃        `Cpp.DiffMutableADL.MutableRange` that does not implement that
  // CHECK:STDERR:        ·          ┃        interface
  // CHECK:STDERR:        ·          ┃        [MissingImplInMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  for (i: Cpp.DiffMutableADL.ValueType in m) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- fail_todo_adl_overloads.carbon

import Cpp inline '''c++
namespace OverloadADL {
struct ValueType {
  auto operator+=(const ValueType&) -> ValueType&;
};

class MutableAndConstRange {
  struct Iterator {
    auto operator*() const -> ValueType&;
    auto operator++() -> Iterator&;

    friend auto operator==(Iterator, Iterator) -> bool;
    friend auto operator!=(Iterator, Iterator) -> bool;
  };

  struct ConstIterator {
    auto operator*() const -> ValueType&;
    auto operator++() -> Iterator&;

    friend auto operator==(ConstIterator, ConstIterator) -> bool;
    friend auto operator!=(ConstIterator, ConstIterator) -> bool;
  };
  public:
    // CHECK:STDERR:        ╭─┤ fail_todo_adl_overloads.carbon:[[@LINE+22]]:17
    // CHECK:STDERR: ->     │     friend auto begin(MutableAndConstRange&) -> Iterator;
    // CHECK:STDERR:        ·                 ┳                          ┬
    // CHECK:STDERR:        ·                 ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┫ error: value expression passed
    // CHECK:STDERR:        ·                                            │  ┃        to reference parameter
    // CHECK:STDERR:        ·                                            │  ┃        [ValueForRefParam]
    // CHECK:STDERR:        ·                                            ╰────┤ initializing function
    // CHECK:STDERR:        ·                                                 │ parameter
    // CHECK:STDERR:        ·                                                 │ [InCallToFunctionParam]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.OverloadADL.ValueT...
    // CHECK:STDERR:        ·    ─────┬─────
    // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
    // CHECK:STDERR:        ·            │ [DeductionGenericHere]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
    // CHECK:STDERR:        │   fn Begin(self) -> Iterator;
    // CHECK:STDERR:        ·   ─────────────┬─────────────
    // CHECK:STDERR:        ·                ╰──┤ while building thunk to match the signature of this function
    // CHECK:STDERR:        ·                   │ [ThunkSignature]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    friend auto begin(MutableAndConstRange&) -> Iterator;
    // CHECK:STDERR:        ╭─┤ fail_todo_adl_overloads.carbon:[[@LINE+21]]:17
    // CHECK:STDERR: ->     │     friend auto end(MutableAndConstRange&) -> Iterator;
    // CHECK:STDERR:        ·                 ┳                        ┬
    // CHECK:STDERR:        ·                 ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━┫ error: value expression passed to
    // CHECK:STDERR:        ·                                          │  ┃        reference parameter
    // CHECK:STDERR:        ·                                          │  ┃        [ValueForRefParam]
    // CHECK:STDERR:        ·                                          ╰────┤ initializing function parameter
    // CHECK:STDERR:        ·                                               │ [InCallToFunctionParam]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR:        │ fn TestIterate[R: Core.Iterate where .ElementType = Cpp.OverloadADL.ValueT...
    // CHECK:STDERR:        ·    ─────┬─────
    // CHECK:STDERR:        ·         ╰──┤ while deducing parameters of generic declared here
    // CHECK:STDERR:        ·            │ [DeductionGenericHere]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR:        ├─┤ {{.*}}/prelude/iterate.carbon
    // CHECK:STDERR:        │   fn End(self) -> Sentinel;
    // CHECK:STDERR:        ·   ────────────┬────────────
    // CHECK:STDERR:        ·               ╰──┤ while building thunk to match the signature of this function
    // CHECK:STDERR:        ·                  │ [ThunkSignature]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    friend auto end(MutableAndConstRange&) -> Iterator;

    friend auto begin(const MutableAndConstRange&) -> ConstIterator;
    friend auto end(const MutableAndConstRange&) -> ConstIterator;
};
}
''';

fn TestIterate[R: Core.Iterate where .ElementType = Cpp.OverloadADL.ValueType](r: R) {
  var sum: Cpp.OverloadADL.ValueType = Cpp.OverloadADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.OverloadADL.ValueType in r) {
    sum += i;
  }
  //@dump-sem-ir-end
}

fn TestIterateDriver(var mc: Cpp.OverloadADL.MutableAndConstRange) {
  TestIterate(mc);
}

fn TestRangeFor(var mc: Cpp.OverloadADL.MutableAndConstRange) {
  var sum: Cpp.OverloadADL.ValueType = Cpp.OverloadADL.ValueType.ValueType();

  //@dump-sem-ir-begin
  for (i: Cpp.OverloadADL.ValueType in mc) {
    sum += i;
  }
  //@dump-sem-ir-end
}

// --- fail_never_valid.carbon

library "[[@TEST_NAME]]";

import Cpp inline '''c++
class NoBeginEnd {};

struct NoBeginMethod {
  auto end() -> int;
};

struct NoEndMethod {
  auto begin() -> int;
};

struct NoBeginADL {
  friend auto end(NoBeginADL) -> int;
};

struct NoEndADL {
  friend auto begin(NoEndADL) -> int;
};

struct BeginMethodEndADL {
  auto begin() -> int;
  friend auto end(BeginMethodEndADL) -> int;
};

struct BeginADLEndMethod {
  friend auto begin(BeginADLEndMethod) -> int;
  auto end() -> int;
};

struct BeginFieldEndMethod {
  int begin;
  auto end() -> int;
};

struct BeginMethodEndField {
  auto begin() -> int;
  int end;
};

struct BeginMethodDeleted {
  auto begin() = delete;
  auto end() -> int;
};

struct EndMethodDeleted {
  auto begin() -> int;
  auto end() = delete;
};

struct BeginFunctionDeleted {
  friend auto begin(const BeginFunctionDeleted&) = delete;
  friend auto end(const BeginFunctionDeleted&) -> int;
};

struct EndFunctionDeleted {
  friend auto begin(const EndFunctionDeleted&) -> int;
  friend auto end(const EndFunctionDeleted&) = delete;
};
''';

fn Test[R: Core.Iterate](unused r: R) {}

fn TestDriver(var no_begin_end: Cpp.NoBeginEnd,
              var no_begin_method: Cpp.NoBeginMethod,
              var no_end_method: Cpp.NoEndMethod,
              var no_begin_adl: Cpp.NoBeginADL,
              var no_end_adl: Cpp.NoEndADL,
              var begin_method_end_adl: Cpp.BeginMethodEndADL,
              var begin_adl_end_method: Cpp.BeginADLEndMethod,
              var begin_field_end_method: Cpp.BeginFieldEndMethod,
              var begin_method_end_field: Cpp.BeginMethodEndField,
              var begin_method_deleted: Cpp.BeginMethodDeleted,
              var end_method_deleted: Cpp.EndMethodDeleted,
              var begin_function_deleted: Cpp.BeginFunctionDeleted,
              var end_function_deleted: Cpp.EndFunctionDeleted)
{
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(no_begin_end);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoBeginEnd` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(no_begin_end);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(no_begin_method);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoBeginMethod` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(no_begin_method);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(no_end_method);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoEndMethod` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(no_end_method);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(no_begin_adl);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoBeginADL` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(no_begin_adl);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(no_end_adl);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.NoEndADL` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(no_end_adl);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_method_end_adl);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginMethodEndADL` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_method_end_adl);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_adl_end_method);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginADLEndMethod` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_adl_end_method);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_field_end_method);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginFieldEndMethod` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_field_end_method);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_method_end_field);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginMethodEndField` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_method_end_field);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+30]]:28
  // CHECK:STDERR:        │   auto begin() = delete;
  // CHECK:STDERR:        ·        ┬
  // CHECK:STDERR:        ·        ╰──┤ 'begin' has been explicitly marked deleted here
  // CHECK:STDERR:        ·           │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_method_deleted);
  // CHECK:STDERR:        ·                            ┳
  // CHECK:STDERR:        ·                            ┗━━┫ error: attempt to use a deleted function
  // CHECK:STDERR:        ·                               ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_method_deleted);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginMethodDeleted` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_method_deleted);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+29]]:26
  // CHECK:STDERR:        │   auto end() = delete;
  // CHECK:STDERR:        ·        ┬
  // CHECK:STDERR:        ·        ╰──┤ 'end' has been explicitly marked deleted here [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(end_method_deleted);
  // CHECK:STDERR:        ·                          ┳
  // CHECK:STDERR:        ·                          ┗━━┫ error: attempt to use a deleted function
  // CHECK:STDERR:        ·                             ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(end_method_deleted);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.EndMethodDeleted` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(end_method_deleted);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+30]]:30
  // CHECK:STDERR:        │   friend auto begin(const BeginFunctionDeleted&) = delete;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ candidate function has been explicitly deleted
  // CHECK:STDERR:        ·                  │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_function_deleted);
  // CHECK:STDERR:        ·                              ┳
  // CHECK:STDERR:        ·                              ┗━━┫ error: call to deleted function 'begin'
  // CHECK:STDERR:        ·                                 ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(begin_function_deleted);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.BeginFunctionDeleted` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(begin_function_deleted);

  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+30]]:28
  // CHECK:STDERR:        │   friend auto end(const EndFunctionDeleted&) = delete;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ candidate function has been explicitly deleted
  // CHECK:STDERR:        ·                  │ [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(end_function_deleted);
  // CHECK:STDERR:        ·                            ┳
  // CHECK:STDERR:        ·                            ┗━━┫ error: call to deleted function 'end'
  // CHECK:STDERR:        ·                               ┃        [CppInteropParseError]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_never_valid.carbon:[[@LINE+13]]:3
  // CHECK:STDERR:        │ fn Test[R: Core.Iterate](unused r: R) {}
  // CHECK:STDERR:        ·    ──┬─
  // CHECK:STDERR:        ·      ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·         │ [DeductionGenericHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Test(end_function_deleted);
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.EndFunctionDeleted` into type
  // CHECK:STDERR:        ·      ┃        implementing `Core.Iterate`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Test(end_function_deleted);
}

// CHECK:STDOUT: --- methods_return_same_type.carbon = $methods_return_same_type
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N.fe9) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.1: type = fn_type @SubobjectDestroy.WithSelf.Op.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.1: %SubobjectDestroy.WithSelf.Op.type.6870fd.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.1: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.facet.825: %SubobjectDestroy.type = facet_value %i32, (%custom_witness.b80ef6.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.6dc: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.825) [concrete]
// CHECK:STDOUT:   %Destroy.facet.865: %Destroy.type = facet_value %i32, (%custom_witness.b80ef6.1, %DestroyImpl.impl_witness.6dc) [concrete]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.2: type = class_type @Int, @Int(%To) [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.c90: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.type.032: type = fn_type @Int.as.Copy.impl.Op, @Int.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.9dc: %Int.as.Copy.impl.Op.type.032 = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.a09: <witness> = impl_witness imports.%Copy.impl_witness_table.d7c, @Int.as.Copy.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value.57f: %facet_type.130 = facet_value %i32, (%custom_witness.b80ef6.1, %DestroyImpl.impl_witness.6dc, %Copy.impl_witness.a09) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.ef2: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.57f> [concrete]
// CHECK:STDOUT:   %pattern_type.255: type = pattern_type %Iterate_where.type.ef2 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.255 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.ef2 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.b7a: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.827: %pattern_type.b7a = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.6a9: %pattern_type.b7a = wrapper_binding_pattern r, %r.param_patt.827 [symbolic]
// CHECK:STDOUT:   %facet_type.82c: type = facet_type <@IntFitsIn, @IntFitsIn(%Int.d4bbe0.2) & @AnyInt> [symbolic]
// CHECK:STDOUT:   %From.c99: %facet_type.82c = symbolic_binding From, 1 [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.type.8cd: type = fn_type @From.as_type.as.ImplicitAs.impl.Convert, @From.as_type.as.ImplicitAs.impl(%To, %From.c99) [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.cd7: %From.as_type.as.ImplicitAs.impl.Convert.type.8cd = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.type.a87: type = fn_type @Int.as.AnyInt.impl.AsInt, @Int.as.AnyInt.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.d70: %Int.as.AnyInt.impl.AsInt.type.a87 = struct_value () [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.d94 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.430: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.3ce: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.430) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.6ba: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.3ce) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.57a: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.3ce) [symbolic]
// CHECK:STDOUT:   %.e6c: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.6ba, %Iterate.facet.3ce [symbolic]
// CHECK:STDOUT:   %impl.elem2.81b: %.e6c = impl_witness_access %Iterate.lookup_impl_witness.430, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.2fd: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.430, element1 [symbolic]
// CHECK:STDOUT:   %as_type.f53: type = facet_access_type %impl.elem1.2fd [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.8e9: <specific function> = specific_impl_function %impl.elem2.81b, @Iterate.WithSelf.NewCursor(%Iterate.facet.3ce) [symbolic]
// CHECK:STDOUT:   %.4e9: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.57a, %Iterate.facet.3ce [symbolic]
// CHECK:STDOUT:   %impl.elem3.7c9: %.4e9 = impl_witness_access %Iterate.lookup_impl_witness.430, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.af2: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.57f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.617: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.57f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.fef: %OptionalStorage.type = facet_value %i32, (%OptionalStorage.impl_witness.617) [concrete]
// CHECK:STDOUT:   %Optional.23a: type = class_type @Optional, @Optional(%OptionalStorage.facet.fef) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.f4b: <specific function> = specific_impl_function %impl.elem3.7c9, @Iterate.WithSelf.Next(%Iterate.facet.3ce) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.81a: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.fef) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.a7e: %Optional.HasValue.type.81a = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.505: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.fef) [concrete]
// CHECK:STDOUT:   %Optional.Get.0d5: %Optional.Get.type.505 = struct_value () [concrete]
// CHECK:STDOUT:   %MaybeUnformed.c4e: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.865) [concrete]
// CHECK:STDOUT:   %.b31: type = maybe_unformed_type %i32 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.e75: type = struct_type {.value: %MaybeUnformed.c4e, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.758: <specific function> = specific_function %Optional.HasValue.a7e, @Optional.HasValue(%OptionalStorage.facet.fef) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.98a: <specific function> = specific_function %Optional.Get.0d5, @Optional.Get(%OptionalStorage.facet.fef) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.243: type = facet_type <@AddAssignWith, @AddAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.2af437.2: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.4e4: %ImplicitAs.type.2af437.2 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.b43e62.1: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%N.fe9, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.6d7097.1: %Int.as.AddAssignWith.impl.Op.type.b43e62.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.b43e62.2: type = fn_type @Int.as.AddAssignWith.impl.Op.2, @Int.as.AddAssignWith.impl(%N.fe9, %U.4e4) [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.6d7097.2: %Int.as.AddAssignWith.impl.Op.type.b43e62.2 = struct_value () [symbolic]
// CHECK:STDOUT:   %facet_type.a99: type = facet_type <@IntFitsIn, @IntFitsIn(%i32) & @AnyInt> [concrete]
// CHECK:STDOUT:   %custom_witness.633: <witness> = custom_witness (), @IntFitsIn, @IntFitsIn(%i32) [concrete]
// CHECK:STDOUT:   %AnyInt.impl_witness.fe8: <witness> = impl_witness imports.%AnyInt.impl_witness_table, @Int.as.AnyInt.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value.9d9: %facet_type.a99 = facet_value %i32, (%custom_witness.633, %AnyInt.impl_witness.fe8) [concrete]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.fb5: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.21c, @From.as_type.as.ImplicitAs.impl(%int_32, %facet_value.9d9) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet.b7a: %ImplicitAs.type.c90 = facet_value %i32, (%ImplicitAs.impl_witness.fb5) [concrete]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.308: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.b7a) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.4f2: %AddAssignWith.type.243 = facet_value %i32, (%AddAssignWith.impl_witness.308) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.1bd: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%i32, %AddAssignWith.facet.4f2) [concrete]
// CHECK:STDOUT:   %.e26: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.1bd, %AddAssignWith.facet.4f2 [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.cef1cf.1: type = fn_type @Int.as.AddAssignWith.impl.Op.2, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.b7a) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.fec8c6.1: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.cef1cf.2: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.b7a) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.fec8c6.2: %Int.as.AddAssignWith.impl.Op.type.cef1cf.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.1: <specific function> = specific_function %Int.as.AddAssignWith.impl.Op.fec8c6.2, @Int.as.AddAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet.b7a) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.2: <specific function> = specific_function %Int.as.AddAssignWith.impl.Op.fec8c6.1, @Int.as.AddAssignWith.impl.Op.2(%int_32, %ImplicitAs.facet.b7a) [concrete]
// CHECK:STDOUT:   %MutableRange: type = class_type @MutableRange [concrete]
// CHECK:STDOUT:   %pattern_type.e63: type = pattern_type %MutableRange [concrete]
// CHECK:STDOUT:   %ConstRange: type = class_type @ConstRange [concrete]
// CHECK:STDOUT:   %pattern_type.0ba: type = pattern_type %ConstRange [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %Iterator.3ee: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %MutableRange.Begin.type: type = fn_type @MutableRange.Begin [concrete]
// CHECK:STDOUT:   %MutableRange.Begin: %MutableRange.Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %MutableRange.End.type: type = fn_type @MutableRange.End [concrete]
// CHECK:STDOUT:   %MutableRange.End: %MutableRange.End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ed3: <witness> = custom_witness (%Iterator.3ee, %Iterator.3ee, %MutableRange.Begin, %MutableRange.End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0aed5d.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.a2a866.1: %Iterator.Op.type.0aed5d.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.da7: <witness> = custom_witness (%Iterator.Op.a2a866.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.467: %SubobjectDestroy.type = facet_value %Iterator.3ee, (%custom_witness.da7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.92a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.467) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0aed5d.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.a2a866.2: %Iterator.Op.type.0aed5d.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.43f: <witness> = custom_witness (%i32, %Iterator.Op.a2a866.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0aed5d.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.a2a866.3: %Iterator.Op.type.0aed5d.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.444: <witness> = custom_witness (%Iterator.Op.a2a866.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.1: type = fn_type @Equal.1 [concrete]
// CHECK:STDOUT:   %Equal.285b15.1: %Equal.type.ca8475.1 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.1: type = fn_type @NotEqual.1 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.1: %NotEqual.type.53d9ee.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c91: <witness> = custom_witness (%Equal.285b15.1, %NotEqual.119263.1), @EqWith, @EqWith(%Iterator.3ee) [concrete]
// CHECK:STDOUT:   %facet_value.6df: %CppRange_where.type.529 = facet_value %MutableRange, (%custom_witness.da7, %DestroyImpl.impl_witness.92a, %custom_witness.b80ef6.1, %DestroyImpl.impl_witness.6dc, %Copy.impl_witness.a09, %custom_witness.da7, %DestroyImpl.impl_witness.92a, %custom_witness.43f, %custom_witness.444, %custom_witness.c91, %custom_witness.ed3) [concrete]
// CHECK:STDOUT:   %tuple.type.508: type = tuple_type (%Iterator.3ee, %Iterator.3ee) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.9: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.9: %SubobjectDestroy.WithSelf.Op.type.6870fd.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.9: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.9), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.2f9: %SubobjectDestroy.type = facet_value %tuple.type.508, (%custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a82: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.2f9) [concrete]
// CHECK:STDOUT:   %Destroy.facet.b8f: %Destroy.type = facet_value %tuple.type.508, (%custom_witness.b80ef6.9, %DestroyImpl.impl_witness.a82) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.235: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.6df) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.13e: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.6df) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.832: %T.as_type.as.Iterate.impl.NewCursor.type.13e = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.591: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.6df) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.00a: %T.as_type.as.Iterate.impl.Next.type.591 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.982: %Iterate_where.type.ef2 = facet_value %MutableRange, (%Iterate.impl_witness.235) [concrete]
// CHECK:STDOUT:   %r.param_patt.c79: %pattern_type.e63 = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.94f: %pattern_type.e63 = wrapper_binding_pattern r, %r.param_patt.c79 [concrete]
// CHECK:STDOUT:   %Iterator.260: type = class_type @Iterator.2 [concrete]
// CHECK:STDOUT:   %ConstRange.Begin.type: type = fn_type @ConstRange.Begin [concrete]
// CHECK:STDOUT:   %ConstRange.Begin: %ConstRange.Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %ConstRange.End.type: type = fn_type @ConstRange.End [concrete]
// CHECK:STDOUT:   %ConstRange.End: %ConstRange.End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.23e: <witness> = custom_witness (%Iterator.260, %Iterator.260, %ConstRange.Begin, %ConstRange.End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0f34b8.1: type = fn_type @Iterator.Op.4 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1c3e4a.1: %Iterator.Op.type.0f34b8.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.fcc: <witness> = custom_witness (%Iterator.Op.1c3e4a.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.e28: %SubobjectDestroy.type = facet_value %Iterator.260, (%custom_witness.fcc) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f5a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.e28) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0f34b8.2: type = fn_type @Iterator.Op.5 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1c3e4a.2: %Iterator.Op.type.0f34b8.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f5c: <witness> = custom_witness (%i32, %Iterator.Op.1c3e4a.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.0f34b8.3: type = fn_type @Iterator.Op.6 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1c3e4a.3: %Iterator.Op.type.0f34b8.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.746: <witness> = custom_witness (%Iterator.Op.1c3e4a.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.2: type = fn_type @Equal.2 [concrete]
// CHECK:STDOUT:   %Equal.285b15.2: %Equal.type.ca8475.2 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.2: type = fn_type @NotEqual.2 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.2: %NotEqual.type.53d9ee.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.86f: <witness> = custom_witness (%Equal.285b15.2, %NotEqual.119263.2), @EqWith, @EqWith(%Iterator.260) [concrete]
// CHECK:STDOUT:   %facet_value.638: %CppRange_where.type.529 = facet_value %ConstRange, (%custom_witness.fcc, %DestroyImpl.impl_witness.f5a, %custom_witness.b80ef6.1, %DestroyImpl.impl_witness.6dc, %Copy.impl_witness.a09, %custom_witness.fcc, %DestroyImpl.impl_witness.f5a, %custom_witness.f5c, %custom_witness.746, %custom_witness.86f, %custom_witness.23e) [concrete]
// CHECK:STDOUT:   %tuple.type.69f: type = tuple_type (%Iterator.260, %Iterator.260) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.7ff: %SubobjectDestroy.type = facet_value %tuple.type.69f, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.0e2: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.7ff) [concrete]
// CHECK:STDOUT:   %Destroy.facet.167: %Destroy.type = facet_value %tuple.type.69f, (%custom_witness.b80ef6.10, %DestroyImpl.impl_witness.0e2) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.ca4: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.638) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.602: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.638) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.a7c: %T.as_type.as.Iterate.impl.NewCursor.type.602 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.2e2: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.638) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.912: %T.as_type.as.Iterate.impl.Next.type.2e2 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.646: %Iterate_where.type.ef2 = facet_value %ConstRange, (%Iterate.impl_witness.ca4) [concrete]
// CHECK:STDOUT:   %r.param_patt.83e: %pattern_type.0ba = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.c21: %pattern_type.0ba = wrapper_binding_pattern r, %r.param_patt.83e [concrete]
// CHECK:STDOUT:   %Iterate.facet.af0: %Iterate.type = facet_value %MutableRange, (%Iterate.impl_witness.235) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.a25: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.af0) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.dc1: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.af0) [concrete]
// CHECK:STDOUT:   %.db8: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.a25, %Iterate.facet.af0 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.8c4: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.832, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.6df) [concrete]
// CHECK:STDOUT:   %.9a0: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.dc1, %Iterate.facet.af0 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.8b6: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.00a, @T.as_type.as.Iterate.impl.Next(%facet_value.6df) [concrete]
// CHECK:STDOUT:   %Iterate.facet.669: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.ca4) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.29c: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.669) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.de2: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.669) [concrete]
// CHECK:STDOUT:   %.917: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.29c, %Iterate.facet.669 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.b0a: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.a7c, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.638) [concrete]
// CHECK:STDOUT:   %.e50: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.de2, %Iterate.facet.669 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.b08: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.912, @T.as_type.as.Iterate.impl.Next(%facet_value.638) [concrete]
// CHECK:STDOUT:   %complete_type.c28: <witness> = complete_type_witness %tuple.type.508 [concrete]
// CHECK:STDOUT:   %complete_type.8d5: <witness> = complete_type_witness %tuple.type.69f [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.14a6: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84c), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.69b: @Int.as.Copy.impl.%Int.as.Copy.impl.Op.type (%Int.as.Copy.impl.Op.type.032) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.Copy.impl.%Int.as.Copy.impl.Op (constants.%Int.as.Copy.impl.Op.9dc)]
// CHECK:STDOUT:   %Copy.impl_witness_table.d7c = impl_witness_table (%Core.import_ref.69b), @Int.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.6bf: @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert.type (%From.as_type.as.ImplicitAs.impl.Convert.type.8cd) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert (constants.%From.as_type.as.ImplicitAs.impl.Convert.cd7)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.21c = impl_witness_table (%Core.import_ref.6bf), @From.as_type.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.47b: Core.IntLiteral = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%N (constants.%N.fe9)]
// CHECK:STDOUT:   %Core.import_ref.115: @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt.type (%Int.as.AnyInt.impl.AsInt.type.a87) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt (constants.%Int.as.AnyInt.impl.AsInt.d70)]
// CHECK:STDOUT:   %AnyInt.impl_witness_table = impl_witness_table (%Core.import_ref.47b, %Core.import_ref.115), @Int.as.AnyInt.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.50e: @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.type.2 (%Int.as.AddAssignWith.impl.Op.type.b43e62.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.2 (constants.%Int.as.AddAssignWith.impl.Op.6d7097.1)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.50e), @Int.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT:   %Core.Op.73a: @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.type.1 (%Int.as.AddAssignWith.impl.Op.type.b43e62.2) = import_ref Core//prelude/types/int, Op, loaded [symbolic = @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.1 (constants.%Int.as.AddAssignWith.impl.Op.6d7097.2)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc30_17.2: %Iterate_where.type.ef2) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc30_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.430)]
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5: %Iterate.type = facet_value %R.as_type.loc30_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc34_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.6ba)]
// CHECK:STDOUT:   %.loc34_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc34_19.5 [symbolic = %.loc34_19.17 (constants.%.e6c)]
// CHECK:STDOUT:   %impl.elem2.loc34_19.2: @TestIterate.%.loc34_19.17 (%.e6c) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc34_19.2 (constants.%impl.elem2.81b)]
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3: <specific function> = specific_impl_function %impl.elem2.loc34_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc34_19.5) [symbolic = %specific_impl_fn.loc34_19.3 (constants.%specific_impl_fn.8e9)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc34_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.57a)]
// CHECK:STDOUT:   %.loc34_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc34_19.5 [symbolic = %.loc34_19.18 (constants.%.4e9)]
// CHECK:STDOUT:   %impl.elem3.loc34_19.2: @TestIterate.%.loc34_19.18 (%.4e9) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc34_19.2 (constants.%impl.elem3.7c9)]
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4: <specific function> = specific_impl_function %impl.elem3.loc34_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc34_19.5) [symbolic = %specific_impl_fn.loc34_19.4 (constants.%specific_impl_fn.f4b)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc30_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc30_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc34_19.1: @TestIterate.%.loc34_19.17 (%.e6c) = impl_witness_access constants.%Iterate.lookup_impl_witness.430, element2 [symbolic = %impl.elem2.loc34_19.2 (constants.%impl.elem2.81b)]
// CHECK:STDOUT:     %bound_method.loc34_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc34_19.1
// CHECK:STDOUT:     %Iterate.facet.loc34_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.430) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %.loc34_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.1 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %Iterate.facet.loc34_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.430) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %.loc34_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.2 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %specific_impl_fn.loc34_19.1: <specific function> = specific_impl_function %impl.elem2.loc34_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.3ce) [symbolic = %specific_impl_fn.loc34_19.3 (constants.%specific_impl_fn.8e9)]
// CHECK:STDOUT:     %bound_method.loc34_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc34_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.f53) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.f53) to %var = call %bound_method.loc34_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc34_19.1: @TestIterate.%.loc34_19.18 (%.4e9) = impl_witness_access constants.%Iterate.lookup_impl_witness.430, element3 [symbolic = %impl.elem3.loc34_19.2 (constants.%impl.elem3.7c9)]
// CHECK:STDOUT:     %bound_method.loc34_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc34_19.1
// CHECK:STDOUT:     %Iterate.facet.loc34_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.430) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %.loc34_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.3 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %Iterate.facet.loc34_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.430) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %.loc34_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.4 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.3ce)]
// CHECK:STDOUT:     %.loc34_19.5: %Destroy.type = converted constants.%as_type.f53, constants.%impl.elem1.2fd [symbolic = %impl.elem1 (constants.%impl.elem1.2fd)]
// CHECK:STDOUT:     %.loc34_19.6: %Destroy.type = converted constants.%as_type.f53, constants.%impl.elem1.2fd [symbolic = %impl.elem1 (constants.%impl.elem1.2fd)]
// CHECK:STDOUT:     %specific_impl_fn.loc34_19.2: <specific function> = specific_impl_function %impl.elem3.loc34_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.3ce) [symbolic = %specific_impl_fn.loc34_19.4 (constants.%specific_impl_fn.f4b)]
// CHECK:STDOUT:     %bound_method.loc34_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc34_19.2
// CHECK:STDOUT:     %.loc34_19.7: ref %Optional.23a = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.23a to %.loc34_19.7 = call %bound_method.loc34_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc34_19.8: ref %Optional.23a = temporary %.loc34_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc34_19.9: %Optional.HasValue.type.81a = specific_constant imports.%Core.import_ref.14a6, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.81a = name_ref HasValue, %.loc34_19.9 [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc34_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.specific_fn.758]
// CHECK:STDOUT:     %bound_method.loc34_19.5: <bound method> = bound_method %.loc34_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc34_19.10: %Optional.23a = acquire_value %.loc34_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc34_19.5(%.loc34_19.10)
// CHECK:STDOUT:     %.loc34_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc34_19.12: bool = converted %Optional.HasValue.call, %.loc34_19.11
// CHECK:STDOUT:     if %.loc34_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc34_19.13: %Optional.Get.type.505 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.505 = name_ref Get, %.loc34_19.13 [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc34_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.specific_fn.98a]
// CHECK:STDOUT:     %bound_method.loc34_19.6: <bound method> = bound_method %.loc34_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc34_19.14: %Optional.23a = acquire_value %.loc34_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %i32 = call %bound_method.loc34_19.6(%.loc34_19.14)
// CHECK:STDOUT:     %.loc34_19.15: %i32 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc34_19.16: %i32 = converted %Optional.Get.call, %.loc34_19.15
// CHECK:STDOUT:     %i32.loc34: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:     %i: %i32 = wrapper_binding i, %.loc34_19.16
// CHECK:STDOUT:     %sum.ref: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %i32 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc35: %.e26 = impl_witness_access constants.%AddAssignWith.impl_witness.308, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.2]
// CHECK:STDOUT:     %bound_method.loc35_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc35
// CHECK:STDOUT:     %specific_fn.loc35: <specific function> = specific_function %impl.elem0.loc35, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.1]
// CHECK:STDOUT:     %bound_method.loc35_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc35
// CHECK:STDOUT:     %.loc35: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = specific_constant imports.%Core.Op.73a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:     %Op.ref: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = name_ref Op, %.loc35 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.bound: <bound method> = bound_method %sum.ref, %Op.ref
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Op.ref, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.2]
// CHECK:STDOUT:     %bound_method.loc35_9.3: <bound method> = bound_method %sum.ref, %Int.as.AddAssignWith.impl.Op.specific_fn
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc35_9.3(%sum.ref, %i.ref)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.1(%self.param: ref %.b31) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.2(%self.param: ref %MaybeUnformed.c4e) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.4(%self.param: ref %struct_type.value.has_value.e75) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.5(%self.param: ref %DefaultOptionalStorage.af2) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.6(%self.param: ref %Optional.23a) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %MutableRange, %c.param: %ConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc49: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %MutableRange = name_ref m, %m
// CHECK:STDOUT:   %impl.elem2.loc49: %.db8 = impl_witness_access constants.%Iterate.impl_witness.235, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.832]
// CHECK:STDOUT:   %bound_method.loc49_19.1: <bound method> = bound_method %m.ref, %impl.elem2.loc49
// CHECK:STDOUT:   %facet_value.loc49_19.1: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %.loc49_19.1: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc49_19.1 [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %facet_value.loc49_19.2: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %.loc49_19.2: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc49_19.2 [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %specific_fn.loc49_19.1: <specific function> = specific_function %impl.elem2.loc49, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.6df) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.8c4]
// CHECK:STDOUT:   %bound_method.loc49_19.2: <bound method> = bound_method %m.ref, %specific_fn.loc49_19.1
// CHECK:STDOUT:   %var.loc49: ref %tuple.type.508 = var_storage invalid
// CHECK:STDOUT:   %.loc49_18.1: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc49: init %tuple.type.508 to %var.loc49 = call %bound_method.loc49_19.2(%.loc49_18.1)
// CHECK:STDOUT:   assign %var.loc49, %T.as_type.as.Iterate.impl.NewCursor.call.loc49
// CHECK:STDOUT:   br !for.next.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc49:
// CHECK:STDOUT:   %impl.elem3.loc49: %.9a0 = impl_witness_access constants.%Iterate.impl_witness.235, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.00a]
// CHECK:STDOUT:   %bound_method.loc49_19.3: <bound method> = bound_method %m.ref, %impl.elem3.loc49
// CHECK:STDOUT:   %facet_value.loc49_19.3: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %.loc49_19.3: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc49_19.3 [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %facet_value.loc49_19.4: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.92a, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %.loc49_19.4: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc49_19.4 [concrete = constants.%facet_value.6df]
// CHECK:STDOUT:   %specific_fn.loc49_19.2: <specific function> = specific_function %impl.elem3.loc49, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.6df) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.8b6]
// CHECK:STDOUT:   %bound_method.loc49_19.4: <bound method> = bound_method %m.ref, %specific_fn.loc49_19.2
// CHECK:STDOUT:   %.loc49_19.5: ref %Optional.23a = temporary_storage
// CHECK:STDOUT:   %.loc49_18.2: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc49: init %Optional.23a to %.loc49_19.5 = call %bound_method.loc49_19.4(%.loc49_18.2, %var.loc49)
// CHECK:STDOUT:   %.loc49_19.6: ref %Optional.23a = temporary %.loc49_19.5, %T.as_type.as.Iterate.impl.Next.call.loc49
// CHECK:STDOUT:   %.loc49_19.7: %Optional.HasValue.type.81a = specific_constant imports.%Core.import_ref.14a6, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:   %HasValue.ref.loc49: %Optional.HasValue.type.81a = name_ref HasValue, %.loc49_19.7 [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc49: <bound method> = bound_method %.loc49_19.6, %HasValue.ref.loc49
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc49: <specific function> = specific_function %HasValue.ref.loc49, @Optional.HasValue(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.specific_fn.758]
// CHECK:STDOUT:   %bound_method.loc49_19.5: <bound method> = bound_method %.loc49_19.6, %Optional.HasValue.specific_fn.loc49
// CHECK:STDOUT:   %.loc49_19.8: %Optional.23a = acquire_value %.loc49_19.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc49: init bool = call %bound_method.loc49_19.5(%.loc49_19.8)
// CHECK:STDOUT:   %.loc49_19.9: bool = value_of_initializer %Optional.HasValue.call.loc49
// CHECK:STDOUT:   %.loc49_19.10: bool = converted %Optional.HasValue.call.loc49, %.loc49_19.9
// CHECK:STDOUT:   if %.loc49_19.10 br !for.body.loc49 else br !for.done.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc49:
// CHECK:STDOUT:   %.loc49_19.11: %Optional.Get.type.505 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:   %Get.ref.loc49: %Optional.Get.type.505 = name_ref Get, %.loc49_19.11 [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:   %Optional.Get.bound.loc49: <bound method> = bound_method %.loc49_19.6, %Get.ref.loc49
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc49: <specific function> = specific_function %Get.ref.loc49, @Optional.Get(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.specific_fn.98a]
// CHECK:STDOUT:   %bound_method.loc49_19.6: <bound method> = bound_method %.loc49_19.6, %Optional.Get.specific_fn.loc49
// CHECK:STDOUT:   %.loc49_19.12: %Optional.23a = acquire_value %.loc49_19.6
// CHECK:STDOUT:   %Optional.Get.call.loc49: init %i32 = call %bound_method.loc49_19.6(%.loc49_19.12)
// CHECK:STDOUT:   %.loc49_19.13: %i32 = value_of_initializer %Optional.Get.call.loc49
// CHECK:STDOUT:   %.loc49_19.14: %i32 = converted %Optional.Get.call.loc49, %.loc49_19.13
// CHECK:STDOUT:   %i32.loc49: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %i.loc49: %i32 = wrapper_binding i, %.loc49_19.14
// CHECK:STDOUT:   %sum.ref.loc50: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc50: %i32 = name_ref i, %i.loc49
// CHECK:STDOUT:   %impl.elem0.loc50: %.e26 = impl_witness_access constants.%AddAssignWith.impl_witness.308, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.2]
// CHECK:STDOUT:   %bound_method.loc50_9.1: <bound method> = bound_method %sum.ref.loc50, %impl.elem0.loc50
// CHECK:STDOUT:   %specific_fn.loc50: <specific function> = specific_function %impl.elem0.loc50, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.1]
// CHECK:STDOUT:   %bound_method.loc50_9.2: <bound method> = bound_method %sum.ref.loc50, %specific_fn.loc50
// CHECK:STDOUT:   %.loc50: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = specific_constant imports.%Core.Op.73a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:   %Op.ref.loc50: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = name_ref Op, %.loc50 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.bound.loc50: <bound method> = bound_method %sum.ref.loc50, %Op.ref.loc50
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.loc50: <specific function> = specific_function %Op.ref.loc50, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.2]
// CHECK:STDOUT:   %bound_method.loc50_9.3: <bound method> = bound_method %sum.ref.loc50, %Int.as.AddAssignWith.impl.Op.specific_fn.loc50
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.call.loc50: init %empty_tuple.type = call %bound_method.loc50_9.3(%sum.ref.loc50, %i.ref.loc50)
// CHECK:STDOUT:   br !for.next.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc49:
// CHECK:STDOUT:   %Destroy.facet.loc49_19.1: %Destroy.type = facet_value constants.%tuple.type.508, (constants.%custom_witness.b80ef6.9, constants.%DestroyImpl.impl_witness.a82) [concrete = constants.%Destroy.facet.b8f]
// CHECK:STDOUT:   %.loc49_19.15: %Destroy.type = converted constants.%tuple.type.508, %Destroy.facet.loc49_19.1 [concrete = constants.%Destroy.facet.b8f]
// CHECK:STDOUT:   %Destroy.facet.loc49_19.2: %Destroy.type = facet_value constants.%tuple.type.508, (constants.%custom_witness.b80ef6.9, constants.%DestroyImpl.impl_witness.a82) [concrete = constants.%Destroy.facet.b8f]
// CHECK:STDOUT:   %.loc49_19.16: %Destroy.type = converted constants.%tuple.type.508, %Destroy.facet.loc49_19.2 [concrete = constants.%Destroy.facet.b8f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc49: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%var.loc49)
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc55: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %ConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2.loc55: %.917 = impl_witness_access constants.%Iterate.impl_witness.ca4, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.a7c]
// CHECK:STDOUT:   %bound_method.loc55_19.1: <bound method> = bound_method %c.ref, %impl.elem2.loc55
// CHECK:STDOUT:   %facet_value.loc55_19.1: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %.loc55_19.1: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc55_19.1 [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %facet_value.loc55_19.2: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %.loc55_19.2: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc55_19.2 [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %specific_fn.loc55_19.1: <specific function> = specific_function %impl.elem2.loc55, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.638) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.b0a]
// CHECK:STDOUT:   %bound_method.loc55_19.2: <bound method> = bound_method %c.ref, %specific_fn.loc55_19.1
// CHECK:STDOUT:   %var.loc55: ref %tuple.type.69f = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc55: init %tuple.type.69f to %var.loc55 = call %bound_method.loc55_19.2(%c.ref)
// CHECK:STDOUT:   assign %var.loc55, %T.as_type.as.Iterate.impl.NewCursor.call.loc55
// CHECK:STDOUT:   br !for.next.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc55:
// CHECK:STDOUT:   %impl.elem3.loc55: %.e50 = impl_witness_access constants.%Iterate.impl_witness.ca4, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.912]
// CHECK:STDOUT:   %bound_method.loc55_19.3: <bound method> = bound_method %c.ref, %impl.elem3.loc55
// CHECK:STDOUT:   %facet_value.loc55_19.3: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %.loc55_19.3: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc55_19.3 [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %facet_value.loc55_19.4: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.b80ef6.1, constants.%DestroyImpl.impl_witness.6dc, constants.%Copy.impl_witness.a09, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.f5a, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %.loc55_19.4: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc55_19.4 [concrete = constants.%facet_value.638]
// CHECK:STDOUT:   %specific_fn.loc55_19.2: <specific function> = specific_function %impl.elem3.loc55, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.638) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.b08]
// CHECK:STDOUT:   %bound_method.loc55_19.4: <bound method> = bound_method %c.ref, %specific_fn.loc55_19.2
// CHECK:STDOUT:   %.loc55_19.5: ref %Optional.23a = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc55: init %Optional.23a to %.loc55_19.5 = call %bound_method.loc55_19.4(%c.ref, %var.loc55)
// CHECK:STDOUT:   %.loc55_19.6: ref %Optional.23a = temporary %.loc55_19.5, %T.as_type.as.Iterate.impl.Next.call.loc55
// CHECK:STDOUT:   %.loc55_19.7: %Optional.HasValue.type.81a = specific_constant imports.%Core.import_ref.14a6, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:   %HasValue.ref.loc55: %Optional.HasValue.type.81a = name_ref HasValue, %.loc55_19.7 [concrete = constants.%Optional.HasValue.a7e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc55: <bound method> = bound_method %.loc55_19.6, %HasValue.ref.loc55
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc55: <specific function> = specific_function %HasValue.ref.loc55, @Optional.HasValue(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.HasValue.specific_fn.758]
// CHECK:STDOUT:   %bound_method.loc55_19.5: <bound method> = bound_method %.loc55_19.6, %Optional.HasValue.specific_fn.loc55
// CHECK:STDOUT:   %.loc55_19.8: %Optional.23a = acquire_value %.loc55_19.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc55: init bool = call %bound_method.loc55_19.5(%.loc55_19.8)
// CHECK:STDOUT:   %.loc55_19.9: bool = value_of_initializer %Optional.HasValue.call.loc55
// CHECK:STDOUT:   %.loc55_19.10: bool = converted %Optional.HasValue.call.loc55, %.loc55_19.9
// CHECK:STDOUT:   if %.loc55_19.10 br !for.body.loc55 else br !for.done.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc55:
// CHECK:STDOUT:   %.loc55_19.11: %Optional.Get.type.505 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:   %Get.ref.loc55: %Optional.Get.type.505 = name_ref Get, %.loc55_19.11 [concrete = constants.%Optional.Get.0d5]
// CHECK:STDOUT:   %Optional.Get.bound.loc55: <bound method> = bound_method %.loc55_19.6, %Get.ref.loc55
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc55: <specific function> = specific_function %Get.ref.loc55, @Optional.Get(constants.%OptionalStorage.facet.fef) [concrete = constants.%Optional.Get.specific_fn.98a]
// CHECK:STDOUT:   %bound_method.loc55_19.6: <bound method> = bound_method %.loc55_19.6, %Optional.Get.specific_fn.loc55
// CHECK:STDOUT:   %.loc55_19.12: %Optional.23a = acquire_value %.loc55_19.6
// CHECK:STDOUT:   %Optional.Get.call.loc55: init %i32 = call %bound_method.loc55_19.6(%.loc55_19.12)
// CHECK:STDOUT:   %.loc55_19.13: %i32 = value_of_initializer %Optional.Get.call.loc55
// CHECK:STDOUT:   %.loc55_19.14: %i32 = converted %Optional.Get.call.loc55, %.loc55_19.13
// CHECK:STDOUT:   %i32.loc55: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %i.loc55: %i32 = wrapper_binding i, %.loc55_19.14
// CHECK:STDOUT:   %sum.ref.loc56: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc56: %i32 = name_ref i, %i.loc55
// CHECK:STDOUT:   %impl.elem0.loc56: %.e26 = impl_witness_access constants.%AddAssignWith.impl_witness.308, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.2]
// CHECK:STDOUT:   %bound_method.loc56_9.1: <bound method> = bound_method %sum.ref.loc56, %impl.elem0.loc56
// CHECK:STDOUT:   %specific_fn.loc56: <specific function> = specific_function %impl.elem0.loc56, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.1]
// CHECK:STDOUT:   %bound_method.loc56_9.2: <bound method> = bound_method %sum.ref.loc56, %specific_fn.loc56
// CHECK:STDOUT:   %.loc56: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = specific_constant imports.%Core.Op.73a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:   %Op.ref.loc56: %Int.as.AddAssignWith.impl.Op.type.cef1cf.1 = name_ref Op, %.loc56 [concrete = constants.%Int.as.AddAssignWith.impl.Op.fec8c6.1]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.bound.loc56: <bound method> = bound_method %sum.ref.loc56, %Op.ref.loc56
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.loc56: <specific function> = specific_function %Op.ref.loc56, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.b7a) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.c97dc8.2]
// CHECK:STDOUT:   %bound_method.loc56_9.3: <bound method> = bound_method %sum.ref.loc56, %Int.as.AddAssignWith.impl.Op.specific_fn.loc56
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.call.loc56: init %empty_tuple.type = call %bound_method.loc56_9.3(%sum.ref.loc56, %i.ref.loc56)
// CHECK:STDOUT:   br !for.next.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc55:
// CHECK:STDOUT:   %Destroy.facet.loc55_19.1: %Destroy.type = facet_value constants.%tuple.type.69f, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.0e2) [concrete = constants.%Destroy.facet.167]
// CHECK:STDOUT:   %.loc55_19.15: %Destroy.type = converted constants.%tuple.type.69f, %Destroy.facet.loc55_19.1 [concrete = constants.%Destroy.facet.167]
// CHECK:STDOUT:   %Destroy.facet.loc55_19.2: %Destroy.type = facet_value constants.%tuple.type.69f, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.0e2) [concrete = constants.%Destroy.facet.167]
// CHECK:STDOUT:   %.loc55_19.16: %Destroy.type = converted constants.%tuple.type.69f, %Destroy.facet.loc55_19.2 [concrete = constants.%Destroy.facet.167]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc55: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%var.loc55)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.b7a
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.827
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.6a9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.982) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%facet_value.982
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%MutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.e63
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.c79
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.94f
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc30 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.235
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5 => constants.%Iterate.facet.af0
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.a25
// CHECK:STDOUT:   %.loc34_19.17 => constants.%.db8
// CHECK:STDOUT:   %impl.elem2.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.832
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.8c4
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.b8f
// CHECK:STDOUT:   %as_type => constants.%tuple.type.508
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.c28
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.dc1
// CHECK:STDOUT:   %.loc34_19.18 => constants.%.9a0
// CHECK:STDOUT:   %impl.elem3.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.Next.00a
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.8b6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.646) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%facet_value.646
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.0ba
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.83e
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.c21
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc30 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.ca4
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5 => constants.%Iterate.facet.669
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.29c
// CHECK:STDOUT:   %.loc34_19.17 => constants.%.917
// CHECK:STDOUT:   %impl.elem2.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.a7c
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.b0a
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.167
// CHECK:STDOUT:   %as_type => constants.%tuple.type.69f
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.8d5
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.de2
// CHECK:STDOUT:   %.loc34_19.18 => constants.%.e50
// CHECK:STDOUT:   %impl.elem3.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.Next.912
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.b08
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- methods_return_different_types.carbon = $methods_return_different_types
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e84: type = facet_access_type %T.ee8 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.7e9: <witness> = lookup_impl_witness %T.ee8, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d74: <witness> = lookup_impl_witness %T.ee8, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.29d: %Destroy.type = facet_value %T.as_type.e84, (%SubobjectDestroy.lookup_impl_witness.7e9, %DestroyImpl.lookup_impl_witness.d74) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.d19: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.29d) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6b8: type = unbound_element_type %DefaultOptionalStorage.0b9, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0fb: type = unbound_element_type %DefaultOptionalStorage.0b9, %MaybeUnformed.d19 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %DiffValueType: type = class_type @DiffValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.149: type = pattern_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.type.83af6e.1: type = fn_type @DiffValueType.Op.1 [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.4dca31.1: %DiffValueType.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%DiffValueType.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.6a2: %SubobjectDestroy.type = facet_value %DiffValueType, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.591: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.6a2) [concrete]
// CHECK:STDOUT:   %const.879: type = const_type %DiffValueType [concrete]
// CHECK:STDOUT:   %ptr.816: type = ptr_type %const.879 [concrete]
// CHECK:STDOUT:   %ptr.cd0: type = ptr_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.type.83af6e.2: type = fn_type @DiffValueType.Op.2 [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.4dca31.2: %DiffValueType.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.d0da43.1: <witness> = custom_witness (%DiffValueType.Op.4dca31.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.368: %facet_type.130 = facet_value %DiffValueType, (%custom_witness.5760f4.1, %DestroyImpl.impl_witness.591, %custom_witness.d0da43.1) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.ec7: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.368> [concrete]
// CHECK:STDOUT:   %pattern_type.95e: type = pattern_type %Iterate_where.type.ec7 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.95e = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.ec7 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.22a: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.patt.973: %pattern_type.22a = ref_binding_pattern r [symbolic]
// CHECK:STDOUT:   %r.param_patt.a5c: %pattern_type.22a = var_param_pattern %r.patt.973 [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.149 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.3a3: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.7d8: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.3a3) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.82a: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.7d8) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.5bf: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.7d8) [symbolic]
// CHECK:STDOUT:   %.a4f: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.82a, %Iterate.facet.7d8 [symbolic]
// CHECK:STDOUT:   %impl.elem2.c99: %.a4f = impl_witness_access %Iterate.lookup_impl_witness.3a3, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.0d0: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.3a3, element1 [symbolic]
// CHECK:STDOUT:   %as_type.7ac: type = facet_access_type %impl.elem1.0d0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.180: <specific function> = specific_impl_function %impl.elem2.c99, @Iterate.WithSelf.NewCursor(%Iterate.facet.7d8) [symbolic]
// CHECK:STDOUT:   %.767: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.5bf, %Iterate.facet.7d8 [symbolic]
// CHECK:STDOUT:   %impl.elem3.2c7: %.767 = impl_witness_access %Iterate.lookup_impl_witness.3a3, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.329: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.368) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.593: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.368) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.4c6: %OptionalStorage.type = facet_value %DiffValueType, (%OptionalStorage.impl_witness.593) [concrete]
// CHECK:STDOUT:   %Optional.33f: type = class_type @Optional, @Optional(%OptionalStorage.facet.4c6) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.1e2: <specific function> = specific_impl_function %impl.elem3.2c7, @Iterate.WithSelf.Next(%Iterate.facet.7d8) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.d98: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.4c6) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.c9e: %Optional.HasValue.type.d98 = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.f62: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.4c6) [concrete]
// CHECK:STDOUT:   %Optional.Get.6bb: %Optional.Get.type.f62 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.9f7: %Destroy.type = facet_value %DiffValueType, (%custom_witness.5760f4.1, %DestroyImpl.impl_witness.591) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.d3a: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.9f7) [concrete]
// CHECK:STDOUT:   %.a18: type = maybe_unformed_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e74: type = unbound_element_type %DefaultOptionalStorage.329, %MaybeUnformed.d3a [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.c1c: type = unbound_element_type %DefaultOptionalStorage.329, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.6ee: type = struct_type {.value: %MaybeUnformed.d3a, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.384: <specific function> = specific_function %Optional.HasValue.c9e, @Optional.HasValue(%OptionalStorage.facet.4c6) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.34a: <specific function> = specific_function %Optional.Get.6bb, @Optional.Get(%OptionalStorage.facet.4c6) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc44_33.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.10c: %SubobjectDestroy.type = facet_value %MaybeUnformed.d3a, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f5a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.10c) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2b8: %Destroy.type = facet_value %MaybeUnformed.d3a, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.f5a) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc44_33.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.da5: %SubobjectDestroy.type = facet_value %Optional.33f, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.18a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.da5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.58a: %Destroy.type = facet_value %Optional.33f, (%custom_witness.b80ef6.7, %DestroyImpl.impl_witness.18a) [concrete]
// CHECK:STDOUT:   %DiffMutableRange: type = class_type @DiffMutableRange [concrete]
// CHECK:STDOUT:   %pattern_type.611: type = pattern_type %DiffMutableRange [concrete]
// CHECK:STDOUT:   %DiffConstRange: type = class_type @DiffConstRange [concrete]
// CHECK:STDOUT:   %pattern_type.7dd: type = pattern_type %DiffConstRange [concrete]
// CHECK:STDOUT:   %Iterator.f25: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Sentinel.b4c: type = class_type @Sentinel.1 [concrete]
// CHECK:STDOUT:   %DiffMutableRange.Begin.type: type = fn_type @DiffMutableRange.Begin [concrete]
// CHECK:STDOUT:   %DiffMutableRange.Begin: %DiffMutableRange.Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %DiffMutableRange.End.type: type = fn_type @DiffMutableRange.End [concrete]
// CHECK:STDOUT:   %DiffMutableRange.End: %DiffMutableRange.End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.aa8: <witness> = custom_witness (%Iterator.f25, %Sentinel.b4c, %DiffMutableRange.Begin, %DiffMutableRange.End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Sentinel.Op.type.41b: type = fn_type @Sentinel.Op.1 [concrete]
// CHECK:STDOUT:   %Sentinel.Op.1ca: %Sentinel.Op.type.41b = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3815f0.1: <witness> = custom_witness (%Sentinel.Op.1ca), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.95c: %SubobjectDestroy.type = facet_value %Sentinel.b4c, (%custom_witness.3815f0.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.ca8: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.95c) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.1: %Iterator.Op.type.41bbea.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.392: <witness> = custom_witness (%DiffValueType, %Iterator.Op.1caa36.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.2: %Iterator.Op.type.41bbea.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3815f0.2: <witness> = custom_witness (%Iterator.Op.1caa36.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.eb7: %SubobjectDestroy.type = facet_value %Iterator.f25, (%custom_witness.3815f0.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.245: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.eb7) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.3: %Iterator.Op.type.41bbea.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1c9: <witness> = custom_witness (%Iterator.Op.1caa36.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.1: type = fn_type @Equal.1 [concrete]
// CHECK:STDOUT:   %Equal.285b15.1: %Equal.type.ca8475.1 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.1: type = fn_type @NotEqual.1 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.1: %NotEqual.type.53d9ee.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b32: <witness> = custom_witness (%Equal.285b15.1, %NotEqual.119263.1), @EqWith, @EqWith(%Sentinel.b4c) [concrete]
// CHECK:STDOUT:   %facet_value.2cb: %CppRange_where.type.529 = facet_value %DiffMutableRange, (%custom_witness.3815f0.1, %DestroyImpl.impl_witness.ca8, %custom_witness.5760f4.1, %DestroyImpl.impl_witness.591, %custom_witness.d0da43.1, %custom_witness.3815f0.2, %DestroyImpl.impl_witness.245, %custom_witness.392, %custom_witness.1c9, %custom_witness.b32, %custom_witness.aa8) [concrete]
// CHECK:STDOUT:   %tuple.type.b18: type = tuple_type (%Iterator.f25, %Sentinel.b4c) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.753: %SubobjectDestroy.type = facet_value %tuple.type.b18, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7a7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.753) [concrete]
// CHECK:STDOUT:   %Destroy.facet.7bd: %Destroy.type = facet_value %tuple.type.b18, (%custom_witness.b80ef6.8, %DestroyImpl.impl_witness.7a7) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.a89: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.2cb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.f43: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.2cb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.4f9: %T.as_type.as.Iterate.impl.NewCursor.type.f43 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.11f: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.2cb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.8b7: %T.as_type.as.Iterate.impl.Next.type.11f = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.5c2: %Iterate_where.type.ec7 = facet_value %DiffMutableRange, (%Iterate.impl_witness.a89) [concrete]
// CHECK:STDOUT:   %r.patt.5fe: %pattern_type.611 = ref_binding_pattern r [concrete]
// CHECK:STDOUT:   %r.param_patt.a4b: %pattern_type.611 = var_param_pattern %r.patt.5fe [concrete]
// CHECK:STDOUT:   %Iterator.a59: type = class_type @Iterator.2 [concrete]
// CHECK:STDOUT:   %Sentinel.b33: type = class_type @Sentinel.2 [concrete]
// CHECK:STDOUT:   %DiffConstRange.Begin.type: type = fn_type @DiffConstRange.Begin [concrete]
// CHECK:STDOUT:   %DiffConstRange.Begin: %DiffConstRange.Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %DiffConstRange.End.type: type = fn_type @DiffConstRange.End [concrete]
// CHECK:STDOUT:   %DiffConstRange.End: %DiffConstRange.End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.7b4: <witness> = custom_witness (%Iterator.a59, %Sentinel.b33, %DiffConstRange.Begin, %DiffConstRange.End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Sentinel.Op.type.b7a: type = fn_type @Sentinel.Op.2 [concrete]
// CHECK:STDOUT:   %Sentinel.Op.690: %Sentinel.Op.type.b7a = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3d0529.1: <witness> = custom_witness (%Sentinel.Op.690), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.c94: %SubobjectDestroy.type = facet_value %Sentinel.b33, (%custom_witness.3d0529.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.3b1: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.c94) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.1: type = fn_type @Iterator.Op.4 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.1: %Iterator.Op.type.b7ae80.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.0c0: <witness> = custom_witness (%DiffValueType, %Iterator.Op.690fee.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.2: type = fn_type @Iterator.Op.5 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.2: %Iterator.Op.type.b7ae80.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3d0529.2: <witness> = custom_witness (%Iterator.Op.690fee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a8e: %SubobjectDestroy.type = facet_value %Iterator.a59, (%custom_witness.3d0529.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f13: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.a8e) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.3: type = fn_type @Iterator.Op.6 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.3: %Iterator.Op.type.b7ae80.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ffb: <witness> = custom_witness (%Iterator.Op.690fee.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.2: type = fn_type @Equal.2 [concrete]
// CHECK:STDOUT:   %Equal.285b15.2: %Equal.type.ca8475.2 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.2: type = fn_type @NotEqual.2 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.2: %NotEqual.type.53d9ee.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.fc2: <witness> = custom_witness (%Equal.285b15.2, %NotEqual.119263.2), @EqWith, @EqWith(%Sentinel.b33) [concrete]
// CHECK:STDOUT:   %facet_value.feb: %CppRange_where.type.529 = facet_value %DiffConstRange, (%custom_witness.3d0529.1, %DestroyImpl.impl_witness.3b1, %custom_witness.5760f4.1, %DestroyImpl.impl_witness.591, %custom_witness.d0da43.1, %custom_witness.3d0529.2, %DestroyImpl.impl_witness.f13, %custom_witness.0c0, %custom_witness.ffb, %custom_witness.fc2, %custom_witness.7b4) [concrete]
// CHECK:STDOUT:   %tuple.type.df5: type = tuple_type (%Iterator.a59, %Sentinel.b33) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.9: type = fn_type @SubobjectDestroy.WithSelf.Op.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.9: %SubobjectDestroy.WithSelf.Op.type.6870fd.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.9: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.9), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.8a5: %SubobjectDestroy.type = facet_value %tuple.type.df5, (%custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.08b: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.8a5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.ce1: %Destroy.type = facet_value %tuple.type.df5, (%custom_witness.b80ef6.9, %DestroyImpl.impl_witness.08b) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.6b9: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.feb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.641: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.feb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.4a4: %T.as_type.as.Iterate.impl.NewCursor.type.641 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.5d7: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.feb) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.4e6: %T.as_type.as.Iterate.impl.Next.type.5d7 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.52b: %Iterate_where.type.ec7 = facet_value %DiffConstRange, (%Iterate.impl_witness.6b9) [concrete]
// CHECK:STDOUT:   %r.patt.9c0: %pattern_type.7dd = ref_binding_pattern r [concrete]
// CHECK:STDOUT:   %r.param_patt.992: %pattern_type.7dd = var_param_pattern %r.patt.9c0 [concrete]
// CHECK:STDOUT:   %Iterate.facet.7b6: %Iterate.type = facet_value %DiffMutableRange, (%Iterate.impl_witness.a89) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.d39: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.7b6) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.53e: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.7b6) [concrete]
// CHECK:STDOUT:   %.7c0: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.d39, %Iterate.facet.7b6 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.35a: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.4f9, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.2cb) [concrete]
// CHECK:STDOUT:   %.a97: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.53e, %Iterate.facet.7b6 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.633: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.8b7, @T.as_type.as.Iterate.impl.Next(%facet_value.2cb) [concrete]
// CHECK:STDOUT:   %Iterate.facet.b5b: %Iterate.type = facet_value %DiffConstRange, (%Iterate.impl_witness.6b9) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.8bf: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.b5b) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.696: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.b5b) [concrete]
// CHECK:STDOUT:   %.591: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.8bf, %Iterate.facet.b5b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.9ee: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.4a4, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.feb) [concrete]
// CHECK:STDOUT:   %.df3: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.696, %Iterate.facet.b5b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.4c2: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.4e6, @T.as_type.as.Iterate.impl.Next(%facet_value.feb) [concrete]
// CHECK:STDOUT:   %complete_type.bfe: <witness> = complete_type_witness %tuple.type.b18 [concrete]
// CHECK:STDOUT:   %complete_type.ad6: <witness> = complete_type_witness %tuple.type.df5 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .DiffValueType = %DiffValueType.decl
// CHECK:STDOUT:     .DiffMutableRange = %DiffMutableRange.decl
// CHECK:STDOUT:     .DiffConstRange = %DiffConstRange.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.be0: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.04f]
// CHECK:STDOUT:   %Core.import_ref.e74: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.8f1]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84c), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %DiffValueType.decl: type = class_decl @DiffValueType [concrete = constants.%DiffValueType] {} {}
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.decl: %operator_PlusEqual__carbon_thunk.type = fn_decl @operator_PlusEqual__carbon_thunk [concrete = constants.%operator_PlusEqual__carbon_thunk] {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.b0d0 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.8f1: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = field_decl has_value, element1, %Core.import_ref.b0d0 [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.92e = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.04f: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = field_decl value, element0, %Core.import_ref.92e [concrete] in {}
// CHECK:STDOUT:   %DiffMutableRange.decl: type = class_decl @DiffMutableRange [concrete = constants.%DiffMutableRange] {} {}
// CHECK:STDOUT:   %DiffConstRange.decl: type = class_decl @DiffConstRange [concrete = constants.%DiffConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc40_17.2: %Iterate_where.type.ec7) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc40_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.3a3)]
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5: %Iterate.type = facet_value %R.as_type.loc40_79.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc44_33.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.82a)]
// CHECK:STDOUT:   %.loc44_33.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc44_33.5 [symbolic = %.loc44_33.24 (constants.%.a4f)]
// CHECK:STDOUT:   %impl.elem2.loc44_33.2: @TestIterate.%.loc44_33.24 (%.a4f) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc44_33.2 (constants.%impl.elem2.c99)]
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3: <specific function> = specific_impl_function %impl.elem2.loc44_33.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc44_33.5) [symbolic = %specific_impl_fn.loc44_33.3 (constants.%specific_impl_fn.180)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc44_33.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.5bf)]
// CHECK:STDOUT:   %.loc44_33.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc44_33.5 [symbolic = %.loc44_33.25 (constants.%.767)]
// CHECK:STDOUT:   %impl.elem3.loc44_33.2: @TestIterate.%.loc44_33.25 (%.767) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc44_33.2 (constants.%impl.elem3.2c7)]
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4: <specific function> = specific_impl_function %impl.elem3.loc44_33.2, @Iterate.WithSelf.Next(%Iterate.facet.loc44_33.5) [symbolic = %specific_impl_fn.loc44_33.4 (constants.%specific_impl_fn.1e2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: ref @TestIterate.%R.as_type.loc40_79.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.149 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: ref @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc44_33.1: @TestIterate.%.loc44_33.24 (%.a4f) = impl_witness_access constants.%Iterate.lookup_impl_witness.3a3, element2 [symbolic = %impl.elem2.loc44_33.2 (constants.%impl.elem2.c99)]
// CHECK:STDOUT:     %bound_method.loc44_33.1: <bound method> = bound_method %r.ref, %impl.elem2.loc44_33.1
// CHECK:STDOUT:     %Iterate.facet.loc44_33.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.3a3) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %.loc44_33.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.1 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %Iterate.facet.loc44_33.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.3a3) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %.loc44_33.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.2 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %specific_impl_fn.loc44_33.1: <specific function> = specific_impl_function %impl.elem2.loc44_33.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.7d8) [symbolic = %specific_impl_fn.loc44_33.3 (constants.%specific_impl_fn.180)]
// CHECK:STDOUT:     %bound_method.loc44_33.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc44_33.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.7ac) = var_storage invalid
// CHECK:STDOUT:     %.loc44_32.1: @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.7ac) to %var = call %bound_method.loc44_33.2(%.loc44_32.1)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc44_33.1: @TestIterate.%.loc44_33.25 (%.767) = impl_witness_access constants.%Iterate.lookup_impl_witness.3a3, element3 [symbolic = %impl.elem3.loc44_33.2 (constants.%impl.elem3.2c7)]
// CHECK:STDOUT:     %bound_method.loc44_33.3: <bound method> = bound_method %r.ref, %impl.elem3.loc44_33.1
// CHECK:STDOUT:     %Iterate.facet.loc44_33.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.3a3) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %.loc44_33.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.3 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %Iterate.facet.loc44_33.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.3a3) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %.loc44_33.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.4 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.7d8)]
// CHECK:STDOUT:     %.loc44_33.5: %Destroy.type = converted constants.%as_type.7ac, constants.%impl.elem1.0d0 [symbolic = %impl.elem1 (constants.%impl.elem1.0d0)]
// CHECK:STDOUT:     %.loc44_33.6: %Destroy.type = converted constants.%as_type.7ac, constants.%impl.elem1.0d0 [symbolic = %impl.elem1 (constants.%impl.elem1.0d0)]
// CHECK:STDOUT:     %specific_impl_fn.loc44_33.2: <specific function> = specific_impl_function %impl.elem3.loc44_33.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.7d8) [symbolic = %specific_impl_fn.loc44_33.4 (constants.%specific_impl_fn.1e2)]
// CHECK:STDOUT:     %bound_method.loc44_33.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc44_33.2
// CHECK:STDOUT:     %.loc44_33.7: ref %Optional.33f = temporary_storage
// CHECK:STDOUT:     %.loc44_32.2: @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.33f to %.loc44_33.7 = call %bound_method.loc44_33.4(%.loc44_32.2, %var)
// CHECK:STDOUT:     %.loc44_33.8: ref %Optional.33f = temporary %.loc44_33.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc44_33.9: %Optional.HasValue.type.d98 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.d98 = name_ref HasValue, %.loc44_33.9 [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc44_33.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.specific_fn.384]
// CHECK:STDOUT:     %bound_method.loc44_33.5: <bound method> = bound_method %.loc44_33.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc44_33.10: %Optional.33f = acquire_value %.loc44_33.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc44_33.5(%.loc44_33.10)
// CHECK:STDOUT:     %.loc44_33.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc44_33.12: bool = converted %Optional.HasValue.call, %.loc44_33.11
// CHECK:STDOUT:     if %.loc44_33.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc44_33.13: %Optional.Get.type.f62 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.f62 = name_ref Get, %.loc44_33.13 [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc44_33.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.specific_fn.34a]
// CHECK:STDOUT:     %bound_method.loc44_33.6: <bound method> = bound_method %.loc44_33.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc44_33.14: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:     %.loc44_33.15: %Optional.33f = acquire_value %.loc44_33.8
// CHECK:STDOUT:     %Optional.Get.call: init %DiffValueType to %.loc44_33.14 = call %bound_method.loc44_33.6(%.loc44_33.15)
// CHECK:STDOUT:     %.loc44_33.16: ref %DiffValueType = temporary %.loc44_33.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc44_33.17: %DiffValueType = acquire_value %.loc44_33.16
// CHECK:STDOUT:     %.loc44_14: type = splice_block %DiffValueType.ref.loc44 [concrete = constants.%DiffValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc44: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %DiffValueType.ref.loc44: type = name_ref DiffValueType, imports.%DiffValueType.decl [concrete = constants.%DiffValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %i: %DiffValueType = wrapper_binding i, %.loc44_33.17
// CHECK:STDOUT:     %sum.ref: ref %DiffValueType = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %DiffValueType = name_ref i, %i
// CHECK:STDOUT:     %.loc45_12: ref %DiffValueType = value_as_ref %i.ref
// CHECK:STDOUT:     %addr.loc45: %ptr.cd0 = addr_of %.loc45_12
// CHECK:STDOUT:     %.loc45_9.1: %ptr.816 = as_compatible %addr.loc45
// CHECK:STDOUT:     %.loc45_9.2: %ptr.816 = converted %addr.loc45, %.loc45_9.1
// CHECK:STDOUT:     %operator_PlusEqual__carbon_thunk.call: ref %DiffValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc45_9.2)
// CHECK:STDOUT:     %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:     %.loc44_33.18: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:     %.loc44_33.19: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc44_33.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc44_33.16)
// CHECK:STDOUT:     %Destroy.facet.loc44_33.3: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %.loc44_33.20: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc44_33.3 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.4: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %.loc44_33.21: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc44_33.4 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc44_33.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc44_33.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc44_33.5: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %.loc44_33.22: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc44_33.5 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.6: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     %.loc44_33.23: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc44_33.6 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc44_33.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc44_33.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.1(%self.param: ref %.a18) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.2(%self.param: ref %MaybeUnformed.d3a) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.4(%self.param: ref %struct_type.value.has_value.6ee) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc44_33.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc44_33.2: ref %MaybeUnformed.d3a = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%MaybeUnformed.d3a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.f5a) [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %.loc44_33.3: %Destroy.type = converted constants.%MaybeUnformed.d3a, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%MaybeUnformed.d3a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.f5a) [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %.loc44_33.4: %Destroy.type = converted constants.%MaybeUnformed.d3a, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc44_33.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.5(%self.param: ref %DefaultOptionalStorage.329) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.c1c = name_ref has_value, imports.%Core.import_ref.e74 [concrete = imports.%field_decl.8f1]
// CHECK:STDOUT:   %.loc44_33.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.e74 = name_ref value, imports.%Core.import_ref.be0 [concrete = imports.%field_decl.04f]
// CHECK:STDOUT:   %.loc44_33.2: ref %MaybeUnformed.d3a = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%MaybeUnformed.d3a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.f5a) [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %.loc44_33.3: %Destroy.type = converted constants.%MaybeUnformed.d3a, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%MaybeUnformed.d3a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.f5a) [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   %.loc44_33.4: %Destroy.type = converted constants.%MaybeUnformed.d3a, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.2b8]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc44_33.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.6(%self.param: ref %Optional.33f) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %DiffMutableRange, %c.param: %DiffConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc59: %pattern_type.149 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %DiffMutableRange = name_ref m, %m
// CHECK:STDOUT:   %impl.elem2.loc59: %.7c0 = impl_witness_access constants.%Iterate.impl_witness.a89, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.4f9]
// CHECK:STDOUT:   %bound_method.loc59_33.1: <bound method> = bound_method %m.ref, %impl.elem2.loc59
// CHECK:STDOUT:   %facet_value.loc59_33.1: %CppRange_where.type.529 = facet_value constants.%DiffMutableRange, (constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.ca8, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3815f0.2, constants.%DestroyImpl.impl_witness.245, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %.loc59_33.1: %CppRange_where.type.529 = converted constants.%DiffMutableRange, %facet_value.loc59_33.1 [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %facet_value.loc59_33.2: %CppRange_where.type.529 = facet_value constants.%DiffMutableRange, (constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.ca8, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3815f0.2, constants.%DestroyImpl.impl_witness.245, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %.loc59_33.2: %CppRange_where.type.529 = converted constants.%DiffMutableRange, %facet_value.loc59_33.2 [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %specific_fn.loc59_33.1: <specific function> = specific_function %impl.elem2.loc59, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.2cb) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.35a]
// CHECK:STDOUT:   %bound_method.loc59_33.2: <bound method> = bound_method %m.ref, %specific_fn.loc59_33.1
// CHECK:STDOUT:   %var.loc59: ref %tuple.type.b18 = var_storage invalid
// CHECK:STDOUT:   %.loc59_32.1: %DiffMutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc59: init %tuple.type.b18 to %var.loc59 = call %bound_method.loc59_33.2(%.loc59_32.1)
// CHECK:STDOUT:   assign %var.loc59, %T.as_type.as.Iterate.impl.NewCursor.call.loc59
// CHECK:STDOUT:   br !for.next.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc59:
// CHECK:STDOUT:   %impl.elem3.loc59: %.a97 = impl_witness_access constants.%Iterate.impl_witness.a89, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.8b7]
// CHECK:STDOUT:   %bound_method.loc59_33.3: <bound method> = bound_method %m.ref, %impl.elem3.loc59
// CHECK:STDOUT:   %facet_value.loc59_33.3: %CppRange_where.type.529 = facet_value constants.%DiffMutableRange, (constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.ca8, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3815f0.2, constants.%DestroyImpl.impl_witness.245, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %.loc59_33.3: %CppRange_where.type.529 = converted constants.%DiffMutableRange, %facet_value.loc59_33.3 [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %facet_value.loc59_33.4: %CppRange_where.type.529 = facet_value constants.%DiffMutableRange, (constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.ca8, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3815f0.2, constants.%DestroyImpl.impl_witness.245, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %.loc59_33.4: %CppRange_where.type.529 = converted constants.%DiffMutableRange, %facet_value.loc59_33.4 [concrete = constants.%facet_value.2cb]
// CHECK:STDOUT:   %specific_fn.loc59_33.2: <specific function> = specific_function %impl.elem3.loc59, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.2cb) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.633]
// CHECK:STDOUT:   %bound_method.loc59_33.4: <bound method> = bound_method %m.ref, %specific_fn.loc59_33.2
// CHECK:STDOUT:   %.loc59_33.5: ref %Optional.33f = temporary_storage
// CHECK:STDOUT:   %.loc59_32.2: %DiffMutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc59: init %Optional.33f to %.loc59_33.5 = call %bound_method.loc59_33.4(%.loc59_32.2, %var.loc59)
// CHECK:STDOUT:   %.loc59_33.6: ref %Optional.33f = temporary %.loc59_33.5, %T.as_type.as.Iterate.impl.Next.call.loc59
// CHECK:STDOUT:   %.loc59_33.7: %Optional.HasValue.type.d98 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:   %HasValue.ref.loc59: %Optional.HasValue.type.d98 = name_ref HasValue, %.loc59_33.7 [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc59: <bound method> = bound_method %.loc59_33.6, %HasValue.ref.loc59
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc59: <specific function> = specific_function %HasValue.ref.loc59, @Optional.HasValue(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.specific_fn.384]
// CHECK:STDOUT:   %bound_method.loc59_33.5: <bound method> = bound_method %.loc59_33.6, %Optional.HasValue.specific_fn.loc59
// CHECK:STDOUT:   %.loc59_33.8: %Optional.33f = acquire_value %.loc59_33.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc59: init bool = call %bound_method.loc59_33.5(%.loc59_33.8)
// CHECK:STDOUT:   %.loc59_33.9: bool = value_of_initializer %Optional.HasValue.call.loc59
// CHECK:STDOUT:   %.loc59_33.10: bool = converted %Optional.HasValue.call.loc59, %.loc59_33.9
// CHECK:STDOUT:   if %.loc59_33.10 br !for.body.loc59 else br !for.done.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc59:
// CHECK:STDOUT:   %.loc59_33.11: %Optional.Get.type.f62 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:   %Get.ref.loc59: %Optional.Get.type.f62 = name_ref Get, %.loc59_33.11 [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:   %Optional.Get.bound.loc59: <bound method> = bound_method %.loc59_33.6, %Get.ref.loc59
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc59: <specific function> = specific_function %Get.ref.loc59, @Optional.Get(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.specific_fn.34a]
// CHECK:STDOUT:   %bound_method.loc59_33.6: <bound method> = bound_method %.loc59_33.6, %Optional.Get.specific_fn.loc59
// CHECK:STDOUT:   %.loc59_33.12: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:   %.loc59_33.13: %Optional.33f = acquire_value %.loc59_33.6
// CHECK:STDOUT:   %Optional.Get.call.loc59: init %DiffValueType to %.loc59_33.12 = call %bound_method.loc59_33.6(%.loc59_33.13)
// CHECK:STDOUT:   %.loc59_33.14: ref %DiffValueType = temporary %.loc59_33.12, %Optional.Get.call.loc59
// CHECK:STDOUT:   %.loc59_33.15: %DiffValueType = acquire_value %.loc59_33.14
// CHECK:STDOUT:   %.loc59_14: type = splice_block %DiffValueType.ref.loc59 [concrete = constants.%DiffValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc59: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %DiffValueType.ref.loc59: type = name_ref DiffValueType, imports.%DiffValueType.decl [concrete = constants.%DiffValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i.loc59: %DiffValueType = wrapper_binding i, %.loc59_33.15
// CHECK:STDOUT:   %sum.ref.loc60: ref %DiffValueType = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc60: %DiffValueType = name_ref i, %i.loc59
// CHECK:STDOUT:   %.loc60_12: ref %DiffValueType = value_as_ref %i.ref.loc60
// CHECK:STDOUT:   %addr.loc60: %ptr.cd0 = addr_of %.loc60_12
// CHECK:STDOUT:   %.loc60_9.1: %ptr.816 = as_compatible %addr.loc60
// CHECK:STDOUT:   %.loc60_9.2: %ptr.816 = converted %addr.loc60, %.loc60_9.1
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.call.loc60: ref %DiffValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref.loc60, %.loc60_9.2)
// CHECK:STDOUT:   %Destroy.facet.loc59_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %.loc59_33.16: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc59_33.1 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %.loc59_33.17: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc59_33.2 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc59_33.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc59_33.14)
// CHECK:STDOUT:   %Destroy.facet.loc59_33.3: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc59_33.18: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc59_33.3 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.4: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc59_33.19: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc59_33.4 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc59_33.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc59_33.6)
// CHECK:STDOUT:   br !for.next.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc59:
// CHECK:STDOUT:   %Destroy.facet.loc59_33.5: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc59_33.20: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc59_33.5 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.6: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc59_33.21: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc59_33.6 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc59_33.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc59_33.6)
// CHECK:STDOUT:   %Destroy.facet.loc59_33.7: %Destroy.type = facet_value constants.%tuple.type.b18, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.7a7) [concrete = constants.%Destroy.facet.7bd]
// CHECK:STDOUT:   %.loc59_33.22: %Destroy.type = converted constants.%tuple.type.b18, %Destroy.facet.loc59_33.7 [concrete = constants.%Destroy.facet.7bd]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.8: %Destroy.type = facet_value constants.%tuple.type.b18, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.7a7) [concrete = constants.%Destroy.facet.7bd]
// CHECK:STDOUT:   %.loc59_33.23: %Destroy.type = converted constants.%tuple.type.b18, %Destroy.facet.loc59_33.8 [concrete = constants.%Destroy.facet.7bd]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc59_33.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.4(%var.loc59)
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc63: %pattern_type.149 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %DiffConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2.loc63: %.591 = impl_witness_access constants.%Iterate.impl_witness.6b9, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.4a4]
// CHECK:STDOUT:   %bound_method.loc63_33.1: <bound method> = bound_method %c.ref, %impl.elem2.loc63
// CHECK:STDOUT:   %facet_value.loc63_33.1: %CppRange_where.type.529 = facet_value constants.%DiffConstRange, (constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.3b1, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3d0529.2, constants.%DestroyImpl.impl_witness.f13, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %.loc63_33.1: %CppRange_where.type.529 = converted constants.%DiffConstRange, %facet_value.loc63_33.1 [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %facet_value.loc63_33.2: %CppRange_where.type.529 = facet_value constants.%DiffConstRange, (constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.3b1, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3d0529.2, constants.%DestroyImpl.impl_witness.f13, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %.loc63_33.2: %CppRange_where.type.529 = converted constants.%DiffConstRange, %facet_value.loc63_33.2 [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %specific_fn.loc63_33.1: <specific function> = specific_function %impl.elem2.loc63, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.feb) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.9ee]
// CHECK:STDOUT:   %bound_method.loc63_33.2: <bound method> = bound_method %c.ref, %specific_fn.loc63_33.1
// CHECK:STDOUT:   %var.loc63: ref %tuple.type.df5 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc63: init %tuple.type.df5 to %var.loc63 = call %bound_method.loc63_33.2(%c.ref)
// CHECK:STDOUT:   assign %var.loc63, %T.as_type.as.Iterate.impl.NewCursor.call.loc63
// CHECK:STDOUT:   br !for.next.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc63:
// CHECK:STDOUT:   %impl.elem3.loc63: %.df3 = impl_witness_access constants.%Iterate.impl_witness.6b9, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.4e6]
// CHECK:STDOUT:   %bound_method.loc63_33.3: <bound method> = bound_method %c.ref, %impl.elem3.loc63
// CHECK:STDOUT:   %facet_value.loc63_33.3: %CppRange_where.type.529 = facet_value constants.%DiffConstRange, (constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.3b1, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3d0529.2, constants.%DestroyImpl.impl_witness.f13, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %.loc63_33.3: %CppRange_where.type.529 = converted constants.%DiffConstRange, %facet_value.loc63_33.3 [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %facet_value.loc63_33.4: %CppRange_where.type.529 = facet_value constants.%DiffConstRange, (constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.3b1, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591, constants.%custom_witness.d0da43.1, constants.%custom_witness.3d0529.2, constants.%DestroyImpl.impl_witness.f13, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %.loc63_33.4: %CppRange_where.type.529 = converted constants.%DiffConstRange, %facet_value.loc63_33.4 [concrete = constants.%facet_value.feb]
// CHECK:STDOUT:   %specific_fn.loc63_33.2: <specific function> = specific_function %impl.elem3.loc63, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.feb) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.4c2]
// CHECK:STDOUT:   %bound_method.loc63_33.4: <bound method> = bound_method %c.ref, %specific_fn.loc63_33.2
// CHECK:STDOUT:   %.loc63_33.5: ref %Optional.33f = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc63: init %Optional.33f to %.loc63_33.5 = call %bound_method.loc63_33.4(%c.ref, %var.loc63)
// CHECK:STDOUT:   %.loc63_33.6: ref %Optional.33f = temporary %.loc63_33.5, %T.as_type.as.Iterate.impl.Next.call.loc63
// CHECK:STDOUT:   %.loc63_33.7: %Optional.HasValue.type.d98 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:   %HasValue.ref.loc63: %Optional.HasValue.type.d98 = name_ref HasValue, %.loc63_33.7 [concrete = constants.%Optional.HasValue.c9e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc63: <bound method> = bound_method %.loc63_33.6, %HasValue.ref.loc63
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc63: <specific function> = specific_function %HasValue.ref.loc63, @Optional.HasValue(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.HasValue.specific_fn.384]
// CHECK:STDOUT:   %bound_method.loc63_33.5: <bound method> = bound_method %.loc63_33.6, %Optional.HasValue.specific_fn.loc63
// CHECK:STDOUT:   %.loc63_33.8: %Optional.33f = acquire_value %.loc63_33.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc63: init bool = call %bound_method.loc63_33.5(%.loc63_33.8)
// CHECK:STDOUT:   %.loc63_33.9: bool = value_of_initializer %Optional.HasValue.call.loc63
// CHECK:STDOUT:   %.loc63_33.10: bool = converted %Optional.HasValue.call.loc63, %.loc63_33.9
// CHECK:STDOUT:   if %.loc63_33.10 br !for.body.loc63 else br !for.done.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc63:
// CHECK:STDOUT:   %.loc63_33.11: %Optional.Get.type.f62 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:   %Get.ref.loc63: %Optional.Get.type.f62 = name_ref Get, %.loc63_33.11 [concrete = constants.%Optional.Get.6bb]
// CHECK:STDOUT:   %Optional.Get.bound.loc63: <bound method> = bound_method %.loc63_33.6, %Get.ref.loc63
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc63: <specific function> = specific_function %Get.ref.loc63, @Optional.Get(constants.%OptionalStorage.facet.4c6) [concrete = constants.%Optional.Get.specific_fn.34a]
// CHECK:STDOUT:   %bound_method.loc63_33.6: <bound method> = bound_method %.loc63_33.6, %Optional.Get.specific_fn.loc63
// CHECK:STDOUT:   %.loc63_33.12: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:   %.loc63_33.13: %Optional.33f = acquire_value %.loc63_33.6
// CHECK:STDOUT:   %Optional.Get.call.loc63: init %DiffValueType to %.loc63_33.12 = call %bound_method.loc63_33.6(%.loc63_33.13)
// CHECK:STDOUT:   %.loc63_33.14: ref %DiffValueType = temporary %.loc63_33.12, %Optional.Get.call.loc63
// CHECK:STDOUT:   %.loc63_33.15: %DiffValueType = acquire_value %.loc63_33.14
// CHECK:STDOUT:   %.loc63_14: type = splice_block %DiffValueType.ref.loc63 [concrete = constants.%DiffValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc63: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %DiffValueType.ref.loc63: type = name_ref DiffValueType, imports.%DiffValueType.decl [concrete = constants.%DiffValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i.loc63: %DiffValueType = wrapper_binding i, %.loc63_33.15
// CHECK:STDOUT:   %sum.ref.loc64: ref %DiffValueType = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc64: %DiffValueType = name_ref i, %i.loc63
// CHECK:STDOUT:   %.loc64_12: ref %DiffValueType = value_as_ref %i.ref.loc64
// CHECK:STDOUT:   %addr.loc64: %ptr.cd0 = addr_of %.loc64_12
// CHECK:STDOUT:   %.loc64_9.1: %ptr.816 = as_compatible %addr.loc64
// CHECK:STDOUT:   %.loc64_9.2: %ptr.816 = converted %addr.loc64, %.loc64_9.1
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.call.loc64: ref %DiffValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref.loc64, %.loc64_9.2)
// CHECK:STDOUT:   %Destroy.facet.loc63_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %.loc63_33.16: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc63_33.1 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.591) [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   %.loc63_33.17: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc63_33.2 [concrete = constants.%Destroy.facet.9f7]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc63_33.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.5(%.loc63_33.14)
// CHECK:STDOUT:   %Destroy.facet.loc63_33.3: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc63_33.18: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc63_33.3 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.4: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc63_33.19: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc63_33.4 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc63_33.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.6(%.loc63_33.6)
// CHECK:STDOUT:   br !for.next.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc63:
// CHECK:STDOUT:   %Destroy.facet.loc63_33.5: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc63_33.20: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc63_33.5 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.6: %Destroy.type = facet_value constants.%Optional.33f, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.18a) [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   %.loc63_33.21: %Destroy.type = converted constants.%Optional.33f, %Destroy.facet.loc63_33.6 [concrete = constants.%Destroy.facet.58a]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc63_33.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.7(%.loc63_33.6)
// CHECK:STDOUT:   %Destroy.facet.loc63_33.7: %Destroy.type = facet_value constants.%tuple.type.df5, (constants.%custom_witness.b80ef6.9, constants.%DestroyImpl.impl_witness.08b) [concrete = constants.%Destroy.facet.ce1]
// CHECK:STDOUT:   %.loc63_33.22: %Destroy.type = converted constants.%tuple.type.df5, %Destroy.facet.loc63_33.7 [concrete = constants.%Destroy.facet.ce1]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.8: %Destroy.type = facet_value constants.%tuple.type.df5, (constants.%custom_witness.b80ef6.9, constants.%DestroyImpl.impl_witness.08b) [concrete = constants.%Destroy.facet.ce1]
// CHECK:STDOUT:   %.loc63_33.23: %Destroy.type = converted constants.%tuple.type.df5, %Destroy.facet.loc63_33.8 [concrete = constants.%Destroy.facet.ce1]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc63_33.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.8(%var.loc63)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.22a
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.973
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.a5c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.5c2) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%facet_value.5c2
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%DiffMutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.611
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.5fe
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.a4b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc40 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.a89
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5 => constants.%Iterate.facet.7b6
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.d39
// CHECK:STDOUT:   %.loc44_33.24 => constants.%.7c0
// CHECK:STDOUT:   %impl.elem2.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.4f9
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.35a
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.7bd
// CHECK:STDOUT:   %as_type => constants.%tuple.type.b18
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.bfe
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.53e
// CHECK:STDOUT:   %.loc44_33.25 => constants.%.a97
// CHECK:STDOUT:   %impl.elem3.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.Next.8b7
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.633
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.52b) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%facet_value.52b
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%DiffConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.7dd
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.9c0
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.992
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc40 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.6b9
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5 => constants.%Iterate.facet.b5b
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.8bf
// CHECK:STDOUT:   %.loc44_33.24 => constants.%.591
// CHECK:STDOUT:   %impl.elem2.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.4a4
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.9ee
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.ce1
// CHECK:STDOUT:   %as_type => constants.%tuple.type.df5
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.ad6
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.696
// CHECK:STDOUT:   %.loc44_33.25 => constants.%.df3
// CHECK:STDOUT:   %impl.elem3.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.Next.4e6
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.4c2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- method_overloads.carbon = $method_overloads
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e84: type = facet_access_type %T.ee8 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.7e9: <witness> = lookup_impl_witness %T.ee8, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d74: <witness> = lookup_impl_witness %T.ee8, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.29d: %Destroy.type = facet_value %T.as_type.e84, (%SubobjectDestroy.lookup_impl_witness.7e9, %DestroyImpl.lookup_impl_witness.d74) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.d19: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.29d) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6b8: type = unbound_element_type %DefaultOptionalStorage.0b9, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0fb: type = unbound_element_type %DefaultOptionalStorage.0b9, %MaybeUnformed.d19 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %OverloadValueType: type = class_type @OverloadValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.804: type = pattern_type %OverloadValueType [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.type.83af6e.1: type = fn_type @OverloadValueType.Op.1 [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.4dca31.1: %OverloadValueType.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%OverloadValueType.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.aae: %SubobjectDestroy.type = facet_value %OverloadValueType, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.839: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.aae) [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.type.83af6e.2: type = fn_type @OverloadValueType.Op.2 [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.4dca31.2: %OverloadValueType.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.d0da43.1: <witness> = custom_witness (%OverloadValueType.Op.4dca31.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.73f: %facet_type.130 = facet_value %OverloadValueType, (%custom_witness.5760f4.1, %DestroyImpl.impl_witness.839, %custom_witness.d0da43.1) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.46b: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.73f> [concrete]
// CHECK:STDOUT:   %pattern_type.835: type = pattern_type %Iterate_where.type.46b [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.835 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.46b = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.407: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.patt.d37: %pattern_type.407 = ref_binding_pattern r [symbolic]
// CHECK:STDOUT:   %r.param_patt.8fe: %pattern_type.407 = var_param_pattern %r.patt.d37 [symbolic]
// CHECK:STDOUT:   %_.patt.a10: %pattern_type.804 = value_binding_pattern _ [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.b78: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.a22: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.b78) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.572: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.a22) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.b52: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.a22) [symbolic]
// CHECK:STDOUT:   %.b08: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.572, %Iterate.facet.a22 [symbolic]
// CHECK:STDOUT:   %impl.elem2.c25: %.b08 = impl_witness_access %Iterate.lookup_impl_witness.b78, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.5d0: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.b78, element1 [symbolic]
// CHECK:STDOUT:   %as_type.465: type = facet_access_type %impl.elem1.5d0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.5a5: <specific function> = specific_impl_function %impl.elem2.c25, @Iterate.WithSelf.NewCursor(%Iterate.facet.a22) [symbolic]
// CHECK:STDOUT:   %.ffa: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.b52, %Iterate.facet.a22 [symbolic]
// CHECK:STDOUT:   %impl.elem3.50c: %.ffa = impl_witness_access %Iterate.lookup_impl_witness.b78, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.e15: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.73f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.277: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.73f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.d9e: %OptionalStorage.type = facet_value %OverloadValueType, (%OptionalStorage.impl_witness.277) [concrete]
// CHECK:STDOUT:   %Optional.f18: type = class_type @Optional, @Optional(%OptionalStorage.facet.d9e) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.ab2: <specific function> = specific_impl_function %impl.elem3.50c, @Iterate.WithSelf.Next(%Iterate.facet.a22) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.4fb: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.d9e) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.fab: %Optional.HasValue.type.4fb = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.633: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.d9e) [concrete]
// CHECK:STDOUT:   %Optional.Get.6ea: %Optional.Get.type.633 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.49b: %Destroy.type = facet_value %OverloadValueType, (%custom_witness.5760f4.1, %DestroyImpl.impl_witness.839) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.6dc: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.49b) [concrete]
// CHECK:STDOUT:   %.8a2: type = maybe_unformed_type %OverloadValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.030: type = unbound_element_type %DefaultOptionalStorage.e15, %MaybeUnformed.6dc [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.9d7: type = unbound_element_type %DefaultOptionalStorage.e15, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.7ae: type = struct_type {.value: %MaybeUnformed.6dc, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.ce8: <specific function> = specific_function %Optional.HasValue.fab, @Optional.HasValue(%OptionalStorage.facet.d9e) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.e38: <specific function> = specific_function %Optional.Get.6ea, @Optional.Get(%OptionalStorage.facet.d9e) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc27_37.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.390: %SubobjectDestroy.type = facet_value %MaybeUnformed.6dc, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.336: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.390) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a69: %Destroy.type = facet_value %MaybeUnformed.6dc, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.336) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc27_37.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.3bb: %SubobjectDestroy.type = facet_value %Optional.f18, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b49: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.3bb) [concrete]
// CHECK:STDOUT:   %Destroy.facet.352: %Destroy.type = facet_value %Optional.f18, (%custom_witness.b80ef6.7, %DestroyImpl.impl_witness.b49) [concrete]
// CHECK:STDOUT:   %Range: type = class_type @Range [concrete]
// CHECK:STDOUT:   %pattern_type.23f: type = pattern_type %Range [concrete]
// CHECK:STDOUT:   %Iterator: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Range.Begin.type: type = fn_type @Range.Begin [concrete]
// CHECK:STDOUT:   %Range.Begin: %Range.Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %Range.End.type: type = fn_type @Range.End [concrete]
// CHECK:STDOUT:   %Range.End: %Range.End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.090: <witness> = custom_witness (%Iterator, %Iterator, %Range.Begin, %Range.End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.4232e0.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.e8caec.1: %Iterator.Op.type.4232e0.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.51e: <witness> = custom_witness (%Iterator.Op.e8caec.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b82: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.51e) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.dae: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b82) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.4232e0.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.e8caec.2: %Iterator.Op.type.4232e0.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.6bd: <witness> = custom_witness (%OverloadValueType, %Iterator.Op.e8caec.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.4232e0.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.e8caec.3: %Iterator.Op.type.4232e0.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.716: <witness> = custom_witness (%Iterator.Op.e8caec.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f93: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Iterator) [concrete]
// CHECK:STDOUT:   %facet_value.dda: %CppRange_where.type.529 = facet_value %Range, (%custom_witness.51e, %DestroyImpl.impl_witness.dae, %custom_witness.5760f4.1, %DestroyImpl.impl_witness.839, %custom_witness.d0da43.1, %custom_witness.51e, %DestroyImpl.impl_witness.dae, %custom_witness.6bd, %custom_witness.716, %custom_witness.f93, %custom_witness.090) [concrete]
// CHECK:STDOUT:   %tuple.type.9ef: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.fb5: %SubobjectDestroy.type = facet_value %tuple.type.9ef, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.96b: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.fb5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.5b5: %Destroy.type = facet_value %tuple.type.9ef, (%custom_witness.b80ef6.8, %DestroyImpl.impl_witness.96b) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.212: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.dda) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.65a: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.dda) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.dad: %T.as_type.as.Iterate.impl.NewCursor.type.65a = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.46c: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.dda) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.5c1: %T.as_type.as.Iterate.impl.Next.type.46c = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.ae2: %Iterate_where.type.46b = facet_value %Range, (%Iterate.impl_witness.212) [concrete]
// CHECK:STDOUT:   %r.patt.b9f: %pattern_type.23f = ref_binding_pattern r [concrete]
// CHECK:STDOUT:   %r.param_patt.466: %pattern_type.23f = var_param_pattern %r.patt.b9f [concrete]
// CHECK:STDOUT:   %Iterate.facet.5b4: %Iterate.type = facet_value %Range, (%Iterate.impl_witness.212) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.51e: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.5b4) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.cc1: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.5b4) [concrete]
// CHECK:STDOUT:   %.534: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.51e, %Iterate.facet.5b4 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.dad, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.dda) [concrete]
// CHECK:STDOUT:   %.2fd: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.cc1, %Iterate.facet.5b4 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.5c1, @T.as_type.as.Iterate.impl.Next(%facet_value.dda) [concrete]
// CHECK:STDOUT:   %complete_type.e35: <witness> = complete_type_witness %tuple.type.9ef [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .OverloadValueType = %OverloadValueType.decl
// CHECK:STDOUT:     .Range = %Range.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.be0: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.04f]
// CHECK:STDOUT:   %Core.import_ref.e74: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.8f1]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84c), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %OverloadValueType.decl: type = class_decl @OverloadValueType [concrete = constants.%OverloadValueType] {} {}
// CHECK:STDOUT:   %Core.import_ref.b0d0 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.8f1: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = field_decl has_value, element1, %Core.import_ref.b0d0 [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.92e = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.04f: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = field_decl value, element0, %Core.import_ref.92e [concrete] in {}
// CHECK:STDOUT:   %Range.decl: type = class_decl @Range [concrete = constants.%Range] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc25_17.2: %Iterate_where.type.46b) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc25_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.b78)]
// CHECK:STDOUT:   %Iterate.facet.loc27_37.5: %Iterate.type = facet_value %R.as_type.loc25_83.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc27_37.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.572)]
// CHECK:STDOUT:   %.loc27_37.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc27_37.5 [symbolic = %.loc27_37.24 (constants.%.b08)]
// CHECK:STDOUT:   %impl.elem2.loc27_37.2: @TestIterate.%.loc27_37.24 (%.b08) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc27_37.2 (constants.%impl.elem2.c25)]
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.3: <specific function> = specific_impl_function %impl.elem2.loc27_37.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc27_37.5) [symbolic = %specific_impl_fn.loc27_37.3 (constants.%specific_impl_fn.5a5)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc27_37.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.b52)]
// CHECK:STDOUT:   %.loc27_37.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc27_37.5 [symbolic = %.loc27_37.25 (constants.%.ffa)]
// CHECK:STDOUT:   %impl.elem3.loc27_37.2: @TestIterate.%.loc27_37.25 (%.ffa) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc27_37.2 (constants.%impl.elem3.50c)]
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.4: <specific function> = specific_impl_function %impl.elem3.loc27_37.2, @Iterate.WithSelf.Next(%Iterate.facet.loc27_37.5) [symbolic = %specific_impl_fn.loc27_37.4 (constants.%specific_impl_fn.ab2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: ref @TestIterate.%R.as_type.loc25_83.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %_.patt: %pattern_type.804 = value_binding_pattern _ [concrete = constants.%_.patt.a10]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: ref @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc27_37.1: @TestIterate.%.loc27_37.24 (%.b08) = impl_witness_access constants.%Iterate.lookup_impl_witness.b78, element2 [symbolic = %impl.elem2.loc27_37.2 (constants.%impl.elem2.c25)]
// CHECK:STDOUT:     %bound_method.loc27_37.1: <bound method> = bound_method %r.ref, %impl.elem2.loc27_37.1
// CHECK:STDOUT:     %Iterate.facet.loc27_37.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.b78) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %.loc27_37.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.1 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %Iterate.facet.loc27_37.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.b78) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %.loc27_37.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.2 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %specific_impl_fn.loc27_37.1: <specific function> = specific_impl_function %impl.elem2.loc27_37.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.a22) [symbolic = %specific_impl_fn.loc27_37.3 (constants.%specific_impl_fn.5a5)]
// CHECK:STDOUT:     %bound_method.loc27_37.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc27_37.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.465) = var_storage invalid
// CHECK:STDOUT:     %.loc27_36.1: @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.465) to %var = call %bound_method.loc27_37.2(%.loc27_36.1)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc27_37.1: @TestIterate.%.loc27_37.25 (%.ffa) = impl_witness_access constants.%Iterate.lookup_impl_witness.b78, element3 [symbolic = %impl.elem3.loc27_37.2 (constants.%impl.elem3.50c)]
// CHECK:STDOUT:     %bound_method.loc27_37.3: <bound method> = bound_method %r.ref, %impl.elem3.loc27_37.1
// CHECK:STDOUT:     %Iterate.facet.loc27_37.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.b78) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %.loc27_37.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.3 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %Iterate.facet.loc27_37.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.b78) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %.loc27_37.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.4 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.a22)]
// CHECK:STDOUT:     %.loc27_37.5: %Destroy.type = converted constants.%as_type.465, constants.%impl.elem1.5d0 [symbolic = %impl.elem1 (constants.%impl.elem1.5d0)]
// CHECK:STDOUT:     %.loc27_37.6: %Destroy.type = converted constants.%as_type.465, constants.%impl.elem1.5d0 [symbolic = %impl.elem1 (constants.%impl.elem1.5d0)]
// CHECK:STDOUT:     %specific_impl_fn.loc27_37.2: <specific function> = specific_impl_function %impl.elem3.loc27_37.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.a22) [symbolic = %specific_impl_fn.loc27_37.4 (constants.%specific_impl_fn.ab2)]
// CHECK:STDOUT:     %bound_method.loc27_37.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc27_37.2
// CHECK:STDOUT:     %.loc27_37.7: ref %Optional.f18 = temporary_storage
// CHECK:STDOUT:     %.loc27_36.2: @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.f18 to %.loc27_37.7 = call %bound_method.loc27_37.4(%.loc27_36.2, %var)
// CHECK:STDOUT:     %.loc27_37.8: ref %Optional.f18 = temporary %.loc27_37.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc27_37.9: %Optional.HasValue.type.4fb = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.HasValue.fab]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.4fb = name_ref HasValue, %.loc27_37.9 [concrete = constants.%Optional.HasValue.fab]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc27_37.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.HasValue.specific_fn.ce8]
// CHECK:STDOUT:     %bound_method.loc27_37.5: <bound method> = bound_method %.loc27_37.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc27_37.10: %Optional.f18 = acquire_value %.loc27_37.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc27_37.5(%.loc27_37.10)
// CHECK:STDOUT:     %.loc27_37.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc27_37.12: bool = converted %Optional.HasValue.call, %.loc27_37.11
// CHECK:STDOUT:     if %.loc27_37.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc27_37.13: %Optional.Get.type.633 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.Get.6ea]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.633 = name_ref Get, %.loc27_37.13 [concrete = constants.%Optional.Get.6ea]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc27_37.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.Get.specific_fn.e38]
// CHECK:STDOUT:     %bound_method.loc27_37.6: <bound method> = bound_method %.loc27_37.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc27_37.14: ref %OverloadValueType = temporary_storage
// CHECK:STDOUT:     %.loc27_37.15: %Optional.f18 = acquire_value %.loc27_37.8
// CHECK:STDOUT:     %Optional.Get.call: init %OverloadValueType to %.loc27_37.14 = call %bound_method.loc27_37.6(%.loc27_37.15)
// CHECK:STDOUT:     %.loc27_37.16: ref %OverloadValueType = temporary %.loc27_37.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc27_37.17: %OverloadValueType = acquire_value %.loc27_37.16
// CHECK:STDOUT:     %.loc27_14: type = splice_block %OverloadValueType.ref.loc27 [concrete = constants.%OverloadValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc27: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %OverloadValueType.ref.loc27: type = name_ref OverloadValueType, imports.%OverloadValueType.decl [concrete = constants.%OverloadValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %_: %OverloadValueType = wrapper_binding _, %.loc27_37.17
// CHECK:STDOUT:     %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839) [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:     %.loc27_37.18: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839) [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:     %.loc27_37.19: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc27_37.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc27_37.16)
// CHECK:STDOUT:     %Destroy.facet.loc27_37.3: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %.loc27_37.20: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc27_37.3 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.4: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %.loc27_37.21: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc27_37.4 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc27_37.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc27_37.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc27_37.5: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %.loc27_37.22: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc27_37.5 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.6: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     %.loc27_37.23: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc27_37.6 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc27_37.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc27_37.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.1(%self.param: ref %.8a2) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.2(%self.param: ref %MaybeUnformed.6dc) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.4(%self.param: ref %struct_type.value.has_value.7ae) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc27_37.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc27_37.2: ref %MaybeUnformed.6dc = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.6dc, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.336) [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %.loc27_37.3: %Destroy.type = converted constants.%MaybeUnformed.6dc, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.6dc, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.336) [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %.loc27_37.4: %Destroy.type = converted constants.%MaybeUnformed.6dc, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc27_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.5(%self.param: ref %DefaultOptionalStorage.e15) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.9d7 = name_ref has_value, imports.%Core.import_ref.e74 [concrete = imports.%field_decl.8f1]
// CHECK:STDOUT:   %.loc27_37.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.030 = name_ref value, imports.%Core.import_ref.be0 [concrete = imports.%field_decl.04f]
// CHECK:STDOUT:   %.loc27_37.2: ref %MaybeUnformed.6dc = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.6dc, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.336) [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %.loc27_37.3: %Destroy.type = converted constants.%MaybeUnformed.6dc, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.6dc, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.336) [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   %.loc27_37.4: %Destroy.type = converted constants.%MaybeUnformed.6dc, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.a69]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc27_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.6(%self.param: ref %Optional.f18) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%r.param: ref %Range) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %_.patt: %pattern_type.804 = value_binding_pattern _ [concrete = constants.%_.patt.a10]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %r.ref: ref %Range = name_ref r, %r
// CHECK:STDOUT:   %impl.elem2: %.534 = impl_witness_access constants.%Iterate.impl_witness.212, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.dad]
// CHECK:STDOUT:   %bound_method.loc37_37.1: <bound method> = bound_method %r.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc37_37.1: %CppRange_where.type.529 = facet_value constants.%Range, (constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839, constants.%custom_witness.d0da43.1, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %.loc37_37.1: %CppRange_where.type.529 = converted constants.%Range, %facet_value.loc37_37.1 [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %facet_value.loc37_37.2: %CppRange_where.type.529 = facet_value constants.%Range, (constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839, constants.%custom_witness.d0da43.1, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %.loc37_37.2: %CppRange_where.type.529 = converted constants.%Range, %facet_value.loc37_37.2 [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %specific_fn.loc37_37.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.dda) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc37_37.2: <bound method> = bound_method %r.ref, %specific_fn.loc37_37.1
// CHECK:STDOUT:   %var: ref %tuple.type.9ef = var_storage invalid
// CHECK:STDOUT:   %.loc37_36.1: %Range = acquire_value %r.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.9ef to %var = call %bound_method.loc37_37.2(%.loc37_36.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.2fd = impl_witness_access constants.%Iterate.impl_witness.212, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.5c1]
// CHECK:STDOUT:   %bound_method.loc37_37.3: <bound method> = bound_method %r.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc37_37.3: %CppRange_where.type.529 = facet_value constants.%Range, (constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839, constants.%custom_witness.d0da43.1, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %.loc37_37.3: %CppRange_where.type.529 = converted constants.%Range, %facet_value.loc37_37.3 [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %facet_value.loc37_37.4: %CppRange_where.type.529 = facet_value constants.%Range, (constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839, constants.%custom_witness.d0da43.1, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.dae, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %.loc37_37.4: %CppRange_where.type.529 = converted constants.%Range, %facet_value.loc37_37.4 [concrete = constants.%facet_value.dda]
// CHECK:STDOUT:   %specific_fn.loc37_37.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.dda) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc37_37.4: <bound method> = bound_method %r.ref, %specific_fn.loc37_37.2
// CHECK:STDOUT:   %.loc37_37.5: ref %Optional.f18 = temporary_storage
// CHECK:STDOUT:   %.loc37_36.2: %Range = acquire_value %r.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.f18 to %.loc37_37.5 = call %bound_method.loc37_37.4(%.loc37_36.2, %var)
// CHECK:STDOUT:   %.loc37_37.6: ref %Optional.f18 = temporary %.loc37_37.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc37_37.7: %Optional.HasValue.type.4fb = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.HasValue.fab]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.4fb = name_ref HasValue, %.loc37_37.7 [concrete = constants.%Optional.HasValue.fab]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc37_37.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.HasValue.specific_fn.ce8]
// CHECK:STDOUT:   %bound_method.loc37_37.5: <bound method> = bound_method %.loc37_37.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc37_37.8: %Optional.f18 = acquire_value %.loc37_37.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc37_37.5(%.loc37_37.8)
// CHECK:STDOUT:   %.loc37_37.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc37_37.10: bool = converted %Optional.HasValue.call, %.loc37_37.9
// CHECK:STDOUT:   if %.loc37_37.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc37_37.11: %Optional.Get.type.633 = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.Get.6ea]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.633 = name_ref Get, %.loc37_37.11 [concrete = constants.%Optional.Get.6ea]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc37_37.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.d9e) [concrete = constants.%Optional.Get.specific_fn.e38]
// CHECK:STDOUT:   %bound_method.loc37_37.6: <bound method> = bound_method %.loc37_37.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc37_37.12: ref %OverloadValueType = temporary_storage
// CHECK:STDOUT:   %.loc37_37.13: %Optional.f18 = acquire_value %.loc37_37.6
// CHECK:STDOUT:   %Optional.Get.call: init %OverloadValueType to %.loc37_37.12 = call %bound_method.loc37_37.6(%.loc37_37.13)
// CHECK:STDOUT:   %.loc37_37.14: ref %OverloadValueType = temporary %.loc37_37.12, %Optional.Get.call
// CHECK:STDOUT:   %.loc37_37.15: %OverloadValueType = acquire_value %.loc37_37.14
// CHECK:STDOUT:   %.loc37_14: type = splice_block %OverloadValueType.ref [concrete = constants.%OverloadValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc37: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %OverloadValueType.ref: type = name_ref OverloadValueType, imports.%OverloadValueType.decl [concrete = constants.%OverloadValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %_: %OverloadValueType = wrapper_binding _, %.loc37_37.15
// CHECK:STDOUT:   %Destroy.facet.loc37_37.1: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839) [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:   %.loc37_37.16: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc37_37.1 [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.2: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%custom_witness.5760f4.1, constants.%DestroyImpl.impl_witness.839) [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:   %.loc37_37.17: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc37_37.2 [concrete = constants.%Destroy.facet.49b]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc37_37.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc37_37.14)
// CHECK:STDOUT:   %Destroy.facet.loc37_37.3: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %.loc37_37.18: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc37_37.3 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.4: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %.loc37_37.19: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc37_37.4 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc37_37.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc37_37.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc37_37.5: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %.loc37_37.20: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc37_37.5 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.6: %Destroy.type = facet_value constants.%Optional.f18, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.b49) [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   %.loc37_37.21: %Destroy.type = converted constants.%Optional.f18, %Destroy.facet.loc37_37.6 [concrete = constants.%Destroy.facet.352]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc37_37.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc37_37.6)
// CHECK:STDOUT:   %Destroy.facet.loc37_37.7: %Destroy.type = facet_value constants.%tuple.type.9ef, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.5b5]
// CHECK:STDOUT:   %.loc37_37.22: %Destroy.type = converted constants.%tuple.type.9ef, %Destroy.facet.loc37_37.7 [concrete = constants.%Destroy.facet.5b5]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.8: %Destroy.type = facet_value constants.%tuple.type.9ef, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.5b5]
// CHECK:STDOUT:   %.loc37_37.23: %Destroy.type = converted constants.%tuple.type.9ef, %Destroy.facet.loc37_37.8 [concrete = constants.%Destroy.facet.5b5]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc37_37.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc25_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc25_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc25_83.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.407
// CHECK:STDOUT:   %r.patt.loc25_81.2 => constants.%r.patt.d37
// CHECK:STDOUT:   %r.param_patt.loc25_76.2 => constants.%r.param_patt.8fe
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.ae2) {
// CHECK:STDOUT:   %R.patt.loc25_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc25_17.1 => constants.%facet_value.ae2
// CHECK:STDOUT:   %R.as_type.loc25_83.1 => constants.%Range
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.23f
// CHECK:STDOUT:   %r.patt.loc25_81.2 => constants.%r.patt.b9f
// CHECK:STDOUT:   %r.param_patt.loc25_76.2 => constants.%r.param_patt.466
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc25 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.212
// CHECK:STDOUT:   %Iterate.facet.loc27_37.5 => constants.%Iterate.facet.5b4
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.51e
// CHECK:STDOUT:   %.loc27_37.24 => constants.%.534
// CHECK:STDOUT:   %impl.elem2.loc27_37.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.dad
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.5b5
// CHECK:STDOUT:   %as_type => constants.%tuple.type.9ef
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.e35
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.cc1
// CHECK:STDOUT:   %.loc27_37.25 => constants.%.2fd
// CHECK:STDOUT:   %impl.elem3.loc27_37.2 => constants.%T.as_type.as.Iterate.impl.Next.5c1
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- adl_return_same_types.carbon = $adl_return_same_types
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc20_53.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.84c: %SubobjectDestroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.18c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.84c) [concrete]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.type.513: type = fn_type @Float.as.Copy.impl.Op, @Float.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.270: %Float.as.Copy.impl.Op.type.513 = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.00c: <witness> = impl_witness imports.%Copy.impl_witness_table.721, @Float.as.Copy.impl(%int_64) [concrete]
// CHECK:STDOUT:   %facet_value.ec5: %facet_type.130 = facet_value %f64.761, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c, %Copy.impl_witness.00c) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.872: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.ec5> [concrete]
// CHECK:STDOUT:   %pattern_type.da2: type = pattern_type %Iterate_where.type.872 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.da2 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.872 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.c4e: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.31f: %pattern_type.c4e = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.5c1: %pattern_type.c4e = wrapper_binding_pattern r, %r.param_patt.31f [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.667 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.a2b: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.7b8: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.a2b) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.f71: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.fb0: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %.04a: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.f71, %Iterate.facet.7b8 [symbolic]
// CHECK:STDOUT:   %impl.elem2.b9d: %.04a = impl_witness_access %Iterate.lookup_impl_witness.a2b, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.194: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.a2b, element1 [symbolic]
// CHECK:STDOUT:   %as_type.6aa: type = facet_access_type %impl.elem1.194 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.bab: <specific function> = specific_impl_function %impl.elem2.b9d, @Iterate.WithSelf.NewCursor(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %.d26: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.fb0, %Iterate.facet.7b8 [symbolic]
// CHECK:STDOUT:   %impl.elem3.526: %.d26 = impl_witness_access %Iterate.lookup_impl_witness.a2b, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.7e0: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.ec5) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.10a: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.ec5) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.9d9: %OptionalStorage.type = facet_value %f64.761, (%OptionalStorage.impl_witness.10a) [concrete]
// CHECK:STDOUT:   %Optional.8e5: type = class_type @Optional, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.6d2: <specific function> = specific_impl_function %impl.elem3.526, @Iterate.WithSelf.Next(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.2cc: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.6fc: %Optional.HasValue.type.2cc = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.9cc: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.Get.a06: %Optional.Get.type.9cc = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.4f0: %Destroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.98a: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.4f0) [concrete]
// CHECK:STDOUT:   %.ecc: type = maybe_unformed_type %f64.761 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.903: type = struct_type {.value: %MaybeUnformed.98a, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.1e0: <specific function> = specific_function %Optional.HasValue.6fc, @Optional.HasValue(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.99d: <specific function> = specific_function %Optional.Get.a06, @Optional.Get(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.008: type = facet_type <@AddAssignWith, @AddAssignWith(%f64.761)> [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.455: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.2f9: %Float.as.AddAssignWith.impl.Op.type.455 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.60a: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet: %AddAssignWith.type.008 = facet_value %f64.761, (%AddAssignWith.impl_witness.60a) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.999: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%f64.761, %AddAssignWith.facet) [concrete]
// CHECK:STDOUT:   %.fbe: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.999, %AddAssignWith.facet [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.a4a: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.99d: %Float.as.AddAssignWith.impl.Op.type.a4a = struct_value () [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Float.as.AddAssignWith.impl.Op.99d, @Float.as.AddAssignWith.impl.Op(%int_64) [concrete]
// CHECK:STDOUT:   %ConstRange: type = class_type @ConstRange [concrete]
// CHECK:STDOUT:   %pattern_type.025: type = pattern_type %ConstRange [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %Iterator: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Begin.type: type = fn_type @Begin [concrete]
// CHECK:STDOUT:   %Begin: %Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %End.type: type = fn_type @End [concrete]
// CHECK:STDOUT:   %End: %End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5d5: <witness> = custom_witness (%Iterator, %Iterator, %Begin, %End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.ac7e09.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.583fda.1: %Iterator.Op.type.ac7e09.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1fc: <witness> = custom_witness (%Iterator.Op.583fda.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.d6b: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.1fc) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d11: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.d6b) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.ac7e09.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.583fda.2: %Iterator.Op.type.ac7e09.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f6f: <witness> = custom_witness (%f64.761, %Iterator.Op.583fda.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.ac7e09.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.583fda.3: %Iterator.Op.type.ac7e09.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.393: <witness> = custom_witness (%Iterator.Op.583fda.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.eb7: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Iterator) [concrete]
// CHECK:STDOUT:   %facet_value.ea0: %CppRange_where.type.529 = facet_value %ConstRange, (%custom_witness.1fc, %DestroyImpl.impl_witness.d11, %custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c, %Copy.impl_witness.00c, %custom_witness.1fc, %DestroyImpl.impl_witness.d11, %custom_witness.f6f, %custom_witness.393, %custom_witness.eb7, %custom_witness.5d5) [concrete]
// CHECK:STDOUT:   %tuple.type.005: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.1f9: %SubobjectDestroy.type = facet_value %tuple.type.005, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.fc7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.1f9) [concrete]
// CHECK:STDOUT:   %Destroy.facet.cc6: %Destroy.type = facet_value %tuple.type.005, (%custom_witness.b80ef6.10, %DestroyImpl.impl_witness.fc7) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.06a: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.ea0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.5b1: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.ea0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9df: %T.as_type.as.Iterate.impl.NewCursor.type.5b1 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.318: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.ea0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.dce: %T.as_type.as.Iterate.impl.Next.type.318 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.379: %Iterate_where.type.872 = facet_value %ConstRange, (%Iterate.impl_witness.06a) [concrete]
// CHECK:STDOUT:   %r.param_patt.a73: %pattern_type.025 = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.0b5: %pattern_type.025 = wrapper_binding_pattern r, %r.param_patt.a73 [concrete]
// CHECK:STDOUT:   %Iterate.facet.111: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.06a) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.a3b: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.111) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.e60: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.111) [concrete]
// CHECK:STDOUT:   %.381: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.a3b, %Iterate.facet.111 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.9df, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.ea0) [concrete]
// CHECK:STDOUT:   %.459: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.e60, %Iterate.facet.111 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.dce, @T.as_type.as.Iterate.impl.Next(%facet_value.ea0) [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %tuple.type.005 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c4: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c4, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef1: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef1), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84cb: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84cb), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.c56: @Float.as.Copy.impl.%Float.as.Copy.impl.Op.type (%Float.as.Copy.impl.Op.type.513) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.Copy.impl.%Float.as.Copy.impl.Op (constants.%Float.as.Copy.impl.Op.270)]
// CHECK:STDOUT:   %Copy.impl_witness_table.721 = impl_witness_table (%Core.import_ref.c56), @Float.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.3ac: @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op.type (%Float.as.AddAssignWith.impl.Op.type.455) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op (constants.%Float.as.AddAssignWith.impl.Op.2f9)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.3ac), @Float.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc20_17.2: %Iterate_where.type.872) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc20_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.a2b)]
// CHECK:STDOUT:   %Iterate.facet.loc24_19.5: %Iterate.type = facet_value %R.as_type.loc20_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc24_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.f71)]
// CHECK:STDOUT:   %.loc24_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc24_19.5 [symbolic = %.loc24_19.17 (constants.%.04a)]
// CHECK:STDOUT:   %impl.elem2.loc24_19.2: @TestIterate.%.loc24_19.17 (%.04a) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc24_19.2 (constants.%impl.elem2.b9d)]
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.3: <specific function> = specific_impl_function %impl.elem2.loc24_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc24_19.5) [symbolic = %specific_impl_fn.loc24_19.3 (constants.%specific_impl_fn.bab)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc24_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.fb0)]
// CHECK:STDOUT:   %.loc24_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc24_19.5 [symbolic = %.loc24_19.18 (constants.%.d26)]
// CHECK:STDOUT:   %impl.elem3.loc24_19.2: @TestIterate.%.loc24_19.18 (%.d26) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc24_19.2 (constants.%impl.elem3.526)]
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.4: <specific function> = specific_impl_function %impl.elem3.loc24_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc24_19.5) [symbolic = %specific_impl_fn.loc24_19.4 (constants.%specific_impl_fn.6d2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc20_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc20_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc24_19.1: @TestIterate.%.loc24_19.17 (%.04a) = impl_witness_access constants.%Iterate.lookup_impl_witness.a2b, element2 [symbolic = %impl.elem2.loc24_19.2 (constants.%impl.elem2.b9d)]
// CHECK:STDOUT:     %bound_method.loc24_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc24_19.1
// CHECK:STDOUT:     %Iterate.facet.loc24_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc24_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.1 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %Iterate.facet.loc24_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc24_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.2 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %specific_impl_fn.loc24_19.1: <specific function> = specific_impl_function %impl.elem2.loc24_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.7b8) [symbolic = %specific_impl_fn.loc24_19.3 (constants.%specific_impl_fn.bab)]
// CHECK:STDOUT:     %bound_method.loc24_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc24_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.6aa) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.6aa) to %var = call %bound_method.loc24_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc24_19.1: @TestIterate.%.loc24_19.18 (%.d26) = impl_witness_access constants.%Iterate.lookup_impl_witness.a2b, element3 [symbolic = %impl.elem3.loc24_19.2 (constants.%impl.elem3.526)]
// CHECK:STDOUT:     %bound_method.loc24_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc24_19.1
// CHECK:STDOUT:     %Iterate.facet.loc24_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc24_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.3 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %Iterate.facet.loc24_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc24_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.4 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc24_19.5: %Destroy.type = converted constants.%as_type.6aa, constants.%impl.elem1.194 [symbolic = %impl.elem1 (constants.%impl.elem1.194)]
// CHECK:STDOUT:     %.loc24_19.6: %Destroy.type = converted constants.%as_type.6aa, constants.%impl.elem1.194 [symbolic = %impl.elem1 (constants.%impl.elem1.194)]
// CHECK:STDOUT:     %specific_impl_fn.loc24_19.2: <specific function> = specific_impl_function %impl.elem3.loc24_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.7b8) [symbolic = %specific_impl_fn.loc24_19.4 (constants.%specific_impl_fn.6d2)]
// CHECK:STDOUT:     %bound_method.loc24_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc24_19.2
// CHECK:STDOUT:     %.loc24_19.7: ref %Optional.8e5 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.8e5 to %.loc24_19.7 = call %bound_method.loc24_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc24_19.8: ref %Optional.8e5 = temporary %.loc24_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc24_19.9: %Optional.HasValue.type.2cc = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.2cc = name_ref HasValue, %.loc24_19.9 [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc24_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.specific_fn.1e0]
// CHECK:STDOUT:     %bound_method.loc24_19.5: <bound method> = bound_method %.loc24_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc24_19.10: %Optional.8e5 = acquire_value %.loc24_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc24_19.5(%.loc24_19.10)
// CHECK:STDOUT:     %.loc24_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc24_19.12: bool = converted %Optional.HasValue.call, %.loc24_19.11
// CHECK:STDOUT:     if %.loc24_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc24_19.13: %Optional.Get.type.9cc = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.9cc = name_ref Get, %.loc24_19.13 [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc24_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.specific_fn.99d]
// CHECK:STDOUT:     %bound_method.loc24_19.6: <bound method> = bound_method %.loc24_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc24_19.14: %Optional.8e5 = acquire_value %.loc24_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %f64.761 = call %bound_method.loc24_19.6(%.loc24_19.14)
// CHECK:STDOUT:     %.loc24_19.15: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc24_19.16: %f64.761 = converted %Optional.Get.call, %.loc24_19.15
// CHECK:STDOUT:     %f64.loc24: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:     %i: %f64.761 = wrapper_binding i, %.loc24_19.16
// CHECK:STDOUT:     %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc25: %.fbe = impl_witness_access constants.%AddAssignWith.impl_witness.60a, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.99d]
// CHECK:STDOUT:     %bound_method.loc25_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc25
// CHECK:STDOUT:     %specific_fn.loc25: <specific function> = specific_function %impl.elem0.loc25, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:     %bound_method.loc25_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc25
// CHECK:STDOUT:     %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc25_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.1(%self.param: ref %.ecc) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.2(%self.param: ref %MaybeUnformed.98a) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.4(%self.param: ref %struct_type.value.has_value.903) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.5(%self.param: ref %DefaultOptionalStorage.7e0) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.6(%self.param: ref %Optional.8e5) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%c.param: %ConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %ConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2: %.381 = impl_witness_access constants.%Iterate.impl_witness.06a, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.9df]
// CHECK:STDOUT:   %bound_method.loc38_19.1: <bound method> = bound_method %c.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc38_19.1: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %.loc38_19.1: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc38_19.1 [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %facet_value.loc38_19.2: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %.loc38_19.2: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc38_19.2 [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %specific_fn.loc38_19.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.ea0) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc38_19.2: <bound method> = bound_method %c.ref, %specific_fn.loc38_19.1
// CHECK:STDOUT:   %var: ref %tuple.type.005 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.005 to %var = call %bound_method.loc38_19.2(%c.ref)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.459 = impl_witness_access constants.%Iterate.impl_witness.06a, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.dce]
// CHECK:STDOUT:   %bound_method.loc38_19.3: <bound method> = bound_method %c.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc38_19.3: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %.loc38_19.3: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc38_19.3 [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %facet_value.loc38_19.4: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.d11, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %.loc38_19.4: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc38_19.4 [concrete = constants.%facet_value.ea0]
// CHECK:STDOUT:   %specific_fn.loc38_19.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.ea0) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc38_19.4: <bound method> = bound_method %c.ref, %specific_fn.loc38_19.2
// CHECK:STDOUT:   %.loc38_19.5: ref %Optional.8e5 = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.8e5 to %.loc38_19.5 = call %bound_method.loc38_19.4(%c.ref, %var)
// CHECK:STDOUT:   %.loc38_19.6: ref %Optional.8e5 = temporary %.loc38_19.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc38_19.7: %Optional.HasValue.type.2cc = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.2cc = name_ref HasValue, %.loc38_19.7 [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc38_19.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.specific_fn.1e0]
// CHECK:STDOUT:   %bound_method.loc38_19.5: <bound method> = bound_method %.loc38_19.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc38_19.8: %Optional.8e5 = acquire_value %.loc38_19.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc38_19.5(%.loc38_19.8)
// CHECK:STDOUT:   %.loc38_19.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc38_19.10: bool = converted %Optional.HasValue.call, %.loc38_19.9
// CHECK:STDOUT:   if %.loc38_19.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc38_19.11: %Optional.Get.type.9cc = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.9cc = name_ref Get, %.loc38_19.11 [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc38_19.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.specific_fn.99d]
// CHECK:STDOUT:   %bound_method.loc38_19.6: <bound method> = bound_method %.loc38_19.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc38_19.12: %Optional.8e5 = acquire_value %.loc38_19.6
// CHECK:STDOUT:   %Optional.Get.call: init %f64.761 = call %bound_method.loc38_19.6(%.loc38_19.12)
// CHECK:STDOUT:   %.loc38_19.13: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:   %.loc38_19.14: %f64.761 = converted %Optional.Get.call, %.loc38_19.13
// CHECK:STDOUT:   %f64.loc38: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %i: %f64.761 = wrapper_binding i, %.loc38_19.14
// CHECK:STDOUT:   %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:   %impl.elem0.loc39: %.fbe = impl_witness_access constants.%AddAssignWith.impl_witness.60a, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.99d]
// CHECK:STDOUT:   %bound_method.loc39_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc39
// CHECK:STDOUT:   %specific_fn.loc39: <specific function> = specific_function %impl.elem0.loc39, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc39_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc39
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc39_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc38_19.1: %Destroy.type = facet_value constants.%tuple.type.005, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.fc7) [concrete = constants.%Destroy.facet.cc6]
// CHECK:STDOUT:   %.loc38_19.15: %Destroy.type = converted constants.%tuple.type.005, %Destroy.facet.loc38_19.1 [concrete = constants.%Destroy.facet.cc6]
// CHECK:STDOUT:   %Destroy.facet.loc38_19.2: %Destroy.type = facet_value constants.%tuple.type.005, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.fc7) [concrete = constants.%Destroy.facet.cc6]
// CHECK:STDOUT:   %.loc38_19.16: %Destroy.type = converted constants.%tuple.type.005, %Destroy.facet.loc38_19.2 [concrete = constants.%Destroy.facet.cc6]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc20_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc20_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc20_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c4e
// CHECK:STDOUT:   %r.param_patt.loc20_59.2 => constants.%r.param_patt.31f
// CHECK:STDOUT:   %r.patt.loc20_59.2 => constants.%r.patt.5c1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.379) {
// CHECK:STDOUT:   %R.patt.loc20_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc20_17.1 => constants.%facet_value.379
// CHECK:STDOUT:   %R.as_type.loc20_61.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.025
// CHECK:STDOUT:   %r.param_patt.loc20_59.2 => constants.%r.param_patt.a73
// CHECK:STDOUT:   %r.patt.loc20_59.2 => constants.%r.patt.0b5
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc20 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.06a
// CHECK:STDOUT:   %Iterate.facet.loc24_19.5 => constants.%Iterate.facet.111
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.a3b
// CHECK:STDOUT:   %.loc24_19.17 => constants.%.381
// CHECK:STDOUT:   %impl.elem2.loc24_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.9df
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.cc6
// CHECK:STDOUT:   %as_type => constants.%tuple.type.005
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.320
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.e60
// CHECK:STDOUT:   %.loc24_19.18 => constants.%.459
// CHECK:STDOUT:   %impl.elem3.loc24_19.2 => constants.%T.as_type.as.Iterate.impl.Next.dce
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_adl_returns_same_types_mutable.carbon = $fail_todo_adl_returns_same_types_mutable
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc64_53.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.84c: %SubobjectDestroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.18c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.84c) [concrete]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.type.513: type = fn_type @Float.as.Copy.impl.Op, @Float.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.270: %Float.as.Copy.impl.Op.type.513 = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.00c: <witness> = impl_witness imports.%Copy.impl_witness_table.721, @Float.as.Copy.impl(%int_64) [concrete]
// CHECK:STDOUT:   %facet_value.ec5: %facet_type.130 = facet_value %f64.761, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c, %Copy.impl_witness.00c) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.872: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.ec5> [concrete]
// CHECK:STDOUT:   %pattern_type.da2: type = pattern_type %Iterate_where.type.872 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.da2 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.872 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.c4e: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.31f: %pattern_type.c4e = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.5c1: %pattern_type.c4e = wrapper_binding_pattern r, %r.param_patt.31f [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.667 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.a2b: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.7b8: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.a2b) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.f71: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.fb0: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %.04a: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.f71, %Iterate.facet.7b8 [symbolic]
// CHECK:STDOUT:   %impl.elem2.b9d: %.04a = impl_witness_access %Iterate.lookup_impl_witness.a2b, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.194: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.a2b, element1 [symbolic]
// CHECK:STDOUT:   %as_type.6aa: type = facet_access_type %impl.elem1.194 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.bab: <specific function> = specific_impl_function %impl.elem2.b9d, @Iterate.WithSelf.NewCursor(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %.d26: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.fb0, %Iterate.facet.7b8 [symbolic]
// CHECK:STDOUT:   %impl.elem3.526: %.d26 = impl_witness_access %Iterate.lookup_impl_witness.a2b, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.7e0: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.ec5) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.10a: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.ec5) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.9d9: %OptionalStorage.type = facet_value %f64.761, (%OptionalStorage.impl_witness.10a) [concrete]
// CHECK:STDOUT:   %Optional.8e5: type = class_type @Optional, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.6d2: <specific function> = specific_impl_function %impl.elem3.526, @Iterate.WithSelf.Next(%Iterate.facet.7b8) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.2cc: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.6fc: %Optional.HasValue.type.2cc = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.9cc: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.Get.a06: %Optional.Get.type.9cc = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.4f0: %Destroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.98a: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.4f0) [concrete]
// CHECK:STDOUT:   %.ecc: type = maybe_unformed_type %f64.761 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.903: type = struct_type {.value: %MaybeUnformed.98a, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.1e0: <specific function> = specific_function %Optional.HasValue.6fc, @Optional.HasValue(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.99d: <specific function> = specific_function %Optional.Get.a06, @Optional.Get(%OptionalStorage.facet.9d9) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.008: type = facet_type <@AddAssignWith, @AddAssignWith(%f64.761)> [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.455: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.2f9: %Float.as.AddAssignWith.impl.Op.type.455 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.60a: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet: %AddAssignWith.type.008 = facet_value %f64.761, (%AddAssignWith.impl_witness.60a) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.999: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%f64.761, %AddAssignWith.facet) [concrete]
// CHECK:STDOUT:   %.fbe: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.999, %AddAssignWith.facet [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.a4a: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.99d: %Float.as.AddAssignWith.impl.Op.type.a4a = struct_value () [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Float.as.AddAssignWith.impl.Op.99d, @Float.as.AddAssignWith.impl.Op(%int_64) [concrete]
// CHECK:STDOUT:   %MutableRange: type = class_type @MutableRange [concrete]
// CHECK:STDOUT:   %pattern_type.992: type = pattern_type %MutableRange [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %Iterator: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Begin.type: type = fn_type @Begin [concrete]
// CHECK:STDOUT:   %Begin: %Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %End.type: type = fn_type @End [concrete]
// CHECK:STDOUT:   %End: %End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.902: <witness> = custom_witness (%Iterator, %Iterator, %Begin, %End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b9731e.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.ac6aad.1: %Iterator.Op.type.b9731e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f01: <witness> = custom_witness (%Iterator.Op.ac6aad.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a5a: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.f01) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.df7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.a5a) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b9731e.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.ac6aad.2: %Iterator.Op.type.b9731e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.0a8: <witness> = custom_witness (%f64.761, %Iterator.Op.ac6aad.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b9731e.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.ac6aad.3: %Iterator.Op.type.b9731e.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.491: <witness> = custom_witness (%Iterator.Op.ac6aad.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.068: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Iterator) [concrete]
// CHECK:STDOUT:   %facet_value.d6f: %CppRange_where.type.529 = facet_value %MutableRange, (%custom_witness.f01, %DestroyImpl.impl_witness.df7, %custom_witness.b80ef6.3, %DestroyImpl.impl_witness.18c, %Copy.impl_witness.00c, %custom_witness.f01, %DestroyImpl.impl_witness.df7, %custom_witness.0a8, %custom_witness.491, %custom_witness.068, %custom_witness.902) [concrete]
// CHECK:STDOUT:   %tuple.type.dd0: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b10: %SubobjectDestroy.type = facet_value %tuple.type.dd0, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d36: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b10) [concrete]
// CHECK:STDOUT:   %Destroy.facet.d83: %Destroy.type = facet_value %tuple.type.dd0, (%custom_witness.b80ef6.10, %DestroyImpl.impl_witness.d36) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.a6a: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.d6f) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.174: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.d6f) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.36e: %T.as_type.as.Iterate.impl.NewCursor.type.174 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.a66: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.d6f) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.150: %T.as_type.as.Iterate.impl.Next.type.a66 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.f3c: %Iterate_where.type.872 = facet_value %MutableRange, (%Iterate.impl_witness.a6a) [concrete]
// CHECK:STDOUT:   %r.param_patt.aeb: %pattern_type.992 = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.892: %pattern_type.992 = wrapper_binding_pattern r, %r.param_patt.aeb [concrete]
// CHECK:STDOUT:   %Iterate.facet.53b: %Iterate.type = facet_value %MutableRange, (%Iterate.impl_witness.a6a) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.01e: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.53b) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.35c: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.53b) [concrete]
// CHECK:STDOUT:   %.885: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.01e, %Iterate.facet.53b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.36e, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.d6f) [concrete]
// CHECK:STDOUT:   %.ffc: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.35c, %Iterate.facet.53b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.150, @T.as_type.as.Iterate.impl.Next(%facet_value.d6f) [concrete]
// CHECK:STDOUT:   %complete_type.843: <witness> = complete_type_witness %tuple.type.dd0 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c4: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c4, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef1: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef1), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84cb: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84cb), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.c56: @Float.as.Copy.impl.%Float.as.Copy.impl.Op.type (%Float.as.Copy.impl.Op.type.513) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.Copy.impl.%Float.as.Copy.impl.Op (constants.%Float.as.Copy.impl.Op.270)]
// CHECK:STDOUT:   %Copy.impl_witness_table.721 = impl_witness_table (%Core.import_ref.c56), @Float.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.3ac: @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op.type (%Float.as.AddAssignWith.impl.Op.type.455) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op (constants.%Float.as.AddAssignWith.impl.Op.2f9)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.3ac), @Float.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc64_17.2: %Iterate_where.type.872) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc64_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.a2b)]
// CHECK:STDOUT:   %Iterate.facet.loc68_19.5: %Iterate.type = facet_value %R.as_type.loc64_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc68_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.f71)]
// CHECK:STDOUT:   %.loc68_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc68_19.5 [symbolic = %.loc68_19.17 (constants.%.04a)]
// CHECK:STDOUT:   %impl.elem2.loc68_19.2: @TestIterate.%.loc68_19.17 (%.04a) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc68_19.2 (constants.%impl.elem2.b9d)]
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.3: <specific function> = specific_impl_function %impl.elem2.loc68_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc68_19.5) [symbolic = %specific_impl_fn.loc68_19.3 (constants.%specific_impl_fn.bab)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc68_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.fb0)]
// CHECK:STDOUT:   %.loc68_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc68_19.5 [symbolic = %.loc68_19.18 (constants.%.d26)]
// CHECK:STDOUT:   %impl.elem3.loc68_19.2: @TestIterate.%.loc68_19.18 (%.d26) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc68_19.2 (constants.%impl.elem3.526)]
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.4: <specific function> = specific_impl_function %impl.elem3.loc68_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc68_19.5) [symbolic = %specific_impl_fn.loc68_19.4 (constants.%specific_impl_fn.6d2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc64_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc64_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc68_19.1: @TestIterate.%.loc68_19.17 (%.04a) = impl_witness_access constants.%Iterate.lookup_impl_witness.a2b, element2 [symbolic = %impl.elem2.loc68_19.2 (constants.%impl.elem2.b9d)]
// CHECK:STDOUT:     %bound_method.loc68_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc68_19.1
// CHECK:STDOUT:     %Iterate.facet.loc68_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc68_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.1 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %Iterate.facet.loc68_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc68_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.2 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %specific_impl_fn.loc68_19.1: <specific function> = specific_impl_function %impl.elem2.loc68_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.7b8) [symbolic = %specific_impl_fn.loc68_19.3 (constants.%specific_impl_fn.bab)]
// CHECK:STDOUT:     %bound_method.loc68_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc68_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.6aa) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.6aa) to %var = call %bound_method.loc68_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc68_19.1: @TestIterate.%.loc68_19.18 (%.d26) = impl_witness_access constants.%Iterate.lookup_impl_witness.a2b, element3 [symbolic = %impl.elem3.loc68_19.2 (constants.%impl.elem3.526)]
// CHECK:STDOUT:     %bound_method.loc68_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc68_19.1
// CHECK:STDOUT:     %Iterate.facet.loc68_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc68_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.3 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %Iterate.facet.loc68_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.a2b) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc68_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.4 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.7b8)]
// CHECK:STDOUT:     %.loc68_19.5: %Destroy.type = converted constants.%as_type.6aa, constants.%impl.elem1.194 [symbolic = %impl.elem1 (constants.%impl.elem1.194)]
// CHECK:STDOUT:     %.loc68_19.6: %Destroy.type = converted constants.%as_type.6aa, constants.%impl.elem1.194 [symbolic = %impl.elem1 (constants.%impl.elem1.194)]
// CHECK:STDOUT:     %specific_impl_fn.loc68_19.2: <specific function> = specific_impl_function %impl.elem3.loc68_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.7b8) [symbolic = %specific_impl_fn.loc68_19.4 (constants.%specific_impl_fn.6d2)]
// CHECK:STDOUT:     %bound_method.loc68_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc68_19.2
// CHECK:STDOUT:     %.loc68_19.7: ref %Optional.8e5 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.8e5 to %.loc68_19.7 = call %bound_method.loc68_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc68_19.8: ref %Optional.8e5 = temporary %.loc68_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc68_19.9: %Optional.HasValue.type.2cc = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.2cc = name_ref HasValue, %.loc68_19.9 [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc68_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.specific_fn.1e0]
// CHECK:STDOUT:     %bound_method.loc68_19.5: <bound method> = bound_method %.loc68_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc68_19.10: %Optional.8e5 = acquire_value %.loc68_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc68_19.5(%.loc68_19.10)
// CHECK:STDOUT:     %.loc68_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc68_19.12: bool = converted %Optional.HasValue.call, %.loc68_19.11
// CHECK:STDOUT:     if %.loc68_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc68_19.13: %Optional.Get.type.9cc = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.9cc = name_ref Get, %.loc68_19.13 [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc68_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.specific_fn.99d]
// CHECK:STDOUT:     %bound_method.loc68_19.6: <bound method> = bound_method %.loc68_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc68_19.14: %Optional.8e5 = acquire_value %.loc68_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %f64.761 = call %bound_method.loc68_19.6(%.loc68_19.14)
// CHECK:STDOUT:     %.loc68_19.15: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc68_19.16: %f64.761 = converted %Optional.Get.call, %.loc68_19.15
// CHECK:STDOUT:     %f64.loc68: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:     %i: %f64.761 = wrapper_binding i, %.loc68_19.16
// CHECK:STDOUT:     %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc69: %.fbe = impl_witness_access constants.%AddAssignWith.impl_witness.60a, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.99d]
// CHECK:STDOUT:     %bound_method.loc69_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc69
// CHECK:STDOUT:     %specific_fn.loc69: <specific function> = specific_function %impl.elem0.loc69, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:     %bound_method.loc69_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc69
// CHECK:STDOUT:     %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc69_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.1(%self.param: ref %.ecc) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.2(%self.param: ref %MaybeUnformed.98a) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.4(%self.param: ref %struct_type.value.has_value.903) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.5(%self.param: ref %DefaultOptionalStorage.7e0) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.6(%self.param: ref %Optional.8e5) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %MutableRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %MutableRange = name_ref m, %m
// CHECK:STDOUT:   %impl.elem2: %.885 = impl_witness_access constants.%Iterate.impl_witness.a6a, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.36e]
// CHECK:STDOUT:   %bound_method.loc82_19.1: <bound method> = bound_method %m.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc82_19.1: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %.loc82_19.1: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc82_19.1 [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %facet_value.loc82_19.2: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %.loc82_19.2: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc82_19.2 [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %specific_fn.loc82_19.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.d6f) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc82_19.2: <bound method> = bound_method %m.ref, %specific_fn.loc82_19.1
// CHECK:STDOUT:   %var: ref %tuple.type.dd0 = var_storage invalid
// CHECK:STDOUT:   %.loc82_18.1: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.dd0 to %var = call %bound_method.loc82_19.2(%.loc82_18.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.ffc = impl_witness_access constants.%Iterate.impl_witness.a6a, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.150]
// CHECK:STDOUT:   %bound_method.loc82_19.3: <bound method> = bound_method %m.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc82_19.3: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %.loc82_19.3: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc82_19.3 [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %facet_value.loc82_19.4: %CppRange_where.type.529 = facet_value constants.%MutableRange, (constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.18c, constants.%Copy.impl_witness.00c, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.df7, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %.loc82_19.4: %CppRange_where.type.529 = converted constants.%MutableRange, %facet_value.loc82_19.4 [concrete = constants.%facet_value.d6f]
// CHECK:STDOUT:   %specific_fn.loc82_19.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.d6f) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc82_19.4: <bound method> = bound_method %m.ref, %specific_fn.loc82_19.2
// CHECK:STDOUT:   %.loc82_19.5: ref %Optional.8e5 = temporary_storage
// CHECK:STDOUT:   %.loc82_18.2: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.8e5 to %.loc82_19.5 = call %bound_method.loc82_19.4(%.loc82_18.2, %var)
// CHECK:STDOUT:   %.loc82_19.6: ref %Optional.8e5 = temporary %.loc82_19.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc82_19.7: %Optional.HasValue.type.2cc = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.2cc = name_ref HasValue, %.loc82_19.7 [concrete = constants.%Optional.HasValue.6fc]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc82_19.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.HasValue.specific_fn.1e0]
// CHECK:STDOUT:   %bound_method.loc82_19.5: <bound method> = bound_method %.loc82_19.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc82_19.8: %Optional.8e5 = acquire_value %.loc82_19.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc82_19.5(%.loc82_19.8)
// CHECK:STDOUT:   %.loc82_19.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc82_19.10: bool = converted %Optional.HasValue.call, %.loc82_19.9
// CHECK:STDOUT:   if %.loc82_19.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc82_19.11: %Optional.Get.type.9cc = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.9cc = name_ref Get, %.loc82_19.11 [concrete = constants.%Optional.Get.a06]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc82_19.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.9d9) [concrete = constants.%Optional.Get.specific_fn.99d]
// CHECK:STDOUT:   %bound_method.loc82_19.6: <bound method> = bound_method %.loc82_19.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc82_19.12: %Optional.8e5 = acquire_value %.loc82_19.6
// CHECK:STDOUT:   %Optional.Get.call: init %f64.761 = call %bound_method.loc82_19.6(%.loc82_19.12)
// CHECK:STDOUT:   %.loc82_19.13: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:   %.loc82_19.14: %f64.761 = converted %Optional.Get.call, %.loc82_19.13
// CHECK:STDOUT:   %f64.loc82: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %i: %f64.761 = wrapper_binding i, %.loc82_19.14
// CHECK:STDOUT:   %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:   %impl.elem0.loc83: %.fbe = impl_witness_access constants.%AddAssignWith.impl_witness.60a, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.99d]
// CHECK:STDOUT:   %bound_method.loc83_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc83
// CHECK:STDOUT:   %specific_fn.loc83: <specific function> = specific_function %impl.elem0.loc83, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc83_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc83
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc83_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc82_19.1: %Destroy.type = facet_value constants.%tuple.type.dd0, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.d36) [concrete = constants.%Destroy.facet.d83]
// CHECK:STDOUT:   %.loc82_19.15: %Destroy.type = converted constants.%tuple.type.dd0, %Destroy.facet.loc82_19.1 [concrete = constants.%Destroy.facet.d83]
// CHECK:STDOUT:   %Destroy.facet.loc82_19.2: %Destroy.type = facet_value constants.%tuple.type.dd0, (constants.%custom_witness.b80ef6.10, constants.%DestroyImpl.impl_witness.d36) [concrete = constants.%Destroy.facet.d83]
// CHECK:STDOUT:   %.loc82_19.16: %Destroy.type = converted constants.%tuple.type.dd0, %Destroy.facet.loc82_19.2 [concrete = constants.%Destroy.facet.d83]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc64_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc64_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc64_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c4e
// CHECK:STDOUT:   %r.param_patt.loc64_59.2 => constants.%r.param_patt.31f
// CHECK:STDOUT:   %r.patt.loc64_59.2 => constants.%r.patt.5c1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.f3c) {
// CHECK:STDOUT:   %R.patt.loc64_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc64_17.1 => constants.%facet_value.f3c
// CHECK:STDOUT:   %R.as_type.loc64_61.1 => constants.%MutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.992
// CHECK:STDOUT:   %r.param_patt.loc64_59.2 => constants.%r.param_patt.aeb
// CHECK:STDOUT:   %r.patt.loc64_59.2 => constants.%r.patt.892
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc64 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.a6a
// CHECK:STDOUT:   %Iterate.facet.loc68_19.5 => constants.%Iterate.facet.53b
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.01e
// CHECK:STDOUT:   %.loc68_19.17 => constants.%.885
// CHECK:STDOUT:   %impl.elem2.loc68_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.36e
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.d83
// CHECK:STDOUT:   %as_type => constants.%tuple.type.dd0
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.843
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.35c
// CHECK:STDOUT:   %.loc68_19.18 => constants.%.ffc
// CHECK:STDOUT:   %impl.elem3.loc68_19.2 => constants.%T.as_type.as.Iterate.impl.Next.150
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- adl_returns_different_types.carbon = $adl_returns_different_types
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e84: type = facet_access_type %T.ee8 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.7e9: <witness> = lookup_impl_witness %T.ee8, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d74: <witness> = lookup_impl_witness %T.ee8, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.29d: %Destroy.type = facet_value %T.as_type.e84, (%SubobjectDestroy.lookup_impl_witness.7e9, %DestroyImpl.lookup_impl_witness.d74) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.d19: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.29d) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6b8: type = unbound_element_type %DefaultOptionalStorage.0b9, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0fb: type = unbound_element_type %DefaultOptionalStorage.0b9, %MaybeUnformed.d19 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.c43: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.4c0699.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4ec7f2.1: %ValueType.Op.type.4c0699.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.0a1: <witness> = custom_witness (%ValueType.Op.4ec7f2.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.fd5: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.0a1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.39c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.fd5) [concrete]
// CHECK:STDOUT:   %const.dd6: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.69c: type = ptr_type %const.dd6 [concrete]
// CHECK:STDOUT:   %ptr.233: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.4c0699.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4ec7f2.2: %ValueType.Op.type.4c0699.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.202: <witness> = custom_witness (%ValueType.Op.4ec7f2.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.5cd: %facet_type.130 = facet_value %ValueType, (%custom_witness.0a1, %DestroyImpl.impl_witness.39c, %custom_witness.202) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.f23: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.5cd> [concrete]
// CHECK:STDOUT:   %pattern_type.6ed: type = pattern_type %Iterate_where.type.f23 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.6ed = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.f23 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.525: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.ecd: %pattern_type.525 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.538: %pattern_type.525 = wrapper_binding_pattern r, %r.param_patt.ecd [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.c43 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.e24: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.684: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.e24) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.e1a: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.684) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.9d1: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.684) [symbolic]
// CHECK:STDOUT:   %.c7b: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.e1a, %Iterate.facet.684 [symbolic]
// CHECK:STDOUT:   %impl.elem2.26b: %.c7b = impl_witness_access %Iterate.lookup_impl_witness.e24, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.857: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.e24, element1 [symbolic]
// CHECK:STDOUT:   %as_type.34d: type = facet_access_type %impl.elem1.857 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.15c: <specific function> = specific_impl_function %impl.elem2.26b, @Iterate.WithSelf.NewCursor(%Iterate.facet.684) [symbolic]
// CHECK:STDOUT:   %.159: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.9d1, %Iterate.facet.684 [symbolic]
// CHECK:STDOUT:   %impl.elem3.4a4: %.159 = impl_witness_access %Iterate.lookup_impl_witness.e24, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.411: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.5cd) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.7fd: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.5cd) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.769: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.7fd) [concrete]
// CHECK:STDOUT:   %Optional.d96: type = class_type @Optional, @Optional(%OptionalStorage.facet.769) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.322: <specific function> = specific_impl_function %impl.elem3.4a4, @Iterate.WithSelf.Next(%Iterate.facet.684) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.3b8: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.769) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.a8f: %Optional.HasValue.type.3b8 = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.37c: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.769) [concrete]
// CHECK:STDOUT:   %Optional.Get.67e: %Optional.Get.type.37c = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.93c: %Destroy.type = facet_value %ValueType, (%custom_witness.0a1, %DestroyImpl.impl_witness.39c) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.032: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.93c) [concrete]
// CHECK:STDOUT:   %.be1: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5fb: type = unbound_element_type %DefaultOptionalStorage.411, %MaybeUnformed.032 [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e48: type = unbound_element_type %DefaultOptionalStorage.411, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.9b9: type = struct_type {.value: %MaybeUnformed.032, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.515: <specific function> = specific_function %Optional.HasValue.a8f, @Optional.HasValue(%OptionalStorage.facet.769) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.403: <specific function> = specific_function %Optional.Get.67e, @Optional.Get(%OptionalStorage.facet.769) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc31_37.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.86d: %SubobjectDestroy.type = facet_value %MaybeUnformed.032, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.bd8: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.86d) [concrete]
// CHECK:STDOUT:   %Destroy.facet.deb: %Destroy.type = facet_value %MaybeUnformed.032, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.bd8) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc31_37.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.ab6: %SubobjectDestroy.type = facet_value %Optional.d96, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d34: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.ab6) [concrete]
// CHECK:STDOUT:   %Destroy.facet.4e9: %Destroy.type = facet_value %Optional.d96, (%custom_witness.b80ef6.7, %DestroyImpl.impl_witness.d34) [concrete]
// CHECK:STDOUT:   %ConstRange: type = class_type @ConstRange [concrete]
// CHECK:STDOUT:   %pattern_type.c1d: type = pattern_type %ConstRange [concrete]
// CHECK:STDOUT:   %Iterator: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Sentinel: type = class_type @Sentinel.1 [concrete]
// CHECK:STDOUT:   %Begin.type: type = fn_type @Begin [concrete]
// CHECK:STDOUT:   %Begin: %Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %End.type: type = fn_type @End [concrete]
// CHECK:STDOUT:   %End: %End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.116: <witness> = custom_witness (%Iterator, %Sentinel, %Begin, %End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Sentinel.Op.type: type = fn_type @Sentinel.Op [concrete]
// CHECK:STDOUT:   %Sentinel.Op: %Sentinel.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.612b50.1: <witness> = custom_witness (%Sentinel.Op), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.bbc: %SubobjectDestroy.type = facet_value %Sentinel, (%custom_witness.612b50.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.535: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.bbc) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.1: %Iterator.Op.type.3f6dc2.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5be: <witness> = custom_witness (%ValueType, %Iterator.Op.240e50.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.2: %Iterator.Op.type.3f6dc2.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.612b50.2: <witness> = custom_witness (%Iterator.Op.240e50.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.6b6: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.612b50.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.45b: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.6b6) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.3: %Iterator.Op.type.3f6dc2.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c31: <witness> = custom_witness (%Iterator.Op.240e50.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.bf4: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Sentinel) [concrete]
// CHECK:STDOUT:   %facet_value.493: %CppRange_where.type.529 = facet_value %ConstRange, (%custom_witness.612b50.1, %DestroyImpl.impl_witness.535, %custom_witness.0a1, %DestroyImpl.impl_witness.39c, %custom_witness.202, %custom_witness.612b50.2, %DestroyImpl.impl_witness.45b, %custom_witness.5be, %custom_witness.c31, %custom_witness.bf4, %custom_witness.116) [concrete]
// CHECK:STDOUT:   %tuple.type.7a6: type = tuple_type (%Iterator, %Sentinel) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.388: %SubobjectDestroy.type = facet_value %tuple.type.7a6, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b4a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.388) [concrete]
// CHECK:STDOUT:   %Destroy.facet.32f: %Destroy.type = facet_value %tuple.type.7a6, (%custom_witness.b80ef6.8, %DestroyImpl.impl_witness.b4a) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.1d8: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.493) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.65f: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.493) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.661: %T.as_type.as.Iterate.impl.NewCursor.type.65f = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.837: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.493) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.d1b: %T.as_type.as.Iterate.impl.Next.type.837 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.155: %Iterate_where.type.f23 = facet_value %ConstRange, (%Iterate.impl_witness.1d8) [concrete]
// CHECK:STDOUT:   %r.param_patt.ac5: %pattern_type.c1d = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.97f: %pattern_type.c1d = wrapper_binding_pattern r, %r.param_patt.ac5 [concrete]
// CHECK:STDOUT:   %Iterate.facet.4b3: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.1d8) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.6b7: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.4b3) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.92b: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.4b3) [concrete]
// CHECK:STDOUT:   %.9ae: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.6b7, %Iterate.facet.4b3 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.661, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.493) [concrete]
// CHECK:STDOUT:   %.4ef: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.92b, %Iterate.facet.4b3 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.d1b, @T.as_type.as.Iterate.impl.Next(%facet_value.493) [concrete]
// CHECK:STDOUT:   %complete_type.cf0: <witness> = complete_type_witness %tuple.type.7a6 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .DiffADL = %DiffADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.be0: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.04f]
// CHECK:STDOUT:   %Core.import_ref.e74: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.8f1]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84c), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %DiffADL: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .ValueType = %ValueType.decl
// CHECK:STDOUT:     .ConstRange = %ConstRange.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %ValueType.decl: type = class_decl @ValueType [concrete = constants.%ValueType] {} {}
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.decl: %operator_PlusEqual__carbon_thunk.type = fn_decl @operator_PlusEqual__carbon_thunk [concrete = constants.%operator_PlusEqual__carbon_thunk] {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.b0d0 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.8f1: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = field_decl has_value, element1, %Core.import_ref.b0d0 [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.92e = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.04f: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = field_decl value, element0, %Core.import_ref.92e [concrete] in {}
// CHECK:STDOUT:   %ConstRange.decl: type = class_decl @ConstRange [concrete = constants.%ConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc27_17.2: %Iterate_where.type.f23) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc27_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.e24)]
// CHECK:STDOUT:   %Iterate.facet.loc31_37.5: %Iterate.type = facet_value %R.as_type.loc27_79.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc31_37.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.e1a)]
// CHECK:STDOUT:   %.loc31_37.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc31_37.5 [symbolic = %.loc31_37.24 (constants.%.c7b)]
// CHECK:STDOUT:   %impl.elem2.loc31_37.2: @TestIterate.%.loc31_37.24 (%.c7b) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc31_37.2 (constants.%impl.elem2.26b)]
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.3: <specific function> = specific_impl_function %impl.elem2.loc31_37.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc31_37.5) [symbolic = %specific_impl_fn.loc31_37.3 (constants.%specific_impl_fn.15c)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc31_37.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.9d1)]
// CHECK:STDOUT:   %.loc31_37.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc31_37.5 [symbolic = %.loc31_37.25 (constants.%.159)]
// CHECK:STDOUT:   %impl.elem3.loc31_37.2: @TestIterate.%.loc31_37.25 (%.159) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc31_37.2 (constants.%impl.elem3.4a4)]
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.4: <specific function> = specific_impl_function %impl.elem3.loc31_37.2, @Iterate.WithSelf.Next(%Iterate.facet.loc31_37.5) [symbolic = %specific_impl_fn.loc31_37.4 (constants.%specific_impl_fn.322)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc27_79.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.c43 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc27_79.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc31_37.1: @TestIterate.%.loc31_37.24 (%.c7b) = impl_witness_access constants.%Iterate.lookup_impl_witness.e24, element2 [symbolic = %impl.elem2.loc31_37.2 (constants.%impl.elem2.26b)]
// CHECK:STDOUT:     %bound_method.loc31_37.1: <bound method> = bound_method %r.ref, %impl.elem2.loc31_37.1
// CHECK:STDOUT:     %Iterate.facet.loc31_37.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.e24) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %.loc31_37.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.1 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %Iterate.facet.loc31_37.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.e24) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %.loc31_37.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.2 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %specific_impl_fn.loc31_37.1: <specific function> = specific_impl_function %impl.elem2.loc31_37.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.684) [symbolic = %specific_impl_fn.loc31_37.3 (constants.%specific_impl_fn.15c)]
// CHECK:STDOUT:     %bound_method.loc31_37.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc31_37.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.34d) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.34d) to %var = call %bound_method.loc31_37.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc31_37.1: @TestIterate.%.loc31_37.25 (%.159) = impl_witness_access constants.%Iterate.lookup_impl_witness.e24, element3 [symbolic = %impl.elem3.loc31_37.2 (constants.%impl.elem3.4a4)]
// CHECK:STDOUT:     %bound_method.loc31_37.3: <bound method> = bound_method %r.ref, %impl.elem3.loc31_37.1
// CHECK:STDOUT:     %Iterate.facet.loc31_37.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.e24) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %.loc31_37.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.3 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %Iterate.facet.loc31_37.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.e24) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %.loc31_37.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.4 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.684)]
// CHECK:STDOUT:     %.loc31_37.5: %Destroy.type = converted constants.%as_type.34d, constants.%impl.elem1.857 [symbolic = %impl.elem1 (constants.%impl.elem1.857)]
// CHECK:STDOUT:     %.loc31_37.6: %Destroy.type = converted constants.%as_type.34d, constants.%impl.elem1.857 [symbolic = %impl.elem1 (constants.%impl.elem1.857)]
// CHECK:STDOUT:     %specific_impl_fn.loc31_37.2: <specific function> = specific_impl_function %impl.elem3.loc31_37.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.684) [symbolic = %specific_impl_fn.loc31_37.4 (constants.%specific_impl_fn.322)]
// CHECK:STDOUT:     %bound_method.loc31_37.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc31_37.2
// CHECK:STDOUT:     %.loc31_37.7: ref %Optional.d96 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.d96 to %.loc31_37.7 = call %bound_method.loc31_37.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc31_37.8: ref %Optional.d96 = temporary %.loc31_37.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc31_37.9: %Optional.HasValue.type.3b8 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.HasValue.a8f]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.3b8 = name_ref HasValue, %.loc31_37.9 [concrete = constants.%Optional.HasValue.a8f]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc31_37.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.HasValue.specific_fn.515]
// CHECK:STDOUT:     %bound_method.loc31_37.5: <bound method> = bound_method %.loc31_37.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc31_37.10: %Optional.d96 = acquire_value %.loc31_37.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc31_37.5(%.loc31_37.10)
// CHECK:STDOUT:     %.loc31_37.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc31_37.12: bool = converted %Optional.HasValue.call, %.loc31_37.11
// CHECK:STDOUT:     if %.loc31_37.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc31_37.13: %Optional.Get.type.37c = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.Get.67e]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.37c = name_ref Get, %.loc31_37.13 [concrete = constants.%Optional.Get.67e]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc31_37.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.Get.specific_fn.403]
// CHECK:STDOUT:     %bound_method.loc31_37.6: <bound method> = bound_method %.loc31_37.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc31_37.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc31_37.15: %Optional.d96 = acquire_value %.loc31_37.8
// CHECK:STDOUT:     %Optional.Get.call: init %ValueType to %.loc31_37.14 = call %bound_method.loc31_37.6(%.loc31_37.15)
// CHECK:STDOUT:     %.loc31_37.16: ref %ValueType = temporary %.loc31_37.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc31_37.17: %ValueType = acquire_value %.loc31_37.16
// CHECK:STDOUT:     %.loc31_22: type = splice_block %ValueType.ref.loc31 [concrete = constants.%ValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc31: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %DiffADL.ref.loc31: <namespace> = name_ref DiffADL, imports.%DiffADL [concrete = imports.%DiffADL]
// CHECK:STDOUT:       %ValueType.ref.loc31: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %i: %ValueType = wrapper_binding i, %.loc31_37.17
// CHECK:STDOUT:     %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %ValueType = name_ref i, %i
// CHECK:STDOUT:     %.loc32_12: ref %ValueType = value_as_ref %i.ref
// CHECK:STDOUT:     %addr.loc32: %ptr.233 = addr_of %.loc32_12
// CHECK:STDOUT:     %.loc32_9.1: %ptr.69c = as_compatible %addr.loc32
// CHECK:STDOUT:     %.loc32_9.2: %ptr.69c = converted %addr.loc32, %.loc32_9.1
// CHECK:STDOUT:     %operator_PlusEqual__carbon_thunk.call: ref %ValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc32_9.2)
// CHECK:STDOUT:     %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c) [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:     %.loc31_37.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c) [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:     %.loc31_37.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc31_37.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc31_37.16)
// CHECK:STDOUT:     %Destroy.facet.loc31_37.3: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %.loc31_37.20: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc31_37.3 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.4: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %.loc31_37.21: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc31_37.4 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc31_37.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc31_37.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc31_37.5: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %.loc31_37.22: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc31_37.5 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.6: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     %.loc31_37.23: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc31_37.6 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc31_37.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc31_37.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.1(%self.param: ref %.be1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.2(%self.param: ref %MaybeUnformed.032) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.4(%self.param: ref %struct_type.value.has_value.9b9) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc31_37.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc31_37.2: ref %MaybeUnformed.032 = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.032, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.bd8) [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %.loc31_37.3: %Destroy.type = converted constants.%MaybeUnformed.032, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.032, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.bd8) [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %.loc31_37.4: %Destroy.type = converted constants.%MaybeUnformed.032, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc31_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.5(%self.param: ref %DefaultOptionalStorage.411) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.e48 = name_ref has_value, imports.%Core.import_ref.e74 [concrete = imports.%field_decl.8f1]
// CHECK:STDOUT:   %.loc31_37.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.5fb = name_ref value, imports.%Core.import_ref.be0 [concrete = imports.%field_decl.04f]
// CHECK:STDOUT:   %.loc31_37.2: ref %MaybeUnformed.032 = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.032, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.bd8) [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %.loc31_37.3: %Destroy.type = converted constants.%MaybeUnformed.032, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.032, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.bd8) [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   %.loc31_37.4: %Destroy.type = converted constants.%MaybeUnformed.032, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.deb]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc31_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.6(%self.param: ref %Optional.d96) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%c.param: %ConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.c43 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %ConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2: %.9ae = impl_witness_access constants.%Iterate.impl_witness.1d8, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.661]
// CHECK:STDOUT:   %bound_method.loc45_37.1: <bound method> = bound_method %c.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc45_37.1: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.535, constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c, constants.%custom_witness.202, constants.%custom_witness.612b50.2, constants.%DestroyImpl.impl_witness.45b, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %.loc45_37.1: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc45_37.1 [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %facet_value.loc45_37.2: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.535, constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c, constants.%custom_witness.202, constants.%custom_witness.612b50.2, constants.%DestroyImpl.impl_witness.45b, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %.loc45_37.2: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc45_37.2 [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %specific_fn.loc45_37.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.493) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc45_37.2: <bound method> = bound_method %c.ref, %specific_fn.loc45_37.1
// CHECK:STDOUT:   %var: ref %tuple.type.7a6 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.7a6 to %var = call %bound_method.loc45_37.2(%c.ref)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.4ef = impl_witness_access constants.%Iterate.impl_witness.1d8, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.d1b]
// CHECK:STDOUT:   %bound_method.loc45_37.3: <bound method> = bound_method %c.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc45_37.3: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.535, constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c, constants.%custom_witness.202, constants.%custom_witness.612b50.2, constants.%DestroyImpl.impl_witness.45b, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %.loc45_37.3: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc45_37.3 [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %facet_value.loc45_37.4: %CppRange_where.type.529 = facet_value constants.%ConstRange, (constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.535, constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c, constants.%custom_witness.202, constants.%custom_witness.612b50.2, constants.%DestroyImpl.impl_witness.45b, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %.loc45_37.4: %CppRange_where.type.529 = converted constants.%ConstRange, %facet_value.loc45_37.4 [concrete = constants.%facet_value.493]
// CHECK:STDOUT:   %specific_fn.loc45_37.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.493) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc45_37.4: <bound method> = bound_method %c.ref, %specific_fn.loc45_37.2
// CHECK:STDOUT:   %.loc45_37.5: ref %Optional.d96 = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.d96 to %.loc45_37.5 = call %bound_method.loc45_37.4(%c.ref, %var)
// CHECK:STDOUT:   %.loc45_37.6: ref %Optional.d96 = temporary %.loc45_37.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc45_37.7: %Optional.HasValue.type.3b8 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.HasValue.a8f]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.3b8 = name_ref HasValue, %.loc45_37.7 [concrete = constants.%Optional.HasValue.a8f]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc45_37.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.HasValue.specific_fn.515]
// CHECK:STDOUT:   %bound_method.loc45_37.5: <bound method> = bound_method %.loc45_37.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc45_37.8: %Optional.d96 = acquire_value %.loc45_37.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc45_37.5(%.loc45_37.8)
// CHECK:STDOUT:   %.loc45_37.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc45_37.10: bool = converted %Optional.HasValue.call, %.loc45_37.9
// CHECK:STDOUT:   if %.loc45_37.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc45_37.11: %Optional.Get.type.37c = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.Get.67e]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.37c = name_ref Get, %.loc45_37.11 [concrete = constants.%Optional.Get.67e]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc45_37.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.769) [concrete = constants.%Optional.Get.specific_fn.403]
// CHECK:STDOUT:   %bound_method.loc45_37.6: <bound method> = bound_method %.loc45_37.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc45_37.12: ref %ValueType = temporary_storage
// CHECK:STDOUT:   %.loc45_37.13: %Optional.d96 = acquire_value %.loc45_37.6
// CHECK:STDOUT:   %Optional.Get.call: init %ValueType to %.loc45_37.12 = call %bound_method.loc45_37.6(%.loc45_37.13)
// CHECK:STDOUT:   %.loc45_37.14: ref %ValueType = temporary %.loc45_37.12, %Optional.Get.call
// CHECK:STDOUT:   %.loc45_37.15: %ValueType = acquire_value %.loc45_37.14
// CHECK:STDOUT:   %.loc45_22: type = splice_block %ValueType.ref.loc45 [concrete = constants.%ValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc45: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %DiffADL.ref.loc45: <namespace> = name_ref DiffADL, imports.%DiffADL [concrete = imports.%DiffADL]
// CHECK:STDOUT:     %ValueType.ref.loc45: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i: %ValueType = wrapper_binding i, %.loc45_37.15
// CHECK:STDOUT:   %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %ValueType = name_ref i, %i
// CHECK:STDOUT:   %.loc46_12: ref %ValueType = value_as_ref %i.ref
// CHECK:STDOUT:   %addr.loc46: %ptr.233 = addr_of %.loc46_12
// CHECK:STDOUT:   %.loc46_9.1: %ptr.69c = as_compatible %addr.loc46
// CHECK:STDOUT:   %.loc46_9.2: %ptr.69c = converted %addr.loc46, %.loc46_9.1
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.call: ref %ValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc46_9.2)
// CHECK:STDOUT:   %Destroy.facet.loc45_37.1: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c) [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:   %.loc45_37.16: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc45_37.1 [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.2: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.0a1, constants.%DestroyImpl.impl_witness.39c) [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:   %.loc45_37.17: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc45_37.2 [concrete = constants.%Destroy.facet.93c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc45_37.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc45_37.14)
// CHECK:STDOUT:   %Destroy.facet.loc45_37.3: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %.loc45_37.18: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc45_37.3 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.4: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %.loc45_37.19: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc45_37.4 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc45_37.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc45_37.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc45_37.5: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %.loc45_37.20: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc45_37.5 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.6: %Destroy.type = facet_value constants.%Optional.d96, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.d34) [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   %.loc45_37.21: %Destroy.type = converted constants.%Optional.d96, %Destroy.facet.loc45_37.6 [concrete = constants.%Destroy.facet.4e9]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc45_37.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc45_37.6)
// CHECK:STDOUT:   %Destroy.facet.loc45_37.7: %Destroy.type = facet_value constants.%tuple.type.7a6, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.b4a) [concrete = constants.%Destroy.facet.32f]
// CHECK:STDOUT:   %.loc45_37.22: %Destroy.type = converted constants.%tuple.type.7a6, %Destroy.facet.loc45_37.7 [concrete = constants.%Destroy.facet.32f]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.8: %Destroy.type = facet_value constants.%tuple.type.7a6, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.b4a) [concrete = constants.%Destroy.facet.32f]
// CHECK:STDOUT:   %.loc45_37.23: %Destroy.type = converted constants.%tuple.type.7a6, %Destroy.facet.loc45_37.8 [concrete = constants.%Destroy.facet.32f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc45_37.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc27_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc27_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc27_79.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.525
// CHECK:STDOUT:   %r.param_patt.loc27_77.2 => constants.%r.param_patt.ecd
// CHECK:STDOUT:   %r.patt.loc27_77.2 => constants.%r.patt.538
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.155) {
// CHECK:STDOUT:   %R.patt.loc27_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc27_17.1 => constants.%facet_value.155
// CHECK:STDOUT:   %R.as_type.loc27_79.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c1d
// CHECK:STDOUT:   %r.param_patt.loc27_77.2 => constants.%r.param_patt.ac5
// CHECK:STDOUT:   %r.patt.loc27_77.2 => constants.%r.patt.97f
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc27 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.1d8
// CHECK:STDOUT:   %Iterate.facet.loc31_37.5 => constants.%Iterate.facet.4b3
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.6b7
// CHECK:STDOUT:   %.loc31_37.24 => constants.%.9ae
// CHECK:STDOUT:   %impl.elem2.loc31_37.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.661
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.32f
// CHECK:STDOUT:   %as_type => constants.%tuple.type.7a6
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.cf0
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.92b
// CHECK:STDOUT:   %.loc31_37.25 => constants.%.4ef
// CHECK:STDOUT:   %impl.elem3.loc31_37.2 => constants.%T.as_type.as.Iterate.impl.Next.d1b
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_adl_returns_different_types_mutable.carbon = $fail_todo_adl_returns_different_types_mutable
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e84: type = facet_access_type %T.ee8 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.7e9: <witness> = lookup_impl_witness %T.ee8, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d74: <witness> = lookup_impl_witness %T.ee8, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.29d: %Destroy.type = facet_value %T.as_type.e84, (%SubobjectDestroy.lookup_impl_witness.7e9, %DestroyImpl.lookup_impl_witness.d74) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.d19: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.29d) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6b8: type = unbound_element_type %DefaultOptionalStorage.0b9, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0fb: type = unbound_element_type %DefaultOptionalStorage.0b9, %MaybeUnformed.d19 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %pattern_type.d2d: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.db6aa9.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4590ed.1: %ValueType.Op.type.db6aa9.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.55b: <witness> = custom_witness (%ValueType.Op.4590ed.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.e1b: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.55b) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.090: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.e1b) [concrete]
// CHECK:STDOUT:   %const.91f: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.5f4: type = ptr_type %const.91f [concrete]
// CHECK:STDOUT:   %ptr.9c6: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.db6aa9.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4590ed.2: %ValueType.Op.type.db6aa9.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.587: <witness> = custom_witness (%ValueType.Op.4590ed.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.da1: %facet_type.130 = facet_value %ValueType, (%custom_witness.55b, %DestroyImpl.impl_witness.090, %custom_witness.587) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.1a6: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.da1> [concrete]
// CHECK:STDOUT:   %pattern_type.b20: type = pattern_type %Iterate_where.type.1a6 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.b20 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.1a6 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.452: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt: %pattern_type.452 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt: %pattern_type.452 = wrapper_binding_pattern r, %r.param_patt [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.d2d = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.965: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.6c7: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.965) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.0a4: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.6c7) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.264: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.6c7) [symbolic]
// CHECK:STDOUT:   %.cf2: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.0a4, %Iterate.facet.6c7 [symbolic]
// CHECK:STDOUT:   %impl.elem2.e3b: %.cf2 = impl_witness_access %Iterate.lookup_impl_witness.965, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.791: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.965, element1 [symbolic]
// CHECK:STDOUT:   %as_type.36e: type = facet_access_type %impl.elem1.791 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c7f: <specific function> = specific_impl_function %impl.elem2.e3b, @Iterate.WithSelf.NewCursor(%Iterate.facet.6c7) [symbolic]
// CHECK:STDOUT:   %.f53: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.264, %Iterate.facet.6c7 [symbolic]
// CHECK:STDOUT:   %impl.elem3.2e3: %.f53 = impl_witness_access %Iterate.lookup_impl_witness.965, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.68d: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.da1) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.962: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.da1) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.827: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.962) [concrete]
// CHECK:STDOUT:   %Optional.4f4: type = class_type @Optional, @Optional(%OptionalStorage.facet.827) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.587: <specific function> = specific_impl_function %impl.elem3.2e3, @Iterate.WithSelf.Next(%Iterate.facet.6c7) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.f13: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.827) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.703: %Optional.HasValue.type.f13 = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.37a: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.827) [concrete]
// CHECK:STDOUT:   %Optional.Get.253: %Optional.Get.type.37a = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.846: %Destroy.type = facet_value %ValueType, (%custom_witness.55b, %DestroyImpl.impl_witness.090) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.16b: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.846) [concrete]
// CHECK:STDOUT:   %.dd1: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.beb: type = unbound_element_type %DefaultOptionalStorage.68d, %MaybeUnformed.16b [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.4bd: type = unbound_element_type %DefaultOptionalStorage.68d, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.7c1: type = struct_type {.value: %MaybeUnformed.16b, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %Optional.HasValue.703, @Optional.HasValue(%OptionalStorage.facet.827) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Optional.Get.253, @Optional.Get(%OptionalStorage.facet.827) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc73_44.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b4a: %SubobjectDestroy.type = facet_value %MaybeUnformed.16b, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.9a3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b4a) [concrete]
// CHECK:STDOUT:   %Destroy.facet.4be: %Destroy.type = facet_value %MaybeUnformed.16b, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.9a3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc73_44.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.1d8: %SubobjectDestroy.type = facet_value %Optional.4f4, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.638: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.1d8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.1f0: %Destroy.type = facet_value %Optional.4f4, (%custom_witness.b80ef6.7, %DestroyImpl.impl_witness.638) [concrete]
// CHECK:STDOUT:   %MutableRange: type = class_type @MutableRange [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .DiffMutableADL = %DiffMutableADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.ef8 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.16eb = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.ef8, %Core.import_ref.16eb, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.be0: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.04f]
// CHECK:STDOUT:   %Core.import_ref.e74: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.8f1]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %DiffMutableADL: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .ValueType = %ValueType.decl
// CHECK:STDOUT:     .MutableRange = %MutableRange.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %ValueType.decl: type = class_decl @ValueType [concrete = constants.%ValueType] {} {}
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.decl: %operator_PlusEqual__carbon_thunk.type = fn_decl @operator_PlusEqual__carbon_thunk [concrete = constants.%operator_PlusEqual__carbon_thunk] {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.b0d0 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.8f1: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = field_decl has_value, element1, %Core.import_ref.b0d0 [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.92e = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.04f: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = field_decl value, element0, %Core.import_ref.92e [concrete] in {}
// CHECK:STDOUT:   %MutableRange.decl: type = class_decl @MutableRange [concrete = constants.%MutableRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc69_17.2: %Iterate_where.type.1a6) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc69_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.965)]
// CHECK:STDOUT:   %Iterate.facet.loc73_44.5: %Iterate.type = facet_value %R.as_type.loc69_86.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc73_44.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.0a4)]
// CHECK:STDOUT:   %.loc73_44.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc73_44.5 [symbolic = %.loc73_44.24 (constants.%.cf2)]
// CHECK:STDOUT:   %impl.elem2.loc73_44.2: @TestIterate.%.loc73_44.24 (%.cf2) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc73_44.2 (constants.%impl.elem2.e3b)]
// CHECK:STDOUT:   %specific_impl_fn.loc73_44.3: <specific function> = specific_impl_function %impl.elem2.loc73_44.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc73_44.5) [symbolic = %specific_impl_fn.loc73_44.3 (constants.%specific_impl_fn.c7f)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc73_44.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.264)]
// CHECK:STDOUT:   %.loc73_44.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc73_44.5 [symbolic = %.loc73_44.25 (constants.%.f53)]
// CHECK:STDOUT:   %impl.elem3.loc73_44.2: @TestIterate.%.loc73_44.25 (%.f53) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc73_44.2 (constants.%impl.elem3.2e3)]
// CHECK:STDOUT:   %specific_impl_fn.loc73_44.4: <specific function> = specific_impl_function %impl.elem3.loc73_44.2, @Iterate.WithSelf.Next(%Iterate.facet.loc73_44.5) [symbolic = %specific_impl_fn.loc73_44.4 (constants.%specific_impl_fn.587)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc69_86.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.d2d = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc69_86.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc73_44.1: @TestIterate.%.loc73_44.24 (%.cf2) = impl_witness_access constants.%Iterate.lookup_impl_witness.965, element2 [symbolic = %impl.elem2.loc73_44.2 (constants.%impl.elem2.e3b)]
// CHECK:STDOUT:     %bound_method.loc73_44.1: <bound method> = bound_method %r.ref, %impl.elem2.loc73_44.1
// CHECK:STDOUT:     %Iterate.facet.loc73_44.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.965) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %.loc73_44.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.1 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %Iterate.facet.loc73_44.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.965) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %.loc73_44.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.2 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %specific_impl_fn.loc73_44.1: <specific function> = specific_impl_function %impl.elem2.loc73_44.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.6c7) [symbolic = %specific_impl_fn.loc73_44.3 (constants.%specific_impl_fn.c7f)]
// CHECK:STDOUT:     %bound_method.loc73_44.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc73_44.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.36e) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.36e) to %var = call %bound_method.loc73_44.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc73_44.1: @TestIterate.%.loc73_44.25 (%.f53) = impl_witness_access constants.%Iterate.lookup_impl_witness.965, element3 [symbolic = %impl.elem3.loc73_44.2 (constants.%impl.elem3.2e3)]
// CHECK:STDOUT:     %bound_method.loc73_44.3: <bound method> = bound_method %r.ref, %impl.elem3.loc73_44.1
// CHECK:STDOUT:     %Iterate.facet.loc73_44.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.965) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %.loc73_44.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.3 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %Iterate.facet.loc73_44.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.965) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %.loc73_44.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.4 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.6c7)]
// CHECK:STDOUT:     %.loc73_44.5: %Destroy.type = converted constants.%as_type.36e, constants.%impl.elem1.791 [symbolic = %impl.elem1 (constants.%impl.elem1.791)]
// CHECK:STDOUT:     %.loc73_44.6: %Destroy.type = converted constants.%as_type.36e, constants.%impl.elem1.791 [symbolic = %impl.elem1 (constants.%impl.elem1.791)]
// CHECK:STDOUT:     %specific_impl_fn.loc73_44.2: <specific function> = specific_impl_function %impl.elem3.loc73_44.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.6c7) [symbolic = %specific_impl_fn.loc73_44.4 (constants.%specific_impl_fn.587)]
// CHECK:STDOUT:     %bound_method.loc73_44.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc73_44.2
// CHECK:STDOUT:     %.loc73_44.7: ref %Optional.4f4 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.4f4 to %.loc73_44.7 = call %bound_method.loc73_44.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc73_44.8: ref %Optional.4f4 = temporary %.loc73_44.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc73_44.9: %Optional.HasValue.type.f13 = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.827) [concrete = constants.%Optional.HasValue.703]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.f13 = name_ref HasValue, %.loc73_44.9 [concrete = constants.%Optional.HasValue.703]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc73_44.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.827) [concrete = constants.%Optional.HasValue.specific_fn]
// CHECK:STDOUT:     %bound_method.loc73_44.5: <bound method> = bound_method %.loc73_44.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc73_44.10: %Optional.4f4 = acquire_value %.loc73_44.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc73_44.5(%.loc73_44.10)
// CHECK:STDOUT:     %.loc73_44.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc73_44.12: bool = converted %Optional.HasValue.call, %.loc73_44.11
// CHECK:STDOUT:     if %.loc73_44.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc73_44.13: %Optional.Get.type.37a = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.827) [concrete = constants.%Optional.Get.253]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.37a = name_ref Get, %.loc73_44.13 [concrete = constants.%Optional.Get.253]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc73_44.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.827) [concrete = constants.%Optional.Get.specific_fn]
// CHECK:STDOUT:     %bound_method.loc73_44.6: <bound method> = bound_method %.loc73_44.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc73_44.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc73_44.15: %Optional.4f4 = acquire_value %.loc73_44.8
// CHECK:STDOUT:     %Optional.Get.call: init %ValueType to %.loc73_44.14 = call %bound_method.loc73_44.6(%.loc73_44.15)
// CHECK:STDOUT:     %.loc73_44.16: ref %ValueType = temporary %.loc73_44.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc73_44.17: %ValueType = acquire_value %.loc73_44.16
// CHECK:STDOUT:     %.loc73_29: type = splice_block %ValueType.ref.loc73 [concrete = constants.%ValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc73: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %DiffMutableADL.ref.loc73: <namespace> = name_ref DiffMutableADL, imports.%DiffMutableADL [concrete = imports.%DiffMutableADL]
// CHECK:STDOUT:       %ValueType.ref.loc73: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %i: %ValueType = wrapper_binding i, %.loc73_44.17
// CHECK:STDOUT:     %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %ValueType = name_ref i, %i
// CHECK:STDOUT:     %.loc74_12: ref %ValueType = value_as_ref %i.ref
// CHECK:STDOUT:     %addr.loc74: %ptr.9c6 = addr_of %.loc74_12
// CHECK:STDOUT:     %.loc74_9.1: %ptr.5f4 = as_compatible %addr.loc74
// CHECK:STDOUT:     %.loc74_9.2: %ptr.5f4 = converted %addr.loc74, %.loc74_9.1
// CHECK:STDOUT:     %operator_PlusEqual__carbon_thunk.call: ref %ValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc74_9.2)
// CHECK:STDOUT:     %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.55b, constants.%DestroyImpl.impl_witness.090) [concrete = constants.%Destroy.facet.846]
// CHECK:STDOUT:     %.loc73_44.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.846]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.55b, constants.%DestroyImpl.impl_witness.090) [concrete = constants.%Destroy.facet.846]
// CHECK:STDOUT:     %.loc73_44.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.846]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc73_44.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc73_44.16)
// CHECK:STDOUT:     %Destroy.facet.loc73_44.3: %Destroy.type = facet_value constants.%Optional.4f4, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.638) [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %.loc73_44.20: %Destroy.type = converted constants.%Optional.4f4, %Destroy.facet.loc73_44.3 [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.4: %Destroy.type = facet_value constants.%Optional.4f4, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.638) [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %.loc73_44.21: %Destroy.type = converted constants.%Optional.4f4, %Destroy.facet.loc73_44.4 [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc73_44.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc73_44.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc73_44.5: %Destroy.type = facet_value constants.%Optional.4f4, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.638) [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %.loc73_44.22: %Destroy.type = converted constants.%Optional.4f4, %Destroy.facet.loc73_44.5 [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.6: %Destroy.type = facet_value constants.%Optional.4f4, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.638) [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     %.loc73_44.23: %Destroy.type = converted constants.%Optional.4f4, %Destroy.facet.loc73_44.6 [concrete = constants.%Destroy.facet.1f0]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc73_44.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc73_44.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.1(%self.param: ref %.dd1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.2(%self.param: ref %MaybeUnformed.16b) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.4(%self.param: ref %struct_type.value.has_value.7c1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc73_44.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc73_44.2: ref %MaybeUnformed.16b = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%MaybeUnformed.16b, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.9a3) [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %.loc73_44.3: %Destroy.type = converted constants.%MaybeUnformed.16b, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%MaybeUnformed.16b, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.9a3) [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %.loc73_44.4: %Destroy.type = converted constants.%MaybeUnformed.16b, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc73_44.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.5(%self.param: ref %DefaultOptionalStorage.68d) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.4bd = name_ref has_value, imports.%Core.import_ref.e74 [concrete = imports.%field_decl.8f1]
// CHECK:STDOUT:   %.loc73_44.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.beb = name_ref value, imports.%Core.import_ref.be0 [concrete = imports.%field_decl.04f]
// CHECK:STDOUT:   %.loc73_44.2: ref %MaybeUnformed.16b = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%MaybeUnformed.16b, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.9a3) [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %.loc73_44.3: %Destroy.type = converted constants.%MaybeUnformed.16b, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%MaybeUnformed.16b, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.9a3) [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   %.loc73_44.4: %Destroy.type = converted constants.%MaybeUnformed.16b, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.4be]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc73_44.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.6(%self.param: ref %Optional.4f4) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %MutableRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.d2d = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %MutableRange = name_ref m, %m
// CHECK:STDOUT:   %var: ref <error> = var_storage invalid [concrete = <error>]
// CHECK:STDOUT:   assign <error>, <error>
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %HasValue.ref: <error> = name_ref HasValue, <error> [concrete = <error>]
// CHECK:STDOUT:   if <error> br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %Get.ref: <error> = name_ref Get, <error> [concrete = <error>]
// CHECK:STDOUT:   %.loc124: type = splice_block %ValueType.ref.loc124 [concrete = constants.%ValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc124: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %DiffMutableADL.ref.loc124: <namespace> = name_ref DiffMutableADL, imports.%DiffMutableADL [concrete = imports.%DiffMutableADL]
// CHECK:STDOUT:     %ValueType.ref.loc124: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i: %ValueType = wrapper_binding i, <error> [concrete = <error>]
// CHECK:STDOUT:   %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %ValueType = name_ref i, %i [concrete = <error>]
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc69_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc69_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc69_86.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.452
// CHECK:STDOUT:   %r.param_patt.loc69_84.2 => constants.%r.param_patt
// CHECK:STDOUT:   %r.patt.loc69_84.2 => constants.%r.patt
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_adl_overloads.carbon = $fail_todo_adl_overloads
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Iterate.type: type = facet_type <@Iterate> [concrete]
// CHECK:STDOUT:   %OptionalStorage.type: type = facet_type <@OptionalStorage> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %facet_type.130: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.1e3: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.b85: type = fn_type @Optional.Get, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.Get.615: %Optional.Get.type.b85 = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.6f9: type = fn_type @Optional.HasValue, @Optional(%T.1e3) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.bae: %Optional.HasValue.type.6f9 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.ee8: %facet_type.130 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.e84: type = facet_access_type %T.ee8 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.7e9: <witness> = lookup_impl_witness %T.ee8, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d74: <witness> = lookup_impl_witness %T.ee8, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.29d: %Destroy.type = facet_value %T.as_type.e84, (%SubobjectDestroy.lookup_impl_witness.7e9, %DestroyImpl.lookup_impl_witness.d74) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.d19: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.29d) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.0b9: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.ee8) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6b8: type = unbound_element_type %DefaultOptionalStorage.0b9, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0fb: type = unbound_element_type %DefaultOptionalStorage.0b9, %MaybeUnformed.d19 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.f57: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.8f0: %T.as_type.as.OptionalStorage.impl.Get.type.f57 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.579: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.6a5: %T.as_type.as.OptionalStorage.impl.Has.type.579 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.8f3: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.d6c: %T.as_type.as.OptionalStorage.impl.Some.type.8f3 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.68f: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.ee8) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.a87: %T.as_type.as.OptionalStorage.impl.None.type.68f = struct_value () [symbolic]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.d18: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.payload.9dc: <rewrite_target_payload> = rewrite_target_payload %.Self.d18, @Iterate [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.705: %facet_type.130 = rewrite_target %rewrite.payload.9dc, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.def: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.d3a: <witness> = lookup_impl_witness %.Self.def, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f92: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.d3a, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f3d: <witness> = lookup_impl_witness %impl.elem0.f92, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.814: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f3d, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.529: type = facet_type <@CppRange where %impl.elem0.814 impls @Copy> [concrete]
// CHECK:STDOUT:   %T.22e: %CppRange_where.type.529 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.0da: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.503: %T.as_type.as.Iterate.impl.Next.type.0da = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.74d: <witness> = lookup_impl_witness %T.22e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.4a2: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.bd6: <witness> = lookup_impl_witness %impl.elem0.4a2, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.c12: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.bd6, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.6ce: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.22e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.472: %T.as_type.as.Iterate.impl.NewCursor.type.6ce = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.f8c: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.74d, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.471: type = tuple_type (%impl.elem0.4a2, %impl.elem1.f8c) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe5: <witness> = lookup_impl_witness %tuple.type.471, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.ceb: <witness> = lookup_impl_witness %tuple.type.471, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.b9b: %Destroy.type = facet_value %tuple.type.471, (%SubobjectDestroy.lookup_impl_witness.fe5, %DestroyImpl.lookup_impl_witness.ceb) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.e50: <witness> = lookup_impl_witness %impl.elem0.c12, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.120: <witness> = lookup_impl_witness %impl.elem0.c12, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.909: <witness> = lookup_impl_witness %impl.elem0.c12, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.df7: %facet_type.130 = facet_value %impl.elem0.c12, (%SubobjectDestroy.lookup_impl_witness.e50, %DestroyImpl.lookup_impl_witness.120, %Copy.lookup_impl_witness.909) [symbolic]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.e098: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.9ce105.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.038ea9.1: %ValueType.Op.type.9ce105.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.656: <witness> = custom_witness (%ValueType.Op.038ea9.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.8cc: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.656) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.874: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.8cc) [concrete]
// CHECK:STDOUT:   %const.924: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.403: type = ptr_type %const.924 [concrete]
// CHECK:STDOUT:   %ptr.6ed: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.9ce105.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.038ea9.2: %ValueType.Op.type.9ce105.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1c5: <witness> = custom_witness (%ValueType.Op.038ea9.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.41f: %facet_type.130 = facet_value %ValueType, (%custom_witness.656, %DestroyImpl.impl_witness.874, %custom_witness.1c5) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.609: type = facet_type <@Iterate where %rewrite.elem0.705 = %facet_value.41f> [concrete]
// CHECK:STDOUT:   %pattern_type.fee: type = pattern_type %Iterate_where.type.609 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.fee = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.609 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.447: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.623: %pattern_type.447 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.7b1: %pattern_type.447 = wrapper_binding_pattern r, %r.param_patt.623 [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.e098 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.319: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.313: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.319) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.663: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.313) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.8ef: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.313) [symbolic]
// CHECK:STDOUT:   %.03f: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.663, %Iterate.facet.313 [symbolic]
// CHECK:STDOUT:   %impl.elem2.61c: %.03f = impl_witness_access %Iterate.lookup_impl_witness.319, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.202: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.319, element1 [symbolic]
// CHECK:STDOUT:   %as_type.82d: type = facet_access_type %impl.elem1.202 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.3c1: <specific function> = specific_impl_function %impl.elem2.61c, @Iterate.WithSelf.NewCursor(%Iterate.facet.313) [symbolic]
// CHECK:STDOUT:   %.5ee: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.8ef, %Iterate.facet.313 [symbolic]
// CHECK:STDOUT:   %impl.elem3.b3e: %.5ee = impl_witness_access %Iterate.lookup_impl_witness.319, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.4ce: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.41f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.9f2: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.36f, @T.as_type.as.OptionalStorage.impl(%facet_value.41f) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.08a: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.9f2) [concrete]
// CHECK:STDOUT:   %Optional.4e2: type = class_type @Optional, @Optional(%OptionalStorage.facet.08a) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.a30: <specific function> = specific_impl_function %impl.elem3.b3e, @Iterate.WithSelf.Next(%Iterate.facet.313) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.27d: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.08a) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.485: %Optional.HasValue.type.27d = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.baf: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.08a) [concrete]
// CHECK:STDOUT:   %Optional.Get.8ad: %Optional.Get.type.baf = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.51c: %Destroy.type = facet_value %ValueType, (%custom_witness.656, %DestroyImpl.impl_witness.874) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.38a: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.51c) [concrete]
// CHECK:STDOUT:   %.8f3a: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.36d: type = unbound_element_type %DefaultOptionalStorage.4ce, %MaybeUnformed.38a [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.f5f: type = unbound_element_type %DefaultOptionalStorage.4ce, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.f78: type = struct_type {.value: %MaybeUnformed.38a, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.cef: <specific function> = specific_function %Optional.HasValue.485, @Optional.HasValue(%OptionalStorage.facet.08a) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.955: <specific function> = specific_function %Optional.Get.8ad, @Optional.Get(%OptionalStorage.facet.08a) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc81_41.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.984: %SubobjectDestroy.type = facet_value %MaybeUnformed.38a, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.96b: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.984) [concrete]
// CHECK:STDOUT:   %Destroy.facet.7e1: %Destroy.type = facet_value %MaybeUnformed.38a, (%custom_witness.b80ef6.3, %DestroyImpl.impl_witness.96b) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc81_41.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.ffd: %SubobjectDestroy.type = facet_value %Optional.4e2, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.2f3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.ffd) [concrete]
// CHECK:STDOUT:   %Destroy.facet.522: %Destroy.type = facet_value %Optional.4e2, (%custom_witness.b80ef6.7, %DestroyImpl.impl_witness.2f3) [concrete]
// CHECK:STDOUT:   %MutableAndConstRange: type = class_type @MutableAndConstRange [concrete]
// CHECK:STDOUT:   %pattern_type.fdb: type = pattern_type %MutableAndConstRange [concrete]
// CHECK:STDOUT:   %Iterator: type = class_type @Iterator.1 [concrete]
// CHECK:STDOUT:   %Begin.type: type = fn_type @Begin [concrete]
// CHECK:STDOUT:   %Begin: %Begin.type = struct_value () [concrete]
// CHECK:STDOUT:   %End.type: type = fn_type @End [concrete]
// CHECK:STDOUT:   %End: %End.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.660: <witness> = custom_witness (%Iterator, %Iterator, %Begin, %End), @CppRangeForIterate [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.c95ff6.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.c90ac2.1: %Iterator.Op.type.c95ff6.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.992: <witness> = custom_witness (%Iterator.Op.c90ac2.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.725: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.992) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.aa2: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.725) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.c95ff6.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.c90ac2.2: %Iterator.Op.type.c95ff6.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.d56: <witness> = custom_witness (%ValueType, %Iterator.Op.c90ac2.2), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.c95ff6.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.c90ac2.3: %Iterator.Op.type.c95ff6.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.68a: <witness> = custom_witness (%Iterator.Op.c90ac2.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.edd: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Iterator) [concrete]
// CHECK:STDOUT:   %facet_value.e8d: %CppRange_where.type.529 = facet_value %MutableAndConstRange, (%custom_witness.992, %DestroyImpl.impl_witness.aa2, %custom_witness.656, %DestroyImpl.impl_witness.874, %custom_witness.1c5, %custom_witness.992, %DestroyImpl.impl_witness.aa2, %custom_witness.d56, %custom_witness.68a, %custom_witness.edd, %custom_witness.660) [concrete]
// CHECK:STDOUT:   %tuple.type.de6: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.47c: %SubobjectDestroy.type = facet_value %tuple.type.de6, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.900: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.47c) [concrete]
// CHECK:STDOUT:   %Destroy.facet.6a3: %Destroy.type = facet_value %tuple.type.de6, (%custom_witness.b80ef6.8, %DestroyImpl.impl_witness.900) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.4a1: <witness> = impl_witness imports.%Iterate.impl_witness_table.f86, @T.as_type.as.Iterate.impl(%facet_value.e8d) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.624: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.e8d) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.f81: %T.as_type.as.Iterate.impl.NewCursor.type.624 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.58d: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.e8d) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.02c: %T.as_type.as.Iterate.impl.Next.type.58d = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.566: %Iterate_where.type.609 = facet_value %MutableAndConstRange, (%Iterate.impl_witness.4a1) [concrete]
// CHECK:STDOUT:   %r.param_patt.3a6: %pattern_type.fdb = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.403: %pattern_type.fdb = wrapper_binding_pattern r, %r.param_patt.3a6 [concrete]
// CHECK:STDOUT:   %Iterate.facet.763: %Iterate.type = facet_value %MutableAndConstRange, (%Iterate.impl_witness.4a1) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.bfe: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.763) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.aa0: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.763) [concrete]
// CHECK:STDOUT:   %.654: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.bfe, %Iterate.facet.763 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.f81, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.e8d) [concrete]
// CHECK:STDOUT:   %.e9a: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.aa0, %Iterate.facet.763 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.02c, @T.as_type.as.Iterate.impl.Next(%facet_value.e8d) [concrete]
// CHECK:STDOUT:   %complete_type.95d: <witness> = complete_type_witness %tuple.type.de6 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .OverloadADL = %OverloadADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.dd9: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.0b9)]
// CHECK:STDOUT:   %Core.import_ref.bce: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.68f) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.a87)]
// CHECK:STDOUT:   %Core.import_ref.738: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.8f3) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.d6c)]
// CHECK:STDOUT:   %Core.import_ref.1ea: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.579) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.6a5)]
// CHECK:STDOUT:   %Core.import_ref.90c: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.f57) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.8f0)]
// CHECK:STDOUT:   %Core.import_ref.0cd = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.36f = impl_witness_table (%Core.import_ref.dd9, %Core.import_ref.bce, %Core.import_ref.738, %Core.import_ref.1ea, %Core.import_ref.90c, %Core.import_ref.0cd), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.be0: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.04f]
// CHECK:STDOUT:   %Core.import_ref.e74: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.8f1]
// CHECK:STDOUT:   %Core.import_ref.14a: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.6f9) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.bae)]
// CHECK:STDOUT:   %Core.import_ref.85a: @Optional.%Optional.Get.type (%Optional.Get.type.b85) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.615)]
// CHECK:STDOUT:   %Core.import_ref.6ef: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.6ef), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.db0: %facet_type.130 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.df7)]
// CHECK:STDOUT:   %Core.import_ref.792: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.b9b)]
// CHECK:STDOUT:   %Core.import_ref.68e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.6ce) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.472)]
// CHECK:STDOUT:   %Core.import_ref.84c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.0da) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.503)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.f86 = impl_witness_table (%Core.import_ref.db0, %Core.import_ref.792, %Core.import_ref.68e, %Core.import_ref.84c), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %OverloadADL: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .ValueType = %ValueType.decl
// CHECK:STDOUT:     .MutableAndConstRange = %MutableAndConstRange.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %ValueType.decl: type = class_decl @ValueType [concrete = constants.%ValueType] {} {}
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.decl: %operator_PlusEqual__carbon_thunk.type = fn_decl @operator_PlusEqual__carbon_thunk [concrete = constants.%operator_PlusEqual__carbon_thunk] {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.b0d0 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.8f1: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.6b8) = field_decl has_value, element1, %Core.import_ref.b0d0 [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.92e = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.04f: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.0fb) = field_decl value, element0, %Core.import_ref.92e [concrete] in {}
// CHECK:STDOUT:   %MutableAndConstRange.decl: type = class_decl @MutableAndConstRange [concrete = constants.%MutableAndConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc77_17.2: %Iterate_where.type.609) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc77_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.319)]
// CHECK:STDOUT:   %Iterate.facet.loc81_41.5: %Iterate.type = facet_value %R.as_type.loc77_83.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc81_41.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.663)]
// CHECK:STDOUT:   %.loc81_41.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc81_41.5 [symbolic = %.loc81_41.24 (constants.%.03f)]
// CHECK:STDOUT:   %impl.elem2.loc81_41.2: @TestIterate.%.loc81_41.24 (%.03f) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc81_41.2 (constants.%impl.elem2.61c)]
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.3: <specific function> = specific_impl_function %impl.elem2.loc81_41.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc81_41.5) [symbolic = %specific_impl_fn.loc81_41.3 (constants.%specific_impl_fn.3c1)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc81_41.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.8ef)]
// CHECK:STDOUT:   %.loc81_41.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc81_41.5 [symbolic = %.loc81_41.25 (constants.%.5ee)]
// CHECK:STDOUT:   %impl.elem3.loc81_41.2: @TestIterate.%.loc81_41.25 (%.5ee) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc81_41.2 (constants.%impl.elem3.b3e)]
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.4: <specific function> = specific_impl_function %impl.elem3.loc81_41.2, @Iterate.WithSelf.Next(%Iterate.facet.loc81_41.5) [symbolic = %specific_impl_fn.loc81_41.4 (constants.%specific_impl_fn.a30)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc77_83.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.e098 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc77_83.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc81_41.1: @TestIterate.%.loc81_41.24 (%.03f) = impl_witness_access constants.%Iterate.lookup_impl_witness.319, element2 [symbolic = %impl.elem2.loc81_41.2 (constants.%impl.elem2.61c)]
// CHECK:STDOUT:     %bound_method.loc81_41.1: <bound method> = bound_method %r.ref, %impl.elem2.loc81_41.1
// CHECK:STDOUT:     %Iterate.facet.loc81_41.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.319) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %.loc81_41.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.1 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %Iterate.facet.loc81_41.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.319) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %.loc81_41.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.2 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %specific_impl_fn.loc81_41.1: <specific function> = specific_impl_function %impl.elem2.loc81_41.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.313) [symbolic = %specific_impl_fn.loc81_41.3 (constants.%specific_impl_fn.3c1)]
// CHECK:STDOUT:     %bound_method.loc81_41.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc81_41.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.82d) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.82d) to %var = call %bound_method.loc81_41.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc81_41.1: @TestIterate.%.loc81_41.25 (%.5ee) = impl_witness_access constants.%Iterate.lookup_impl_witness.319, element3 [symbolic = %impl.elem3.loc81_41.2 (constants.%impl.elem3.b3e)]
// CHECK:STDOUT:     %bound_method.loc81_41.3: <bound method> = bound_method %r.ref, %impl.elem3.loc81_41.1
// CHECK:STDOUT:     %Iterate.facet.loc81_41.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.319) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %.loc81_41.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.3 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %Iterate.facet.loc81_41.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.319) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %.loc81_41.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.4 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.313)]
// CHECK:STDOUT:     %.loc81_41.5: %Destroy.type = converted constants.%as_type.82d, constants.%impl.elem1.202 [symbolic = %impl.elem1 (constants.%impl.elem1.202)]
// CHECK:STDOUT:     %.loc81_41.6: %Destroy.type = converted constants.%as_type.82d, constants.%impl.elem1.202 [symbolic = %impl.elem1 (constants.%impl.elem1.202)]
// CHECK:STDOUT:     %specific_impl_fn.loc81_41.2: <specific function> = specific_impl_function %impl.elem3.loc81_41.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.313) [symbolic = %specific_impl_fn.loc81_41.4 (constants.%specific_impl_fn.a30)]
// CHECK:STDOUT:     %bound_method.loc81_41.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc81_41.2
// CHECK:STDOUT:     %.loc81_41.7: ref %Optional.4e2 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.4e2 to %.loc81_41.7 = call %bound_method.loc81_41.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc81_41.8: ref %Optional.4e2 = temporary %.loc81_41.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc81_41.9: %Optional.HasValue.type.27d = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.HasValue.485]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.27d = name_ref HasValue, %.loc81_41.9 [concrete = constants.%Optional.HasValue.485]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc81_41.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.HasValue.specific_fn.cef]
// CHECK:STDOUT:     %bound_method.loc81_41.5: <bound method> = bound_method %.loc81_41.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc81_41.10: %Optional.4e2 = acquire_value %.loc81_41.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc81_41.5(%.loc81_41.10)
// CHECK:STDOUT:     %.loc81_41.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc81_41.12: bool = converted %Optional.HasValue.call, %.loc81_41.11
// CHECK:STDOUT:     if %.loc81_41.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc81_41.13: %Optional.Get.type.baf = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.Get.8ad]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.baf = name_ref Get, %.loc81_41.13 [concrete = constants.%Optional.Get.8ad]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc81_41.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.Get.specific_fn.955]
// CHECK:STDOUT:     %bound_method.loc81_41.6: <bound method> = bound_method %.loc81_41.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc81_41.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc81_41.15: %Optional.4e2 = acquire_value %.loc81_41.8
// CHECK:STDOUT:     %Optional.Get.call: init %ValueType to %.loc81_41.14 = call %bound_method.loc81_41.6(%.loc81_41.15)
// CHECK:STDOUT:     %.loc81_41.16: ref %ValueType = temporary %.loc81_41.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc81_41.17: %ValueType = acquire_value %.loc81_41.16
// CHECK:STDOUT:     %.loc81_26: type = splice_block %ValueType.ref.loc81 [concrete = constants.%ValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc81: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %OverloadADL.ref.loc81: <namespace> = name_ref OverloadADL, imports.%OverloadADL [concrete = imports.%OverloadADL]
// CHECK:STDOUT:       %ValueType.ref.loc81: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %i: %ValueType = wrapper_binding i, %.loc81_41.17
// CHECK:STDOUT:     %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %ValueType = name_ref i, %i
// CHECK:STDOUT:     %.loc82_12: ref %ValueType = value_as_ref %i.ref
// CHECK:STDOUT:     %addr.loc82: %ptr.6ed = addr_of %.loc82_12
// CHECK:STDOUT:     %.loc82_9.1: %ptr.403 = as_compatible %addr.loc82
// CHECK:STDOUT:     %.loc82_9.2: %ptr.403 = converted %addr.loc82, %.loc82_9.1
// CHECK:STDOUT:     %operator_PlusEqual__carbon_thunk.call: ref %ValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc82_9.2)
// CHECK:STDOUT:     %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874) [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:     %.loc81_41.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874) [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:     %.loc81_41.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc81_41.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc81_41.16)
// CHECK:STDOUT:     %Destroy.facet.loc81_41.3: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %.loc81_41.20: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc81_41.3 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.4: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %.loc81_41.21: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc81_41.4 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc81_41.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc81_41.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc81_41.5: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %.loc81_41.22: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc81_41.5 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.6: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     %.loc81_41.23: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc81_41.6 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %StaticDestroy.call.loc81_41.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc81_41.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.1(%self.param: ref %.8f3a) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.2(%self.param: ref %MaybeUnformed.38a) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.4(%self.param: ref %struct_type.value.has_value.f78) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc81_41.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc81_41.2: ref %MaybeUnformed.38a = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%MaybeUnformed.38a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %.loc81_41.3: %Destroy.type = converted constants.%MaybeUnformed.38a, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%MaybeUnformed.38a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %.loc81_41.4: %Destroy.type = converted constants.%MaybeUnformed.38a, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc81_41.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.5(%self.param: ref %DefaultOptionalStorage.4ce) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.f5f = name_ref has_value, imports.%Core.import_ref.e74 [concrete = imports.%field_decl.8f1]
// CHECK:STDOUT:   %.loc81_41.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.36d = name_ref value, imports.%Core.import_ref.be0 [concrete = imports.%field_decl.04f]
// CHECK:STDOUT:   %.loc81_41.2: ref %MaybeUnformed.38a = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%MaybeUnformed.38a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %.loc81_41.3: %Destroy.type = converted constants.%MaybeUnformed.38a, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%MaybeUnformed.38a, (constants.%custom_witness.b80ef6.3, constants.%DestroyImpl.impl_witness.96b) [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   %.loc81_41.4: %Destroy.type = converted constants.%MaybeUnformed.38a, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.7e1]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call: init %empty_tuple.type = call %StaticDestroy.specific_fn(%.loc81_41.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.6(%self.param: ref %Optional.4e2) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%mc.param: ref %MutableAndConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.e098 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %mc.ref: ref %MutableAndConstRange = name_ref mc, %mc
// CHECK:STDOUT:   %impl.elem2: %.654 = impl_witness_access constants.%Iterate.impl_witness.4a1, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.f81]
// CHECK:STDOUT:   %bound_method.loc95_42.1: <bound method> = bound_method %mc.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc95_42.1: %CppRange_where.type.529 = facet_value constants.%MutableAndConstRange, (constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874, constants.%custom_witness.1c5, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %.loc95_42.1: %CppRange_where.type.529 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.1 [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %facet_value.loc95_42.2: %CppRange_where.type.529 = facet_value constants.%MutableAndConstRange, (constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874, constants.%custom_witness.1c5, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %.loc95_42.2: %CppRange_where.type.529 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.2 [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %specific_fn.loc95_42.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.e8d) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc95_42.2: <bound method> = bound_method %mc.ref, %specific_fn.loc95_42.1
// CHECK:STDOUT:   %var: ref %tuple.type.de6 = var_storage invalid
// CHECK:STDOUT:   %.loc95_40.1: %MutableAndConstRange = acquire_value %mc.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.de6 to %var = call %bound_method.loc95_42.2(%.loc95_40.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.e9a = impl_witness_access constants.%Iterate.impl_witness.4a1, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.02c]
// CHECK:STDOUT:   %bound_method.loc95_42.3: <bound method> = bound_method %mc.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc95_42.3: %CppRange_where.type.529 = facet_value constants.%MutableAndConstRange, (constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874, constants.%custom_witness.1c5, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %.loc95_42.3: %CppRange_where.type.529 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.3 [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %facet_value.loc95_42.4: %CppRange_where.type.529 = facet_value constants.%MutableAndConstRange, (constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874, constants.%custom_witness.1c5, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.aa2, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %.loc95_42.4: %CppRange_where.type.529 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.4 [concrete = constants.%facet_value.e8d]
// CHECK:STDOUT:   %specific_fn.loc95_42.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.e8d) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc95_42.4: <bound method> = bound_method %mc.ref, %specific_fn.loc95_42.2
// CHECK:STDOUT:   %.loc95_42.5: ref %Optional.4e2 = temporary_storage
// CHECK:STDOUT:   %.loc95_40.2: %MutableAndConstRange = acquire_value %mc.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.4e2 to %.loc95_42.5 = call %bound_method.loc95_42.4(%.loc95_40.2, %var)
// CHECK:STDOUT:   %.loc95_42.6: ref %Optional.4e2 = temporary %.loc95_42.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc95_42.7: %Optional.HasValue.type.27d = specific_constant imports.%Core.import_ref.14a, @Optional(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.HasValue.485]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.27d = name_ref HasValue, %.loc95_42.7 [concrete = constants.%Optional.HasValue.485]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc95_42.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.HasValue.specific_fn.cef]
// CHECK:STDOUT:   %bound_method.loc95_42.5: <bound method> = bound_method %.loc95_42.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc95_42.8: %Optional.4e2 = acquire_value %.loc95_42.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc95_42.5(%.loc95_42.8)
// CHECK:STDOUT:   %.loc95_42.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc95_42.10: bool = converted %Optional.HasValue.call, %.loc95_42.9
// CHECK:STDOUT:   if %.loc95_42.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc95_42.11: %Optional.Get.type.baf = specific_constant imports.%Core.import_ref.85a, @Optional(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.Get.8ad]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.baf = name_ref Get, %.loc95_42.11 [concrete = constants.%Optional.Get.8ad]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc95_42.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.08a) [concrete = constants.%Optional.Get.specific_fn.955]
// CHECK:STDOUT:   %bound_method.loc95_42.6: <bound method> = bound_method %.loc95_42.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc95_42.12: ref %ValueType = temporary_storage
// CHECK:STDOUT:   %.loc95_42.13: %Optional.4e2 = acquire_value %.loc95_42.6
// CHECK:STDOUT:   %Optional.Get.call: init %ValueType to %.loc95_42.12 = call %bound_method.loc95_42.6(%.loc95_42.13)
// CHECK:STDOUT:   %.loc95_42.14: ref %ValueType = temporary %.loc95_42.12, %Optional.Get.call
// CHECK:STDOUT:   %.loc95_42.15: %ValueType = acquire_value %.loc95_42.14
// CHECK:STDOUT:   %.loc95_26: type = splice_block %ValueType.ref.loc95 [concrete = constants.%ValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc95: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %OverloadADL.ref.loc95: <namespace> = name_ref OverloadADL, imports.%OverloadADL [concrete = imports.%OverloadADL]
// CHECK:STDOUT:     %ValueType.ref.loc95: type = name_ref ValueType, imports.%ValueType.decl [concrete = constants.%ValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i: %ValueType = wrapper_binding i, %.loc95_42.15
// CHECK:STDOUT:   %sum.ref: ref %ValueType = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %ValueType = name_ref i, %i
// CHECK:STDOUT:   %.loc96_12: ref %ValueType = value_as_ref %i.ref
// CHECK:STDOUT:   %addr.loc96: %ptr.6ed = addr_of %.loc96_12
// CHECK:STDOUT:   %.loc96_9.1: %ptr.403 = as_compatible %addr.loc96
// CHECK:STDOUT:   %.loc96_9.2: %ptr.403 = converted %addr.loc96, %.loc96_9.1
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.call: ref %ValueType = call imports.%operator_PlusEqual__carbon_thunk.decl(%sum.ref, %.loc96_9.2)
// CHECK:STDOUT:   %Destroy.facet.loc95_42.1: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874) [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:   %.loc95_42.16: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc95_42.1 [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.2: %Destroy.type = facet_value constants.%ValueType, (constants.%custom_witness.656, constants.%DestroyImpl.impl_witness.874) [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:   %.loc95_42.17: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc95_42.2 [concrete = constants.%Destroy.facet.51c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc95_42.1: init %empty_tuple.type = call %StaticDestroy.specific_fn.1(%.loc95_42.14)
// CHECK:STDOUT:   %Destroy.facet.loc95_42.3: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %.loc95_42.18: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc95_42.3 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.4: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %.loc95_42.19: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc95_42.4 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc95_42.2: init %empty_tuple.type = call %StaticDestroy.specific_fn.2(%.loc95_42.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc95_42.5: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %.loc95_42.20: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc95_42.5 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.6: %Destroy.type = facet_value constants.%Optional.4e2, (constants.%custom_witness.b80ef6.7, constants.%DestroyImpl.impl_witness.2f3) [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   %.loc95_42.21: %Destroy.type = converted constants.%Optional.4e2, %Destroy.facet.loc95_42.6 [concrete = constants.%Destroy.facet.522]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc95_42.3: init %empty_tuple.type = call %StaticDestroy.specific_fn.3(%.loc95_42.6)
// CHECK:STDOUT:   %Destroy.facet.loc95_42.7: %Destroy.type = facet_value constants.%tuple.type.de6, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.900) [concrete = constants.%Destroy.facet.6a3]
// CHECK:STDOUT:   %.loc95_42.22: %Destroy.type = converted constants.%tuple.type.de6, %Destroy.facet.loc95_42.7 [concrete = constants.%Destroy.facet.6a3]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.8: %Destroy.type = facet_value constants.%tuple.type.de6, (constants.%custom_witness.b80ef6.8, constants.%DestroyImpl.impl_witness.900) [concrete = constants.%Destroy.facet.6a3]
// CHECK:STDOUT:   %.loc95_42.23: %Destroy.type = converted constants.%tuple.type.de6, %Destroy.facet.loc95_42.8 [concrete = constants.%Destroy.facet.6a3]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %StaticDestroy.call.loc95_42.4: init %empty_tuple.type = call %StaticDestroy.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc77_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc77_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc77_83.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.447
// CHECK:STDOUT:   %r.param_patt.loc77_81.2 => constants.%r.param_patt.623
// CHECK:STDOUT:   %r.patt.loc77_81.2 => constants.%r.patt.7b1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.566) {
// CHECK:STDOUT:   %R.patt.loc77_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc77_17.1 => constants.%facet_value.566
// CHECK:STDOUT:   %R.as_type.loc77_83.1 => constants.%MutableAndConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.fdb
// CHECK:STDOUT:   %r.param_patt.loc77_81.2 => constants.%r.param_patt.3a6
// CHECK:STDOUT:   %r.patt.loc77_81.2 => constants.%r.patt.403
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc77 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.4a1
// CHECK:STDOUT:   %Iterate.facet.loc81_41.5 => constants.%Iterate.facet.763
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.bfe
// CHECK:STDOUT:   %.loc81_41.24 => constants.%.654
// CHECK:STDOUT:   %impl.elem2.loc81_41.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.f81
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.6a3
// CHECK:STDOUT:   %as_type => constants.%tuple.type.de6
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.95d
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.aa0
// CHECK:STDOUT:   %.loc81_41.25 => constants.%.e9a
// CHECK:STDOUT:   %impl.elem3.loc81_41.2 => constants.%T.as_type.as.Iterate.impl.Next.02c
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
