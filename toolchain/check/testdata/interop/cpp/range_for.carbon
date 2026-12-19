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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.1: type = class_type @Int, @Int(%N.fe9) [symbolic]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.1: type = fn_type @SubobjectDestroy.WithSelf.Op.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.1: %SubobjectDestroy.WithSelf.Op.type.6870fd.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.1: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.facet.ad5: %SubobjectDestroy.type = facet_value %i32, (%custom_witness.b80ef6.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.5f7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.ad5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.fe6: %Destroy.type = facet_value %i32, (%DestroyImpl.impl_witness.5f7, %custom_witness.b80ef6.1) [concrete]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Int.d4bbe0.2: type = class_type @Int, @Int(%To) [symbolic]
// CHECK:STDOUT:   %ImplicitAs.type.c1f: type = facet_type <@ImplicitAs, @ImplicitAs(%i32)> [concrete]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.type.0b6: type = fn_type @Int.as.Copy.impl.Op, @Int.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Int.as.Copy.impl.Op.6c9: %Int.as.Copy.impl.Op.type.0b6 = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.f47e: <witness> = impl_witness imports.%Copy.impl_witness_table.15c, @Int.as.Copy.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value.b4d: %facet_type.bb3 = facet_value %i32, (%DestroyImpl.impl_witness.5f7, %custom_witness.b80ef6.1, %Copy.impl_witness.f47e) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.d84: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.b4d> [concrete]
// CHECK:STDOUT:   %pattern_type.321: type = pattern_type %Iterate_where.type.d84 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.321 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.d84 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.c37: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.98f: %pattern_type.c37 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.417: %pattern_type.c37 = wrapper_binding_pattern r, %r.param_patt.98f [symbolic]
// CHECK:STDOUT:   %facet_type.b1a: type = facet_type <@AnyInt & @IntFitsIn, @IntFitsIn(%Int.d4bbe0.2)> [symbolic]
// CHECK:STDOUT:   %From.db8: %facet_type.b1a = symbolic_binding From, 1 [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.type.23d: type = fn_type @From.as_type.as.ImplicitAs.impl.Convert, @From.as_type.as.ImplicitAs.impl(%To, %From.db8) [symbolic]
// CHECK:STDOUT:   %From.as_type.as.ImplicitAs.impl.Convert.486: %From.as_type.as.ImplicitAs.impl.Convert.type.23d = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.type.a4c: type = fn_type @Int.as.AnyInt.impl.AsInt, @Int.as.AnyInt.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Int.as.AnyInt.impl.AsInt.306: %Int.as.AnyInt.impl.AsInt.type.a4c = struct_value () [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.d94 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.96d: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.fe0: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.96d) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.973: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.fe0) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.b4d: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.fe0) [symbolic]
// CHECK:STDOUT:   %.81d6: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.973, %Iterate.facet.fe0 [symbolic]
// CHECK:STDOUT:   %impl.elem2.3f0: %.81d6 = impl_witness_access %Iterate.lookup_impl_witness.96d, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.42e: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.96d, element1 [symbolic]
// CHECK:STDOUT:   %as_type.7e2: type = facet_access_type %impl.elem1.42e [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.5b2: <specific function> = specific_impl_function %impl.elem2.3f0, @Iterate.WithSelf.NewCursor(%Iterate.facet.fe0) [symbolic]
// CHECK:STDOUT:   %.ebc: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.b4d, %Iterate.facet.fe0 [symbolic]
// CHECK:STDOUT:   %impl.elem3.930: %.ebc = impl_witness_access %Iterate.lookup_impl_witness.96d, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.f03: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.b4d) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.591: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.b4d) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.33d: %OptionalStorage.type = facet_value %i32, (%OptionalStorage.impl_witness.591) [concrete]
// CHECK:STDOUT:   %Optional.7d7: type = class_type @Optional, @Optional(%OptionalStorage.facet.33d) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.355: <specific function> = specific_impl_function %impl.elem3.930, @Iterate.WithSelf.Next(%Iterate.facet.fe0) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.d91: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.33d) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.e5e: %Optional.HasValue.type.d91 = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.0c7: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.33d) [concrete]
// CHECK:STDOUT:   %Optional.Get.fe4: %Optional.Get.type.0c7 = struct_value () [concrete]
// CHECK:STDOUT:   %MaybeUnformed.ff7: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.fe6) [concrete]
// CHECK:STDOUT:   %.b312: type = maybe_unformed_type %i32 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.485: type = struct_type {.value: %MaybeUnformed.ff7, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.ca9: <specific function> = specific_function %Optional.HasValue.e5e, @Optional.HasValue(%OptionalStorage.facet.33d) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.af9: <specific function> = specific_function %Optional.Get.fe4, @Optional.Get(%OptionalStorage.facet.33d) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.3fa: type = facet_type <@AddAssignWith, @AddAssignWith(%i32)> [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.588eac.2: type = facet_type <@ImplicitAs, @ImplicitAs(%Int.d4bbe0.1)> [symbolic]
// CHECK:STDOUT:   %U.198: %ImplicitAs.type.588eac.2 = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.20b849.1: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%N.fe9, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.4c3203.1: %Int.as.AddAssignWith.impl.Op.type.20b849.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.20b849.2: type = fn_type @Int.as.AddAssignWith.impl.Op.2, @Int.as.AddAssignWith.impl(%N.fe9, %U.198) [symbolic]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.4c3203.2: %Int.as.AddAssignWith.impl.Op.type.20b849.2 = struct_value () [symbolic]
// CHECK:STDOUT:   %facet_type.bd2: type = facet_type <@AnyInt & @IntFitsIn, @IntFitsIn(%i32)> [concrete]
// CHECK:STDOUT:   %custom_witness.633: <witness> = custom_witness (), @IntFitsIn, @IntFitsIn(%i32) [concrete]
// CHECK:STDOUT:   %AnyInt.impl_witness.72d: <witness> = impl_witness imports.%AnyInt.impl_witness_table, @Int.as.AnyInt.impl(%int_32) [concrete]
// CHECK:STDOUT:   %facet_value.e63: %facet_type.bd2 = facet_value %i32, (%custom_witness.633, %AnyInt.impl_witness.72d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.3fb: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table.4a5, @From.as_type.as.ImplicitAs.impl(%int_32, %facet_value.e63) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet.f91: %ImplicitAs.type.c1f = facet_value %i32, (%ImplicitAs.impl_witness.3fb) [concrete]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.64d: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.f91) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.b63: %AddAssignWith.type.3fa = facet_value %i32, (%AddAssignWith.impl_witness.64d) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.8a5: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%i32, %AddAssignWith.facet.b63) [concrete]
// CHECK:STDOUT:   %.582: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.8a5, %AddAssignWith.facet.b63 [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.813fd7.1: type = fn_type @Int.as.AddAssignWith.impl.Op.2, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.f91) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.edccf0.1: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.type.813fd7.2: type = fn_type @Int.as.AddAssignWith.impl.Op.1, @Int.as.AddAssignWith.impl(%int_32, %ImplicitAs.facet.f91) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.edccf0.2: %Int.as.AddAssignWith.impl.Op.type.813fd7.2 = struct_value () [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.499877.1: <specific function> = specific_function %Int.as.AddAssignWith.impl.Op.edccf0.2, @Int.as.AddAssignWith.impl.Op.1(%int_32, %ImplicitAs.facet.f91) [concrete]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.499877.2: <specific function> = specific_function %Int.as.AddAssignWith.impl.Op.edccf0.1, @Int.as.AddAssignWith.impl.Op.2(%int_32, %ImplicitAs.facet.f91) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.dab: %SubobjectDestroy.type = facet_value %Iterator.3ee, (%custom_witness.da7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.3df: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.dab) [concrete]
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
// CHECK:STDOUT:   %facet_value.16b: %CppRange_where.type.7b7 = facet_value %MutableRange, (%DestroyImpl.impl_witness.3df, %custom_witness.da7, %DestroyImpl.impl_witness.5f7, %custom_witness.b80ef6.1, %Copy.impl_witness.f47e, %DestroyImpl.impl_witness.3df, %custom_witness.da7, %custom_witness.43f, %custom_witness.444, %custom_witness.c91, %custom_witness.ed3) [concrete]
// CHECK:STDOUT:   %tuple.type.508: type = tuple_type (%Iterator.3ee, %Iterator.3ee) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.9: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.9: %SubobjectDestroy.WithSelf.Op.type.6870fd.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.9: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.9), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.c59: %SubobjectDestroy.type = facet_value %tuple.type.508, (%custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.991: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.c59) [concrete]
// CHECK:STDOUT:   %Destroy.facet.9df: %Destroy.type = facet_value %tuple.type.508, (%DestroyImpl.impl_witness.991, %custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.598: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.16b) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.36a: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.16b) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.e2f: %T.as_type.as.Iterate.impl.NewCursor.type.36a = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.c4d: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.16b) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.6ce: %T.as_type.as.Iterate.impl.Next.type.c4d = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.71a: %Iterate_where.type.d84 = facet_value %MutableRange, (%Iterate.impl_witness.598) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.865: %SubobjectDestroy.type = facet_value %Iterator.260, (%custom_witness.fcc) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.ac9: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.865) [concrete]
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
// CHECK:STDOUT:   %facet_value.3d9: %CppRange_where.type.7b7 = facet_value %ConstRange, (%DestroyImpl.impl_witness.ac9, %custom_witness.fcc, %DestroyImpl.impl_witness.5f7, %custom_witness.b80ef6.1, %Copy.impl_witness.f47e, %DestroyImpl.impl_witness.ac9, %custom_witness.fcc, %custom_witness.f5c, %custom_witness.746, %custom_witness.86f, %custom_witness.23e) [concrete]
// CHECK:STDOUT:   %tuple.type.69f: type = tuple_type (%Iterator.260, %Iterator.260) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.7f2: %SubobjectDestroy.type = facet_value %tuple.type.69f, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.210: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.7f2) [concrete]
// CHECK:STDOUT:   %Destroy.facet.7af: %Destroy.type = facet_value %tuple.type.69f, (%DestroyImpl.impl_witness.210, %custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.d9f: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.3d9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.f57: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.3d9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.2b9: %T.as_type.as.Iterate.impl.NewCursor.type.f57 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.5c6: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.3d9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.735: %T.as_type.as.Iterate.impl.Next.type.5c6 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.d0c: %Iterate_where.type.d84 = facet_value %ConstRange, (%Iterate.impl_witness.d9f) [concrete]
// CHECK:STDOUT:   %r.param_patt.83e: %pattern_type.0ba = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.c21: %pattern_type.0ba = wrapper_binding_pattern r, %r.param_patt.83e [concrete]
// CHECK:STDOUT:   %Iterate.facet.74b: %Iterate.type = facet_value %MutableRange, (%Iterate.impl_witness.598) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.c27: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.74b) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.ab0: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.74b) [concrete]
// CHECK:STDOUT:   %.f0d: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.c27, %Iterate.facet.74b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.a2a: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.e2f, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.16b) [concrete]
// CHECK:STDOUT:   %.63d: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.ab0, %Iterate.facet.74b [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.7da: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.6ce, @T.as_type.as.Iterate.impl.Next(%facet_value.16b) [concrete]
// CHECK:STDOUT:   %Iterate.facet.987: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.d9f) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.18b: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.987) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.8ba: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.987) [concrete]
// CHECK:STDOUT:   %.5e6: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.18b, %Iterate.facet.987 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.448: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.2b9, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.3d9) [concrete]
// CHECK:STDOUT:   %.70d: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.8ba, %Iterate.facet.987 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.18f: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.735, @T.as_type.as.Iterate.impl.Next(%facet_value.3d9) [concrete]
// CHECK:STDOUT:   %complete_type.c28: <witness> = complete_type_witness %tuple.type.508 [concrete]
// CHECK:STDOUT:   %complete_type.8d5: <witness> = complete_type_witness %tuple.type.69f [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.349: @Int.as.Copy.impl.%Int.as.Copy.impl.Op.type (%Int.as.Copy.impl.Op.type.0b6) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.Copy.impl.%Int.as.Copy.impl.Op (constants.%Int.as.Copy.impl.Op.6c9)]
// CHECK:STDOUT:   %Copy.impl_witness_table.15c = impl_witness_table (%Core.import_ref.349), @Int.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.27b: @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert.type (%From.as_type.as.ImplicitAs.impl.Convert.type.23d) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @From.as_type.as.ImplicitAs.impl.%From.as_type.as.ImplicitAs.impl.Convert (constants.%From.as_type.as.ImplicitAs.impl.Convert.486)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table.4a5 = impl_witness_table (%Core.import_ref.27b), @From.as_type.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.47b: Core.IntLiteral = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%N (constants.%N.fe9)]
// CHECK:STDOUT:   %Core.import_ref.0fd0: @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt.type (%Int.as.AnyInt.impl.AsInt.type.a4c) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AnyInt.impl.%Int.as.AnyInt.impl.AsInt (constants.%Int.as.AnyInt.impl.AsInt.306)]
// CHECK:STDOUT:   %AnyInt.impl_witness_table = impl_witness_table (%Core.import_ref.47b, %Core.import_ref.0fd0), @Int.as.AnyInt.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.c8f: @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.type.2 (%Int.as.AddAssignWith.impl.Op.type.20b849.1) = import_ref Core//prelude/types/int, loc{{\d+_\d+}}, loaded [symbolic = @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.2 (constants.%Int.as.AddAssignWith.impl.Op.4c3203.1)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.c8f), @Int.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT:   %Core.Op.45a: @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.type.1 (%Int.as.AddAssignWith.impl.Op.type.20b849.2) = import_ref Core//prelude/types/int, Op, loaded [symbolic = @Int.as.AddAssignWith.impl.%Int.as.AddAssignWith.impl.Op.1 (constants.%Int.as.AddAssignWith.impl.Op.4c3203.2)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc30_17.2: %Iterate_where.type.d84) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc30_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.96d)]
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5: %Iterate.type = facet_value %R.as_type.loc30_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc34_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.973)]
// CHECK:STDOUT:   %.loc34_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc34_19.5 [symbolic = %.loc34_19.17 (constants.%.81d6)]
// CHECK:STDOUT:   %impl.elem2.loc34_19.2: @TestIterate.%.loc34_19.17 (%.81d6) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc34_19.2 (constants.%impl.elem2.3f0)]
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3: <specific function> = specific_impl_function %impl.elem2.loc34_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc34_19.5) [symbolic = %specific_impl_fn.loc34_19.3 (constants.%specific_impl_fn.5b2)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc34_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.b4d)]
// CHECK:STDOUT:   %.loc34_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc34_19.5 [symbolic = %.loc34_19.18 (constants.%.ebc)]
// CHECK:STDOUT:   %impl.elem3.loc34_19.2: @TestIterate.%.loc34_19.18 (%.ebc) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc34_19.2 (constants.%impl.elem3.930)]
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4: <specific function> = specific_impl_function %impl.elem3.loc34_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc34_19.5) [symbolic = %specific_impl_fn.loc34_19.4 (constants.%specific_impl_fn.355)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc30_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc30_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc34_19.1: @TestIterate.%.loc34_19.17 (%.81d6) = impl_witness_access constants.%Iterate.lookup_impl_witness.96d, element2 [symbolic = %impl.elem2.loc34_19.2 (constants.%impl.elem2.3f0)]
// CHECK:STDOUT:     %bound_method.loc34_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc34_19.1
// CHECK:STDOUT:     %Iterate.facet.loc34_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.96d) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %.loc34_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.1 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %Iterate.facet.loc34_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.96d) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %.loc34_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.2 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %specific_impl_fn.loc34_19.1: <specific function> = specific_impl_function %impl.elem2.loc34_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.fe0) [symbolic = %specific_impl_fn.loc34_19.3 (constants.%specific_impl_fn.5b2)]
// CHECK:STDOUT:     %bound_method.loc34_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc34_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.7e2) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.7e2) to %var = call %bound_method.loc34_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc34_19.1: @TestIterate.%.loc34_19.18 (%.ebc) = impl_witness_access constants.%Iterate.lookup_impl_witness.96d, element3 [symbolic = %impl.elem3.loc34_19.2 (constants.%impl.elem3.930)]
// CHECK:STDOUT:     %bound_method.loc34_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc34_19.1
// CHECK:STDOUT:     %Iterate.facet.loc34_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.96d) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %.loc34_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.3 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %Iterate.facet.loc34_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.96d) [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %.loc34_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc34_19.4 [symbolic = %Iterate.facet.loc34_19.5 (constants.%Iterate.facet.fe0)]
// CHECK:STDOUT:     %.loc34_19.5: %Destroy.type = converted constants.%as_type.7e2, constants.%impl.elem1.42e [symbolic = %impl.elem1 (constants.%impl.elem1.42e)]
// CHECK:STDOUT:     %.loc34_19.6: %Destroy.type = converted constants.%as_type.7e2, constants.%impl.elem1.42e [symbolic = %impl.elem1 (constants.%impl.elem1.42e)]
// CHECK:STDOUT:     %specific_impl_fn.loc34_19.2: <specific function> = specific_impl_function %impl.elem3.loc34_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.fe0) [symbolic = %specific_impl_fn.loc34_19.4 (constants.%specific_impl_fn.355)]
// CHECK:STDOUT:     %bound_method.loc34_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc34_19.2
// CHECK:STDOUT:     %.loc34_19.7: ref %Optional.7d7 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.7d7 to %.loc34_19.7 = call %bound_method.loc34_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc34_19.8: ref %Optional.7d7 = temporary %.loc34_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc34_19.9: %Optional.HasValue.type.d91 = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.d91 = name_ref HasValue, %.loc34_19.9 [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc34_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.specific_fn.ca9]
// CHECK:STDOUT:     %bound_method.loc34_19.5: <bound method> = bound_method %.loc34_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc34_19.10: %Optional.7d7 = acquire_value %.loc34_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc34_19.5(%.loc34_19.10)
// CHECK:STDOUT:     %.loc34_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc34_19.12: bool = converted %Optional.HasValue.call, %.loc34_19.11
// CHECK:STDOUT:     if %.loc34_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc34_19.13: %Optional.Get.type.0c7 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.0c7 = name_ref Get, %.loc34_19.13 [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc34_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.specific_fn.af9]
// CHECK:STDOUT:     %bound_method.loc34_19.6: <bound method> = bound_method %.loc34_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc34_19.14: %Optional.7d7 = acquire_value %.loc34_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %i32 = call %bound_method.loc34_19.6(%.loc34_19.14)
// CHECK:STDOUT:     %.loc34_19.15: %i32 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc34_19.16: %i32 = converted %Optional.Get.call, %.loc34_19.15
// CHECK:STDOUT:     %i32.loc34: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:     %i: %i32 = wrapper_binding i, %.loc34_19.16
// CHECK:STDOUT:     %sum.ref: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %i32 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc35: %.582 = impl_witness_access constants.%AddAssignWith.impl_witness.64d, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.2]
// CHECK:STDOUT:     %bound_method.loc35_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc35
// CHECK:STDOUT:     %specific_fn.loc35: <specific function> = specific_function %impl.elem0.loc35, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.1]
// CHECK:STDOUT:     %bound_method.loc35_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc35
// CHECK:STDOUT:     %.loc35: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = specific_constant imports.%Core.Op.45a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:     %Op.ref: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = name_ref Op, %.loc35 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.bound: <bound method> = bound_method %sum.ref, %Op.ref
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Op.ref, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.2]
// CHECK:STDOUT:     %bound_method.loc35_9.3: <bound method> = bound_method %sum.ref, %Int.as.AddAssignWith.impl.Op.specific_fn
// CHECK:STDOUT:     %Int.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc35_9.3(%sum.ref, %i.ref)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.1(%self.param: ref %.b312) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.2(%self.param: ref %MaybeUnformed.ff7) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.4(%self.param: ref %struct_type.value.has_value.485) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.5(%self.param: ref %DefaultOptionalStorage.f03) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc34_19.6(%self.param: ref %Optional.7d7) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %MutableRange, %c.param: %ConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc49: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %MutableRange = name_ref m, %m
// CHECK:STDOUT:   %impl.elem2.loc49: %.f0d = impl_witness_access constants.%Iterate.impl_witness.598, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.e2f]
// CHECK:STDOUT:   %bound_method.loc49_19.1: <bound method> = bound_method %m.ref, %impl.elem2.loc49
// CHECK:STDOUT:   %facet_value.loc49_19.1: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %.loc49_19.1: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc49_19.1 [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %facet_value.loc49_19.2: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %.loc49_19.2: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc49_19.2 [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %specific_fn.loc49_19.1: <specific function> = specific_function %impl.elem2.loc49, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.16b) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.a2a]
// CHECK:STDOUT:   %bound_method.loc49_19.2: <bound method> = bound_method %m.ref, %specific_fn.loc49_19.1
// CHECK:STDOUT:   %var.loc49: ref %tuple.type.508 = var_storage invalid
// CHECK:STDOUT:   %.loc49_18.1: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc49: init %tuple.type.508 to %var.loc49 = call %bound_method.loc49_19.2(%.loc49_18.1)
// CHECK:STDOUT:   assign %var.loc49, %T.as_type.as.Iterate.impl.NewCursor.call.loc49
// CHECK:STDOUT:   br !for.next.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc49:
// CHECK:STDOUT:   %impl.elem3.loc49: %.63d = impl_witness_access constants.%Iterate.impl_witness.598, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.6ce]
// CHECK:STDOUT:   %bound_method.loc49_19.3: <bound method> = bound_method %m.ref, %impl.elem3.loc49
// CHECK:STDOUT:   %facet_value.loc49_19.3: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %.loc49_19.3: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc49_19.3 [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %facet_value.loc49_19.4: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.3df, constants.%custom_witness.da7, constants.%custom_witness.43f, constants.%custom_witness.444, constants.%custom_witness.c91, constants.%custom_witness.ed3) [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %.loc49_19.4: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc49_19.4 [concrete = constants.%facet_value.16b]
// CHECK:STDOUT:   %specific_fn.loc49_19.2: <specific function> = specific_function %impl.elem3.loc49, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.16b) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.7da]
// CHECK:STDOUT:   %bound_method.loc49_19.4: <bound method> = bound_method %m.ref, %specific_fn.loc49_19.2
// CHECK:STDOUT:   %.loc49_19.5: ref %Optional.7d7 = temporary_storage
// CHECK:STDOUT:   %.loc49_18.2: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc49: init %Optional.7d7 to %.loc49_19.5 = call %bound_method.loc49_19.4(%.loc49_18.2, %var.loc49)
// CHECK:STDOUT:   %.loc49_19.6: ref %Optional.7d7 = temporary %.loc49_19.5, %T.as_type.as.Iterate.impl.Next.call.loc49
// CHECK:STDOUT:   %.loc49_19.7: %Optional.HasValue.type.d91 = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:   %HasValue.ref.loc49: %Optional.HasValue.type.d91 = name_ref HasValue, %.loc49_19.7 [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc49: <bound method> = bound_method %.loc49_19.6, %HasValue.ref.loc49
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc49: <specific function> = specific_function %HasValue.ref.loc49, @Optional.HasValue(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.specific_fn.ca9]
// CHECK:STDOUT:   %bound_method.loc49_19.5: <bound method> = bound_method %.loc49_19.6, %Optional.HasValue.specific_fn.loc49
// CHECK:STDOUT:   %.loc49_19.8: %Optional.7d7 = acquire_value %.loc49_19.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc49: init bool = call %bound_method.loc49_19.5(%.loc49_19.8)
// CHECK:STDOUT:   %.loc49_19.9: bool = value_of_initializer %Optional.HasValue.call.loc49
// CHECK:STDOUT:   %.loc49_19.10: bool = converted %Optional.HasValue.call.loc49, %.loc49_19.9
// CHECK:STDOUT:   if %.loc49_19.10 br !for.body.loc49 else br !for.done.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc49:
// CHECK:STDOUT:   %.loc49_19.11: %Optional.Get.type.0c7 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:   %Get.ref.loc49: %Optional.Get.type.0c7 = name_ref Get, %.loc49_19.11 [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:   %Optional.Get.bound.loc49: <bound method> = bound_method %.loc49_19.6, %Get.ref.loc49
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc49: <specific function> = specific_function %Get.ref.loc49, @Optional.Get(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.specific_fn.af9]
// CHECK:STDOUT:   %bound_method.loc49_19.6: <bound method> = bound_method %.loc49_19.6, %Optional.Get.specific_fn.loc49
// CHECK:STDOUT:   %.loc49_19.12: %Optional.7d7 = acquire_value %.loc49_19.6
// CHECK:STDOUT:   %Optional.Get.call.loc49: init %i32 = call %bound_method.loc49_19.6(%.loc49_19.12)
// CHECK:STDOUT:   %.loc49_19.13: %i32 = value_of_initializer %Optional.Get.call.loc49
// CHECK:STDOUT:   %.loc49_19.14: %i32 = converted %Optional.Get.call.loc49, %.loc49_19.13
// CHECK:STDOUT:   %i32.loc49: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %i.loc49: %i32 = wrapper_binding i, %.loc49_19.14
// CHECK:STDOUT:   %sum.ref.loc50: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc50: %i32 = name_ref i, %i.loc49
// CHECK:STDOUT:   %impl.elem0.loc50: %.582 = impl_witness_access constants.%AddAssignWith.impl_witness.64d, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.2]
// CHECK:STDOUT:   %bound_method.loc50_9.1: <bound method> = bound_method %sum.ref.loc50, %impl.elem0.loc50
// CHECK:STDOUT:   %specific_fn.loc50: <specific function> = specific_function %impl.elem0.loc50, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.1]
// CHECK:STDOUT:   %bound_method.loc50_9.2: <bound method> = bound_method %sum.ref.loc50, %specific_fn.loc50
// CHECK:STDOUT:   %.loc50: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = specific_constant imports.%Core.Op.45a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:   %Op.ref.loc50: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = name_ref Op, %.loc50 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.bound.loc50: <bound method> = bound_method %sum.ref.loc50, %Op.ref.loc50
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.loc50: <specific function> = specific_function %Op.ref.loc50, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.2]
// CHECK:STDOUT:   %bound_method.loc50_9.3: <bound method> = bound_method %sum.ref.loc50, %Int.as.AddAssignWith.impl.Op.specific_fn.loc50
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.call.loc50: init %empty_tuple.type = call %bound_method.loc50_9.3(%sum.ref.loc50, %i.ref.loc50)
// CHECK:STDOUT:   br !for.next.loc49
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc49:
// CHECK:STDOUT:   %Destroy.facet.loc49_19.1: %Destroy.type = facet_value constants.%tuple.type.508, (constants.%DestroyImpl.impl_witness.991, constants.%custom_witness.b80ef6.9) [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %.loc49_19.15: %Destroy.type = converted constants.%tuple.type.508, %Destroy.facet.loc49_19.1 [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %Destroy.facet.loc49_19.2: %Destroy.type = facet_value constants.%tuple.type.508, (constants.%DestroyImpl.impl_witness.991, constants.%custom_witness.b80ef6.9) [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %.loc49_19.16: %Destroy.type = converted constants.%tuple.type.508, %Destroy.facet.loc49_19.2 [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc49: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%var.loc49)
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc55: %pattern_type.d94 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %ConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2.loc55: %.5e6 = impl_witness_access constants.%Iterate.impl_witness.d9f, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.2b9]
// CHECK:STDOUT:   %bound_method.loc55_19.1: <bound method> = bound_method %c.ref, %impl.elem2.loc55
// CHECK:STDOUT:   %facet_value.loc55_19.1: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %.loc55_19.1: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc55_19.1 [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %facet_value.loc55_19.2: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %.loc55_19.2: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc55_19.2 [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %specific_fn.loc55_19.1: <specific function> = specific_function %impl.elem2.loc55, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.3d9) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.448]
// CHECK:STDOUT:   %bound_method.loc55_19.2: <bound method> = bound_method %c.ref, %specific_fn.loc55_19.1
// CHECK:STDOUT:   %var.loc55: ref %tuple.type.69f = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc55: init %tuple.type.69f to %var.loc55 = call %bound_method.loc55_19.2(%c.ref)
// CHECK:STDOUT:   assign %var.loc55, %T.as_type.as.Iterate.impl.NewCursor.call.loc55
// CHECK:STDOUT:   br !for.next.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc55:
// CHECK:STDOUT:   %impl.elem3.loc55: %.70d = impl_witness_access constants.%Iterate.impl_witness.d9f, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.735]
// CHECK:STDOUT:   %bound_method.loc55_19.3: <bound method> = bound_method %c.ref, %impl.elem3.loc55
// CHECK:STDOUT:   %facet_value.loc55_19.3: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %.loc55_19.3: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc55_19.3 [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %facet_value.loc55_19.4: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%DestroyImpl.impl_witness.5f7, constants.%custom_witness.b80ef6.1, constants.%Copy.impl_witness.f47e, constants.%DestroyImpl.impl_witness.ac9, constants.%custom_witness.fcc, constants.%custom_witness.f5c, constants.%custom_witness.746, constants.%custom_witness.86f, constants.%custom_witness.23e) [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %.loc55_19.4: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc55_19.4 [concrete = constants.%facet_value.3d9]
// CHECK:STDOUT:   %specific_fn.loc55_19.2: <specific function> = specific_function %impl.elem3.loc55, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.3d9) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.18f]
// CHECK:STDOUT:   %bound_method.loc55_19.4: <bound method> = bound_method %c.ref, %specific_fn.loc55_19.2
// CHECK:STDOUT:   %.loc55_19.5: ref %Optional.7d7 = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc55: init %Optional.7d7 to %.loc55_19.5 = call %bound_method.loc55_19.4(%c.ref, %var.loc55)
// CHECK:STDOUT:   %.loc55_19.6: ref %Optional.7d7 = temporary %.loc55_19.5, %T.as_type.as.Iterate.impl.Next.call.loc55
// CHECK:STDOUT:   %.loc55_19.7: %Optional.HasValue.type.d91 = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:   %HasValue.ref.loc55: %Optional.HasValue.type.d91 = name_ref HasValue, %.loc55_19.7 [concrete = constants.%Optional.HasValue.e5e]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc55: <bound method> = bound_method %.loc55_19.6, %HasValue.ref.loc55
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc55: <specific function> = specific_function %HasValue.ref.loc55, @Optional.HasValue(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.HasValue.specific_fn.ca9]
// CHECK:STDOUT:   %bound_method.loc55_19.5: <bound method> = bound_method %.loc55_19.6, %Optional.HasValue.specific_fn.loc55
// CHECK:STDOUT:   %.loc55_19.8: %Optional.7d7 = acquire_value %.loc55_19.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc55: init bool = call %bound_method.loc55_19.5(%.loc55_19.8)
// CHECK:STDOUT:   %.loc55_19.9: bool = value_of_initializer %Optional.HasValue.call.loc55
// CHECK:STDOUT:   %.loc55_19.10: bool = converted %Optional.HasValue.call.loc55, %.loc55_19.9
// CHECK:STDOUT:   if %.loc55_19.10 br !for.body.loc55 else br !for.done.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc55:
// CHECK:STDOUT:   %.loc55_19.11: %Optional.Get.type.0c7 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:   %Get.ref.loc55: %Optional.Get.type.0c7 = name_ref Get, %.loc55_19.11 [concrete = constants.%Optional.Get.fe4]
// CHECK:STDOUT:   %Optional.Get.bound.loc55: <bound method> = bound_method %.loc55_19.6, %Get.ref.loc55
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc55: <specific function> = specific_function %Get.ref.loc55, @Optional.Get(constants.%OptionalStorage.facet.33d) [concrete = constants.%Optional.Get.specific_fn.af9]
// CHECK:STDOUT:   %bound_method.loc55_19.6: <bound method> = bound_method %.loc55_19.6, %Optional.Get.specific_fn.loc55
// CHECK:STDOUT:   %.loc55_19.12: %Optional.7d7 = acquire_value %.loc55_19.6
// CHECK:STDOUT:   %Optional.Get.call.loc55: init %i32 = call %bound_method.loc55_19.6(%.loc55_19.12)
// CHECK:STDOUT:   %.loc55_19.13: %i32 = value_of_initializer %Optional.Get.call.loc55
// CHECK:STDOUT:   %.loc55_19.14: %i32 = converted %Optional.Get.call.loc55, %.loc55_19.13
// CHECK:STDOUT:   %i32.loc55: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %i.loc55: %i32 = wrapper_binding i, %.loc55_19.14
// CHECK:STDOUT:   %sum.ref.loc56: ref %i32 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref.loc56: %i32 = name_ref i, %i.loc55
// CHECK:STDOUT:   %impl.elem0.loc56: %.582 = impl_witness_access constants.%AddAssignWith.impl_witness.64d, element0 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.2]
// CHECK:STDOUT:   %bound_method.loc56_9.1: <bound method> = bound_method %sum.ref.loc56, %impl.elem0.loc56
// CHECK:STDOUT:   %specific_fn.loc56: <specific function> = specific_function %impl.elem0.loc56, @Int.as.AddAssignWith.impl.Op.1(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.1]
// CHECK:STDOUT:   %bound_method.loc56_9.2: <bound method> = bound_method %sum.ref.loc56, %specific_fn.loc56
// CHECK:STDOUT:   %.loc56: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = specific_constant imports.%Core.Op.45a, @Int.as.AddAssignWith.impl(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:   %Op.ref.loc56: %Int.as.AddAssignWith.impl.Op.type.813fd7.1 = name_ref Op, %.loc56 [concrete = constants.%Int.as.AddAssignWith.impl.Op.edccf0.1]
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.bound.loc56: <bound method> = bound_method %sum.ref.loc56, %Op.ref.loc56
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.specific_fn.loc56: <specific function> = specific_function %Op.ref.loc56, @Int.as.AddAssignWith.impl.Op.2(constants.%int_32, constants.%ImplicitAs.facet.f91) [concrete = constants.%Int.as.AddAssignWith.impl.Op.specific_fn.499877.2]
// CHECK:STDOUT:   %bound_method.loc56_9.3: <bound method> = bound_method %sum.ref.loc56, %Int.as.AddAssignWith.impl.Op.specific_fn.loc56
// CHECK:STDOUT:   %Int.as.AddAssignWith.impl.Op.call.loc56: init %empty_tuple.type = call %bound_method.loc56_9.3(%sum.ref.loc56, %i.ref.loc56)
// CHECK:STDOUT:   br !for.next.loc55
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc55:
// CHECK:STDOUT:   %Destroy.facet.loc55_19.1: %Destroy.type = facet_value constants.%tuple.type.69f, (constants.%DestroyImpl.impl_witness.210, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.7af]
// CHECK:STDOUT:   %.loc55_19.15: %Destroy.type = converted constants.%tuple.type.69f, %Destroy.facet.loc55_19.1 [concrete = constants.%Destroy.facet.7af]
// CHECK:STDOUT:   %Destroy.facet.loc55_19.2: %Destroy.type = facet_value constants.%tuple.type.69f, (constants.%DestroyImpl.impl_witness.210, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.7af]
// CHECK:STDOUT:   %.loc55_19.16: %Destroy.type = converted constants.%tuple.type.69f, %Destroy.facet.loc55_19.2 [concrete = constants.%Destroy.facet.7af]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc55: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%var.loc55)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c37
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.98f
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.417
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.71a) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%facet_value.71a
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%MutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.e63
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.c79
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.94f
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc30 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.598
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5 => constants.%Iterate.facet.74b
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.c27
// CHECK:STDOUT:   %.loc34_19.17 => constants.%.f0d
// CHECK:STDOUT:   %impl.elem2.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.e2f
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.a2a
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.9df
// CHECK:STDOUT:   %as_type => constants.%tuple.type.508
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.c28
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.ab0
// CHECK:STDOUT:   %.loc34_19.18 => constants.%.63d
// CHECK:STDOUT:   %impl.elem3.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.Next.6ce
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.7da
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.d0c) {
// CHECK:STDOUT:   %R.patt.loc30_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc30_17.1 => constants.%facet_value.d0c
// CHECK:STDOUT:   %R.as_type.loc30_61.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.0ba
// CHECK:STDOUT:   %r.param_patt.loc30_59.2 => constants.%r.param_patt.83e
// CHECK:STDOUT:   %r.patt.loc30_59.2 => constants.%r.patt.c21
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc30 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.d9f
// CHECK:STDOUT:   %Iterate.facet.loc34_19.5 => constants.%Iterate.facet.987
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.18b
// CHECK:STDOUT:   %.loc34_19.17 => constants.%.5e6
// CHECK:STDOUT:   %impl.elem2.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.2b9
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.448
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.7af
// CHECK:STDOUT:   %as_type => constants.%tuple.type.69f
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.8d5
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.8ba
// CHECK:STDOUT:   %.loc34_19.18 => constants.%.70d
// CHECK:STDOUT:   %impl.elem3.loc34_19.2 => constants.%T.as_type.as.Iterate.impl.Next.735
// CHECK:STDOUT:   %specific_impl_fn.loc34_19.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.18f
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.40b: type = facet_access_type %T.925 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.bbe: <witness> = lookup_impl_witness %T.925, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d3e: <witness> = lookup_impl_witness %T.925, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.1be: %Destroy.type = facet_value %T.as_type.40b, (%DestroyImpl.lookup_impl_witness.d3e, %SubobjectDestroy.lookup_impl_witness.bbe) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.3a3: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.1be) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5b9: type = unbound_element_type %DefaultOptionalStorage.842, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e28: type = unbound_element_type %DefaultOptionalStorage.842, %MaybeUnformed.3a3 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %DiffValueType: type = class_type @DiffValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.149: type = pattern_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.type.83af6e.1: type = fn_type @DiffValueType.Op.1 [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.4dca31.1: %DiffValueType.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%DiffValueType.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.5dd: %SubobjectDestroy.type = facet_value %DiffValueType, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.728: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.5dd) [concrete]
// CHECK:STDOUT:   %const.879: type = const_type %DiffValueType [concrete]
// CHECK:STDOUT:   %ptr.816: type = ptr_type %const.879 [concrete]
// CHECK:STDOUT:   %ptr.cd0: type = ptr_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.type.83af6e.2: type = fn_type @DiffValueType.Op.2 [concrete]
// CHECK:STDOUT:   %DiffValueType.Op.4dca31.2: %DiffValueType.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.d0da43.1: <witness> = custom_witness (%DiffValueType.Op.4dca31.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.230: %facet_type.bb3 = facet_value %DiffValueType, (%DestroyImpl.impl_witness.728, %custom_witness.5760f4.1, %custom_witness.d0da43.1) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.362: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.230> [concrete]
// CHECK:STDOUT:   %pattern_type.99f: type = pattern_type %Iterate_where.type.362 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.99f = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.362 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.307: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.patt.c86: %pattern_type.307 = ref_binding_pattern r [symbolic]
// CHECK:STDOUT:   %r.param_patt.2b8: %pattern_type.307 = var_param_pattern %r.patt.c86 [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.149 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.8d2: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.202: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.8d2) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.c38: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.202) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.801: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.202) [symbolic]
// CHECK:STDOUT:   %.ed4: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.c38, %Iterate.facet.202 [symbolic]
// CHECK:STDOUT:   %impl.elem2.187: %.ed4 = impl_witness_access %Iterate.lookup_impl_witness.8d2, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.495: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.8d2, element1 [symbolic]
// CHECK:STDOUT:   %as_type.df7: type = facet_access_type %impl.elem1.495 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.7c4: <specific function> = specific_impl_function %impl.elem2.187, @Iterate.WithSelf.NewCursor(%Iterate.facet.202) [symbolic]
// CHECK:STDOUT:   %.60a: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.801, %Iterate.facet.202 [symbolic]
// CHECK:STDOUT:   %impl.elem3.19d: %.60a = impl_witness_access %Iterate.lookup_impl_witness.8d2, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.5e1: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.230) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.8ee: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.230) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.3eb: %OptionalStorage.type = facet_value %DiffValueType, (%OptionalStorage.impl_witness.8ee) [concrete]
// CHECK:STDOUT:   %Optional.1e4: type = class_type @Optional, @Optional(%OptionalStorage.facet.3eb) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.168: <specific function> = specific_impl_function %impl.elem3.19d, @Iterate.WithSelf.Next(%Iterate.facet.202) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.7eb: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.3eb) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.259: %Optional.HasValue.type.7eb = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.401: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.3eb) [concrete]
// CHECK:STDOUT:   %Optional.Get.d13: %Optional.Get.type.401 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.47f: %Destroy.type = facet_value %DiffValueType, (%DestroyImpl.impl_witness.728, %custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.ace: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.47f) [concrete]
// CHECK:STDOUT:   %.a18: type = maybe_unformed_type %DiffValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.702: type = unbound_element_type %DefaultOptionalStorage.5e1, %MaybeUnformed.ace [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.b2d: type = unbound_element_type %DefaultOptionalStorage.5e1, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.5c8: type = struct_type {.value: %MaybeUnformed.ace, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.1cf: <specific function> = specific_function %Optional.HasValue.259, @Optional.HasValue(%OptionalStorage.facet.3eb) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.d88: <specific function> = specific_function %Optional.Get.d13, @Optional.Get(%OptionalStorage.facet.3eb) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc44_33.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.d77: %SubobjectDestroy.type = facet_value %MaybeUnformed.ace, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.29a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.d77) [concrete]
// CHECK:STDOUT:   %Destroy.facet.025: %Destroy.type = facet_value %MaybeUnformed.ace, (%DestroyImpl.impl_witness.29a, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc44_33.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.af3: %SubobjectDestroy.type = facet_value %Optional.1e4, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.b38: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.af3) [concrete]
// CHECK:STDOUT:   %Destroy.facet.bed: %Destroy.type = facet_value %Optional.1e4, (%DestroyImpl.impl_witness.b38, %custom_witness.b80ef6.7) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.89c: %SubobjectDestroy.type = facet_value %Sentinel.b4c, (%custom_witness.3815f0.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7cc: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.89c) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.1: %Iterator.Op.type.41bbea.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.392: <witness> = custom_witness (%DiffValueType, %Iterator.Op.1caa36.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.2: %Iterator.Op.type.41bbea.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3815f0.2: <witness> = custom_witness (%Iterator.Op.1caa36.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.340: %SubobjectDestroy.type = facet_value %Iterator.f25, (%custom_witness.3815f0.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.559: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.340) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.41bbea.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.1caa36.3: %Iterator.Op.type.41bbea.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1c9: <witness> = custom_witness (%Iterator.Op.1caa36.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.1: type = fn_type @Equal.1 [concrete]
// CHECK:STDOUT:   %Equal.285b15.1: %Equal.type.ca8475.1 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.1: type = fn_type @NotEqual.1 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.1: %NotEqual.type.53d9ee.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b32: <witness> = custom_witness (%Equal.285b15.1, %NotEqual.119263.1), @EqWith, @EqWith(%Sentinel.b4c) [concrete]
// CHECK:STDOUT:   %facet_value.f91: %CppRange_where.type.7b7 = facet_value %DiffMutableRange, (%DestroyImpl.impl_witness.7cc, %custom_witness.3815f0.1, %DestroyImpl.impl_witness.728, %custom_witness.5760f4.1, %custom_witness.d0da43.1, %DestroyImpl.impl_witness.559, %custom_witness.3815f0.2, %custom_witness.392, %custom_witness.1c9, %custom_witness.b32, %custom_witness.aa8) [concrete]
// CHECK:STDOUT:   %tuple.type.b18: type = tuple_type (%Iterator.f25, %Sentinel.b4c) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.3db: %SubobjectDestroy.type = facet_value %tuple.type.b18, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.273: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.3db) [concrete]
// CHECK:STDOUT:   %Destroy.facet.fba: %Destroy.type = facet_value %tuple.type.b18, (%DestroyImpl.impl_witness.273, %custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.ffc: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.f91) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.399: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.f91) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.c76: %T.as_type.as.Iterate.impl.NewCursor.type.399 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.03a: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.f91) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.9eb: %T.as_type.as.Iterate.impl.Next.type.03a = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.a9a: %Iterate_where.type.362 = facet_value %DiffMutableRange, (%Iterate.impl_witness.ffc) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.e0e: %SubobjectDestroy.type = facet_value %Sentinel.b33, (%custom_witness.3d0529.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.794: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.e0e) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.1: type = fn_type @Iterator.Op.4 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.1: %Iterator.Op.type.b7ae80.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.0c0: <witness> = custom_witness (%DiffValueType, %Iterator.Op.690fee.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.2: type = fn_type @Iterator.Op.5 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.2: %Iterator.Op.type.b7ae80.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3d0529.2: <witness> = custom_witness (%Iterator.Op.690fee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.428: %SubobjectDestroy.type = facet_value %Iterator.a59, (%custom_witness.3d0529.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.669: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.428) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.b7ae80.3: type = fn_type @Iterator.Op.6 [concrete]
// CHECK:STDOUT:   %Iterator.Op.690fee.3: %Iterator.Op.type.b7ae80.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ffb: <witness> = custom_witness (%Iterator.Op.690fee.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type.ca8475.2: type = fn_type @Equal.2 [concrete]
// CHECK:STDOUT:   %Equal.285b15.2: %Equal.type.ca8475.2 = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type.53d9ee.2: type = fn_type @NotEqual.2 [concrete]
// CHECK:STDOUT:   %NotEqual.119263.2: %NotEqual.type.53d9ee.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.fc2: <witness> = custom_witness (%Equal.285b15.2, %NotEqual.119263.2), @EqWith, @EqWith(%Sentinel.b33) [concrete]
// CHECK:STDOUT:   %facet_value.ae9: %CppRange_where.type.7b7 = facet_value %DiffConstRange, (%DestroyImpl.impl_witness.794, %custom_witness.3d0529.1, %DestroyImpl.impl_witness.728, %custom_witness.5760f4.1, %custom_witness.d0da43.1, %DestroyImpl.impl_witness.669, %custom_witness.3d0529.2, %custom_witness.0c0, %custom_witness.ffb, %custom_witness.fc2, %custom_witness.7b4) [concrete]
// CHECK:STDOUT:   %tuple.type.df5: type = tuple_type (%Iterator.a59, %Sentinel.b33) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.9: type = fn_type @SubobjectDestroy.WithSelf.Op.4 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.9: %SubobjectDestroy.WithSelf.Op.type.6870fd.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.9: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.9), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.1e8: %SubobjectDestroy.type = facet_value %tuple.type.df5, (%custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d1a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.1e8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.556: %Destroy.type = facet_value %tuple.type.df5, (%DestroyImpl.impl_witness.d1a, %custom_witness.b80ef6.9) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.14a: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.ae9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.da4: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.ae9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.139: %T.as_type.as.Iterate.impl.NewCursor.type.da4 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.10f: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.ae9) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.ce6: %T.as_type.as.Iterate.impl.Next.type.10f = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.38a: %Iterate_where.type.362 = facet_value %DiffConstRange, (%Iterate.impl_witness.14a) [concrete]
// CHECK:STDOUT:   %r.patt.9c0: %pattern_type.7dd = ref_binding_pattern r [concrete]
// CHECK:STDOUT:   %r.param_patt.992: %pattern_type.7dd = var_param_pattern %r.patt.9c0 [concrete]
// CHECK:STDOUT:   %Iterate.facet.aaa: %Iterate.type = facet_value %DiffMutableRange, (%Iterate.impl_witness.ffc) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.0c4: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.aaa) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.e15: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.aaa) [concrete]
// CHECK:STDOUT:   %.e56: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.0c4, %Iterate.facet.aaa [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.b09: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.c76, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.f91) [concrete]
// CHECK:STDOUT:   %.7ef: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.e15, %Iterate.facet.aaa [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.e4c: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.9eb, @T.as_type.as.Iterate.impl.Next(%facet_value.f91) [concrete]
// CHECK:STDOUT:   %Iterate.facet.07f: %Iterate.type = facet_value %DiffConstRange, (%Iterate.impl_witness.14a) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.560: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.07f) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.2ca: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.07f) [concrete]
// CHECK:STDOUT:   %.c4d: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.560, %Iterate.facet.07f [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn.937: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.139, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.ae9) [concrete]
// CHECK:STDOUT:   %.164: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.2ca, %Iterate.facet.07f [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn.96d: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.ce6, @T.as_type.as.Iterate.impl.Next(%facet_value.ae9) [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.b37: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.f56]
// CHECK:STDOUT:   %Core.import_ref.ecd: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.b43]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %DiffValueType.decl: type = class_decl @DiffValueType [concrete = constants.%DiffValueType] {} {}
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.decl: %operator_PlusEqual__carbon_thunk.type = fn_decl @operator_PlusEqual__carbon_thunk [concrete = constants.%operator_PlusEqual__carbon_thunk] {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.b0d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.b43: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = field_decl has_value, element1, %Core.import_ref.b0d [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.f45 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.f56: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = field_decl value, element0, %Core.import_ref.f45 [concrete] in {}
// CHECK:STDOUT:   %DiffMutableRange.decl: type = class_decl @DiffMutableRange [concrete = constants.%DiffMutableRange] {} {}
// CHECK:STDOUT:   %DiffConstRange.decl: type = class_decl @DiffConstRange [concrete = constants.%DiffConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc40_17.2: %Iterate_where.type.362) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc40_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.8d2)]
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5: %Iterate.type = facet_value %R.as_type.loc40_79.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc44_33.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.c38)]
// CHECK:STDOUT:   %.loc44_33.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc44_33.5 [symbolic = %.loc44_33.24 (constants.%.ed4)]
// CHECK:STDOUT:   %impl.elem2.loc44_33.2: @TestIterate.%.loc44_33.24 (%.ed4) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc44_33.2 (constants.%impl.elem2.187)]
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3: <specific function> = specific_impl_function %impl.elem2.loc44_33.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc44_33.5) [symbolic = %specific_impl_fn.loc44_33.3 (constants.%specific_impl_fn.7c4)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc44_33.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.801)]
// CHECK:STDOUT:   %.loc44_33.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc44_33.5 [symbolic = %.loc44_33.25 (constants.%.60a)]
// CHECK:STDOUT:   %impl.elem3.loc44_33.2: @TestIterate.%.loc44_33.25 (%.60a) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc44_33.2 (constants.%impl.elem3.19d)]
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4: <specific function> = specific_impl_function %impl.elem3.loc44_33.2, @Iterate.WithSelf.Next(%Iterate.facet.loc44_33.5) [symbolic = %specific_impl_fn.loc44_33.4 (constants.%specific_impl_fn.168)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: ref @TestIterate.%R.as_type.loc40_79.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.149 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: ref @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc44_33.1: @TestIterate.%.loc44_33.24 (%.ed4) = impl_witness_access constants.%Iterate.lookup_impl_witness.8d2, element2 [symbolic = %impl.elem2.loc44_33.2 (constants.%impl.elem2.187)]
// CHECK:STDOUT:     %bound_method.loc44_33.1: <bound method> = bound_method %r.ref, %impl.elem2.loc44_33.1
// CHECK:STDOUT:     %Iterate.facet.loc44_33.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.8d2) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %.loc44_33.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.1 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %Iterate.facet.loc44_33.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.8d2) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %.loc44_33.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.2 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %specific_impl_fn.loc44_33.1: <specific function> = specific_impl_function %impl.elem2.loc44_33.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.202) [symbolic = %specific_impl_fn.loc44_33.3 (constants.%specific_impl_fn.7c4)]
// CHECK:STDOUT:     %bound_method.loc44_33.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc44_33.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.df7) = var_storage invalid
// CHECK:STDOUT:     %.loc44_32.1: @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.df7) to %var = call %bound_method.loc44_33.2(%.loc44_32.1)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc44_33.1: @TestIterate.%.loc44_33.25 (%.60a) = impl_witness_access constants.%Iterate.lookup_impl_witness.8d2, element3 [symbolic = %impl.elem3.loc44_33.2 (constants.%impl.elem3.19d)]
// CHECK:STDOUT:     %bound_method.loc44_33.3: <bound method> = bound_method %r.ref, %impl.elem3.loc44_33.1
// CHECK:STDOUT:     %Iterate.facet.loc44_33.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.8d2) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %.loc44_33.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.3 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %Iterate.facet.loc44_33.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.8d2) [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %.loc44_33.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc44_33.4 [symbolic = %Iterate.facet.loc44_33.5 (constants.%Iterate.facet.202)]
// CHECK:STDOUT:     %.loc44_33.5: %Destroy.type = converted constants.%as_type.df7, constants.%impl.elem1.495 [symbolic = %impl.elem1 (constants.%impl.elem1.495)]
// CHECK:STDOUT:     %.loc44_33.6: %Destroy.type = converted constants.%as_type.df7, constants.%impl.elem1.495 [symbolic = %impl.elem1 (constants.%impl.elem1.495)]
// CHECK:STDOUT:     %specific_impl_fn.loc44_33.2: <specific function> = specific_impl_function %impl.elem3.loc44_33.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.202) [symbolic = %specific_impl_fn.loc44_33.4 (constants.%specific_impl_fn.168)]
// CHECK:STDOUT:     %bound_method.loc44_33.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc44_33.2
// CHECK:STDOUT:     %.loc44_33.7: ref %Optional.1e4 = temporary_storage
// CHECK:STDOUT:     %.loc44_32.2: @TestIterate.%R.as_type.loc40_79.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.1e4 to %.loc44_33.7 = call %bound_method.loc44_33.4(%.loc44_32.2, %var)
// CHECK:STDOUT:     %.loc44_33.8: ref %Optional.1e4 = temporary %.loc44_33.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc44_33.9: %Optional.HasValue.type.7eb = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.7eb = name_ref HasValue, %.loc44_33.9 [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc44_33.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.specific_fn.1cf]
// CHECK:STDOUT:     %bound_method.loc44_33.5: <bound method> = bound_method %.loc44_33.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc44_33.10: %Optional.1e4 = acquire_value %.loc44_33.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc44_33.5(%.loc44_33.10)
// CHECK:STDOUT:     %.loc44_33.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc44_33.12: bool = converted %Optional.HasValue.call, %.loc44_33.11
// CHECK:STDOUT:     if %.loc44_33.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc44_33.13: %Optional.Get.type.401 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.401 = name_ref Get, %.loc44_33.13 [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc44_33.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.specific_fn.d88]
// CHECK:STDOUT:     %bound_method.loc44_33.6: <bound method> = bound_method %.loc44_33.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc44_33.14: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:     %.loc44_33.15: %Optional.1e4 = acquire_value %.loc44_33.8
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
// CHECK:STDOUT:     %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:     %.loc44_33.18: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:     %.loc44_33.19: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc44_33.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc44_33.16)
// CHECK:STDOUT:     %Destroy.facet.loc44_33.3: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %.loc44_33.20: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc44_33.3 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.4: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %.loc44_33.21: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc44_33.4 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc44_33.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc44_33.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc44_33.5: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %.loc44_33.22: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc44_33.5 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %Destroy.facet.loc44_33.6: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     %.loc44_33.23: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc44_33.6 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc44_33.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc44_33.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.1(%self.param: ref %.a18) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.2(%self.param: ref %MaybeUnformed.ace) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.4(%self.param: ref %struct_type.value.has_value.5c8) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc44_33.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc44_33.2: ref %MaybeUnformed.ace = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%MaybeUnformed.ace, (constants.%DestroyImpl.impl_witness.29a, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %.loc44_33.3: %Destroy.type = converted constants.%MaybeUnformed.ace, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%MaybeUnformed.ace, (constants.%DestroyImpl.impl_witness.29a, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %.loc44_33.4: %Destroy.type = converted constants.%MaybeUnformed.ace, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc44_33.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.5(%self.param: ref %DefaultOptionalStorage.5e1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.b2d = name_ref has_value, imports.%Core.import_ref.ecd [concrete = imports.%field_decl.b43]
// CHECK:STDOUT:   %.loc44_33.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.702 = name_ref value, imports.%Core.import_ref.b37 [concrete = imports.%field_decl.f56]
// CHECK:STDOUT:   %.loc44_33.2: ref %MaybeUnformed.ace = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc44_33.1: %Destroy.type = facet_value constants.%MaybeUnformed.ace, (constants.%DestroyImpl.impl_witness.29a, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %.loc44_33.3: %Destroy.type = converted constants.%MaybeUnformed.ace, %Destroy.facet.loc44_33.1 [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %Destroy.facet.loc44_33.2: %Destroy.type = facet_value constants.%MaybeUnformed.ace, (constants.%DestroyImpl.impl_witness.29a, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   %.loc44_33.4: %Destroy.type = converted constants.%MaybeUnformed.ace, %Destroy.facet.loc44_33.2 [concrete = constants.%Destroy.facet.025]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc44_33.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc44_33.6(%self.param: ref %Optional.1e4) {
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
// CHECK:STDOUT:   %impl.elem2.loc59: %.e56 = impl_witness_access constants.%Iterate.impl_witness.ffc, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.c76]
// CHECK:STDOUT:   %bound_method.loc59_33.1: <bound method> = bound_method %m.ref, %impl.elem2.loc59
// CHECK:STDOUT:   %facet_value.loc59_33.1: %CppRange_where.type.7b7 = facet_value constants.%DiffMutableRange, (constants.%DestroyImpl.impl_witness.7cc, constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.559, constants.%custom_witness.3815f0.2, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %.loc59_33.1: %CppRange_where.type.7b7 = converted constants.%DiffMutableRange, %facet_value.loc59_33.1 [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %facet_value.loc59_33.2: %CppRange_where.type.7b7 = facet_value constants.%DiffMutableRange, (constants.%DestroyImpl.impl_witness.7cc, constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.559, constants.%custom_witness.3815f0.2, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %.loc59_33.2: %CppRange_where.type.7b7 = converted constants.%DiffMutableRange, %facet_value.loc59_33.2 [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %specific_fn.loc59_33.1: <specific function> = specific_function %impl.elem2.loc59, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.f91) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.b09]
// CHECK:STDOUT:   %bound_method.loc59_33.2: <bound method> = bound_method %m.ref, %specific_fn.loc59_33.1
// CHECK:STDOUT:   %var.loc59: ref %tuple.type.b18 = var_storage invalid
// CHECK:STDOUT:   %.loc59_32.1: %DiffMutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc59: init %tuple.type.b18 to %var.loc59 = call %bound_method.loc59_33.2(%.loc59_32.1)
// CHECK:STDOUT:   assign %var.loc59, %T.as_type.as.Iterate.impl.NewCursor.call.loc59
// CHECK:STDOUT:   br !for.next.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc59:
// CHECK:STDOUT:   %impl.elem3.loc59: %.7ef = impl_witness_access constants.%Iterate.impl_witness.ffc, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.9eb]
// CHECK:STDOUT:   %bound_method.loc59_33.3: <bound method> = bound_method %m.ref, %impl.elem3.loc59
// CHECK:STDOUT:   %facet_value.loc59_33.3: %CppRange_where.type.7b7 = facet_value constants.%DiffMutableRange, (constants.%DestroyImpl.impl_witness.7cc, constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.559, constants.%custom_witness.3815f0.2, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %.loc59_33.3: %CppRange_where.type.7b7 = converted constants.%DiffMutableRange, %facet_value.loc59_33.3 [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %facet_value.loc59_33.4: %CppRange_where.type.7b7 = facet_value constants.%DiffMutableRange, (constants.%DestroyImpl.impl_witness.7cc, constants.%custom_witness.3815f0.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.559, constants.%custom_witness.3815f0.2, constants.%custom_witness.392, constants.%custom_witness.1c9, constants.%custom_witness.b32, constants.%custom_witness.aa8) [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %.loc59_33.4: %CppRange_where.type.7b7 = converted constants.%DiffMutableRange, %facet_value.loc59_33.4 [concrete = constants.%facet_value.f91]
// CHECK:STDOUT:   %specific_fn.loc59_33.2: <specific function> = specific_function %impl.elem3.loc59, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.f91) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.e4c]
// CHECK:STDOUT:   %bound_method.loc59_33.4: <bound method> = bound_method %m.ref, %specific_fn.loc59_33.2
// CHECK:STDOUT:   %.loc59_33.5: ref %Optional.1e4 = temporary_storage
// CHECK:STDOUT:   %.loc59_32.2: %DiffMutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc59: init %Optional.1e4 to %.loc59_33.5 = call %bound_method.loc59_33.4(%.loc59_32.2, %var.loc59)
// CHECK:STDOUT:   %.loc59_33.6: ref %Optional.1e4 = temporary %.loc59_33.5, %T.as_type.as.Iterate.impl.Next.call.loc59
// CHECK:STDOUT:   %.loc59_33.7: %Optional.HasValue.type.7eb = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:   %HasValue.ref.loc59: %Optional.HasValue.type.7eb = name_ref HasValue, %.loc59_33.7 [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc59: <bound method> = bound_method %.loc59_33.6, %HasValue.ref.loc59
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc59: <specific function> = specific_function %HasValue.ref.loc59, @Optional.HasValue(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.specific_fn.1cf]
// CHECK:STDOUT:   %bound_method.loc59_33.5: <bound method> = bound_method %.loc59_33.6, %Optional.HasValue.specific_fn.loc59
// CHECK:STDOUT:   %.loc59_33.8: %Optional.1e4 = acquire_value %.loc59_33.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc59: init bool = call %bound_method.loc59_33.5(%.loc59_33.8)
// CHECK:STDOUT:   %.loc59_33.9: bool = value_of_initializer %Optional.HasValue.call.loc59
// CHECK:STDOUT:   %.loc59_33.10: bool = converted %Optional.HasValue.call.loc59, %.loc59_33.9
// CHECK:STDOUT:   if %.loc59_33.10 br !for.body.loc59 else br !for.done.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc59:
// CHECK:STDOUT:   %.loc59_33.11: %Optional.Get.type.401 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:   %Get.ref.loc59: %Optional.Get.type.401 = name_ref Get, %.loc59_33.11 [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:   %Optional.Get.bound.loc59: <bound method> = bound_method %.loc59_33.6, %Get.ref.loc59
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc59: <specific function> = specific_function %Get.ref.loc59, @Optional.Get(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.specific_fn.d88]
// CHECK:STDOUT:   %bound_method.loc59_33.6: <bound method> = bound_method %.loc59_33.6, %Optional.Get.specific_fn.loc59
// CHECK:STDOUT:   %.loc59_33.12: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:   %.loc59_33.13: %Optional.1e4 = acquire_value %.loc59_33.6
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
// CHECK:STDOUT:   %Destroy.facet.loc59_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %.loc59_33.16: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc59_33.1 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %.loc59_33.17: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc59_33.2 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc59_33.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc59_33.14)
// CHECK:STDOUT:   %Destroy.facet.loc59_33.3: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc59_33.18: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc59_33.3 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.4: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc59_33.19: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc59_33.4 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc59_33.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc59_33.6)
// CHECK:STDOUT:   br !for.next.loc59
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc59:
// CHECK:STDOUT:   %Destroy.facet.loc59_33.5: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc59_33.20: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc59_33.5 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.6: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc59_33.21: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc59_33.6 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc59_33.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc59_33.6)
// CHECK:STDOUT:   %Destroy.facet.loc59_33.7: %Destroy.type = facet_value constants.%tuple.type.b18, (constants.%DestroyImpl.impl_witness.273, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.fba]
// CHECK:STDOUT:   %.loc59_33.22: %Destroy.type = converted constants.%tuple.type.b18, %Destroy.facet.loc59_33.7 [concrete = constants.%Destroy.facet.fba]
// CHECK:STDOUT:   %Destroy.facet.loc59_33.8: %Destroy.type = facet_value constants.%tuple.type.b18, (constants.%DestroyImpl.impl_witness.273, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.fba]
// CHECK:STDOUT:   %.loc59_33.23: %Destroy.type = converted constants.%tuple.type.b18, %Destroy.facet.loc59_33.8 [concrete = constants.%Destroy.facet.fba]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc59_33.4: init %empty_tuple.type = call %SelfDestruct.specific_fn.4(%var.loc59)
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt.loc63: %pattern_type.149 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %DiffConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2.loc63: %.c4d = impl_witness_access constants.%Iterate.impl_witness.14a, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.139]
// CHECK:STDOUT:   %bound_method.loc63_33.1: <bound method> = bound_method %c.ref, %impl.elem2.loc63
// CHECK:STDOUT:   %facet_value.loc63_33.1: %CppRange_where.type.7b7 = facet_value constants.%DiffConstRange, (constants.%DestroyImpl.impl_witness.794, constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.669, constants.%custom_witness.3d0529.2, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %.loc63_33.1: %CppRange_where.type.7b7 = converted constants.%DiffConstRange, %facet_value.loc63_33.1 [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %facet_value.loc63_33.2: %CppRange_where.type.7b7 = facet_value constants.%DiffConstRange, (constants.%DestroyImpl.impl_witness.794, constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.669, constants.%custom_witness.3d0529.2, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %.loc63_33.2: %CppRange_where.type.7b7 = converted constants.%DiffConstRange, %facet_value.loc63_33.2 [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %specific_fn.loc63_33.1: <specific function> = specific_function %impl.elem2.loc63, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.ae9) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.937]
// CHECK:STDOUT:   %bound_method.loc63_33.2: <bound method> = bound_method %c.ref, %specific_fn.loc63_33.1
// CHECK:STDOUT:   %var.loc63: ref %tuple.type.df5 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call.loc63: init %tuple.type.df5 to %var.loc63 = call %bound_method.loc63_33.2(%c.ref)
// CHECK:STDOUT:   assign %var.loc63, %T.as_type.as.Iterate.impl.NewCursor.call.loc63
// CHECK:STDOUT:   br !for.next.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next.loc63:
// CHECK:STDOUT:   %impl.elem3.loc63: %.164 = impl_witness_access constants.%Iterate.impl_witness.14a, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.ce6]
// CHECK:STDOUT:   %bound_method.loc63_33.3: <bound method> = bound_method %c.ref, %impl.elem3.loc63
// CHECK:STDOUT:   %facet_value.loc63_33.3: %CppRange_where.type.7b7 = facet_value constants.%DiffConstRange, (constants.%DestroyImpl.impl_witness.794, constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.669, constants.%custom_witness.3d0529.2, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %.loc63_33.3: %CppRange_where.type.7b7 = converted constants.%DiffConstRange, %facet_value.loc63_33.3 [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %facet_value.loc63_33.4: %CppRange_where.type.7b7 = facet_value constants.%DiffConstRange, (constants.%DestroyImpl.impl_witness.794, constants.%custom_witness.3d0529.1, constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.669, constants.%custom_witness.3d0529.2, constants.%custom_witness.0c0, constants.%custom_witness.ffb, constants.%custom_witness.fc2, constants.%custom_witness.7b4) [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %.loc63_33.4: %CppRange_where.type.7b7 = converted constants.%DiffConstRange, %facet_value.loc63_33.4 [concrete = constants.%facet_value.ae9]
// CHECK:STDOUT:   %specific_fn.loc63_33.2: <specific function> = specific_function %impl.elem3.loc63, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.ae9) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn.96d]
// CHECK:STDOUT:   %bound_method.loc63_33.4: <bound method> = bound_method %c.ref, %specific_fn.loc63_33.2
// CHECK:STDOUT:   %.loc63_33.5: ref %Optional.1e4 = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call.loc63: init %Optional.1e4 to %.loc63_33.5 = call %bound_method.loc63_33.4(%c.ref, %var.loc63)
// CHECK:STDOUT:   %.loc63_33.6: ref %Optional.1e4 = temporary %.loc63_33.5, %T.as_type.as.Iterate.impl.Next.call.loc63
// CHECK:STDOUT:   %.loc63_33.7: %Optional.HasValue.type.7eb = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:   %HasValue.ref.loc63: %Optional.HasValue.type.7eb = name_ref HasValue, %.loc63_33.7 [concrete = constants.%Optional.HasValue.259]
// CHECK:STDOUT:   %Optional.HasValue.bound.loc63: <bound method> = bound_method %.loc63_33.6, %HasValue.ref.loc63
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.loc63: <specific function> = specific_function %HasValue.ref.loc63, @Optional.HasValue(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.HasValue.specific_fn.1cf]
// CHECK:STDOUT:   %bound_method.loc63_33.5: <bound method> = bound_method %.loc63_33.6, %Optional.HasValue.specific_fn.loc63
// CHECK:STDOUT:   %.loc63_33.8: %Optional.1e4 = acquire_value %.loc63_33.6
// CHECK:STDOUT:   %Optional.HasValue.call.loc63: init bool = call %bound_method.loc63_33.5(%.loc63_33.8)
// CHECK:STDOUT:   %.loc63_33.9: bool = value_of_initializer %Optional.HasValue.call.loc63
// CHECK:STDOUT:   %.loc63_33.10: bool = converted %Optional.HasValue.call.loc63, %.loc63_33.9
// CHECK:STDOUT:   if %.loc63_33.10 br !for.body.loc63 else br !for.done.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body.loc63:
// CHECK:STDOUT:   %.loc63_33.11: %Optional.Get.type.401 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:   %Get.ref.loc63: %Optional.Get.type.401 = name_ref Get, %.loc63_33.11 [concrete = constants.%Optional.Get.d13]
// CHECK:STDOUT:   %Optional.Get.bound.loc63: <bound method> = bound_method %.loc63_33.6, %Get.ref.loc63
// CHECK:STDOUT:   %Optional.Get.specific_fn.loc63: <specific function> = specific_function %Get.ref.loc63, @Optional.Get(constants.%OptionalStorage.facet.3eb) [concrete = constants.%Optional.Get.specific_fn.d88]
// CHECK:STDOUT:   %bound_method.loc63_33.6: <bound method> = bound_method %.loc63_33.6, %Optional.Get.specific_fn.loc63
// CHECK:STDOUT:   %.loc63_33.12: ref %DiffValueType = temporary_storage
// CHECK:STDOUT:   %.loc63_33.13: %Optional.1e4 = acquire_value %.loc63_33.6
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
// CHECK:STDOUT:   %Destroy.facet.loc63_33.1: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %.loc63_33.16: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc63_33.1 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.2: %Destroy.type = facet_value constants.%DiffValueType, (constants.%DestroyImpl.impl_witness.728, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   %.loc63_33.17: %Destroy.type = converted constants.%DiffValueType, %Destroy.facet.loc63_33.2 [concrete = constants.%Destroy.facet.47f]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc63_33.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.5(%.loc63_33.14)
// CHECK:STDOUT:   %Destroy.facet.loc63_33.3: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc63_33.18: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc63_33.3 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.4: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc63_33.19: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc63_33.4 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc63_33.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.6(%.loc63_33.6)
// CHECK:STDOUT:   br !for.next.loc63
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done.loc63:
// CHECK:STDOUT:   %Destroy.facet.loc63_33.5: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc63_33.20: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc63_33.5 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.6: %Destroy.type = facet_value constants.%Optional.1e4, (constants.%DestroyImpl.impl_witness.b38, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   %.loc63_33.21: %Destroy.type = converted constants.%Optional.1e4, %Destroy.facet.loc63_33.6 [concrete = constants.%Destroy.facet.bed]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc63_33.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.7(%.loc63_33.6)
// CHECK:STDOUT:   %Destroy.facet.loc63_33.7: %Destroy.type = facet_value constants.%tuple.type.df5, (constants.%DestroyImpl.impl_witness.d1a, constants.%custom_witness.b80ef6.9) [concrete = constants.%Destroy.facet.556]
// CHECK:STDOUT:   %.loc63_33.22: %Destroy.type = converted constants.%tuple.type.df5, %Destroy.facet.loc63_33.7 [concrete = constants.%Destroy.facet.556]
// CHECK:STDOUT:   %Destroy.facet.loc63_33.8: %Destroy.type = facet_value constants.%tuple.type.df5, (constants.%DestroyImpl.impl_witness.d1a, constants.%custom_witness.b80ef6.9) [concrete = constants.%Destroy.facet.556]
// CHECK:STDOUT:   %.loc63_33.23: %Destroy.type = converted constants.%tuple.type.df5, %Destroy.facet.loc63_33.8 [concrete = constants.%Destroy.facet.556]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc63_33.4: init %empty_tuple.type = call %SelfDestruct.specific_fn.8(%var.loc63)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.307
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.c86
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.2b8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.a9a) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%facet_value.a9a
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%DiffMutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.611
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.5fe
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.a4b
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc40 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.ffc
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5 => constants.%Iterate.facet.aaa
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.0c4
// CHECK:STDOUT:   %.loc44_33.24 => constants.%.e56
// CHECK:STDOUT:   %impl.elem2.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.c76
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.b09
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.fba
// CHECK:STDOUT:   %as_type => constants.%tuple.type.b18
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.bfe
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.e15
// CHECK:STDOUT:   %.loc44_33.25 => constants.%.7ef
// CHECK:STDOUT:   %impl.elem3.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.Next.9eb
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.e4c
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.38a) {
// CHECK:STDOUT:   %R.patt.loc40_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc40_17.1 => constants.%facet_value.38a
// CHECK:STDOUT:   %R.as_type.loc40_79.1 => constants.%DiffConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.7dd
// CHECK:STDOUT:   %r.patt.loc40_77.2 => constants.%r.patt.9c0
// CHECK:STDOUT:   %r.param_patt.loc40_72.2 => constants.%r.param_patt.992
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc40 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.14a
// CHECK:STDOUT:   %Iterate.facet.loc44_33.5 => constants.%Iterate.facet.07f
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.560
// CHECK:STDOUT:   %.loc44_33.24 => constants.%.c4d
// CHECK:STDOUT:   %impl.elem2.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.139
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn.937
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.556
// CHECK:STDOUT:   %as_type => constants.%tuple.type.df5
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.ad6
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.2ca
// CHECK:STDOUT:   %.loc44_33.25 => constants.%.164
// CHECK:STDOUT:   %impl.elem3.loc44_33.2 => constants.%T.as_type.as.Iterate.impl.Next.ce6
// CHECK:STDOUT:   %specific_impl_fn.loc44_33.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn.96d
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.40b: type = facet_access_type %T.925 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.bbe: <witness> = lookup_impl_witness %T.925, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d3e: <witness> = lookup_impl_witness %T.925, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.1be: %Destroy.type = facet_value %T.as_type.40b, (%DestroyImpl.lookup_impl_witness.d3e, %SubobjectDestroy.lookup_impl_witness.bbe) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.3a3: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.1be) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5b9: type = unbound_element_type %DefaultOptionalStorage.842, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e28: type = unbound_element_type %DefaultOptionalStorage.842, %MaybeUnformed.3a3 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %OverloadValueType: type = class_type @OverloadValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.804: type = pattern_type %OverloadValueType [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.type.83af6e.1: type = fn_type @OverloadValueType.Op.1 [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.4dca31.1: %OverloadValueType.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%OverloadValueType.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.f67: %SubobjectDestroy.type = facet_value %OverloadValueType, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d46: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.f67) [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.type.83af6e.2: type = fn_type @OverloadValueType.Op.2 [concrete]
// CHECK:STDOUT:   %OverloadValueType.Op.4dca31.2: %OverloadValueType.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.d0da43.1: <witness> = custom_witness (%OverloadValueType.Op.4dca31.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.f31: %facet_type.bb3 = facet_value %OverloadValueType, (%DestroyImpl.impl_witness.d46, %custom_witness.5760f4.1, %custom_witness.d0da43.1) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.3ac: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.f31> [concrete]
// CHECK:STDOUT:   %pattern_type.9a0: type = pattern_type %Iterate_where.type.3ac [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.9a0 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.3ac = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.9a68: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.patt.240: %pattern_type.9a68 = ref_binding_pattern r [symbolic]
// CHECK:STDOUT:   %r.param_patt.5d8: %pattern_type.9a68 = var_param_pattern %r.patt.240 [symbolic]
// CHECK:STDOUT:   %_.patt.a10: %pattern_type.804 = value_binding_pattern _ [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.af1: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.3a9: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.af1) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.4a2: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.3a9) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.d4a: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.3a9) [symbolic]
// CHECK:STDOUT:   %.0fc: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.4a2, %Iterate.facet.3a9 [symbolic]
// CHECK:STDOUT:   %impl.elem2.e7b: %.0fc = impl_witness_access %Iterate.lookup_impl_witness.af1, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.eba: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.af1, element1 [symbolic]
// CHECK:STDOUT:   %as_type.380: type = facet_access_type %impl.elem1.eba [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.6ae: <specific function> = specific_impl_function %impl.elem2.e7b, @Iterate.WithSelf.NewCursor(%Iterate.facet.3a9) [symbolic]
// CHECK:STDOUT:   %.7e9: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.d4a, %Iterate.facet.3a9 [symbolic]
// CHECK:STDOUT:   %impl.elem3.163: %.7e9 = impl_witness_access %Iterate.lookup_impl_witness.af1, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.4d3: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.f31) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.670: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.f31) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.a02: %OptionalStorage.type = facet_value %OverloadValueType, (%OptionalStorage.impl_witness.670) [concrete]
// CHECK:STDOUT:   %Optional.2b7: type = class_type @Optional, @Optional(%OptionalStorage.facet.a02) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.e69: <specific function> = specific_impl_function %impl.elem3.163, @Iterate.WithSelf.Next(%Iterate.facet.3a9) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.a2e: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.a02) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.7ce: %Optional.HasValue.type.a2e = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.e3f: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.a02) [concrete]
// CHECK:STDOUT:   %Optional.Get.730: %Optional.Get.type.e3f = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.0a1: %Destroy.type = facet_value %OverloadValueType, (%DestroyImpl.impl_witness.d46, %custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.a08: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.0a1) [concrete]
// CHECK:STDOUT:   %.8a2: type = maybe_unformed_type %OverloadValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.ec0: type = unbound_element_type %DefaultOptionalStorage.4d3, %MaybeUnformed.a08 [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.3ff: type = unbound_element_type %DefaultOptionalStorage.4d3, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.a63: type = struct_type {.value: %MaybeUnformed.a08, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.59a: <specific function> = specific_function %Optional.HasValue.7ce, @Optional.HasValue(%OptionalStorage.facet.a02) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.7d9: <specific function> = specific_function %Optional.Get.730, @Optional.Get(%OptionalStorage.facet.a02) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc27_37.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b73: %SubobjectDestroy.type = facet_value %MaybeUnformed.a08, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.7f3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b73) [concrete]
// CHECK:STDOUT:   %Destroy.facet.486: %Destroy.type = facet_value %MaybeUnformed.a08, (%DestroyImpl.impl_witness.7f3, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc27_37.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.846: %SubobjectDestroy.type = facet_value %Optional.2b7, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f6f: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.846) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a41: %Destroy.type = facet_value %Optional.2b7, (%DestroyImpl.impl_witness.f6f, %custom_witness.b80ef6.7) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.6e8: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.51e) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.db7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.6e8) [concrete]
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
// CHECK:STDOUT:   %facet_value.846: %CppRange_where.type.7b7 = facet_value %Range, (%DestroyImpl.impl_witness.db7, %custom_witness.51e, %DestroyImpl.impl_witness.d46, %custom_witness.5760f4.1, %custom_witness.d0da43.1, %DestroyImpl.impl_witness.db7, %custom_witness.51e, %custom_witness.6bd, %custom_witness.716, %custom_witness.f93, %custom_witness.090) [concrete]
// CHECK:STDOUT:   %tuple.type.9ef: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.182: %SubobjectDestroy.type = facet_value %tuple.type.9ef, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.e63: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.182) [concrete]
// CHECK:STDOUT:   %Destroy.facet.075: %Destroy.type = facet_value %tuple.type.9ef, (%DestroyImpl.impl_witness.e63, %custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.d6a: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.846) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.c63: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.846) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.5ef: %T.as_type.as.Iterate.impl.NewCursor.type.c63 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.d2b: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.846) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.04b: %T.as_type.as.Iterate.impl.Next.type.d2b = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.d6a: %Iterate_where.type.3ac = facet_value %Range, (%Iterate.impl_witness.d6a) [concrete]
// CHECK:STDOUT:   %r.patt.b9f: %pattern_type.23f = ref_binding_pattern r [concrete]
// CHECK:STDOUT:   %r.param_patt.466: %pattern_type.23f = var_param_pattern %r.patt.b9f [concrete]
// CHECK:STDOUT:   %Iterate.facet.2f9: %Iterate.type = facet_value %Range, (%Iterate.impl_witness.d6a) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.ed1: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.2f9) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.e5b: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.2f9) [concrete]
// CHECK:STDOUT:   %.57a: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.ed1, %Iterate.facet.2f9 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.5ef, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.846) [concrete]
// CHECK:STDOUT:   %.30c: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.e5b, %Iterate.facet.2f9 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.04b, @T.as_type.as.Iterate.impl.Next(%facet_value.846) [concrete]
// CHECK:STDOUT:   %complete_type.e35: <witness> = complete_type_witness %tuple.type.9ef [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .OverloadValueType = %OverloadValueType.decl
// CHECK:STDOUT:     .Range = %Range.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.b37: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.f56]
// CHECK:STDOUT:   %Core.import_ref.ecd: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.b43]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %OverloadValueType.decl: type = class_decl @OverloadValueType [concrete = constants.%OverloadValueType] {} {}
// CHECK:STDOUT:   %Core.import_ref.b0d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.b43: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = field_decl has_value, element1, %Core.import_ref.b0d [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.f45 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.f56: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = field_decl value, element0, %Core.import_ref.f45 [concrete] in {}
// CHECK:STDOUT:   %Range.decl: type = class_decl @Range [concrete = constants.%Range] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc25_17.2: %Iterate_where.type.3ac) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc25_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.af1)]
// CHECK:STDOUT:   %Iterate.facet.loc27_37.5: %Iterate.type = facet_value %R.as_type.loc25_83.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc27_37.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.4a2)]
// CHECK:STDOUT:   %.loc27_37.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc27_37.5 [symbolic = %.loc27_37.24 (constants.%.0fc)]
// CHECK:STDOUT:   %impl.elem2.loc27_37.2: @TestIterate.%.loc27_37.24 (%.0fc) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc27_37.2 (constants.%impl.elem2.e7b)]
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.3: <specific function> = specific_impl_function %impl.elem2.loc27_37.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc27_37.5) [symbolic = %specific_impl_fn.loc27_37.3 (constants.%specific_impl_fn.6ae)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc27_37.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.d4a)]
// CHECK:STDOUT:   %.loc27_37.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc27_37.5 [symbolic = %.loc27_37.25 (constants.%.7e9)]
// CHECK:STDOUT:   %impl.elem3.loc27_37.2: @TestIterate.%.loc27_37.25 (%.7e9) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc27_37.2 (constants.%impl.elem3.163)]
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.4: <specific function> = specific_impl_function %impl.elem3.loc27_37.2, @Iterate.WithSelf.Next(%Iterate.facet.loc27_37.5) [symbolic = %specific_impl_fn.loc27_37.4 (constants.%specific_impl_fn.e69)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: ref @TestIterate.%R.as_type.loc25_83.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %_.patt: %pattern_type.804 = value_binding_pattern _ [concrete = constants.%_.patt.a10]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: ref @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc27_37.1: @TestIterate.%.loc27_37.24 (%.0fc) = impl_witness_access constants.%Iterate.lookup_impl_witness.af1, element2 [symbolic = %impl.elem2.loc27_37.2 (constants.%impl.elem2.e7b)]
// CHECK:STDOUT:     %bound_method.loc27_37.1: <bound method> = bound_method %r.ref, %impl.elem2.loc27_37.1
// CHECK:STDOUT:     %Iterate.facet.loc27_37.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.af1) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %.loc27_37.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.1 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %Iterate.facet.loc27_37.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.af1) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %.loc27_37.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.2 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %specific_impl_fn.loc27_37.1: <specific function> = specific_impl_function %impl.elem2.loc27_37.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.3a9) [symbolic = %specific_impl_fn.loc27_37.3 (constants.%specific_impl_fn.6ae)]
// CHECK:STDOUT:     %bound_method.loc27_37.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc27_37.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.380) = var_storage invalid
// CHECK:STDOUT:     %.loc27_36.1: @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.380) to %var = call %bound_method.loc27_37.2(%.loc27_36.1)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc27_37.1: @TestIterate.%.loc27_37.25 (%.7e9) = impl_witness_access constants.%Iterate.lookup_impl_witness.af1, element3 [symbolic = %impl.elem3.loc27_37.2 (constants.%impl.elem3.163)]
// CHECK:STDOUT:     %bound_method.loc27_37.3: <bound method> = bound_method %r.ref, %impl.elem3.loc27_37.1
// CHECK:STDOUT:     %Iterate.facet.loc27_37.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.af1) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %.loc27_37.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.3 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %Iterate.facet.loc27_37.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.af1) [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %.loc27_37.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc27_37.4 [symbolic = %Iterate.facet.loc27_37.5 (constants.%Iterate.facet.3a9)]
// CHECK:STDOUT:     %.loc27_37.5: %Destroy.type = converted constants.%as_type.380, constants.%impl.elem1.eba [symbolic = %impl.elem1 (constants.%impl.elem1.eba)]
// CHECK:STDOUT:     %.loc27_37.6: %Destroy.type = converted constants.%as_type.380, constants.%impl.elem1.eba [symbolic = %impl.elem1 (constants.%impl.elem1.eba)]
// CHECK:STDOUT:     %specific_impl_fn.loc27_37.2: <specific function> = specific_impl_function %impl.elem3.loc27_37.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.3a9) [symbolic = %specific_impl_fn.loc27_37.4 (constants.%specific_impl_fn.e69)]
// CHECK:STDOUT:     %bound_method.loc27_37.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc27_37.2
// CHECK:STDOUT:     %.loc27_37.7: ref %Optional.2b7 = temporary_storage
// CHECK:STDOUT:     %.loc27_36.2: @TestIterate.%R.as_type.loc25_83.1 (%R.as_type) = acquire_value %r.ref
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.2b7 to %.loc27_37.7 = call %bound_method.loc27_37.4(%.loc27_36.2, %var)
// CHECK:STDOUT:     %.loc27_37.8: ref %Optional.2b7 = temporary %.loc27_37.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc27_37.9: %Optional.HasValue.type.a2e = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.HasValue.7ce]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.a2e = name_ref HasValue, %.loc27_37.9 [concrete = constants.%Optional.HasValue.7ce]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc27_37.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.HasValue.specific_fn.59a]
// CHECK:STDOUT:     %bound_method.loc27_37.5: <bound method> = bound_method %.loc27_37.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc27_37.10: %Optional.2b7 = acquire_value %.loc27_37.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc27_37.5(%.loc27_37.10)
// CHECK:STDOUT:     %.loc27_37.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc27_37.12: bool = converted %Optional.HasValue.call, %.loc27_37.11
// CHECK:STDOUT:     if %.loc27_37.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc27_37.13: %Optional.Get.type.e3f = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.Get.730]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.e3f = name_ref Get, %.loc27_37.13 [concrete = constants.%Optional.Get.730]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc27_37.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.Get.specific_fn.7d9]
// CHECK:STDOUT:     %bound_method.loc27_37.6: <bound method> = bound_method %.loc27_37.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc27_37.14: ref %OverloadValueType = temporary_storage
// CHECK:STDOUT:     %.loc27_37.15: %Optional.2b7 = acquire_value %.loc27_37.8
// CHECK:STDOUT:     %Optional.Get.call: init %OverloadValueType to %.loc27_37.14 = call %bound_method.loc27_37.6(%.loc27_37.15)
// CHECK:STDOUT:     %.loc27_37.16: ref %OverloadValueType = temporary %.loc27_37.14, %Optional.Get.call
// CHECK:STDOUT:     %.loc27_37.17: %OverloadValueType = acquire_value %.loc27_37.16
// CHECK:STDOUT:     %.loc27_14: type = splice_block %OverloadValueType.ref.loc27 [concrete = constants.%OverloadValueType] {
// CHECK:STDOUT:       %Cpp.ref.loc27: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:       %OverloadValueType.ref.loc27: type = name_ref OverloadValueType, imports.%OverloadValueType.decl [concrete = constants.%OverloadValueType]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %_: %OverloadValueType = wrapper_binding _, %.loc27_37.17
// CHECK:STDOUT:     %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:     %.loc27_37.18: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:     %.loc27_37.19: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc27_37.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc27_37.16)
// CHECK:STDOUT:     %Destroy.facet.loc27_37.3: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %.loc27_37.20: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc27_37.3 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.4: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %.loc27_37.21: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc27_37.4 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc27_37.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc27_37.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc27_37.5: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %.loc27_37.22: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc27_37.5 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %Destroy.facet.loc27_37.6: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     %.loc27_37.23: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc27_37.6 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc27_37.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc27_37.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.1(%self.param: ref %.8a2) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.2(%self.param: ref %MaybeUnformed.a08) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.4(%self.param: ref %struct_type.value.has_value.a63) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc27_37.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc27_37.2: ref %MaybeUnformed.a08 = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.a08, (constants.%DestroyImpl.impl_witness.7f3, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %.loc27_37.3: %Destroy.type = converted constants.%MaybeUnformed.a08, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.a08, (constants.%DestroyImpl.impl_witness.7f3, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %.loc27_37.4: %Destroy.type = converted constants.%MaybeUnformed.a08, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc27_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.5(%self.param: ref %DefaultOptionalStorage.4d3) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.3ff = name_ref has_value, imports.%Core.import_ref.ecd [concrete = imports.%field_decl.b43]
// CHECK:STDOUT:   %.loc27_37.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.ec0 = name_ref value, imports.%Core.import_ref.b37 [concrete = imports.%field_decl.f56]
// CHECK:STDOUT:   %.loc27_37.2: ref %MaybeUnformed.a08 = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc27_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.a08, (constants.%DestroyImpl.impl_witness.7f3, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %.loc27_37.3: %Destroy.type = converted constants.%MaybeUnformed.a08, %Destroy.facet.loc27_37.1 [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %Destroy.facet.loc27_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.a08, (constants.%DestroyImpl.impl_witness.7f3, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   %.loc27_37.4: %Destroy.type = converted constants.%MaybeUnformed.a08, %Destroy.facet.loc27_37.2 [concrete = constants.%Destroy.facet.486]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc27_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc27_37.6(%self.param: ref %Optional.2b7) {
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
// CHECK:STDOUT:   %impl.elem2: %.57a = impl_witness_access constants.%Iterate.impl_witness.d6a, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.5ef]
// CHECK:STDOUT:   %bound_method.loc37_37.1: <bound method> = bound_method %r.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc37_37.1: %CppRange_where.type.7b7 = facet_value constants.%Range, (constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %.loc37_37.1: %CppRange_where.type.7b7 = converted constants.%Range, %facet_value.loc37_37.1 [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %facet_value.loc37_37.2: %CppRange_where.type.7b7 = facet_value constants.%Range, (constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %.loc37_37.2: %CppRange_where.type.7b7 = converted constants.%Range, %facet_value.loc37_37.2 [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %specific_fn.loc37_37.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.846) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc37_37.2: <bound method> = bound_method %r.ref, %specific_fn.loc37_37.1
// CHECK:STDOUT:   %var: ref %tuple.type.9ef = var_storage invalid
// CHECK:STDOUT:   %.loc37_36.1: %Range = acquire_value %r.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.9ef to %var = call %bound_method.loc37_37.2(%.loc37_36.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.30c = impl_witness_access constants.%Iterate.impl_witness.d6a, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.04b]
// CHECK:STDOUT:   %bound_method.loc37_37.3: <bound method> = bound_method %r.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc37_37.3: %CppRange_where.type.7b7 = facet_value constants.%Range, (constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %.loc37_37.3: %CppRange_where.type.7b7 = converted constants.%Range, %facet_value.loc37_37.3 [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %facet_value.loc37_37.4: %CppRange_where.type.7b7 = facet_value constants.%Range, (constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1, constants.%custom_witness.d0da43.1, constants.%DestroyImpl.impl_witness.db7, constants.%custom_witness.51e, constants.%custom_witness.6bd, constants.%custom_witness.716, constants.%custom_witness.f93, constants.%custom_witness.090) [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %.loc37_37.4: %CppRange_where.type.7b7 = converted constants.%Range, %facet_value.loc37_37.4 [concrete = constants.%facet_value.846]
// CHECK:STDOUT:   %specific_fn.loc37_37.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.846) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc37_37.4: <bound method> = bound_method %r.ref, %specific_fn.loc37_37.2
// CHECK:STDOUT:   %.loc37_37.5: ref %Optional.2b7 = temporary_storage
// CHECK:STDOUT:   %.loc37_36.2: %Range = acquire_value %r.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.2b7 to %.loc37_37.5 = call %bound_method.loc37_37.4(%.loc37_36.2, %var)
// CHECK:STDOUT:   %.loc37_37.6: ref %Optional.2b7 = temporary %.loc37_37.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc37_37.7: %Optional.HasValue.type.a2e = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.HasValue.7ce]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.a2e = name_ref HasValue, %.loc37_37.7 [concrete = constants.%Optional.HasValue.7ce]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc37_37.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.HasValue.specific_fn.59a]
// CHECK:STDOUT:   %bound_method.loc37_37.5: <bound method> = bound_method %.loc37_37.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc37_37.8: %Optional.2b7 = acquire_value %.loc37_37.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc37_37.5(%.loc37_37.8)
// CHECK:STDOUT:   %.loc37_37.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc37_37.10: bool = converted %Optional.HasValue.call, %.loc37_37.9
// CHECK:STDOUT:   if %.loc37_37.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc37_37.11: %Optional.Get.type.e3f = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.Get.730]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.e3f = name_ref Get, %.loc37_37.11 [concrete = constants.%Optional.Get.730]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc37_37.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.a02) [concrete = constants.%Optional.Get.specific_fn.7d9]
// CHECK:STDOUT:   %bound_method.loc37_37.6: <bound method> = bound_method %.loc37_37.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc37_37.12: ref %OverloadValueType = temporary_storage
// CHECK:STDOUT:   %.loc37_37.13: %Optional.2b7 = acquire_value %.loc37_37.6
// CHECK:STDOUT:   %Optional.Get.call: init %OverloadValueType to %.loc37_37.12 = call %bound_method.loc37_37.6(%.loc37_37.13)
// CHECK:STDOUT:   %.loc37_37.14: ref %OverloadValueType = temporary %.loc37_37.12, %Optional.Get.call
// CHECK:STDOUT:   %.loc37_37.15: %OverloadValueType = acquire_value %.loc37_37.14
// CHECK:STDOUT:   %.loc37_14: type = splice_block %OverloadValueType.ref [concrete = constants.%OverloadValueType] {
// CHECK:STDOUT:     %Cpp.ref.loc37: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %OverloadValueType.ref: type = name_ref OverloadValueType, imports.%OverloadValueType.decl [concrete = constants.%OverloadValueType]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %_: %OverloadValueType = wrapper_binding _, %.loc37_37.15
// CHECK:STDOUT:   %Destroy.facet.loc37_37.1: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:   %.loc37_37.16: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc37_37.1 [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.2: %Destroy.type = facet_value constants.%OverloadValueType, (constants.%DestroyImpl.impl_witness.d46, constants.%custom_witness.5760f4.1) [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:   %.loc37_37.17: %Destroy.type = converted constants.%OverloadValueType, %Destroy.facet.loc37_37.2 [concrete = constants.%Destroy.facet.0a1]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc37_37.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc37_37.14)
// CHECK:STDOUT:   %Destroy.facet.loc37_37.3: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %.loc37_37.18: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc37_37.3 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.4: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %.loc37_37.19: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc37_37.4 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc37_37.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc37_37.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc37_37.5: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %.loc37_37.20: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc37_37.5 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.6: %Destroy.type = facet_value constants.%Optional.2b7, (constants.%DestroyImpl.impl_witness.f6f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   %.loc37_37.21: %Destroy.type = converted constants.%Optional.2b7, %Destroy.facet.loc37_37.6 [concrete = constants.%Destroy.facet.a41]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc37_37.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc37_37.6)
// CHECK:STDOUT:   %Destroy.facet.loc37_37.7: %Destroy.type = facet_value constants.%tuple.type.9ef, (constants.%DestroyImpl.impl_witness.e63, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.075]
// CHECK:STDOUT:   %.loc37_37.22: %Destroy.type = converted constants.%tuple.type.9ef, %Destroy.facet.loc37_37.7 [concrete = constants.%Destroy.facet.075]
// CHECK:STDOUT:   %Destroy.facet.loc37_37.8: %Destroy.type = facet_value constants.%tuple.type.9ef, (constants.%DestroyImpl.impl_witness.e63, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.075]
// CHECK:STDOUT:   %.loc37_37.23: %Destroy.type = converted constants.%tuple.type.9ef, %Destroy.facet.loc37_37.8 [concrete = constants.%Destroy.facet.075]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc37_37.4: init %empty_tuple.type = call %SelfDestruct.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc25_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc25_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc25_83.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.9a68
// CHECK:STDOUT:   %r.patt.loc25_81.2 => constants.%r.patt.240
// CHECK:STDOUT:   %r.param_patt.loc25_76.2 => constants.%r.param_patt.5d8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.d6a) {
// CHECK:STDOUT:   %R.patt.loc25_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc25_17.1 => constants.%facet_value.d6a
// CHECK:STDOUT:   %R.as_type.loc25_83.1 => constants.%Range
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.23f
// CHECK:STDOUT:   %r.patt.loc25_81.2 => constants.%r.patt.b9f
// CHECK:STDOUT:   %r.param_patt.loc25_76.2 => constants.%r.param_patt.466
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc25 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.d6a
// CHECK:STDOUT:   %Iterate.facet.loc27_37.5 => constants.%Iterate.facet.2f9
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.ed1
// CHECK:STDOUT:   %.loc27_37.24 => constants.%.57a
// CHECK:STDOUT:   %impl.elem2.loc27_37.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.5ef
// CHECK:STDOUT:   %specific_impl_fn.loc27_37.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.075
// CHECK:STDOUT:   %as_type => constants.%tuple.type.9ef
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.e35
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.e5b
// CHECK:STDOUT:   %.loc27_37.25 => constants.%.30c
// CHECK:STDOUT:   %impl.elem3.loc27_37.2 => constants.%T.as_type.as.Iterate.impl.Next.04b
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc20_53.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.8df: %SubobjectDestroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.83c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.8df) [concrete]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.type.10d: type = fn_type @Float.as.Copy.impl.Op, @Float.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.b79: %Float.as.Copy.impl.Op.type.10d = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.8b6: <witness> = impl_witness imports.%Copy.impl_witness_table.624, @Float.as.Copy.impl(%int_64) [concrete]
// CHECK:STDOUT:   %facet_value.0a7: %facet_type.bb3 = facet_value %f64.761, (%DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3, %Copy.impl_witness.8b6) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.87b: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.0a7> [concrete]
// CHECK:STDOUT:   %pattern_type.323: type = pattern_type %Iterate_where.type.87b [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.323 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.87b = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.16d: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.e4e: %pattern_type.16d = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.d13: %pattern_type.16d = wrapper_binding_pattern r, %r.param_patt.e4e [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.667 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.9a5: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.5fd: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.9a5) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.f66: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.837: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %.423: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.f66, %Iterate.facet.5fd [symbolic]
// CHECK:STDOUT:   %impl.elem2.5ef: %.423 = impl_witness_access %Iterate.lookup_impl_witness.9a5, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.365: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.9a5, element1 [symbolic]
// CHECK:STDOUT:   %as_type.e34: type = facet_access_type %impl.elem1.365 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.2e3: <specific function> = specific_impl_function %impl.elem2.5ef, @Iterate.WithSelf.NewCursor(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %.1e2: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.837, %Iterate.facet.5fd [symbolic]
// CHECK:STDOUT:   %impl.elem3.fae: %.1e2 = impl_witness_access %Iterate.lookup_impl_witness.9a5, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.b62: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.0a7) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.e6a: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.0a7) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.5d3: %OptionalStorage.type = facet_value %f64.761, (%OptionalStorage.impl_witness.e6a) [concrete]
// CHECK:STDOUT:   %Optional.afe: type = class_type @Optional, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.58c: <specific function> = specific_impl_function %impl.elem3.fae, @Iterate.WithSelf.Next(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.abd: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.840: %Optional.HasValue.type.abd = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.299: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.Get.9d4: %Optional.Get.type.299 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.2f1: %Destroy.type = facet_value %f64.761, (%DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.b0f: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.2f1) [concrete]
// CHECK:STDOUT:   %.ecc: type = maybe_unformed_type %f64.761 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.b92: type = struct_type {.value: %MaybeUnformed.b0f, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.9f0: <specific function> = specific_function %Optional.HasValue.840, @Optional.HasValue(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.7b6: <specific function> = specific_function %Optional.Get.9d4, @Optional.Get(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.aa4: type = facet_type <@AddAssignWith, @AddAssignWith(%f64.761)> [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.b11: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.4f5: %Float.as.AddAssignWith.impl.Op.type.b11 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.85f: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet: %AddAssignWith.type.aa4 = facet_value %f64.761, (%AddAssignWith.impl_witness.85f) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.8be: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%f64.761, %AddAssignWith.facet) [concrete]
// CHECK:STDOUT:   %.a93: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.8be, %AddAssignWith.facet [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.19e: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.c20: %Float.as.AddAssignWith.impl.Op.type.19e = struct_value () [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Float.as.AddAssignWith.impl.Op.c20, @Float.as.AddAssignWith.impl.Op(%int_64) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.bbe: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.1fc) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.363: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.bbe) [concrete]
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
// CHECK:STDOUT:   %facet_value.9b0: %CppRange_where.type.7b7 = facet_value %ConstRange, (%DestroyImpl.impl_witness.363, %custom_witness.1fc, %DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3, %Copy.impl_witness.8b6, %DestroyImpl.impl_witness.363, %custom_witness.1fc, %custom_witness.f6f, %custom_witness.393, %custom_witness.eb7, %custom_witness.5d5) [concrete]
// CHECK:STDOUT:   %tuple.type.005: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.84e: %SubobjectDestroy.type = facet_value %tuple.type.005, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.3e9: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.84e) [concrete]
// CHECK:STDOUT:   %Destroy.facet.1e5: %Destroy.type = facet_value %tuple.type.005, (%DestroyImpl.impl_witness.3e9, %custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.6fa: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.9b0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.9fc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.9b0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.1af: %T.as_type.as.Iterate.impl.NewCursor.type.9fc = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.66e: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.9b0) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.264: %T.as_type.as.Iterate.impl.Next.type.66e = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.a2a: %Iterate_where.type.87b = facet_value %ConstRange, (%Iterate.impl_witness.6fa) [concrete]
// CHECK:STDOUT:   %r.param_patt.a73: %pattern_type.025 = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.0b5: %pattern_type.025 = wrapper_binding_pattern r, %r.param_patt.a73 [concrete]
// CHECK:STDOUT:   %Iterate.facet.01a: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.6fa) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.ac0: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.01a) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.9d8: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.01a) [concrete]
// CHECK:STDOUT:   %.c3f: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.ac0, %Iterate.facet.01a [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.1af, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.9b0) [concrete]
// CHECK:STDOUT:   %.4b2: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.9d8, %Iterate.facet.01a [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.264, @T.as_type.as.Iterate.impl.Next(%facet_value.9b0) [concrete]
// CHECK:STDOUT:   %complete_type.320: <witness> = complete_type_witness %tuple.type.005 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.e97: @Float.as.Copy.impl.%Float.as.Copy.impl.Op.type (%Float.as.Copy.impl.Op.type.10d) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.Copy.impl.%Float.as.Copy.impl.Op (constants.%Float.as.Copy.impl.Op.b79)]
// CHECK:STDOUT:   %Copy.impl_witness_table.624 = impl_witness_table (%Core.import_ref.e97), @Float.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.73d: @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op.type (%Float.as.AddAssignWith.impl.Op.type.b11) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op (constants.%Float.as.AddAssignWith.impl.Op.4f5)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.73d), @Float.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc20_17.2: %Iterate_where.type.87b) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc20_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.9a5)]
// CHECK:STDOUT:   %Iterate.facet.loc24_19.5: %Iterate.type = facet_value %R.as_type.loc20_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc24_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.f66)]
// CHECK:STDOUT:   %.loc24_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc24_19.5 [symbolic = %.loc24_19.17 (constants.%.423)]
// CHECK:STDOUT:   %impl.elem2.loc24_19.2: @TestIterate.%.loc24_19.17 (%.423) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc24_19.2 (constants.%impl.elem2.5ef)]
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.3: <specific function> = specific_impl_function %impl.elem2.loc24_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc24_19.5) [symbolic = %specific_impl_fn.loc24_19.3 (constants.%specific_impl_fn.2e3)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc24_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.837)]
// CHECK:STDOUT:   %.loc24_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc24_19.5 [symbolic = %.loc24_19.18 (constants.%.1e2)]
// CHECK:STDOUT:   %impl.elem3.loc24_19.2: @TestIterate.%.loc24_19.18 (%.1e2) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc24_19.2 (constants.%impl.elem3.fae)]
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.4: <specific function> = specific_impl_function %impl.elem3.loc24_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc24_19.5) [symbolic = %specific_impl_fn.loc24_19.4 (constants.%specific_impl_fn.58c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc20_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc20_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc24_19.1: @TestIterate.%.loc24_19.17 (%.423) = impl_witness_access constants.%Iterate.lookup_impl_witness.9a5, element2 [symbolic = %impl.elem2.loc24_19.2 (constants.%impl.elem2.5ef)]
// CHECK:STDOUT:     %bound_method.loc24_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc24_19.1
// CHECK:STDOUT:     %Iterate.facet.loc24_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc24_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.1 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %Iterate.facet.loc24_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc24_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.2 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %specific_impl_fn.loc24_19.1: <specific function> = specific_impl_function %impl.elem2.loc24_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.5fd) [symbolic = %specific_impl_fn.loc24_19.3 (constants.%specific_impl_fn.2e3)]
// CHECK:STDOUT:     %bound_method.loc24_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc24_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.e34) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.e34) to %var = call %bound_method.loc24_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc24_19.1: @TestIterate.%.loc24_19.18 (%.1e2) = impl_witness_access constants.%Iterate.lookup_impl_witness.9a5, element3 [symbolic = %impl.elem3.loc24_19.2 (constants.%impl.elem3.fae)]
// CHECK:STDOUT:     %bound_method.loc24_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc24_19.1
// CHECK:STDOUT:     %Iterate.facet.loc24_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc24_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.3 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %Iterate.facet.loc24_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc24_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc24_19.4 [symbolic = %Iterate.facet.loc24_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc24_19.5: %Destroy.type = converted constants.%as_type.e34, constants.%impl.elem1.365 [symbolic = %impl.elem1 (constants.%impl.elem1.365)]
// CHECK:STDOUT:     %.loc24_19.6: %Destroy.type = converted constants.%as_type.e34, constants.%impl.elem1.365 [symbolic = %impl.elem1 (constants.%impl.elem1.365)]
// CHECK:STDOUT:     %specific_impl_fn.loc24_19.2: <specific function> = specific_impl_function %impl.elem3.loc24_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.5fd) [symbolic = %specific_impl_fn.loc24_19.4 (constants.%specific_impl_fn.58c)]
// CHECK:STDOUT:     %bound_method.loc24_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc24_19.2
// CHECK:STDOUT:     %.loc24_19.7: ref %Optional.afe = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.afe to %.loc24_19.7 = call %bound_method.loc24_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc24_19.8: ref %Optional.afe = temporary %.loc24_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc24_19.9: %Optional.HasValue.type.abd = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.abd = name_ref HasValue, %.loc24_19.9 [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc24_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.specific_fn.9f0]
// CHECK:STDOUT:     %bound_method.loc24_19.5: <bound method> = bound_method %.loc24_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc24_19.10: %Optional.afe = acquire_value %.loc24_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc24_19.5(%.loc24_19.10)
// CHECK:STDOUT:     %.loc24_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc24_19.12: bool = converted %Optional.HasValue.call, %.loc24_19.11
// CHECK:STDOUT:     if %.loc24_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc24_19.13: %Optional.Get.type.299 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.299 = name_ref Get, %.loc24_19.13 [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc24_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.specific_fn.7b6]
// CHECK:STDOUT:     %bound_method.loc24_19.6: <bound method> = bound_method %.loc24_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc24_19.14: %Optional.afe = acquire_value %.loc24_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %f64.761 = call %bound_method.loc24_19.6(%.loc24_19.14)
// CHECK:STDOUT:     %.loc24_19.15: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc24_19.16: %f64.761 = converted %Optional.Get.call, %.loc24_19.15
// CHECK:STDOUT:     %f64.loc24: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:     %i: %f64.761 = wrapper_binding i, %.loc24_19.16
// CHECK:STDOUT:     %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc25: %.a93 = impl_witness_access constants.%AddAssignWith.impl_witness.85f, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.c20]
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
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.2(%self.param: ref %MaybeUnformed.b0f) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.4(%self.param: ref %struct_type.value.has_value.b92) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.5(%self.param: ref %DefaultOptionalStorage.b62) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc24_19.6(%self.param: ref %Optional.afe) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%c.param: %ConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %c.ref: %ConstRange = name_ref c, %c
// CHECK:STDOUT:   %impl.elem2: %.c3f = impl_witness_access constants.%Iterate.impl_witness.6fa, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.1af]
// CHECK:STDOUT:   %bound_method.loc38_19.1: <bound method> = bound_method %c.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc38_19.1: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %.loc38_19.1: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc38_19.1 [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %facet_value.loc38_19.2: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %.loc38_19.2: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc38_19.2 [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %specific_fn.loc38_19.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.9b0) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc38_19.2: <bound method> = bound_method %c.ref, %specific_fn.loc38_19.1
// CHECK:STDOUT:   %var: ref %tuple.type.005 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.005 to %var = call %bound_method.loc38_19.2(%c.ref)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.4b2 = impl_witness_access constants.%Iterate.impl_witness.6fa, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.264]
// CHECK:STDOUT:   %bound_method.loc38_19.3: <bound method> = bound_method %c.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc38_19.3: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %.loc38_19.3: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc38_19.3 [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %facet_value.loc38_19.4: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.363, constants.%custom_witness.1fc, constants.%custom_witness.f6f, constants.%custom_witness.393, constants.%custom_witness.eb7, constants.%custom_witness.5d5) [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %.loc38_19.4: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc38_19.4 [concrete = constants.%facet_value.9b0]
// CHECK:STDOUT:   %specific_fn.loc38_19.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.9b0) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc38_19.4: <bound method> = bound_method %c.ref, %specific_fn.loc38_19.2
// CHECK:STDOUT:   %.loc38_19.5: ref %Optional.afe = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.afe to %.loc38_19.5 = call %bound_method.loc38_19.4(%c.ref, %var)
// CHECK:STDOUT:   %.loc38_19.6: ref %Optional.afe = temporary %.loc38_19.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc38_19.7: %Optional.HasValue.type.abd = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.abd = name_ref HasValue, %.loc38_19.7 [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc38_19.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.specific_fn.9f0]
// CHECK:STDOUT:   %bound_method.loc38_19.5: <bound method> = bound_method %.loc38_19.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc38_19.8: %Optional.afe = acquire_value %.loc38_19.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc38_19.5(%.loc38_19.8)
// CHECK:STDOUT:   %.loc38_19.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc38_19.10: bool = converted %Optional.HasValue.call, %.loc38_19.9
// CHECK:STDOUT:   if %.loc38_19.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc38_19.11: %Optional.Get.type.299 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.299 = name_ref Get, %.loc38_19.11 [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc38_19.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.specific_fn.7b6]
// CHECK:STDOUT:   %bound_method.loc38_19.6: <bound method> = bound_method %.loc38_19.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc38_19.12: %Optional.afe = acquire_value %.loc38_19.6
// CHECK:STDOUT:   %Optional.Get.call: init %f64.761 = call %bound_method.loc38_19.6(%.loc38_19.12)
// CHECK:STDOUT:   %.loc38_19.13: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:   %.loc38_19.14: %f64.761 = converted %Optional.Get.call, %.loc38_19.13
// CHECK:STDOUT:   %f64.loc38: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %i: %f64.761 = wrapper_binding i, %.loc38_19.14
// CHECK:STDOUT:   %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:   %impl.elem0.loc39: %.a93 = impl_witness_access constants.%AddAssignWith.impl_witness.85f, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.c20]
// CHECK:STDOUT:   %bound_method.loc39_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc39
// CHECK:STDOUT:   %specific_fn.loc39: <specific function> = specific_function %impl.elem0.loc39, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc39_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc39
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc39_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc38_19.1: %Destroy.type = facet_value constants.%tuple.type.005, (constants.%DestroyImpl.impl_witness.3e9, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.1e5]
// CHECK:STDOUT:   %.loc38_19.15: %Destroy.type = converted constants.%tuple.type.005, %Destroy.facet.loc38_19.1 [concrete = constants.%Destroy.facet.1e5]
// CHECK:STDOUT:   %Destroy.facet.loc38_19.2: %Destroy.type = facet_value constants.%tuple.type.005, (constants.%DestroyImpl.impl_witness.3e9, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.1e5]
// CHECK:STDOUT:   %.loc38_19.16: %Destroy.type = converted constants.%tuple.type.005, %Destroy.facet.loc38_19.2 [concrete = constants.%Destroy.facet.1e5]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc20_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc20_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc20_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.16d
// CHECK:STDOUT:   %r.param_patt.loc20_59.2 => constants.%r.param_patt.e4e
// CHECK:STDOUT:   %r.patt.loc20_59.2 => constants.%r.patt.d13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.a2a) {
// CHECK:STDOUT:   %R.patt.loc20_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc20_17.1 => constants.%facet_value.a2a
// CHECK:STDOUT:   %R.as_type.loc20_61.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.025
// CHECK:STDOUT:   %r.param_patt.loc20_59.2 => constants.%r.param_patt.a73
// CHECK:STDOUT:   %r.patt.loc20_59.2 => constants.%r.patt.0b5
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc20 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.6fa
// CHECK:STDOUT:   %Iterate.facet.loc24_19.5 => constants.%Iterate.facet.01a
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.ac0
// CHECK:STDOUT:   %.loc24_19.17 => constants.%.c3f
// CHECK:STDOUT:   %impl.elem2.loc24_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.1af
// CHECK:STDOUT:   %specific_impl_fn.loc24_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.1e5
// CHECK:STDOUT:   %as_type => constants.%tuple.type.005
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.320
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.9d8
// CHECK:STDOUT:   %.loc24_19.18 => constants.%.4b2
// CHECK:STDOUT:   %impl.elem3.loc24_19.2 => constants.%T.as_type.as.Iterate.impl.Next.264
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %N.fe9: Core.IntLiteral = symbolic_binding N, 0 [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.667: type = pattern_type %f64.761 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc64_53.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.8df: %SubobjectDestroy.type = facet_value %f64.761, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.83c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.8df) [concrete]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.type.10d: type = fn_type @Float.as.Copy.impl.Op, @Float.as.Copy.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.Copy.impl.Op.b79: %Float.as.Copy.impl.Op.type.10d = struct_value () [symbolic]
// CHECK:STDOUT:   %Copy.impl_witness.8b6: <witness> = impl_witness imports.%Copy.impl_witness_table.624, @Float.as.Copy.impl(%int_64) [concrete]
// CHECK:STDOUT:   %facet_value.0a7: %facet_type.bb3 = facet_value %f64.761, (%DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3, %Copy.impl_witness.8b6) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.87b: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.0a7> [concrete]
// CHECK:STDOUT:   %pattern_type.323: type = pattern_type %Iterate_where.type.87b [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.323 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.87b = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.16d: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.e4e: %pattern_type.16d = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.d13: %pattern_type.16d = wrapper_binding_pattern r, %r.param_patt.e4e [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.667 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.9a5: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.5fd: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.9a5) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.f66: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.837: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %.423: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.f66, %Iterate.facet.5fd [symbolic]
// CHECK:STDOUT:   %impl.elem2.5ef: %.423 = impl_witness_access %Iterate.lookup_impl_witness.9a5, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.365: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.9a5, element1 [symbolic]
// CHECK:STDOUT:   %as_type.e34: type = facet_access_type %impl.elem1.365 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.2e3: <specific function> = specific_impl_function %impl.elem2.5ef, @Iterate.WithSelf.NewCursor(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %.1e2: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.837, %Iterate.facet.5fd [symbolic]
// CHECK:STDOUT:   %impl.elem3.fae: %.1e2 = impl_witness_access %Iterate.lookup_impl_witness.9a5, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.b62: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.0a7) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.e6a: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.0a7) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.5d3: %OptionalStorage.type = facet_value %f64.761, (%OptionalStorage.impl_witness.e6a) [concrete]
// CHECK:STDOUT:   %Optional.afe: type = class_type @Optional, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.58c: <specific function> = specific_impl_function %impl.elem3.fae, @Iterate.WithSelf.Next(%Iterate.facet.5fd) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.abd: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.840: %Optional.HasValue.type.abd = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.299: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.Get.9d4: %Optional.Get.type.299 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.2f1: %Destroy.type = facet_value %f64.761, (%DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.b0f: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.2f1) [concrete]
// CHECK:STDOUT:   %.ecc: type = maybe_unformed_type %f64.761 [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.b92: type = struct_type {.value: %MaybeUnformed.b0f, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.9f0: <specific function> = specific_function %Optional.HasValue.840, @Optional.HasValue(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.7b6: <specific function> = specific_function %Optional.Get.9d4, @Optional.Get(%OptionalStorage.facet.5d3) [concrete]
// CHECK:STDOUT:   %AddAssignWith.type.aa4: type = facet_type <@AddAssignWith, @AddAssignWith(%f64.761)> [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.b11: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%N.fe9) [symbolic]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.4f5: %Float.as.AddAssignWith.impl.Op.type.b11 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.impl_witness.85f: <witness> = impl_witness imports.%AddAssignWith.impl_witness_table, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet: %AddAssignWith.type.aa4 = facet_value %f64.761, (%AddAssignWith.impl_witness.85f) [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.8be: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%f64.761, %AddAssignWith.facet) [concrete]
// CHECK:STDOUT:   %.a93: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.8be, %AddAssignWith.facet [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.type.19e: type = fn_type @Float.as.AddAssignWith.impl.Op, @Float.as.AddAssignWith.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.c20: %Float.as.AddAssignWith.impl.Op.type.19e = struct_value () [concrete]
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.specific_fn: <specific function> = specific_function %Float.as.AddAssignWith.impl.Op.c20, @Float.as.AddAssignWith.impl.Op(%int_64) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.84e: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.f01) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.ca3: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.84e) [concrete]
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
// CHECK:STDOUT:   %facet_value.291: %CppRange_where.type.7b7 = facet_value %MutableRange, (%DestroyImpl.impl_witness.ca3, %custom_witness.f01, %DestroyImpl.impl_witness.83c, %custom_witness.b80ef6.3, %Copy.impl_witness.8b6, %DestroyImpl.impl_witness.ca3, %custom_witness.f01, %custom_witness.0a8, %custom_witness.491, %custom_witness.068, %custom_witness.902) [concrete]
// CHECK:STDOUT:   %tuple.type.dd0: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.10: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.10: %SubobjectDestroy.WithSelf.Op.type.6870fd.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.10: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.10), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.259: %SubobjectDestroy.type = facet_value %tuple.type.dd0, (%custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.c79: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.259) [concrete]
// CHECK:STDOUT:   %Destroy.facet.61e: %Destroy.type = facet_value %tuple.type.dd0, (%DestroyImpl.impl_witness.c79, %custom_witness.b80ef6.10) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.127: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.291) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.2cf: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.291) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.2d3: %T.as_type.as.Iterate.impl.NewCursor.type.2cf = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.4d6: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.291) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.988: %T.as_type.as.Iterate.impl.Next.type.4d6 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.88c: %Iterate_where.type.87b = facet_value %MutableRange, (%Iterate.impl_witness.127) [concrete]
// CHECK:STDOUT:   %r.param_patt.aeb: %pattern_type.992 = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.892: %pattern_type.992 = wrapper_binding_pattern r, %r.param_patt.aeb [concrete]
// CHECK:STDOUT:   %Iterate.facet.740: %Iterate.type = facet_value %MutableRange, (%Iterate.impl_witness.127) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.83d: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.740) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.528: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.740) [concrete]
// CHECK:STDOUT:   %.844: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.83d, %Iterate.facet.740 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.2d3, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.291) [concrete]
// CHECK:STDOUT:   %.c1c: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.528, %Iterate.facet.740 [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.988, @T.as_type.as.Iterate.impl.Next(%facet_value.291) [concrete]
// CHECK:STDOUT:   %complete_type.843: <witness> = complete_type_witness %tuple.type.dd0 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.e97: @Float.as.Copy.impl.%Float.as.Copy.impl.Op.type (%Float.as.Copy.impl.Op.type.10d) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.Copy.impl.%Float.as.Copy.impl.Op (constants.%Float.as.Copy.impl.Op.b79)]
// CHECK:STDOUT:   %Copy.impl_witness_table.624 = impl_witness_table (%Core.import_ref.e97), @Float.as.Copy.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.73d: @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op.type (%Float.as.AddAssignWith.impl.Op.type.b11) = import_ref Core//prelude/types/float, loc{{\d+_\d+}}, loaded [symbolic = @Float.as.AddAssignWith.impl.%Float.as.AddAssignWith.impl.Op (constants.%Float.as.AddAssignWith.impl.Op.4f5)]
// CHECK:STDOUT:   %AddAssignWith.impl_witness_table = impl_witness_table (%Core.import_ref.73d), @Float.as.AddAssignWith.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc64_17.2: %Iterate_where.type.87b) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc64_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.9a5)]
// CHECK:STDOUT:   %Iterate.facet.loc68_19.5: %Iterate.type = facet_value %R.as_type.loc64_61.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc68_19.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.f66)]
// CHECK:STDOUT:   %.loc68_19.17: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc68_19.5 [symbolic = %.loc68_19.17 (constants.%.423)]
// CHECK:STDOUT:   %impl.elem2.loc68_19.2: @TestIterate.%.loc68_19.17 (%.423) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc68_19.2 (constants.%impl.elem2.5ef)]
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.3: <specific function> = specific_impl_function %impl.elem2.loc68_19.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc68_19.5) [symbolic = %specific_impl_fn.loc68_19.3 (constants.%specific_impl_fn.2e3)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc68_19.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.837)]
// CHECK:STDOUT:   %.loc68_19.18: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc68_19.5 [symbolic = %.loc68_19.18 (constants.%.1e2)]
// CHECK:STDOUT:   %impl.elem3.loc68_19.2: @TestIterate.%.loc68_19.18 (%.1e2) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc68_19.2 (constants.%impl.elem3.fae)]
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.4: <specific function> = specific_impl_function %impl.elem3.loc68_19.2, @Iterate.WithSelf.Next(%Iterate.facet.loc68_19.5) [symbolic = %specific_impl_fn.loc68_19.4 (constants.%specific_impl_fn.58c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc64_61.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc64_61.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc68_19.1: @TestIterate.%.loc68_19.17 (%.423) = impl_witness_access constants.%Iterate.lookup_impl_witness.9a5, element2 [symbolic = %impl.elem2.loc68_19.2 (constants.%impl.elem2.5ef)]
// CHECK:STDOUT:     %bound_method.loc68_19.1: <bound method> = bound_method %r.ref, %impl.elem2.loc68_19.1
// CHECK:STDOUT:     %Iterate.facet.loc68_19.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc68_19.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.1 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %Iterate.facet.loc68_19.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc68_19.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.2 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %specific_impl_fn.loc68_19.1: <specific function> = specific_impl_function %impl.elem2.loc68_19.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.5fd) [symbolic = %specific_impl_fn.loc68_19.3 (constants.%specific_impl_fn.2e3)]
// CHECK:STDOUT:     %bound_method.loc68_19.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc68_19.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.e34) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.e34) to %var = call %bound_method.loc68_19.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc68_19.1: @TestIterate.%.loc68_19.18 (%.1e2) = impl_witness_access constants.%Iterate.lookup_impl_witness.9a5, element3 [symbolic = %impl.elem3.loc68_19.2 (constants.%impl.elem3.fae)]
// CHECK:STDOUT:     %bound_method.loc68_19.3: <bound method> = bound_method %r.ref, %impl.elem3.loc68_19.1
// CHECK:STDOUT:     %Iterate.facet.loc68_19.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc68_19.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.3 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %Iterate.facet.loc68_19.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.9a5) [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc68_19.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc68_19.4 [symbolic = %Iterate.facet.loc68_19.5 (constants.%Iterate.facet.5fd)]
// CHECK:STDOUT:     %.loc68_19.5: %Destroy.type = converted constants.%as_type.e34, constants.%impl.elem1.365 [symbolic = %impl.elem1 (constants.%impl.elem1.365)]
// CHECK:STDOUT:     %.loc68_19.6: %Destroy.type = converted constants.%as_type.e34, constants.%impl.elem1.365 [symbolic = %impl.elem1 (constants.%impl.elem1.365)]
// CHECK:STDOUT:     %specific_impl_fn.loc68_19.2: <specific function> = specific_impl_function %impl.elem3.loc68_19.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.5fd) [symbolic = %specific_impl_fn.loc68_19.4 (constants.%specific_impl_fn.58c)]
// CHECK:STDOUT:     %bound_method.loc68_19.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc68_19.2
// CHECK:STDOUT:     %.loc68_19.7: ref %Optional.afe = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.afe to %.loc68_19.7 = call %bound_method.loc68_19.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc68_19.8: ref %Optional.afe = temporary %.loc68_19.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc68_19.9: %Optional.HasValue.type.abd = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.abd = name_ref HasValue, %.loc68_19.9 [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc68_19.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.specific_fn.9f0]
// CHECK:STDOUT:     %bound_method.loc68_19.5: <bound method> = bound_method %.loc68_19.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc68_19.10: %Optional.afe = acquire_value %.loc68_19.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc68_19.5(%.loc68_19.10)
// CHECK:STDOUT:     %.loc68_19.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc68_19.12: bool = converted %Optional.HasValue.call, %.loc68_19.11
// CHECK:STDOUT:     if %.loc68_19.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc68_19.13: %Optional.Get.type.299 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.299 = name_ref Get, %.loc68_19.13 [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc68_19.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.specific_fn.7b6]
// CHECK:STDOUT:     %bound_method.loc68_19.6: <bound method> = bound_method %.loc68_19.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc68_19.14: %Optional.afe = acquire_value %.loc68_19.8
// CHECK:STDOUT:     %Optional.Get.call: init %f64.761 = call %bound_method.loc68_19.6(%.loc68_19.14)
// CHECK:STDOUT:     %.loc68_19.15: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:     %.loc68_19.16: %f64.761 = converted %Optional.Get.call, %.loc68_19.15
// CHECK:STDOUT:     %f64.loc68: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:     %i: %f64.761 = wrapper_binding i, %.loc68_19.16
// CHECK:STDOUT:     %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:     %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:     %impl.elem0.loc69: %.a93 = impl_witness_access constants.%AddAssignWith.impl_witness.85f, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.c20]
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
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.2(%self.param: ref %MaybeUnformed.b0f) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.4(%self.param: ref %struct_type.value.has_value.b92) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.5(%self.param: ref %DefaultOptionalStorage.b62) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc68_19.6(%self.param: ref %Optional.afe) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%m.param: ref %MutableRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.667 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %m.ref: ref %MutableRange = name_ref m, %m
// CHECK:STDOUT:   %impl.elem2: %.844 = impl_witness_access constants.%Iterate.impl_witness.127, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.2d3]
// CHECK:STDOUT:   %bound_method.loc82_19.1: <bound method> = bound_method %m.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc82_19.1: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %.loc82_19.1: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc82_19.1 [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %facet_value.loc82_19.2: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %.loc82_19.2: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc82_19.2 [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %specific_fn.loc82_19.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.291) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc82_19.2: <bound method> = bound_method %m.ref, %specific_fn.loc82_19.1
// CHECK:STDOUT:   %var: ref %tuple.type.dd0 = var_storage invalid
// CHECK:STDOUT:   %.loc82_18.1: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.dd0 to %var = call %bound_method.loc82_19.2(%.loc82_18.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.c1c = impl_witness_access constants.%Iterate.impl_witness.127, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.988]
// CHECK:STDOUT:   %bound_method.loc82_19.3: <bound method> = bound_method %m.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc82_19.3: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %.loc82_19.3: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc82_19.3 [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %facet_value.loc82_19.4: %CppRange_where.type.7b7 = facet_value constants.%MutableRange, (constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%DestroyImpl.impl_witness.83c, constants.%custom_witness.b80ef6.3, constants.%Copy.impl_witness.8b6, constants.%DestroyImpl.impl_witness.ca3, constants.%custom_witness.f01, constants.%custom_witness.0a8, constants.%custom_witness.491, constants.%custom_witness.068, constants.%custom_witness.902) [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %.loc82_19.4: %CppRange_where.type.7b7 = converted constants.%MutableRange, %facet_value.loc82_19.4 [concrete = constants.%facet_value.291]
// CHECK:STDOUT:   %specific_fn.loc82_19.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.291) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc82_19.4: <bound method> = bound_method %m.ref, %specific_fn.loc82_19.2
// CHECK:STDOUT:   %.loc82_19.5: ref %Optional.afe = temporary_storage
// CHECK:STDOUT:   %.loc82_18.2: %MutableRange = acquire_value %m.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.afe to %.loc82_19.5 = call %bound_method.loc82_19.4(%.loc82_18.2, %var)
// CHECK:STDOUT:   %.loc82_19.6: ref %Optional.afe = temporary %.loc82_19.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc82_19.7: %Optional.HasValue.type.abd = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.abd = name_ref HasValue, %.loc82_19.7 [concrete = constants.%Optional.HasValue.840]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc82_19.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.HasValue.specific_fn.9f0]
// CHECK:STDOUT:   %bound_method.loc82_19.5: <bound method> = bound_method %.loc82_19.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc82_19.8: %Optional.afe = acquire_value %.loc82_19.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc82_19.5(%.loc82_19.8)
// CHECK:STDOUT:   %.loc82_19.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc82_19.10: bool = converted %Optional.HasValue.call, %.loc82_19.9
// CHECK:STDOUT:   if %.loc82_19.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc82_19.11: %Optional.Get.type.299 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.299 = name_ref Get, %.loc82_19.11 [concrete = constants.%Optional.Get.9d4]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc82_19.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.5d3) [concrete = constants.%Optional.Get.specific_fn.7b6]
// CHECK:STDOUT:   %bound_method.loc82_19.6: <bound method> = bound_method %.loc82_19.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc82_19.12: %Optional.afe = acquire_value %.loc82_19.6
// CHECK:STDOUT:   %Optional.Get.call: init %f64.761 = call %bound_method.loc82_19.6(%.loc82_19.12)
// CHECK:STDOUT:   %.loc82_19.13: %f64.761 = value_of_initializer %Optional.Get.call
// CHECK:STDOUT:   %.loc82_19.14: %f64.761 = converted %Optional.Get.call, %.loc82_19.13
// CHECK:STDOUT:   %f64.loc82: type = type_literal constants.%f64.761 [concrete = constants.%f64.761]
// CHECK:STDOUT:   %i: %f64.761 = wrapper_binding i, %.loc82_19.14
// CHECK:STDOUT:   %sum.ref: ref %f64.761 = name_ref sum, %sum
// CHECK:STDOUT:   %i.ref: %f64.761 = name_ref i, %i
// CHECK:STDOUT:   %impl.elem0.loc83: %.a93 = impl_witness_access constants.%AddAssignWith.impl_witness.85f, element0 [concrete = constants.%Float.as.AddAssignWith.impl.Op.c20]
// CHECK:STDOUT:   %bound_method.loc83_9.1: <bound method> = bound_method %sum.ref, %impl.elem0.loc83
// CHECK:STDOUT:   %specific_fn.loc83: <specific function> = specific_function %impl.elem0.loc83, @Float.as.AddAssignWith.impl.Op(constants.%int_64) [concrete = constants.%Float.as.AddAssignWith.impl.Op.specific_fn]
// CHECK:STDOUT:   %bound_method.loc83_9.2: <bound method> = bound_method %sum.ref, %specific_fn.loc83
// CHECK:STDOUT:   %Float.as.AddAssignWith.impl.Op.call: init %empty_tuple.type = call %bound_method.loc83_9.2(%sum.ref, %i.ref)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc82_19.1: %Destroy.type = facet_value constants.%tuple.type.dd0, (constants.%DestroyImpl.impl_witness.c79, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.61e]
// CHECK:STDOUT:   %.loc82_19.15: %Destroy.type = converted constants.%tuple.type.dd0, %Destroy.facet.loc82_19.1 [concrete = constants.%Destroy.facet.61e]
// CHECK:STDOUT:   %Destroy.facet.loc82_19.2: %Destroy.type = facet_value constants.%tuple.type.dd0, (constants.%DestroyImpl.impl_witness.c79, constants.%custom_witness.b80ef6.10) [concrete = constants.%Destroy.facet.61e]
// CHECK:STDOUT:   %.loc82_19.16: %Destroy.type = converted constants.%tuple.type.dd0, %Destroy.facet.loc82_19.2 [concrete = constants.%Destroy.facet.61e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc64_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc64_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc64_61.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.16d
// CHECK:STDOUT:   %r.param_patt.loc64_59.2 => constants.%r.param_patt.e4e
// CHECK:STDOUT:   %r.patt.loc64_59.2 => constants.%r.patt.d13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.88c) {
// CHECK:STDOUT:   %R.patt.loc64_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc64_17.1 => constants.%facet_value.88c
// CHECK:STDOUT:   %R.as_type.loc64_61.1 => constants.%MutableRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.992
// CHECK:STDOUT:   %r.param_patt.loc64_59.2 => constants.%r.param_patt.aeb
// CHECK:STDOUT:   %r.patt.loc64_59.2 => constants.%r.patt.892
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc64 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.127
// CHECK:STDOUT:   %Iterate.facet.loc68_19.5 => constants.%Iterate.facet.740
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.83d
// CHECK:STDOUT:   %.loc68_19.17 => constants.%.844
// CHECK:STDOUT:   %impl.elem2.loc68_19.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.2d3
// CHECK:STDOUT:   %specific_impl_fn.loc68_19.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.61e
// CHECK:STDOUT:   %as_type => constants.%tuple.type.dd0
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.843
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.528
// CHECK:STDOUT:   %.loc68_19.18 => constants.%.c1c
// CHECK:STDOUT:   %impl.elem3.loc68_19.2 => constants.%T.as_type.as.Iterate.impl.Next.988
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.40b: type = facet_access_type %T.925 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.bbe: <witness> = lookup_impl_witness %T.925, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d3e: <witness> = lookup_impl_witness %T.925, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.1be: %Destroy.type = facet_value %T.as_type.40b, (%DestroyImpl.lookup_impl_witness.d3e, %SubobjectDestroy.lookup_impl_witness.bbe) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.3a3: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.1be) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5b9: type = unbound_element_type %DefaultOptionalStorage.842, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e28: type = unbound_element_type %DefaultOptionalStorage.842, %MaybeUnformed.3a3 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.c43: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.4c0699.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4ec7f2.1: %ValueType.Op.type.4c0699.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.0a1: <witness> = custom_witness (%ValueType.Op.4ec7f2.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.893: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.0a1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8ce: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.893) [concrete]
// CHECK:STDOUT:   %const.dd6: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.69c: type = ptr_type %const.dd6 [concrete]
// CHECK:STDOUT:   %ptr.233: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.4c0699.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4ec7f2.2: %ValueType.Op.type.4c0699.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.202: <witness> = custom_witness (%ValueType.Op.4ec7f2.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.15c: %facet_type.bb3 = facet_value %ValueType, (%DestroyImpl.impl_witness.8ce, %custom_witness.0a1, %custom_witness.202) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.923: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.15c> [concrete]
// CHECK:STDOUT:   %pattern_type.524: type = pattern_type %Iterate_where.type.923 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.524 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.923 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.fd1: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.38f: %pattern_type.fd1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.fce: %pattern_type.fd1 = wrapper_binding_pattern r, %r.param_patt.38f [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.c43 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.fc4: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.fe2: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.fc4) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.1af: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.fe2) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.501: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.fe2) [symbolic]
// CHECK:STDOUT:   %.46d: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.1af, %Iterate.facet.fe2 [symbolic]
// CHECK:STDOUT:   %impl.elem2.069: %.46d = impl_witness_access %Iterate.lookup_impl_witness.fc4, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.54f: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.fc4, element1 [symbolic]
// CHECK:STDOUT:   %as_type.36f: type = facet_access_type %impl.elem1.54f [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.2fd: <specific function> = specific_impl_function %impl.elem2.069, @Iterate.WithSelf.NewCursor(%Iterate.facet.fe2) [symbolic]
// CHECK:STDOUT:   %.960: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.501, %Iterate.facet.fe2 [symbolic]
// CHECK:STDOUT:   %impl.elem3.8f7: %.960 = impl_witness_access %Iterate.lookup_impl_witness.fc4, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.d1b: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.15c) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.c99: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.15c) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.ea2: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.c99) [concrete]
// CHECK:STDOUT:   %Optional.264: type = class_type @Optional, @Optional(%OptionalStorage.facet.ea2) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.102: <specific function> = specific_impl_function %impl.elem3.8f7, @Iterate.WithSelf.Next(%Iterate.facet.fe2) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.de0: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.ea2) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.9b7: %Optional.HasValue.type.de0 = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.cea: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.ea2) [concrete]
// CHECK:STDOUT:   %Optional.Get.479: %Optional.Get.type.cea = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.68c: %Destroy.type = facet_value %ValueType, (%DestroyImpl.impl_witness.8ce, %custom_witness.0a1) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.078: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.68c) [concrete]
// CHECK:STDOUT:   %.be1: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.17c: type = unbound_element_type %DefaultOptionalStorage.d1b, %MaybeUnformed.078 [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.ab5: type = unbound_element_type %DefaultOptionalStorage.d1b, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.7da: type = struct_type {.value: %MaybeUnformed.078, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.510: <specific function> = specific_function %Optional.HasValue.9b7, @Optional.HasValue(%OptionalStorage.facet.ea2) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.c76: <specific function> = specific_function %Optional.Get.479, @Optional.Get(%OptionalStorage.facet.ea2) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc31_37.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.472: %SubobjectDestroy.type = facet_value %MaybeUnformed.078, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d20: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.472) [concrete]
// CHECK:STDOUT:   %Destroy.facet.979: %Destroy.type = facet_value %MaybeUnformed.078, (%DestroyImpl.impl_witness.d20, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc31_37.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b3d: %SubobjectDestroy.type = facet_value %Optional.264, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a3f: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b3d) [concrete]
// CHECK:STDOUT:   %Destroy.facet.aad: %Destroy.type = facet_value %Optional.264, (%DestroyImpl.impl_witness.a3f, %custom_witness.b80ef6.7) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.844: %SubobjectDestroy.type = facet_value %Sentinel, (%custom_witness.612b50.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.61d: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.844) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.1: type = fn_type @Iterator.Op.1 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.1: %Iterator.Op.type.3f6dc2.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5be: <witness> = custom_witness (%ValueType, %Iterator.Op.240e50.1), @CppUnsafeDeref [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.2: type = fn_type @Iterator.Op.2 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.2: %Iterator.Op.type.3f6dc2.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.612b50.2: <witness> = custom_witness (%Iterator.Op.240e50.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a2d: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.612b50.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.1f1: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.a2d) [concrete]
// CHECK:STDOUT:   %Iterator.Op.type.3f6dc2.3: type = fn_type @Iterator.Op.3 [concrete]
// CHECK:STDOUT:   %Iterator.Op.240e50.3: %Iterator.Op.type.3f6dc2.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c31: <witness> = custom_witness (%Iterator.Op.240e50.3), @Inc [concrete]
// CHECK:STDOUT:   %Equal.type: type = fn_type @Equal [concrete]
// CHECK:STDOUT:   %Equal: %Equal.type = struct_value () [concrete]
// CHECK:STDOUT:   %NotEqual.type: type = fn_type @NotEqual [concrete]
// CHECK:STDOUT:   %NotEqual: %NotEqual.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.bf4: <witness> = custom_witness (%Equal, %NotEqual), @EqWith, @EqWith(%Sentinel) [concrete]
// CHECK:STDOUT:   %facet_value.560: %CppRange_where.type.7b7 = facet_value %ConstRange, (%DestroyImpl.impl_witness.61d, %custom_witness.612b50.1, %DestroyImpl.impl_witness.8ce, %custom_witness.0a1, %custom_witness.202, %DestroyImpl.impl_witness.1f1, %custom_witness.612b50.2, %custom_witness.5be, %custom_witness.c31, %custom_witness.bf4, %custom_witness.116) [concrete]
// CHECK:STDOUT:   %tuple.type.7a6: type = tuple_type (%Iterator, %Sentinel) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.3a5: %SubobjectDestroy.type = facet_value %tuple.type.7a6, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f3e: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.3a5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.055: %Destroy.type = facet_value %tuple.type.7a6, (%DestroyImpl.impl_witness.f3e, %custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.413: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.560) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.627: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.560) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.d12: %T.as_type.as.Iterate.impl.NewCursor.type.627 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.aeb: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.560) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.ea5: %T.as_type.as.Iterate.impl.Next.type.aeb = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.52d: %Iterate_where.type.923 = facet_value %ConstRange, (%Iterate.impl_witness.413) [concrete]
// CHECK:STDOUT:   %r.param_patt.ac5: %pattern_type.c1d = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.97f: %pattern_type.c1d = wrapper_binding_pattern r, %r.param_patt.ac5 [concrete]
// CHECK:STDOUT:   %Iterate.facet.cba: %Iterate.type = facet_value %ConstRange, (%Iterate.impl_witness.413) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.7fd: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.cba) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.3ed: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.cba) [concrete]
// CHECK:STDOUT:   %.1e6: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.7fd, %Iterate.facet.cba [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.d12, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.560) [concrete]
// CHECK:STDOUT:   %.11d: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.3ed, %Iterate.facet.cba [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.ea5, @T.as_type.as.Iterate.impl.Next(%facet_value.560) [concrete]
// CHECK:STDOUT:   %complete_type.cf0: <witness> = complete_type_witness %tuple.type.7a6 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .DiffADL = %DiffADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.b37: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.f56]
// CHECK:STDOUT:   %Core.import_ref.ecd: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.b43]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.b0d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.b43: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = field_decl has_value, element1, %Core.import_ref.b0d [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.f45 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.f56: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = field_decl value, element0, %Core.import_ref.f45 [concrete] in {}
// CHECK:STDOUT:   %ConstRange.decl: type = class_decl @ConstRange [concrete = constants.%ConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc27_17.2: %Iterate_where.type.923) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc27_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.fc4)]
// CHECK:STDOUT:   %Iterate.facet.loc31_37.5: %Iterate.type = facet_value %R.as_type.loc27_79.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc31_37.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.1af)]
// CHECK:STDOUT:   %.loc31_37.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc31_37.5 [symbolic = %.loc31_37.24 (constants.%.46d)]
// CHECK:STDOUT:   %impl.elem2.loc31_37.2: @TestIterate.%.loc31_37.24 (%.46d) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc31_37.2 (constants.%impl.elem2.069)]
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.3: <specific function> = specific_impl_function %impl.elem2.loc31_37.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc31_37.5) [symbolic = %specific_impl_fn.loc31_37.3 (constants.%specific_impl_fn.2fd)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc31_37.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.501)]
// CHECK:STDOUT:   %.loc31_37.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc31_37.5 [symbolic = %.loc31_37.25 (constants.%.960)]
// CHECK:STDOUT:   %impl.elem3.loc31_37.2: @TestIterate.%.loc31_37.25 (%.960) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc31_37.2 (constants.%impl.elem3.8f7)]
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.4: <specific function> = specific_impl_function %impl.elem3.loc31_37.2, @Iterate.WithSelf.Next(%Iterate.facet.loc31_37.5) [symbolic = %specific_impl_fn.loc31_37.4 (constants.%specific_impl_fn.102)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc27_79.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.c43 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc27_79.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc31_37.1: @TestIterate.%.loc31_37.24 (%.46d) = impl_witness_access constants.%Iterate.lookup_impl_witness.fc4, element2 [symbolic = %impl.elem2.loc31_37.2 (constants.%impl.elem2.069)]
// CHECK:STDOUT:     %bound_method.loc31_37.1: <bound method> = bound_method %r.ref, %impl.elem2.loc31_37.1
// CHECK:STDOUT:     %Iterate.facet.loc31_37.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.fc4) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %.loc31_37.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.1 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %Iterate.facet.loc31_37.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.fc4) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %.loc31_37.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.2 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %specific_impl_fn.loc31_37.1: <specific function> = specific_impl_function %impl.elem2.loc31_37.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.fe2) [symbolic = %specific_impl_fn.loc31_37.3 (constants.%specific_impl_fn.2fd)]
// CHECK:STDOUT:     %bound_method.loc31_37.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc31_37.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.36f) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.36f) to %var = call %bound_method.loc31_37.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc31_37.1: @TestIterate.%.loc31_37.25 (%.960) = impl_witness_access constants.%Iterate.lookup_impl_witness.fc4, element3 [symbolic = %impl.elem3.loc31_37.2 (constants.%impl.elem3.8f7)]
// CHECK:STDOUT:     %bound_method.loc31_37.3: <bound method> = bound_method %r.ref, %impl.elem3.loc31_37.1
// CHECK:STDOUT:     %Iterate.facet.loc31_37.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.fc4) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %.loc31_37.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.3 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %Iterate.facet.loc31_37.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.fc4) [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %.loc31_37.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc31_37.4 [symbolic = %Iterate.facet.loc31_37.5 (constants.%Iterate.facet.fe2)]
// CHECK:STDOUT:     %.loc31_37.5: %Destroy.type = converted constants.%as_type.36f, constants.%impl.elem1.54f [symbolic = %impl.elem1 (constants.%impl.elem1.54f)]
// CHECK:STDOUT:     %.loc31_37.6: %Destroy.type = converted constants.%as_type.36f, constants.%impl.elem1.54f [symbolic = %impl.elem1 (constants.%impl.elem1.54f)]
// CHECK:STDOUT:     %specific_impl_fn.loc31_37.2: <specific function> = specific_impl_function %impl.elem3.loc31_37.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.fe2) [symbolic = %specific_impl_fn.loc31_37.4 (constants.%specific_impl_fn.102)]
// CHECK:STDOUT:     %bound_method.loc31_37.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc31_37.2
// CHECK:STDOUT:     %.loc31_37.7: ref %Optional.264 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.264 to %.loc31_37.7 = call %bound_method.loc31_37.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc31_37.8: ref %Optional.264 = temporary %.loc31_37.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc31_37.9: %Optional.HasValue.type.de0 = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.HasValue.9b7]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.de0 = name_ref HasValue, %.loc31_37.9 [concrete = constants.%Optional.HasValue.9b7]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc31_37.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.HasValue.specific_fn.510]
// CHECK:STDOUT:     %bound_method.loc31_37.5: <bound method> = bound_method %.loc31_37.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc31_37.10: %Optional.264 = acquire_value %.loc31_37.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc31_37.5(%.loc31_37.10)
// CHECK:STDOUT:     %.loc31_37.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc31_37.12: bool = converted %Optional.HasValue.call, %.loc31_37.11
// CHECK:STDOUT:     if %.loc31_37.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc31_37.13: %Optional.Get.type.cea = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.Get.479]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.cea = name_ref Get, %.loc31_37.13 [concrete = constants.%Optional.Get.479]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc31_37.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.Get.specific_fn.c76]
// CHECK:STDOUT:     %bound_method.loc31_37.6: <bound method> = bound_method %.loc31_37.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc31_37.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc31_37.15: %Optional.264 = acquire_value %.loc31_37.8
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
// CHECK:STDOUT:     %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:     %.loc31_37.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:     %.loc31_37.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc31_37.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc31_37.16)
// CHECK:STDOUT:     %Destroy.facet.loc31_37.3: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %.loc31_37.20: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc31_37.3 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.4: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %.loc31_37.21: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc31_37.4 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc31_37.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc31_37.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc31_37.5: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %.loc31_37.22: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc31_37.5 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %Destroy.facet.loc31_37.6: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     %.loc31_37.23: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc31_37.6 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc31_37.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc31_37.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.1(%self.param: ref %.be1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.2(%self.param: ref %MaybeUnformed.078) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.4(%self.param: ref %struct_type.value.has_value.7da) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc31_37.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc31_37.2: ref %MaybeUnformed.078 = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.078, (constants.%DestroyImpl.impl_witness.d20, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %.loc31_37.3: %Destroy.type = converted constants.%MaybeUnformed.078, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.078, (constants.%DestroyImpl.impl_witness.d20, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %.loc31_37.4: %Destroy.type = converted constants.%MaybeUnformed.078, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc31_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.5(%self.param: ref %DefaultOptionalStorage.d1b) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.ab5 = name_ref has_value, imports.%Core.import_ref.ecd [concrete = imports.%field_decl.b43]
// CHECK:STDOUT:   %.loc31_37.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.17c = name_ref value, imports.%Core.import_ref.b37 [concrete = imports.%field_decl.f56]
// CHECK:STDOUT:   %.loc31_37.2: ref %MaybeUnformed.078 = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc31_37.1: %Destroy.type = facet_value constants.%MaybeUnformed.078, (constants.%DestroyImpl.impl_witness.d20, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %.loc31_37.3: %Destroy.type = converted constants.%MaybeUnformed.078, %Destroy.facet.loc31_37.1 [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %Destroy.facet.loc31_37.2: %Destroy.type = facet_value constants.%MaybeUnformed.078, (constants.%DestroyImpl.impl_witness.d20, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   %.loc31_37.4: %Destroy.type = converted constants.%MaybeUnformed.078, %Destroy.facet.loc31_37.2 [concrete = constants.%Destroy.facet.979]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc31_37.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc31_37.6(%self.param: ref %Optional.264) {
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
// CHECK:STDOUT:   %impl.elem2: %.1e6 = impl_witness_access constants.%Iterate.impl_witness.413, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.d12]
// CHECK:STDOUT:   %bound_method.loc45_37.1: <bound method> = bound_method %c.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc45_37.1: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.61d, constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1, constants.%custom_witness.202, constants.%DestroyImpl.impl_witness.1f1, constants.%custom_witness.612b50.2, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %.loc45_37.1: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc45_37.1 [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %facet_value.loc45_37.2: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.61d, constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1, constants.%custom_witness.202, constants.%DestroyImpl.impl_witness.1f1, constants.%custom_witness.612b50.2, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %.loc45_37.2: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc45_37.2 [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %specific_fn.loc45_37.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.560) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc45_37.2: <bound method> = bound_method %c.ref, %specific_fn.loc45_37.1
// CHECK:STDOUT:   %var: ref %tuple.type.7a6 = var_storage invalid
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.7a6 to %var = call %bound_method.loc45_37.2(%c.ref)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.11d = impl_witness_access constants.%Iterate.impl_witness.413, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.ea5]
// CHECK:STDOUT:   %bound_method.loc45_37.3: <bound method> = bound_method %c.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc45_37.3: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.61d, constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1, constants.%custom_witness.202, constants.%DestroyImpl.impl_witness.1f1, constants.%custom_witness.612b50.2, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %.loc45_37.3: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc45_37.3 [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %facet_value.loc45_37.4: %CppRange_where.type.7b7 = facet_value constants.%ConstRange, (constants.%DestroyImpl.impl_witness.61d, constants.%custom_witness.612b50.1, constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1, constants.%custom_witness.202, constants.%DestroyImpl.impl_witness.1f1, constants.%custom_witness.612b50.2, constants.%custom_witness.5be, constants.%custom_witness.c31, constants.%custom_witness.bf4, constants.%custom_witness.116) [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %.loc45_37.4: %CppRange_where.type.7b7 = converted constants.%ConstRange, %facet_value.loc45_37.4 [concrete = constants.%facet_value.560]
// CHECK:STDOUT:   %specific_fn.loc45_37.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.560) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc45_37.4: <bound method> = bound_method %c.ref, %specific_fn.loc45_37.2
// CHECK:STDOUT:   %.loc45_37.5: ref %Optional.264 = temporary_storage
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.264 to %.loc45_37.5 = call %bound_method.loc45_37.4(%c.ref, %var)
// CHECK:STDOUT:   %.loc45_37.6: ref %Optional.264 = temporary %.loc45_37.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc45_37.7: %Optional.HasValue.type.de0 = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.HasValue.9b7]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.de0 = name_ref HasValue, %.loc45_37.7 [concrete = constants.%Optional.HasValue.9b7]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc45_37.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.HasValue.specific_fn.510]
// CHECK:STDOUT:   %bound_method.loc45_37.5: <bound method> = bound_method %.loc45_37.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc45_37.8: %Optional.264 = acquire_value %.loc45_37.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc45_37.5(%.loc45_37.8)
// CHECK:STDOUT:   %.loc45_37.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc45_37.10: bool = converted %Optional.HasValue.call, %.loc45_37.9
// CHECK:STDOUT:   if %.loc45_37.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc45_37.11: %Optional.Get.type.cea = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.Get.479]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.cea = name_ref Get, %.loc45_37.11 [concrete = constants.%Optional.Get.479]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc45_37.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.ea2) [concrete = constants.%Optional.Get.specific_fn.c76]
// CHECK:STDOUT:   %bound_method.loc45_37.6: <bound method> = bound_method %.loc45_37.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc45_37.12: ref %ValueType = temporary_storage
// CHECK:STDOUT:   %.loc45_37.13: %Optional.264 = acquire_value %.loc45_37.6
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
// CHECK:STDOUT:   %Destroy.facet.loc45_37.1: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %.loc45_37.16: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc45_37.1 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.2: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.8ce, constants.%custom_witness.0a1) [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   %.loc45_37.17: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc45_37.2 [concrete = constants.%Destroy.facet.68c]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc45_37.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc45_37.14)
// CHECK:STDOUT:   %Destroy.facet.loc45_37.3: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %.loc45_37.18: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc45_37.3 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.4: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %.loc45_37.19: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc45_37.4 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc45_37.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc45_37.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc45_37.5: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %.loc45_37.20: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc45_37.5 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.6: %Destroy.type = facet_value constants.%Optional.264, (constants.%DestroyImpl.impl_witness.a3f, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   %.loc45_37.21: %Destroy.type = converted constants.%Optional.264, %Destroy.facet.loc45_37.6 [concrete = constants.%Destroy.facet.aad]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc45_37.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc45_37.6)
// CHECK:STDOUT:   %Destroy.facet.loc45_37.7: %Destroy.type = facet_value constants.%tuple.type.7a6, (constants.%DestroyImpl.impl_witness.f3e, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.055]
// CHECK:STDOUT:   %.loc45_37.22: %Destroy.type = converted constants.%tuple.type.7a6, %Destroy.facet.loc45_37.7 [concrete = constants.%Destroy.facet.055]
// CHECK:STDOUT:   %Destroy.facet.loc45_37.8: %Destroy.type = facet_value constants.%tuple.type.7a6, (constants.%DestroyImpl.impl_witness.f3e, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.055]
// CHECK:STDOUT:   %.loc45_37.23: %Destroy.type = converted constants.%tuple.type.7a6, %Destroy.facet.loc45_37.8 [concrete = constants.%Destroy.facet.055]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc45_37.4: init %empty_tuple.type = call %SelfDestruct.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc27_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc27_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc27_79.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.fd1
// CHECK:STDOUT:   %r.param_patt.loc27_77.2 => constants.%r.param_patt.38f
// CHECK:STDOUT:   %r.patt.loc27_77.2 => constants.%r.patt.fce
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.52d) {
// CHECK:STDOUT:   %R.patt.loc27_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc27_17.1 => constants.%facet_value.52d
// CHECK:STDOUT:   %R.as_type.loc27_79.1 => constants.%ConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.c1d
// CHECK:STDOUT:   %r.param_patt.loc27_77.2 => constants.%r.param_patt.ac5
// CHECK:STDOUT:   %r.patt.loc27_77.2 => constants.%r.patt.97f
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc27 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.413
// CHECK:STDOUT:   %Iterate.facet.loc31_37.5 => constants.%Iterate.facet.cba
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.7fd
// CHECK:STDOUT:   %.loc31_37.24 => constants.%.1e6
// CHECK:STDOUT:   %impl.elem2.loc31_37.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.d12
// CHECK:STDOUT:   %specific_impl_fn.loc31_37.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.055
// CHECK:STDOUT:   %as_type => constants.%tuple.type.7a6
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.cf0
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.3ed
// CHECK:STDOUT:   %.loc31_37.25 => constants.%.11d
// CHECK:STDOUT:   %impl.elem3.loc31_37.2 => constants.%T.as_type.as.Iterate.impl.Next.ea5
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.40b: type = facet_access_type %T.925 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.bbe: <witness> = lookup_impl_witness %T.925, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d3e: <witness> = lookup_impl_witness %T.925, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.1be: %Destroy.type = facet_value %T.as_type.40b, (%DestroyImpl.lookup_impl_witness.d3e, %SubobjectDestroy.lookup_impl_witness.bbe) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.3a3: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.1be) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5b9: type = unbound_element_type %DefaultOptionalStorage.842, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e28: type = unbound_element_type %DefaultOptionalStorage.842, %MaybeUnformed.3a3 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %pattern_type.d2d: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.db6aa9.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4590ed.1: %ValueType.Op.type.db6aa9.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.55b: <witness> = custom_witness (%ValueType.Op.4590ed.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.921: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.55b) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d3e: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.921) [concrete]
// CHECK:STDOUT:   %const.91f: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.5f4: type = ptr_type %const.91f [concrete]
// CHECK:STDOUT:   %ptr.9c6: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.db6aa9.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.4590ed.2: %ValueType.Op.type.db6aa9.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.587: <witness> = custom_witness (%ValueType.Op.4590ed.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.a9e: %facet_type.bb3 = facet_value %ValueType, (%DestroyImpl.impl_witness.d3e, %custom_witness.55b, %custom_witness.587) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.311: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.a9e> [concrete]
// CHECK:STDOUT:   %pattern_type.702: type = pattern_type %Iterate_where.type.311 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.702 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.311 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.2ab: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt: %pattern_type.2ab = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt: %pattern_type.2ab = wrapper_binding_pattern r, %r.param_patt [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.d2d = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.48a: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.fc1: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.48a) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.648: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.fc1) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.107: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.fc1) [symbolic]
// CHECK:STDOUT:   %.369: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.648, %Iterate.facet.fc1 [symbolic]
// CHECK:STDOUT:   %impl.elem2.023: %.369 = impl_witness_access %Iterate.lookup_impl_witness.48a, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.7ec: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.48a, element1 [symbolic]
// CHECK:STDOUT:   %as_type.102: type = facet_access_type %impl.elem1.7ec [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.bfe: <specific function> = specific_impl_function %impl.elem2.023, @Iterate.WithSelf.NewCursor(%Iterate.facet.fc1) [symbolic]
// CHECK:STDOUT:   %.8c0: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.107, %Iterate.facet.fc1 [symbolic]
// CHECK:STDOUT:   %impl.elem3.623: %.8c0 = impl_witness_access %Iterate.lookup_impl_witness.48a, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.432: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.a9e) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.ab7: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.a9e) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.d0d: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.ab7) [concrete]
// CHECK:STDOUT:   %Optional.517: type = class_type @Optional, @Optional(%OptionalStorage.facet.d0d) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.4c0: <specific function> = specific_impl_function %impl.elem3.623, @Iterate.WithSelf.Next(%Iterate.facet.fc1) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.b4a: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.d0d) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.361: %Optional.HasValue.type.b4a = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.139: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.d0d) [concrete]
// CHECK:STDOUT:   %Optional.Get.085: %Optional.Get.type.139 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.9a4: %Destroy.type = facet_value %ValueType, (%DestroyImpl.impl_witness.d3e, %custom_witness.55b) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.456: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.9a4) [concrete]
// CHECK:STDOUT:   %.dd1: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.69d: type = unbound_element_type %DefaultOptionalStorage.432, %MaybeUnformed.456 [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.9ee: type = unbound_element_type %DefaultOptionalStorage.432, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.95e: type = struct_type {.value: %MaybeUnformed.456, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %Optional.HasValue.361, @Optional.HasValue(%OptionalStorage.facet.d0d) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Optional.Get.085, @Optional.Get(%OptionalStorage.facet.d0d) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc73_44.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a9c: %SubobjectDestroy.type = facet_value %MaybeUnformed.456, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.e37: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.a9c) [concrete]
// CHECK:STDOUT:   %Destroy.facet.721: %Destroy.type = facet_value %MaybeUnformed.456, (%DestroyImpl.impl_witness.e37, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc73_44.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.bd5: %SubobjectDestroy.type = facet_value %Optional.517, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.87a: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.bd5) [concrete]
// CHECK:STDOUT:   %Destroy.facet.5cc: %Destroy.type = facet_value %Optional.517, (%DestroyImpl.impl_witness.87a, %custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %MutableRange: type = class_type @MutableRange [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .DiffMutableADL = %DiffMutableADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9df = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.35d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9df, %Core.import_ref.35d, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.b37: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.f56]
// CHECK:STDOUT:   %Core.import_ref.ecd: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.b43]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.b0d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.b43: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = field_decl has_value, element1, %Core.import_ref.b0d [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.f45 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.f56: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = field_decl value, element0, %Core.import_ref.f45 [concrete] in {}
// CHECK:STDOUT:   %MutableRange.decl: type = class_decl @MutableRange [concrete = constants.%MutableRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc69_17.2: %Iterate_where.type.311) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc69_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.48a)]
// CHECK:STDOUT:   %Iterate.facet.loc73_44.5: %Iterate.type = facet_value %R.as_type.loc69_86.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc73_44.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.648)]
// CHECK:STDOUT:   %.loc73_44.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc73_44.5 [symbolic = %.loc73_44.24 (constants.%.369)]
// CHECK:STDOUT:   %impl.elem2.loc73_44.2: @TestIterate.%.loc73_44.24 (%.369) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc73_44.2 (constants.%impl.elem2.023)]
// CHECK:STDOUT:   %specific_impl_fn.loc73_44.3: <specific function> = specific_impl_function %impl.elem2.loc73_44.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc73_44.5) [symbolic = %specific_impl_fn.loc73_44.3 (constants.%specific_impl_fn.bfe)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc73_44.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.107)]
// CHECK:STDOUT:   %.loc73_44.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc73_44.5 [symbolic = %.loc73_44.25 (constants.%.8c0)]
// CHECK:STDOUT:   %impl.elem3.loc73_44.2: @TestIterate.%.loc73_44.25 (%.8c0) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc73_44.2 (constants.%impl.elem3.623)]
// CHECK:STDOUT:   %specific_impl_fn.loc73_44.4: <specific function> = specific_impl_function %impl.elem3.loc73_44.2, @Iterate.WithSelf.Next(%Iterate.facet.loc73_44.5) [symbolic = %specific_impl_fn.loc73_44.4 (constants.%specific_impl_fn.4c0)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc69_86.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.d2d = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc69_86.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc73_44.1: @TestIterate.%.loc73_44.24 (%.369) = impl_witness_access constants.%Iterate.lookup_impl_witness.48a, element2 [symbolic = %impl.elem2.loc73_44.2 (constants.%impl.elem2.023)]
// CHECK:STDOUT:     %bound_method.loc73_44.1: <bound method> = bound_method %r.ref, %impl.elem2.loc73_44.1
// CHECK:STDOUT:     %Iterate.facet.loc73_44.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.48a) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %.loc73_44.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.1 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %Iterate.facet.loc73_44.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.48a) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %.loc73_44.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.2 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %specific_impl_fn.loc73_44.1: <specific function> = specific_impl_function %impl.elem2.loc73_44.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.fc1) [symbolic = %specific_impl_fn.loc73_44.3 (constants.%specific_impl_fn.bfe)]
// CHECK:STDOUT:     %bound_method.loc73_44.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc73_44.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.102) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.102) to %var = call %bound_method.loc73_44.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc73_44.1: @TestIterate.%.loc73_44.25 (%.8c0) = impl_witness_access constants.%Iterate.lookup_impl_witness.48a, element3 [symbolic = %impl.elem3.loc73_44.2 (constants.%impl.elem3.623)]
// CHECK:STDOUT:     %bound_method.loc73_44.3: <bound method> = bound_method %r.ref, %impl.elem3.loc73_44.1
// CHECK:STDOUT:     %Iterate.facet.loc73_44.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.48a) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %.loc73_44.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.3 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %Iterate.facet.loc73_44.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.48a) [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %.loc73_44.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc73_44.4 [symbolic = %Iterate.facet.loc73_44.5 (constants.%Iterate.facet.fc1)]
// CHECK:STDOUT:     %.loc73_44.5: %Destroy.type = converted constants.%as_type.102, constants.%impl.elem1.7ec [symbolic = %impl.elem1 (constants.%impl.elem1.7ec)]
// CHECK:STDOUT:     %.loc73_44.6: %Destroy.type = converted constants.%as_type.102, constants.%impl.elem1.7ec [symbolic = %impl.elem1 (constants.%impl.elem1.7ec)]
// CHECK:STDOUT:     %specific_impl_fn.loc73_44.2: <specific function> = specific_impl_function %impl.elem3.loc73_44.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.fc1) [symbolic = %specific_impl_fn.loc73_44.4 (constants.%specific_impl_fn.4c0)]
// CHECK:STDOUT:     %bound_method.loc73_44.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc73_44.2
// CHECK:STDOUT:     %.loc73_44.7: ref %Optional.517 = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.517 to %.loc73_44.7 = call %bound_method.loc73_44.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc73_44.8: ref %Optional.517 = temporary %.loc73_44.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc73_44.9: %Optional.HasValue.type.b4a = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.d0d) [concrete = constants.%Optional.HasValue.361]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.b4a = name_ref HasValue, %.loc73_44.9 [concrete = constants.%Optional.HasValue.361]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc73_44.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.d0d) [concrete = constants.%Optional.HasValue.specific_fn]
// CHECK:STDOUT:     %bound_method.loc73_44.5: <bound method> = bound_method %.loc73_44.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc73_44.10: %Optional.517 = acquire_value %.loc73_44.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc73_44.5(%.loc73_44.10)
// CHECK:STDOUT:     %.loc73_44.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc73_44.12: bool = converted %Optional.HasValue.call, %.loc73_44.11
// CHECK:STDOUT:     if %.loc73_44.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc73_44.13: %Optional.Get.type.139 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.d0d) [concrete = constants.%Optional.Get.085]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.139 = name_ref Get, %.loc73_44.13 [concrete = constants.%Optional.Get.085]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc73_44.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.d0d) [concrete = constants.%Optional.Get.specific_fn]
// CHECK:STDOUT:     %bound_method.loc73_44.6: <bound method> = bound_method %.loc73_44.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc73_44.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc73_44.15: %Optional.517 = acquire_value %.loc73_44.8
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
// CHECK:STDOUT:     %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.d3e, constants.%custom_witness.55b) [concrete = constants.%Destroy.facet.9a4]
// CHECK:STDOUT:     %.loc73_44.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.9a4]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.d3e, constants.%custom_witness.55b) [concrete = constants.%Destroy.facet.9a4]
// CHECK:STDOUT:     %.loc73_44.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.9a4]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc73_44.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc73_44.16)
// CHECK:STDOUT:     %Destroy.facet.loc73_44.3: %Destroy.type = facet_value constants.%Optional.517, (constants.%DestroyImpl.impl_witness.87a, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %.loc73_44.20: %Destroy.type = converted constants.%Optional.517, %Destroy.facet.loc73_44.3 [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.4: %Destroy.type = facet_value constants.%Optional.517, (constants.%DestroyImpl.impl_witness.87a, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %.loc73_44.21: %Destroy.type = converted constants.%Optional.517, %Destroy.facet.loc73_44.4 [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc73_44.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc73_44.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc73_44.5: %Destroy.type = facet_value constants.%Optional.517, (constants.%DestroyImpl.impl_witness.87a, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %.loc73_44.22: %Destroy.type = converted constants.%Optional.517, %Destroy.facet.loc73_44.5 [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %Destroy.facet.loc73_44.6: %Destroy.type = facet_value constants.%Optional.517, (constants.%DestroyImpl.impl_witness.87a, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     %.loc73_44.23: %Destroy.type = converted constants.%Optional.517, %Destroy.facet.loc73_44.6 [concrete = constants.%Destroy.facet.5cc]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc73_44.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc73_44.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.1(%self.param: ref %.dd1) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.2(%self.param: ref %MaybeUnformed.456) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.4(%self.param: ref %struct_type.value.has_value.95e) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc73_44.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc73_44.2: ref %MaybeUnformed.456 = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%MaybeUnformed.456, (constants.%DestroyImpl.impl_witness.e37, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %.loc73_44.3: %Destroy.type = converted constants.%MaybeUnformed.456, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%MaybeUnformed.456, (constants.%DestroyImpl.impl_witness.e37, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %.loc73_44.4: %Destroy.type = converted constants.%MaybeUnformed.456, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc73_44.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.5(%self.param: ref %DefaultOptionalStorage.432) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.9ee = name_ref has_value, imports.%Core.import_ref.ecd [concrete = imports.%field_decl.b43]
// CHECK:STDOUT:   %.loc73_44.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.69d = name_ref value, imports.%Core.import_ref.b37 [concrete = imports.%field_decl.f56]
// CHECK:STDOUT:   %.loc73_44.2: ref %MaybeUnformed.456 = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc73_44.1: %Destroy.type = facet_value constants.%MaybeUnformed.456, (constants.%DestroyImpl.impl_witness.e37, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %.loc73_44.3: %Destroy.type = converted constants.%MaybeUnformed.456, %Destroy.facet.loc73_44.1 [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %Destroy.facet.loc73_44.2: %Destroy.type = facet_value constants.%MaybeUnformed.456, (constants.%DestroyImpl.impl_witness.e37, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   %.loc73_44.4: %Destroy.type = converted constants.%MaybeUnformed.456, %Destroy.facet.loc73_44.2 [concrete = constants.%Destroy.facet.721]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc73_44.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc73_44.6(%self.param: ref %Optional.517) {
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
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.2ab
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
// CHECK:STDOUT:   %facet_type.bb3: type = facet_type <@Copy & @Destroy> [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %T.aea: %OptionalStorage.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %Optional.Get.type.fdc: type = fn_type @Optional.Get, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.Get.33c: %Optional.Get.type.fdc = struct_value () [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.ab8: type = fn_type @Optional.HasValue, @Optional(%T.aea) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.fb6: %Optional.HasValue.type.ab8 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.925: %facet_type.bb3 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.40b: type = facet_access_type %T.925 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.bbe: <witness> = lookup_impl_witness %T.925, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.d3e: <witness> = lookup_impl_witness %T.925, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.1be: %Destroy.type = facet_value %T.as_type.40b, (%DestroyImpl.lookup_impl_witness.d3e, %SubobjectDestroy.lookup_impl_witness.bbe) [symbolic]
// CHECK:STDOUT:   %MaybeUnformed.3a3: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.1be) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.842: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%T.925) [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.5b9: type = unbound_element_type %DefaultOptionalStorage.842, bool [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.e28: type = unbound_element_type %DefaultOptionalStorage.842, %MaybeUnformed.3a3 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.type.532: type = fn_type @T.as_type.as.OptionalStorage.impl.Get, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Get.545: %T.as_type.as.OptionalStorage.impl.Get.type.532 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.type.9fd: type = fn_type @T.as_type.as.OptionalStorage.impl.Has, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Has.d68: %T.as_type.as.OptionalStorage.impl.Has.type.9fd = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.type.7af: type = fn_type @T.as_type.as.OptionalStorage.impl.Some, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.Some.c0e: %T.as_type.as.OptionalStorage.impl.Some.type.7af = struct_value () [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.type.c55: type = fn_type @T.as_type.as.OptionalStorage.impl.None, @T.as_type.as.OptionalStorage.impl(%T.925) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.OptionalStorage.impl.None.dc5: %T.as_type.as.OptionalStorage.impl.None.type.c55 = struct_value () [symbolic]
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %.Self.ad4: %Iterate.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5c5: %facet_type.bb3 = rewrite_target %.Self.ad4, @Iterate, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange.type: type = facet_type <@CppRange> [concrete]
// CHECK:STDOUT:   %.Self.b41: %CppRange.type = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.19c: <witness> = lookup_impl_witness %.Self.b41, @CppRangeForIterate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f94: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.19c, element0 [symbolic_self]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.f45: <witness> = lookup_impl_witness %impl.elem0.f94, @CppUnsafeDeref [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.82b: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.f45, element0 [symbolic_self]
// CHECK:STDOUT:   %CppRange_where.type.7b7: type = facet_type <@CppRange where %impl.elem0.82b impls @Copy> [concrete]
// CHECK:STDOUT:   %T.a2e: %CppRange_where.type.7b7 = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.dea: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.fa8: %T.as_type.as.Iterate.impl.Next.type.dea = struct_value () [symbolic]
// CHECK:STDOUT:   %CppRangeForIterate.lookup_impl_witness.f8e: <witness> = lookup_impl_witness %T.a2e, @CppRangeForIterate [symbolic]
// CHECK:STDOUT:   %impl.elem0.38a: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element0 [symbolic]
// CHECK:STDOUT:   %CppUnsafeDeref.lookup_impl_witness.578: <witness> = lookup_impl_witness %impl.elem0.38a, @CppUnsafeDeref [symbolic]
// CHECK:STDOUT:   %impl.elem0.8a7: type = impl_witness_access %CppUnsafeDeref.lookup_impl_witness.578, element0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.1dc: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%T.a2e) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.9e6: %T.as_type.as.Iterate.impl.NewCursor.type.1dc = struct_value () [symbolic]
// CHECK:STDOUT:   %impl.elem1.8d0: type = impl_witness_access %CppRangeForIterate.lookup_impl_witness.f8e, element1 [symbolic]
// CHECK:STDOUT:   %tuple.type.081: type = tuple_type (%impl.elem0.38a, %impl.elem1.8d0) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.fe2: <witness> = lookup_impl_witness %tuple.type.081, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %tuple.type.081, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Destroy.facet.76a: %Destroy.type = facet_value %tuple.type.081, (%DestroyImpl.lookup_impl_witness.6b7, %SubobjectDestroy.lookup_impl_witness.fe2) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.lookup_impl_witness.868: <witness> = lookup_impl_witness %impl.elem0.8a7, @SubobjectDestroy [symbolic]
// CHECK:STDOUT:   %DestroyImpl.lookup_impl_witness.cad: <witness> = lookup_impl_witness %impl.elem0.8a7, @DestroyImpl [symbolic]
// CHECK:STDOUT:   %Copy.lookup_impl_witness.a56: <witness> = lookup_impl_witness %impl.elem0.8a7, @Copy [symbolic]
// CHECK:STDOUT:   %facet_value.f18: %facet_type.bb3 = facet_value %impl.elem0.8a7, (%DestroyImpl.lookup_impl_witness.cad, %SubobjectDestroy.lookup_impl_witness.868, %Copy.lookup_impl_witness.a56) [symbolic]
// CHECK:STDOUT:   %ValueType: type = class_type @ValueType [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.e09: type = pattern_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.9ce105.1: type = fn_type @ValueType.Op.1 [concrete]
// CHECK:STDOUT:   %ValueType.Op.038ea9.1: %ValueType.Op.type.9ce105.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.656: <witness> = custom_witness (%ValueType.Op.038ea9.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.0c9: %SubobjectDestroy.type = facet_value %ValueType, (%custom_witness.656) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.62c: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.0c9) [concrete]
// CHECK:STDOUT:   %const.924: type = const_type %ValueType [concrete]
// CHECK:STDOUT:   %ptr.403: type = ptr_type %const.924 [concrete]
// CHECK:STDOUT:   %ptr.6ed: type = ptr_type %ValueType [concrete]
// CHECK:STDOUT:   %ValueType.Op.type.9ce105.2: type = fn_type @ValueType.Op.2 [concrete]
// CHECK:STDOUT:   %ValueType.Op.038ea9.2: %ValueType.Op.type.9ce105.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1c5: <witness> = custom_witness (%ValueType.Op.038ea9.2), @Copy [concrete]
// CHECK:STDOUT:   %facet_value.432: %facet_type.bb3 = facet_value %ValueType, (%DestroyImpl.impl_witness.62c, %custom_witness.656, %custom_witness.1c5) [concrete]
// CHECK:STDOUT:   %Iterate_where.type.d36: type = facet_type <@Iterate where %rewrite.elem0.5c5 = %facet_value.432> [concrete]
// CHECK:STDOUT:   %pattern_type.fc4: type = pattern_type %Iterate_where.type.d36 [concrete]
// CHECK:STDOUT:   %R.patt: %pattern_type.fc4 = symbolic_binding_pattern R, 0 [symbolic]
// CHECK:STDOUT:   %R: %Iterate_where.type.d36 = symbolic_binding R, 0 [symbolic]
// CHECK:STDOUT:   %R.as_type: type = facet_access_type %R [symbolic]
// CHECK:STDOUT:   %pattern_type.ba4: type = pattern_type %R.as_type [symbolic]
// CHECK:STDOUT:   %r.param_patt.063: %pattern_type.ba4 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %r.patt.351: %pattern_type.ba4 = wrapper_binding_pattern r, %r.param_patt.063 [symbolic]
// CHECK:STDOUT:   %i.patt: %pattern_type.e09 = value_binding_pattern i [concrete]
// CHECK:STDOUT:   %Iterate.lookup_impl_witness.c77: <witness> = lookup_impl_witness %R, @Iterate [symbolic]
// CHECK:STDOUT:   %Iterate.facet.a2b: %Iterate.type = facet_value %R.as_type, (%Iterate.lookup_impl_witness.c77) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.81b: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.a2b) [symbolic]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.de0: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.a2b) [symbolic]
// CHECK:STDOUT:   %.60a: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.81b, %Iterate.facet.a2b [symbolic]
// CHECK:STDOUT:   %impl.elem2.ae9: %.60a = impl_witness_access %Iterate.lookup_impl_witness.c77, element2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.cc6: %Destroy.type = impl_witness_access %Iterate.lookup_impl_witness.c77, element1 [symbolic]
// CHECK:STDOUT:   %as_type.c10: type = facet_access_type %impl.elem1.cc6 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.ec6: <specific function> = specific_impl_function %impl.elem2.ae9, @Iterate.WithSelf.NewCursor(%Iterate.facet.a2b) [symbolic]
// CHECK:STDOUT:   %.311: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.de0, %Iterate.facet.a2b [symbolic]
// CHECK:STDOUT:   %impl.elem3.a6b: %.311 = impl_witness_access %Iterate.lookup_impl_witness.c77, element3 [symbolic]
// CHECK:STDOUT:   %DefaultOptionalStorage.157: type = class_type @DefaultOptionalStorage, @DefaultOptionalStorage(%facet_value.432) [concrete]
// CHECK:STDOUT:   %OptionalStorage.impl_witness.427: <witness> = impl_witness imports.%OptionalStorage.impl_witness_table.b08, @T.as_type.as.OptionalStorage.impl(%facet_value.432) [concrete]
// CHECK:STDOUT:   %OptionalStorage.facet.bee: %OptionalStorage.type = facet_value %ValueType, (%OptionalStorage.impl_witness.427) [concrete]
// CHECK:STDOUT:   %Optional.cbb: type = class_type @Optional, @Optional(%OptionalStorage.facet.bee) [concrete]
// CHECK:STDOUT:   %specific_impl_fn.e27: <specific function> = specific_impl_function %impl.elem3.a6b, @Iterate.WithSelf.Next(%Iterate.facet.a2b) [symbolic]
// CHECK:STDOUT:   %Optional.HasValue.type.c4f: type = fn_type @Optional.HasValue, @Optional(%OptionalStorage.facet.bee) [concrete]
// CHECK:STDOUT:   %Optional.HasValue.c5d: %Optional.HasValue.type.c4f = struct_value () [concrete]
// CHECK:STDOUT:   %Optional.Get.type.be1: type = fn_type @Optional.Get, @Optional(%OptionalStorage.facet.bee) [concrete]
// CHECK:STDOUT:   %Optional.Get.a7a: %Optional.Get.type.be1 = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.facet.fd6: %Destroy.type = facet_value %ValueType, (%DestroyImpl.impl_witness.62c, %custom_witness.656) [concrete]
// CHECK:STDOUT:   %MaybeUnformed.f8a: type = class_type @MaybeUnformed, @MaybeUnformed(%Destroy.facet.fd6) [concrete]
// CHECK:STDOUT:   %.8f3: type = maybe_unformed_type %ValueType [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.0f8: type = unbound_element_type %DefaultOptionalStorage.157, %MaybeUnformed.f8a [concrete]
// CHECK:STDOUT:   %DefaultOptionalStorage.elem.6aa: type = unbound_element_type %DefaultOptionalStorage.157, bool [concrete]
// CHECK:STDOUT:   %struct_type.value.has_value.613: type = struct_type {.value: %MaybeUnformed.f8a, .has_value: bool} [concrete]
// CHECK:STDOUT:   %Optional.HasValue.specific_fn.90a: <specific function> = specific_function %Optional.HasValue.c5d, @Optional.HasValue(%OptionalStorage.facet.bee) [concrete]
// CHECK:STDOUT:   %Optional.Get.specific_fn.507: <specific function> = specific_function %Optional.Get.a7a, @Optional.Get(%OptionalStorage.facet.bee) [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk.type: type = fn_type @operator_PlusEqual__carbon_thunk [concrete]
// CHECK:STDOUT:   %operator_PlusEqual__carbon_thunk: %operator_PlusEqual__carbon_thunk.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.3: type = fn_type @SubobjectDestroy.WithSelf.Op.loc81_41.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.3: %SubobjectDestroy.WithSelf.Op.type.6870fd.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.3: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.3), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.709: %SubobjectDestroy.type = facet_value %MaybeUnformed.f8a, (%custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.be0: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.709) [concrete]
// CHECK:STDOUT:   %Destroy.facet.465: %Destroy.type = facet_value %MaybeUnformed.f8a, (%DestroyImpl.impl_witness.be0, %custom_witness.b80ef6.3) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.7: type = fn_type @SubobjectDestroy.WithSelf.Op.loc81_41.6 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.7: %SubobjectDestroy.WithSelf.Op.type.6870fd.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.7: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.7), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.3b8: %SubobjectDestroy.type = facet_value %Optional.cbb, (%custom_witness.b80ef6.7) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.eef: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.3b8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.1ec: %Destroy.type = facet_value %Optional.cbb, (%DestroyImpl.impl_witness.eef, %custom_witness.b80ef6.7) [concrete]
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
// CHECK:STDOUT:   %SubobjectDestroy.facet.111: %SubobjectDestroy.type = facet_value %Iterator, (%custom_witness.992) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.600: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.111) [concrete]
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
// CHECK:STDOUT:   %facet_value.faa: %CppRange_where.type.7b7 = facet_value %MutableAndConstRange, (%DestroyImpl.impl_witness.600, %custom_witness.992, %DestroyImpl.impl_witness.62c, %custom_witness.656, %custom_witness.1c5, %DestroyImpl.impl_witness.600, %custom_witness.992, %custom_witness.d56, %custom_witness.68a, %custom_witness.edd, %custom_witness.660) [concrete]
// CHECK:STDOUT:   %tuple.type.de6: type = tuple_type (%Iterator, %Iterator) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.8: type = fn_type @SubobjectDestroy.WithSelf.Op.3 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.8: %SubobjectDestroy.WithSelf.Op.type.6870fd.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.8: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.8), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.efb: %SubobjectDestroy.type = facet_value %tuple.type.de6, (%custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.368: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.efb) [concrete]
// CHECK:STDOUT:   %Destroy.facet.f2e: %Destroy.type = facet_value %tuple.type.de6, (%DestroyImpl.impl_witness.368, %custom_witness.b80ef6.8) [concrete]
// CHECK:STDOUT:   %Iterate.impl_witness.892: <witness> = impl_witness imports.%Iterate.impl_witness_table.9a9, @T.as_type.as.Iterate.impl(%facet_value.faa) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.type.554: type = fn_type @T.as_type.as.Iterate.impl.NewCursor, @T.as_type.as.Iterate.impl(%facet_value.faa) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.811: %T.as_type.as.Iterate.impl.NewCursor.type.554 = struct_value () [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.type.802: type = fn_type @T.as_type.as.Iterate.impl.Next, @T.as_type.as.Iterate.impl(%facet_value.faa) [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.f8e: %T.as_type.as.Iterate.impl.Next.type.802 = struct_value () [concrete]
// CHECK:STDOUT:   %facet_value.3f1: %Iterate_where.type.d36 = facet_value %MutableAndConstRange, (%Iterate.impl_witness.892) [concrete]
// CHECK:STDOUT:   %r.param_patt.3a6: %pattern_type.fdb = value_param_pattern [concrete]
// CHECK:STDOUT:   %r.patt.403: %pattern_type.fdb = wrapper_binding_pattern r, %r.param_patt.3a6 [concrete]
// CHECK:STDOUT:   %Iterate.facet.9ce: %Iterate.type = facet_value %MutableAndConstRange, (%Iterate.impl_witness.892) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type.72d: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.9ce) [concrete]
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type.f98: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.9ce) [concrete]
// CHECK:STDOUT:   %.4ee: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type.72d, %Iterate.facet.9ce [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.NewCursor.811, @T.as_type.as.Iterate.impl.NewCursor(%facet_value.faa) [concrete]
// CHECK:STDOUT:   %.3f2: type = fn_type_with_self_type %Iterate.WithSelf.Next.type.f98, %Iterate.facet.9ce [concrete]
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.specific_fn: <specific function> = specific_function %T.as_type.as.Iterate.impl.Next.f8e, @T.as_type.as.Iterate.impl.Next(%facet_value.faa) [concrete]
// CHECK:STDOUT:   %complete_type.95d: <witness> = complete_type_witness %tuple.type.de6 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .OverloadADL = %OverloadADL
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import_ref.6c3: type = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%DefaultOptionalStorage (constants.%DefaultOptionalStorage.842)]
// CHECK:STDOUT:   %Core.import_ref.9d1: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None.type (%T.as_type.as.OptionalStorage.impl.None.type.c55) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.None (constants.%T.as_type.as.OptionalStorage.impl.None.dc5)]
// CHECK:STDOUT:   %Core.import_ref.a1a: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some.type (%T.as_type.as.OptionalStorage.impl.Some.type.7af) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Some (constants.%T.as_type.as.OptionalStorage.impl.Some.c0e)]
// CHECK:STDOUT:   %Core.import_ref.2ba: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has.type (%T.as_type.as.OptionalStorage.impl.Has.type.9fd) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Has (constants.%T.as_type.as.OptionalStorage.impl.Has.d68)]
// CHECK:STDOUT:   %Core.import_ref.b26: @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get.type (%T.as_type.as.OptionalStorage.impl.Get.type.532) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.OptionalStorage.impl.%T.as_type.as.OptionalStorage.impl.Get (constants.%T.as_type.as.OptionalStorage.impl.Get.545)]
// CHECK:STDOUT:   %Core.import_ref.e19 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %OptionalStorage.impl_witness_table.b08 = impl_witness_table (%Core.import_ref.6c3, %Core.import_ref.9d1, %Core.import_ref.a1a, %Core.import_ref.2ba, %Core.import_ref.b26, %Core.import_ref.e19), @T.as_type.as.OptionalStorage.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.b37: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.f56]
// CHECK:STDOUT:   %Core.import_ref.ecd: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, loaded [concrete = %field_decl.b43]
// CHECK:STDOUT:   %Core.import_ref.57bf: @Optional.%Optional.HasValue.type (%Optional.HasValue.type.ab8) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.HasValue (constants.%Optional.HasValue.fb6)]
// CHECK:STDOUT:   %Core.import_ref.13c: @Optional.%Optional.Get.type (%Optional.Get.type.fdc) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @Optional.%Optional.Get (constants.%Optional.Get.33c)]
// CHECK:STDOUT:   %Core.import_ref.9bf: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/iterate, inst{{[0-9A-F]+}} [indirect], loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.9bf), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.592: %facet_type.bb3 = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%facet_value (constants.%facet_value.f18)]
// CHECK:STDOUT:   %Core.import_ref.e0e: %Destroy.type = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%Destroy.facet (constants.%Destroy.facet.76a)]
// CHECK:STDOUT:   %Core.import_ref.42c: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor.type (%T.as_type.as.Iterate.impl.NewCursor.type.1dc) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.NewCursor (constants.%T.as_type.as.Iterate.impl.NewCursor.9e6)]
// CHECK:STDOUT:   %Core.import_ref.30e: @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next.type (%T.as_type.as.Iterate.impl.Next.type.dea) = import_ref Core//prelude/iterate, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.Iterate.impl.%T.as_type.as.Iterate.impl.Next (constants.%T.as_type.as.Iterate.impl.Next.fa8)]
// CHECK:STDOUT:   %Iterate.impl_witness_table.9a9 = impl_witness_table (%Core.import_ref.592, %Core.import_ref.e0e, %Core.import_ref.42c, %Core.import_ref.30e), @T.as_type.as.Iterate.impl [concrete]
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
// CHECK:STDOUT:   %Core.import_ref.b0d = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.b43: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.2 (%DefaultOptionalStorage.elem.5b9) = field_decl has_value, element1, %Core.import_ref.b0d [concrete] in {}
// CHECK:STDOUT:   %Core.import_ref.f45 = import_ref Core//prelude/types/optional, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %field_decl.f56: @DefaultOptionalStorage.%DefaultOptionalStorage.elem.1 (%DefaultOptionalStorage.elem.e28) = field_decl value, element0, %Core.import_ref.f45 [concrete] in {}
// CHECK:STDOUT:   %MutableAndConstRange.decl: type = class_decl @MutableAndConstRange [concrete = constants.%MutableAndConstRange] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestIterate(%R.loc77_17.2: %Iterate_where.type.d36) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.lookup_impl_witness: <witness> = lookup_impl_witness %R.loc77_17.1, @Iterate [symbolic = %Iterate.lookup_impl_witness (constants.%Iterate.lookup_impl_witness.c77)]
// CHECK:STDOUT:   %Iterate.facet.loc81_41.5: %Iterate.type = facet_value %R.as_type.loc77_83.1, (%Iterate.lookup_impl_witness) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type: type = fn_type @Iterate.WithSelf.NewCursor, @Iterate.WithSelf(%Iterate.facet.loc81_41.5) [symbolic = %Iterate.WithSelf.NewCursor.type (constants.%Iterate.WithSelf.NewCursor.type.81b)]
// CHECK:STDOUT:   %.loc81_41.24: type = fn_type_with_self_type %Iterate.WithSelf.NewCursor.type, %Iterate.facet.loc81_41.5 [symbolic = %.loc81_41.24 (constants.%.60a)]
// CHECK:STDOUT:   %impl.elem2.loc81_41.2: @TestIterate.%.loc81_41.24 (%.60a) = impl_witness_access %Iterate.lookup_impl_witness, element2 [symbolic = %impl.elem2.loc81_41.2 (constants.%impl.elem2.ae9)]
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.3: <specific function> = specific_impl_function %impl.elem2.loc81_41.2, @Iterate.WithSelf.NewCursor(%Iterate.facet.loc81_41.5) [symbolic = %specific_impl_fn.loc81_41.3 (constants.%specific_impl_fn.ec6)]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type: type = fn_type @Iterate.WithSelf.Next, @Iterate.WithSelf(%Iterate.facet.loc81_41.5) [symbolic = %Iterate.WithSelf.Next.type (constants.%Iterate.WithSelf.Next.type.de0)]
// CHECK:STDOUT:   %.loc81_41.25: type = fn_type_with_self_type %Iterate.WithSelf.Next.type, %Iterate.facet.loc81_41.5 [symbolic = %.loc81_41.25 (constants.%.311)]
// CHECK:STDOUT:   %impl.elem3.loc81_41.2: @TestIterate.%.loc81_41.25 (%.311) = impl_witness_access %Iterate.lookup_impl_witness, element3 [symbolic = %impl.elem3.loc81_41.2 (constants.%impl.elem3.a6b)]
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.4: <specific function> = specific_impl_function %impl.elem3.loc81_41.2, @Iterate.WithSelf.Next(%Iterate.facet.loc81_41.5) [symbolic = %specific_impl_fn.loc81_41.4 (constants.%specific_impl_fn.e27)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%r.param: @TestIterate.%R.as_type.loc77_83.1 (%R.as_type)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     name_binding_decl {
// CHECK:STDOUT:       %i.patt: %pattern_type.e09 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:     }
// CHECK:STDOUT:     %r.ref: @TestIterate.%R.as_type.loc77_83.1 (%R.as_type) = name_ref r, %r
// CHECK:STDOUT:     %impl.elem2.loc81_41.1: @TestIterate.%.loc81_41.24 (%.60a) = impl_witness_access constants.%Iterate.lookup_impl_witness.c77, element2 [symbolic = %impl.elem2.loc81_41.2 (constants.%impl.elem2.ae9)]
// CHECK:STDOUT:     %bound_method.loc81_41.1: <bound method> = bound_method %r.ref, %impl.elem2.loc81_41.1
// CHECK:STDOUT:     %Iterate.facet.loc81_41.1: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.c77) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %.loc81_41.1: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.1 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %Iterate.facet.loc81_41.2: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.c77) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %.loc81_41.2: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.2 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %specific_impl_fn.loc81_41.1: <specific function> = specific_impl_function %impl.elem2.loc81_41.1, @Iterate.WithSelf.NewCursor(constants.%Iterate.facet.a2b) [symbolic = %specific_impl_fn.loc81_41.3 (constants.%specific_impl_fn.ec6)]
// CHECK:STDOUT:     %bound_method.loc81_41.2: <bound method> = bound_method %r.ref, %specific_impl_fn.loc81_41.1
// CHECK:STDOUT:     %var: ref @TestIterate.%as_type (%as_type.c10) = var_storage invalid
// CHECK:STDOUT:     %Iterate.WithSelf.NewCursor.call: init @TestIterate.%as_type (%as_type.c10) to %var = call %bound_method.loc81_41.2(%r.ref)
// CHECK:STDOUT:     assign %var, %Iterate.WithSelf.NewCursor.call
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.next:
// CHECK:STDOUT:     %impl.elem3.loc81_41.1: @TestIterate.%.loc81_41.25 (%.311) = impl_witness_access constants.%Iterate.lookup_impl_witness.c77, element3 [symbolic = %impl.elem3.loc81_41.2 (constants.%impl.elem3.a6b)]
// CHECK:STDOUT:     %bound_method.loc81_41.3: <bound method> = bound_method %r.ref, %impl.elem3.loc81_41.1
// CHECK:STDOUT:     %Iterate.facet.loc81_41.3: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.c77) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %.loc81_41.3: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.3 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %Iterate.facet.loc81_41.4: %Iterate.type = facet_value constants.%R.as_type, (constants.%Iterate.lookup_impl_witness.c77) [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %.loc81_41.4: %Iterate.type = converted constants.%R.as_type, %Iterate.facet.loc81_41.4 [symbolic = %Iterate.facet.loc81_41.5 (constants.%Iterate.facet.a2b)]
// CHECK:STDOUT:     %.loc81_41.5: %Destroy.type = converted constants.%as_type.c10, constants.%impl.elem1.cc6 [symbolic = %impl.elem1 (constants.%impl.elem1.cc6)]
// CHECK:STDOUT:     %.loc81_41.6: %Destroy.type = converted constants.%as_type.c10, constants.%impl.elem1.cc6 [symbolic = %impl.elem1 (constants.%impl.elem1.cc6)]
// CHECK:STDOUT:     %specific_impl_fn.loc81_41.2: <specific function> = specific_impl_function %impl.elem3.loc81_41.1, @Iterate.WithSelf.Next(constants.%Iterate.facet.a2b) [symbolic = %specific_impl_fn.loc81_41.4 (constants.%specific_impl_fn.e27)]
// CHECK:STDOUT:     %bound_method.loc81_41.4: <bound method> = bound_method %r.ref, %specific_impl_fn.loc81_41.2
// CHECK:STDOUT:     %.loc81_41.7: ref %Optional.cbb = temporary_storage
// CHECK:STDOUT:     %Iterate.WithSelf.Next.call: init %Optional.cbb to %.loc81_41.7 = call %bound_method.loc81_41.4(%r.ref, %var)
// CHECK:STDOUT:     %.loc81_41.8: ref %Optional.cbb = temporary %.loc81_41.7, %Iterate.WithSelf.Next.call
// CHECK:STDOUT:     %.loc81_41.9: %Optional.HasValue.type.c4f = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.HasValue.c5d]
// CHECK:STDOUT:     %HasValue.ref: %Optional.HasValue.type.c4f = name_ref HasValue, %.loc81_41.9 [concrete = constants.%Optional.HasValue.c5d]
// CHECK:STDOUT:     %Optional.HasValue.bound: <bound method> = bound_method %.loc81_41.8, %HasValue.ref
// CHECK:STDOUT:     %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.HasValue.specific_fn.90a]
// CHECK:STDOUT:     %bound_method.loc81_41.5: <bound method> = bound_method %.loc81_41.8, %Optional.HasValue.specific_fn
// CHECK:STDOUT:     %.loc81_41.10: %Optional.cbb = acquire_value %.loc81_41.8
// CHECK:STDOUT:     %Optional.HasValue.call: init bool = call %bound_method.loc81_41.5(%.loc81_41.10)
// CHECK:STDOUT:     %.loc81_41.11: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:     %.loc81_41.12: bool = converted %Optional.HasValue.call, %.loc81_41.11
// CHECK:STDOUT:     if %.loc81_41.12 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.body:
// CHECK:STDOUT:     %.loc81_41.13: %Optional.Get.type.be1 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.Get.a7a]
// CHECK:STDOUT:     %Get.ref: %Optional.Get.type.be1 = name_ref Get, %.loc81_41.13 [concrete = constants.%Optional.Get.a7a]
// CHECK:STDOUT:     %Optional.Get.bound: <bound method> = bound_method %.loc81_41.8, %Get.ref
// CHECK:STDOUT:     %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.Get.specific_fn.507]
// CHECK:STDOUT:     %bound_method.loc81_41.6: <bound method> = bound_method %.loc81_41.8, %Optional.Get.specific_fn
// CHECK:STDOUT:     %.loc81_41.14: ref %ValueType = temporary_storage
// CHECK:STDOUT:     %.loc81_41.15: %Optional.cbb = acquire_value %.loc81_41.8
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
// CHECK:STDOUT:     %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656) [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:     %.loc81_41.18: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656) [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:     %.loc81_41.19: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc81_41.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc81_41.16)
// CHECK:STDOUT:     %Destroy.facet.loc81_41.3: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %.loc81_41.20: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc81_41.3 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.4: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %.loc81_41.21: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc81_41.4 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc81_41.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc81_41.8)
// CHECK:STDOUT:     br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT:   !for.done:
// CHECK:STDOUT:     %Destroy.facet.loc81_41.5: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %.loc81_41.22: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc81_41.5 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %Destroy.facet.loc81_41.6: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     %.loc81_41.23: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc81_41.6 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:     %SelfDestruct.call.loc81_41.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc81_41.8)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.1(%self.param: ref %.8f3) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.2(%self.param: ref %MaybeUnformed.f8a) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.3(%self.param: ref bool) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.4(%self.param: ref %struct_type.value.has_value.613) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc81_41.1: ref bool = struct_access %self.param, element1
// CHECK:STDOUT:   %.loc81_41.2: ref %MaybeUnformed.f8a = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%MaybeUnformed.f8a, (constants.%DestroyImpl.impl_witness.be0, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %.loc81_41.3: %Destroy.type = converted constants.%MaybeUnformed.f8a, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%MaybeUnformed.f8a, (constants.%DestroyImpl.impl_witness.be0, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %.loc81_41.4: %Destroy.type = converted constants.%MaybeUnformed.f8a, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc81_41.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.5(%self.param: ref %DefaultOptionalStorage.157) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %has_value.ref: %DefaultOptionalStorage.elem.6aa = name_ref has_value, imports.%Core.import_ref.ecd [concrete = imports.%field_decl.b43]
// CHECK:STDOUT:   %.loc81_41.1: ref bool = class_element_access %self.param, element1
// CHECK:STDOUT:   %value.ref: %DefaultOptionalStorage.elem.0f8 = name_ref value, imports.%Core.import_ref.b37 [concrete = imports.%field_decl.f56]
// CHECK:STDOUT:   %.loc81_41.2: ref %MaybeUnformed.f8a = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc81_41.1: %Destroy.type = facet_value constants.%MaybeUnformed.f8a, (constants.%DestroyImpl.impl_witness.be0, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %.loc81_41.3: %Destroy.type = converted constants.%MaybeUnformed.f8a, %Destroy.facet.loc81_41.1 [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %Destroy.facet.loc81_41.2: %Destroy.type = facet_value constants.%MaybeUnformed.f8a, (constants.%DestroyImpl.impl_witness.be0, constants.%custom_witness.b80ef6.3) [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   %.loc81_41.4: %Destroy.type = converted constants.%MaybeUnformed.f8a, %Destroy.facet.loc81_41.2 [concrete = constants.%Destroy.facet.465]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc81_41.2)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc81_41.6(%self.param: ref %Optional.cbb) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TestRangeFor(%mc.param: ref %MutableAndConstRange) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %i.patt: %pattern_type.e09 = value_binding_pattern i [concrete = constants.%i.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %mc.ref: ref %MutableAndConstRange = name_ref mc, %mc
// CHECK:STDOUT:   %impl.elem2: %.4ee = impl_witness_access constants.%Iterate.impl_witness.892, element2 [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.811]
// CHECK:STDOUT:   %bound_method.loc95_42.1: <bound method> = bound_method %mc.ref, %impl.elem2
// CHECK:STDOUT:   %facet_value.loc95_42.1: %CppRange_where.type.7b7 = facet_value constants.%MutableAndConstRange, (constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656, constants.%custom_witness.1c5, constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %.loc95_42.1: %CppRange_where.type.7b7 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.1 [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %facet_value.loc95_42.2: %CppRange_where.type.7b7 = facet_value constants.%MutableAndConstRange, (constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656, constants.%custom_witness.1c5, constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %.loc95_42.2: %CppRange_where.type.7b7 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.2 [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %specific_fn.loc95_42.1: <specific function> = specific_function %impl.elem2, @T.as_type.as.Iterate.impl.NewCursor(constants.%facet_value.faa) [concrete = constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn]
// CHECK:STDOUT:   %bound_method.loc95_42.2: <bound method> = bound_method %mc.ref, %specific_fn.loc95_42.1
// CHECK:STDOUT:   %var: ref %tuple.type.de6 = var_storage invalid
// CHECK:STDOUT:   %.loc95_40.1: %MutableAndConstRange = acquire_value %mc.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.NewCursor.call: init %tuple.type.de6 to %var = call %bound_method.loc95_42.2(%.loc95_40.1)
// CHECK:STDOUT:   assign %var, %T.as_type.as.Iterate.impl.NewCursor.call
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.next:
// CHECK:STDOUT:   %impl.elem3: %.3f2 = impl_witness_access constants.%Iterate.impl_witness.892, element3 [concrete = constants.%T.as_type.as.Iterate.impl.Next.f8e]
// CHECK:STDOUT:   %bound_method.loc95_42.3: <bound method> = bound_method %mc.ref, %impl.elem3
// CHECK:STDOUT:   %facet_value.loc95_42.3: %CppRange_where.type.7b7 = facet_value constants.%MutableAndConstRange, (constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656, constants.%custom_witness.1c5, constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %.loc95_42.3: %CppRange_where.type.7b7 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.3 [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %facet_value.loc95_42.4: %CppRange_where.type.7b7 = facet_value constants.%MutableAndConstRange, (constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656, constants.%custom_witness.1c5, constants.%DestroyImpl.impl_witness.600, constants.%custom_witness.992, constants.%custom_witness.d56, constants.%custom_witness.68a, constants.%custom_witness.edd, constants.%custom_witness.660) [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %.loc95_42.4: %CppRange_where.type.7b7 = converted constants.%MutableAndConstRange, %facet_value.loc95_42.4 [concrete = constants.%facet_value.faa]
// CHECK:STDOUT:   %specific_fn.loc95_42.2: <specific function> = specific_function %impl.elem3, @T.as_type.as.Iterate.impl.Next(constants.%facet_value.faa) [concrete = constants.%T.as_type.as.Iterate.impl.Next.specific_fn]
// CHECK:STDOUT:   %bound_method.loc95_42.4: <bound method> = bound_method %mc.ref, %specific_fn.loc95_42.2
// CHECK:STDOUT:   %.loc95_42.5: ref %Optional.cbb = temporary_storage
// CHECK:STDOUT:   %.loc95_40.2: %MutableAndConstRange = acquire_value %mc.ref
// CHECK:STDOUT:   %T.as_type.as.Iterate.impl.Next.call: init %Optional.cbb to %.loc95_42.5 = call %bound_method.loc95_42.4(%.loc95_40.2, %var)
// CHECK:STDOUT:   %.loc95_42.6: ref %Optional.cbb = temporary %.loc95_42.5, %T.as_type.as.Iterate.impl.Next.call
// CHECK:STDOUT:   %.loc95_42.7: %Optional.HasValue.type.c4f = specific_constant imports.%Core.import_ref.57bf, @Optional(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.HasValue.c5d]
// CHECK:STDOUT:   %HasValue.ref: %Optional.HasValue.type.c4f = name_ref HasValue, %.loc95_42.7 [concrete = constants.%Optional.HasValue.c5d]
// CHECK:STDOUT:   %Optional.HasValue.bound: <bound method> = bound_method %.loc95_42.6, %HasValue.ref
// CHECK:STDOUT:   %Optional.HasValue.specific_fn: <specific function> = specific_function %HasValue.ref, @Optional.HasValue(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.HasValue.specific_fn.90a]
// CHECK:STDOUT:   %bound_method.loc95_42.5: <bound method> = bound_method %.loc95_42.6, %Optional.HasValue.specific_fn
// CHECK:STDOUT:   %.loc95_42.8: %Optional.cbb = acquire_value %.loc95_42.6
// CHECK:STDOUT:   %Optional.HasValue.call: init bool = call %bound_method.loc95_42.5(%.loc95_42.8)
// CHECK:STDOUT:   %.loc95_42.9: bool = value_of_initializer %Optional.HasValue.call
// CHECK:STDOUT:   %.loc95_42.10: bool = converted %Optional.HasValue.call, %.loc95_42.9
// CHECK:STDOUT:   if %.loc95_42.10 br !for.body else br !for.done
// CHECK:STDOUT:
// CHECK:STDOUT: !for.body:
// CHECK:STDOUT:   %.loc95_42.11: %Optional.Get.type.be1 = specific_constant imports.%Core.import_ref.13c, @Optional(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.Get.a7a]
// CHECK:STDOUT:   %Get.ref: %Optional.Get.type.be1 = name_ref Get, %.loc95_42.11 [concrete = constants.%Optional.Get.a7a]
// CHECK:STDOUT:   %Optional.Get.bound: <bound method> = bound_method %.loc95_42.6, %Get.ref
// CHECK:STDOUT:   %Optional.Get.specific_fn: <specific function> = specific_function %Get.ref, @Optional.Get(constants.%OptionalStorage.facet.bee) [concrete = constants.%Optional.Get.specific_fn.507]
// CHECK:STDOUT:   %bound_method.loc95_42.6: <bound method> = bound_method %.loc95_42.6, %Optional.Get.specific_fn
// CHECK:STDOUT:   %.loc95_42.12: ref %ValueType = temporary_storage
// CHECK:STDOUT:   %.loc95_42.13: %Optional.cbb = acquire_value %.loc95_42.6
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
// CHECK:STDOUT:   %Destroy.facet.loc95_42.1: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656) [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:   %.loc95_42.16: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc95_42.1 [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.2: %Destroy.type = facet_value constants.%ValueType, (constants.%DestroyImpl.impl_witness.62c, constants.%custom_witness.656) [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:   %.loc95_42.17: %Destroy.type = converted constants.%ValueType, %Destroy.facet.loc95_42.2 [concrete = constants.%Destroy.facet.fd6]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc95_42.1: init %empty_tuple.type = call %SelfDestruct.specific_fn.1(%.loc95_42.14)
// CHECK:STDOUT:   %Destroy.facet.loc95_42.3: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %.loc95_42.18: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc95_42.3 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.4: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %.loc95_42.19: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc95_42.4 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc95_42.2: init %empty_tuple.type = call %SelfDestruct.specific_fn.2(%.loc95_42.6)
// CHECK:STDOUT:   br !for.next
// CHECK:STDOUT:
// CHECK:STDOUT: !for.done:
// CHECK:STDOUT:   %Destroy.facet.loc95_42.5: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %.loc95_42.20: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc95_42.5 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.6: %Destroy.type = facet_value constants.%Optional.cbb, (constants.%DestroyImpl.impl_witness.eef, constants.%custom_witness.b80ef6.7) [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   %.loc95_42.21: %Destroy.type = converted constants.%Optional.cbb, %Destroy.facet.loc95_42.6 [concrete = constants.%Destroy.facet.1ec]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc95_42.3: init %empty_tuple.type = call %SelfDestruct.specific_fn.3(%.loc95_42.6)
// CHECK:STDOUT:   %Destroy.facet.loc95_42.7: %Destroy.type = facet_value constants.%tuple.type.de6, (constants.%DestroyImpl.impl_witness.368, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.f2e]
// CHECK:STDOUT:   %.loc95_42.22: %Destroy.type = converted constants.%tuple.type.de6, %Destroy.facet.loc95_42.7 [concrete = constants.%Destroy.facet.f2e]
// CHECK:STDOUT:   %Destroy.facet.loc95_42.8: %Destroy.type = facet_value constants.%tuple.type.de6, (constants.%DestroyImpl.impl_witness.368, constants.%custom_witness.b80ef6.8) [concrete = constants.%Destroy.facet.f2e]
// CHECK:STDOUT:   %.loc95_42.23: %Destroy.type = converted constants.%tuple.type.de6, %Destroy.facet.loc95_42.8 [concrete = constants.%Destroy.facet.f2e]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call.loc95_42.4: init %empty_tuple.type = call %SelfDestruct.specific_fn.4(%var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%R) {
// CHECK:STDOUT:   %R.patt.loc77_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc77_17.1 => constants.%R
// CHECK:STDOUT:   %R.as_type.loc77_83.1 => constants.%R.as_type
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.ba4
// CHECK:STDOUT:   %r.param_patt.loc77_81.2 => constants.%r.param_patt.063
// CHECK:STDOUT:   %r.patt.loc77_81.2 => constants.%r.patt.351
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestIterate(constants.%facet_value.3f1) {
// CHECK:STDOUT:   %R.patt.loc77_17.2 => constants.%R.patt
// CHECK:STDOUT:   %R.loc77_17.1 => constants.%facet_value.3f1
// CHECK:STDOUT:   %R.as_type.loc77_83.1 => constants.%MutableAndConstRange
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.fdb
// CHECK:STDOUT:   %r.param_patt.loc77_81.2 => constants.%r.param_patt.3a6
// CHECK:STDOUT:   %r.patt.loc77_81.2 => constants.%r.patt.403
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc77 => constants.%complete_type.357
// CHECK:STDOUT:   %Iterate.lookup_impl_witness => constants.%Iterate.impl_witness.892
// CHECK:STDOUT:   %Iterate.facet.loc81_41.5 => constants.%Iterate.facet.9ce
// CHECK:STDOUT:   %Iterate.WithSelf.NewCursor.type => constants.%Iterate.WithSelf.NewCursor.type.72d
// CHECK:STDOUT:   %.loc81_41.24 => constants.%.4ee
// CHECK:STDOUT:   %impl.elem2.loc81_41.2 => constants.%T.as_type.as.Iterate.impl.NewCursor.811
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.3 => constants.%T.as_type.as.Iterate.impl.NewCursor.specific_fn
// CHECK:STDOUT:   %impl.elem1 => constants.%Destroy.facet.f2e
// CHECK:STDOUT:   %as_type => constants.%tuple.type.de6
// CHECK:STDOUT:   %require_complete.1 => constants.%complete_type.95d
// CHECK:STDOUT:   %Iterate.WithSelf.Next.type => constants.%Iterate.WithSelf.Next.type.f98
// CHECK:STDOUT:   %.loc81_41.25 => constants.%.3f2
// CHECK:STDOUT:   %impl.elem3.loc81_41.2 => constants.%T.as_type.as.Iterate.impl.Next.f8e
// CHECK:STDOUT:   %specific_impl_fn.loc81_41.4 => constants.%T.as_type.as.Iterate.impl.Next.specific_fn
// CHECK:STDOUT: }
// CHECK:STDOUT:
