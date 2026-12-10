// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
// EXTRA-ARGS: --target=x86_64-linux-gnu --clang-arg=-std=c++20
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/operators/arithmetic_operators.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/operators/arithmetic_operators.carbon

// TODO: test implicit conversions when supported

library "[[@TEST_NAME]]";
import Cpp inline '''c++
class Int16;
class Int32;
class Int64;

class Int16 {
public:
  // TODO: support non-const qualified operators
  auto operator+(Int32) const -> Int32;
  auto operator-(Int32) const -> Int32;
  auto operator*(Int32) const -> Int32;
  auto operator/(Int32) const -> Int32;
  auto operator%(Int32) const -> Int32;

  // Tests `class + builtin` works
  auto operator+(short) const -> Int16;
  auto operator-(short) const -> Int16;
  auto operator*(short) const -> Int16;
  auto operator/(short) const -> Int16;
  auto operator%(short) const -> Int16;

  auto operator+=(short) const -> Int16&;
  auto operator-=(short) const -> Int16&;
  auto operator*=(short) const -> Int16&;
  auto operator/=(short) const -> Int16&;
  auto operator%=(short) const -> Int16&;

  auto operator-() const -> Int64;
};

auto operator+(short, Int16) -> Int16;
auto operator-(short, Int16) -> Int16;
auto operator*(short, Int16) -> Int16;
auto operator/(short, Int16) -> Int16;
auto operator%(short, Int16) -> Int16;

class Int32 {
public:
  // Intentionally not const-qualified
  auto operator+(Int16) const -> Int32;
  auto operator-(Int16) const -> Int32;
  auto operator*(Int16) const -> Int32;
  auto operator/(Int16) const -> Int32;
  auto operator%(Int16) const -> Int32;

  auto operator+(Int32) const -> Int32;
  auto operator-(Int32) const -> Int32;
  auto operator*(Int32) const -> Int32;
  auto operator/(Int32) const -> Int32;
  auto operator%(Int32) const -> Int32;

  auto operator-() const -> Int32;

  auto operator++() -> void;
  auto operator--() -> void;

  auto operator+=(Int32) -> void;
  auto operator-=(Int32) -> void;
  auto operator*=(Int32) -> void;
  auto operator/=(Int32) -> void;
  auto operator%=(Int32) -> void;
};

class Int64;
auto operator+(Int64, Int32) -> Int64;
auto operator-(Int64, Int32) -> Int64;
auto operator*(Int64, Int32) -> Int64;
auto operator/(Int64, Int32) -> Int64;
auto operator%(Int64, Int32) -> Int64;

class Int64 {
public:
  auto operator+=(Int32) -> void;
  auto operator-=(Int32) -> void;
  auto operator*=(Int32) -> void;
  auto operator/=(Int32) -> void;
  auto operator%=(Int32) -> void;

  // Tests hidden friends work
  friend auto operator+(Int32 x, Int64 y) -> Int64 {
    return y + x;
  }
  friend auto operator-(Int32 x, Int64 y) -> Int64 {
    return y + x;
  }
  friend auto operator*(Int32 x, Int64 y) -> Int64 {
    return y + x;
  }
  friend auto operator/(Int32 x, Int64 y) -> Int64 {
    return y + x;
  }
  friend auto operator%(Int32 x, Int64 y) -> Int64 {
    return y + x;
  }
};
''';

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
// `Result` is a workaround for `.Result impls Core.Destroy`. This funciton
// ought to be defined as
// ```
// AddWith[U: type, T: Core.AddWith(U) where .Result impls Core.Destroy](x: T, y: T)
// ```
fn AddWith[
  Result: Core.Destroy,
  U: Core.Destroy,
  T: Core.Destroy & Core.AddWith(U) where .Result = Result
](unused result: Result, x: T, y: U) {
  //@dump-sem-ir-begin
  x + y;
  //@dump-sem-ir-end
}

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
fn SubWith[
  Result: Core.Destroy,
  U: Core.Destroy,
  T: Core.Destroy & Core.SubWith(U) where .Result = Result
](unused result: Result, x: T, y: U) {
  //@dump-sem-ir-begin
  x - y;
  //@dump-sem-ir-end
}

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
fn MulWith[
  Result: Core.Destroy,
  U: Core.Destroy,
  T: Core.Destroy & Core.MulWith(U) where .Result = Result
](unused result: Result, x: T, y: U) {
  //@dump-sem-ir-begin
  x * y;
  //@dump-sem-ir-end
}

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
fn DivWith[
  Result: Core.Destroy,
  U: Core.Destroy,
  T: Core.Destroy & Core.DivWith(U) where .Result = Result
](unused result: Result, x: T, y: U) {
  //@dump-sem-ir-begin
  x / y;
  //@dump-sem-ir-end
}

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
fn ModWith[
  Result: Core.Destroy,
  U: Core.Destroy,
  T: Core.Destroy & Core.ModWith(U) where .Result = Result
](unused result: Result, x: T, y: U) {
  //@dump-sem-ir-begin
  x % y;
  //@dump-sem-ir-end
}

fn TestOpWith(a: Cpp.Int16, b: Cpp.Int32, c: Cpp.Int32, d: Cpp.Int64, x: i16) {
  // i16 `op` Int16
  AddWith(Cpp.Int16.Int16(), x, a);
  SubWith(Cpp.Int16.Int16(), x, a);
  MulWith(Cpp.Int16.Int16(), x, a);
  DivWith(Cpp.Int16.Int16(), x, a);
  ModWith(Cpp.Int16.Int16(), x, a);

  // Int16 `op` i16
  AddWith(Cpp.Int16.Int16(), a, x);
  SubWith(Cpp.Int16.Int16(), a, x);
  MulWith(Cpp.Int16.Int16(), a, x);
  DivWith(Cpp.Int16.Int16(), a, x);
  ModWith(Cpp.Int16.Int16(), a, x);

  // Int16 `op` Int32
  AddWith(Cpp.Int32.Int32(), a, b);
  SubWith(Cpp.Int32.Int32(), a, b);
  MulWith(Cpp.Int32.Int32(), a, b);
  DivWith(Cpp.Int32.Int32(), a, b);
  ModWith(Cpp.Int32.Int32(), a, b);

  // Int32 `op` Int16
  AddWith(Cpp.Int32.Int32(), b, a);
  SubWith(Cpp.Int32.Int32(), b, a);
  MulWith(Cpp.Int32.Int32(), b, a);
  DivWith(Cpp.Int32.Int32(), b, a);
  ModWith(Cpp.Int32.Int32(), b, a);

  // Int32 `op` Int32
  AddWith(Cpp.Int32.Int32(), b, c);
  SubWith(Cpp.Int32.Int32(), b, c);
  MulWith(Cpp.Int32.Int32(), b, c);
  DivWith(Cpp.Int32.Int32(), b, c);
  ModWith(Cpp.Int32.Int32(), b, c);

  // Int32 `op` Int64
  AddWith(Cpp.Int64.Int64(), c, d);
  SubWith(Cpp.Int64.Int64(), c, d);
  MulWith(Cpp.Int64.Int64(), c, d);
  DivWith(Cpp.Int64.Int64(), c, d);
  ModWith(Cpp.Int64.Int64(), c, d);

  // Int64 `op` Int32
  AddWith(Cpp.Int64.Int64(), d, c);
  SubWith(Cpp.Int64.Int64(), d, c);
  MulWith(Cpp.Int64.Int64(), d, c);
  DivWith(Cpp.Int64.Int64(), d, c);
  ModWith(Cpp.Int64.Int64(), d, c);
}

fn AddAssignWith[U: type, T: Core.AddAssignWith(U)](var x: T, y: U) {
  //@dump-sem-ir-begin
  x += y;
  //@dump-sem-ir-end
}

fn SubAssignWith[U: type, T: Core.SubAssignWith(U)](var x: T, y: U) {
  //@dump-sem-ir-begin
  x -= y;
  //@dump-sem-ir-end
}

fn MulAssignWith[U: type, T: Core.MulAssignWith(U)](var x: T, y: U) {
  //@dump-sem-ir-begin
  x *= y;
  //@dump-sem-ir-end
}

fn DivAssignWith[U: type, T: Core.DivAssignWith(U)](var x: T, y: U) {
  //@dump-sem-ir-begin
  x /= y;
  //@dump-sem-ir-end
}

fn ModAssignWith[U: type, T: Core.ModAssignWith(U)](var x: T, y: U) {
  //@dump-sem-ir-begin
  x %= y;
  //@dump-sem-ir-end
}

fn TestOpAssignWith(int16: Cpp.Int16, int32: Cpp.Int32, int64: Cpp.Int64, x: i16) {
  // Int16 `op` i16
  AddAssignWith(int16, x);
  SubAssignWith(int16, x);
  MulAssignWith(int16, x);
  DivAssignWith(int16, x);
  ModAssignWith(int16, x);

  // Int32 `op` Int32
  AddAssignWith(int32, int32);
  SubAssignWith(int32, int32);
  MulAssignWith(int32, int32);
  DivAssignWith(int32, int32);
  ModAssignWith(int32, int32);

  // Int64 `op` Int32
  AddAssignWith(int64, int32);
  SubAssignWith(int64, int32);
  MulAssignWith(int64, int32);
  DivAssignWith(int64, int32);
  ModAssignWith(int64, int32);
}

fn TestInc[T: Core.Inc](var x: T) {
  //@dump-sem-ir-begin
  ++x;
  //@dump-sem-ir-end
}

fn TestDec[T: Core.Dec](var x: T) {
  //@dump-sem-ir-begin
  --x;
  //@dump-sem-ir-end
}

// TODO: Refactor when `.Result impls Core.Destroy` is possible.
fn TestNegate[
  Result: Core.Destroy,
  T: Core.Destroy & Core.Negate where .Result = Result
](unused y: Result, x: T) {
  //@dump-sem-ir-begin
  -x;
  //@dump-sem-ir-end
}

fn TestUnaryOperators(a: Cpp.Int16, b: Cpp.Int32) {
  TestInc(b);
  TestDec(b);

  TestNegate(Cpp.Int64.Int64(), a);
  TestNegate(Cpp.Int32.Int32(), b);
}

fn TestNamedConstraints[
  T: Core.Destroy & Core.Add & Core.Sub & Core.Mul & Core.Div & Core.Mod &
     Core.AddAssign & Core.SubAssign & Core.MulAssign & Core.DivAssign &
     Core.ModAssign
](var x: T, y: T) {
  x + y;
  x - y;
  x * y;
  x / y;
  x % y;
  x += y;
  x -= y;
  x *= y;
  x /= y;
  x %= y;
}

fn CallNamedConstraints(a: Cpp.Int32, b: Cpp.Int32) {
  TestNamedConstraints(a, b);
}

// CHECK:STDOUT: --- arithmetic_operators.carbon = $arithmetic_operators
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %pattern_type.96a: type = pattern_type %Destroy.type [concrete]
// CHECK:STDOUT:   %Result.patt: %pattern_type.96a = symbolic_binding_pattern Result, 0 [symbolic]
// CHECK:STDOUT:   %Result: %Destroy.type = symbolic_binding Result, 0 [symbolic]
// CHECK:STDOUT:   %U.patt.35d: %pattern_type.96a = symbolic_binding_pattern U, 1 [symbolic]
// CHECK:STDOUT:   %U.d1f: %Destroy.type = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %AddWith.type.648: type = facet_type <@AddWith.1, @AddWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %pattern_type.e48: type = pattern_type type [concrete]
// CHECK:STDOUT:   %Self.2b6: %AddWith.type.648 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.1d5: type = assoc_entity_type @AddWith.1, @AddWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.38f: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Other, %Self.2b6) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.af1: %AddWith.WithSelf.Op.type.38f = struct_value () [symbolic]
// CHECK:STDOUT:   %U.as_type.ad5: type = facet_access_type %U.d1f [symbolic]
// CHECK:STDOUT:   %AddWith.type.072: type = facet_type <@AddWith.1, @AddWith.1(%U.as_type.ad5)> [symbolic]
// CHECK:STDOUT:   %facet_type.43a: type = facet_type <@AddWith.1, @AddWith.1(%U.as_type.ad5) & @Destroy> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.eb5: %facet_type.43a = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.f35: type = assoc_entity_type @AddWith.1, @AddWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %assoc1.96d: %AddWith.assoc_type.f35 = assoc_entity element1, imports.%Core.import_ref.8f9 [symbolic]
// CHECK:STDOUT:   %Result.as_type: type = facet_access_type %Result [symbolic]
// CHECK:STDOUT:   %.Self.ffa: %facet_type.43a = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.373: <witness> = lookup_impl_witness %.Self.ffa, @AddWith.1, @AddWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %impl.elem0.4f5: type = impl_witness_access %AddWith.lookup_impl_witness.373, element0 [symbolic]
// CHECK:STDOUT:   %facet_type.723: type = facet_type <@AddWith.1, @AddWith.1(%U.as_type.ad5) & @Destroy where %impl.elem0.4f5 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.9a3: type = pattern_type %facet_type.723 [symbolic]
// CHECK:STDOUT:   %T.patt.0e7: %pattern_type.9a3 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.e70: %facet_type.723 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %pattern_type.56eaf4.1: type = pattern_type %Result.as_type [symbolic]
// CHECK:STDOUT:   %result.param_patt.d4b: %pattern_type.56eaf4.1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %result.patt.e58357.1: %pattern_type.56eaf4.1 = wrapper_binding_pattern result, %result.param_patt.d4b [symbolic]
// CHECK:STDOUT:   %T.as_type.378: type = facet_access_type %T.e70 [symbolic]
// CHECK:STDOUT:   %pattern_type.064: type = pattern_type %T.as_type.378 [symbolic]
// CHECK:STDOUT:   %x.param_patt.065: %pattern_type.064 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.0c2: %pattern_type.064 = wrapper_binding_pattern x, %x.param_patt.065 [symbolic]
// CHECK:STDOUT:   %pattern_type.e26: type = pattern_type %U.as_type.ad5 [symbolic]
// CHECK:STDOUT:   %y.param_patt.293: %pattern_type.e26 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.077: %pattern_type.e26 = wrapper_binding_pattern y, %y.param_patt.293 [symbolic]
// CHECK:STDOUT:   %require_complete.784: <witness> = require_complete_type %AddWith.type.072 [symbolic]
// CHECK:STDOUT:   %assoc1.1b2: %AddWith.assoc_type.1d5 = assoc_entity element1, imports.%Core.import_ref.1f2 [symbolic]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.5aa: <witness> = lookup_impl_witness %T.e70, @AddWith.1, @AddWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %AddWith.facet.a1d: %AddWith.type.072 = facet_value %T.as_type.378, (%AddWith.lookup_impl_witness.5aa) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.967: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%U.as_type.ad5, %AddWith.facet.a1d) [symbolic]
// CHECK:STDOUT:   %.cd1: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.967, %AddWith.facet.a1d [symbolic]
// CHECK:STDOUT:   %impl.elem1.62b: %.cd1 = impl_witness_access %AddWith.lookup_impl_witness.5aa, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.a87: <specific function> = specific_impl_function %impl.elem1.62b, @AddWith.WithSelf.Op(%U.as_type.ad5, %AddWith.facet.a1d) [symbolic]
// CHECK:STDOUT:   %SubWith.type.2e4: type = facet_type <@SubWith.1, @SubWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.7d3: %SubWith.type.2e4 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.300: type = assoc_entity_type @SubWith.1, @SubWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.be3: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Other, %Self.7d3) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.86c: %SubWith.WithSelf.Op.type.be3 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubWith.type.f8d5: type = facet_type <@SubWith.1, @SubWith.1(%U.as_type.ad5)> [symbolic]
// CHECK:STDOUT:   %facet_type.652: type = facet_type <@SubWith.1, @SubWith.1(%U.as_type.ad5) & @Destroy> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.1be: %facet_type.652 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.6ea: type = assoc_entity_type @SubWith.1, @SubWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %assoc1.808: %SubWith.assoc_type.6ea = assoc_entity element1, imports.%Core.import_ref.4ed [symbolic]
// CHECK:STDOUT:   %.Self.536: %facet_type.652 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.c4b: <witness> = lookup_impl_witness %.Self.536, @SubWith.1, @SubWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %impl.elem0.6d0: type = impl_witness_access %SubWith.lookup_impl_witness.c4b, element0 [symbolic]
// CHECK:STDOUT:   %facet_type.75f: type = facet_type <@SubWith.1, @SubWith.1(%U.as_type.ad5) & @Destroy where %impl.elem0.6d0 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.264: type = pattern_type %facet_type.75f [symbolic]
// CHECK:STDOUT:   %T.patt.23f: %pattern_type.264 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.e26: %facet_type.75f = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.b5a: type = facet_access_type %T.e26 [symbolic]
// CHECK:STDOUT:   %pattern_type.820: type = pattern_type %T.as_type.b5a [symbolic]
// CHECK:STDOUT:   %x.param_patt.013: %pattern_type.820 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.46f: %pattern_type.820 = wrapper_binding_pattern x, %x.param_patt.013 [symbolic]
// CHECK:STDOUT:   %require_complete.25a: <witness> = require_complete_type %SubWith.type.f8d5 [symbolic]
// CHECK:STDOUT:   %assoc1.e84: %SubWith.assoc_type.300 = assoc_entity element1, imports.%Core.import_ref.d5d [symbolic]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.0b8: <witness> = lookup_impl_witness %T.e26, @SubWith.1, @SubWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %SubWith.facet.397: %SubWith.type.f8d5 = facet_value %T.as_type.b5a, (%SubWith.lookup_impl_witness.0b8) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.b59: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%U.as_type.ad5, %SubWith.facet.397) [symbolic]
// CHECK:STDOUT:   %.b8a: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.b59, %SubWith.facet.397 [symbolic]
// CHECK:STDOUT:   %impl.elem1.1b5: %.b8a = impl_witness_access %SubWith.lookup_impl_witness.0b8, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.97c: <specific function> = specific_impl_function %impl.elem1.1b5, @SubWith.WithSelf.Op(%U.as_type.ad5, %SubWith.facet.397) [symbolic]
// CHECK:STDOUT:   %MulWith.type.c89: type = facet_type <@MulWith.1, @MulWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.023: %MulWith.type.c89 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.c81: type = assoc_entity_type @MulWith.1, @MulWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.860: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Other, %Self.023) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.290: %MulWith.WithSelf.Op.type.860 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulWith.type.8a2: type = facet_type <@MulWith.1, @MulWith.1(%U.as_type.ad5)> [symbolic]
// CHECK:STDOUT:   %facet_type.865: type = facet_type <@MulWith.1, @MulWith.1(%U.as_type.ad5) & @Destroy> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.84c: %facet_type.865 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.900: type = assoc_entity_type @MulWith.1, @MulWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %assoc1.ff9: %MulWith.assoc_type.900 = assoc_entity element1, imports.%Core.import_ref.7ec [symbolic]
// CHECK:STDOUT:   %.Self.e5c: %facet_type.865 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.29c: <witness> = lookup_impl_witness %.Self.e5c, @MulWith.1, @MulWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %impl.elem0.57d: type = impl_witness_access %MulWith.lookup_impl_witness.29c, element0 [symbolic]
// CHECK:STDOUT:   %facet_type.e05: type = facet_type <@MulWith.1, @MulWith.1(%U.as_type.ad5) & @Destroy where %impl.elem0.57d = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.087: type = pattern_type %facet_type.e05 [symbolic]
// CHECK:STDOUT:   %T.patt.f60: %pattern_type.087 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.014: %facet_type.e05 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.452: type = facet_access_type %T.014 [symbolic]
// CHECK:STDOUT:   %pattern_type.55d: type = pattern_type %T.as_type.452 [symbolic]
// CHECK:STDOUT:   %x.param_patt.24b: %pattern_type.55d = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.5bf: %pattern_type.55d = wrapper_binding_pattern x, %x.param_patt.24b [symbolic]
// CHECK:STDOUT:   %require_complete.e34: <witness> = require_complete_type %MulWith.type.8a2 [symbolic]
// CHECK:STDOUT:   %assoc1.d88: %MulWith.assoc_type.c81 = assoc_entity element1, imports.%Core.import_ref.e85 [symbolic]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.a5e: <witness> = lookup_impl_witness %T.014, @MulWith.1, @MulWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %MulWith.facet.079: %MulWith.type.8a2 = facet_value %T.as_type.452, (%MulWith.lookup_impl_witness.a5e) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.928: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%U.as_type.ad5, %MulWith.facet.079) [symbolic]
// CHECK:STDOUT:   %.41b: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.928, %MulWith.facet.079 [symbolic]
// CHECK:STDOUT:   %impl.elem1.473: %.41b = impl_witness_access %MulWith.lookup_impl_witness.a5e, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.ea3: <specific function> = specific_impl_function %impl.elem1.473, @MulWith.WithSelf.Op(%U.as_type.ad5, %MulWith.facet.079) [symbolic]
// CHECK:STDOUT:   %DivWith.type.8bd: type = facet_type <@DivWith.1, @DivWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.322: %DivWith.type.8bd = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.e7d: type = assoc_entity_type @DivWith.1, @DivWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.981: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Other, %Self.322) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.63e: %DivWith.WithSelf.Op.type.981 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivWith.type.73b: type = facet_type <@DivWith.1, @DivWith.1(%U.as_type.ad5)> [symbolic]
// CHECK:STDOUT:   %facet_type.8c79: type = facet_type <@DivWith.1, @DivWith.1(%U.as_type.ad5) & @Destroy> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.6ab: %facet_type.8c79 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.444: type = assoc_entity_type @DivWith.1, @DivWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %assoc1.e14: %DivWith.assoc_type.444 = assoc_entity element1, imports.%Core.import_ref.1e3 [symbolic]
// CHECK:STDOUT:   %.Self.21d: %facet_type.8c79 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.4d7: <witness> = lookup_impl_witness %.Self.21d, @DivWith.1, @DivWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %impl.elem0.d72: type = impl_witness_access %DivWith.lookup_impl_witness.4d7, element0 [symbolic]
// CHECK:STDOUT:   %facet_type.e44: type = facet_type <@DivWith.1, @DivWith.1(%U.as_type.ad5) & @Destroy where %impl.elem0.d72 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.7a0: type = pattern_type %facet_type.e44 [symbolic]
// CHECK:STDOUT:   %T.patt.0b2: %pattern_type.7a0 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.d2d: %facet_type.e44 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.2bc: type = facet_access_type %T.d2d [symbolic]
// CHECK:STDOUT:   %pattern_type.083: type = pattern_type %T.as_type.2bc [symbolic]
// CHECK:STDOUT:   %x.param_patt.1b6: %pattern_type.083 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.902: %pattern_type.083 = wrapper_binding_pattern x, %x.param_patt.1b6 [symbolic]
// CHECK:STDOUT:   %require_complete.8da: <witness> = require_complete_type %DivWith.type.73b [symbolic]
// CHECK:STDOUT:   %assoc1.dda: %DivWith.assoc_type.e7d = assoc_entity element1, imports.%Core.import_ref.0bd [symbolic]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.3ca: <witness> = lookup_impl_witness %T.d2d, @DivWith.1, @DivWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %DivWith.facet.646: %DivWith.type.73b = facet_value %T.as_type.2bc, (%DivWith.lookup_impl_witness.3ca) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.74f: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%U.as_type.ad5, %DivWith.facet.646) [symbolic]
// CHECK:STDOUT:   %.014: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.74f, %DivWith.facet.646 [symbolic]
// CHECK:STDOUT:   %impl.elem1.290: %.014 = impl_witness_access %DivWith.lookup_impl_witness.3ca, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c72: <specific function> = specific_impl_function %impl.elem1.290, @DivWith.WithSelf.Op(%U.as_type.ad5, %DivWith.facet.646) [symbolic]
// CHECK:STDOUT:   %ModWith.type.412: type = facet_type <@ModWith.1, @ModWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.92d: %ModWith.type.412 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.1f1: type = assoc_entity_type @ModWith.1, @ModWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.429: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Other, %Self.92d) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.47b: %ModWith.WithSelf.Op.type.429 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModWith.type.9b2: type = facet_type <@ModWith.1, @ModWith.1(%U.as_type.ad5)> [symbolic]
// CHECK:STDOUT:   %facet_type.ff8: type = facet_type <@ModWith.1, @ModWith.1(%U.as_type.ad5) & @Destroy> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.061: %facet_type.ff8 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.1bf: type = assoc_entity_type @ModWith.1, @ModWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %assoc1.826: %ModWith.assoc_type.1bf = assoc_entity element1, imports.%Core.import_ref.60dd [symbolic]
// CHECK:STDOUT:   %.Self.0c1: %facet_type.ff8 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.a6a: <witness> = lookup_impl_witness %.Self.0c1, @ModWith.1, @ModWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %impl.elem0.e91: type = impl_witness_access %ModWith.lookup_impl_witness.a6a, element0 [symbolic]
// CHECK:STDOUT:   %facet_type.3c4: type = facet_type <@ModWith.1, @ModWith.1(%U.as_type.ad5) & @Destroy where %impl.elem0.e91 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.b23: type = pattern_type %facet_type.3c4 [symbolic]
// CHECK:STDOUT:   %T.patt.a04: %pattern_type.b23 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.48a: %facet_type.3c4 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.b31: type = facet_access_type %T.48a [symbolic]
// CHECK:STDOUT:   %pattern_type.05f: type = pattern_type %T.as_type.b31 [symbolic]
// CHECK:STDOUT:   %x.param_patt.61a: %pattern_type.05f = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.bb4: %pattern_type.05f = wrapper_binding_pattern x, %x.param_patt.61a [symbolic]
// CHECK:STDOUT:   %require_complete.d74: <witness> = require_complete_type %ModWith.type.9b2 [symbolic]
// CHECK:STDOUT:   %assoc1.21d: %ModWith.assoc_type.1f1 = assoc_entity element1, imports.%Core.import_ref.7f6 [symbolic]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.907: <witness> = lookup_impl_witness %T.48a, @ModWith.1, @ModWith.1(%U.as_type.ad5) [symbolic]
// CHECK:STDOUT:   %ModWith.facet.d04: %ModWith.type.9b2 = facet_value %T.as_type.b31, (%ModWith.lookup_impl_witness.907) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.76d: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%U.as_type.ad5, %ModWith.facet.d04) [symbolic]
// CHECK:STDOUT:   %.73f: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.76d, %ModWith.facet.d04 [symbolic]
// CHECK:STDOUT:   %impl.elem1.06d: %.73f = impl_witness_access %ModWith.lookup_impl_witness.907, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.a48: <specific function> = specific_impl_function %impl.elem1.06d, @ModWith.WithSelf.Op(%U.as_type.ad5, %ModWith.facet.d04) [symbolic]
// CHECK:STDOUT:   %Int16: type = class_type @Int16 [concrete]
// CHECK:STDOUT:   %pattern_type.785: type = pattern_type %Int16 [concrete]
// CHECK:STDOUT:   %Int32: type = class_type @Int32 [concrete]
// CHECK:STDOUT:   %pattern_type.8b4: type = pattern_type %Int32 [concrete]
// CHECK:STDOUT:   %Int64: type = class_type @Int64 [concrete]
// CHECK:STDOUT:   %pattern_type.4aa: type = pattern_type %Int64 [concrete]
// CHECK:STDOUT:   %int_16: Core.IntLiteral = int_value 16 [concrete]
// CHECK:STDOUT:   %i16: type = class_type @Int, @Int(%int_16) [concrete]
// CHECK:STDOUT:   %pattern_type.9bc: type = pattern_type %i16 [concrete]
// CHECK:STDOUT:   %x.param_patt.77a: %pattern_type.9bc = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.9b0: %pattern_type.9bc = wrapper_binding_pattern x, %x.param_patt.77a [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type.357: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %i16.builtin: type = int_type signed, %int_16 [concrete]
// CHECK:STDOUT:   %complete_type.2da: <witness> = complete_type_witness %i16.builtin [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.1: type = fn_type @Int16.Op.1 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.1: %Int16.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%Int16.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.399: %SubobjectDestroy.type = facet_value %Int16, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a9e: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.399) [concrete]
// CHECK:STDOUT:   %Destroy.facet.7cf: %Destroy.type = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %facet_type.952: type = facet_type <@AddWith.1, @AddWith.1(%Int16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.702: %facet_type.952 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.6b7: <witness> = lookup_impl_witness %.Self.702, @AddWith.1, @AddWith.1(%Int16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.c56: type = impl_witness_access %AddWith.lookup_impl_witness.6b7, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.272: type = facet_type <@AddWith.1, @AddWith.1(%Int16) & @Destroy where %impl.elem0.c56 = %Int16> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc176_34.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.0e8: %SubobjectDestroy.type = facet_value %i16, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.58d: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.0e8) [concrete]
// CHECK:STDOUT:   %AddWith.type.906: type = facet_type <@AddWith.1, @AddWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.86e: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.7f3: %AddWith.assoc_type.86e = assoc_entity element1, imports.%Core.import_ref.8f9 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.1: type = fn_type @Op.1 [concrete]
// CHECK:STDOUT:   %Op.72717c.1: %Op.type.442b68.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.cba: <witness> = custom_witness (%Int16, %Op.72717c.1), @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.16e: %facet_type.272 = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2, %custom_witness.cba) [concrete]
// CHECK:STDOUT:   %.Self.frozen.8f3: %facet_type.952 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.ffd: type = pattern_type %facet_type.272 [concrete]
// CHECK:STDOUT:   %T.patt.aa0: %pattern_type.ffd = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.be6: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.a31: %pattern_type.785 = wrapper_binding_pattern result, %result.param_patt.be6 [concrete]
// CHECK:STDOUT:   %y.param_patt.418: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.890: %pattern_type.785 = wrapper_binding_pattern y, %y.param_patt.418 [concrete]
// CHECK:STDOUT:   %facet_type.f40: type = facet_type <@SubWith.1, @SubWith.1(%Int16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.2d7: %facet_type.f40 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.5db: <witness> = lookup_impl_witness %.Self.2d7, @SubWith.1, @SubWith.1(%Int16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.d37: type = impl_witness_access %SubWith.lookup_impl_witness.5db, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.d08: type = facet_type <@SubWith.1, @SubWith.1(%Int16) & @Destroy where %impl.elem0.d37 = %Int16> [concrete]
// CHECK:STDOUT:   %SubWith.type.c22: type = facet_type <@SubWith.1, @SubWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.dd6: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.b84: %SubWith.assoc_type.dd6 = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %Op.type.442b68.2: type = fn_type @Op.2 [concrete]
// CHECK:STDOUT:   %Op.72717c.2: %Op.type.442b68.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.354: <witness> = custom_witness (%Int16, %Op.72717c.2), @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.394: %facet_type.d08 = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2, %custom_witness.354) [concrete]
// CHECK:STDOUT:   %.Self.frozen.34e: %facet_type.f40 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.cae: type = pattern_type %facet_type.d08 [concrete]
// CHECK:STDOUT:   %T.patt.96b: %pattern_type.cae = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.10b: type = facet_type <@MulWith.1, @MulWith.1(%Int16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.619: %facet_type.10b = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.3ad: <witness> = lookup_impl_witness %.Self.619, @MulWith.1, @MulWith.1(%Int16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.f97: type = impl_witness_access %MulWith.lookup_impl_witness.3ad, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.977: type = facet_type <@MulWith.1, @MulWith.1(%Int16) & @Destroy where %impl.elem0.f97 = %Int16> [concrete]
// CHECK:STDOUT:   %MulWith.type.eb4: type = facet_type <@MulWith.1, @MulWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.4c3: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.767: %MulWith.assoc_type.4c3 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %Op.type.442b68.3: type = fn_type @Op.3 [concrete]
// CHECK:STDOUT:   %Op.72717c.3: %Op.type.442b68.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3c3: <witness> = custom_witness (%Int16, %Op.72717c.3), @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.7bf: %facet_type.977 = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2, %custom_witness.3c3) [concrete]
// CHECK:STDOUT:   %.Self.frozen.721: %facet_type.10b = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.aa9: type = pattern_type %facet_type.977 [concrete]
// CHECK:STDOUT:   %T.patt.19f: %pattern_type.aa9 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.9fb: type = facet_type <@DivWith.1, @DivWith.1(%Int16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.ac8: %facet_type.9fb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.52c: <witness> = lookup_impl_witness %.Self.ac8, @DivWith.1, @DivWith.1(%Int16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.718: type = impl_witness_access %DivWith.lookup_impl_witness.52c, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.969: type = facet_type <@DivWith.1, @DivWith.1(%Int16) & @Destroy where %impl.elem0.718 = %Int16> [concrete]
// CHECK:STDOUT:   %DivWith.type.074: type = facet_type <@DivWith.1, @DivWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.712: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.485: %DivWith.assoc_type.712 = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.4: type = fn_type @Op.4 [concrete]
// CHECK:STDOUT:   %Op.72717c.4: %Op.type.442b68.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8d0: <witness> = custom_witness (%Int16, %Op.72717c.4), @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.be0: %facet_type.969 = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2, %custom_witness.8d0) [concrete]
// CHECK:STDOUT:   %.Self.frozen.140: %facet_type.9fb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.4c7: type = pattern_type %facet_type.969 [concrete]
// CHECK:STDOUT:   %T.patt.4d3: %pattern_type.4c7 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.cca: type = facet_type <@ModWith.1, @ModWith.1(%Int16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.b07: %facet_type.cca = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.e1e: <witness> = lookup_impl_witness %.Self.b07, @ModWith.1, @ModWith.1(%Int16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.a53: type = impl_witness_access %ModWith.lookup_impl_witness.e1e, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.62d: type = facet_type <@ModWith.1, @ModWith.1(%Int16) & @Destroy where %impl.elem0.a53 = %Int16> [concrete]
// CHECK:STDOUT:   %ModWith.type.631: type = facet_type <@ModWith.1, @ModWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.5f6: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.722: %ModWith.assoc_type.5f6 = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %Op.type.442b68.5: type = fn_type @Op.5 [concrete]
// CHECK:STDOUT:   %Op.72717c.5: %Op.type.442b68.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.169: <witness> = custom_witness (%Int16, %Op.72717c.5), @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.c134: %facet_type.62d = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2, %custom_witness.169) [concrete]
// CHECK:STDOUT:   %.Self.frozen.3b2: %facet_type.cca = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.f41: type = pattern_type %facet_type.62d [concrete]
// CHECK:STDOUT:   %T.patt.a48: %pattern_type.f41 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Destroy.facet.c76: %Destroy.type = facet_value %i16, (%DestroyImpl.impl_witness.58d, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %facet_type.a95: type = facet_type <@AddWith.1, @AddWith.1(%i16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.5f4: %facet_type.a95 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.e72: <witness> = lookup_impl_witness %.Self.5f4, @AddWith.1, @AddWith.1(%i16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.20b: type = impl_witness_access %AddWith.lookup_impl_witness.e72, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.ce9: type = facet_type <@AddWith.1, @AddWith.1(%i16) & @Destroy where %impl.elem0.20b = %Int16> [concrete]
// CHECK:STDOUT:   %AddWith.type.73c: type = facet_type <@AddWith.1, @AddWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.18f: type = assoc_entity_type @AddWith.1, @AddWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.a28: %AddWith.assoc_type.18f = assoc_entity element1, imports.%Core.import_ref.8f9 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.3: type = fn_type @Int16.Op.3 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.3: %Int16.Op.type.83af6e.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b79: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.3), @AddWith.1, @AddWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.43c: %facet_type.ce9 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.b79) [concrete]
// CHECK:STDOUT:   %.Self.frozen.df5: %facet_type.a95 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.c94: type = pattern_type %facet_type.ce9 [concrete]
// CHECK:STDOUT:   %T.patt.c81: %pattern_type.c94 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.3b0: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.869: %pattern_type.785 = wrapper_binding_pattern x, %x.param_patt.3b0 [concrete]
// CHECK:STDOUT:   %y.param_patt.322: %pattern_type.9bc = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.a3a: %pattern_type.9bc = wrapper_binding_pattern y, %y.param_patt.322 [concrete]
// CHECK:STDOUT:   %facet_type.19d: type = facet_type <@SubWith.1, @SubWith.1(%i16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.f2d: %facet_type.19d = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.442: <witness> = lookup_impl_witness %.Self.f2d, @SubWith.1, @SubWith.1(%i16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.8f0: type = impl_witness_access %SubWith.lookup_impl_witness.442, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.1a5: type = facet_type <@SubWith.1, @SubWith.1(%i16) & @Destroy where %impl.elem0.8f0 = %Int16> [concrete]
// CHECK:STDOUT:   %SubWith.type.6cb: type = facet_type <@SubWith.1, @SubWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.9c3: type = assoc_entity_type @SubWith.1, @SubWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.701: %SubWith.assoc_type.9c3 = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.4: type = fn_type @Int16.Op.4 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.4: %Int16.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1e8: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.4), @SubWith.1, @SubWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.3a5: %facet_type.1a5 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.1e8) [concrete]
// CHECK:STDOUT:   %.Self.frozen.214: %facet_type.19d = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.dab: type = pattern_type %facet_type.1a5 [concrete]
// CHECK:STDOUT:   %T.patt.2f4: %pattern_type.dab = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.657: type = facet_type <@MulWith.1, @MulWith.1(%i16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.038: %facet_type.657 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.29d: <witness> = lookup_impl_witness %.Self.038, @MulWith.1, @MulWith.1(%i16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.be7: type = impl_witness_access %MulWith.lookup_impl_witness.29d, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.c97: type = facet_type <@MulWith.1, @MulWith.1(%i16) & @Destroy where %impl.elem0.be7 = %Int16> [concrete]
// CHECK:STDOUT:   %MulWith.type.d26: type = facet_type <@MulWith.1, @MulWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.34c: type = assoc_entity_type @MulWith.1, @MulWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.818: %MulWith.assoc_type.34c = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.5: type = fn_type @Int16.Op.5 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.5: %Int16.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.e2b: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.5), @MulWith.1, @MulWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.726: %facet_type.c97 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.e2b) [concrete]
// CHECK:STDOUT:   %.Self.frozen.8ac: %facet_type.657 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e73: type = pattern_type %facet_type.c97 [concrete]
// CHECK:STDOUT:   %T.patt.309: %pattern_type.e73 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.567: type = facet_type <@DivWith.1, @DivWith.1(%i16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.249: %facet_type.567 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.74a: <witness> = lookup_impl_witness %.Self.249, @DivWith.1, @DivWith.1(%i16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.9bb: type = impl_witness_access %DivWith.lookup_impl_witness.74a, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.7d4: type = facet_type <@DivWith.1, @DivWith.1(%i16) & @Destroy where %impl.elem0.9bb = %Int16> [concrete]
// CHECK:STDOUT:   %DivWith.type.b4a: type = facet_type <@DivWith.1, @DivWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.5a4: type = assoc_entity_type @DivWith.1, @DivWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.f79: %DivWith.assoc_type.5a4 = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.6: type = fn_type @Int16.Op.6 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.6: %Int16.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21db: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.6), @DivWith.1, @DivWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.a04: %facet_type.7d4 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.21db) [concrete]
// CHECK:STDOUT:   %.Self.frozen.599: %facet_type.567 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.69b: type = pattern_type %facet_type.7d4 [concrete]
// CHECK:STDOUT:   %T.patt.441: %pattern_type.69b = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.b9f: type = facet_type <@ModWith.1, @ModWith.1(%i16) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.871: %facet_type.b9f = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.9bd: <witness> = lookup_impl_witness %.Self.871, @ModWith.1, @ModWith.1(%i16) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.136: type = impl_witness_access %ModWith.lookup_impl_witness.9bd, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.c43: type = facet_type <@ModWith.1, @ModWith.1(%i16) & @Destroy where %impl.elem0.136 = %Int16> [concrete]
// CHECK:STDOUT:   %ModWith.type.d61: type = facet_type <@ModWith.1, @ModWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.0e9: type = assoc_entity_type @ModWith.1, @ModWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.c65: %ModWith.assoc_type.0e9 = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.7: type = fn_type @Int16.Op.7 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.7: %Int16.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.6dd: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.7), @ModWith.1, @ModWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.a56: %facet_type.c43 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.6dd) [concrete]
// CHECK:STDOUT:   %.Self.frozen.4ae: %facet_type.b9f = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.5fe: type = pattern_type %facet_type.c43 [concrete]
// CHECK:STDOUT:   %T.patt.31c: %pattern_type.5fe = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.1: type = fn_type @Int32.Op.1 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.1: %Int32.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.2: <witness> = custom_witness (%Int32.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b33: %SubobjectDestroy.type = facet_value %Int32, (%custom_witness.5760f4.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.287: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b33) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2be: %Destroy.type = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2) [concrete]
// CHECK:STDOUT:   %facet_type.20d: type = facet_type <@AddWith.1, @AddWith.1(%Int32) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.e2a: %facet_type.20d = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.739: <witness> = lookup_impl_witness %.Self.e2a, @AddWith.1, @AddWith.1(%Int32) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.67d: type = impl_witness_access %AddWith.lookup_impl_witness.739, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.4cd: type = facet_type <@AddWith.1, @AddWith.1(%Int32) & @Destroy where %impl.elem0.67d = %Int32> [concrete]
// CHECK:STDOUT:   %AddWith.type.e0b: type = facet_type <@AddWith.1, @AddWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.be8: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.ea0: %AddWith.assoc_type.be8 = assoc_entity element1, imports.%Core.import_ref.8f9 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.8: type = fn_type @Int16.Op.8 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.8: %Int16.Op.type.83af6e.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.513476.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.8), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.e9e: %facet_type.4cd = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.513476.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.10b: %facet_type.20d = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.d5f: type = pattern_type %facet_type.4cd [concrete]
// CHECK:STDOUT:   %T.patt.7ac: %pattern_type.d5f = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.e81: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.47f: %pattern_type.8b4 = wrapper_binding_pattern result, %result.param_patt.e81 [concrete]
// CHECK:STDOUT:   %y.param_patt.e0c: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.9e1: %pattern_type.8b4 = wrapper_binding_pattern y, %y.param_patt.e0c [concrete]
// CHECK:STDOUT:   %facet_type.8ee: type = facet_type <@SubWith.1, @SubWith.1(%Int32) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.9f1: %facet_type.8ee = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.df9: <witness> = lookup_impl_witness %.Self.9f1, @SubWith.1, @SubWith.1(%Int32) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.fc0: type = impl_witness_access %SubWith.lookup_impl_witness.df9, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.49b: type = facet_type <@SubWith.1, @SubWith.1(%Int32) & @Destroy where %impl.elem0.fc0 = %Int32> [concrete]
// CHECK:STDOUT:   %SubWith.type.090: type = facet_type <@SubWith.1, @SubWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.dae: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.8a8: %SubWith.assoc_type.dae = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.9: type = fn_type @Int16.Op.9 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.9: %Int16.Op.type.83af6e.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.32cef1.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.9), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.64d: %facet_type.49b = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.32cef1.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.35f: %facet_type.8ee = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.60e: type = pattern_type %facet_type.49b [concrete]
// CHECK:STDOUT:   %T.patt.a68: %pattern_type.60e = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.c55: type = facet_type <@MulWith.1, @MulWith.1(%Int32) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.bdb: %facet_type.c55 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.a3d: <witness> = lookup_impl_witness %.Self.bdb, @MulWith.1, @MulWith.1(%Int32) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.11a: type = impl_witness_access %MulWith.lookup_impl_witness.a3d, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.13a: type = facet_type <@MulWith.1, @MulWith.1(%Int32) & @Destroy where %impl.elem0.11a = %Int32> [concrete]
// CHECK:STDOUT:   %MulWith.type.930: type = facet_type <@MulWith.1, @MulWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.ab1: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.57a: %MulWith.assoc_type.ab1 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.10: type = fn_type @Int16.Op.10 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.10: %Int16.Op.type.83af6e.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3a0675.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.10), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.2c4: %facet_type.13a = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.3a0675.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.1c5: %facet_type.c55 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.cf4: type = pattern_type %facet_type.13a [concrete]
// CHECK:STDOUT:   %T.patt.773: %pattern_type.cf4 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.6ed: type = facet_type <@DivWith.1, @DivWith.1(%Int32) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.e69: %facet_type.6ed = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.6f3: <witness> = lookup_impl_witness %.Self.e69, @DivWith.1, @DivWith.1(%Int32) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.c85: type = impl_witness_access %DivWith.lookup_impl_witness.6f3, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.95d: type = facet_type <@DivWith.1, @DivWith.1(%Int32) & @Destroy where %impl.elem0.c85 = %Int32> [concrete]
// CHECK:STDOUT:   %DivWith.type.937: type = facet_type <@DivWith.1, @DivWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.22f: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.8c7: %DivWith.assoc_type.22f = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.11: type = fn_type @Int16.Op.11 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.11: %Int16.Op.type.83af6e.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c32685.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.11), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.ffe: %facet_type.95d = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.c32685.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.958: %facet_type.6ed = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.b54: type = pattern_type %facet_type.95d [concrete]
// CHECK:STDOUT:   %T.patt.065: %pattern_type.b54 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.6fe: type = facet_type <@ModWith.1, @ModWith.1(%Int32) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.6e5: %facet_type.6fe = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.4e4: <witness> = lookup_impl_witness %.Self.6e5, @ModWith.1, @ModWith.1(%Int32) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.a52: type = impl_witness_access %ModWith.lookup_impl_witness.4e4, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.758: type = facet_type <@ModWith.1, @ModWith.1(%Int32) & @Destroy where %impl.elem0.a52 = %Int32> [concrete]
// CHECK:STDOUT:   %ModWith.type.a4b: type = facet_type <@ModWith.1, @ModWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.021: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.8ac: %ModWith.assoc_type.021 = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.12: type = fn_type @Int16.Op.12 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.12: %Int16.Op.type.83af6e.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.994c75.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.12), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.2b1: %facet_type.758 = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.994c75.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.a98: %facet_type.6fe = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.80b: type = pattern_type %facet_type.758 [concrete]
// CHECK:STDOUT:   %T.patt.2a3: %pattern_type.80b = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.323: type = facet_type <@AddWith.1, @AddWith.1(%Int16) & @Destroy where %impl.elem0.c56 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.2: type = fn_type @Int32.Op.2 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.2: %Int32.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ea1: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.2), @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.247: %facet_type.323 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.ea1) [concrete]
// CHECK:STDOUT:   %pattern_type.693: type = pattern_type %facet_type.323 [concrete]
// CHECK:STDOUT:   %T.patt.cfb: %pattern_type.693 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.27c: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.740: %pattern_type.8b4 = wrapper_binding_pattern x, %x.param_patt.27c [concrete]
// CHECK:STDOUT:   %facet_type.477: type = facet_type <@SubWith.1, @SubWith.1(%Int16) & @Destroy where %impl.elem0.d37 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.3: type = fn_type @Int32.Op.3 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.3: %Int32.Op.type.83af6e.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.576f: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.3), @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.a1f: %facet_type.477 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.576f) [concrete]
// CHECK:STDOUT:   %pattern_type.a2d: type = pattern_type %facet_type.477 [concrete]
// CHECK:STDOUT:   %T.patt.dba: %pattern_type.a2d = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.e4b: type = facet_type <@MulWith.1, @MulWith.1(%Int16) & @Destroy where %impl.elem0.f97 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.4: type = fn_type @Int32.Op.4 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.4: %Int32.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.751: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.4), @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.911: %facet_type.e4b = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.751) [concrete]
// CHECK:STDOUT:   %pattern_type.dd4: type = pattern_type %facet_type.e4b [concrete]
// CHECK:STDOUT:   %T.patt.1ea: %pattern_type.dd4 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.3da: type = facet_type <@DivWith.1, @DivWith.1(%Int16) & @Destroy where %impl.elem0.718 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.5: type = fn_type @Int32.Op.5 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.5: %Int32.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.9ad: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.5), @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.823: %facet_type.3da = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.9ad) [concrete]
// CHECK:STDOUT:   %pattern_type.7e0: type = pattern_type %facet_type.3da [concrete]
// CHECK:STDOUT:   %T.patt.378: %pattern_type.7e0 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.6c4: type = facet_type <@ModWith.1, @ModWith.1(%Int16) & @Destroy where %impl.elem0.a53 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.6: type = fn_type @Int32.Op.6 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.6: %Int32.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8a2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.6), @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.d9f: %facet_type.6c4 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.8a2) [concrete]
// CHECK:STDOUT:   %pattern_type.8e6: type = pattern_type %facet_type.6c4 [concrete]
// CHECK:STDOUT:   %T.patt.cb5: %pattern_type.8e6 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.7: type = fn_type @Int32.Op.7 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.7: %Int32.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.513476.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.7), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.72d: %facet_type.4cd = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.513476.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.8: type = fn_type @Int32.Op.8 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.8: %Int32.Op.type.83af6e.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.32cef1.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.8), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.bbb: %facet_type.49b = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.32cef1.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.9: type = fn_type @Int32.Op.9 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.9: %Int32.Op.type.83af6e.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3a0675.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.9), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.cf3: %facet_type.13a = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.3a0675.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.10: type = fn_type @Int32.Op.10 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.10: %Int32.Op.type.83af6e.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c32685.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.10), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.32e: %facet_type.95d = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.c32685.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.11: type = fn_type @Int32.Op.11 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.11: %Int32.Op.type.83af6e.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.994c75.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.11), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.2a4: %facet_type.758 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.994c75.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.1: type = fn_type @Int64.Op.1 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.1: %Int64.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.3: <witness> = custom_witness (%Int64.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.e30: %SubobjectDestroy.type = facet_value %Int64, (%custom_witness.5760f4.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8ae: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.e30) [concrete]
// CHECK:STDOUT:   %Destroy.facet.6f1: %Destroy.type = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3) [concrete]
// CHECK:STDOUT:   %facet_type.bf1: type = facet_type <@AddWith.1, @AddWith.1(%Int64) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.0a1: %facet_type.bf1 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.276: <witness> = lookup_impl_witness %.Self.0a1, @AddWith.1, @AddWith.1(%Int64) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.e35: type = impl_witness_access %AddWith.lookup_impl_witness.276, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.60d: type = facet_type <@AddWith.1, @AddWith.1(%Int64) & @Destroy where %impl.elem0.e35 = %Int64> [concrete]
// CHECK:STDOUT:   %y.param_patt.a08: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.069: %pattern_type.4aa = wrapper_binding_pattern y, %y.param_patt.a08 [concrete]
// CHECK:STDOUT:   %AddWith.type.9fa: type = facet_type <@AddWith.1, @AddWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.97f: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.1b0: %AddWith.assoc_type.97f = assoc_entity element1, imports.%Core.import_ref.8f9 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.6: type = fn_type @Op.6 [concrete]
// CHECK:STDOUT:   %Op.72717c.6: %Op.type.442b68.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f2f: <witness> = custom_witness (%Int64, %Op.72717c.6), @AddWith.1, @AddWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.c40: %facet_type.60d = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.f2f) [concrete]
// CHECK:STDOUT:   %.Self.frozen.1b0: %facet_type.bf1 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.cc0: type = pattern_type %facet_type.60d [concrete]
// CHECK:STDOUT:   %T.patt.6c9: %pattern_type.cc0 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.1e1: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.93b: %pattern_type.4aa = wrapper_binding_pattern result, %result.param_patt.1e1 [concrete]
// CHECK:STDOUT:   %facet_type.f9a: type = facet_type <@SubWith.1, @SubWith.1(%Int64) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.2bd: %facet_type.f9a = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.4ef: <witness> = lookup_impl_witness %.Self.2bd, @SubWith.1, @SubWith.1(%Int64) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.998: type = impl_witness_access %SubWith.lookup_impl_witness.4ef, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.2f0: type = facet_type <@SubWith.1, @SubWith.1(%Int64) & @Destroy where %impl.elem0.998 = %Int64> [concrete]
// CHECK:STDOUT:   %SubWith.type.e30: type = facet_type <@SubWith.1, @SubWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.4f8: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.720: %SubWith.assoc_type.4f8 = assoc_entity element1, imports.%Core.import_ref.4ed [concrete]
// CHECK:STDOUT:   %Op.type.442b68.7: type = fn_type @Op.7 [concrete]
// CHECK:STDOUT:   %Op.72717c.7: %Op.type.442b68.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.276: <witness> = custom_witness (%Int64, %Op.72717c.7), @SubWith.1, @SubWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.a65: %facet_type.2f0 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.276) [concrete]
// CHECK:STDOUT:   %.Self.frozen.d7d: %facet_type.f9a = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.0d4: type = pattern_type %facet_type.2f0 [concrete]
// CHECK:STDOUT:   %T.patt.7e4: %pattern_type.0d4 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.ce6: type = facet_type <@MulWith.1, @MulWith.1(%Int64) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.878: %facet_type.ce6 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.686: <witness> = lookup_impl_witness %.Self.878, @MulWith.1, @MulWith.1(%Int64) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.903: type = impl_witness_access %MulWith.lookup_impl_witness.686, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.1bd: type = facet_type <@MulWith.1, @MulWith.1(%Int64) & @Destroy where %impl.elem0.903 = %Int64> [concrete]
// CHECK:STDOUT:   %MulWith.type.e82: type = facet_type <@MulWith.1, @MulWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.940: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.b86: %MulWith.assoc_type.940 = assoc_entity element1, imports.%Core.import_ref.7ec [concrete]
// CHECK:STDOUT:   %Op.type.442b68.8: type = fn_type @Op.8 [concrete]
// CHECK:STDOUT:   %Op.72717c.8: %Op.type.442b68.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8e4: <witness> = custom_witness (%Int64, %Op.72717c.8), @MulWith.1, @MulWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.9e1: %facet_type.1bd = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.8e4) [concrete]
// CHECK:STDOUT:   %.Self.frozen.6b9: %facet_type.ce6 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.c0d: type = pattern_type %facet_type.1bd [concrete]
// CHECK:STDOUT:   %T.patt.093: %pattern_type.c0d = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.5de: type = facet_type <@DivWith.1, @DivWith.1(%Int64) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.634: %facet_type.5de = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.b2e: <witness> = lookup_impl_witness %.Self.634, @DivWith.1, @DivWith.1(%Int64) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.b03: type = impl_witness_access %DivWith.lookup_impl_witness.b2e, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.585: type = facet_type <@DivWith.1, @DivWith.1(%Int64) & @Destroy where %impl.elem0.b03 = %Int64> [concrete]
// CHECK:STDOUT:   %DivWith.type.908: type = facet_type <@DivWith.1, @DivWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.2dc: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.598: %DivWith.assoc_type.2dc = assoc_entity element1, imports.%Core.import_ref.1e3 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.9: type = fn_type @Op.9 [concrete]
// CHECK:STDOUT:   %Op.72717c.9: %Op.type.442b68.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.099: <witness> = custom_witness (%Int64, %Op.72717c.9), @DivWith.1, @DivWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.384: %facet_type.585 = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.099) [concrete]
// CHECK:STDOUT:   %.Self.frozen.af1: %facet_type.5de = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.a95: type = pattern_type %facet_type.585 [concrete]
// CHECK:STDOUT:   %T.patt.110: %pattern_type.a95 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.fd7: type = facet_type <@ModWith.1, @ModWith.1(%Int64) & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.013: %facet_type.fd7 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.90c: <witness> = lookup_impl_witness %.Self.013, @ModWith.1, @ModWith.1(%Int64) [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.eb7: type = impl_witness_access %ModWith.lookup_impl_witness.90c, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.c1b: type = facet_type <@ModWith.1, @ModWith.1(%Int64) & @Destroy where %impl.elem0.eb7 = %Int64> [concrete]
// CHECK:STDOUT:   %ModWith.type.86c: type = facet_type <@ModWith.1, @ModWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.ad2: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.599: %ModWith.assoc_type.ad2 = assoc_entity element1, imports.%Core.import_ref.60dd [concrete]
// CHECK:STDOUT:   %Op.type.442b68.10: type = fn_type @Op.10 [concrete]
// CHECK:STDOUT:   %Op.72717c.10: %Op.type.442b68.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.129: <witness> = custom_witness (%Int64, %Op.72717c.10), @ModWith.1, @ModWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.8b8: %facet_type.c1b = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.129) [concrete]
// CHECK:STDOUT:   %.Self.frozen.e55: %facet_type.fd7 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.863: type = pattern_type %facet_type.c1b [concrete]
// CHECK:STDOUT:   %T.patt.a44: %pattern_type.863 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.00b: type = facet_type <@AddWith.1, @AddWith.1(%Int32) & @Destroy where %impl.elem0.67d = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.11: type = fn_type @Op.11 [concrete]
// CHECK:STDOUT:   %Op.72717c.11: %Op.type.442b68.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.16b: <witness> = custom_witness (%Int64, %Op.72717c.11), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.240: %facet_type.00b = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3, %custom_witness.16b) [concrete]
// CHECK:STDOUT:   %pattern_type.a3c: type = pattern_type %facet_type.00b [concrete]
// CHECK:STDOUT:   %T.patt.c09: %pattern_type.a3c = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.e68: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.7aa: %pattern_type.4aa = wrapper_binding_pattern x, %x.param_patt.e68 [concrete]
// CHECK:STDOUT:   %facet_type.43c: type = facet_type <@SubWith.1, @SubWith.1(%Int32) & @Destroy where %impl.elem0.fc0 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.12: type = fn_type @Op.12 [concrete]
// CHECK:STDOUT:   %Op.72717c.12: %Op.type.442b68.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21a: <witness> = custom_witness (%Int64, %Op.72717c.12), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.0e8: %facet_type.43c = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3, %custom_witness.21a) [concrete]
// CHECK:STDOUT:   %pattern_type.88d: type = pattern_type %facet_type.43c [concrete]
// CHECK:STDOUT:   %T.patt.3e4: %pattern_type.88d = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.15a: type = facet_type <@MulWith.1, @MulWith.1(%Int32) & @Destroy where %impl.elem0.11a = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.13: type = fn_type @Op.13 [concrete]
// CHECK:STDOUT:   %Op.72717c.13: %Op.type.442b68.13 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.798: <witness> = custom_witness (%Int64, %Op.72717c.13), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.e16: %facet_type.15a = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3, %custom_witness.798) [concrete]
// CHECK:STDOUT:   %pattern_type.48b: type = pattern_type %facet_type.15a [concrete]
// CHECK:STDOUT:   %T.patt.e88: %pattern_type.48b = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.25e: type = facet_type <@DivWith.1, @DivWith.1(%Int32) & @Destroy where %impl.elem0.c85 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.14: type = fn_type @Op.14 [concrete]
// CHECK:STDOUT:   %Op.72717c.14: %Op.type.442b68.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.37f: <witness> = custom_witness (%Int64, %Op.72717c.14), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.727: %facet_type.25e = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3, %custom_witness.37f) [concrete]
// CHECK:STDOUT:   %pattern_type.54e: type = pattern_type %facet_type.25e [concrete]
// CHECK:STDOUT:   %T.patt.fcb: %pattern_type.54e = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.57d: type = facet_type <@ModWith.1, @ModWith.1(%Int32) & @Destroy where %impl.elem0.a52 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.15: type = fn_type @Op.15 [concrete]
// CHECK:STDOUT:   %Op.72717c.15: %Op.type.442b68.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.981: <witness> = custom_witness (%Int64, %Op.72717c.15), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.83b: %facet_type.57d = facet_value %Int64, (%DestroyImpl.impl_witness.8ae, %custom_witness.5760f4.3, %custom_witness.981) [concrete]
// CHECK:STDOUT:   %pattern_type.04a: type = pattern_type %facet_type.57d [concrete]
// CHECK:STDOUT:   %T.patt.f9b: %pattern_type.04a = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %U.patt.a4c: %pattern_type.e48 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.0d7df5.1: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.301222.1: %AddAssignWith.type.0d7df5.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.08473b.1: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.4dd194.1: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Other, %Self.301222.1) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.def524.1: %AddAssignWith.WithSelf.Op.type.4dd194.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.0d7df5.2: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.453: type = pattern_type %AddAssignWith.type.0d7df5.2 [symbolic]
// CHECK:STDOUT:   %T.patt.d2c: %pattern_type.453 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.301: %AddAssignWith.type.0d7df5.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.466: type = facet_access_type %T.301 [symbolic]
// CHECK:STDOUT:   %pattern_type.dbbd08.2: type = pattern_type %T.as_type.466 [symbolic]
// CHECK:STDOUT:   %x.patt.f78: %pattern_type.dbbd08.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.33f: %pattern_type.dbbd08.2 = var_param_pattern %x.patt.f78 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d1c4.4: type = pattern_type %U.67d [symbolic]
// CHECK:STDOUT:   %y.param_patt.be3: %pattern_type.51d1c4.4 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.678: %pattern_type.51d1c4.4 = wrapper_binding_pattern y, %y.param_patt.be3 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.08473b.2: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.cdf85b.2: %AddAssignWith.assoc_type.08473b.2 = assoc_entity element0, imports.%Core.import_ref.631 [symbolic]
// CHECK:STDOUT:   %require_complete.845: <witness> = require_complete_type %AddAssignWith.type.0d7df5.2 [symbolic]
// CHECK:STDOUT:   %assoc0.27b: %AddAssignWith.assoc_type.08473b.1 = assoc_entity element0, imports.%Core.import_ref.784 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness.ff5: <witness> = lookup_impl_witness %T.301, @AddAssignWith.1, @AddAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.4dd194.3: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%U.67d, %T.301) [symbolic]
// CHECK:STDOUT:   %.367: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.4dd194.3, %T.301 [symbolic]
// CHECK:STDOUT:   %impl.elem0.e95: %.367 = impl_witness_access %AddAssignWith.lookup_impl_witness.ff5, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d37: <specific function> = specific_impl_function %impl.elem0.e95, @AddAssignWith.WithSelf.Op(%U.67d, %T.301) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.d6f789.1: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ec7062.1: %SubAssignWith.type.d6f789.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.8211d1.1: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.eec4f7.1: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Other, %Self.ec7062.1) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.ad144f.1: %SubAssignWith.WithSelf.Op.type.eec4f7.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.d6f789.2: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.88a: type = pattern_type %SubAssignWith.type.d6f789.2 [symbolic]
// CHECK:STDOUT:   %T.patt.e5b: %pattern_type.88a = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.ec7: %SubAssignWith.type.d6f789.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.313: type = facet_access_type %T.ec7 [symbolic]
// CHECK:STDOUT:   %pattern_type.0288fd.2: type = pattern_type %T.as_type.313 [symbolic]
// CHECK:STDOUT:   %x.patt.1f5: %pattern_type.0288fd.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.e04: %pattern_type.0288fd.2 = var_param_pattern %x.patt.1f5 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.8211d1.2: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.8dd638.2: %SubAssignWith.assoc_type.8211d1.2 = assoc_entity element0, imports.%Core.import_ref.121 [symbolic]
// CHECK:STDOUT:   %require_complete.3bf: <witness> = require_complete_type %SubAssignWith.type.d6f789.2 [symbolic]
// CHECK:STDOUT:   %assoc0.7e5: %SubAssignWith.assoc_type.8211d1.1 = assoc_entity element0, imports.%Core.import_ref.d79 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness.c3d: <witness> = lookup_impl_witness %T.ec7, @SubAssignWith.1, @SubAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.eec4f7.3: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%U.67d, %T.ec7) [symbolic]
// CHECK:STDOUT:   %.fa2: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.eec4f7.3, %T.ec7 [symbolic]
// CHECK:STDOUT:   %impl.elem0.802: %.fa2 = impl_witness_access %SubAssignWith.lookup_impl_witness.c3d, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.ed2: <specific function> = specific_impl_function %impl.elem0.802, @SubAssignWith.WithSelf.Op(%U.67d, %T.ec7) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.9ac9dd.1: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.f09e2a.1: %MulAssignWith.type.9ac9dd.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5adc6f.1: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.3474b6.1: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Other, %Self.f09e2a.1) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.25fb7b.1: %MulAssignWith.WithSelf.Op.type.3474b6.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.9ac9dd.2: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.0c1: type = pattern_type %MulAssignWith.type.9ac9dd.2 [symbolic]
// CHECK:STDOUT:   %T.patt.5ed: %pattern_type.0c1 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.f09: %MulAssignWith.type.9ac9dd.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.241: type = facet_access_type %T.f09 [symbolic]
// CHECK:STDOUT:   %pattern_type.2d0ab2.2: type = pattern_type %T.as_type.241 [symbolic]
// CHECK:STDOUT:   %x.patt.b90: %pattern_type.2d0ab2.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.c52: %pattern_type.2d0ab2.2 = var_param_pattern %x.patt.b90 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5adc6f.2: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.38d361.2: %MulAssignWith.assoc_type.5adc6f.2 = assoc_entity element0, imports.%Core.import_ref.e66 [symbolic]
// CHECK:STDOUT:   %require_complete.f6f: <witness> = require_complete_type %MulAssignWith.type.9ac9dd.2 [symbolic]
// CHECK:STDOUT:   %assoc0.498: %MulAssignWith.assoc_type.5adc6f.1 = assoc_entity element0, imports.%Core.import_ref.758 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness.2a0: <witness> = lookup_impl_witness %T.f09, @MulAssignWith.1, @MulAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.3474b6.3: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%U.67d, %T.f09) [symbolic]
// CHECK:STDOUT:   %.d6a: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.3474b6.3, %T.f09 [symbolic]
// CHECK:STDOUT:   %impl.elem0.000: %.d6a = impl_witness_access %MulAssignWith.lookup_impl_witness.2a0, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.697: <specific function> = specific_impl_function %impl.elem0.000, @MulAssignWith.WithSelf.Op(%U.67d, %T.f09) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.42decf.1: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.20557d.1: %DivAssignWith.type.42decf.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a63.1: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.607a73.1: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Other, %Self.20557d.1) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.a86636.1: %DivAssignWith.WithSelf.Op.type.607a73.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.42decf.2: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.fcf: type = pattern_type %DivAssignWith.type.42decf.2 [symbolic]
// CHECK:STDOUT:   %T.patt.c8b: %pattern_type.fcf = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.205: %DivAssignWith.type.42decf.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.08e: type = facet_access_type %T.205 [symbolic]
// CHECK:STDOUT:   %pattern_type.ed1e7d.2: type = pattern_type %T.as_type.08e [symbolic]
// CHECK:STDOUT:   %x.patt.a65: %pattern_type.ed1e7d.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.9c9: %pattern_type.ed1e7d.2 = var_param_pattern %x.patt.a65 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a63.2: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.f983ec.2: %DivAssignWith.assoc_type.4e8a63.2 = assoc_entity element0, imports.%Core.import_ref.26b [symbolic]
// CHECK:STDOUT:   %require_complete.c5c: <witness> = require_complete_type %DivAssignWith.type.42decf.2 [symbolic]
// CHECK:STDOUT:   %assoc0.bd0: %DivAssignWith.assoc_type.4e8a63.1 = assoc_entity element0, imports.%Core.import_ref.49f [symbolic]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness.577: <witness> = lookup_impl_witness %T.205, @DivAssignWith.1, @DivAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.607a73.3: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%U.67d, %T.205) [symbolic]
// CHECK:STDOUT:   %.2af: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.607a73.3, %T.205 [symbolic]
// CHECK:STDOUT:   %impl.elem0.d82: %.2af = impl_witness_access %DivAssignWith.lookup_impl_witness.577, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c13: <specific function> = specific_impl_function %impl.elem0.d82, @DivAssignWith.WithSelf.Op(%U.67d, %T.205) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.e8e61c.1: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.01b57a.1: %ModAssignWith.type.e8e61c.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d13e.1: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.94c300.1: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Other, %Self.01b57a.1) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.68b15d.1: %ModAssignWith.WithSelf.Op.type.94c300.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.e8e61c.2: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.9d6: type = pattern_type %ModAssignWith.type.e8e61c.2 [symbolic]
// CHECK:STDOUT:   %T.patt.6a9: %pattern_type.9d6 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.01b: %ModAssignWith.type.e8e61c.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.706: type = facet_access_type %T.01b [symbolic]
// CHECK:STDOUT:   %pattern_type.72aa70.2: type = pattern_type %T.as_type.706 [symbolic]
// CHECK:STDOUT:   %x.patt.f96: %pattern_type.72aa70.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.8b4: %pattern_type.72aa70.2 = var_param_pattern %x.patt.f96 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d13e.2: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.37dfcc.2: %ModAssignWith.assoc_type.01d13e.2 = assoc_entity element0, imports.%Core.import_ref.407 [symbolic]
// CHECK:STDOUT:   %require_complete.2514: <witness> = require_complete_type %ModAssignWith.type.e8e61c.2 [symbolic]
// CHECK:STDOUT:   %assoc0.bfa: %ModAssignWith.assoc_type.01d13e.1 = assoc_entity element0, imports.%Core.import_ref.513 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness.42e: <witness> = lookup_impl_witness %T.01b, @ModAssignWith.1, @ModAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.94c300.3: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%U.67d, %T.01b) [symbolic]
// CHECK:STDOUT:   %.138: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.94c300.3, %T.01b [symbolic]
// CHECK:STDOUT:   %impl.elem0.9ea: %.138 = impl_witness_access %ModAssignWith.lookup_impl_witness.42e, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c28: <specific function> = specific_impl_function %impl.elem0.9ea, @ModAssignWith.WithSelf.Op(%U.67d, %T.01b) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.8d8: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.82a: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.2c4: %AddAssignWith.assoc_type.82a = assoc_entity element0, imports.%Core.import_ref.631 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.13: type = fn_type @Int16.Op.13 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.13: %Int16.Op.type.83af6e.13 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.2fc: <witness> = custom_witness (%Int16.Op.4dca31.13), @AddAssignWith.1, @AddAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.350: %AddAssignWith.type.8d8 = facet_value %Int16, (%custom_witness.2fc) [concrete]
// CHECK:STDOUT:   %pattern_type.068: type = pattern_type %AddAssignWith.type.8d8 [concrete]
// CHECK:STDOUT:   %T.patt.024: %pattern_type.068 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.patt.49e: %pattern_type.785 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.69a: %pattern_type.785 = var_param_pattern %x.patt.49e [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.3b5: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.ecb: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.848: %SubAssignWith.assoc_type.ecb = assoc_entity element0, imports.%Core.import_ref.121 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.14: type = fn_type @Int16.Op.14 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.14: %Int16.Op.type.83af6e.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21df: <witness> = custom_witness (%Int16.Op.4dca31.14), @SubAssignWith.1, @SubAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.587: %SubAssignWith.type.3b5 = facet_value %Int16, (%custom_witness.21df) [concrete]
// CHECK:STDOUT:   %pattern_type.6f8: type = pattern_type %SubAssignWith.type.3b5 [concrete]
// CHECK:STDOUT:   %T.patt.cb1: %pattern_type.6f8 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.1b7: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.89a: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.459: %MulAssignWith.assoc_type.89a = assoc_entity element0, imports.%Core.import_ref.e66 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.15: type = fn_type @Int16.Op.15 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.15: %Int16.Op.type.83af6e.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.81e: <witness> = custom_witness (%Int16.Op.4dca31.15), @MulAssignWith.1, @MulAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.dca: %MulAssignWith.type.1b7 = facet_value %Int16, (%custom_witness.81e) [concrete]
// CHECK:STDOUT:   %pattern_type.edf: type = pattern_type %MulAssignWith.type.1b7 [concrete]
// CHECK:STDOUT:   %T.patt.a51: %pattern_type.edf = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.a66: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.fae: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.e20: %DivAssignWith.assoc_type.fae = assoc_entity element0, imports.%Core.import_ref.26b [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.16: type = fn_type @Int16.Op.16 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.16: %Int16.Op.type.83af6e.16 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.787: <witness> = custom_witness (%Int16.Op.4dca31.16), @DivAssignWith.1, @DivAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.eaa: %DivAssignWith.type.a66 = facet_value %Int16, (%custom_witness.787) [concrete]
// CHECK:STDOUT:   %pattern_type.cc7: type = pattern_type %DivAssignWith.type.a66 [concrete]
// CHECK:STDOUT:   %T.patt.284: %pattern_type.cc7 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.f16: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.725: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.a50: %ModAssignWith.assoc_type.725 = assoc_entity element0, imports.%Core.import_ref.407 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.17: type = fn_type @Int16.Op.17 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.17: %Int16.Op.type.83af6e.17 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c25: <witness> = custom_witness (%Int16.Op.4dca31.17), @ModAssignWith.1, @ModAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.730: %ModAssignWith.type.f16 = facet_value %Int16, (%custom_witness.c25) [concrete]
// CHECK:STDOUT:   %pattern_type.df5: type = pattern_type %ModAssignWith.type.f16 [concrete]
// CHECK:STDOUT:   %T.patt.6d8: %pattern_type.df5 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.1d0: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.c4c: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.581: %AddAssignWith.assoc_type.c4c = assoc_entity element0, imports.%Core.import_ref.631 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.12: type = fn_type @Int32.Op.12 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.12: %Int32.Op.type.83af6e.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.17487e.1: <witness> = custom_witness (%Int32.Op.4dca31.12), @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.a01: %AddAssignWith.type.1d0 = facet_value %Int32, (%custom_witness.17487e.1) [concrete]
// CHECK:STDOUT:   %pattern_type.634: type = pattern_type %AddAssignWith.type.1d0 [concrete]
// CHECK:STDOUT:   %T.patt.4f0: %pattern_type.634 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.patt.d79: %pattern_type.8b4 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.0c7: %pattern_type.8b4 = var_param_pattern %x.patt.d79 [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.0e5: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.2e9: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.8fd: %SubAssignWith.assoc_type.2e9 = assoc_entity element0, imports.%Core.import_ref.121 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.14: type = fn_type @Int32.Op.14 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.14: %Int32.Op.type.83af6e.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ebd70f.1: <witness> = custom_witness (%Int32.Op.4dca31.14), @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.c22: %SubAssignWith.type.0e5 = facet_value %Int32, (%custom_witness.ebd70f.1) [concrete]
// CHECK:STDOUT:   %pattern_type.d0d: type = pattern_type %SubAssignWith.type.0e5 [concrete]
// CHECK:STDOUT:   %T.patt.4bf: %pattern_type.d0d = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.7c1: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.cbc: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.c3e: %MulAssignWith.assoc_type.cbc = assoc_entity element0, imports.%Core.import_ref.e66 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.15: type = fn_type @Int32.Op.15 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.15: %Int32.Op.type.83af6e.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.636b34.1: <witness> = custom_witness (%Int32.Op.4dca31.15), @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.cbf: %MulAssignWith.type.7c1 = facet_value %Int32, (%custom_witness.636b34.1) [concrete]
// CHECK:STDOUT:   %pattern_type.2f9: type = pattern_type %MulAssignWith.type.7c1 [concrete]
// CHECK:STDOUT:   %T.patt.81d: %pattern_type.2f9 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.957: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.776: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.3d7: %DivAssignWith.assoc_type.776 = assoc_entity element0, imports.%Core.import_ref.26b [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.16: type = fn_type @Int32.Op.16 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.16: %Int32.Op.type.83af6e.16 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.45756b.1: <witness> = custom_witness (%Int32.Op.4dca31.16), @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.49e: %DivAssignWith.type.957 = facet_value %Int32, (%custom_witness.45756b.1) [concrete]
// CHECK:STDOUT:   %pattern_type.379: type = pattern_type %DivAssignWith.type.957 [concrete]
// CHECK:STDOUT:   %T.patt.335: %pattern_type.379 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.438: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.7d0: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.735: %ModAssignWith.assoc_type.7d0 = assoc_entity element0, imports.%Core.import_ref.407 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.17: type = fn_type @Int32.Op.17 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.17: %Int32.Op.type.83af6e.17 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.773f24.1: <witness> = custom_witness (%Int32.Op.4dca31.17), @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.6b0: %ModAssignWith.type.438 = facet_value %Int32, (%custom_witness.773f24.1) [concrete]
// CHECK:STDOUT:   %pattern_type.8dc: type = pattern_type %ModAssignWith.type.438 [concrete]
// CHECK:STDOUT:   %T.patt.727: %pattern_type.8dc = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.2: type = fn_type @Int64.Op.2 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.2: %Int64.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.17487e.2: <witness> = custom_witness (%Int64.Op.4dca31.2), @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.6cc: %AddAssignWith.type.1d0 = facet_value %Int64, (%custom_witness.17487e.2) [concrete]
// CHECK:STDOUT:   %x.patt.ace: %pattern_type.4aa = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.b33: %pattern_type.4aa = var_param_pattern %x.patt.ace [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.4: type = fn_type @Int64.Op.4 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.4: %Int64.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ebd70f.2: <witness> = custom_witness (%Int64.Op.4dca31.4), @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.6a8: %SubAssignWith.type.0e5 = facet_value %Int64, (%custom_witness.ebd70f.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.5: type = fn_type @Int64.Op.5 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.5: %Int64.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.636b34.2: <witness> = custom_witness (%Int64.Op.4dca31.5), @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.c67: %MulAssignWith.type.7c1 = facet_value %Int64, (%custom_witness.636b34.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.6: type = fn_type @Int64.Op.6 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.6: %Int64.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.45756b.2: <witness> = custom_witness (%Int64.Op.4dca31.6), @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.cc5: %DivAssignWith.type.957 = facet_value %Int64, (%custom_witness.45756b.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.7: type = fn_type @Int64.Op.7 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.7: %Int64.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.773f24.2: <witness> = custom_witness (%Int64.Op.4dca31.7), @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.9f0: %ModAssignWith.type.438 = facet_value %Int64, (%custom_witness.773f24.2) [concrete]
// CHECK:STDOUT:   %Inc.type: type = facet_type <@Inc> [concrete]
// CHECK:STDOUT:   %pattern_type.d5a: type = pattern_type %Inc.type [concrete]
// CHECK:STDOUT:   %T.patt.95c: %pattern_type.d5a = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.242: %Inc.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.2b5: type = facet_access_type %T.242 [symbolic]
// CHECK:STDOUT:   %pattern_type.712f3e.2: type = pattern_type %T.as_type.2b5 [symbolic]
// CHECK:STDOUT:   %x.patt.e60: %pattern_type.712f3e.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.414: %pattern_type.712f3e.2 = var_param_pattern %x.patt.e60 [symbolic]
// CHECK:STDOUT:   %Inc.lookup_impl_witness: <witness> = lookup_impl_witness %T.242, @Inc [symbolic]
// CHECK:STDOUT:   %Inc.WithSelf.Op.type.4e2311.2: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%T.242) [symbolic]
// CHECK:STDOUT:   %.da33: type = fn_type_with_self_type %Inc.WithSelf.Op.type.4e2311.2, %T.242 [symbolic]
// CHECK:STDOUT:   %impl.elem0.4e1: %.da33 = impl_witness_access %Inc.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.c3e: <specific function> = specific_impl_function %impl.elem0.4e1, @Inc.WithSelf.Op(%T.242) [symbolic]
// CHECK:STDOUT:   %Dec.type: type = facet_type <@Dec> [concrete]
// CHECK:STDOUT:   %pattern_type.43f: type = pattern_type %Dec.type [concrete]
// CHECK:STDOUT:   %T.patt.140: %pattern_type.43f = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.fd2: %Dec.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.036: type = facet_access_type %T.fd2 [symbolic]
// CHECK:STDOUT:   %pattern_type.b71645.2: type = pattern_type %T.as_type.036 [symbolic]
// CHECK:STDOUT:   %x.patt.21a: %pattern_type.b71645.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.9b71: %pattern_type.b71645.2 = var_param_pattern %x.patt.21a [symbolic]
// CHECK:STDOUT:   %Dec.lookup_impl_witness: <witness> = lookup_impl_witness %T.fd2, @Dec [symbolic]
// CHECK:STDOUT:   %Dec.WithSelf.Op.type.a644b2.2: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%T.fd2) [symbolic]
// CHECK:STDOUT:   %.27c: type = fn_type_with_self_type %Dec.WithSelf.Op.type.a644b2.2, %T.fd2 [symbolic]
// CHECK:STDOUT:   %impl.elem0.110: %.27c = impl_witness_access %Dec.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.66a: <specific function> = specific_impl_function %impl.elem0.110, @Dec.WithSelf.Op(%T.fd2) [symbolic]
// CHECK:STDOUT:   %Negate.type: type = facet_type <@Negate> [concrete]
// CHECK:STDOUT:   %facet_type.51f: type = facet_type <@Negate & @Destroy> [concrete]
// CHECK:STDOUT:   %.Self.e83: %facet_type.51f = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %Negate.lookup_impl_witness.934: <witness> = lookup_impl_witness %.Self.e83, @Negate [symbolic_self]
// CHECK:STDOUT:   %impl.elem0.b61: type = impl_witness_access %Negate.lookup_impl_witness.934, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.255: type = facet_type <@Negate & @Destroy where %impl.elem0.b61 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.805: type = pattern_type %facet_type.255 [symbolic]
// CHECK:STDOUT:   %T.patt.1ed: %pattern_type.805 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.717: %facet_type.255 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %y.param_patt.640: %pattern_type.56eaf4.1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.d82: %pattern_type.56eaf4.1 = wrapper_binding_pattern y, %y.param_patt.640 [symbolic]
// CHECK:STDOUT:   %T.as_type.c4c: type = facet_access_type %T.717 [symbolic]
// CHECK:STDOUT:   %pattern_type.290: type = pattern_type %T.as_type.c4c [symbolic]
// CHECK:STDOUT:   %x.param_patt.504: %pattern_type.290 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.7c1: %pattern_type.290 = wrapper_binding_pattern x, %x.param_patt.504 [symbolic]
// CHECK:STDOUT:   %Negate.lookup_impl_witness.568: <witness> = lookup_impl_witness %T.717, @Negate [symbolic]
// CHECK:STDOUT:   %Negate.facet.af6: %Negate.type = facet_value %T.as_type.c4c, (%Negate.lookup_impl_witness.568) [symbolic]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.566: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.af6) [symbolic]
// CHECK:STDOUT:   %.7d35: type = fn_type_with_self_type %Negate.WithSelf.Op.type.566, %Negate.facet.af6 [symbolic]
// CHECK:STDOUT:   %impl.elem1.70f: %.7d35 = impl_witness_access %Negate.lookup_impl_witness.568, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.812: <specific function> = specific_impl_function %impl.elem1.70f, @Negate.WithSelf.Op(%Negate.facet.af6) [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.18: type = fn_type @Int32.Op.18 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.18: %Int32.Op.type.83af6e.18 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f3f8: <witness> = custom_witness (%Int32.Op.4dca31.18), @Inc [concrete]
// CHECK:STDOUT:   %Inc.facet.f8e: %Inc.type = facet_value %Int32, (%custom_witness.f3f8) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.19: type = fn_type @Int32.Op.19 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.19: %Int32.Op.type.83af6e.19 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b24: <witness> = custom_witness (%Int32.Op.4dca31.19), @Dec [concrete]
// CHECK:STDOUT:   %Dec.facet.2d8: %Dec.type = facet_value %Int32, (%custom_witness.b24) [concrete]
// CHECK:STDOUT:   %facet_type.82f: type = facet_type <@Negate & @Destroy where %impl.elem0.b61 = %Int64> [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.18: type = fn_type @Int16.Op.18 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.18: %Int16.Op.type.83af6e.18 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.100: <witness> = custom_witness (%Int64, %Int16.Op.4dca31.18), @Negate [concrete]
// CHECK:STDOUT:   %facet_value.7be: %facet_type.82f = facet_value %Int16, (%DestroyImpl.impl_witness.a9e, %custom_witness.5760f4.1, %custom_witness.100) [concrete]
// CHECK:STDOUT:   %pattern_type.ed10: type = pattern_type %facet_type.82f [concrete]
// CHECK:STDOUT:   %T.patt.fff: %pattern_type.ed10 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %facet_type.53e: type = facet_type <@Negate & @Destroy where %impl.elem0.b61 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.20: type = fn_type @Int32.Op.20 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.20: %Int32.Op.type.83af6e.20 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.a85: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.20), @Negate [concrete]
// CHECK:STDOUT:   %facet_value.271: %facet_type.53e = facet_value %Int32, (%DestroyImpl.impl_witness.287, %custom_witness.5760f4.2, %custom_witness.a85) [concrete]
// CHECK:STDOUT:   %pattern_type.353: type = pattern_type %facet_type.53e [concrete]
// CHECK:STDOUT:   %T.patt.226: %pattern_type.353 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %complete_type.aad: <witness> = complete_type_witness %AddWith.type.906 [concrete]
// CHECK:STDOUT:   %AddWith.facet.e58: %AddWith.type.906 = facet_value %i16, (%custom_witness.cba) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.938: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int16, %AddWith.facet.e58) [concrete]
// CHECK:STDOUT:   %.5e9: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.938, %AddWith.facet.e58 [concrete]
// CHECK:STDOUT:   %complete_type.191: <witness> = complete_type_witness %SubWith.type.c22 [concrete]
// CHECK:STDOUT:   %SubWith.facet.39f: %SubWith.type.c22 = facet_value %i16, (%custom_witness.354) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.6c6: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int16, %SubWith.facet.39f) [concrete]
// CHECK:STDOUT:   %.ef0a: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.6c6, %SubWith.facet.39f [concrete]
// CHECK:STDOUT:   %complete_type.13c: <witness> = complete_type_witness %MulWith.type.eb4 [concrete]
// CHECK:STDOUT:   %MulWith.facet.1af: %MulWith.type.eb4 = facet_value %i16, (%custom_witness.3c3) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.72a: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int16, %MulWith.facet.1af) [concrete]
// CHECK:STDOUT:   %.541: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.72a, %MulWith.facet.1af [concrete]
// CHECK:STDOUT:   %complete_type.279: <witness> = complete_type_witness %DivWith.type.074 [concrete]
// CHECK:STDOUT:   %DivWith.facet.1f7: %DivWith.type.074 = facet_value %i16, (%custom_witness.8d0) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.afe: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int16, %DivWith.facet.1f7) [concrete]
// CHECK:STDOUT:   %.884: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.afe, %DivWith.facet.1f7 [concrete]
// CHECK:STDOUT:   %complete_type.8ee: <witness> = complete_type_witness %ModWith.type.631 [concrete]
// CHECK:STDOUT:   %ModWith.facet.7f5: %ModWith.type.631 = facet_value %i16, (%custom_witness.169) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.0c9: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int16, %ModWith.facet.7f5) [concrete]
// CHECK:STDOUT:   %.d6e: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.0c9, %ModWith.facet.7f5 [concrete]
// CHECK:STDOUT:   %complete_type.425: <witness> = complete_type_witness %AddWith.type.73c [concrete]
// CHECK:STDOUT:   %AddWith.facet.845: %AddWith.type.73c = facet_value %Int16, (%custom_witness.b79) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.ad3: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%i16, %AddWith.facet.845) [concrete]
// CHECK:STDOUT:   %.a84: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.ad3, %AddWith.facet.845 [concrete]
// CHECK:STDOUT:   %complete_type.800: <witness> = complete_type_witness %SubWith.type.6cb [concrete]
// CHECK:STDOUT:   %SubWith.facet.35d: %SubWith.type.6cb = facet_value %Int16, (%custom_witness.1e8) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.12b: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%i16, %SubWith.facet.35d) [concrete]
// CHECK:STDOUT:   %.955: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.12b, %SubWith.facet.35d [concrete]
// CHECK:STDOUT:   %complete_type.422: <witness> = complete_type_witness %MulWith.type.d26 [concrete]
// CHECK:STDOUT:   %MulWith.facet.a95: %MulWith.type.d26 = facet_value %Int16, (%custom_witness.e2b) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.ba8: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%i16, %MulWith.facet.a95) [concrete]
// CHECK:STDOUT:   %.4b1: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.ba8, %MulWith.facet.a95 [concrete]
// CHECK:STDOUT:   %complete_type.5f6: <witness> = complete_type_witness %DivWith.type.b4a [concrete]
// CHECK:STDOUT:   %DivWith.facet.f65: %DivWith.type.b4a = facet_value %Int16, (%custom_witness.21db) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.8df: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%i16, %DivWith.facet.f65) [concrete]
// CHECK:STDOUT:   %.650: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.8df, %DivWith.facet.f65 [concrete]
// CHECK:STDOUT:   %complete_type.b25: <witness> = complete_type_witness %ModWith.type.d61 [concrete]
// CHECK:STDOUT:   %ModWith.facet.633: %ModWith.type.d61 = facet_value %Int16, (%custom_witness.6dd) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.5de: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%i16, %ModWith.facet.633) [concrete]
// CHECK:STDOUT:   %.fd1: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.5de, %ModWith.facet.633 [concrete]
// CHECK:STDOUT:   %complete_type.c70: <witness> = complete_type_witness %AddWith.type.e0b [concrete]
// CHECK:STDOUT:   %AddWith.facet.a6a: %AddWith.type.e0b = facet_value %Int16, (%custom_witness.513476.1) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.979: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.a6a) [concrete]
// CHECK:STDOUT:   %.62b: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.979, %AddWith.facet.a6a [concrete]
// CHECK:STDOUT:   %complete_type.d79: <witness> = complete_type_witness %SubWith.type.090 [concrete]
// CHECK:STDOUT:   %SubWith.facet.d77: %SubWith.type.090 = facet_value %Int16, (%custom_witness.32cef1.1) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.682: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.d77) [concrete]
// CHECK:STDOUT:   %.d041: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.682, %SubWith.facet.d77 [concrete]
// CHECK:STDOUT:   %complete_type.7e8: <witness> = complete_type_witness %MulWith.type.930 [concrete]
// CHECK:STDOUT:   %MulWith.facet.1b8: %MulWith.type.930 = facet_value %Int16, (%custom_witness.3a0675.1) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.a83: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.1b8) [concrete]
// CHECK:STDOUT:   %.e1e: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.a83, %MulWith.facet.1b8 [concrete]
// CHECK:STDOUT:   %complete_type.3d5: <witness> = complete_type_witness %DivWith.type.937 [concrete]
// CHECK:STDOUT:   %DivWith.facet.fb0: %DivWith.type.937 = facet_value %Int16, (%custom_witness.c32685.1) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.281: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.fb0) [concrete]
// CHECK:STDOUT:   %.6d4: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.281, %DivWith.facet.fb0 [concrete]
// CHECK:STDOUT:   %complete_type.ab7: <witness> = complete_type_witness %ModWith.type.a4b [concrete]
// CHECK:STDOUT:   %ModWith.facet.6f2: %ModWith.type.a4b = facet_value %Int16, (%custom_witness.994c75.1) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.fd9: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.6f2) [concrete]
// CHECK:STDOUT:   %.555: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.fd9, %ModWith.facet.6f2 [concrete]
// CHECK:STDOUT:   %AddWith.facet.ac4: %AddWith.type.906 = facet_value %Int32, (%custom_witness.ea1) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.ff8: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int16, %AddWith.facet.ac4) [concrete]
// CHECK:STDOUT:   %.e9d: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.ff8, %AddWith.facet.ac4 [concrete]
// CHECK:STDOUT:   %SubWith.facet.932: %SubWith.type.c22 = facet_value %Int32, (%custom_witness.576f) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.784: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int16, %SubWith.facet.932) [concrete]
// CHECK:STDOUT:   %.05d: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.784, %SubWith.facet.932 [concrete]
// CHECK:STDOUT:   %MulWith.facet.ed5: %MulWith.type.eb4 = facet_value %Int32, (%custom_witness.751) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.836: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int16, %MulWith.facet.ed5) [concrete]
// CHECK:STDOUT:   %.f59: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.836, %MulWith.facet.ed5 [concrete]
// CHECK:STDOUT:   %DivWith.facet.5b5: %DivWith.type.074 = facet_value %Int32, (%custom_witness.9ad) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.38e: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int16, %DivWith.facet.5b5) [concrete]
// CHECK:STDOUT:   %.5f7: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.38e, %DivWith.facet.5b5 [concrete]
// CHECK:STDOUT:   %ModWith.facet.5d3: %ModWith.type.631 = facet_value %Int32, (%custom_witness.8a2) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.ec4: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int16, %ModWith.facet.5d3) [concrete]
// CHECK:STDOUT:   %.4e8: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.ec4, %ModWith.facet.5d3 [concrete]
// CHECK:STDOUT:   %AddWith.facet.d33: %AddWith.type.e0b = facet_value %Int32, (%custom_witness.513476.2) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.cda: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.d33) [concrete]
// CHECK:STDOUT:   %.1e5: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.cda, %AddWith.facet.d33 [concrete]
// CHECK:STDOUT:   %SubWith.facet.d20: %SubWith.type.090 = facet_value %Int32, (%custom_witness.32cef1.2) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.5b2: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.d20) [concrete]
// CHECK:STDOUT:   %.ef6: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.5b2, %SubWith.facet.d20 [concrete]
// CHECK:STDOUT:   %MulWith.facet.daa: %MulWith.type.930 = facet_value %Int32, (%custom_witness.3a0675.2) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.0d4: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.daa) [concrete]
// CHECK:STDOUT:   %.831: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.0d4, %MulWith.facet.daa [concrete]
// CHECK:STDOUT:   %DivWith.facet.6cb: %DivWith.type.937 = facet_value %Int32, (%custom_witness.c32685.2) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.830: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.6cb) [concrete]
// CHECK:STDOUT:   %.e09: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.830, %DivWith.facet.6cb [concrete]
// CHECK:STDOUT:   %ModWith.facet.afb: %ModWith.type.a4b = facet_value %Int32, (%custom_witness.994c75.2) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.e83: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.afb) [concrete]
// CHECK:STDOUT:   %.fc7: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.e83, %ModWith.facet.afb [concrete]
// CHECK:STDOUT:   %complete_type.189: <witness> = complete_type_witness %AddWith.type.9fa [concrete]
// CHECK:STDOUT:   %AddWith.facet.602: %AddWith.type.9fa = facet_value %Int32, (%custom_witness.f2f) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.403: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int64, %AddWith.facet.602) [concrete]
// CHECK:STDOUT:   %.30f: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.403, %AddWith.facet.602 [concrete]
// CHECK:STDOUT:   %complete_type.623: <witness> = complete_type_witness %SubWith.type.e30 [concrete]
// CHECK:STDOUT:   %SubWith.facet.e4c: %SubWith.type.e30 = facet_value %Int32, (%custom_witness.276) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.7b5: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int64, %SubWith.facet.e4c) [concrete]
// CHECK:STDOUT:   %.ad4: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.7b5, %SubWith.facet.e4c [concrete]
// CHECK:STDOUT:   %complete_type.34f: <witness> = complete_type_witness %MulWith.type.e82 [concrete]
// CHECK:STDOUT:   %MulWith.facet.8c1: %MulWith.type.e82 = facet_value %Int32, (%custom_witness.8e4) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.074: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int64, %MulWith.facet.8c1) [concrete]
// CHECK:STDOUT:   %.2d1: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.074, %MulWith.facet.8c1 [concrete]
// CHECK:STDOUT:   %complete_type.ee8: <witness> = complete_type_witness %DivWith.type.908 [concrete]
// CHECK:STDOUT:   %DivWith.facet.99c: %DivWith.type.908 = facet_value %Int32, (%custom_witness.099) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.72e: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int64, %DivWith.facet.99c) [concrete]
// CHECK:STDOUT:   %.171: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.72e, %DivWith.facet.99c [concrete]
// CHECK:STDOUT:   %complete_type.0a2: <witness> = complete_type_witness %ModWith.type.86c [concrete]
// CHECK:STDOUT:   %ModWith.facet.67e: %ModWith.type.86c = facet_value %Int32, (%custom_witness.129) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.7b3: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int64, %ModWith.facet.67e) [concrete]
// CHECK:STDOUT:   %.a9f: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.7b3, %ModWith.facet.67e [concrete]
// CHECK:STDOUT:   %AddWith.facet.955: %AddWith.type.e0b = facet_value %Int64, (%custom_witness.16b) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.eef: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.955) [concrete]
// CHECK:STDOUT:   %.47e: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.eef, %AddWith.facet.955 [concrete]
// CHECK:STDOUT:   %SubWith.facet.567: %SubWith.type.090 = facet_value %Int64, (%custom_witness.21a) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.18d: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.567) [concrete]
// CHECK:STDOUT:   %.a19: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.18d, %SubWith.facet.567 [concrete]
// CHECK:STDOUT:   %MulWith.facet.c2a: %MulWith.type.930 = facet_value %Int64, (%custom_witness.798) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.d4e: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.c2a) [concrete]
// CHECK:STDOUT:   %.db5: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.d4e, %MulWith.facet.c2a [concrete]
// CHECK:STDOUT:   %DivWith.facet.197: %DivWith.type.937 = facet_value %Int64, (%custom_witness.37f) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.2ac: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.197) [concrete]
// CHECK:STDOUT:   %.a40: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.2ac, %DivWith.facet.197 [concrete]
// CHECK:STDOUT:   %ModWith.facet.69f: %ModWith.type.a4b = facet_value %Int64, (%custom_witness.981) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.aa3: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.69f) [concrete]
// CHECK:STDOUT:   %.00b: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.aa3, %ModWith.facet.69f [concrete]
// CHECK:STDOUT:   %complete_type.76c: <witness> = complete_type_witness %AddAssignWith.type.8d8 [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.458: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%i16, %AddAssignWith.facet.350) [concrete]
// CHECK:STDOUT:   %.5c6: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.458, %AddAssignWith.facet.350 [concrete]
// CHECK:STDOUT:   %complete_type.7e2: <witness> = complete_type_witness %SubAssignWith.type.3b5 [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.519: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%i16, %SubAssignWith.facet.587) [concrete]
// CHECK:STDOUT:   %.d5f0: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.519, %SubAssignWith.facet.587 [concrete]
// CHECK:STDOUT:   %complete_type.0a3: <witness> = complete_type_witness %MulAssignWith.type.1b7 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.93d: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%i16, %MulAssignWith.facet.dca) [concrete]
// CHECK:STDOUT:   %.3b7: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.93d, %MulAssignWith.facet.dca [concrete]
// CHECK:STDOUT:   %complete_type.5a4: <witness> = complete_type_witness %DivAssignWith.type.a66 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.de1: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%i16, %DivAssignWith.facet.eaa) [concrete]
// CHECK:STDOUT:   %.878: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.de1, %DivAssignWith.facet.eaa [concrete]
// CHECK:STDOUT:   %complete_type.94e: <witness> = complete_type_witness %ModAssignWith.type.f16 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.aad: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%i16, %ModAssignWith.facet.730) [concrete]
// CHECK:STDOUT:   %.a94: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.aad, %ModAssignWith.facet.730 [concrete]
// CHECK:STDOUT:   %complete_type.82f: <witness> = complete_type_witness %AddAssignWith.type.1d0 [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.dd8: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Int32, %AddAssignWith.facet.a01) [concrete]
// CHECK:STDOUT:   %.136: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.dd8, %AddAssignWith.facet.a01 [concrete]
// CHECK:STDOUT:   %complete_type.15a: <witness> = complete_type_witness %SubAssignWith.type.0e5 [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.5d9: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Int32, %SubAssignWith.facet.c22) [concrete]
// CHECK:STDOUT:   %.ccb: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.5d9, %SubAssignWith.facet.c22 [concrete]
// CHECK:STDOUT:   %complete_type.619: <witness> = complete_type_witness %MulAssignWith.type.7c1 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.a67: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Int32, %MulAssignWith.facet.cbf) [concrete]
// CHECK:STDOUT:   %.730: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.a67, %MulAssignWith.facet.cbf [concrete]
// CHECK:STDOUT:   %complete_type.595: <witness> = complete_type_witness %DivAssignWith.type.957 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.412: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Int32, %DivAssignWith.facet.49e) [concrete]
// CHECK:STDOUT:   %.638: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.412, %DivAssignWith.facet.49e [concrete]
// CHECK:STDOUT:   %complete_type.c02: <witness> = complete_type_witness %ModAssignWith.type.438 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.59f: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Int32, %ModAssignWith.facet.6b0) [concrete]
// CHECK:STDOUT:   %.a2d: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.59f, %ModAssignWith.facet.6b0 [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.ac3: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Int32, %AddAssignWith.facet.6cc) [concrete]
// CHECK:STDOUT:   %.3d9: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.ac3, %AddAssignWith.facet.6cc [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.73a: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Int32, %SubAssignWith.facet.6a8) [concrete]
// CHECK:STDOUT:   %.981: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.73a, %SubAssignWith.facet.6a8 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.00d30: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Int32, %MulAssignWith.facet.c67) [concrete]
// CHECK:STDOUT:   %.b08e: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.00d30, %MulAssignWith.facet.c67 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.64f: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Int32, %DivAssignWith.facet.cc5) [concrete]
// CHECK:STDOUT:   %.4364: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.64f, %DivAssignWith.facet.cc5 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.d27: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Int32, %ModAssignWith.facet.9f0) [concrete]
// CHECK:STDOUT:   %.78c: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.d27, %ModAssignWith.facet.9f0 [concrete]
// CHECK:STDOUT:   %Inc.WithSelf.Op.type.cb0: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%Inc.facet.f8e) [concrete]
// CHECK:STDOUT:   %.07e: type = fn_type_with_self_type %Inc.WithSelf.Op.type.cb0, %Inc.facet.f8e [concrete]
// CHECK:STDOUT:   %Dec.WithSelf.Op.type.568: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%Dec.facet.2d8) [concrete]
// CHECK:STDOUT:   %.966: type = fn_type_with_self_type %Dec.WithSelf.Op.type.568, %Dec.facet.2d8 [concrete]
// CHECK:STDOUT:   %Negate.facet.c0d: %Negate.type = facet_value %Int16, (%custom_witness.100) [concrete]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.65c: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.c0d) [concrete]
// CHECK:STDOUT:   %.86b: type = fn_type_with_self_type %Negate.WithSelf.Op.type.65c, %Negate.facet.c0d [concrete]
// CHECK:STDOUT:   %Negate.facet.bea: %Negate.type = facet_value %Int32, (%custom_witness.a85) [concrete]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.cc1: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.bea) [concrete]
// CHECK:STDOUT:   %.634: type = fn_type_with_self_type %Negate.WithSelf.Op.type.cc1, %Negate.facet.bea [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.3b7: @AddWith.WithSelf.%AddWith.assoc_type (%AddWith.assoc_type.1d5) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddWith.WithSelf.%assoc1 (constants.%assoc1.1b2)]
// CHECK:STDOUT:   %Core.import_ref.8f9: @AddWith.WithSelf.%AddWith.WithSelf.Op.type (%AddWith.WithSelf.Op.type.38f) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddWith.WithSelf.%AddWith.WithSelf.Op (constants.%AddWith.WithSelf.Op.af1)]
// CHECK:STDOUT:   %Core.import_ref.1f2 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.009: @SubWith.WithSelf.%SubWith.assoc_type (%SubWith.assoc_type.300) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%assoc1 (constants.%assoc1.e84)]
// CHECK:STDOUT:   %Core.import_ref.4ed: @SubWith.WithSelf.%SubWith.WithSelf.Op.type (%SubWith.WithSelf.Op.type.be3) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%SubWith.WithSelf.Op (constants.%SubWith.WithSelf.Op.86c)]
// CHECK:STDOUT:   %Core.import_ref.d5d = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.93b: @MulWith.WithSelf.%MulWith.assoc_type (%MulWith.assoc_type.c81) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%assoc1 (constants.%assoc1.d88)]
// CHECK:STDOUT:   %Core.import_ref.7ec: @MulWith.WithSelf.%MulWith.WithSelf.Op.type (%MulWith.WithSelf.Op.type.860) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%MulWith.WithSelf.Op (constants.%MulWith.WithSelf.Op.290)]
// CHECK:STDOUT:   %Core.import_ref.e85 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.482: @DivWith.WithSelf.%DivWith.assoc_type (%DivWith.assoc_type.e7d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%assoc1 (constants.%assoc1.dda)]
// CHECK:STDOUT:   %Core.import_ref.1e3: @DivWith.WithSelf.%DivWith.WithSelf.Op.type (%DivWith.WithSelf.Op.type.981) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%DivWith.WithSelf.Op (constants.%DivWith.WithSelf.Op.63e)]
// CHECK:STDOUT:   %Core.import_ref.0bd = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.b42: @ModWith.WithSelf.%ModWith.assoc_type (%ModWith.assoc_type.1f1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%assoc1 (constants.%assoc1.21d)]
// CHECK:STDOUT:   %Core.import_ref.60dd: @ModWith.WithSelf.%ModWith.WithSelf.Op.type (%ModWith.WithSelf.Op.type.429) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%ModWith.WithSelf.Op (constants.%ModWith.WithSelf.Op.47b)]
// CHECK:STDOUT:   %Core.import_ref.7f6 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.d14d: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14d), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.d6a: @AddAssignWith.WithSelf.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddAssignWith.WithSelf.%assoc0 (constants.%assoc0.27b)]
// CHECK:STDOUT:   %Core.import_ref.631: @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op.type (%AddAssignWith.WithSelf.Op.type.4dd194.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op (constants.%AddAssignWith.WithSelf.Op.def524.1)]
// CHECK:STDOUT:   %Core.import_ref.784 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.8a9: @SubAssignWith.WithSelf.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%assoc0 (constants.%assoc0.7e5)]
// CHECK:STDOUT:   %Core.import_ref.121: @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op.type (%SubAssignWith.WithSelf.Op.type.eec4f7.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op (constants.%SubAssignWith.WithSelf.Op.ad144f.1)]
// CHECK:STDOUT:   %Core.import_ref.d79 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.125: @MulAssignWith.WithSelf.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%assoc0 (constants.%assoc0.498)]
// CHECK:STDOUT:   %Core.import_ref.e66: @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op.type (%MulAssignWith.WithSelf.Op.type.3474b6.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op (constants.%MulAssignWith.WithSelf.Op.25fb7b.1)]
// CHECK:STDOUT:   %Core.import_ref.758 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.96e: @DivAssignWith.WithSelf.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%assoc0 (constants.%assoc0.bd0)]
// CHECK:STDOUT:   %Core.import_ref.26b: @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op.type (%DivAssignWith.WithSelf.Op.type.607a73.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op (constants.%DivAssignWith.WithSelf.Op.a86636.1)]
// CHECK:STDOUT:   %Core.import_ref.49f = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT:   %Core.import_ref.b96: @ModAssignWith.WithSelf.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%assoc0 (constants.%assoc0.bfa)]
// CHECK:STDOUT:   %Core.import_ref.407: @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op.type (%ModAssignWith.WithSelf.Op.type.94c300.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op (constants.%ModAssignWith.WithSelf.Op.68b15d.1)]
// CHECK:STDOUT:   %Core.import_ref.513 = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, unloaded
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AddWith.loc124(%Result.loc121_9.2: %Destroy.type, %U.loc122_4.2: %Destroy.type, %T.loc123_4.2: @AddWith.loc124.%facet_type.loc123_37 (%facet_type.723)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc126: <witness> = require_complete_type %AddWith.type.loc123_35.1 [symbolic = %require_complete.loc126 (constants.%require_complete.784)]
// CHECK:STDOUT:   %AddWith.assoc_type: type = assoc_entity_type @AddWith.1, @AddWith.1(%U.as_type.loc123_35.1) [symbolic = %AddWith.assoc_type (constants.%AddWith.assoc_type.f35)]
// CHECK:STDOUT:   %assoc1: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.f35) = assoc_entity element1, imports.%Core.import_ref.8f9 [symbolic = %assoc1 (constants.%assoc1.96d)]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126: <witness> = lookup_impl_witness %T.loc123_4.1, @AddWith.1, @AddWith.1(%U.as_type.loc123_35.1) [symbolic = %AddWith.lookup_impl_witness.loc126 (constants.%AddWith.lookup_impl_witness.5aa)]
// CHECK:STDOUT:   %AddWith.facet: @AddWith.loc124.%AddWith.type.loc123_35.1 (%AddWith.type.072) = facet_value %T.as_type.loc124_29.1, (%AddWith.lookup_impl_witness.loc126) [symbolic = %AddWith.facet (constants.%AddWith.facet.a1d)]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%U.as_type.loc123_35.1, %AddWith.facet) [symbolic = %AddWith.WithSelf.Op.type (constants.%AddWith.WithSelf.Op.type.967)]
// CHECK:STDOUT:   %.loc126_5.4: type = fn_type_with_self_type %AddWith.WithSelf.Op.type, %AddWith.facet [symbolic = %.loc126_5.4 (constants.%.cd1)]
// CHECK:STDOUT:   %impl.elem1.loc126_5.2: @AddWith.loc124.%.loc126_5.4 (%.cd1) = impl_witness_access %AddWith.lookup_impl_witness.loc126, element1 [symbolic = %impl.elem1.loc126_5.2 (constants.%impl.elem1.62b)]
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2: <specific function> = specific_impl_function %impl.elem1.loc126_5.2, @AddWith.WithSelf.Op(%U.as_type.loc123_35.1, %AddWith.facet) [symbolic = %specific_impl_fn.loc126_5.2 (constants.%specific_impl_fn.a87)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type), %x.param: @AddWith.loc124.%T.as_type.loc124_29.1 (%T.as_type.378), %y.param: @AddWith.loc124.%U.as_type.loc123_35.1 (%U.as_type.ad5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @AddWith.loc124.%T.as_type.loc124_29.1 (%T.as_type.378) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @AddWith.loc124.%U.as_type.loc123_35.1 (%U.as_type.ad5) = name_ref y, %y
// CHECK:STDOUT:     %AddWith.type.loc126: type = facet_type <@AddWith.1, @AddWith.1(constants.%U.as_type.ad5)> [symbolic = %AddWith.type.loc123_35.1 (constants.%AddWith.type.072)]
// CHECK:STDOUT:     %.loc126_5.1: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.f35) = specific_constant imports.%Core.import_ref.3b7, @AddWith.WithSelf(constants.%U.as_type.ad5, constants.%Self.2b6) [symbolic = %assoc1 (constants.%assoc1.96d)]
// CHECK:STDOUT:     %Op.ref: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.f35) = name_ref Op, %.loc126_5.1 [symbolic = %assoc1 (constants.%assoc1.96d)]
// CHECK:STDOUT:     %impl.elem1.loc126_5.1: @AddWith.loc124.%.loc126_5.4 (%.cd1) = impl_witness_access constants.%AddWith.lookup_impl_witness.5aa, element1 [symbolic = %impl.elem1.loc126_5.2 (constants.%impl.elem1.62b)]
// CHECK:STDOUT:     %bound_method.loc126_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc126_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc126_5.1: <specific function> = specific_impl_function %impl.elem1.loc126_5.1, @AddWith.WithSelf.Op(constants.%U.as_type.ad5, constants.%AddWith.facet.a1d) [symbolic = %specific_impl_fn.loc126_5.2 (constants.%specific_impl_fn.a87)]
// CHECK:STDOUT:     %bound_method.loc126_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc126_5.1
// CHECK:STDOUT:     %.loc126_5.2: ref @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %AddWith.WithSelf.Op.call: init @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) to %.loc126_5.2 = call %bound_method.loc126_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc126_5.3: ref @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) = temporary %.loc126_5.2, %AddWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @SubWith.loc135(%Result.loc132_9.2: %Destroy.type, %U.loc133_4.2: %Destroy.type, %T.loc134_4.2: @SubWith.loc135.%facet_type.loc134_37 (%facet_type.75f)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc137: <witness> = require_complete_type %SubWith.type.loc134_35.1 [symbolic = %require_complete.loc137 (constants.%require_complete.25a)]
// CHECK:STDOUT:   %SubWith.assoc_type: type = assoc_entity_type @SubWith.1, @SubWith.1(%U.as_type.loc134_35.1) [symbolic = %SubWith.assoc_type (constants.%SubWith.assoc_type.6ea)]
// CHECK:STDOUT:   %assoc1: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.6ea) = assoc_entity element1, imports.%Core.import_ref.4ed [symbolic = %assoc1 (constants.%assoc1.808)]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137: <witness> = lookup_impl_witness %T.loc134_4.1, @SubWith.1, @SubWith.1(%U.as_type.loc134_35.1) [symbolic = %SubWith.lookup_impl_witness.loc137 (constants.%SubWith.lookup_impl_witness.0b8)]
// CHECK:STDOUT:   %SubWith.facet: @SubWith.loc135.%SubWith.type.loc134_35.1 (%SubWith.type.f8d5) = facet_value %T.as_type.loc135_29.1, (%SubWith.lookup_impl_witness.loc137) [symbolic = %SubWith.facet (constants.%SubWith.facet.397)]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%U.as_type.loc134_35.1, %SubWith.facet) [symbolic = %SubWith.WithSelf.Op.type (constants.%SubWith.WithSelf.Op.type.b59)]
// CHECK:STDOUT:   %.loc137_5.4: type = fn_type_with_self_type %SubWith.WithSelf.Op.type, %SubWith.facet [symbolic = %.loc137_5.4 (constants.%.b8a)]
// CHECK:STDOUT:   %impl.elem1.loc137_5.2: @SubWith.loc135.%.loc137_5.4 (%.b8a) = impl_witness_access %SubWith.lookup_impl_witness.loc137, element1 [symbolic = %impl.elem1.loc137_5.2 (constants.%impl.elem1.1b5)]
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2: <specific function> = specific_impl_function %impl.elem1.loc137_5.2, @SubWith.WithSelf.Op(%U.as_type.loc134_35.1, %SubWith.facet) [symbolic = %specific_impl_fn.loc137_5.2 (constants.%specific_impl_fn.97c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type), %x.param: @SubWith.loc135.%T.as_type.loc135_29.1 (%T.as_type.b5a), %y.param: @SubWith.loc135.%U.as_type.loc134_35.1 (%U.as_type.ad5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @SubWith.loc135.%T.as_type.loc135_29.1 (%T.as_type.b5a) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @SubWith.loc135.%U.as_type.loc134_35.1 (%U.as_type.ad5) = name_ref y, %y
// CHECK:STDOUT:     %SubWith.type.loc137: type = facet_type <@SubWith.1, @SubWith.1(constants.%U.as_type.ad5)> [symbolic = %SubWith.type.loc134_35.1 (constants.%SubWith.type.f8d5)]
// CHECK:STDOUT:     %.loc137_5.1: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.6ea) = specific_constant imports.%Core.import_ref.009, @SubWith.WithSelf(constants.%U.as_type.ad5, constants.%Self.7d3) [symbolic = %assoc1 (constants.%assoc1.808)]
// CHECK:STDOUT:     %Op.ref: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.6ea) = name_ref Op, %.loc137_5.1 [symbolic = %assoc1 (constants.%assoc1.808)]
// CHECK:STDOUT:     %impl.elem1.loc137_5.1: @SubWith.loc135.%.loc137_5.4 (%.b8a) = impl_witness_access constants.%SubWith.lookup_impl_witness.0b8, element1 [symbolic = %impl.elem1.loc137_5.2 (constants.%impl.elem1.1b5)]
// CHECK:STDOUT:     %bound_method.loc137_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc137_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc137_5.1: <specific function> = specific_impl_function %impl.elem1.loc137_5.1, @SubWith.WithSelf.Op(constants.%U.as_type.ad5, constants.%SubWith.facet.397) [symbolic = %specific_impl_fn.loc137_5.2 (constants.%specific_impl_fn.97c)]
// CHECK:STDOUT:     %bound_method.loc137_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc137_5.1
// CHECK:STDOUT:     %.loc137_5.2: ref @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %SubWith.WithSelf.Op.call: init @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) to %.loc137_5.2 = call %bound_method.loc137_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc137_5.3: ref @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) = temporary %.loc137_5.2, %SubWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @MulWith.loc146(%Result.loc143_9.2: %Destroy.type, %U.loc144_4.2: %Destroy.type, %T.loc145_4.2: @MulWith.loc146.%facet_type.loc145_37 (%facet_type.e05)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc148: <witness> = require_complete_type %MulWith.type.loc145_35.1 [symbolic = %require_complete.loc148 (constants.%require_complete.e34)]
// CHECK:STDOUT:   %MulWith.assoc_type: type = assoc_entity_type @MulWith.1, @MulWith.1(%U.as_type.loc145_35.1) [symbolic = %MulWith.assoc_type (constants.%MulWith.assoc_type.900)]
// CHECK:STDOUT:   %assoc1: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.900) = assoc_entity element1, imports.%Core.import_ref.7ec [symbolic = %assoc1 (constants.%assoc1.ff9)]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148: <witness> = lookup_impl_witness %T.loc145_4.1, @MulWith.1, @MulWith.1(%U.as_type.loc145_35.1) [symbolic = %MulWith.lookup_impl_witness.loc148 (constants.%MulWith.lookup_impl_witness.a5e)]
// CHECK:STDOUT:   %MulWith.facet: @MulWith.loc146.%MulWith.type.loc145_35.1 (%MulWith.type.8a2) = facet_value %T.as_type.loc146_29.1, (%MulWith.lookup_impl_witness.loc148) [symbolic = %MulWith.facet (constants.%MulWith.facet.079)]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%U.as_type.loc145_35.1, %MulWith.facet) [symbolic = %MulWith.WithSelf.Op.type (constants.%MulWith.WithSelf.Op.type.928)]
// CHECK:STDOUT:   %.loc148_5.4: type = fn_type_with_self_type %MulWith.WithSelf.Op.type, %MulWith.facet [symbolic = %.loc148_5.4 (constants.%.41b)]
// CHECK:STDOUT:   %impl.elem1.loc148_5.2: @MulWith.loc146.%.loc148_5.4 (%.41b) = impl_witness_access %MulWith.lookup_impl_witness.loc148, element1 [symbolic = %impl.elem1.loc148_5.2 (constants.%impl.elem1.473)]
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2: <specific function> = specific_impl_function %impl.elem1.loc148_5.2, @MulWith.WithSelf.Op(%U.as_type.loc145_35.1, %MulWith.facet) [symbolic = %specific_impl_fn.loc148_5.2 (constants.%specific_impl_fn.ea3)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type), %x.param: @MulWith.loc146.%T.as_type.loc146_29.1 (%T.as_type.452), %y.param: @MulWith.loc146.%U.as_type.loc145_35.1 (%U.as_type.ad5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @MulWith.loc146.%T.as_type.loc146_29.1 (%T.as_type.452) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @MulWith.loc146.%U.as_type.loc145_35.1 (%U.as_type.ad5) = name_ref y, %y
// CHECK:STDOUT:     %MulWith.type.loc148: type = facet_type <@MulWith.1, @MulWith.1(constants.%U.as_type.ad5)> [symbolic = %MulWith.type.loc145_35.1 (constants.%MulWith.type.8a2)]
// CHECK:STDOUT:     %.loc148_5.1: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.900) = specific_constant imports.%Core.import_ref.93b, @MulWith.WithSelf(constants.%U.as_type.ad5, constants.%Self.023) [symbolic = %assoc1 (constants.%assoc1.ff9)]
// CHECK:STDOUT:     %Op.ref: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.900) = name_ref Op, %.loc148_5.1 [symbolic = %assoc1 (constants.%assoc1.ff9)]
// CHECK:STDOUT:     %impl.elem1.loc148_5.1: @MulWith.loc146.%.loc148_5.4 (%.41b) = impl_witness_access constants.%MulWith.lookup_impl_witness.a5e, element1 [symbolic = %impl.elem1.loc148_5.2 (constants.%impl.elem1.473)]
// CHECK:STDOUT:     %bound_method.loc148_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc148_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc148_5.1: <specific function> = specific_impl_function %impl.elem1.loc148_5.1, @MulWith.WithSelf.Op(constants.%U.as_type.ad5, constants.%MulWith.facet.079) [symbolic = %specific_impl_fn.loc148_5.2 (constants.%specific_impl_fn.ea3)]
// CHECK:STDOUT:     %bound_method.loc148_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc148_5.1
// CHECK:STDOUT:     %.loc148_5.2: ref @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %MulWith.WithSelf.Op.call: init @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) to %.loc148_5.2 = call %bound_method.loc148_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc148_5.3: ref @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) = temporary %.loc148_5.2, %MulWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DivWith.loc157(%Result.loc154_9.2: %Destroy.type, %U.loc155_4.2: %Destroy.type, %T.loc156_4.2: @DivWith.loc157.%facet_type.loc156_37 (%facet_type.e44)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc159: <witness> = require_complete_type %DivWith.type.loc156_35.1 [symbolic = %require_complete.loc159 (constants.%require_complete.8da)]
// CHECK:STDOUT:   %DivWith.assoc_type: type = assoc_entity_type @DivWith.1, @DivWith.1(%U.as_type.loc156_35.1) [symbolic = %DivWith.assoc_type (constants.%DivWith.assoc_type.444)]
// CHECK:STDOUT:   %assoc1: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.444) = assoc_entity element1, imports.%Core.import_ref.1e3 [symbolic = %assoc1 (constants.%assoc1.e14)]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159: <witness> = lookup_impl_witness %T.loc156_4.1, @DivWith.1, @DivWith.1(%U.as_type.loc156_35.1) [symbolic = %DivWith.lookup_impl_witness.loc159 (constants.%DivWith.lookup_impl_witness.3ca)]
// CHECK:STDOUT:   %DivWith.facet: @DivWith.loc157.%DivWith.type.loc156_35.1 (%DivWith.type.73b) = facet_value %T.as_type.loc157_29.1, (%DivWith.lookup_impl_witness.loc159) [symbolic = %DivWith.facet (constants.%DivWith.facet.646)]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%U.as_type.loc156_35.1, %DivWith.facet) [symbolic = %DivWith.WithSelf.Op.type (constants.%DivWith.WithSelf.Op.type.74f)]
// CHECK:STDOUT:   %.loc159_5.4: type = fn_type_with_self_type %DivWith.WithSelf.Op.type, %DivWith.facet [symbolic = %.loc159_5.4 (constants.%.014)]
// CHECK:STDOUT:   %impl.elem1.loc159_5.2: @DivWith.loc157.%.loc159_5.4 (%.014) = impl_witness_access %DivWith.lookup_impl_witness.loc159, element1 [symbolic = %impl.elem1.loc159_5.2 (constants.%impl.elem1.290)]
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2: <specific function> = specific_impl_function %impl.elem1.loc159_5.2, @DivWith.WithSelf.Op(%U.as_type.loc156_35.1, %DivWith.facet) [symbolic = %specific_impl_fn.loc159_5.2 (constants.%specific_impl_fn.c72)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type), %x.param: @DivWith.loc157.%T.as_type.loc157_29.1 (%T.as_type.2bc), %y.param: @DivWith.loc157.%U.as_type.loc156_35.1 (%U.as_type.ad5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @DivWith.loc157.%T.as_type.loc157_29.1 (%T.as_type.2bc) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @DivWith.loc157.%U.as_type.loc156_35.1 (%U.as_type.ad5) = name_ref y, %y
// CHECK:STDOUT:     %DivWith.type.loc159: type = facet_type <@DivWith.1, @DivWith.1(constants.%U.as_type.ad5)> [symbolic = %DivWith.type.loc156_35.1 (constants.%DivWith.type.73b)]
// CHECK:STDOUT:     %.loc159_5.1: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.444) = specific_constant imports.%Core.import_ref.482, @DivWith.WithSelf(constants.%U.as_type.ad5, constants.%Self.322) [symbolic = %assoc1 (constants.%assoc1.e14)]
// CHECK:STDOUT:     %Op.ref: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.444) = name_ref Op, %.loc159_5.1 [symbolic = %assoc1 (constants.%assoc1.e14)]
// CHECK:STDOUT:     %impl.elem1.loc159_5.1: @DivWith.loc157.%.loc159_5.4 (%.014) = impl_witness_access constants.%DivWith.lookup_impl_witness.3ca, element1 [symbolic = %impl.elem1.loc159_5.2 (constants.%impl.elem1.290)]
// CHECK:STDOUT:     %bound_method.loc159_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc159_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc159_5.1: <specific function> = specific_impl_function %impl.elem1.loc159_5.1, @DivWith.WithSelf.Op(constants.%U.as_type.ad5, constants.%DivWith.facet.646) [symbolic = %specific_impl_fn.loc159_5.2 (constants.%specific_impl_fn.c72)]
// CHECK:STDOUT:     %bound_method.loc159_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc159_5.1
// CHECK:STDOUT:     %.loc159_5.2: ref @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %DivWith.WithSelf.Op.call: init @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) to %.loc159_5.2 = call %bound_method.loc159_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc159_5.3: ref @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) = temporary %.loc159_5.2, %DivWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @ModWith.loc168(%Result.loc165_9.2: %Destroy.type, %U.loc166_4.2: %Destroy.type, %T.loc167_4.2: @ModWith.loc168.%facet_type.loc167_37 (%facet_type.3c4)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc170: <witness> = require_complete_type %ModWith.type.loc167_35.1 [symbolic = %require_complete.loc170 (constants.%require_complete.d74)]
// CHECK:STDOUT:   %ModWith.assoc_type: type = assoc_entity_type @ModWith.1, @ModWith.1(%U.as_type.loc167_35.1) [symbolic = %ModWith.assoc_type (constants.%ModWith.assoc_type.1bf)]
// CHECK:STDOUT:   %assoc1: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.1bf) = assoc_entity element1, imports.%Core.import_ref.60dd [symbolic = %assoc1 (constants.%assoc1.826)]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170: <witness> = lookup_impl_witness %T.loc167_4.1, @ModWith.1, @ModWith.1(%U.as_type.loc167_35.1) [symbolic = %ModWith.lookup_impl_witness.loc170 (constants.%ModWith.lookup_impl_witness.907)]
// CHECK:STDOUT:   %ModWith.facet: @ModWith.loc168.%ModWith.type.loc167_35.1 (%ModWith.type.9b2) = facet_value %T.as_type.loc168_29.1, (%ModWith.lookup_impl_witness.loc170) [symbolic = %ModWith.facet (constants.%ModWith.facet.d04)]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%U.as_type.loc167_35.1, %ModWith.facet) [symbolic = %ModWith.WithSelf.Op.type (constants.%ModWith.WithSelf.Op.type.76d)]
// CHECK:STDOUT:   %.loc170_5.4: type = fn_type_with_self_type %ModWith.WithSelf.Op.type, %ModWith.facet [symbolic = %.loc170_5.4 (constants.%.73f)]
// CHECK:STDOUT:   %impl.elem1.loc170_5.2: @ModWith.loc168.%.loc170_5.4 (%.73f) = impl_witness_access %ModWith.lookup_impl_witness.loc170, element1 [symbolic = %impl.elem1.loc170_5.2 (constants.%impl.elem1.06d)]
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2: <specific function> = specific_impl_function %impl.elem1.loc170_5.2, @ModWith.WithSelf.Op(%U.as_type.loc167_35.1, %ModWith.facet) [symbolic = %specific_impl_fn.loc170_5.2 (constants.%specific_impl_fn.a48)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type), %x.param: @ModWith.loc168.%T.as_type.loc168_29.1 (%T.as_type.b31), %y.param: @ModWith.loc168.%U.as_type.loc167_35.1 (%U.as_type.ad5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @ModWith.loc168.%T.as_type.loc168_29.1 (%T.as_type.b31) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @ModWith.loc168.%U.as_type.loc167_35.1 (%U.as_type.ad5) = name_ref y, %y
// CHECK:STDOUT:     %ModWith.type.loc170: type = facet_type <@ModWith.1, @ModWith.1(constants.%U.as_type.ad5)> [symbolic = %ModWith.type.loc167_35.1 (constants.%ModWith.type.9b2)]
// CHECK:STDOUT:     %.loc170_5.1: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.1bf) = specific_constant imports.%Core.import_ref.b42, @ModWith.WithSelf(constants.%U.as_type.ad5, constants.%Self.92d) [symbolic = %assoc1 (constants.%assoc1.826)]
// CHECK:STDOUT:     %Op.ref: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.1bf) = name_ref Op, %.loc170_5.1 [symbolic = %assoc1 (constants.%assoc1.826)]
// CHECK:STDOUT:     %impl.elem1.loc170_5.1: @ModWith.loc168.%.loc170_5.4 (%.73f) = impl_witness_access constants.%ModWith.lookup_impl_witness.907, element1 [symbolic = %impl.elem1.loc170_5.2 (constants.%impl.elem1.06d)]
// CHECK:STDOUT:     %bound_method.loc170_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc170_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc170_5.1: <specific function> = specific_impl_function %impl.elem1.loc170_5.1, @ModWith.WithSelf.Op(constants.%U.as_type.ad5, constants.%ModWith.facet.d04) [symbolic = %specific_impl_fn.loc170_5.2 (constants.%specific_impl_fn.a48)]
// CHECK:STDOUT:     %bound_method.loc170_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc170_5.1
// CHECK:STDOUT:     %.loc170_5.2: ref @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %ModWith.WithSelf.Op.call: init @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) to %.loc170_5.2 = call %bound_method.loc170_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc170_5.3: ref @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) = temporary %.loc170_5.2, %ModWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AddAssignWith.loc225(%U.loc225_19.2: type, %T.loc225_28.2: @AddAssignWith.loc225.%AddAssignWith.type.loc225_50.1 (%AddAssignWith.type.0d7df5.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc227: <witness> = require_complete_type %AddAssignWith.type.loc225_50.1 [symbolic = %require_complete.loc227 (constants.%require_complete.845)]
// CHECK:STDOUT:   %AddAssignWith.assoc_type: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%U.loc225_19.1) [symbolic = %AddAssignWith.assoc_type (constants.%AddAssignWith.assoc_type.08473b.2)]
// CHECK:STDOUT:   %assoc0: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = assoc_entity element0, imports.%Core.import_ref.631 [symbolic = %assoc0 (constants.%assoc0.cdf85b.2)]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%U.loc225_19.1, %T.loc225_28.1) [symbolic = %AddAssignWith.WithSelf.Op.type (constants.%AddAssignWith.WithSelf.Op.type.4dd194.3)]
// CHECK:STDOUT:   %.loc227_5.2: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type, %T.loc225_28.1 [symbolic = %.loc227_5.2 (constants.%.367)]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc225_28.1, @AddAssignWith.1, @AddAssignWith.1(%U.loc225_19.1) [symbolic = %AddAssignWith.lookup_impl_witness (constants.%AddAssignWith.lookup_impl_witness.ff5)]
// CHECK:STDOUT:   %impl.elem0.loc227_5.2: @AddAssignWith.loc225.%.loc227_5.2 (%.367) = impl_witness_access %AddAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc227_5.2 (constants.%impl.elem0.e95)]
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2: <specific function> = specific_impl_function %impl.elem0.loc227_5.2, @AddAssignWith.WithSelf.Op(%U.loc225_19.1, %T.loc225_28.1) [symbolic = %specific_impl_fn.loc227_5.2 (constants.%specific_impl_fn.d37)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @AddAssignWith.loc225.%T.as_type.loc225_60.1 (%T.as_type.466), %y.param: @AddAssignWith.loc225.%U.loc225_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @AddAssignWith.loc225.%T.as_type.loc225_60.1 (%T.as_type.466) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @AddAssignWith.loc225.%U.loc225_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %AddAssignWith.type.loc227: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(constants.%U.67d)> [symbolic = %AddAssignWith.type.loc225_50.1 (constants.%AddAssignWith.type.0d7df5.2)]
// CHECK:STDOUT:     %.loc227_5.1: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = specific_constant imports.%Core.import_ref.d6a, @AddAssignWith.WithSelf(constants.%U.67d, constants.%Self.301222.1) [symbolic = %assoc0 (constants.%assoc0.cdf85b.2)]
// CHECK:STDOUT:     %Op.ref: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = name_ref Op, %.loc227_5.1 [symbolic = %assoc0 (constants.%assoc0.cdf85b.2)]
// CHECK:STDOUT:     %impl.elem0.loc227_5.1: @AddAssignWith.loc225.%.loc227_5.2 (%.367) = impl_witness_access constants.%AddAssignWith.lookup_impl_witness.ff5, element0 [symbolic = %impl.elem0.loc227_5.2 (constants.%impl.elem0.e95)]
// CHECK:STDOUT:     %bound_method.loc227_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc227_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc227_5.1: <specific function> = specific_impl_function %impl.elem0.loc227_5.1, @AddAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.301) [symbolic = %specific_impl_fn.loc227_5.2 (constants.%specific_impl_fn.d37)]
// CHECK:STDOUT:     %bound_method.loc227_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc227_5.1
// CHECK:STDOUT:     %AddAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc227_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @SubAssignWith.loc231(%U.loc231_19.2: type, %T.loc231_28.2: @SubAssignWith.loc231.%SubAssignWith.type.loc231_50.1 (%SubAssignWith.type.d6f789.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc233: <witness> = require_complete_type %SubAssignWith.type.loc231_50.1 [symbolic = %require_complete.loc233 (constants.%require_complete.3bf)]
// CHECK:STDOUT:   %SubAssignWith.assoc_type: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%U.loc231_19.1) [symbolic = %SubAssignWith.assoc_type (constants.%SubAssignWith.assoc_type.8211d1.2)]
// CHECK:STDOUT:   %assoc0: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = assoc_entity element0, imports.%Core.import_ref.121 [symbolic = %assoc0 (constants.%assoc0.8dd638.2)]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%U.loc231_19.1, %T.loc231_28.1) [symbolic = %SubAssignWith.WithSelf.Op.type (constants.%SubAssignWith.WithSelf.Op.type.eec4f7.3)]
// CHECK:STDOUT:   %.loc233_5.2: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type, %T.loc231_28.1 [symbolic = %.loc233_5.2 (constants.%.fa2)]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc231_28.1, @SubAssignWith.1, @SubAssignWith.1(%U.loc231_19.1) [symbolic = %SubAssignWith.lookup_impl_witness (constants.%SubAssignWith.lookup_impl_witness.c3d)]
// CHECK:STDOUT:   %impl.elem0.loc233_5.2: @SubAssignWith.loc231.%.loc233_5.2 (%.fa2) = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc233_5.2 (constants.%impl.elem0.802)]
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2: <specific function> = specific_impl_function %impl.elem0.loc233_5.2, @SubAssignWith.WithSelf.Op(%U.loc231_19.1, %T.loc231_28.1) [symbolic = %specific_impl_fn.loc233_5.2 (constants.%specific_impl_fn.ed2)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @SubAssignWith.loc231.%T.as_type.loc231_60.1 (%T.as_type.313), %y.param: @SubAssignWith.loc231.%U.loc231_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @SubAssignWith.loc231.%T.as_type.loc231_60.1 (%T.as_type.313) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @SubAssignWith.loc231.%U.loc231_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %SubAssignWith.type.loc233: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(constants.%U.67d)> [symbolic = %SubAssignWith.type.loc231_50.1 (constants.%SubAssignWith.type.d6f789.2)]
// CHECK:STDOUT:     %.loc233_5.1: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = specific_constant imports.%Core.import_ref.8a9, @SubAssignWith.WithSelf(constants.%U.67d, constants.%Self.ec7062.1) [symbolic = %assoc0 (constants.%assoc0.8dd638.2)]
// CHECK:STDOUT:     %Op.ref: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = name_ref Op, %.loc233_5.1 [symbolic = %assoc0 (constants.%assoc0.8dd638.2)]
// CHECK:STDOUT:     %impl.elem0.loc233_5.1: @SubAssignWith.loc231.%.loc233_5.2 (%.fa2) = impl_witness_access constants.%SubAssignWith.lookup_impl_witness.c3d, element0 [symbolic = %impl.elem0.loc233_5.2 (constants.%impl.elem0.802)]
// CHECK:STDOUT:     %bound_method.loc233_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc233_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc233_5.1: <specific function> = specific_impl_function %impl.elem0.loc233_5.1, @SubAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.ec7) [symbolic = %specific_impl_fn.loc233_5.2 (constants.%specific_impl_fn.ed2)]
// CHECK:STDOUT:     %bound_method.loc233_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc233_5.1
// CHECK:STDOUT:     %SubAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc233_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @MulAssignWith.loc237(%U.loc237_19.2: type, %T.loc237_28.2: @MulAssignWith.loc237.%MulAssignWith.type.loc237_50.1 (%MulAssignWith.type.9ac9dd.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc239: <witness> = require_complete_type %MulAssignWith.type.loc237_50.1 [symbolic = %require_complete.loc239 (constants.%require_complete.f6f)]
// CHECK:STDOUT:   %MulAssignWith.assoc_type: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%U.loc237_19.1) [symbolic = %MulAssignWith.assoc_type (constants.%MulAssignWith.assoc_type.5adc6f.2)]
// CHECK:STDOUT:   %assoc0: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = assoc_entity element0, imports.%Core.import_ref.e66 [symbolic = %assoc0 (constants.%assoc0.38d361.2)]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%U.loc237_19.1, %T.loc237_28.1) [symbolic = %MulAssignWith.WithSelf.Op.type (constants.%MulAssignWith.WithSelf.Op.type.3474b6.3)]
// CHECK:STDOUT:   %.loc239_5.2: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type, %T.loc237_28.1 [symbolic = %.loc239_5.2 (constants.%.d6a)]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc237_28.1, @MulAssignWith.1, @MulAssignWith.1(%U.loc237_19.1) [symbolic = %MulAssignWith.lookup_impl_witness (constants.%MulAssignWith.lookup_impl_witness.2a0)]
// CHECK:STDOUT:   %impl.elem0.loc239_5.2: @MulAssignWith.loc237.%.loc239_5.2 (%.d6a) = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc239_5.2 (constants.%impl.elem0.000)]
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2: <specific function> = specific_impl_function %impl.elem0.loc239_5.2, @MulAssignWith.WithSelf.Op(%U.loc237_19.1, %T.loc237_28.1) [symbolic = %specific_impl_fn.loc239_5.2 (constants.%specific_impl_fn.697)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @MulAssignWith.loc237.%T.as_type.loc237_60.1 (%T.as_type.241), %y.param: @MulAssignWith.loc237.%U.loc237_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @MulAssignWith.loc237.%T.as_type.loc237_60.1 (%T.as_type.241) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @MulAssignWith.loc237.%U.loc237_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %MulAssignWith.type.loc239: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(constants.%U.67d)> [symbolic = %MulAssignWith.type.loc237_50.1 (constants.%MulAssignWith.type.9ac9dd.2)]
// CHECK:STDOUT:     %.loc239_5.1: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = specific_constant imports.%Core.import_ref.125, @MulAssignWith.WithSelf(constants.%U.67d, constants.%Self.f09e2a.1) [symbolic = %assoc0 (constants.%assoc0.38d361.2)]
// CHECK:STDOUT:     %Op.ref: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = name_ref Op, %.loc239_5.1 [symbolic = %assoc0 (constants.%assoc0.38d361.2)]
// CHECK:STDOUT:     %impl.elem0.loc239_5.1: @MulAssignWith.loc237.%.loc239_5.2 (%.d6a) = impl_witness_access constants.%MulAssignWith.lookup_impl_witness.2a0, element0 [symbolic = %impl.elem0.loc239_5.2 (constants.%impl.elem0.000)]
// CHECK:STDOUT:     %bound_method.loc239_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc239_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc239_5.1: <specific function> = specific_impl_function %impl.elem0.loc239_5.1, @MulAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.f09) [symbolic = %specific_impl_fn.loc239_5.2 (constants.%specific_impl_fn.697)]
// CHECK:STDOUT:     %bound_method.loc239_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc239_5.1
// CHECK:STDOUT:     %MulAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc239_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DivAssignWith.loc243(%U.loc243_19.2: type, %T.loc243_28.2: @DivAssignWith.loc243.%DivAssignWith.type.loc243_50.1 (%DivAssignWith.type.42decf.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc245: <witness> = require_complete_type %DivAssignWith.type.loc243_50.1 [symbolic = %require_complete.loc245 (constants.%require_complete.c5c)]
// CHECK:STDOUT:   %DivAssignWith.assoc_type: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%U.loc243_19.1) [symbolic = %DivAssignWith.assoc_type (constants.%DivAssignWith.assoc_type.4e8a63.2)]
// CHECK:STDOUT:   %assoc0: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = assoc_entity element0, imports.%Core.import_ref.26b [symbolic = %assoc0 (constants.%assoc0.f983ec.2)]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%U.loc243_19.1, %T.loc243_28.1) [symbolic = %DivAssignWith.WithSelf.Op.type (constants.%DivAssignWith.WithSelf.Op.type.607a73.3)]
// CHECK:STDOUT:   %.loc245_5.2: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type, %T.loc243_28.1 [symbolic = %.loc245_5.2 (constants.%.2af)]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc243_28.1, @DivAssignWith.1, @DivAssignWith.1(%U.loc243_19.1) [symbolic = %DivAssignWith.lookup_impl_witness (constants.%DivAssignWith.lookup_impl_witness.577)]
// CHECK:STDOUT:   %impl.elem0.loc245_5.2: @DivAssignWith.loc243.%.loc245_5.2 (%.2af) = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc245_5.2 (constants.%impl.elem0.d82)]
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2: <specific function> = specific_impl_function %impl.elem0.loc245_5.2, @DivAssignWith.WithSelf.Op(%U.loc243_19.1, %T.loc243_28.1) [symbolic = %specific_impl_fn.loc245_5.2 (constants.%specific_impl_fn.c13)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @DivAssignWith.loc243.%T.as_type.loc243_60.1 (%T.as_type.08e), %y.param: @DivAssignWith.loc243.%U.loc243_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @DivAssignWith.loc243.%T.as_type.loc243_60.1 (%T.as_type.08e) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @DivAssignWith.loc243.%U.loc243_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %DivAssignWith.type.loc245: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(constants.%U.67d)> [symbolic = %DivAssignWith.type.loc243_50.1 (constants.%DivAssignWith.type.42decf.2)]
// CHECK:STDOUT:     %.loc245_5.1: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = specific_constant imports.%Core.import_ref.96e, @DivAssignWith.WithSelf(constants.%U.67d, constants.%Self.20557d.1) [symbolic = %assoc0 (constants.%assoc0.f983ec.2)]
// CHECK:STDOUT:     %Op.ref: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = name_ref Op, %.loc245_5.1 [symbolic = %assoc0 (constants.%assoc0.f983ec.2)]
// CHECK:STDOUT:     %impl.elem0.loc245_5.1: @DivAssignWith.loc243.%.loc245_5.2 (%.2af) = impl_witness_access constants.%DivAssignWith.lookup_impl_witness.577, element0 [symbolic = %impl.elem0.loc245_5.2 (constants.%impl.elem0.d82)]
// CHECK:STDOUT:     %bound_method.loc245_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc245_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc245_5.1: <specific function> = specific_impl_function %impl.elem0.loc245_5.1, @DivAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.205) [symbolic = %specific_impl_fn.loc245_5.2 (constants.%specific_impl_fn.c13)]
// CHECK:STDOUT:     %bound_method.loc245_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc245_5.1
// CHECK:STDOUT:     %DivAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc245_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @ModAssignWith.loc249(%U.loc249_19.2: type, %T.loc249_28.2: @ModAssignWith.loc249.%ModAssignWith.type.loc249_50.1 (%ModAssignWith.type.e8e61c.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc251: <witness> = require_complete_type %ModAssignWith.type.loc249_50.1 [symbolic = %require_complete.loc251 (constants.%require_complete.2514)]
// CHECK:STDOUT:   %ModAssignWith.assoc_type: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%U.loc249_19.1) [symbolic = %ModAssignWith.assoc_type (constants.%ModAssignWith.assoc_type.01d13e.2)]
// CHECK:STDOUT:   %assoc0: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = assoc_entity element0, imports.%Core.import_ref.407 [symbolic = %assoc0 (constants.%assoc0.37dfcc.2)]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%U.loc249_19.1, %T.loc249_28.1) [symbolic = %ModAssignWith.WithSelf.Op.type (constants.%ModAssignWith.WithSelf.Op.type.94c300.3)]
// CHECK:STDOUT:   %.loc251_5.2: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type, %T.loc249_28.1 [symbolic = %.loc251_5.2 (constants.%.138)]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc249_28.1, @ModAssignWith.1, @ModAssignWith.1(%U.loc249_19.1) [symbolic = %ModAssignWith.lookup_impl_witness (constants.%ModAssignWith.lookup_impl_witness.42e)]
// CHECK:STDOUT:   %impl.elem0.loc251_5.2: @ModAssignWith.loc249.%.loc251_5.2 (%.138) = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc251_5.2 (constants.%impl.elem0.9ea)]
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2: <specific function> = specific_impl_function %impl.elem0.loc251_5.2, @ModAssignWith.WithSelf.Op(%U.loc249_19.1, %T.loc249_28.1) [symbolic = %specific_impl_fn.loc251_5.2 (constants.%specific_impl_fn.c28)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @ModAssignWith.loc249.%T.as_type.loc249_60.1 (%T.as_type.706), %y.param: @ModAssignWith.loc249.%U.loc249_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @ModAssignWith.loc249.%T.as_type.loc249_60.1 (%T.as_type.706) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @ModAssignWith.loc249.%U.loc249_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %ModAssignWith.type.loc251: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(constants.%U.67d)> [symbolic = %ModAssignWith.type.loc249_50.1 (constants.%ModAssignWith.type.e8e61c.2)]
// CHECK:STDOUT:     %.loc251_5.1: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = specific_constant imports.%Core.import_ref.b96, @ModAssignWith.WithSelf(constants.%U.67d, constants.%Self.01b57a.1) [symbolic = %assoc0 (constants.%assoc0.37dfcc.2)]
// CHECK:STDOUT:     %Op.ref: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = name_ref Op, %.loc251_5.1 [symbolic = %assoc0 (constants.%assoc0.37dfcc.2)]
// CHECK:STDOUT:     %impl.elem0.loc251_5.1: @ModAssignWith.loc249.%.loc251_5.2 (%.138) = impl_witness_access constants.%ModAssignWith.lookup_impl_witness.42e, element0 [symbolic = %impl.elem0.loc251_5.2 (constants.%impl.elem0.9ea)]
// CHECK:STDOUT:     %bound_method.loc251_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc251_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc251_5.1: <specific function> = specific_impl_function %impl.elem0.loc251_5.1, @ModAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.01b) [symbolic = %specific_impl_fn.loc251_5.2 (constants.%specific_impl_fn.c28)]
// CHECK:STDOUT:     %bound_method.loc251_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc251_5.1
// CHECK:STDOUT:     %ModAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc251_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestInc(%T.loc278_13.2: %Inc.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Inc.WithSelf.Op.type: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%T.loc278_13.1) [symbolic = %Inc.WithSelf.Op.type (constants.%Inc.WithSelf.Op.type.4e2311.2)]
// CHECK:STDOUT:   %.loc280_3.3: type = fn_type_with_self_type %Inc.WithSelf.Op.type, %T.loc278_13.1 [symbolic = %.loc280_3.3 (constants.%.da33)]
// CHECK:STDOUT:   %Inc.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc278_13.1, @Inc [symbolic = %Inc.lookup_impl_witness (constants.%Inc.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc280_3.2: @TestInc.%.loc280_3.3 (%.da33) = impl_witness_access %Inc.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc280_3.2 (constants.%impl.elem0.4e1)]
// CHECK:STDOUT:   %specific_impl_fn.loc280_3.2: <specific function> = specific_impl_function %impl.elem0.loc280_3.2, @Inc.WithSelf.Op(%T.loc278_13.1) [symbolic = %specific_impl_fn.loc280_3.2 (constants.%specific_impl_fn.c3e)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @TestInc.%T.as_type.loc278_32.1 (%T.as_type.2b5)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @TestInc.%T.as_type.loc278_32.1 (%T.as_type.2b5) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem0.loc280_3.1: @TestInc.%.loc280_3.3 (%.da33) = impl_witness_access constants.%Inc.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc280_3.2 (constants.%impl.elem0.4e1)]
// CHECK:STDOUT:     %bound_method.loc280_3.1: <bound method> = bound_method %x.ref, %impl.elem0.loc280_3.1
// CHECK:STDOUT:     %.loc280_3.1: %Inc.type = converted constants.%T.as_type.2b5, constants.%T.242 [symbolic = %T.loc278_13.1 (constants.%T.242)]
// CHECK:STDOUT:     %.loc280_3.2: %Inc.type = converted constants.%T.as_type.2b5, constants.%T.242 [symbolic = %T.loc278_13.1 (constants.%T.242)]
// CHECK:STDOUT:     %specific_impl_fn.loc280_3.1: <specific function> = specific_impl_function %impl.elem0.loc280_3.1, @Inc.WithSelf.Op(constants.%T.242) [symbolic = %specific_impl_fn.loc280_3.2 (constants.%specific_impl_fn.c3e)]
// CHECK:STDOUT:     %bound_method.loc280_3.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc280_3.1
// CHECK:STDOUT:     %Inc.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc280_3.2(%x.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestDec(%T.loc284_13.2: %Dec.type) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Dec.WithSelf.Op.type: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%T.loc284_13.1) [symbolic = %Dec.WithSelf.Op.type (constants.%Dec.WithSelf.Op.type.a644b2.2)]
// CHECK:STDOUT:   %.loc286_3.3: type = fn_type_with_self_type %Dec.WithSelf.Op.type, %T.loc284_13.1 [symbolic = %.loc286_3.3 (constants.%.27c)]
// CHECK:STDOUT:   %Dec.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc284_13.1, @Dec [symbolic = %Dec.lookup_impl_witness (constants.%Dec.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc286_3.2: @TestDec.%.loc286_3.3 (%.27c) = impl_witness_access %Dec.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc286_3.2 (constants.%impl.elem0.110)]
// CHECK:STDOUT:   %specific_impl_fn.loc286_3.2: <specific function> = specific_impl_function %impl.elem0.loc286_3.2, @Dec.WithSelf.Op(%T.loc284_13.1) [symbolic = %specific_impl_fn.loc286_3.2 (constants.%specific_impl_fn.66a)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @TestDec.%T.as_type.loc284_32.1 (%T.as_type.036)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @TestDec.%T.as_type.loc284_32.1 (%T.as_type.036) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem0.loc286_3.1: @TestDec.%.loc286_3.3 (%.27c) = impl_witness_access constants.%Dec.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc286_3.2 (constants.%impl.elem0.110)]
// CHECK:STDOUT:     %bound_method.loc286_3.1: <bound method> = bound_method %x.ref, %impl.elem0.loc286_3.1
// CHECK:STDOUT:     %.loc286_3.1: %Dec.type = converted constants.%T.as_type.036, constants.%T.fd2 [symbolic = %T.loc284_13.1 (constants.%T.fd2)]
// CHECK:STDOUT:     %.loc286_3.2: %Dec.type = converted constants.%T.as_type.036, constants.%T.fd2 [symbolic = %T.loc284_13.1 (constants.%T.fd2)]
// CHECK:STDOUT:     %specific_impl_fn.loc286_3.1: <specific function> = specific_impl_function %impl.elem0.loc286_3.1, @Dec.WithSelf.Op(constants.%T.fd2) [symbolic = %specific_impl_fn.loc286_3.2 (constants.%specific_impl_fn.66a)]
// CHECK:STDOUT:     %bound_method.loc286_3.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc286_3.1
// CHECK:STDOUT:     %Dec.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc286_3.2(%x.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestNegate(%Result.loc292_9.2: %Destroy.type, %T.loc293_4.2: @TestNegate.%facet_type (%facet_type.255)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Negate.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc293_4.1, @Negate [symbolic = %Negate.lookup_impl_witness (constants.%Negate.lookup_impl_witness.568)]
// CHECK:STDOUT:   %Negate.facet.loc296_3.3: %Negate.type = facet_value %T.as_type.loc294_24.1, (%Negate.lookup_impl_witness) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.af6)]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.loc296_3.3) [symbolic = %Negate.WithSelf.Op.type (constants.%Negate.WithSelf.Op.type.566)]
// CHECK:STDOUT:   %.loc296_3.5: type = fn_type_with_self_type %Negate.WithSelf.Op.type, %Negate.facet.loc296_3.3 [symbolic = %.loc296_3.5 (constants.%.7d35)]
// CHECK:STDOUT:   %impl.elem1.loc296_3.2: @TestNegate.%.loc296_3.5 (%.7d35) = impl_witness_access %Negate.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc296_3.2 (constants.%impl.elem1.70f)]
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2: <specific function> = specific_impl_function %impl.elem1.loc296_3.2, @Negate.WithSelf.Op(%Negate.facet.loc296_3.3) [symbolic = %specific_impl_fn.loc296_3.2 (constants.%specific_impl_fn.812)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%y.param: @TestNegate.%Result.as_type.loc293_33 (%Result.as_type), %x.param: @TestNegate.%T.as_type.loc294_24.1 (%T.as_type.c4c)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @TestNegate.%T.as_type.loc294_24.1 (%T.as_type.c4c) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem1.loc296_3.1: @TestNegate.%.loc296_3.5 (%.7d35) = impl_witness_access constants.%Negate.lookup_impl_witness.568, element1 [symbolic = %impl.elem1.loc296_3.2 (constants.%impl.elem1.70f)]
// CHECK:STDOUT:     %bound_method.loc296_3.1: <bound method> = bound_method %x.ref, %impl.elem1.loc296_3.1
// CHECK:STDOUT:     %Negate.facet.loc296_3.1: %Negate.type = facet_value constants.%T.as_type.c4c, (constants.%Negate.lookup_impl_witness.568) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.af6)]
// CHECK:STDOUT:     %.loc296_3.1: %Negate.type = converted constants.%T.as_type.c4c, %Negate.facet.loc296_3.1 [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.af6)]
// CHECK:STDOUT:     %Negate.facet.loc296_3.2: %Negate.type = facet_value constants.%T.as_type.c4c, (constants.%Negate.lookup_impl_witness.568) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.af6)]
// CHECK:STDOUT:     %.loc296_3.2: %Negate.type = converted constants.%T.as_type.c4c, %Negate.facet.loc296_3.2 [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.af6)]
// CHECK:STDOUT:     %specific_impl_fn.loc296_3.1: <specific function> = specific_impl_function %impl.elem1.loc296_3.1, @Negate.WithSelf.Op(constants.%Negate.facet.af6) [symbolic = %specific_impl_fn.loc296_3.2 (constants.%specific_impl_fn.812)]
// CHECK:STDOUT:     %bound_method.loc296_3.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc296_3.1
// CHECK:STDOUT:     %.loc296_3.3: ref @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %Negate.WithSelf.Op.call: init @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) to %.loc296_3.3 = call %bound_method.loc296_3.2(%x.ref)
// CHECK:STDOUT:     %.loc296_3.4: ref @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) = temporary %.loc296_3.3, %Negate.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Result, constants.%U.d1f, constants.%T.e70) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%U.d1f
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%U.as_type.ad5
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.072
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.43a
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.eb5
// CHECK:STDOUT:   %.Self => constants.%.Self.ffa
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.373
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.4f5
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.723
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.9a3
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.0e7
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%T.e70
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.d4b
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.e58357.1
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%T.as_type.378
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.064
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.065
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.0c2
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.e26
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.293
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.077
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Result, constants.%U.d1f, constants.%T.e26) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%U.d1f
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%U.as_type.ad5
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.f8d5
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.652
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.1be
// CHECK:STDOUT:   %.Self => constants.%.Self.536
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.c4b
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.6d0
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.75f
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.264
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.23f
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%T.e26
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.d4b
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.e58357.1
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%T.as_type.b5a
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.820
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.013
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.46f
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.e26
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.293
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.077
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Result, constants.%U.d1f, constants.%T.014) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%U.d1f
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%U.as_type.ad5
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.8a2
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.865
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.84c
// CHECK:STDOUT:   %.Self => constants.%.Self.e5c
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.29c
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.57d
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.e05
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.087
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.f60
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%T.014
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.d4b
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.e58357.1
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%T.as_type.452
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.55d
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.24b
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.5bf
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.e26
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.293
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.077
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Result, constants.%U.d1f, constants.%T.d2d) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%U.d1f
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%U.as_type.ad5
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.73b
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.8c79
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.6ab
// CHECK:STDOUT:   %.Self => constants.%.Self.21d
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.4d7
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.d72
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.e44
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.7a0
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.0b2
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%T.d2d
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.d4b
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.e58357.1
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%T.as_type.2bc
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.083
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.1b6
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.902
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.e26
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.293
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.077
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Result, constants.%U.d1f, constants.%T.48a) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%U.d1f
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%U.as_type.ad5
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.9b2
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.ff8
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.061
// CHECK:STDOUT:   %.Self => constants.%.Self.0c1
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.a6a
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.e91
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.3c4
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.b23
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.a04
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%T.48a
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.d4b
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.e58357.1
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%T.as_type.b31
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.05f
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.61a
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.bb4
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.e26
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.293
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.077
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.7cf, constants.%Destroy.facet.7cf, constants.%facet_value.16e) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.906
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.952
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.8f3
// CHECK:STDOUT:   %.Self => constants.%.Self.702
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.6b7
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.c56
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.272
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.ffd
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.aa0
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.16e
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%i16
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.77a
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.9b0
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.aad
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.86e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.7f3
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.cba
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.e58
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.938
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.5e9
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.1
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.7cf, constants.%Destroy.facet.7cf, constants.%facet_value.394) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.c22
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.f40
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.34e
// CHECK:STDOUT:   %.Self => constants.%.Self.2d7
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.5db
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.d37
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.d08
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.cae
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.96b
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.394
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%i16
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.77a
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.9b0
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.191
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dd6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b84
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.354
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.39f
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.6c6
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.ef0a
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.2
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.7cf, constants.%Destroy.facet.7cf, constants.%facet_value.7bf) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.eb4
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.10b
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.721
// CHECK:STDOUT:   %.Self => constants.%.Self.619
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.3ad
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.f97
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.977
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.aa9
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.19f
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.7bf
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%i16
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.77a
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.9b0
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.13c
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.4c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.767
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.3c3
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.1af
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.72a
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.541
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.3
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.7cf, constants.%Destroy.facet.7cf, constants.%facet_value.be0) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.074
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.9fb
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.140
// CHECK:STDOUT:   %.Self => constants.%.Self.ac8
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.52c
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.718
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.969
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.4c7
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.4d3
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.be0
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%i16
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.77a
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.9b0
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.279
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.712
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.485
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.8d0
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.1f7
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.afe
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.884
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.4
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.7cf, constants.%Destroy.facet.7cf, constants.%facet_value.c134) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.631
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.cca
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.3b2
// CHECK:STDOUT:   %.Self => constants.%.Self.b07
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.e1e
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.a53
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.62d
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.f41
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.a48
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.c134
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%i16
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.77a
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.9b0
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.8ee
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.5f6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.722
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.169
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.7f5
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.0c9
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.d6e
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.5
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.7cf, constants.%Destroy.facet.c76, constants.%facet_value.43c) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.c76
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%i16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.73c
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.a95
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.df5
// CHECK:STDOUT:   %.Self => constants.%.Self.5f4
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.e72
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.20b
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.ce9
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.c94
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.c81
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.43c
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.425
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.18f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a28
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.b79
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.845
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.ad3
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.a84
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int16.Op.4dca31.3
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int16.Op.4dca31.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.7cf, constants.%Destroy.facet.c76, constants.%facet_value.3a5) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.c76
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%i16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.6cb
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.19d
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.214
// CHECK:STDOUT:   %.Self => constants.%.Self.f2d
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.442
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.8f0
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.1a5
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.dab
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.2f4
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.3a5
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.800
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.9c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.701
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.1e8
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.35d
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.12b
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.955
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int16.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int16.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.7cf, constants.%Destroy.facet.c76, constants.%facet_value.726) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.c76
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%i16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.d26
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.657
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.8ac
// CHECK:STDOUT:   %.Self => constants.%.Self.038
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.29d
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.be7
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.c97
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.e73
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.309
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.726
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.422
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.34c
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.818
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.e2b
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.a95
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.ba8
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.4b1
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int16.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int16.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.7cf, constants.%Destroy.facet.c76, constants.%facet_value.a04) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.c76
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%i16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.b4a
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.567
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.599
// CHECK:STDOUT:   %.Self => constants.%.Self.249
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.74a
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.9bb
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.7d4
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.69b
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.441
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.a04
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.5f6
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.5a4
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.f79
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.21db
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.f65
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.8df
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.650
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int16.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int16.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.7cf, constants.%Destroy.facet.c76, constants.%facet_value.a56) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.c76
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%i16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.d61
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.b9f
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.4ae
// CHECK:STDOUT:   %.Self => constants.%.Self.871
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.9bd
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.136
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.c43
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.5fe
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.31c
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.a56
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.785
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.be6
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.a31
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.b25
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.0e9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.c65
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.6dd
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.633
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.5de
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.fd1
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int16.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int16.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.e9e) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.e0b
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.20d
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.10b
// CHECK:STDOUT:   %.Self => constants.%.Self.e2a
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.739
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.67d
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.4cd
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.d5f
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.7ac
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.e9e
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.c70
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ea0
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.513476.1
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.a6a
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.979
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.62b
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int16.Op.4dca31.8
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int16.Op.4dca31.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.64d) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.090
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.8ee
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.35f
// CHECK:STDOUT:   %.Self => constants.%.Self.9f1
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.df9
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.fc0
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.49b
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.60e
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.a68
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.64d
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.d79
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8a8
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.32cef1.1
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.d77
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.682
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.d041
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int16.Op.4dca31.9
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int16.Op.4dca31.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.2c4) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.930
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.c55
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.1c5
// CHECK:STDOUT:   %.Self => constants.%.Self.bdb
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.a3d
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.11a
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.13a
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.cf4
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.773
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.2c4
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.7e8
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.57a
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.3a0675.1
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.1b8
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.a83
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.e1e
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int16.Op.4dca31.10
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int16.Op.4dca31.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.ffe) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.937
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.6ed
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.958
// CHECK:STDOUT:   %.Self => constants.%.Self.e69
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.6f3
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.c85
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.95d
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.b54
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.065
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.ffe
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.3d5
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8c7
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.c32685.1
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.fb0
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.281
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.6d4
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int16.Op.4dca31.11
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int16.Op.4dca31.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.2b1) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.a4b
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.6fe
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.a98
// CHECK:STDOUT:   %.Self => constants.%.Self.6e5
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.4e4
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.a52
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.758
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.80b
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.2a3
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.2b1
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.869
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.ab7
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8ac
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.994c75.1
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.6f2
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.fd9
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.555
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int16.Op.4dca31.12
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int16.Op.4dca31.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.2be, constants.%Destroy.facet.7cf, constants.%facet_value.247) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.906
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.952
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.8f3
// CHECK:STDOUT:   %.Self => constants.%.Self.702
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.6b7
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.c56
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.323
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.693
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.cfb
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.247
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.aad
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.86e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.7f3
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.ea1
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.ac4
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.ff8
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.e9d
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int32.Op.4dca31.2
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int32.Op.4dca31.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.2be, constants.%Destroy.facet.7cf, constants.%facet_value.a1f) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.c22
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.f40
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.34e
// CHECK:STDOUT:   %.Self => constants.%.Self.2d7
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.5db
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.d37
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.477
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.a2d
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.dba
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.a1f
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.191
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dd6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b84
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.576f
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.932
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.784
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.05d
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int32.Op.4dca31.3
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int32.Op.4dca31.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.2be, constants.%Destroy.facet.7cf, constants.%facet_value.911) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.eb4
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.10b
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.721
// CHECK:STDOUT:   %.Self => constants.%.Self.619
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.3ad
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.f97
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.e4b
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.dd4
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.1ea
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.911
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.13c
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.4c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.767
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.751
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.ed5
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.836
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.f59
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int32.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int32.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.2be, constants.%Destroy.facet.7cf, constants.%facet_value.823) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.074
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.9fb
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.140
// CHECK:STDOUT:   %.Self => constants.%.Self.ac8
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.52c
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.718
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.3da
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.7e0
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.378
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.823
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.279
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.712
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.485
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.9ad
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.5b5
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.38e
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.5f7
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int32.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int32.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.2be, constants.%Destroy.facet.7cf, constants.%facet_value.d9f) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.7cf
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.631
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.cca
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.3b2
// CHECK:STDOUT:   %.Self => constants.%.Self.b07
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.e1e
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.a53
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.6c4
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.8e6
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.cb5
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.d9f
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.785
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.418
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.890
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.8ee
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.5f6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.722
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.8a2
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.5d3
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.ec4
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.4e8
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int32.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int32.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.72d) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.e0b
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.20d
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.10b
// CHECK:STDOUT:   %.Self => constants.%.Self.e2a
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.739
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.67d
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.4cd
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.d5f
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.7ac
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.72d
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.c70
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ea0
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.513476.2
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.d33
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.cda
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.1e5
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int32.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int32.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.bbb) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.090
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.8ee
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.35f
// CHECK:STDOUT:   %.Self => constants.%.Self.9f1
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.df9
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.fc0
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.49b
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.60e
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.a68
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.bbb
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.d79
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8a8
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.32cef1.2
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.d20
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.5b2
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.ef6
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int32.Op.4dca31.8
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int32.Op.4dca31.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.cf3) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.930
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.c55
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.1c5
// CHECK:STDOUT:   %.Self => constants.%.Self.bdb
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.a3d
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.11a
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.13a
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.cf4
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.773
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.cf3
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.7e8
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.57a
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.3a0675.2
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.daa
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.0d4
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.831
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int32.Op.4dca31.9
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int32.Op.4dca31.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.32e) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.937
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.6ed
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.958
// CHECK:STDOUT:   %.Self => constants.%.Self.e69
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.6f3
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.c85
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.95d
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.b54
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.065
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.32e
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.3d5
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8c7
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.c32685.2
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.6cb
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.830
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.e09
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int32.Op.4dca31.10
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int32.Op.4dca31.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.2be, constants.%Destroy.facet.2be, constants.%facet_value.2a4) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.a4b
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.6fe
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.a98
// CHECK:STDOUT:   %.Self => constants.%.Self.6e5
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.4e4
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.a52
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.758
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.80b
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.2a3
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.2a4
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.e81
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.47f
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.ab7
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8ac
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.994c75.2
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.afb
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.e83
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.fc7
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int32.Op.4dca31.11
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int32.Op.4dca31.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.6f1, constants.%Destroy.facet.6f1, constants.%facet_value.c40) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int64
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.9fa
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.bf1
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.1b0
// CHECK:STDOUT:   %.Self => constants.%.Self.0a1
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.276
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.e35
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.60d
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.cc0
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.6c9
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.c40
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.069
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.189
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.97f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.1b0
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.f2f
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.602
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.403
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.30f
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.6
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.6f1, constants.%Destroy.facet.6f1, constants.%facet_value.a65) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int64
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.e30
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.f9a
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.d7d
// CHECK:STDOUT:   %.Self => constants.%.Self.2bd
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.4ef
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.998
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.2f0
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.0d4
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.7e4
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.a65
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.069
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.623
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.4f8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.720
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.276
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.e4c
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.7b5
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.ad4
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.7
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.6f1, constants.%Destroy.facet.6f1, constants.%facet_value.9e1) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int64
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.e82
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.ce6
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.6b9
// CHECK:STDOUT:   %.Self => constants.%.Self.878
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.686
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.903
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.1bd
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.c0d
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.093
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.9e1
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.069
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.34f
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.940
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.b86
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.8e4
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.8c1
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.074
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.2d1
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.8
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.6f1, constants.%Destroy.facet.6f1, constants.%facet_value.384) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int64
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.908
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.5de
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.af1
// CHECK:STDOUT:   %.Self => constants.%.Self.634
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.b2e
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.b03
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.585
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.a95
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.110
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.384
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.069
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.ee8
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.2dc
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.598
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.099
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.99c
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.72e
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.171
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.9
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.6f1, constants.%Destroy.facet.6f1, constants.%facet_value.8b8) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int64
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.86c
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.fd7
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.e55
// CHECK:STDOUT:   %.Self => constants.%.Self.013
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.90c
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.eb7
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.c1b
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.863
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.a44
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.8b8
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.740
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.069
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.0a2
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.ad2
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.599
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.129
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.67e
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.7b3
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.a9f
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.10
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.6f1, constants.%Destroy.facet.2be, constants.%facet_value.240) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.e0b
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.20d
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.10b
// CHECK:STDOUT:   %.Self => constants.%.Self.e2a
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc123 => constants.%AddWith.lookup_impl_witness.739
// CHECK:STDOUT:   %impl.elem0.loc123_37 => constants.%impl.elem0.67d
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.00b
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.a3c
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.c09
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.240
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.e68
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.7aa
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc124_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc124_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.c70
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ea0
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.loc126 => constants.%custom_witness.16b
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.955
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.eef
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.47e
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.11
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.6f1, constants.%Destroy.facet.2be, constants.%facet_value.0e8) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.090
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.8ee
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.35f
// CHECK:STDOUT:   %.Self => constants.%.Self.9f1
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc134 => constants.%SubWith.lookup_impl_witness.df9
// CHECK:STDOUT:   %impl.elem0.loc134_37 => constants.%impl.elem0.fc0
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.43c
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.88d
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.3e4
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.0e8
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.e68
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.7aa
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc135_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc135_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.d79
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8a8
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.loc137 => constants.%custom_witness.21a
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.567
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.18d
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.a19
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.12
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.6f1, constants.%Destroy.facet.2be, constants.%facet_value.e16) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.930
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.c55
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.1c5
// CHECK:STDOUT:   %.Self => constants.%.Self.bdb
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc145 => constants.%MulWith.lookup_impl_witness.a3d
// CHECK:STDOUT:   %impl.elem0.loc145_37 => constants.%impl.elem0.11a
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.15a
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.48b
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.e88
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.e16
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.e68
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.7aa
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc146_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc146_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.7e8
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.57a
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.loc148 => constants.%custom_witness.798
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.c2a
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.d4e
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.db5
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.13
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.6f1, constants.%Destroy.facet.2be, constants.%facet_value.727) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.937
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.6ed
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.958
// CHECK:STDOUT:   %.Self => constants.%.Self.e69
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc156 => constants.%DivWith.lookup_impl_witness.6f3
// CHECK:STDOUT:   %impl.elem0.loc156_37 => constants.%impl.elem0.c85
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.25e
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.54e
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.fcb
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.727
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.e68
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.7aa
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc157_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc157_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.3d5
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8c7
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.loc159 => constants.%custom_witness.37f
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.197
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.2ac
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.a40
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.14
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.6f1, constants.%Destroy.facet.2be, constants.%facet_value.83b) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.35d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.a4b
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.6fe
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.a98
// CHECK:STDOUT:   %.Self => constants.%.Self.6e5
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc167 => constants.%ModWith.lookup_impl_witness.4e4
// CHECK:STDOUT:   %impl.elem0.loc167_37 => constants.%impl.elem0.a52
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.57d
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.04a
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.f9b
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.83b
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.1e1
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.93b
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.e68
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.7aa
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc168_16 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_27 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc168_33 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.ab7
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.8ac
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.loc170 => constants.%custom_witness.981
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.69f
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.aa3
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.00b
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.15
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%U.67d, constants.%T.301) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%U.67d
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.0d7df5.2
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.453
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.d2c
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%T.301
// CHECK:STDOUT:   %T.as_type.loc225_60.1 => constants.%T.as_type.466
// CHECK:STDOUT:   %pattern_type.loc225_58 => constants.%pattern_type.dbbd08.2
// CHECK:STDOUT:   %x.patt.loc225_58.2 => constants.%x.patt.f78
// CHECK:STDOUT:   %x.param_patt.loc225_53.2 => constants.%x.param_patt.33f
// CHECK:STDOUT:   %pattern_type.loc225_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc225_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc225_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%U.67d, constants.%T.ec7) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%U.67d
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.d6f789.2
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.88a
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.e5b
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%T.ec7
// CHECK:STDOUT:   %T.as_type.loc231_60.1 => constants.%T.as_type.313
// CHECK:STDOUT:   %pattern_type.loc231_58 => constants.%pattern_type.0288fd.2
// CHECK:STDOUT:   %x.patt.loc231_58.2 => constants.%x.patt.1f5
// CHECK:STDOUT:   %x.param_patt.loc231_53.2 => constants.%x.param_patt.e04
// CHECK:STDOUT:   %pattern_type.loc231_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc231_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc231_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%U.67d, constants.%T.f09) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%U.67d
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.9ac9dd.2
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.0c1
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.5ed
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%T.f09
// CHECK:STDOUT:   %T.as_type.loc237_60.1 => constants.%T.as_type.241
// CHECK:STDOUT:   %pattern_type.loc237_58 => constants.%pattern_type.2d0ab2.2
// CHECK:STDOUT:   %x.patt.loc237_58.2 => constants.%x.patt.b90
// CHECK:STDOUT:   %x.param_patt.loc237_53.2 => constants.%x.param_patt.c52
// CHECK:STDOUT:   %pattern_type.loc237_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc237_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc237_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%U.67d, constants.%T.205) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%U.67d
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.42decf.2
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.fcf
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.c8b
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%T.205
// CHECK:STDOUT:   %T.as_type.loc243_60.1 => constants.%T.as_type.08e
// CHECK:STDOUT:   %pattern_type.loc243_58 => constants.%pattern_type.ed1e7d.2
// CHECK:STDOUT:   %x.patt.loc243_58.2 => constants.%x.patt.a65
// CHECK:STDOUT:   %x.param_patt.loc243_53.2 => constants.%x.param_patt.9c9
// CHECK:STDOUT:   %pattern_type.loc243_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc243_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc243_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%U.67d, constants.%T.01b) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%U.67d
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.e8e61c.2
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.9d6
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.6a9
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%T.01b
// CHECK:STDOUT:   %T.as_type.loc249_60.1 => constants.%T.as_type.706
// CHECK:STDOUT:   %pattern_type.loc249_58 => constants.%pattern_type.72aa70.2
// CHECK:STDOUT:   %x.patt.loc249_58.2 => constants.%x.patt.f96
// CHECK:STDOUT:   %x.param_patt.loc249_53.2 => constants.%x.param_patt.8b4
// CHECK:STDOUT:   %pattern_type.loc249_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc249_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc249_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%i16, constants.%AddAssignWith.facet.350) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%i16
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.8d8
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.068
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.024
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.350
// CHECK:STDOUT:   %T.as_type.loc225_60.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc225_58 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.patt.loc225_58.2 => constants.%x.patt.49e
// CHECK:STDOUT:   %x.param_patt.loc225_53.2 => constants.%x.param_patt.69a
// CHECK:STDOUT:   %pattern_type.loc225_64 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc225_64.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc225_64.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc225_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc225_64 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.76c
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.82a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.2c4
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.458
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.5c6
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.2fc
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int16.Op.4dca31.13
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int16.Op.4dca31.13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%i16, constants.%SubAssignWith.facet.587) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%i16
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.3b5
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.6f8
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.cb1
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.587
// CHECK:STDOUT:   %T.as_type.loc231_60.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc231_58 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.patt.loc231_58.2 => constants.%x.patt.49e
// CHECK:STDOUT:   %x.param_patt.loc231_53.2 => constants.%x.param_patt.69a
// CHECK:STDOUT:   %pattern_type.loc231_64 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc231_64.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc231_64.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc231_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc231_64 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.7e2
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.ecb
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.848
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.519
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.d5f0
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.21df
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int16.Op.4dca31.14
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int16.Op.4dca31.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%i16, constants.%MulAssignWith.facet.dca) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%i16
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.1b7
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.edf
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.a51
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.dca
// CHECK:STDOUT:   %T.as_type.loc237_60.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc237_58 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.patt.loc237_58.2 => constants.%x.patt.49e
// CHECK:STDOUT:   %x.param_patt.loc237_53.2 => constants.%x.param_patt.69a
// CHECK:STDOUT:   %pattern_type.loc237_64 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc237_64.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc237_64.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc237_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc237_64 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.0a3
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.89a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.459
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.93d
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.3b7
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.81e
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int16.Op.4dca31.15
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int16.Op.4dca31.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%i16, constants.%DivAssignWith.facet.eaa) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%i16
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.a66
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.cc7
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.284
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.eaa
// CHECK:STDOUT:   %T.as_type.loc243_60.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc243_58 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.patt.loc243_58.2 => constants.%x.patt.49e
// CHECK:STDOUT:   %x.param_patt.loc243_53.2 => constants.%x.param_patt.69a
// CHECK:STDOUT:   %pattern_type.loc243_64 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc243_64.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc243_64.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc243_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc243_64 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.5a4
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.fae
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.e20
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.de1
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.878
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.787
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int16.Op.4dca31.16
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int16.Op.4dca31.16
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%i16, constants.%ModAssignWith.facet.730) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%i16
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.f16
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.df5
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.6d8
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.730
// CHECK:STDOUT:   %T.as_type.loc249_60.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc249_58 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.patt.loc249_58.2 => constants.%x.patt.49e
// CHECK:STDOUT:   %x.param_patt.loc249_53.2 => constants.%x.param_patt.69a
// CHECK:STDOUT:   %pattern_type.loc249_64 => constants.%pattern_type.9bc
// CHECK:STDOUT:   %y.param_patt.loc249_64.2 => constants.%y.param_patt.322
// CHECK:STDOUT:   %y.patt.loc249_64.2 => constants.%y.patt.a3a
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc249_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc249_64 => constants.%complete_type.2da
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.94e
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.725
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.a50
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.aad
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.a94
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.c25
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int16.Op.4dca31.17
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int16.Op.4dca31.17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%Int32, constants.%AddAssignWith.facet.a01) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%Int32
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.1d0
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.634
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.4f0
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.a01
// CHECK:STDOUT:   %T.as_type.loc225_60.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc225_58 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc225_58.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc225_53.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:   %pattern_type.loc225_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc225_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc225_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc225_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc225_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.82f
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.c4c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.581
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.dd8
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.136
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.17487e.1
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int32.Op.4dca31.12
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int32.Op.4dca31.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%Int32, constants.%SubAssignWith.facet.c22) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%Int32
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.0e5
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.d0d
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.4bf
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.c22
// CHECK:STDOUT:   %T.as_type.loc231_60.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc231_58 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc231_58.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc231_53.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:   %pattern_type.loc231_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc231_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc231_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc231_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc231_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.15a
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.2e9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.8fd
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.5d9
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.ccb
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.ebd70f.1
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int32.Op.4dca31.14
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int32.Op.4dca31.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%Int32, constants.%MulAssignWith.facet.cbf) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%Int32
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.7c1
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.2f9
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.81d
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.cbf
// CHECK:STDOUT:   %T.as_type.loc237_60.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc237_58 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc237_58.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc237_53.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:   %pattern_type.loc237_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc237_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc237_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc237_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc237_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.619
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.cbc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.c3e
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.a67
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.730
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.636b34.1
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int32.Op.4dca31.15
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int32.Op.4dca31.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%Int32, constants.%DivAssignWith.facet.49e) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%Int32
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.957
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.379
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.335
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.49e
// CHECK:STDOUT:   %T.as_type.loc243_60.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc243_58 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc243_58.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc243_53.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:   %pattern_type.loc243_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc243_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc243_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc243_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc243_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.595
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.776
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.3d7
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.412
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.638
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.45756b.1
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int32.Op.4dca31.16
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int32.Op.4dca31.16
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%Int32, constants.%ModAssignWith.facet.6b0) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%Int32
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.438
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.8dc
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.727
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.6b0
// CHECK:STDOUT:   %T.as_type.loc249_60.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc249_58 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc249_58.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc249_53.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:   %pattern_type.loc249_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc249_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc249_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc249_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc249_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.c02
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.7d0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.735
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.59f
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.a2d
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.773f24.1
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int32.Op.4dca31.17
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int32.Op.4dca31.17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%Int32, constants.%AddAssignWith.facet.6cc) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%Int32
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.1d0
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.634
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.4f0
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.6cc
// CHECK:STDOUT:   %T.as_type.loc225_60.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc225_58 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.patt.loc225_58.2 => constants.%x.patt.ace
// CHECK:STDOUT:   %x.param_patt.loc225_53.2 => constants.%x.param_patt.b33
// CHECK:STDOUT:   %pattern_type.loc225_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc225_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc225_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc225_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc225_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.82f
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.c4c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.581
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.ac3
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.3d9
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.17487e.2
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int64.Op.4dca31.2
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int64.Op.4dca31.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%Int32, constants.%SubAssignWith.facet.6a8) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%Int32
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.0e5
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.d0d
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.4bf
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.6a8
// CHECK:STDOUT:   %T.as_type.loc231_60.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc231_58 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.patt.loc231_58.2 => constants.%x.patt.ace
// CHECK:STDOUT:   %x.param_patt.loc231_53.2 => constants.%x.param_patt.b33
// CHECK:STDOUT:   %pattern_type.loc231_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc231_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc231_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc231_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc231_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.15a
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.2e9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.8fd
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.73a
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.981
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.ebd70f.2
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int64.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int64.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%Int32, constants.%MulAssignWith.facet.c67) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%Int32
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.7c1
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.2f9
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.81d
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.c67
// CHECK:STDOUT:   %T.as_type.loc237_60.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc237_58 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.patt.loc237_58.2 => constants.%x.patt.ace
// CHECK:STDOUT:   %x.param_patt.loc237_53.2 => constants.%x.param_patt.b33
// CHECK:STDOUT:   %pattern_type.loc237_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc237_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc237_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc237_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc237_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.619
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.cbc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.c3e
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.00d30
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.b08e
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.636b34.2
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int64.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int64.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%Int32, constants.%DivAssignWith.facet.cc5) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%Int32
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.957
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.379
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.335
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.cc5
// CHECK:STDOUT:   %T.as_type.loc243_60.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc243_58 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.patt.loc243_58.2 => constants.%x.patt.ace
// CHECK:STDOUT:   %x.param_patt.loc243_53.2 => constants.%x.param_patt.b33
// CHECK:STDOUT:   %pattern_type.loc243_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc243_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc243_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc243_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc243_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.595
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.776
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.3d7
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.64f
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.4364
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.45756b.2
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int64.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int64.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%Int32, constants.%ModAssignWith.facet.9f0) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.a4c
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%Int32
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.438
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.8dc
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.727
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.9f0
// CHECK:STDOUT:   %T.as_type.loc249_60.1 => constants.%Int64
// CHECK:STDOUT:   %pattern_type.loc249_58 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %x.patt.loc249_58.2 => constants.%x.patt.ace
// CHECK:STDOUT:   %x.param_patt.loc249_53.2 => constants.%x.param_patt.b33
// CHECK:STDOUT:   %pattern_type.loc249_64 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc249_64.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc249_64.2 => constants.%y.patt.9e1
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc249_53 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc249_64 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.c02
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.7d0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.735
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.d27
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.78c
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.773f24.2
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int64.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int64.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestInc(constants.%T.242) {
// CHECK:STDOUT:   %T.patt.loc278_13.2 => constants.%T.patt.95c
// CHECK:STDOUT:   %T.loc278_13.1 => constants.%T.242
// CHECK:STDOUT:   %T.as_type.loc278_32.1 => constants.%T.as_type.2b5
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.712f3e.2
// CHECK:STDOUT:   %x.patt.loc278_30.2 => constants.%x.patt.e60
// CHECK:STDOUT:   %x.param_patt.loc278_25.2 => constants.%x.param_patt.414
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestDec(constants.%T.fd2) {
// CHECK:STDOUT:   %T.patt.loc284_13.2 => constants.%T.patt.140
// CHECK:STDOUT:   %T.loc284_13.1 => constants.%T.fd2
// CHECK:STDOUT:   %T.as_type.loc284_32.1 => constants.%T.as_type.036
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.b71645.2
// CHECK:STDOUT:   %x.patt.loc284_30.2 => constants.%x.patt.21a
// CHECK:STDOUT:   %x.param_patt.loc284_25.2 => constants.%x.param_patt.9b71
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Result, constants.%T.717) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Result
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type => constants.%facet_type.255
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.805
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.1ed
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%T.717
// CHECK:STDOUT:   %pattern_type.loc294_11 => constants.%pattern_type.56eaf4.1
// CHECK:STDOUT:   %y.param_patt.loc294_11.2 => constants.%y.param_patt.640
// CHECK:STDOUT:   %y.patt.loc294_11.2 => constants.%y.patt.d82
// CHECK:STDOUT:   %T.as_type.loc294_24.1 => constants.%T.as_type.c4c
// CHECK:STDOUT:   %pattern_type.loc294_22 => constants.%pattern_type.290
// CHECK:STDOUT:   %x.param_patt.loc294_22.2 => constants.%x.param_patt.504
// CHECK:STDOUT:   %x.patt.loc294_22.2 => constants.%x.patt.7c1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestInc(constants.%Inc.facet.f8e) {
// CHECK:STDOUT:   %T.patt.loc278_13.2 => constants.%T.patt.95c
// CHECK:STDOUT:   %T.loc278_13.1 => constants.%Inc.facet.f8e
// CHECK:STDOUT:   %T.as_type.loc278_32.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc278_30.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc278_25.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.357
// CHECK:STDOUT:   %Inc.WithSelf.Op.type => constants.%Inc.WithSelf.Op.type.cb0
// CHECK:STDOUT:   %.loc280_3.3 => constants.%.07e
// CHECK:STDOUT:   %Inc.lookup_impl_witness => constants.%custom_witness.f3f8
// CHECK:STDOUT:   %impl.elem0.loc280_3.2 => constants.%Int32.Op.4dca31.18
// CHECK:STDOUT:   %specific_impl_fn.loc280_3.2 => constants.%Int32.Op.4dca31.18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestDec(constants.%Dec.facet.2d8) {
// CHECK:STDOUT:   %T.patt.loc284_13.2 => constants.%T.patt.140
// CHECK:STDOUT:   %T.loc284_13.1 => constants.%Dec.facet.2d8
// CHECK:STDOUT:   %T.as_type.loc284_32.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc284_30.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc284_25.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.357
// CHECK:STDOUT:   %Dec.WithSelf.Op.type => constants.%Dec.WithSelf.Op.type.568
// CHECK:STDOUT:   %.loc286_3.3 => constants.%.966
// CHECK:STDOUT:   %Dec.lookup_impl_witness => constants.%custom_witness.b24
// CHECK:STDOUT:   %impl.elem0.loc286_3.2 => constants.%Int32.Op.4dca31.19
// CHECK:STDOUT:   %specific_impl_fn.loc286_3.2 => constants.%Int32.Op.4dca31.19
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Destroy.facet.6f1, constants.%facet_value.7be) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Destroy.facet.6f1
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Int64
// CHECK:STDOUT:   %facet_type => constants.%facet_type.82f
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.ed10
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.fff
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%facet_value.7be
// CHECK:STDOUT:   %pattern_type.loc294_11 => constants.%pattern_type.4aa
// CHECK:STDOUT:   %y.param_patt.loc294_11.2 => constants.%y.param_patt.a08
// CHECK:STDOUT:   %y.patt.loc294_11.2 => constants.%y.patt.069
// CHECK:STDOUT:   %T.as_type.loc294_24.1 => constants.%Int16
// CHECK:STDOUT:   %pattern_type.loc294_22 => constants.%pattern_type.785
// CHECK:STDOUT:   %x.param_patt.loc294_22.2 => constants.%x.param_patt.3b0
// CHECK:STDOUT:   %x.patt.loc294_22.2 => constants.%x.patt.869
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc294_11 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc294_22 => constants.%complete_type.357
// CHECK:STDOUT:   %Negate.lookup_impl_witness => constants.%custom_witness.100
// CHECK:STDOUT:   %Negate.facet.loc296_3.3 => constants.%Negate.facet.c0d
// CHECK:STDOUT:   %Negate.WithSelf.Op.type => constants.%Negate.WithSelf.Op.type.65c
// CHECK:STDOUT:   %.loc296_3.5 => constants.%.86b
// CHECK:STDOUT:   %impl.elem1.loc296_3.2 => constants.%Int16.Op.4dca31.18
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2 => constants.%Int16.Op.4dca31.18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Destroy.facet.2be, constants.%facet_value.271) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Destroy.facet.2be
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Int32
// CHECK:STDOUT:   %facet_type => constants.%facet_type.53e
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.353
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.226
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%facet_value.271
// CHECK:STDOUT:   %pattern_type.loc294_11 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %y.param_patt.loc294_11.2 => constants.%y.param_patt.e0c
// CHECK:STDOUT:   %y.patt.loc294_11.2 => constants.%y.patt.9e1
// CHECK:STDOUT:   %T.as_type.loc294_24.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type.loc294_22 => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.param_patt.loc294_22.2 => constants.%x.param_patt.27c
// CHECK:STDOUT:   %x.patt.loc294_22.2 => constants.%x.patt.740
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete.loc294_11 => constants.%complete_type.357
// CHECK:STDOUT:   %require_complete.loc294_22 => constants.%complete_type.357
// CHECK:STDOUT:   %Negate.lookup_impl_witness => constants.%custom_witness.a85
// CHECK:STDOUT:   %Negate.facet.loc296_3.3 => constants.%Negate.facet.bea
// CHECK:STDOUT:   %Negate.WithSelf.Op.type => constants.%Negate.WithSelf.Op.type.cc1
// CHECK:STDOUT:   %.loc296_3.5 => constants.%.634
// CHECK:STDOUT:   %impl.elem1.loc296_3.2 => constants.%Int32.Op.4dca31.20
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2 => constants.%Int32.Op.4dca31.20
// CHECK:STDOUT: }
// CHECK:STDOUT:
