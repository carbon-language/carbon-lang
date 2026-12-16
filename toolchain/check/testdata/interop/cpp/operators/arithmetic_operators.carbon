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
// CHECK:STDOUT:   %pattern_type.1b5: type = pattern_type %Destroy.type [concrete]
// CHECK:STDOUT:   %Result.patt: %pattern_type.1b5 = symbolic_binding_pattern Result, 0 [symbolic]
// CHECK:STDOUT:   %Result: %Destroy.type = symbolic_binding Result, 0 [symbolic]
// CHECK:STDOUT:   %U.patt.e2d: %pattern_type.1b5 = symbolic_binding_pattern U, 1 [symbolic]
// CHECK:STDOUT:   %U.d3d: %Destroy.type = symbolic_binding U, 1 [symbolic]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Other: type = symbolic_binding Other, 0 [symbolic]
// CHECK:STDOUT:   %AddWith.type.d0e: type = facet_type <@AddWith.1, @AddWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %pattern_type.900: type = pattern_type type [concrete]
// CHECK:STDOUT:   %Self.8c5: %AddWith.type.d0e = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.1d5: type = assoc_entity_type @AddWith.1, @AddWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.c2e: %AddWith.assoc_type.1d5 = assoc_entity element1, imports.%Core.Op.de3 [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.bc6: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Other, %Self.8c5) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.de3: %AddWith.WithSelf.Op.type.bc6 = struct_value () [symbolic]
// CHECK:STDOUT:   %U.as_type.f26: type = facet_access_type %U.d3d [symbolic]
// CHECK:STDOUT:   %AddWith.type.11f: type = facet_type <@AddWith.1, @AddWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %facet_type.8e1: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.fa3: %facet_type.8e1 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %AddWith.assoc_type.3a2: type = assoc_entity_type @AddWith.1, @AddWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %assoc1.7aa: %AddWith.assoc_type.3a2 = assoc_entity element1, imports.%Core.Op.de3 [symbolic]
// CHECK:STDOUT:   %Result.as_type: type = facet_access_type %Result [symbolic]
// CHECK:STDOUT:   %.Self.f39: %facet_type.8e1 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.76b: type = rewrite_target %.Self.f39, @AddWith.1, @AddWith.1(%U.as_type.f26), element0 [symbolic]
// CHECK:STDOUT:   %facet_type.6f5: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%U.as_type.f26) where %rewrite.elem0.76b = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.80f: type = pattern_type %facet_type.6f5 [symbolic]
// CHECK:STDOUT:   %T.patt.48c: %pattern_type.80f = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.e33: %facet_type.6f5 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %pattern_type.7caed2.1: type = pattern_type %Result.as_type [symbolic]
// CHECK:STDOUT:   %result.param_patt.5df: %pattern_type.7caed2.1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %result.patt.9f528b.1: %pattern_type.7caed2.1 = wrapper_binding_pattern result, %result.param_patt.5df [symbolic]
// CHECK:STDOUT:   %T.as_type.5cc: type = facet_access_type %T.e33 [symbolic]
// CHECK:STDOUT:   %pattern_type.b98: type = pattern_type %T.as_type.5cc [symbolic]
// CHECK:STDOUT:   %x.param_patt.a7f: %pattern_type.b98 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.b58: %pattern_type.b98 = wrapper_binding_pattern x, %x.param_patt.a7f [symbolic]
// CHECK:STDOUT:   %pattern_type.ff1: type = pattern_type %U.as_type.f26 [symbolic]
// CHECK:STDOUT:   %y.param_patt.276: %pattern_type.ff1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.c6e: %pattern_type.ff1 = wrapper_binding_pattern y, %y.param_patt.276 [symbolic]
// CHECK:STDOUT:   %require_complete.6dd: <witness> = require_complete_type %AddWith.type.11f [symbolic]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness.b05: <witness> = lookup_impl_witness %T.e33, @AddWith.1, @AddWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %AddWith.facet.d65: %AddWith.type.11f = facet_value %T.as_type.5cc, (%AddWith.lookup_impl_witness.b05) [symbolic]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.be4: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%U.as_type.f26, %AddWith.facet.d65) [symbolic]
// CHECK:STDOUT:   %.da2: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.be4, %AddWith.facet.d65 [symbolic]
// CHECK:STDOUT:   %impl.elem1.3da: %.da2 = impl_witness_access %AddWith.lookup_impl_witness.b05, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.3f0: <specific function> = specific_impl_function %impl.elem1.3da, @AddWith.WithSelf.Op(%U.as_type.f26, %AddWith.facet.d65) [symbolic]
// CHECK:STDOUT:   %SubWith.type.502: type = facet_type <@SubWith.1, @SubWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.166: %SubWith.type.502 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.300: type = assoc_entity_type @SubWith.1, @SubWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.f6a: %SubWith.assoc_type.300 = assoc_entity element1, imports.%Core.Op.c08 [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.b2c: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Other, %Self.166) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.114: %SubWith.WithSelf.Op.type.b2c = struct_value () [symbolic]
// CHECK:STDOUT:   %SubWith.type.c6b: type = facet_type <@SubWith.1, @SubWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %facet_type.dd0: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.e55: %facet_type.dd0 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %SubWith.assoc_type.ce6: type = assoc_entity_type @SubWith.1, @SubWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %assoc1.e6d: %SubWith.assoc_type.ce6 = assoc_entity element1, imports.%Core.Op.c08 [symbolic]
// CHECK:STDOUT:   %.Self.788: %facet_type.dd0 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.ae4: type = rewrite_target %.Self.788, @SubWith.1, @SubWith.1(%U.as_type.f26), element0 [symbolic]
// CHECK:STDOUT:   %facet_type.f77: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%U.as_type.f26) where %rewrite.elem0.ae4 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.1a9: type = pattern_type %facet_type.f77 [symbolic]
// CHECK:STDOUT:   %T.patt.5fc7: %pattern_type.1a9 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.e62: %facet_type.f77 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.367: type = facet_access_type %T.e62 [symbolic]
// CHECK:STDOUT:   %pattern_type.047: type = pattern_type %T.as_type.367 [symbolic]
// CHECK:STDOUT:   %x.param_patt.424: %pattern_type.047 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.26c: %pattern_type.047 = wrapper_binding_pattern x, %x.param_patt.424 [symbolic]
// CHECK:STDOUT:   %require_complete.87a: <witness> = require_complete_type %SubWith.type.c6b [symbolic]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness.f64: <witness> = lookup_impl_witness %T.e62, @SubWith.1, @SubWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %SubWith.facet.7a2: %SubWith.type.c6b = facet_value %T.as_type.367, (%SubWith.lookup_impl_witness.f64) [symbolic]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.21f: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%U.as_type.f26, %SubWith.facet.7a2) [symbolic]
// CHECK:STDOUT:   %.864: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.21f, %SubWith.facet.7a2 [symbolic]
// CHECK:STDOUT:   %impl.elem1.3ab: %.864 = impl_witness_access %SubWith.lookup_impl_witness.f64, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d0c: <specific function> = specific_impl_function %impl.elem1.3ab, @SubWith.WithSelf.Op(%U.as_type.f26, %SubWith.facet.7a2) [symbolic]
// CHECK:STDOUT:   %MulWith.type.b00: type = facet_type <@MulWith.1, @MulWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ca7: %MulWith.type.b00 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.c81: type = assoc_entity_type @MulWith.1, @MulWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.7de: %MulWith.assoc_type.c81 = assoc_entity element1, imports.%Core.Op.9cc [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.a35: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Other, %Self.ca7) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.94b: %MulWith.WithSelf.Op.type.a35 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulWith.type.bf1: type = facet_type <@MulWith.1, @MulWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %facet_type.805: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.ea1: %facet_type.805 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %MulWith.assoc_type.c8d: type = assoc_entity_type @MulWith.1, @MulWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %assoc1.d24: %MulWith.assoc_type.c8d = assoc_entity element1, imports.%Core.Op.9cc [symbolic]
// CHECK:STDOUT:   %.Self.2ab: %facet_type.805 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.9aa: type = rewrite_target %.Self.2ab, @MulWith.1, @MulWith.1(%U.as_type.f26), element0 [symbolic]
// CHECK:STDOUT:   %facet_type.6b9: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%U.as_type.f26) where %rewrite.elem0.9aa = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.4ec: type = pattern_type %facet_type.6b9 [symbolic]
// CHECK:STDOUT:   %T.patt.c60: %pattern_type.4ec = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.ecc: %facet_type.6b9 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.961: type = facet_access_type %T.ecc [symbolic]
// CHECK:STDOUT:   %pattern_type.672: type = pattern_type %T.as_type.961 [symbolic]
// CHECK:STDOUT:   %x.param_patt.fa1: %pattern_type.672 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.c98: %pattern_type.672 = wrapper_binding_pattern x, %x.param_patt.fa1 [symbolic]
// CHECK:STDOUT:   %require_complete.6ab: <witness> = require_complete_type %MulWith.type.bf1 [symbolic]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness.91f: <witness> = lookup_impl_witness %T.ecc, @MulWith.1, @MulWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %MulWith.facet.96a: %MulWith.type.bf1 = facet_value %T.as_type.961, (%MulWith.lookup_impl_witness.91f) [symbolic]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.4c3: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%U.as_type.f26, %MulWith.facet.96a) [symbolic]
// CHECK:STDOUT:   %.1e5: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.4c3, %MulWith.facet.96a [symbolic]
// CHECK:STDOUT:   %impl.elem1.130: %.1e5 = impl_witness_access %MulWith.lookup_impl_witness.91f, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.4fb: <specific function> = specific_impl_function %impl.elem1.130, @MulWith.WithSelf.Op(%U.as_type.f26, %MulWith.facet.96a) [symbolic]
// CHECK:STDOUT:   %DivWith.type.77c: type = facet_type <@DivWith.1, @DivWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.c91: %DivWith.type.77c = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.e7d: type = assoc_entity_type @DivWith.1, @DivWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.8d1: %DivWith.assoc_type.e7d = assoc_entity element1, imports.%Core.Op.491 [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.03f: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Other, %Self.c91) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.2a7: %DivWith.WithSelf.Op.type.03f = struct_value () [symbolic]
// CHECK:STDOUT:   %DivWith.type.5bb: type = facet_type <@DivWith.1, @DivWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %facet_type.408: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.404: %facet_type.408 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %DivWith.assoc_type.b74: type = assoc_entity_type @DivWith.1, @DivWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %assoc1.fe4: %DivWith.assoc_type.b74 = assoc_entity element1, imports.%Core.Op.491 [symbolic]
// CHECK:STDOUT:   %.Self.3fa: %facet_type.408 = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.1c6: type = rewrite_target %.Self.3fa, @DivWith.1, @DivWith.1(%U.as_type.f26), element0 [symbolic]
// CHECK:STDOUT:   %facet_type.9ef: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%U.as_type.f26) where %rewrite.elem0.1c6 = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.4ad: type = pattern_type %facet_type.9ef [symbolic]
// CHECK:STDOUT:   %T.patt.b86: %pattern_type.4ad = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.d5f: %facet_type.9ef = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.aae: type = facet_access_type %T.d5f [symbolic]
// CHECK:STDOUT:   %pattern_type.31c: type = pattern_type %T.as_type.aae [symbolic]
// CHECK:STDOUT:   %x.param_patt.6ea: %pattern_type.31c = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.b7a: %pattern_type.31c = wrapper_binding_pattern x, %x.param_patt.6ea [symbolic]
// CHECK:STDOUT:   %require_complete.a06: <witness> = require_complete_type %DivWith.type.5bb [symbolic]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness.bbb: <witness> = lookup_impl_witness %T.d5f, @DivWith.1, @DivWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %DivWith.facet.e03: %DivWith.type.5bb = facet_value %T.as_type.aae, (%DivWith.lookup_impl_witness.bbb) [symbolic]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.122: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%U.as_type.f26, %DivWith.facet.e03) [symbolic]
// CHECK:STDOUT:   %.168: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.122, %DivWith.facet.e03 [symbolic]
// CHECK:STDOUT:   %impl.elem1.65f: %.168 = impl_witness_access %DivWith.lookup_impl_witness.bbb, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.fba: <specific function> = specific_impl_function %impl.elem1.65f, @DivWith.WithSelf.Op(%U.as_type.f26, %DivWith.facet.e03) [symbolic]
// CHECK:STDOUT:   %ModWith.type.bd0: type = facet_type <@ModWith.1, @ModWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.fad: %ModWith.type.bd0 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.1f1: type = assoc_entity_type @ModWith.1, @ModWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc1.f23: %ModWith.assoc_type.1f1 = assoc_entity element1, imports.%Core.Op.4c9 [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.4f4: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Other, %Self.fad) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.86b: %ModWith.WithSelf.Op.type.4f4 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModWith.type.f2c: type = facet_type <@ModWith.1, @ModWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %facet_type.26c: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%U.as_type.f26)> [symbolic]
// CHECK:STDOUT:   %.Self.frozen.919: %facet_type.26c = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %ModWith.assoc_type.ec7: type = assoc_entity_type @ModWith.1, @ModWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %assoc1.f7f: %ModWith.assoc_type.ec7 = assoc_entity element1, imports.%Core.Op.4c9 [symbolic]
// CHECK:STDOUT:   %.Self.2e0: %facet_type.26c = symbolic_binding .Self [symbolic]
// CHECK:STDOUT:   %rewrite.elem0.47e: type = rewrite_target %.Self.2e0, @ModWith.1, @ModWith.1(%U.as_type.f26), element0 [symbolic]
// CHECK:STDOUT:   %facet_type.6d7: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%U.as_type.f26) where %rewrite.elem0.47e = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.246: type = pattern_type %facet_type.6d7 [symbolic]
// CHECK:STDOUT:   %T.patt.66b: %pattern_type.246 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %T.999: %facet_type.6d7 = symbolic_binding T, 2 [symbolic]
// CHECK:STDOUT:   %T.as_type.d22: type = facet_access_type %T.999 [symbolic]
// CHECK:STDOUT:   %pattern_type.a87: type = pattern_type %T.as_type.d22 [symbolic]
// CHECK:STDOUT:   %x.param_patt.608: %pattern_type.a87 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.66c: %pattern_type.a87 = wrapper_binding_pattern x, %x.param_patt.608 [symbolic]
// CHECK:STDOUT:   %require_complete.f86: <witness> = require_complete_type %ModWith.type.f2c [symbolic]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness.bf6: <witness> = lookup_impl_witness %T.999, @ModWith.1, @ModWith.1(%U.as_type.f26) [symbolic]
// CHECK:STDOUT:   %ModWith.facet.2b8: %ModWith.type.f2c = facet_value %T.as_type.d22, (%ModWith.lookup_impl_witness.bf6) [symbolic]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.24a: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%U.as_type.f26, %ModWith.facet.2b8) [symbolic]
// CHECK:STDOUT:   %.c11: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.24a, %ModWith.facet.2b8 [symbolic]
// CHECK:STDOUT:   %impl.elem1.2c0: %.c11 = impl_witness_access %ModWith.lookup_impl_witness.bf6, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d3a: <specific function> = specific_impl_function %impl.elem1.2c0, @ModWith.WithSelf.Op(%U.as_type.f26, %ModWith.facet.2b8) [symbolic]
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
// CHECK:STDOUT:   %T.b5c: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.932: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.b5c) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.8cf: %T.as_type.as.DestroyImpl.impl.Op.type.932 = struct_value () [symbolic]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.1: type = fn_type @Int16.Op.1 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.1: %Int16.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.1: <witness> = custom_witness (%Int16.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.922: %SubobjectDestroy.type = facet_value %Int16, (%custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.d06: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.922) [concrete]
// CHECK:STDOUT:   %Destroy.facet.a66: %Destroy.type = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1) [concrete]
// CHECK:STDOUT:   %facet_type.78e: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %.Self.371: %facet_type.78e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.f83: type = rewrite_target %.Self.371, @AddWith.1, @AddWith.1(%Int16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.923: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int16) where %rewrite.elem0.f83 = %Int16> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc176_34.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.601: %SubobjectDestroy.type = facet_value %i16, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.8f4: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.601) [concrete]
// CHECK:STDOUT:   %AddWith.type.ac8: type = facet_type <@AddWith.1, @AddWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.86e: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.27c: %AddWith.assoc_type.86e = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.1: type = fn_type @Op.1 [concrete]
// CHECK:STDOUT:   %Op.72717c.1: %Op.type.442b68.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.cba: <witness> = custom_witness (%Int16, %Op.72717c.1), @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.5c0: %facet_type.923 = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2, %custom_witness.cba) [concrete]
// CHECK:STDOUT:   %.Self.frozen.211: %facet_type.78e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.822: type = pattern_type %facet_type.923 [concrete]
// CHECK:STDOUT:   %T.patt.7ba: %pattern_type.822 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.be6: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.a31: %pattern_type.785 = wrapper_binding_pattern result, %result.param_patt.be6 [concrete]
// CHECK:STDOUT:   %y.param_patt.418: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.890: %pattern_type.785 = wrapper_binding_pattern y, %y.param_patt.418 [concrete]
// CHECK:STDOUT:   %facet_type.6bb: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %.Self.b2e: %facet_type.6bb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.8a9: type = rewrite_target %.Self.b2e, @SubWith.1, @SubWith.1(%Int16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.111: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int16) where %rewrite.elem0.8a9 = %Int16> [concrete]
// CHECK:STDOUT:   %SubWith.type.3d4: type = facet_type <@SubWith.1, @SubWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.dd6: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.5d0: %SubWith.assoc_type.dd6 = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.2: type = fn_type @Op.2 [concrete]
// CHECK:STDOUT:   %Op.72717c.2: %Op.type.442b68.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.354: <witness> = custom_witness (%Int16, %Op.72717c.2), @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.792: %facet_type.111 = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2, %custom_witness.354) [concrete]
// CHECK:STDOUT:   %.Self.frozen.663: %facet_type.6bb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.9e1: type = pattern_type %facet_type.111 [concrete]
// CHECK:STDOUT:   %T.patt.caa: %pattern_type.9e1 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.6af: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %.Self.d79: %facet_type.6af = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.715: type = rewrite_target %.Self.d79, @MulWith.1, @MulWith.1(%Int16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.e1b: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int16) where %rewrite.elem0.715 = %Int16> [concrete]
// CHECK:STDOUT:   %MulWith.type.ea9: type = facet_type <@MulWith.1, @MulWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.4c3: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.9b7: %MulWith.assoc_type.4c3 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %Op.type.442b68.3: type = fn_type @Op.3 [concrete]
// CHECK:STDOUT:   %Op.72717c.3: %Op.type.442b68.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3c3: <witness> = custom_witness (%Int16, %Op.72717c.3), @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.ebf: %facet_type.e1b = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2, %custom_witness.3c3) [concrete]
// CHECK:STDOUT:   %.Self.frozen.a7a: %facet_type.6af = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.0c8: type = pattern_type %facet_type.e1b [concrete]
// CHECK:STDOUT:   %T.patt.1bb: %pattern_type.0c8 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.02f: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %.Self.ba2: %facet_type.02f = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.653: type = rewrite_target %.Self.ba2, @DivWith.1, @DivWith.1(%Int16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.347: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int16) where %rewrite.elem0.653 = %Int16> [concrete]
// CHECK:STDOUT:   %DivWith.type.93c: type = facet_type <@DivWith.1, @DivWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.712: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.a96: %DivWith.assoc_type.712 = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.4: type = fn_type @Op.4 [concrete]
// CHECK:STDOUT:   %Op.72717c.4: %Op.type.442b68.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8d0: <witness> = custom_witness (%Int16, %Op.72717c.4), @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.35e: %facet_type.347 = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2, %custom_witness.8d0) [concrete]
// CHECK:STDOUT:   %.Self.frozen.ade: %facet_type.02f = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.16a: type = pattern_type %facet_type.347 [concrete]
// CHECK:STDOUT:   %T.patt.1db: %pattern_type.16a = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.7be: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %.Self.086: %facet_type.7be = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.78b: type = rewrite_target %.Self.086, @ModWith.1, @ModWith.1(%Int16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.bec: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int16) where %rewrite.elem0.78b = %Int16> [concrete]
// CHECK:STDOUT:   %ModWith.type.571: type = facet_type <@ModWith.1, @ModWith.1(%Int16)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.5f6: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %assoc1.e9c: %ModWith.assoc_type.5f6 = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.5: type = fn_type @Op.5 [concrete]
// CHECK:STDOUT:   %Op.72717c.5: %Op.type.442b68.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.169: <witness> = custom_witness (%Int16, %Op.72717c.5), @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.4fe: %facet_type.bec = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2, %custom_witness.169) [concrete]
// CHECK:STDOUT:   %.Self.frozen.232: %facet_type.7be = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.be8: type = pattern_type %facet_type.bec [concrete]
// CHECK:STDOUT:   %T.patt.6fa: %pattern_type.be8 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Destroy.facet.784: %Destroy.type = facet_value %i16, (%DestroyImpl.impl_witness.8f4, %custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %facet_type.d13: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %.Self.8cd: %facet_type.d13 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.081: type = rewrite_target %.Self.8cd, @AddWith.1, @AddWith.1(%i16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.134: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%i16) where %rewrite.elem0.081 = %Int16> [concrete]
// CHECK:STDOUT:   %AddWith.type.4a6: type = facet_type <@AddWith.1, @AddWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.18f: type = assoc_entity_type @AddWith.1, @AddWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.ff2: %AddWith.assoc_type.18f = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.3: type = fn_type @Int16.Op.3 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.3: %Int16.Op.type.83af6e.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b79: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.3), @AddWith.1, @AddWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.775: %facet_type.134 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.b79) [concrete]
// CHECK:STDOUT:   %.Self.frozen.4a7: %facet_type.d13 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.7e5: type = pattern_type %facet_type.134 [concrete]
// CHECK:STDOUT:   %T.patt.18d: %pattern_type.7e5 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.3b0: %pattern_type.785 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.869: %pattern_type.785 = wrapper_binding_pattern x, %x.param_patt.3b0 [concrete]
// CHECK:STDOUT:   %y.param_patt.322: %pattern_type.9bc = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.a3a: %pattern_type.9bc = wrapper_binding_pattern y, %y.param_patt.322 [concrete]
// CHECK:STDOUT:   %facet_type.cb62: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %.Self.622: %facet_type.cb62 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.b4f: type = rewrite_target %.Self.622, @SubWith.1, @SubWith.1(%i16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.6b1: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%i16) where %rewrite.elem0.b4f = %Int16> [concrete]
// CHECK:STDOUT:   %SubWith.type.788: type = facet_type <@SubWith.1, @SubWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.9c3: type = assoc_entity_type @SubWith.1, @SubWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.5aa: %SubWith.assoc_type.9c3 = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.4: type = fn_type @Int16.Op.4 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.4: %Int16.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.1e8: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.4), @SubWith.1, @SubWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.ac3: %facet_type.6b1 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.1e8) [concrete]
// CHECK:STDOUT:   %.Self.frozen.afa: %facet_type.cb62 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.7b4: type = pattern_type %facet_type.6b1 [concrete]
// CHECK:STDOUT:   %T.patt.cb2: %pattern_type.7b4 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.c34: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %.Self.407: %facet_type.c34 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.ae0: type = rewrite_target %.Self.407, @MulWith.1, @MulWith.1(%i16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.4c8: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%i16) where %rewrite.elem0.ae0 = %Int16> [concrete]
// CHECK:STDOUT:   %MulWith.type.e16: type = facet_type <@MulWith.1, @MulWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.34c: type = assoc_entity_type @MulWith.1, @MulWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.ecd: %MulWith.assoc_type.34c = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.5: type = fn_type @Int16.Op.5 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.5: %Int16.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.e2b: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.5), @MulWith.1, @MulWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.30a: %facet_type.4c8 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.e2b) [concrete]
// CHECK:STDOUT:   %.Self.frozen.9c0: %facet_type.c34 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.d93: type = pattern_type %facet_type.4c8 [concrete]
// CHECK:STDOUT:   %T.patt.d75: %pattern_type.d93 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.586: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %.Self.bbd: %facet_type.586 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5cc: type = rewrite_target %.Self.bbd, @DivWith.1, @DivWith.1(%i16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.ea7: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%i16) where %rewrite.elem0.5cc = %Int16> [concrete]
// CHECK:STDOUT:   %DivWith.type.192: type = facet_type <@DivWith.1, @DivWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.5a4: type = assoc_entity_type @DivWith.1, @DivWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.ae9: %DivWith.assoc_type.5a4 = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.6: type = fn_type @Int16.Op.6 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.6: %Int16.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21db: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.6), @DivWith.1, @DivWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.ba3: %facet_type.ea7 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.21db) [concrete]
// CHECK:STDOUT:   %.Self.frozen.a62: %facet_type.586 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.d3c: type = pattern_type %facet_type.ea7 [concrete]
// CHECK:STDOUT:   %T.patt.91e: %pattern_type.d3c = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.d5e: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %.Self.95e: %facet_type.d5e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.5b10: type = rewrite_target %.Self.95e, @ModWith.1, @ModWith.1(%i16), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.838: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%i16) where %rewrite.elem0.5b10 = %Int16> [concrete]
// CHECK:STDOUT:   %ModWith.type.d10: type = facet_type <@ModWith.1, @ModWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.0e9: type = assoc_entity_type @ModWith.1, @ModWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc1.799: %ModWith.assoc_type.0e9 = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.7: type = fn_type @Int16.Op.7 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.7: %Int16.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.6dd: <witness> = custom_witness (%Int16, %Int16.Op.4dca31.7), @ModWith.1, @ModWith.1(%i16) [concrete]
// CHECK:STDOUT:   %facet_value.55d: %facet_type.838 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.6dd) [concrete]
// CHECK:STDOUT:   %.Self.frozen.3c7: %facet_type.d5e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.fa4: type = pattern_type %facet_type.838 [concrete]
// CHECK:STDOUT:   %T.patt.e7f: %pattern_type.fa4 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.1: type = fn_type @Int32.Op.1 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.1: %Int32.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.2: <witness> = custom_witness (%Int32.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.c3b: %SubobjectDestroy.type = facet_value %Int32, (%custom_witness.5760f4.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.75d: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.c3b) [concrete]
// CHECK:STDOUT:   %Destroy.facet.467: %Destroy.type = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2) [concrete]
// CHECK:STDOUT:   %facet_type.45b: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %.Self.980: %facet_type.45b = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.d40: type = rewrite_target %.Self.980, @AddWith.1, @AddWith.1(%Int32), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.7f0: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int32) where %rewrite.elem0.d40 = %Int32> [concrete]
// CHECK:STDOUT:   %AddWith.type.2d6: type = facet_type <@AddWith.1, @AddWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.be8: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.872: %AddWith.assoc_type.be8 = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.8: type = fn_type @Int16.Op.8 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.8: %Int16.Op.type.83af6e.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.513476.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.8), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.298: %facet_type.7f0 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.513476.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.5d2: %facet_type.45b = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.87d: type = pattern_type %facet_type.7f0 [concrete]
// CHECK:STDOUT:   %T.patt.b21: %pattern_type.87d = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.e81: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.47f: %pattern_type.8b4 = wrapper_binding_pattern result, %result.param_patt.e81 [concrete]
// CHECK:STDOUT:   %y.param_patt.e0c: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.9e1: %pattern_type.8b4 = wrapper_binding_pattern y, %y.param_patt.e0c [concrete]
// CHECK:STDOUT:   %facet_type.770: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %.Self.546: %facet_type.770 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.468: type = rewrite_target %.Self.546, @SubWith.1, @SubWith.1(%Int32), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.07c: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int32) where %rewrite.elem0.468 = %Int32> [concrete]
// CHECK:STDOUT:   %SubWith.type.372: type = facet_type <@SubWith.1, @SubWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.dae: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.589: %SubWith.assoc_type.dae = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.9: type = fn_type @Int16.Op.9 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.9: %Int16.Op.type.83af6e.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.32cef1.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.9), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.bd6: %facet_type.07c = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.32cef1.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.e1f: %facet_type.770 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.72c: type = pattern_type %facet_type.07c [concrete]
// CHECK:STDOUT:   %T.patt.aae: %pattern_type.72c = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.224: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %.Self.5d7: %facet_type.224 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.6b8: type = rewrite_target %.Self.5d7, @MulWith.1, @MulWith.1(%Int32), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.003: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int32) where %rewrite.elem0.6b8 = %Int32> [concrete]
// CHECK:STDOUT:   %MulWith.type.50a: type = facet_type <@MulWith.1, @MulWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.ab1: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.665: %MulWith.assoc_type.ab1 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.10: type = fn_type @Int16.Op.10 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.10: %Int16.Op.type.83af6e.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3a0675.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.10), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.238: %facet_type.003 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.3a0675.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.39a: %facet_type.224 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.bd2: type = pattern_type %facet_type.003 [concrete]
// CHECK:STDOUT:   %T.patt.5fcc: %pattern_type.bd2 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.de0: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %.Self.62f: %facet_type.de0 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.1d4: type = rewrite_target %.Self.62f, @DivWith.1, @DivWith.1(%Int32), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.b67: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int32) where %rewrite.elem0.1d4 = %Int32> [concrete]
// CHECK:STDOUT:   %DivWith.type.32f: type = facet_type <@DivWith.1, @DivWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.22f: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.33a: %DivWith.assoc_type.22f = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.11: type = fn_type @Int16.Op.11 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.11: %Int16.Op.type.83af6e.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c32685.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.11), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.b31: %facet_type.b67 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.c32685.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.0a0: %facet_type.de0 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.ba9: type = pattern_type %facet_type.b67 [concrete]
// CHECK:STDOUT:   %T.patt.d4e: %pattern_type.ba9 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.057: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %.Self.720: %facet_type.057 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.e68: type = rewrite_target %.Self.720, @ModWith.1, @ModWith.1(%Int32), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.14f: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int32) where %rewrite.elem0.e68 = %Int32> [concrete]
// CHECK:STDOUT:   %ModWith.type.e82: type = facet_type <@ModWith.1, @ModWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.021: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc1.205: %ModWith.assoc_type.021 = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.12: type = fn_type @Int16.Op.12 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.12: %Int16.Op.type.83af6e.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.994c75.1: <witness> = custom_witness (%Int32, %Int16.Op.4dca31.12), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.7e3: %facet_type.14f = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.994c75.1) [concrete]
// CHECK:STDOUT:   %.Self.frozen.dc4: %facet_type.057 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e6a: type = pattern_type %facet_type.14f [concrete]
// CHECK:STDOUT:   %T.patt.016: %pattern_type.e6a = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.59b: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int16) where %rewrite.elem0.f83 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.2: type = fn_type @Int32.Op.2 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.2: %Int32.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ea1: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.2), @AddWith.1, @AddWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.c0f: %facet_type.59b = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.ea1) [concrete]
// CHECK:STDOUT:   %pattern_type.aba: type = pattern_type %facet_type.59b [concrete]
// CHECK:STDOUT:   %T.patt.4a7: %pattern_type.aba = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.27c: %pattern_type.8b4 = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.740: %pattern_type.8b4 = wrapper_binding_pattern x, %x.param_patt.27c [concrete]
// CHECK:STDOUT:   %facet_type.7e8: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int16) where %rewrite.elem0.8a9 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.3: type = fn_type @Int32.Op.3 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.3: %Int32.Op.type.83af6e.3 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.576f: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.3), @SubWith.1, @SubWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.ff1: %facet_type.7e8 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.576f) [concrete]
// CHECK:STDOUT:   %pattern_type.eb6: type = pattern_type %facet_type.7e8 [concrete]
// CHECK:STDOUT:   %T.patt.61b: %pattern_type.eb6 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.049: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int16) where %rewrite.elem0.715 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.4: type = fn_type @Int32.Op.4 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.4: %Int32.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.751: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.4), @MulWith.1, @MulWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.36c: %facet_type.049 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.751) [concrete]
// CHECK:STDOUT:   %pattern_type.333: type = pattern_type %facet_type.049 [concrete]
// CHECK:STDOUT:   %T.patt.e99: %pattern_type.333 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.8da: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int16) where %rewrite.elem0.653 = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.5: type = fn_type @Int32.Op.5 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.5: %Int32.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.9ad: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.5), @DivWith.1, @DivWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.3a4: %facet_type.8da = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.9ad) [concrete]
// CHECK:STDOUT:   %pattern_type.6ef: type = pattern_type %facet_type.8da [concrete]
// CHECK:STDOUT:   %T.patt.405: %pattern_type.6ef = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.1d5: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int16) where %rewrite.elem0.78b = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.6: type = fn_type @Int32.Op.6 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.6: %Int32.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8a2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.6), @ModWith.1, @ModWith.1(%Int16) [concrete]
// CHECK:STDOUT:   %facet_value.20b: %facet_type.1d5 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.8a2) [concrete]
// CHECK:STDOUT:   %pattern_type.a0d: type = pattern_type %facet_type.1d5 [concrete]
// CHECK:STDOUT:   %T.patt.2ee: %pattern_type.a0d = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.7: type = fn_type @Int32.Op.7 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.7: %Int32.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.513476.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.7), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.627: %facet_type.7f0 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.513476.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.8: type = fn_type @Int32.Op.8 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.8: %Int32.Op.type.83af6e.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.32cef1.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.8), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.4fb: %facet_type.07c = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.32cef1.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.9: type = fn_type @Int32.Op.9 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.9: %Int32.Op.type.83af6e.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.3a0675.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.9), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.b28: %facet_type.003 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.3a0675.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.10: type = fn_type @Int32.Op.10 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.10: %Int32.Op.type.83af6e.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c32685.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.10), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.a24: %facet_type.b67 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.c32685.2) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.11: type = fn_type @Int32.Op.11 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.11: %Int32.Op.type.83af6e.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.994c75.2: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.11), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.500: %facet_type.14f = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.994c75.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.1: type = fn_type @Int64.Op.1 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.1: %Int64.Op.type.83af6e.1 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.5760f4.3: <witness> = custom_witness (%Int64.Op.4dca31.1), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.1f8: %SubobjectDestroy.type = facet_value %Int64, (%custom_witness.5760f4.3) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.f2d: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.905, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.1f8) [concrete]
// CHECK:STDOUT:   %Destroy.facet.2e3: %Destroy.type = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3) [concrete]
// CHECK:STDOUT:   %facet_type.ee5: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %.Self.5bf: %facet_type.ee5 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.787: type = rewrite_target %.Self.5bf, @AddWith.1, @AddWith.1(%Int64), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.5c3: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int64) where %rewrite.elem0.787 = %Int64> [concrete]
// CHECK:STDOUT:   %y.param_patt.a08: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %y.patt.069: %pattern_type.4aa = wrapper_binding_pattern y, %y.param_patt.a08 [concrete]
// CHECK:STDOUT:   %AddWith.type.6b0: type = facet_type <@AddWith.1, @AddWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %AddWith.assoc_type.97f: type = assoc_entity_type @AddWith.1, @AddWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.2c0: %AddWith.assoc_type.97f = assoc_entity element1, imports.%Core.Op.de3 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.6: type = fn_type @Op.6 [concrete]
// CHECK:STDOUT:   %Op.72717c.6: %Op.type.442b68.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f2f: <witness> = custom_witness (%Int64, %Op.72717c.6), @AddWith.1, @AddWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.86f: %facet_type.5c3 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.f2f) [concrete]
// CHECK:STDOUT:   %.Self.frozen.bd7: %facet_type.ee5 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.c40a: type = pattern_type %facet_type.5c3 [concrete]
// CHECK:STDOUT:   %T.patt.8be: %pattern_type.c40a = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %result.param_patt.1e1: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %result.patt.93b: %pattern_type.4aa = wrapper_binding_pattern result, %result.param_patt.1e1 [concrete]
// CHECK:STDOUT:   %facet_type.fb0: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %.Self.494: %facet_type.fb0 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.080: type = rewrite_target %.Self.494, @SubWith.1, @SubWith.1(%Int64), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.017: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int64) where %rewrite.elem0.080 = %Int64> [concrete]
// CHECK:STDOUT:   %SubWith.type.566: type = facet_type <@SubWith.1, @SubWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %SubWith.assoc_type.4f8: type = assoc_entity_type @SubWith.1, @SubWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.64f: %SubWith.assoc_type.4f8 = assoc_entity element1, imports.%Core.Op.c08 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.7: type = fn_type @Op.7 [concrete]
// CHECK:STDOUT:   %Op.72717c.7: %Op.type.442b68.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.276: <witness> = custom_witness (%Int64, %Op.72717c.7), @SubWith.1, @SubWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.5f5: %facet_type.017 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.276) [concrete]
// CHECK:STDOUT:   %.Self.frozen.d15: %facet_type.fb0 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.e06: type = pattern_type %facet_type.017 [concrete]
// CHECK:STDOUT:   %T.patt.56a: %pattern_type.e06 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.d49: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %.Self.af0: %facet_type.d49 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.69b: type = rewrite_target %.Self.af0, @MulWith.1, @MulWith.1(%Int64), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.df9: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int64) where %rewrite.elem0.69b = %Int64> [concrete]
// CHECK:STDOUT:   %MulWith.type.e63: type = facet_type <@MulWith.1, @MulWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %MulWith.assoc_type.940: type = assoc_entity_type @MulWith.1, @MulWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.1a3: %MulWith.assoc_type.940 = assoc_entity element1, imports.%Core.Op.9cc [concrete]
// CHECK:STDOUT:   %Op.type.442b68.8: type = fn_type @Op.8 [concrete]
// CHECK:STDOUT:   %Op.72717c.8: %Op.type.442b68.8 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.8e4: <witness> = custom_witness (%Int64, %Op.72717c.8), @MulWith.1, @MulWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.031: %facet_type.df9 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.8e4) [concrete]
// CHECK:STDOUT:   %.Self.frozen.157: %facet_type.d49 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.6a3: type = pattern_type %facet_type.df9 [concrete]
// CHECK:STDOUT:   %T.patt.4e5: %pattern_type.6a3 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.70e: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %.Self.b09: %facet_type.70e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.e8d: type = rewrite_target %.Self.b09, @DivWith.1, @DivWith.1(%Int64), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.f852: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int64) where %rewrite.elem0.e8d = %Int64> [concrete]
// CHECK:STDOUT:   %DivWith.type.081: type = facet_type <@DivWith.1, @DivWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %DivWith.assoc_type.2dc: type = assoc_entity_type @DivWith.1, @DivWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.e88: %DivWith.assoc_type.2dc = assoc_entity element1, imports.%Core.Op.491 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.9: type = fn_type @Op.9 [concrete]
// CHECK:STDOUT:   %Op.72717c.9: %Op.type.442b68.9 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.099: <witness> = custom_witness (%Int64, %Op.72717c.9), @DivWith.1, @DivWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.b17: %facet_type.f852 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.099) [concrete]
// CHECK:STDOUT:   %.Self.frozen.fb0: %facet_type.70e = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.149: type = pattern_type %facet_type.f852 [concrete]
// CHECK:STDOUT:   %T.patt.0da: %pattern_type.149 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.0eb: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %.Self.ff2: %facet_type.0eb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.47a: type = rewrite_target %.Self.ff2, @ModWith.1, @ModWith.1(%Int64), element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.864: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int64) where %rewrite.elem0.47a = %Int64> [concrete]
// CHECK:STDOUT:   %ModWith.type.e32: type = facet_type <@ModWith.1, @ModWith.1(%Int64)> [concrete]
// CHECK:STDOUT:   %ModWith.assoc_type.ad2: type = assoc_entity_type @ModWith.1, @ModWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %assoc1.5d1: %ModWith.assoc_type.ad2 = assoc_entity element1, imports.%Core.Op.4c9 [concrete]
// CHECK:STDOUT:   %Op.type.442b68.10: type = fn_type @Op.10 [concrete]
// CHECK:STDOUT:   %Op.72717c.10: %Op.type.442b68.10 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.129: <witness> = custom_witness (%Int64, %Op.72717c.10), @ModWith.1, @ModWith.1(%Int64) [concrete]
// CHECK:STDOUT:   %facet_value.abf: %facet_type.864 = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.129) [concrete]
// CHECK:STDOUT:   %.Self.frozen.625: %facet_type.0eb = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %pattern_type.7e9: type = pattern_type %facet_type.864 [concrete]
// CHECK:STDOUT:   %T.patt.24c: %pattern_type.7e9 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.a4e: type = facet_type <@Destroy & @AddWith.1, @AddWith.1(%Int32) where %rewrite.elem0.d40 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.11: type = fn_type @Op.11 [concrete]
// CHECK:STDOUT:   %Op.72717c.11: %Op.type.442b68.11 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.16b: <witness> = custom_witness (%Int64, %Op.72717c.11), @AddWith.1, @AddWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.054: %facet_type.a4e = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3, %custom_witness.16b) [concrete]
// CHECK:STDOUT:   %pattern_type.5ae: type = pattern_type %facet_type.a4e [concrete]
// CHECK:STDOUT:   %T.patt.f46: %pattern_type.5ae = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %x.param_patt.e68: %pattern_type.4aa = value_param_pattern [concrete]
// CHECK:STDOUT:   %x.patt.7aa: %pattern_type.4aa = wrapper_binding_pattern x, %x.param_patt.e68 [concrete]
// CHECK:STDOUT:   %facet_type.e14: type = facet_type <@Destroy & @SubWith.1, @SubWith.1(%Int32) where %rewrite.elem0.468 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.12: type = fn_type @Op.12 [concrete]
// CHECK:STDOUT:   %Op.72717c.12: %Op.type.442b68.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21a: <witness> = custom_witness (%Int64, %Op.72717c.12), @SubWith.1, @SubWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.2ba: %facet_type.e14 = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3, %custom_witness.21a) [concrete]
// CHECK:STDOUT:   %pattern_type.a34: type = pattern_type %facet_type.e14 [concrete]
// CHECK:STDOUT:   %T.patt.7c6: %pattern_type.a34 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.781: type = facet_type <@Destroy & @MulWith.1, @MulWith.1(%Int32) where %rewrite.elem0.6b8 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.13: type = fn_type @Op.13 [concrete]
// CHECK:STDOUT:   %Op.72717c.13: %Op.type.442b68.13 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.798: <witness> = custom_witness (%Int64, %Op.72717c.13), @MulWith.1, @MulWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.82b: %facet_type.781 = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3, %custom_witness.798) [concrete]
// CHECK:STDOUT:   %pattern_type.ff6: type = pattern_type %facet_type.781 [concrete]
// CHECK:STDOUT:   %T.patt.d78: %pattern_type.ff6 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.cb67: type = facet_type <@Destroy & @DivWith.1, @DivWith.1(%Int32) where %rewrite.elem0.1d4 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.14: type = fn_type @Op.14 [concrete]
// CHECK:STDOUT:   %Op.72717c.14: %Op.type.442b68.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.37f: <witness> = custom_witness (%Int64, %Op.72717c.14), @DivWith.1, @DivWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.bd04: %facet_type.cb67 = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3, %custom_witness.37f) [concrete]
// CHECK:STDOUT:   %pattern_type.ca8: type = pattern_type %facet_type.cb67 [concrete]
// CHECK:STDOUT:   %T.patt.998: %pattern_type.ca8 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %facet_type.919: type = facet_type <@Destroy & @ModWith.1, @ModWith.1(%Int32) where %rewrite.elem0.e68 = %Int64> [concrete]
// CHECK:STDOUT:   %Op.type.442b68.15: type = fn_type @Op.15 [concrete]
// CHECK:STDOUT:   %Op.72717c.15: %Op.type.442b68.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.981: <witness> = custom_witness (%Int64, %Op.72717c.15), @ModWith.1, @ModWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %facet_value.0d4: %facet_type.919 = facet_value %Int64, (%DestroyImpl.impl_witness.f2d, %custom_witness.5760f4.3, %custom_witness.981) [concrete]
// CHECK:STDOUT:   %pattern_type.c26: type = pattern_type %facet_type.919 [concrete]
// CHECK:STDOUT:   %T.patt.105: %pattern_type.c26 = symbolic_binding_pattern T, 2 [symbolic]
// CHECK:STDOUT:   %U.patt.081: %pattern_type.900 = symbolic_binding_pattern U, 0 [symbolic]
// CHECK:STDOUT:   %U.67d: type = symbolic_binding U, 0 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.1c07a7.1: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.4a1571.1: %AddAssignWith.type.1c07a7.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.08473b.1: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.f27e1e.1: %AddAssignWith.assoc_type.08473b.1 = assoc_entity element0, imports.%Core.Op.ed9 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.894f16.1: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Other, %Self.4a1571.1) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.325321.1: %AddAssignWith.WithSelf.Op.type.894f16.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.1c07a7.2: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.d01: type = pattern_type %AddAssignWith.type.1c07a7.2 [symbolic]
// CHECK:STDOUT:   %T.patt.872: %pattern_type.d01 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.4a1: %AddAssignWith.type.1c07a7.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.6b5: type = facet_access_type %T.4a1 [symbolic]
// CHECK:STDOUT:   %pattern_type.f09505.2: type = pattern_type %T.as_type.6b5 [symbolic]
// CHECK:STDOUT:   %x.patt.ca7: %pattern_type.f09505.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.8c7: %pattern_type.f09505.2 = var_param_pattern %x.patt.ca7 [symbolic]
// CHECK:STDOUT:   %pattern_type.51d1c4.4: type = pattern_type %U.67d [symbolic]
// CHECK:STDOUT:   %y.param_patt.be3: %pattern_type.51d1c4.4 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.678: %pattern_type.51d1c4.4 = wrapper_binding_pattern y, %y.param_patt.be3 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.08473b.2: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.f27e1e.2: %AddAssignWith.assoc_type.08473b.2 = assoc_entity element0, imports.%Core.Op.ed9 [symbolic]
// CHECK:STDOUT:   %require_complete.e4d: <witness> = require_complete_type %AddAssignWith.type.1c07a7.2 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness.add: <witness> = lookup_impl_witness %T.4a1, @AddAssignWith.1, @AddAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.894f16.3: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%U.67d, %T.4a1) [symbolic]
// CHECK:STDOUT:   %.6a9: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.894f16.3, %T.4a1 [symbolic]
// CHECK:STDOUT:   %impl.elem0.7af: %.6a9 = impl_witness_access %AddAssignWith.lookup_impl_witness.add, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.9a8: <specific function> = specific_impl_function %impl.elem0.7af, @AddAssignWith.WithSelf.Op(%U.67d, %T.4a1) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.2dbe8f.1: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.21453c.1: %SubAssignWith.type.2dbe8f.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.8211d1.1: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.d1291d.1: %SubAssignWith.assoc_type.8211d1.1 = assoc_entity element0, imports.%Core.Op.d7d2 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.4fb025.1: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Other, %Self.21453c.1) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.eb4441.1: %SubAssignWith.WithSelf.Op.type.4fb025.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %SubAssignWith.type.2dbe8f.2: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.37d: type = pattern_type %SubAssignWith.type.2dbe8f.2 [symbolic]
// CHECK:STDOUT:   %T.patt.9d2: %pattern_type.37d = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.214: %SubAssignWith.type.2dbe8f.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.ae5: type = facet_access_type %T.214 [symbolic]
// CHECK:STDOUT:   %pattern_type.effece.2: type = pattern_type %T.as_type.ae5 [symbolic]
// CHECK:STDOUT:   %x.patt.c17: %pattern_type.effece.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.3f1: %pattern_type.effece.2 = var_param_pattern %x.patt.c17 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.8211d1.2: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.d1291d.2: %SubAssignWith.assoc_type.8211d1.2 = assoc_entity element0, imports.%Core.Op.d7d2 [symbolic]
// CHECK:STDOUT:   %require_complete.d1f: <witness> = require_complete_type %SubAssignWith.type.2dbe8f.2 [symbolic]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness.605: <witness> = lookup_impl_witness %T.214, @SubAssignWith.1, @SubAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.4fb025.3: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%U.67d, %T.214) [symbolic]
// CHECK:STDOUT:   %.947: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.4fb025.3, %T.214 [symbolic]
// CHECK:STDOUT:   %impl.elem0.69f: %.947 = impl_witness_access %SubAssignWith.lookup_impl_witness.605, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.d84: <specific function> = specific_impl_function %impl.elem0.69f, @SubAssignWith.WithSelf.Op(%U.67d, %T.214) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.5a2548.1: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.ac19b9.1: %MulAssignWith.type.5a2548.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5adc6f.1: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.1b9aa4.1: %MulAssignWith.assoc_type.5adc6f.1 = assoc_entity element0, imports.%Core.Op.d7db [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.573fd1.1: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Other, %Self.ac19b9.1) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.1a9224.1: %MulAssignWith.WithSelf.Op.type.573fd1.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.5a2548.2: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.482: type = pattern_type %MulAssignWith.type.5a2548.2 [symbolic]
// CHECK:STDOUT:   %T.patt.058: %pattern_type.482 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.ac1: %MulAssignWith.type.5a2548.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.057: type = facet_access_type %T.ac1 [symbolic]
// CHECK:STDOUT:   %pattern_type.e3f095.2: type = pattern_type %T.as_type.057 [symbolic]
// CHECK:STDOUT:   %x.patt.296: %pattern_type.e3f095.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.000: %pattern_type.e3f095.2 = var_param_pattern %x.patt.296 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.5adc6f.2: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.1b9aa4.2: %MulAssignWith.assoc_type.5adc6f.2 = assoc_entity element0, imports.%Core.Op.d7db [symbolic]
// CHECK:STDOUT:   %require_complete.d5f: <witness> = require_complete_type %MulAssignWith.type.5a2548.2 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness.47a: <witness> = lookup_impl_witness %T.ac1, @MulAssignWith.1, @MulAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.573fd1.3: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%U.67d, %T.ac1) [symbolic]
// CHECK:STDOUT:   %.554: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.573fd1.3, %T.ac1 [symbolic]
// CHECK:STDOUT:   %impl.elem0.da1: %.554 = impl_witness_access %MulAssignWith.lookup_impl_witness.47a, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.7ea: <specific function> = specific_impl_function %impl.elem0.da1, @MulAssignWith.WithSelf.Op(%U.67d, %T.ac1) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.5ded1f.1: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.2cae30.1: %DivAssignWith.type.5ded1f.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a63.1: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.3c2ad1.1: %DivAssignWith.assoc_type.4e8a63.1 = assoc_entity element0, imports.%Core.Op.aa1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.8370bd.1: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Other, %Self.2cae30.1) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.8758fe.1: %DivAssignWith.WithSelf.Op.type.8370bd.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.5ded1f.2: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.3a5: type = pattern_type %DivAssignWith.type.5ded1f.2 [symbolic]
// CHECK:STDOUT:   %T.patt.993: %pattern_type.3a5 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.2ca: %DivAssignWith.type.5ded1f.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.92e: type = facet_access_type %T.2ca [symbolic]
// CHECK:STDOUT:   %pattern_type.f6a7ed.2: type = pattern_type %T.as_type.92e [symbolic]
// CHECK:STDOUT:   %x.patt.686: %pattern_type.f6a7ed.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.653: %pattern_type.f6a7ed.2 = var_param_pattern %x.patt.686 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.4e8a63.2: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.3c2ad1.2: %DivAssignWith.assoc_type.4e8a63.2 = assoc_entity element0, imports.%Core.Op.aa1 [symbolic]
// CHECK:STDOUT:   %require_complete.ff9: <witness> = require_complete_type %DivAssignWith.type.5ded1f.2 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness.8d9: <witness> = lookup_impl_witness %T.2ca, @DivAssignWith.1, @DivAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.8370bd.3: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%U.67d, %T.2ca) [symbolic]
// CHECK:STDOUT:   %.a16: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.8370bd.3, %T.2ca [symbolic]
// CHECK:STDOUT:   %impl.elem0.180: %.a16 = impl_witness_access %DivAssignWith.lookup_impl_witness.8d9, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.e38: <specific function> = specific_impl_function %impl.elem0.180, @DivAssignWith.WithSelf.Op(%U.67d, %T.2ca) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.1dc152.1: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%Other)> [symbolic]
// CHECK:STDOUT:   %Self.5eeb87.1: %ModAssignWith.type.1dc152.1 = symbolic_binding Self, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d13e.1: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%Other) [symbolic]
// CHECK:STDOUT:   %assoc0.886fec.1: %ModAssignWith.assoc_type.01d13e.1 = assoc_entity element0, imports.%Core.Op.cf0 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.ea9002.1: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Other, %Self.5eeb87.1) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.cb39fd.1: %ModAssignWith.WithSelf.Op.type.ea9002.1 = struct_value () [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.1dc152.2: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%U.67d)> [symbolic]
// CHECK:STDOUT:   %pattern_type.ba5: type = pattern_type %ModAssignWith.type.1dc152.2 [symbolic]
// CHECK:STDOUT:   %T.patt.bf9: %pattern_type.ba5 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.5ee: %ModAssignWith.type.1dc152.2 = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %T.as_type.a7d: type = facet_access_type %T.5ee [symbolic]
// CHECK:STDOUT:   %pattern_type.7c465d.2: type = pattern_type %T.as_type.a7d [symbolic]
// CHECK:STDOUT:   %x.patt.30a: %pattern_type.7c465d.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.0ac: %pattern_type.7c465d.2 = var_param_pattern %x.patt.30a [symbolic]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.01d13e.2: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %assoc0.886fec.2: %ModAssignWith.assoc_type.01d13e.2 = assoc_entity element0, imports.%Core.Op.cf0 [symbolic]
// CHECK:STDOUT:   %require_complete.813: <witness> = require_complete_type %ModAssignWith.type.1dc152.2 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness.ffa: <witness> = lookup_impl_witness %T.5ee, @ModAssignWith.1, @ModAssignWith.1(%U.67d) [symbolic]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.ea9002.3: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%U.67d, %T.5ee) [symbolic]
// CHECK:STDOUT:   %.64f: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.ea9002.3, %T.5ee [symbolic]
// CHECK:STDOUT:   %impl.elem0.50e: %.64f = impl_witness_access %ModAssignWith.lookup_impl_witness.ffa, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.65d: <specific function> = specific_impl_function %impl.elem0.50e, @ModAssignWith.WithSelf.Op(%U.67d, %T.5ee) [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.a9e: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.82a: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.626: %AddAssignWith.assoc_type.82a = assoc_entity element0, imports.%Core.Op.ed9 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.13: type = fn_type @Int16.Op.13 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.13: %Int16.Op.type.83af6e.13 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.2fc: <witness> = custom_witness (%Int16.Op.4dca31.13), @AddAssignWith.1, @AddAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.71f: %AddAssignWith.type.a9e = facet_value %Int16, (%custom_witness.2fc) [concrete]
// CHECK:STDOUT:   %pattern_type.34c: type = pattern_type %AddAssignWith.type.a9e [concrete]
// CHECK:STDOUT:   %T.patt.844: %pattern_type.34c = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.patt.49e: %pattern_type.785 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.69a: %pattern_type.785 = var_param_pattern %x.patt.49e [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.758: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.ecb: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.eec: %SubAssignWith.assoc_type.ecb = assoc_entity element0, imports.%Core.Op.d7d2 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.14: type = fn_type @Int16.Op.14 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.14: %Int16.Op.type.83af6e.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.21df: <witness> = custom_witness (%Int16.Op.4dca31.14), @SubAssignWith.1, @SubAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.ca1: %SubAssignWith.type.758 = facet_value %Int16, (%custom_witness.21df) [concrete]
// CHECK:STDOUT:   %pattern_type.2e5: type = pattern_type %SubAssignWith.type.758 [concrete]
// CHECK:STDOUT:   %T.patt.c74: %pattern_type.2e5 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.111: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.89a: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.719c: %MulAssignWith.assoc_type.89a = assoc_entity element0, imports.%Core.Op.d7db [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.15: type = fn_type @Int16.Op.15 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.15: %Int16.Op.type.83af6e.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.81e: <witness> = custom_witness (%Int16.Op.4dca31.15), @MulAssignWith.1, @MulAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.7dd: %MulAssignWith.type.111 = facet_value %Int16, (%custom_witness.81e) [concrete]
// CHECK:STDOUT:   %pattern_type.fb8: type = pattern_type %MulAssignWith.type.111 [concrete]
// CHECK:STDOUT:   %T.patt.f95: %pattern_type.fb8 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.f08: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.fae: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.9e7: %DivAssignWith.assoc_type.fae = assoc_entity element0, imports.%Core.Op.aa1 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.16: type = fn_type @Int16.Op.16 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.16: %Int16.Op.type.83af6e.16 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.787: <witness> = custom_witness (%Int16.Op.4dca31.16), @DivAssignWith.1, @DivAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.d06: %DivAssignWith.type.f08 = facet_value %Int16, (%custom_witness.787) [concrete]
// CHECK:STDOUT:   %pattern_type.349: type = pattern_type %DivAssignWith.type.f08 [concrete]
// CHECK:STDOUT:   %T.patt.941: %pattern_type.349 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.170: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%i16)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.725: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %assoc0.5c7: %ModAssignWith.assoc_type.725 = assoc_entity element0, imports.%Core.Op.cf0 [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.17: type = fn_type @Int16.Op.17 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.17: %Int16.Op.type.83af6e.17 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.c25: <witness> = custom_witness (%Int16.Op.4dca31.17), @ModAssignWith.1, @ModAssignWith.1(%i16) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.a92: %ModAssignWith.type.170 = facet_value %Int16, (%custom_witness.c25) [concrete]
// CHECK:STDOUT:   %pattern_type.d5c: type = pattern_type %ModAssignWith.type.170 [concrete]
// CHECK:STDOUT:   %T.patt.690: %pattern_type.d5c = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %AddAssignWith.type.ca9: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %AddAssignWith.assoc_type.c4c: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.fe3: %AddAssignWith.assoc_type.c4c = assoc_entity element0, imports.%Core.Op.ed9 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.12: type = fn_type @Int32.Op.12 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.12: %Int32.Op.type.83af6e.12 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.17487e.1: <witness> = custom_witness (%Int32.Op.4dca31.12), @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.be2: %AddAssignWith.type.ca9 = facet_value %Int32, (%custom_witness.17487e.1) [concrete]
// CHECK:STDOUT:   %pattern_type.651: type = pattern_type %AddAssignWith.type.ca9 [concrete]
// CHECK:STDOUT:   %T.patt.6bf: %pattern_type.651 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %x.patt.d79: %pattern_type.8b4 = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.0c7: %pattern_type.8b4 = var_param_pattern %x.patt.d79 [concrete]
// CHECK:STDOUT:   %SubAssignWith.type.056: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %SubAssignWith.assoc_type.2e9: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.9a3: %SubAssignWith.assoc_type.2e9 = assoc_entity element0, imports.%Core.Op.d7d2 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.14: type = fn_type @Int32.Op.14 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.14: %Int32.Op.type.83af6e.14 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ebd70f.1: <witness> = custom_witness (%Int32.Op.4dca31.14), @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.7ff: %SubAssignWith.type.056 = facet_value %Int32, (%custom_witness.ebd70f.1) [concrete]
// CHECK:STDOUT:   %pattern_type.b23: type = pattern_type %SubAssignWith.type.056 [concrete]
// CHECK:STDOUT:   %T.patt.5a3: %pattern_type.b23 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %MulAssignWith.type.011: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %MulAssignWith.assoc_type.cbc: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.69b: %MulAssignWith.assoc_type.cbc = assoc_entity element0, imports.%Core.Op.d7db [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.15: type = fn_type @Int32.Op.15 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.15: %Int32.Op.type.83af6e.15 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.636b34.1: <witness> = custom_witness (%Int32.Op.4dca31.15), @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.63f: %MulAssignWith.type.011 = facet_value %Int32, (%custom_witness.636b34.1) [concrete]
// CHECK:STDOUT:   %pattern_type.7ac: type = pattern_type %MulAssignWith.type.011 [concrete]
// CHECK:STDOUT:   %T.patt.b5c: %pattern_type.7ac = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %DivAssignWith.type.296: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %DivAssignWith.assoc_type.776: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.2e7: %DivAssignWith.assoc_type.776 = assoc_entity element0, imports.%Core.Op.aa1 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.16: type = fn_type @Int32.Op.16 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.16: %Int32.Op.type.83af6e.16 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.45756b.1: <witness> = custom_witness (%Int32.Op.4dca31.16), @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.650: %DivAssignWith.type.296 = facet_value %Int32, (%custom_witness.45756b.1) [concrete]
// CHECK:STDOUT:   %pattern_type.205: type = pattern_type %DivAssignWith.type.296 [concrete]
// CHECK:STDOUT:   %T.patt.050: %pattern_type.205 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %ModAssignWith.type.c48: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(%Int32)> [concrete]
// CHECK:STDOUT:   %ModAssignWith.assoc_type.7d0: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %assoc0.804: %ModAssignWith.assoc_type.7d0 = assoc_entity element0, imports.%Core.Op.cf0 [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.17: type = fn_type @Int32.Op.17 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.17: %Int32.Op.type.83af6e.17 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.773f24.1: <witness> = custom_witness (%Int32.Op.4dca31.17), @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.741: %ModAssignWith.type.c48 = facet_value %Int32, (%custom_witness.773f24.1) [concrete]
// CHECK:STDOUT:   %pattern_type.404: type = pattern_type %ModAssignWith.type.c48 [concrete]
// CHECK:STDOUT:   %T.patt.0e8: %pattern_type.404 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.2: type = fn_type @Int64.Op.2 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.2: %Int64.Op.type.83af6e.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.17487e.2: <witness> = custom_witness (%Int64.Op.4dca31.2), @AddAssignWith.1, @AddAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %AddAssignWith.facet.b80: %AddAssignWith.type.ca9 = facet_value %Int64, (%custom_witness.17487e.2) [concrete]
// CHECK:STDOUT:   %x.patt.ace: %pattern_type.4aa = ref_binding_pattern x [concrete]
// CHECK:STDOUT:   %x.param_patt.b33: %pattern_type.4aa = var_param_pattern %x.patt.ace [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.4: type = fn_type @Int64.Op.4 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.4: %Int64.Op.type.83af6e.4 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.ebd70f.2: <witness> = custom_witness (%Int64.Op.4dca31.4), @SubAssignWith.1, @SubAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %SubAssignWith.facet.fc6: %SubAssignWith.type.056 = facet_value %Int64, (%custom_witness.ebd70f.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.5: type = fn_type @Int64.Op.5 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.5: %Int64.Op.type.83af6e.5 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.636b34.2: <witness> = custom_witness (%Int64.Op.4dca31.5), @MulAssignWith.1, @MulAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %MulAssignWith.facet.516: %MulAssignWith.type.011 = facet_value %Int64, (%custom_witness.636b34.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.6: type = fn_type @Int64.Op.6 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.6: %Int64.Op.type.83af6e.6 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.45756b.2: <witness> = custom_witness (%Int64.Op.4dca31.6), @DivAssignWith.1, @DivAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %DivAssignWith.facet.830: %DivAssignWith.type.296 = facet_value %Int64, (%custom_witness.45756b.2) [concrete]
// CHECK:STDOUT:   %Int64.Op.type.83af6e.7: type = fn_type @Int64.Op.7 [concrete]
// CHECK:STDOUT:   %Int64.Op.4dca31.7: %Int64.Op.type.83af6e.7 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.773f24.2: <witness> = custom_witness (%Int64.Op.4dca31.7), @ModAssignWith.1, @ModAssignWith.1(%Int32) [concrete]
// CHECK:STDOUT:   %ModAssignWith.facet.ef6: %ModAssignWith.type.c48 = facet_value %Int64, (%custom_witness.773f24.2) [concrete]
// CHECK:STDOUT:   %Inc.type: type = facet_type <@Inc> [concrete]
// CHECK:STDOUT:   %pattern_type.065: type = pattern_type %Inc.type [concrete]
// CHECK:STDOUT:   %T.patt.f32: %pattern_type.065 = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.595: %Inc.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.0f6: type = facet_access_type %T.595 [symbolic]
// CHECK:STDOUT:   %pattern_type.71646f.2: type = pattern_type %T.as_type.0f6 [symbolic]
// CHECK:STDOUT:   %x.patt.637: %pattern_type.71646f.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.457: %pattern_type.71646f.2 = var_param_pattern %x.patt.637 [symbolic]
// CHECK:STDOUT:   %Inc.lookup_impl_witness: <witness> = lookup_impl_witness %T.595, @Inc [symbolic]
// CHECK:STDOUT:   %Inc.WithSelf.Op.type.e65b5e.2: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%T.595) [symbolic]
// CHECK:STDOUT:   %.a06: type = fn_type_with_self_type %Inc.WithSelf.Op.type.e65b5e.2, %T.595 [symbolic]
// CHECK:STDOUT:   %impl.elem0.635: %.a06 = impl_witness_access %Inc.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.f92: <specific function> = specific_impl_function %impl.elem0.635, @Inc.WithSelf.Op(%T.595) [symbolic]
// CHECK:STDOUT:   %Dec.type: type = facet_type <@Dec> [concrete]
// CHECK:STDOUT:   %pattern_type.bff: type = pattern_type %Dec.type [concrete]
// CHECK:STDOUT:   %T.patt.ae7: %pattern_type.bff = symbolic_binding_pattern T, 0 [symbolic]
// CHECK:STDOUT:   %T.b4a: %Dec.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.3ab: type = facet_access_type %T.b4a [symbolic]
// CHECK:STDOUT:   %pattern_type.8a6e32.2: type = pattern_type %T.as_type.3ab [symbolic]
// CHECK:STDOUT:   %x.patt.e68: %pattern_type.8a6e32.2 = ref_binding_pattern x [symbolic]
// CHECK:STDOUT:   %x.param_patt.619: %pattern_type.8a6e32.2 = var_param_pattern %x.patt.e68 [symbolic]
// CHECK:STDOUT:   %Dec.lookup_impl_witness: <witness> = lookup_impl_witness %T.b4a, @Dec [symbolic]
// CHECK:STDOUT:   %Dec.WithSelf.Op.type.6ca069.2: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%T.b4a) [symbolic]
// CHECK:STDOUT:   %.6b1: type = fn_type_with_self_type %Dec.WithSelf.Op.type.6ca069.2, %T.b4a [symbolic]
// CHECK:STDOUT:   %impl.elem0.80b: %.6b1 = impl_witness_access %Dec.lookup_impl_witness, element0 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.946: <specific function> = specific_impl_function %impl.elem0.80b, @Dec.WithSelf.Op(%T.b4a) [symbolic]
// CHECK:STDOUT:   %Negate.type: type = facet_type <@Negate> [concrete]
// CHECK:STDOUT:   %facet_type.e39: type = facet_type <@Destroy & @Negate> [concrete]
// CHECK:STDOUT:   %.Self.a1c: %facet_type.e39 = symbolic_binding .Self [symbolic_self]
// CHECK:STDOUT:   %rewrite.elem0.fba: type = rewrite_target %.Self.a1c, @Negate, element0 [symbolic_self]
// CHECK:STDOUT:   %facet_type.3ab: type = facet_type <@Destroy & @Negate where %rewrite.elem0.fba = %Result.as_type> [symbolic]
// CHECK:STDOUT:   %pattern_type.df6: type = pattern_type %facet_type.3ab [symbolic]
// CHECK:STDOUT:   %T.patt.cca: %pattern_type.df6 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %T.909: %facet_type.3ab = symbolic_binding T, 1 [symbolic]
// CHECK:STDOUT:   %y.param_patt.e2e: %pattern_type.7caed2.1 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %y.patt.18f: %pattern_type.7caed2.1 = wrapper_binding_pattern y, %y.param_patt.e2e [symbolic]
// CHECK:STDOUT:   %T.as_type.f20: type = facet_access_type %T.909 [symbolic]
// CHECK:STDOUT:   %pattern_type.304: type = pattern_type %T.as_type.f20 [symbolic]
// CHECK:STDOUT:   %x.param_patt.677: %pattern_type.304 = value_param_pattern [symbolic]
// CHECK:STDOUT:   %x.patt.f07: %pattern_type.304 = wrapper_binding_pattern x, %x.param_patt.677 [symbolic]
// CHECK:STDOUT:   %Negate.lookup_impl_witness.c9d: <witness> = lookup_impl_witness %T.909, @Negate [symbolic]
// CHECK:STDOUT:   %Negate.facet.12f: %Negate.type = facet_value %T.as_type.f20, (%Negate.lookup_impl_witness.c9d) [symbolic]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.acb: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.12f) [symbolic]
// CHECK:STDOUT:   %.67a: type = fn_type_with_self_type %Negate.WithSelf.Op.type.acb, %Negate.facet.12f [symbolic]
// CHECK:STDOUT:   %impl.elem1.c3c: %.67a = impl_witness_access %Negate.lookup_impl_witness.c9d, element1 [symbolic]
// CHECK:STDOUT:   %specific_impl_fn.afa: <specific function> = specific_impl_function %impl.elem1.c3c, @Negate.WithSelf.Op(%Negate.facet.12f) [symbolic]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.18: type = fn_type @Int32.Op.18 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.18: %Int32.Op.type.83af6e.18 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.f3f8: <witness> = custom_witness (%Int32.Op.4dca31.18), @Inc [concrete]
// CHECK:STDOUT:   %Inc.facet.296: %Inc.type = facet_value %Int32, (%custom_witness.f3f8) [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.19: type = fn_type @Int32.Op.19 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.19: %Int32.Op.type.83af6e.19 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b24: <witness> = custom_witness (%Int32.Op.4dca31.19), @Dec [concrete]
// CHECK:STDOUT:   %Dec.facet.58f: %Dec.type = facet_value %Int32, (%custom_witness.b24) [concrete]
// CHECK:STDOUT:   %facet_type.9c1: type = facet_type <@Destroy & @Negate where %rewrite.elem0.fba = %Int64> [concrete]
// CHECK:STDOUT:   %Int16.Op.type.83af6e.18: type = fn_type @Int16.Op.18 [concrete]
// CHECK:STDOUT:   %Int16.Op.4dca31.18: %Int16.Op.type.83af6e.18 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.100: <witness> = custom_witness (%Int64, %Int16.Op.4dca31.18), @Negate [concrete]
// CHECK:STDOUT:   %facet_value.899: %facet_type.9c1 = facet_value %Int16, (%DestroyImpl.impl_witness.d06, %custom_witness.5760f4.1, %custom_witness.100) [concrete]
// CHECK:STDOUT:   %pattern_type.2d8: type = pattern_type %facet_type.9c1 [concrete]
// CHECK:STDOUT:   %T.patt.ce6: %pattern_type.2d8 = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %facet_type.cfe: type = facet_type <@Destroy & @Negate where %rewrite.elem0.fba = %Int32> [concrete]
// CHECK:STDOUT:   %Int32.Op.type.83af6e.20: type = fn_type @Int32.Op.20 [concrete]
// CHECK:STDOUT:   %Int32.Op.4dca31.20: %Int32.Op.type.83af6e.20 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.a85: <witness> = custom_witness (%Int32, %Int32.Op.4dca31.20), @Negate [concrete]
// CHECK:STDOUT:   %facet_value.28f: %facet_type.cfe = facet_value %Int32, (%DestroyImpl.impl_witness.75d, %custom_witness.5760f4.2, %custom_witness.a85) [concrete]
// CHECK:STDOUT:   %pattern_type.78d: type = pattern_type %facet_type.cfe [concrete]
// CHECK:STDOUT:   %T.patt.46f: %pattern_type.78d = symbolic_binding_pattern T, 1 [symbolic]
// CHECK:STDOUT:   %complete_type.d64: <witness> = complete_type_witness %AddWith.type.ac8 [concrete]
// CHECK:STDOUT:   %AddWith.facet.8ec: %AddWith.type.ac8 = facet_value %i16, (%custom_witness.cba) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.839: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int16, %AddWith.facet.8ec) [concrete]
// CHECK:STDOUT:   %.9f3: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.839, %AddWith.facet.8ec [concrete]
// CHECK:STDOUT:   %complete_type.ae0: <witness> = complete_type_witness %SubWith.type.3d4 [concrete]
// CHECK:STDOUT:   %SubWith.facet.de4: %SubWith.type.3d4 = facet_value %i16, (%custom_witness.354) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.fbb: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int16, %SubWith.facet.de4) [concrete]
// CHECK:STDOUT:   %.6b4: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.fbb, %SubWith.facet.de4 [concrete]
// CHECK:STDOUT:   %complete_type.9ae: <witness> = complete_type_witness %MulWith.type.ea9 [concrete]
// CHECK:STDOUT:   %MulWith.facet.3eb: %MulWith.type.ea9 = facet_value %i16, (%custom_witness.3c3) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.c28: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int16, %MulWith.facet.3eb) [concrete]
// CHECK:STDOUT:   %.7fb: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.c28, %MulWith.facet.3eb [concrete]
// CHECK:STDOUT:   %complete_type.449: <witness> = complete_type_witness %DivWith.type.93c [concrete]
// CHECK:STDOUT:   %DivWith.facet.110: %DivWith.type.93c = facet_value %i16, (%custom_witness.8d0) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.b59: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int16, %DivWith.facet.110) [concrete]
// CHECK:STDOUT:   %.67d: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.b59, %DivWith.facet.110 [concrete]
// CHECK:STDOUT:   %complete_type.b43: <witness> = complete_type_witness %ModWith.type.571 [concrete]
// CHECK:STDOUT:   %ModWith.facet.0f4: %ModWith.type.571 = facet_value %i16, (%custom_witness.169) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.8da: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int16, %ModWith.facet.0f4) [concrete]
// CHECK:STDOUT:   %.c4a: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.8da, %ModWith.facet.0f4 [concrete]
// CHECK:STDOUT:   %complete_type.b15: <witness> = complete_type_witness %AddWith.type.4a6 [concrete]
// CHECK:STDOUT:   %AddWith.facet.b27: %AddWith.type.4a6 = facet_value %Int16, (%custom_witness.b79) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.7e8: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%i16, %AddWith.facet.b27) [concrete]
// CHECK:STDOUT:   %.d70: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.7e8, %AddWith.facet.b27 [concrete]
// CHECK:STDOUT:   %complete_type.fe9: <witness> = complete_type_witness %SubWith.type.788 [concrete]
// CHECK:STDOUT:   %SubWith.facet.0ae: %SubWith.type.788 = facet_value %Int16, (%custom_witness.1e8) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.915: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%i16, %SubWith.facet.0ae) [concrete]
// CHECK:STDOUT:   %.093: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.915, %SubWith.facet.0ae [concrete]
// CHECK:STDOUT:   %complete_type.605: <witness> = complete_type_witness %MulWith.type.e16 [concrete]
// CHECK:STDOUT:   %MulWith.facet.107: %MulWith.type.e16 = facet_value %Int16, (%custom_witness.e2b) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.c94: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%i16, %MulWith.facet.107) [concrete]
// CHECK:STDOUT:   %.ef9: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.c94, %MulWith.facet.107 [concrete]
// CHECK:STDOUT:   %complete_type.b05: <witness> = complete_type_witness %DivWith.type.192 [concrete]
// CHECK:STDOUT:   %DivWith.facet.8ea: %DivWith.type.192 = facet_value %Int16, (%custom_witness.21db) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.59a: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%i16, %DivWith.facet.8ea) [concrete]
// CHECK:STDOUT:   %.73e: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.59a, %DivWith.facet.8ea [concrete]
// CHECK:STDOUT:   %complete_type.3b2: <witness> = complete_type_witness %ModWith.type.d10 [concrete]
// CHECK:STDOUT:   %ModWith.facet.561: %ModWith.type.d10 = facet_value %Int16, (%custom_witness.6dd) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.a13: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%i16, %ModWith.facet.561) [concrete]
// CHECK:STDOUT:   %.52d: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.a13, %ModWith.facet.561 [concrete]
// CHECK:STDOUT:   %complete_type.ac8: <witness> = complete_type_witness %AddWith.type.2d6 [concrete]
// CHECK:STDOUT:   %AddWith.facet.a60: %AddWith.type.2d6 = facet_value %Int16, (%custom_witness.513476.1) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.c4f: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.a60) [concrete]
// CHECK:STDOUT:   %.c4c: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.c4f, %AddWith.facet.a60 [concrete]
// CHECK:STDOUT:   %complete_type.601: <witness> = complete_type_witness %SubWith.type.372 [concrete]
// CHECK:STDOUT:   %SubWith.facet.940: %SubWith.type.372 = facet_value %Int16, (%custom_witness.32cef1.1) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.bbe: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.940) [concrete]
// CHECK:STDOUT:   %.461: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.bbe, %SubWith.facet.940 [concrete]
// CHECK:STDOUT:   %complete_type.19d: <witness> = complete_type_witness %MulWith.type.50a [concrete]
// CHECK:STDOUT:   %MulWith.facet.4f6: %MulWith.type.50a = facet_value %Int16, (%custom_witness.3a0675.1) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.d8b: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.4f6) [concrete]
// CHECK:STDOUT:   %.3c1: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.d8b, %MulWith.facet.4f6 [concrete]
// CHECK:STDOUT:   %complete_type.487: <witness> = complete_type_witness %DivWith.type.32f [concrete]
// CHECK:STDOUT:   %DivWith.facet.e0e: %DivWith.type.32f = facet_value %Int16, (%custom_witness.c32685.1) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.376: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.e0e) [concrete]
// CHECK:STDOUT:   %.a15: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.376, %DivWith.facet.e0e [concrete]
// CHECK:STDOUT:   %complete_type.d29: <witness> = complete_type_witness %ModWith.type.e82 [concrete]
// CHECK:STDOUT:   %ModWith.facet.8f2: %ModWith.type.e82 = facet_value %Int16, (%custom_witness.994c75.1) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.2b6: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.8f2) [concrete]
// CHECK:STDOUT:   %.c16: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.2b6, %ModWith.facet.8f2 [concrete]
// CHECK:STDOUT:   %AddWith.facet.f75: %AddWith.type.ac8 = facet_value %Int32, (%custom_witness.ea1) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.fd5: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int16, %AddWith.facet.f75) [concrete]
// CHECK:STDOUT:   %.ab1: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.fd5, %AddWith.facet.f75 [concrete]
// CHECK:STDOUT:   %SubWith.facet.dd0: %SubWith.type.3d4 = facet_value %Int32, (%custom_witness.576f) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.80c: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int16, %SubWith.facet.dd0) [concrete]
// CHECK:STDOUT:   %.0da: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.80c, %SubWith.facet.dd0 [concrete]
// CHECK:STDOUT:   %MulWith.facet.0f5: %MulWith.type.ea9 = facet_value %Int32, (%custom_witness.751) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.2fb: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int16, %MulWith.facet.0f5) [concrete]
// CHECK:STDOUT:   %.526: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.2fb, %MulWith.facet.0f5 [concrete]
// CHECK:STDOUT:   %DivWith.facet.937: %DivWith.type.93c = facet_value %Int32, (%custom_witness.9ad) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.82a: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int16, %DivWith.facet.937) [concrete]
// CHECK:STDOUT:   %.ab4: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.82a, %DivWith.facet.937 [concrete]
// CHECK:STDOUT:   %ModWith.facet.ba1: %ModWith.type.571 = facet_value %Int32, (%custom_witness.8a2) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.f28: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int16, %ModWith.facet.ba1) [concrete]
// CHECK:STDOUT:   %.f4a: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.f28, %ModWith.facet.ba1 [concrete]
// CHECK:STDOUT:   %AddWith.facet.cea: %AddWith.type.2d6 = facet_value %Int32, (%custom_witness.513476.2) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.442: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.cea) [concrete]
// CHECK:STDOUT:   %.e62: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.442, %AddWith.facet.cea [concrete]
// CHECK:STDOUT:   %SubWith.facet.0f3: %SubWith.type.372 = facet_value %Int32, (%custom_witness.32cef1.2) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.4e6: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.0f3) [concrete]
// CHECK:STDOUT:   %.bc5: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.4e6, %SubWith.facet.0f3 [concrete]
// CHECK:STDOUT:   %MulWith.facet.697: %MulWith.type.50a = facet_value %Int32, (%custom_witness.3a0675.2) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.045: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.697) [concrete]
// CHECK:STDOUT:   %.6ff: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.045, %MulWith.facet.697 [concrete]
// CHECK:STDOUT:   %DivWith.facet.709: %DivWith.type.32f = facet_value %Int32, (%custom_witness.c32685.2) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.b22: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.709) [concrete]
// CHECK:STDOUT:   %.b29: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.b22, %DivWith.facet.709 [concrete]
// CHECK:STDOUT:   %ModWith.facet.656: %ModWith.type.e82 = facet_value %Int32, (%custom_witness.994c75.2) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.eaab: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.656) [concrete]
// CHECK:STDOUT:   %.10d: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.eaab, %ModWith.facet.656 [concrete]
// CHECK:STDOUT:   %complete_type.99a: <witness> = complete_type_witness %AddWith.type.6b0 [concrete]
// CHECK:STDOUT:   %AddWith.facet.d7a: %AddWith.type.6b0 = facet_value %Int32, (%custom_witness.f2f) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.5ce: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int64, %AddWith.facet.d7a) [concrete]
// CHECK:STDOUT:   %.fd5: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.5ce, %AddWith.facet.d7a [concrete]
// CHECK:STDOUT:   %complete_type.e10: <witness> = complete_type_witness %SubWith.type.566 [concrete]
// CHECK:STDOUT:   %SubWith.facet.5f2: %SubWith.type.566 = facet_value %Int32, (%custom_witness.276) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.7ff: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int64, %SubWith.facet.5f2) [concrete]
// CHECK:STDOUT:   %.1fa: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.7ff, %SubWith.facet.5f2 [concrete]
// CHECK:STDOUT:   %complete_type.5e8: <witness> = complete_type_witness %MulWith.type.e63 [concrete]
// CHECK:STDOUT:   %MulWith.facet.991: %MulWith.type.e63 = facet_value %Int32, (%custom_witness.8e4) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.271: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int64, %MulWith.facet.991) [concrete]
// CHECK:STDOUT:   %.b2c: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.271, %MulWith.facet.991 [concrete]
// CHECK:STDOUT:   %complete_type.c6b: <witness> = complete_type_witness %DivWith.type.081 [concrete]
// CHECK:STDOUT:   %DivWith.facet.6fb: %DivWith.type.081 = facet_value %Int32, (%custom_witness.099) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.500: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int64, %DivWith.facet.6fb) [concrete]
// CHECK:STDOUT:   %.e45: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.500, %DivWith.facet.6fb [concrete]
// CHECK:STDOUT:   %complete_type.548: <witness> = complete_type_witness %ModWith.type.e32 [concrete]
// CHECK:STDOUT:   %ModWith.facet.f99: %ModWith.type.e32 = facet_value %Int32, (%custom_witness.129) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.ff5: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int64, %ModWith.facet.f99) [concrete]
// CHECK:STDOUT:   %.1f3: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.ff5, %ModWith.facet.f99 [concrete]
// CHECK:STDOUT:   %AddWith.facet.ed9: %AddWith.type.2d6 = facet_value %Int64, (%custom_witness.16b) [concrete]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type.72f: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%Int32, %AddWith.facet.ed9) [concrete]
// CHECK:STDOUT:   %.7fc: type = fn_type_with_self_type %AddWith.WithSelf.Op.type.72f, %AddWith.facet.ed9 [concrete]
// CHECK:STDOUT:   %SubWith.facet.add: %SubWith.type.372 = facet_value %Int64, (%custom_witness.21a) [concrete]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type.70e: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%Int32, %SubWith.facet.add) [concrete]
// CHECK:STDOUT:   %.d72: type = fn_type_with_self_type %SubWith.WithSelf.Op.type.70e, %SubWith.facet.add [concrete]
// CHECK:STDOUT:   %MulWith.facet.afa: %MulWith.type.50a = facet_value %Int64, (%custom_witness.798) [concrete]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type.ac6: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%Int32, %MulWith.facet.afa) [concrete]
// CHECK:STDOUT:   %.72c: type = fn_type_with_self_type %MulWith.WithSelf.Op.type.ac6, %MulWith.facet.afa [concrete]
// CHECK:STDOUT:   %DivWith.facet.bc9: %DivWith.type.32f = facet_value %Int64, (%custom_witness.37f) [concrete]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type.6ef: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%Int32, %DivWith.facet.bc9) [concrete]
// CHECK:STDOUT:   %.d88: type = fn_type_with_self_type %DivWith.WithSelf.Op.type.6ef, %DivWith.facet.bc9 [concrete]
// CHECK:STDOUT:   %ModWith.facet.2fa: %ModWith.type.e82 = facet_value %Int64, (%custom_witness.981) [concrete]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type.96d: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%Int32, %ModWith.facet.2fa) [concrete]
// CHECK:STDOUT:   %.42d: type = fn_type_with_self_type %ModWith.WithSelf.Op.type.96d, %ModWith.facet.2fa [concrete]
// CHECK:STDOUT:   %complete_type.1d7: <witness> = complete_type_witness %AddAssignWith.type.a9e [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.2fd: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%i16, %AddAssignWith.facet.71f) [concrete]
// CHECK:STDOUT:   %.e4c: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.2fd, %AddAssignWith.facet.71f [concrete]
// CHECK:STDOUT:   %complete_type.255: <witness> = complete_type_witness %SubAssignWith.type.758 [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.c8e: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%i16, %SubAssignWith.facet.ca1) [concrete]
// CHECK:STDOUT:   %.b8b: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.c8e, %SubAssignWith.facet.ca1 [concrete]
// CHECK:STDOUT:   %complete_type.9ba: <witness> = complete_type_witness %MulAssignWith.type.111 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.a6e: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%i16, %MulAssignWith.facet.7dd) [concrete]
// CHECK:STDOUT:   %.e9d: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.a6e, %MulAssignWith.facet.7dd [concrete]
// CHECK:STDOUT:   %complete_type.678: <witness> = complete_type_witness %DivAssignWith.type.f08 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.88c: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%i16, %DivAssignWith.facet.d06) [concrete]
// CHECK:STDOUT:   %.18a: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.88c, %DivAssignWith.facet.d06 [concrete]
// CHECK:STDOUT:   %complete_type.2a4: <witness> = complete_type_witness %ModAssignWith.type.170 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.25c: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%i16, %ModAssignWith.facet.a92) [concrete]
// CHECK:STDOUT:   %.fdb: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.25c, %ModAssignWith.facet.a92 [concrete]
// CHECK:STDOUT:   %complete_type.7ae: <witness> = complete_type_witness %AddAssignWith.type.ca9 [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.8ce: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Int32, %AddAssignWith.facet.be2) [concrete]
// CHECK:STDOUT:   %.824: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.8ce, %AddAssignWith.facet.be2 [concrete]
// CHECK:STDOUT:   %complete_type.cd6: <witness> = complete_type_witness %SubAssignWith.type.056 [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.2ab: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Int32, %SubAssignWith.facet.7ff) [concrete]
// CHECK:STDOUT:   %.0e1: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.2ab, %SubAssignWith.facet.7ff [concrete]
// CHECK:STDOUT:   %complete_type.295: <witness> = complete_type_witness %MulAssignWith.type.011 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.dc7: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Int32, %MulAssignWith.facet.63f) [concrete]
// CHECK:STDOUT:   %.fa9: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.dc7, %MulAssignWith.facet.63f [concrete]
// CHECK:STDOUT:   %complete_type.721: <witness> = complete_type_witness %DivAssignWith.type.296 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.97b: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Int32, %DivAssignWith.facet.650) [concrete]
// CHECK:STDOUT:   %.bb6: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.97b, %DivAssignWith.facet.650 [concrete]
// CHECK:STDOUT:   %complete_type.b6a: <witness> = complete_type_witness %ModAssignWith.type.c48 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.adb: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Int32, %ModAssignWith.facet.741) [concrete]
// CHECK:STDOUT:   %.917: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.adb, %ModAssignWith.facet.741 [concrete]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type.da1: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%Int32, %AddAssignWith.facet.b80) [concrete]
// CHECK:STDOUT:   %.74b: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type.da1, %AddAssignWith.facet.b80 [concrete]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type.c6c: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%Int32, %SubAssignWith.facet.fc6) [concrete]
// CHECK:STDOUT:   %.7ca: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type.c6c, %SubAssignWith.facet.fc6 [concrete]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type.441: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%Int32, %MulAssignWith.facet.516) [concrete]
// CHECK:STDOUT:   %.0ba: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type.441, %MulAssignWith.facet.516 [concrete]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type.10c: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%Int32, %DivAssignWith.facet.830) [concrete]
// CHECK:STDOUT:   %.5d1: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type.10c, %DivAssignWith.facet.830 [concrete]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type.253: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%Int32, %ModAssignWith.facet.ef6) [concrete]
// CHECK:STDOUT:   %.645: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type.253, %ModAssignWith.facet.ef6 [concrete]
// CHECK:STDOUT:   %Inc.WithSelf.Op.type.b8e: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%Inc.facet.296) [concrete]
// CHECK:STDOUT:   %.5ca: type = fn_type_with_self_type %Inc.WithSelf.Op.type.b8e, %Inc.facet.296 [concrete]
// CHECK:STDOUT:   %Dec.WithSelf.Op.type.23f: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%Dec.facet.58f) [concrete]
// CHECK:STDOUT:   %.3ae: type = fn_type_with_self_type %Dec.WithSelf.Op.type.23f, %Dec.facet.58f [concrete]
// CHECK:STDOUT:   %Negate.facet.e9c: %Negate.type = facet_value %Int16, (%custom_witness.100) [concrete]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.794: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.e9c) [concrete]
// CHECK:STDOUT:   %.c0ba: type = fn_type_with_self_type %Negate.WithSelf.Op.type.794, %Negate.facet.e9c [concrete]
// CHECK:STDOUT:   %Negate.facet.fc4: %Negate.type = facet_value %Int32, (%custom_witness.a85) [concrete]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type.b39: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.fc4) [concrete]
// CHECK:STDOUT:   %.b15: type = fn_type_with_self_type %Negate.WithSelf.Op.type.b39, %Negate.facet.fc4 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.aae: @AddWith.WithSelf.%AddWith.assoc_type (%AddWith.assoc_type.1d5) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddWith.WithSelf.%assoc1 (constants.%assoc1.c2e)]
// CHECK:STDOUT:   %Core.Op.de3: @AddWith.WithSelf.%AddWith.WithSelf.Op.type (%AddWith.WithSelf.Op.type.bc6) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @AddWith.WithSelf.%AddWith.WithSelf.Op (constants.%AddWith.WithSelf.Op.de3)]
// CHECK:STDOUT:   %Core.import_ref.2f1: @SubWith.WithSelf.%SubWith.assoc_type (%SubWith.assoc_type.300) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubWith.WithSelf.%assoc1 (constants.%assoc1.f6a)]
// CHECK:STDOUT:   %Core.Op.c08: @SubWith.WithSelf.%SubWith.WithSelf.Op.type (%SubWith.WithSelf.Op.type.b2c) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @SubWith.WithSelf.%SubWith.WithSelf.Op (constants.%SubWith.WithSelf.Op.114)]
// CHECK:STDOUT:   %Core.import_ref.c90: @MulWith.WithSelf.%MulWith.assoc_type (%MulWith.assoc_type.c81) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulWith.WithSelf.%assoc1 (constants.%assoc1.7de)]
// CHECK:STDOUT:   %Core.Op.9cc: @MulWith.WithSelf.%MulWith.WithSelf.Op.type (%MulWith.WithSelf.Op.type.a35) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @MulWith.WithSelf.%MulWith.WithSelf.Op (constants.%MulWith.WithSelf.Op.94b)]
// CHECK:STDOUT:   %Core.import_ref.c13: @DivWith.WithSelf.%DivWith.assoc_type (%DivWith.assoc_type.e7d) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivWith.WithSelf.%assoc1 (constants.%assoc1.8d1)]
// CHECK:STDOUT:   %Core.Op.491: @DivWith.WithSelf.%DivWith.WithSelf.Op.type (%DivWith.WithSelf.Op.type.03f) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @DivWith.WithSelf.%DivWith.WithSelf.Op (constants.%DivWith.WithSelf.Op.2a7)]
// CHECK:STDOUT:   %Core.import_ref.071: @ModWith.WithSelf.%ModWith.assoc_type (%ModWith.assoc_type.1f1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModWith.WithSelf.%assoc1 (constants.%assoc1.f23)]
// CHECK:STDOUT:   %Core.Op.4c9: @ModWith.WithSelf.%ModWith.WithSelf.Op.type (%ModWith.WithSelf.Op.type.4f4) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @ModWith.WithSelf.%ModWith.WithSelf.Op (constants.%ModWith.WithSelf.Op.86b)]
// CHECK:STDOUT:   %Core.import_ref.884: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.932) = import_ref Core//prelude/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.8cf)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.905 = impl_witness_table (%Core.import_ref.884), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %Core.import_ref.d2d: @AddAssignWith.WithSelf.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @AddAssignWith.WithSelf.%assoc0 (constants.%assoc0.f27e1e.1)]
// CHECK:STDOUT:   %Core.Op.ed9: @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op.type (%AddAssignWith.WithSelf.Op.type.894f16.1) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @AddAssignWith.WithSelf.%AddAssignWith.WithSelf.Op (constants.%AddAssignWith.WithSelf.Op.325321.1)]
// CHECK:STDOUT:   %Core.import_ref.965: @SubAssignWith.WithSelf.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @SubAssignWith.WithSelf.%assoc0 (constants.%assoc0.d1291d.1)]
// CHECK:STDOUT:   %Core.Op.d7d2: @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op.type (%SubAssignWith.WithSelf.Op.type.4fb025.1) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @SubAssignWith.WithSelf.%SubAssignWith.WithSelf.Op (constants.%SubAssignWith.WithSelf.Op.eb4441.1)]
// CHECK:STDOUT:   %Core.import_ref.b0a: @MulAssignWith.WithSelf.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @MulAssignWith.WithSelf.%assoc0 (constants.%assoc0.1b9aa4.1)]
// CHECK:STDOUT:   %Core.Op.d7db: @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op.type (%MulAssignWith.WithSelf.Op.type.573fd1.1) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @MulAssignWith.WithSelf.%MulAssignWith.WithSelf.Op (constants.%MulAssignWith.WithSelf.Op.1a9224.1)]
// CHECK:STDOUT:   %Core.import_ref.3040: @DivAssignWith.WithSelf.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @DivAssignWith.WithSelf.%assoc0 (constants.%assoc0.3c2ad1.1)]
// CHECK:STDOUT:   %Core.Op.aa1: @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op.type (%DivAssignWith.WithSelf.Op.type.8370bd.1) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @DivAssignWith.WithSelf.%DivAssignWith.WithSelf.Op (constants.%DivAssignWith.WithSelf.Op.8758fe.1)]
// CHECK:STDOUT:   %Core.import_ref.bf1: @ModAssignWith.WithSelf.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.1) = import_ref Core//prelude/operators/arithmetic, loc{{\d+_\d+}}, loaded [symbolic = @ModAssignWith.WithSelf.%assoc0 (constants.%assoc0.886fec.1)]
// CHECK:STDOUT:   %Core.Op.cf0: @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op.type (%ModAssignWith.WithSelf.Op.type.ea9002.1) = import_ref Core//prelude/operators/arithmetic, Op, loaded [symbolic = @ModAssignWith.WithSelf.%ModAssignWith.WithSelf.Op (constants.%ModAssignWith.WithSelf.Op.cb39fd.1)]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AddWith.loc124(%Result.loc121_9.2: %Destroy.type, %U.loc122_4.2: %Destroy.type, %T.loc123_4.2: @AddWith.loc124.%facet_type.loc123_37 (%facet_type.6f5)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc126: <witness> = require_complete_type %AddWith.type.loc123_35.1 [symbolic = %require_complete.loc126 (constants.%require_complete.6dd)]
// CHECK:STDOUT:   %AddWith.assoc_type: type = assoc_entity_type @AddWith.1, @AddWith.1(%U.as_type.loc123_35.1) [symbolic = %AddWith.assoc_type (constants.%AddWith.assoc_type.3a2)]
// CHECK:STDOUT:   %assoc1: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.3a2) = assoc_entity element1, imports.%Core.Op.de3 [symbolic = %assoc1 (constants.%assoc1.7aa)]
// CHECK:STDOUT:   %AddWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc123_4.1, @AddWith.1, @AddWith.1(%U.as_type.loc123_35.1) [symbolic = %AddWith.lookup_impl_witness (constants.%AddWith.lookup_impl_witness.b05)]
// CHECK:STDOUT:   %AddWith.facet: @AddWith.loc124.%AddWith.type.loc123_35.1 (%AddWith.type.11f) = facet_value %T.as_type.loc124_29.1, (%AddWith.lookup_impl_witness) [symbolic = %AddWith.facet (constants.%AddWith.facet.d65)]
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type: type = fn_type @AddWith.WithSelf.Op, @AddWith.WithSelf(%U.as_type.loc123_35.1, %AddWith.facet) [symbolic = %AddWith.WithSelf.Op.type (constants.%AddWith.WithSelf.Op.type.be4)]
// CHECK:STDOUT:   %.loc126_5.4: type = fn_type_with_self_type %AddWith.WithSelf.Op.type, %AddWith.facet [symbolic = %.loc126_5.4 (constants.%.da2)]
// CHECK:STDOUT:   %impl.elem1.loc126_5.2: @AddWith.loc124.%.loc126_5.4 (%.da2) = impl_witness_access %AddWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc126_5.2 (constants.%impl.elem1.3da)]
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2: <specific function> = specific_impl_function %impl.elem1.loc126_5.2, @AddWith.WithSelf.Op(%U.as_type.loc123_35.1, %AddWith.facet) [symbolic = %specific_impl_fn.loc126_5.2 (constants.%specific_impl_fn.3f0)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type), %x.param: @AddWith.loc124.%T.as_type.loc124_29.1 (%T.as_type.5cc), %y.param: @AddWith.loc124.%U.as_type.loc123_35.1 (%U.as_type.f26)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @AddWith.loc124.%T.as_type.loc124_29.1 (%T.as_type.5cc) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @AddWith.loc124.%U.as_type.loc123_35.1 (%U.as_type.f26) = name_ref y, %y
// CHECK:STDOUT:     %AddWith.type.loc126: type = facet_type <@AddWith.1, @AddWith.1(constants.%U.as_type.f26)> [symbolic = %AddWith.type.loc123_35.1 (constants.%AddWith.type.11f)]
// CHECK:STDOUT:     %.loc126_5.1: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.3a2) = specific_constant imports.%Core.import_ref.aae, @AddWith.WithSelf(constants.%U.as_type.f26, constants.%Self.8c5) [symbolic = %assoc1 (constants.%assoc1.7aa)]
// CHECK:STDOUT:     %Op.ref: @AddWith.loc124.%AddWith.assoc_type (%AddWith.assoc_type.3a2) = name_ref Op, %.loc126_5.1 [symbolic = %assoc1 (constants.%assoc1.7aa)]
// CHECK:STDOUT:     %impl.elem1.loc126_5.1: @AddWith.loc124.%.loc126_5.4 (%.da2) = impl_witness_access constants.%AddWith.lookup_impl_witness.b05, element1 [symbolic = %impl.elem1.loc126_5.2 (constants.%impl.elem1.3da)]
// CHECK:STDOUT:     %bound_method.loc126_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc126_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc126_5.1: <specific function> = specific_impl_function %impl.elem1.loc126_5.1, @AddWith.WithSelf.Op(constants.%U.as_type.f26, constants.%AddWith.facet.d65) [symbolic = %specific_impl_fn.loc126_5.2 (constants.%specific_impl_fn.3f0)]
// CHECK:STDOUT:     %bound_method.loc126_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc126_5.1
// CHECK:STDOUT:     %.loc126_5.2: ref @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %AddWith.WithSelf.Op.call: init @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) to %.loc126_5.2 = call %bound_method.loc126_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc126_5.3: ref @AddWith.loc124.%Result.as_type.loc123_37 (%Result.as_type) = temporary %.loc126_5.2, %AddWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @SubWith.loc135(%Result.loc132_9.2: %Destroy.type, %U.loc133_4.2: %Destroy.type, %T.loc134_4.2: @SubWith.loc135.%facet_type.loc134_37 (%facet_type.f77)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc137: <witness> = require_complete_type %SubWith.type.loc134_35.1 [symbolic = %require_complete.loc137 (constants.%require_complete.87a)]
// CHECK:STDOUT:   %SubWith.assoc_type: type = assoc_entity_type @SubWith.1, @SubWith.1(%U.as_type.loc134_35.1) [symbolic = %SubWith.assoc_type (constants.%SubWith.assoc_type.ce6)]
// CHECK:STDOUT:   %assoc1: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.ce6) = assoc_entity element1, imports.%Core.Op.c08 [symbolic = %assoc1 (constants.%assoc1.e6d)]
// CHECK:STDOUT:   %SubWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc134_4.1, @SubWith.1, @SubWith.1(%U.as_type.loc134_35.1) [symbolic = %SubWith.lookup_impl_witness (constants.%SubWith.lookup_impl_witness.f64)]
// CHECK:STDOUT:   %SubWith.facet: @SubWith.loc135.%SubWith.type.loc134_35.1 (%SubWith.type.c6b) = facet_value %T.as_type.loc135_29.1, (%SubWith.lookup_impl_witness) [symbolic = %SubWith.facet (constants.%SubWith.facet.7a2)]
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type: type = fn_type @SubWith.WithSelf.Op, @SubWith.WithSelf(%U.as_type.loc134_35.1, %SubWith.facet) [symbolic = %SubWith.WithSelf.Op.type (constants.%SubWith.WithSelf.Op.type.21f)]
// CHECK:STDOUT:   %.loc137_5.4: type = fn_type_with_self_type %SubWith.WithSelf.Op.type, %SubWith.facet [symbolic = %.loc137_5.4 (constants.%.864)]
// CHECK:STDOUT:   %impl.elem1.loc137_5.2: @SubWith.loc135.%.loc137_5.4 (%.864) = impl_witness_access %SubWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc137_5.2 (constants.%impl.elem1.3ab)]
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2: <specific function> = specific_impl_function %impl.elem1.loc137_5.2, @SubWith.WithSelf.Op(%U.as_type.loc134_35.1, %SubWith.facet) [symbolic = %specific_impl_fn.loc137_5.2 (constants.%specific_impl_fn.d0c)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type), %x.param: @SubWith.loc135.%T.as_type.loc135_29.1 (%T.as_type.367), %y.param: @SubWith.loc135.%U.as_type.loc134_35.1 (%U.as_type.f26)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @SubWith.loc135.%T.as_type.loc135_29.1 (%T.as_type.367) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @SubWith.loc135.%U.as_type.loc134_35.1 (%U.as_type.f26) = name_ref y, %y
// CHECK:STDOUT:     %SubWith.type.loc137: type = facet_type <@SubWith.1, @SubWith.1(constants.%U.as_type.f26)> [symbolic = %SubWith.type.loc134_35.1 (constants.%SubWith.type.c6b)]
// CHECK:STDOUT:     %.loc137_5.1: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.ce6) = specific_constant imports.%Core.import_ref.2f1, @SubWith.WithSelf(constants.%U.as_type.f26, constants.%Self.166) [symbolic = %assoc1 (constants.%assoc1.e6d)]
// CHECK:STDOUT:     %Op.ref: @SubWith.loc135.%SubWith.assoc_type (%SubWith.assoc_type.ce6) = name_ref Op, %.loc137_5.1 [symbolic = %assoc1 (constants.%assoc1.e6d)]
// CHECK:STDOUT:     %impl.elem1.loc137_5.1: @SubWith.loc135.%.loc137_5.4 (%.864) = impl_witness_access constants.%SubWith.lookup_impl_witness.f64, element1 [symbolic = %impl.elem1.loc137_5.2 (constants.%impl.elem1.3ab)]
// CHECK:STDOUT:     %bound_method.loc137_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc137_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc137_5.1: <specific function> = specific_impl_function %impl.elem1.loc137_5.1, @SubWith.WithSelf.Op(constants.%U.as_type.f26, constants.%SubWith.facet.7a2) [symbolic = %specific_impl_fn.loc137_5.2 (constants.%specific_impl_fn.d0c)]
// CHECK:STDOUT:     %bound_method.loc137_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc137_5.1
// CHECK:STDOUT:     %.loc137_5.2: ref @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %SubWith.WithSelf.Op.call: init @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) to %.loc137_5.2 = call %bound_method.loc137_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc137_5.3: ref @SubWith.loc135.%Result.as_type.loc134_37 (%Result.as_type) = temporary %.loc137_5.2, %SubWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @MulWith.loc146(%Result.loc143_9.2: %Destroy.type, %U.loc144_4.2: %Destroy.type, %T.loc145_4.2: @MulWith.loc146.%facet_type.loc145_37 (%facet_type.6b9)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc148: <witness> = require_complete_type %MulWith.type.loc145_35.1 [symbolic = %require_complete.loc148 (constants.%require_complete.6ab)]
// CHECK:STDOUT:   %MulWith.assoc_type: type = assoc_entity_type @MulWith.1, @MulWith.1(%U.as_type.loc145_35.1) [symbolic = %MulWith.assoc_type (constants.%MulWith.assoc_type.c8d)]
// CHECK:STDOUT:   %assoc1: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.c8d) = assoc_entity element1, imports.%Core.Op.9cc [symbolic = %assoc1 (constants.%assoc1.d24)]
// CHECK:STDOUT:   %MulWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc145_4.1, @MulWith.1, @MulWith.1(%U.as_type.loc145_35.1) [symbolic = %MulWith.lookup_impl_witness (constants.%MulWith.lookup_impl_witness.91f)]
// CHECK:STDOUT:   %MulWith.facet: @MulWith.loc146.%MulWith.type.loc145_35.1 (%MulWith.type.bf1) = facet_value %T.as_type.loc146_29.1, (%MulWith.lookup_impl_witness) [symbolic = %MulWith.facet (constants.%MulWith.facet.96a)]
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type: type = fn_type @MulWith.WithSelf.Op, @MulWith.WithSelf(%U.as_type.loc145_35.1, %MulWith.facet) [symbolic = %MulWith.WithSelf.Op.type (constants.%MulWith.WithSelf.Op.type.4c3)]
// CHECK:STDOUT:   %.loc148_5.4: type = fn_type_with_self_type %MulWith.WithSelf.Op.type, %MulWith.facet [symbolic = %.loc148_5.4 (constants.%.1e5)]
// CHECK:STDOUT:   %impl.elem1.loc148_5.2: @MulWith.loc146.%.loc148_5.4 (%.1e5) = impl_witness_access %MulWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc148_5.2 (constants.%impl.elem1.130)]
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2: <specific function> = specific_impl_function %impl.elem1.loc148_5.2, @MulWith.WithSelf.Op(%U.as_type.loc145_35.1, %MulWith.facet) [symbolic = %specific_impl_fn.loc148_5.2 (constants.%specific_impl_fn.4fb)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type), %x.param: @MulWith.loc146.%T.as_type.loc146_29.1 (%T.as_type.961), %y.param: @MulWith.loc146.%U.as_type.loc145_35.1 (%U.as_type.f26)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @MulWith.loc146.%T.as_type.loc146_29.1 (%T.as_type.961) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @MulWith.loc146.%U.as_type.loc145_35.1 (%U.as_type.f26) = name_ref y, %y
// CHECK:STDOUT:     %MulWith.type.loc148: type = facet_type <@MulWith.1, @MulWith.1(constants.%U.as_type.f26)> [symbolic = %MulWith.type.loc145_35.1 (constants.%MulWith.type.bf1)]
// CHECK:STDOUT:     %.loc148_5.1: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.c8d) = specific_constant imports.%Core.import_ref.c90, @MulWith.WithSelf(constants.%U.as_type.f26, constants.%Self.ca7) [symbolic = %assoc1 (constants.%assoc1.d24)]
// CHECK:STDOUT:     %Op.ref: @MulWith.loc146.%MulWith.assoc_type (%MulWith.assoc_type.c8d) = name_ref Op, %.loc148_5.1 [symbolic = %assoc1 (constants.%assoc1.d24)]
// CHECK:STDOUT:     %impl.elem1.loc148_5.1: @MulWith.loc146.%.loc148_5.4 (%.1e5) = impl_witness_access constants.%MulWith.lookup_impl_witness.91f, element1 [symbolic = %impl.elem1.loc148_5.2 (constants.%impl.elem1.130)]
// CHECK:STDOUT:     %bound_method.loc148_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc148_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc148_5.1: <specific function> = specific_impl_function %impl.elem1.loc148_5.1, @MulWith.WithSelf.Op(constants.%U.as_type.f26, constants.%MulWith.facet.96a) [symbolic = %specific_impl_fn.loc148_5.2 (constants.%specific_impl_fn.4fb)]
// CHECK:STDOUT:     %bound_method.loc148_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc148_5.1
// CHECK:STDOUT:     %.loc148_5.2: ref @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %MulWith.WithSelf.Op.call: init @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) to %.loc148_5.2 = call %bound_method.loc148_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc148_5.3: ref @MulWith.loc146.%Result.as_type.loc145_37 (%Result.as_type) = temporary %.loc148_5.2, %MulWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DivWith.loc157(%Result.loc154_9.2: %Destroy.type, %U.loc155_4.2: %Destroy.type, %T.loc156_4.2: @DivWith.loc157.%facet_type.loc156_37 (%facet_type.9ef)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc159: <witness> = require_complete_type %DivWith.type.loc156_35.1 [symbolic = %require_complete.loc159 (constants.%require_complete.a06)]
// CHECK:STDOUT:   %DivWith.assoc_type: type = assoc_entity_type @DivWith.1, @DivWith.1(%U.as_type.loc156_35.1) [symbolic = %DivWith.assoc_type (constants.%DivWith.assoc_type.b74)]
// CHECK:STDOUT:   %assoc1: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.b74) = assoc_entity element1, imports.%Core.Op.491 [symbolic = %assoc1 (constants.%assoc1.fe4)]
// CHECK:STDOUT:   %DivWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc156_4.1, @DivWith.1, @DivWith.1(%U.as_type.loc156_35.1) [symbolic = %DivWith.lookup_impl_witness (constants.%DivWith.lookup_impl_witness.bbb)]
// CHECK:STDOUT:   %DivWith.facet: @DivWith.loc157.%DivWith.type.loc156_35.1 (%DivWith.type.5bb) = facet_value %T.as_type.loc157_29.1, (%DivWith.lookup_impl_witness) [symbolic = %DivWith.facet (constants.%DivWith.facet.e03)]
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type: type = fn_type @DivWith.WithSelf.Op, @DivWith.WithSelf(%U.as_type.loc156_35.1, %DivWith.facet) [symbolic = %DivWith.WithSelf.Op.type (constants.%DivWith.WithSelf.Op.type.122)]
// CHECK:STDOUT:   %.loc159_5.4: type = fn_type_with_self_type %DivWith.WithSelf.Op.type, %DivWith.facet [symbolic = %.loc159_5.4 (constants.%.168)]
// CHECK:STDOUT:   %impl.elem1.loc159_5.2: @DivWith.loc157.%.loc159_5.4 (%.168) = impl_witness_access %DivWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc159_5.2 (constants.%impl.elem1.65f)]
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2: <specific function> = specific_impl_function %impl.elem1.loc159_5.2, @DivWith.WithSelf.Op(%U.as_type.loc156_35.1, %DivWith.facet) [symbolic = %specific_impl_fn.loc159_5.2 (constants.%specific_impl_fn.fba)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type), %x.param: @DivWith.loc157.%T.as_type.loc157_29.1 (%T.as_type.aae), %y.param: @DivWith.loc157.%U.as_type.loc156_35.1 (%U.as_type.f26)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @DivWith.loc157.%T.as_type.loc157_29.1 (%T.as_type.aae) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @DivWith.loc157.%U.as_type.loc156_35.1 (%U.as_type.f26) = name_ref y, %y
// CHECK:STDOUT:     %DivWith.type.loc159: type = facet_type <@DivWith.1, @DivWith.1(constants.%U.as_type.f26)> [symbolic = %DivWith.type.loc156_35.1 (constants.%DivWith.type.5bb)]
// CHECK:STDOUT:     %.loc159_5.1: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.b74) = specific_constant imports.%Core.import_ref.c13, @DivWith.WithSelf(constants.%U.as_type.f26, constants.%Self.c91) [symbolic = %assoc1 (constants.%assoc1.fe4)]
// CHECK:STDOUT:     %Op.ref: @DivWith.loc157.%DivWith.assoc_type (%DivWith.assoc_type.b74) = name_ref Op, %.loc159_5.1 [symbolic = %assoc1 (constants.%assoc1.fe4)]
// CHECK:STDOUT:     %impl.elem1.loc159_5.1: @DivWith.loc157.%.loc159_5.4 (%.168) = impl_witness_access constants.%DivWith.lookup_impl_witness.bbb, element1 [symbolic = %impl.elem1.loc159_5.2 (constants.%impl.elem1.65f)]
// CHECK:STDOUT:     %bound_method.loc159_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc159_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc159_5.1: <specific function> = specific_impl_function %impl.elem1.loc159_5.1, @DivWith.WithSelf.Op(constants.%U.as_type.f26, constants.%DivWith.facet.e03) [symbolic = %specific_impl_fn.loc159_5.2 (constants.%specific_impl_fn.fba)]
// CHECK:STDOUT:     %bound_method.loc159_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc159_5.1
// CHECK:STDOUT:     %.loc159_5.2: ref @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %DivWith.WithSelf.Op.call: init @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) to %.loc159_5.2 = call %bound_method.loc159_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc159_5.3: ref @DivWith.loc157.%Result.as_type.loc156_37 (%Result.as_type) = temporary %.loc159_5.2, %DivWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @ModWith.loc168(%Result.loc165_9.2: %Destroy.type, %U.loc166_4.2: %Destroy.type, %T.loc167_4.2: @ModWith.loc168.%facet_type.loc167_37 (%facet_type.6d7)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc170: <witness> = require_complete_type %ModWith.type.loc167_35.1 [symbolic = %require_complete.loc170 (constants.%require_complete.f86)]
// CHECK:STDOUT:   %ModWith.assoc_type: type = assoc_entity_type @ModWith.1, @ModWith.1(%U.as_type.loc167_35.1) [symbolic = %ModWith.assoc_type (constants.%ModWith.assoc_type.ec7)]
// CHECK:STDOUT:   %assoc1: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.ec7) = assoc_entity element1, imports.%Core.Op.4c9 [symbolic = %assoc1 (constants.%assoc1.f7f)]
// CHECK:STDOUT:   %ModWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc167_4.1, @ModWith.1, @ModWith.1(%U.as_type.loc167_35.1) [symbolic = %ModWith.lookup_impl_witness (constants.%ModWith.lookup_impl_witness.bf6)]
// CHECK:STDOUT:   %ModWith.facet: @ModWith.loc168.%ModWith.type.loc167_35.1 (%ModWith.type.f2c) = facet_value %T.as_type.loc168_29.1, (%ModWith.lookup_impl_witness) [symbolic = %ModWith.facet (constants.%ModWith.facet.2b8)]
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type: type = fn_type @ModWith.WithSelf.Op, @ModWith.WithSelf(%U.as_type.loc167_35.1, %ModWith.facet) [symbolic = %ModWith.WithSelf.Op.type (constants.%ModWith.WithSelf.Op.type.24a)]
// CHECK:STDOUT:   %.loc170_5.4: type = fn_type_with_self_type %ModWith.WithSelf.Op.type, %ModWith.facet [symbolic = %.loc170_5.4 (constants.%.c11)]
// CHECK:STDOUT:   %impl.elem1.loc170_5.2: @ModWith.loc168.%.loc170_5.4 (%.c11) = impl_witness_access %ModWith.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc170_5.2 (constants.%impl.elem1.2c0)]
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2: <specific function> = specific_impl_function %impl.elem1.loc170_5.2, @ModWith.WithSelf.Op(%U.as_type.loc167_35.1, %ModWith.facet) [symbolic = %specific_impl_fn.loc170_5.2 (constants.%specific_impl_fn.d3a)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%result.param: @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type), %x.param: @ModWith.loc168.%T.as_type.loc168_29.1 (%T.as_type.d22), %y.param: @ModWith.loc168.%U.as_type.loc167_35.1 (%U.as_type.f26)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @ModWith.loc168.%T.as_type.loc168_29.1 (%T.as_type.d22) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @ModWith.loc168.%U.as_type.loc167_35.1 (%U.as_type.f26) = name_ref y, %y
// CHECK:STDOUT:     %ModWith.type.loc170: type = facet_type <@ModWith.1, @ModWith.1(constants.%U.as_type.f26)> [symbolic = %ModWith.type.loc167_35.1 (constants.%ModWith.type.f2c)]
// CHECK:STDOUT:     %.loc170_5.1: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.ec7) = specific_constant imports.%Core.import_ref.071, @ModWith.WithSelf(constants.%U.as_type.f26, constants.%Self.fad) [symbolic = %assoc1 (constants.%assoc1.f7f)]
// CHECK:STDOUT:     %Op.ref: @ModWith.loc168.%ModWith.assoc_type (%ModWith.assoc_type.ec7) = name_ref Op, %.loc170_5.1 [symbolic = %assoc1 (constants.%assoc1.f7f)]
// CHECK:STDOUT:     %impl.elem1.loc170_5.1: @ModWith.loc168.%.loc170_5.4 (%.c11) = impl_witness_access constants.%ModWith.lookup_impl_witness.bf6, element1 [symbolic = %impl.elem1.loc170_5.2 (constants.%impl.elem1.2c0)]
// CHECK:STDOUT:     %bound_method.loc170_5.1: <bound method> = bound_method %x.ref, %impl.elem1.loc170_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc170_5.1: <specific function> = specific_impl_function %impl.elem1.loc170_5.1, @ModWith.WithSelf.Op(constants.%U.as_type.f26, constants.%ModWith.facet.2b8) [symbolic = %specific_impl_fn.loc170_5.2 (constants.%specific_impl_fn.d3a)]
// CHECK:STDOUT:     %bound_method.loc170_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc170_5.1
// CHECK:STDOUT:     %.loc170_5.2: ref @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %ModWith.WithSelf.Op.call: init @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) to %.loc170_5.2 = call %bound_method.loc170_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     %.loc170_5.3: ref @ModWith.loc168.%Result.as_type.loc167_37 (%Result.as_type) = temporary %.loc170_5.2, %ModWith.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @AddAssignWith.loc225(%U.loc225_19.2: type, %T.loc225_28.2: @AddAssignWith.loc225.%AddAssignWith.type.loc225_50.1 (%AddAssignWith.type.1c07a7.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc227: <witness> = require_complete_type %AddAssignWith.type.loc225_50.1 [symbolic = %require_complete.loc227 (constants.%require_complete.e4d)]
// CHECK:STDOUT:   %AddAssignWith.assoc_type: type = assoc_entity_type @AddAssignWith.1, @AddAssignWith.1(%U.loc225_19.1) [symbolic = %AddAssignWith.assoc_type (constants.%AddAssignWith.assoc_type.08473b.2)]
// CHECK:STDOUT:   %assoc0: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = assoc_entity element0, imports.%Core.Op.ed9 [symbolic = %assoc0 (constants.%assoc0.f27e1e.2)]
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type: type = fn_type @AddAssignWith.WithSelf.Op, @AddAssignWith.WithSelf(%U.loc225_19.1, %T.loc225_28.1) [symbolic = %AddAssignWith.WithSelf.Op.type (constants.%AddAssignWith.WithSelf.Op.type.894f16.3)]
// CHECK:STDOUT:   %.loc227_5.2: type = fn_type_with_self_type %AddAssignWith.WithSelf.Op.type, %T.loc225_28.1 [symbolic = %.loc227_5.2 (constants.%.6a9)]
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc225_28.1, @AddAssignWith.1, @AddAssignWith.1(%U.loc225_19.1) [symbolic = %AddAssignWith.lookup_impl_witness (constants.%AddAssignWith.lookup_impl_witness.add)]
// CHECK:STDOUT:   %impl.elem0.loc227_5.2: @AddAssignWith.loc225.%.loc227_5.2 (%.6a9) = impl_witness_access %AddAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc227_5.2 (constants.%impl.elem0.7af)]
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2: <specific function> = specific_impl_function %impl.elem0.loc227_5.2, @AddAssignWith.WithSelf.Op(%U.loc225_19.1, %T.loc225_28.1) [symbolic = %specific_impl_fn.loc227_5.2 (constants.%specific_impl_fn.9a8)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @AddAssignWith.loc225.%T.as_type.loc225_60.1 (%T.as_type.6b5), %y.param: @AddAssignWith.loc225.%U.loc225_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @AddAssignWith.loc225.%T.as_type.loc225_60.1 (%T.as_type.6b5) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @AddAssignWith.loc225.%U.loc225_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %AddAssignWith.type.loc227: type = facet_type <@AddAssignWith.1, @AddAssignWith.1(constants.%U.67d)> [symbolic = %AddAssignWith.type.loc225_50.1 (constants.%AddAssignWith.type.1c07a7.2)]
// CHECK:STDOUT:     %.loc227_5.1: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = specific_constant imports.%Core.import_ref.d2d, @AddAssignWith.WithSelf(constants.%U.67d, constants.%Self.4a1571.1) [symbolic = %assoc0 (constants.%assoc0.f27e1e.2)]
// CHECK:STDOUT:     %Op.ref: @AddAssignWith.loc225.%AddAssignWith.assoc_type (%AddAssignWith.assoc_type.08473b.2) = name_ref Op, %.loc227_5.1 [symbolic = %assoc0 (constants.%assoc0.f27e1e.2)]
// CHECK:STDOUT:     %impl.elem0.loc227_5.1: @AddAssignWith.loc225.%.loc227_5.2 (%.6a9) = impl_witness_access constants.%AddAssignWith.lookup_impl_witness.add, element0 [symbolic = %impl.elem0.loc227_5.2 (constants.%impl.elem0.7af)]
// CHECK:STDOUT:     %bound_method.loc227_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc227_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc227_5.1: <specific function> = specific_impl_function %impl.elem0.loc227_5.1, @AddAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.4a1) [symbolic = %specific_impl_fn.loc227_5.2 (constants.%specific_impl_fn.9a8)]
// CHECK:STDOUT:     %bound_method.loc227_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc227_5.1
// CHECK:STDOUT:     %AddAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc227_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @SubAssignWith.loc231(%U.loc231_19.2: type, %T.loc231_28.2: @SubAssignWith.loc231.%SubAssignWith.type.loc231_50.1 (%SubAssignWith.type.2dbe8f.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc233: <witness> = require_complete_type %SubAssignWith.type.loc231_50.1 [symbolic = %require_complete.loc233 (constants.%require_complete.d1f)]
// CHECK:STDOUT:   %SubAssignWith.assoc_type: type = assoc_entity_type @SubAssignWith.1, @SubAssignWith.1(%U.loc231_19.1) [symbolic = %SubAssignWith.assoc_type (constants.%SubAssignWith.assoc_type.8211d1.2)]
// CHECK:STDOUT:   %assoc0: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = assoc_entity element0, imports.%Core.Op.d7d2 [symbolic = %assoc0 (constants.%assoc0.d1291d.2)]
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type: type = fn_type @SubAssignWith.WithSelf.Op, @SubAssignWith.WithSelf(%U.loc231_19.1, %T.loc231_28.1) [symbolic = %SubAssignWith.WithSelf.Op.type (constants.%SubAssignWith.WithSelf.Op.type.4fb025.3)]
// CHECK:STDOUT:   %.loc233_5.2: type = fn_type_with_self_type %SubAssignWith.WithSelf.Op.type, %T.loc231_28.1 [symbolic = %.loc233_5.2 (constants.%.947)]
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc231_28.1, @SubAssignWith.1, @SubAssignWith.1(%U.loc231_19.1) [symbolic = %SubAssignWith.lookup_impl_witness (constants.%SubAssignWith.lookup_impl_witness.605)]
// CHECK:STDOUT:   %impl.elem0.loc233_5.2: @SubAssignWith.loc231.%.loc233_5.2 (%.947) = impl_witness_access %SubAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc233_5.2 (constants.%impl.elem0.69f)]
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2: <specific function> = specific_impl_function %impl.elem0.loc233_5.2, @SubAssignWith.WithSelf.Op(%U.loc231_19.1, %T.loc231_28.1) [symbolic = %specific_impl_fn.loc233_5.2 (constants.%specific_impl_fn.d84)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @SubAssignWith.loc231.%T.as_type.loc231_60.1 (%T.as_type.ae5), %y.param: @SubAssignWith.loc231.%U.loc231_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @SubAssignWith.loc231.%T.as_type.loc231_60.1 (%T.as_type.ae5) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @SubAssignWith.loc231.%U.loc231_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %SubAssignWith.type.loc233: type = facet_type <@SubAssignWith.1, @SubAssignWith.1(constants.%U.67d)> [symbolic = %SubAssignWith.type.loc231_50.1 (constants.%SubAssignWith.type.2dbe8f.2)]
// CHECK:STDOUT:     %.loc233_5.1: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = specific_constant imports.%Core.import_ref.965, @SubAssignWith.WithSelf(constants.%U.67d, constants.%Self.21453c.1) [symbolic = %assoc0 (constants.%assoc0.d1291d.2)]
// CHECK:STDOUT:     %Op.ref: @SubAssignWith.loc231.%SubAssignWith.assoc_type (%SubAssignWith.assoc_type.8211d1.2) = name_ref Op, %.loc233_5.1 [symbolic = %assoc0 (constants.%assoc0.d1291d.2)]
// CHECK:STDOUT:     %impl.elem0.loc233_5.1: @SubAssignWith.loc231.%.loc233_5.2 (%.947) = impl_witness_access constants.%SubAssignWith.lookup_impl_witness.605, element0 [symbolic = %impl.elem0.loc233_5.2 (constants.%impl.elem0.69f)]
// CHECK:STDOUT:     %bound_method.loc233_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc233_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc233_5.1: <specific function> = specific_impl_function %impl.elem0.loc233_5.1, @SubAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.214) [symbolic = %specific_impl_fn.loc233_5.2 (constants.%specific_impl_fn.d84)]
// CHECK:STDOUT:     %bound_method.loc233_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc233_5.1
// CHECK:STDOUT:     %SubAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc233_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @MulAssignWith.loc237(%U.loc237_19.2: type, %T.loc237_28.2: @MulAssignWith.loc237.%MulAssignWith.type.loc237_50.1 (%MulAssignWith.type.5a2548.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc239: <witness> = require_complete_type %MulAssignWith.type.loc237_50.1 [symbolic = %require_complete.loc239 (constants.%require_complete.d5f)]
// CHECK:STDOUT:   %MulAssignWith.assoc_type: type = assoc_entity_type @MulAssignWith.1, @MulAssignWith.1(%U.loc237_19.1) [symbolic = %MulAssignWith.assoc_type (constants.%MulAssignWith.assoc_type.5adc6f.2)]
// CHECK:STDOUT:   %assoc0: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = assoc_entity element0, imports.%Core.Op.d7db [symbolic = %assoc0 (constants.%assoc0.1b9aa4.2)]
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type: type = fn_type @MulAssignWith.WithSelf.Op, @MulAssignWith.WithSelf(%U.loc237_19.1, %T.loc237_28.1) [symbolic = %MulAssignWith.WithSelf.Op.type (constants.%MulAssignWith.WithSelf.Op.type.573fd1.3)]
// CHECK:STDOUT:   %.loc239_5.2: type = fn_type_with_self_type %MulAssignWith.WithSelf.Op.type, %T.loc237_28.1 [symbolic = %.loc239_5.2 (constants.%.554)]
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc237_28.1, @MulAssignWith.1, @MulAssignWith.1(%U.loc237_19.1) [symbolic = %MulAssignWith.lookup_impl_witness (constants.%MulAssignWith.lookup_impl_witness.47a)]
// CHECK:STDOUT:   %impl.elem0.loc239_5.2: @MulAssignWith.loc237.%.loc239_5.2 (%.554) = impl_witness_access %MulAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc239_5.2 (constants.%impl.elem0.da1)]
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2: <specific function> = specific_impl_function %impl.elem0.loc239_5.2, @MulAssignWith.WithSelf.Op(%U.loc237_19.1, %T.loc237_28.1) [symbolic = %specific_impl_fn.loc239_5.2 (constants.%specific_impl_fn.7ea)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @MulAssignWith.loc237.%T.as_type.loc237_60.1 (%T.as_type.057), %y.param: @MulAssignWith.loc237.%U.loc237_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @MulAssignWith.loc237.%T.as_type.loc237_60.1 (%T.as_type.057) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @MulAssignWith.loc237.%U.loc237_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %MulAssignWith.type.loc239: type = facet_type <@MulAssignWith.1, @MulAssignWith.1(constants.%U.67d)> [symbolic = %MulAssignWith.type.loc237_50.1 (constants.%MulAssignWith.type.5a2548.2)]
// CHECK:STDOUT:     %.loc239_5.1: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = specific_constant imports.%Core.import_ref.b0a, @MulAssignWith.WithSelf(constants.%U.67d, constants.%Self.ac19b9.1) [symbolic = %assoc0 (constants.%assoc0.1b9aa4.2)]
// CHECK:STDOUT:     %Op.ref: @MulAssignWith.loc237.%MulAssignWith.assoc_type (%MulAssignWith.assoc_type.5adc6f.2) = name_ref Op, %.loc239_5.1 [symbolic = %assoc0 (constants.%assoc0.1b9aa4.2)]
// CHECK:STDOUT:     %impl.elem0.loc239_5.1: @MulAssignWith.loc237.%.loc239_5.2 (%.554) = impl_witness_access constants.%MulAssignWith.lookup_impl_witness.47a, element0 [symbolic = %impl.elem0.loc239_5.2 (constants.%impl.elem0.da1)]
// CHECK:STDOUT:     %bound_method.loc239_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc239_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc239_5.1: <specific function> = specific_impl_function %impl.elem0.loc239_5.1, @MulAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.ac1) [symbolic = %specific_impl_fn.loc239_5.2 (constants.%specific_impl_fn.7ea)]
// CHECK:STDOUT:     %bound_method.loc239_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc239_5.1
// CHECK:STDOUT:     %MulAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc239_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @DivAssignWith.loc243(%U.loc243_19.2: type, %T.loc243_28.2: @DivAssignWith.loc243.%DivAssignWith.type.loc243_50.1 (%DivAssignWith.type.5ded1f.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc245: <witness> = require_complete_type %DivAssignWith.type.loc243_50.1 [symbolic = %require_complete.loc245 (constants.%require_complete.ff9)]
// CHECK:STDOUT:   %DivAssignWith.assoc_type: type = assoc_entity_type @DivAssignWith.1, @DivAssignWith.1(%U.loc243_19.1) [symbolic = %DivAssignWith.assoc_type (constants.%DivAssignWith.assoc_type.4e8a63.2)]
// CHECK:STDOUT:   %assoc0: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = assoc_entity element0, imports.%Core.Op.aa1 [symbolic = %assoc0 (constants.%assoc0.3c2ad1.2)]
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type: type = fn_type @DivAssignWith.WithSelf.Op, @DivAssignWith.WithSelf(%U.loc243_19.1, %T.loc243_28.1) [symbolic = %DivAssignWith.WithSelf.Op.type (constants.%DivAssignWith.WithSelf.Op.type.8370bd.3)]
// CHECK:STDOUT:   %.loc245_5.2: type = fn_type_with_self_type %DivAssignWith.WithSelf.Op.type, %T.loc243_28.1 [symbolic = %.loc245_5.2 (constants.%.a16)]
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc243_28.1, @DivAssignWith.1, @DivAssignWith.1(%U.loc243_19.1) [symbolic = %DivAssignWith.lookup_impl_witness (constants.%DivAssignWith.lookup_impl_witness.8d9)]
// CHECK:STDOUT:   %impl.elem0.loc245_5.2: @DivAssignWith.loc243.%.loc245_5.2 (%.a16) = impl_witness_access %DivAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc245_5.2 (constants.%impl.elem0.180)]
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2: <specific function> = specific_impl_function %impl.elem0.loc245_5.2, @DivAssignWith.WithSelf.Op(%U.loc243_19.1, %T.loc243_28.1) [symbolic = %specific_impl_fn.loc245_5.2 (constants.%specific_impl_fn.e38)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @DivAssignWith.loc243.%T.as_type.loc243_60.1 (%T.as_type.92e), %y.param: @DivAssignWith.loc243.%U.loc243_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @DivAssignWith.loc243.%T.as_type.loc243_60.1 (%T.as_type.92e) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @DivAssignWith.loc243.%U.loc243_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %DivAssignWith.type.loc245: type = facet_type <@DivAssignWith.1, @DivAssignWith.1(constants.%U.67d)> [symbolic = %DivAssignWith.type.loc243_50.1 (constants.%DivAssignWith.type.5ded1f.2)]
// CHECK:STDOUT:     %.loc245_5.1: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = specific_constant imports.%Core.import_ref.3040, @DivAssignWith.WithSelf(constants.%U.67d, constants.%Self.2cae30.1) [symbolic = %assoc0 (constants.%assoc0.3c2ad1.2)]
// CHECK:STDOUT:     %Op.ref: @DivAssignWith.loc243.%DivAssignWith.assoc_type (%DivAssignWith.assoc_type.4e8a63.2) = name_ref Op, %.loc245_5.1 [symbolic = %assoc0 (constants.%assoc0.3c2ad1.2)]
// CHECK:STDOUT:     %impl.elem0.loc245_5.1: @DivAssignWith.loc243.%.loc245_5.2 (%.a16) = impl_witness_access constants.%DivAssignWith.lookup_impl_witness.8d9, element0 [symbolic = %impl.elem0.loc245_5.2 (constants.%impl.elem0.180)]
// CHECK:STDOUT:     %bound_method.loc245_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc245_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc245_5.1: <specific function> = specific_impl_function %impl.elem0.loc245_5.1, @DivAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.2ca) [symbolic = %specific_impl_fn.loc245_5.2 (constants.%specific_impl_fn.e38)]
// CHECK:STDOUT:     %bound_method.loc245_5.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc245_5.1
// CHECK:STDOUT:     %DivAssignWith.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc245_5.2(%x.ref, %y.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @ModAssignWith.loc249(%U.loc249_19.2: type, %T.loc249_28.2: @ModAssignWith.loc249.%ModAssignWith.type.loc249_50.1 (%ModAssignWith.type.1dc152.2)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %require_complete.loc251: <witness> = require_complete_type %ModAssignWith.type.loc249_50.1 [symbolic = %require_complete.loc251 (constants.%require_complete.813)]
// CHECK:STDOUT:   %ModAssignWith.assoc_type: type = assoc_entity_type @ModAssignWith.1, @ModAssignWith.1(%U.loc249_19.1) [symbolic = %ModAssignWith.assoc_type (constants.%ModAssignWith.assoc_type.01d13e.2)]
// CHECK:STDOUT:   %assoc0: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = assoc_entity element0, imports.%Core.Op.cf0 [symbolic = %assoc0 (constants.%assoc0.886fec.2)]
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type: type = fn_type @ModAssignWith.WithSelf.Op, @ModAssignWith.WithSelf(%U.loc249_19.1, %T.loc249_28.1) [symbolic = %ModAssignWith.WithSelf.Op.type (constants.%ModAssignWith.WithSelf.Op.type.ea9002.3)]
// CHECK:STDOUT:   %.loc251_5.2: type = fn_type_with_self_type %ModAssignWith.WithSelf.Op.type, %T.loc249_28.1 [symbolic = %.loc251_5.2 (constants.%.64f)]
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc249_28.1, @ModAssignWith.1, @ModAssignWith.1(%U.loc249_19.1) [symbolic = %ModAssignWith.lookup_impl_witness (constants.%ModAssignWith.lookup_impl_witness.ffa)]
// CHECK:STDOUT:   %impl.elem0.loc251_5.2: @ModAssignWith.loc249.%.loc251_5.2 (%.64f) = impl_witness_access %ModAssignWith.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc251_5.2 (constants.%impl.elem0.50e)]
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2: <specific function> = specific_impl_function %impl.elem0.loc251_5.2, @ModAssignWith.WithSelf.Op(%U.loc249_19.1, %T.loc249_28.1) [symbolic = %specific_impl_fn.loc251_5.2 (constants.%specific_impl_fn.65d)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @ModAssignWith.loc249.%T.as_type.loc249_60.1 (%T.as_type.a7d), %y.param: @ModAssignWith.loc249.%U.loc249_19.1 (%U.67d)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @ModAssignWith.loc249.%T.as_type.loc249_60.1 (%T.as_type.a7d) = name_ref x, %x
// CHECK:STDOUT:     %y.ref: @ModAssignWith.loc249.%U.loc249_19.1 (%U.67d) = name_ref y, %y
// CHECK:STDOUT:     %ModAssignWith.type.loc251: type = facet_type <@ModAssignWith.1, @ModAssignWith.1(constants.%U.67d)> [symbolic = %ModAssignWith.type.loc249_50.1 (constants.%ModAssignWith.type.1dc152.2)]
// CHECK:STDOUT:     %.loc251_5.1: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = specific_constant imports.%Core.import_ref.bf1, @ModAssignWith.WithSelf(constants.%U.67d, constants.%Self.5eeb87.1) [symbolic = %assoc0 (constants.%assoc0.886fec.2)]
// CHECK:STDOUT:     %Op.ref: @ModAssignWith.loc249.%ModAssignWith.assoc_type (%ModAssignWith.assoc_type.01d13e.2) = name_ref Op, %.loc251_5.1 [symbolic = %assoc0 (constants.%assoc0.886fec.2)]
// CHECK:STDOUT:     %impl.elem0.loc251_5.1: @ModAssignWith.loc249.%.loc251_5.2 (%.64f) = impl_witness_access constants.%ModAssignWith.lookup_impl_witness.ffa, element0 [symbolic = %impl.elem0.loc251_5.2 (constants.%impl.elem0.50e)]
// CHECK:STDOUT:     %bound_method.loc251_5.1: <bound method> = bound_method %x.ref, %impl.elem0.loc251_5.1
// CHECK:STDOUT:     %specific_impl_fn.loc251_5.1: <specific function> = specific_impl_function %impl.elem0.loc251_5.1, @ModAssignWith.WithSelf.Op(constants.%U.67d, constants.%T.5ee) [symbolic = %specific_impl_fn.loc251_5.2 (constants.%specific_impl_fn.65d)]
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
// CHECK:STDOUT:   %Inc.WithSelf.Op.type: type = fn_type @Inc.WithSelf.Op, @Inc.WithSelf(%T.loc278_13.1) [symbolic = %Inc.WithSelf.Op.type (constants.%Inc.WithSelf.Op.type.e65b5e.2)]
// CHECK:STDOUT:   %.loc280_3.3: type = fn_type_with_self_type %Inc.WithSelf.Op.type, %T.loc278_13.1 [symbolic = %.loc280_3.3 (constants.%.a06)]
// CHECK:STDOUT:   %Inc.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc278_13.1, @Inc [symbolic = %Inc.lookup_impl_witness (constants.%Inc.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc280_3.2: @TestInc.%.loc280_3.3 (%.a06) = impl_witness_access %Inc.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc280_3.2 (constants.%impl.elem0.635)]
// CHECK:STDOUT:   %specific_impl_fn.loc280_3.2: <specific function> = specific_impl_function %impl.elem0.loc280_3.2, @Inc.WithSelf.Op(%T.loc278_13.1) [symbolic = %specific_impl_fn.loc280_3.2 (constants.%specific_impl_fn.f92)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @TestInc.%T.as_type.loc278_32.1 (%T.as_type.0f6)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @TestInc.%T.as_type.loc278_32.1 (%T.as_type.0f6) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem0.loc280_3.1: @TestInc.%.loc280_3.3 (%.a06) = impl_witness_access constants.%Inc.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc280_3.2 (constants.%impl.elem0.635)]
// CHECK:STDOUT:     %bound_method.loc280_3.1: <bound method> = bound_method %x.ref, %impl.elem0.loc280_3.1
// CHECK:STDOUT:     %.loc280_3.1: %Inc.type = converted constants.%T.as_type.0f6, constants.%T.595 [symbolic = %T.loc278_13.1 (constants.%T.595)]
// CHECK:STDOUT:     %.loc280_3.2: %Inc.type = converted constants.%T.as_type.0f6, constants.%T.595 [symbolic = %T.loc278_13.1 (constants.%T.595)]
// CHECK:STDOUT:     %specific_impl_fn.loc280_3.1: <specific function> = specific_impl_function %impl.elem0.loc280_3.1, @Inc.WithSelf.Op(constants.%T.595) [symbolic = %specific_impl_fn.loc280_3.2 (constants.%specific_impl_fn.f92)]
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
// CHECK:STDOUT:   %Dec.WithSelf.Op.type: type = fn_type @Dec.WithSelf.Op, @Dec.WithSelf(%T.loc284_13.1) [symbolic = %Dec.WithSelf.Op.type (constants.%Dec.WithSelf.Op.type.6ca069.2)]
// CHECK:STDOUT:   %.loc286_3.3: type = fn_type_with_self_type %Dec.WithSelf.Op.type, %T.loc284_13.1 [symbolic = %.loc286_3.3 (constants.%.6b1)]
// CHECK:STDOUT:   %Dec.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc284_13.1, @Dec [symbolic = %Dec.lookup_impl_witness (constants.%Dec.lookup_impl_witness)]
// CHECK:STDOUT:   %impl.elem0.loc286_3.2: @TestDec.%.loc286_3.3 (%.6b1) = impl_witness_access %Dec.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc286_3.2 (constants.%impl.elem0.80b)]
// CHECK:STDOUT:   %specific_impl_fn.loc286_3.2: <specific function> = specific_impl_function %impl.elem0.loc286_3.2, @Dec.WithSelf.Op(%T.loc284_13.1) [symbolic = %specific_impl_fn.loc286_3.2 (constants.%specific_impl_fn.946)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%x.param: ref @TestDec.%T.as_type.loc284_32.1 (%T.as_type.3ab)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: ref @TestDec.%T.as_type.loc284_32.1 (%T.as_type.3ab) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem0.loc286_3.1: @TestDec.%.loc286_3.3 (%.6b1) = impl_witness_access constants.%Dec.lookup_impl_witness, element0 [symbolic = %impl.elem0.loc286_3.2 (constants.%impl.elem0.80b)]
// CHECK:STDOUT:     %bound_method.loc286_3.1: <bound method> = bound_method %x.ref, %impl.elem0.loc286_3.1
// CHECK:STDOUT:     %.loc286_3.1: %Dec.type = converted constants.%T.as_type.3ab, constants.%T.b4a [symbolic = %T.loc284_13.1 (constants.%T.b4a)]
// CHECK:STDOUT:     %.loc286_3.2: %Dec.type = converted constants.%T.as_type.3ab, constants.%T.b4a [symbolic = %T.loc284_13.1 (constants.%T.b4a)]
// CHECK:STDOUT:     %specific_impl_fn.loc286_3.1: <specific function> = specific_impl_function %impl.elem0.loc286_3.1, @Dec.WithSelf.Op(constants.%T.b4a) [symbolic = %specific_impl_fn.loc286_3.2 (constants.%specific_impl_fn.946)]
// CHECK:STDOUT:     %bound_method.loc286_3.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc286_3.1
// CHECK:STDOUT:     %Dec.WithSelf.Op.call: init %empty_tuple.type = call %bound_method.loc286_3.2(%x.ref)
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: generic fn @TestNegate(%Result.loc292_9.2: %Destroy.type, %T.loc293_4.2: @TestNegate.%facet_type (%facet_type.3ab)) {
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %Negate.lookup_impl_witness: <witness> = lookup_impl_witness %T.loc293_4.1, @Negate [symbolic = %Negate.lookup_impl_witness (constants.%Negate.lookup_impl_witness.c9d)]
// CHECK:STDOUT:   %Negate.facet.loc296_3.3: %Negate.type = facet_value %T.as_type.loc294_24.1, (%Negate.lookup_impl_witness) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.12f)]
// CHECK:STDOUT:   %Negate.WithSelf.Op.type: type = fn_type @Negate.WithSelf.Op, @Negate.WithSelf(%Negate.facet.loc296_3.3) [symbolic = %Negate.WithSelf.Op.type (constants.%Negate.WithSelf.Op.type.acb)]
// CHECK:STDOUT:   %.loc296_3.5: type = fn_type_with_self_type %Negate.WithSelf.Op.type, %Negate.facet.loc296_3.3 [symbolic = %.loc296_3.5 (constants.%.67a)]
// CHECK:STDOUT:   %impl.elem1.loc296_3.2: @TestNegate.%.loc296_3.5 (%.67a) = impl_witness_access %Negate.lookup_impl_witness, element1 [symbolic = %impl.elem1.loc296_3.2 (constants.%impl.elem1.c3c)]
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2: <specific function> = specific_impl_function %impl.elem1.loc296_3.2, @Negate.WithSelf.Op(%Negate.facet.loc296_3.3) [symbolic = %specific_impl_fn.loc296_3.2 (constants.%specific_impl_fn.afa)]
// CHECK:STDOUT:
// CHECK:STDOUT:   fn(%y.param: @TestNegate.%Result.as_type.loc293_33 (%Result.as_type), %x.param: @TestNegate.%T.as_type.loc294_24.1 (%T.as_type.f20)) {
// CHECK:STDOUT:   !entry:
// CHECK:STDOUT:     %x.ref: @TestNegate.%T.as_type.loc294_24.1 (%T.as_type.f20) = name_ref x, %x
// CHECK:STDOUT:     %impl.elem1.loc296_3.1: @TestNegate.%.loc296_3.5 (%.67a) = impl_witness_access constants.%Negate.lookup_impl_witness.c9d, element1 [symbolic = %impl.elem1.loc296_3.2 (constants.%impl.elem1.c3c)]
// CHECK:STDOUT:     %bound_method.loc296_3.1: <bound method> = bound_method %x.ref, %impl.elem1.loc296_3.1
// CHECK:STDOUT:     %Negate.facet.loc296_3.1: %Negate.type = facet_value constants.%T.as_type.f20, (constants.%Negate.lookup_impl_witness.c9d) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.12f)]
// CHECK:STDOUT:     %.loc296_3.1: %Negate.type = converted constants.%T.as_type.f20, %Negate.facet.loc296_3.1 [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.12f)]
// CHECK:STDOUT:     %Negate.facet.loc296_3.2: %Negate.type = facet_value constants.%T.as_type.f20, (constants.%Negate.lookup_impl_witness.c9d) [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.12f)]
// CHECK:STDOUT:     %.loc296_3.2: %Negate.type = converted constants.%T.as_type.f20, %Negate.facet.loc296_3.2 [symbolic = %Negate.facet.loc296_3.3 (constants.%Negate.facet.12f)]
// CHECK:STDOUT:     %specific_impl_fn.loc296_3.1: <specific function> = specific_impl_function %impl.elem1.loc296_3.1, @Negate.WithSelf.Op(constants.%Negate.facet.12f) [symbolic = %specific_impl_fn.loc296_3.2 (constants.%specific_impl_fn.afa)]
// CHECK:STDOUT:     %bound_method.loc296_3.2: <bound method> = bound_method %x.ref, %specific_impl_fn.loc296_3.1
// CHECK:STDOUT:     %.loc296_3.3: ref @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) = temporary_storage
// CHECK:STDOUT:     %Negate.WithSelf.Op.call: init @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) to %.loc296_3.3 = call %bound_method.loc296_3.2(%x.ref)
// CHECK:STDOUT:     %.loc296_3.4: ref @TestNegate.%Result.as_type.loc293_33 (%Result.as_type) = temporary %.loc296_3.3, %Negate.WithSelf.Op.call
// CHECK:STDOUT:     <elided>
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Result, constants.%U.d3d, constants.%T.e33) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%U.d3d
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%U.as_type.f26
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.11f
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.8e1
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.fa3
// CHECK:STDOUT:   %.Self => constants.%.Self.f39
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.76b
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.6f5
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.80f
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.48c
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%T.e33
// CHECK:STDOUT:   %pattern_type.loc124_16 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %result.param_patt.loc124_16.2 => constants.%result.param_patt.5df
// CHECK:STDOUT:   %result.patt.loc124_16.2 => constants.%result.patt.9f528b.1
// CHECK:STDOUT:   %T.as_type.loc124_29.1 => constants.%T.as_type.5cc
// CHECK:STDOUT:   %pattern_type.loc124_27 => constants.%pattern_type.b98
// CHECK:STDOUT:   %x.param_patt.loc124_27.2 => constants.%x.param_patt.a7f
// CHECK:STDOUT:   %x.patt.loc124_27.2 => constants.%x.patt.b58
// CHECK:STDOUT:   %pattern_type.loc124_33 => constants.%pattern_type.ff1
// CHECK:STDOUT:   %y.param_patt.loc124_33.2 => constants.%y.param_patt.276
// CHECK:STDOUT:   %y.patt.loc124_33.2 => constants.%y.patt.c6e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Result, constants.%U.d3d, constants.%T.e62) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%U.d3d
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%U.as_type.f26
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.c6b
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.dd0
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.e55
// CHECK:STDOUT:   %.Self => constants.%.Self.788
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.ae4
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.f77
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.1a9
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.5fc7
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%T.e62
// CHECK:STDOUT:   %pattern_type.loc135_16 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %result.param_patt.loc135_16.2 => constants.%result.param_patt.5df
// CHECK:STDOUT:   %result.patt.loc135_16.2 => constants.%result.patt.9f528b.1
// CHECK:STDOUT:   %T.as_type.loc135_29.1 => constants.%T.as_type.367
// CHECK:STDOUT:   %pattern_type.loc135_27 => constants.%pattern_type.047
// CHECK:STDOUT:   %x.param_patt.loc135_27.2 => constants.%x.param_patt.424
// CHECK:STDOUT:   %x.patt.loc135_27.2 => constants.%x.patt.26c
// CHECK:STDOUT:   %pattern_type.loc135_33 => constants.%pattern_type.ff1
// CHECK:STDOUT:   %y.param_patt.loc135_33.2 => constants.%y.param_patt.276
// CHECK:STDOUT:   %y.patt.loc135_33.2 => constants.%y.patt.c6e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Result, constants.%U.d3d, constants.%T.ecc) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%U.d3d
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%U.as_type.f26
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.bf1
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.805
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.ea1
// CHECK:STDOUT:   %.Self => constants.%.Self.2ab
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.9aa
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.6b9
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.4ec
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.c60
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%T.ecc
// CHECK:STDOUT:   %pattern_type.loc146_16 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %result.param_patt.loc146_16.2 => constants.%result.param_patt.5df
// CHECK:STDOUT:   %result.patt.loc146_16.2 => constants.%result.patt.9f528b.1
// CHECK:STDOUT:   %T.as_type.loc146_29.1 => constants.%T.as_type.961
// CHECK:STDOUT:   %pattern_type.loc146_27 => constants.%pattern_type.672
// CHECK:STDOUT:   %x.param_patt.loc146_27.2 => constants.%x.param_patt.fa1
// CHECK:STDOUT:   %x.patt.loc146_27.2 => constants.%x.patt.c98
// CHECK:STDOUT:   %pattern_type.loc146_33 => constants.%pattern_type.ff1
// CHECK:STDOUT:   %y.param_patt.loc146_33.2 => constants.%y.param_patt.276
// CHECK:STDOUT:   %y.patt.loc146_33.2 => constants.%y.patt.c6e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Result, constants.%U.d3d, constants.%T.d5f) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%U.d3d
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%U.as_type.f26
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.5bb
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.408
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.404
// CHECK:STDOUT:   %.Self => constants.%.Self.3fa
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.1c6
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.9ef
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.4ad
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.b86
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%T.d5f
// CHECK:STDOUT:   %pattern_type.loc157_16 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %result.param_patt.loc157_16.2 => constants.%result.param_patt.5df
// CHECK:STDOUT:   %result.patt.loc157_16.2 => constants.%result.patt.9f528b.1
// CHECK:STDOUT:   %T.as_type.loc157_29.1 => constants.%T.as_type.aae
// CHECK:STDOUT:   %pattern_type.loc157_27 => constants.%pattern_type.31c
// CHECK:STDOUT:   %x.param_patt.loc157_27.2 => constants.%x.param_patt.6ea
// CHECK:STDOUT:   %x.patt.loc157_27.2 => constants.%x.patt.b7a
// CHECK:STDOUT:   %pattern_type.loc157_33 => constants.%pattern_type.ff1
// CHECK:STDOUT:   %y.param_patt.loc157_33.2 => constants.%y.param_patt.276
// CHECK:STDOUT:   %y.patt.loc157_33.2 => constants.%y.patt.c6e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Result, constants.%U.d3d, constants.%T.999) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Result
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%U.d3d
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%U.as_type.f26
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.f2c
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.26c
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.919
// CHECK:STDOUT:   %.Self => constants.%.Self.2e0
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.47e
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.6d7
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.246
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.66b
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%T.999
// CHECK:STDOUT:   %pattern_type.loc168_16 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %result.param_patt.loc168_16.2 => constants.%result.param_patt.5df
// CHECK:STDOUT:   %result.patt.loc168_16.2 => constants.%result.patt.9f528b.1
// CHECK:STDOUT:   %T.as_type.loc168_29.1 => constants.%T.as_type.d22
// CHECK:STDOUT:   %pattern_type.loc168_27 => constants.%pattern_type.a87
// CHECK:STDOUT:   %x.param_patt.loc168_27.2 => constants.%x.param_patt.608
// CHECK:STDOUT:   %x.patt.loc168_27.2 => constants.%x.patt.66c
// CHECK:STDOUT:   %pattern_type.loc168_33 => constants.%pattern_type.ff1
// CHECK:STDOUT:   %y.param_patt.loc168_33.2 => constants.%y.param_patt.276
// CHECK:STDOUT:   %y.patt.loc168_33.2 => constants.%y.patt.c6e
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.a66, constants.%Destroy.facet.a66, constants.%facet_value.5c0) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.ac8
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.78e
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.211
// CHECK:STDOUT:   %.Self => constants.%.Self.371
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.f83
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.923
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.822
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.7ba
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.5c0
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.d64
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.86e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.27c
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.cba
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.8ec
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.839
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.9f3
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.1
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.1
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.a66, constants.%Destroy.facet.a66, constants.%facet_value.792) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.3d4
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.6bb
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.663
// CHECK:STDOUT:   %.Self => constants.%.Self.b2e
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.8a9
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.111
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.9e1
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.caa
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.792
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.ae0
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dd6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.5d0
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.354
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.de4
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.fbb
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.6b4
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.2
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.a66, constants.%Destroy.facet.a66, constants.%facet_value.ebf) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.ea9
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.6af
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.a7a
// CHECK:STDOUT:   %.Self => constants.%.Self.d79
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.715
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.e1b
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.0c8
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.1bb
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.ebf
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.9ae
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.4c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.9b7
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.3c3
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.3eb
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.c28
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.7fb
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.3
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.a66, constants.%Destroy.facet.a66, constants.%facet_value.35e) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.93c
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.02f
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.ade
// CHECK:STDOUT:   %.Self => constants.%.Self.ba2
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.653
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.347
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.16a
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.1db
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.35e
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.449
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.712
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a96
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.8d0
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.110
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.b59
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.67d
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.4
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.a66, constants.%Destroy.facet.a66, constants.%facet_value.4fe) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.571
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.7be
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.232
// CHECK:STDOUT:   %.Self => constants.%.Self.086
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.78b
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.bec
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.be8
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.6fa
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.4fe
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.b43
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.5f6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e9c
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.169
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.0f4
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.8da
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.c4a
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.5
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.a66, constants.%Destroy.facet.784, constants.%facet_value.775) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.784
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%i16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.4a6
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.d13
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.4a7
// CHECK:STDOUT:   %.Self => constants.%.Self.8cd
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.081
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.134
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.7e5
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.18d
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.775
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.b15
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.18f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ff2
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.b79
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.b27
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.7e8
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.d70
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int16.Op.4dca31.3
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int16.Op.4dca31.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.a66, constants.%Destroy.facet.784, constants.%facet_value.ac3) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.784
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%i16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.788
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.cb62
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.afa
// CHECK:STDOUT:   %.Self => constants.%.Self.622
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.b4f
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.6b1
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.7b4
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.cb2
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.ac3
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.fe9
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.9c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.5aa
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.1e8
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.0ae
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.915
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.093
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int16.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int16.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.a66, constants.%Destroy.facet.784, constants.%facet_value.30a) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.784
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%i16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.e16
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.c34
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.9c0
// CHECK:STDOUT:   %.Self => constants.%.Self.407
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.ae0
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.4c8
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.d93
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.d75
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.30a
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.605
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.34c
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ecd
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.e2b
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.107
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.c94
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.ef9
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int16.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int16.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.a66, constants.%Destroy.facet.784, constants.%facet_value.ba3) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.784
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%i16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.192
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.586
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.a62
// CHECK:STDOUT:   %.Self => constants.%.Self.bbd
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.5cc
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.ea7
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.d3c
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.91e
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.ba3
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.b05
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.5a4
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.ae9
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.21db
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.8ea
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.59a
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.73e
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int16.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int16.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.a66, constants.%Destroy.facet.784, constants.%facet_value.55d) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.784
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%i16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.d10
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.d5e
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.3c7
// CHECK:STDOUT:   %.Self => constants.%.Self.95e
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.5b10
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int16
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.838
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.fa4
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.e7f
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.55d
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.3b2
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.0e9
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.799
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.6dd
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.561
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.a13
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.52d
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int16.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int16.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.298) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.2d6
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.45b
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.5d2
// CHECK:STDOUT:   %.Self => constants.%.Self.980
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.d40
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.7f0
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.87d
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.b21
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.298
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.ac8
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.872
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.513476.1
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.a60
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.c4f
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.c4c
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int16.Op.4dca31.8
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int16.Op.4dca31.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.bd6) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.372
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.770
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.e1f
// CHECK:STDOUT:   %.Self => constants.%.Self.546
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.468
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.07c
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.72c
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.aae
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.bd6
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.601
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.589
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.32cef1.1
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.940
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.bbe
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.461
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int16.Op.4dca31.9
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int16.Op.4dca31.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.238) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.50a
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.224
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.39a
// CHECK:STDOUT:   %.Self => constants.%.Self.5d7
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.6b8
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.003
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.bd2
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.5fcc
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.238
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.19d
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.665
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.3a0675.1
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.4f6
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.d8b
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.3c1
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int16.Op.4dca31.10
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int16.Op.4dca31.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.b31) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.32f
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.de0
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.0a0
// CHECK:STDOUT:   %.Self => constants.%.Self.62f
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.1d4
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.b67
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.ba9
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.d4e
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.b31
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.487
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.33a
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.c32685.1
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.e0e
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.376
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.a15
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int16.Op.4dca31.11
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int16.Op.4dca31.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.7e3) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.e82
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.057
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.dc4
// CHECK:STDOUT:   %.Self => constants.%.Self.720
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.e68
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.14f
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.e6a
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.016
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.7e3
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.d29
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.205
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.994c75.1
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.8f2
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.2b6
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.c16
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int16.Op.4dca31.12
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int16.Op.4dca31.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.467, constants.%Destroy.facet.a66, constants.%facet_value.c0f) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int16
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.ac8
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.78e
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.211
// CHECK:STDOUT:   %.Self => constants.%.Self.371
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.f83
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.59b
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.aba
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.4a7
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.c0f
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.d64
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.86e
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.27c
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.ea1
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.f75
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.fd5
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.ab1
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int32.Op.4dca31.2
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int32.Op.4dca31.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.467, constants.%Destroy.facet.a66, constants.%facet_value.ff1) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int16
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.3d4
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.6bb
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.663
// CHECK:STDOUT:   %.Self => constants.%.Self.b2e
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.8a9
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.7e8
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.eb6
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.61b
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.ff1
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.ae0
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dd6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.5d0
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.576f
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.dd0
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.80c
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.0da
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int32.Op.4dca31.3
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int32.Op.4dca31.3
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.467, constants.%Destroy.facet.a66, constants.%facet_value.36c) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int16
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.ea9
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.6af
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.a7a
// CHECK:STDOUT:   %.Self => constants.%.Self.d79
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.715
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.049
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.333
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.e99
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.36c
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.9ae
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.4c3
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.9b7
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.751
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.0f5
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.2fb
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.526
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int32.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int32.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.467, constants.%Destroy.facet.a66, constants.%facet_value.3a4) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int16
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.93c
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.02f
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.ade
// CHECK:STDOUT:   %.Self => constants.%.Self.ba2
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.653
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.8da
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.6ef
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.405
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.3a4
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.449
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.712
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.a96
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.9ad
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.937
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.82a
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.ab4
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int32.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int32.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.467, constants.%Destroy.facet.a66, constants.%facet_value.20b) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.a66
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int16
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.571
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.7be
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.232
// CHECK:STDOUT:   %.Self => constants.%.Self.086
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.78b
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.1d5
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.a0d
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.2ee
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.20b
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.b43
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.5f6
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e9c
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.8a2
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.ba1
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.f28
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.f4a
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int32.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int32.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.627) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.2d6
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.45b
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.5d2
// CHECK:STDOUT:   %.Self => constants.%.Self.980
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.d40
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.7f0
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.87d
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.b21
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.627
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.ac8
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.872
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.513476.2
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.cea
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.442
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.e62
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Int32.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Int32.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.4fb) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.372
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.770
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.e1f
// CHECK:STDOUT:   %.Self => constants.%.Self.546
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.468
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.07c
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.72c
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.aae
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.4fb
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.601
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.589
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.32cef1.2
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.0f3
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.4e6
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.bc5
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Int32.Op.4dca31.8
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Int32.Op.4dca31.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.b28) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.50a
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.224
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.39a
// CHECK:STDOUT:   %.Self => constants.%.Self.5d7
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.6b8
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.003
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.bd2
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.5fcc
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.b28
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.19d
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.665
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.3a0675.2
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.697
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.045
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.6ff
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Int32.Op.4dca31.9
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Int32.Op.4dca31.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.a24) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.32f
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.de0
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.0a0
// CHECK:STDOUT:   %.Self => constants.%.Self.62f
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.1d4
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.b67
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.ba9
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.d4e
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.a24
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.487
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.33a
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.c32685.2
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.709
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.b22
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.b29
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Int32.Op.4dca31.10
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Int32.Op.4dca31.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.467, constants.%Destroy.facet.467, constants.%facet_value.500) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.e82
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.057
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.dc4
// CHECK:STDOUT:   %.Self => constants.%.Self.720
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.e68
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int32
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.14f
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.e6a
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.016
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.500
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.d29
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.205
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.994c75.2
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.656
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.eaab
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.10d
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Int32.Op.4dca31.11
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Int32.Op.4dca31.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.2e3, constants.%Destroy.facet.2e3, constants.%facet_value.86f) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int64
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.6b0
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.ee5
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.bd7
// CHECK:STDOUT:   %.Self => constants.%.Self.5bf
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.787
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.5c3
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.c40a
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.8be
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.86f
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.99a
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.97f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.2c0
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.f2f
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.d7a
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.5ce
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.fd5
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.6
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.2e3, constants.%Destroy.facet.2e3, constants.%facet_value.5f5) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int64
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.566
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.fb0
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.d15
// CHECK:STDOUT:   %.Self => constants.%.Self.494
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.080
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.017
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.e06
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.56a
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.5f5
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.e10
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.4f8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.64f
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.276
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.5f2
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.7ff
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.1fa
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.7
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.2e3, constants.%Destroy.facet.2e3, constants.%facet_value.031) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int64
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.e63
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.d49
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.157
// CHECK:STDOUT:   %.Self => constants.%.Self.af0
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.69b
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.df9
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.6a3
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.4e5
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.031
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.5e8
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.940
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.1a3
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.8e4
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.991
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.271
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.b2c
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.8
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.8
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.2e3, constants.%Destroy.facet.2e3, constants.%facet_value.b17) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int64
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.081
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.70e
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.fb0
// CHECK:STDOUT:   %.Self => constants.%.Self.b09
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.e8d
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.f852
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.149
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.0da
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.b17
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.c6b
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.2dc
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.e88
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.099
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.6fb
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.500
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.e45
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.9
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.9
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.2e3, constants.%Destroy.facet.2e3, constants.%facet_value.abf) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int64
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.e32
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.0eb
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.625
// CHECK:STDOUT:   %.Self => constants.%.Self.ff2
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.47a
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.864
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.7e9
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.24c
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.abf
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.548
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.ad2
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.5d1
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.129
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.f99
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.ff5
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.1f3
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.10
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.10
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddWith.loc124(constants.%Destroy.facet.2e3, constants.%Destroy.facet.467, constants.%facet_value.054) {
// CHECK:STDOUT:   %Result.patt.loc121_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc121_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc122_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc122_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc123_35.1 => constants.%Int32
// CHECK:STDOUT:   %AddWith.type.loc123_35.1 => constants.%AddWith.type.2d6
// CHECK:STDOUT:   %facet_type.loc123_19 => constants.%facet_type.45b
// CHECK:STDOUT:   %.Self.frozen.loc123_37.1 => constants.%.Self.frozen.5d2
// CHECK:STDOUT:   %.Self => constants.%.Self.980
// CHECK:STDOUT:   %rewrite.elem0.loc123_37 => constants.%rewrite.elem0.d40
// CHECK:STDOUT:   %Result.as_type.loc123_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc123_37 => constants.%facet_type.a4e
// CHECK:STDOUT:   %pattern_type.loc123 => constants.%pattern_type.5ae
// CHECK:STDOUT:   %T.patt.loc123_4.2 => constants.%T.patt.f46
// CHECK:STDOUT:   %T.loc123_4.1 => constants.%facet_value.054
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
// CHECK:STDOUT:   %require_complete.loc126 => constants.%complete_type.ac8
// CHECK:STDOUT:   %AddWith.assoc_type => constants.%AddWith.assoc_type.be8
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.872
// CHECK:STDOUT:   %AddWith.lookup_impl_witness => constants.%custom_witness.16b
// CHECK:STDOUT:   %AddWith.facet => constants.%AddWith.facet.ed9
// CHECK:STDOUT:   %AddWith.WithSelf.Op.type => constants.%AddWith.WithSelf.Op.type.72f
// CHECK:STDOUT:   %.loc126_5.4 => constants.%.7fc
// CHECK:STDOUT:   %impl.elem1.loc126_5.2 => constants.%Op.72717c.11
// CHECK:STDOUT:   %specific_impl_fn.loc126_5.2 => constants.%Op.72717c.11
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubWith.loc135(constants.%Destroy.facet.2e3, constants.%Destroy.facet.467, constants.%facet_value.2ba) {
// CHECK:STDOUT:   %Result.patt.loc132_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc132_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc133_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc133_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc134_35.1 => constants.%Int32
// CHECK:STDOUT:   %SubWith.type.loc134_35.1 => constants.%SubWith.type.372
// CHECK:STDOUT:   %facet_type.loc134_19 => constants.%facet_type.770
// CHECK:STDOUT:   %.Self.frozen.loc134_37.1 => constants.%.Self.frozen.e1f
// CHECK:STDOUT:   %.Self => constants.%.Self.546
// CHECK:STDOUT:   %rewrite.elem0.loc134_37 => constants.%rewrite.elem0.468
// CHECK:STDOUT:   %Result.as_type.loc134_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc134_37 => constants.%facet_type.e14
// CHECK:STDOUT:   %pattern_type.loc134 => constants.%pattern_type.a34
// CHECK:STDOUT:   %T.patt.loc134_4.2 => constants.%T.patt.7c6
// CHECK:STDOUT:   %T.loc134_4.1 => constants.%facet_value.2ba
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
// CHECK:STDOUT:   %require_complete.loc137 => constants.%complete_type.601
// CHECK:STDOUT:   %SubWith.assoc_type => constants.%SubWith.assoc_type.dae
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.589
// CHECK:STDOUT:   %SubWith.lookup_impl_witness => constants.%custom_witness.21a
// CHECK:STDOUT:   %SubWith.facet => constants.%SubWith.facet.add
// CHECK:STDOUT:   %SubWith.WithSelf.Op.type => constants.%SubWith.WithSelf.Op.type.70e
// CHECK:STDOUT:   %.loc137_5.4 => constants.%.d72
// CHECK:STDOUT:   %impl.elem1.loc137_5.2 => constants.%Op.72717c.12
// CHECK:STDOUT:   %specific_impl_fn.loc137_5.2 => constants.%Op.72717c.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulWith.loc146(constants.%Destroy.facet.2e3, constants.%Destroy.facet.467, constants.%facet_value.82b) {
// CHECK:STDOUT:   %Result.patt.loc143_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc143_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc144_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc144_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc145_35.1 => constants.%Int32
// CHECK:STDOUT:   %MulWith.type.loc145_35.1 => constants.%MulWith.type.50a
// CHECK:STDOUT:   %facet_type.loc145_19 => constants.%facet_type.224
// CHECK:STDOUT:   %.Self.frozen.loc145_37.1 => constants.%.Self.frozen.39a
// CHECK:STDOUT:   %.Self => constants.%.Self.5d7
// CHECK:STDOUT:   %rewrite.elem0.loc145_37 => constants.%rewrite.elem0.6b8
// CHECK:STDOUT:   %Result.as_type.loc145_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc145_37 => constants.%facet_type.781
// CHECK:STDOUT:   %pattern_type.loc145 => constants.%pattern_type.ff6
// CHECK:STDOUT:   %T.patt.loc145_4.2 => constants.%T.patt.d78
// CHECK:STDOUT:   %T.loc145_4.1 => constants.%facet_value.82b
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
// CHECK:STDOUT:   %require_complete.loc148 => constants.%complete_type.19d
// CHECK:STDOUT:   %MulWith.assoc_type => constants.%MulWith.assoc_type.ab1
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.665
// CHECK:STDOUT:   %MulWith.lookup_impl_witness => constants.%custom_witness.798
// CHECK:STDOUT:   %MulWith.facet => constants.%MulWith.facet.afa
// CHECK:STDOUT:   %MulWith.WithSelf.Op.type => constants.%MulWith.WithSelf.Op.type.ac6
// CHECK:STDOUT:   %.loc148_5.4 => constants.%.72c
// CHECK:STDOUT:   %impl.elem1.loc148_5.2 => constants.%Op.72717c.13
// CHECK:STDOUT:   %specific_impl_fn.loc148_5.2 => constants.%Op.72717c.13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivWith.loc157(constants.%Destroy.facet.2e3, constants.%Destroy.facet.467, constants.%facet_value.bd04) {
// CHECK:STDOUT:   %Result.patt.loc154_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc154_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc155_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc155_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc156_35.1 => constants.%Int32
// CHECK:STDOUT:   %DivWith.type.loc156_35.1 => constants.%DivWith.type.32f
// CHECK:STDOUT:   %facet_type.loc156_19 => constants.%facet_type.de0
// CHECK:STDOUT:   %.Self.frozen.loc156_37.1 => constants.%.Self.frozen.0a0
// CHECK:STDOUT:   %.Self => constants.%.Self.62f
// CHECK:STDOUT:   %rewrite.elem0.loc156_37 => constants.%rewrite.elem0.1d4
// CHECK:STDOUT:   %Result.as_type.loc156_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc156_37 => constants.%facet_type.cb67
// CHECK:STDOUT:   %pattern_type.loc156 => constants.%pattern_type.ca8
// CHECK:STDOUT:   %T.patt.loc156_4.2 => constants.%T.patt.998
// CHECK:STDOUT:   %T.loc156_4.1 => constants.%facet_value.bd04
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
// CHECK:STDOUT:   %require_complete.loc159 => constants.%complete_type.487
// CHECK:STDOUT:   %DivWith.assoc_type => constants.%DivWith.assoc_type.22f
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.33a
// CHECK:STDOUT:   %DivWith.lookup_impl_witness => constants.%custom_witness.37f
// CHECK:STDOUT:   %DivWith.facet => constants.%DivWith.facet.bc9
// CHECK:STDOUT:   %DivWith.WithSelf.Op.type => constants.%DivWith.WithSelf.Op.type.6ef
// CHECK:STDOUT:   %.loc159_5.4 => constants.%.d88
// CHECK:STDOUT:   %impl.elem1.loc159_5.2 => constants.%Op.72717c.14
// CHECK:STDOUT:   %specific_impl_fn.loc159_5.2 => constants.%Op.72717c.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModWith.loc168(constants.%Destroy.facet.2e3, constants.%Destroy.facet.467, constants.%facet_value.0d4) {
// CHECK:STDOUT:   %Result.patt.loc165_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc165_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %U.patt.loc166_4.2 => constants.%U.patt.e2d
// CHECK:STDOUT:   %U.loc166_4.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %U.as_type.loc167_35.1 => constants.%Int32
// CHECK:STDOUT:   %ModWith.type.loc167_35.1 => constants.%ModWith.type.e82
// CHECK:STDOUT:   %facet_type.loc167_19 => constants.%facet_type.057
// CHECK:STDOUT:   %.Self.frozen.loc167_37.1 => constants.%.Self.frozen.dc4
// CHECK:STDOUT:   %.Self => constants.%.Self.720
// CHECK:STDOUT:   %rewrite.elem0.loc167_37 => constants.%rewrite.elem0.e68
// CHECK:STDOUT:   %Result.as_type.loc167_37 => constants.%Int64
// CHECK:STDOUT:   %facet_type.loc167_37 => constants.%facet_type.919
// CHECK:STDOUT:   %pattern_type.loc167 => constants.%pattern_type.c26
// CHECK:STDOUT:   %T.patt.loc167_4.2 => constants.%T.patt.105
// CHECK:STDOUT:   %T.loc167_4.1 => constants.%facet_value.0d4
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
// CHECK:STDOUT:   %require_complete.loc170 => constants.%complete_type.d29
// CHECK:STDOUT:   %ModWith.assoc_type => constants.%ModWith.assoc_type.021
// CHECK:STDOUT:   %assoc1 => constants.%assoc1.205
// CHECK:STDOUT:   %ModWith.lookup_impl_witness => constants.%custom_witness.981
// CHECK:STDOUT:   %ModWith.facet => constants.%ModWith.facet.2fa
// CHECK:STDOUT:   %ModWith.WithSelf.Op.type => constants.%ModWith.WithSelf.Op.type.96d
// CHECK:STDOUT:   %.loc170_5.4 => constants.%.42d
// CHECK:STDOUT:   %impl.elem1.loc170_5.2 => constants.%Op.72717c.15
// CHECK:STDOUT:   %specific_impl_fn.loc170_5.2 => constants.%Op.72717c.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%U.67d, constants.%T.4a1) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%U.67d
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.1c07a7.2
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.d01
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.872
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%T.4a1
// CHECK:STDOUT:   %T.as_type.loc225_60.1 => constants.%T.as_type.6b5
// CHECK:STDOUT:   %pattern_type.loc225_58 => constants.%pattern_type.f09505.2
// CHECK:STDOUT:   %x.patt.loc225_58.2 => constants.%x.patt.ca7
// CHECK:STDOUT:   %x.param_patt.loc225_53.2 => constants.%x.param_patt.8c7
// CHECK:STDOUT:   %pattern_type.loc225_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc225_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc225_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%U.67d, constants.%T.214) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%U.67d
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.2dbe8f.2
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.37d
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.9d2
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%T.214
// CHECK:STDOUT:   %T.as_type.loc231_60.1 => constants.%T.as_type.ae5
// CHECK:STDOUT:   %pattern_type.loc231_58 => constants.%pattern_type.effece.2
// CHECK:STDOUT:   %x.patt.loc231_58.2 => constants.%x.patt.c17
// CHECK:STDOUT:   %x.param_patt.loc231_53.2 => constants.%x.param_patt.3f1
// CHECK:STDOUT:   %pattern_type.loc231_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc231_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc231_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%U.67d, constants.%T.ac1) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%U.67d
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.5a2548.2
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.482
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.058
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%T.ac1
// CHECK:STDOUT:   %T.as_type.loc237_60.1 => constants.%T.as_type.057
// CHECK:STDOUT:   %pattern_type.loc237_58 => constants.%pattern_type.e3f095.2
// CHECK:STDOUT:   %x.patt.loc237_58.2 => constants.%x.patt.296
// CHECK:STDOUT:   %x.param_patt.loc237_53.2 => constants.%x.param_patt.000
// CHECK:STDOUT:   %pattern_type.loc237_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc237_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc237_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%U.67d, constants.%T.2ca) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%U.67d
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.5ded1f.2
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.3a5
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.993
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%T.2ca
// CHECK:STDOUT:   %T.as_type.loc243_60.1 => constants.%T.as_type.92e
// CHECK:STDOUT:   %pattern_type.loc243_58 => constants.%pattern_type.f6a7ed.2
// CHECK:STDOUT:   %x.patt.loc243_58.2 => constants.%x.patt.686
// CHECK:STDOUT:   %x.param_patt.loc243_53.2 => constants.%x.param_patt.653
// CHECK:STDOUT:   %pattern_type.loc243_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc243_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc243_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%U.67d, constants.%T.5ee) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%U.67d
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.1dc152.2
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.ba5
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.bf9
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%T.5ee
// CHECK:STDOUT:   %T.as_type.loc249_60.1 => constants.%T.as_type.a7d
// CHECK:STDOUT:   %pattern_type.loc249_58 => constants.%pattern_type.7c465d.2
// CHECK:STDOUT:   %x.patt.loc249_58.2 => constants.%x.patt.30a
// CHECK:STDOUT:   %x.param_patt.loc249_53.2 => constants.%x.param_patt.0ac
// CHECK:STDOUT:   %pattern_type.loc249_64 => constants.%pattern_type.51d1c4.4
// CHECK:STDOUT:   %y.param_patt.loc249_64.2 => constants.%y.param_patt.be3
// CHECK:STDOUT:   %y.patt.loc249_64.2 => constants.%y.patt.678
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%i16, constants.%AddAssignWith.facet.71f) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%i16
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.a9e
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.34c
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.844
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.71f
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
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.1d7
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.82a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.626
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.2fd
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.e4c
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.2fc
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int16.Op.4dca31.13
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int16.Op.4dca31.13
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%i16, constants.%SubAssignWith.facet.ca1) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%i16
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.758
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.2e5
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.c74
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.ca1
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
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.255
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.ecb
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.eec
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.c8e
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.b8b
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.21df
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int16.Op.4dca31.14
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int16.Op.4dca31.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%i16, constants.%MulAssignWith.facet.7dd) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%i16
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.111
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.fb8
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.f95
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.7dd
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
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.9ba
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.89a
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.719c
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.a6e
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.e9d
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.81e
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int16.Op.4dca31.15
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int16.Op.4dca31.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%i16, constants.%DivAssignWith.facet.d06) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%i16
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.f08
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.349
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.941
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.d06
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
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.678
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.fae
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.9e7
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.88c
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.18a
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.787
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int16.Op.4dca31.16
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int16.Op.4dca31.16
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%i16, constants.%ModAssignWith.facet.a92) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%i16
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.170
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.d5c
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.690
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.a92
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
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.2a4
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.725
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.5c7
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.25c
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.fdb
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.c25
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int16.Op.4dca31.17
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int16.Op.4dca31.17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%Int32, constants.%AddAssignWith.facet.be2) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%Int32
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.ca9
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.651
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.6bf
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.be2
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
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.7ae
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.c4c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fe3
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.8ce
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.824
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.17487e.1
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int32.Op.4dca31.12
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int32.Op.4dca31.12
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%Int32, constants.%SubAssignWith.facet.7ff) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%Int32
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.056
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.b23
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.5a3
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.7ff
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
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.cd6
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.2e9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.9a3
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.2ab
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.0e1
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.ebd70f.1
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int32.Op.4dca31.14
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int32.Op.4dca31.14
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%Int32, constants.%MulAssignWith.facet.63f) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%Int32
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.011
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.7ac
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.b5c
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.63f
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
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.295
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.cbc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.69b
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.dc7
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.fa9
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.636b34.1
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int32.Op.4dca31.15
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int32.Op.4dca31.15
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%Int32, constants.%DivAssignWith.facet.650) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%Int32
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.296
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.205
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.050
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.650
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
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.721
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.776
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.2e7
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.97b
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.bb6
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.45756b.1
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int32.Op.4dca31.16
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int32.Op.4dca31.16
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%Int32, constants.%ModAssignWith.facet.741) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%Int32
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.c48
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.404
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.0e8
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.741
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
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.b6a
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.7d0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.804
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.adb
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.917
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.773f24.1
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int32.Op.4dca31.17
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int32.Op.4dca31.17
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @AddAssignWith.loc225(constants.%Int32, constants.%AddAssignWith.facet.b80) {
// CHECK:STDOUT:   %U.patt.loc225_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc225_19.1 => constants.%Int32
// CHECK:STDOUT:   %AddAssignWith.type.loc225_50.1 => constants.%AddAssignWith.type.ca9
// CHECK:STDOUT:   %pattern_type.loc225_28 => constants.%pattern_type.651
// CHECK:STDOUT:   %T.patt.loc225_28.2 => constants.%T.patt.6bf
// CHECK:STDOUT:   %T.loc225_28.1 => constants.%AddAssignWith.facet.b80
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
// CHECK:STDOUT:   %require_complete.loc227 => constants.%complete_type.7ae
// CHECK:STDOUT:   %AddAssignWith.assoc_type => constants.%AddAssignWith.assoc_type.c4c
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.fe3
// CHECK:STDOUT:   %AddAssignWith.WithSelf.Op.type => constants.%AddAssignWith.WithSelf.Op.type.da1
// CHECK:STDOUT:   %.loc227_5.2 => constants.%.74b
// CHECK:STDOUT:   %AddAssignWith.lookup_impl_witness => constants.%custom_witness.17487e.2
// CHECK:STDOUT:   %impl.elem0.loc227_5.2 => constants.%Int64.Op.4dca31.2
// CHECK:STDOUT:   %specific_impl_fn.loc227_5.2 => constants.%Int64.Op.4dca31.2
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @SubAssignWith.loc231(constants.%Int32, constants.%SubAssignWith.facet.fc6) {
// CHECK:STDOUT:   %U.patt.loc231_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc231_19.1 => constants.%Int32
// CHECK:STDOUT:   %SubAssignWith.type.loc231_50.1 => constants.%SubAssignWith.type.056
// CHECK:STDOUT:   %pattern_type.loc231_28 => constants.%pattern_type.b23
// CHECK:STDOUT:   %T.patt.loc231_28.2 => constants.%T.patt.5a3
// CHECK:STDOUT:   %T.loc231_28.1 => constants.%SubAssignWith.facet.fc6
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
// CHECK:STDOUT:   %require_complete.loc233 => constants.%complete_type.cd6
// CHECK:STDOUT:   %SubAssignWith.assoc_type => constants.%SubAssignWith.assoc_type.2e9
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.9a3
// CHECK:STDOUT:   %SubAssignWith.WithSelf.Op.type => constants.%SubAssignWith.WithSelf.Op.type.c6c
// CHECK:STDOUT:   %.loc233_5.2 => constants.%.7ca
// CHECK:STDOUT:   %SubAssignWith.lookup_impl_witness => constants.%custom_witness.ebd70f.2
// CHECK:STDOUT:   %impl.elem0.loc233_5.2 => constants.%Int64.Op.4dca31.4
// CHECK:STDOUT:   %specific_impl_fn.loc233_5.2 => constants.%Int64.Op.4dca31.4
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @MulAssignWith.loc237(constants.%Int32, constants.%MulAssignWith.facet.516) {
// CHECK:STDOUT:   %U.patt.loc237_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc237_19.1 => constants.%Int32
// CHECK:STDOUT:   %MulAssignWith.type.loc237_50.1 => constants.%MulAssignWith.type.011
// CHECK:STDOUT:   %pattern_type.loc237_28 => constants.%pattern_type.7ac
// CHECK:STDOUT:   %T.patt.loc237_28.2 => constants.%T.patt.b5c
// CHECK:STDOUT:   %T.loc237_28.1 => constants.%MulAssignWith.facet.516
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
// CHECK:STDOUT:   %require_complete.loc239 => constants.%complete_type.295
// CHECK:STDOUT:   %MulAssignWith.assoc_type => constants.%MulAssignWith.assoc_type.cbc
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.69b
// CHECK:STDOUT:   %MulAssignWith.WithSelf.Op.type => constants.%MulAssignWith.WithSelf.Op.type.441
// CHECK:STDOUT:   %.loc239_5.2 => constants.%.0ba
// CHECK:STDOUT:   %MulAssignWith.lookup_impl_witness => constants.%custom_witness.636b34.2
// CHECK:STDOUT:   %impl.elem0.loc239_5.2 => constants.%Int64.Op.4dca31.5
// CHECK:STDOUT:   %specific_impl_fn.loc239_5.2 => constants.%Int64.Op.4dca31.5
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @DivAssignWith.loc243(constants.%Int32, constants.%DivAssignWith.facet.830) {
// CHECK:STDOUT:   %U.patt.loc243_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc243_19.1 => constants.%Int32
// CHECK:STDOUT:   %DivAssignWith.type.loc243_50.1 => constants.%DivAssignWith.type.296
// CHECK:STDOUT:   %pattern_type.loc243_28 => constants.%pattern_type.205
// CHECK:STDOUT:   %T.patt.loc243_28.2 => constants.%T.patt.050
// CHECK:STDOUT:   %T.loc243_28.1 => constants.%DivAssignWith.facet.830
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
// CHECK:STDOUT:   %require_complete.loc245 => constants.%complete_type.721
// CHECK:STDOUT:   %DivAssignWith.assoc_type => constants.%DivAssignWith.assoc_type.776
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.2e7
// CHECK:STDOUT:   %DivAssignWith.WithSelf.Op.type => constants.%DivAssignWith.WithSelf.Op.type.10c
// CHECK:STDOUT:   %.loc245_5.2 => constants.%.5d1
// CHECK:STDOUT:   %DivAssignWith.lookup_impl_witness => constants.%custom_witness.45756b.2
// CHECK:STDOUT:   %impl.elem0.loc245_5.2 => constants.%Int64.Op.4dca31.6
// CHECK:STDOUT:   %specific_impl_fn.loc245_5.2 => constants.%Int64.Op.4dca31.6
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @ModAssignWith.loc249(constants.%Int32, constants.%ModAssignWith.facet.ef6) {
// CHECK:STDOUT:   %U.patt.loc249_19.2 => constants.%U.patt.081
// CHECK:STDOUT:   %U.loc249_19.1 => constants.%Int32
// CHECK:STDOUT:   %ModAssignWith.type.loc249_50.1 => constants.%ModAssignWith.type.c48
// CHECK:STDOUT:   %pattern_type.loc249_28 => constants.%pattern_type.404
// CHECK:STDOUT:   %T.patt.loc249_28.2 => constants.%T.patt.0e8
// CHECK:STDOUT:   %T.loc249_28.1 => constants.%ModAssignWith.facet.ef6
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
// CHECK:STDOUT:   %require_complete.loc251 => constants.%complete_type.b6a
// CHECK:STDOUT:   %ModAssignWith.assoc_type => constants.%ModAssignWith.assoc_type.7d0
// CHECK:STDOUT:   %assoc0 => constants.%assoc0.804
// CHECK:STDOUT:   %ModAssignWith.WithSelf.Op.type => constants.%ModAssignWith.WithSelf.Op.type.253
// CHECK:STDOUT:   %.loc251_5.2 => constants.%.645
// CHECK:STDOUT:   %ModAssignWith.lookup_impl_witness => constants.%custom_witness.773f24.2
// CHECK:STDOUT:   %impl.elem0.loc251_5.2 => constants.%Int64.Op.4dca31.7
// CHECK:STDOUT:   %specific_impl_fn.loc251_5.2 => constants.%Int64.Op.4dca31.7
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestInc(constants.%T.595) {
// CHECK:STDOUT:   %T.patt.loc278_13.2 => constants.%T.patt.f32
// CHECK:STDOUT:   %T.loc278_13.1 => constants.%T.595
// CHECK:STDOUT:   %T.as_type.loc278_32.1 => constants.%T.as_type.0f6
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.71646f.2
// CHECK:STDOUT:   %x.patt.loc278_30.2 => constants.%x.patt.637
// CHECK:STDOUT:   %x.param_patt.loc278_25.2 => constants.%x.param_patt.457
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestDec(constants.%T.b4a) {
// CHECK:STDOUT:   %T.patt.loc284_13.2 => constants.%T.patt.ae7
// CHECK:STDOUT:   %T.loc284_13.1 => constants.%T.b4a
// CHECK:STDOUT:   %T.as_type.loc284_32.1 => constants.%T.as_type.3ab
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.8a6e32.2
// CHECK:STDOUT:   %x.patt.loc284_30.2 => constants.%x.patt.e68
// CHECK:STDOUT:   %x.param_patt.loc284_25.2 => constants.%x.param_patt.619
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Result, constants.%T.909) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Result
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Result.as_type
// CHECK:STDOUT:   %facet_type => constants.%facet_type.3ab
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.df6
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.cca
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%T.909
// CHECK:STDOUT:   %pattern_type.loc294_11 => constants.%pattern_type.7caed2.1
// CHECK:STDOUT:   %y.param_patt.loc294_11.2 => constants.%y.param_patt.e2e
// CHECK:STDOUT:   %y.patt.loc294_11.2 => constants.%y.patt.18f
// CHECK:STDOUT:   %T.as_type.loc294_24.1 => constants.%T.as_type.f20
// CHECK:STDOUT:   %pattern_type.loc294_22 => constants.%pattern_type.304
// CHECK:STDOUT:   %x.param_patt.loc294_22.2 => constants.%x.param_patt.677
// CHECK:STDOUT:   %x.patt.loc294_22.2 => constants.%x.patt.f07
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestInc(constants.%Inc.facet.296) {
// CHECK:STDOUT:   %T.patt.loc278_13.2 => constants.%T.patt.f32
// CHECK:STDOUT:   %T.loc278_13.1 => constants.%Inc.facet.296
// CHECK:STDOUT:   %T.as_type.loc278_32.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc278_30.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc278_25.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.357
// CHECK:STDOUT:   %Inc.WithSelf.Op.type => constants.%Inc.WithSelf.Op.type.b8e
// CHECK:STDOUT:   %.loc280_3.3 => constants.%.5ca
// CHECK:STDOUT:   %Inc.lookup_impl_witness => constants.%custom_witness.f3f8
// CHECK:STDOUT:   %impl.elem0.loc280_3.2 => constants.%Int32.Op.4dca31.18
// CHECK:STDOUT:   %specific_impl_fn.loc280_3.2 => constants.%Int32.Op.4dca31.18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestDec(constants.%Dec.facet.58f) {
// CHECK:STDOUT:   %T.patt.loc284_13.2 => constants.%T.patt.ae7
// CHECK:STDOUT:   %T.loc284_13.1 => constants.%Dec.facet.58f
// CHECK:STDOUT:   %T.as_type.loc284_32.1 => constants.%Int32
// CHECK:STDOUT:   %pattern_type => constants.%pattern_type.8b4
// CHECK:STDOUT:   %x.patt.loc284_30.2 => constants.%x.patt.d79
// CHECK:STDOUT:   %x.param_patt.loc284_25.2 => constants.%x.param_patt.0c7
// CHECK:STDOUT:
// CHECK:STDOUT: !definition:
// CHECK:STDOUT:   %require_complete => constants.%complete_type.357
// CHECK:STDOUT:   %Dec.WithSelf.Op.type => constants.%Dec.WithSelf.Op.type.23f
// CHECK:STDOUT:   %.loc286_3.3 => constants.%.3ae
// CHECK:STDOUT:   %Dec.lookup_impl_witness => constants.%custom_witness.b24
// CHECK:STDOUT:   %impl.elem0.loc286_3.2 => constants.%Int32.Op.4dca31.19
// CHECK:STDOUT:   %specific_impl_fn.loc286_3.2 => constants.%Int32.Op.4dca31.19
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Destroy.facet.2e3, constants.%facet_value.899) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Destroy.facet.2e3
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Int64
// CHECK:STDOUT:   %facet_type => constants.%facet_type.9c1
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.2d8
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.ce6
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%facet_value.899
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
// CHECK:STDOUT:   %Negate.facet.loc296_3.3 => constants.%Negate.facet.e9c
// CHECK:STDOUT:   %Negate.WithSelf.Op.type => constants.%Negate.WithSelf.Op.type.794
// CHECK:STDOUT:   %.loc296_3.5 => constants.%.c0ba
// CHECK:STDOUT:   %impl.elem1.loc296_3.2 => constants.%Int16.Op.4dca31.18
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2 => constants.%Int16.Op.4dca31.18
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: specific @TestNegate(constants.%Destroy.facet.467, constants.%facet_value.28f) {
// CHECK:STDOUT:   %Result.patt.loc292_9.2 => constants.%Result.patt
// CHECK:STDOUT:   %Result.loc292_9.1 => constants.%Destroy.facet.467
// CHECK:STDOUT:   %Result.as_type.loc293_33 => constants.%Int32
// CHECK:STDOUT:   %facet_type => constants.%facet_type.cfe
// CHECK:STDOUT:   %pattern_type.loc293 => constants.%pattern_type.78d
// CHECK:STDOUT:   %T.patt.loc293_4.2 => constants.%T.patt.46f
// CHECK:STDOUT:   %T.loc293_4.1 => constants.%facet_value.28f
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
// CHECK:STDOUT:   %Negate.facet.loc296_3.3 => constants.%Negate.facet.fc4
// CHECK:STDOUT:   %Negate.WithSelf.Op.type => constants.%Negate.WithSelf.Op.type.b39
// CHECK:STDOUT:   %.loc296_3.5 => constants.%.b15
// CHECK:STDOUT:   %impl.elem1.loc296_3.2 => constants.%Int32.Op.4dca31.20
// CHECK:STDOUT:   %specific_impl_fn.loc296_3.2 => constants.%Int32.Op.4dca31.20
// CHECK:STDOUT: }
// CHECK:STDOUT:
