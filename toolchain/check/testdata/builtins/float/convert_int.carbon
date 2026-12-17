// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/primitives.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/builtins/float/convert_int.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/builtins/float/convert_int.carbon
// CHECK:STDERR:        ╭─┤ min_prelude/parts/int.carbon:12:9
// CHECK:STDERR: ->     │   adapt MakeInt(N);
// CHECK:STDERR:        ·         ━━━━━┳━━━━
// CHECK:STDERR:        ·              ┗━━┫ error: integer type width of 0 is not positive
// CHECK:STDERR:        ·                 ┃        [IntWidthNotPositive]
// CHECK:STDERR:        ┆
// CHECK:STDERR:        ├─┤ fail_invalid_width.carbon
// CHECK:STDERR:        │ let unused a: Core.Int(0) = ConvertToInt(0).FromF64(1.0);
// CHECK:STDERR:        ·               ─────┬─────
// CHECK:STDERR:        ·                    ╰──┤ in monomorphization of `i0` here [ResolvingSpecificHere]
// CHECK:STDERR:        ·                    ╰────┤ in completion of type `i0` here [InTypeCompletion]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:

// --- float_to_int.carbon
library "[[@TEST_NAME]]";

fn ConvertF64ToI32(a: f64) -> i32 = "float.convert_int";
fn ConvertF64ToU32(a: f64) -> u32 = "float.convert_int";
fn ConvertFloatLiteralToI32(a: Core.FloatLiteral) -> i32 = "float.convert_int";
fn ConvertFloatLiteralToI64(a: Core.FloatLiteral) -> i64 = "float.convert_int";
fn ConvertFloatLiteralToU32(a: Core.FloatLiteral) -> u32 = "float.convert_int";
fn ConvertFloatLiteralToIntLiteral(a: Core.FloatLiteral) -> Core.IntLiteral = "float.convert_int";
fn ConvertF64ToIntLiteral(a: f64) -> Core.IntLiteral = "float.convert_int";

fn Negate(a: f64) -> f64 = "float.negate";
fn NegateLiteral(a: Core.FloatLiteral) -> Core.FloatLiteral = "float.negate";
fn Div(a: f64, b: f64) -> f64 = "float.div";

class Expect[T: type](N: T) {}
fn Test[T: type](generic N: T) -> Expect(N) { return {}; }

// --- identity.carbon
library "[[@TEST_NAME]]";
import library "float_to_int";

fn F() {
  Test(ConvertF64ToI32(0.0)) as Expect(0 as i32);
  Test(ConvertF64ToI32(1.0)) as Expect(1 as i32);
  Test(ConvertF64ToI32(Negate(1.0))) as Expect(-1 as i32);
  Test(ConvertF64ToI32(1.99)) as Expect(1 as i32);
  Test(ConvertF64ToI32(Negate(1.99))) as Expect(-1 as i32);
  Test(ConvertF64ToI32(2147483647.0)) as Expect(2147483647 as i32);
  Test(ConvertF64ToI32(Negate(2147483648.0))) as Expect(-2147483648 as i32);

  Test(ConvertF64ToU32(0.0)) as Expect(0 as u32);
  Test(ConvertF64ToU32(1.0)) as Expect(1 as u32);
  Test(ConvertF64ToU32(4294967295.0)) as Expect(4294967295 as u32);

  Test(ConvertFloatLiteralToI32(1.0)) as Expect(1 as i32);
  Test(ConvertFloatLiteralToI32(0.0)) as Expect(0 as i32);
  Test(ConvertFloatLiteralToI32(0.0e1000000000000000000000000000000000)) as Expect(0 as i32);
  Test(ConvertFloatLiteralToI32(1.0e-1000000000000000000000000000000000)) as Expect(0 as i32);

  Test(ConvertFloatLiteralToI32(0x1.0p4)) as Expect(16 as i32);
  Test(ConvertFloatLiteralToI32(0x3.4p4)) as Expect(52 as i32);
  Test(ConvertFloatLiteralToI32(0x1.0p-4)) as Expect(0 as i32);
  Test(ConvertFloatLiteralToI32(0x10.0p-2)) as Expect(4 as i32);

  Test(ConvertFloatLiteralToI32(0x1000000000000000000000000.0p-96)) as Expect(1 as i32);
  Test(ConvertFloatLiteralToI32(0x1000000000000000000000000.1p-96)) as Expect(1 as i32);
  Test(ConvertFloatLiteralToI32(0x0FFFFFFFFFFFFFFFFFFFFFFFF.Fp-96)) as Expect(0 as i32);

  Test(ConvertFloatLiteralToI32(100000000000000000000000000000000000000000000000000.0e-50)) as Expect(1 as i32);
  Test(ConvertFloatLiteralToI32(100000000000000000000000000000000000000000000000000.1e-50)) as Expect(1 as i32);
  Test(ConvertFloatLiteralToI32(99999999999999999999999999999999999999999999999999.9e-50)) as Expect(0 as i32);

  Test(ConvertFloatLiteralToI32(214748364.7e1)) as Expect(2147483647 as i32);
  Test(ConvertFloatLiteralToI32(21474.83647e5)) as Expect(2147483647 as i32);
  Test(ConvertFloatLiteralToI32(0x7FFF.FFFFp16)) as Expect(2147483647 as i32);
  Test(ConvertFloatLiteralToI32(1.0e9)) as Expect(1000000000 as i32);
  Test(ConvertFloatLiteralToI32(0x1.0p30)) as Expect(1073741824 as i32);

  Test(ConvertFloatLiteralToU32(0x8000.0000p16)) as Expect(2147483648 as u32);
  Test(ConvertFloatLiteralToU32(4.0e9)) as Expect(4000000000 as u32);
  Test(ConvertFloatLiteralToU32(0x1.0p31)) as Expect(2147483648 as u32);

  Test(ConvertFloatLiteralToIntLiteral(1.0)) as Expect(1);
  Test(ConvertFloatLiteralToIntLiteral(0.0)) as Expect(0);
  Test(ConvertFloatLiteralToIntLiteral(0.0e1000000000000000000000000000000000)) as Expect(0);
  Test(ConvertFloatLiteralToIntLiteral(1.0e-1000000000000000000000000000000000)) as Expect(0);

  Test(ConvertFloatLiteralToIntLiteral(0x1.0p8)) as Expect(256);
  Test(ConvertFloatLiteralToIntLiteral(0x1.0p-8)) as Expect(0);

  Test(ConvertFloatLiteralToIntLiteral(0x1000000000000000000000000.0p-96)) as Expect(1);
  Test(ConvertFloatLiteralToIntLiteral(0x1000000000000000000000000.1p-96)) as Expect(1);
  Test(ConvertFloatLiteralToIntLiteral(0x0FFFFFFFFFFFFFFFFFFFFFFFF.Fp-96)) as Expect(0);

  Test(ConvertFloatLiteralToIntLiteral(100000000000000000000000000000000000000000000000000.0e-50)) as Expect(1);
  Test(ConvertFloatLiteralToIntLiteral(100000000000000000000000000000000000000000000000000.1e-50)) as Expect(1);
  Test(ConvertFloatLiteralToIntLiteral(99999999999999999999999999999999999999999999999999.9e-50)) as Expect(0);

  Test(ConvertF64ToIntLiteral(1.0)) as Expect(1);
  Test(ConvertF64ToIntLiteral(Negate(1.0))) as Expect(-1);

  Test(ConvertFloatLiteralToI32(NegateLiteral(0.0))) as Expect(0 as i32);
  Test(ConvertFloatLiteralToI32(NegateLiteral(1.99))) as Expect(-1 as i32);
  Test(ConvertFloatLiteralToI32(NegateLiteral(2147483648.0))) as Expect(-2147483648 as i32);
  Test(ConvertFloatLiteralToI32(NegateLiteral(2147483648.9))) as Expect(-2147483648 as i32);
  Test(ConvertFloatLiteralToI32(NegateLiteral(1.0e9))) as Expect(-1000000000 as i32);
  Test(ConvertFloatLiteralToI32(NegateLiteral(0x1.0p31))) as Expect(-2147483648 as i32);
  Test(ConvertFloatLiteralToI64(NegateLiteral(0x8000_0000_0000_0000.0p0))) as
      Expect(-9223372036854775808 as i64);
  Test(ConvertFloatLiteralToU32(NegateLiteral(0.0))) as Expect(0 as u32);
  Test(ConvertFloatLiteralToU32(NegateLiteral(0.5))) as Expect(0 as u32);
  Test(ConvertFloatLiteralToU32(NegateLiteral(0.9))) as Expect(0 as u32);
  Test(ConvertFloatLiteralToIntLiteral(NegateLiteral(0.0))) as Expect(0);
  Test(ConvertFloatLiteralToIntLiteral(NegateLiteral(123.45))) as Expect(-123);
}

// --- fail_invalid_width.carbon
library "[[@TEST_NAME]]";

class ConvertToInt(N: Core.IntLiteral) {
  fn FromF64(a: f64) -> Core.Int(N) = "float.convert_int";
  fn FromFloatLiteral(a: Core.FloatLiteral) -> Core.Int(N) =
      "float.convert_int";
}

// Each conversion to the invalid type `Core.Int(0)` produces an error value.
// The only diagnostic is the one for the invalid bit width.
//@dump-sem-ir-begin
let unused a: Core.Int(0) = ConvertToInt(0).FromF64(1.0);
let unused b: Core.Int(0) = ConvertToInt(0).FromFloatLiteral(1.0);
//@dump-sem-ir-end

// --- fail_overflow.carbon
library "[[@TEST_NAME]]";
import library "float_to_int";

//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:21
// CHECK:STDERR: ->     │ let overflow: i32 = ConvertF64ToI32(2147483648.0);
// CHECK:STDERR:        ·                     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                     ┗━━┫ error: floating-point value 2147483648 too large for
// CHECK:STDERR:        ·                        ┃        integer type `i32`
// CHECK:STDERR:        ·                        ┃        [FloatTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let overflow: i32 = ConvertF64ToI32(2147483648.0);

// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:22
// CHECK:STDERR: ->     │ let underflow: i32 = ConvertF64ToI32(Negate(2147483649.0));
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: floating-point value -2147483649 too large for
// CHECK:STDERR:        ·                         ┃        integer type `i32`
// CHECK:STDERR:        ·                         ┃        [FloatTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let underflow: i32 = ConvertF64ToI32(Negate(2147483649.0));

// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:25
// CHECK:STDERR: ->     │ let unsigned_neg: u32 = ConvertF64ToU32(Negate(1.0));
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: floating-point value -1 too large for
// CHECK:STDERR:        ·                            ┃        integer type `u32`
// CHECK:STDERR:        ·                            ┃        [FloatTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let unsigned_neg: u32 = ConvertF64ToU32(Negate(1.0));

// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:29
// CHECK:STDERR: ->     │ let literal_overflow: i32 = ConvertFloatLiteralToI32(2147483648.0);
// CHECK:STDERR:        ·                             ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                             ┗━━┫ error: floating-point value 21474836480*10^-1
// CHECK:STDERR:        ·                                ┃        too large for integer type `i32`
// CHECK:STDERR:        ·                                ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow: i32 = ConvertFloatLiteralToI32(2147483648.0);

// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:35
// CHECK:STDERR: ->     │ let giant_literal_overflow: i32 = ConvertFloatLiteralToI32(1.0e1000000);
// CHECK:STDERR:        ·                                   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                   ┗━━┫ error: floating-point value 10*10^999999
// CHECK:STDERR:        ·                                      ┃        too large for integer type `i32`
// CHECK:STDERR:        ·                                      ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let giant_literal_overflow: i32 = ConvertFloatLiteralToI32(1.0e1000000);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+11]]:62
// CHECK:STDERR: ->     │ ...overflow: Core.IntLiteral = ConvertFloatLiteralToIntLiteral(1.0e10000000);
// CHECK:STDERR:        ·                                ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                ┗━━┫ error: floating-point value 10*10^9999999
// CHECK:STDERR:        ·                                   ┃        too large to convert: result would be
// CHECK:STDERR:        ·                                   ┃        an integer whose width is greater
// CHECK:STDERR:        ·                                   ┃        than the maximum supported width of
// CHECK:STDERR:        ·                                   ┃        8388608
// CHECK:STDERR:        ·                                   ┃        [RealLiteralTooLargeForUnsizedInt]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let giant_literal_to_int_literal_overflow: Core.IntLiteral = ConvertFloatLiteralToIntLiteral(1.0e10000000);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:44
// CHECK:STDERR: ->     │ ...l_overflow: i32 = ConvertFloatLiteralToI32(1.0e100000000000000000000000000...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                         ┃        10*10^999999999999999999999999999999999 too
// CHECK:STDERR:        ·                         ┃        large for integer type `i32`
// CHECK:STDERR:        ·                         ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let giant_exponent_literal_overflow: i32 = ConvertFloatLiteralToI32(1.0e1000000000000000000000000000000000);

//
//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+11]]:71
// CHECK:STDERR: ->     │ ...Core.IntLiteral = ConvertFloatLiteralToIntLiteral(1.0e10000000000000000000...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                         ┃        10*10^999999999999999999999999999999999 too
// CHECK:STDERR:        ·                         ┃        large to convert: result would be an integer
// CHECK:STDERR:        ·                         ┃        whose width is greater than the maximum
// CHECK:STDERR:        ·                         ┃        supported width of 8388608
// CHECK:STDERR:        ·                         ┃        [RealLiteralTooLargeForUnsizedInt]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let giant_exponent_literal_to_int_literal_overflow: Core.IntLiteral = ConvertFloatLiteralToIntLiteral(1.0e1000000000000000000000000000000000);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:44
// CHECK:STDERR: ->     │ ...al_overflow_large_mantissa: i32 = ConvertFloatLiteralToI32(214748364.8e1);
// CHECK:STDERR:        ·                                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                      ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                         ┃        2147483648*10^0 too large for
// CHECK:STDERR:        ·                                         ┃        integer type `i32`
// CHECK:STDERR:        ·                                         ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_large_mantissa: i32 = ConvertFloatLiteralToI32(214748364.8e1);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:42
// CHECK:STDERR: ->     │ ...eral_overflow_med_mantissa: i32 = ConvertFloatLiteralToI32(21474.83648e5);
// CHECK:STDERR:        ·                                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                      ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                         ┃        2147483648*10^0 too large for
// CHECK:STDERR:        ·                                         ┃        integer type `i32`
// CHECK:STDERR:        ·                                         ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_med_mantissa: i32 = ConvertFloatLiteralToI32(21474.83648e5);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:46
// CHECK:STDERR: ->     │ ...overflow_hex_med_mantissa: i32 = ConvertFloatLiteralToI32(0x8000.0000p16);
// CHECK:STDERR:        ·                                     ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                     ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                        ┃        2147483648*2^0 too large for
// CHECK:STDERR:        ·                                        ┃        integer type `i32`
// CHECK:STDERR:        ·                                        ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_hex_med_mantissa: i32 = ConvertFloatLiteralToI32(0x8000.0000p16);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:44
// CHECK:STDERR: ->     │ let literal_overflow_small_mantissa: i32 = ConvertFloatLiteralToI32(1.0e10);
// CHECK:STDERR:        ·                                            ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                            ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                               ┃        10*10^9 too large for
// CHECK:STDERR:        ·                                               ┃        integer type `i32`
// CHECK:STDERR:        ·                                               ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_small_mantissa: i32 = ConvertFloatLiteralToI32(1.0e10);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:48
// CHECK:STDERR: ->     │ ...ral_overflow_bin_small_mantissa: i32 = ConvertFloatLiteralToI32(0x1.0p31);
// CHECK:STDERR:        ·                                           ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                           ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                              ┃        16*2^27 too large for
// CHECK:STDERR:        ·                                              ┃        integer type `i32`
// CHECK:STDERR:        ·                                              ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_bin_small_mantissa: i32 = ConvertFloatLiteralToI32(0x1.0p31);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:42
// CHECK:STDERR: ->     │ let literal_overflow_unsigned_neg: u32 = ConvertFloatLiteralToU32(5.0e9);
// CHECK:STDERR:        ·                                          ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                          ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                             ┃        50*10^8 too large for
// CHECK:STDERR:        ·                                             ┃        integer type `u32`
// CHECK:STDERR:        ·                                             ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_unsigned_neg: u32 = ConvertFloatLiteralToU32(5.0e9);

//
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:46
// CHECK:STDERR: ->     │ let literal_overflow_bin_unsigned_neg: u32 = ConvertFloatLiteralToU32(0x1.0p32);
// CHECK:STDERR:        ·                                              ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                              ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                                                 ┃        16*2^28 too large for
// CHECK:STDERR:        ·                                                 ┃        integer type `u32`
// CHECK:STDERR:        ·                                                 ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_overflow_bin_unsigned_neg: u32 = ConvertFloatLiteralToU32(0x1.0p32);
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:34
// CHECK:STDERR: ->     │ ...nderflow_i32: i32 = ConvertFloatLiteralToI32(NegateLiteral(2147483649.0));
// CHECK:STDERR:        ·                        ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: floating-point value -21474836490*10^-1 too
// CHECK:STDERR:        ·                           ┃        large for integer type `i32`
// CHECK:STDERR:        ·                           ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_underflow_i32: i32 = ConvertFloatLiteralToI32(NegateLiteral(2147483649.0));
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+9]]:34
// CHECK:STDERR: ->     │ ...erflow_i64: i64 = ConvertFloatLiteralToI64(NegateLiteral(0x8000_0000_0000_...
// CHECK:STDERR:        ·                      ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                      ┗━━┫ error: floating-point value
// CHECK:STDERR:        ·                         ┃        -147573952589676412944*2^-4 too large for
// CHECK:STDERR:        ·                         ┃        integer type `i64`
// CHECK:STDERR:        ·                         ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_underflow_i64: i64 = ConvertFloatLiteralToI64(NegateLiteral(0x8000_0000_0000_0001.0p0));
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:28
// CHECK:STDERR: ->     │ let literal_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(1.0));
// CHECK:STDERR:        ·                            ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                            ┗━━┫ error: floating-point value -10*10^-1 too large
// CHECK:STDERR:        ·                               ┃        for integer type `u32`
// CHECK:STDERR:        ·                               ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(1.0));
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:32
// CHECK:STDERR: ->     │ let literal_mid_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(100.0));
// CHECK:STDERR:        ·                                ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                                ┗━━┫ error: floating-point value -1000*10^-1 too
// CHECK:STDERR:        ·                                   ┃        large for integer type `u32`
// CHECK:STDERR:        ·                                   ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_mid_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(100.0));
// CHECK:STDERR:        ╭─┤ fail_overflow.carbon:[[@LINE+8]]:34
// CHECK:STDERR: ->     │ ...giant_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(1.0e1000000));
// CHECK:STDERR:        ·                         ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                         ┗━━┫ error: floating-point value -10*10^999999 too large
// CHECK:STDERR:        ·                            ┃        for integer type `u32`
// CHECK:STDERR:        ·                            ┃        [RealLiteralTooLargeForIntType]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let literal_giant_neg_u32: u32 = ConvertFloatLiteralToU32(NegateLiteral(1.0e1000000));
//@dump-sem-ir-end

// --- fail_nan_inf.carbon
library "[[@TEST_NAME]]";
import library "float_to_int";

//@dump-sem-ir-begin
// CHECK:STDERR:        ╭─┤ fail_nan_inf.carbon:[[@LINE+7]]:20
// CHECK:STDERR: ->     │ let nan_val: i32 = ConvertF64ToI32(Div(0.0, 0.0));
// CHECK:STDERR:        ·                    ━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                             ┗━━┫ error: cannot convert NaN to integer type `i32`
// CHECK:STDERR:        ·                                ┃        [FloatNaNConvertedToInt]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let nan_val: i32 = ConvertF64ToI32(Div(0.0, 0.0));

// CHECK:STDERR:        ╭─┤ fail_nan_inf.carbon:[[@LINE+7]]:20
// CHECK:STDERR: ->     │ let inf_val: i32 = ConvertF64ToI32(Div(1.0, 0.0));
// CHECK:STDERR:        ·                    ━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━
// CHECK:STDERR:        ·                        ┗━━┫ error: cannot convert infinity to integer type `i32`
// CHECK:STDERR:        ·                           ┃        [FloatInfinityConvertedToInt]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let inf_val: i32 = ConvertF64ToI32(Div(1.0, 0.0));
//@dump-sem-ir-end

// CHECK:STDOUT: --- fail_invalid_width.carbon = $fail_invalid_width
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %ConvertToInt.type: type = parameterized_class_name_type @ConvertToInt [concrete]
// CHECK:STDOUT:   %ConvertToInt.generic: %ConvertToInt.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %Float.type: type = parameterized_class_name_type @Float [concrete]
// CHECK:STDOUT:   %Float.generic: %Float.type = struct_value () [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %Int.type: type = parameterized_class_name_type @Int [concrete]
// CHECK:STDOUT:   %Int.generic: %Int.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_0: Core.IntLiteral = int_value 0 [concrete]
// CHECK:STDOUT:   %i0: type = class_type @Int, @Int(%int_0) [concrete]
// CHECK:STDOUT:   %pattern_type.4ed: type = pattern_type %i0 [concrete]
// CHECK:STDOUT:   %a.patt.462: %pattern_type.4ed = value_binding_pattern a [concrete]
// CHECK:STDOUT:   %ConvertToInt.cf9: type = class_type @ConvertToInt, @ConvertToInt(%int_0) [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromF64.type.cf5: type = fn_type @ConvertToInt.FromF64, @ConvertToInt(%int_0) [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromF64.509: %ConvertToInt.FromF64.type.cf5 = struct_value () [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromFloatLiteral.type.195: type = fn_type @ConvertToInt.FromFloatLiteral, @ConvertToInt(%int_0) [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromFloatLiteral.11e: %ConvertToInt.FromFloatLiteral.type.195 = struct_value () [concrete]
// CHECK:STDOUT:   %float.6daae3.1: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromF64.specific_fn: <specific function> = specific_function %ConvertToInt.FromF64.509, @ConvertToInt.FromF64(%int_0) [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound: <bound method> = bound_method %float.6daae3.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method: <bound method> = bound_method %float.6daae3.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %b.patt: %pattern_type.4ed = value_binding_pattern b [concrete]
// CHECK:STDOUT:   %float.6daae3.2: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %ConvertToInt.FromFloatLiteral.specific_fn: <specific function> = specific_function %ConvertToInt.FromFloatLiteral.11e, @ConvertToInt.FromFloatLiteral(%int_0) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .IntLiteral = %Core.IntLiteral
// CHECK:STDOUT:     .Float = %Core.Float
// CHECK:STDOUT:     .Int = %Core.Int
// CHECK:STDOUT:     .FloatLiteral = %Core.FloatLiteral
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.IntLiteral: type = import_ref Core//prelude/parts/int_literal, IntLiteral, loaded [concrete = Core.IntLiteral]
// CHECK:STDOUT:   %Core.Float: %Float.type = import_ref Core//prelude/parts/float, Float, loaded [concrete = constants.%Float.generic]
// CHECK:STDOUT:   %Core.Int: %Int.type = import_ref Core//prelude/parts/int, Int, loaded [concrete = constants.%Int.generic]
// CHECK:STDOUT:   %Core.FloatLiteral: type = import_ref Core//prelude/parts/float_literal, FloatLiteral, loaded [concrete = Core.FloatLiteral]
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %.loc12: type = splice_block %i0.loc12 [concrete = constants.%i0] {
// CHECK:STDOUT:     %Core.ref.loc12: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %Int.ref.loc12: %Int.type = name_ref Int, imports.%Core.Int [concrete = constants.%Int.generic]
// CHECK:STDOUT:     %int_0.loc12: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:     %i0.loc12: type = class_type @Int, @Int(constants.%int_0) [concrete = constants.%i0]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a: %i0 = wrapper_binding a, @__global_init.%.loc12_56.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.4ed = value_binding_pattern a [concrete = constants.%a.patt.462]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc13: type = splice_block %i0.loc13 [concrete = constants.%i0] {
// CHECK:STDOUT:     %Core.ref.loc13: <namespace> = name_ref Core, imports.%Core [concrete = imports.%Core]
// CHECK:STDOUT:     %Int.ref.loc13: %Int.type = name_ref Int, imports.%Core.Int [concrete = constants.%Int.generic]
// CHECK:STDOUT:     %int_0.loc13: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:     %i0.loc13: type = class_type @Int, @Int(constants.%int_0) [concrete = constants.%i0]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %b: %i0 = wrapper_binding b, @__global_init.%.loc13_65.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %b.patt: %pattern_type.4ed = value_binding_pattern b [concrete = constants.%b.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %ConvertToInt.ref.loc12: %ConvertToInt.type = name_ref ConvertToInt, file.%ConvertToInt.decl [concrete = constants.%ConvertToInt.generic]
// CHECK:STDOUT:   %int_0.loc12: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %ConvertToInt.loc12: type = class_type @ConvertToInt, @ConvertToInt(constants.%int_0) [concrete = constants.%ConvertToInt.cf9]
// CHECK:STDOUT:   %.loc12_44: %ConvertToInt.FromF64.type.cf5 = specific_constant @ConvertToInt.%ConvertToInt.FromF64.decl, @ConvertToInt(constants.%int_0) [concrete = constants.%ConvertToInt.FromF64.509]
// CHECK:STDOUT:   %FromF64.ref: %ConvertToInt.FromF64.type.cf5 = name_ref FromF64, %.loc12_44 [concrete = constants.%ConvertToInt.FromF64.509]
// CHECK:STDOUT:   %float.loc12: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.6daae3.1]
// CHECK:STDOUT:   %ConvertToInt.FromF64.specific_fn: <specific function> = specific_function %FromF64.ref, @ConvertToInt.FromF64(constants.%int_0) [concrete = constants.%ConvertToInt.FromF64.specific_fn]
// CHECK:STDOUT:   %impl.elem0: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc12_53.1: <bound method> = bound_method %float.loc12, %impl.elem0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound]
// CHECK:STDOUT:   %specific_fn: <specific function> = specific_function %impl.elem0, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc12_53.2: <bound method> = bound_method %float.loc12, %specific_fn [concrete = constants.%bound_method]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call: init %f64.761 = call %bound_method.loc12_53.2(%float.loc12) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc12_53.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc12_53.2: %f64.761 = converted %float.loc12, %.loc12_53.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %ConvertToInt.FromF64.call: init %i0 = call %ConvertToInt.FromF64.specific_fn(%.loc12_53.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc12_56.1: %i0 = value_of_initializer %ConvertToInt.FromF64.call [concrete = <error>]
// CHECK:STDOUT:   %.loc12_56.2: %i0 = converted %ConvertToInt.FromF64.call, %.loc12_56.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertToInt.ref.loc13: %ConvertToInt.type = name_ref ConvertToInt, file.%ConvertToInt.decl [concrete = constants.%ConvertToInt.generic]
// CHECK:STDOUT:   %int_0.loc13: Core.IntLiteral = int_value 0 [concrete = constants.%int_0]
// CHECK:STDOUT:   %ConvertToInt.loc13: type = class_type @ConvertToInt, @ConvertToInt(constants.%int_0) [concrete = constants.%ConvertToInt.cf9]
// CHECK:STDOUT:   %.loc13_44: %ConvertToInt.FromFloatLiteral.type.195 = specific_constant @ConvertToInt.%ConvertToInt.FromFloatLiteral.decl, @ConvertToInt(constants.%int_0) [concrete = constants.%ConvertToInt.FromFloatLiteral.11e]
// CHECK:STDOUT:   %FromFloatLiteral.ref: %ConvertToInt.FromFloatLiteral.type.195 = name_ref FromFloatLiteral, %.loc13_44 [concrete = constants.%ConvertToInt.FromFloatLiteral.11e]
// CHECK:STDOUT:   %float.loc13: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.6daae3.2]
// CHECK:STDOUT:   %ConvertToInt.FromFloatLiteral.specific_fn: <specific function> = specific_function %FromFloatLiteral.ref, @ConvertToInt.FromFloatLiteral(constants.%int_0) [concrete = constants.%ConvertToInt.FromFloatLiteral.specific_fn]
// CHECK:STDOUT:   %ConvertToInt.FromFloatLiteral.call: init %i0 = call %ConvertToInt.FromFloatLiteral.specific_fn(%float.loc13) [concrete = <error>]
// CHECK:STDOUT:   %.loc13_65.1: %i0 = value_of_initializer %ConvertToInt.FromFloatLiteral.call [concrete = <error>]
// CHECK:STDOUT:   %.loc13_65.2: %i0 = converted %ConvertToInt.FromFloatLiteral.call, %.loc13_65.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_overflow.carbon = $fail_overflow
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %Int.type: type = parameterized_class_name_type @Int [concrete]
// CHECK:STDOUT:   %Int.generic: %Int.type = struct_value () [concrete]
// CHECK:STDOUT:   %pattern_type.dc0: type = pattern_type Core.IntLiteral [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %overflow.patt: %pattern_type.d94 = value_binding_pattern overflow [concrete]
// CHECK:STDOUT:   %ConvertF64ToI32.type: type = fn_type @ConvertF64ToI32 [concrete]
// CHECK:STDOUT:   %ConvertF64ToI32: %ConvertF64ToI32.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %float.b5213c.1: Core.FloatLiteral = float_literal_value 21474836480e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.0ff: type = generic_interface_type @ImplicitAs [concrete]
// CHECK:STDOUT:   %ImplicitAs.generic: %ImplicitAs.type.0ff = struct_value () [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.50f: <bound method> = bound_method %float.b5213c.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method.8c9: <bound method> = bound_method %float.b5213c.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.ab7: %f64.761 = float_value 2147483648 [concrete]
// CHECK:STDOUT:   %underflow.patt: %pattern_type.d94 = value_binding_pattern underflow [concrete]
// CHECK:STDOUT:   %Negate.type: type = fn_type @Negate [concrete]
// CHECK:STDOUT:   %Negate: %Negate.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.2d51dd.1: Core.FloatLiteral = float_literal_value 21474836490e-1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.faa: <bound method> = bound_method %float.2d51dd.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.0c8: <bound method> = bound_method %float.2d51dd.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.8e0: %f64.761 = float_value 2147483649 [concrete]
// CHECK:STDOUT:   %float.5e1: %f64.761 = float_value -2147483649 [concrete]
// CHECK:STDOUT:   %UInt.type: type = parameterized_class_name_type @UInt [concrete]
// CHECK:STDOUT:   %UInt.generic: %UInt.type = struct_value () [concrete]
// CHECK:STDOUT:   %u32: type = class_type @UInt, @UInt(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.129: type = pattern_type %u32 [concrete]
// CHECK:STDOUT:   %unsigned_neg.patt: %pattern_type.129 = value_binding_pattern unsigned_neg [concrete]
// CHECK:STDOUT:   %ConvertF64ToU32.type: type = fn_type @ConvertF64ToU32 [concrete]
// CHECK:STDOUT:   %ConvertF64ToU32: %ConvertF64ToU32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.2493bc.1: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0: <bound method> = bound_method %float.2493bc.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.448: <bound method> = bound_method %float.2493bc.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %float.c4b: %f64.761 = float_value -1 [concrete]
// CHECK:STDOUT:   %literal_overflow.patt: %pattern_type.d94 = value_binding_pattern literal_overflow [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.type: type = fn_type @ConvertFloatLiteralToI32 [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32: %ConvertFloatLiteralToI32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.b5213c.2: Core.FloatLiteral = float_literal_value 21474836480e-1 [concrete]
// CHECK:STDOUT:   %giant_literal_overflow.patt: %pattern_type.d94 = value_binding_pattern giant_literal_overflow [concrete]
// CHECK:STDOUT:   %float.5ca594.1: Core.FloatLiteral = float_literal_value 10e999999 [concrete]
// CHECK:STDOUT:   %giant_literal_to_int_literal_overflow.patt: %pattern_type.dc0 = value_binding_pattern giant_literal_to_int_literal_overflow [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral.type: type = fn_type @ConvertFloatLiteralToIntLiteral [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral: %ConvertFloatLiteralToIntLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.026: Core.FloatLiteral = float_literal_value 10e9999999 [concrete]
// CHECK:STDOUT:   %giant_exponent_literal_overflow.patt: %pattern_type.d94 = value_binding_pattern giant_exponent_literal_overflow [concrete]
// CHECK:STDOUT:   %float.060454.1: Core.FloatLiteral = float_literal_value 10e999999999999999999999999999999999 [concrete]
// CHECK:STDOUT:   %giant_exponent_literal_to_int_literal_overflow.patt: %pattern_type.dc0 = value_binding_pattern giant_exponent_literal_to_int_literal_overflow [concrete]
// CHECK:STDOUT:   %float.060454.2: Core.FloatLiteral = float_literal_value 10e999999999999999999999999999999999 [concrete]
// CHECK:STDOUT:   %literal_overflow_large_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_large_mantissa [concrete]
// CHECK:STDOUT:   %float.3b862d.1: Core.FloatLiteral = float_literal_value 2147483648e0 [concrete]
// CHECK:STDOUT:   %literal_overflow_med_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_med_mantissa [concrete]
// CHECK:STDOUT:   %float.3b862d.2: Core.FloatLiteral = float_literal_value 2147483648e0 [concrete]
// CHECK:STDOUT:   %literal_overflow_hex_med_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_hex_med_mantissa [concrete]
// CHECK:STDOUT:   %float.3a3: Core.FloatLiteral = float_literal_value 2147483648p0 [concrete]
// CHECK:STDOUT:   %literal_overflow_small_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_small_mantissa [concrete]
// CHECK:STDOUT:   %float.186: Core.FloatLiteral = float_literal_value 10e9 [concrete]
// CHECK:STDOUT:   %literal_overflow_bin_small_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_bin_small_mantissa [concrete]
// CHECK:STDOUT:   %float.7fc: Core.FloatLiteral = float_literal_value 16p27 [concrete]
// CHECK:STDOUT:   %literal_overflow_unsigned_neg.patt: %pattern_type.129 = value_binding_pattern literal_overflow_unsigned_neg [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.type: type = fn_type @ConvertFloatLiteralToU32 [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32: %ConvertFloatLiteralToU32.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.30f: Core.FloatLiteral = float_literal_value 50e8 [concrete]
// CHECK:STDOUT:   %literal_overflow_bin_unsigned_neg.patt: %pattern_type.129 = value_binding_pattern literal_overflow_bin_unsigned_neg [concrete]
// CHECK:STDOUT:   %float.208: Core.FloatLiteral = float_literal_value 16p28 [concrete]
// CHECK:STDOUT:   %literal_underflow_i32.patt: %pattern_type.d94 = value_binding_pattern literal_underflow_i32 [concrete]
// CHECK:STDOUT:   %NegateLiteral.type: type = fn_type @NegateLiteral [concrete]
// CHECK:STDOUT:   %NegateLiteral: %NegateLiteral.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.2d51dd.2: Core.FloatLiteral = float_literal_value 21474836490e-1 [concrete]
// CHECK:STDOUT:   %float.4aa: Core.FloatLiteral = float_literal_value -21474836490e-1 [concrete]
// CHECK:STDOUT:   %i64: type = class_type @Int, @Int(%int_64) [concrete]
// CHECK:STDOUT:   %pattern_type.c0e: type = pattern_type %i64 [concrete]
// CHECK:STDOUT:   %literal_underflow_i64.patt: %pattern_type.c0e = value_binding_pattern literal_underflow_i64 [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToI64.type: type = fn_type @ConvertFloatLiteralToI64 [concrete]
// CHECK:STDOUT:   %ConvertFloatLiteralToI64: %ConvertFloatLiteralToI64.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.f9f: Core.FloatLiteral = float_literal_value 147573952589676412944p-4 [concrete]
// CHECK:STDOUT:   %float.462: Core.FloatLiteral = float_literal_value -147573952589676412944p-4 [concrete]
// CHECK:STDOUT:   %literal_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_neg_u32 [concrete]
// CHECK:STDOUT:   %float.2493bc.2: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %float.377: Core.FloatLiteral = float_literal_value -10e-1 [concrete]
// CHECK:STDOUT:   %literal_mid_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_mid_neg_u32 [concrete]
// CHECK:STDOUT:   %float.c09: Core.FloatLiteral = float_literal_value 1000e-1 [concrete]
// CHECK:STDOUT:   %float.d3d: Core.FloatLiteral = float_literal_value -1000e-1 [concrete]
// CHECK:STDOUT:   %literal_giant_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_giant_neg_u32 [concrete]
// CHECK:STDOUT:   %float.5ca594.2: Core.FloatLiteral = float_literal_value 10e999999 [concrete]
// CHECK:STDOUT:   %float.0cb: Core.FloatLiteral = float_literal_value -10e999999 [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.ConvertF64ToI32: %ConvertF64ToI32.type = import_ref Main//float_to_int, ConvertF64ToI32, loaded [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %Main.ConvertF64ToU32: %ConvertF64ToU32.type = import_ref Main//float_to_int, ConvertF64ToU32, loaded [concrete = constants.%ConvertF64ToU32]
// CHECK:STDOUT:   %Main.ConvertFloatLiteralToI32: %ConvertFloatLiteralToI32.type = import_ref Main//float_to_int, ConvertFloatLiteralToI32, loaded [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %Main.ConvertFloatLiteralToI64: %ConvertFloatLiteralToI64.type = import_ref Main//float_to_int, ConvertFloatLiteralToI64, loaded [concrete = constants.%ConvertFloatLiteralToI64]
// CHECK:STDOUT:   %Main.ConvertFloatLiteralToU32: %ConvertFloatLiteralToU32.type = import_ref Main//float_to_int, ConvertFloatLiteralToU32, loaded [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %Main.ConvertFloatLiteralToIntLiteral: %ConvertFloatLiteralToIntLiteral.type = import_ref Main//float_to_int, ConvertFloatLiteralToIntLiteral, loaded [concrete = constants.%ConvertFloatLiteralToIntLiteral]
// CHECK:STDOUT:   %Main.Negate: %Negate.type = import_ref Main//float_to_int, Negate, loaded [concrete = constants.%Negate]
// CHECK:STDOUT:   %Main.NegateLiteral: %NegateLiteral.type = import_ref Main//float_to_int, NegateLiteral, loaded [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %Core.048aa3.1: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .Int = %Core.Int
// CHECK:STDOUT:     .ImplicitAs = %Core.ImplicitAs
// CHECK:STDOUT:     .UInt = %Core.UInt
// CHECK:STDOUT:     .IntLiteral = %Core.IntLiteral
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.Int: %Int.type = import_ref Core//prelude/parts/int, Int, loaded [concrete = constants.%Int.generic]
// CHECK:STDOUT:   %Core.ImplicitAs: %ImplicitAs.type.0ff = import_ref Core//prelude/parts/as, ImplicitAs, loaded [concrete = constants.%ImplicitAs.generic]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT:   %Core.UInt: %UInt.type = import_ref Core//prelude/parts/uint, UInt, loaded [concrete = constants.%UInt.generic]
// CHECK:STDOUT:   %Core.IntLiteral: type = import_ref Core//prelude/parts/int_literal, IntLiteral, loaded [concrete = Core.IntLiteral]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %i32.loc13: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %overflow: %i32 = wrapper_binding overflow, @__global_init.%.loc13_49.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %overflow.patt: %pattern_type.d94 = value_binding_pattern overflow [concrete = constants.%overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc23: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %underflow: %i32 = wrapper_binding underflow, @__global_init.%.loc23_58.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %underflow.patt: %pattern_type.d94 = value_binding_pattern underflow [concrete = constants.%underflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc33: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %unsigned_neg: %u32 = wrapper_binding unsigned_neg, @__global_init.%.loc33_52.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %unsigned_neg.patt: %pattern_type.129 = value_binding_pattern unsigned_neg [concrete = constants.%unsigned_neg.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc43: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow: %i32 = wrapper_binding literal_overflow, @__global_init.%.loc43_66.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow.patt: %pattern_type.d94 = value_binding_pattern literal_overflow [concrete = constants.%literal_overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc53: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %giant_literal_overflow: %i32 = wrapper_binding giant_literal_overflow, @__global_init.%.loc53_71.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %giant_literal_overflow.patt: %pattern_type.d94 = value_binding_pattern giant_literal_overflow [concrete = constants.%giant_literal_overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc67: type = splice_block %IntLiteral.ref.loc67 [concrete = Core.IntLiteral] {
// CHECK:STDOUT:     %Core.ref.loc67: <namespace> = name_ref Core, imports.%Core.048aa3.1 [concrete = imports.%Core.048aa3.1]
// CHECK:STDOUT:     %IntLiteral.ref.loc67: type = name_ref IntLiteral, imports.%Core.IntLiteral [concrete = Core.IntLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %giant_literal_to_int_literal_overflow: Core.IntLiteral = wrapper_binding giant_literal_to_int_literal_overflow, @__global_init.%.loc67_106.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %giant_literal_to_int_literal_overflow.patt: %pattern_type.dc0 = value_binding_pattern giant_literal_to_int_literal_overflow [concrete = constants.%giant_literal_to_int_literal_overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc79: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %giant_exponent_literal_overflow: %i32 = wrapper_binding giant_exponent_literal_overflow, @__global_init.%.loc79_107.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %giant_exponent_literal_overflow.patt: %pattern_type.d94 = value_binding_pattern giant_exponent_literal_overflow [concrete = constants.%giant_exponent_literal_overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %.loc94: type = splice_block %IntLiteral.ref.loc94 [concrete = Core.IntLiteral] {
// CHECK:STDOUT:     %Core.ref.loc94: <namespace> = name_ref Core, imports.%Core.048aa3.1 [concrete = imports.%Core.048aa3.1]
// CHECK:STDOUT:     %IntLiteral.ref.loc94: type = name_ref IntLiteral, imports.%Core.IntLiteral [concrete = Core.IntLiteral]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %giant_exponent_literal_to_int_literal_overflow: Core.IntLiteral = wrapper_binding giant_exponent_literal_to_int_literal_overflow, @__global_init.%.loc94_141.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %giant_exponent_literal_to_int_literal_overflow.patt: %pattern_type.dc0 = value_binding_pattern giant_exponent_literal_to_int_literal_overflow [concrete = constants.%giant_exponent_literal_to_int_literal_overflow.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc106: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow_large_mantissa: %i32 = wrapper_binding literal_overflow_large_mantissa, @__global_init.%.loc106_82.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_large_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_large_mantissa [concrete = constants.%literal_overflow_large_mantissa.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc118: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow_med_mantissa: %i32 = wrapper_binding literal_overflow_med_mantissa, @__global_init.%.loc118_80.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_med_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_med_mantissa [concrete = constants.%literal_overflow_med_mantissa.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc130: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow_hex_med_mantissa: %i32 = wrapper_binding literal_overflow_hex_med_mantissa, @__global_init.%.loc130_85.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_hex_med_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_hex_med_mantissa [concrete = constants.%literal_overflow_hex_med_mantissa.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc142: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow_small_mantissa: %i32 = wrapper_binding literal_overflow_small_mantissa, @__global_init.%.loc142_75.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_small_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_small_mantissa [concrete = constants.%literal_overflow_small_mantissa.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc154: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_overflow_bin_small_mantissa: %i32 = wrapper_binding literal_overflow_bin_small_mantissa, @__global_init.%.loc154_81.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_bin_small_mantissa.patt: %pattern_type.d94 = value_binding_pattern literal_overflow_bin_small_mantissa [concrete = constants.%literal_overflow_bin_small_mantissa.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc166: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %literal_overflow_unsigned_neg: %u32 = wrapper_binding literal_overflow_unsigned_neg, @__global_init.%.loc166_72.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_unsigned_neg.patt: %pattern_type.129 = value_binding_pattern literal_overflow_unsigned_neg [concrete = constants.%literal_overflow_unsigned_neg.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc178: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %literal_overflow_bin_unsigned_neg: %u32 = wrapper_binding literal_overflow_bin_unsigned_neg, @__global_init.%.loc178_79.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_overflow_bin_unsigned_neg.patt: %pattern_type.129 = value_binding_pattern literal_overflow_bin_unsigned_neg [concrete = constants.%literal_overflow_bin_unsigned_neg.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc187: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %literal_underflow_i32: %i32 = wrapper_binding literal_underflow_i32, @__global_init.%.loc187_86.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_underflow_i32.patt: %pattern_type.d94 = value_binding_pattern literal_underflow_i32 [concrete = constants.%literal_underflow_i32.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i64: type = type_literal constants.%i64 [concrete = constants.%i64]
// CHECK:STDOUT:   %literal_underflow_i64: %i64 = wrapper_binding literal_underflow_i64, @__global_init.%.loc197_99.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_underflow_i64.patt: %pattern_type.c0e = value_binding_pattern literal_underflow_i64 [concrete = constants.%literal_underflow_i64.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc206: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %literal_neg_u32: %u32 = wrapper_binding literal_neg_u32, @__global_init.%.loc206_71.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_neg_u32 [concrete = constants.%literal_neg_u32.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc215: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %literal_mid_neg_u32: %u32 = wrapper_binding literal_mid_neg_u32, @__global_init.%.loc215_77.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_mid_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_mid_neg_u32 [concrete = constants.%literal_mid_neg_u32.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %u32.loc224: type = type_literal constants.%u32 [concrete = constants.%u32]
// CHECK:STDOUT:   %literal_giant_neg_u32: %u32 = wrapper_binding literal_giant_neg_u32, @__global_init.%.loc224_85.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %literal_giant_neg_u32.patt: %pattern_type.129 = value_binding_pattern literal_giant_neg_u32 [concrete = constants.%literal_giant_neg_u32.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %ConvertF64ToI32.ref.loc13: %ConvertF64ToI32.type = name_ref ConvertF64ToI32, imports.%Main.ConvertF64ToI32 [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %float.loc13: Core.FloatLiteral = float_literal_value 21474836480e-1 [concrete = constants.%float.b5213c.1]
// CHECK:STDOUT:   %impl.elem0.loc13: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc13_37.1: <bound method> = bound_method %float.loc13, %impl.elem0.loc13 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.50f]
// CHECK:STDOUT:   %specific_fn.loc13: <specific function> = specific_function %impl.elem0.loc13, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc13_37.2: <bound method> = bound_method %float.loc13, %specific_fn.loc13 [concrete = constants.%bound_method.8c9]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc13: init %f64.761 = call %bound_method.loc13_37.2(%float.loc13) [concrete = constants.%float.ab7]
// CHECK:STDOUT:   %.loc13_37.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc13 [concrete = constants.%float.ab7]
// CHECK:STDOUT:   %.loc13_37.2: %f64.761 = converted %float.loc13, %.loc13_37.1 [concrete = constants.%float.ab7]
// CHECK:STDOUT:   %ConvertF64ToI32.call.loc13: init %i32 = call %ConvertF64ToI32.ref.loc13(%.loc13_37.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc13_49.1: %i32 = value_of_initializer %ConvertF64ToI32.call.loc13 [concrete = <error>]
// CHECK:STDOUT:   %.loc13_49.2: %i32 = converted %ConvertF64ToI32.call.loc13, %.loc13_49.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertF64ToI32.ref.loc23: %ConvertF64ToI32.type = name_ref ConvertF64ToI32, imports.%Main.ConvertF64ToI32 [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %Negate.ref.loc23: %Negate.type = name_ref Negate, imports.%Main.Negate [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc23: Core.FloatLiteral = float_literal_value 21474836490e-1 [concrete = constants.%float.2d51dd.1]
// CHECK:STDOUT:   %impl.elem0.loc23: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc23_45.1: <bound method> = bound_method %float.loc23, %impl.elem0.loc23 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.faa]
// CHECK:STDOUT:   %specific_fn.loc23: <specific function> = specific_function %impl.elem0.loc23, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc23_45.2: <bound method> = bound_method %float.loc23, %specific_fn.loc23 [concrete = constants.%bound_method.0c8]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc23: init %f64.761 = call %bound_method.loc23_45.2(%float.loc23) [concrete = constants.%float.8e0]
// CHECK:STDOUT:   %.loc23_45.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc23 [concrete = constants.%float.8e0]
// CHECK:STDOUT:   %.loc23_45.2: %f64.761 = converted %float.loc23, %.loc23_45.1 [concrete = constants.%float.8e0]
// CHECK:STDOUT:   %Negate.call.loc23: init %f64.761 = call %Negate.ref.loc23(%.loc23_45.2) [concrete = constants.%float.5e1]
// CHECK:STDOUT:   %.loc23_57.1: %f64.761 = value_of_initializer %Negate.call.loc23 [concrete = constants.%float.5e1]
// CHECK:STDOUT:   %.loc23_57.2: %f64.761 = converted %Negate.call.loc23, %.loc23_57.1 [concrete = constants.%float.5e1]
// CHECK:STDOUT:   %ConvertF64ToI32.call.loc23: init %i32 = call %ConvertF64ToI32.ref.loc23(%.loc23_57.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc23_58.1: %i32 = value_of_initializer %ConvertF64ToI32.call.loc23 [concrete = <error>]
// CHECK:STDOUT:   %.loc23_58.2: %i32 = converted %ConvertF64ToI32.call.loc23, %.loc23_58.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertF64ToU32.ref: %ConvertF64ToU32.type = name_ref ConvertF64ToU32, imports.%Main.ConvertF64ToU32 [concrete = constants.%ConvertF64ToU32]
// CHECK:STDOUT:   %Negate.ref.loc33: %Negate.type = name_ref Negate, imports.%Main.Negate [concrete = constants.%Negate]
// CHECK:STDOUT:   %float.loc33: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.2493bc.1]
// CHECK:STDOUT:   %impl.elem0.loc33: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc33_48.1: <bound method> = bound_method %float.loc33, %impl.elem0.loc33 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0]
// CHECK:STDOUT:   %specific_fn.loc33: <specific function> = specific_function %impl.elem0.loc33, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc33_48.2: <bound method> = bound_method %float.loc33, %specific_fn.loc33 [concrete = constants.%bound_method.448]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc33: init %f64.761 = call %bound_method.loc33_48.2(%float.loc33) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc33_48.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc33 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc33_48.2: %f64.761 = converted %float.loc33, %.loc33_48.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %Negate.call.loc33: init %f64.761 = call %Negate.ref.loc33(%.loc33_48.2) [concrete = constants.%float.c4b]
// CHECK:STDOUT:   %.loc33_51.1: %f64.761 = value_of_initializer %Negate.call.loc33 [concrete = constants.%float.c4b]
// CHECK:STDOUT:   %.loc33_51.2: %f64.761 = converted %Negate.call.loc33, %.loc33_51.1 [concrete = constants.%float.c4b]
// CHECK:STDOUT:   %ConvertF64ToU32.call: init %u32 = call %ConvertF64ToU32.ref(%.loc33_51.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc33_52.1: %u32 = value_of_initializer %ConvertF64ToU32.call [concrete = <error>]
// CHECK:STDOUT:   %.loc33_52.2: %u32 = converted %ConvertF64ToU32.call, %.loc33_52.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc43: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc43: Core.FloatLiteral = float_literal_value 21474836480e-1 [concrete = constants.%float.b5213c.2]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc43: init %i32 = call %ConvertFloatLiteralToI32.ref.loc43(%float.loc43) [concrete = <error>]
// CHECK:STDOUT:   %.loc43_66.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc43 [concrete = <error>]
// CHECK:STDOUT:   %.loc43_66.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc43, %.loc43_66.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc53: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc53: Core.FloatLiteral = float_literal_value 10e999999 [concrete = constants.%float.5ca594.1]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc53: init %i32 = call %ConvertFloatLiteralToI32.ref.loc53(%float.loc53) [concrete = <error>]
// CHECK:STDOUT:   %.loc53_71.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc53 [concrete = <error>]
// CHECK:STDOUT:   %.loc53_71.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc53, %.loc53_71.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral.ref.loc67: %ConvertFloatLiteralToIntLiteral.type = name_ref ConvertFloatLiteralToIntLiteral, imports.%Main.ConvertFloatLiteralToIntLiteral [concrete = constants.%ConvertFloatLiteralToIntLiteral]
// CHECK:STDOUT:   %float.loc67: Core.FloatLiteral = float_literal_value 10e9999999 [concrete = constants.%float.026]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral.call.loc67: init Core.IntLiteral = call %ConvertFloatLiteralToIntLiteral.ref.loc67(%float.loc67) [concrete = <error>]
// CHECK:STDOUT:   %.loc67_106.1: Core.IntLiteral = value_of_initializer %ConvertFloatLiteralToIntLiteral.call.loc67 [concrete = <error>]
// CHECK:STDOUT:   %.loc67_106.2: Core.IntLiteral = converted %ConvertFloatLiteralToIntLiteral.call.loc67, %.loc67_106.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc79: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc79: Core.FloatLiteral = float_literal_value 10e999999999999999999999999999999999 [concrete = constants.%float.060454.1]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc79: init %i32 = call %ConvertFloatLiteralToI32.ref.loc79(%float.loc79) [concrete = <error>]
// CHECK:STDOUT:   %.loc79_107.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc79 [concrete = <error>]
// CHECK:STDOUT:   %.loc79_107.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc79, %.loc79_107.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral.ref.loc94: %ConvertFloatLiteralToIntLiteral.type = name_ref ConvertFloatLiteralToIntLiteral, imports.%Main.ConvertFloatLiteralToIntLiteral [concrete = constants.%ConvertFloatLiteralToIntLiteral]
// CHECK:STDOUT:   %float.loc94: Core.FloatLiteral = float_literal_value 10e999999999999999999999999999999999 [concrete = constants.%float.060454.2]
// CHECK:STDOUT:   %ConvertFloatLiteralToIntLiteral.call.loc94: init Core.IntLiteral = call %ConvertFloatLiteralToIntLiteral.ref.loc94(%float.loc94) [concrete = <error>]
// CHECK:STDOUT:   %.loc94_141.1: Core.IntLiteral = value_of_initializer %ConvertFloatLiteralToIntLiteral.call.loc94 [concrete = <error>]
// CHECK:STDOUT:   %.loc94_141.2: Core.IntLiteral = converted %ConvertFloatLiteralToIntLiteral.call.loc94, %.loc94_141.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc106: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc106: Core.FloatLiteral = float_literal_value 2147483648e0 [concrete = constants.%float.3b862d.1]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc106: init %i32 = call %ConvertFloatLiteralToI32.ref.loc106(%float.loc106) [concrete = <error>]
// CHECK:STDOUT:   %.loc106_82.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc106 [concrete = <error>]
// CHECK:STDOUT:   %.loc106_82.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc106, %.loc106_82.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc118: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc118: Core.FloatLiteral = float_literal_value 2147483648e0 [concrete = constants.%float.3b862d.2]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc118: init %i32 = call %ConvertFloatLiteralToI32.ref.loc118(%float.loc118) [concrete = <error>]
// CHECK:STDOUT:   %.loc118_80.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc118 [concrete = <error>]
// CHECK:STDOUT:   %.loc118_80.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc118, %.loc118_80.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc130: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc130: Core.FloatLiteral = float_literal_value 2147483648p0 [concrete = constants.%float.3a3]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc130: init %i32 = call %ConvertFloatLiteralToI32.ref.loc130(%float.loc130) [concrete = <error>]
// CHECK:STDOUT:   %.loc130_85.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc130 [concrete = <error>]
// CHECK:STDOUT:   %.loc130_85.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc130, %.loc130_85.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc142: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc142: Core.FloatLiteral = float_literal_value 10e9 [concrete = constants.%float.186]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc142: init %i32 = call %ConvertFloatLiteralToI32.ref.loc142(%float.loc142) [concrete = <error>]
// CHECK:STDOUT:   %.loc142_75.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc142 [concrete = <error>]
// CHECK:STDOUT:   %.loc142_75.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc142, %.loc142_75.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc154: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %float.loc154: Core.FloatLiteral = float_literal_value 16p27 [concrete = constants.%float.7fc]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc154: init %i32 = call %ConvertFloatLiteralToI32.ref.loc154(%float.loc154) [concrete = <error>]
// CHECK:STDOUT:   %.loc154_81.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc154 [concrete = <error>]
// CHECK:STDOUT:   %.loc154_81.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc154, %.loc154_81.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.ref.loc166: %ConvertFloatLiteralToU32.type = name_ref ConvertFloatLiteralToU32, imports.%Main.ConvertFloatLiteralToU32 [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %float.loc166: Core.FloatLiteral = float_literal_value 50e8 [concrete = constants.%float.30f]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.call.loc166: init %u32 = call %ConvertFloatLiteralToU32.ref.loc166(%float.loc166) [concrete = <error>]
// CHECK:STDOUT:   %.loc166_72.1: %u32 = value_of_initializer %ConvertFloatLiteralToU32.call.loc166 [concrete = <error>]
// CHECK:STDOUT:   %.loc166_72.2: %u32 = converted %ConvertFloatLiteralToU32.call.loc166, %.loc166_72.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.ref.loc178: %ConvertFloatLiteralToU32.type = name_ref ConvertFloatLiteralToU32, imports.%Main.ConvertFloatLiteralToU32 [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %float.loc178: Core.FloatLiteral = float_literal_value 16p28 [concrete = constants.%float.208]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.call.loc178: init %u32 = call %ConvertFloatLiteralToU32.ref.loc178(%float.loc178) [concrete = <error>]
// CHECK:STDOUT:   %.loc178_79.1: %u32 = value_of_initializer %ConvertFloatLiteralToU32.call.loc178 [concrete = <error>]
// CHECK:STDOUT:   %.loc178_79.2: %u32 = converted %ConvertFloatLiteralToU32.call.loc178, %.loc178_79.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.ref.loc187: %ConvertFloatLiteralToI32.type = name_ref ConvertFloatLiteralToI32, imports.%Main.ConvertFloatLiteralToI32 [concrete = constants.%ConvertFloatLiteralToI32]
// CHECK:STDOUT:   %NegateLiteral.ref.loc187: %NegateLiteral.type = name_ref NegateLiteral, imports.%Main.NegateLiteral [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %float.loc187: Core.FloatLiteral = float_literal_value 21474836490e-1 [concrete = constants.%float.2d51dd.2]
// CHECK:STDOUT:   %NegateLiteral.call.loc187: init Core.FloatLiteral = call %NegateLiteral.ref.loc187(%float.loc187) [concrete = constants.%float.4aa]
// CHECK:STDOUT:   %.loc187_85.1: Core.FloatLiteral = value_of_initializer %NegateLiteral.call.loc187 [concrete = constants.%float.4aa]
// CHECK:STDOUT:   %.loc187_85.2: Core.FloatLiteral = converted %NegateLiteral.call.loc187, %.loc187_85.1 [concrete = constants.%float.4aa]
// CHECK:STDOUT:   %ConvertFloatLiteralToI32.call.loc187: init %i32 = call %ConvertFloatLiteralToI32.ref.loc187(%.loc187_85.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc187_86.1: %i32 = value_of_initializer %ConvertFloatLiteralToI32.call.loc187 [concrete = <error>]
// CHECK:STDOUT:   %.loc187_86.2: %i32 = converted %ConvertFloatLiteralToI32.call.loc187, %.loc187_86.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToI64.ref: %ConvertFloatLiteralToI64.type = name_ref ConvertFloatLiteralToI64, imports.%Main.ConvertFloatLiteralToI64 [concrete = constants.%ConvertFloatLiteralToI64]
// CHECK:STDOUT:   %NegateLiteral.ref.loc197: %NegateLiteral.type = name_ref NegateLiteral, imports.%Main.NegateLiteral [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %float.loc197: Core.FloatLiteral = float_literal_value 147573952589676412944p-4 [concrete = constants.%float.f9f]
// CHECK:STDOUT:   %NegateLiteral.call.loc197: init Core.FloatLiteral = call %NegateLiteral.ref.loc197(%float.loc197) [concrete = constants.%float.462]
// CHECK:STDOUT:   %.loc197_98.1: Core.FloatLiteral = value_of_initializer %NegateLiteral.call.loc197 [concrete = constants.%float.462]
// CHECK:STDOUT:   %.loc197_98.2: Core.FloatLiteral = converted %NegateLiteral.call.loc197, %.loc197_98.1 [concrete = constants.%float.462]
// CHECK:STDOUT:   %ConvertFloatLiteralToI64.call: init %i64 = call %ConvertFloatLiteralToI64.ref(%.loc197_98.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc197_99.1: %i64 = value_of_initializer %ConvertFloatLiteralToI64.call [concrete = <error>]
// CHECK:STDOUT:   %.loc197_99.2: %i64 = converted %ConvertFloatLiteralToI64.call, %.loc197_99.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.ref.loc206: %ConvertFloatLiteralToU32.type = name_ref ConvertFloatLiteralToU32, imports.%Main.ConvertFloatLiteralToU32 [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %NegateLiteral.ref.loc206: %NegateLiteral.type = name_ref NegateLiteral, imports.%Main.NegateLiteral [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %float.loc206: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.2493bc.2]
// CHECK:STDOUT:   %NegateLiteral.call.loc206: init Core.FloatLiteral = call %NegateLiteral.ref.loc206(%float.loc206) [concrete = constants.%float.377]
// CHECK:STDOUT:   %.loc206_70.1: Core.FloatLiteral = value_of_initializer %NegateLiteral.call.loc206 [concrete = constants.%float.377]
// CHECK:STDOUT:   %.loc206_70.2: Core.FloatLiteral = converted %NegateLiteral.call.loc206, %.loc206_70.1 [concrete = constants.%float.377]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.call.loc206: init %u32 = call %ConvertFloatLiteralToU32.ref.loc206(%.loc206_70.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc206_71.1: %u32 = value_of_initializer %ConvertFloatLiteralToU32.call.loc206 [concrete = <error>]
// CHECK:STDOUT:   %.loc206_71.2: %u32 = converted %ConvertFloatLiteralToU32.call.loc206, %.loc206_71.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.ref.loc215: %ConvertFloatLiteralToU32.type = name_ref ConvertFloatLiteralToU32, imports.%Main.ConvertFloatLiteralToU32 [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %NegateLiteral.ref.loc215: %NegateLiteral.type = name_ref NegateLiteral, imports.%Main.NegateLiteral [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %float.loc215: Core.FloatLiteral = float_literal_value 1000e-1 [concrete = constants.%float.c09]
// CHECK:STDOUT:   %NegateLiteral.call.loc215: init Core.FloatLiteral = call %NegateLiteral.ref.loc215(%float.loc215) [concrete = constants.%float.d3d]
// CHECK:STDOUT:   %.loc215_76.1: Core.FloatLiteral = value_of_initializer %NegateLiteral.call.loc215 [concrete = constants.%float.d3d]
// CHECK:STDOUT:   %.loc215_76.2: Core.FloatLiteral = converted %NegateLiteral.call.loc215, %.loc215_76.1 [concrete = constants.%float.d3d]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.call.loc215: init %u32 = call %ConvertFloatLiteralToU32.ref.loc215(%.loc215_76.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc215_77.1: %u32 = value_of_initializer %ConvertFloatLiteralToU32.call.loc215 [concrete = <error>]
// CHECK:STDOUT:   %.loc215_77.2: %u32 = converted %ConvertFloatLiteralToU32.call.loc215, %.loc215_77.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.ref.loc224: %ConvertFloatLiteralToU32.type = name_ref ConvertFloatLiteralToU32, imports.%Main.ConvertFloatLiteralToU32 [concrete = constants.%ConvertFloatLiteralToU32]
// CHECK:STDOUT:   %NegateLiteral.ref.loc224: %NegateLiteral.type = name_ref NegateLiteral, imports.%Main.NegateLiteral [concrete = constants.%NegateLiteral]
// CHECK:STDOUT:   %float.loc224: Core.FloatLiteral = float_literal_value 10e999999 [concrete = constants.%float.5ca594.2]
// CHECK:STDOUT:   %NegateLiteral.call.loc224: init Core.FloatLiteral = call %NegateLiteral.ref.loc224(%float.loc224) [concrete = constants.%float.0cb]
// CHECK:STDOUT:   %.loc224_84.1: Core.FloatLiteral = value_of_initializer %NegateLiteral.call.loc224 [concrete = constants.%float.0cb]
// CHECK:STDOUT:   %.loc224_84.2: Core.FloatLiteral = converted %NegateLiteral.call.loc224, %.loc224_84.1 [concrete = constants.%float.0cb]
// CHECK:STDOUT:   %ConvertFloatLiteralToU32.call.loc224: init %u32 = call %ConvertFloatLiteralToU32.ref.loc224(%.loc224_84.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc224_85.1: %u32 = value_of_initializer %ConvertFloatLiteralToU32.call.loc224 [concrete = <error>]
// CHECK:STDOUT:   %.loc224_85.2: %u32 = converted %ConvertFloatLiteralToU32.call.loc224, %.loc224_85.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_nan_inf.carbon = $fail_nan_inf
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %int_32: Core.IntLiteral = int_value 32 [concrete]
// CHECK:STDOUT:   %i32: type = class_type @Int, @Int(%int_32) [concrete]
// CHECK:STDOUT:   %pattern_type.d94: type = pattern_type %i32 [concrete]
// CHECK:STDOUT:   %nan_val.patt: %pattern_type.d94 = value_binding_pattern nan_val [concrete]
// CHECK:STDOUT:   %ConvertF64ToI32.type: type = fn_type @ConvertF64ToI32 [concrete]
// CHECK:STDOUT:   %ConvertF64ToI32: %ConvertF64ToI32.type = struct_value () [concrete]
// CHECK:STDOUT:   %int_64: Core.IntLiteral = int_value 64 [concrete]
// CHECK:STDOUT:   %f64.761: type = class_type @Float, @Float(%int_64) [concrete]
// CHECK:STDOUT:   %Div.type: type = fn_type @Div [concrete]
// CHECK:STDOUT:   %Div: %Div.type = struct_value () [concrete]
// CHECK:STDOUT:   %float.32bc42.1: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %float.32bc42.2: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %ImplicitAs.type.04b: type = facet_type <@ImplicitAs, @ImplicitAs(%f64.761)> [concrete]
// CHECK:STDOUT:   %To: Core.IntLiteral = symbolic_binding To, 0 [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%To) [symbolic]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23 = struct_value () [symbolic]
// CHECK:STDOUT:   %ImplicitAs.impl_witness.77d: <witness> = impl_witness imports.%ImplicitAs.impl_witness_table, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %ImplicitAs.facet: %ImplicitAs.type.04b = facet_value Core.FloatLiteral, (%ImplicitAs.impl_witness.77d) [concrete]
// CHECK:STDOUT:   %ImplicitAs.WithSelf.Convert.type.edc: type = fn_type @ImplicitAs.WithSelf.Convert, @ImplicitAs.WithSelf(%f64.761, %ImplicitAs.facet) [concrete]
// CHECK:STDOUT:   %.fd4: type = fn_type_with_self_type %ImplicitAs.WithSelf.Convert.type.edc, %ImplicitAs.facet [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f: type = fn_type @Core.FloatLiteral.as.ImplicitAs.impl.Convert, @Core.FloatLiteral.as.ImplicitAs.impl(%int_64) [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb: %Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.43f = struct_value () [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.1: <bound method> = bound_method %float.32bc42.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn: <specific function> = specific_function %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(%int_64) [concrete]
// CHECK:STDOUT:   %bound_method.95a18e.1: <bound method> = bound_method %float.32bc42.1, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.73e: %f64.761 = float_value 0 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.2: <bound method> = bound_method %float.32bc42.2, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.95a18e.2: <bound method> = bound_method %float.32bc42.2, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.61c: %f64.761 = float_value NaN [concrete]
// CHECK:STDOUT:   %inf_val.patt: %pattern_type.d94 = value_binding_pattern inf_val [concrete]
// CHECK:STDOUT:   %float.249: Core.FloatLiteral = float_literal_value 10e-1 [concrete]
// CHECK:STDOUT:   %float.32bc42.3: Core.FloatLiteral = float_literal_value 0e-1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.448: <bound method> = bound_method %float.249, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.a71: %f64.761 = float_value 1 [concrete]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.3: <bound method> = bound_method %float.32bc42.3, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb [concrete]
// CHECK:STDOUT:   %bound_method.95a18e.3: <bound method> = bound_method %float.32bc42.3, %Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn [concrete]
// CHECK:STDOUT:   %float.62c: %f64.761 = float_value +Inf [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Main.ConvertF64ToI32: %ConvertF64ToI32.type = import_ref Main//float_to_int, ConvertF64ToI32, loaded [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %Main.Div: %Div.type = import_ref Main//float_to_int, Div, loaded [concrete = constants.%Div]
// CHECK:STDOUT:   %Core.import_ref.13c: @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type (%Core.FloatLiteral.as.ImplicitAs.impl.Convert.type.b23) = import_ref Core//prelude/parts/float, loc{{\d+_\d+}}, loaded [symbolic = @Core.FloatLiteral.as.ImplicitAs.impl.%Core.FloatLiteral.as.ImplicitAs.impl.Convert (constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.b01)]
// CHECK:STDOUT:   %ImplicitAs.impl_witness_table = impl_witness_table (%Core.import_ref.13c), @Core.FloatLiteral.as.ImplicitAs.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   %i32.loc12: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %nan_val: %i32 = wrapper_binding nan_val, @__global_init.%.loc12_49.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %nan_val.patt: %pattern_type.d94 = value_binding_pattern nan_val [concrete = constants.%nan_val.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %i32.loc21: type = type_literal constants.%i32 [concrete = constants.%i32]
// CHECK:STDOUT:   %inf_val: %i32 = wrapper_binding inf_val, @__global_init.%.loc21_49.2 [concrete = <error>]
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %inf_val.patt: %pattern_type.d94 = value_binding_pattern inf_val [concrete = constants.%inf_val.patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @__global_init() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %ConvertF64ToI32.ref.loc12: %ConvertF64ToI32.type = name_ref ConvertF64ToI32, imports.%Main.ConvertF64ToI32 [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %Div.ref.loc12: %Div.type = name_ref Div, imports.%Main.Div [concrete = constants.%Div]
// CHECK:STDOUT:   %float.loc12_40: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.1]
// CHECK:STDOUT:   %float.loc12_45: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.2]
// CHECK:STDOUT:   %impl.elem0.loc12_40: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc12_40.1: <bound method> = bound_method %float.loc12_40, %impl.elem0.loc12_40 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.1]
// CHECK:STDOUT:   %specific_fn.loc12_40: <specific function> = specific_function %impl.elem0.loc12_40, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc12_40.2: <bound method> = bound_method %float.loc12_40, %specific_fn.loc12_40 [concrete = constants.%bound_method.95a18e.1]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc12_40: init %f64.761 = call %bound_method.loc12_40.2(%float.loc12_40) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc12_40.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc12_40 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc12_40.2: %f64.761 = converted %float.loc12_40, %.loc12_40.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %impl.elem0.loc12_45: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc12_45.1: <bound method> = bound_method %float.loc12_45, %impl.elem0.loc12_45 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.2]
// CHECK:STDOUT:   %specific_fn.loc12_45: <specific function> = specific_function %impl.elem0.loc12_45, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc12_45.2: <bound method> = bound_method %float.loc12_45, %specific_fn.loc12_45 [concrete = constants.%bound_method.95a18e.2]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc12_45: init %f64.761 = call %bound_method.loc12_45.2(%float.loc12_45) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc12_45.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc12_45 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc12_45.2: %f64.761 = converted %float.loc12_45, %.loc12_45.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %Div.call.loc12: init %f64.761 = call %Div.ref.loc12(%.loc12_40.2, %.loc12_45.2) [concrete = constants.%float.61c]
// CHECK:STDOUT:   %.loc12_48.1: %f64.761 = value_of_initializer %Div.call.loc12 [concrete = constants.%float.61c]
// CHECK:STDOUT:   %.loc12_48.2: %f64.761 = converted %Div.call.loc12, %.loc12_48.1 [concrete = constants.%float.61c]
// CHECK:STDOUT:   %ConvertF64ToI32.call.loc12: init %i32 = call %ConvertF64ToI32.ref.loc12(%.loc12_48.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc12_49.1: %i32 = value_of_initializer %ConvertF64ToI32.call.loc12 [concrete = <error>]
// CHECK:STDOUT:   %.loc12_49.2: %i32 = converted %ConvertF64ToI32.call.loc12, %.loc12_49.1 [concrete = <error>]
// CHECK:STDOUT:   %ConvertF64ToI32.ref.loc21: %ConvertF64ToI32.type = name_ref ConvertF64ToI32, imports.%Main.ConvertF64ToI32 [concrete = constants.%ConvertF64ToI32]
// CHECK:STDOUT:   %Div.ref.loc21: %Div.type = name_ref Div, imports.%Main.Div [concrete = constants.%Div]
// CHECK:STDOUT:   %float.loc21_40: Core.FloatLiteral = float_literal_value 10e-1 [concrete = constants.%float.249]
// CHECK:STDOUT:   %float.loc21_45: Core.FloatLiteral = float_literal_value 0e-1 [concrete = constants.%float.32bc42.3]
// CHECK:STDOUT:   %impl.elem0.loc21_40: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc21_40.1: <bound method> = bound_method %float.loc21_40, %impl.elem0.loc21_40 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd0]
// CHECK:STDOUT:   %specific_fn.loc21_40: <specific function> = specific_function %impl.elem0.loc21_40, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc21_40.2: <bound method> = bound_method %float.loc21_40, %specific_fn.loc21_40 [concrete = constants.%bound_method.448]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc21_40: init %f64.761 = call %bound_method.loc21_40.2(%float.loc21_40) [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc21_40.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc21_40 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %.loc21_40.2: %f64.761 = converted %float.loc21_40, %.loc21_40.1 [concrete = constants.%float.a71]
// CHECK:STDOUT:   %impl.elem0.loc21_45: %.fd4 = impl_witness_access constants.%ImplicitAs.impl_witness.77d, element0 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bbb]
// CHECK:STDOUT:   %bound_method.loc21_45.1: <bound method> = bound_method %float.loc21_45, %impl.elem0.loc21_45 [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.bound.dd6bcc.3]
// CHECK:STDOUT:   %specific_fn.loc21_45: <specific function> = specific_function %impl.elem0.loc21_45, @Core.FloatLiteral.as.ImplicitAs.impl.Convert(constants.%int_64) [concrete = constants.%Core.FloatLiteral.as.ImplicitAs.impl.Convert.specific_fn]
// CHECK:STDOUT:   %bound_method.loc21_45.2: <bound method> = bound_method %float.loc21_45, %specific_fn.loc21_45 [concrete = constants.%bound_method.95a18e.3]
// CHECK:STDOUT:   %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc21_45: init %f64.761 = call %bound_method.loc21_45.2(%float.loc21_45) [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc21_45.1: %f64.761 = value_of_initializer %Core.FloatLiteral.as.ImplicitAs.impl.Convert.call.loc21_45 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %.loc21_45.2: %f64.761 = converted %float.loc21_45, %.loc21_45.1 [concrete = constants.%float.73e]
// CHECK:STDOUT:   %Div.call.loc21: init %f64.761 = call %Div.ref.loc21(%.loc21_40.2, %.loc21_45.2) [concrete = constants.%float.62c]
// CHECK:STDOUT:   %.loc21_48.1: %f64.761 = value_of_initializer %Div.call.loc21 [concrete = constants.%float.62c]
// CHECK:STDOUT:   %.loc21_48.2: %f64.761 = converted %Div.call.loc21, %.loc21_48.1 [concrete = constants.%float.62c]
// CHECK:STDOUT:   %ConvertF64ToI32.call.loc21: init %i32 = call %ConvertF64ToI32.ref.loc21(%.loc21_48.2) [concrete = <error>]
// CHECK:STDOUT:   %.loc21_49.1: %i32 = value_of_initializer %ConvertF64ToI32.call.loc21 [concrete = <error>]
// CHECK:STDOUT:   %.loc21_49.2: %i32 = converted %ConvertF64ToI32.call.loc21, %.loc21_49.1 [concrete = <error>]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
