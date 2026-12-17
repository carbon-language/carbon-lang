// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/lex/numeric_literal.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>

#include "toolchain/base/int.h"
#include "toolchain/base/shared_value_stores.h"
#include "toolchain/base/value_ids.h"
#include "toolchain/diagnostics/emitter.h"
#include "toolchain/lex/test_helpers.h"

namespace Carbon::Lex {
namespace {

using ::testing::_;
using ::testing::Field;
using ::testing::Matcher;
using ::testing::Property;
using ::testing::ResultOf;
using ::testing::Truly;
using ::testing::VariantWith;

struct RealMatcher {
  Matcher<bool> is_decimal = _;
  Matcher<bool> is_negative = false;
  Matcher<llvm::APInt> mantissa = _;
  Matcher<llvm::APInt> exponent = _;
};

class NumericLiteralTest : public ::testing::Test {
 public:
  NumericLiteralTest() : error_tracker(Diagnostics::ConsoleConsumer()) {}

  auto Lex(llvm::StringRef text, bool can_form_real_literal) -> NumericLiteral {
    NumericLiteral result =
        NumericLiteral::Lex(text, [=] { return can_form_real_literal; });
    if (can_form_real_literal) {
      EXPECT_EQ(result.text(), text);
    }
    return result;
  }

  auto Parse(llvm::StringRef text, bool can_form_real_literal = true)
      -> NumericLiteral::ValueId {
    Testing::SingleTokenDiagnosticEmitter emitter(&error_tracker, text);
    return Lex(text, can_form_real_literal).AddValue(value_stores, emitter);
  }

  // Matcher for an integer literal value.
  template <typename ValueMatcher>
  auto HasIntValue(const ValueMatcher& value_matcher)
      -> Matcher<NumericLiteral::ValueId> {
    return VariantWith<IntId>(
        ResultOf([this](IntId id) { return value_stores.ints().Get(id); },
                 value_matcher));
  }

  // Matcher for a real literal value.
  auto HasRealValue(const RealMatcher& real_matcher)
      -> Matcher<NumericLiteral::ValueId> {
    return VariantWith<RealId>(
        ResultOf([this](RealId id) { return value_stores.reals().Get(id); },
                 AllOf(Field(&Real::is_decimal, real_matcher.is_decimal),
                       Field(&Real::is_negative, real_matcher.is_negative),
                       Field(&Real::mantissa, real_matcher.mantissa),
                       Field(&Real::exponent, real_matcher.exponent))));
  }

  Diagnostics::ErrorTrackingConsumer error_tracker;
  SharedValueStores value_stores;
};

// Matcher for signed llvm::APInt.
auto IsSignedInt(int64_t value) -> Matcher<llvm::APInt> {
  return Property(&llvm::APInt::getSExtValue, value);
}

// Matcher for unsigned llvm::APInt.
auto IsUnsignedInt(uint64_t value) -> Matcher<llvm::APInt> {
  return Property(&llvm::APInt::getZExtValue, value);
}

// Matcher for an unrecoverable parse error.
auto HasUnrecoverableError() -> Matcher<NumericLiteral::ValueId> {
  return VariantWith<NumericLiteral::UnrecoverableError>(_);
}

TEST_F(NumericLiteralTest, HandlesIntLiteral) {
  struct Testcase {
    llvm::StringLiteral token;
    uint64_t value;
    int radix;
  };
  Testcase testcases[] = {
      {.token = "12", .value = 12, .radix = 10},
      {.token = "0x12_3ABC", .value = 0x12'3ABC, .radix = 16},
      {.token = "0b10_10_11", .value = 0b10'10'11, .radix = 2},
      {.token = "0o12_345", .value = 012345, .radix = 8},
      {.token = "1_234_567", .value = 1'234'567, .radix = 10},
  };
  for (bool can_form_real_literal : {false, true}) {
    for (Testcase testcase : testcases) {
      error_tracker.Reset();
      EXPECT_THAT(Parse(testcase.token, can_form_real_literal),
                  HasIntValue(IsUnsignedInt(testcase.value)))
          << testcase.token;
      EXPECT_FALSE(error_tracker.seen_error()) << testcase.token;
    }
  }
}

TEST_F(NumericLiteralTest, ValidatesBaseSpecifier) {
  llvm::StringLiteral valid[] = {
      // Decimal integer literals.
      "0",
      "1",
      "123456789000000000000000000000000000000000000",

      // Hexadecimal integer literals.
      "0x0123456789ABCDEF",
      "0x0000000000000000000000000000000",

      // Binary integer literals.
      "0b10110100101001010",
      "0b0000000",

      // Octal integer literals.
      "0o01234567",
      "0o0000000",
  };
  for (llvm::StringLiteral literal : valid) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(literal), HasIntValue(_)) << literal;
    EXPECT_FALSE(error_tracker.seen_error()) << literal;
  }

  llvm::StringLiteral invalid[] = {
      "00",         "0X123", "0O123", "0B1", "007",      "123L",
      "123456789A", "0x",    "0b",    "0o",  "0x123abc", "0b011101201001",
      "0b10A",      "0x_",   "0b_",   "0o_", "0o1238",   "0o12A",
  };
  for (llvm::StringLiteral literal : invalid) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(literal), HasUnrecoverableError()) << literal;
    EXPECT_TRUE(error_tracker.seen_error()) << literal;
  }
}

TEST_F(NumericLiteralTest, ValidatesIntDigitSeparators) {
  llvm::StringLiteral valid[] = {
      // Decimal literals.
      "1_234",
      "123_456",
      "1_234_567",
      "12_34",
      "123_4_6_789",
      "12_3456_789",

      // Hexadecimal literals.
      "0x1_0000",
      "0x1000_0000",
      "0x1_0000_0000",
      "0x12_3",
      "0x1234_567",

      // Binary literals.
      "0b1_0_1_0_1_0",
      "0b111_0000",

      // Octal literals.
      "0o1_234",
      "0o12_34",
  };
  for (llvm::StringLiteral literal : valid) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(literal), HasIntValue(_)) << literal;
    EXPECT_FALSE(error_tracker.seen_error()) << literal;
  }

  llvm::StringLiteral invalid[] = {
      // Decimal literals.
      "12__345",
      "1_",

      // Hexadecimal literals.
      "0x_1234",
      "0x123_",
      "0x_234_5678",

      // Binary literals.
      "0b_10101",
      "0b1__01",
      "0b1011_",
      "0b1_01_01_",

      // Octal literals.
      "0o_1234",
      "0o123_",
      "0o1_2__34",
  };
  for (llvm::StringLiteral literal : invalid) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(literal), HasIntValue(_)) << literal;
    EXPECT_TRUE(error_tracker.seen_error()) << literal;
  }
}

TEST_F(NumericLiteralTest, HandlesRealLiteral) {
  struct Testcase {
    llvm::StringLiteral token;
    uint64_t mantissa;
    int64_t exponent;
    unsigned radix;
    uint64_t int_value;
  };
  Testcase testcases[] = {
      // Decimal real literals.
      {.token = "0.0",
       .mantissa = 0,
       .exponent = -1,
       .radix = 10,
       .int_value = 0},
      {.token = "12.345",
       .mantissa = 12345,
       .exponent = -3,
       .radix = 10,
       .int_value = 12},
      {.token = "12.345e6",
       .mantissa = 12345,
       .exponent = 3,
       .radix = 10,
       .int_value = 12},
      {.token = "12.345e+6",
       .mantissa = 12345,
       .exponent = 3,
       .radix = 10,
       .int_value = 12},
      {.token = "1_234.5e-2",
       .mantissa = 12345,
       .exponent = -3,
       .radix = 10,
       .int_value = 1234},
      {.token = "1.0e-2_000_000",
       .mantissa = 10,
       .exponent = -2'000'001,
       .radix = 10,
       .int_value = 1},
      // 64-bit mantissa with MSB set (exercises unsigned mantissa parsing).
      {.token = "999999999999999999.9",
       .mantissa = 9'999'999'999'999'999'999ULL,
       .exponent = -1,
       .radix = 10,
       .int_value = 999'999'999'999'999'999ULL},

      // Hexadecimal real literals.
      {.token = "0x1_2345_6789.CDEF",
       .mantissa = 0x1'2345'6789'CDEF,
       .exponent = -16,
       .radix = 16,
       .int_value = 0x1'2345'6789},
      {.token = "0xFFFF_FFFF_FFFF_FFF.0p0",
       .mantissa = 0xFFFF'FFFF'FFFF'FFF0ULL,
       .exponent = -4,
       .radix = 16,
       .int_value = 0xFFFF'FFFF'FFFF'FFFULL},
      {.token = "0x0.0001p4",
       .mantissa = 1,
       .exponent = -12,
       .radix = 16,
       .int_value = 0},
      {.token = "0x0.0001p+4",
       .mantissa = 1,
       .exponent = -12,
       .radix = 16,
       .int_value = 0},
      {.token = "0x0.0001p-4",
       .mantissa = 1,
       .exponent = -20,
       .radix = 16,
       .int_value = 0},
      // The exponent here works out as exactly INT64_MIN.
      {.token = "0x1.01p-9223372036854775800",
       .mantissa = 0x101,
       .exponent = -9223372036854775807L - 1L,
       .radix = 16,
       .int_value = 1},
      // The exponent here doesn't fit in a signed 64-bit integer until we
      // adjust for the radix point.
      {.token = "0x1.01p9223372036854775809",
       .mantissa = 0x101,
       .exponent = 9223372036854775801L,
       .radix = 16,
       .int_value = 1},

      // Binary real literals. These are invalid, but we accept them for error
      // recovery.
      {.token = "0b10_11_01.01",
       .mantissa = 0b10110101,
       .exponent = -2,
       .radix = 2,
       .int_value = 0b101101},

      // Octal real literals. These are invalid, but we accept them for error
      // recovery.
      {.token = "0o12_34.56",
       .mantissa = 0123456,
       .exponent = -6,
       .radix = 8,
       .int_value = 01234},
  };
  // Check we get the right real value.
  for (Testcase testcase : testcases) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(testcase.token),
                HasRealValue({.is_decimal = (testcase.radix == 10),
                              .mantissa = IsUnsignedInt(testcase.mantissa),
                              .exponent = IsSignedInt(testcase.exponent)}))
        << testcase.token;
    EXPECT_EQ(error_tracker.seen_error(),
              testcase.radix == 2 || testcase.radix == 8)
        << testcase.token;
  }
  // If we are required to stop at the `.` character, check we get the right int
  // value instead.
  for (Testcase testcase : testcases) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(testcase.token, false),
                HasIntValue(IsUnsignedInt(testcase.int_value)))
        << testcase.token;
    EXPECT_FALSE(error_tracker.seen_error());
  }
}

TEST_F(NumericLiteralTest, HandlesUnsigned64BitRealMantissa) {
  // Verify that 64-bit mantissas with MSB set are stored in 64 bits as
  // unsigned APInts rather than sign-extended to 65 bits.
  auto is_unsigned_64bit_msb_set = [](uint64_t expected) {
    return AllOf(IsUnsignedInt(expected),
                 Property(&llvm::APInt::getBitWidth, 64),
                 Property(&llvm::APInt::isSignBitSet, true));
  };
  EXPECT_THAT(Parse("999999999999999999.9"),
              HasRealValue({.is_decimal = true,
                            .mantissa = is_unsigned_64bit_msb_set(
                                9'999'999'999'999'999'999ULL),
                            .exponent = IsSignedInt(-1)}));
  EXPECT_THAT(Parse("0xFFFF_FFFF_FFFF_FFF.0p0"),
              HasRealValue({.is_decimal = false,
                            .mantissa = is_unsigned_64bit_msb_set(
                                0xFFFF'FFFF'FFFF'FFF0ULL),
                            .exponent = IsSignedInt(-4)}));
  EXPECT_FALSE(error_tracker.seen_error());
}

TEST_F(NumericLiteralTest, HandlesRealLiteralOverflow) {
  llvm::StringLiteral input = "0x1.000001p-9223372036854775800";
  error_tracker.Reset();
  EXPECT_THAT(
      Parse(input),
      HasRealValue({.is_decimal = false,
                    .mantissa = IsUnsignedInt(0x1000001),
                    .exponent = Truly([](llvm::APInt exponent) {
                      return (exponent + 9223372036854775800).getSExtValue() ==
                             -24;
                    })}));
  EXPECT_FALSE(error_tracker.seen_error());
}

TEST_F(NumericLiteralTest, ValidatesRealLiterals) {
  llvm::StringLiteral invalid[] = {
      // No digits in integer part.
      "0x.0",
      "0b.0",
      "0x_.0",
      "0b_.0",
      "0o.0",
      "0o_.0",

      // No digits in fractional part.
      "0.e",
      "0.e0",
      "0.e+0",
      "0x0.p",
      "0x0.p-0",

      // Invalid digits in mantissa.
      "123A.4",
      "123.4A",
      "123A.4e0",
      "123.4Ae0",
      "0x123ABCDEFG.0",
      "0x123.ABCDEFG",
      "0x123ABCDEFG.0p0",
      "0x123.ABCDEFGp0",

      // Invalid exponent letter.
      "0.0f0",
      "0.0p0",
      "0.0z+0",
      "0x0.0e0",
      "0x0.0f0",
      "0x0.0z-0",

      // No digits in exponent part.
      "0.0e",
      "0x0.0p",
      "0.0e_",
      "0x0.0p_",

      // Invalid digits in exponent part.
      "0.0eHELLO",
      "0.0eA",
      "0.0e+A",
      "0x0.0pA",
      "0x0.0p-A",
  };
  for (llvm::StringLiteral literal : invalid) {
    error_tracker.Reset();
    EXPECT_THAT(Parse(literal), HasUnrecoverableError()) << literal;
    EXPECT_TRUE(error_tracker.seen_error()) << literal;
  }
}

TEST_F(NumericLiteralTest, TooManyDigits) {
  std::string long_number(20000, '1');
  EXPECT_THAT(Parse(long_number), HasUnrecoverableError());
  EXPECT_TRUE(error_tracker.seen_error());
}

TEST_F(NumericLiteralTest, LexesDecimalDigits) {
  // A run of decimal digits ends before a byte that can't continue it.
  for (llvm::StringRef text : {"7)", "7 ", "42;"}) {
    SCOPED_TRACE(text.str());
    EXPECT_EQ(
        NumericLiteral::Lex(text, /*can_form_real_literal=*/[] { return true; })
            .text(),
        text.drop_back());
  }

  // Anything that could continue the literal takes the general path, which
  // consumes it.
  for (llvm::StringRef text : {"1a", "12a", "1_000", "12$"}) {
    SCOPED_TRACE(text.str());
    EXPECT_EQ(Lex(text, /*can_form_real_literal=*/true).text(), text);
  }
}

TEST_F(NumericLiteralTest, HandlesSimpleDecimalInts) {
  // A single digit is handled inline, and other decimal integers of up to 18
  // digits without a leading zero bypass the parser. Longer ones take the
  // general path.
  struct Testcase {
    llvm::StringLiteral token;
    uint64_t value;
  };
  Testcase testcases[] = {
      {.token = "0", .value = 0},
      {.token = "7", .value = 7},
      {.token = "42", .value = 42},
      {.token = "999999999999999999", .value = 999'999'999'999'999'999},
      {.token = "9999999999999999999", .value = 9'999'999'999'999'999'999U},
  };
  for (Testcase testcase : testcases) {
    EXPECT_THAT(Parse(testcase.token),
                HasIntValue(IsUnsignedInt(testcase.value)))
        << testcase.token;
  }
  EXPECT_FALSE(error_tracker.seen_error());
}

}  // namespace
}  // namespace Carbon::Lex
