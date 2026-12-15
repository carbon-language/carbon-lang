// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/base/value_ids.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "common/raw_string_ostream.h"

namespace Carbon {
namespace {

auto FormatAsLiteral(uint64_t mantissa, int64_t exponent, bool is_decimal,
                     bool is_negative = false) -> std::string {
  Real real{.mantissa = llvm::APInt(64, mantissa),
            .exponent = llvm::APInt(64, exponent, /*isSigned=*/true),
            .is_decimal = is_decimal,
            .is_negative = is_negative};
  RawStringOstream out;
  real.PrintAsLiteral(out);
  return out.TakeStr();
}

TEST(ValueIdsTest, RealPrintAsLiteralZero) {
  EXPECT_EQ(FormatAsLiteral(0, 0, true), "0.0");
  EXPECT_EQ(FormatAsLiteral(0, 100, true), "0.0");
  EXPECT_EQ(FormatAsLiteral(0, -100, true), "0.0");
  EXPECT_EQ(FormatAsLiteral(0, 0, false), "0x0.0");
  EXPECT_EQ(FormatAsLiteral(0, 100, false), "0x0.0");
  EXPECT_EQ(FormatAsLiteral(0, -100, false), "0x0.0");
  EXPECT_EQ(FormatAsLiteral(0, 0, true, /*is_negative=*/true), "-0.0");
  EXPECT_EQ(FormatAsLiteral(0, 100, true, /*is_negative=*/true), "-0.0");
  EXPECT_EQ(FormatAsLiteral(0, -100, true, /*is_negative=*/true), "-0.0");
  EXPECT_EQ(FormatAsLiteral(0, 0, false, /*is_negative=*/true), "-0x0.0");
  EXPECT_EQ(FormatAsLiteral(0, 100, false, /*is_negative=*/true), "-0x0.0");
  EXPECT_EQ(FormatAsLiteral(0, -100, false, /*is_negative=*/true), "-0x0.0");
}

TEST(ValueIdsTest, RealPrintAsLiteralDecimalFixedPoint) {
  EXPECT_EQ(FormatAsLiteral(15, -1, true), "1.5");
  EXPECT_EQ(FormatAsLiteral(9, -1, true), "0.9");
  EXPECT_EQ(FormatAsLiteral(15, -2, true), "0.15");
  EXPECT_EQ(FormatAsLiteral(80, -1, true), "8.0");
  EXPECT_EQ(FormatAsLiteral(800, -1, true), "80.0");
  EXPECT_EQ(FormatAsLiteral(150, -2, true), "1.5");
  EXPECT_EQ(FormatAsLiteral(42, 0, true), "42.0");
  EXPECT_EQ(FormatAsLiteral(15, -1, true, /*is_negative=*/true), "-1.5");
}

TEST(ValueIdsTest, RealPrintAsLiteralDecimalScientific) {
  EXPECT_EQ(FormatAsLiteral(5, -2, true), "5.0e-2");
  EXPECT_EQ(FormatAsLiteral(10, 6, true), "1.0e7");
  EXPECT_EQ(FormatAsLiteral(10, -9, true), "1.0e-8");
  EXPECT_EQ(FormatAsLiteral(12345, 10, true), "1.2345e14");
  EXPECT_EQ(FormatAsLiteral(123400, 10, true), "1.234e15");
  EXPECT_EQ(FormatAsLiteral(12345, -20, true, /*is_negative=*/true),
            "-1.2345e-16");
}

TEST(ValueIdsTest, RealPrintAsLiteralHexFixedPoint) {
  EXPECT_EQ(FormatAsLiteral(0x18, -4, false), "0x1.8");
  EXPECT_EQ(FormatAsLiteral(0x8, -4, false), "0x0.8");
  EXPECT_EQ(FormatAsLiteral(0x10, -4, false), "0x1.0");
  EXPECT_EQ(FormatAsLiteral(0x10, 0, false), "0x10.0");
  EXPECT_EQ(FormatAsLiteral(0x18, -4, false, /*is_negative=*/true), "-0x1.8");
  // Non-multiple-of-4 binary exponents aligned into fixed-point hex.
  EXPECT_EQ(FormatAsLiteral(0x18, -1, false), "0xC.0");
  EXPECT_EQ(FormatAsLiteral(0x18, -5, false), "0x0.C");
  EXPECT_EQ(FormatAsLiteral(0x11, -5, false), "0x0.88");
  EXPECT_EQ(FormatAsLiteral(0x11, -3, false), "0x2.2");
  EXPECT_EQ(FormatAsLiteral(0x11, -2, false), "0x4.4");
  EXPECT_EQ(FormatAsLiteral(0x11, -1, false), "0x8.8");
  EXPECT_EQ(FormatAsLiteral(0xF0, -5, false), "0x7.8");
  EXPECT_EQ(FormatAsLiteral(0x1, 3, false), "0x8.0");
  EXPECT_EQ(FormatAsLiteral(0x1, -1, false), "0x0.8");
  EXPECT_EQ(FormatAsLiteral(0x1, -3, false), "0x0.2");
}

TEST(ValueIdsTest, RealPrintAsLiteralHexScientific) {
  EXPECT_EQ(FormatAsLiteral(0x10, 27, false), "0x1.0p31");
  EXPECT_EQ(FormatAsLiteral(0x1, 4, false), "0x1.0p4");
  EXPECT_EQ(FormatAsLiteral(0x1, -5, false), "0x1.0p-5");
  EXPECT_EQ(FormatAsLiteral(0x11, -9, false), "0x1.1p-5");
  EXPECT_EQ(FormatAsLiteral(0x12300, 10, false), "0x1.23p26");
  EXPECT_EQ(FormatAsLiteral(0xABC, -28, false), "0xA.BCp-20");
  EXPECT_EQ(FormatAsLiteral(0x1FFFFFFFFFFFFF, 971, false),
            "0x1.FFFFFFFFFFFFFp1023");
  EXPECT_EQ(FormatAsLiteral(0xABC, -28, false, /*is_negative=*/true),
            "-0xA.BCp-20");
}

TEST(ValueIdsTest, RealPrintAsLiteralExtremeValues) {
  EXPECT_EQ(FormatAsLiteral(123, std::numeric_limits<int64_t>::max(), true),
            "1.23e9223372036854775809");
  EXPECT_EQ(FormatAsLiteral(123, std::numeric_limits<int64_t>::min(), true),
            "1.23e-9223372036854775806");
  EXPECT_EQ(FormatAsLiteral(uint64_t{1} << 63, 0, true, /*is_negative=*/true),
            "-9223372036854775808.0");
  EXPECT_EQ(FormatAsLiteral(uint64_t{1} << 63, -1, false, /*is_negative=*/true),
            "-0x4000000000000000.0");
  EXPECT_EQ(FormatAsLiteral(std::numeric_limits<uint64_t>::max(), 0, true),
            "18446744073709551615.0");
  EXPECT_EQ(FormatAsLiteral(std::numeric_limits<uint64_t>::max(), -4, false),
            "0xFFFFFFFFFFFFFFF.F");
}

}  // namespace
}  // namespace Carbon
