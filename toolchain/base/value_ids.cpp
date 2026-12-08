// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/base/value_ids.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"

namespace Carbon {

// Returns `lhs + rhs` as a signed `APInt`, widening by 1 bit if needed to avoid
// signed overflow.
static auto AddSigned(const llvm::APInt& lhs, int64_t rhs) -> llvm::APInt {
  unsigned width = std::max<unsigned>(lhs.getBitWidth(), 64);
  llvm::APInt a = lhs.sext(width);
  llvm::APInt b(width, rhs, /*isSigned=*/true);
  bool overflow = false;
  llvm::APInt sum = a.sadd_ov(b, overflow);
  if (overflow) {
    sum = lhs.sext(width + 1) + llvm::APInt(width + 1, rhs, /*isSigned=*/true);
  }
  return sum;
}

// Prints `digits` with a radix point at `frac_digits` digits from the right
// (`frac_digits <= digits.size()`), trimming trailing fractional zeros while
// keeping at least one digit on each side of the point.
static auto PrintFixedPoint(llvm::raw_ostream& out, llvm::StringRef digits,
                            size_t frac_digits) -> void {
  size_t int_digits = digits.size() - frac_digits;
  llvm::StringRef int_part = digits.take_front(int_digits);
  llvm::StringRef frac_part = digits.drop_front(int_digits).rtrim('0');
  out << (int_part.empty() ? "0" : int_part) << '.'
      << (frac_part.empty() ? "0" : frac_part);
}

auto Real::PrintAsLiteral(llvm::raw_ostream& out) const -> void {
  if (mantissa.isNegative()) {
    out << '-';
  }
  if (!is_decimal) {
    out << "0x";
  }
  if (mantissa.isZero()) {
    out << "0.0";
    return;
  }

  llvm::APInt abs_mantissa = mantissa.abs();
  unsigned radix = is_decimal ? 10 : 16;
  // We print our binary representation as hexadecimal, but the exponent is
  // still a base-2 exponent, so each additional digit printed before the radix
  // point corresponds to a change in exponent of 4, not 1. For example,
  // 0x10.0p+0 == 0x1.0p+4.
  int64_t exp_per_digit = is_decimal ? 1 : 4;

  // Try to print without an exponent by placing the radix point within or
  // adjacent to the mantissa digits. For hexadecimal, shift the mantissa by up
  // to 3 bits to align the binary exponent to a multiple of 4.
  unsigned bit_shift = is_decimal ? 0 : exponent.sextOrTrunc(2).getZExtValue();
  llvm::APInt shifted_exp =
      bit_shift == 0 ? exponent
                     : AddSigned(exponent, -static_cast<int64_t>(bit_shift));
  if (!shifted_exp.isStrictlyPositive()) {
    // Only materialize the shifted mantissa if the shifted exponent could
    // possibly fit within the digit count.
    uint64_t max_digits =
        is_decimal ? (abs_mantissa.getActiveBits() / 3 + 2)
                   : ((abs_mantissa.getActiveBits() + bit_shift + 3) / 4);
    if (shifted_exp.abs().ule(max_digits * exp_per_digit)) {
      llvm::APInt fixed_mantissa =
          bit_shift == 0
              ? abs_mantissa
              : abs_mantissa.zext(abs_mantissa.getBitWidth() + bit_shift)
                    .shl(bit_shift);
      llvm::SmallString<32> digits;
      fixed_mantissa.toString(digits, radix, /*Signed=*/false);
      size_t frac_digits = shifted_exp.abs().getZExtValue() / exp_per_digit;
      if (frac_digits <= digits.size()) {
        PrintFixedPoint(out, digits, frac_digits);
        return;
      }
    }
  }

  // Otherwise, print with an exponent and one significant digit to the left of
  // the radix point.
  llvm::SmallString<32> digits;
  abs_mantissa.toString(digits, radix, /*Signed=*/false);
  PrintFixedPoint(out, digits, digits.size() - 1);
  llvm::APInt adj_exp = AddSigned(
      exponent, static_cast<int64_t>(digits.size() - 1) * exp_per_digit);
  out << (is_decimal ? 'e' : 'p') << adj_exp;
}

}  // namespace Carbon
