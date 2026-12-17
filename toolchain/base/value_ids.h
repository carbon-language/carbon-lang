// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_BASE_VALUE_IDS_H_
#define CARBON_TOOLCHAIN_BASE_VALUE_IDS_H_

#include <string>

#include "common/check.h"
#include "common/hashing.h"
#include "common/hashing_llvm.h"
#include "common/ostream.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/YAMLParser.h"
#include "toolchain/base/index_base.h"

namespace Carbon {

// The value of a real literal token.
//
// This is either a dyadic fraction (mantissa * 2^exponent) or a decadic
// fraction (mantissa * 10^exponent).
//
// These values are not canonicalized, because we don't expect them to repeat.
// We use RealIds in SemIR::FloatLiteralValues, and this results in all real
// literals being distinct constants, even if they represent the same value.
// TODO: Address this by using a different representation in SemIR.
struct Real : public Printable<Real> {
  auto Print(llvm::raw_ostream& output_stream) const -> void {
    mantissa.print(output_stream, /*isSigned=*/true);
    output_stream << "*" << (is_decimal ? "10" : "2") << "^" << exponent;
  }

  // Note that two `Real`s might not compare equal if they were written
  // differently in user code, even if they are mathematically equal.
  friend auto operator==(const Real& lhs, const Real& rhs) -> bool {
    return lhs.mantissa.getBitWidth() == rhs.mantissa.getBitWidth() &&
           lhs.mantissa == rhs.mantissa &&
           lhs.exponent.getBitWidth() == rhs.exponent.getBitWidth() &&
           lhs.exponent == rhs.exponent && lhs.is_decimal == rhs.is_decimal;
  }
  friend auto CarbonHashValue(const Real& real) -> HashCode {
    Hasher hasher;
    hasher.Hash(real.mantissa, real.exponent, real.is_decimal);
    return static_cast<HashCode>(hasher);
  }

  // Prints this real value as a Carbon floating-point literal.
  auto PrintAsLiteral(llvm::raw_ostream& out) const -> void;

  // The mantissa, represented as a signed integer.
  llvm::APInt mantissa;

  // The exponent, represented as a signed integer.
  llvm::APInt exponent;

  // If false, the value is mantissa * 2^exponent.
  // If true, the value is mantissa * 10^exponent.
  // TODO: This field increases Real from 32 bytes to 40 bytes. Consider
  // changing how it's tracked for space savings.
  bool is_decimal;
};

// Corresponds to a float value represented by an APFloat. This is used for
// floating-point values in SemIR.
struct FloatId : public IdBase<FloatId> {
  static constexpr llvm::StringLiteral Label = "float";
  static const FloatId None;
  using IdBase::IdBase;
};
inline constexpr FloatId FloatId::None(FloatId::NoneIndex);

// Corresponds to a Real value.
struct RealId : public IdBase<RealId> {
  // TODO: We don't use Diagnostics::TypeInfo here for layering reasons.
  struct DiagnosticType {
    using StorageType = std::string;
  };

  static constexpr llvm::StringLiteral Label = "real";
  static const RealId None;
  using IdBase::IdBase;
};
inline constexpr RealId RealId::None(RealId::NoneIndex);

// Corresponds to StringRefs for identifiers.
//
// `NameId` relies on the values of this type other than `None` all being
// non-negative.
struct IdentifierId : public IdBase<IdentifierId> {
  static constexpr llvm::StringLiteral Label = "identifier";
  static const IdentifierId None;
  using IdBase::IdBase;
};
inline constexpr IdentifierId IdentifierId::None(IdentifierId::NoneIndex);

// The name of a package, which is either an identifier or the special `Core`
// package name.
//
// TODO: Consider also treating `Main` and `Cpp` as special package names.
struct PackageNameId : public IdBase<PackageNameId> {
  static constexpr llvm::StringLiteral Label = "package";
  static const PackageNameId None;
  static const PackageNameId Core;
  static const PackageNameId Cpp;

  // Returns the PackageNameId corresponding to a particular IdentifierId.
  static auto ForIdentifier(IdentifierId id) -> PackageNameId {
    return PackageNameId(id.index);
  }

  using IdBase::IdBase;

  // Returns the IdentifierId corresponding to this PackageNameId, or `None` if
  // this is a special package name.
  auto AsIdentifierId() const -> IdentifierId {
    return index >= 0 ? IdentifierId(index) : IdentifierId::None;
  }

  // Returns the special package name corresponding to this PackageNameId.
  // Requires that this name is not an identifier name.
  auto AsSpecialName() const -> llvm::StringLiteral {
    CARBON_CHECK(index <= NoneIndex);
    if (*this == None) {
      return "Main";
    }
    if (*this == Core) {
      return "Core";
    }
    if (*this == Cpp) {
      return "Cpp";
    }
    CARBON_FATAL("Unknown special package name kind {0}", index);
  }

  auto Print(llvm::raw_ostream& out) const -> void {
    if (index <= NoneIndex) {
      out << Label << AsSpecialName();
    } else {
      IdBase::Print(out);
    }
  }
};
inline constexpr PackageNameId PackageNameId::None(PackageNameId::NoneIndex);
inline constexpr PackageNameId PackageNameId::Core(PackageNameId::NoneIndex -
                                                   1);
inline constexpr PackageNameId PackageNameId::Cpp(PackageNameId::NoneIndex - 2);

// Corresponds to StringRefs for string literals.
struct StringLiteralValueId : public IdBase<StringLiteralValueId> {
  static constexpr llvm::StringLiteral Label = "string";
  static const StringLiteralValueId None;
  using IdBase::IdBase;
};
inline constexpr StringLiteralValueId StringLiteralValueId::None(
    StringLiteralValueId::NoneIndex);

}  // namespace Carbon

#endif  // CARBON_TOOLCHAIN_BASE_VALUE_IDS_H_
