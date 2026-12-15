// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/base/value_store.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>

#include "llvm/ADT/StringRef.h"
#include "toolchain/base/value_ids.h"

namespace Carbon::Testing {
namespace {

using ::testing::Eq;
using ::testing::Not;

TEST(ValueStore, Real) {
  Real real1{.mantissa = llvm::APInt(64, 1),
             .exponent = llvm::APInt(64, 11),
             .is_decimal = true};
  Real real2{.mantissa = llvm::APInt(64, 2),
             .exponent = llvm::APInt(64, 22),
             .is_decimal = false,
             .is_negative = true};
  Real neg_zero{.mantissa = llvm::APInt(64, 0),
                .exponent = llvm::APInt(64, -1, /*isSigned=*/true),
                .is_decimal = true,
                .is_negative = true};

  ValueStore<RealId, Real> reals;
  RealId id1 = reals.Add(real1);
  RealId id2 = reals.Add(real2);
  RealId id3 = reals.Add(neg_zero);

  ASSERT_TRUE(id1.has_value());
  ASSERT_TRUE(id2.has_value());
  ASSERT_TRUE(id3.has_value());
  EXPECT_THAT(id1, Not(Eq(id2)));
  EXPECT_THAT(id1, Not(Eq(id3)));
  EXPECT_THAT(id2, Not(Eq(id3)));

  const auto& real1_copy = reals.Get(id1);
  EXPECT_THAT(real1.mantissa, Eq(real1_copy.mantissa));
  EXPECT_THAT(real1.exponent, Eq(real1_copy.exponent));
  EXPECT_THAT(real1.is_decimal, Eq(real1_copy.is_decimal));
  EXPECT_THAT(real1.is_negative, Eq(real1_copy.is_negative));

  const auto& real2_copy = reals.Get(id2);
  EXPECT_THAT(real2.mantissa, Eq(real2_copy.mantissa));
  EXPECT_THAT(real2.exponent, Eq(real2_copy.exponent));
  EXPECT_THAT(real2.is_decimal, Eq(real2_copy.is_decimal));
  EXPECT_THAT(real2.is_negative, Eq(real2_copy.is_negative));

  const auto& neg_zero_copy = reals.Get(id3);
  EXPECT_THAT(neg_zero.mantissa, Eq(neg_zero_copy.mantissa));
  EXPECT_THAT(neg_zero.exponent, Eq(neg_zero_copy.exponent));
  EXPECT_THAT(neg_zero.is_decimal, Eq(neg_zero_copy.is_decimal));
  EXPECT_THAT(neg_zero.is_negative, Eq(neg_zero_copy.is_negative));
}

TEST(ValueStore, StringRefIteratorArrow) {
  ValueStore<IdentifierId, llvm::StringRef> store;
  store.Add("hello");

  // Non-const values() returns MutableRange which uses Iterator
  auto mutable_range = store.values();
  auto it = mutable_range.begin();
  // This calls Iterator::operator->
  EXPECT_EQ(it->size(), 5);
}

TEST(ValueStore, IteratorConversion) {
  ValueStore<IdentifierId, llvm::StringRef> store;
  store.Add("hello");

  auto mutable_range = store.values();
  ValueStore<IdentifierId, llvm::StringRef>::Iterator it =
      mutable_range.begin();
  ValueStore<IdentifierId, llvm::StringRef>::ConstIterator cit = it;
  EXPECT_EQ(*cit, "hello");
}

}  // namespace
}  // namespace Carbon::Testing
