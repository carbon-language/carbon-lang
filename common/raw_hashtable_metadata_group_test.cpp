// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/raw_hashtable_metadata_group.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

namespace Carbon::RawHashtable {
namespace {

constexpr ssize_t ChunkSize = MetadataGroup::GrowthChunkSize;

auto VerifyClearedCopy(const uint8_t* src, const uint8_t* dst_low,
                       const uint8_t* dst_high, ssize_t size,
                       uint64_t present_mask) -> void {
  uint64_t expected_mask = 0;
  for (ssize_t i = 0; i < size; ++i) {
    bool is_present = (src[i] & MetadataGroup::PresentMask) != 0;
    uint8_t expected = is_present ? src[i] : MetadataGroup::Empty;
    EXPECT_EQ(dst_low[i], expected) << "dst_low mismatch at index " << i;
    EXPECT_EQ(dst_high[i], expected) << "dst_high mismatch at index " << i;
    if (is_present) {
      expected_mask |= uint64_t{1} << i;
    }
  }
  EXPECT_EQ(present_mask, expected_mask);
}

TEST(MetadataGroupTest, CopyClearedGrowthChunkAllEmptyDeletedAndPresent) {
  std::array<uint8_t, ChunkSize> src;
  std::array<uint8_t, ChunkSize> dst_low;
  std::array<uint8_t, ChunkSize> dst_high;

  // All empty.
  src.fill(MetadataGroup::Empty);
  dst_low.fill(0xAA);
  dst_high.fill(0x55);
  uint64_t mask = MetadataGroup::CopyClearedGrowthChunk(
      src.data(), dst_low.data(), dst_high.data());
  VerifyClearedCopy(src.data(), dst_low.data(), dst_high.data(), ChunkSize,
                    mask);
  EXPECT_EQ(mask, 0U);

  // All deleted -> cleared to empty, mask is 0.
  src.fill(MetadataGroup::Deleted);
  dst_low.fill(0xAA);
  dst_high.fill(0x55);
  mask = MetadataGroup::CopyClearedGrowthChunk(src.data(), dst_low.data(),
                                               dst_high.data());
  VerifyClearedCopy(src.data(), dst_low.data(), dst_high.data(), ChunkSize,
                    mask);
  EXPECT_EQ(mask, 0U);

  // All present with distinct tags -> preserved verbatim, mask is all ones.
  for (ssize_t i = 0; i < ChunkSize; ++i) {
    src[i] = static_cast<uint8_t>(MetadataGroup::PresentMask | (i * 2 + 1));
  }
  dst_low.fill(0xAA);
  dst_high.fill(0x55);
  mask = MetadataGroup::CopyClearedGrowthChunk(src.data(), dst_low.data(),
                                               dst_high.data());
  VerifyClearedCopy(src.data(), dst_low.data(), dst_high.data(), ChunkSize,
                    mask);
  EXPECT_EQ(mask, ~uint64_t{0});
}

TEST(MetadataGroupTest, CopyClearedGrowthChunkSinglePresentAtEveryPosition) {
  std::array<uint8_t, ChunkSize> src;
  std::array<uint8_t, ChunkSize> dst_low;
  std::array<uint8_t, ChunkSize> dst_high;

  for (ssize_t pos = 0; pos < ChunkSize; ++pos) {
    SCOPED_TRACE(pos);
    for (ssize_t i = 0; i < ChunkSize; ++i) {
      src[i] = (i % 2 == 0) ? MetadataGroup::Deleted : MetadataGroup::Empty;
    }
    // Include tags with low bit 0 and 1 across positions (including 0x80 and
    // 0x81) to ensure clearing `Deleted` never corrupts present tags.
    src[pos] = static_cast<uint8_t>(MetadataGroup::PresentMask | (pos & 0x7F));
    dst_low.fill(0xAA);
    dst_high.fill(0x55);
    uint64_t mask = MetadataGroup::CopyClearedGrowthChunk(
        src.data(), dst_low.data(), dst_high.data());
    VerifyClearedCopy(src.data(), dst_low.data(), dst_high.data(), ChunkSize,
                      mask);
    EXPECT_EQ(mask, uint64_t{1} << pos);
  }
}

TEST(MetadataGroupTest, CopyClearedGrowthChunkAllTagsAndUnaligned) {
  // Exercise all 128 present tag values (`0x80..0xFF`) plus `Empty` and
  // `Deleted` across mixed chunks, using +1 byte unaligned slices surrounded by
  // leading and trailing sentinel bytes.
  std::array<uint8_t, ChunkSize + 2> src_buf;
  std::array<uint8_t, ChunkSize + 2> dst_low_buf;
  std::array<uint8_t, ChunkSize + 2> dst_high_buf;

  // Two unaligned all-present chunks sweep every tag `0x80..0xFF`.
  for (ssize_t half = 0; half < 2; ++half) {
    src_buf.fill(0xEE);
    dst_low_buf.fill(0xAA);
    dst_high_buf.fill(0x55);
    uint8_t* src = src_buf.data() + 1;
    uint8_t* dst_low = dst_low_buf.data() + 1;
    uint8_t* dst_high = dst_high_buf.data() + 1;

    for (ssize_t i = 0; i < ChunkSize; ++i) {
      src[i] = static_cast<uint8_t>(MetadataGroup::PresentMask |
                                    (half * ChunkSize + i));
    }

    uint64_t mask =
        MetadataGroup::CopyClearedGrowthChunk(src, dst_low, dst_high);
    VerifyClearedCopy(src, dst_low, dst_high, ChunkSize, mask);
    EXPECT_EQ(mask, ~uint64_t{0});
    EXPECT_EQ(dst_low_buf[0], 0xAA);
    EXPECT_EQ(dst_low_buf[ChunkSize + 1], 0xAA);
    EXPECT_EQ(dst_high_buf[0], 0x55);
    EXPECT_EQ(dst_high_buf[ChunkSize + 1], 0x55);
  }

  // Three mixed phases interleaving Empty, Deleted, and present bytes at +1
  // byte unaligned offsets.
  for (ssize_t phase = 0; phase < 3; ++phase) {
    src_buf.fill(0xEE);
    dst_low_buf.fill(0xAA);
    dst_high_buf.fill(0x55);
    uint8_t* src = src_buf.data() + 1;
    uint8_t* dst_low = dst_low_buf.data() + 1;
    uint8_t* dst_high = dst_high_buf.data() + 1;

    for (ssize_t i = 0; i < ChunkSize; ++i) {
      ssize_t kind = (i + phase) % 3;
      if (kind == 0) {
        src[i] = MetadataGroup::Empty;
      } else if (kind == 1) {
        src[i] = MetadataGroup::Deleted;
      } else {
        src[i] = static_cast<uint8_t>(MetadataGroup::PresentMask |
                                      ((i * 3 + phase * 17) & 0x7F));
      }
    }

    uint64_t mask =
        MetadataGroup::CopyClearedGrowthChunk(src, dst_low, dst_high);
    VerifyClearedCopy(src, dst_low, dst_high, ChunkSize, mask);
    EXPECT_EQ(dst_low_buf[0], 0xAA);
    EXPECT_EQ(dst_low_buf[ChunkSize + 1], 0xAA);
    EXPECT_EQ(dst_high_buf[0], 0x55);
    EXPECT_EQ(dst_high_buf[ChunkSize + 1], 0x55);
  }
}

TEST(MetadataGroupTest, CopyClearedSmallSizesAndBounds) {
  for (ssize_t size = GroupSize; size < ChunkSize; size += GroupSize) {
    SCOPED_TRACE(size);
    std::array<uint8_t, ChunkSize> src;
    std::array<uint8_t, ChunkSize> dst_low;
    std::array<uint8_t, ChunkSize> dst_high;

    // Fill past `size` with present bytes so any over-read or over-write is
    // caught immediately.
    src.fill(MetadataGroup::PresentMask | 0x7F);
    dst_low.fill(0xAA);
    dst_high.fill(0x55);
    for (ssize_t i = 0; i < size; ++i) {
      if (i % 3 == 0) {
        src[i] = MetadataGroup::Empty;
      } else if (i % 3 == 1) {
        src[i] = MetadataGroup::Deleted;
      } else {
        src[i] = static_cast<uint8_t>(MetadataGroup::PresentMask | (i & 0x7F));
      }
    }

    uint64_t mask = MetadataGroup::CopyClearedSmall(src.data(), dst_low.data(),
                                                    dst_high.data(), size);
    VerifyClearedCopy(src.data(), dst_low.data(), dst_high.data(), size, mask);
    EXPECT_EQ(mask >> size, 0U);
    for (ssize_t i = size; i < ChunkSize; ++i) {
      EXPECT_EQ(dst_low[i], 0xAA);
      EXPECT_EQ(dst_high[i], 0x55);
    }
  }
}

}  // namespace
}  // namespace Carbon::RawHashtable
