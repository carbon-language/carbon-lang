// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/raw_hashtable_metadata_group.h"

#include "llvm/ADT/StringExtras.h"

namespace Carbon::RawHashtable {

auto MetadataGroup::Print(llvm::raw_ostream& out) const -> void {
  out << "[";
  llvm::ListSeparator sep;
  for (uint8_t byte : metadata_bytes) {
    out << sep << llvm::formatv("{0:x2}", byte);
  }
  out << "]";
}

auto MetadataGroup::CopyClearedSmall(const uint8_t* src, uint8_t* dst_low,
                                     uint8_t* dst_high, ssize_t size)
    -> uint64_t {
  CARBON_DCHECK(size > 0 && size < GrowthChunkSize && size % Size == 0,
                "Invalid small metadata size: {0}", size);
  uint64_t present_mask = 0;
  for (ssize_t offset = 0; offset < size; offset += 8) {
    present_mask |= PortableCopyClearedWord(src + offset, dst_low + offset,
                                            dst_high + offset)
                    << offset;
  }
  return present_mask;
}

}  // namespace Carbon::RawHashtable
