// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "span_api.h"

namespace span_demo {

IntSpan MakeSpan(std::int32_t* data, std::size_t count) {
  return IntSpan(data, count);
}

IntSpan Subspan(IntSpan view, std::size_t offset, std::size_t count) {
  return view.subspan(offset, count);
}

IntSpan DefaultEmpty() { return {}; }

std::size_t Size(IntSpan view) { return view.size(); }

bool HasDataAt(IntSpan view, const std::int32_t* data) {
  return view.data() == data;
}

bool HasNullData(IntSpan view) { return view.data() == nullptr; }

std::int32_t ReadAt(IntSpan view, std::size_t index) { return view[index]; }

void Fill(IntSpan view, std::int32_t value) {
  for (std::int32_t& element : view) {
    element = value;
  }
}

bool SameAddress(ConstIntPtr lhs, ConstIntPtr rhs) { return lhs == rhs; }

std::int32_t CheckCppOwnedSpan(ReadOnlyCallback callback) {
  const std::int32_t backing[] = {3, 5, 8};
  const ConstIntSpan view(backing);
  if (const auto status = callback(view, backing); status != 0) {
    return status;
  }

  // Vary one property at a time while every address still points to live data.
  const std::int32_t other[] = {3, 5, 8};
  if (callback(ConstIntSpan(other), backing) != 10) {
    return 13;
  }
  if (callback(view.first(2), backing) != 11) {
    return 14;
  }
  const std::int32_t changed[] = {3, 5, 13};
  if (callback(ConstIntSpan(changed), changed) != 12) {
    return 15;
  }
  return 0;
}

}  // namespace span_demo
