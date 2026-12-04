// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_EXAMPLES_INTEROP_CPP_SPAN_SPAN_API_H_
#define CARBON_EXAMPLES_INTEROP_CPP_SPAN_SPAN_API_H_

#include <cstddef>
#include <cstdint>
#include <span>

namespace span_demo {

using IntSpan = std::span<std::int32_t, std::dynamic_extent>;
using ConstIntSpan = std::span<const std::int32_t>;
using ConstIntPtr = const std::int32_t*;

// The caller keeps the backing storage alive. These operations never retain a
// view, and the pointer and count must describe a valid range.
IntSpan MakeSpan(std::int32_t* data, std::size_t count);
IntSpan Subspan(IntSpan view, std::size_t offset, std::size_t count);
IntSpan DefaultEmpty();

std::size_t Size(IntSpan view);
bool HasDataAt(IntSpan view, const std::int32_t* data);
bool HasNullData(IntSpan view);
// The caller checks that the index is in range.
std::int32_t ReadAt(IntSpan view, std::size_t index);
void Fill(IntSpan view, std::int32_t value);

bool SameAddress(ConstIntPtr lhs, ConstIntPtr rhs);
using ReadOnlyCallback = std::int32_t (*)(ConstIntSpan, ConstIntPtr);
std::int32_t CheckCppOwnedSpan(ReadOnlyCallback callback);

}  // namespace span_demo

#endif  // CARBON_EXAMPLES_INTEROP_CPP_SPAN_SPAN_API_H_
