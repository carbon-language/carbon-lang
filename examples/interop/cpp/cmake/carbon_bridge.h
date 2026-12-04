// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_BRIDGE_H_
#define CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_BRIDGE_H_

#include "legacy_math.h"

// This header is imported by Carbon, but not included by legacy_math.cpp.
inline int CarbonAdjustment() { return 2; }

#endif  // CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_BRIDGE_H_
