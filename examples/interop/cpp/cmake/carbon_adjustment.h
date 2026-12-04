// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_ADJUSTMENT_H_
#define CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_ADJUSTMENT_H_

// This header is reached through carbon_bridge.h, not by legacy_math.cpp.
inline int CarbonAdjustment() { return 2; }

#endif  // CARBON_EXAMPLES_INTEROP_CPP_CMAKE_CARBON_ADJUSTMENT_H_
