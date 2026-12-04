// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_EXAMPLES_INTEROP_CPP_MANDELBROT_SUITE_H_
#define CARBON_EXAMPLES_INTEROP_CPP_MANDELBROT_SUITE_H_

#include <stdint.h>

// Sum the weighted iterations over [first_row, end_row) in the full image.
using RowRangeKernel = int64_t (*)(int width, int height, int cap,
                                   int first_row, int end_row);
int RunSuite(RowRangeKernel kernel);

#endif  // CARBON_EXAMPLES_INTEROP_CPP_MANDELBROT_SUITE_H_
