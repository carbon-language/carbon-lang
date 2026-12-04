// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "suite.h"

int64_t MandelbrotRows(int width, int height, int cap, int first_row,
                       int end_row);

int main() { return RunSuite(&MandelbrotRows); }
