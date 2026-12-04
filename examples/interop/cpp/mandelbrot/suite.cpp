// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "suite.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iterator>

int RunSuite(RowRangeKernel kernel) {
  const char* mode = std::getenv("BENCH_CALLBACK_MODE");
  if (!mode) {
    mode = "tile";
  }
  const bool per_row = std::strcmp(mode, "row") == 0;
  if (!per_row && std::strcmp(mode, "tile") != 0) {
    std::fprintf(stderr, "Unknown callback mode: %s\n", mode);
    return 1;
  }
  constexpr struct {
    int width;
    int height;
    int cap;
  } workloads[] = {
      {8, 6, 12},       // Small, independently checked smoke case.
      {480, 320, 96},   // Small rendered tile.
      {768, 512, 128},  // Larger rendered tile.
      {960, 640, 160},  // Larger tile with a deeper iteration budget.
  };

  int checksums[std::size(workloads)]{};
  int callbacks = 0;
  timespec start{};
  if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
    std::perror("clock_gettime");
    return 1;
  }
  for (std::size_t i = 0; i < std::size(workloads); ++i) {
    const auto& workload = workloads[i];
    const int stride = per_row ? 1 : workload.height;
    std::int64_t sum = 0;
    for (int first = 0; first < workload.height; first += stride) {
      sum += kernel(workload.width, workload.height, workload.cap, first,
                    first + stride);
      ++callbacks;
    }
    checksums[i] = static_cast<int>(sum % 2147483647);
  }
  timespec end{};
  if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
    std::perror("clock_gettime");
    return 1;
  }
  const long long elapsed_ns = (end.tv_sec - start.tv_sec) * 1000000000LL +
                               (end.tv_nsec - start.tv_nsec);

  for (std::size_t i = 0; i < std::size(workloads); ++i) {
    const auto& workload = workloads[i];
    std::printf("%dx%d cap=%d checksum=%d\n", workload.width, workload.height,
                workload.cap, checksums[i]);
  }
  std::fprintf(stderr, "kernel_elapsed_ns=%lld callbacks=%d mode=%s\n",
               elapsed_ns, callbacks, mode);
  return 0;
}
