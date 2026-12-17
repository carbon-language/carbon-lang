// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_BENCHMARKING_MEM_USAGE_COUNTERS_H_
#define CARBON_TOOLCHAIN_BENCHMARKING_MEM_USAGE_COUNTERS_H_

#include <benchmark/benchmark.h>

#include <cstdint>

#include "common/check.h"
#include "llvm/ADT/StringRef.h"
#include "toolchain/base/mem_usage.h"

namespace Carbon::Testing {

// The memory sizes of interest, in bytes, summed across all compiled files.
struct MemSizes {
  int64_t total = 0;
  int64_t total_reserved = 0;
  int64_t sem_ir = 0;
  int64_t insts = 0;
  int64_t inst_locs = 0;
  int64_t constant_values = 0;
  int64_t inst_blocks = 0;
  int64_t allocator = 0;
};

// Returns whether `label` accounts for SemIR source-location storage.
inline auto IsSemIRInstLocsLabel(llvm::StringRef label) -> bool {
  return label == "sem_ir_.insts_.loc_ids_" ||
         label == "sem_ir_.clang_source_locs_";
}

// Sums the memory usage collected by the driver into the sizes of interest.
// The specific `sem_ir_.*` sizes are also included in the overall `sem_ir`
// size, which sums every `sem_ir_.*` label.
inline auto SumMemUsage(const MemUsage& mem_usage) -> MemSizes {
  MemSizes sizes;
  for (const MemUsage::Entry& entry : mem_usage.entries()) {
    llvm::StringRef label = entry.label;
    sizes.total += entry.used_bytes;
    sizes.total_reserved += entry.reserved_bytes;
    if (label.starts_with("sem_ir_")) {
      sizes.sem_ir += entry.used_bytes;
    }
    if (label == "sem_ir_.insts_.values_") {
      sizes.insts += entry.used_bytes;
    } else if (IsSemIRInstLocsLabel(label)) {
      sizes.inst_locs += entry.used_bytes;
    } else if (label == "sem_ir_.constant_values_.values_") {
      sizes.constant_values += entry.used_bytes;
    } else if (label == "sem_ir_.inst_blocks_.values_") {
      sizes.inst_blocks += entry.used_bytes;
    } else if (label == "sem_ir_.allocator_") {
      sizes.allocator += entry.used_bytes;
    }
  }
  return sizes;
}

// Records the memory sizes of interest from `mem_usage` as benchmark counters.
// The `Mem` prefix marks these as memory-cost metrics (smaller is better) for
// `scripts/bench_runner.py`.
inline auto RecordMemUsageCounters(benchmark::State& state,
                                   const MemUsage& mem_usage,
                                   bool has_sem_ir = true) -> void {
  MemSizes sizes = SumMemUsage(mem_usage);
  CARBON_CHECK(sizes.total > 0, "no memory usage was recorded");

  auto set = [&](const char* name, int64_t bytes) {
    state.counters[name] = benchmark::Counter(static_cast<double>(bytes));
  };
  set("MemTotal", sizes.total);
  set("MemTotalReserved", sizes.total_reserved);
  if (has_sem_ir) {
    // Guard against a `MemUsage` label being renamed out from under us, which
    // would otherwise silently report zero sizes.
    CARBON_CHECK(sizes.insts > 0, "no SemIR instruction memory was recorded");
    set("MemSemIR", sizes.sem_ir);
    set("MemSemIRInsts", sizes.insts);
    set("MemSemIRInstLocs", sizes.inst_locs);
    set("MemSemIRConstantValues", sizes.constant_values);
    set("MemSemIRInstBlocks", sizes.inst_blocks);
    set("MemSemIRAllocator", sizes.allocator);
  }
}

}  // namespace Carbon::Testing

#endif  // CARBON_TOOLCHAIN_BENCHMARKING_MEM_USAGE_COUNTERS_H_
