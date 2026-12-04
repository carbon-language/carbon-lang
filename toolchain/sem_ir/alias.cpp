// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/sem_ir/alias.h"

#include "toolchain/base/value_store_impl.h"
#include "toolchain/sem_ir/file.h"

namespace Carbon::SemIR {

auto GetAliasTargetId(const File& file, AliasId alias_id) -> InstId {
  auto region_id = file.aliases().Get(alias_id).target_region_id;
  return file.expr_regions().Get(region_id).result_id;
}

}  // namespace Carbon::SemIR

namespace Carbon {
template class ValueStore<SemIR::AliasId, SemIR::Alias, Tag<SemIR::CheckIRId>>;
}  // namespace Carbon
