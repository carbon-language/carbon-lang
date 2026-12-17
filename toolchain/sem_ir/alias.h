// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_SEM_IR_ALIAS_H_
#define CARBON_TOOLCHAIN_SEM_IR_ALIAS_H_

#include "toolchain/base/value_store.h"
#include "toolchain/sem_ir/entity_with_params_base.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::SemIR {

class File;

// The alias-specific fields of `Alias`.
struct AliasFields {
  // The `ExprRegion` that computes the alias's target. This region should
  // ordinarily only be used to access the constant value of its `result_id`.
  ExprRegionId target_region_id = ExprRegionId::None;
};

// An alias.
struct Alias : public EntityWithParamsBase,
               public AliasFields,
               public Printable<Alias> {
  auto Print(llvm::raw_ostream& out) const -> void {
    out << "{";
    PrintBaseFields(out);
    out << ", target_region_id: " << target_region_id;
    out << "}";
  }
};

// Returns the ID of the instruction whose constant value is the alias's
// target.
auto GetAliasTargetId(const File& file, AliasId alias_id) -> InstId;

using AliasStore = ValueStore<AliasId, Alias, Tag<CheckIRId>>;

}  // namespace Carbon::SemIR

namespace Carbon {
extern template class ValueStore<SemIR::AliasId, SemIR::Alias,
                                 Tag<SemIR::CheckIRId>>;
}  // namespace Carbon

#endif  // CARBON_TOOLCHAIN_SEM_IR_ALIAS_H_
