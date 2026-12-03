// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_PERIOD_SELF_H_
#define CARBON_TOOLCHAIN_CHECK_PERIOD_SELF_H_

#include "toolchain/check/context.h"
#include "toolchain/check/subst.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::Check {

// Introduce `.Self` as a symbolic binding into the current scope, and return
// the `SymbolicBinding` instruction.
//
// The type of `.Self` must be a `FacetType`, so that it gets wrapped in
// `FacetAccessType` when used in a type position, such as in `U: I(.Self)`.
// This allows substitution with other facet values without requiring an
// additional `FacetAccessType` to be inserted.
auto MakePeriodSelfFacetValue(Context& context, SemIR::LocId loc_id,
                              SemIR::TypeId self_type_id) -> SemIR::InstId;

using SubstPeriodSelfRebuildInst =
    llvm::function_ref<auto(SemIR::Inst)->SemIR::InstId>;

// Replace `.Self` references in `const_id` with `period_self_replacement_id`.
//
// The `rebuild` callback can optionally be specified to override how an
// instruction is re-constructed to form an InstId after replacement. It can
// return None to fall back to the default of evaluating the inst.
auto SubstPeriodSelf(Context& context, SemIR::LocId loc_id,
                     SemIR::ConstantId const_id,
                     SemIR::ConstantId period_self_replacement_id,
                     SubstPeriodSelfRebuildInst rebuild = nullptr)
    -> SemIR::ConstantId;

// Replace `.Self` references in the specific of the interface or named
// constraint with `period_self_replacement_id`.
//
// The `rebuild` callback can optionally be specified to override how an
// instruction is re-constructed to form an InstId after replacement. It can
// return None to fall back to the default of evaluating the inst.
auto SubstPeriodSelf(Context& context, SemIR::LocId loc_id,
                     SemIR::SpecificInterface interface,
                     SemIR::ConstantId period_self_replacement_id,
                     SubstPeriodSelfRebuildInst rebuild = nullptr)
    -> SemIR::SpecificInterface;
auto SubstPeriodSelf(Context& context, SemIR::LocId loc_id,
                     SemIR::SpecificNamedConstraint constraint,
                     SemIR::ConstantId period_self_replacement_id,
                     SubstPeriodSelfRebuildInst rebuild = nullptr)
    -> SemIR::SpecificNamedConstraint;

// Replace `.Self` references with the self-type. The `facet_type_inst_id` must
// be a `FacetType` instruction (or error).
//
// Unlike SubstPeriodSelf, which works with constant values and thus canonical
// instructions, this operation is meant for non-canonical facet type
// instructions. A new FacetType instruction is added to the current InstBlock
// and returned if anything does get replaced, and the original instruction ID
// is preserved otherwise.
auto SubstPeriodSelfInFacetType(Context& context, SemIR::LocId loc_id,
                                SemIR::InstId self_inst_id,
                                SemIR::TypeInstId facet_type_inst_id)
    -> SemIR::TypeInstId;

// Returns whether the constant value of `inst_id` is a reference to `.Self`.
//
// If `canonicalize` is true, look at the constant value of `inst_id` and get
// the canonicalized facet to look through FacetAccessType.
auto IsPeriodSelf(Context& context, SemIR::InstId inst_id,
                  bool canonicalize = true) -> bool;

// Find all `.Self` with their frozen flag set in the EntityName and replace
// them with a new `.Self` where the frozen flag is disabled. The frozen flag
// prevents substiting `.Self` while inside the construction of a facet type,
// and this frees them up to be replaced from outside the facet type, or allows
// to constant comparison with values from outside the facet type.
//
// This supports substitution in a canonical or non-canonical instruction.
auto ThawPeriodSelf(Context& context, SemIR::LocId loc_id,
                    SemIR::InstId inst_id) -> SemIR::InstId;

// Find all `.Self` with their frozen flag unset in the EntityName and replace
// them with a new `.Self` where the frozen flag is enabled. The frozen flag
// prevents substiting `.Self` while inside the construction of a facet type,
// but this is used to enable comparison between the instructions and other
// frozen instructions inside the construction of a facet type.
auto FreezePeriodSelf(Context& context, SemIR::LocId loc_id,
                      SemIR::ConstantId const_id) -> SemIR::ConstantId;

auto TryGetWhereStackRewriteTarget(Context& context,
                                   SemIR::ImplWitnessAccess access)
    -> std::optional<Context::WhereStackEntry::Target>;
auto TryGetWhereStackRewriteTarget(Context& context,
                                   SemIR::RewriteTarget rewrite)
    -> std::optional<Context::WhereStackEntry::Target>;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_PERIOD_SELF_H_
