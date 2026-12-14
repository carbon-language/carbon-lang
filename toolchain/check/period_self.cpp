// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/period_self.h"

#include <utility>

#include "toolchain/base/kind_switch.h"
#include "toolchain/check/control_flow.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/facet_type.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/impl_lookup.h"
#include "toolchain/check/inst.h"
#include "toolchain/check/subst.h"
#include "toolchain/check/type.h"
#include "toolchain/check/type_completion.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/inst.h"
#include "toolchain/sem_ir/inst_kind.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

auto MakePeriodSelfFacetValue(Context& context, SemIR::LocId loc_id,
                              SemIR::TypeId self_type_id, bool inside_impl_decl)
    -> SemIR::InstId {
  CARBON_CHECK(context.types().IsFacetTypeOrError(self_type_id));
  auto entity_name_id = context.entity_names().AddCanonical(
      {.name_id = SemIR::NameId::PeriodSelf,
       .parent_scope_id = context.scope_stack().PeekNameScopeId(),
       .is_frozen_period_self = true,
       .inside_impl_decl = inside_impl_decl});
  auto inst_id = AddInst<SemIR::SymbolicBinding>(
      context, loc_id,
      {
          .type_id = self_type_id,
          .entity_name_id = entity_name_id,
          // `None` because there is no equivalent non-symbolic value.
          .value_id = SemIR::InstId::None,
      });
  auto existing = context.scope_stack().LookupOrAddName(
      SemIR::NameId::PeriodSelf, inst_id, ScopeIndex::None,
      IsCurrentPositionReachable(context));
  // Shouldn't have any names in newly created scope.
  CARBON_CHECK(!existing.has_value());
  return inst_id;
}

struct GetAsResult {
  SemIR::SymbolicBinding bind;
  bool is_frozen;
};

static auto TryGetAsPeriodSelf(const SemIR::File& sem_ir, SemIR::InstId inst_id,
                               bool canonicalize)
    -> std::optional<GetAsResult> {
  auto const_inst_id = sem_ir.constant_values().GetConstantInstId(inst_id);
  if (!const_inst_id.has_value()) {
    return std::nullopt;
  }
  auto query_inst_id =
      canonicalize ? GetCanonicalFacet(sem_ir, const_inst_id) : inst_id;
  if (auto bind =
          sem_ir.insts().TryGetAs<SemIR::SymbolicBinding>(query_inst_id)) {
    const auto& entity_name = sem_ir.entity_names().Get(bind->entity_name_id);
    if (entity_name.name_id == SemIR::NameId::PeriodSelf) {
      return {{*bind, static_cast<bool>(entity_name.is_frozen_period_self)}};
    }
  }
  return std::nullopt;
}

enum class ExtendedFacetTypeKind {
  // Not a facet type.
  None,
  // The facet type contains only extend constraints naming interfaces or named
  // constraints.
  ExtendedOnly,
  // The facet type is constructed from a `where` expression and introduces a
  // `.Self` value.
  ContainsWhere,
};

// Returns whether `inst_id` is a facet type, and whether it is constructed from
// a `where` expression or only from a set of interfaces/named constraints which
// it then extends.
static auto GetExtendedFacetTypeKind(Context& context, SemIR::InstId inst_id)
    -> ExtendedFacetTypeKind {
  if (auto facet_type = context.insts().TryGetAs<SemIR::FacetType>(inst_id)) {
    const auto& declared =
        context.declared_facet_types().Get(facet_type->declared_facet_type_id);
    return declared.IsExtendedOnly() ? ExtendedFacetTypeKind::ExtendedOnly
                                     : ExtendedFacetTypeKind::ContainsWhere;
  }
  return ExtendedFacetTypeKind::None;
}

// Return whether `inst_id` is an inst that contains `.Self` values which are
// the top-level `.Self`. When true, we want to recurse into `inst_id` to find
// `.Self` values to subst.
static auto ShouldRecurseForTopLevelPeriodSelf(Context& context,
                                               SemIR::InstId inst_id,
                                               bool is_initial_subst_inst)
    -> bool {
  // A `where` cannot appear on the RHS of another `where` expression. This
  // has implications for how we can find all the top-level `.Self` values while
  // avoiding nested non-top-level `.Self` values.
  //
  // First, a reference to a generic binding may contain `.Self` inside its
  // type, but that would not be a top-level `.Self` for the facet type. So we
  // should not recurse into these instructions to look for `.Self` values.
  if (context.insts().Is<SemIR::SymbolicBinding>(inst_id) &&
      !IsPeriodSelf(context.sem_ir(), inst_id,
                    /*canonicalize=*/false)) {
    return false;
  }
  // Second, if `inst_id` is a facet type but is the top-level facet type being
  // substituted, then `is_initial_subst_inst` is true, and we do want to
  // recurse into the facet type instruction to find top-level `.Self` values.
  if (is_initial_subst_inst) {
    return true;
  }
  // Otherwise, if `inst_id` is a declared facet type with a `where`
  // expression, then it must _not_ be appearing on the RHS of the top-level
  // `where`, because that is an error. That makes it a nested facet type
  // embedded in an extend constraint. A nested where expression introduces
  // its own `.Self` and cannot contain the top-level `.Self` even in its
  // extend constraints (otherwise we have an ambiguous `.Self`), so we skip
  // it without recursing.
  if (GetExtendedFacetTypeKind(context, inst_id) ==
      ExtendedFacetTypeKind::ContainsWhere) {
    return false;
  }
  // But if `inst_id` is a declared facet type with no `where` expression (it
  // has extended constraints only), then it does not introduce any new
  // `.Self` value. If it does contain a `.Self` value, it would be the
  // top-level one, and we want to recurse into the instruction to find them.
  return true;
}

class SubstPeriodSelfCallbacks : public SubstInstCallbacks {
 public:
  explicit SubstPeriodSelfCallbacks(
      Context* context, SemIR::LocId loc_id,
      SemIR::ConstantId period_self_replacement_id, bool is_initial_subst_inst)
      : SubstInstCallbacks(context),
        loc_id_(loc_id),
        period_self_replacement_id_(period_self_replacement_id),
        is_initial_subst_inst_(is_initial_subst_inst) {}

  auto Subst(SemIR::InstId& inst_id) -> SubstResult override {
    bool is_initial_subst_inst = std::exchange(is_initial_subst_inst_, false);

    // We need to recurse into facet types that are concrete to find `.Self`,
    // because the top level instruction being substituted could be such a facet
    // type. So we can't early out if the inst has a concrete constant value.
    if (inst_id == SemIR::TypeType::TypeInstId ||
        inst_id == SemIR::ErrorInst::InstId) {
      return FullySubstituted;
    }

    if (!ShouldRecurseForTopLevelPeriodSelf(context(), inst_id,
                                            is_initial_subst_inst)) {
      return FullySubstituted;
    }

    // Canonicalization not necessary; we are working with the constant
    // value already, and the query self in a witness is already
    // canonicalized.
    if (auto period_self = TryGetAsPeriodSelf(context().sem_ir(), inst_id,
                                              /*canonicalize=*/false)) {
      if (!period_self->is_frozen) {
        inst_id = GetReplacement(inst_id);
      }
      return FullySubstituted;
    }

    return SubstOperands;
  }

  auto Rebuild(SemIR::InstId orig_inst_id, SemIR::Inst new_inst)
      -> SemIR::InstId override {
    return RebuildNewInst(orig_inst_id, loc_id_, new_inst);
  }

 private:
  auto GetReplacement(SemIR::InstId period_self) -> SemIR::InstId {
    auto period_self_type_id = context().insts().Get(period_self).type_id();
    CARBON_CHECK(context().types().Is<SemIR::FacetType>(period_self_type_id));

    auto replacement_self_inst_id =
        context().constant_values().GetInstId(period_self_replacement_id_);
    auto replacement_type_id =
        context().insts().Get(replacement_self_inst_id).type_id();
    CARBON_CHECK(context().types().IsFacetTypeOrError(replacement_type_id));

    // If the replacement has the same type as `.Self`, use it directly.
    if (replacement_type_id == period_self_type_id) {
      return replacement_self_inst_id;
    }

    // If we have already converted the replacement to the type of `.Self`, use
    // our previous conversion.
    if (period_self_type_id == cached_replacement_type_id_) {
      return cached_replacement_id_;
    }

    // Convert the replacement facet to the type of `.Self`.
    cached_replacement_id_ = ConvertReplacement(
        replacement_self_inst_id, period_self, period_self_type_id);
    cached_replacement_type_id_ = period_self_type_id;
    return cached_replacement_id_;
  }

  auto ConvertReplacement(SemIR::InstId replacement_self_inst_id,
                          SemIR::InstId period_self_inst_id,
                          SemIR::TypeId period_self_type_id) -> SemIR::InstId {
    // TODO: If this replacement is in the query self of a LookupImplWitness
    // instruction, it's just going to strip off the FacetValue and
    // FacetAccessType anyway, so we are wasting effort here. We could just
    // directly return the `replacement_self_inst_id`.

    // Ensure the replacement is a type, which we will need for the return or to
    // construct FacetValue.
    auto replacement_self_type_inst_id = context().types().GetTypeInstId(
        GetFacetAccessType(context(), replacement_self_inst_id));
    if (period_self_type_id == SemIR::TypeType::TypeId) {
      return replacement_self_type_inst_id;
    }

    // We have a replacement facet (converted to `type`), but we need different
    // interfaces than we had in the facet's type. We will have to synthesize a
    // symbolic witness for each interface.
    //
    // Why is this okay? The type of `.Self` comes from interfaces that are
    // before it (to the left of it) in the facet type. The replacement for
    // `.Self` will have to impl those interfaces in order to match the facet
    // type, so we know that it is valid to construct these witnesses.

    auto witnesses = MakeWitnessesForPeriodSelfTypeWithoutLookup(
        context(), loc_id_,
        context().constant_values().Get(replacement_self_inst_id),
        context().constant_values().Get(period_self_inst_id));
    if (witnesses.has_error_value()) {
      return SemIR::ErrorInst::InstId;
    }
    return context().constant_values().GetInstId(
        EvalOrAddInst<SemIR::FacetValue>(
            context(), loc_id_,
            {
                .type_id = period_self_type_id,
                .type_inst_id = replacement_self_type_inst_id,
                .witnesses_block_id = witnesses.inst_block_id(),
            }));
  }

  SemIR::LocId loc_id_;
  SemIR::ConstantId period_self_replacement_id_;
  bool is_initial_subst_inst_;

  // The last output of GetReplacement().
  SemIR::InstId cached_replacement_id_ = SemIR::InstId::None;
  // The type of the last output of GetReplacement(). If the type of `.Self`
  // matches, we can reuse the `cached_replacement_id_`.
  SemIR::TypeId cached_replacement_type_id_ = SemIR::TypeId::None;
};

auto SubstPeriodSelf(Context& context, SemIR::LocId loc_id,
                     SemIR::ConstantId const_id,
                     SemIR::ConstantId period_self_replacement_id)
    -> SemIR::ConstantId {
  SubstPeriodSelfCallbacks callbacks(&context, loc_id,
                                     period_self_replacement_id,
                                     /*is_initial_subst_inst=*/true);
  auto subst_id = SubstInst(
      context, context.constant_values().GetInstId(const_id), callbacks);
  return context.constant_values().Get(subst_id);
}

static auto SubstInteriorPeriodSelf(
    Context& context, SemIR::LocId loc_id, SemIR::ConstantId const_id,
    SemIR::ConstantId period_self_replacement_id) -> SemIR::ConstantId {
  SubstPeriodSelfCallbacks callbacks(&context, loc_id,
                                     period_self_replacement_id,
                                     /*is_initial_subst_inst=*/false);
  auto subst_id = SubstInst(
      context, context.constant_values().GetInstId(const_id), callbacks);
  return context.constant_values().Get(subst_id);
}

static auto SubstInteriorPeriodSelf(
    Context& context, SemIR::LocId loc_id, SemIR::SpecificId specific_id,
    SemIR::ConstantId period_self_replacement_id) -> SemIR::SpecificId {
  if (!specific_id.has_value()) {
    return specific_id;
  }

  const auto& specific = context.specifics().Get(specific_id);

  // Substitute into the specific without having to construct a FacetType
  // instruction just to hold the specific interface inside a constant id.
  llvm::SmallVector<SemIR::InstId> args(
      context.inst_blocks().Get(specific.args_id));
  for (auto& arg_id : args) {
    auto const_id = context.constant_values().Get(arg_id);
    const_id = SubstInteriorPeriodSelf(context, loc_id, const_id,
                                       period_self_replacement_id);
    arg_id = context.constant_values().GetInstId(const_id);
  }
  return MakeSpecific(context, loc_id, specific.generic_id, args);
}

static auto SubstInteriorPeriodSelf(
    Context& context, SemIR::LocId loc_id, SemIR::SpecificInterface interface,
    SemIR::ConstantId period_self_replacement_id) -> SemIR::SpecificInterface {
  interface.specific_id = SubstInteriorPeriodSelf(
      context, loc_id, interface.specific_id, period_self_replacement_id);
  return interface;
}

static auto SubstInteriorPeriodSelf(
    Context& context, SemIR::LocId loc_id,
    SemIR::SpecificNamedConstraint constraint,
    SemIR::ConstantId period_self_replacement_id)
    -> SemIR::SpecificNamedConstraint {
  constraint.specific_id = SubstInteriorPeriodSelf(
      context, loc_id, constraint.specific_id, period_self_replacement_id);
  return constraint;
}

auto SubstPeriodSelfInFacetType(Context& context, SemIR::LocId loc_id,
                                SemIR::InstId self_inst_id,
                                SemIR::TypeInstId facet_type_inst_id)
    -> SemIR::TypeInstId {
  auto canon_facet_type_inst_id =
      context.constant_values().GetConstantInstId(facet_type_inst_id);
  if (canon_facet_type_inst_id == SemIR::ErrorInst::TypeInstId) {
    return SemIR::ErrorInst::TypeInstId;
  }

  auto period_self_replacement_id = context.constant_values().Get(self_inst_id);

  auto orig_facet_type =
      context.insts().GetAs<SemIR::FacetType>(canon_facet_type_inst_id);
  const auto& orig_declared_facet_type = context.declared_facet_types().Get(
      orig_facet_type.declared_facet_type_id);

  auto replace_interface = [&](SemIR::SpecificInterface si) {
    return SubstInteriorPeriodSelf(context, loc_id, si,
                                   period_self_replacement_id);
  };
  auto replace_constraint = [&](SemIR::SpecificNamedConstraint sc) {
    return SubstInteriorPeriodSelf(context, loc_id, sc,
                                   period_self_replacement_id);
  };
  auto replace_type_impls_interface =
      [&](SemIR::DeclaredFacetType::TypeImplsInterface impls)
      -> SemIR::DeclaredFacetType::TypeImplsInterface {
    auto self = SubstInteriorPeriodSelf(
        context, loc_id, context.constant_values().Get(impls.self_type),
        period_self_replacement_id);
    auto interface = SubstInteriorPeriodSelf(
        context, loc_id, impls.specific_interface, period_self_replacement_id);
    return {context.constant_values().GetInstId(self), interface};
  };
  auto replace_type_impls_constraint =
      [&](SemIR::DeclaredFacetType::TypeImplsNamedConstraint impls)
      -> SemIR::DeclaredFacetType::TypeImplsNamedConstraint {
    auto self = SubstInteriorPeriodSelf(
        context, loc_id, context.constant_values().Get(impls.self_type),
        period_self_replacement_id);
    auto constraint = SubstInteriorPeriodSelf(context, loc_id,
                                              impls.specific_named_constraint,
                                              period_self_replacement_id);
    return {context.constant_values().GetInstId(self), constraint};
  };
  auto replace_rewrite = [&](SemIR::DeclaredFacetType::RewriteConstraint r)
      -> SemIR::DeclaredFacetType::RewriteConstraint {
    auto lhs = SubstInteriorPeriodSelf(context, loc_id,
                                       context.constant_values().Get(r.lhs_id),
                                       period_self_replacement_id);
    auto rhs = SubstInteriorPeriodSelf(context, loc_id,
                                       context.constant_values().Get(r.rhs_id),
                                       period_self_replacement_id);
    return {context.constant_values().GetInstId(lhs),
            context.constant_values().GetInstId(rhs)};
  };

  SemIR::DeclaredFacetType declared_facet_type;
  llvm::append_range(
      declared_facet_type.extend_constraints,
      llvm::map_range(orig_declared_facet_type.extend_constraints,
                      replace_interface));
  llvm::append_range(
      declared_facet_type.extend_named_constraints,
      llvm::map_range(orig_declared_facet_type.extend_named_constraints,
                      replace_constraint));
  llvm::append_range(
      declared_facet_type.self_impls_constraints,
      llvm::map_range(orig_declared_facet_type.self_impls_constraints,
                      replace_interface));
  llvm::append_range(
      declared_facet_type.self_impls_named_constraints,
      llvm::map_range(orig_declared_facet_type.self_impls_named_constraints,
                      replace_constraint));
  llvm::append_range(
      declared_facet_type.type_impls_interfaces,
      llvm::map_range(orig_declared_facet_type.type_impls_interfaces,
                      replace_type_impls_interface));
  llvm::append_range(
      declared_facet_type.type_impls_named_constraints,
      llvm::map_range(orig_declared_facet_type.type_impls_named_constraints,
                      replace_type_impls_constraint));
  llvm::append_range(
      declared_facet_type.rewrite_constraints,
      llvm::map_range(orig_declared_facet_type.rewrite_constraints,
                      replace_rewrite));

  declared_facet_type.Canonicalize();
  if (declared_facet_type == orig_declared_facet_type) {
    // Nothing was substituted, keep the original instruction.
    //
    // It is noteworthy that we keep the non-canonical instruction here, since
    // it may have a symbolic value (which is attached to a generic, and can be
    // updated by specifics). Returning the canonical facet type instruction
    // would lose the attachment to the generic which would be incorrect.
    return facet_type_inst_id;
  }

  return AddTypeInst<SemIR::FacetType>(
      context, loc_id,
      {.type_id = SemIR::TypeType::TypeId,
       .declared_facet_type_id =
           context.declared_facet_types().Add(declared_facet_type)});
}

auto IsPeriodSelf(const SemIR::File& sem_ir, SemIR::InstId inst_id,
                  bool canonicalize) -> bool {
  return TryGetAsPeriodSelf(sem_ir, inst_id, canonicalize).has_value();
}

class FreezeAndThawCallbacks : public SubstInstCallbacks {
 public:
  explicit FreezeAndThawCallbacks(Context* context, SemIR::LocId loc_id,
                                  bool match_frozen, bool is_initial_subst_inst,
                                  bool inside_impl_decl,
                                  llvm::ArrayRef<SemIR::InstId> filter)
      : SubstInstCallbacks(context),
        loc_id_(loc_id),
        match_frozen_(match_frozen),
        is_initial_subst_inst_(is_initial_subst_inst),
        inside_impl_decl_(inside_impl_decl),
        filter_(filter) {}

  auto Subst(SemIR::InstId& inst_id) -> SubstResult override {
    bool is_initial_subst_inst = std::exchange(is_initial_subst_inst_, false);

    if (inst_id == SemIR::TypeType::TypeInstId ||
        inst_id == SemIR::ErrorInst::InstId) {
      return FullySubstituted;
    }

    if (auto found = cache_.Lookup(inst_id)) {
      inst_id = found.value();
      return FullySubstituted;
    }

    if (!ShouldRecurseForTopLevelPeriodSelf(context(), inst_id,
                                            is_initial_subst_inst)) {
      return FullySubstituted;
    }

    // No need to canonicalize, Subst will recurse to find it and we want to
    // preserve structure.
    auto period_self =
        TryGetAsPeriodSelf(context().sem_ir(), inst_id, /*canonicalize=*/false);
    if (!period_self) {
      return SubstOperands;
    }

    if (!filter_.empty()) {
      bool matches_filter = false;
      for (auto filter_id : filter_) {
        if (context().constant_values().Get(filter_id) ==
            context().constant_values().Get(inst_id)) {
          matches_filter = true;
        }
      }
      if (!matches_filter) {
        return SubstOperands;
      }
    }

    auto entity_name =
        context().entity_names().Get(period_self->bind.entity_name_id);
    if (!!entity_name.is_frozen_period_self != match_frozen_) {
      return SubstOperands;
    }

    entity_name.is_frozen_period_self = !entity_name.is_frozen_period_self;
    entity_name.inside_impl_decl = inside_impl_decl_;
    auto bind = period_self->bind;
    bind.entity_name_id = context().entity_names().AddCanonical(entity_name);
    auto subst_id = Rebuild(inst_id, bind);
    cache_.Insert(inst_id, subst_id);
    inst_id = subst_id;
    // The type of `.Self` may contain another `.Self` as in
    // `Z(.Self) where .Self ...` so we would need to SubstOperands still to get
    // to them. But we just leave them as frozen. When identifying a facet type
    // and substituting in, we will replace the `.Self` value here, which means
    // its frozen type is never used.
    return FullySubstituted;
  }

  auto ReuseUnchanged(SemIR::InstId orig_inst_id) -> SemIR::InstId override {
    cache_.Insert(orig_inst_id, orig_inst_id);
    return orig_inst_id;
  }

  auto Rebuild(SemIR::InstId orig_inst_id, SemIR::Inst new_inst)
      -> SemIR::InstId override {
    auto inserted = cache_.Insert(orig_inst_id, [&] {
      if (context().constant_values().GetConstantInstId(orig_inst_id) ==
          orig_inst_id) {
        return RebuildNewInst(orig_inst_id, loc_id_, new_inst);
      } else {
        return AddInst(
            context(),
            SemIR::LocIdAndInst::RuntimeVerified(
                context().sem_ir(),
                GetLocIdForRebuildInst(orig_inst_id, loc_id_), new_inst));
      }
    });
    return inserted.value();
  }

 private:
  SemIR::LocId loc_id_;

  // If true, we are finding frozen `.Self` and thawing them. If false, then the
  // inverse.
  bool match_frozen_;
  // Whether the next Subst call will be for the initial inst being substituted.
  bool is_initial_subst_inst_;
  // The value for the `inside_impl_decl` flag in the newly created `.Self`.
  bool inside_impl_decl_;
  // An optional filter of `.Self` values which should be substituted.
  llvm::ArrayRef<SemIR::InstId> filter_;

  // Track replacements that have been done, so that we avoid re-evaluating
  // the same instructions repeatedly. Without this, a facet type can create a
  // quadratic number of evaluations, as each one produces many more,
  // repeatedly.
  Map<SemIR::InstId, SemIR::InstId, 16> cache_;
};

auto ThawPeriodSelf(Context& context, SemIR::LocId loc_id,
                    SemIR::InstId inst_id, bool substing_full_facet_type,
                    llvm::ArrayRef<SemIR::InstId> filter) -> SemIR::InstId {
  FreezeAndThawCallbacks callbacks(&context, loc_id, /*match_frozen=*/true,
                                   substing_full_facet_type,
                                   /*inside_impl_decl=*/false, filter);
  return SubstInst(context, inst_id, callbacks);
}

auto FreezePeriodSelf(Context& context, SemIR::LocId loc_id,
                      SemIR::ConstantId const_id) -> SemIR::ConstantId {
  FreezeAndThawCallbacks callbacks(&context, loc_id, /*match_frozen=*/false,
                                   /*is_initial_subst_inst=*/true,
                                   /*inside_impl_decl=*/false, /*filter=*/{});
  auto inst_id = SubstInst(
      context, context.constant_values().GetInstId(const_id), callbacks);
  return context.constant_values().Get(inst_id);
}

auto GetWhereStackRewriteTarget(Context& context, SemIR::RewriteTarget rewrite)
    -> Context::WhereStackEntry::Target {
  auto args = context.bundles().Get(rewrite.args_id);
  return Context::WhereStackEntry::Target{
      .period_self = context.constant_values().Get(args.query_self_inst_id),
      .interface = args.query_specific_interface_id,
      .index = rewrite.index};
}

auto TryGetWhereStackRewriteTarget(Context& context,
                                   SemIR::ImplWitnessAccess access)
    -> std::optional<Context::WhereStackEntry::Target> {
  auto self = SemIR::InstId::None;
  auto interface = SemIR::SpecificInterfaceId::None;

  CARBON_KIND_SWITCH(context.insts().Get(access.witness_id)) {
    case CARBON_KIND(SemIR::ImplSelfWitness witness): {
      self = witness.period_self;
      interface = witness.specific_interface_id;
      break;
    }
    case CARBON_KIND(SemIR::LookupImplWitness witness): {
      self = witness.query_self_inst_id;
      interface = witness.query_specific_interface_id;
      break;
    }
    case CARBON_KIND(SemIR::IdentifiedWitness witness): {
      self = witness.query_self_inst_id;
      interface = witness.query_specific_interface_id;
      break;
    }
    case SemIR::CustomWitness::Kind:
      return {};
    case SemIR::ImplWitness::Kind:
      return {};
    case SemIR::ErrorInst::Kind:
      return {};
    default:
      CARBON_FATAL("unexpected witness in access {0}",
                   context.insts().Get(access.witness_id));
  }
  return Context::WhereStackEntry::Target{
      .period_self = context.constant_values().Get(self),
      .interface = interface,
      .index = access.index};
}

}  // namespace Carbon::Check
