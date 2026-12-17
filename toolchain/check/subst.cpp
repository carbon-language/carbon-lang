// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/subst.h"

#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "llvm/Support/Compiler.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/eval.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/inst.h"
#include "toolchain/sem_ir/copy_on_write_block.h"
#include "toolchain/sem_ir/id_kind.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/inst.h"
#include "toolchain/sem_ir/specific_named_constraint.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

auto SubstInstCallbacks::RebuildType(SemIR::TypeInstId type_inst_id) const
    -> SemIR::TypeId {
  return context().types().GetTypeIdForTypeInstId(type_inst_id);
}

auto SubstInstCallbacks::RebuildSpecific(SemIR::SpecificId orig_specific_id,
                                         SemIR::InstBlockId args_id)
    -> SemIR::SpecificId {
  // TODO: We do not resolve specifics formed from Subst, so we can't call
  // MakeSpecific here.
  const auto& orig_specific = context().specifics().Get(orig_specific_id);
  if (args_id == orig_specific.args_id) {
    // If the args didn't change, avoid constructing an `identified` specific
    // even during identify.
    return orig_specific_id;
  }
  // When modifying a non-`identified` specific during identify, mark the new
  // specific as `identified` too. If modifying an `identified` specific outside
  // of identify, it may contain `IdentifiedWitness` insts so the new specific
  // must keep the `identified` marker.
  bool identified = context().eval_impl_lookup_to_identified_witness() ||
                    orig_specific.identified;
  return context().specifics().GetOrAdd(orig_specific.generic_id, args_id,
                                        identified);
}

auto SubstInstCallbacks::RebuildNewInst(SemIR::InstId orig_inst_id,
                                        SemIR::LocId subst_loc_id,
                                        SemIR::Inst new_inst) const
    -> SemIR::InstId {
  // If the inst kind differs, GetLocIdForRebuildInst() may do the wrong thing.
  CARBON_CHECK(context().insts().Get(orig_inst_id).kind() == new_inst.kind(),
               "RebuildNewInst for a different inst kind. Use AddInst helpers "
               "to construct a new inst kind.");
  auto const_id = EvalOrAddInst(
      context(),
      SemIR::LocIdAndInst::RuntimeVerified(
          context().sem_ir(),
          GetLocIdForRebuildInst(orig_inst_id, subst_loc_id), new_inst));
  CARBON_CHECK(const_id.has_value(),
               "Substitution into constant produced non-constant");
  CARBON_CHECK(const_id.is_constant(),
               "Substitution into constant produced runtime value");
  return context().constant_values().GetInstId(const_id);
}

auto SubstInstCallbacks::GetLocIdForRebuildInst(SemIR::InstId orig_inst_id,
                                                SemIR::LocId loc_id) const
    -> SemIR::LocId {
  // If the instruction had a location, preserve it for the new instruction.
  auto canon_loc_id = context().insts().GetCanonicalLocId(orig_inst_id);
  if (canon_loc_id.has_value()) {
    return SemIR::LocId(orig_inst_id);
  }

  // If the new location is a NodeId kind, desugar it, which allows us to attach
  // it to any inst kind.
  loc_id = context().insts().GetCanonicalLocId(loc_id);
  if (loc_id.kind() == SemIR::LocId::Kind::NodeId) {
    return loc_id.AsDesugared();
  }

  // Imported locations cannot be desugared, and we CHECK that we attach
  // imported locations only to the insts that were imported from there. So
  // we can't provide any location when we're running subst at an import
  // location.
  return SemIR::LocId::None;
}

namespace {

// Information about an instruction that we are substituting into.
struct WorklistItem {
  // The instruction that we are substituting into.
  SemIR::InstId inst_id;
  // Whether the operands of this instruction have been added to the worklist.
  // The flag bit-fields use `uint32_t` (matching `int32_t`'s 32-bit storage
  // unit) so MSVC ABI packs all four bit-fields into one word.
  LLVM_PREFERRED_TYPE(bool)
  uint32_t is_expanded : 1;
  // Whether the instruction was subst'd and re-added to the worklist.
  LLVM_PREFERRED_TYPE(bool)
  uint32_t is_repeated : 1;
  // Whether the inst should skip being subst'd.
  LLVM_PREFERRED_TYPE(bool)
  uint32_t skip : 1;
  // The index of the worklist item to process after we finish updating this
  // one. For the final child of an instruction, this is the parent. For any
  // other child, this is the index of the next child of the parent. For the
  // root, this is -1.
  int32_t next_index : 29;
};
static_assert(sizeof(WorklistItem) == 8, "Unexpected WorklistItem size");

// A list of instructions that we're currently in the process of substituting
// into. For details of the algorithm used here, see `SubstConstant`.
class Worklist {
 public:
  explicit Worklist(SemIR::InstId root_id) {
    worklist_.push_back({.inst_id = root_id,
                         .is_expanded = false,
                         .is_repeated = false,
                         .skip = false,
                         .next_index = -1});
  }

  auto operator[](int index) -> WorklistItem& { return worklist_[index]; }
  auto size() -> int { return worklist_.size(); }
  auto back() -> WorklistItem& { return worklist_.back(); }

  auto Push(SemIR::InstId inst_id, bool skip = false) -> void {
    CARBON_CHECK(inst_id.has_value());
    worklist_.push_back(
        {.inst_id = inst_id,
         .is_expanded = false,
         .is_repeated = false,
         .skip = skip,
         .next_index = static_cast<int32_t>(worklist_.size() + 1)});
    CARBON_CHECK(worklist_.back().next_index > 0, "Constant too large.");
  }
  auto Pop() -> SemIR::InstId { return worklist_.pop_back_val().inst_id; }

 private:
  // Constants can get pretty large, so use a large worklist. This should be
  // about 4KiB, which should be small enough to comfortably fit on the stack,
  // but large enough that it's unlikely that we'll need a heap allocation.
  llvm::SmallVector<WorklistItem, 512> worklist_;
};

template <typename T>
constexpr bool IsBundleId = false;
template <typename T>
constexpr bool IsBundleId<SemIR::BundleId<T>> = true;

}  // namespace

// Pushes the specified operand onto the worklist.
static auto PushOperand(Context& context, Worklist& worklist,
                        SemIR::IdAndKind arg) -> void {
  auto push_block = [&](SemIR::InstBlockId block_id) {
    for (auto inst_id :
         context.inst_blocks().Get(SemIR::InstBlockId(block_id))) {
      worklist.Push(inst_id);
    }
  };

  auto push_specific = [&](SemIR::SpecificId specific_id) {
    if (specific_id.has_value()) {
      push_block(context.specifics().Get(specific_id).args_id);
    }
  };

  auto push_bundle = [&]<typename T>(SemIR::BundleId<T> bundle_id) {
    if (!bundle_id.has_value()) {
      return;
    }

    auto push_field = [&]<typename IdT>(IdT bundle_field) {
      SemIR::IdAndKind id_and_kind(SemIR::IdKind::For<IdT>,
                                   SemIR::ToRaw(bundle_field));
      // Bundles may not contain BundleIds so this recurses at most once.
      PushOperand(context, worklist, id_and_kind);
    };
    std::apply([&](auto... ids) { (..., push_field(ids)); },
               context.bundles().GetAsTuple(bundle_id));
  };

  // TODO: This creates a double dispatch, once here and once in the switch.
  // Combine them into a single Dispatch and overload set?
  if (arg.Dispatch<bool>([&]<typename IdT>(IdT id) {
        if constexpr (IsBundleId<IdT>) {
          push_bundle(id);
          return true;
        } else {
          return false;
        }
      })) {
    return;
  }

  CARBON_KIND_SWITCH(arg) {
    case CARBON_KIND(SemIR::InstId inst_id): {
      if (inst_id.has_value()) {
        worklist.Push(inst_id);
      }
      break;
    }
    case CARBON_KIND(SemIR::TypeInstId inst_id): {
      if (inst_id.has_value()) {
        worklist.Push(inst_id);
      }
      break;
    }
    case CARBON_KIND(SemIR::InstBlockId inst_block_id): {
      push_block(inst_block_id);
      break;
    }
    case CARBON_KIND(SemIR::StructTypeFieldsId fields_id): {
      for (auto field : context.struct_type_fields().Get(fields_id)) {
        worklist.Push(field.type_inst_id);
      }
      break;
    }
    case CARBON_KIND(SemIR::SpecificId specific_id): {
      push_specific(specific_id);
      break;
    }
    case CARBON_KIND(SemIR::SpecificInterfaceId interface_id): {
      auto interface = context.specific_interfaces().Get(interface_id);
      push_specific(interface.specific_id);
      break;
    }
    case CARBON_KIND(SemIR::DeclaredFacetTypeId declared_facet_type_id): {
      const auto& declared_facet_type =
          context.declared_facet_types().Get(declared_facet_type_id);
      for (auto extends : declared_facet_type.extend_constraints) {
        push_specific(extends.specific_id);
      }
      for (auto impls : declared_facet_type.self_impls_constraints) {
        push_specific(impls.specific_id);
      }
      for (auto extends : declared_facet_type.extend_named_constraints) {
        push_specific(extends.specific_id);
      }
      for (auto impls : declared_facet_type.self_impls_named_constraints) {
        push_specific(impls.specific_id);
      }
      for (const auto& type_impls : declared_facet_type.type_impls_interfaces) {
        worklist.Push(type_impls.self_type);
        push_specific(type_impls.specific_interface.specific_id);
      }
      for (const auto& type_impls :
           declared_facet_type.type_impls_named_constraints) {
        worklist.Push(type_impls.self_type);
        push_specific(type_impls.specific_named_constraint.specific_id);
      }
      for (auto rewrite : declared_facet_type.rewrite_constraints) {
        worklist.Push(rewrite.lhs_id);
        worklist.Push(rewrite.rhs_id);
      }
      // TODO: Process other requirements as well.
      break;
    }
    default:
      break;
  }
}

// Converts the operands of this instruction into `InstId`s and pushes them onto
// the worklist.
static auto ExpandOperands(Context& context, Worklist& worklist,
                           SemIR::InstId inst_id, bool skip_type) -> void {
  auto inst = context.insts().Get(inst_id);
  if (inst.type_id().has_value()) {
    worklist.Push(context.types().GetTypeInstId(inst.type_id()), skip_type);
  }
  PushOperand(context, worklist, inst.arg0_and_kind());
  PushOperand(context, worklist, inst.arg1_and_kind());
}

// Pops the specified operand from the worklist and returns it.
static auto PopOperand(Context& context, Worklist& worklist,
                       SemIR::IdAndKind arg, SubstInstCallbacks& callbacks)
    -> int32_t {
  auto pop_block_id = [&](SemIR::InstBlockId old_inst_block_id) {
    auto size = context.inst_blocks().Get(old_inst_block_id).size();
    SemIR::CopyOnWriteInstBlock new_inst_block(&context.sem_ir(),
                                               old_inst_block_id);
    for (auto i : llvm::reverse(llvm::seq(size))) {
      new_inst_block.Set(i, worklist.Pop());
    }
    return new_inst_block.GetCanonical();
  };

  auto pop_specific = [&](SemIR::SpecificId specific_id) {
    if (!specific_id.has_value()) {
      return specific_id;
    }
    auto& specific = context.specifics().Get(specific_id);
    auto args_id = pop_block_id(specific.args_id);
    return callbacks.RebuildSpecific(specific_id, args_id);
  };

  auto pop_bundle =
      [&]<typename BundleT>(
          SemIR::BundleId<BundleT> bundle_id) -> SemIR::BundleId<BundleT> {
    if (!bundle_id.has_value()) {
      return bundle_id;
    }

    // Pass each element in the `tuple` to `update`, in order from the back to
    // the front of the tuple.
    auto update_reverse = []<typename... Ts>(std::tuple<Ts...>& tuple,
                                             auto update) {
      constexpr auto N = sizeof...(Ts);
      auto impl = [&]<size_t... Is>(std::index_sequence<Is...> /*seq*/) {
        (..., update(std::get<N - 1 - Is>(tuple)));
      };
      impl(std::make_index_sequence<N>());
    };

    auto pop_field = [&]<typename IdT>(IdT& bundle_field) {
      SemIR::IdAndKind id_and_kind(SemIR::IdKind::For<IdT>,
                                   SemIR::ToRaw(bundle_field));
      // Bundles may not contain BundleIds so this recurses at most once.
      return PopOperand(context, worklist, id_and_kind, callbacks);
    };

    // Pop each field in reverse, updating the `bundle_tuple` in place.
    auto bundle_tuple = context.bundles().GetAsTuple(bundle_id);
    update_reverse(bundle_tuple, [&]<typename IdT>(IdT& bundle_field) {
      bundle_field = SemIR::FromRaw<IdT>(pop_field(bundle_field));
    });
    return context.bundles().AddCanonicalFromTuple<BundleT>(bundle_tuple);
  };

  // TODO: This creates a double dispatch, once here and once in the switch.
  // Combine them into a single Dispatch and overload set?
  if (auto index =
          arg.Dispatch<std::optional<int32_t>>([&]<typename IdT>(IdT id) {
            if constexpr (IsBundleId<IdT>) {
              return pop_bundle(id).index;
            } else {
              return std::nullopt;
            }
          })) {
    return *index;
  }

  CARBON_KIND_SWITCH(arg) {
    case CARBON_KIND(SemIR::InstId inst_id): {
      if (!inst_id.has_value()) {
        return arg.value();
      }
      return worklist.Pop().index;
    }
    case CARBON_KIND(SemIR::TypeInstId inst_id): {
      if (!inst_id.has_value()) {
        return arg.value();
      }
      return worklist.Pop().index;
    }
    case CARBON_KIND(SemIR::InstBlockId inst_block_id): {
      return pop_block_id(inst_block_id).index;
    }
    case CARBON_KIND(SemIR::StructTypeFieldsId old_fields_id): {
      auto old_fields = context.struct_type_fields().Get(old_fields_id);
      SemIR::CopyOnWriteStructTypeFieldsBlock new_fields(&context.sem_ir(),
                                                         old_fields_id);
      for (auto i : llvm::reverse(llvm::seq(old_fields.size()))) {
        new_fields.Set(
            i,
            {.name_id = old_fields[i].name_id,
             .type_inst_id = context.types().GetAsTypeInstId(worklist.Pop())});
      }
      return new_fields.GetCanonical().index;
    }
    case CARBON_KIND(SemIR::SpecificId specific_id): {
      return pop_specific(specific_id).index;
    }
    case CARBON_KIND(SemIR::SpecificInterfaceId interface_id): {
      auto interface = context.specific_interfaces().Get(interface_id);
      auto specific_id = pop_specific(interface.specific_id);
      return context.specific_interfaces()
          .Add({
              .interface_id = interface.interface_id,
              .specific_id = specific_id,
          })
          .index;
    }
    case CARBON_KIND(SemIR::DeclaredFacetTypeId declared_facet_type_id): {
      const auto& old_declared_facet_type =
          context.declared_facet_types().Get(declared_facet_type_id);
      SemIR::DeclaredFacetType new_declared_facet_type = {
          .other_requirements = old_declared_facet_type.other_requirements};
      // Since these were added to a stack, we get them back in reverse order.
      new_declared_facet_type.rewrite_constraints.resize(
          old_declared_facet_type.rewrite_constraints.size(),
          SemIR::DeclaredFacetType::RewriteConstraint::None);
      for (auto& new_constraint :
           llvm::reverse(new_declared_facet_type.rewrite_constraints)) {
        auto rhs_id = worklist.Pop();
        auto lhs_id = worklist.Pop();
        new_constraint = {.lhs_id = lhs_id, .rhs_id = rhs_id};
      }
      new_declared_facet_type.type_impls_named_constraints.resize(
          old_declared_facet_type.type_impls_named_constraints.size(),
          {SemIR::InstId::None, SemIR::SpecificNamedConstraint::None});
      for (auto [old_type_impls, new_type_impls] :
           llvm::reverse(llvm::zip_equal(
               old_declared_facet_type.type_impls_named_constraints,
               new_declared_facet_type.type_impls_named_constraints))) {
        auto specific_id =
            pop_specific(old_type_impls.specific_named_constraint.specific_id);
        auto self_type = worklist.Pop();
        new_type_impls = {
            .self_type = self_type,
            .specific_named_constraint = {
                old_type_impls.specific_named_constraint.named_constraint_id,
                specific_id}};
      }
      new_declared_facet_type.type_impls_interfaces.resize(
          old_declared_facet_type.type_impls_interfaces.size(),
          {SemIR::InstId::None, SemIR::SpecificInterface::None});
      for (auto [old_type_impls, new_type_impls] :
           llvm::reverse(llvm::zip_equal(
               old_declared_facet_type.type_impls_interfaces,
               new_declared_facet_type.type_impls_interfaces))) {
        auto specific_id =
            pop_specific(old_type_impls.specific_interface.specific_id);
        auto self_type = worklist.Pop();
        new_type_impls = {
            .self_type = self_type,
            .specific_interface = {
                old_type_impls.specific_interface.interface_id, specific_id}};
      }
      new_declared_facet_type.self_impls_named_constraints.resize(
          old_declared_facet_type.self_impls_named_constraints.size(),
          SemIR::SpecificNamedConstraint::None);
      for (auto [old_constraint, new_constraint] :
           llvm::reverse(llvm::zip_equal(
               old_declared_facet_type.self_impls_named_constraints,
               new_declared_facet_type.self_impls_named_constraints))) {
        new_constraint = {
            .named_constraint_id = old_constraint.named_constraint_id,
            .specific_id = pop_specific(old_constraint.specific_id)};
      }
      new_declared_facet_type.extend_named_constraints.resize(
          old_declared_facet_type.extend_named_constraints.size(),
          SemIR::SpecificNamedConstraint::None);
      for (auto [old_constraint, new_constraint] :
           llvm::reverse(llvm::zip_equal(
               old_declared_facet_type.extend_named_constraints,
               new_declared_facet_type.extend_named_constraints))) {
        new_constraint = {
            .named_constraint_id = old_constraint.named_constraint_id,
            .specific_id = pop_specific(old_constraint.specific_id)};
      }
      new_declared_facet_type.self_impls_constraints.resize(
          old_declared_facet_type.self_impls_constraints.size(),
          SemIR::SpecificInterface::None);
      for (auto [old_constraint, new_constraint] :
           llvm::reverse(llvm::zip_equal(
               old_declared_facet_type.self_impls_constraints,
               new_declared_facet_type.self_impls_constraints))) {
        new_constraint = {
            .interface_id = old_constraint.interface_id,
            .specific_id = pop_specific(old_constraint.specific_id)};
      }
      new_declared_facet_type.extend_constraints.resize(
          old_declared_facet_type.extend_constraints.size(),
          SemIR::SpecificInterface::None);
      for (auto [old_constraint, new_constraint] : llvm::reverse(
               llvm::zip_equal(old_declared_facet_type.extend_constraints,
                               new_declared_facet_type.extend_constraints))) {
        new_constraint = {
            .interface_id = old_constraint.interface_id,
            .specific_id = pop_specific(old_constraint.specific_id)};
      }
      new_declared_facet_type.Canonicalize();
      return context.declared_facet_types().Add(new_declared_facet_type).index;
    }
    default:
      return arg.value();
  }
}

// Pops the operands of the specified instruction off the worklist and rebuilds
// the instruction with the updated operands if it has changed.
static auto Rebuild(Context& context, Worklist& worklist, SemIR::InstId inst_id,
                    SubstInstCallbacks& callbacks) -> SemIR::InstId {
  auto inst = context.insts().Get(inst_id);

  // Note that we pop in reverse order because we pushed them in forwards order.
  int32_t arg1 = PopOperand(context, worklist, inst.arg1_and_kind(), callbacks);
  int32_t arg0 = PopOperand(context, worklist, inst.arg0_and_kind(), callbacks);
  auto type_id = inst.type_id().has_value()
                     ? callbacks.RebuildType(
                           context.types().GetAsTypeInstId(worklist.Pop()))
                     : SemIR::TypeId::None;
  if (type_id == inst.type_id() && arg0 == inst.arg0() && arg1 == inst.arg1()) {
    return callbacks.ReuseUnchanged(inst_id);
  }

  // TODO: Do we need to require this type to be complete?
  inst.SetType(type_id);
  inst.SetArgs(arg0, arg1);
  return callbacks.Rebuild(inst_id, inst);
}

auto SubstInst(Context& context, SemIR::InstId inst_id,
               SubstInstCallbacks& callbacks) -> SemIR::InstId {
  Worklist worklist(inst_id);

  // For each instruction that forms part of the constant, we will visit it
  // twice:
  //
  // - First, we visit it with `is_expanded == false`, we add all of its
  //   operands onto the worklist, and process them by following this same
  //   process.
  // - Then, once all operands are processed, we visit the instruction with
  //   `is_expanded == true`, pop the operands back off the worklist, and if any
  //   of them changed, rebuild this instruction.
  //
  // The second step is skipped if we can detect in the first step that the
  // instruction will not need to be rebuilt.
  int index = 0;
  while (index != -1) {
    auto& item = worklist[index];

    if (item.is_expanded) {
      // Rebuild this item if necessary. Note that this might pop items from the
      // worklist but does not reallocate, so does not invalidate `item`.
      auto old_inst_id = std::exchange(
          item.inst_id, Rebuild(context, worklist, item.inst_id, callbacks));
      if (item.is_repeated && old_inst_id != item.inst_id) {
        // SubstOperandsAndRetry was returned for the item, and the instruction
        // was rebuilt from new operands, so go through Subst() again. Note that
        // we've already called Rebuild so we don't want to leave this item as
        // repeated, and call back to ReuseUnchanged for it again later unless
        // the next call to Subst() asks for that.
        item.is_expanded = false;
        item.is_repeated = false;
      } else {
        index = item.next_index;
        continue;
      }
    }

    if (item.is_repeated) {
      // SubstAgain was returned for the item, and the result of that Subst() is
      // at the back of the worklist, which we pop. Note that popping from the
      // worklist does not reallocate, so does not invalidate `item`.
      //
      // When Subst returns SubstAgain, we must call back to Rebuild or
      // ReuseUnchanged for that work item.
      item.inst_id = callbacks.ReuseUnchanged(worklist.Pop());
      index = item.next_index;
      continue;
    }

    bool skip_type = false;
    auto result = SubstInstCallbacks::SubstResult::FullySubstituted;
    if (!item.skip) {
      result = callbacks.Subst(item.inst_id);
    }
    switch (result) {
      case SubstInstCallbacks::SubstResult::FullySubstituted:
        index = item.next_index;
        continue;
      case SubstInstCallbacks::SubstResult::SubstAgain: {
        item.is_repeated = true;

        // This modifies `worklist` which invalidates `item`.
        worklist.Push(item.inst_id);
        worklist.back().next_index = index;
        index = worklist.size() - 1;
        continue;
      }
      case SubstInstCallbacks::SubstResult::SubstOperands:
        break;
      case SubstInstCallbacks::SubstResult::SubstOperandsSkipType:
        skip_type = true;
        break;
      case SubstInstCallbacks::SubstResult::SubstOperandsAndRetry:
        item.is_repeated = true;
        break;
    }

    // Extract the operands of this item into the worklist. Note that this
    // modifies the worklist, so it's not safe to use `item` after
    // `ExpandOperands` returns.
    item.is_expanded = true;
    int first_operand = worklist.size();
    int next_index = item.next_index;
    ExpandOperands(context, worklist, item.inst_id, skip_type);

    // If there are any operands, go and update them before rebuilding this
    // item.
    if (worklist.size() > first_operand) {
      worklist.back().next_index = index;
      index = first_operand;
    } else {
      // No need to rebuild this instruction: its operands can't be changed by
      // substitution because it has none.
      item.inst_id = callbacks.ReuseUnchanged(item.inst_id);
      index = next_index;
    }
  }

  CARBON_CHECK(worklist.size() == 1,
               "Unexpected data left behind in work list");
  return worklist.back().inst_id;
}

auto SubstInst(Context& context, SemIR::TypeInstId inst_id,
               SubstInstCallbacks& callbacks) -> SemIR::TypeInstId {
  return context.types().GetAsTypeInstId(
      SubstInst(context, static_cast<SemIR::InstId>(inst_id), callbacks));
}

namespace {
// Callbacks for performing substitution of a set of Substitutions into a
// symbolic constant.
class SubstConstantCallbacks final : public SubstInstCallbacks {
 public:
  // `context` must not be null.
  SubstConstantCallbacks(Context* context, SemIR::LocId loc_id,
                         Substitutions substitutions)
      : SubstInstCallbacks(context),
        loc_id_(loc_id),
        substitutions_(substitutions) {}

  // Applies the given Substitutions to an instruction, in order to replace
  // SymbolicBinding instructions with the value of the binding.
  auto Subst(SemIR::InstId& inst_id) -> SubstResult override {
    if (context().constant_values().Get(inst_id).is_concrete()) {
      // This instruction is a concrete constant, so can't contain any
      // bindings that need to be substituted.
      return SubstResult::FullySubstituted;
    }

    auto entity_name_id = SemIR::EntityNameId::None;
    if (auto bind =
            context().insts().TryGetAs<SemIR::SymbolicBinding>(inst_id)) {
      entity_name_id = bind->entity_name_id;
    } else if (auto bind =
                   context().insts().TryGetAs<SemIR::SymbolicBindingPattern>(
                       inst_id)) {
      entity_name_id = bind->entity_name_id;
    } else {
      return SubstResult::SubstOperands;
    }

    auto& entity_name = context().entity_names().Get(entity_name_id);

    // This is a symbolic binding. Check if we're substituting it.
    // TODO: Consider building a hash map for substitutions. We might have a
    // lot of them.
    for (auto [bind_index, replacement_id] : substitutions_) {
      if (entity_name.bind_index() == bind_index) {
        // This is the binding we're replacing. Perform substitution.
        inst_id = context().constant_values().GetInstId(replacement_id);
        return SubstResult::FullySubstituted;
      }
    }

    // If it's not being substituted, we still need to look through it, as we
    // may need to substitute into its type (a `FacetType`, with one or more
    // `SpecificInterfaces` within).
    return SubstResult::SubstOperands;
  }

  // Rebuilds an instruction by building a new constant.
  auto Rebuild(SemIR::InstId orig_inst_id, SemIR::Inst new_inst)
      -> SemIR::InstId override {
    return RebuildNewInst(orig_inst_id, loc_id_, new_inst);
  }

 private:
  SemIR::LocId loc_id_;
  Substitutions substitutions_;
};
}  // namespace

auto SubstConstant(Context& context, SemIR::LocId loc_id,
                   SemIR::ConstantId const_id, Substitutions substitutions)
    -> SemIR::ConstantId {
  CARBON_CHECK(const_id.is_constant(), "Substituting into non-constant");

  if (substitutions.empty()) {
    // Nothing to substitute.
    return const_id;
  }

  if (!const_id.is_symbolic()) {
    // A concrete constant can't contain a reference to a symbolic binding.
    return const_id;
  }

  auto callbacks = SubstConstantCallbacks(&context, loc_id, substitutions);
  auto subst_inst_id = SubstInst(
      context, context.constant_values().GetInstId(const_id), callbacks);
  return context.constant_values().Get(subst_inst_id);
}

}  // namespace Carbon::Check
