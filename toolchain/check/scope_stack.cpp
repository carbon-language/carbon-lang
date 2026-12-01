// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/scope_stack.h"

#include <utility>

#include "common/check.h"
#include "common/find.h"
#include "toolchain/check/context.h"
#include "toolchain/check/control_flow.h"
#include "toolchain/check/unused.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::Check {

ScopeStack::ScopeStack(Context& context)
    : context_(&context),
      lexical_lookup_(context.sem_ir().identifiers()),
      full_pattern_stack_(&lexical_lookup_) {}

auto ScopeStack::sem_ir() const -> const SemIR::File& {
  return context_->sem_ir();
}

auto ScopeStack::VerifyOnFinish() const -> void {
  CARBON_CHECK(return_scope_stack_.empty(), "{0}", return_scope_stack_.size());
  CARBON_CHECK(pending_return_stack_.empty(), "{0}",
               pending_return_stack_.all_values_size());
  CARBON_CHECK(break_continue_stack_.empty(), "{0}",
               break_continue_stack_.size());
  CARBON_CHECK(scope_stack_.empty(), "{0}", scope_stack_.size());
  CARBON_CHECK(destroy_id_stack_.empty(), "{0}", destroy_id_stack_.size());
  CARBON_CHECK(non_lexical_scope_stack_.empty(), "{0}",
               non_lexical_scope_stack_.size());
  CARBON_CHECK(compile_time_binding_stack_.empty(), "{0}",
               compile_time_binding_stack_.all_values_size());
  full_pattern_stack_.VerifyOnFinish();
}

auto ScopeStack::VerifyNextCompileTimeBindIndex(llvm::StringLiteral label,
                                                const ScopeStackEntry& scope)
    -> void {
  CARBON_CHECK(
      static_cast<int32_t>(compile_time_binding_stack_.all_values_size()) ==
          scope.next_compile_time_bind_index.index,
      "Wrong number of entries in compile-time binding stack after {0}: have "
      "{1}, expected {2}",
      label, compile_time_binding_stack_.all_values_size(),
      scope.next_compile_time_bind_index.index);
}

auto ScopeStack::Push(SemIR::InstId scope_inst_id, SemIR::NameScopeId scope_id,
                      SemIR::SpecificId specific_id,
                      CleanupScopeKind cleanup_scope_kind,
                      NonConstantAccess non_constant_access,
                      bool lexical_lookup_has_load_error) -> void {
  // If this scope doesn't have a specific of its own, it lives in the enclosing
  // scope's specific, if any.
  auto enclosing_specific_id = specific_id;
  if (!specific_id.has_value() && !scope_stack_.empty()) {
    enclosing_specific_id = PeekSpecificId();
  }

  compile_time_binding_stack_.PushArray();
  scope_stack_.push_back(
      {.index = next_scope_index_,
       .scope_inst_id = scope_inst_id,
       .scope_id = scope_id,
       .specific_id = enclosing_specific_id,
       .next_compile_time_bind_index = SemIR::CompileTimeBindIndex(
           compile_time_binding_stack_.all_values_size()),
       .lexical_lookup_has_load_error =
           LexicalLookupHasLoadError() || lexical_lookup_has_load_error,
       .cleanup_scope_kind = cleanup_scope_kind,
       .non_constant_access = non_constant_access,
       .cleanup_scope_depth = CleanupScopeDepth(destroy_id_stack_.size())});
  if (scope_stack_.back().is_lexical_scope()) {
    // For lexical lookups, unqualified lookup doesn't know how to find the
    // associated specific, so if we start adding lexical scopes associated with
    // specifics, we'll need to somehow track them in lookup. The self specific
    // is an exception to this, as its generic will always lexically enclose the
    // point of use of any looked up name.
    CARBON_CHECK(!specific_id.has_value() ||
                     sem_ir().generics().GetSelfSpecific(
                         sem_ir().specifics().Get(specific_id).generic_id) ==
                         specific_id,
                 "Lexical scopes can only have an associated specific if it is "
                 "a self specific.");
  } else {
    non_lexical_scope_stack_.push_back({.scope_index = next_scope_index_,
                                        .name_scope_id = scope_id,
                                        .specific_id = enclosing_specific_id});
  }

  // TODO: Handle this case more gracefully.
  CARBON_CHECK(next_scope_index_.index != std::numeric_limits<int32_t>::max(),
               "Ran out of scopes");
  ++next_scope_index_.index;

  VerifyNextCompileTimeBindIndex("Push", scope_stack_.back());
}

auto ScopeStack::PushForDeclName(NonConstantAccess non_constant_access)
    -> void {
  Push(SemIR::InstId::None, SemIR::NameScopeId::None, SemIR::SpecificId::None,
       CleanupScopeKind::None, non_constant_access,
       /*lexical_lookup_has_load_error=*/false);
  MarkNestingIfInReturnScope();
}

auto ScopeStack::PushForEntity(SemIR::InstId scope_inst_id,
                               SemIR::NameScopeId scope_id,
                               SemIR::SpecificId specific_id,
                               bool lexical_lookup_has_load_error) -> void {
  CARBON_CHECK(scope_inst_id.has_value());
  CARBON_DCHECK(!sem_ir().insts().Is<SemIR::FunctionDecl>(scope_inst_id));
  Push(scope_inst_id, scope_id, specific_id, CleanupScopeKind::None,
       NonConstantAccess::Disallowed, lexical_lookup_has_load_error);
  MarkNestingIfInReturnScope();
}

auto ScopeStack::PushForSameRegion(CleanupScopeKind cleanup_scope_kind,
                                   NonConstantAccess non_constant_access)
    -> void {
  if (cleanup_scope_kind == CleanupScopeKind::Inherited &&
      Peek().cleanup_scope_kind == CleanupScopeKind::None) {
    cleanup_scope_kind = CleanupScopeKind::None;
  }

  Push(SemIR::InstId::None, SemIR::NameScopeId::None, SemIR::SpecificId::None,
       cleanup_scope_kind, non_constant_access,
       /*lexical_lookup_has_load_error=*/false);
}

auto ScopeStack::PushForFunctionBody(SemIR::InstId scope_inst_id) -> void {
  const auto& function_decl =
      sem_ir().insts().GetAs<SemIR::FunctionDecl>(scope_inst_id);
  const auto& function = sem_ir().functions().Get(function_decl.function_id);
  auto self_specific = sem_ir().generics().GetSelfSpecific(function.generic_id);
  Push(scope_inst_id, SemIR::NameScopeId::None, self_specific,
       CleanupScopeKind::Owned, NonConstantAccess::Permitted,
       /*lexical_lookup_has_load_error=*/false);

  return_scope_stack_.push_back(
      {.decl_id = scope_inst_id, .cleanup_scope_depth = cleanup_scope_depth()});
  pending_return_stack_.PushArray();
}

auto ScopeStack::Pop(bool check_unused) -> void {
  auto scope = scope_stack_.pop_back_val();

  // TODO: Multiple diagnostics on same line has non-deterministic order.
  // Add second sort key in diagnostics sorting.
  for (SemIR::NameId name_id : scope.names.entries()) {
    auto& lexical_results = lexical_lookup_.Get(name_id);
    CARBON_CHECK(lexical_results.back().scope_index == scope.index,
                 "Inconsistent scope index for name {0}", name_id);
    if (check_unused) {
      CheckUnusedBinding(*context_, name_id, lexical_results.back());
    }
    lexical_results.pop_back();
  }

  if (!scope.is_lexical_scope()) {
    CARBON_CHECK(non_lexical_scope_stack_.back().scope_index == scope.index);
    non_lexical_scope_stack_.pop_back();
  }

  CARBON_CHECK(scope.cleanup_scope_kind == CleanupScopeKind::Inherited ||
                   static_cast<size_t>(scope.cleanup_scope_depth.index) ==
                       destroy_id_stack_.size(),
               "Popping scope with cleanups: have {0} but expected {1}",
               destroy_id_stack_.size(), scope.cleanup_scope_depth.index);

  if (!return_scope_stack_.empty()) {
    if (scope.has_returned_var) {
      CARBON_CHECK(return_scope_stack_.back().returned_var.has_value());
      return_scope_stack_.back().returned_var = SemIR::InstId::None;
    }

    if (return_scope_stack_.back().decl_id == scope.scope_inst_id) {
      // Leaving the function scope.
      CARBON_CHECK(pending_return_stack_.PeekArray().empty(),
                   "Leaving function with pending `return`s");
      pending_return_stack_.PopArray();
      return_scope_stack_.pop_back();
    } else {
      if (return_scope_stack_.back().nested_scope_index == scope.index) {
        // Returned to a function scope from a non-function nested entity scope.
        return_scope_stack_.back().nested_scope_index = ScopeIndex::None;
      }
    }
  }

  VerifyNextCompileTimeBindIndex("Pop", scope);
  compile_time_binding_stack_.PopArray();
}

auto ScopeStack::PopTo(ScopeIndex index, bool check_unused) -> void {
  while (PeekIndex() > index) {
    Pop(check_unused);
  }
  CARBON_CHECK(PeekIndex() == index,
               "Scope index {0} does not enclose the current scope {1}", index,
               PeekIndex());
}

auto ScopeStack::MergeTopScopeIntoGrandparentAndPop() -> void {
  CARBON_CHECK(scope_stack_.size() >= 3);
  auto& grandparent = scope_stack_[scope_stack_.size() - 3];
  auto& parent = scope_stack_[scope_stack_.size() - 2];
  auto& current = scope_stack_[scope_stack_.size() - 1];

  CARBON_CHECK(current.num_names == 0);
  CARBON_CHECK(grandparent.cleanup_scope_kind != CleanupScopeKind::None &&
               parent.cleanup_scope_kind == CleanupScopeKind::Owned &&
               current.cleanup_scope_kind == CleanupScopeKind::Owned);

  // NOLINTNEXTLINE(readability-qualified-auto)
  auto new_mid =
      std::rotate(destroy_id_stack_.begin() + parent.cleanup_scope_depth.index,
                  destroy_id_stack_.begin() + current.cleanup_scope_depth.index,
                  destroy_id_stack_.end());
  parent.cleanup_scope_depth =
      CleanupScopeDepth(new_mid - destroy_id_stack_.begin());
  current.cleanup_scope_depth = CleanupScopeDepth(destroy_id_stack_.size());

  Pop();
}

auto ScopeStack::MarkUsed(SemIR::NameId name_id, SemIR::LocId loc_id,
                          bool is_reachable) -> void {
  auto& lexical_results = lexical_lookup_.Get(name_id);
  if (lexical_results.empty()) {
    return;
  }
  auto& result = lexical_results.back();
  if (result.use_loc_id.has_value()) {
    return;
  }

  // Determine if we should set use_loc_id.
  if (result.inst_id.has_value() &&
      result.inst_id != SemIR::InstId::InitTombstone) {
    if (auto binding =
            context_->insts().TryGetAs<SemIR::AnyBinding>(result.inst_id)) {
      const auto& entity_name =
          context_->entity_names().Get(binding->entity_name_id);
      if (entity_name.is_unused && !is_reachable) {
        return;
      }
    }
  }
  // For non-bindings (like namespaces), we just mark them as used.
  // If the instruction is not valid (e.g. InitTombstone), we mark it as used
  // to avoid spurious "unused" warnings, assuming the invalid state will be
  // diagnosed elsewhere (e.g. used before init).
  result.use_loc_id = loc_id;
}

auto ScopeStack::LookupInLexicalScopesWithin(SemIR::NameId name_id,
                                             ScopeIndex scope_index,
                                             SemIR::LocId use_loc_id,
                                             bool is_reachable)
    -> SemIR::InstId {
  llvm::ArrayRef<LexicalLookup::Result> lexical_results =
      lexical_lookup_.Get(name_id);
  if (lexical_results.empty()) {
    return SemIR::InstId::None;
  }

  auto result = lexical_results.back();
  if (result.scope_index < scope_index) {
    return SemIR::InstId::None;
  }

  if (use_loc_id.has_value()) {
    MarkUsed(name_id, use_loc_id, is_reachable);
  }
  return result.inst_id;
}

auto ScopeStack::LookupInLexicalScopes(SemIR::NameId name_id,
                                       SemIR::LocId use_loc_id,
                                       bool is_reachable)
    -> std::pair<LexicalResult, llvm::ArrayRef<NonLexicalScope>> {
  // Find the results from lexical scopes. These will be combined with results
  // from non-lexical scopes such as namespaces and classes.
  llvm::ArrayRef<LexicalLookup::Result> lexical_results =
      lexical_lookup_.Get(name_id);

  // If we have no lexical results, check all non-lexical scopes.
  if (lexical_results.empty()) {
    return {{.inst_id = LexicalLookupHasLoadError() ? SemIR::ErrorInst::InstId
                                                    : SemIR::InstId::None,
             .scope_index = ScopeIndex::None},
            non_lexical_scope_stack_};
  }

  if (use_loc_id.has_value()) {
    MarkUsed(name_id, use_loc_id, is_reachable);
  }
  // Find the first non-lexical scope that is within the scope of the lexical
  // lookup result.
  auto* first_non_lexical_scope = llvm::lower_bound(
      non_lexical_scope_stack_, lexical_results.back().scope_index,
      [](const NonLexicalScope& scope, ScopeIndex index) {
        return scope.scope_index < index;
      });
  return {
      {.inst_id = lexical_results.back().inst_id,
       .scope_index = lexical_results.back().scope_index},
      llvm::ArrayRef(first_non_lexical_scope, non_lexical_scope_stack_.end())};
}

auto ScopeStack::GetNonConstantAccess(ScopeIndex target_scope_index) const
    -> NonConstantAccess {
  for (const auto& entry : llvm::reverse(scope_stack_)) {
    if (entry.index <= target_scope_index) {
      break;
    }
    if (entry.non_constant_access != NonConstantAccess::Permitted) {
      return entry.non_constant_access;
    }
  }
  return NonConstantAccess::Permitted;
}

auto ScopeStack::HasCompileTimeBindingsSince(ScopeIndex index) const -> bool {
  for (const auto& entry : llvm::reverse(scope_stack_)) {
    if (entry.index == index) {
      return static_cast<int32_t>(
                 compile_time_binding_stack_.all_values_size()) >
             entry.next_compile_time_bind_index.index;
    }
  }
  CARBON_FATAL("Scope index {0} is not on the scope stack", index);
}

auto ScopeStack::LookupOrAddName(SemIR::NameId name_id, SemIR::InstId target_id,
                                 ScopeIndex scope_index, bool is_decl_reachable)
    -> SemIR::InstId {
  // Find the corresponding scope depth.
  //
  // TODO: Consider passing in the depth rather than performing a scan for it.
  // We only do this scan when declaring an entity such as a class within a
  // function, so it should be relatively rare, but it's still not necesasry to
  // recompute this.
  int scope_depth = scope_stack_.size() - 1;
  if (scope_index.has_value()) {
    scope_depth =
        llvm::lower_bound(scope_stack_, scope_index,
                          [](const ScopeStackEntry& entry, ScopeIndex index) {
                            return entry.index < index;
                          }) -
        scope_stack_.begin();
    CARBON_CHECK(scope_stack_[scope_depth].index == scope_index,
                 "Declaring name in scope that has already ended");
  } else {
    scope_index = scope_stack_[scope_depth].index;
  }

  // If this name has already been declared in this scope or an inner scope,
  // return the existing result.
  auto& lexical_results = lexical_lookup_.Get(name_id);
  if (!lexical_results.empty() &&
      lexical_results.back().scope_index >= scope_index) {
    return lexical_results.back().inst_id;
  }

  // Add the name into the scope.
  bool inserted = scope_stack_[scope_depth].names.Insert(name_id).is_inserted();
  CARBON_CHECK(inserted, "Name in scope but not in lexical lookups");
  ++scope_stack_[scope_depth].num_names;

  // Add a corresponding lexical lookup result.
  lexical_results.push_back({.inst_id = target_id,
                             .scope_index = scope_index,
                             .is_decl_reachable = is_decl_reachable,
                             .use_loc_id = SemIR::LocId::None});
  return SemIR::InstId::None;
}

auto ScopeStack::SetReturnedVarOrGetExisting(SemIR::InstId inst_id,
                                             SemIR::NameId name_id)
    -> SemIR::InstId {
  CARBON_CHECK(!return_scope_stack_.empty(), "`returned var` in no function");
  auto& return_scope = return_scope_stack_.back();
  if (return_scope.returned_var.has_value()) {
    return return_scope.returned_var;
  }

  return_scope.returned_var = inst_id;
  CARBON_CHECK(!scope_stack_.back().has_returned_var,
               "Scope has returned var but none is set");
  if (inst_id.has_value()) {
    scope_stack_.back().has_returned_var = true;
    MarkUsed(name_id, SemIR::LocId(inst_id),
             context_->inst_block_stack().is_current_block_reachable());
  }
  return SemIR::InstId::None;
}

auto ScopeStack::Suspend() -> SuspendedScope {
  CARBON_CHECK(!scope_stack_.empty(), "No scope to suspend");
  SuspendedScope result = {.entry = scope_stack_.pop_back_val(),
                           .suspended_items = {}};
  if (!result.entry.is_lexical_scope()) {
    non_lexical_scope_stack_.pop_back();
  }
  auto peek_compile_time_bindings = compile_time_binding_stack_.PeekArray();
  result.suspended_items.reserve(result.entry.num_names +
                                 peek_compile_time_bindings.size());

  for (SemIR::NameId name_id : result.entry.names.entries()) {
    auto suspended = lexical_lookup_.Suspend(name_id);
    CARBON_CHECK(suspended.index !=
                 SuspendedScope::ScopeItem::IndexForCompileTimeBinding);
    result.suspended_items.push_back(
        {.index = suspended.index,
         .inst_id = suspended.inst_id,
         .is_decl_reachable = suspended.is_decl_reachable,
         .use_loc_id = suspended.use_loc_id});
  }
  CARBON_CHECK(static_cast<int>(result.suspended_items.size()) ==
               result.entry.num_names);

  // Move any compile-time bindings into the suspended scope.
  for (auto inst_id : peek_compile_time_bindings) {
    result.suspended_items.push_back(
        {.index = SuspendedScope::ScopeItem::IndexForCompileTimeBinding,
         .inst_id = inst_id,
         .is_decl_reachable = true,
         .use_loc_id = SemIR::LocId::None});
  }
  compile_time_binding_stack_.PopArray();

  // This would be easy to support if we had a need, but currently we do not.
  CARBON_CHECK(result.entry.cleanup_scope_kind == CleanupScopeKind::None,
               "Should not suspend a function definition scope.");
  CARBON_CHECK(!result.entry.has_returned_var,
               "Should not suspend a scope with a returned var.");
  return result;
}

auto ScopeStack::Restore(SuspendedScope&& scope) -> void {
  compile_time_binding_stack_.PushArray();
  for (auto item : scope.suspended_items) {
    if (item.index == SuspendedScope::ScopeItem::IndexForCompileTimeBinding) {
      compile_time_binding_stack_.AppendToTop(item.inst_id);
    } else {
      lexical_lookup_.Restore({.index = item.index,
                               .inst_id = item.inst_id,
                               .is_decl_reachable = item.is_decl_reachable,
                               .use_loc_id = item.use_loc_id},
                              scope.entry.index);
    }
  }

  VerifyNextCompileTimeBindIndex("Restore", scope.entry);

  if (!scope.entry.is_lexical_scope()) {
    non_lexical_scope_stack_.push_back(
        {.scope_index = scope.entry.index,
         .name_scope_id = scope.entry.scope_id,
         .specific_id = scope.entry.specific_id});
  }
  scope_stack_.push_back(std::move(scope.entry));
}

}  // namespace Carbon::Check
