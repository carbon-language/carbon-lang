// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/context.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/handle.h"
#include "toolchain/check/inst.h"
#include "toolchain/check/modifiers.h"
#include "toolchain/check/name_component.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/sem_ir/alias.h"
#include "toolchain/sem_ir/expr_info.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

auto HandleParseNode(Context& context, Parse::AliasIntroducerId /*node_id*/)
    -> bool {
  // Aliases can't be generic, but we might have parsed a generic parameter in
  // their name, so enter a generic scope just in case.
  StartGenericDecl(context);
  // Optional modifiers and the name follow.
  context.decl_introducer_state_stack().Push<Lex::TokenKind::Alias>();
  context.decl_name_stack().PushScopeAndStartName(
      ScopeStack::NonConstantAccess::Disallowed);
  return true;
}

auto HandleParseNode(Context& context, Parse::AliasInitializerId node_id)
    -> bool {
  context.alias_name_stack().push_back(
      PopNameComponentWithoutParams(context, Lex::TokenKind::Alias));
  auto& name = context.alias_name_stack().back();

  auto parent_scope_id = context.decl_name_stack().PeekParentScopeId();

  auto alias_decl_id = AddPlaceholderInstInNoBlock<SemIR::AliasDecl>(
      context, node_id,
      {.type_id = SemIR::TypeId::None, .alias_id = SemIR::AliasId::None});
  SemIR::Alias alias = {MakeEntityWithParamsBase(
      parent_scope_id, name, alias_decl_id,
      /*is_extern=*/false, SemIR::LibraryNameId::None)};
  alias.generic_id = BuildGenericDecl(context, alias_decl_id);
  auto alias_id = context.aliases().Add(alias);
  context.node_stack().Push(node_id, alias_id);

  context.inst_block_stack().Push();
  context.region_stack().PushRegion(context.inst_block_stack().PeekOrAdd());
  return true;
}

auto HandleParseNode(Context& context, Parse::AliasId node_id) -> bool {
  auto [expr_node, expr_id] = context.node_stack().PopExprWithNodeId();
  auto [init_node, alias_id] =
      context.node_stack().PopWithNodeId<Parse::NodeKind::AliasInitializer>();

  auto introducer =
      context.decl_introducer_state_stack().Pop<Lex::TokenKind::Alias>();
  LimitModifiersOnDecl(context, introducer, KeywordModifierSet::Access);

  switch (SemIR::GetExprCategory(context.sem_ir(), expr_id)) {
    case SemIR::ExprCategory::Value:
    case SemIR::ExprCategory::EphemeralRef:
    case SemIR::ExprCategory::DurableRef:
    case SemIR::ExprCategory::NotExpr:
    case SemIR::ExprCategory::Error:
      // An alias can refer to a value, a reference, or a non-expression name
      // such as a function or namespace.
      break;
    case SemIR::ExprCategory::ReprInitializing:
    case SemIR::ExprCategory::InPlaceInitializing:
    case SemIR::ExprCategory::Mixed:
    case SemIR::ExprCategory::Dependent:
    case SemIR::ExprCategory::RefTagged:
    case SemIR::ExprCategory::Pattern:
      // For any other kind of expression, convert to a value or reference.
      // TODO: Should we allow or require `ref` tagging for reference aliases?
      expr_id = ConvertToValueOrRefExpr(context, expr_id);
      break;
  }

  if (!context.constant_values().Get(expr_id).is_constant()) {
    CARBON_DIAGNOSTIC(AliasRequiresConstantValue, Error,
                      "alias refers to a runtime value");
    context.emitter().Emit(expr_node, AliasRequiresConstantValue);
    // Uses of the alias assume it has a constant value, so replace the
    // runtime value with an error.
    expr_id = SemIR::ErrorInst::InstId;
  }

  auto& alias = context.aliases().Get(alias_id);
  auto alias_decl_id = alias.first_decl_id();

  auto block_id = context.inst_block_stack().Pop();
  CARBON_CHECK(block_id == context.region_stack().PeekRegion().back());
  alias.target_region_id = context.expr_regions().Add(
      {.block_ids = context.region_stack().PopRegion(), .result_id = expr_id});
  alias.definition_id = alias_decl_id;

  auto alias_decl = context.insts().GetAs<SemIR::AliasDecl>(alias_decl_id);
  alias_decl.type_id = context.insts().Get(expr_id).type_id();
  alias_decl.alias_id = alias_id;
  ReplaceLocIdAndInstBeforeConstantUse(
      context, alias_decl_id, SemIR::LocIdAndInst(node_id, alias_decl));
  context.inst_block_stack().AddInstId(alias_decl_id);

  auto name_context = context.decl_name_stack().FinishName(
      context.alias_name_stack().pop_back_val());
  // Add the name of the binding to the current scope.
  context.decl_name_stack().PopScope();
  context.decl_name_stack().AddNameOrDiagnose(
      name_context, alias_decl_id, introducer.modifier_set.GetAccessKind());
  return true;
}

}  // namespace Carbon::Check
