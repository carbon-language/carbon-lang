// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/name_lookup.h"

#include <optional>

#include "common/raw_string_ostream.h"
#include "toolchain/check/control_flow.h"
#include "toolchain/check/cpp/import.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/import.h"
#include "toolchain/check/import_ref.h"
#include "toolchain/check/inst.h"
#include "toolchain/check/member_access.h"
#include "toolchain/check/name_scope.h"
#include "toolchain/check/subst.h"
#include "toolchain/check/type.h"
#include "toolchain/check/type_completion.h"
#include "toolchain/diagnostics/format_providers.h"
#include "toolchain/sem_ir/generic.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/import_ir.h"
#include "toolchain/sem_ir/name_scope.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

auto AddNameToLookup(Context& context, SemIR::NameId name_id,
                     SemIR::InstId target_id, ScopeIndex scope_index) -> void {
  if (auto existing = context.scope_stack().LookupOrAddName(
          name_id, target_id, scope_index, IsCurrentPositionReachable(context));
      existing.has_value()) {
    // TODO: Add coverage to this use case and use the location of the name
    // instead of the target.
    DiagnoseDuplicateName(context, name_id, SemIR::LocId(target_id),
                          SemIR::LocId(existing));
  }
}

auto LookupNameInDecl(Context& context, SemIR::LocId loc_id,
                      SemIR::NameId name_id, SemIR::NameScopeId scope_id,
                      ScopeIndex scope_index) -> SemIR::ScopeLookupResult {
  if (!scope_id.has_value()) {
    // Look for a name in the specified scope or a scope nested within it only.
    // There are two cases where the name would be in an outer scope:
    //
    //  - The name is the sole component of the declared name:
    //
    //    class A;
    //    fn F() {
    //      class A;
    //    }
    //
    //    In this case, the inner A is not the same class as the outer A, so
    //    lookup should not find the outer A.
    //
    //  - The name is a qualifier of some larger declared name:
    //
    //    class A { class B; }
    //    fn F() {
    //      class A.B {}
    //    }
    //
    //    In this case, we're not in the correct scope to define a member of
    //    class A, so we should reject, and we achieve this by not finding the
    //    name A from the outer scope.
    //
    // There is also one case where the name would be in an inner scope:
    //
    //  - The name is redeclared by a parameter of the same entity:
    //
    //    fn F() {
    //      class C(C: type);
    //    }
    //
    // In this case, the class C is not a redeclaration of its parameter, but
    // we find the parameter in order to diagnose a redeclaration error.
    return SemIR::ScopeLookupResult::MakeWrappedLookupResult(
        context.scope_stack().LookupInLexicalScopesWithin(
            name_id, scope_index, /*use_loc_id=*/SemIR::LocId::None,
            /*is_reachable=*/true),
        SemIR::AccessKind::Public);
  } else {
    // We do not look into `extend`ed scopes here. A qualified name in a
    // declaration must specify the exact scope in which the name was originally
    // introduced:
    //
    //    base class A { fn F(); }
    //    class B { extend base: A; }
    //
    //    // Error, no `F` in `B`.
    //    fn B.F() {}
    return LookupNameInExactScope(context, loc_id, name_id, scope_id,
                                  context.name_scopes().Get(scope_id),
                                  /*is_being_declared=*/true);
  }
}

// Returns the generic that `inst_id` is attached to, if any.
static auto GetGenericForInst(Context& context, SemIR::InstId inst_id)
    -> SemIR::GenericId {
  auto const_id = context.constant_values().GetAttached(inst_id);
  if (const_id.has_value() && const_id.is_symbolic()) {
    if (auto generic_id =
            context.constant_values().GetSymbolicConstant(const_id).generic_id;
        generic_id.has_value()) {
      return generic_id;
    }
  }
  auto type_id = context.insts().GetAttachedType(inst_id);
  if (type_id.has_value() && type_id.is_symbolic()) {
    return context.constant_values()
        .GetSymbolicConstant(context.types().GetConstantId(type_id))
        .generic_id;
  }
  return SemIR::GenericId::None;
}

// Returns whether `inst_id` is, or is imported from, a `WrapperBinding`.
static auto IsWrapperBinding(Context& context, SemIR::InstId inst_id) -> bool {
  auto [canonical_ir, canonical_inst_id] =
      SemIR::GetCanonicalFileAndInstId(&context.sem_ir(), inst_id);
  return canonical_ir->insts().Is<SemIR::WrapperBinding>(canonical_inst_id);
}

auto TryGetLookupResultInCurrentScope(Context& context, SemIR::LocId loc_id,
                                      SemIR::NameId name_id,
                                      LookupResult& result) -> bool {
  if (!result.scope_result.is_found()) {
    return false;
  }

  auto target_inst_id = result.scope_result.target_inst_id();
  if (SemIR::GetConstantValueInSpecific(context.sem_ir(), result.specific_id,
                                        target_inst_id)
          .is_constant()) {
    // Constants don't need any special logic to access them.
    return true;
  }

  auto type_id = context.insts().Get(target_inst_id).type_id();
  if (type_id == SemIR::ErrorInst::TypeId) {
    return false;
  }

  if (result.lexical_scope_index.has_value()) {
    // A non-constant entity in a lexical scope is a local.
    switch (context.scope_stack().GetNonConstantAccess(
        result.lexical_scope_index)) {
      case ScopeStack::NonConstantAccess::Permitted:
      case ScopeStack::NonConstantAccess::Unevaluated:
        return true;

      case ScopeStack::NonConstantAccess::Disallowed: {
        CARBON_DIAGNOSTIC(
            UncapturedLocal, Error,
            "cannot reference local `{0}` declared in enclosing scope",
            SemIR::NameId);
        CARBON_DIAGNOSTIC_LABEL(UncapturedLocalDecl, "declared here");
        context.emitter()
            .Build(loc_id, UncapturedLocal, name_id)
            .Attach(LocIdForDiagnostics::DeclaredName(target_inst_id),
                    UncapturedLocalDecl)
            .Emit();
        return false;
      }

      case ScopeStack::NonConstantAccess::Captured:
        // TODO: Record the capture and build an instruction to access it.
        context.TODO(loc_id, "capture of enclosing local");
        return false;
    }
  }

  // A non-constant entity in a non-lexical scope is a global or static
  // binding.
  CARBON_DCHECK(IsWrapperBinding(context, target_inst_id),
                "Unexpected non-constant entity in non-lexical scope: {0}",
                context.insts().Get(target_inst_id));

  if (result.specific_id.has_value()) {
    context.TODO(loc_id, "non-constant `let` binding in generic");
    return false;
  }

  auto global_ref_id = AddInst<SemIR::GlobalRef>(
      context, loc_id, {.type_id = type_id, .inst_id = target_inst_id});
  result.scope_result = SemIR::ScopeLookupResult::MakeFound(
      global_ref_id, result.scope_result.access_kind());
  return true;
}

auto LookupUnqualifiedName(Context& context, SemIR::LocId loc_id,
                           SemIR::NameId name_id, bool required)
    -> LookupResult {
  // TODO: Check for shadowed lookup results.

  // Find the results from ancestor lexical scopes. These will be combined with
  // results from non-lexical scopes such as namespaces and classes.
  auto [lexical_lookup_result, non_lexical_scopes] =
      context.scope_stack().LookupInLexicalScopes(
          name_id, loc_id, IsCurrentPositionReachable(context));
  auto lexical_result = lexical_lookup_result.inst_id;

  // Walk the non-lexical scopes and perform lookups into each of them.
  for (auto [index, lookup_scope_id, specific_id] :
       llvm::reverse(non_lexical_scopes)) {
    if (auto non_lexical_result = LookupQualifiedName(
            context, loc_id, name_id,
            LookupScope{.name_scope_id = lookup_scope_id,
                        .specific_id = specific_id,
                        // A non-lexical lookup does not know what `Self` will
                        // be; it remains symbolic if needed.
                        .self_const_id = SemIR::ConstantId::None},
            /*required=*/false);
        non_lexical_result.scope_result.is_found()) {
      // If the scope has a `Self` type, replace associated entity `M` with
      // `Self.M`.
      const auto& scope = context.name_scopes().Get(lookup_scope_id);
      if (scope.self_type_id().has_value()) {
        SemIR::InstId target_inst_id =
            non_lexical_result.scope_result.target_inst_id();
        if (auto assoc_type =
                context.types().TryGetAs<SemIR::AssociatedEntityType>(
                    SemIR::GetTypeOfInstInSpecific(
                        context.sem_ir(), non_lexical_result.specific_id,
                        target_inst_id))) {
          // `Self` isn't written here, so pass its constant value, which has
          // no location. A failure to convert it is then located at the name,
          // not at the declaration of `Self`.
          SemIR::InstId result_inst_id = GetAssociatedValue(
              context, loc_id,
              context.constant_values().GetConstantInstId(scope.self_type_id()),
              SemIR::GetConstantValueInSpecific(context.sem_ir(),
                                                non_lexical_result.specific_id,
                                                target_inst_id),
              assoc_type->GetSpecificInterface());
          non_lexical_result = {
              .specific_id = SemIR::SpecificId::None,
              .scope_result = SemIR::ScopeLookupResult::MakeFound(
                  result_inst_id,
                  non_lexical_result.scope_result.access_kind())};
        }
      }
      return non_lexical_result;
    }
  }

  if (lexical_result == SemIR::InstId::InitTombstone) {
    CARBON_DIAGNOSTIC(UsedBeforeInitialization, Error,
                      "`{0}` used before initialization", SemIR::NameId);
    context.emitter().Emit(loc_id, UsedBeforeInitialization, name_id);
    return {.specific_id = SemIR::SpecificId::None,
            .scope_result = SemIR::ScopeLookupResult::MakeError()};
  }

  if (lexical_result.has_value()) {
    // If the instruction belongs to an enclosing generic rather than the
    // current generic, pair it with the enclosing generic's self-specific.
    auto specific_id = SemIR::SpecificId::None;
    auto decl_generic_id = GetGenericForInst(context, lexical_result);
    auto current_generic_id =
        context.generic_region_stack().Empty()
            ? SemIR::GenericId::None
            : context.generic_region_stack().PeekPendingGeneric().generic_id;
    if (decl_generic_id.has_value() && decl_generic_id != current_generic_id) {
      specific_id = context.generics().GetSelfSpecific(decl_generic_id);
    }

    return {.specific_id = specific_id,
            .scope_result = SemIR::ScopeLookupResult::MakeFound(
                lexical_result, SemIR::AccessKind::Public),
            .lexical_scope_index = lexical_lookup_result.scope_index};
  }

  // We didn't find anything at all.
  if (required) {
    DiagnoseNameNotFound(context, loc_id, name_id);
  }

  // TODO: Should this return MakeNotFound if `required` is false, so that
  // `is_found()` would be false?
  return {.specific_id = SemIR::SpecificId::None,
          .scope_result = SemIR::ScopeLookupResult::MakeError()};
}

auto LookupNameInExactScope(Context& context, SemIR::LocId loc_id,
                            SemIR::NameId name_id, SemIR::NameScopeId scope_id,
                            SemIR::NameScope& scope, bool is_being_declared)
    -> SemIR::ScopeLookupResult {
  if (auto entry_id = is_being_declared
                          ? scope.Lookup(name_id)
                          : scope.LookupOrPoison(loc_id, name_id)) {
    auto lookup_result = scope.GetEntry(*entry_id).result;
    if (!lookup_result.is_poisoned()) {
      LoadImportRef(context, lookup_result.target_inst_id());
    }
    return lookup_result;
  }

  if (!scope.import_ir_scopes().empty()) {
    // TODO: Enforce other access modifiers for imports.
    return SemIR::ScopeLookupResult::MakeWrappedLookupResult(
        ImportNameFromOtherPackage(context, loc_id, scope_id,
                                   scope.import_ir_scopes(), name_id),
        SemIR::AccessKind::Public);
  }

  if (scope.is_cpp_scope()) {
    return ImportNameFromCpp(context, loc_id, scope_id, name_id);
  }

  return SemIR::ScopeLookupResult::MakeNotFound();
}

// Prints diagnostics on invalid qualified name access.
static auto DiagnoseInvalidQualifiedNameAccess(
    Context& context, SemIR::LocId loc_id, SemIR::LocId member_loc_id,
    SemIR::NameId name_id, SemIR::AccessKind access_kind, bool is_parent_access,
    AccessInfo access_info) -> void {
  // TODO: Will an access scope always be a type? Should we support access
  // within `impl` scopes?
  auto scope_type_id =
      context.types().TryGetTypeIdForTypeConstantId(access_info.constant_id);

  if (access_kind == SemIR::AccessKind::Private && is_parent_access) {
    // TODO: Do we need to support parent access for entities other than
    // classes?
    auto class_id = SemIR::ClassId::None;
    auto specific_id = SemIR::SpecificId::None;
    auto inst = context.constant_values().GetInst(access_info.constant_id);
    if (auto class_type = inst.TryAs<SemIR::ClassType>()) {
      class_id = class_type->class_id;
      specific_id = class_type->specific_id;
    } else if (auto param_class_type =
                   context.insts().TryGetAs<SemIR::ParameterizedClassType>(
                       context.types().GetTypeInstId(inst.type_id()))) {
      class_id = param_class_type->class_id;
    } else {
      CARBON_FATAL("Expected either ClassType or ParameterizedClassType");
    }

    const auto& class_info = context.classes().Get(class_id);

    if (auto base_type_id =
            class_info.GetBaseType(context.sem_ir(), specific_id);
        base_type_id.has_value()) {
      scope_type_id = base_type_id;
    } else if (auto adapted_type_id =
                   class_info.GetAdaptedType(context.sem_ir(), specific_id);
               adapted_type_id.has_value()) {
      scope_type_id = adapted_type_id;
    } else {
      CARBON_FATAL("Expected parent for parent access");
    }
  }

  CARBON_DIAGNOSTIC(
      ClassInvalidMemberAccess, Error,
      "cannot access {0:private|protected} member `{1}` of type {2}",
      Diagnostics::BoolAsSelect, SemIR::NameId, SemIR::TypeId);
  CARBON_DIAGNOSTIC_LABEL(ClassMemberDeclaration, "declared here");
  auto diag = context.emitter().Build(loc_id, ClassInvalidMemberAccess,
                                      access_kind == SemIR::AccessKind::Private,
                                      name_id, scope_type_id);
  // Only attach a label when the member's declaration has a location distinct
  // from the access.
  auto decl_loc_id = context.insts().GetCanonicalLocId(member_loc_id);
  if (decl_loc_id.has_value() &&
      decl_loc_id != context.insts().GetCanonicalLocId(loc_id)) {
    diag.Attach(LocIdForDiagnostics::DeclaredName(member_loc_id),
                ClassMemberDeclaration);
  }
  diag.Emit();
}

auto IsAccessProhibited(Context& context, std::optional<AccessInfo> access_info,
                        SemIR::AccessKind access_kind) -> bool {
  // Namespace members are always available within the current library;
  // filtering of private names happens in import, not here.
  if (!access_info || context.constant_values().InstIs<SemIR::Namespace>(
                          access_info->constant_id)) {
    return false;
  }

  switch (access_kind) {
    case SemIR::AccessKind::Public:
      return false;
    case SemIR::AccessKind::Protected:
      return access_info->highest_allowed_access == SemIR::AccessKind::Public;
    case SemIR::AccessKind::Private:
      return access_info->highest_allowed_access != SemIR::AccessKind::Private;
    case SemIR::AccessKind::Hidden:
      return true;
  }
}

auto CheckAccess(Context& context, SemIR::LocId loc_id,
                 SemIR::LocId member_loc_id, SemIR::NameId name_id,
                 SemIR::AccessKind access_kind, bool is_parent_access,
                 AccessInfo access_info) -> void {
  if (IsAccessProhibited(context, access_info, access_kind)) {
    DiagnoseInvalidQualifiedNameAccess(context, loc_id, member_loc_id, name_id,
                                       access_kind, is_parent_access,
                                       access_info);
  }
}

// Information regarding a prohibited access.
struct ProhibitedAccessInfo {
  // The resulting inst of the lookup.
  SemIR::InstId scope_result_id;
  // The access kind of the lookup.
  SemIR::AccessKind access_kind;
  // If the lookup is from an extended scope. For example, if this is a base
  // class member access from a class that extends it.
  bool is_parent_access;
};

static auto GetSelfFacetForInterfaceFromLookupSelfType(
    Context& context, const SemIR::GenericId generic_with_self_id,
    SemIR::ConstantId self_type_const_id) -> SemIR::ConstantId {
  if (self_type_const_id.has_value() &&
      !context.constant_values().InstIs<SemIR::FacetType>(self_type_const_id)) {
    // Extended name lookup into the type of `x`, such as in a member access
    // `x.F`. We can find a facet type extended scope from the type of `x`.
    return self_type_const_id;
  }

  // If `self_type_const_id` is None, we are doing lookup into a non-lexical
  // scope. If it is a `FacetType`, then we are doing lookup directly on a facet
  // type, such as `I.F` on an interface `I`.
  //
  // In these cases, there is no self-type from the lookup for the
  // interface-with-self specific. So the self-type we use is the abstract
  // symbolic Self from the self specific of the interface-with-self.
  auto self_specific_args_id = context.specifics().GetArgsOrEmpty(
      context.generics().GetSelfSpecific(generic_with_self_id));
  auto self_specific_args = context.inst_blocks().Get(self_specific_args_id);
  return context.constant_values().Get(self_specific_args.back());
}

auto AppendLookupScopesForConstant(Context& context, SemIR::LocId loc_id,
                                   SemIR::ConstantId lookup_const_id,
                                   SemIR::ConstantId self_type_const_id,
                                   bool extended_scope,
                                   llvm::SmallVector<LookupScope>* scopes)
    -> bool {
  auto lookup_inst_id = context.constant_values().GetInstId(lookup_const_id);

  if (auto ns = context.insts().TryGetAs<SemIR::Namespace>(lookup_inst_id)) {
    scopes->push_back(LookupScope{.name_scope_id = ns->name_scope_id,
                                  .specific_id = SemIR::SpecificId::None,
                                  .self_const_id = SemIR::ConstantId::None});
    return true;
  }

  if (auto class_ty =
          context.insts().TryGetAs<SemIR::ClassType>(lookup_inst_id)) {
    if (!extended_scope) {
      // TODO: Allow name lookup into classes that are being defined even if
      // they are not complete.
      RequireCompleteType(
          context, context.types().GetTypeIdForTypeConstantId(lookup_const_id),
          loc_id, [&] {
            CARBON_DIAGNOSTIC(QualifiedExprInIncompleteClassScope, Error,
                              "member access into incomplete class {0}",
                              InstIdAsType);
            return context.emitter().Build(
                loc_id, QualifiedExprInIncompleteClassScope, lookup_inst_id);
          });
    }
    auto& class_info = context.classes().Get(class_ty->class_id);
    scopes->push_back(LookupScope{.name_scope_id = class_info.scope_id,
                                  .specific_id = class_ty->specific_id,
                                  .self_const_id = self_type_const_id});
    return true;
  }

  // Extended scopes may point to a FacetType. If it has constraints, collect
  // the extended ones as scopes.
  auto lookup_type_id =
      context.types().TryGetTypeIdForTypeInstId(lookup_inst_id);
  if (lookup_type_id.has_value() &&
      context.types().IsConstrainedFacetType(lookup_type_id)) {
    auto facet_type = context.types().GetAs<SemIR::FacetType>(lookup_type_id);
    if (!extended_scope) {
      // TODO: Allow name lookup into facet types that are being defined even if
      // they are not complete.
      if (!RequireCompleteType(
              context,
              context.types().GetTypeIdForTypeConstantId(lookup_const_id),
              loc_id, [&] {
                CARBON_DIAGNOSTIC(
                    QualifiedExprInIncompleteFacetTypeScope, Error,
                    "member access into incomplete facet type {0}",
                    InstIdAsType);
                return context.emitter().Build(
                    loc_id, QualifiedExprInIncompleteFacetTypeScope,
                    lookup_inst_id);
              })) {
        // Lookup into this scope should fail without producing an error since
        // `RequireCompleteFacetType` has already issued a diagnostic.
        scopes->push_back(
            LookupScope{.name_scope_id = SemIR::NameScopeId::None,
                        .specific_id = SemIR::SpecificId::None,
                        .self_const_id = SemIR::ConstantId::None});
        return true;
      }
    }

    auto declared_facet_type =
        context.declared_facet_types().Get(facet_type.declared_facet_type_id);
    // Name lookup into "extend" constraints but not "self impls" constraints.
    for (const auto& extend : declared_facet_type.extend_constraints) {
      auto& interface = context.interfaces().Get(extend.interface_id);

      // We need to build the inner interface-with-self specific. To do that
      // we need to determine the self facet value to use.
      auto self_facet = GetSelfFacetForInterfaceFromLookupSelfType(
          context, interface.generic_with_self_id, self_type_const_id);
      auto interface_with_self_specific_id = MakeSpecificWithInnerSelf(
          context, loc_id, interface.generic_id, interface.generic_with_self_id,
          extend.specific_id, self_facet);

      scopes->push_back({.name_scope_id = interface.scope_with_self_id,
                         .specific_id = interface_with_self_specific_id,
                         .self_const_id = self_type_const_id});
    }
    for (const auto& extend : declared_facet_type.extend_named_constraints) {
      auto& constraint =
          context.named_constraints().Get(extend.named_constraint_id);

      // We need to build the inner constraint-with-self specific. To do that
      // we need to determine the self facet value to use.
      auto self_facet = GetSelfFacetForInterfaceFromLookupSelfType(
          context, constraint.generic_with_self_id, self_type_const_id);
      auto constraint_with_self_specific_id = MakeSpecificWithInnerSelf(
          context, loc_id, constraint.generic_id,
          constraint.generic_with_self_id, extend.specific_id, self_facet);

      scopes->push_back({.name_scope_id = constraint.scope_with_self_id,
                         .specific_id = constraint_with_self_specific_id,
                         .self_const_id = self_type_const_id});
    }
    return true;
  }

  if (lookup_const_id == SemIR::ErrorInst::ConstantId) {
    // Lookup into this scope should fail without producing an error.
    scopes->push_back(LookupScope{.name_scope_id = SemIR::NameScopeId::None,
                                  .specific_id = SemIR::SpecificId::None,
                                  .self_const_id = SemIR::ConstantId::None});
    return true;
  }

  // TODO: Per the design, if `base_id` is any kind of type, then lookup should
  // treat it as a name scope, even if it doesn't have members. For example,
  // `(i32*).X` should fail because there's no name `X` in `i32*`, not because
  // there's no name `X` in `type`.
  return false;
}

// Prints a diagnostic for a missing qualified name.
static auto DiagnoseMemberNameNotFound(
    Context& context, SemIR::LocId loc_id, SemIR::NameId name_id,
    llvm::ArrayRef<LookupScope> lookup_scopes) -> void {
  if (lookup_scopes.size() == 1 &&
      lookup_scopes.front().name_scope_id.has_value()) {
    if (auto specific_id = lookup_scopes.front().specific_id;
        specific_id.has_value()) {
      CARBON_DIAGNOSTIC(MemberNameNotFoundInSpecificScope, Error,
                        "member name `{0}` not found in {1}", SemIR::NameId,
                        SemIR::SpecificId);
      auto scope_inst_id = context.name_scopes()
                               .Get(lookup_scopes.front().name_scope_id)
                               .inst_id();
      auto diag = context.emitter().Build(
          loc_id, MemberNameNotFoundInSpecificScope, name_id, specific_id);
      CARBON_DIAGNOSTIC_LABEL(MemberNameNotFoundSpecificScope,
                              "{0} defined here", SemIR::SpecificId);
      AttachScopeLabel(context, diag, scope_inst_id,
                       MemberNameNotFoundSpecificScope, specific_id);
      diag.Emit();
    } else {
      auto scope_inst_id = context.name_scopes()
                               .Get(lookup_scopes.front().name_scope_id)
                               .inst_id();
      CARBON_DIAGNOSTIC(MemberNameNotFoundInInstScope, Error,
                        "member name `{0}` not found in {1}", SemIR::NameId,
                        InstIdAsType);
      auto diag = context.emitter().Build(loc_id, MemberNameNotFoundInInstScope,
                                          name_id, scope_inst_id);
      // A namespace's members aren't declared with any one declaration of the
      // namespace, so it gets no label.
      if (!context.insts().Is<SemIR::Namespace>(scope_inst_id)) {
        CARBON_DIAGNOSTIC_LABEL(MemberNameNotFoundScope, "{0} defined here",
                                InstIdAsType);
        AttachScopeLabel(context, diag, scope_inst_id, MemberNameNotFoundScope,
                         scope_inst_id);
      }
      diag.Emit();
    }
    return;
  }

  CARBON_DIAGNOSTIC(MemberNameNotFound, Error, "member name `{0}` not found",
                    SemIR::NameId);
  context.emitter().Emit(loc_id, MemberNameNotFound, name_id);
}

auto LookupQualifiedName(Context& context, SemIR::LocId loc_id,
                         SemIR::NameId name_id,
                         llvm::ArrayRef<LookupScope> lookup_scopes,
                         bool required, std::optional<AccessInfo> access_info)
    -> LookupResult {
  llvm::SmallVector<LookupScope> scopes(lookup_scopes);

  // TODO: Support reporting of multiple prohibited access.
  llvm::SmallVector<ProhibitedAccessInfo> prohibited_accesses;

  LookupResult result = {
      .specific_id = SemIR::SpecificId::None,
      .scope_result = SemIR::ScopeLookupResult::MakeNotFound()};
  auto parent_const_id = SemIR::ConstantId::None;
  bool has_error = false;
  bool is_parent_access = false;

  // Walk this scope and, if nothing is found here, the scopes it extends.
  while (!scopes.empty()) {
    auto [scope_id, specific_id, self_const_id] = scopes.pop_back_val();
    if (!scope_id.has_value()) {
      has_error = true;
      continue;
    }
    auto& name_scope = context.name_scopes().Get(scope_id);
    has_error |= name_scope.has_error();

    const SemIR::ScopeLookupResult scope_result =
        LookupNameInExactScope(context, loc_id, name_id, scope_id, name_scope);
    SemIR::AccessKind access_kind = scope_result.access_kind();

    if (is_parent_access && scope_result.is_found() &&
        !access_info.has_value()) {
      access_info =
          AccessInfo{.constant_id = parent_const_id,
                     .highest_allowed_access = SemIR::AccessKind::Protected};
    }

    // Conditionally update the `AccessInfo` to allow access to a private
    // member from outside its scope, if that scope provides private access to
    // the accessing scope (e.g. via `friend`).
    if (access_kind == SemIR::AccessKind::Private && access_info.has_value() &&
        scope_result.is_found()) {
      auto scope_constant = GetConstantValueInSpecific(
          context.sem_ir(), specific_id, name_scope.inst_id());
      access_info->highest_allowed_access =
          GetHighestAllowedAccess(context, scope_constant);
    }

    auto is_access_prohibited =
        IsAccessProhibited(context, access_info, access_kind);

    // Keep track of prohibited accesses, this will be useful for reporting
    // multiple prohibited accesses if we can't find a suitable lookup.
    if (is_access_prohibited) {
      prohibited_accesses.push_back({
          .scope_result_id = scope_result.target_inst_id(),
          .access_kind = access_kind,
          .is_parent_access = is_parent_access,
      });
    }

    if (!scope_result.is_found() || is_access_prohibited) {
      // If nothing is found in this scope or if we encountered an invalid
      // access, look in its extended scopes.
      const auto& extended = name_scope.extended_scopes();
      scopes.reserve(scopes.size() + extended.size());
      for (auto extended_id : llvm::reverse(extended)) {
        // Substitute into the constant describing the extended scope to
        // determine its corresponding specific.
        CARBON_CHECK(extended_id.has_value());
        LoadImportRef(context, extended_id);
        SemIR::ConstantId const_id = GetConstantValueInSpecific(
            context.sem_ir(), specific_id, extended_id);
        if (!AppendLookupScopesForConstant(context, loc_id, const_id,
                                           self_const_id,
                                           /*extended_scope=*/true, &scopes)) {
          // TODO: Handle case where we have a symbolic type and instead should
          // look in its type.
        }
      }
      is_parent_access |= !extended.empty();
      parent_const_id = context.constant_values().Get(name_scope.inst_id());
      continue;
    }

    // If this is our second lookup result, diagnose an ambiguity.
    if (result.scope_result.is_found()) {
      CARBON_DIAGNOSTIC(
          NameAmbiguousDueToExtend, Error,
          "ambiguous use of name `{0}` found in multiple extended scopes",
          SemIR::NameId);
      CARBON_DIAGNOSTIC_LABEL(NameAmbiguousCandidate,
                              "candidate declared here");
      auto first_id = result.scope_result.target_inst_id();
      auto second_id = scope_result.target_inst_id();
      auto builder =
          context.emitter().Build(loc_id, NameAmbiguousDueToExtend, name_id);
      builder.Attach(LocIdForDiagnostics::DeclaredName(first_id),
                     NameAmbiguousCandidate);
      // The same declaration can be found through two extended scopes.
      if (second_id != first_id) {
        builder.Attach(LocIdForDiagnostics::DeclaredName(second_id),
                       NameAmbiguousCandidate);
      }
      builder.Emit();
      return {.specific_id = SemIR::SpecificId::None,
              .scope_result = SemIR::ScopeLookupResult::MakeError()};
    }

    result.scope_result = scope_result;
    result.specific_id = specific_id;
  }

  if ((!prohibited_accesses.empty() || required) &&
      !result.scope_result.is_found()) {
    if (!has_error) {
      if (prohibited_accesses.empty()) {
        DiagnoseMemberNameNotFound(context, loc_id, name_id, lookup_scopes);
      } else {
        //  TODO: We should report multiple prohibited accesses in case we don't
        //  find a valid lookup. Reporting the last one should suffice for now.
        auto [scope_result_id, access_kind, is_parent_access] =
            prohibited_accesses.back();

        // Note, `access_info` is guaranteed to have a value here, since
        // `prohibited_accesses` is non-empty.
        DiagnoseInvalidQualifiedNameAccess(
            context, loc_id, SemIR::LocId(scope_result_id), name_id,
            access_kind, is_parent_access, *access_info);
      }
    }

    CARBON_CHECK(!result.scope_result.is_poisoned());
    return {.specific_id = SemIR::SpecificId::None,
            .scope_result = SemIR::ScopeLookupResult::MakeError()};
  }

  return result;
}

// Returns a `Core.<qualifiers>` name for diagnostics.
static auto GetCoreQualifiedName(llvm::ArrayRef<CoreIdentifier> qualifiers)
    -> std::string {
  RawStringOstream str;
  str << "Core";
  for (auto qualifier : qualifiers) {
    str << "." << qualifier;
  }
  return str.TakeStr();
}

// Returns the scope of the Core package, or `None` if it's not found.
//
// TODO: Consider tracking the Core package in SemIR so we don't need to use
// name lookup to find it.
static auto GetCorePackage(Context& context, SemIR::LocId loc_id,
                           llvm::ArrayRef<CoreIdentifier> qualifiers)
    -> SemIR::NameScopeId {
  if (context.name_scopes().IsCorePackage(SemIR::NameScopeId::Package)) {
    return SemIR::NameScopeId::Package;
  }

  // Look up `package.Core`.
  auto core_scope_result = LookupNameInExactScope(
      context, loc_id, SemIR::NameId::Core, SemIR::NameScopeId::Package,
      context.name_scopes().Get(SemIR::NameScopeId::Package));
  if (core_scope_result.is_found()) {
    // We expect it to be a namespace.
    if (auto namespace_inst = context.insts().TryGetAs<SemIR::Namespace>(
            core_scope_result.target_inst_id())) {
      // TODO: Decide whether to allow the case where `Core` is not a package.
      return namespace_inst->name_scope_id;
    }
  }

  CARBON_DIAGNOSTIC(
      CoreNotFound, Error,
      "`{0}` implicitly referenced here, but package `Core` not found",
      std::string);
  context.emitter().Emit(loc_id, CoreNotFound,
                         GetCoreQualifiedName(qualifiers));
  return SemIR::NameScopeId::None;
}

auto LookupNameInCore(Context& context, SemIR::LocId loc_id,
                      llvm::ArrayRef<CoreIdentifier> qualifiers)
    -> SemIR::InstId {
  CARBON_CHECK(!qualifiers.empty());

  auto core_package_id = GetCorePackage(context, loc_id, qualifiers);
  if (!core_package_id.has_value()) {
    return SemIR::ErrorInst::InstId;
  }

  auto inst_id = SemIR::InstId::None;
  for (auto qualifier : qualifiers) {
    auto name_id = context.core_identifiers().AddNameId(qualifier);

    auto scope_id = SemIR::NameScopeId::None;
    if (inst_id.has_value()) {
      auto namespace_inst = context.insts().TryGetAs<SemIR::Namespace>(inst_id);
      if (namespace_inst) {
        scope_id = namespace_inst->name_scope_id;
      }
    } else {
      scope_id = core_package_id;
    }

    auto scope_result =
        scope_id.has_value()
            ? LookupNameInExactScope(context, loc_id, name_id, scope_id,
                                     context.name_scopes().Get(scope_id))
            : SemIR::ScopeLookupResult::MakeNotFound();
    if (!scope_result.is_found()) {
      CARBON_DIAGNOSTIC(CoreNameNotFound, Error,
                        "name `{0}` implicitly referenced here, but not found",
                        std::string);
      context.emitter().Emit(loc_id, CoreNameNotFound,
                             GetCoreQualifiedName(qualifiers));
      return SemIR::ErrorInst::InstId;
    }

    // Look through import_refs and aliases.
    inst_id = context.constant_values().GetConstantInstId(
        scope_result.target_inst_id());
  }

  return inst_id;
}

auto DiagnoseDuplicateName(Context& context, SemIR::NameId name_id,
                           SemIR::LocId dup_def, SemIR::LocId prev_def)
    -> void {
  CARBON_DIAGNOSTIC(NameDeclDuplicate, Error,
                    "duplicate name `{0}` being declared in the same scope",
                    SemIR::NameId);
  CARBON_DIAGNOSTIC_LABEL(NameDeclPrevious, "name is previously declared here");
  context.emitter()
      .Build(dup_def, NameDeclDuplicate, name_id)
      .Attach(LocIdForDiagnostics::DeclaredName(prev_def), NameDeclPrevious)
      .Emit();
}

auto DiagnosePoisonedName(Context& context, SemIR::NameId name_id,
                          SemIR::LocId poisoning_loc_id,
                          SemIR::LocId decl_name_loc_id) -> void {
  CARBON_CHECK(poisoning_loc_id.has_value(),
               "Trying to diagnose poisoned name with no poisoning location");
  CARBON_DIAGNOSTIC(NameUseBeforeDecl, Error,
                    "name `{0}` used before it was declared", SemIR::NameId);
  CARBON_DIAGNOSTIC_LABEL(NameUseBeforeDeclNote, "declared here");
  context.emitter()
      .Build(poisoning_loc_id, NameUseBeforeDecl, name_id)
      .Attach(decl_name_loc_id, NameUseBeforeDeclNote)
      .Emit();
}

auto DiagnoseNameNotFound(Context& context, SemIR::LocId loc_id,
                          SemIR::NameId name_id) -> void {
  CARBON_DIAGNOSTIC(NameNotFound, Error, "name `{0}` not found", SemIR::NameId);
  context.emitter().Emit(loc_id, NameNotFound, name_id);
}

}  // namespace Carbon::Check
