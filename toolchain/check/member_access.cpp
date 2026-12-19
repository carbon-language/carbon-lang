// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/member_access.h"

#include <optional>

#include "llvm/ADT/STLExtras.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/action.h"
#include "toolchain/check/context.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/diagnostic_helpers.h"
#include "toolchain/check/eval.h"
#include "toolchain/check/facet_type.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/impl_lookup.h"
#include "toolchain/check/import_ref.h"
#include "toolchain/check/inst.h"
#include "toolchain/check/interface.h"
#include "toolchain/check/name_lookup.h"
#include "toolchain/check/type.h"
#include "toolchain/check/type_completion.h"
#include "toolchain/diagnostics/emitter.h"
#include "toolchain/sem_ir/expr_info.h"
#include "toolchain/sem_ir/function.h"
#include "toolchain/sem_ir/generic.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/inst.h"
#include "toolchain/sem_ir/name_scope.h"
#include "toolchain/sem_ir/specific_interface.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

// Returns the index of the specified class element within the class's
// representation.
static auto GetClassElementIndex(Context& context, SemIR::InstId element_id)
    -> SemIR::ElementIndex {
  auto element_inst = context.insts().Get(element_id);
  if (auto field = element_inst.TryAs<SemIR::FieldDecl>()) {
    return context.fields().Get(field->field_id).index;
  }
  if (auto base = element_inst.TryAs<SemIR::BaseDecl>()) {
    return base->index;
  }
  CARBON_FATAL("Unexpected value {0} in class element name", element_inst);
}

// Returns whether `function_id` is an instance method: in other words, whether
// it has a `self` parameter (the first explicit parameter).
static auto IsInstanceMethod(const SemIR::File& sem_ir,
                             SemIR::FunctionId function_id) -> bool {
  const auto& function = sem_ir.functions().Get(function_id);
  return function.self_param_id.has_value();
}

// For callee functions which are instance methods, returns the `self_id` (which
// may be `None`). This may be an instance method either because it's a Carbon
// instance method or because it's a C++ overload set that might contain an
// instance method.
static auto GetSelfIfInstanceMethod(const SemIR::File& sem_ir,
                                    const SemIR::Callee& callee)
    -> std::optional<SemIR::InstId> {
  CARBON_KIND_SWITCH(callee) {
    case CARBON_KIND(SemIR::CalleeFunction fn): {
      if (IsInstanceMethod(sem_ir, fn.function_id)) {
        return fn.self_id;
      }
      return std::nullopt;
    }
    case CARBON_KIND(SemIR::CalleeCppOverloadSet overload): {
      // For now, treat all C++ overload sets as potentially containing instance
      // methods. Overload resolution will handle the case where we actually
      // found a static method.
      // TODO: Consider returning `None` if there are no non-instance methods
      // in the overload set. This would cause us to reject
      // `instance.(Class.StaticMethod)()` like we do in pure Carbon code.
      return overload.self_id;
    }
    case CARBON_KIND(SemIR::CalleeCppFunctionPointer _): {
      // We model a function pointer callee as a method, but it can't be
      // accessed via instance binding, so for this purpose it's not an instance
      // method.
      return std::nullopt;
    }
    case CARBON_KIND(SemIR::CalleeError _): {
      return std::nullopt;
    }
    case CARBON_KIND(SemIR::CalleeNonFunction _): {
      return std::nullopt;
    }
  }
}

// Return whether `type_id`, the type of an associated entity, is for an
// instance member (currently true only for instance methods).
static auto IsInstanceType(Context& context, SemIR::TypeId type_id) -> bool {
  if (auto function_type =
          context.types().TryGetAs<SemIR::FunctionType>(type_id)) {
    return IsInstanceMethod(context.sem_ir(), function_type->function_id);
  }
  return false;
}

auto GetHighestAllowedAccess(Context& context,
                             SemIR::ConstantId name_scope_const_id)
    -> SemIR::AccessKind {
  SemIR::NameScopeId access_context_scope_id = context.access_context();
  if (!access_context_scope_id.has_value()) {
    return SemIR::AccessKind::Public;
  }

  // TODO: Support other types.
  auto class_id = SemIR::ClassId::None;
  auto type_id =
      context.constant_values().GetInst(name_scope_const_id).type_id();
  if (auto class_type =
          context.constant_values().TryGetInstAs<SemIR::ClassType>(
              name_scope_const_id)) {
    class_id = class_type->class_id;
  } else if (auto param_class_type =
                 context.types()
                     .GetAsInst(type_id)
                     .TryAs<SemIR::ParameterizedClassType>()) {
    class_id = param_class_type->class_id;
  }

  if (class_id.has_value()) {
    const auto& class_info = context.classes().Get(class_id);

    // Check if private access is allowed.
    while (access_context_scope_id.has_value()) {
      if (class_info.scope_id == access_context_scope_id ||
          access_context_scope_id ==
              SemIR::NameScopeId::AllowHighestAccessLevel) {
        return SemIR::AccessKind::Private;
      }
      auto& access_context_scope =
          context.name_scopes().Get(access_context_scope_id);
      auto access_const_id =
          context.constant_values().Get(access_context_scope.inst_id());
      if (class_info.friend_scopes.Lookup(access_const_id)) {
        return SemIR::AccessKind::Private;
      }

      const auto& scope = context.name_scopes().Get(access_context_scope_id);
      access_context_scope_id = scope.parent_scope_id();
    }

    // Check if protected access is allowed.
    access_context_scope_id = context.access_context();
    const auto& scope = context.name_scopes().Get(access_context_scope_id);
    for (auto extended_scope_id : scope.extended_scopes()) {
      auto const_id = context.constant_values().Get(extended_scope_id);
      if (const_id == name_scope_const_id) {
        return SemIR::AccessKind::Protected;
      }

      // TODO: also check indirectly-extended scopes, as well as extended
      // scopes of parent scopes of the access context.
    }
  }

  return SemIR::AccessKind::Public;
}

// Returns whether `scope` is a scope for which impl lookup should be performed
// if we find an associated entity.
static auto ScopeNeedsImplLookup(Context& context,
                                 SemIR::ConstantId name_scope_const_id)
    -> bool {
  SemIR::InstId inst_id =
      context.constant_values().GetInstId(name_scope_const_id);
  CARBON_CHECK(inst_id.has_value());

  if (context.insts().Is<SemIR::Namespace>(inst_id)) {
    // Don't perform impl lookup if an associated entity is named as a namespace
    // member.
    // TODO: This case is not yet listed in the design.
    return false;
  }

  auto type_id = context.types().GetTypeIdForTypeInstId(inst_id);
  // Don't perform impl lookup if an associated entity is named as a member of
  // a constrained facet type.
  //
  // Any other kind of scope is assumed to be a type that implements the
  // interface containing the associated entity, and impl lookup is performed.
  return !context.types().IsConstrainedFacetType(type_id);
}

static auto AccessMemberOfImplWitness(
    Context& context, SemIR::LocId loc_id, SemIR::InstId witness_id,
    SemIR::SpecificId interface_with_self_specific_id, SemIR::InstId member_id,
    SemIR::BundleId<SemIR::RewriteTarget::Args> rewrite_bundle_id)
    -> SemIR::InstId {
  auto member_value_id = context.constant_values().GetConstantInstId(member_id);
  if (!member_value_id.has_value()) {
    if (member_value_id != SemIR::ErrorInst::InstId) {
      context.TODO(member_id, "non-constant associated entity");
    }
    return SemIR::ErrorInst::InstId;
  }

  auto assoc_entity =
      context.insts().TryGetAs<SemIR::AssociatedEntity>(member_value_id);
  if (!assoc_entity) {
    context.TODO(member_id, "unexpected value for associated entity");
    return SemIR::ErrorInst::InstId;
  }

  // Substitute the interface specific and `Self` type into the type of the
  // associated entity to find the type of the member access.
  LoadImportRef(context, assoc_entity->decl_id);
  auto assoc_type_id = GetTypeForSpecificAssociatedEntity(
      context, interface_with_self_specific_id, assoc_entity->decl_id);

  if (rewrite_bundle_id.has_value()) {
    return GetOrAddInst<SemIR::RewriteTarget>(context, loc_id,
                                              {.type_id = assoc_type_id,
                                               .args_id = rewrite_bundle_id,
                                               .index = assoc_entity->index});
  }

  return GetOrAddInst<SemIR::ImplWitnessAccess>(context, loc_id,
                                                {.type_id = assoc_type_id,
                                                 .witness_id = witness_id,
                                                 .index = assoc_entity->index});
}

// For an impl lookup query with a single interface in it, we can convert the
// result to a single witness InstId.
//
// This CHECKs that the result (and thus the query) was a single interface. This
// generally only makes sense in member access, where the lookup query's
// interface is found through name lookup, and we don't have an arbitrary
// `FacetType`.
static auto GetWitnessFromSingleImplLookupResult(
    Context& context, SemIR::InstBlockIdOrError lookup_result)
    -> SemIR::InstId {
  auto witness_id = SemIR::InstId::None;
  if (lookup_result.has_error_value()) {
    witness_id = SemIR::ErrorInst::InstId;
  } else {
    auto witnesses = context.inst_blocks().Get(lookup_result.inst_block_id());
    CARBON_CHECK(witnesses.size() == 1);
    witness_id = witnesses[0];
  }
  return witness_id;
}

// Looks up the witness that `type_const_id` implements `specific_interface`.
// Returns `None` if it doesn't, and `ErrorInst::InstId` on error.
static auto LookupSingleImplWitness(Context& context, SemIR::LocId loc_id,
                                    SemIR::ConstantId type_const_id,
                                    SemIR::SpecificInterface specific_interface)
    -> SemIR::InstId {
  // TODO: Avoid forming and then immediately decomposing a `FacetType` here.
  auto interface_type_id = GetInterfaceType(
      context, specific_interface.interface_id, specific_interface.specific_id);
  auto lookup_result = LookupImplWitness(context, loc_id, type_const_id,
                                         interface_type_id.AsConstantId());
  if (!lookup_result.has_value()) {
    return SemIR::InstId::None;
  }
  return GetWitnessFromSingleImplLookupResult(context, lookup_result);
}

// Accesses the associated entity `member_id` through `witness_id`, which is a
// witness that `type_inst_id` implements `specific_interface`.
static auto AccessMemberOfImplWitnessForType(
    Context& context, SemIR::LocId loc_id, SemIR::TypeInstId type_inst_id,
    SemIR::SpecificInterface specific_interface, SemIR::InstId witness_id,
    SemIR::InstId member_id,
    SemIR::BundleId<SemIR::RewriteTarget::Args> rewrite_bundle_id)
    -> SemIR::InstId {
  auto self_facet = GetConstantFacetValueForTypeAndInterface(
      context, type_inst_id, specific_interface, witness_id);
  const auto& interface =
      context.interfaces().Get(specific_interface.interface_id);
  auto interface_with_self_specific_id = MakeSpecificWithInnerSelf(
      context, loc_id, interface.generic_id, interface.generic_with_self_id,
      specific_interface.specific_id, self_facet);
  return AccessMemberOfImplWitness(context, loc_id, witness_id,
                                   interface_with_self_specific_id, member_id,
                                   rewrite_bundle_id);
}

auto GetAssociatedFunction(Context& context, SemIR::LocId loc_id,
                           SemIR::TypeInstId type_inst_id,
                           SemIR::SpecificInterface specific_interface,
                           SemIR::NameId assoc_fn_name_id)
    -> std::optional<SemIR::FunctionId> {
  auto witness_id = LookupSingleImplWitness(
      context, loc_id, context.constant_values().Get(type_inst_id),
      specific_interface);
  if (!witness_id.has_value()) {
    return SemIR::FunctionId::None;
  }

  // Name lookup in the interface finds the associated entity.
  const auto& interface =
      context.interfaces().Get(specific_interface.interface_id);
  if (!interface.is_complete()) {
    return SemIR::FunctionId::None;
  }

  auto lookup_result = LookupNameInExactScope(
      context, loc_id, assoc_fn_name_id, interface.scope_with_self_id,
      context.name_scopes().Get(interface.scope_with_self_id));
  if (!lookup_result.is_found()) {
    return SemIR::FunctionId::None;
  }

  auto member_id = AccessMemberOfImplWitnessForType(
      context, loc_id, type_inst_id, specific_interface, witness_id,
      lookup_result.target_inst_id(),
      /*rewrite_bundle_id=*/SemIR::BundleId<SemIR::RewriteTarget::Args>::None);
  auto callee = SemIR::GetCallee(context.sem_ir(), member_id);
  if (std::holds_alternative<SemIR::CalleeError>(callee)) {
    return std::nullopt;
  }

  // With a symbolic witness the access isn't evaluated, and `GetCallee` finds
  // the interface's own function through the access's type. Anything that
  // isn't a function, such as an associated constant, gives `None`.
  auto* fn = std::get_if<SemIR::CalleeFunction>(&callee);
  return fn ? fn->function_id : SemIR::FunctionId::None;
}

// Performs impl lookup for a member name expression. This finds the relevant
// impl witness and extracts the corresponding impl member.
static auto PerformImplAccess(
    Context& context, SemIR::LocId loc_id, SemIR::ConstantId type_const_id,
    SemIR::AssociatedEntityType assoc_type, SemIR::InstId member_id,
    bool rewrite_target, bool diagnose = true,
    MissingImplDiagnoser missing_impl_diagnostic = nullptr) -> SemIR::InstId {
  auto self_type_id = context.types().GetTypeIdForTypeConstantId(type_const_id);
  auto specific_interface = assoc_type.GetSpecificInterface();

  auto witness_id = LookupSingleImplWitness(context, loc_id, type_const_id,
                                            specific_interface);
  if (!witness_id.has_value()) {
    if (diagnose) {
      auto interface_type_id =
          GetInterfaceType(context, specific_interface.interface_id,
                           specific_interface.specific_id);
      if (missing_impl_diagnostic) {
        auto diag = missing_impl_diagnostic(interface_type_id);
        diag.Emit();
      } else {
        // TODO: Pass in the expression whose type we are printing.
        CARBON_DIAGNOSTIC(MissingImplInMemberAccess, Error,
                          "cannot access member of interface {0} in type {1} "
                          "that does not implement that interface",
                          SemIR::TypeId, SemIR::TypeId);
        context.emitter().Emit(loc_id, MissingImplInMemberAccess,
                               interface_type_id, self_type_id);
      }
    }
    return SemIR::ErrorInst::InstId;
  }

  auto rewrite_bundle_id = SemIR::BundleId<SemIR::RewriteTarget::Args>::None;
  if (rewrite_target) {
    // This is a lookup of a member through `.Self`. We already performed name
    // lookup to see that it's a member of the `specific_interface`. We don't
    // need an actual witness for RewriteTarget, and in particular want to avoid
    // evaluation changing the shape of the RewriteTarget at all.
    rewrite_bundle_id =
        context.bundles().AddCanonical<SemIR::RewriteTarget::Args>({
            .query_self_inst_id = context.constant_values().GetInstId(
                GetCanonicalQuerySelfForLookupImplWitness(
                    context, self_type_id.AsConstantId())),
            .query_specific_interface_id =
                context.specific_interfaces().Add(specific_interface),
        });
  }

  return AccessMemberOfImplWitnessForType(
      context, loc_id, context.types().GetTypeInstId(self_type_id),
      specific_interface, witness_id, member_id, rewrite_bundle_id);
}

// Performs a member name lookup into the specified scope, including performing
// impl lookup if necessary. If the scope result is `None`, assume an error has
// already been diagnosed, and return `ErrorInst`.
static auto LookupMemberNameInScope(Context& context, SemIR::LocId loc_id,
                                    SemIR::InstId base_id,
                                    SemIR::NameId name_id,
                                    SemIR::ConstantId name_scope_const_id,
                                    llvm::ArrayRef<LookupScope> lookup_scopes,
                                    bool lookup_in_type_of_base, bool required,
                                    bool rewrite_target) -> SemIR::InstId {
  AccessInfo access_info = {
      .constant_id = name_scope_const_id,
      .highest_allowed_access =
          GetHighestAllowedAccess(context, name_scope_const_id),
  };
  LookupResult result = LookupQualifiedName(
      context, loc_id, name_id, lookup_scopes, required, access_info);

  if (!result.scope_result.is_found()) {
    return SemIR::ErrorInst::InstId;
  }

  if (!TryGetLookupResultInCurrentScope(context, loc_id, name_id, result)) {
    return SemIR::ErrorInst::InstId;
  }

  // TODO: Find a way to use `WrapInstForSpecific` here.
  auto type_id =
      SemIR::GetTypeOfInstInSpecific(context.sem_ir(), result.specific_id,
                                     result.scope_result.target_inst_id());
  CARBON_CHECK(type_id.has_value(), "Missing type for member {0}",
               context.insts().Get(result.scope_result.target_inst_id()));

  // If the named entity has a constant value that depends on its specific,
  // store the specific too.
  if (result.specific_id.has_value() &&
      context.constant_values()
          .Get(result.scope_result.target_inst_id())
          .is_symbolic()) {
    result.scope_result = SemIR::ScopeLookupResult::MakeFound(
        GetOrAddInst<SemIR::SpecificConstant>(
            context, loc_id,
            {.type_id = type_id,
             .inst_id = result.scope_result.target_inst_id(),
             .specific_id = result.specific_id}),
        SemIR::AccessKind::Public);
  }

  // TODO: Use a different kind of instruction that also references the
  // `base_id` so that `SemIR` consumers can find it.
  auto member_id = GetOrAddInst<SemIR::NameRef>(
      context, loc_id,
      {.type_id = type_id,
       .name_id = name_id,
       .value_id = result.scope_result.target_inst_id()});

  // If member name lookup finds an associated entity name, and the scope is not
  // a facet type, perform impl lookup.
  //
  // TODO: We need to do this as part of searching extended scopes, because a
  // lookup that finds an associated entity and also finds the corresponding
  // impl member is not supposed to be treated as ambiguous.
  if (auto assoc_type =
          context.types().TryGetAs<SemIR::AssociatedEntityType>(type_id)) {
    if (lookup_in_type_of_base) {
      auto base_type_id = context.insts().Get(base_id).type_id();
      member_id = PerformImplAccess(context, loc_id,
                                    context.types().GetConstantId(base_type_id),
                                    *assoc_type, member_id, rewrite_target);
    } else if (ScopeNeedsImplLookup(context, name_scope_const_id)) {
      // Handles `T.F` where `T` is a type extending an interface containing
      // `F`.
      member_id = PerformImplAccess(context, loc_id, name_scope_const_id,
                                    *assoc_type, member_id, rewrite_target);
    }
  }

  return member_id;
}

// Returns the location of the member name of the member access at `loc_id`, for
// a label on `builder` saying why the access converted its base `base_id`, or
// `None` when no label applies. `builder` is a diagnostic emitted during that
// conversion, and only one located at the base is about it. The base of `p->m`
// is the implicit dereference, located at the whole access, which already
// covers the member name. An access that an operator desugars to has no member
// name.
static auto GetMemberNameLabelLoc(Context& context, DiagnosticBuilder& builder,
                                  SemIR::LocId loc_id, SemIR::InstId base_id)
    -> SemIR::LocId {
  auto base_loc_id = context.insts().GetCanonicalLocId(base_id);
  if (!base_loc_id.has_value() || !builder.IsLocatedAt(base_loc_id) ||
      builder.IsLocatedAt(loc_id)) {
    return SemIR::LocId::None;
  }
  // In a template instantiation, `loc_id` is an instruction located at the
  // member access.
  auto access_loc_id = context.insts().GetCanonicalLocId(loc_id);
  if (access_loc_id.kind() != SemIR::LocId::Kind::NodeId) {
    return SemIR::LocId::None;
  }
  const auto& tree = context.parse_tree_and_subtrees();
  if (auto access =
          tree.ExtractAs<Parse::MemberAccessExpr>(access_loc_id.node_id())) {
    return SemIR::LocId(access->rhs);
  }
  if (auto access = tree.ExtractAs<Parse::PointerMemberAccessExpr>(
          access_loc_id.node_id())) {
    return SemIR::LocId(access->rhs);
  }
  return SemIR::LocId::None;
}

// Performs the instance binding step in member access. If the found member is a
// field, forms a class member access. If the found member is an instance
// method, forms a bound method. Otherwise, the member is returned unchanged.
static auto PerformInstanceBinding(Context& context, SemIR::LocId loc_id,
                                   SemIR::InstId base_id,
                                   SemIR::InstId member_id) -> SemIR::InstId {
  // If the member is a function, check whether it's an instance method.
  if (auto self_id = GetSelfIfInstanceMethod(
          context.sem_ir(), SemIR::GetCallee(context.sem_ir(), member_id))) {
    if (self_id->has_value()) {
      // Found an already-bound method.
      return member_id;
    }

    return GetOrAddInst<SemIR::BoundMethod>(
        context, loc_id,
        {.type_id =
             GetSingletonType(context, SemIR::BoundMethodType::TypeInstId),
         .object_id = base_id,
         .function_decl_id = member_id});
  }

  // Otherwise, if it's a field, form a class element access.
  if (auto unbound_element_type =
          context.types().TryGetAs<SemIR::UnboundElementType>(
              context.insts().Get(member_id).type_id())) {
    auto base_type_id = context.insts().Get(base_id).type_id();
    auto [unqualified_base_type_id, qualifiers] =
        context.types().GetUnqualifiedTypeAndQualifiers(base_type_id);

    // Convert the base to the type of the element if necessary.
    auto class_type_id = context.types().GetTypeIdForTypeInstId(
        unbound_element_type->class_type_inst_id);
    auto element_class_type_id =
        GetQualifiedType(context, class_type_id, qualifiers);
    {
      // TODO: When the member is found through `extend adapt`, also attach a
      // label to that declaration, which is why the member's class differs
      // from the base's type. That needs `LookupResult` to record the `extend`
      // declaration that lookup went through.
      auto label_member = [&](DiagnosticBuilder& builder) {
        CARBON_DIAGNOSTIC_LABEL(AccessingMemberOfType,
                                "in order to access a member of type {0}",
                                SemIR::TypeId);
        auto name_loc_id =
            GetMemberNameLabelLoc(context, builder, loc_id, base_id);
        if (name_loc_id.has_value()) {
          builder.Attach(name_loc_id, AccessingMemberOfType, class_type_id);
        }
      };
      DiagnosticContextScope member_scope(&context.emitter(), label_member);
      base_id = ConvertToValueOrRefOfType(context, loc_id, base_id,
                                          element_class_type_id);
    }

    // Find the specified element, which could be either a field or a base
    // class, and build an element access expression.
    auto element_id = context.constant_values().GetConstantInstId(member_id);
    CARBON_CHECK(element_id.has_value(),
                 "Non-constant value {0} of unbound element type",
                 context.insts().Get(member_id));
    auto index = GetClassElementIndex(context, element_id);
    // Only propagate the `partial` qualifier to the `base` field.
    if (!context.insts().Is<SemIR::BaseDecl>(element_id)) {
      qualifiers.Remove(SemIR::TypeQualifiers::Partial);
    }
    auto access_type_id =
        GetQualifiedType(context,
                         context.types().GetTypeIdForTypeInstId(
                             unbound_element_type->element_type_inst_id),
                         qualifiers);
    auto access_id = GetOrAddInst<SemIR::ClassElementAccess>(
        context, loc_id,
        {.type_id = access_type_id, .base_id = base_id, .index = index});
    if (SemIR::GetExprCategory(context.sem_ir(), base_id) ==
            SemIR::ExprCategory::Value &&
        SemIR::GetExprCategory(context.sem_ir(), access_id) !=
            SemIR::ExprCategory::Value) {
      // Class element access on a value expression produces an ephemeral
      // reference if the class's value representation is a pointer to the
      // object representation. Add a value acquisition in that case so that the
      // expression category of the result matches the expression category
      // of the base.
      access_id = ConvertToValueExpr(context, access_id);
    }
    return access_id;
  }

  // Not an instance member: no instance binding.
  return member_id;
}

// Validates that the index (required to be an IntValue) is valid within the
// tuple size. Returns the index on success, or nullptr on failure.
static auto ValidateTupleIndex(Context& context, SemIR::LocId loc_id,
                               SemIR::InstId operand_inst_id,
                               SemIR::IntValue index_inst, int size)
    -> std::optional<llvm::APInt> {
  llvm::APInt index_val = context.ints().Get(index_inst.int_id);
  if (index_val.uge(size)) {
    CARBON_DIAGNOSTIC(TupleIndexOutOfBounds, Error,
                      "tuple element index `{0}` is past the end of type {1}",
                      TypedInt, TypeOfInstId);
    context.emitter().Emit(loc_id, TupleIndexOutOfBounds,
                           {.type = index_inst.type_id, .value = index_val},
                           operand_inst_id);
    return std::nullopt;
  }
  return index_val;
}

auto BuildRewriteTarget(Context& context, SemIR::LocId loc_id,
                        SemIR::InstId period_self_id, SemIR::NameId name_id)
    -> SemIR::InstId {
  auto base_id = period_self_id;
  auto base_type_id = context.insts().Get(base_id).type_id();

  if (!RequireCompleteType(context, base_type_id, SemIR::LocId(base_id), [&] {
        CARBON_DIAGNOSTIC(IncompleteTypeInRewriteTarget, Error,
                          "rewrite constraint for incomplete type {0}",
                          TypeOfInstId);
        return context.emitter().Build(base_id, IncompleteTypeInRewriteTarget,
                                       base_id);
      })) {
    return SemIR::ErrorInst::InstId;
  }

  // Perform lookup into the facet type of `.Self`.
  llvm::SmallVector<LookupScope> lookup_scopes;
  auto base_const_id = context.constant_values().Get(base_id);
  AppendLookupScopesForConstant(context, loc_id, base_type_id.AsConstantId(),
                                base_const_id, /*extended_scope=*/false,
                                &lookup_scopes);
  // The name scope constant needs to be a type, but is currently a
  // FacetType, so perform `as type` to get a FacetAccessType.
  auto base_as_type = ExprAsType(context, loc_id, base_id);
  return LookupMemberNameInScope(context, loc_id, base_id, name_id,
                                 base_as_type.type_id.AsConstantId(),
                                 lookup_scopes,
                                 /*lookup_in_type_of_base=*/false,
                                 /*required=*/true, /*rewrite_target=*/true);
}

auto PerformMemberAccess(Context& context, SemIR::LocId loc_id,
                         SemIR::InstId base_id, SemIR::NameId name_id,
                         bool required) -> SemIR::InstId {
  // TODO: Member access for dependent member names is supposed to perform a
  // lookup in both the template definition context and the template
  // instantiation context, and reject if both succeed but find different
  // things.
  if (required) {
    return HandleAction<SemIR::AccessMemberAction>(
        context, loc_id, SemIR::TypeInstId::None,
        {.type_id = SemIR::InstType::TypeId,
         .base_id = base_id,
         .name_id = name_id});
  } else {
    return HandleAction<SemIR::AccessOptionalMemberAction>(
        context, loc_id, SemIR::TypeInstId::None,
        {.type_id = SemIR::InstType::TypeId,
         .base_id = base_id,
         .name_id = name_id});
  }
}

// Common logic for `AccessMemberAction` and `AccessOptionalMemberAction`.
static auto PerformActionHelper(Context& context, SemIR::LocId loc_id,
                                SemIR::InstId base_id, SemIR::NameId name_id,
                                bool required) -> SemIR::InstId {
  // Unwrap the facet value in `base_id` if possible.
  if (auto facet = TryGetCanonicalFacet(context.sem_ir(), base_id);
      facet.has_value()) {
    base_id = facet;
  }

  // If the base is a name scope, such as a class or namespace, perform lookup
  // into that scope.
  if (auto base_const_id = context.constant_values().Get(base_id);
      base_const_id.is_constant()) {
    llvm::SmallVector<LookupScope> lookup_scopes;
    if (AppendLookupScopesForConstant(context, loc_id, base_const_id,
                                      base_const_id, /*extended_scope=*/false,
                                      &lookup_scopes)) {
      return LookupMemberNameInScope(
          context, loc_id, base_id, name_id, base_const_id, lookup_scopes,
          /*lookup_in_type_of_base=*/false, required, /*rewrite_target=*/false);
    }

    // If the base is a facet (a symbolic name scope), perform lookup into its
    // facet type.
    //
    // TODO: According to the design, this should just lookup directly in the
    // `base_id` (as part the class case above), as the `base_id` facet should
    // have member names that directly name members of the `impl`.
    auto base_type_id = context.insts().Get(base_id).type_id();
    if (context.types().IsConstrainedFacetType(base_type_id)) {
      // Name lookup into a facet requires the facet type to be complete, so
      // that any names available through the facet type are known for the
      // facet.
      //
      // TODO: This should be part of AppendLookupScopesForConstant when we do
      // lookup on the facet directly instead of the facet type. For now it's
      // here to provide a better diagnostic than what we get when looking for
      // scopes directly on the facet type.
      if (!RequireCompleteType(
              context, base_type_id, SemIR::LocId(base_id), [&] {
                CARBON_DIAGNOSTIC(
                    IncompleteTypeInMemberAccessOfFacet, Error,
                    "member access into facet of incomplete type {0}",
                    SemIR::TypeId);
                return context.emitter().Build(
                    base_id, IncompleteTypeInMemberAccessOfFacet, base_type_id);
              })) {
        // If the scope is invalid in AppendLookupScopesForConstant we still
        // return true and proceed with lookup, just ignoring that scope.
        // Match behaviour here for when this moves into
        // AppendLookupScopesForConstant.
        base_type_id = SemIR::ErrorInst::TypeId;
      }

      llvm::SmallVector<LookupScope> lookup_scopes;
      if (AppendLookupScopesForConstant(
              context, loc_id, base_type_id.AsConstantId(), base_const_id,
              /*extended_scope=*/false, &lookup_scopes)) {
        // The name scope constant needs to be a type, but is currently a
        // FacetType, so perform `as type` to get a FacetAccessType.
        auto base_as_type = ExprAsType(context, loc_id, base_id);
        return LookupMemberNameInScope(context, loc_id, base_id, name_id,
                                       base_as_type.type_id.AsConstantId(),
                                       lookup_scopes,
                                       /*lookup_in_type_of_base=*/false,
                                       required, /*rewrite_target=*/false);
      }
    }
  }

  // Otherwise, handle `x.F` by performing lookup into the type of `x` (where
  // `x` is `base_id`).
  auto base_type_id = context.insts().Get(base_id).type_id();

  // Require a complete type explicitly. Materializing a temporary will too, but
  // we can produce a better diagnostic here with context about what operation
  // is being done (member access) that requires the complete type.
  //
  // TODO: ConvertToValueOrRefExpr could take a diagnoser for the operation
  // being done, to give a better error than "invalid use of" an incomplete
  // type.
  if (!RequireCompleteType(context, base_type_id, SemIR::LocId(base_id), [&] {
        CARBON_DIAGNOSTIC(IncompleteTypeInMemberAccess, Error,
                          "member access into object of incomplete type {0}",
                          TypeOfInstId);
        return context.emitter().Build(base_id, IncompleteTypeInMemberAccess,
                                       base_id);
      })) {
    return SemIR::ErrorInst::InstId;
  }

  // Materialize a temporary for the base expression if necessary.
  base_id = ConvertToValueOrRefExpr(context, base_id);
  base_type_id = context.insts().Get(base_id).type_id();

  // If the type has qualifiers, use the unqualified type for lookup.
  auto unqualified_base_type_id =
      context.types().GetUnqualifiedTypeAndQualifiers(base_type_id).first;
  auto lookup_const_id =
      context.types().GetConstantId(unqualified_base_type_id);

  // TODO: If the type is a constrained facet, we look through it into the
  // facet's type (a FacetType) for names. According to the design, we shouldn't
  // need to do this, as the facet should have member names that directly name
  // members of the `impl`.
  auto base_type_as_facet = GetCanonicalFacet(
      context.sem_ir(), context.types().GetTypeInstId(base_type_id));
  auto base_type_facet_type_id =
      context.insts().Get(base_type_as_facet).type_id();
  if (context.types().IsConstrainedFacetType(base_type_facet_type_id)) {
    lookup_const_id = context.types().GetConstantId(base_type_facet_type_id);
  }

  // Perform lookup into the base type.
  llvm::SmallVector<LookupScope> lookup_scopes;
  if (AppendLookupScopesForConstant(
          context, loc_id, lookup_const_id,
          // The `self_type_const_id` should be the type of `base_id` even if
          // it's a constrained facet.
          //
          // TODO: This can be replaced with `lookup_const_id` once we stop
          // having to look through the constrained facet at its type for the
          // scope.
          base_type_id.AsConstantId(), /*extended_scope=*/false,
          &lookup_scopes)) {
    auto member_id = LookupMemberNameInScope(
        context, loc_id, base_id, name_id, lookup_const_id, lookup_scopes,
        /*lookup_in_type_of_base=*/true, required, /*rewrite_target=*/false);

    // Perform instance binding if we found an instance member.
    member_id = PerformInstanceBinding(context, loc_id, base_id, member_id);

    return member_id;
  }

  // The base type is not a name scope. Try some fallback options.
  if (auto struct_type = context.insts().TryGetAs<SemIR::StructType>(
          context.types().GetTypeInstId(base_type_id))) {
    // TODO: Do we need to optimize this with a lookup table for O(1)?
    for (auto [i, field] : llvm::enumerate(
             context.struct_type_fields().Get(struct_type->fields_id))) {
      if (name_id == field.name_id) {
        // TODO: Model this as producing a lookup result, and do instance
        // binding separately. Perhaps a struct type should be a name scope.
        return GetOrAddInst<SemIR::StructAccess>(
            context, loc_id,
            {.type_id =
                 context.types().GetTypeIdForTypeInstId(field.type_inst_id),
             .struct_id = base_id,
             .index = SemIR::ElementIndex(i)});
      }
    }
    if (required) {
      CARBON_DIAGNOSTIC(QualifiedExprNameNotFound, Error,
                        "type {0} does not have a member `{1}`", TypeOfInstId,
                        SemIR::NameId);
      context.emitter().Emit(loc_id, QualifiedExprNameNotFound, base_id,
                             name_id);
      return SemIR::ErrorInst::InstId;
    } else {
      return SemIR::InstId::None;
    }
  }

  if (base_type_id != SemIR::ErrorInst::TypeId) {
    CARBON_DIAGNOSTIC(QualifiedExprUnsupported, Error,
                      "type {0} does not support qualified expressions",
                      TypeOfInstId);
    context.emitter().Emit(loc_id, QualifiedExprUnsupported, base_id);
  }
  return SemIR::ErrorInst::InstId;
}

auto PerformAction(Context& context, SemIR::LocId loc_id,
                   SemIR::AccessMemberAction action) -> SemIR::InstId {
  return PerformActionHelper(context, loc_id, action.base_id, action.name_id,
                             /*required=*/true);
}

auto PerformAction(Context& context, SemIR::LocId loc_id,
                   SemIR::AccessOptionalMemberAction action) -> SemIR::InstId {
  return PerformActionHelper(context, loc_id, action.base_id, action.name_id,
                             /*required=*/false);
}

// Logic shared by GetAssociatedValue() and PerformCompoundMemberAccess().
static auto GetAssociatedValueImpl(Context& context, SemIR::LocId loc_id,
                                   SemIR::InstId base_id,
                                   const SemIR::AssociatedEntity& assoc_entity,
                                   SemIR::SpecificInterface specific_interface)
    -> SemIR::InstId {
  // Convert to the interface type of the associated member, to get a facet
  // value.
  auto interface_type_id = GetInterfaceType(
      context, specific_interface.interface_id, specific_interface.specific_id);
  auto self_facet_inst_id = SemIR::InstId::None;
  {
    auto label_member = [&](DiagnosticBuilder& builder) {
      CARBON_DIAGNOSTIC_LABEL(
          AccessingMemberOfImpl,
          "in order to access the member of its impl of {0}", SemIR::TypeId);
      auto name_loc_id =
          GetMemberNameLabelLoc(context, builder, loc_id, base_id);
      if (name_loc_id.has_value()) {
        builder.Attach(name_loc_id, AccessingMemberOfImpl, interface_type_id);
      }
    };
    DiagnosticContextScope member_scope(&context.emitter(), label_member);
    self_facet_inst_id =
        ConvertToValueOfType(context, loc_id, base_id, interface_type_id);
  }
  if (self_facet_inst_id == SemIR::ErrorInst::InstId) {
    return SemIR::ErrorInst::InstId;
  }

  auto self_facet_const_id = context.constant_values().Get(self_facet_inst_id);

  // TODO: We should be able to lookup constant associated values from runtime
  // facet values by using their FacetType only, but we assume constant values
  // for impl lookup at the moment.
  if (!self_facet_const_id.is_constant()) {
    context.TODO(loc_id, "associated value lookup on runtime facet value");
    return SemIR::ErrorInst::InstId;
  }

  // TODO: If `ConvertToValueOfType` returned a `FacetValue`, we already got a
  // witness for this interface there. We don't need to do both a
  // ConvertToValueOfType and LookupImplWitness, that is redundant. Since we
  // want to do LookupImplWitness unconditionally (eg. if `base_id` has exactly
  // the right FacetType already), can we drop the ConvertToValueOfType step?
  auto lookup_result = LookupImplWitness(
      context, loc_id, self_facet_const_id,
      EvalOrAddInst(
          context, loc_id,
          FacetTypeFromInterface(context, specific_interface.interface_id,
                                 specific_interface.specific_id)));
  CARBON_CHECK(lookup_result.has_value());
  auto witness_id =
      GetWitnessFromSingleImplLookupResult(context, lookup_result);

  const auto& interface =
      context.interfaces().Get(specific_interface.interface_id);

  auto interface_with_self_specific_id = MakeSpecificWithInnerSelf(
      context, loc_id, interface.generic_id, interface.generic_with_self_id,
      specific_interface.specific_id, self_facet_const_id);

  // Before we can access the element of the witness, we need to figure out
  // the type of that element. It depends on the self type and the specific
  // interface.
  auto assoc_type_id = GetTypeForSpecificAssociatedEntity(
      context, interface_with_self_specific_id, assoc_entity.decl_id);
  // Now that we have the witness, an index into it, and the type of the
  // result, return the element of the witness.
  return GetOrAddInst<SemIR::ImplWitnessAccess>(context, loc_id,
                                                {.type_id = assoc_type_id,
                                                 .witness_id = witness_id,
                                                 .index = assoc_entity.index});
}

auto GetAssociatedValue(Context& context, SemIR::LocId loc_id,
                        SemIR::InstId base_id,
                        SemIR::ConstantId assoc_entity_const_id,
                        SemIR::SpecificInterface specific_interface)
    -> SemIR::InstId {
  // TODO: This function shares a code with PerformCompoundMemberAccess(),
  // it would be nice to reduce the duplication.

  auto assoc_entity =
      context.constant_values().GetInstAs<SemIR::AssociatedEntity>(
          assoc_entity_const_id);
  auto decl_id = assoc_entity.decl_id;
  LoadImportRef(context, decl_id);

  return GetAssociatedValueImpl(context, loc_id, base_id, assoc_entity,
                                specific_interface);
}

static auto PerformCompoundMemberAccessAction(
    Context& context, SemIR::LocId loc_id, SemIR::InstId base_id,
    SemIR::InstId member_expr_id, bool diagnose = true,
    MissingImplDiagnoser missing_impl_diagnostic = nullptr) -> SemIR::InstId {
  auto base_type_id = context.insts().Get(base_id).type_id();
  auto base_type_const_id = context.types().GetConstantId(base_type_id);

  auto member_id = member_expr_id;
  auto member = context.insts().Get(member_id);

  // If the member expression names an associated entity, impl lookup is always
  // performed using the type of the base expression.
  if (auto assoc_type = context.types().TryGetAs<SemIR::AssociatedEntityType>(
          member.type_id())) {
    // Step 1: figure out the type of the associated entity from the interface.

    auto value_inst_id = context.constant_values().GetConstantInstId(member_id);
    // TODO: According to
    // https://docs.carbon-lang.dev/docs/design/expressions/member_access.html#member-resolution
    // > For a compound member access, the second operand is evaluated as a
    // > compile-time constant to determine the member being accessed. The
    // > evaluation is required to succeed [...]
    if (!value_inst_id.has_value()) {
      context.TODO(loc_id, "Non-constant associated entity value");
      return SemIR::ErrorInst::InstId;
    }
    auto assoc_entity =
        context.insts().GetAs<SemIR::AssociatedEntity>(value_inst_id);
    auto decl_id = assoc_entity.decl_id;
    LoadImportRef(context, decl_id);
    auto decl_value_id = context.constant_values().GetConstantInstId(decl_id);
    auto decl_type_id = context.insts().Get(decl_value_id).type_id();

    if (IsInstanceType(context, decl_type_id)) {
      // Step 2a: For instance methods, lookup the impl of the interface for
      // this type and get the method.
      member_id = PerformImplAccess(
          context, loc_id, base_type_const_id, *assoc_type, member_id,
          /*rewrite_target=*/false, diagnose, missing_impl_diagnostic);
      // Next we will perform instance binding.
    } else {
      // Step 2b: For non-instance methods and associated constants, we access
      // the value of the associated constant, and don't do any instance
      // binding.
      return GetAssociatedValueImpl(context, loc_id, base_id, assoc_entity,
                                    assoc_type->GetSpecificInterface());
    }
  }

  // Perform instance binding if we found an instance member.
  member_id = PerformInstanceBinding(context, loc_id, base_id, member_id);

  // If we didn't perform impl lookup or instance binding, that's an error
  // because the base expression is not used for anything.
  if (member_id == member_expr_id &&
      member.type_id() != SemIR::ErrorInst::TypeId) {
    // As a special case, an integer-valued expression can be used as a member
    // name when indexing a tuple.
    if (context.constant_values().InstIs<SemIR::TupleType>(
            base_type_const_id)) {
      return PerformTupleAccess(context, loc_id, base_id, member_expr_id);
    }

    CARBON_DIAGNOSTIC(CompoundMemberAccessDoesNotUseBase, Error,
                      "member name of type {0} in compound member access is "
                      "not an instance member or an interface member",
                      TypeOfInstId);
    context.emitter().Emit(loc_id, CompoundMemberAccessDoesNotUseBase,
                           member_id);
  }

  return member_id;
}

auto PerformCompoundMemberAccess(Context& context, SemIR::LocId loc_id,
                                 SemIR::InstId base_id,
                                 SemIR::InstId member_expr_id, bool diagnose,
                                 MissingImplDiagnoser missing_impl_diagnostic)
    -> SemIR::InstId {
  if (auto splice_inst_id = AddActionSpliceIfDependent(
          context, loc_id, SemIR::TypeInstId::None,
          SemIR::CompoundMemberAccessAction{.type_id = SemIR::InstType::TypeId,
                                            .base_id = base_id,
                                            .member_expr_id = member_expr_id});
      splice_inst_id.has_value()) {
    // TODO: CHECK-fail if diagnose is false. The caller shouldn't be asking us
    // to check whether a template-dependent compound member access is valid.
    // TODO: The action doesn't keep `missing_impl_diagnostic`, so a missing
    // impl for a template-dependent operator is diagnosed at instantiation as
    // a failed member access. Keep the diagnoser's location and labels once an
    // action can carry them.
    return splice_inst_id;
  }
  return PerformCompoundMemberAccessAction(context, loc_id, base_id,
                                           member_expr_id, diagnose,
                                           missing_impl_diagnostic);
}

auto PerformAction(Context& context, SemIR::LocId loc_id,
                   SemIR::CompoundMemberAccessAction action) -> SemIR::InstId {
  return PerformCompoundMemberAccessAction(context, loc_id, action.base_id,
                                           action.member_expr_id);
}

auto PerformTupleAccess(Context& context, SemIR::LocId loc_id,
                        SemIR::InstId tuple_inst_id,
                        SemIR::InstId index_inst_id) -> SemIR::InstId {
  tuple_inst_id = ConvertToValueOrRefExpr(context, tuple_inst_id);
  auto tuple_type_id = context.insts().Get(tuple_inst_id).type_id();

  auto tuple_type = context.types().TryGetAs<SemIR::TupleType>(tuple_type_id);
  if (!tuple_type) {
    CARBON_DIAGNOSTIC(TupleIndexOnANonTupleType, Error,
                      "type {0} does not support tuple indexing; only "
                      "tuples can be indexed that way",
                      TypeOfInstId);
    context.emitter().Emit(loc_id, TupleIndexOnANonTupleType, tuple_inst_id);
    return SemIR::ErrorInst::InstId;
  }

  auto diag_non_constant_index = [&] {
    // TODO: Decide what to do if the index is a symbolic constant.
    CARBON_DIAGNOSTIC(TupleIndexNotConstant, Error,
                      "tuple index must be a constant");
    context.emitter()
        .Build(loc_id, TupleIndexNotConstant)
        .ExtraRange(index_inst_id)
        .Emit();
    return SemIR::ErrorInst::InstId;
  };
  // Diagnose a non-constant index prior to conversion to IntLiteral, because
  // the conversion will fail if the index is not constant.
  if (!context.constant_values().Get(index_inst_id).is_concrete()) {
    return diag_non_constant_index();
  }

  SemIR::TypeId element_type_id = SemIR::ErrorInst::TypeId;
  index_inst_id = ConvertToValueOfType(
      context, SemIR::LocId(index_inst_id), index_inst_id,
      GetSingletonType(context, SemIR::IntLiteralType::TypeInstId));
  auto index_const_id = context.constant_values().Get(index_inst_id);
  if (index_const_id == SemIR::ErrorInst::ConstantId) {
    return SemIR::ErrorInst::InstId;
  } else if (!index_const_id.is_concrete()) {
    return diag_non_constant_index();
  }

  auto index_literal =
      context.constant_values().GetInstAs<SemIR::IntValue>(index_const_id);
  auto type_block = context.inst_blocks().Get(tuple_type->type_elements_id);
  std::optional<llvm::APInt> index_val = ValidateTupleIndex(
      context, loc_id, tuple_inst_id, index_literal, type_block.size());
  if (!index_val) {
    return SemIR::ErrorInst::InstId;
  }

  // TODO: Handle the case when `index_val->getZExtValue()` has too many bits.
  element_type_id = context.types().GetTypeIdForTypeInstId(
      type_block[index_val->getZExtValue()]);
  auto tuple_index = SemIR::ElementIndex(index_val->getZExtValue());

  return GetOrAddInst<SemIR::TupleAccess>(context, loc_id,
                                          {.type_id = element_type_id,
                                           .tuple_id = tuple_inst_id,
                                           .index = tuple_index});
}

}  // namespace Carbon::Check
