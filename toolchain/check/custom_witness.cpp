// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/custom_witness.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/Support/SaveAndRestore.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/call.h"
#include "toolchain/check/class.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/eval.h"
#include "toolchain/check/facet_type.h"
#include "toolchain/check/function.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/impl.h"
#include "toolchain/check/impl_lookup.h"
#include "toolchain/check/import_ref.h"
#include "toolchain/check/inst.h"
#include "toolchain/check/interface.h"
#include "toolchain/check/member_access.h"
#include "toolchain/check/name_lookup.h"
#include "toolchain/check/operator.h"
#include "toolchain/check/return.h"
#include "toolchain/check/type.h"
#include "toolchain/check/type_completion.h"
#include "toolchain/diagnostics/format_providers.h"
#include "toolchain/sem_ir/associated_constant.h"
#include "toolchain/sem_ir/builtin_function_kind.h"
#include "toolchain/sem_ir/constant.h"
#include "toolchain/sem_ir/function.h"
#include "toolchain/sem_ir/generic.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/type_info.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

// Make the CanonicalKey for a generated function `op_name_id` in the interface
// `core_specific_interface`.
static auto MakeGeneratedFunctionKey(
    Context& context, SemIR::SpecificInterface core_specific_interface,
    SemIR::TypeId self_type_id, SemIR::NameId op_name_id)
    -> SemIR::GeneratedFunction::CanonicalKey {
  // TODO: We'd like to build an Interface-with-Self specific here for the key,
  // via MakeSpecificWithInnerSelf. But we are unable to make a facet value for
  // Self with GetConstantFacetValueForTypeAndInterface() as we have no witness
  // for the interface, because we don't have a CustomWitness instruction yet.
  // To do so, we need to move the witness table out of the CustomWitness
  // instruction, so that we can reorder things. Then we can make the
  // CustomWitness inst first, and mutate the table as we build up the entries
  // for it. For now, we use the InterfaceId and Interface-without-Self
  // specific, and store the self TypeId separately instead.
  auto specific_interface_id =
      context.specific_interfaces().Add(core_specific_interface);

  return SemIR::GeneratedFunction::CanonicalKey{specific_interface_id,
                                                self_type_id, op_name_id};
}
// Attempts to return the canonical Function for a generated function.
//
// On success, returns the Decl and Function IDs of the canonical Function.
// Otherwise, it returns None for those IDs.
static auto TryGetGeneratedFunction(Context& context,
                                    SemIR::GeneratedFunction::CanonicalKey key)
    -> std::pair<SemIR::InstId, SemIR::FunctionId> {
  if (auto generated_id = context.generated_functions().Lookup(key);
      generated_id.has_value()) {
    const auto& generated = context.generated_functions().Get(generated_id);
    return {generated.decl_id, generated.function_id};
  }
  return {SemIR::InstId::None, SemIR::FunctionId::None};
}

static auto MakeCoreSpecificInterface(
    Context& context, SemIR::LocId loc_id, SemIR::InterfaceId interface_id,
    SemIR::GenericId interface_generic_id,
    llvm::ArrayRef<SemIR::TypeId> param_types_without_self)
    -> SemIR::SpecificInterface {
  llvm::SmallVector<SemIR::InstId> params_without_self(
      llvm::map_range(param_types_without_self, [&](SemIR::TypeId type_id) {
        return context.types().GetTypeInstId(type_id);
      }));
  CARBON_CHECK(!params_without_self.empty() ==
               interface_generic_id.has_value());
  auto specific_id = SemIR::SpecificId::None;
  if (!params_without_self.empty()) {
    specific_id = MakeSpecific(context, loc_id, interface_generic_id,
                               params_without_self);
  }
  return {interface_id, specific_id};
}

// Returns a manufactured operator function.
auto MakeBuiltinOperatorFunction(Context& context, SemIR::LocId loc_id,
                                 llvm::ArrayRef<SemIR::TypeId> param_types,
                                 SemIR::TypeId return_type_id,
                                 CoreIdentifier op_name,
                                 SemIR::BuiltinFunctionKind builtin_kind,
                                 SemIR::InterfaceId interface_id)
    -> SemIR::InstId {
  CARBON_CHECK(!param_types.empty());
  auto self_type_id = param_types.consume_front();
  auto name_id = context.core_identifiers().AddNameId(op_name);
  const auto& interface = context.interfaces().Get(interface_id);
  auto specific_interface = MakeCoreSpecificInterface(
      context, loc_id, interface_id, interface.generic_id, param_types);
  auto canonical_key = MakeGeneratedFunctionKey(context, specific_interface,
                                                self_type_id, name_id);
  auto [decl_id, function_id] = TryGetGeneratedFunction(context, canonical_key);
  if (!decl_id.has_value()) {
    llvm::SmallVector<ParamPatternKind> param_kinds(param_types.size(),
                                                    ParamPatternKind::Value);
    std::tie(decl_id, function_id) = MakeGeneratedFunctionDecl(
        context, SemIR::LocId::None,
        {.parent_scope_id = interface.scope_with_self_id,
         .name_id = name_id,
         .self_type_id = self_type_id,
         .self_kind = ParamPatternKind::Value,
         .param_type_ids = param_types,
         .param_kinds = param_kinds,
         .return_form = return_type_id == SemIR::TypeId::None
                            ? Context::FormExpr::None
                            : ReturnExprAsForm(context, SemIR::LocId::None,
                                               context.types().GetTypeInstId(
                                                   return_type_id))});
    auto& function = context.functions().Get(function_id);
    function.SetGenerated(context.generated_functions().Add(
        {.canonical_key = canonical_key,
         .function_id = function_id,
         .decl_id = decl_id,
         .builtin_function_kind = builtin_kind}));
  }

  return decl_id;
}

// Returns a FacetType that contains only the query interface.
static auto GetFacetTypeForQuerySpecificInterface(
    Context& context, SemIR::LocId loc_id,
    SemIR::SpecificInterface query_specific_interface) -> SemIR::ConstantId {
  // The Self facet will have type FacetType, for the query interface.
  auto const_id = EvalOrAddInst<SemIR::FacetType>(
      context, loc_id,
      FacetTypeFromInterface(context, query_specific_interface.interface_id,
                             query_specific_interface.specific_id));
  return const_id;
}

// The format for `Destroy.Op`.
enum class DestroyFormat {
  NoDestroy,
  Trivial,
  NonTrivial,
};

namespace {
// RAII wrapper around a block for lookup-related instructions, so that we can
// look up destruction interfaces to determine a type's destroy format.
// The block is popped and discarded when the wrapper is destroyed.
//
// Automatically looks up `Core.SubobjectDestroy` and `Core.Destroy` upon
// construction, since they're always required. Looking up `Core.TrivialDestroy`
// is deferred until necessary.
class DestroyFormatWitnessContext {
 public:
  DestroyFormatWitnessContext(DestroyFormatWitnessContext&& other)
      : context_(std::exchange(other.context_, nullptr)),
        subobject_destroy_interface_(
            std::exchange(other.subobject_destroy_interface_,
                          SemIR::SpecificInterface::None)),
        destroy_interface_(std::exchange(other.destroy_interface_,
                                         SemIR::SpecificInterface::None)) {}

  DestroyFormatWitnessContext(const DestroyFormatWitnessContext&) = delete;
  auto operator=(DestroyFormatWitnessContext&&) -> void = delete;
  auto operator=(const DestroyFormatWitnessContext&) -> void = delete;

  // Starts the block and returns a context wrapper if the facets for
  // `SubobjectDestroy` and `Destroy` can be found.
  //
  // Returns `std::nullopt` if `SubobjectDestroy` or `Destroy` can't be found.
  static auto PrepareForLookup(Context& context, SemIR::LocId loc_id)
      -> std::optional<DestroyFormatWitnessContext> {
    auto subobject_destroy_interface_id =
        GetCoreInterfaceId(context, loc_id, CoreIdentifier::SubobjectDestroy);
    if (!subobject_destroy_interface_id.has_value()) {
      return std::nullopt;
    }

    auto destroy_interface_id =
        GetCoreInterfaceId(context, loc_id, CoreIdentifier::DestroyImpl);
    if (!destroy_interface_id.has_value()) {
      return std::nullopt;
    }

    return DestroyFormatWitnessContext(context, subobject_destroy_interface_id,
                                       destroy_interface_id);
  }

  // Cleans up the block that was created during construction.
  ~DestroyFormatWitnessContext() {
    if (context_) {
      DiscardGenericDecl(*context_);
      context_->inst_block_stack().PopAndDiscard();
    }
  }

  // Determines the destroy format for `type_inst_id`.
  //
  // Returns:
  //   -   `std::nullopt`, if a toolchain error occurs (e.g. failed to look up
  //       `Core.SubobjectDestroy`, `Core.Destroy`, or `Core.Destroy.Op`);
  //   -   `DestroyFormat::NoDestroy`, if `Core.SubobjectDestroy.Op` doesn't
  //       exist;
  //   -   `DestroyFormat::Trivial`, if `Core.SubobjectDestroy.Op` and
  //       `Core.Destroy.Op` are both no-ops;
  //   -   `DestroyFormat::NonTrivial`, otherwise;
  auto GetDestroyFormatForOneType(Context& context, SemIR::LocId loc_id,
                                  SemIR::TypeInstId type_inst_id)
      -> std::optional<DestroyFormat> {
    const auto op_name_id =
        context.core_identifiers().AddNameId(CoreIdentifier::Op);

    auto subobject_destroy_op_fn_id =
        GetAssociatedFunction(context, loc_id, type_inst_id,
                              subobject_destroy_interface_, op_name_id);
    if (subobject_destroy_op_fn_id == std::nullopt) {
      return std::nullopt;
    }

    // `SubobjectDestroy.Op`'s definition is provided by the toolchain. Being
    // unable to find `SubobjectDestroy.Op` signals that the object can't be
    // destroyed.
    if (*subobject_destroy_op_fn_id == SemIR::FunctionId::None) {
      return DestroyFormat::NoDestroy;
    }

    const auto& subobject_destroy_op_fn =
        context.functions().Get(*subobject_destroy_op_fn_id);
    if (auto builtin_kind =
            subobject_destroy_op_fn.GetBuiltinFunctionKind(context.sem_ir());
        builtin_kind == SemIR::BuiltinFunctionKind::None) {
      return DestroyFormat::NonTrivial;
    }

    auto destroy_op_fn_id = GetAssociatedFunction(
        context, loc_id, type_inst_id, destroy_interface_, op_name_id);
    if (destroy_op_fn_id == std::nullopt) {
      // The toolchain diagnoses a missing `Core.Destroy` elsewhere.
      return std::nullopt;
    }

    if (*destroy_op_fn_id == SemIR::FunctionId::None) {
      CARBON_DIAGNOSTIC(MissingImplForCoreDestroyOp, Error,
                        "`{}` declares a custom implementation for "
                        "`Core.Destroy`, but doesn't define `Core.Destroy.Op`",
                        SemIR::TypeInstId);
      context.emitter().Emit(loc_id, MissingImplForCoreDestroyOp, type_inst_id);
      return std::nullopt;
    }
    const auto& destroy_op_fn = context.functions().Get(*destroy_op_fn_id);
    auto builtin_kind = destroy_op_fn.GetBuiltinFunctionKind(context.sem_ir());
    return builtin_kind == SemIR::BuiltinFunctionKind::NoOp
               ? DestroyFormat::Trivial
               : DestroyFormat::NonTrivial;
  }

 private:
  Context* context_;
  SemIR::SpecificInterface subobject_destroy_interface_;
  SemIR::SpecificInterface destroy_interface_;

  // Private non-static data members prevent us from treating this type as an
  // aggregate.
  DestroyFormatWitnessContext(Context& context,
                              SemIR::InterfaceId subobject_destroy_interface_id,
                              SemIR::InterfaceId destroy_interface_id)
      : context_(&context),
        subobject_destroy_interface_{
            .interface_id = subobject_destroy_interface_id,
            .specific_id = SemIR::SpecificId::None},
        destroy_interface_{.interface_id = destroy_interface_id,
                           .specific_id = SemIR::SpecificId::None} {
    context.inst_block_stack().Push();
    StartGenericDecl(context);
  }
};
}  // namespace

// Determines the destroy format for an array type.
//
// Returns:
//   -   `DestroyFormat::Trivial` for empty arrays;
//   -   The array's element type for non-empty arrays;
//   -   `std::nullopt`, if a toolchain error occurs (e.g. failed to look up
//       `Core.SubobjectDestroy`);
static auto GetArrayDestroyFormat(Context& context, SemIR::LocId loc_id,
                                  SemIR::ArrayType array_type,
                                  DestroyFormatWitnessContext& witness_context)
    -> std::optional<DestroyFormat> {
  // A zero element array is always trivially destructible.
  if (auto int_bound = context.sem_ir().GetZExtIntValue(array_type.bound_id);
      !int_bound || *int_bound == 0) {
    return DestroyFormat::Trivial;
  }

  // Verify the element can be destroyed.
  return witness_context.GetDestroyFormatForOneType(
      context, loc_id, array_type.element_type_inst_id);
}

// Determines the destroy format for a struct type.
//
// Returns:
//   -   `std::nullopt`, if a toolchain error occurs (e.g. failed to look up
//       `Core.SubobjectDestroy`);
//   -   Otherwise, `DestroyFormat::NoDestroy`, if any subobject's destroy
//       format is `DestroyFormat::NoDestroy`;
//   -   Otherwise, `DestroyFormat::NonTrivial`, if any subobject's destroy
//       format is `DestroyFormat::NonTrivial`;
//   -   Otherwise, `DestroyFormat::Trivial`.
static auto GetStructDestroyFormat(
    Context& context, SemIR::LocId loc_id,
    llvm::ArrayRef<SemIR::StructTypeField> fields,
    DestroyFormatWitnessContext& witness_context)
    -> std::optional<DestroyFormat> {
  auto result = DestroyFormat::Trivial;
  for (const auto& subobject : fields) {
    auto destroy_format = witness_context.GetDestroyFormatForOneType(
        context, loc_id, subobject.type_inst_id);
    if (!destroy_format) {
      return std::nullopt;
    }

    if (*destroy_format == DestroyFormat::NoDestroy) {
      return DestroyFormat::NoDestroy;
    }

    result = std::max(result, *destroy_format);
  }

  return result;
}

// Determines the destroy format for a tuple type.
//
// Returns:
//   -   `std::nullopt`, if a toolchain error occurs (e.g. failed to look up
//       `Core.SubobjectDestroy`);
//   -   Otherwise, `DestroyFormat::NoDestroy`, if any subobject's destroy
//       format is `DestroyFormat::NoDestroy`;
//   -   Otherwise, `DestroyFormat::NonTrivial`, if any subobject's destroy
//       format is `DestroyFormat::NonTrivial`;
//   -   Otherwise, `DestroyFormat::Trivial`.
static auto GetTupleDestroyFormat(Context& context, SemIR::LocId loc_id,
                                  SemIR::TypeInstId type_id,
                                  DestroyFormatWitnessContext& witness_context)
    -> std::optional<DestroyFormat> {
  auto tuple_type = context.insts().GetAs<SemIR::TupleType>(type_id);
  auto block = context.inst_blocks().Get(tuple_type.type_elements_id);
  if (block.empty()) {
    return DestroyFormat::Trivial;
  }

  auto result = DestroyFormat::Trivial;
  for (const auto& element_id : block) {
    auto destroy_format = witness_context.GetDestroyFormatForOneType(
        context, loc_id, context.types().GetAsTypeInstId(element_id));
    if (!destroy_format) {
      return std::nullopt;
    }

    if (*destroy_format == DestroyFormat::NoDestroy) {
      return DestroyFormat::NoDestroy;
    }

    result = std::max(result, *destroy_format);
  }

  return result;
}

// Determines the destroy format for a class type.
//
// Returns:
//   -   `std::nullopt`, if a toolchain error occurs (e.g. failed to look up
//       `Core.SubobjectDestroy`);
//   -   Otherwise, `DestroyFormat::NoDestroy`, in the following cases:
//       -   The class is abstract and non-partial; or
//       -   the class is a C++ type; or
//       -   any of the class's subobjects cannot be destroyed;
//   -   Otherwise, `DestroyFormat::Trivial`, if the class type's
//       `Core.Destroy.Op` is a no-op, and all of the class's subobjects have
//       trivial  destruction;
//   -   Otherwise, `DestroyFormat::NonTrivial`.
static auto GetClassDestroyFormat(Context& context, SemIR::LocId loc_id,
                                  SemIR::ClassType class_type,
                                  const SemIR::CompleteTypeInfo& complete_info,
                                  DestroyFormatWitnessContext& witness_context,
                                  bool is_partial)
    -> std::optional<DestroyFormat> {
  // Abstract classes can't be destroyed.
  if (!is_partial && complete_info.IsAbstract()) {
    return DestroyFormat::NoDestroy;
  }

  auto class_info = context.classes().Get(class_type.class_id);

  // `LookupCppImpl` handles C++ types.
  if (context.name_scopes().Get(class_info.scope_id).is_cpp_scope()) {
    return DestroyFormat::NoDestroy;
  }

  auto adapted_type_id =
      class_info.GetAdaptedType(context.sem_ir(), class_type.specific_id);
  if (adapted_type_id.has_value()) {
    if (auto array_type =
            context.types().TryGetAs<SemIR::ArrayType>(adapted_type_id)) {
      return GetArrayDestroyFormat(context, loc_id, *array_type,
                                   witness_context);
    }
    return witness_context.GetDestroyFormatForOneType(
        context, loc_id, context.types().GetTypeInstId(adapted_type_id));
  }

  auto object_repr_id =
      class_info.GetObjectRepr(context.sem_ir(), class_type.specific_id);

  auto destroy_format = witness_context.GetDestroyFormatForOneType(
      context, loc_id, context.types().GetTypeInstId(object_repr_id));
  if (destroy_format == DestroyFormat::NoDestroy) {
    return DestroyFormat::NoDestroy;
  }

  destroy_format = GetStructDestroyFormat(
      context, loc_id,
      class_info.GetStructTypeFields(context.sem_ir(), class_type.specific_id),
      witness_context);
  return destroy_format;
}

// Attempts to determine the type's destroy format using its kind.
// Returns `std::nullopt` if lookup is required.
static auto TryGetDestroyFormatFromKind(SemIR::InstKind type)
    -> std::optional<DestroyFormat> {
  switch (type) {
    // Built-in types have trivial destruction.
    case SemIR::BoolType::Kind:
    case SemIR::BoundMethodType::Kind:
    case SemIR::CharLiteralType::Kind:
    case SemIR::CppFunctionPointerType::Kind:
    case SemIR::CppOverloadSetType::Kind:
    case SemIR::CppTemplateNameType::Kind:
    case SemIR::FacetType::Kind:
    case SemIR::FloatLiteralType::Kind:
    case SemIR::FloatType::Kind:
    case SemIR::FormType::Kind:
    case SemIR::FunctionType::Kind:
    case SemIR::IntLiteralType::Kind:
    case SemIR::IntType::Kind:
    case SemIR::PointerType::Kind:
    case SemIR::SpecificConstant::Kind:
      return DestroyFormat::Trivial;

    // Types that don't have values don't have destruction
    case SemIR::AssociatedEntityType::Kind:
    case SemIR::FunctionTypeWithSelfType::Kind:
    case SemIR::GenericInterfaceType::Kind:
    case SemIR::GenericNamedConstraintType::Kind:
    case SemIR::NamespaceType::Kind:
    case SemIR::ParameterizedClassType::Kind:
    case SemIR::TupleAccess::Kind:
    case SemIR::UnboundElementType::Kind:
      return DestroyFormat::NoDestroy;

    // A dependent type constructor calls that cannot be resolved under the
    // generic context.
    case SemIR::Call::Kind:
      return DestroyFormat::NoDestroy;
    // Symbolic facets of type `type`. Such symbolic values can't be
    // destroyed.
    case SemIR::ImplWitnessAccess::Kind:
    case SemIR::SymbolicBinding::Kind:
      return DestroyFormat::NoDestroy;

    // We can't work it out from the kind alone.
    default:
      return std::nullopt;
  }
}

// Determines the destroy format for `Self`.
//
// Types that return `DestroyFormat::Trivial` have trivial destruction, should
// have a no-op for `Core.SubobjectDestroy.Op`, and must implement
// `Core.TrivialDestroy`. Types that return `DestroyFormat::NonTrivial` can't
// implement `TrivialDestroy`, and their `SubobjectDestroy.Op` might require
// some non-trivial work. Types that return `DestroyFormat::NoDestroy` must not
// implement `SubobjectDestroy`.
//
// This function returns `std::nullopt` if a toolchain error occurred (e.g.
// failed to look up `Core.SubobjectDestroy`).
//
// Note that this algorithm is recursive because we haven't found a clean and
// simple way to make it iterative. The algorithm determines a type's destroy
// format by looking up the definitions for its subobjects, and deriving the
// answer from those. Best-case lookup for a non-trivial type happens when all
// of its subobjects' types to have already generated witnesses for
// `Core.SubobjectDestroy` and `Core.Destroy`, as this is constant lookup.
// Worst-case lookup for a non-trivial type happens when none of its subobjects'
// types have generated witnesses, as this could end up with a substantial
// amount of recursion.
static auto GetDestroyFormat(Context& context, SemIR::LocId loc_id,
                             SemIR::ConstantId query_self_const_id)
    -> std::optional<DestroyFormat> {
  auto inst_id = context.constant_values().GetInstId(
      GetCanonicalFacet(context, query_self_const_id));

  auto inst = context.insts().Get(inst_id);
  if (context.types().IsConstrainedFacetType(inst.type_id())) {
    // The value's type is a symbolic constrained facet. We don't provide a
    // custom witness for constrained facets. The witness must be found in the
    // constraints by impl lookup.
    CARBON_CHECK(query_self_const_id.is_symbolic());
    return DestroyFormat::NoDestroy;
  }

  if (auto early_exit = TryGetDestroyFormatFromKind(inst.kind())) {
    return early_exit;
  }

  // Incomplete types cannot be destroyed because we don't know anything about
  // them.
  auto type_id = context.types().GetTypeIdForTypeInstId(inst_id);
  if (!TryToCompleteType(context, type_id, loc_id)) {
    return DestroyFormat::NoDestroy;
  }

  auto witness_prep =
      DestroyFormatWitnessContext::PrepareForLookup(context, loc_id);
  if (!witness_prep) {
    return std::nullopt;
  }

  CARBON_KIND_SWITCH(inst) {
    case CARBON_KIND(SemIR::ArrayType array_type): {
      return GetArrayDestroyFormat(context, loc_id, array_type, *witness_prep);
    }
    case CARBON_KIND(SemIR::ClassType class_type): {
      return GetClassDestroyFormat(context, loc_id, class_type,
                                   context.types().GetCompleteTypeInfo(type_id),
                                   *witness_prep,
                                   /*is_partial=*/false);
    }
    case CARBON_KIND(SemIR::ConstType const_type): {
      return witness_prep->GetDestroyFormatForOneType(context, loc_id,
                                                      const_type.inner_id);
    }
    case CARBON_KIND(SemIR::MaybeUnformedType maybe_unformed_type): {
      return witness_prep->GetDestroyFormatForOneType(
          context, loc_id, maybe_unformed_type.inner_id);
    }
    case CARBON_KIND(SemIR::PartialType partial_type): {
      // In contrast with something like `const`, need to treat the inner
      // class differently based on the `partial` modifier.
      auto class_type =
          context.insts().GetAs<SemIR::ClassType>(partial_type.inner_id);
      return GetClassDestroyFormat(context, loc_id, class_type,
                                   context.types().GetCompleteTypeInfo(type_id),
                                   *witness_prep,
                                   /*is_partial=*/true);
    }
    case CARBON_KIND(SemIR::StructType struct_type): {
      return GetStructDestroyFormat(
          context, loc_id,
          context.struct_type_fields().Get(struct_type.fields_id),
          *witness_prep);
    }
    case SemIR::TupleType::Kind: {
      return GetTupleDestroyFormat(context, loc_id,
                                   context.types().GetAsTypeInstId(inst_id),
                                   *witness_prep);
    }
    default: {
      CARBON_FATAL("Unexpected type for `GetDestroyFormat`: {}", inst.kind());
    }
  }
}

// Calls `self.<field>.(Destroy.SelfDestruct)` for a field in a `StructType`.
static auto DestroyStructFields(
    Context& context, SemIR::LocId loc_id, SemIR::InstId callee_self_param_id,
    llvm::ArrayRef<SemIR::StructTypeField> struct_fields) -> void {
  for (auto i = static_cast<std::int64_t>(struct_fields.size()) - 1; i >= 0;
       --i) {
    auto member_id = PerformMemberAccess(context, loc_id, callee_self_param_id,
                                         struct_fields[i].name_id);
    auto self_destruct_call = BuildSelfDestructCall(context, member_id);
    if (self_destruct_call.has_value()) {
      DiscardExpr(context, self_destruct_call);
    }
  }
}

// Returns the body for `SubobjectDestroy.Op`.
//
// TODO: This is a placeholder still not actually destroying things, intended to
// maintain mostly-consistent behavior with current logic while working. That
// also means using `self`.
static auto MakeSubobjectDestroyOpBody(Context& context, SemIR::LocId loc_id,
                                       SemIR::InstId callee_self_param_id,
                                       SemIR::TypeId self_type_id) -> void {
  while (self_type_id.has_value()) {
    auto inst = context.types().GetAsInst(self_type_id);
    CARBON_KIND_SWITCH(inst) {
      case CARBON_KIND(SemIR::ArrayType array_type): {
        auto size = context.ints()
                        .Get(context.insts()
                                 .GetAs<SemIR::IntValue>(array_type.bound_id)
                                 .int_id)
                        .getSExtValue();
        auto index_type_id =
            GetSingletonType(context, SemIR::IntLiteralType::TypeInstId);

        // TODO: Significantly reduce how much SemIR we output by replacing O(N)
        // calls to `Destroy.SelfDestruct` loop over the array that calls the
        // method in its body.
        //
        // Add an `impl` for `Core.Destroy` on `Core.Array` containing a loop,
        // and make primitive array destruction a no-op.
        while (--size >= 0) {
          auto int_id = context.ints().Add(size);
          auto index_id = AddInst(
              context, loc_id,
              SemIR::IntValue{.type_id = index_type_id, .int_id = int_id});
          auto element_id = AddInst<SemIR::ArrayIndex>(
              context, loc_id,
              {.type_id = context.types().GetTypeIdForTypeInstId(
                   array_type.element_type_inst_id),
               .array_id = callee_self_param_id,
               .index_id = index_id});
          BuildSelfDestructCall(context, element_id);
        }
        return;
      }
      case CARBON_KIND(SemIR::ClassType class_type): {
        // An adapter for a primitive array type, such as `Core.Array`, is
        // destroyed by destroying its elements in place.
        // TODO: Handle destruction of adapters generally by destroying the
        // adapted type.
        const auto& class_info = context.classes().Get(class_type.class_id);
        if (auto adapted_type_id = class_info.GetAdaptedType(
                context.sem_ir(), class_type.specific_id);
            adapted_type_id.has_value() &&
            context.types().Is<SemIR::ArrayType>(adapted_type_id)) {
          self_type_id = adapted_type_id;
          break;
        }
        auto access_context =
            llvm::SaveAndRestore(context.access_context(),
                                 SemIR::NameScopeId::AllowHighestAccessLevel);

        DestroyStructFields(
            context, loc_id, callee_self_param_id,
            class_info
                .GetStructTypeFields(context.sem_ir(), class_type.specific_id)
                .drop_while([](SemIR::StructTypeField struct_field) {
                  // The vptr and a choice's discriminant aren't named members,
                  // and are trivially destructible.
                  return struct_field.name_id == SemIR::NameId::Vptr ||
                         struct_field.name_id ==
                             SemIR::NameId::ChoiceDiscriminant;
                }));
        return;
      }
      case CARBON_KIND(SemIR::ConstType const_type): {
        self_type_id =
            context.types().GetTypeIdForTypeInstId(const_type.inner_id);
        break;
      }
      case CARBON_KIND(SemIR::MaybeUnformedType maybe_unformed_type): {
        // TODO: implement destruction for `Core.MaybeUnformed(T)`.
        (void)maybe_unformed_type;
        return;
      }
      case CARBON_KIND(SemIR::PartialType partial_type): {
        // TODO: implement destruction for partial types.
        (void)partial_type;
        return;
      }
      case CARBON_KIND(SemIR::StructType struct_type): {
        DestroyStructFields(
            context, loc_id, callee_self_param_id,
            context.struct_type_fields().Get(struct_type.fields_id));
        return;
      }
      case CARBON_KIND(SemIR::TupleType tuple_type): {
        auto tuple_elements =
            context.inst_blocks().Get(tuple_type.type_elements_id);
        CARBON_CHECK(!tuple_elements.empty(),
                     "empty tuples should be trivially destructible");

        for (auto i = static_cast<std::int64_t>(tuple_elements.size()) - 1;
             i >= 0; --i) {
          auto int_id = context.ints().Add(i);
          BuildSelfDestructCall(
              context,
              PerformTupleAccess(
                  context, loc_id, callee_self_param_id,
                  AddInst(context, loc_id,
                          SemIR::IntValue{
                              .type_id = GetSingletonType(
                                  context, SemIR::IntLiteralType::TypeInstId),
                              .int_id = int_id})));
        }
        return;
      }
      default: {
        CARBON_FATAL("Unexpected type for MakeSubobjectDestroyOpBody: {0}",
                     inst);
      }
    }
  }
}

static auto MakeSubobjectDestroyOpFunction(
    Context& context, SemIR::LocId loc_id, SemIR::TypeId self_type_id,
    SemIR::InterfaceId interface_id, DestroyFormat format) -> SemIR::InstId {
  auto name_id = context.core_identifiers().AddNameId(CoreIdentifier::Op);
  const auto& interface = context.interfaces().Get(interface_id);
  auto specific_interface = MakeCoreSpecificInterface(
      context, loc_id, interface_id, interface.generic_id, {});
  auto canonical_key = MakeGeneratedFunctionKey(context, specific_interface,
                                                self_type_id, name_id);

  auto [decl_id, function_id] = TryGetGeneratedFunction(context, canonical_key);
  if (!decl_id.has_value()) {
    std::tie(decl_id, function_id) = MakeGeneratedFunctionDecl(
        context, loc_id,
        {.parent_scope_id = interface.scope_with_self_id,
         .name_id = name_id,
         .self_type_id = self_type_id,
         .self_kind = ParamPatternKind::Ref});

    auto& function = context.functions().Get(function_id);

    auto builtin_kind = SemIR::BuiltinFunctionKind::None;
    switch (format) {
      case DestroyFormat::Trivial:
        builtin_kind = SemIR::BuiltinFunctionKind::NoOp;
        break;
      case DestroyFormat::NonTrivial: {
        // TODO: should we make a NameRef for `self`?
        auto call_params = context.inst_blocks().Get(function.call_params_id);
        CARBON_CHECK(
            call_params.size() == 1,
            "`Core.SubobjectDestroy.Op` should only have `ref self` as its "
            "parameter");
        context.inst_block_stack().Push();
        StartFunctionDefinition(context, decl_id, function_id);
        MakeSubobjectDestroyOpBody(context, loc_id, call_params[0],
                                   self_type_id);
        BuildReturnWithNoExpr(context, loc_id);
        FinishFunctionDefinition(context, function_id);
        context.inst_block_stack().Pop();
        break;
      }
      case DestroyFormat::NoDestroy:
        CARBON_FATAL("unexpected DestroyFormat::NoDestroy");
    }

    function.SetGenerated(context.generated_functions().Add(
        {.canonical_key = canonical_key,
         .function_id = function_id,
         .decl_id = decl_id,
         .builtin_function_kind = builtin_kind}));
  }
  return decl_id;
}

static auto MakeCustomWitnessConstantInst(
    Context& context, SemIR::LocId loc_id,
    SemIR::SpecificInterface query_specific_interface,
    SemIR::InstBlockId associated_entities_block_id) -> SemIR::InstId {
  // The witness is a CustomWitness of the query interface with a table that
  // contains each associated entity.
  auto const_id = EvalOrAddInst<SemIR::CustomWitness>(
      context, loc_id,
      {.type_id = GetSingletonType(context, SemIR::WitnessType::TypeInstId),
       .elements_id = associated_entities_block_id,
       .query_specific_interface_id =
           context.specific_interfaces().Add(query_specific_interface)});
  return context.constant_values().GetInstId(const_id);
}

struct TypesForSelfFacet {
  // A FacetType that contains only the query interface.
  SemIR::TypeId facet_type_for_query_specific_interface;
  // The query self as a type, which involves a conversion if it was a facet.
  SemIR::TypeId query_self_as_type_id;
};

static auto GetTypesForSelfFacet(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface) -> TypesForSelfFacet {
  // The Self facet will have type FacetType, for the query interface.
  auto facet_type_for_query_specific_interface =
      context.types().GetTypeIdForTypeConstantId(
          GetFacetTypeForQuerySpecificInterface(context, loc_id,
                                                query_specific_interface));
  // The Self facet needs to point to a type value. If it's not one already,
  // convert to type.
  auto query_self_as_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(query_self_const_id));
  return {facet_type_for_query_specific_interface, query_self_as_type_id};
}

// Build a new facet from the query self, using a CustomWitness for the query
// interface with an entry for each associated entity so far.
static auto MakeSelfFacetWithCustomWitness(
    Context& context, SemIR::LocId loc_id, TypesForSelfFacet query_types,
    SemIR::SpecificInterface query_specific_interface,
    SemIR::InstBlockId associated_entities_block_id) -> SemIR::ConstantId {
  // We are building a facet value for a single interface, so the witness block
  // is a single witness for that interface.
  auto witnesses_block_id = context.inst_blocks().Add(
      {MakeCustomWitnessConstantInst(context, loc_id, query_specific_interface,
                                     associated_entities_block_id)});

  return EvalOrAddInst<SemIR::FacetValue>(
      context, loc_id,
      {.type_id = query_types.facet_type_for_query_specific_interface,
       .type_inst_id =
           context.types().GetTypeInstId(query_types.query_self_as_type_id),
       .witnesses_block_id = witnesses_block_id});
}

auto BuildCustomWitness(Context& context, SemIR::LocId loc_id,
                        SemIR::ConstantId query_self_const_id,
                        SemIR::SpecificInterface query_specific_interface,
                        llvm::ArrayRef<SemIR::InstId> values) -> SemIR::InstId {
  const auto& interface =
      context.interfaces().Get(query_specific_interface.interface_id);
  auto assoc_entities =
      context.inst_blocks().GetOrEmpty(interface.associated_entities_id);
  if (assoc_entities.size() != values.size()) {
    context.TODO(loc_id, ("Unsupported definition of interface " +
                          context.names().GetFormatted(interface.name_id))
                             .str());
    return SemIR::ErrorInst::InstId;
  }

  auto query_types_for_self_facet = GetTypesForSelfFacet(
      context, loc_id, query_self_const_id, query_specific_interface);

  // The values that will go in the witness table.
  llvm::SmallVector<SemIR::InstId> entries;

  auto interface_with_self_specific_id = SemIR::SpecificId::None;

  enum class AssociatedEntityState {
    None,
    AssociatedConstant,
    AssociatedFunction
  };
  auto associated_entity_state = AssociatedEntityState::None;
  // Build a witness with the current contents of the witness table. Each
  // specific interface has at most two witness tables: an optional table
  // for associated constants and a table for associated functions.
  //
  // We need to separate associated constants and associated functions since
  // associated entities can't depend on other entities in their own witness
  // table. To ensure that we don't end up with n^2 witness tables, and so
  // that we don't need to loop over the associated entities more than once,
  // we require that interfaces with a custom witness specify all of their
  // associated constants before their associated functions. Interfaces with
  // custom witness tables are hardcoded in the compiler, so this
  // restriction doesn't impact whether or not a type is definable.
  auto update_interface_with_self_specific_id =
      [&](SemIR::InstId assoc_entity_id) {
        auto decl_id =
            context.constant_values().GetConstantInstId(assoc_entity_id);
        CARBON_CHECK(decl_id.has_value(), "Non-constant associated entity");
        auto decl = context.insts().Get(decl_id);
        auto new_associated_entity_state =
            decl.kind() == SemIR::AssociatedConstantDecl::Kind
                ? AssociatedEntityState::AssociatedConstant
                : AssociatedEntityState::AssociatedFunction;
        CARBON_CHECK(new_associated_entity_state >= associated_entity_state,
                     "Implementation restriction: associated constants must be "
                     "defined before associated functions");
        if (associated_entity_state < new_associated_entity_state) {
          auto self_facet = MakeSelfFacetWithCustomWitness(
              context, loc_id, query_types_for_self_facet,
              query_specific_interface, context.inst_blocks().Add(entries));
          interface_with_self_specific_id = MakeSpecificWithInnerSelf(
              context, loc_id, interface.generic_id,
              interface.generic_with_self_id,
              query_specific_interface.specific_id, self_facet);
          associated_entity_state = new_associated_entity_state;
        }
      };

  // Fill in the witness table.
  for (const auto& [assoc_entity_id, value_id] :
       llvm::zip_equal(assoc_entities, values)) {
    LoadImportRef(context, assoc_entity_id);
    update_interface_with_self_specific_id(assoc_entity_id);
    CARBON_CHECK(
        !context.specifics().HasError(interface_with_self_specific_id));
    auto decl_id =
        context.constant_values().GetInstId(SemIR::GetConstantValueInSpecific(
            context.sem_ir(), interface_with_self_specific_id,
            assoc_entity_id));
    CARBON_CHECK(decl_id.has_value(), "Non-constant associated entity");
    auto decl = context.insts().Get(decl_id);
    CARBON_KIND_SWITCH(decl) {
      case CARBON_KIND(SemIR::StructValue struct_value): {
        if (struct_value.type_id == SemIR::ErrorInst::TypeId) {
          return SemIR::ErrorInst::InstId;
        }
        // TODO: If a thunk is needed, this will build a different value each
        // time it's called, so we won't properly deduplicate repeated
        // witnesses.
        entries.push_back(CheckAssociatedFunctionImplementation(
            context,
            context.types().GetAs<SemIR::FunctionType>(struct_value.type_id),
            query_specific_interface.specific_id, value_id,
            /*defer_thunk_definition=*/false));
        break;
      }
      case CARBON_KIND(SemIR::AssociatedConstantDecl decl): {
        if (decl.type_id == SemIR::ErrorInst::TypeId) {
          return SemIR::ErrorInst::InstId;
        }

        // TODO: remove once we have a test-case for all associated constants.
        // Special-case the ones we want to support in this if-statement, until
        // we're able to account for everything.
        if (decl.type_id != SemIR::TypeType::TypeId) {
          context.TODO(loc_id,
                       "Associated constant of type other than `TypeType` in "
                       "synthesized impl");
          return SemIR::ErrorInst::InstId;
        }

        auto type_id = context.insts().Get(value_id).type_id();
        CARBON_CHECK(type_id == SemIR::TypeType::TypeId ||
                     type_id == SemIR::ErrorInst::TypeId);
        auto impl_witness_associated_constant =
            AddInst<SemIR::ImplWitnessAssociatedConstant>(
                context, loc_id, {.type_id = type_id, .inst_id = value_id});
        entries.push_back(impl_witness_associated_constant);
        break;
      }
      default:
        CARBON_CHECK(decl_id == SemIR::ErrorInst::InstId,
                     "Unexpected kind of associated entity {0}", decl);
        return SemIR::ErrorInst::InstId;
    }
  }

  return MakeCustomWitnessConstantInst(context, loc_id,
                                       query_specific_interface,
                                       context.inst_blocks().Add(entries));
}

auto AsCoreIdentifier(SemIR::CoreInterface core_interface) -> CoreIdentifier {
  switch (core_interface) {
#define CARBON_SEM_IR_CORE_INTERFACE_EXCLUDE_UNKNOWN
#define CARBON_SEM_IR_CORE_INTERFACE_KIND(Name) \
  case SemIR::CoreInterface::Name:              \
    return CoreIdentifier::Name;
#include "toolchain/sem_ir/core_interface_kind.def"
    case SemIR::CoreInterface::Unknown:
      CARBON_FATAL("{0} doesn't have a `CoreIdentifier` mapping",
                   core_interface);
  }
}

auto GetCoreInterface(Context& context, SemIR::InterfaceId interface_id)
    -> SemIR::CoreInterface {
  const auto& interface = context.interfaces().Get(interface_id);
  if (!context.name_scopes().IsCorePackage(interface.parent_scope_id) ||
      !interface.name_id.AsIdentifierId().has_value()) {
    return SemIR::CoreInterface::Unknown;
  }

  return interface.core_interface;
}

auto BuildPrimitiveCopyWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface) -> SemIR::InstId {
  auto self_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(query_self_const_id));

  auto op_id = MakeBuiltinOperatorFunction(
      context, loc_id, {self_type_id}, self_type_id, CoreIdentifier::Op,
      SemIR::BuiltinFunctionKind::PrimitiveCopy,
      query_specific_interface.interface_id);
  return BuildCustomWitness(context, loc_id, query_self_const_id,
                            query_specific_interface, {op_id});
}

// Builds a custom witness for the `SubobjectDestroy` interface.
//
// `op_id` refers to the synthesised `SubobjectDestroy.Op` and is generated
// differently based on whether the specific is a Carbon type or a C++ type.
static auto BuildSubobjectDestroyWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface, DestroyFormat format)
    -> SemIR::InstId {
  CARBON_CHECK(format != DestroyFormat::NoDestroy);

  auto self_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(query_self_const_id));
  auto op_id = MakeSubobjectDestroyOpFunction(
      context, loc_id, self_type_id, query_specific_interface.interface_id,
      format);
  return BuildCustomWitness(context, loc_id, query_self_const_id,
                            query_specific_interface, op_id);
}

auto BuildTrivialSubobjectDestroyWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface) -> SemIR::InstId {
  return BuildSubobjectDestroyWitness(context, loc_id, query_self_const_id,
                                      query_specific_interface,
                                      DestroyFormat::Trivial);
}

static auto LookupSubobjectDestroyWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface, bool build_witness)
    -> std::optional<SemIR::InstId> {
  auto format = GetDestroyFormat(context, loc_id, query_self_const_id);
  if (!format) {
    return SemIR::ErrorInst::InstId;
  }

  if (*format == DestroyFormat::NoDestroy) {
    return std::nullopt;
  }

  if (!build_witness || query_self_const_id.is_symbolic()) {
    return SemIR::InstId::None;
  }

  return BuildSubobjectDestroyWitness(context, loc_id, query_self_const_id,
                                      query_specific_interface, *format);
}

// Builds a custom witness for `Core.TrivialDestroy` and returns its `InstId` if
// `Self` has trivial destruction. Returns `InstId::None` if we should defer
// building the witness, and `std::nullopt` if the object doesn't have trivial
// destruction.
static auto MakeTrivialDestroyWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface, bool build_witness)
    -> std::optional<SemIR::InstId> {
  if (!build_witness || query_self_const_id.is_symbolic()) {
    return SemIR::InstId::None;
  }

  auto witness_prep =
      DestroyFormatWitnessContext::PrepareForLookup(context, loc_id);
  if (!witness_prep) {
    return std::nullopt;
  }

  auto destroy_format = witness_prep->GetDestroyFormatForOneType(
      context, loc_id,
      context.types().GetTypeInstIdForTypeConstantId(query_self_const_id));
  if (!destroy_format || *destroy_format != DestroyFormat::Trivial) {
    return std::nullopt;
  }

  return BuildCustomWitness(context, loc_id, query_self_const_id,
                            query_specific_interface, {});
}

// Requires `type_id`, the source or destination type of a built-in conversion,
// to be complete.
static auto RequireCompleteConversionType(Context& context, SemIR::LocId loc_id,
                                          SemIR::TypeId type_id, bool is_source)
    -> bool {
  return RequireCompleteType(context, type_id, loc_id, [&] {
    CARBON_DIAGNOSTIC(IncompleteTypeInBuiltinConversion, Error,
                      "built-in conversion {0:from|to} incomplete type {1}",
                      Diagnostics::BoolAsSelect, SemIR::TypeId);
    return context.emitter().Build(loc_id, IncompleteTypeInBuiltinConversion,
                                   is_source, type_id);
  });
}

static auto MakeIntFitsInWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface, bool build_witness)
    -> std::optional<SemIR::InstId> {
  auto args_id = query_specific_interface.specific_id;
  if (!args_id.has_value()) {
    return std::nullopt;
  }
  auto args_block_id = context.specifics().Get(args_id).args_id;
  auto args_block = context.inst_blocks().Get(args_block_id);
  if (args_block.size() != 1) {
    return std::nullopt;
  }

  auto dest_const_id = context.constant_values().Get(args_block[0]);
  if (!dest_const_id.is_constant()) {
    return std::nullopt;
  }

  auto src_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(query_self_const_id));
  auto dest_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(dest_const_id));

  if (!RequireCompleteConversionType(context, loc_id, src_type_id,
                                     /*is_source=*/true) ||
      !RequireCompleteConversionType(context, loc_id, dest_type_id,
                                     /*is_source=*/false)) {
    return std::nullopt;
  }

  auto src_info = context.types().TryGetIntTypeInfo(src_type_id);
  if (!src_info) {
    return std::nullopt;
  }

  auto dest_info = context.types().TryGetIntTypeInfo(dest_type_id);
  if (!dest_info) {
    if (src_info->bit_width == IntId::None) {
      return std::nullopt;
    }
    // Check if the destination is a floating-point type.
    auto dest_object_rep_id = context.types().GetObjectRepr(dest_type_id);
    if (auto dest_float_type =
            context.types().TryGetAs<SemIR::FloatType>(dest_object_rep_id)) {
      const auto& src_width = context.ints().Get(src_info->bit_width);
      unsigned int float_precision = llvm::APFloat::semanticsPrecision(
          dest_float_type->float_kind.Semantics());
      // For iN we need one fewer bit. We don't need to worry about the value
      // -2^(N-1) needing all N bits, as it can always be represented exactly.
      if (src_width.sgt(src_info->is_signed ? float_precision + 1
                                            : float_precision)) {
        return std::nullopt;
      }
      if (!build_witness) {
        return SemIR::InstId::None;
      }
      return BuildCustomWitness(context, loc_id, query_self_const_id,
                                query_specific_interface, {});
    }
    return std::nullopt;
  }

  // If the bit width is unknown (e.g., due to symbolic evaluation), we cannot
  // determine whether it fits yet.
  if (src_info->bit_width == IntId::None ||
      dest_info->bit_width == IntId::None) {
    return std::nullopt;
  }

  const auto& src_width = context.ints().Get(src_info->bit_width);
  const auto& dest_width = context.ints().Get(dest_info->bit_width);

  bool fits = false;
  if (src_info->is_signed && !dest_info->is_signed) {
    // Signed -> unsigned: would truncate the sign bit.
    fits = false;
  } else if (src_info->is_signed == dest_info->is_signed) {
    // Signed -> signed or unsigned -> unsigned: allow widening or preserving
    // width.
    fits = src_width.sle(dest_width);
  } else {
    // Unsigned -> signed: strict widening required.
    fits = src_width.slt(dest_width);
  }

  if (!fits) {
    return std::nullopt;
  }

  if (!build_witness) {
    return SemIR::InstId::None;
  }

  return BuildCustomWitness(context, loc_id, query_self_const_id,
                            query_specific_interface, {});
}

static auto MakeFloatFitsInWitness(
    Context& context, SemIR::LocId loc_id,
    SemIR::ConstantId query_self_const_id,
    SemIR::SpecificInterface query_specific_interface, bool build_witness)
    -> std::optional<SemIR::InstId> {
  auto args_id = query_specific_interface.specific_id;
  if (!args_id.has_value()) {
    return std::nullopt;
  }
  auto args_block_id = context.specifics().Get(args_id).args_id;
  auto args_block = context.inst_blocks().Get(args_block_id);
  if (args_block.size() != 1) {
    return std::nullopt;
  }

  auto dest_const_id = context.constant_values().Get(args_block[0]);
  if (!dest_const_id.is_constant()) {
    return std::nullopt;
  }

  auto src_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(query_self_const_id));
  auto dest_type_id = GetFacetAccessType(
      context, context.constant_values().GetInstId(dest_const_id));

  if (!RequireCompleteConversionType(context, loc_id, src_type_id,
                                     /*is_source=*/true) ||
      !RequireCompleteConversionType(context, loc_id, dest_type_id,
                                     /*is_source=*/false)) {
    return std::nullopt;
  }

  // Ensure both are actually floating-point types.
  auto src_object_rep_id = context.types().GetObjectRepr(src_type_id);
  auto src_float_type =
      context.types().TryGetAs<SemIR::FloatType>(src_object_rep_id);
  if (!src_float_type) {
    return std::nullopt;
  }

  auto dest_object_rep_id = context.types().GetObjectRepr(dest_type_id);
  auto dest_float_type =
      context.types().TryGetAs<SemIR::FloatType>(dest_object_rep_id);
  if (!dest_float_type) {
    return std::nullopt;
  }

  // Get their bit widths.
  auto src_width_opt =
      context.sem_ir().GetZExtIntValue(src_float_type->bit_width_id);
  auto dest_width_opt =
      context.sem_ir().GetZExtIntValue(dest_float_type->bit_width_id);

  if (!src_width_opt || !dest_width_opt) {
    // If the bit width is unknown (e.g. symbolic), we can't decide yet.
    return std::nullopt;
  }

  const auto& src_semantics = src_float_type->float_kind.Semantics();
  const auto& dest_semantics = dest_float_type->float_kind.Semantics();
  if (!llvm::APFloat::isRepresentableBy(src_semantics, dest_semantics)) {
    return std::nullopt;
  }

  if (!build_witness) {
    return SemIR::InstId::None;
  }

  return BuildCustomWitness(context, loc_id, query_self_const_id,
                            query_specific_interface, {});
}

auto LookupCustomWitness(Context& context, SemIR::LocId loc_id,
                         SemIR::CoreInterface core_interface,
                         SemIR::ConstantId query_self_const_id,
                         SemIR::SpecificInterface query_specific_interface,
                         bool build_witness) -> std::optional<SemIR::InstId> {
  switch (core_interface) {
    case SemIR::CoreInterface::FloatFitsIn:
      return MakeFloatFitsInWitness(context, loc_id, query_self_const_id,
                                    query_specific_interface, build_witness);
    case SemIR::CoreInterface::IntFitsIn:
      return MakeIntFitsInWitness(context, loc_id, query_self_const_id,
                                  query_specific_interface, build_witness);
    case SemIR::CoreInterface::SubobjectDestroy:
      return LookupSubobjectDestroyWitness(context, loc_id, query_self_const_id,
                                           query_specific_interface,
                                           build_witness);
    case SemIR::CoreInterface::TrivialDestroyImpl:
      return MakeTrivialDestroyWitness(context, loc_id, query_self_const_id,
                                       query_specific_interface, build_witness);
    case SemIR::CoreInterface::AddAssignWith:
    case SemIR::CoreInterface::AddWith:
    case SemIR::CoreInterface::Copy:
    case SemIR::CoreInterface::CppRangeForIterate:
    case SemIR::CoreInterface::CppUnsafeDeref:
    case SemIR::CoreInterface::Dec:
    case SemIR::CoreInterface::Default:
    case SemIR::CoreInterface::DivAssignWith:
    case SemIR::CoreInterface::DivWith:
    case SemIR::CoreInterface::EqWith:
    case SemIR::CoreInterface::Inc:
    case SemIR::CoreInterface::ModAssignWith:
    case SemIR::CoreInterface::ModWith:
    case SemIR::CoreInterface::MulAssignWith:
    case SemIR::CoreInterface::MulWith:
    case SemIR::CoreInterface::Negate:
    case SemIR::CoreInterface::OrderedWith:
    case SemIR::CoreInterface::SubAssignWith:
    case SemIR::CoreInterface::SubWith:
    case SemIR::CoreInterface::Unknown:
      // TODO: Handle more interfaces, particularly copy, move, and conversion.
      return std::nullopt;
  }
}

}  // namespace Carbon::Check
