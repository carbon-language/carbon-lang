// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/operator.h"

#include "toolchain/base/kind_switch.h"
#include "toolchain/check/call.h"
#include "toolchain/check/context.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/cpp/call.h"
#include "toolchain/check/cpp/operators.h"
#include "toolchain/check/diagnostic_helpers.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/impl_lookup.h"
#include "toolchain/check/interface.h"
#include "toolchain/check/member_access.h"
#include "toolchain/check/name_lookup.h"
#include "toolchain/check/type.h"
#include "toolchain/sem_ir/class.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/name_scope.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

// Returns the `Op` function for the specified operator.
static auto GetOperatorOpFunction(Context& context, SemIR::LocId loc_id,
                                  Operator op) -> SemIR::InstId {
  auto implicit_loc_id = context.insts().GetLocIdForDesugaring(loc_id);

  // Look up the interface, and pass it any generic arguments.
  // TODO: Improve diagnostics when the found `interface_id` isn't callable.
  auto interface_id =
      LookupNameInCore(context, implicit_loc_id, op.interface_name);
  if (!op.interface_args_ref.empty()) {
    interface_id = PerformCall(context, implicit_loc_id, interface_id,
                               op.interface_args_ref);
  }

  // Look up the interface member.
  auto op_name_id = context.core_identifiers().AddNameId(op.op_name);
  return PerformMemberAccess(context, implicit_loc_id, interface_id,
                             op_name_id);
}

// Returns whether the instruction is a C++ class type. Assumes the argument is
// in canonical form and does not look through the constant value.
static auto IsCppClassType(Context& context, SemIR::InstId inst_id) -> bool {
  auto class_type = context.insts().TryGetAs<SemIR::ClassType>(inst_id);
  if (!class_type) {
    // Not a class.
    return false;
  }

  SemIR::NameScopeId class_scope_id =
      context.classes().Get(class_type->class_id).scope_id;
  return class_scope_id.has_value() &&
         context.name_scopes().Get(class_scope_id).is_cpp_scope();
}

// Returns whether the instruction is a value of C++ class type.
static auto HasCppClassType(Context& context, SemIR::InstId inst_id) -> bool {
  return IsCppClassType(context, context.types().GetTypeInstId(
                                     context.insts().Get(inst_id).type_id()));
}

auto StartDiagnoseMissingImplForType(Context& context,
                                     LocIdForDiagnostics loc_id,
                                     SemIR::TypeId interface_type_id,
                                     SemIR::InstId operand_id)
    -> DiagnosticBuilder {
  CARBON_DIAGNOSTIC(MissingImplForType, Error,
                    "type {1} does not implement interface {0}", SemIR::TypeId,
                    SemIR::TypeId);
  return context.emitter().Build(loc_id, MissingImplForType, interface_type_id,
                                 context.insts().Get(operand_id).type_id());
}

auto BuildUnaryOperator(Context& context, SemIR::LocId loc_id, Operator op,
                        SemIR::InstId operand_id, bool diagnose,
                        MissingImplDiagnoser missing_impl_diagnostic)
    -> SemIR::InstId {
  if (operand_id == SemIR::ErrorInst::InstId) {
    // Exit early for errors, which prevent forming an `Op` function.
    return SemIR::ErrorInst::InstId;
  }

  // For unary operators with a C++ class as the operand, try to import and call
  // the C++ operator.
  // TODO: Change impl lookup instead. See
  // https://github.com/carbon-language/carbon-lang/blob/db0a00d713015436844c55e7ac190a0f95556499/toolchain/check/operator.cpp#L76
  if (HasCppClassType(context, operand_id) ||
      llvm::any_of(op.interface_args_ref, [&](SemIR::InstId arg_id) {
        return IsCppClassType(context, arg_id);
      })) {
    if (auto cpp_op_fn_id =
            LookupCppOperator(context, loc_id, op, {operand_id});
        cpp_op_fn_id.has_value()) {
      return PerformCall(context, loc_id, cpp_op_fn_id, {operand_id},
                         /*is_desugared=*/true);
    }
  }

  // Look up the operator function.
  auto op_fn_id = GetOperatorOpFunction(context, loc_id, op);

  // Form `operand.(Op)`.
  auto bound_op_id = PerformCompoundMemberAccess(
      context, loc_id, operand_id, op_fn_id, diagnose, missing_impl_diagnostic);
  if (bound_op_id == SemIR::ErrorInst::InstId) {
    return SemIR::ErrorInst::InstId;
  }

  // Form `bound_op()`.
  return PerformCall(context, loc_id, bound_op_id, {},
                     /*is_desugared=*/true);
}

auto BuildSelfDestructCall(Context& context, SemIR::InstId object_id)
    -> SemIR::InstId {
  auto loc_id = context.insts().GetLocIdForDesugaring(object_id);

  auto trivial_destroy_id =
      GetCoreInterfaceId(context, loc_id, CoreIdentifier::TrivialDestroyImpl);
  if (!trivial_destroy_id.has_value()) {
    return SemIR::ErrorInst::InstId;
  }

  // TODO: replace with a no-op implementation when we support closed overload
  // sets
  auto interface_type_id =
      GetInterfaceType(context, trivial_destroy_id, SemIR::SpecificId::None)
          .AsConstantId();
  auto type_const_id =
      context.types().GetConstantId(context.insts().Get(object_id).type_id());
  auto impls_trivial_destroy =
      LookupImplWitness(context, loc_id, type_const_id, interface_type_id);

  if (impls_trivial_destroy.has_value() &&
      !impls_trivial_destroy.has_error_value()) {
    return SemIR::InstId::None;
  }

  return PerformCall(
      context, loc_id,
      LookupNameInCore(context, loc_id, CoreIdentifier::SelfDestruct),
      {object_id}, /*is_desugared=*/true);
}

auto BuildBinaryOperator(Context& context, SemIR::LocId loc_id, Operator op,
                         SemIR::InstId lhs_id, SemIR::InstId rhs_id,
                         bool diagnose,
                         MissingImplDiagnoser missing_impl_diagnostic)
    -> SemIR::InstId {
  if (lhs_id == SemIR::ErrorInst::InstId) {
    // Exit early for errors, which prevent forming an `Op` function.
    return SemIR::ErrorInst::InstId;
  }

  // For binary operators with a C++ class as at least one of the operands, try
  // to import and call the C++ operator.
  // TODO: Instead of hooking this here, change impl lookup, so that a generic
  // constraint such as `T: Core.Add` is satisfied by C++ class types that are
  // addable. See
  // https://github.com/carbon-language/carbon-lang/pull/5996/files/5d01fa69511b76f87efbc0387f5e40abcf4c911a#r2308666348
  // and
  // https://github.com/carbon-language/carbon-lang/pull/5996/files/5d01fa69511b76f87efbc0387f5e40abcf4c911a#r2308664536
  if (HasCppClassType(context, lhs_id) || HasCppClassType(context, rhs_id) ||
      llvm::any_of(op.interface_args_ref, [&](SemIR::InstId arg_id) {
        return IsCppClassType(context, arg_id);
      })) {
    if (auto cpp_op_fn_id =
            LookupCppOperator(context, loc_id, op, {lhs_id, rhs_id});
        cpp_op_fn_id.has_value()) {
      return PerformCall(context, loc_id, cpp_op_fn_id, {lhs_id, rhs_id},
                         /*is_desugared=*/true);
    }
  }

  // Look up the operator function.
  auto op_fn_id = GetOperatorOpFunction(context, loc_id, op);

  // Form `lhs.(Op)`.
  auto bound_op_id = PerformCompoundMemberAccess(
      context, loc_id, lhs_id, op_fn_id, diagnose, missing_impl_diagnostic);
  if (bound_op_id == SemIR::ErrorInst::InstId) {
    return SemIR::ErrorInst::InstId;
  }

  // Form `bound_op(rhs)`.
  return PerformCall(context, loc_id, bound_op_id, {rhs_id},
                     /*is_desugared=*/true);
}

}  // namespace Carbon::Check
