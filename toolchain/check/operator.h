// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_OPERATOR_H_
#define CARBON_TOOLCHAIN_CHECK_OPERATOR_H_

#include "toolchain/check/context.h"
#include "toolchain/check/core_identifier.h"
#include "toolchain/check/member_access.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::Check {

struct Operator {
  CoreIdentifier interface_name;
  llvm::ArrayRef<SemIR::InstId> interface_args_ref = {};
  CoreIdentifier op_name = CoreIdentifier::Op;
};

// Labels the operand `inst_id` with its type, using `label`. An operand whose
// type is an error is not labeled: the diagnostic is downstream of one already
// reported, and `<error>` in a label adds nothing.
inline auto AttachOperandType(Context& context, DiagnosticBuilder& builder,
                              SemIR::InstId inst_id,
                              const Diagnostics::LabelBase<TypeOfInstId>& label)
    -> void {
  if (inst_id.has_value() &&
      context.insts().Get(inst_id).type_id() != SemIR::ErrorInst::TypeId) {
    builder.Attach(inst_id, label, inst_id);
  }
}

// Builds the diagnostic for an operator whose operand `operand_id` has a type
// that doesn't implement the operator's interface `interface_type_id`, located
// at `loc_id`, such as the operator token. The syntax there shows which
// operation needed the interface, so the message names only the type and the
// interface. This is for a caller's `missing_impl_diagnostic`, which attaches
// any labels for the operands.
auto StartDiagnoseMissingImplForType(Context& context,
                                     LocIdForDiagnostics loc_id,
                                     SemIR::TypeId interface_type_id,
                                     SemIR::InstId operand_id)
    -> DiagnosticBuilder;

// Checks and builds SemIR for a unary operator expression. For example,
// `*operand` or `operand*`.
//
// On failure, an ErrorInst is returned and a diagnostic is produced unless
// `diagnose` is false. It is incorrect to specify `diagnose` as false if the
// resulting ErrorInst may appear in the produced SemIR.
//
// If specified, `missing_impl_diagnostic` builds the diagnostic for a failed
// impl lookup for the operator in place of the generic missing-impl
// diagnostic, for a caller that can describe the failure in terms of its own
// operation, such as a conversion, or locate it in the operator's syntax.
auto BuildUnaryOperator(Context& context, SemIR::LocId loc_id, Operator op,
                        SemIR::InstId operand_id, bool diagnose = true,
                        MissingImplDiagnoser missing_impl_diagnostic = nullptr)
    -> SemIR::InstId;

// Checks and builds SemIR for a binary operator expression. For example,
// `lhs_id * rhs_id`.
//
// On failure, an ErrorInst is returned and a diagnostic is produced unless
// `diagnose` is false. It is incorrect to specify `diagnose` as false if the
// resulting ErrorInst may appear in the produced SemIR.
//
// If specified, `missing_impl_diagnostic` builds the diagnostic for a failed
// impl lookup for the operator in place of the generic missing-impl
// diagnostic, for a caller that can describe the failure in terms of its own
// operation, such as a conversion, or locate it in the operator's syntax.
auto BuildBinaryOperator(Context& context, SemIR::LocId loc_id, Operator op,
                         SemIR::InstId lhs_id, SemIR::InstId rhs_id,
                         bool diagnose = true,
                         MissingImplDiagnoser missing_impl_diagnostic = nullptr)
    -> SemIR::InstId;

// Builds `<object>.(Destroy.SelfDestruct)()`, converting adapters to their
// underlying types in the process.
auto BuildSelfDestructCall(Context& context, SemIR::InstId object_id)
    -> SemIR::InstId;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_OPERATOR_H_
