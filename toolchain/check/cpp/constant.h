// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_CPP_CONSTANT_H_
#define CARBON_TOOLCHAIN_CHECK_CPP_CONSTANT_H_

#include <optional>

#include "clang/AST/APValue.h"
#include "toolchain/check/context.h"
#include "toolchain/sem_ir/ids.h"

namespace clang {
class VarDecl;
}  // namespace clang

namespace Carbon::Check {

// Converts an `APValue` to a Carbon `ConstantId`.
auto MapAPValueToConstant(Context& context, SemIR::LocId loc_id,
                          const clang::APValue& ap_value, clang::QualType type,
                          bool is_lvalue) -> SemIR::ConstantId;

// Converts a Carbon constant instruction to an `APValue`.
auto MapConstantToAPValue(Context& context, SemIR::InstId const_inst_id,
                          clang::QualType param_type)
    -> std::optional<clang::APValue>;

// Attempt to evaluate a C++ constexpr variable as a Carbon constant.
auto EvalCppVarDecl(Context& context, SemIR::LocId loc_id,
                    const clang::VarDecl* var_decl, SemIR::TypeId type_id)
    -> SemIR::ConstantId;

// Attempt to evaluate a call to a C++ constexpr/consteval function as a
// Carbon constant.
auto EvalCppCall(Context& context, SemIR::LocId loc_id,
                 const SemIR::ClangDecl& clang_decl, SemIR::InstBlockId args_id)
    -> SemIR::ConstantId;

// The result of GetCalleForConstEval.
struct GetCalleeForConstEvalResult {
  // The updated callee.
  SemIR::InstId callee_id;

  // The updated argument list. This may be invalidated when the passed
  // `arg_storage` is destroyed.
  llvm::ArrayRef<SemIR::InstId> args;
};

// Returns a callee ID and argument list that's equivalent to `call`, unwrapping
// an outer C++ thunk if one is present. `arg_storage` may be used as backing
// storage for the returned `args`, so it must be initially empty and must
// outlive `args`. However, it won't necessarily be used, so the caller should
// ignore it and use the return value instead.
auto GetCallForConstEval(const SemIR::File& sem_ir, SemIR::Call call,
                         llvm::SmallVector<SemIR::InstId>* arg_storage)
    -> GetCalleeForConstEvalResult;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_CPP_CONSTANT_H_
