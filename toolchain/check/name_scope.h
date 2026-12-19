// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_NAME_SCOPE_H_
#define CARBON_TOOLCHAIN_CHECK_NAME_SCOPE_H_

#include <optional>
#include <type_traits>

#include "toolchain/check/context.h"
#include "toolchain/check/diagnostic_helpers.h"
#include "toolchain/diagnostics/diagnostic.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

struct ClassScope {
  SemIR::ClassDecl class_decl;
  SemIR::NameScope* name_scope;
};

// If the specified name scope corresponds to a class, returns the corresponding
// class declaration.
auto TryAsClassScope(Context& context, SemIR::NameScopeId scope_id)
    -> std::optional<ClassScope>;

// Attaches `label` to the name declared by `scope_inst_id`, the instruction of
// a name scope. The file scope's package namespace has no location, so it gets
// no label.
template <typename... Args>
auto AttachScopeLabel(Context& context, DiagnosticBuilder& builder,
                      SemIR::InstId scope_inst_id,
                      const Diagnostics::LabelBase<Args...>& label,
                      std::type_identity_t<Args>... args) -> void {
  if (context.insts().GetCanonicalLocId(scope_inst_id).has_value()) {
    builder.Attach(LocIdForDiagnostics::DeclaredName(scope_inst_id), label,
                   args...);
  }
}

// For a declaration that isn't allowed where it is written, attaches a label to
// the definition it is written in. A declaration in a code block is written in
// the enclosing function. Don't call this while checking a qualified
// declaration name: the qualifier's scope is innermost there, so the label
// would be attached to the qualifier.
auto AttachEnclosingScopeLabel(Context& context, DiagnosticBuilder& builder)
    -> void;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_NAME_SCOPE_H_
