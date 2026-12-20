// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_DIAGNOSTIC_HELPERS_H_
#define CARBON_TOOLCHAIN_CHECK_DIAGNOSTIC_HELPERS_H_

#include <concepts>

#include "clang/AST/TypeBase.h"
#include "llvm/ADT/APSInt.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::Check {

// The `DiagnosticEmitterBase` is templated on this type so that
// diagnostics can be passed an `InstId` as a location, without having to
// explicitly construct a `LocId` from it first.
class LocIdForDiagnostics {
 public:
  // Constructs a token-only location for a diagnostic.
  //
  // This means the displayed location will include only the location's specific
  // parse node, instead of also including its descendants.
  static auto TokenOnly(Parse::NodeId node_id) -> LocIdForDiagnostics {
    return LocIdForDiagnostics(SemIR::LocId(node_id), Parse::LocExtent::Token);
  }

  // Constructs a location for the name that `loc_id` declares, for a label
  // that only locates a declaration. If `loc_id` declares no name, the
  // location covers all of it.
  template <typename LocT>
    requires std::constructible_from<SemIR::LocId, LocT>
  static auto DeclaredName(LocT loc_id) -> LocIdForDiagnostics {
    return LocIdForDiagnostics(SemIR::LocId(loc_id),
                               Parse::LocExtent::DeclaredName);
  }

  // Constructs a location for the left operand of the infix operator at
  // `loc_id`.
  template <typename LocT>
    requires std::constructible_from<SemIR::LocId, LocT>
  static auto Lhs(LocT loc_id) -> LocIdForDiagnostics {
    return LocIdForDiagnostics(SemIR::LocId(loc_id), Parse::LocExtent::Lhs);
  }

  // Constructs a location for the infix operator at `loc_id` and its right
  // operand, including any `unsafe` modifier.
  template <typename LocT>
    requires std::constructible_from<SemIR::LocId, LocT>
  static auto OperatorAndRhs(LocT loc_id) -> LocIdForDiagnostics {
    return LocIdForDiagnostics(SemIR::LocId(loc_id),
                               Parse::LocExtent::OperatorAndRhs);
  }

  template <typename LocT>
    requires std::constructible_from<SemIR::LocId, LocT>
  explicit(false) LocIdForDiagnostics(LocT loc_id)
      : LocIdForDiagnostics(SemIR::LocId(loc_id), Parse::LocExtent::Subtree) {}

  auto loc_id() const -> SemIR::LocId { return loc_id_; }

  auto extent() const -> Parse::LocExtent { return extent_; }

 private:
  explicit LocIdForDiagnostics(SemIR::LocId loc_id, Parse::LocExtent extent)
      : loc_id_(loc_id), extent_(extent) {}

  SemIR::LocId loc_id_;
  Parse::LocExtent extent_;
};

// We define the emitter separately for dependencies, so only provide a base
// here.
using DiagnosticEmitterBase = Diagnostics::Emitter<LocIdForDiagnostics>;

using DiagnosticBuilder = DiagnosticEmitterBase::Builder;

// A function that builds a diagnostic with the caller's message, for a callee
// that detects a problem during an operation the caller performs, so that the
// message can describe that operation. The callee calls it, attaches labels
// for what it found, and emits the result. What a null one means depends on
// the callee.
using Diagnoser = llvm::function_ref<auto()->DiagnosticBuilder>;

// A function that attaches labels to a diagnostic that other code builds, for a
// caller that can locate parts of the code being checked but does not build the
// diagnostic itself.
using DiagnosticLabelFn = llvm::function_ref<auto(DiagnosticBuilder&)->void>;

// Attaches labels to every diagnostic emitted while it is in scope.
using DiagnosticContextScope =
    Diagnostics::ContextScope<LocIdForDiagnostics, DiagnosticLabelFn>;

// An expression with a constant value, for rendering in a diagnostic. The
// diagnostic rendering will include enclosing "`"s.
struct InstIdAsConstant {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) InstIdAsConstant(SemIR::InstId inst_id) : inst_id(inst_id) {}

  SemIR::InstId inst_id;
};

// An expression whose type should be rendered in a diagnostic. The diagnostic
// rendering will include enclosing "`"s, and may also include extra information
// about the type if it might otherwise be ambiguous or context-dependent, such
// as the targets of aliases used in the type.
//
// TODO: Include such additional information where relevant. For example:
// "`StdString` (aka `Cpp.std.basic_string(Char)`)".
//
// This should be used instead of `TypeId` as a diagnostic argument wherever
// possible, because we should eventually be able to produce a sugared type name
// in this case, whereas a `TypeId` will render as a canonical type.
struct TypeOfInstId {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) TypeOfInstId(SemIR::InstId inst_id) : inst_id(inst_id) {}

  SemIR::InstId inst_id;
};

// A type expression, for rendering in a diagnostic. The diagnostic rendering
// will include enclosing "`"s, and may also include extra information about the
// type if it would otherwise be ambiguous.
//
// TODO: Include such additional information where relevant.
//
// This should be used when the source expression used to construct a type is
// available.
//
// Note that this is currently an alias for InstIdAsConstant. However, using
// InstIdAsType is clearer when defining CARBON_DIAGNOSTICs, and we may wish to
// distinguish type arguments in diagnostics from more general constants in some
// way in the future.
using InstIdAsType = InstIdAsConstant;

// A type expression, for rendering in a diagnostic as a raw type. When
// formatting as a raw type in a diagnostic, the type will be formatted as a
// simple Carbon expression, without enclosing "`"s. Once we start including
// extra information about types, such annotations will also not be included for
// raw types.
//
// This is intended for cases where the type is part of a larger syntactic
// construct in a diagnostic, such as "redefinition of `impl {0} as {1}`".
struct InstIdAsRawType {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) InstIdAsRawType(SemIR::InstId inst_id) : inst_id(inst_id) {}

  SemIR::InstId inst_id;
};

// A type value for rendering in a diagnostic without enclosing "`"s. See
// `InstIdAsRawType` for details on raw type formatting.
//
// As with `TypeId`, this should be avoided as a diagnostic argument where
// possible, because it can't be formatted with syntactic sugar such as aliases
// that describe how the type was written.
struct TypeIdAsRawType {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) TypeIdAsRawType(SemIR::TypeId type_id) : type_id(type_id) {}

  SemIR::TypeId type_id;
};

// An integer value together with its type. The type is used to determine how to
// format the value in diagnostics.
struct TypedInt {
  using DiagnosticType = Diagnostics::TypeInfo<llvm::APSInt>;

  SemIR::TypeId type;
  llvm::APInt value;
};

struct SpecificInterfaceIdAsRawType {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) SpecificInterfaceIdAsRawType(
      SemIR::SpecificInterfaceId specific_interface_id)
      : specific_interface_id(specific_interface_id) {}

  SemIR::SpecificInterfaceId specific_interface_id;
};

// A C++ type, for rendering in a diagnostic.
struct CppType {
  using DiagnosticType = Diagnostics::TypeInfo<std::string>;

  explicit(false) CppType(clang::QualType type) : type(type) {}
  explicit(false) CppType(const clang::Type* type) : type(type, 0) {}

  clang::QualType type;
};

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_DIAGNOSTIC_HELPERS_H_
