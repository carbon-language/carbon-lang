// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_NAME_LOOKUP_H_
#define CARBON_TOOLCHAIN_CHECK_NAME_LOOKUP_H_

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "toolchain/check/context.h"
#include "toolchain/check/core_identifier.h"
#include "toolchain/sem_ir/ids.h"

namespace Carbon::Check {

// Information about a scope in which we can perform name lookup.
struct LookupScope {
  // The name scope in which names are searched.
  SemIR::NameScopeId name_scope_id;
  // The specific for the name scope, or `None` if the name scope is not
  // defined by a generic or we should perform lookup into the generic itself.
  SemIR::SpecificId specific_id;
  // The self-type where lookup is happening when the lookup is for a member
  // access.
  SemIR::ConstantId self_const_id;
};

// A result produced by name lookup.
struct LookupResult {
  // The specific in which the lookup result was found. `None` if the result
  // was not found in a specific.
  SemIR::SpecificId specific_id;

  // The result from the lookup in the scope.
  SemIR::ScopeLookupResult scope_result;

  // If the result was found in a lexical scope, the index of that scope.
  // `None` if the result was found in a non-lexical scope, such as a namespace
  // or class, or wasn't found.
  ScopeIndex lexical_scope_index = ScopeIndex::None;
};

// Information about an access.
struct AccessInfo {
  // The constant being accessed.
  SemIR::ConstantId constant_id;

  // The highest allowed access for a lookup. For example, `Protected` allows
  // access to `Public` and `Protected` names, but not `Private`.
  SemIR::AccessKind highest_allowed_access;
};

// Adds a name to name lookup. Prints a diagnostic for name conflicts. If
// specified, `scope_index` specifies which lexical scope the name is inserted
// into, otherwise the name is inserted into the current scope.
auto AddNameToLookup(Context& context, SemIR::NameId name_id,
                     SemIR::InstId target_id,
                     ScopeIndex scope_index = ScopeIndex::None) -> void;

// Performs name lookup in a specified scope for a name appearing in a
// declaration. If scope_id is `None`, performs lookup into the lexical scope
// specified by scope_index instead.
auto LookupNameInDecl(Context& context, SemIR::LocId loc_id,
                      SemIR::NameId name_id, SemIR::NameScopeId scope_id,
                      ScopeIndex scope_index) -> SemIR::ScopeLookupResult;

// Performs an unqualified name lookup, returning the referenced `InstId`.
auto LookupUnqualifiedName(Context& context, SemIR::LocId loc_id,
                           SemIR::NameId name_id, bool required = true)
    -> LookupResult;

// Prepares the result of a name lookup to be used as an expression in the
// current scope. Name lookup doesn't check or build access to non-constant
// entities; callers that use the result as a value should call this first.
//
// If the result names a non-constant entity, checks that it can be referenced
// from the current position and, if needed, replaces the target with an
// instruction that accesses it, such as a `GlobalRef` for a global binding.
//
// Returns `true` if the lookup result is usable, `false` if an error has been
// diagnosed by either name lookup or by this function and no name reference
// should be built.
auto TryGetLookupResultInCurrentScope(Context& context, SemIR::LocId loc_id,
                                      SemIR::NameId name_id,
                                      LookupResult& result) -> bool;

// Performs a name lookup in a specified scope, returning the referenced
// `InstId`. Does not look into extended scopes. Returns `InstId::None` if the
// name is not found.
//
// If `is_being_declared` is false, then this is a regular name lookup, and
// the name will be poisoned if not found so that later lookups will fail; a
// poisoned name will be treated as if it is not declared. Otherwise, this is
// a lookup for a name being declared, so the name will not be poisoned, but
// poison will be returned if it's already been looked up.
//
// If `name_id` is not an identifier, the name will not be poisoned.
auto LookupNameInExactScope(Context& context, SemIR::LocId loc_id,
                            SemIR::NameId name_id, SemIR::NameScopeId scope_id,
                            SemIR::NameScope& scope,
                            bool is_being_declared = false)
    -> SemIR::ScopeLookupResult;

// Appends the lookup scopes corresponding to `lookup_const_id` to `*scopes`.
//
// The `self_type_const_id` is the self-type that we are looking for a name in,
// and which is passed through to extended scopes. It may be a facet or a value
// of type `type`. Some extended scopes have a symbolic `Self` internally which
// needs to know the self-type in order to produce a correct specific scope in
// the result.
//
// When `extended_scope` is true, it indicates the scopes are being added from
// an `extend` relationship to another scope. The extended scopes are required
// to be complete when that relationship is established, and should not be
// checked again in this call. This prevents a dependency on a name lookup into
// an interface/constraint on a nested extended scope being complete, as that
// introduces a symbolic dependency on `Self` which is incorrect from outside
// the interface/constraint.
//
// Returns `false` if not a scope. On invalid scopes, prints a diagnostic, but
// still updates `*scopes` and returns `true`. Note that this means callers
// should check if `LookupScope::name_scope_id` has a value before using
// elements of `scopes`, even when `true` is returned.
auto AppendLookupScopesForConstant(Context& context, SemIR::LocId loc_id,
                                   SemIR::ConstantId lookup_const_id,
                                   SemIR::ConstantId self_type_const_id,
                                   bool extended_scope,
                                   llvm::SmallVector<LookupScope>* scopes)
    -> bool;

// Performs a qualified name lookup in a specified scopes and in scopes that
// they extend, returning the referenced `InstId`.
auto LookupQualifiedName(Context& context, SemIR::LocId loc_id,
                         SemIR::NameId name_id,
                         llvm::ArrayRef<LookupScope> lookup_scopes,
                         bool required = true,
                         std::optional<AccessInfo> access_info = std::nullopt)
    -> LookupResult;

// Returns the `InstId` corresponding to a qualified name in the `Core` package,
// or BuiltinErrorInst if not found.
auto LookupNameInCore(Context& context, SemIR::LocId loc_id,
                      llvm::ArrayRef<CoreIdentifier> qualifiers)
    -> SemIR::InstId;

// Returns the `InstId` corresponding to a name in the `Core`, or
// BuiltinErrorInst if not found.
inline auto LookupNameInCore(Context& context, SemIR::LocId loc_id,
                             CoreIdentifier identifier) -> SemIR::InstId {
  return LookupNameInCore(context, loc_id, llvm::ArrayRef{identifier});
}

// Returns whether access to a member with `access_kind` is prohibited in the
// given access context.
auto IsAccessProhibited(Context& context, std::optional<AccessInfo> access_info,
                        SemIR::AccessKind access_kind) -> bool;

// Checks whether a name is accessible in the given access context. Produces a
// diagnostic if not.
auto CheckAccess(Context& context, SemIR::LocId loc_id,
                 SemIR::LocId member_loc_id, SemIR::NameId name_id,
                 SemIR::AccessKind access_kind, bool is_parent_access,
                 AccessInfo access_info) -> void;

// Prints a diagnostic for a duplicate name.
auto DiagnoseDuplicateName(Context& context, SemIR::NameId name_id,
                           SemIR::LocId dup_def, SemIR::LocId prev_def) -> void;

// Prints a diagnostic for a poisoned name when it's later declared.
auto DiagnosePoisonedName(Context& context, SemIR::NameId name_id,
                          SemIR::LocId poisoning_loc_id,
                          SemIR::LocId decl_name_loc_id) -> void;

// Prints a diagnostic for a missing name.
auto DiagnoseNameNotFound(Context& context, SemIR::LocId loc_id,
                          SemIR::NameId name_id) -> void;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_NAME_LOOKUP_H_
