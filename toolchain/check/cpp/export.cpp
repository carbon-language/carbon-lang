// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/cpp/export.h"

#include <optional>

#include "clang/AST/ASTConsumer.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/Sema.h"
#include "llvm/Support/Casting.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/class.h"
#include "toolchain/check/cpp/access.h"
#include "toolchain/check/cpp/context.h"
#include "toolchain/check/cpp/import.h"
#include "toolchain/check/cpp/location.h"
#include "toolchain/check/cpp/thunk.h"
#include "toolchain/check/cpp/type_mapping.h"
#include "toolchain/check/facet_type.h"
#include "toolchain/check/function.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/import_ref.h"
#include "toolchain/check/name_lookup.h"
#include "toolchain/check/pattern.h"
#include "toolchain/check/thunk.h"
#include "toolchain/check/type.h"
#include "toolchain/diagnostics/format_providers.h"
#include "toolchain/sem_ir/generic.h"
#include "toolchain/sem_ir/mangler.h"
#include "toolchain/sem_ir/pattern.h"
#include "toolchain/sem_ir/typed_insts.h"
#include "toolchain/sem_ir/vtable.h"

namespace Carbon::Check {

// If the given name scope was produced by importing a C++ declaration or has
// already been exported to C++, return the corresponding Clang decl context.
static auto GetClangDeclContextForScope(Context& context, SemIR::LocId loc_id,
                                        SemIR::NameScopeId scope_id,
                                        SemIR::SpecificId scope_specific_id)
    -> clang::DeclContext* {
  if (!scope_id.has_value()) {
    return nullptr;
  }
  auto& scope = context.name_scopes().Get(scope_id);
  auto clang_decl_context_id = scope.clang_decl_context_id();
  if (clang_decl_context_id.has_value()) {
    auto* decl = context.clang_decls().Get(clang_decl_context_id).decl();
    return cast<clang::DeclContext>(decl);
  }

  // Check for a class exported with a specific.
  if (!scope_specific_id.has_value()) {
    return nullptr;
  }
  auto const_inst_id =
      context.constant_values().GetConstantInstId(scope.inst_id());
  if (auto class_type =
          context.insts().TryGetAs<SemIR::ClassType>(const_inst_id)) {
    const auto& class_info = context.classes().Get(class_type->class_id);
    if (!class_info.generic_id.has_value()) {
      return nullptr;
    }
    const auto* existing_decl = context.clang_decls().Lookup(
        class_info.first_decl_id(),
        CopySpecificToGeneric(context, loc_id, scope_specific_id,
                              class_info.generic_id));
    if (existing_decl) {
      return cast<clang::DeclContext>(existing_decl->decl());
    }
  }

  return nullptr;
}

// Exports a Carbon class into C++ as a class in the given `decl_context`.
//
// This does not check for an existing export of the class, nor does it add
// the class to `clang_decls()`.
//
// Returns nullptr if the class could not be exported and an error was
// diagnosed.
static auto ExportClassToCppInDeclContext(Context& context,
                                          clang::DeclContext* decl_context,
                                          const SemIR::Class& class_info,
                                          const SemIR::SpecificId specific_id)
    -> clang::TagDecl* {
  SemIR::LocId loc_id(class_info.first_decl_id());

  if (specific_id.has_value()) {
    context.TODO(loc_id, "interop with specific class");
    return nullptr;
  }

  auto* identifier_info = GetClangIdentifierInfo(context, class_info.name_id);
  CARBON_CHECK(identifier_info, "non-identifier class name {0}",
               class_info.name_id);

  auto clang_loc = GetCppLocation(context, loc_id);
  auto* record_decl = clang::CXXRecordDecl::Create(
      context.ast_context(), clang::TagTypeKind::Class, decl_context, clang_loc,
      clang_loc, identifier_info);
  // If this is a member class, set its access.
  if (isa<clang::CXXRecordDecl>(decl_context)) {
    // TODO: Map Carbon access to C++ access.
    record_decl->setAccess(clang::AS_public);
  }

  decl_context->addHiddenDecl(record_decl);
  record_decl->setHasExternalLexicalStorage();
  record_decl->setHasExternalVisibleStorage();

  return record_decl;
}

auto CreateSemanticNamespace(Context& context,
                             clang::DeclContext* parent_context,
                             clang::IdentifierInfo* identifier)
    -> clang::NamespaceDecl* {
  // TODO: Provide a source location.
  auto* namespace_decl = clang::NamespaceDecl::Create(
      context.ast_context(), parent_context, /*Inline=*/false,
      clang::SourceLocation(), clang::SourceLocation(), identifier,
      /*PrevDecl=*/nullptr, /*Nested=*/false);
  // This declaration should never be made visible to name lookups. Clear its
  // set of associated identifier namespaces, which indicates that it should not
  // be found by any kind of lookup.
  namespace_decl->clearIdentifierNamespace();
  parent_context->addHiddenDecl(namespace_decl);
  return namespace_decl;
}

auto ExportNamespaceToCpp(Context& context, clang::DeclContext* parent_context,
                          clang::IdentifierInfo* identifier)
    -> clang::NamespaceDecl* {
  auto& namespaces = context.cpp_context()->domain().semantic_namespaces();
  auto result = namespaces.Insert(std::pair{parent_context, identifier}, [&] {
    return CreateSemanticNamespace(context, parent_context, identifier);
  });
  return result.value();
}

auto ExportLookupNamespaceToCpp(Context& context, SemIR::LocId loc_id,
                                SemIR::NameScopeId name_scope_id)
    -> clang::DeclContext* {
  auto& lookup_namespaces = context.cpp_context()->lookup_namespaces();
  llvm::SmallVector<SemIR::NameScopeId> name_scope_ids_to_create;

  // Collect all the enclosing Carbon namespaces that don't have a corresponding
  // C++ namespace.
  clang::DeclContext* decl_context = nullptr;
  while (true) {
    if (auto lookup = lookup_namespaces.Lookup(name_scope_id)) {
      decl_context = lookup.value();
      break;
    }

    const auto& name_scope = context.name_scopes().Get(name_scope_id);
    if (name_scope.is_cpp_scope()) {
      decl_context = GetClangDeclContextForScope(context, loc_id, name_scope_id,
                                                 SemIR::SpecificId::None);
      CARBON_CHECK(decl_context);
      break;
    }

    CARBON_CHECK(context.name_scopes().InstIs<SemIR::Namespace>(name_scope_id),
                 "Parent of namespace is non-namespace {0}",
                 context.name_scopes().GetInstIfValid(name_scope_id).second);

    name_scope_ids_to_create.push_back(name_scope_id);
    name_scope_id = name_scope.parent_scope_id();
    CARBON_CHECK(
        name_scope_id.has_value(),
        "Reached the top level without finding a scope mapped into C++");
  }

  // Build each new lookup namespace, from the outermost one inwards. The
  // enclosing namespaces aren't necessary semantically, but they allow Clang to
  // produce diagnostics that match the way we want the contents of namespace
  // `Carbon` to be named.
  for (auto name_scope_id : llvm::reverse(name_scope_ids_to_create)) {
    const auto& name_scope = context.name_scopes().Get(name_scope_id);

    auto* identifier_info =
        GetClangIdentifierInfo(context, name_scope.name_id());
    if (!identifier_info) {
      // TODO: Handle keyword package names like `Cpp` and `Core`. These can
      // be named from C++ via an alias.
      context.TODO(loc_id, "interop with non-identifier package name");
      return nullptr;
    }

    // TODO: Provide a source location.
    auto* namespace_decl = clang::NamespaceDecl::Create(
        context.ast_context(), decl_context, /*Inline=*/false,
        clang::SourceLocation(), clang::SourceLocation(), identifier_info,
        /*PrevDecl=*/nullptr, /*Nested=*/false);

    // Add the declaration to the enclosing scope. We are providing lookup
    // results in that enclosing scope, so don't add it to Clang's name lookup
    // table.
    decl_context->addHiddenDecl(namespace_decl);

    // Notify Clang that we are providing lookup results in the new namespace
    // too.
    namespace_decl->setHasExternalVisibleStorage();

    auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(namespace_decl);
    context.clang_decls().Add({.key = key, .inst_id = name_scope.inst_id()});
    lookup_namespaces.Insert(name_scope_id, namespace_decl);

    decl_context = namespace_decl;
  }

  return decl_context;
}

static auto GetClassTypeInstId(Context& context, SemIR::ClassId class_id,
                               SemIR::SpecificId specific_id)
    -> SemIR::TypeInstId {
  auto type_id = GetClassType(context, class_id, specific_id);
  return context.types().GetTypeInstId(type_id);
}

// Creates a `clang::ClassTemplateSpecializationDecl`, and registers it
// with the `ClassTemplateDecl` and `clang_decls`.
static auto CreateClassTemplateSpecializationDecl(
    Context& context, clang::ClassTemplateDecl* class_template_decl,
    llvm::ArrayRef<clang::TemplateArgument> template_args,
    SemIR::ClassId class_id, SemIR::SpecificId specific_id)
    -> clang::ClassTemplateSpecializationDecl* {
  CARBON_CHECK(specific_id.has_value());
  auto* class_template_specialization_decl =
      clang::ClassTemplateSpecializationDecl::Create(
          context.ast_context(),
          class_template_decl->getTemplatedDecl()->getTagKind(),
          class_template_decl->getDeclContext(),
          class_template_decl->getTemplatedDecl()->getBeginLoc(),
          class_template_decl->getLocation(), class_template_decl,
          template_args,
          /*StrictPackMatch=*/false,
          /*PrevDecl=*/nullptr);
  class_template_decl->AddSpecialization(
      class_template_specialization_decl,
      /*InsertPos=*/llvm::FoldingSetInsertToken());
  class_template_specialization_decl->setHasExternalLexicalStorage();
  class_template_specialization_decl->setHasExternalVisibleStorage();

  // Ensure the specialized `ClassType` constant exists for read-only lookups
  // via `SemIR::GetClassSpecializationConstantId`.
  auto class_type_id = GetClassType(context, class_id, specific_id);
  CARBON_CHECK(
      context.types().GetAs<SemIR::ClassType>(class_type_id).specific_id ==
      specific_id);

  // Create and store the `ClangDecl`.
  const auto& class_info = context.classes().Get(class_id);
  auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(
      class_template_specialization_decl);
  context.clang_decls().Add({.key = key,
                             .inst_id = class_info.first_decl_id(),
                             .specific_id = specific_id});

  return class_template_specialization_decl;
}

// Export the bindings in a generic as a `clang::TemplateParameterList`.
static auto ExportGenericBindings(Context& context, SemIR::LocId loc_id,
                                  SemIR::GenericId generic_id,
                                  clang::DeclContext* decl_context)
    -> clang::TemplateParameterList* {
  auto clang_loc = GetCppLocation(context, loc_id);

  const auto& generic = context.generics().Get(generic_id);
  auto bindings = context.inst_blocks().Get(generic.bindings_id);
  llvm::SmallVector<clang::NamedDecl*> template_param_decls;

  // Create `clang::TemplateTypeParmDecl`s for each of the generic's bindings.
  //
  // TODO: handle the case where the generic is within an enclosing generic,
  // and only include the bindings introduced in the inner generic here. See
  // `fail_todo_enclosing_generic.carbon`.
  for (auto binding_inst_id : bindings) {
    binding_inst_id =
        context.constant_values().GetConstantInstId(binding_inst_id);
    auto symbolic_binding =
        context.insts().GetAs<SemIR::SymbolicBinding>(binding_inst_id);

    const auto& entity_name =
        context.entity_names().Get(symbolic_binding.entity_name_id);

    auto* param_ident = GetClangIdentifierInfo(context, entity_name.name_id);
    CARBON_CHECK(param_ident, "non-identifier param name {0}",
                 entity_name.name_id);

    if (!context.types().Is<SemIR::FacetType>(symbolic_binding.type_id)) {
      context.TODO(loc_id, "binding maps to a non-type template parameter");
      return nullptr;
    }

    auto* param_decl = clang::TemplateTypeParmDecl::Create(
        context.ast_context(), decl_context, /*KeyLoc=*/clang_loc,
        /*NameLoc=*/clang_loc,
        /*D=*/0, /*P=*/0, param_ident, /*Typename=*/true,
        /*ParameterPack=*/false);
    template_param_decls.push_back(param_decl);

    // Store a mapping between the generic parameter's `TypeInstId` and
    // the `clang::TemplateTypeParmDecl`.
    auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(param_decl);
    context.clang_decls().Add({.key = key, .inst_id = binding_inst_id});
  }

  return clang::TemplateParameterList::Create(context.ast_context(),
                                              /*TemplateLoc=*/clang_loc,
                                              /*LAngleLoc=*/clang_loc,
                                              template_param_decls,
                                              /*RAngleLoc=*/clang_loc,
                                              /*RequiresClause=*/nullptr);
}

static auto ExportParameterizedClassToCppInDeclContext(
    Context& context, clang::DeclContext* decl_context, SemIR::ClassId class_id)
    -> clang::ClassTemplateDecl* {
  // Use existing export if possible.
  const auto& class_info = context.classes().Get(class_id);
  auto decl_id = class_info.first_decl_id();
  if (const auto* clang_decl = context.clang_decls().Lookup(decl_id)) {
    return cast<clang::ClassTemplateDecl>(clang_decl->decl());
  }

  SemIR::LocId loc_id(decl_id);
  auto* template_param_list = ExportGenericBindings(
      context, loc_id, class_info.generic_id, decl_context);
  if (!template_param_list) {
    return nullptr;
  }

  auto clang_loc = GetCppLocation(context, loc_id);
  auto* record_decl = ExportClassToCppInDeclContext(
      context, decl_context, class_info, SemIR::SpecificId::None);
  auto* class_template_decl = clang::ClassTemplateDecl::Create(
      context.ast_context(), decl_context,
      /*L=*/clang_loc, record_decl->getDeclName(), template_param_list,
      record_decl);

  auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(
      cast<clang::Decl>(class_template_decl));
  context.clang_decls().Add({.key = key, .inst_id = decl_id});

  return class_template_decl;
}

// Look up the `ClassTemplateSpecializationDecl` corresponding to `class_type`,
// which must be a specific of a parameterized class. Returns nullptr if this
// class specific has not been exported.
static auto GetExistingExportedClassSpecific(Context& context,
                                             SemIR::ClassType class_type)
    -> clang::ClassTemplateSpecializationDecl* {
  const auto& class_info = context.classes().Get(class_type.class_id);
  if (const auto* clang_decl = context.clang_decls().Lookup(
          class_info.first_decl_id(), class_type.specific_id)) {
    return cast<clang::ClassTemplateSpecializationDecl>(clang_decl->decl());
  }
  return nullptr;
}

// Exports a specific Carbon class into C++ as a template class specialization.
//
// If the specific class has already been exported, returns the existing C++
// decl.  Otherwise, creates a new C++ class template specialization and
// returns it. Returns nullptr if the class could not be exported and an error
// was diagnosed.
static auto ExportClassSpecificToCpp(
    Context& context, clang::ClassTemplateDecl* class_template_decl,
    SemIR::LocId loc_id, SemIR::ClassType class_type)
    -> clang::ClassTemplateSpecializationDecl* {
  CARBON_CHECK(class_type.specific_id.has_value());

  // Use existing export if possible.
  if (auto* decl = GetExistingExportedClassSpecific(context, class_type)) {
    return decl;
  }

  llvm::SmallVector<clang::TemplateArgument> template_args;
  const auto specific = context.specifics().Get(class_type.specific_id);
  auto specific_args = context.inst_blocks().Get(specific.args_id);
  for (auto specific_arg_inst_id : specific_args) {
    // TODO: also handle non-type args. Such args can't happen here yet, since
    // the `ExportGenericClassToCpp` call above already checks for them.

    // Extract the access type from constrained types.
    SemIR::TypeId specific_arg_type_id = SemIR::TypeId::None;
    if (context.types().IsConstrainedFacetType(
            context.insts().GetAttachedType(specific_arg_inst_id))) {
      specific_arg_type_id = GetFacetAccessType(context, specific_arg_inst_id);
    } else {
      specific_arg_type_id =
          context.types().GetTypeIdForTypeInstId(specific_arg_inst_id);
    }

    auto cpp_type = MapToCppType(context, specific_arg_type_id);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map specific type arg to C++");
      return nullptr;
    }

    template_args.push_back(cpp_type);
  }

  return CreateClassTemplateSpecializationDecl(
      context, class_template_decl, template_args, class_type.class_id,
      class_type.specific_id);
}

auto ExportNameScopeToCpp(Context& context, SemIR::LocId loc_id,
                          SemIR::NameScopeId name_scope_id,
                          SemIR::SpecificId scope_specific_id)
    -> clang::DeclContext* {
  llvm::SmallVector<SemIR::NameScopeId> name_scope_ids_to_create;

  // Walk through the parent scopes, looking for one that's already mapped into
  // C++. We already mapped the package scope to ::Carbon::<PackageName>, so we
  // must find one.
  clang::DeclContext* decl_context = nullptr;
  while (true) {
    // If this name scope was produced by importing a C++ declaration or has
    // already been exported to C++, return the corresponding Clang declaration.
    if (auto* existing_decl_context = GetClangDeclContextForScope(
            context, loc_id, name_scope_id, scope_specific_id)) {
      decl_context = existing_decl_context;
      break;
    }

    // Otherwise, continue to the parent and create a scope for it first.
    name_scope_ids_to_create.push_back(name_scope_id);
    const auto& name_scope = context.name_scopes().Get(name_scope_id);
    if (name_scope.is_imported_package()) {
      // Imported packages are exported as sub-namespaces of `::Carbon`, not of
      // the current package's sub-namespace.
      decl_context = context.cpp_context()->domain().carbon_namespace();
      break;
    }
    name_scope_id = name_scope.parent_scope_id();

    // TODO: What should happen if there's an intervening function scope?
    CARBON_CHECK(
        name_scope_id.has_value(),
        "Reached the top level without finding a scope mapped into C++");
  }

  // Create the name scopes in order, starting from the outermost one.
  while (!name_scope_ids_to_create.empty()) {
    name_scope_id = name_scope_ids_to_create.pop_back_val();

    auto& name_scope = context.name_scopes().Get(name_scope_id);
    bool cache_scope_decl_context = true;

    auto inst_id = name_scope.inst_id();
    auto const_inst_id = context.constant_values().GetConstantInstId(inst_id);
    auto type_inst_id =
        context.types().GetTypeInstId(context.insts().Get(inst_id).type_id());
    if (context.insts().Is<SemIR::Namespace>(const_inst_id)) {
      auto* identifier_info =
          GetClangIdentifierInfo(context, name_scope.name_id());
      if (!identifier_info) {
        // TODO: Handle keyword package names like `Cpp` and `Core`. These can
        // be named from C++ via an alias.
        context.TODO(loc_id, "interop with non-identifier package name");
        return nullptr;
      }

      decl_context =
          ExportNamespaceToCpp(context, decl_context, identifier_info);
    } else if (auto class_type =
                   context.insts().TryGetAs<SemIR::ClassType>(const_inst_id)) {
      const auto& class_info = context.classes().Get(class_type->class_id);
      decl_context = ExportClassToCppInDeclContext(
          context, decl_context, class_info, class_type->specific_id);
      if (!decl_context) {
        return nullptr;
      }
    } else if (auto param_class_type =
                   context.insts().TryGetAs<SemIR::ParameterizedClassType>(
                       type_inst_id)) {
      // Require a specific so that the specialized class can be used for the
      // decl context. The unspecialized template class is only a declaration,
      // not a definition, and can't be used as a decl context.
      CARBON_CHECK(scope_specific_id.has_value());

      const auto& class_info =
          context.classes().Get(param_class_type->class_id);
      auto class_specific_id = CopySpecificToGeneric(
          context, loc_id, scope_specific_id, class_info.generic_id);
      SemIR::ClassType class_type{
          .type_id = SemIR::TypeType::TypeId,
          .class_id = param_class_type->class_id,
          .specific_id = class_specific_id,
      };
      if (auto* existing_decl_context =
              GetExistingExportedClassSpecific(context, class_type)) {
        decl_context = existing_decl_context;
      } else {
        auto* class_template_decl = ExportParameterizedClassToCppInDeclContext(
            context, decl_context, class_type.class_id);
        if (!class_template_decl) {
          return nullptr;
        }
        decl_context = ExportClassSpecificToCpp(context, class_template_decl,
                                                loc_id, class_type);
        if (!decl_context) {
          return nullptr;
        }
      }
      // Do not cache the specialized DeclContext on the unspecialized
      // ParameterizedClassType name scope, as different specializations map to
      // distinct Clang specializations.
      cache_scope_decl_context = false;
    } else {
      context.TODO(loc_id, "non-class non-namespace name scope");
      return nullptr;
    }

    if (cache_scope_decl_context) {
      auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(
          cast<clang::Decl>(decl_context));
      auto clang_decl_id = context.clang_decls().Add(
          {.key = key, .inst_id = name_scope.inst_id()});
      name_scope.set_clang_decl_context_id(clang_decl_id,
                                           /*is_cpp_scope=*/false);
    }

    // Complete the type here to avoid hitting a clang assert later when
    // adding methods.
    if (auto* record_decl =
            llvm::dyn_cast<clang::CXXRecordDecl>(decl_context)) {
      if (!record_decl->isCompleteDefinition()) {
        context.ast_context().getExternalSource()->CompleteType(record_decl);
      }
    }
  }

  if (auto* record_decl = llvm::dyn_cast<clang::CXXRecordDecl>(decl_context);
      record_decl && !record_decl->isBeingDefined()) {
    // We can't use a class as a name scope until it's complete, so we need to
    // ensure it's complete here.
    context.clang_sema().RequireCompleteType(
        GetCppLocation(context, loc_id),
        context.ast_context().getCanonicalTagType(record_decl),
        clang::diag::err_incomplete_member_access);
  }
  return decl_context;
}

auto ExportClassToCpp(Context& context, SemIR::ClassType class_type)
    -> clang::TagDecl* {
  const auto& class_info = context.classes().Get(class_type.class_id);
  SemIR::LocId loc_id(class_info.first_decl_id());

  if (class_type.specific_id.has_value() && class_info.has_parameters()) {
    SemIR::ParameterizedClassType param_class_type{
        .type_id = SemIR::TypeType::TypeId,
        .class_id = class_type.class_id,
        .enclosing_specific_id = SemIR::SpecificId::None,
    };
    auto* class_template_decl =
        ExportParameterizedClassToCpp(context, param_class_type);
    if (!class_template_decl) {
      return nullptr;
    }
    return ExportClassSpecificToCpp(context, class_template_decl, loc_id,
                                    class_type);
  }

  // If this class was produced by importing a C++ declaration or has
  // already been exported to C++, return the corresponding Clang declaration.
  // That could either be a CXXRecordDecl or an EnumDecl.
  if (const auto* clang_decl = context.clang_decls().Lookup(
          class_info.first_decl_id(), class_type.specific_id)) {
    return cast<clang::TagDecl>(clang_decl->decl());
  }

  auto* decl_context = ExportNameScopeToCpp(
      context, loc_id, class_info.parent_scope_id, class_type.specific_id);
  if (!decl_context) {
    return nullptr;
  }
  auto* record_decl = ExportClassToCppInDeclContext(
      context, decl_context, class_info, SemIR::SpecificId::None);

  auto key =
      SemIR::ClangDeclKey::ForNonFunctionDecl(cast<clang::Decl>(record_decl));
  auto clang_decl_id =
      context.clang_decls().Add({.key = key,
                                 .inst_id = class_info.first_decl_id(),
                                 .specific_id = class_type.specific_id});
  // Do not cache the DeclContext on the shared class scope when exporting a
  // specific, as different specializations map to distinct Clang records.
  if (class_info.scope_id.has_value() && !class_type.specific_id.has_value()) {
    // TODO: Record the Carbon class -> clang declaration mapping for incomplete
    // classes too.
    context.name_scopes()
        .Get(class_info.scope_id)
        .set_clang_decl_context_id(clang_decl_id, /*is_cpp_scope=*/false);
  }
  return record_decl;
}

auto ExportAndCompleteClassToCpp(Context& context, SemIR::ClassType class_type)
    -> clang::TagDecl* {
  auto* tag_decl = ExportClassToCpp(context, class_type);
  if (tag_decl && context.cpp_context() &&
      context.ast_context().getExternalSource()) {
    context.ast_context().getExternalSource()->CompleteType(tag_decl);
  }
  return tag_decl;
}

/// Create a Specific for the given generic using the given template args.
///
/// Returns `SemIR::SpecificId::None` if an error occurs.
static auto MakeSpecificForTemplateArgs(
    Context& context, SemIR::LocId loc_id, SemIR::GenericId generic_id,
    llvm::ArrayRef<clang::TemplateArgument> template_args)
    -> SemIR::SpecificId {
  const auto& generic = context.generics().Get(generic_id);

  auto bindings = context.inst_blocks().Get(generic.bindings_id);
  CARBON_CHECK(bindings.size() == template_args.size());

  // Map the `clang::TemplateArgument`s into Carbon types suitable for
  // passing into `MakeSpecific`.
  llvm::SmallVector<SemIR::InstId> specific_arg_ids;
  for (auto [binding_inst_id, clang_template_arg] :
       llvm::zip(bindings, template_args)) {
    auto type_expr =
        ImportCppType(context, loc_id, clang_template_arg.getAsType());
    if (type_expr.type_id == SemIR::ErrorInst::TypeId) {
      return SemIR::SpecificId::None;
    }
    if (!type_expr.type_id.has_value()) {
      context.TODO(loc_id, "failed to import C++ type");
      return SemIR::SpecificId::None;
    }

    auto binding_const_inst_id =
        context.constant_values().GetConstantInstId(binding_inst_id);

    auto arg_inst_id = ConvertToValueOfType(
        context, loc_id, type_expr.inst_id,
        context.insts().Get(binding_const_inst_id).type_id());
    specific_arg_ids.push_back(
        context.constant_values().GetConstantInstId(arg_inst_id));
  }

  return MakeSpecific(context, loc_id, generic_id, specific_arg_ids);
}

auto ExportParameterizedClassToCpp(
    Context& context, SemIR::ParameterizedClassType param_class_type)
    -> clang::ClassTemplateDecl* {
  const auto& class_info = context.classes().Get(param_class_type.class_id);
  SemIR::LocId loc_id(class_info.first_decl_id());
  if (!class_info.generic_id.has_value()) {
    context.TODO(loc_id, "interop with non-generic parameterized class");
    return nullptr;
  }

  // Map the parent scope into the C++ AST.
  auto* decl_context =
      ExportNameScopeToCpp(context, loc_id, class_info.parent_scope_id);
  if (!decl_context) {
    return nullptr;
  }

  return ExportParameterizedClassToCppInDeclContext(context, decl_context,
                                                    param_class_type.class_id);
}

auto ExportClassSpecializationToCpp(
    Context& context, clang::ClassTemplateDecl* class_template_decl,
    llvm::ArrayRef<clang::TemplateArgument> template_args) -> bool {
  // Map from the `clang::ClassTemplateDecl` to the Carbon `ClassDecl`.
  auto clang_decl_id =
      context.clang_decls().LookupId(SemIR::ClangDeclKey(class_template_decl));
  if (clang_decl_id == SemIR::ClangDeclId::None) {
    return false;
  }
  const auto& clang_decl = context.clang_decls().Get(clang_decl_id);
  if (clang_decl.is_imported) {
    return false;
  }
  auto class_decl = context.insts().GetAs<SemIR::ClassDecl>(clang_decl.inst_id);

  const auto& class_info = context.classes().Get(class_decl.class_id);
  SemIR::LocId loc_id(class_info.first_decl_id());

  auto specific_id = MakeSpecificForTemplateArgs(
      context, loc_id, class_info.generic_id, template_args);
  if (specific_id == SemIR::SpecificId::None) {
    return false;
  }

  CreateClassTemplateSpecializationDecl(context, class_template_decl,
                                        template_args, class_decl.class_id,
                                        specific_id);

  return true;
}

static auto SetCppClassMemberAccess(const SemIR::NameScope& class_scope,
                                    SemIR::NameId member_name_id,
                                    clang::Decl* member) -> void {
  auto entry_id = class_scope.Lookup(member_name_id);
  CARBON_CHECK(entry_id.has_value());
  const auto& entry = class_scope.GetEntry(*entry_id);
  member->setAccess(MapToCppAccess(entry.result.access_kind()));
}

// Creates a `clang::FieldDecl` for a Carbon class field. Returns
// nullptr if an error occurs.
static auto CreateCppFieldDecl(Context& context,
                               const SemIR::NameScope& class_scope,
                               clang::CXXRecordDecl* record_decl,
                               SemIR::InstId field_inst_id,
                               const SemIR::FieldDecl& field_decl,
                               SemIR::SpecificId specific_id)
    -> clang::FieldDecl* {
  // Get the field's C++ type.
  auto unbound_element_type = context.types().GetAs<SemIR::UnboundElementType>(
      SemIR::GetTypeOfInstInSpecific(context.sem_ir(), specific_id,
                                     field_inst_id));
  auto cpp_type =
      MapToCppType(context, context.types().GetTypeIdForTypeInstId(
                                unbound_element_type.element_type_inst_id));
  if (cpp_type.isNull()) {
    context.TODO(field_inst_id, "failed to map Carbon type to C++");
    return nullptr;
  }

  auto clang_loc = GetCppLocation(context, SemIR::LocId(field_inst_id));
  bool invalid = false;

  // The field is required to have a complete type in the Clang AST, not just in
  // SemIR.
  if (context.clang_sema().RequireCompleteSizedType(
          clang_loc, cpp_type, clang::diag::err_field_incomplete_or_sizeless)) {
    // Follow Clang in marking the class as invalid if it contains a field with
    // an incomplete type. In Clang this prevents record layout; it's unclear if
    // it's necessary for us.
    record_decl->setInvalidDecl();
    invalid = true;
  }

  // Get the field's C++ identifier.
  const auto& field = context.fields().Get(field_decl.field_id);
  auto* identifier_info = GetClangIdentifierInfo(context, field.name_id);
  CARBON_CHECK(identifier_info, "field with non-identifier name {0}",
               field.name_id);

  // Create the `clang::FieldDecl`.
  auto* cpp_field_decl = clang::FieldDecl::Create(
      context.ast_context(), record_decl, /*StartLoc=*/clang_loc,
      /*IdLoc=*/clang_loc, identifier_info, cpp_type, /*TInfo=*/nullptr,
      /*BW=*/nullptr,
      /*Mutable=*/true, clang::ICIS_NoInit);
  cpp_field_decl->setInvalidDecl(invalid);

  SetCppClassMemberAccess(class_scope, field.name_id, cpp_field_decl);

  record_decl->addHiddenDecl(cpp_field_decl);

  return cpp_field_decl;
}

// Create an invalid `clang::FieldDecl`. This is only used as an error marker
// to indicate that a Carbon field has already been unsuccessfully exported.
static auto CreateInvalidFieldDecl(Context& context,
                                   clang::DeclContext* decl_context)
    -> clang::FieldDecl* {
  clang::SourceLocation clang_loc;
  auto* identifier_info =
      context.clang_sema().getPreprocessor().getIdentifierInfo("invalid_field");
  auto cpp_type = context.ast_context().IntTy;
  auto* field_decl = clang::FieldDecl::Create(
      context.ast_context(), decl_context, /*StartLoc=*/clang_loc,
      /*IdLoc=*/clang_loc, identifier_info, cpp_type, /*TInfo=*/nullptr,
      /*BW=*/nullptr,
      /*Mutable=*/true, clang::ICIS_NoInit);
  field_decl->setInvalidDecl();
  return field_decl;
}

auto ExportAllFieldsToCpp(Context& context,
                          SemIR::TypeInstId class_type_inst_id) -> void {
  auto class_type = context.insts().GetAs<SemIR::ClassType>(class_type_inst_id);
  auto& class_info = context.classes().Get(class_type.class_id);

  const auto& class_scope = context.name_scopes().Get(class_info.scope_id);

  for (const auto& struct_field : class_info.GetStructTypeFields(
           context.sem_ir(), class_type.specific_id)) {
    auto class_field =
        LookupClassFieldByStructField(context, class_scope, struct_field);
    if (!class_field) {
      continue;
    }

    // Return early if the field is already exported. Since fields are always
    // exported as a group, this indicates all fields have been exported so
    // there's no need to continue to the rest.
    if (context.clang_decls().Lookup(class_field->inst_id,
                                     class_type.specific_id)) {
      return;
    }

    // Get the field's record decl.
    const auto* clang_decl = context.clang_decls().Lookup(
        class_info.first_decl_id(), class_type.specific_id);
    auto* record_decl = llvm::cast<clang::CXXRecordDecl>(clang_decl->decl());

    auto* cpp_field_decl = CreateCppFieldDecl(
        context, class_scope, record_decl, class_field->inst_id,
        class_field->inst, class_type.specific_id);

    // If the field cannot be exported, create an invalid `FieldDecl` to store
    // in `clang_decls`. This marks the field as unsuccessfully exported, so
    // that we know not to attempt export again (which could create duplicate
    // error diagnostics).
    if (!cpp_field_decl) {
      cpp_field_decl = CreateInvalidFieldDecl(context, record_decl);
    }

    // Create and store the `ClangDeclId`.
    auto key = SemIR::ClangDeclKey::ForNonFunctionDecl(cpp_field_decl);
    context.clang_decls().Add({.key = key,
                               .inst_id = class_field->inst_id,
                               .specific_id = class_type.specific_id});
  }
}

auto ExportFieldToCpp(Context& context, SemIR::InstId field_inst_id,
                      SemIR::FieldDecl field_decl,
                      SemIR::SpecificId specific_id) -> clang::FieldDecl* {
  if (field_decl.type_id == SemIR::ErrorInst::TypeId) {
    return nullptr;
  }

  // Get the `SemIR::Class` that contains the `field_decl`.
  auto unbound_element_type =
      context.types().GetAs<SemIR::UnboundElementType>(field_decl.type_id);
  SemIR::TypeId class_type_id = context.types().GetTypeIdForTypeInstId(
      unbound_element_type.class_type_inst_id);
  auto class_type = context.types().GetAs<SemIR::ClassType>(class_type_id);

  // If the class's fields haven't already been exported, do so now.
  auto class_type_inst_id =
      GetClassTypeInstId(context, class_type.class_id, specific_id);
  ExportAllFieldsToCpp(context, class_type_inst_id);

  // Get the exported `clang::FieldDecl`. Exported fields are keyed by the
  // `FieldDecl` instruction, but `field_inst_id` is an import ref if the field
  // was imported, so look up the instruction it resolves to.
  if (const auto* clang_decl = context.clang_decls().Lookup(
          context.constant_values().GetConstantInstId(field_inst_id),
          specific_id)) {
    if (!clang_decl->decl()->isInvalidDecl()) {
      return cast<clang::FieldDecl>(clang_decl->decl());
    }
  }
  return nullptr;
}

namespace {
struct FunctionInfo {
  struct Param {
    // Construct a `Param`. The `type_id` will be set to the type of the
    // parameter's scrutinee. If `specific_id` is not `None`, the type of the
    // parameter's scrutinee inside the specific will be used.
    Param(Context& context, SemIR::InstId param_inst_id,
          SemIR::SpecificId specific_id,
          SemIR::ConstantId default_value_const_id)
        : pattern_inst_id(param_inst_id),
          type_id(
              GetScrutineeTypeInSpecific(context, param_inst_id, specific_id)),
          kind(GetParamPatternKind(context, param_inst_id)),
          default_value_const_id(default_value_const_id) {}

    // The parameter's pattern type.
    SemIR::InstId pattern_inst_id;

    // Type of the parameter's scrutinee.
    SemIR::TypeId type_id;

    // Kind of the parameter pattern.
    ParamPatternKind kind;

    // ConstantId for a default value for the pattern, if specified, or `None`
    // if the parameter pattern has no default value.
    SemIR::ConstantId default_value_const_id;
  };

  explicit FunctionInfo(Context& context, SemIR::FunctionId function_id,
                        SemIR::SpecificId specific_id,
                        SemIR::SpecificId scope_specific_id,
                        const SemIR::Function& function,
                        clang::DeclContext* decl_context,
                        bool export_as_constructor)
      : function_id(function_id),
        specific_id(specific_id),
        scope_specific_id(scope_specific_id),
        function(function),
        decl_context(decl_context),
        return_type_id(
            function.GetDeclaredReturnType(context.sem_ir(), specific_id)),
        export_as_constructor(export_as_constructor) {
    auto function_params =
        context.inst_blocks().Get(function.call_param_patterns_id);
    const auto& ranges = function.call_param_ranges;
    auto explicit_begin = ranges.explicit_begin().index;
    auto param_start = explicit_begin;

    // Get the function's `self` parameter, if present. `self` is the first
    // explicit call parameter. (The lowered call parameters are leaf patterns
    // without binding names, so we rely on `self_param_id` and the positional
    // convention rather than inspecting the pattern.)
    if (function.self_param_id.has_value()) {
      CARBON_CHECK(param_start != ranges.explicit_end().index);
      self_param = Param(context, function_params[param_start], specific_id,
                         SemIR::ConstantId::None);
      ++param_start;
    }

    auto param_patterns =
        context.inst_blocks().GetOrEmpty(function.param_patterns_id);
    // The remaining explicit parameters are the caller-provided arguments.
    for (auto i = param_start; i != ranges.explicit_end().index; ++i) {
      // We only calculated default values for the explicit parameters, so
      // we need to adjust the index within `parameter_defaults` by any elements
      // in `function_params` that may have preceded them.
      auto default_value_const_id =
          ExtractParameterDefault(context, param_patterns[i - explicit_begin]);
      explicit_params.push_back(Param(context, function_params[i], specific_id,
                                      default_value_const_id));
    }
  }

  // Get the `StorageClass` to use for `CXXMethodDecl`s.
  auto GetStorageClass() const -> clang::StorageClass {
    if (self_param) {
      return clang::SC_None;
    } else {
      return clang::SC_Static;
    }
  }

  // Get the `self` param type, or `None` if the function does not have
  // a `self` param.
  auto GetSelfTypeId() const -> SemIR::TypeId {
    if (self_param) {
      return self_param->type_id;
    }
    return SemIR::TypeId::None;
  }

  // Get the identifier that names this function. Only functions declared in
  // Carbon are exported, and a Carbon declaration always names its function
  // with an identifier.
  auto GetIdentifier(Context& context) const -> clang::IdentifierInfo* {
    auto* identifier_info = GetClangIdentifierInfo(context, function.name_id);
    CARBON_CHECK(identifier_info, "non-identifier function name {0}",
                 function.name_id);
    return identifier_info;
  }

  // Get the clang::DeclarationName of this function's C++ counterpart.
  auto GetCppName(Context& context) const -> clang::DeclarationName {
    if (export_as_constructor) {
      auto* record_decl = cast<clang::CXXRecordDecl>(decl_context);
      return context.ast_context().DeclarationNames.getCXXConstructorName(
          context.ast_context().getCanonicalTagType(record_decl));
    }
    return GetIdentifier(context);
  }

  SemIR::FunctionId function_id;
  SemIR::SpecificId specific_id;
  SemIR::SpecificId scope_specific_id;
  const SemIR::Function& function;

  // Parent scope in the C++ AST where a C++ thunk for this function can
  // be created. If the function is a method or constructor, this will be a
  // `CXXRecordDecl`.
  clang::DeclContext* decl_context;

  // For each of the function's explicit parameters, the scrutinee type
  // and whether the parameter is a reference.
  llvm::SmallVector<Param> explicit_params;

  // Return type of the function.
  SemIR::TypeId return_type_id;

  // For methods, the type of `self` and whether it is a reference. If
  // the function does not have a `self` parameter, this is `nullopt`.
  std::optional<Param> self_param;

  // Whether this function should be exported as a C++ constructor.
  bool export_as_constructor;
};
}  // namespace

// Converts a Carbon parameter type to the parameter type that should be used
// for the C++ declaration of the Carbon -> Carbon thunk.
static auto MapToCppThunkParamType(Context& context, SemIR::TypeId type_id,
                                   bool pass_by_value = false)
    -> clang::QualType {
  auto cpp_type = MapToCppType(context, type_id);
  if (cpp_type.isNull() || pass_by_value) {
    return cpp_type;
  }
  // The function exposed to C++ may have a `const&` parameter type for a value
  // parameter. Always use a const reference here so we accept the argument,
  // even though we might not need the `const`.
  return context.ast_context().getLValueReferenceType(
      context.ast_context().getConstType(cpp_type));
}

// Build FunctionInfo for an export of the given Carbon function. Exports the
// name scope if necessary. Returns `nullopt` if an error was diagnosed.
static auto BuildFunctionInfo(Context& context, SemIR::LocId loc_id,
                              SemIR::FunctionId callee_function_id,
                              SemIR::SpecificId callee_specific_id,
                              SemIR::SpecificId scope_specific_id)
    -> std::optional<FunctionInfo> {
  const SemIR::Function& callee = context.functions().Get(callee_function_id);

  // Map the parent scope into the C++ AST.
  auto* decl_context = ExportNameScopeToCpp(
      context, loc_id, callee.parent_scope_id, scope_specific_id);
  if (!decl_context) {
    return std::nullopt;
  }

  bool export_as_constructor = false;
  const auto& parent_scope = context.name_scopes().Get(callee.parent_scope_id);
  if (auto class_decl =
          context.insts().TryGetAs<SemIR::ClassDecl>(parent_scope.inst_id())) {
    auto& class_info = context.classes().Get(class_decl->class_id);
    if (class_info.name_id == callee.name_id) {
      // If the function's name matches the name of the enclosing class,
      // we can't export it as an ordinary function, so from this point on
      // if we can't export it as a constructor we can't export it at all.
      //
      // TODO: figure out a way to provide good diagnostics in this situation.
      // Ideally we'd only diagnose if the user actually tries to call it,
      // because it's perfectly valid as Carbon code, but it's not clear how
      // to do that.
      //
      // TODO: some impl functions should also be exported as constructors
      // (e.g. `Core.Copy.Op`). Figure out how to avoid colliding with those
      // here.
      if (callee.self_param_id != SemIR::InstId::None) {
        return std::nullopt;
      }
      if (!context.insts().Is<SemIR::InitForm>(
              callee.GetDeclaredReturnForm(context.sem_ir()))) {
        return std::nullopt;
      }
      auto class_type_id =
          GetClassType(context, class_decl->class_id, SemIR::SpecificId::None);
      auto return_type_id =
          context.types().GetTypeIdForTypeInstId(callee.return_type_inst_id);
      if (class_type_id != return_type_id) {
        return std::nullopt;
      }
      // TODO figure out how to deal with explicit generic parameters.
      export_as_constructor = true;
    }
  }

  return FunctionInfo(context, callee_function_id, callee_specific_id,
                      scope_specific_id, callee, decl_context,
                      export_as_constructor);
}

// Synthesizes a global variable with a value of `value_id` and exports it to
// clang. To generate a unique name, `parameter_index` should be the index of
// the parameter within the function. `pattern_id` is the parameter pattern.
// Returns a `clang::Expr*` suitable for conversion into an argument default
// value to provide to clang, or `nullptr` if `value_id` is None.
static auto BuildDefaultValueExpr(Context& context, SemIR::LocId loc_id,
                                  const FunctionInfo& target,
                                  int32_t parameter_index,
                                  SemIR::InstId pattern_id,
                                  SemIR::ConstantId value_id) -> clang::Expr* {
  if (!value_id.has_value()) {
    return nullptr;
  }

  // Generic function decls must provide an evaluated context for synthesis
  // of these default values.
  CARBON_CHECK(!context.clang_sema().isUnevaluatedContext());

  // Synthesize a global variable, initialized to the default value, for export
  // to C++.
  // TODO: making the mangler is expensive, we should cache and reuse it.
  SemIR::Mangler mangler(context.sem_ir(), context.total_ir_count(),
                         context.mangle_string_fingerprint());
  auto mangled_fn_name = mangler.Mangle(target.function_id, target.specific_id);
  llvm::SmallString<64> var_name = llvm::formatv(
      "__carbon_default_value_{}_{}", mangled_fn_name, parameter_index);

  // We should not be exporting the same variable twice.
  CARBON_CHECK(!context.identifiers().Lookup(var_name).has_value());

  auto& ident = context.ast_context().Idents.get(var_name);
  auto name_id =
      SemIR::NameId::ForIdentifier(context.identifiers().Add(ident.getName()));

  // First we synthesize the variable definition by creating an EntityName from
  // the generated name stored in `var_name`. We want to generate a
  // `SemIR::VarStorage` instruction in the `InstBlockId::ExtraGlobalVariables`
  // special block. During lowering this block is scanned for `VarStorage`
  // instructions, and each one encountered is exported as a global variable
  // with the associated typed storage.
  auto pattern_type_id = context.insts().Get(pattern_id).type_id();

  // TODO: we are not storing the original TypeInstIds of the parameter patterns
  // with the function, so the location of those instructions are lost in this
  // entity. If we ever need to know that location (e.g. for diagnostics), we
  // will need to preserve them with functions and then pipe that through here.
  SemIR::EntityName entity_name = {
      .name_id = name_id,
      .parent_scope_id = SemIR::NameScopeId::Package,
      .type_inst_id = context.types().GetTypeInstId(pattern_type_id),
  };

  auto entity_name_id = context.entity_names().AddCanonical(entity_name);

  auto binding_pattern_id = AddInstInNoBlock<SemIR::RefBindingPattern>(
      context, loc_id,
      {.type_id = pattern_type_id, .entity_name_id = entity_name_id});
  context.extra_global_variables().push_back(binding_pattern_id);

  auto var_pattern_id = AddInstInNoBlock(
      context, SemIR::LocIdAndInst::RuntimeVerified(
                   context.sem_ir(), loc_id,
                   SemIR::VarPattern({.type_id = pattern_type_id,
                                      .subpattern_id = binding_pattern_id})));
  context.extra_global_variables().push_back(var_pattern_id);
  // Note that as this is a global variable, we will not be pushing any cleanup
  // instructions.
  auto var_storage_id = AddInstInNoBlock(
      context,
      SemIR::LocIdAndInst(
          loc_id, SemIR::VarStorage({.type_id = ExtractScrutineeType(
                                         context.sem_ir(), pattern_type_id),
                                     .pattern_id = var_pattern_id})));
  context.extra_global_variables().push_back(var_storage_id);

  // Add the variable initialization commands to the global initialization
  // section so that it will have its value set before being referenced by the
  // C++ code. Because we are exporting variables (vs. constants), we don't
  // export the value of that default value, only the location of the global
  // storage for that value. As a result, we must add instructions to
  // the global initialization table to actually initialize that storage
  // at binary startup time, so that when the C++ code dereferences
  // it, the value is correct.
  context.global_init().Resume();
  auto init_id = InitializeExisting(
      context, loc_id, var_storage_id,
      context.constant_values().GetInstId(value_id), /*for_return=*/false);
  AddInst<SemIR::Assign>(context, loc_id,
                         {.lhs_id = var_storage_id, .rhs_id = init_id});
  context.global_init().Suspend();

  auto* var_decl =
      ExportVarToCpp(context, var_storage_id,
                     context.insts().GetAs<SemIR::VarStorage>(var_storage_id));
  auto decl_ref_expr = context.clang_sema().BuildDeclarationNameExpr(
      clang::CXXScopeSpec(),
      clang::DeclarationNameInfo(var_decl->getDeclName(),
                                 clang::SourceLocation()),
      var_decl);
  return decl_ref_expr.get();
}

// Create a `clang::FunctionDecl` with the given parameter types and
// return type.
//
// The function's name will match the one referenced by `function_name_id`,
// and the function will be added to the given `decl_context`. If provided,
// `default_value_exprs` must be index-aligned with `param_types`, and at every
// index must have either a `clang::Expr*` suitable for use as a default value
// for that parameter, or `nullptr` if no default value is specified.
static auto BuildCppFunctionDecl(
    Context& context, clang::DeclContext* decl_context, SemIR::LocId loc_id,
    clang::DeclarationName declaration_name,
    clang::ArrayRef<clang::QualType> param_types,
    std::optional<clang::ArrayRef<clang::Expr*>> default_value_exprs,
    clang::QualType return_type, bool export_as_constructor)
    -> clang::FunctionDecl* {
  CARBON_CHECK(!default_value_exprs.has_value() ||
               default_value_exprs->size() == param_types.size());
  auto clang_loc = GetCppLocation(context, loc_id);

  auto cpp_function_type = context.ast_context().getFunctionType(
      return_type, param_types, clang::FunctionProtoType::ExtProtoInfo());

  auto* tinfo = context.ast_context().getTrivialTypeSourceInfo(
      cpp_function_type, clang_loc);
  clang::FunctionDecl* function_decl;
  if (export_as_constructor) {
    auto* record_decl = cast<clang::CXXRecordDecl>(decl_context);
    function_decl = clang::CXXConstructorDecl::Create(
        context.ast_context(), record_decl, /*StartLoc=*/clang_loc,
        clang::DeclarationNameInfo{declaration_name, clang_loc},
        cpp_function_type, tinfo,
        clang::ExplicitSpecifier{nullptr,
                                 clang::ExplicitSpecKind::ResolvedTrue},
        /*UsesFPIntrin=*/false,
        /*isInline=*/false, /*isImplicitlyDeclared=*/false,
        clang::ConstexprSpecKind::Unspecified);
  } else {
    function_decl = clang::FunctionDecl::Create(
        context.ast_context(), decl_context,
        /*StartLoc=*/clang_loc, /*NLoc=*/clang_loc, declaration_name,
        cpp_function_type, tinfo, clang::SC_Extern);
  }

  // Build parameter decls.
  llvm::SmallVector<clang::ParmVarDecl*> param_var_decls;
  for (auto [i, type] : llvm::enumerate(param_types)) {
    auto* param_tinfo =
        context.ast_context().getTrivialTypeSourceInfo(type, clang_loc);
    clang::ParmVarDecl* param = clang::ParmVarDecl::Create(
        context.ast_context(), function_decl, /*StartLoc=*/clang_loc,
        /*IdLoc=*/clang_loc, /*Id=*/nullptr, type, param_tinfo, clang::SC_None,
        /*DefArg=*/nullptr);
    auto* default_value_expr =
        default_value_exprs ? default_value_exprs.value()[i] : nullptr;
    if (default_value_expr) {
      auto converted_result = context.clang_sema().ConvertParamDefaultArgument(
          param, default_value_expr, clang_loc);
      CARBON_CHECK(!converted_result.isInvalid());
      context.clang_sema().SetParamDefaultArgument(
          param, converted_result.get(), clang_loc);
    }
    param_var_decls.push_back(param);
  }
  function_decl->setParams(param_var_decls);

  return function_decl;
}

// Create a `clang::FunctionDecl` for the given Carbon function. This
// can be used to call the Carbon function from C++. The Carbon
// function's ABI must be compatible with C++.
//
// The resulting decl is used to allow a generated C++ function to call
// a generated Carbon function.
static auto BuildCppFunctionDeclForNonGenericCarbonFn(Context& context,
                                                      SemIR::LocId loc_id,
                                                      FunctionInfo target)
    -> clang::FunctionDecl* {
  CARBON_CHECK(!target.function.generic_id.has_value());

  // Get parameters types.
  llvm::SmallVector<clang::QualType> cpp_param_types;
  if (target.self_param) {
    auto cpp_type = MapToCppThunkParamType(context, target.self_param->type_id);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon self type to C++");
      return nullptr;
    }
    cpp_param_types.push_back(cpp_type);
  }
  // For constructors, the first Carbon parameter is the object being
  // constructed, which is not explicitly declared in C++.
  llvm::ArrayRef<FunctionInfo::Param> params_to_map = target.explicit_params;
  if (target.export_as_constructor) {
    params_to_map = params_to_map.drop_front();
  }
  for (const auto& param : params_to_map) {
    auto cpp_type = MapToCppThunkParamType(
        context, param.type_id, param.kind == ParamPatternKind::Value);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon type to C++");
      return nullptr;
    }
    cpp_param_types.push_back(cpp_type);
  }

  CARBON_CHECK(target.function.return_type_inst_id == SemIR::TypeInstId::None);
  auto cpp_return_type = context.ast_context().VoidTy;

  auto* decl_context = target.export_as_constructor
                           ? target.decl_context
                           : context.ast_context().getTranslationUnitDecl();
  auto* function_decl = BuildCppFunctionDecl(
      context, decl_context, loc_id, target.GetCppName(context),
      cpp_param_types, std::nullopt, cpp_return_type,
      target.export_as_constructor);

  // Mangle the function name and attach it to the `FunctionDecl`.
  SemIR::Mangler m(context.sem_ir(), context.total_ir_count(),
                   context.mangle_string_fingerprint());
  std::string mangled_name =
      m.MangleWithPlatform(target.function_id, SemIR::SpecificId::None);
  function_decl->addAttr(
      clang::AsmLabelAttr::Create(context.ast_context(), mangled_name));

  return function_decl;
}

// Create a `clang::FunctionDecl` for the given generic Carbon function.
//
// The `clang::FunctionDecl` created here is only used as a function template
// decl. Only specializations of this function template decl are called
// directly, so the ABI of this function decl is irrelevant.
static auto BuildCppFunctionDeclForGenericCarbonFn(Context& context,
                                                   SemIR::LocId loc_id,
                                                   FunctionInfo callee)
    -> clang::FunctionDecl* {
  CARBON_CHECK(callee.function.generic_id.has_value());

  // Get parameters types.
  //
  // TODO: currently this matches the behavior of
  // BuildCppFunctionDeclForNonGenericCarbonFn, but for templates the ABI is
  // irrelevant, and the parameter should instead map to something that will
  // guide C++ template argument deduction into doing the right thing.
  llvm::SmallVector<clang::QualType> cpp_param_types;
  llvm::SmallVector<clang::Expr*> cpp_default_values;
  if (callee.self_param) {
    auto cpp_type = MapToCppThunkParamType(context, callee.self_param->type_id);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon self type to C++");
      return nullptr;
    }
    cpp_param_types.push_back(cpp_type);
    cpp_default_values.push_back(nullptr);
  }
  for (auto [i, param] : llvm::enumerate(callee.explicit_params)) {
    auto cpp_type = MapToCppThunkParamType(context, param.type_id);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon type to C++");
      return nullptr;
    }
    cpp_param_types.push_back(cpp_type);
    cpp_default_values.push_back(
        BuildDefaultValueExpr(context, loc_id, callee, i, param.pattern_inst_id,
                              param.default_value_const_id));
  }

  clang::QualType cpp_return_type = context.ast_context().VoidTy;
  if (callee.return_type_id.has_value()) {
    cpp_return_type = MapToCppType(context, callee.return_type_id);
    if (cpp_return_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon return type to C++");
      return nullptr;
    }
  }

  // TODO: provide the decl context corresponding to the Carbon generic
  // function.
  auto* decl_context = callee.export_as_constructor
                           ? callee.decl_context
                           : context.ast_context().getTranslationUnitDecl();
  return BuildCppFunctionDecl(context, decl_context, loc_id,
                              callee.GetCppName(context), cpp_param_types,
                              cpp_default_values, cpp_return_type,
                              callee.export_as_constructor);
}

// Returns whether the given Carbon parameter should be passed as a C++ const
// reference.
static auto PassAsConstRef(Context& /*context*/,
                           const FunctionInfo::Param& param,
                           clang::QualType cpp_type) -> bool {
  // Use pass-by-const-ref for value parameters of array type.
  // TODO: Should we do this for value parameters of any type that uses a
  // pointer value representation?
  return param.kind == ParamPatternKind::Value && cpp_type->isArrayType();
}

// Converts a Carbon parameter type to the parameter type that should be exposed
// to C++ callers.
static auto MapToCppParamType(Context& context, SemIR::LocId loc_id,
                              const FunctionInfo::Param& param)
    -> clang::QualType {
  auto cpp_type = MapToCppType(context, param.type_id);
  if (cpp_type.isNull()) {
    return clang::QualType();
  }
  if (param.kind == Check::ParamPatternKind::Ref) {
    cpp_type = context.ast_context().getLValueReferenceType(cpp_type);
  } else if (PassAsConstRef(context, param, cpp_type)) {
    cpp_type = context.ast_context().getLValueReferenceType(
        context.ast_context().getConstType(cpp_type));
  } else if (cpp_type->isArrayType()) {
    // C++ doesn't support passing arrays by value.
    context.TODO(loc_id, "by-var array parameter");
    return clang::QualType();
  }
  return cpp_type;
}

// Returns the C++ function type (`clang::FunctionProtoType`) to use for a C++
// thunk calling a Carbon function.
static auto BuildCppToCarbonThunkFunctionType(Context& context,
                                              SemIR::LocId loc_id,
                                              const FunctionInfo& target)
    -> const clang::FunctionProtoType* {
  llvm::SmallVector<clang::QualType> thunk_param_types;
  thunk_param_types.reserve(target.explicit_params.size());
  for (auto param : target.explicit_params) {
    auto cpp_type = MapToCppParamType(context, loc_id, param);
    if (cpp_type.isNull()) {
      context.TODO(loc_id, "failed to map C++ type to Carbon");
      return nullptr;
    }
    thunk_param_types.push_back(cpp_type);
  }

  // Get the C++ return type (this corresponds to the return type of the
  // target Carbon function).
  clang::QualType cpp_return_type = context.ast_context().VoidTy;
  if (!target.export_as_constructor &&
      (target.return_type_id != SemIR::TypeId::None)) {
    cpp_return_type = MapToCppType(context, target.return_type_id);
    if (cpp_return_type.isNull()) {
      context.TODO(loc_id, "failed to map Carbon return type to C++ type");
      return nullptr;
    }
    if (cpp_return_type->isArrayType()) {
      // C++ doesn't support returning arrays by value.
      context.TODO(loc_id, "array return type");
      return nullptr;
    }
  }

  auto ext_proto_info = clang::FunctionProtoType::ExtProtoInfo();
  if (target.self_param) {
    if (target.self_param->kind == ParamPatternKind::Ref) {
      ext_proto_info.RefQualifier = clang::RQ_LValue;
    } else {
      // A method with `self` doesn't modify the object, so export it as
      // `const`. Unlike `ref self`, `self` doesn't require a reference
      // expression, so no ref-qualifier is added.
      ext_proto_info.TypeQuals.addConst();
    }
  }
  return context.ast_context()
      .getFunctionType(cpp_return_type, thunk_param_types, ext_proto_info)
      ->getAs<clang::FunctionProtoType>();
}

// Look up the `SemIR::Class` associated with a `clang::Decl`. The mapping is
// required to exist.
static auto GetClassInfoForClangDecl(Context& context, clang::Decl* decl)
    -> const SemIR::Class& {
  auto clang_decl_id = context.clang_decls().LookupId(
      SemIR::ClangDeclKey::ForNonFunctionDecl(decl));
  const auto& clang_decl = context.clang_decls().Get(clang_decl_id);
  auto class_decl = context.insts().GetAs<SemIR::ClassDecl>(clang_decl.inst_id);
  return context.classes().Get(class_decl.class_id);
}

// Create the declaration of the C++ thunk.
static auto BuildCppToCarbonThunkDecl(Context& context, SemIR::LocId loc_id,
                                      const FunctionInfo& target,
                                      clang::DeclarationName thunk_name)
    -> clang::FunctionDecl* {
  clang::ASTContext& ast_context = context.ast_context();

  auto clang_loc = GetCppLocation(context, loc_id);

  // If the signature was imported from C++, use that declaration to form the
  // parameter types rather than (lossily) re-exporting the Carbon signature
  // back to C++.
  const clang::FunctionProtoType* thunk_function_type = nullptr;
  if (auto thunk_id = target.function.thunk_id(); thunk_id.has_value()) {
    const auto& thunk = context.thunks().Get(thunk_id);
    const auto& thunk_signature = context.functions().Get(thunk.signature_id);
    if (const auto* clang_decl =
            context.clang_decls().Lookup(thunk_signature.first_decl_id())) {
      thunk_function_type = cast<clang::FunctionDecl>(clang_decl->decl())
                                ->getType()
                                ->getAs<clang::FunctionProtoType>();
    }
  }
  if (!thunk_function_type) {
    thunk_function_type =
        BuildCppToCarbonThunkFunctionType(context, loc_id, target);
    if (!thunk_function_type) {
      return nullptr;
    }
  }

  clang::DeclarationNameInfo name_info(thunk_name, clang_loc);
  clang::QualType thunk_qual_type(thunk_function_type, 0);
  auto* tinfo =
      ast_context.getTrivialTypeSourceInfo(thunk_qual_type, clang_loc);

  bool uses_fp_intrin = false;
  bool inline_specified = true;
  auto constexpr_kind = clang::ConstexprSpecKind::Unspecified;
  auto trailing_requires_clause = clang::AssociatedConstraint();

  clang::FunctionDecl* thunk_function_decl = nullptr;
  if (auto* parent_class =
          dyn_cast<clang::CXXRecordDecl>(target.decl_context)) {
    if (target.export_as_constructor) {
      thunk_function_decl = clang::CXXConstructorDecl::Create(
          ast_context, parent_class, clang_loc, name_info, thunk_qual_type,
          tinfo,
          clang::ExplicitSpecifier{nullptr,
                                   clang::ExplicitSpecKind::ResolvedTrue},
          uses_fp_intrin, inline_specified, /* isImplicitlyDeclared= */ false,
          constexpr_kind);
    } else {
      thunk_function_decl = clang::CXXMethodDecl::Create(
          ast_context, parent_class, clang_loc, name_info, thunk_qual_type,
          tinfo, target.GetStorageClass(), uses_fp_intrin, inline_specified,
          constexpr_kind, clang_loc, trailing_requires_clause);
    }

    // Map Carbon access to C++ access.
    const auto& class_info = GetClassInfoForClangDecl(context, parent_class);
    const auto& class_scope = context.name_scopes().Get(class_info.scope_id);
    SetCppClassMemberAccess(class_scope, target.function.name_id,
                            thunk_function_decl);

    // Carbon overriders are non-virtual in C++; only the corresponding thunk is
    // virtual.
    thunk_function_decl->setVirtualAsWritten(
        target.function.virtual_modifier !=
            SemIR::Function::VirtualModifier::None &&
        target.function.virtual_modifier !=
            SemIR::Function::VirtualModifier::Override);
    if (target.function.virtual_modifier ==
        SemIR::Function::VirtualModifier::Abstract) {
      cast<clang::CXXMethodDecl>(thunk_function_decl)->setIsPureVirtual(true);
    }
  } else {
    thunk_function_decl = clang::FunctionDecl::Create(
        ast_context, target.decl_context, clang_loc, name_info, thunk_qual_type,
        tinfo, clang::SC_None, uses_fp_intrin, inline_specified,
        /*hasWrittenPrototype=*/true, constexpr_kind, trailing_requires_clause);
  }

  llvm::SmallVector<clang::ParmVarDecl*> param_var_decls;
  for (auto [i, type] : llvm::enumerate(thunk_function_type->param_types())) {
    const auto& param = target.explicit_params[i];
    clang::ParmVarDecl* thunk_param = clang::ParmVarDecl::Create(
        ast_context, thunk_function_decl, /*StartLoc=*/clang_loc,
        /*IdLoc=*/clang_loc, /*Id=*/nullptr, type,
        /*TInfo=*/nullptr, clang::SC_None, /*DefArg=*/nullptr);
    if (param.default_value_const_id.has_value()) {
      clang::Sema& sema = context.clang_sema();
      clang::Sema::ContextRAII context_raii(sema, thunk_function_decl);
      // Ensure that the evaluation context is not `Unevaluated`, as that
      // would cause code generation to fail.
      clang::EnterExpressionEvaluationContext evaluated(
          sema, clang::Sema::ExpressionEvaluationContext::PotentiallyEvaluated);
      auto* default_value_expr = BuildDefaultValueExpr(
          context, loc_id, target, i, param.pattern_inst_id,
          param.default_value_const_id);
      auto converted_result = context.clang_sema().ConvertParamDefaultArgument(
          thunk_param, default_value_expr, clang_loc);
      CARBON_CHECK(!converted_result.isInvalid());
      context.clang_sema().SetParamDefaultArgument(
          thunk_param, converted_result.get(), clang_loc);
    }
    param_var_decls.push_back(thunk_param);
  }
  thunk_function_decl->setParams(param_var_decls);
  target.decl_context->addHiddenDecl(thunk_function_decl);

  // Force the thunk to be inlined and discarded.
  thunk_function_decl->addAttr(
      clang::AlwaysInlineAttr::CreateImplicit(ast_context));
  thunk_function_decl->addAttr(
      clang::InternalLinkageAttr::CreateImplicit(ast_context));

  return thunk_function_decl;
}

// Get an expr for accessing `this` in a method.
static auto GetThisArg(clang::Sema& sema, clang::SourceLocation clang_loc,
                       const clang::CXXMethodDecl* method_decl)
    -> clang::Expr* {
  // These pick up the method's `const` qualifier, if any.
  clang::QualType class_type = method_decl->getFunctionObjectParameterType();
  auto* this_expr = sema.BuildCXXThisExpr(clang_loc, method_decl->getThisType(),
                                          /*IsImplicit=*/true);
  return clang::UnaryOperator::Create(
      sema.getASTContext(), this_expr, clang::UO_Deref, class_type,
      clang::ExprValueKind::VK_LValue, clang::ExprObjectKind::OK_Ordinary,
      clang_loc, /*CanOverflow=*/false, clang::FPOptionsOverride());
}

// Create the body of a C++ thunk that calls a Carbon thunk. Clang converts
// each argument to the corresponding declared parameter type.
static auto BuildCppToCarbonThunkBody(Context& context,
                                      const FunctionInfo& target,
                                      clang::FunctionDecl* function_decl,
                                      clang::FunctionDecl* callee_function_decl)
    -> clang::StmtResult {
  clang::Sema& sema = context.clang_sema();
  clang::SourceLocation clang_loc = function_decl->getLocation();

  llvm::SmallVector<clang::Stmt*> stmts;

  // Create return storage if the target function returns non-void.
  const bool has_return_value = !function_decl->getReturnType()->isVoidType();
  clang::VarDecl* return_storage_var_decl = nullptr;
  clang::ExprResult return_storage_expr;
  if (has_return_value) {
    CARBON_CHECK(!target.export_as_constructor);
    auto& return_storage_ident =
        sema.getASTContext().Idents.get("return_storage");
    return_storage_var_decl =
        clang::VarDecl::Create(sema.getASTContext(), function_decl,
                               /*StartLoc=*/clang_loc,
                               /*IdLoc=*/clang_loc, &return_storage_ident,
                               function_decl->getReturnType(),
                               /*TInfo=*/nullptr, clang::SC_None);
    return_storage_var_decl->setNRVOVariable(true);
    return_storage_expr = sema.BuildDeclRefExpr(
        return_storage_var_decl, return_storage_var_decl->getType(),
        clang::VK_LValue, clang_loc);

    auto decl_group_ref = clang::DeclGroupRef(return_storage_var_decl);
    auto decl_stmt =
        sema.ActOnDeclStmt(clang::Sema::DeclGroupPtrTy::make(decl_group_ref),
                           clang_loc, clang_loc);
    stmts.push_back(decl_stmt.get());
  }

  llvm::SmallVector<clang::Expr*> call_args;
  // For methods, pass the `this` pointer as the first argument to the callee.
  if (target.self_param) {
    call_args.push_back(
        GetThisArg(sema, clang_loc, cast<clang::CXXMethodDecl>(function_decl)));
  }
  for (auto* param : function_decl->parameters()) {
    clang::Expr* call_arg =
        sema.BuildDeclRefExpr(param, param->getType().getNonReferenceType(),
                              clang::VK_LValue, clang_loc);
    call_args.push_back(call_arg);
  }

  // If the target function returns non-void, the Carbon thunk takes an
  // extra output parameter referencing the return storage.
  if (has_return_value) {
    call_args.push_back(return_storage_expr.get());
  }

  if (target.export_as_constructor) {
    auto* class_decl = cast<clang::CXXRecordDecl>(target.decl_context);
    clang::QualType class_type =
        sema.getASTContext().getCanonicalTagType(class_decl);
    auto* callee_ctor_decl =
        llvm::cast<clang::CXXConstructorDecl>(callee_function_decl);
    llvm::SmallVector<clang::Expr*> converted_args;
    if (sema.CompleteConstructorCall(callee_ctor_decl, class_type, call_args,
                                     clang_loc, converted_args,
                                     /*AllowExplicit=*/true)) {
      CARBON_FATAL("CompleteConstructorCall failed");
    }
    auto call = sema.BuildCXXConstructExpr(
        clang_loc, class_type, callee_ctor_decl, /*Elidable=*/false,
        converted_args,
        /*HadMultipleCandidates=*/true, /*IsListInitialization=*/false,
        /*IsStdInitListInitialization=*/false,
        /*RequiresZeroInit=*/false, clang::CXXConstructionKind::Delegating,
        clang::SourceRange(clang_loc, clang_loc));
    auto* tinfo =
        context.ast_context().getTrivialTypeSourceInfo(class_type, clang_loc);
    auto* ctor_initializer =
        new (context.ast_context()) clang::CXXCtorInitializer(
            context.ast_context(), tinfo, clang_loc, call.get(), clang_loc);
    CARBON_CHECK(call.isUsable());
    sema.SetDelegatingInitializer(
        llvm::cast<clang::CXXConstructorDecl>(function_decl), ctor_initializer);
  } else {
    clang::ExprResult callee = sema.BuildDeclRefExpr(
        callee_function_decl, callee_function_decl->getType(),
        clang::VK_PRValue, clang_loc);
    clang::ExprResult call = sema.BuildCallExpr(
        nullptr, callee.get(), clang_loc, call_args, clang_loc);
    CARBON_CHECK(call.isUsable());
    stmts.push_back(call.get());

    if (has_return_value) {
      // Return `return_storage` by value. The variable is an NRVO candidate,
      // so CodeGen constructs it directly in the return slot and ignores the
      // returned expression, but the AST should still model a by-value return
      // (a prvalue) rather than returning an lvalue referring to the local.
      clang::QualType return_type = return_storage_var_decl->getType();
      clang::Expr* return_val_expr = sema.BuildDeclRefExpr(
          return_storage_var_decl, return_type, clang::VK_LValue, clang_loc);
      if (auto* record_decl = return_type->getAsCXXRecordDecl()) {
        // Find a move constructor (if it exists, and creating the decl if it's
        // implicit), and create an expression to call it.
        sema.ForceDeclarationOfImplicitMembers(record_decl);
        auto ctor = llvm::find_if(record_decl->ctors(), [](auto* ctor) {
          return ctor->isMoveConstructor();
        });
        if (ctor != record_decl->ctor_end()) {
          llvm::SmallVector<clang::Expr*> args;
          args.push_back(return_val_expr);

          return_val_expr = clang::CXXConstructExpr::Create(
              context.ast_context(), return_type,
              /*Loc=*/clang_loc, *ctor,
              /*Elidable=*/true, args,
              /*HadMultipleCandidates=*/false,
              /*ListInitialization=*/false,
              /*StdInitListInitialization=*/false,
              /*ZeroInitialization=*/false,
              clang::CXXConstructionKind::Delegating,
              /*ParenOrBraceRange=*/clang_loc);
        }
      } else if (!return_type->isNullPtrType()) {
        return_val_expr = clang::ImplicitCastExpr::Create(
            sema.getASTContext(), return_type, clang::CK_LValueToRValue,
            return_val_expr, /*BasePath=*/nullptr, clang::VK_PRValue,
            clang::FPOptionsOverride());
      }
      auto* return_stmt =
          clang::ReturnStmt::Create(sema.getASTContext(), clang_loc,
                                    return_val_expr, return_storage_var_decl);
      stmts.push_back(return_stmt);
    }
  }
  return clang::CompoundStmt::Create(sema.getASTContext(), stmts,
                                     clang::FPOptionsOverride(), clang_loc,
                                     clang_loc);
}

// Create a Carbon thunk that calls the target. Pass arguments by value when
// the Carbon and C++ calling conventions agree.
static auto BuildCarbonToCarbonThunk(Context& context, SemIR::LocId loc_id,
                                     const FunctionInfo& target,
                                     const clang::FunctionDecl& cpp_thunk)
    -> FunctionInfo {
  // Get the thunk's parameters. These match the callee parameters, with
  // the addition of an output parameter for the callee's return value
  // (if it has one).
  llvm::SmallVector<SemIR::TypeId> thunk_param_type_ids;
  for (const auto& param : target.explicit_params) {
    thunk_param_type_ids.push_back(param.type_id);
  }
  if (target.return_type_id != SemIR::TypeId::None) {
    thunk_param_type_ids.push_back(target.return_type_id);
  }

  // If this thunk will be exposed as a C++ constructor, we put the output
  // parameter first to match the Itanium constructor ABI.
  //
  // Some C++ ABIs also return `this` from constructors. We don't model that
  // here; instead, lowering defines the thunk in the LLVM function Clang
  // creates for its C++ declaration, and returns `this` if Clang's signature
  // does. See `FileContext::GetCppThunkLLVMFunction`.
  if (target.export_as_constructor) {
    CARBON_CHECK(target.return_type_id != SemIR::TypeId::None);
    std::rotate(thunk_param_type_ids.begin(), thunk_param_type_ids.end() - 1,
                thunk_param_type_ids.end());
  }

  llvm::SmallVector<ParamPatternKind> thunk_param_kinds(
      thunk_param_type_ids.size(), ParamPatternKind::Ref);
  // Only optimize ordinary explicit inputs. The object parameter and return
  // storage stay indirect, as do the arguments of a delegating constructor.
  if (!target.export_as_constructor) {
    CARBON_CHECK(cpp_thunk.getNumParams() == target.explicit_params.size());
    for (auto [i, param] : llvm::enumerate(target.explicit_params)) {
      if (param.kind == ParamPatternKind::Value &&
          IsSimpleCppValueAbiType(context.ast_context(),
                                  cpp_thunk.getParamDecl(i)->getType())) {
        thunk_param_kinds[i] = ParamPatternKind::Value;
      }
    }
  }
  auto carbon_thunk_function_id =
      MakeGeneratedFunctionDecl(
          context, loc_id,
          {.parent_scope_id = target.function.parent_scope_id,
           .name_id = target.function.name_id,
           .self_type_id = target.GetSelfTypeId(),
           .param_type_ids = thunk_param_type_ids,
           .param_kinds = thunk_param_kinds})
          .second;
  auto thunk_id =
      context.thunks().Add({.callee_id = target.function.first_decl_id(),
                            .specific_id = target.specific_id});
  context.functions().Get(carbon_thunk_function_id).SetCppThunk(thunk_id);

  BuildThunkDefinitionForExport(
      context, carbon_thunk_function_id, target.function_id,
      context.functions().Get(carbon_thunk_function_id).first_decl_id(),
      target.function.first_decl_id(), target.scope_specific_id,
      target.export_as_constructor);

  return FunctionInfo(context, carbon_thunk_function_id,
                      SemIR::SpecificId::None, SemIR::SpecificId::None,
                      context.functions().Get(carbon_thunk_function_id),
                      target.decl_context, target.export_as_constructor);
}

static auto ExportNonGenericFunctionDeclToCpp(Context& context,
                                              SemIR::LocId loc_id,
                                              const FunctionInfo& target)
    -> clang::FunctionDecl* {
  return BuildCppToCarbonThunkDecl(context, loc_id, target,
                                   target.GetCppName(context));
}

auto ExportVirtualFunctionDeclToCpp(Context& context, SemIR::LocId loc_id,
                                    clang::CXXRecordDecl* parent,
                                    SemIR::FunctionId function_id)
    -> clang::CXXMethodDecl* {
  FunctionInfo target(context, function_id, SemIR::SpecificId::None,
                      SemIR::SpecificId::None,
                      context.functions().Get(function_id), parent,
                      /*export_as_constructor=*/false);
  return cast_or_null<clang::CXXMethodDecl>(
      ExportNonGenericFunctionDeclToCpp(context, loc_id, target));
}

static auto BuildCppToCarbonThunk(Context& context, SemIR::LocId loc_id,
                                  const FunctionInfo& target,
                                  clang::FunctionDecl* thunk_function_decl)
    -> void {
  // Create a Carbon thunk with a C++-compatible calling convention.
  auto carbon_thunk_target =
      BuildCarbonToCarbonThunk(context, loc_id, target, *thunk_function_decl);

  // Create a `clang::FunctionDecl` that can be used to call the Carbon thunk.
  auto* carbon_function_decl = BuildCppFunctionDeclForNonGenericCarbonFn(
      context, loc_id, carbon_thunk_target);
  if (!carbon_function_decl) {
    return;
  }

  // Map the Carbon thunk to its C++ declaration, so that lowering can define
  // the thunk in the same LLVM function that Clang uses to call it.
  SemIR::ClangDeclSignature carbon_function_signature{
      .kind = SemIR::ClangDeclSignature::Normal,
      .num_params = static_cast<int32_t>(carbon_function_decl->getNumParams())};
  carbon_function_signature.passing_modes.assign(
      carbon_function_signature.num_params,
      SemIR::ClangDeclSignature::PassingMode::ByValue);
  context.clang_decls().Add(
      {.key = SemIR::ClangDeclKey::ForFunctionDecl(
           carbon_function_decl, context.clang_decl_signatures().Add(
                                     std::move(carbon_function_signature))),
       .inst_id = carbon_thunk_target.function.first_decl_id()});

  // Build the thunk function body.
  clang::Sema& sema = context.clang_sema();
  clang::Sema::ContextRAII context_raii(sema, thunk_function_decl);
  // Ensure that the evaluation context is not `Unevaluated`, as that
  // would cause code generation to fail.
  clang::EnterExpressionEvaluationContext evaluated(
      sema, clang::Sema::ExpressionEvaluationContext::PotentiallyEvaluated);
  sema.ActOnStartOfFunctionDef(nullptr, thunk_function_decl);
  clang::StmtResult body = BuildCppToCarbonThunkBody(
      context, target, thunk_function_decl, carbon_function_decl);
  sema.ActOnFinishFunctionBody(thunk_function_decl, body.get());
  CARBON_CHECK(!body.isInvalid());

  context.clang_sema().getASTConsumer().HandleTopLevelDecl(
      clang::DeclGroupRef(thunk_function_decl));
}

auto DefineExportedVirtualFunction(Context& context, SemIR::LocId loc_id,
                                   SemIR::FunctionId callee_function_id,
                                   clang::CXXMethodDecl* method_decl) -> void {
  const SemIR::Function& callee = context.functions().Get(callee_function_id);
  FunctionInfo target_function_info(
      context, callee_function_id, SemIR::SpecificId::None,
      SemIR::SpecificId::None, callee, method_decl->getDeclContext(),
      /*export_as_constructor=*/false);
  BuildCppToCarbonThunk(context, loc_id, target_function_info, method_decl);
}

// Creates a `clang::FunctionDecl` that calls the Carbon function in `target`.
//
// Returns nullptr if an error occurs.
static auto ExportNonGenericFunctionToCpp(Context& context, SemIR::LocId loc_id,
                                          const FunctionInfo& target)
    -> clang::FunctionDecl* {
  auto* thunk_function_decl =
      ExportNonGenericFunctionDeclToCpp(context, loc_id, target);
  if (!thunk_function_decl) {
    return nullptr;
  }

  BuildCppToCarbonThunk(context, loc_id, target, thunk_function_decl);
  return thunk_function_decl;
}

auto ExportFunctionSpecializationToCpp(
    Context& context, clang::FunctionTemplateDecl* function_template_decl,
    llvm::ArrayRef<clang::TemplateArgument> template_args) -> bool {
  // Map from the `clang::FunctionTemplateDecl` to the Carbon `FunctionDecl`.
  auto clang_decl_id = context.clang_decls().LookupId(
      SemIR::ClangDeclKey(function_template_decl));
  if (clang_decl_id == SemIR::ClangDeclId::None) {
    return false;
  }
  SemIR::InstId inst_id = context.clang_decls().Get(clang_decl_id).inst_id;
  CARBON_CHECK(inst_id.has_value());
  auto target_function_decl =
      context.insts().GetAs<SemIR::FunctionDecl>(inst_id);
  auto target_function =
      context.functions().Get(target_function_decl.function_id);

  SemIR::LocId loc_id(target_function.first_decl_id());

  // Create a specific, and use that to convert return type and
  // parameters with symbolic types to concrete types.
  auto specific_id = MakeSpecificForTemplateArgs(
      context, loc_id, target_function.generic_id, template_args);
  if (specific_id == SemIR::SpecificId::None) {
    return false;
  }
  if (!ResolveReturnTypeInSpecific(context, loc_id, target_function,
                                   specific_id)) {
    return false;
  }

  auto* decl_context = function_template_decl->getDeclContext();
  FunctionInfo target(context, target_function_decl.function_id, specific_id,
                      SemIR::SpecificId::None, target_function, decl_context,
                      llvm::isa<clang::CXXConstructorDecl>(
                          function_template_decl->getTemplatedDecl()));

  // Build the thunks. Mark the C++ thunk as a template specialization.
  auto* function_decl = ExportNonGenericFunctionToCpp(context, loc_id, target);
  if (!function_decl) {
    return false;
  }
  auto* template_arg_list = clang::TemplateArgumentList::CreateCopy(
      context.ast_context(), template_args);
  function_decl->setFunctionTemplateSpecialization(
      function_template_decl, template_arg_list,
      /*InsertPos=*/llvm::FoldingSetInsertToken(),
      clang::TSK_ExplicitSpecialization,
      /*TemplateArgsAsWritten=*/nullptr,
      /*PointOfInstantiation=*/clang::SourceLocation());

  return true;
}

// Returns whether a Carbon function should be exported as a templated function,
// or just a regular function.
static auto DoesFunctionRequireTemplate(Context& context,
                                        const SemIR::Function& function,
                                        SemIR::SpecificId scope_specific_id)
    -> bool {
  // If the function isn't generic, no reason to create a template.
  if (!function.generic_id.has_value()) {
    return false;
  }

  // If the enclosing scope is not generic, then a generic function needs a
  // template.
  if (!scope_specific_id.has_value()) {
    return true;
  }

  const auto& generic = context.generics().Get(function.generic_id);
  auto bindings = context.inst_blocks().Get(generic.bindings_id);

  const auto& scope_specific = context.specifics().Get(scope_specific_id);
  auto scope_specific_args = context.inst_blocks().Get(scope_specific.args_id);

  // If the function doesn't add any additional generic bindings on top of the
  // enclosing scope, then no template is needed.
  CARBON_CHECK(bindings.size() >= scope_specific_args.size());
  return bindings.size() > scope_specific_args.size();
}

// Creates a `clang::FunctionTemplateDecl` for a generic Carbon function.
//
// Returns nullptr if an error occurs.
static auto ExportGenericFunctionToCpp(Context& context, SemIR::LocId loc_id,
                                       const FunctionInfo& callee)
    -> clang::FunctionTemplateDecl* {
  auto clang_loc = GetCppLocation(context, loc_id);

  auto* template_param_list = ExportGenericBindings(
      context, loc_id, callee.function.generic_id, callee.decl_context);
  if (!template_param_list) {
    return nullptr;
  }

  auto* function_decl =
      BuildCppFunctionDeclForGenericCarbonFn(context, loc_id, callee);
  if (!function_decl) {
    return nullptr;
  }

  auto* template_decl = clang::FunctionTemplateDecl::Create(
      context.ast_context(), callee.decl_context, clang_loc,
      function_decl->getDeclName(), template_param_list, function_decl);
  function_decl->setDescribedFunctionTemplate(template_decl);

  return template_decl;
}

// Exports the given function to C++ and returns the exported `NamedDecl`,
// or `nullptr` if an error was diagnosed.
static auto ExportFunctionToCpp(Context& context, SemIR::LocId loc_id,
                                SemIR::FunctionId callee_function_id,
                                SemIR::SpecificId scope_specific_id)
    -> clang::NamedDecl* {
  const auto& function = context.functions().Get(callee_function_id);
  if (function.has_pending_deduced_return_type()) {
    context.TODO(loc_id,
                 "export of function before its return type is deduced");
    return nullptr;
  }

  bool requires_template =
      DoesFunctionRequireTemplate(context, function, scope_specific_id);
  if (requires_template && context.name_scopes().InstIs<SemIR::ClassDecl>(
                               function.parent_scope_id)) {
    context.TODO(loc_id, "support exporting generic member functions");
    return nullptr;
  }

  auto specific_id = SemIR::SpecificId::None;
  if (!requires_template && function.generic_id.has_value()) {
    specific_id = CopySpecificToGeneric(context, loc_id, scope_specific_id,
                                        function.generic_id);
    if (!ResolveReturnTypeInSpecific(context, loc_id, function, specific_id)) {
      context.TODO(loc_id,
                   "export of function before its return type is deduced");
      return nullptr;
    }
  }

  auto target =
      BuildFunctionInfo(context, loc_id, callee_function_id,
                        /*callee_specific_id=*/specific_id, scope_specific_id);
  if (!target) {
    return nullptr;
  }

  if (requires_template) {
    CARBON_CHECK(!llvm::isa<clang::CXXRecordDecl>(target->decl_context));
    return ExportGenericFunctionToCpp(context, loc_id, *target);
  }

  return ExportNonGenericFunctionToCpp(context, loc_id, *target);
}

auto GetOrExportFunctionToCpp(Context& context, SemIR::LocId loc_id,
                              SemIR::FunctionId function_id,
                              SemIR::SpecificId scope_specific_id)
    -> clang::NamedDecl* {
  SemIR::Function& function = context.functions().Get(function_id);
  if (auto clang_decl_id = context.clang_decls().LookupId(
          function.first_decl_id(), scope_specific_id);
      clang_decl_id.has_value()) {
    return llvm::cast<clang::NamedDecl>(
        context.clang_decls().Get(clang_decl_id).decl());
  }

  auto* named_decl =
      ExportFunctionToCpp(context, loc_id, function_id, scope_specific_id);
  if (!named_decl) {
    return nullptr;
  }

  if (auto* function_template_decl =
          llvm::dyn_cast<clang::FunctionTemplateDecl>(named_decl)) {
    context.clang_decls().Add(
        {.key = SemIR::ClangDeclKey::ForNonFunctionDecl(function_template_decl),
         .inst_id = function.first_decl_id(),
         .specific_id = scope_specific_id});
    return function_template_decl;
  }

  auto* clang_function_decl = llvm::cast<clang::FunctionDecl>(named_decl);

  SemIR::ClangDeclSignature thunk_signature{
      .kind = SemIR::ClangDeclSignature::Normal,
      .num_params = static_cast<int32_t>(clang_function_decl->getNumParams())};
  thunk_signature.passing_modes.assign(
      thunk_signature.num_params,
      SemIR::ClangDeclSignature::PassingMode::ByValue);
  context.clang_decls().Add(
      {.key = SemIR::ClangDeclKey::ForFunctionDecl(
           clang_function_decl,
           context.clang_decl_signatures().Add(std::move(thunk_signature))),
       .inst_id = function.first_decl_id(),
       .specific_id = scope_specific_id});
  return clang_function_decl;
}

auto ExportFunctionToCppPointerConversion(
    Context& context, SemIR::InstId src_id, SemIR::FunctionType src_type,
    SemIR::CppFunctionPointerType dest_type, bool diagnose) -> bool {
  if (src_type.specific_id.has_value()) {
    context.TODO(
        src_id,
        "can't convert generic function specific to a C++ function pointer");
    return false;
  }
  auto* src_clang_decl = GetOrExportFunctionToCpp(context, SemIR::LocId(src_id),
                                                  src_type.function_id);
  if (src_clang_decl == nullptr) {
    return false;
  }

  CARBON_CHECK(!src_clang_decl->isTemplateDecl(),
               "can't form a pointer to a template");

  clang::QualType src_fn_type(src_clang_decl->getFunctionType(), /*Quals=*/0);
  clang::QualType src_ptr_type;
  if (const auto* src_method_decl =
          llvm::dyn_cast<clang::CXXMethodDecl>(src_clang_decl);
      src_method_decl != nullptr && src_method_decl->isInstance()) {
    src_ptr_type = context.ast_context().getMemberPointerType(
        src_fn_type, std::nullopt, src_method_decl->getParent());
  } else {
    src_ptr_type = context.ast_context().getPointerType(src_fn_type);
  }

  // TODO: consider directly diagnosing things like function pointer/method
  // pointer mismatch, or parent type mismatch, rather than deferring them to
  // the general pointer type mismatch diagnostic below.

  auto dest_function_ptr_type_info =
      context.clang_function_pointer_types().Get(dest_type.clang_type_id);
  clang::QualType dest_ptr_type(dest_function_ptr_type_info.clang_type,
                                /*Quals=*/0);

  if (src_ptr_type.getCanonicalType() != dest_ptr_type.getCanonicalType()) {
    if (diagnose) {
      auto function = context.functions().Get(src_type.function_id);
      CARBON_DIAGNOSTIC(
          ExportedFunctionPtrTypeMismatch, Error,
          "can't convert exported {0:member |}function pointer to `{1}`",
          Diagnostics::BoolAsSelect, CppType);
      CARBON_DIAGNOSTIC_LABEL(ExportedFromFunction,
                              "function exported with pointer type `{0}`",
                              CppType);
      context.emitter()
          .Build(src_id, ExportedFunctionPtrTypeMismatch,
                 src_ptr_type->isMemberFunctionPointerType(), dest_ptr_type)
          .Attach(function.first_decl_id(), ExportedFromFunction, src_ptr_type)
          .Emit();
    }
    return false;
  }

  return true;
}

// Returns whether the given class has any abstract methods.
static auto HasAnyAbstractMethods(Context& context,
                                  const SemIR::Class& class_info,
                                  SemIR::SpecificId class_specific_id) -> bool {
  if (class_info.vtable_decl_id == SemIR::InstId::None) {
    return false;
  }

  LoadImportRef(context, class_info.vtable_decl_id);
  auto vtable_decl_const_id = GetConstantValueInSpecific(
      context.sem_ir(), class_specific_id, class_info.vtable_decl_id);
  if (vtable_decl_const_id == SemIR::ErrorInst::ConstantId) {
    return false;
  }
  auto vtable_id = context.constant_values()
                       .GetInstAs<SemIR::VtableDecl>(vtable_decl_const_id)
                       .vtable_id;
  const auto& vtable = context.vtables().Get(vtable_id);
  for (auto virtual_fn_id :
       context.inst_blocks().Get(vtable.virtual_functions_id)) {
    auto virtual_fn = DecomposeVirtualFunction(context.sem_ir(), virtual_fn_id,
                                               class_specific_id);
    if (context.functions().Get(virtual_fn.function_id).virtual_modifier ==
        SemIR::Function::VirtualModifier::Abstract) {
      return true;
    }
  }
  return false;
}

auto ExportDestructorToCpp(Context& context, const SemIR::Class& class_info,
                           clang::CXXRecordDecl* record_decl)
    -> clang::CXXDestructorDecl* {
  SemIR::LocId loc_id(class_info.first_decl_id());
  auto clang_loc = record_decl->getLocation();

  // TODO: Add support for exporting specific classes.
  const auto specific_id = SemIR::SpecificId::None;

  // Create C++ destructor decl.
  auto class_type = context.ast_context().getCanonicalTagType(record_decl);
  auto name =
      context.ast_context().DeclarationNames.getCXXDestructorName(class_type);
  clang::DeclarationNameInfo name_info(name, clang_loc);
  clang::QualType type = context.ast_context().getFunctionType(
      context.ast_context().VoidTy, llvm::ArrayRef<clang::QualType>(),
      clang::FunctionProtoType::ExtProtoInfo().withExceptionSpec(
          clang::EST_BasicNoexcept));
  auto* cpp_destructor_decl = clang::CXXDestructorDecl::Create(
      context.ast_context(), record_decl,
      /*StartLoc=*/clang_loc, name_info, type, /*TInfo=*/nullptr,
      /*UsesFPIntrin=*/false, /*isInline=*/true, /*isImplicitlyDeclared=*/true,
      clang::ConstexprSpecKind::Unspecified);
  cpp_destructor_decl->setAccess(clang::AS_public);

  clang::Sema& sema = context.clang_sema();

  // Find and register any base class virtual destructors that this destructor
  // overrides. This marks the destructor as implicitly virtual if needed.
  sema.AddOverriddenMethods(record_decl, cpp_destructor_decl);

  // If the class is abstract and has no abstract methods, we need to mark the
  // destructor as pure virtual.
  if (class_info.inheritance_kind == SemIR::Class::InheritanceKind::Abstract &&
      !HasAnyAbstractMethods(context, class_info, specific_id)) {
    if (cpp_destructor_decl->isVirtual()) {
      cpp_destructor_decl->setIsPureVirtual(true);
    } else {
      context.TODO(class_info.definition_id,
                   "exporting abstract class with no abstract methods and "
                   "non-virtual destructor to C++");
    }
  }

  // Create the Carbon thunk that runs the class's own `DestroyImpl.Op`, and
  // get a C++ function decl for calling it.
  // TODO: Once we support exporting specific classes, export the specific
  // destructor here rather than a generic one.
  auto thunk_function_id = BuildDestroyThunk(context, loc_id, class_info);
  FunctionInfo thunk_target(context, thunk_function_id, SemIR::SpecificId::None,
                            SemIR::SpecificId::None,
                            context.functions().Get(thunk_function_id),
                            record_decl, /*export_as_constructor=*/false);
  auto* cpp_function_decl =
      BuildCppFunctionDeclForNonGenericCarbonFn(context, loc_id, thunk_target);
  if (!cpp_function_decl) {
    return nullptr;
  }

  // Build the destructor body.
  clang::Sema::ContextRAII context_raii(sema, cpp_destructor_decl);
  sema.ActOnStartOfFunctionDef(nullptr, cpp_destructor_decl);

  // Create a clang call expr to call the Carbon thunk.
  clang::ExprResult callee =
      sema.BuildDeclRefExpr(cpp_function_decl, cpp_function_decl->getType(),
                            clang::VK_PRValue, clang_loc);
  llvm::SmallVector<clang::Expr*> call_args;
  call_args.push_back(GetThisArg(sema, clang_loc, cpp_destructor_decl));
  clang::ExprResult call = sema.BuildCallExpr(nullptr, callee.get(), clang_loc,
                                              call_args, clang_loc);

  sema.ActOnFinishFunctionBody(cpp_destructor_decl, call.get());

  return cpp_destructor_decl;
}

auto ExportVarToCpp(Context& context, SemIR::InstId inst_id,
                    SemIR::VarStorage var_storage) -> clang::VarDecl* {
  // Check if the variable was already exported and return the existing
  // `VarDecl` if so. Note that the `pattern_id` is used as the key
  // rather than the `InstId` for the `VarStorage`.
  if (const auto* clang_decl =
          context.clang_decls().Lookup(var_storage.pattern_id)) {
    return cast<clang::VarDecl>(clang_decl->decl());
  }

  // Look up the entity name and check the scope.
  auto entity_name_id = GetFirstBindingNameFromPatternId(
      context.sem_ir(), var_storage.pattern_id);
  const auto& entity_name = context.entity_names().Get(entity_name_id);
  const auto& name_scope =
      context.name_scopes().Get(entity_name.parent_scope_id);
  auto scope_inst = context.insts().Get(name_scope.inst_id());
  CARBON_CHECK(scope_inst.Is<SemIR::Namespace>() ||
               scope_inst.Is<SemIR::ClassDecl>());

  // Map the parent scope into the C++ AST.
  SemIR::LocId loc_id(inst_id);
  auto* decl_context =
      ExportNameScopeToCpp(context, loc_id, entity_name.parent_scope_id);
  if (!decl_context) {
    return nullptr;
  }

  // Map the type.
  auto cpp_type = MapToCppType(context, var_storage.type_id);
  if (cpp_type.isNull()) {
    context.TODO(loc_id, "failed to map Carbon type to C++");
    return nullptr;
  }

  // Create the `clang::VarDecl` and add it to `clang_decls()`.
  auto clang_loc = GetCppLocation(context, loc_id);
  auto* identifier_info = GetClangIdentifierInfo(context, entity_name.name_id);
  auto* var_decl = clang::VarDecl::Create(
      context.ast_context(), decl_context,
      /*StartLoc=*/clang_loc, /*IdLoc=*/clang_loc, identifier_info, cpp_type,
      /*TInfo=*/nullptr, clang::SC_Extern);
  context.clang_decls().Add(
      {.key = SemIR::ClangDeclKey::ForNonFunctionDecl(var_decl),
       .inst_id = var_storage.pattern_id,
       .var_storage_inst_id = inst_id});

  if (scope_inst.Is<SemIR::ClassDecl>()) {
    SetCppClassMemberAccess(name_scope, entity_name.name_id, var_decl);
  }

  // Set the Carbon mangled variable name.
  // TODO: do we need to apply the platform mangling, like we do for exported
  // functions?
  SemIR::Mangler m(context.sem_ir(), context.total_ir_count(),
                   context.mangle_string_fingerprint());
  std::string mangled_name = m.MangleGlobalVariable(var_storage.pattern_id);
  var_decl->addAttr(
      clang::AsmLabelAttr::Create(context.ast_context(), mangled_name));

  return var_decl;
}

}  // namespace Carbon::Check
