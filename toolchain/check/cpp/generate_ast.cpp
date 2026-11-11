// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/cpp/generate_ast.h"

#include <memory>
#include <string>

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclContextInternals.h"
#include "clang/AST/Mangle.h"
#include "clang/Basic/DiagnosticParse.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/Module.h"
#include "clang/Basic/TargetOptions.h"
#include "clang/CodeGen/ModuleBuilder.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Frontend/MultiplexConsumer.h"
#include "clang/Frontend/TextDiagnostic.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "clang/Parse/Parser.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/ExternalSemaSource.h"
#include "clang/Sema/MultiplexExternalSemaSource.h"
#include "clang/Sema/Sema.h"
#include "clang/Serialization/ASTReader.h"
#include "common/check.h"
#include "common/map.h"
#include "common/pretty_stack_trace_function.h"
#include "common/raw_string_ostream.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/raw_ostream.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/context.h"
#include "toolchain/check/cpp/access.h"
#include "toolchain/check/cpp/diagnostic_consumer.h"
#include "toolchain/check/cpp/diagnostic_listener.h"
#include "toolchain/check/cpp/export.h"
#include "toolchain/check/cpp/import.h"
#include "toolchain/check/cpp/location.h"
#include "toolchain/check/cpp/type_mapping.h"
#include "toolchain/check/import_ref.h"
#include "toolchain/check/name_lookup.h"
#include "toolchain/check/type_completion.h"
#include "toolchain/diagnostics/diagnostic.h"
#include "toolchain/diagnostics/emitter.h"
#include "toolchain/diagnostics/format_providers.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/sem_ir/cpp_domain.h"
#include "toolchain/sem_ir/cpp_file.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/read_only_ast_source.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

// Add a line marker directive pointing at the location of the `import Cpp`
// declaration in the Carbon source file. This will cause Clang's diagnostics
// machinery to track and report the location in Carbon code where the import
// was written.
static auto GenerateLineMarker(Context& context, llvm::raw_ostream& out,
                               int line) {
  out << "# " << line << " \""
      << FormatEscaped(context.tokens().source().filename()) << "\"\n";
}

// Appends a line marker and the specified `code` to `out`, adjusting the
// `line` number if the `code_token` represents a block string literal.
static auto AppendInlineCode(Context& context, llvm::raw_ostream& out,
                             Lex::TokenIndex code_token, llvm::StringRef code)
    -> void {
  // Compute the line number on which the C++ code starts. Usually the code
  // is specified as a block string literal and starts on the line after the
  // start of the string token.
  // TODO: Determine if this is a block string literal without calling
  // `GetTokenText`, which re-lexes the string.
  int line = context.tokens().GetLineNumber(code_token);
  if (context.tokens().GetTokenText(code_token).contains('\n')) {
    ++line;
  }

  GenerateLineMarker(context, out, line);
  out << code << "\n";
}

namespace {

// A wrapper around a clang::CompilerInvocation that allows us to make a shallow
// copy of most of the invocation and only make a deep copy of the parts that we
// want to change.
//
// clang::CowCompilerInvocation almost allows this, but doesn't derive from
// CompilerInvocation or support shallow copies from a CompilerInvocation, so is
// not useful to us as we can't build an ASTUnit from it.
class ShallowCopyCompilerInvocation : public clang::CompilerInvocation {
 public:
  explicit ShallowCopyCompilerInvocation(
      const clang::CompilerInvocation& invocation) {
    shallow_copy_assign(invocation);

    // Make a deep copy of options that we modify.
    FrontendOpts = std::make_shared<clang::FrontendOptions>(*FrontendOpts);
    PPOpts = std::make_shared<clang::PreprocessorOptions>(*PPOpts);
    TargetOpts = std::make_shared<clang::TargetOptions>(*TargetOpts);
  }
};

// Provides clang AST nodes representing Carbon SemIR entities.
class CarbonExternalASTSource : public SemIR::ReadOnlyASTSource {
 public:
  explicit CarbonExternalASTSource(Context* context)
      : ReadOnlyASTSource(context->sem_ir()), context_(context) {}

  // Builds the top-level C++ namespace `Carbon` and adds it to the translation
  // unit.
  auto BuildCarbonNamespace() -> void;

  // Look up decls for `decl_name` inside `decl_context`, adding the decls to
  // `decl_context`. Returns true if any decls were added.
  auto FindExternalVisibleDeclsByName(
      const clang::DeclContext* decl_context, clang::DeclarationName decl_name,
      const clang::DeclContext* original_decl_context) -> bool override;

  auto LoadExternalSpecializations(
      const clang::Decl* decl,
      llvm::ArrayRef<clang::TemplateArgument> template_args) -> bool override {
    if (const auto* function_template_decl =
            llvm::dyn_cast<clang::FunctionTemplateDecl>(decl)) {
      return ExportFunctionSpecializationToCpp(
          *context_,
          const_cast<clang::FunctionTemplateDecl*>(function_template_decl),
          template_args);
    }

    if (const auto* class_template_decl =
            llvm::dyn_cast<clang::ClassTemplateDecl>(decl)) {
      return ExportClassSpecializationToCpp(
          *context_, const_cast<clang::ClassTemplateDecl*>(class_template_decl),
          template_args);
    }

    return false;
  }

  auto CompleteType(clang::TagDecl* tag_decl) -> void override;

  auto layoutRecordType(
      const clang::RecordDecl* record_decl, uint64_t& size, uint64_t& alignment,
      llvm::DenseMap<const clang::FieldDecl*, uint64_t>& field_offsets,
      llvm::DenseMap<const clang::CXXRecordDecl*, clang::CharUnits>&
          base_offsets,
      llvm::DenseMap<const clang::CXXRecordDecl*, clang::CharUnits>&
          vbase_offsets) -> bool override;

  auto isA(const void* class_id) const -> bool override {
    return class_id == &id || ReadOnlyASTSource::isA(class_id);
  }
  static auto classof(const ExternalASTSource* s) -> bool {
    return s->isA(&id);
  }

 private:
  // Map a Carbon entity to a Clang NamedDecl. Returns null if the entity cannot
  // currently be represented in C++.
  auto MapInstIdToClangDeclOrType(LookupResult lookup)
      -> std::variant<clang::NamedDecl*, clang::QualType>;

  // Get a current best-effort location for the current position within C++
  // processing.
  auto GetCurrentCppLocId() -> SemIR::LocId {
    auto* cpp_context = context_->cpp_context();
    CARBON_CHECK(cpp_context);

    // Use the current token location when parsing.
    auto clang_source_loc = cpp_context->parser().getCurToken().getLocation();
    if (auto& code_synthesis_contexts =
            cpp_context->sema().CodeSynthesisContexts;
        !code_synthesis_contexts.empty()) {
      // Use the current point of instantiation during template instantiation.
      clang_source_loc = code_synthesis_contexts.back().PointOfInstantiation;
    }

    return AddImportIRInst(context_->sem_ir(), clang_source_loc);
  }

  // For LLVM RTTI.
  static char id;

  Check::Context* context_;
};

char CarbonExternalASTSource::id;

}  // namespace

auto CarbonExternalASTSource::MapInstIdToClangDeclOrType(LookupResult lookup)
    -> std::variant<clang::NamedDecl*, clang::QualType> {
  auto target_inst_id = lookup.scope_result.target_inst_id();
  auto target_const_id = context_->constant_values().Get(target_inst_id);
  auto target_inst = context_->constant_values().GetInst(target_const_id);

  if (target_inst.type_id() == SemIR::TypeType::TypeId) {
    auto type_id =
        context_->types().GetTypeIdForTypeConstantId(target_const_id);
    auto type = MapToCppType(*context_, type_id);
    if (type.isNull()) {
      context_->TODO(GetCurrentCppLocId(), "interop with unsupported type");
      return nullptr;
    }
    return type;
  }

  CARBON_KIND_SWITCH(target_inst) {
    case CARBON_KIND(SemIR::Namespace namespace_info): {
      auto* decl_context =
          ExportLookupNamespaceToCpp(*context_, SemIR::LocId(target_inst_id),
                                     namespace_info.name_scope_id);
      if (!decl_context) {
        return nullptr;
      }
      if (isa<clang::TranslationUnitDecl>(decl_context)) {
        context_->TODO(GetCurrentCppLocId(),
                       "interop with translation unit decl");
        return nullptr;
      }
      return cast<clang::NamedDecl>(decl_context);
    }
    case SemIR::StructValue::Kind: {
      auto type_inst_id =
          context_->types().GetTypeInstId(target_inst.type_id());
      auto callee = GetCallee(context_->sem_ir(), target_inst_id);
      if (auto* callee_function = std::get_if<SemIR::CalleeFunction>(&callee)) {
        return GetOrExportFunctionToCpp(*context_, SemIR::LocId(target_inst_id),
                                        callee_function->function_id,
                                        lookup.specific_id);
      } else if (auto param_class_type =
                     context_->insts().TryGetAs<SemIR::ParameterizedClassType>(
                         type_inst_id)) {
        return ExportParameterizedClassToCpp(*context_, *param_class_type);
      }

      return nullptr;
    }
    case CARBON_KIND(SemIR::FieldDecl field_decl): {
      return ExportFieldToCpp(*context_, target_inst_id, field_decl,
                              lookup.specific_id);
    }
    case CARBON_KIND(SemIR::VarStorage var_storage): {
      return ExportVarToCpp(*context_, target_inst_id, var_storage);
    }
    default:
      return nullptr;
  }
}

auto CarbonExternalASTSource::BuildCarbonNamespace() -> void {
  static const llvm::StringLiteral carbon_namespace_name = "Carbon";
  auto& ast_context = context_->ast_context();
  auto* identifier = &ast_context.Idents.get(carbon_namespace_name);

  auto* tu_decl = ast_context.getTranslationUnitDecl();

  // Create or find the semantic `::Carbon` namespace for this C++ domain, which
  // is used as the parent `DeclContext` for package sub-namespaces.
  auto& domain = context_->cpp_context()->domain();
  auto* semantic_carbon_namespace = domain.carbon_namespace();
  if (!semantic_carbon_namespace) {
    semantic_carbon_namespace =
        CreateSemanticNamespace(*context_, tu_decl, identifier);
    domain.set_carbon_namespace(semantic_carbon_namespace);
  }

  // Create or find the semantic sub-namespace for this file's package, which is
  // used as the parent `DeclContext` for package-scope entities so that the
  // package name is included in C++ mangled names.
  auto& package_scope =
      context_->name_scopes().Get(SemIR::NameScopeId::Package);
  auto package_name = context_->names().GetIRBaseName(package_scope.name_id());
  auto* package_identifier = &ast_context.Idents.get(package_name);
  auto* package_cpp_namespace = ExportNamespaceToCpp(
      *context_, semantic_carbon_namespace, package_identifier);

  auto package_key =
      SemIR::ClangDeclKey::ForNonFunctionDecl(package_cpp_namespace);
  auto package_clang_decl_id = context_->clang_decls().Add(
      {.key = package_key, .inst_id = SemIR::Namespace::PackageInstId});
  package_scope.set_clang_decl_context_id(package_clang_decl_id,
                                          /*is_cpp_scope=*/false);

  // Create a per-file lookup-only `::Carbon` namespace, mapped to the package
  // scope so that C++ lookups in `Carbon` find package-scope entities directly
  // (and do not find the current package name), and are isolated to this file.
  auto* lookup_carbon_namespace = clang::NamespaceDecl::Create(
      ast_context, tu_decl, /*Inline=*/false, clang::SourceLocation(),
      clang::SourceLocation(), identifier, /*PrevDecl=*/nullptr,
      /*Nested=*/false);
  tu_decl->addDecl(lookup_carbon_namespace);
  lookup_carbon_namespace->setHasExternalVisibleStorage();

  context_->cpp_context()->set_carbon_lookup_namespace(lookup_carbon_namespace);
  context_->cpp_context()->lookup_namespaces().Insert(
      SemIR::NameScopeId::Package, lookup_carbon_namespace);

  auto carbon_key =
      SemIR::ClangDeclKey::ForNonFunctionDecl(lookup_carbon_namespace);
  context_->clang_decls().Add(
      {.key = carbon_key, .inst_id = SemIR::Namespace::PackageInstId});
}

auto CarbonExternalASTSource::FindExternalVisibleDeclsByName(
    const clang::DeclContext* const_decl_context,
    clang::DeclarationName decl_name, const clang::DeclContext* /*OriginalDC*/)
    -> bool {
  // Clang expects us to modify the DeclContext but passes it as `const`.
  // TODO: Fix clang to pass in a mutable DeclContext.
  auto* decl_context = const_cast<clang::DeclContext*>(const_decl_context);

  auto clang_decl = GetCarbonOwnedDeclAsLookupContext(decl_context);
  if (!clang_decl) {
    return false;
  }

  auto* primary_context = decl_context->getPrimaryContext();
  if (auto* lookup_map = primary_context->getLookupPtr()) {
    if (auto it = lookup_map->find(decl_name);
        it != lookup_map->end() && !it->second.isNull()) {
      // We already exported declarations for this name, and may have been
      // asked again after `completeVisibleDeclsMap` re-enabled external
      // visible storage. Mark external lookup complete without re-exporting.
      //
      // Note that this only sets that there are no external decls from an AST
      // file, despite its name. External visible decls already added by other
      // AST sources, such as this one, are retained.
      SetNoExternalVisibleDeclsForName(primary_context, decl_name);
      return true;
    }
  }

  llvm::SmallVector<Check::LookupScope> lookup_scopes;

  // LocId::None seems fine here because we shouldn't produce any diagnostics
  // here - completeness should've been checked by clang before this point.
  if (!AppendLookupScopesForConstant(
          *context_, SemIR::LocId::None,
          context_->constant_values().Get(clang_decl->inst_id),
          SemIR::ConstantId::None, /*extended_scope=*/false, &lookup_scopes)) {
    return false;
  }

  clang::IdentifierInfo* identifier = nullptr;
  switch (decl_name.getNameKind()) {
    case clang::DeclarationName::Identifier: {
      identifier = decl_name.getAsIdentifierInfo();
      break;
    }
    case clang::DeclarationName::CXXConstructorName: {
      // The Carbon counterpart of a constructor is a function whose name
      // matches the class name.
      identifier =
          llvm::cast<clang::CXXRecordDecl>(decl_context)->getIdentifier();
      break;
    }
    default:
      SetNoExternalVisibleDeclsForName(primary_context, decl_name);
      return false;
  }

  auto name_id = AddIdentifierName(*context_, identifier->getName());

  LookupResult result{
      .specific_id = SemIR::SpecificId::None,
      .scope_result = SemIR::ScopeLookupResult::MakeNotFound(),
  };
  for (auto lookup_scope : lookup_scopes) {
    auto scope_id = lookup_scope.name_scope_id;
    if (!scope_id.has_value()) {
      continue;
    }
    result.scope_result =
        LookupNameInExactScope(*context_, GetCurrentCppLocId(), name_id,
                               scope_id, context_->name_scopes().Get(scope_id));
    result.specific_id = lookup_scope.specific_id;
    // TODO: If the name is found in multiple scopes, it should be treated as
    // ambiguous, possibly by adding all the results to the name lookup table
    // so Clang reports the ambiguity.
    if (result.scope_result.is_found()) {
      break;
    }
  }

  if (!result.scope_result.is_found()) {
    // Avoid caching a negative lookup, as a declaration with this name may be
    // added in Carbon later.
    if (auto* lookup_map = primary_context->getLookupPtr()) {
      if (auto it = lookup_map->find(decl_name);
          it != lookup_map->end() && it->second.isNull()) {
        lookup_map->erase(it);
      }
    }
    return false;
  }

  // Map the found Carbon entity to a Clang NamedDecl.
  CARBON_KIND_SWITCH(MapInstIdToClangDeclOrType(result)) {
    case CARBON_KIND(clang::NamedDecl* mapped_decl): {
      if (mapped_decl) {
        SetExternalVisibleDeclsForName(decl_context, decl_name, {mapped_decl});
        return true;
      } else {
        SetNoExternalVisibleDeclsForName(decl_context, decl_name);
        return false;
      }
    }

    case CARBON_KIND(clang::QualType type): {
      // Create a typedef declaration to model the type result. We create the
      // typedef declaration in whatever name context the lookup was performed
      // in, since we don't have a Carbon declaration to take a name scope from.
      // But if that context was a namespace, map from the lookup-only namespace
      // to the corresponding semantic namespace so that lookup-only
      // NamespaceDecls are never the parent DeclContext of exported entities.
      // TODO: If the type is a tag type that was declared with this name in
      // this context, use the tag decl directly.
      auto* semantic_decl_context = decl_context;
      if (auto namespace_info = context_->insts().TryGetAs<SemIR::Namespace>(
              clang_decl->inst_id)) {
        semantic_decl_context = ExportNameScopeToCpp(
            *context_, SemIR::LocId(result.scope_result.target_inst_id()),
            namespace_info->name_scope_id);
        if (!semantic_decl_context) {
          SetNoExternalVisibleDeclsForName(decl_context, decl_name);
          return false;
        }
      }
      auto& ast_context = context_->ast_context();
      auto loc = GetCppLocation(
          *context_, SemIR::LocId(result.scope_result.target_inst_id()));
      auto* typedef_decl = clang::TypedefDecl::Create(
          ast_context, semantic_decl_context, loc, loc, identifier,
          ast_context.getTrivialTypeSourceInfo(type, loc));
      if (isa<clang::CXXRecordDecl>(decl_context)) {
        typedef_decl->setAccess(
            MapToCppAccess(result.scope_result.access_kind()));
      }
      SetExternalVisibleDeclsForName(decl_context, decl_name, {typedef_decl});
      return true;
    }
  }
}

auto CarbonExternalASTSource::CompleteType(clang::TagDecl* tag_decl) -> void {
  auto* class_decl = dyn_cast<clang::CXXRecordDecl>(tag_decl);
  if (!class_decl) {
    // TODO: If we start producing clang EnumTypes, we may have to handle them
    // here too.
    return;
  }

  auto carbon_class_info =
      SemIR::GetAsCarbonOwnedClass(context_->sem_ir(), tag_decl);
  if (!carbon_class_info) {
    return;
  }
  auto& [class_type_id, class_type] = *carbon_class_info;

  auto context_fn = [](DiagnosticContextBuilder& /*builder*/) -> void {};
  if (!RequireCompleteType(*context_, class_type_id, GetCurrentCppLocId(),
                           context_fn)) {
    return;
  }

  auto& class_info = context_->classes().Get(class_type.class_id);
  class_decl->startDefinition();
  CARBON_CHECK(class_decl->hasDefinition());

  // If the Carbon class is final, mark the C++ class as also being `final`.
  // Abstract classes are handled when generating the destructor declaration.
  if (class_info.inheritance_kind == SemIR::Class::InheritanceKind::Final) {
    // TODO: Find the location of the `final` modifier and use it here.
    class_decl->addAttr(clang::FinalAttr::Create(
        context_->ast_context(),
        GetCppLocation(*context_, SemIR::LocId(class_info.definition_id))));
  }

  // If the Carbon class has a base class that we can map into C++, add that as
  // a C++ base class.
  auto base_type_id =
      class_info.GetBaseType(context_->sem_ir(), class_type.specific_id);
  if (base_type_id.has_value()) {
    auto base_loc = GetCppLocation(*context_, SemIR::LocId(class_info.base_id));
    if (auto base_type = MapToCppType(*context_, base_type_id);
        !base_type.isNull() && base_type->isStructureOrClassType() &&
        !context_->clang_sema().RequireCompleteType(
            base_loc, base_type, clang::diag::err_incomplete_base_class)) {
      bool is_virtual = false;
      bool is_base_of_class = true;
      clang::CXXBaseSpecifier base(
          base_loc, is_virtual, is_base_of_class, clang::AS_public,
          context_->ast_context().getTrivialTypeSourceInfo(base_type, base_loc),
          /*EllipsisLoc=*/clang::SourceLocation());
      clang::CXXBaseSpecifier* bases[1] = {&base};
      CARBON_CHECK(class_decl->hasDefinition());
      class_decl->setBases(bases, 1);
    }
  }

  ExportAllFieldsToCpp(*context_,
                       context_->types().GetTypeInstId(class_type_id));

  // TODO: support exporting destructors for generic classes.
  if (!llvm::isa<clang::ClassTemplateSpecializationDecl>(class_decl)) {
    class_decl->addDecl(
        ExportDestructorToCpp(*context_, class_info, class_decl));
  }

  // TODO: Import any special member functions that affect class properties.

  // Virtual functions whose definitions we have deferred generating until the
  // class is complete.
  struct PendingVirtualFunction {
    SemIR::LocId loc_id;
    SemIR::FunctionId function_id;
    clang::CXXMethodDecl* method_decl;
  };
  llvm::SmallVector<PendingVirtualFunction> pending_virtual_functions;

  if (class_info.vtable_decl_id.has_value()) {
    LoadImportRef(*context_, class_info.vtable_decl_id);
    auto canonical_vtable_decl_id =
        context_->constant_values().GetConstantInstId(
            class_info.vtable_decl_id);
    auto vtable_inst_block = context_->inst_blocks().Get(
        context_->vtables()
            .Get(context_->insts()
                     .GetAs<SemIR::VtableDecl>(canonical_vtable_decl_id)
                     .vtable_id)
            .virtual_functions_id);
    for (auto vtable_entry_id : vtable_inst_block) {
      if (!vtable_entry_id.has_value()) {
        continue;
      }

      const auto callee_function =
          GetCalleeAsFunction(context_->sem_ir(), vtable_entry_id);
      const SemIR::Function& function =
          context_->functions().Get(callee_function.function_id);

      // If this is a member of a base class, nothing to do here.
      if (function.parent_scope_id != class_info.scope_id) {
        continue;
      }
      auto* method_decl =
          cast_or_null<clang::CXXMethodDecl>(ExportVirtualFunctionDeclToCpp(
              *context_, SemIR::LocId(vtable_entry_id), class_decl,
              callee_function.function_id));
      if (!method_decl) {
        continue;
      }
      context_->clang_sema().AddOverriddenMethods(class_decl, method_decl);
      context_->clang_decls().Add(
          {.key = SemIR::ClangDeclKey::ForFunctionDecl(
               method_decl,
               MakeVirtualFunctionSignature(*context_, method_decl)),
           .inst_id = function.first_decl_id()});
      // An abstract function has no definition, so it doesn't need a thunk.
      if (function.virtual_modifier ==
          SemIR::Function::VirtualModifier::Abstract) {
        continue;
      }
      pending_virtual_functions.push_back(
          {.loc_id = SemIR::LocId(vtable_entry_id),
           .function_id = callee_function.function_id,
           .method_decl = method_decl});
    }
  }
  class_decl->completeDefinition();

  // Now the class is complete, we can define the virtual function thunks.
  if (llvm::isa<clang::ClassTemplateSpecializationDecl>(class_decl) &&
      !pending_virtual_functions.empty()) {
    context_->TODO(class_info.first_decl_id(),
                   "generic class overriding methods from a C++ virtual class");
  } else {
    for (auto virtual_fn : pending_virtual_functions) {
      DefineExportedVirtualFunction(*context_, virtual_fn.loc_id,
                                    virtual_fn.function_id,
                                    virtual_fn.method_decl);
    }
  }

  // Export friends.
  for (auto friend_scope : class_info.friend_scopes.entries()) {
    auto friend_inst_id = context_->constant_values().GetInstId(friend_scope);
    if (auto friend_class_type =
            context_->insts().TryGetAs<SemIR::ClassType>(friend_inst_id)) {
      const auto& friend_class_info =
          context_->classes().Get(friend_class_type->class_id);
      if (const auto* friend_clang_decl = context_->clang_decls().Lookup(
              friend_class_info.first_decl_id())) {
        auto* friend_tag_decl =
            llvm::cast<clang::TagDecl>(friend_clang_decl->decl());
        auto* friend_tsi = context_->ast_context().getTrivialTypeSourceInfo(
            context_->ast_context().getCanonicalTagType(friend_tag_decl));
        clang::FriendDecl::Create(context_->ast_context(), class_decl,
                                  /*L=*/clang::SourceLocation(), friend_tsi,
                                  /*FL=*/clang::SourceLocation());
      }
    }
    // TODO: support other kinds of friends.
  }
}

auto CarbonExternalASTSource::layoutRecordType(
    const clang::RecordDecl* record_decl, uint64_t& size, uint64_t& alignment,
    llvm::DenseMap<const clang::FieldDecl*, uint64_t>& field_offsets,
    llvm::DenseMap<const clang::CXXRecordDecl*, clang::CharUnits>& base_offsets,
    llvm::DenseMap<const clang::CXXRecordDecl*, clang::CharUnits>&
        vbase_offsets) -> bool {
  auto carbon_class_info =
      SemIR::GetAsCarbonOwnedClass(context_->sem_ir(), record_decl);
  if (!carbon_class_info) {
    return false;
  }
  auto& [class_type_id, class_type] = *carbon_class_info;

  // Clang should not have asked for the layout of an incomplete type, but check
  // now to be sure, and to generate a specific definition if needed.
  // TODO: Add a test for layout of a specific class once they're supported in
  // general.
  CompleteTypeOrCheckFail(*context_, class_type_id);

  ExportAllFieldsToCpp(*context_,
                       context_->types().GetTypeInstId(class_type_id));

  return ReadOnlyASTSource::layoutRecordType(
      record_decl, size, alignment, field_offsets, base_offsets, vbase_offsets);
}

// Parses a sequence of top-level declarations and forms a corresponding
// representation in the Clang AST. Unlike clang::ParseAST, does not finish the
// translation unit when EOF is reached.
static auto ParseTopLevelDecls(clang::Parser& parser,
                               clang::ASTConsumer& consumer) -> void {
  // C++20 module declarations aren't supported in inline Cpp code fragments,
  // nor yet in the main file of a hosted domain.
  auto module_import_state = clang::Sema::ModuleImportState::NotACXX20Module;

  // Parse top-level declarations until we see EOF. Do not parse EOF, as that
  // will cause the parser to end the translation unit prematurely.
  bool pass_to_consumer = true;
  while (parser.getCurToken().isNot(clang::tok::eof)) {
    clang::Parser::DeclGroupPtrTy decl_group;
    bool eof = parser.ParseTopLevelDecl(decl_group, module_import_state);
    CARBON_CHECK(!eof, "Should not parse decls at EOF");
    // If we got a null return and something *was* parsed, ignore it. This is
    // due to a top-level semicolon, an action override, or a parse error
    // skipping something.
    if (pass_to_consumer && decl_group &&
        !consumer.HandleTopLevelDecl(decl_group.get())) {
      // If the consumer rejects the declaration, stop passing declarations to
      // it. We still parse up to the EOF so that callers can rely on reaching
      // it.
      //
      // TODO: `clang::ParseAST` stops the entire compilation in this case,
      // including skipping `HandleTranslationUnit`. We should do the same, and
      // also not pass declarations from later inline C++ fragments to the
      // consumer.
      pass_to_consumer = false;
    }
  }
}

// Creates a top-level Clang module with a unique name based on `base_name`.
static auto CreateUniqueModule(SemIR::CppDomain& domain,
                               llvm::StringRef kind_prefix,
                               llvm::StringRef base_name) -> clang::Module* {
  auto& module_map = domain.clang_instance()
                         .getPreprocessor()
                         .getHeaderSearchInfo()
                         .getModuleMap();
  // Prefix the name with `<...>` so it can't collide with or be found by C++
  // `import` declarations or Clang module maps. Disambiguate if the same name
  // is used more than once, for example if a file is passed twice on the
  // command line.
  std::string module_name =
      llvm::formatv("{0} {1}", kind_prefix, base_name).str();
  for (int suffix = 2; module_map.findModule(module_name); ++suffix) {
    module_name =
        llvm::formatv("{0} {1} ({2})", kind_prefix, base_name, suffix).str();
  }
  return module_map.createModule(module_name, /*Parent=*/nullptr,
                                 /*IsFramework=*/false, /*IsExplicit=*/true);
}

// Generate a Clang module corresponding to the current Carbon file.
static auto CreateModuleForCarbonFile(SemIR::CppDomain& domain,
                                      const SemIR::File& file)
    -> clang::Module* {
  // TODO: Consider creating a parent module to hold all Carbon modules.
  // Consider naming the module after the package and library rather than using
  // the filename.
  auto* module = CreateUniqueModule(domain, "<carbon file>", file.filename());
  auto insert_result = domain.file_modules().Insert(file.check_ir_id(), module);
  CARBON_CHECK(insert_result.is_inserted());
  return module;
}

// Generates a Clang module corresponding to the given C++ header name. Note
// that this is separate from Clang's header -> module mapping. Even if a C++
// header is imported into Carbon, C++-side #includes of the same header are
// still treated as textual inclusions.
// Returns the module and a bool indicating whether it was newly created.
static auto GetOrCreateModuleForHeader(SemIR::CppDomain& domain,
                                       llvm::StringRef header_name)
    -> std::pair<clang::Module*, bool> {
  auto [it, added] = domain.header_modules().insert({header_name, nullptr});
  if (!added) {
    CARBON_CHECK(it->second);
    return {it->second, false};
  }

  it->second = CreateUniqueModule(domain, "<carbon header>", header_name);
  return {it->second, true};
}

// Parse the tokens that have been injected into the preprocessor in the given
// context.
static auto ParseInjectedTokens(CppContext& cpp_context) -> void {
  clang::Sema& sema = cpp_context.sema();
  clang::Parser& parser = cpp_context.parser();
  CARBON_CHECK(parser.getCurToken().is(clang::tok::eof));
  parser.ConsumeToken();
  ParseTopLevelDecls(parser, sema.getASTConsumer());
}

// Injects the C++ code in `buffer` into the Clang preprocessor. Returns the
// file ID of the injected buffer.
static auto InjectBuffer(CppContext& cpp_context, llvm::StringRef contents,
                         llvm::StringRef name, clang::SourceLocation import_loc)
    -> clang::FileID {
  auto buffer = llvm::MemoryBuffer::getMemBufferCopy(contents, name);

  clang::Preprocessor& preprocessor = cpp_context.sema().getPreprocessor();
  clang::FileID file_id =
      preprocessor.getSourceManager().createFileID(std::move(buffer));
  if (preprocessor.EnterSourceFile(file_id, nullptr, import_loc)) {
    CARBON_FATAL("Failed to enter buffer");
  }

  return file_id;
}

// Instruct the Clang preprocessor and Sema to enter the scope of the given
// module.
static auto EnterModule(CppContext& cpp_context, clang::Module* mod,
                        clang::SourceLocation loc) -> void {
  auto& preprocessor = cpp_context.sema().getPreprocessor();
  preprocessor.EnterSubmodule(mod, loc, /*ForPragma=*/false);
  preprocessor.EnterAnnotationToken(loc, clang::tok::annot_module_begin, mod);
  ParseInjectedTokens(cpp_context);
}

// Leave the current Clang module.
static auto LeaveModule(CppContext& cpp_context, clang::SourceLocation loc)
    -> void {
  CARBON_CHECK(loc.isValid());

  auto& preprocessor = cpp_context.sema().getPreprocessor();
  auto* mod = preprocessor.LeaveSubmodule(/*ForPragma=*/false);
  CARBON_CHECK(mod);

  // We *should* only need to enter one annotation token, but Clang has some
  // error recovery where Sema enters and never leaves an additional module if
  // it sees a `module;` directive in the source. So recover from this by
  // leaving modules until we find the preprocessor's module.
  while (true) {
    auto* sema_mod = cpp_context.sema().getCurrentModule();
    CARBON_CHECK(sema_mod, "Sema prematurely exited Carbon module");

    preprocessor.EnterAnnotationToken(loc, clang::tok::annot_module_end,
                                      sema_mod);
    ParseInjectedTokens(cpp_context);
    if (sema_mod == mod) {
      break;
    }
  }
}

// Imports the module `import_mod` into the current Clang state.
static auto ImportModule(CppContext& cpp_context, clang::Module* import_mod,
                         clang::SourceLocation loc) -> void {
  CARBON_CHECK(import_mod);
  cpp_context.sema().getModuleLoader().makeModuleVisible(
      import_mod, clang::Module::AllVisible, loc);
  cpp_context.sema().getPreprocessor().makeModuleVisible(import_mod, loc);
  cpp_context.sema().makeModuleVisible(import_mod, loc);
}

// Imports the header specified by the given import declaration.
static auto ImportHeader(Context& context, clang::Module* mod,
                         const Parse::Tree::PackagingNames& import) -> void {
  auto* cpp_context = context.cpp_context();
  CARBON_CHECK(cpp_context);

  clang::SourceLocation import_loc = GetCppLocation(context, import.node_id);

  // Import the corresponding module.
  auto name = context.string_literal_values().Get(import.library_id);
  auto [header_mod, added] =
      GetOrCreateModuleForHeader(cpp_context->domain(), name);

  // Re-export the header.
  // TODO: Only do this if the header is `export import`ed. For now we don't
  // syntactically allow `export` on `import Cpp ...` declarations.
  mod->Exports.push_back({header_mod, false});

  // If this is the first time we've seen an import of this header, build
  // the contents of its module now.
  if (added) {
    EnterModule(*cpp_context, header_mod, import_loc);

    // The header module re-exports everything it imports.
    header_mod->Exports.push_back({nullptr, true});

    RawStringOstream code_stream;
    GenerateLineMarker(context, code_stream,
                       context.tokens().GetLineNumber(
                           context.parse_tree().node_token(import.node_id)));
    if (name.starts_with('<') && name.ends_with('>')) {
      code_stream << "#include <"
                  << FormatEscaped(name.drop_front().drop_back()) << ">\n";
    } else {
      code_stream << "#include \"" << FormatEscaped(name) << "\"\n";
    }
    InjectBuffer(*cpp_context, code_stream.TakeStr(), "<header import>",
                 clang::SourceLocation());
    ParseInjectedTokens(*cpp_context);

    LeaveModule(*cpp_context, import_loc);
  }

  ImportModule(*cpp_context, header_mod, import_loc);
}

// Injects code to import the given set of headers into Clang and parses it as
// top-level declarations.
static auto ParseImports(Context& context,
                         llvm::ArrayRef<Parse::Tree::PackagingNames> imports)
    -> void {
  auto* cpp_context = context.cpp_context();
  CARBON_CHECK(cpp_context);

  auto& preprocessor = cpp_context->sema().getPreprocessor();
  auto filename = context.sem_ir().filename();

  // Enter the module for this file. Generate a placeholder empty buffer so we
  // can provide a location for entering the module.
  auto file_id =
      InjectBuffer(*cpp_context, "", filename, clang::SourceLocation());
  auto loc = preprocessor.getSourceManager().getLocForStartOfFile(file_id);
  auto* mod =
      CreateModuleForCarbonFile(cpp_context->domain(), context.sem_ir());
  EnterModule(*cpp_context, mod, loc);

  // Import the modules for all the imported IRs.
  for (const auto& import_ir : context.import_irs().values()) {
    if (!import_ir.sem_ir) {
      continue;
    }
    if (auto lookup = cpp_context->domain().file_modules().Lookup(
            import_ir.sem_ir->check_ir_id())) {
      auto* import_mod = lookup.value();
      ImportModule(*cpp_context, import_mod, loc);
      if (import_ir.is_export) {
        mod->Exports.push_back({import_mod, false});
      } else {
        mod->Imports.push_back(import_mod);
      }
    }
  }

  // For each imported C++ header, generate a module and include the header into
  // that module. For imported inline code, parse the code directly.
  for (const Parse::Tree::PackagingNames& import : imports) {
    if (import.inline_body_id.has_value()) {
      // `import Cpp inline "foo";` behaves the same as `inline Cpp "foo";`.
      auto code_token = context.parse_tree().node_token(import.inline_body_id);
      InjectAstFromInlineCode(
          context, import.inline_body_id,
          context.string_literal_values().Get(
              context.tokens().GetStringLiteralValue(code_token)));
    } else if (import.library_id.has_value()) {
      ImportHeader(context, mod, import);
    }
  }
}

namespace {

// An action and a set of registered Clang callbacks used to generate an AST
// from a set of Cpp imports.
class GenerateASTAction : public clang::ASTFrontendAction {
 public:
  explicit GenerateASTAction(llvm::ArrayRef<SemIR::CppInputFile> inputs,
                             llvm::LLVMContext* llvm_context)
      : inputs_(inputs), llvm_context_(llvm_context) {}

  auto code_generators() const -> llvm::ArrayRef<clang::CodeGenerator*> {
    return code_generators_;
  }

  auto TakeParser() -> std::unique_ptr<clang::Parser> {
    return std::move(parser_);
  }

 protected:
  auto CreateASTConsumer(clang::CompilerInstance& clang_instance,
                         llvm::StringRef /*file*/)
      -> std::unique_ptr<clang::ASTConsumer> override {
    if (!llvm_context_) {
      return std::make_unique<clang::ASTConsumer>();
    }
    // Build a code generator for each object file we will be building. For now
    // we assume that we want one object file per Carbon source file.
    // TODO: Only build CodeGenerators for the files we're actually generating
    // code for.
    // TODO: Consider supporting generating code for multiple Carbon files into
    // a single object file, for a faster `carbon build` mode.
    std::vector<std::unique_ptr<clang::ASTConsumer>> consumers;
    for (const auto& input : inputs_) {
      if (!input.is_lowered) {
        code_generators_.push_back(nullptr);
        continue;
      }
      // TODO: Filter what goes into each code generator. If there are strong
      // external C++ definitions in a Carbon file (for example, in inline C++
      // code), they should be emitted only in that one file.
      auto code_generator =
          std::unique_ptr<clang::CodeGenerator>(clang::CreateLLVMCodeGen(
              clang_instance.getDiagnostics(), input.filename,
              clang_instance.getVirtualFileSystemPtr(),
              clang_instance.getHeaderSearchOpts(),
              clang_instance.getPreprocessorOpts(),
              clang_instance.getCodeGenOpts(), *llvm_context_));
      code_generators_.push_back(code_generator.get());
      consumers.push_back(std::move(code_generator));
    }
    return std::make_unique<clang::MultiplexConsumer>(std::move(consumers));
  }

  auto BeginSourceFileAction(clang::CompilerInstance& /*clang_instance*/)
      -> bool override {
    return true;
  }

  // Parse the imports and inline C++ fragments. This is notionally very similar
  // to `clang::ParseAST`, which `ASTFrontendAction::ExecuteAction` calls, but
  // this version doesn't parse C++20 modules and stops just before reaching the
  // end of the translation unit.
  auto ExecuteAction() -> void override {
    clang::CompilerInstance& clang_instance = getCompilerInstance();
    clang_instance.createSema(getTranslationUnitKind(),
                              /*CompletionConsumer=*/nullptr);

    parser_ = std::make_unique<clang::Parser>(clang_instance.getPreprocessor(),
                                              clang_instance.getSema(),
                                              /*SkipFunctionBodies=*/false);

    clang_instance.getPreprocessor().enableIncrementalProcessing();
    clang_instance.getPreprocessor().EnterMainSourceFile();
    parser_->Initialize();

    if (auto* source = clang_instance.getASTContext().getExternalSource()) {
      source->StartTranslationUnit(&clang_instance.getASTConsumer());
    }

    clang_instance.getSema().ActOnStartOfTranslationUnit();

    ParseTopLevelDecls(*parser_, clang_instance.getASTConsumer());
  }

 private:
  llvm::ArrayRef<SemIR::CppInputFile> inputs_;
  llvm::LLVMContext* llvm_context_;
  llvm::SmallVector<clang::CodeGenerator*> code_generators_;
  std::unique_ptr<clang::Parser> parser_;
};

}  // namespace

// Installs a `MultiplexExternalSemaSource` as the external source of the given
// AST context, wrapping any existing source.
//
// We always build a multiplex source, even if there's only one child source.
// During lowering, the `CarbonExternalASTSource` can no longer be used (because
// it uses `Check::Context`), so a `ReadOnlyASTSource` is installed instead.
// However, clang internally keeps pointers to the top-level `ExternalASTSource`
// installed via `setExternalSource`, and those pointers aren't updated if
// `setExternalSource` is called again. By using `MultiplexExternalSemaSource`,
// we can keep the top-level `ExternalASTSource` pointer the same, and only
// update its children.
static auto InstallMultiplexSource(clang::ASTContext& ast) -> void {
  auto multiplex_source_ref_cnt_ptr =
      llvm::makeIntrusiveRefCnt<clang::MultiplexExternalSemaSource>();
  auto* multiplex_source = cast<clang::MultiplexExternalSemaSource>(
      multiplex_source_ref_cnt_ptr.get());
  if (auto* existing_source = llvm::cast_or_null<clang::ExternalSemaSource>(
          ast.getExternalSource())) {
    multiplex_source->AddSource(existing_source);
  }
  ast.setExternalSource(std::move(multiplex_source_ref_cnt_ptr));
}

// Initializes the Clang state by building a new compiler invocation,
// creating a diagnostics engine, and parsing a dummy main file containing a
// semicolon. Returns the initialized state, or null on failure.
auto InitializeCppDomain(
    Diagnostics::Consumer& consumer, llvm::ArrayRef<SemIR::CppInputFile> inputs,
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
    llvm::LLVMContext* llvm_context,
    std::shared_ptr<clang::CompilerInvocation> base_invocation)
    -> std::unique_ptr<SemIR::CppDomain> {
  std::shared_ptr<clang::CompilerInstance> clang_instance;
  llvm::IntrusiveRefCntPtr<clang::DiagnosticsEngine> diags;

  // Build a new invocation.
  auto invocation =
      std::make_shared<ShallowCopyCompilerInvocation>(*base_invocation);

  // Ask Clang to not leak memory.
  invocation->getFrontendOpts().DisableFree = false;

  // Build a diagnostics engine.
  diags = clang::CompilerInstance::createDiagnostics(
      *fs, invocation->getDiagnosticOpts(),
      MakeDiagnosticConsumer(consumer, invocation).release(),
      /*ShouldOwnClient=*/true);

  // Ensure any diagnostics emitted in this function are flushed before we
  // return.
  auto on_exit =
      llvm::scope_exit([&] { FlushDiagnosticConsumer(*diags->getClient()); });

  // Extract the input from the frontend invocation and make sure it makes
  // sense.
  const auto& clang_inputs = invocation->getFrontendOpts().Inputs;
  CARBON_CHECK(clang_inputs.size() == 1);
  CARBON_CHECK(clang_inputs[0].getKind().getLanguage() == clang::Language::CXX);
  CARBON_CHECK(clang_inputs[0].getKind().getFormat() ==
               clang::InputKind::Source);
  llvm::StringRef file_name = clang_inputs[0].getFile();

  // Remap the input file to a dummy buffer containing a semicolon to start
  // with an empty AST. Clang requires at least one token in the main file
  // to avoid assertion failures if it later encounters module declarations.
  // TODO: See if we can fix this by injecting code into the main file rather
  // than entering nested buffers.
  auto empty_buffer = llvm::MemoryBuffer::getMemBuffer(";");
  invocation->getPreprocessorOpts().addRemappedFile(file_name,
                                                    empty_buffer.release());

  clang_instance = std::make_shared<clang::CompilerInstance>(invocation);

  clang_instance->setDiagnostics(diags);
  clang_instance->setVirtualFileSystem(fs);
  clang_instance->createFileManager();
  clang_instance->createSourceManager();
  if (!clang_instance->createTarget()) {
    return nullptr;
  }

  GenerateASTAction action(inputs, llvm_context);
  if (!action.BeginSourceFile(*clang_instance, clang_inputs[0])) {
    return nullptr;
  }

  auto& ast = clang_instance->getASTContext();

  // Create an AST reader before we set up our own source. Clang does this
  // automatically later if we don't do it now, and will overwrite our external
  // source with its own when it does so.
  clang_instance->createASTReader();

  InstallMultiplexSource(ast);

  if (llvm::Error error = action.Execute()) {
    // `Execute` currently never fails, but its contract allows it to.
    CARBON_FATAL("Failed to execute clang action: {0}",
                 llvm::toString(std::move(error)));
  }

  auto parser = action.TakeParser();
  CARBON_CHECK(parser);

  CARBON_CHECK(action.code_generators().size() == inputs.size());
  return std::make_unique<SemIR::CppDomain>(
      std::move(clang_instance), std::move(parser), inputs,
      action.code_generators(), llvm_context);
}

// Checks that we're not trying to add C++ code to a hosted domain after its
// main file has been parsed.
static auto CheckCanAddCppCode(SemIR::CppDomain& domain) -> void {
  CARBON_CHECK(!domain.hosted_main_file_done(),
               "Adding C++ code after the hosted main file");
}

auto GenerateAst(Context& context,
                 llvm::ArrayRef<Parse::Tree::PackagingNames> imports,
                 SemIR::CppDomain& domain) -> bool {
  CARBON_CHECK(!context.cpp_context());
  CARBON_CHECK(!context.sem_ir().cpp_file());
  CheckCanAddCppCode(domain);

  // Register an annotation scope to flush any Clang diagnostics when we
  // return. This ensures C++ diagnostics get flushed before `diags` is
  // destroyed, and that diagnostics created here don't interleave with later
  // Carbon diagnostics.
  Diagnostics::AnnotationScope annotate_diagnostics(&context.emitter(),
                                                    [](auto& /*builder*/) {});

  auto clang_instance = domain.clang_instance_ptr();

  auto mangle_context = std::unique_ptr<clang::MangleContext>(
      clang_instance->getASTContext().createMangleContext());

  // Set up CppFile for the current SemIR::File.
  context.sem_ir().set_cpp_file(std::make_unique<SemIR::CppFile>(
      clang_instance, std::move(mangle_context), domain.llvm_context(),
      domain.GetCodeGenerator(context.sem_ir().check_ir_id()), &domain));

  // Set up CppContext for the current Context. In a hosted domain, Clang owns
  // the diagnostics consumer, and its diagnostics are not routed through
  // Carbon's diagnostics machinery.
  context.set_cpp_context(std::make_unique<CppContext>(
      domain,
      domain.is_hosted()
          ? nullptr
          : MakeContextDiagnosticListener(
                *clang_instance->getDiagnostics().getClient(), context)));

  // Add an external source referring to this context.
  auto* multiplex_source = cast<clang::MultiplexExternalSemaSource>(
      context.ast_context().getExternalSource());
  auto ast_source =
      llvm::makeIntrusiveRefCnt<CarbonExternalASTSource>(&context);
  multiplex_source->AddSource(ast_source);

  // Map the package scope to the Carbon namespace.
  ast_source->BuildCarbonNamespace();

  if (domain.IsHostUnit(context.sem_ir().check_ir_id())) {
    // In a hosted domain, the host's only C++ code is the C++ main file, which
    // is parsed at the top level rather than in a module for this file.
    CARBON_CHECK(imports.empty(),
                 "Hosted Carbon unit should not have C++ imports");
    // Make the C++ code from imported Carbon files visible to the main file.
    // TODO: Eventually this should be controlled by the C++ code.
    auto loc = context.ast_context().getSourceManager().getLocForStartOfFile(
        context.ast_context().getSourceManager().getMainFileID());
    for (const auto& import_ir : context.import_irs().values()) {
      if (!import_ir.sem_ir) {
        continue;
      }
      if (auto lookup =
              domain.file_modules().Lookup(import_ir.sem_ir->check_ir_id())) {
        ImportModule(*context.cpp_context(), lookup.value(), loc);
      }
    }
    // The main file is parsed by `ParseHostedMainFile` once the `Cpp` package
    // has been set up.
    return true;
  }

  // Parse the imports-as-#includes buffer.
  ParseImports(context, imports);
  return true;
}

// Parses the main file of a hosted domain. This is notionally the same as the
// parsing loop in `clang::ParseAST`, except that it stops just before reaching
// the end of the translation unit so that Carbon can finish checking the host
// unit before the translation unit is ended.
static auto ParseHostedMainFile(SemIR::CppDomain& domain) -> void {
  auto& parser = domain.parser();
  auto& sema = domain.clang_instance().getSema();
  auto& preprocessor = sema.getPreprocessor();
  auto& source_manager = preprocessor.getSourceManager();
  CARBON_CHECK(parser.getCurToken().is(clang::tok::eof),
               "Should be at the end of the hosted preamble");

  // Enter the real main file at the top level. This is done with incremental
  // processing disabled, so that reaching the end of it ends the translation
  // unit. See `CreateHostedCppDomain` for details.
  preprocessor.enableIncrementalProcessing(false);
  auto main_file_id = source_manager.getMainFileID();
  if (preprocessor.EnterSourceFile(main_file_id, /*CurDir=*/nullptr,
                                   clang::SourceLocation())) {
    // Clang already loaded the main file when beginning the source file, so
    // entering it can't fail.
    CARBON_FATAL("Failed to enter main file");
  }
  parser.ConsumeToken();

  // If we crash while parsing, report the location, as `clang::ParseAST` does.
  PrettyStackTraceFunction crash_info([&](llvm::raw_ostream& out) {
    const auto& token = parser.getCurToken();
    if (token.is(clang::tok::eof)) {
      out << "<eof> parser at end of file\n";
      return;
    }
    token.getLocation().print(out, source_manager);
    out << ": parsing C++ main file\n";
  });
  llvm::TimeTraceScope time_scope("Frontend");

  clang::EnterExpressionEvaluationContext potentially_evaluated(
      sema, clang::Sema::ExpressionEvaluationContext::PotentiallyEvaluated);
  ParseTopLevelDecls(parser, sema.getASTConsumer());
}

auto MaybeParseHostedMainFile(Context& context) -> void {
  auto* cpp_context = context.cpp_context();
  if (!cpp_context ||
      !cpp_context->domain().IsHostUnit(context.sem_ir().check_ir_id())) {
    return;
  }
  auto& domain = cpp_context->domain();

  // No more C++ code can be added before the main file after this point.
  // `CheckParseTrees` checks the host unit after all other units, so they've
  // already added all their C++ code.
  domain.set_hosted_main_file_done();

  // If there were errors in the Carbon code, or Clang has found errors in this
  // translation unit, for example in C++ code imported by Carbon, don't parse
  // the main file: it would likely produce follow-on errors, and might try to
  // use invalid Carbon entities. The translation unit is still ended by
  // `FinishHostedCppDomain`.
  if (domain.hosted_carbon_has_errors() || domain.hosted_clang_has_errors()) {
    return;
  }

  ParseHostedMainFile(domain);
}

auto InjectAstFromInlineCode(Context& context, SemIR::LocId loc_id,
                             llvm::StringRef source_code) -> void {
  auto* cpp_context = context.cpp_context();
  CARBON_CHECK(cpp_context);
  CheckCanAddCppCode(cpp_context->domain());

  RawStringOstream code_stream;
  AppendInlineCode(context, code_stream,
                   context.parse_tree().node_token(loc_id.node_id()),
                   source_code);

  // Clang will have generated a suitable error if this fails. There's nothing
  // more to do here.
  InjectBuffer(*cpp_context, code_stream.TakeStr(), "<inline c++>",
               GetCppLocation(context, loc_id));
  ParseInjectedTokens(*cpp_context);
}

auto FinalizeCppAstFragment(Context& context) -> void {
  // `FinalizeCppAst` operates very close to where AST fragment is
  // nullified. Builds may call this function with a null AST fragment,
  // so we exit early in the case where it's null.
  //
  // TODO: investigate if we can avoid AST fragment resolution when the
  // fragment is null.
  if (!context.cpp_context()) {
    return;
  }

  // Finalize the per-Context AST fragment. The final ActOnEndOfTranslationUnit
  // call for the CppDomain is performed once all files sharing the domain have
  // been checked, in FinalizeCppDomain or, for a hosted domain,
  // FinishHostedCppDomain.
  context.cpp_context()->sema().ActOnEndOfTranslationUnitFragment(
      clang::TUFragmentKind::Normal);
  // A hosted domain uses Clang's own diagnostic consumer rather than one from
  // `MakeDiagnosticConsumer`, and Clang flushes it.
  if (!context.cpp_context()->domain().is_hosted()) {
    FlushDiagnosticConsumer(
        *context.cpp_context()->sema().getDiagnostics().getClient());
  }
  context.emitter().Flush();
}

auto DisconnectCppAst(Context& context) -> void {
  // `DisconnectCppAst` operates very close to where AST fragment is
  // nullified. Builds may call this function with a null AST fragment,
  // so we exit early in the case where it's null.
  //
  // TODO: investigate if we can avoid AST fragment disconnection when
  // the fragment is null.
  if (!context.cpp_context()) {
    return;
  }

  bool is_host = context.cpp_context()->domain().IsHostUnit(
      context.sem_ir().check_ir_id());

  // Leave the module we entered to encapsulate the contents of this Carbon
  // file. This happens here rather than in `FinalizeCppAstFragment`, because
  // that can run more than once for a file, but the module is only entered
  // once. The host of a hosted domain doesn't enter a module.
  if (!is_host) {
    auto end_loc_id =
        SemIR::LocId(*(context.sem_ir().parse_tree().postorder().end() - 1));
    // Shuffle the end of file location back by one character to work around a
    // Clang bug: if we give Clang the end-of-file location, it will replace
    // the location with the include location without checking whether the
    // file was actually included, and then crash because it picked an invalid
    // location! This isn't possible if the file is empty, which can happen
    // when Clang hosts the compilation, because then every file has a C++
    // context. In that case, use a location in a separate non-empty buffer.
    auto end_loc = GetCppLocation(context, end_loc_id);
    auto& source_manager = context.ast_context().getSourceManager();
    if (source_manager.getFileOffset(end_loc) > 0) {
      end_loc = end_loc.getLocWithOffset(-1);
    } else {
      auto file_id =
          source_manager.createFileID(llvm::MemoryBuffer::getMemBufferCopy(
              " ", context.sem_ir().filename()));
      end_loc = source_manager.getLocForStartOfFile(file_id);
    }
    LeaveModule(*context.cpp_context(), end_loc);
  }

  // Hide the per-file lookup-only `::Carbon` namespace from the further lookup
  // results and remove it from the translation unit's name lookup table if it's
  // already there, so that subsequent files in a shared C++ AST domain do not
  // see it.
  if (auto* lookup_ns = context.cpp_context()->carbon_lookup_namespace()) {
    lookup_ns->clearIdentifierNamespace();
    auto* tu_decl = context.ast_context().getTranslationUnitDecl();
    if (auto* lookup = tu_decl->getLookupPtr()) {
      if (auto it = lookup->find(lookup_ns->getDeclName());
          it != lookup->end()) {
        it->second.remove(lookup_ns);
      }
    }
  }

  // Remove the `CarbonExternalASTSource` installed in `GenerateAst` and
  // replace it with a `ReadOnlyASTSource`. This is necessary because
  // the source may be accessed later during lowering, but the
  // `CarbonExternalASTSource` has a pointer to `Check::Context` that
  // will not remain valid.
  auto* multiplex_source = cast<clang::MultiplexExternalSemaSource>(
      context.ast_context().getExternalSource());
  multiplex_source->EraseIf([](const auto& src) {
    return llvm::isa<CarbonExternalASTSource>(src.get());
  });
  multiplex_source->AddSource(
      llvm::makeIntrusiveRefCnt<SemIR::ReadOnlyASTSource>(context.sem_ir()));

  // We don't call FrontendAction::EndSourceFile, because that destroys the AST.
  context.set_cpp_context(nullptr);
}

auto FinalizeCppDomain(SemIR::CppDomain& domain) -> void {
  if (domain.clang_instance_ptr()) {
    domain.clang_instance().getSema().ActOnEndOfTranslationUnit();
    FlushDiagnosticConsumer(
        *domain.clang_instance().getDiagnostics().getClient());
  }
}

auto CreateHostedCppDomain(clang::CompilerInstance& clang_instance,
                           clang::TranslationUnitKind tu_kind,
                           llvm::LLVMContext* llvm_context)
    -> std::unique_ptr<SemIR::CppDomain> {
  CARBON_CHECK(clang_instance.hasASTContext() && !clang_instance.hasSema(),
               "Hosted domain requires an AST context and no Sema");
  // Errors from earlier inputs of the same `-cc1` invocation don't affect this
  // translation unit.
  unsigned initial_clang_error_count =
      clang_instance.getDiagnostics().getNumErrors();

  // Create an AST reader before we set up our own source. Clang does this
  // automatically later if we don't do it now, for example when we make a
  // module visible, and will overwrite our external source with its own when
  // it does so.
  if (!clang_instance.getASTReader()) {
    clang_instance.createASTReader();
  }

  // The external source needs to be in place before `Sema` is created, so
  // that `Sema` can initialize it.
  InstallMultiplexSource(clang_instance.getASTContext());
  clang_instance.createSema(tu_kind, /*CompletionConsumer=*/nullptr);

  auto& sema = clang_instance.getSema();
  // Collect statistics in `Sema` if requested, as `clang::ParseAST` does.
  sema.CollectStats = clang_instance.getFrontendOpts().ShowStats;
  auto& preprocessor = clang_instance.getPreprocessor();
  auto& source_manager = clang_instance.getSourceManager();
  auto parser = std::make_unique<clang::Parser>(
      preprocessor, sema,
      static_cast<bool>(clang_instance.getFrontendOpts().SkipFunctionBodies));

  // Carbon files may inject C++ code into the translation unit before the main
  // file is parsed, for example for their `import Cpp` declarations. Clang
  // can't inject code before the main file once it has been entered, because
  // the injected code would be followed by the main file rather than by an
  // end-of-file token. So we initially enter an empty placeholder as the main
  // file, with incremental processing enabled. This processes the predefines
  // buffer, including any `-include`d files, and then leaves the preprocessor
  // in the same state as for a Carbon compilation, where code can be injected.
  // The real main file is entered once Carbon is ready to parse it.
  //
  // TODO: This doesn't support skipping a precompiled preamble in the main
  // file, precompiled headers that end in the main file, nor C++20 modules in
  // the main file. Callers are expected to reject these.
  //
  // The placeholder contains a null preprocessing directive (`#`) rather than
  // being completely empty: Clang asserts that the main file had at least one
  // preprocessing token if it later diagnoses an unexpected C++20 module
  // declaration.
  auto real_main_file_id = source_manager.getMainFileID();
  auto placeholder_file_id = source_manager.createFileID(
      llvm::MemoryBuffer::getMemBuffer("#\n", "<carbon hosted preamble>"));
  source_manager.setMainFileID(placeholder_file_id);
  preprocessor.enableIncrementalProcessing();
  preprocessor.EnterMainSourceFile();
  source_manager.setMainFileID(real_main_file_id);

  // Tell the header info that the main file was entered, as
  // `Preprocessor::EnterMainSourceFile` would. Code injected before the main
  // file is entered treats the main file as its includer, which requires this,
  // and this also prevents the main file from being re-entered if it's later
  // `#import`ed.
  if (auto file_entry =
          source_manager.getFileEntryRefForID(real_main_file_id)) {
    preprocessor.markIncluded(*file_entry);
  }

  if (auto* source = clang_instance.getASTContext().getExternalSource()) {
    source->StartTranslationUnit(&sema.getASTConsumer());
  }

  // If the preprocessor skipped everything, for example when using a PCH that
  // ends at a through header or `#pragma hdrstop`, there won't be any tokens
  // or a lexer. The caller is expected to reject these cases beforehand.
  if (!preprocessor.getCurrentLexer()) {
    return nullptr;
  }
  parser->Initialize();
  sema.ActOnStartOfTranslationUnit();

  // Parse any `-include`d files, stopping at the end of the placeholder.
  ParseTopLevelDecls(*parser, sema.getASTConsumer());

  // Clang owns the compiler instance, so don't let the domain manage its
  // lifetime.
  std::shared_ptr<clang::CompilerInstance> unowned_instance(
      std::shared_ptr<void>(), &clang_instance);
  auto domain = std::make_unique<SemIR::CppDomain>(
      std::move(unowned_instance), std::move(parser),
      /*inputs=*/llvm::ArrayRef<SemIR::CppInputFile>(),
      /*code_generators=*/llvm::ArrayRef<clang::CodeGenerator*>(),
      llvm_context);
  domain->set_hosted(initial_clang_error_count);
  return domain;
}

auto FinishHostedCppDomain(SemIR::CppDomain& domain) -> void {
  CARBON_CHECK(domain.is_hosted());
  CARBON_CHECK(domain.hosted_main_file_done(),
               "Host unit didn't parse or skip the main file");
  auto& sema = domain.clang_instance().getSema();

  // Parse the EOF token. This ends the translation unit in `Sema`.
  auto& parser = domain.parser();
  CARBON_CHECK(parser.getCurToken().is(clang::tok::eof));
  clang::Parser::DeclGroupPtrTy decl_group;
  auto import_state = clang::Sema::ModuleImportState::NotACXX20Module;
  bool eof = parser.ParseTopLevelDecl(decl_group, import_state);
  CARBON_CHECK(eof, "Should be at EOF");

  // Process any top-level decls generated by `#pragma weak`.
  for (clang::Decl* decl : sema.WeakTopLevelDecls()) {
    sema.getASTConsumer().HandleTopLevelDecl(clang::DeclGroupRef(decl));
  }
}

}  // namespace Carbon::Check
