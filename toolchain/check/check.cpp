// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/check.h"

#include <string>
#include <utility>

#include "clang/AST/ASTContext.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Sema/MultiplexExternalSemaSource.h"
#include "clang/Sema/Sema.h"
#include "common/check.h"
#include "common/map.h"
#include "common/pretty_stack_trace_function.h"
#include "toolchain/check/check_unit.h"
#include "toolchain/check/context.h"
#include "toolchain/check/cpp/generate_ast.h"
#include "toolchain/check/cpp/import.h"
#include "toolchain/check/diagnostic_emitter.h"
#include "toolchain/check/diagnostic_helpers.h"
#include "toolchain/diagnostics/consumer.h"
#include "toolchain/diagnostics/diagnostic.h"
#include "toolchain/diagnostics/format_providers.h"
#include "toolchain/lex/token_kind.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/parse/tree.h"
#include "toolchain/sem_ir/cpp_domain.h"
#include "toolchain/sem_ir/file.h"
#include "toolchain/sem_ir/formatter.h"
#include "toolchain/sem_ir/read_only_ast_source.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

// The package and library names, used as map keys.
using ImportKey = std::pair<llvm::StringRef, llvm::StringRef>;

// Returns a key form of the package object. file_package_id is only used for
// imports, not the main package declaration; as a consequence, it will be
// `None` for the main package declaration.
static auto GetImportKey(UnitAndImports& unit_info,
                         PackageNameId file_package_id,
                         Parse::Tree::PackagingNames names) -> ImportKey {
  auto* stores = unit_info.unit->value_stores;
  PackageNameId package_id =
      names.package_id.has_value() ? names.package_id : file_package_id;
  llvm::StringRef package_name;
  if (package_id.has_value()) {
    auto package_ident_id = package_id.AsIdentifierId();
    package_name = package_ident_id.has_value()
                       ? stores->identifiers().Get(package_ident_id)
                       : package_id.AsSpecialName();
  }
  llvm::StringRef library_name =
      names.library_id.has_value()
          ? stores->string_literal_values().Get(names.library_id)
          : "";
  return {package_name, library_name};
}

static constexpr llvm::StringLiteral MainPackageName = "Main";

static auto RenderImportKey(ImportKey import_key) -> std::string {
  if (import_key.first.empty()) {
    import_key.first = MainPackageName;
  }
  if (import_key.second.empty()) {
    return import_key.first.str();
  }
  return llvm::formatv("{0}//{1}", import_key.first, import_key.second).str();
}

// Marks an import as required on both the source and target file.
//
// The ID comparisons between the import and unit are okay because they both
// come from the same file.
static auto TrackImport(Map<ImportKey, UnitAndImports*>& api_map,
                        Map<ImportKey, Parse::NodeId>* explicit_import_map,
                        UnitAndImports& unit_info,
                        Parse::Tree::PackagingNames import, bool fuzzing)
    -> void {
  if (import.package_id == PackageNameId::Cpp) {
    if (!explicit_import_map) {
      // Don't diagnose the implicit import in `impl package Cpp`, because we'll
      // have diagnosed the use of `Cpp` in the declaration.
      return;
    }
    if (fuzzing) {
      // Clang is not crash-resilient.
      CARBON_DIAGNOSTIC(CppInteropFuzzing, Error,
                        "`Cpp` import found during fuzzing");
      unit_info.emitter.Emit(import.node_id, CppInteropFuzzing);
      return;
    }
    unit_info.cpp_imports.push_back(import);
    return;
  }
  if (import.inline_body_id.has_value()) {
    CARBON_DIAGNOSTIC(InlineImportNotCpp, Error,
                      "`inline` import not in package `Cpp`");
    unit_info.emitter.Emit(import.node_id, InlineImportNotCpp);
    return;
  }

  const auto& packaging = unit_info.parse_tree().packaging_decl();
  PackageNameId file_package_id =
      packaging ? packaging->names.package_id : PackageNameId::None;
  const auto import_key = GetImportKey(unit_info, file_package_id, import);

  // True if the import has `Main` as the package name, even if it comes from
  // the file's packaging (diagnostics may differentiate).
  bool is_explicit_main = import_key.first == MainPackageName;

  // Explicit imports need more validation than implicit ones. We try to do
  // these in an order of imports that should be removed, followed by imports
  // that might be valid with syntax fixes.
  if (explicit_import_map) {
    // Diagnose redundant imports.
    if (auto insert_result =
            explicit_import_map->Insert(import_key, import.node_id);
        !insert_result.is_inserted()) {
      CARBON_DIAGNOSTIC(RepeatedImport, Error,
                        "library imported more than once");
      CARBON_DIAGNOSTIC_LABEL(FirstImported, Info, "first import here");
      unit_info.emitter.Build(import.node_id, RepeatedImport)
          .Attach(insert_result.value(), FirstImported)
          .Emit();
      return;
    }

    // True if the file's package is implicitly `Main` (by omitting an explicit
    // package name).
    bool is_file_implicit_main =
        !packaging || !packaging->names.package_id.has_value();
    // True if the import is using implicit "current package" syntax (by
    // omitting an explicit package name).
    bool is_import_implicit_current_package = !import.package_id.has_value();
    // True if the import is using `default` library syntax.
    bool is_import_default_library = !import.library_id.has_value();
    // True if the import and file point at the same package, even by
    // incorrectly specifying the current package name to `import`.
    bool is_same_package = is_import_implicit_current_package ||
                           import.package_id == file_package_id;
    // True if the import points at the same library as the file's library.
    bool is_same_library =
        is_same_package &&
        (packaging ? import.library_id == packaging->names.library_id
                   : is_import_default_library);

    // Diagnose explicit imports of the same library, whether from `api` or
    // `impl`.
    if (is_same_library) {
      CARBON_DIAGNOSTIC(ExplicitImportApi, Error,
                        "explicit import of `api` from `impl` file is "
                        "redundant with implicit import");
      CARBON_DIAGNOSTIC(ImportSelf, Error, "file cannot import itself");
      bool is_impl = !packaging || packaging->is_impl;
      unit_info.emitter.Emit(import.node_id,
                             is_impl ? ExplicitImportApi : ImportSelf);
      return;
    }

    // Diagnose explicit imports of `Main//default`. There is no `api` for it.
    // This lets other diagnostics handle explicit `Main` package naming.
    if (is_file_implicit_main && is_import_implicit_current_package &&
        is_import_default_library) {
      CARBON_DIAGNOSTIC(ImportMainDefaultLibrary, Error,
                        "cannot import `Main//default`");
      unit_info.emitter.Emit(import.node_id, ImportMainDefaultLibrary);

      return;
    }

    if (!is_import_implicit_current_package) {
      // Diagnose explicit imports of the same package that use the package
      // name.
      if (is_same_package || (is_file_implicit_main && is_explicit_main)) {
        CARBON_DIAGNOSTIC(
            ImportCurrentPackageByName, Error,
            "imports from the current package must omit the package name");
        unit_info.emitter.Emit(import.node_id, ImportCurrentPackageByName);
        return;
      }

      // Diagnose explicit imports from `Main`.
      if (is_explicit_main) {
        CARBON_DIAGNOSTIC(ImportMainPackage, Error,
                          "cannot import `Main` from other packages");
        unit_info.emitter.Emit(import.node_id, ImportMainPackage);
        return;
      }
    }
  } else if (is_explicit_main) {
    // An implicit import with an explicit `Main` occurs when a `package` rule
    // has bad syntax, which will have been diagnosed when building the API map.
    // As a consequence, we return silently.
    return;
  }

  // Get the package imports, or create them if this is the first.
  auto create_imports = [&]() -> int32_t {
    int32_t index = unit_info.package_imports.size();
    unit_info.package_imports.push_back(
        PackageImports(import.package_id, import.node_id));
    return index;
  };
  auto insert_result =
      unit_info.package_imports_map.Insert(import.package_id, create_imports);
  PackageImports& package_imports =
      unit_info.package_imports[insert_result.value()];

  if (auto api_lookup = api_map.Lookup(import_key)) {
    // Add references between the file and imported api.
    UnitAndImports* api = api_lookup.value();
    package_imports.imports.push_back({import, api});
    ++unit_info.imports_remaining;
    api->incoming_imports.push_back(&unit_info);

    // If this is the implicit import, note we have it.
    if (!explicit_import_map) {
      CARBON_CHECK(!unit_info.api_for_impl);
      unit_info.api_for_impl = api;
    }
  } else {
    // The imported api is missing.
    package_imports.has_load_error = true;
    CARBON_DIAGNOSTIC(LibraryApiNotFound, Error,
                      "corresponding API for '{0}' not found", std::string);
    CARBON_DIAGNOSTIC(ImportNotFound, Error, "imported API '{0}' not found",
                      std::string);
    unit_info.emitter.Emit(
        import.node_id,
        explicit_import_map ? ImportNotFound : LibraryApiNotFound,
        RenderImportKey(import_key));
  }
}

// Builds a map of `api` files which might be imported. Also diagnoses issues
// related to the packaging because the strings are loaded as part of getting
// the ImportKey (which we then do for `impl` files too).
//
// `hosted_domain` is the hosted C++ domain for a C++ translation unit, if any.
// Its host unit isn't an `api` file and has no packaging to diagnose, so it's
// skipped.
static auto BuildApiMapAndDiagnosePackaging(
    llvm::MutableArrayRef<UnitAndImports> unit_infos,
    const SemIR::CppDomain* hosted_domain) -> Map<ImportKey, UnitAndImports*> {
  Map<ImportKey, UnitAndImports*> api_map;
  for (auto& unit_info : unit_infos) {
    if (hosted_domain &&
        hosted_domain->IsHostUnit(unit_info.unit->sem_ir->check_ir_id())) {
      continue;
    }
    const auto& packaging = unit_info.parse_tree().packaging_decl();
    // An import key formed from the `package` or `library` declaration. Or, for
    // Main//default, a placeholder key.
    auto import_key = packaging ? GetImportKey(unit_info, PackageNameId::None,
                                               packaging->names)
                                // Construct a boring key for Main//default.
                                : ImportKey{"", ""};

    // Diagnose restricted package names before they become marked as possible
    // APIs.
    if (import_key.first == MainPackageName) {
      CARBON_DIAGNOSTIC(ExplicitMainPackage, Error,
                        "`Main//default` must omit `package` declaration");
      CARBON_DIAGNOSTIC(
          ExplicitMainLibrary, Error,
          "use `library` declaration in `Main` package libraries");
      unit_info.emitter.Emit(packaging->names.node_id,
                             import_key.second.empty() ? ExplicitMainPackage
                                                       : ExplicitMainLibrary);
      continue;
    }
    if (packaging && packaging->names.package_id == PackageNameId::Cpp) {
      CARBON_DIAGNOSTIC(CppPackageDeclaration, Error,
                        "`Cpp` cannot be used by a `package` declaration");
      unit_info.emitter.Emit(packaging->names.node_id, CppPackageDeclaration);
      continue;
    }

    bool is_impl = packaging && packaging->is_impl;

    // Add to the `api` map and diagnose duplicates. This occurs before the
    // file extension check because we might emit both diagnostics in situations
    // where the user forgets (or has syntax errors with) a package line
    // multiple times.
    if (!is_impl) {
      auto insert_result = api_map.Insert(import_key, &unit_info);
      if (!insert_result.is_inserted()) {
        llvm::StringRef prev_filename =
            insert_result.value()->source().filename();
        if (packaging) {
          CARBON_DIAGNOSTIC(DuplicateLibraryApi, Error,
                            "library's API previously provided by `{0}`",
                            std::string);
          unit_info.emitter.Emit(packaging->names.node_id, DuplicateLibraryApi,
                                 prev_filename.str());
        } else {
          CARBON_DIAGNOSTIC(DuplicateMainApi, Error,
                            "`Main//default` previously provided by `{0}`",
                            std::string);
          // Use `NodeId::None` because there's no node to associate with.
          unit_info.emitter.Emit(Parse::NodeId::None, DuplicateMainApi,
                                 prev_filename.str());
        }
      }
    }

    // Validate file extensions. Note imports rely the packaging declaration,
    // not the extension. If the input is not a regular file, for example
    // because it is stdin, no filename checking is performed.
    if (unit_info.source().is_regular_file()) {
      auto filename = unit_info.source().filename();
      static constexpr llvm::StringLiteral ApiExt = ".carbon";
      static constexpr llvm::StringLiteral ImplExt = ".impl.carbon";
      bool is_api_with_impl_ext = !is_impl && filename.ends_with(ImplExt);
      auto want_ext = is_impl ? ImplExt : ApiExt;
      if (is_api_with_impl_ext || !filename.ends_with(want_ext)) {
        // The diagnostic is about the file rather than anything in it, so
        // there is no range to mark and the hint goes in the message: a label
        // would have no location of its own to be drawn at.
        CARBON_DIAGNOSTIC(
            IncorrectExtension, Error,
            "file extension of `{0:.impl|}.carbon` required for {0:`impl`|api}"
            "{1:; `.impl.carbon` names an `impl` file|}",
            Diagnostics::BoolAsSelect, Diagnostics::BoolAsSelect);
        unit_info.emitter.Emit(
            packaging ? packaging->names.node_id : Parse::NodeId::None,
            IncorrectExtension, is_impl, is_api_with_impl_ext);
      }
    }
  }
  return api_map;
}

// Tracks the implicit imports of a Clang-hosted unit, which imports the library
// of each unit listed in `cpp_host.imports`.
static auto TrackCppHostImports(
    Map<ImportKey, UnitAndImports*>& api_map,
    Map<ImportKey, Parse::NodeId>& explicit_import_map,
    UnitAndImports& host_info, llvm::MutableArrayRef<UnitAndImports> unit_infos,
    const CheckParseTreesOptions::CppHost& cpp_host, bool fuzzing) -> void {
  Map<SemIR::CheckIRId, UnitAndImports*> units_by_id;
  units_by_id.GrowForInsertCount(unit_infos.size());
  for (auto& info : unit_infos) {
    auto insert_result =
        units_by_id.Insert(info.unit->sem_ir->check_ir_id(), &info);
    CARBON_CHECK(insert_result.is_inserted(), "Duplicate CheckIRId {0}",
                 info.unit->sem_ir->check_ir_id());
  }

  auto* host_stores = host_info.unit->value_stores;
  for (auto import_ir_id : cpp_host.imports) {
    auto lookup_unit = units_by_id.Lookup(import_ir_id);
    // The driver doesn't check a host unless all of its inputs were loaded.
    CARBON_CHECK(lookup_unit, "Missing unit for C++ host import");
    auto* import_info = lookup_unit.value();

    const auto& packaging = import_info->parse_tree().packaging_decl();
    if (packaging && packaging->is_impl) {
      // Implementation files are compiled, but there's nothing to import.
      continue;
    }

    // Libraries in the `Main` package aren't exposed in a package namespace
    // under `Carbon`, and the default `Main` library can't be imported at all.
    // TODO: Decide whether and how to expose `Main` libraries to C++.
    if (!packaging || !packaging->names.package_id.has_value()) {
      CARBON_DIAGNOSTIC(CppHostImportFromMainPackage, Error,
                        "library in `Main` package used from C++; add a "
                        "`package` declaration");
      import_info->emitter.Emit(
          packaging ? packaging->names.node_id : Parse::NodeId::None,
          CppHostImportFromMainPackage);
      continue;
    }

    // Only import the library if this unit provides its API. Otherwise, the
    // problem has already been diagnosed; for example, the library may be
    // provided by more than one unit, or use a reserved package name.
    auto lookup = api_map.Lookup(
        GetImportKey(*import_info, PackageNameId::None, packaging->names));
    if (!lookup || lookup.value() != &*import_info) {
      continue;
    }

    // Form the import using the host's value stores.
    auto* import_stores = import_info->unit->value_stores;
    Parse::Tree::PackagingNames names = {
        .node_id = Parse::NodeId::None,
        .package_id = packaging->names.package_id};
    if (auto ident_id = names.package_id.AsIdentifierId();
        ident_id.has_value()) {
      names.package_id =
          PackageNameId::ForIdentifier(host_stores->identifiers().Add(
              import_stores->identifiers().Get(ident_id)));
    }
    if (packaging->names.library_id.has_value()) {
      names.library_id = host_stores->string_literal_values().Add(
          import_stores->string_literal_values().Get(
              packaging->names.library_id));
    }
    TrackImport(api_map, &explicit_import_map, host_info, names, fuzzing);
  }
}

// Handles printing of formatted SemIR.
static auto MaybeDumpFormattedSemIR(
    const SemIR::File& sem_ir,
    Parse::GetTreeAndSubtreesFn tree_and_subtrees_getter,
    const SemIR::ShortFileNameStore& short_file_names,
    const SemIR::GetInstNamersStore& inst_namer_getters, bool include_in_dumps,
    const CheckParseTreesOptions& options) -> void {
  bool dump = options.dump_stream && include_in_dumps;
  if (!options.vlog_stream && !dump) {
    return;
  }

  const auto& tokens = sem_ir.parse_tree().tokens();
  if (options.dump_sem_ir_ranges ==
          CheckParseTreesOptions::DumpSemIRRanges::Only &&
      !tokens.has_dump_sem_ir_ranges() && !tokens.has_include_in_dumps()) {
    return;
  }

  bool use_dump_sem_ir_ranges =
      options.dump_sem_ir_ranges !=
          CheckParseTreesOptions::DumpSemIRRanges::Ignore &&
      tokens.has_dump_sem_ir_ranges();
  SemIR::Formatter formatter(&sem_ir, &short_file_names, inst_namer_getters,
                             tree_and_subtrees_getter, options.include_in_dumps,
                             use_dump_sem_ir_ranges);
  formatter.Format();
  if (options.vlog_stream) {
    CARBON_VLOG_TO(options.vlog_stream, "*** SemIR::File ***\n");
    formatter.Write(*options.vlog_stream);
  }
  if (dump) {
    formatter.Write(*options.dump_stream);
  }
}

// Handles options for dumping SemIR, including verbose output.
static auto MaybeDumpSemIR(
    llvm::ArrayRef<Unit> units,
    const Parse::GetTreeAndSubtreesStore& tree_and_subtrees_getters,
    const SemIR::ShortFileNameStore& short_file_names,
    const SemIR::GetInstNamersStore& inst_namer_getters,
    const CheckParseTreesOptions& options) -> void {
  if (!options.vlog_stream && !options.dump_stream &&
      !options.raw_dump_stream) {
    return;
  }

  // Flush diagnostics before printing.
  for (const auto& unit : units) {
    unit.consumer->Flush();
  }

  for (const auto& unit : units) {
    bool include_in_dumps =
        options.include_in_dumps->Get(unit.sem_ir->check_ir_id());
    if (include_in_dumps && options.raw_dump_stream) {
      unit.sem_ir->Print(*options.raw_dump_stream,
                         options.dump_raw_sem_ir_builtins);
    }

    MaybeDumpFormattedSemIR(
        *unit.sem_ir, tree_and_subtrees_getters.Get(unit.sem_ir->check_ir_id()),
        short_file_names, inst_namer_getters, include_in_dumps, options);
  }
}

// Handles options for dumping C++ AST.
static auto MaybeDumpCppAST(llvm::ArrayRef<Unit> units,
                            const CheckParseTreesOptions& options) -> void {
  if (!options.dump_cpp_ast_stream) {
    return;
  }

  for (const Unit& unit : units) {
    if (options.include_in_dumps->Get(unit.sem_ir->check_ir_id())) {
      if (auto* cpp_file = unit.sem_ir->cpp_file()) {
        cpp_file->ast_context().getTranslationUnitDecl()->dump(
            *options.dump_cpp_ast_stream);
      }
    }
  }
}

auto CheckParseTrees(
    llvm::MutableArrayRef<Unit> units,
    const Parse::GetTreeAndSubtreesStore& tree_and_subtrees_getters,
    const SemIR::ShortFileNameStore& short_file_names,
    const SemIR::GetInstNamersStore& inst_namer_getters,
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
    const CheckParseTreesOptions& options,
    std::shared_ptr<clang::CompilerInvocation> clang_invocation) -> void {
  // C++ domains used across files. When compiling with a single ASTContext
  // (`options.share_cpp_ast`), there is only a single shared domain. This
  // variable is created early so the domains outlive the `UnitAndImports` that
  // reference them.
  llvm::SmallVector<std::unique_ptr<SemIR::CppDomain>> cpp_domains;

  // UnitAndImports is big due to its SmallVectors, so we default to 0 on the
  // stack.
  llvm::SmallVector<UnitAndImports, 0> unit_infos(
      llvm::map_range(units, [&](Unit& unit) {
        return UnitAndImports(
            &unit, tree_and_subtrees_getters.Get(unit.sem_ir->check_ir_id()));
      }));

  // Dump the raw SemIR in the event of a crash. We dump it to a separate file
  // to keep the stack trace manageable.
  PrettyStackTraceFunction sem_ir_dumper([&](llvm::raw_ostream& output) {
    if (!options.sem_ir_crash_dump.empty()) {
      output << "Dumping raw SemIR to " << options.sem_ir_crash_dump << "\n";
      std::error_code error_code;
      llvm::raw_fd_ostream sem_ir_dump(options.sem_ir_crash_dump, error_code);
      if (error_code) {
        output << "Raw SemIR dump failed: " << error_code.category().name()
               << ":" << error_code.value() << ": " << error_code.message()
               << "\n";
      } else {
        for (const auto& unit_info : unit_infos) {
          if (unit_info.is_checked && unit_info.unit->sem_ir != nullptr) {
            unit_info.unit->sem_ir->Print(sem_ir_dump);
          }
        }
      }
    }
  });

  Map<ImportKey, UnitAndImports*> api_map = BuildApiMapAndDiagnosePackaging(
      unit_infos, options.cpp_host ? options.cpp_host->cpp_domain : nullptr);

  // Mark down imports for all files.
  llvm::SmallVector<UnitAndImports*> ready_to_check;
  ready_to_check.reserve(units.size());
  for (auto& unit_info : unit_infos) {
    const auto& packaging = unit_info.parse_tree().packaging_decl();
    if (packaging && packaging->is_impl) {
      // An `impl` has an implicit import of its `api`.
      auto implicit_names = packaging->names;
      implicit_names.package_id = PackageNameId::None;
      TrackImport(api_map, nullptr, unit_info, implicit_names, options.fuzzing);
    }

    Map<ImportKey, Parse::NodeId> explicit_import_map;

    // Add the prelude import. It's added to explicit_import_map so that it can
    // conflict with an explicit import of the prelude.
    // We add the prelude to every Carbon unit except for the prelude itself.
    if (options.prelude_import &&
        (!packaging || packaging->names.package_id != PackageNameId::Core ||
         packaging->names.library_id == StringLiteralValueId::None ||
         !unit_info.unit->value_stores->string_literal_values()
              .Get(packaging->names.library_id)
              .starts_with("prelude"))) {
      auto prelude_id =
          unit_info.unit->value_stores->string_literal_values().Add("prelude");
      // Adding the prelude to the non-prelude parts of Core requires different
      // semantics because it is not valid to mention the name of the package
      // for a library import from the same package.
      auto package_id =
          (packaging && packaging->names.package_id == PackageNameId::Core)
              ? PackageNameId::None
              : PackageNameId::Core;
      TrackImport(api_map, &explicit_import_map, unit_info,
                  {.node_id = Parse::NoneNodeId(),
                   .package_id = package_id,
                   .library_id = prelude_id},
                  options.fuzzing);
    }

    for (const auto& import : unit_info.parse_tree().imports()) {
      TrackImport(api_map, &explicit_import_map, unit_info, import,
                  options.fuzzing);
    }

    if (options.cpp_host && options.cpp_host->cpp_domain->IsHostUnit(
                                unit_info.unit->sem_ir->check_ir_id())) {
      TrackCppHostImports(api_map, explicit_import_map, unit_info, unit_infos,
                          *options.cpp_host, options.fuzzing);
    }

    // If there were no imports, mark the file as ready to check for below.
    if (unit_info.imports_remaining == 0) {
      ready_to_check.push_back(&unit_info);
    }
  }

  // Create C++ domains for Cpp imports.
  if (options.cpp_host) {
    // When Clang is hosting the compilation, all units share the hosted domain,
    // as if `share_cpp_ast` were enabled.
    for (auto& unit_info : unit_infos) {
      unit_info.cpp_domain = options.cpp_host->cpp_domain;
    }
  } else if (options.share_cpp_ast) {
    bool any_cpp_imports = false;
    llvm::SmallVector<SemIR::CppInputFile> inputs;
    for (auto& unit_info : unit_infos) {
      any_cpp_imports |= !unit_info.cpp_imports.empty();
      inputs.push_back({.check_ir_id = unit_info.unit->sem_ir->check_ir_id(),
                        .filename = unit_info.unit->sem_ir->filename(),
                        .is_lowered = unit_info.unit->is_lowered});
    }
    if (any_cpp_imports) {
      // TODO: Remove dependence on properties of the first unit here.
      if (auto cpp_domain = InitializeCppDomain(
              unit_infos.front().err_tracker, inputs, fs,
              unit_infos.front().unit->llvm_context, clang_invocation)) {
        cpp_domains.push_back(std::move(cpp_domain));
        for (auto& unit_info : unit_infos) {
          unit_info.cpp_domain = cpp_domains.back().get();
        }
      }
    }
  } else {
    for (auto& unit_info : unit_infos) {
      if (unit_info.cpp_imports.empty()) {
        continue;
      }
      if (auto cpp_domain = InitializeCppDomain(
              unit_info.err_tracker,
              {{.check_ir_id = unit_info.unit->sem_ir->check_ir_id(),
                .filename = unit_info.unit->sem_ir->filename(),
                .is_lowered = unit_info.unit->is_lowered}},
              fs, unit_info.unit->llvm_context, clang_invocation)) {
        cpp_domains.push_back(std::move(cpp_domain));
        unit_info.cpp_domain = cpp_domains.back().get();
      }
    }
  }

  // Checks a unit.
  auto check_unit = [&](UnitAndImports& unit_info) {
    CheckUnit(&unit_info, &tree_and_subtrees_getters, options.vlog_stream,
              options.mangle_string_fingerprint)
        .Run();
  };

  // When hosting a C++ compilation, the host unit parses the C++ main file,
  // after which no more C++ code can be added to the AST, so it must be checked
  // after every other unit. Its imports don't guarantee this: for example, a
  // `Main` package library isn't imported by the host, and might still be
  // waiting for its own imports. So the host is excluded from the normal
  // ordering, and checked separately at the end.
  UnitAndImports* host_info = nullptr;
  if (options.cpp_host) {
    auto* host_it = llvm::find_if(unit_infos, [&](UnitAndImports& info) {
      return options.cpp_host->cpp_domain->IsHostUnit(
          info.unit->sem_ir->check_ir_id());
    });
    CARBON_CHECK(host_it != unit_infos.end(), "Missing C++ host unit");
    host_info = &*host_it;
    llvm::erase(ready_to_check, host_info);
  }

  // Check everything with no dependencies. Earlier entries with dependencies
  // will be checked as soon as all their dependencies have been checked.
  for (int check_index = 0;
       check_index < static_cast<int>(ready_to_check.size()); ++check_index) {
    auto* unit_info = ready_to_check[check_index];
    check_unit(*unit_info);
    for (auto* incoming_import : unit_info->incoming_imports) {
      --incoming_import->imports_remaining;
      if (incoming_import->imports_remaining == 0 &&
          incoming_import != host_info) {
        ready_to_check.push_back(incoming_import);
      }
    }
  }

  // If there are still units with remaining imports, it means there's a
  // dependency loop.
  if (ready_to_check.size() + (host_info ? 1 : 0) < unit_infos.size()) {
    // Go through units and mask out unevaluated imports. This breaks everything
    // associated with a loop equivalently, whether it's part of it or depending
    // on a part of it.
    // TODO: Better identify cycles, maybe try to untangle them.
    for (auto& unit_info : unit_infos) {
      if (unit_info.imports_remaining > 0) {
        for (auto& package_imports : unit_info.package_imports) {
          for (auto* import_it = package_imports.imports.begin();
               import_it != package_imports.imports.end();) {
            if (import_it->unit_info->is_checked) {
              // The import is checked, so continue.
              ++import_it;
            } else {
              // The import hasn't been checked, indicating a cycle. Don't
              // report this on the synthetic C++ host's implicit imports; the
              // cycle is already reported on the units involved in it.
              if (&unit_info != host_info) {
                CARBON_DIAGNOSTIC(ImportCycleDetected, Error,
                                  "import cannot be used due to a cycle; cycle "
                                  "must be fixed to import");
                unit_info.emitter.Emit(import_it->names.node_id,
                                       ImportCycleDetected);
              }
              // Make this look the same as an import which wasn't found.
              package_imports.has_load_error = true;
              if (unit_info.api_for_impl == import_it->unit_info) {
                unit_info.api_for_impl = nullptr;
              }
              import_it = package_imports.imports.erase(import_it);
            }
          }
        }
      }
    }

    // Check the remaining file contents, which are probably broken due to
    // incomplete imports.
    for (auto& unit_info : unit_infos) {
      if (unit_info.imports_remaining > 0 && &unit_info != host_info) {
        check_unit(unit_info);
      }
    }
  }

  // Finally, check the C++ host. Its main file isn't parsed if any other unit
  // had errors, to avoid follow-on errors in C++ code that uses it.
  if (host_info) {
    options.cpp_host->cpp_domain->set_hosted_carbon_has_errors(
        llvm::any_of(unit_infos, [](UnitAndImports& info) {
          return info.err_tracker.seen_error() ||
                 info.parse_tree().has_errors() ||
                 info.parse_tree().tokens().has_errors();
        }));
    check_unit(*host_info);
  }

  // Finalize all C++ domains at the end of checking.
  for (const auto& domain : cpp_domains) {
    FinalizeCppDomain(*domain);
  }

  MaybeDumpSemIR(units, tree_and_subtrees_getters, short_file_names,
                 inst_namer_getters, options);
  MaybeDumpCppAST(units, options);
}

auto InitializeHostedCppDomain(clang::CompilerInstance& clang_instance,
                               clang::TranslationUnitKind tu_kind,
                               llvm::LLVMContext* llvm_context)
    -> std::unique_ptr<SemIR::CppDomain> {
  return CreateHostedCppDomain(clang_instance, tu_kind, llvm_context);
}

auto FinalizeHostedCppDomain(SemIR::CppDomain& domain) -> void {
  FinishHostedCppDomain(domain);
}

}  // namespace Carbon::Check
