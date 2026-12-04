// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/driver/cpp_host_action.h"

#include <memory>
#include <string>
#include <utility>

#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/CodeGenOptions.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Basic/Stack.h"
#include "clang/Basic/TargetOptions.h"
#include "clang/CodeGen/CodeGenAction.h"
#include "clang/CodeGen/ModuleBuilder.h"
#include "clang/Frontend/ASTUnit.h"  // IWYU pragma: keep
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendOptions.h"
#include "clang/Frontend/SSAFOptions.h"
#include "clang/Frontend/Utils.h"
#include "clang/Lex/DependencyDirectivesScanner.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "clang/Sema/Sema.h"
#include "common/check.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "toolchain/check/check.h"
#include "toolchain/driver/codegen_options.h"
#include "toolchain/driver/compile_driver.h"
#include "toolchain/driver/compile_options.h"
#include "toolchain/lower/options.h"
#include "toolchain/parse/parse.h"
#include "toolchain/sem_ir/cpp_domain.h"

namespace Carbon {

struct CppHostAction::State {
  // The LLVM context used if Clang is not generating code.
  llvm::LLVMContext llvm_context;
  // The hosted C++ domain.
  std::unique_ptr<SemIR::CppDomain> cpp_domain;
  // The options and driver for the Carbon compilation. These own the SemIR,
  // which Clang's AST refers to via its external AST source.
  CodegenOptions codegen_options;
  std::unique_ptr<CompileOptions> compile_options;
  CompileDriver::CppHost cpp_host;
  std::unique_ptr<CompileDriver> compile_driver;
};

CppHostAction::CppHostAction(
    std::unique_ptr<clang::FrontendAction> wrapped_action,
    DriverEnv* driver_env, llvm::ArrayRef<llvm::StringRef> carbon_inputs)
    : WrapperFrontendAction(std::move(wrapped_action)),
      driver_env_(driver_env),
      carbon_inputs_(carbon_inputs) {}

CppHostAction::~CppHostAction() = default;

auto CppHostAction::IsCodeGenAction() -> bool {
  switch (getCompilerInstance().getFrontendOpts().ProgramAction) {
    case clang::frontend::EmitAssembly:
    case clang::frontend::EmitBC:
    case clang::frontend::EmitLLVM:
    case clang::frontend::EmitLLVMOnly:
    case clang::frontend::EmitCodeGenOnly:
    case clang::frontend::EmitObj:
      return true;
    default:
      return false;
  }
}

auto CppHostAction::IsWrappedByClang() -> bool {
  clang::CompilerInstance& clang_instance = getCompilerInstance();
  const auto& frontend_opts = clang_instance.getFrontendOpts();
  const auto& ssaf_opts = clang_instance.getSSAFOpts();
  // These options cause `clang::CreateFrontendAction` to wrap the base action
  // in another action. Note that plugins added with `-add-plugin` don't do
  // this: their consumers are combined with the main action's consumer
  // instead.
  //
  // This must be kept in sync with `clang::CreateFrontendAction`.
  return clang_instance.getLangOpts().HLSL || frontend_opts.FixAndRecompile ||
         frontend_opts.EmitSymbolGraph ||
         !frontend_opts.ASTMergeFiles.empty() ||
         !ssaf_opts.TUSummaryFile.empty() ||
         !ssaf_opts.SourceTransformation.empty() ||
         !ssaf_opts.SrcEditFile.empty() ||
         !ssaf_opts.TransformationReportFile.empty();
}

auto CppHostAction::IsSupportedAction() -> bool {
  switch (getCompilerInstance().getFrontendOpts().ProgramAction) {
    case clang::frontend::ASTDump:
    case clang::frontend::ASTPrint:
    case clang::frontend::ParseSyntaxOnly:
      return true;
    default:
      return IsCodeGenAction();
  }
}

// Maps Clang's optimization level to Carbon's.
static auto GetOptimizationLevel(const clang::CodeGenOptions& codegen_opts)
    -> Lower::OptimizationLevel {
  if (codegen_opts.OptimizationLevel == 0) {
    return Lower::OptimizationLevel::None;
  }
  if (codegen_opts.OptimizeSize != 0) {
    return Lower::OptimizationLevel::Size;
  }
  if (codegen_opts.OptimizationLevel == 1) {
    return Lower::OptimizationLevel::Debug;
  }
  return Lower::OptimizationLevel::Speed;
}

auto CppHostAction::RunCarbonCompile() -> bool {
  clang::CompilerInstance& clang_instance = getCompilerInstance();
  state_ = std::make_unique<State>();

  // Find Clang's code generator and LLVM context, if it's generating code.
  clang::CodeGenerator* code_generator = nullptr;
  llvm::LLVMContext* llvm_context = &state_->llvm_context;
  if (IsCodeGenAction()) {
    // This is exactly the action that `clang::CreateFrontendAction` creates
    // for code generation, because we've checked that `IsWrappedByClang()` is
    // false and that ClangIR isn't in use. It creates its code generator when
    // the source file begins.
    auto* codegen_action = static_cast<clang::CodeGenAction*>(&*WrappedAction);
    code_generator = codegen_action->getCodeGenerator();
    CARBON_CHECK(code_generator, "Code generation action has no generator");
    llvm_context = &code_generator->GetModule()->getContext();
  }

  state_->cpp_domain = Check::InitializeHostedCppDomain(
      clang_instance, getTranslationUnitKind(), llvm_context);
  if (!state_->cpp_domain) {
    // This happens if there's nothing to parse after the preamble. The
    // precompiled header options that cause this are rejected before we get
    // here, but diagnose it rather than crashing if any other case remains.
    auto& diags = clang_instance.getDiagnostics();
    diags.Report(diags.getCustomDiagID(
        clang::DiagnosticsEngine::Error,
        "precompiled header options are not supported with Carbon inputs"));
    return false;
  }

  // Provide the synthetic host file in an overlay filesystem. The host is
  // named after the C++ main file, so that it's recognizable in diagnostics.
  //
  // TODO: Handle stdin.
  std::string host_filename = (getCurrentFile() + ".carbon").str();

  // The host file would hide a real Carbon input with the same name.
  auto normalize = [&](llvm::StringRef path) {
    llvm::SmallString<256> result = path;
    // If this fails, the path is used as written.
    (void)driver_env_->fs->makeAbsolute(result);
    llvm::sys::path::remove_dots(result, /*remove_dot_dot=*/true);
    return result;
  };
  auto normalized_host_filename = normalize(host_filename);
  for (auto input : carbon_inputs_) {
    if (normalize(input) == normalized_host_filename) {
      auto& diags = clang_instance.getDiagnostics();
      diags.Report(diags.getCustomDiagID(
          clang::DiagnosticsEngine::Error,
          "Carbon input '%0' conflicts with the name of the Carbon file "
          "generated for this C++ file; rename the Carbon input"))
          << input;
      return false;
    }
  }

  auto in_memory_fs =
      llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  if (auto cwd = driver_env_->fs->getCurrentWorkingDirectory()) {
    in_memory_fs->setCurrentWorkingDirectory(*cwd);
  }
  in_memory_fs->addFile(host_filename, /*ModificationTime=*/0,
                        llvm::MemoryBuffer::getMemBuffer(""));
  auto overlay_fs =
      llvm::makeIntrusiveRefCnt<llvm::vfs::OverlayFileSystem>(driver_env_->fs);
  overlay_fs->pushOverlay(in_memory_fs);
  llvm::SaveAndRestore<llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem>>
      restore_fs(driver_env_->fs, overlay_fs);

  // Configure the Carbon compilation to match Clang's.
  state_->codegen_options.target = clang_instance.getTargetOpts().Triple;
  state_->compile_options =
      std::make_unique<CompileOptions>(&state_->codegen_options);
  auto& options = *state_->compile_options;
  options.input_filenames = carbon_inputs_;
  // If Clang isn't generating code, there's nothing to lower Carbon code into.
  options.phase = code_generator ? CompileOptions::Phase::Lower
                                 : CompileOptions::Phase::Check;
  // `CompileOptions` leaves these unset until flag parsing fills them in.
  options.dump_sem_ir_ranges =
      Check::CheckParseTreesOptions::DumpSemIRRanges::IfPresent;
  options.parse_dump_format = Parse::ParseOptions::DumpFormat::PrettyPostorder;
  // Don't add the Core library files beyond the prelude as inputs. Their code
  // isn't generated here, and the prelude is enough for most code.
  // TODO: Support Carbon inputs that import other Core libraries, which
  // currently need to be passed as inputs.
  options.include_carbon_core = false;
  options.opt_level = GetOptimizationLevel(clang_instance.getCodeGenOpts());
  // Only generate debug information if Clang is generating it for the user's
  // benefit, not just for location tracking, for example for remarks.
  // TODO: Match Clang's debug info kind, rather than always generating full
  // debug info.
  options.include_debug_info = clang_instance.getCodeGenOpts().getDebugInfo() >=
                               llvm::codegenoptions::DebugLineTablesOnly;
  // The module is still being built by Clang when we finish lowering, so it's
  // not ready to verify.
  options.run_llvm_verifier = false;

  state_->cpp_host = {.filename = host_filename,
                      .cpp_domain = state_->cpp_domain.get(),
                      .code_generator = code_generator,
                      .llvm_context = llvm_context};
  state_->compile_driver = std::make_unique<CompileDriver>(&options);
  state_->compile_driver->SetCppHost(&state_->cpp_host);
  // Code isn't generated for the Carbon inputs, only for the host unit, so
  // they have no output files.
  if (!state_->compile_driver->Initialize(
          *driver_env_,
          [](llvm::StringRef /*input*/) { return std::string(); })) {
    return false;
  }
  auto result = state_->compile_driver->Compile(*driver_env_);
  // Clang's preprocessor observes the C++ files. Add the Carbon files it
  // didn't see, treating the installed prelude as system dependencies and
  // omitting the synthetic host at the end of the compilation.
  for (const auto& collector : clang_instance.getDependencyCollectors()) {
    for (auto [i, unit] :
         llvm::enumerate(state_->compile_driver->units().drop_back())) {
      collector->maybeAddDependency(
          llvm::sys::path::remove_leading_dotslash(unit->input_filename()),
          /*FromModule=*/false,
          /*IsSystem=*/i < state_->compile_driver->first_input_index(),
          /*IsModuleFile=*/false, /*IsDirectModuleImport=*/false,
          /*IsMissing=*/!unit->has_source());
    }
  }
  return result.success;
}

// Returns whether the main file starts a C++20 module unit, either with a
// global module fragment (`module;`) or with a named module declaration.
static auto StartsWithModuleDeclaration(clang::CompilerInstance& clang_instance)
    -> bool {
  if (!clang_instance.getLangOpts().CPlusPlusModules) {
    return false;
  }
  const auto& source_manager = clang_instance.getSourceManager();
  auto buffer =
      source_manager.getBufferDataOrNone(source_manager.getMainFileID());
  return buffer && clang::scanInputForCXX20ModuleUnit(*buffer) !=
                       clang::ModuleUnitKind::NotModuleUnit;
}

auto CppHostAction::ExecuteAction() -> void {
  clang::CompilerInstance& clang_instance = getCompilerInstance();
  auto& diags = clang_instance.getDiagnostics();

  // Only intercept actions that parse a source file into an AST. Everything
  // else, such as preprocessing, runs unchanged.
  // TODO: Support code completion. For now, completions don't include Carbon
  // entities.
  if (usesPreprocessorOnly() || !clang_instance.hasASTContext() ||
      !clang_instance.getFrontendOpts().CodeCompletionAt.FileName.empty() ||
      getCurrentFileKind().getFormat() != clang::InputKind::Source ||
      getCurrentFileKind().getLanguage() == clang::Language::LLVM_IR) {
    WrapperFrontendAction::ExecuteAction();
    return;
  }

  // Diagnose cases we don't support, rather than silently ignoring the Carbon
  // inputs. These are reported as Clang diagnostics, rather than Carbon ones,
  // because they apply to a particular `-cc1` job, and must make Clang treat
  // that job as failed.
  // TODO: Support more of these cases.
  auto report_unsupported = [&](llvm::StringRef message) {
    diags.Report(diags.getCustomDiagID(clang::DiagnosticsEngine::Error, "%0"))
        << message;
  };
  if (getCurrentFileKind().getLanguage() != clang::Language::CXX) {
    report_unsupported(
        "Carbon inputs can only be used when compiling C++ source files");
    return;
  }
  if (clang_instance.getFrontendOpts().UseClangIRPipeline) {
    // ClangIR uses different code generation actions, which we don't know how
    // to lower Carbon code into.
    report_unsupported("Carbon inputs are not supported with ClangIR");
    return;
  }
  if (const auto& lang_opts = clang_instance.getLangOpts();
      lang_opts.OpenMPIsTargetDevice || lang_opts.SYCLIsDevice) {
    // Carbon code isn't compiled for offload targets, and the host's
    // compilation already provides the Carbon libraries.
    report_unsupported(
        "Carbon inputs are not supported when compiling for an offload "
        "device");
    return;
  }
  if (!IsSupportedAction()) {
    report_unsupported(
        "Carbon inputs are only supported when parsing C++ code, optionally "
        "generating code for it, or dumping or printing its AST");
    return;
  }
  if (IsWrappedByClang()) {
    report_unsupported(
        "Carbon inputs are not supported with options that wrap Clang's "
        "frontend action, such as HLSL, '-fixit-recompile', "
        "'-emit-symbol-graph', and '-ast-merge'");
    return;
  }
  if (const auto& pp_opts = clang_instance.getPreprocessorOpts();
      pp_opts.PCHWithHdrStop || !pp_opts.PCHThroughHeader.empty()) {
    // These skip the start of the main file, which doesn't work with the
    // placeholder main file used by `Check::InitializeHostedCppDomain`.
    report_unsupported(
        "Carbon inputs are not supported with precompiled headers that end at "
        "a '#pragma hdrstop' or a through header");
    return;
  }
  if (clang_instance.getPreprocessorOpts().PrecompiledPreambleBytes.first !=
      0) {
    // Skipping a preamble in `EnterMainSourceFile` would skip the placeholder
    // main file rather than the real main file.
    report_unsupported(
        "Carbon inputs are not supported with a precompiled preamble");
    return;
  }
  if (clang_instance.getLangOpts().DelayedTemplateParsing) {
    // Delayed template bodies are parsed at the end of the translation unit,
    // after Carbon's AST source has been disconnected.
    report_unsupported(
        "Carbon inputs are not supported with delayed template parsing");
    return;
  }
  if (const auto& codegen_opts = clang_instance.getCodeGenOpts();
      codegen_opts.CoverageMapping || !codegen_opts.CoverageNotesFile.empty() ||
      !codegen_opts.CoverageDataFile.empty()) {
    // Clang's source-based coverage asserts on invalid source locations on
    // synthesized C++ declarations, and LLVM's GCOV profiler doesn't handle
    // having separate C++ and Carbon debug compile units in one module.
    report_unsupported(
        "Carbon inputs are not supported with code coverage options");
    return;
  }
  if (clang_instance.getLangOpts().isCompilingModule() ||
      getCurrentFileKind().isHeaderUnit() ||
      StartsWithModuleDeclaration(clang_instance)) {
    // The main file is entered as if it were included from a placeholder
    // file, so it can't be compiled as a module or header unit.
    report_unsupported(
        "Carbon inputs are not supported when compiling a C++ module or header "
        "unit");
    return;
  }

  // As `clang::ASTFrontendAction::ExecuteAction` does, note the bottom of the
  // stack, so that Clang can avoid overflowing it during deep recursion.
  clang::noteBottomOfStack();

  // Collect statistics, as `clang::ParseAST` does.
  bool show_stats = clang_instance.getFrontendOpts().ShowStats;
  if (show_stats) {
    clang::Decl::EnableStatistics();
    clang::Stmt::EnableStatistics();
  }

  if (!RunCarbonCompile()) {
    // Ensure Clang knows that compilation failed, so that it doesn't produce
    // output. Carbon will already have diagnosed the problem, but Carbon's
    // diagnostics aren't reported through Clang.
    if (!diags.hasErrorOccurred()) {
      diags.Report(diags.getCustomDiagID(clang::DiagnosticsEngine::Error,
                                         "compilation of Carbon code failed"));
    }
    return;
  }

  // Finish the translation unit, as `clang::ParseAST` would.
  clang_instance.getASTConsumer().HandleTranslationUnit(
      clang_instance.getASTContext());
  if (show_stats) {
    llvm::errs() << "\nSTATISTICS:\n";
    clang_instance.getSema().PrintStats();
    clang_instance.getASTContext().PrintStats();
    clang::Decl::PrintStats();
    clang::Stmt::PrintStats();
    clang_instance.getASTConsumer().PrintStats();
  }
}

auto CppHostAction::EndSourceFile() -> void {
  // The hosted domain's `clang::Parser` refers to Clang's `Sema` and
  // preprocessor, which may be destroyed when the source file ends, so destroy
  // the parser first. The rest of the Carbon state doesn't refer to them, and
  // lives until the action is destroyed or the next source file is processed.
  if (state_ && state_->cpp_domain) {
    state_->cpp_domain->DestroyParser();
  }
  WrapperFrontendAction::EndSourceFile();

  // `WrapperFrontendAction` only ends the source file in the wrapped action, so
  // finish ending it here, as `FrontendAction::EndSourceFile` would. This is
  // needed in order to process another input file with this action.
  setCompilerInstance(nullptr);
  setCurrentInput(clang::FrontendInputFile());
}

}  // namespace Carbon
