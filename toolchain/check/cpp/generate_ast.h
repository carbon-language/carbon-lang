// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_CPP_GENERATE_AST_H_
#define CARBON_TOOLCHAIN_CHECK_CPP_GENERATE_AST_H_

#include <memory>

#include "clang/Basic/LangOptions.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "toolchain/check/context.h"
#include "toolchain/parse/tree.h"
#include "toolchain/sem_ir/cpp_domain.h"
#include "toolchain/sem_ir/ids.h"

namespace clang {
class CompilerInvocation;
class CompilerInstance;
class Parser;
class ExternalSemaSource;
class CodeGenerator;
}  // namespace clang

namespace Carbon::Diagnostics {
class Consumer;
}  // namespace Carbon::Diagnostics

namespace Carbon::Check {

// Initializes a Clang compilation instance, which can be used to parse C++ code
// within one or more Carbon files. Returns the initialized state, or null on
// failure.
auto InitializeCppDomain(
    Diagnostics::Consumer& consumer, llvm::ArrayRef<SemIR::CppInputFile> inputs,
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
    llvm::LLVMContext* llvm_context,
    std::shared_ptr<clang::CompilerInvocation> base_invocation)
    -> std::unique_ptr<SemIR::CppDomain>;

// Generates a Clang AST for the given C++ imports and sets it as the context's
// `cpp_context` and the SemIR's `cpp_file`. Returns a bool that represents
// whether compilation was successful.
auto GenerateAst(Context& context,
                 llvm::ArrayRef<Parse::Tree::PackagingNames> imports,
                 SemIR::CppDomain& domain) -> bool;

// If the context is the host unit of a hosted C++ domain, parses the C++ main
// file. This must be called after `GenerateAst`, once the `Cpp` package has
// been set up.
auto MaybeParseHostedMainFile(Context& context) -> void;

// Injects C++ code from `inline Cpp` into the active Clang AST context.
// Returns a bool representing whether parsing was successful.
auto InjectAstFromInlineCode(Context& context, SemIR::LocId loc_id,
                             llvm::StringRef source_code) -> void;

// Finalizes the C++ AST fragment for the given checking context. Performs end
// of file steps such as template instantiation and warning on unused
// declarations. This may be called more than once for the same context, to
// perform template instantiations that later Carbon checking requires.
auto FinalizeCppAstFragment(Context& context) -> void;

// Disconnects C++ AST generation from the given checking context at the end of
// checking.
auto DisconnectCppAst(Context& context) -> void;

// Finalizes a C++ domain at the end of checking all files.
auto FinalizeCppDomain(SemIR::CppDomain& domain) -> void;

// Creates a C++ domain hosted by an in-progress Clang compilation of a C++ main
// file. `clang_instance` must have begun executing an AST-based frontend
// action, and must not yet have a `Sema`. This creates the `Sema` and the
// parser, and parses the predefines and any `-include`d files, but doesn't
// enter or parse the main file: it's parsed when the host Carbon unit is
// checked. Returns null on failure. See `Check::InitializeHostedCppDomain`.
auto CreateHostedCppDomain(clang::CompilerInstance& clang_instance,
                           clang::TranslationUnitKind tu_kind,
                           llvm::LLVMContext* llvm_context)
    -> std::unique_ptr<SemIR::CppDomain>;

// Finishes a hosted C++ domain once the host Carbon unit has been checked.
// This ends the translation unit in Clang's `Sema`, but doesn't call the AST
// consumer's `HandleTranslationUnit`; Clang's frontend action is responsible
// for that. See `Check::FinalizeHostedCppDomain`.
auto FinishHostedCppDomain(SemIR::CppDomain& domain) -> void;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_CPP_GENERATE_AST_H_
