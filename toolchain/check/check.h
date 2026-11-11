// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_CHECK_CHECK_H_
#define CARBON_TOOLCHAIN_CHECK_CHECK_H_

#include <memory>

#include "clang/Basic/LangOptions.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "common/ostream.h"
#include "llvm/ADT/ArrayRef.h"
#include "toolchain/base/shared_value_stores.h"
#include "toolchain/base/timings.h"
#include "toolchain/check/diagnostic_emitter.h"
#include "toolchain/diagnostics/emitter.h"
#include "toolchain/parse/tree_and_subtrees.h"
#include "toolchain/sem_ir/file.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/inst_namer.h"

namespace clang {
class CompilerInstance;
}  // namespace clang

namespace Carbon::SemIR {
class CppDomain;
}  // namespace Carbon::SemIR

namespace Carbon::Check {

// Checking information that's tracked per file. All members are caller-owned.
// Other than `timings`, members must be non-null.
struct Unit {
  Diagnostics::Consumer* consumer;
  SharedValueStores* value_stores;
  // The `timings` may be null if nothing is to be recorded.
  Timings* timings;

  // The unit's SemIR, provided as empty and filled in by CheckParseTrees.
  SemIR::File* sem_ir;
  llvm::LLVMContext* llvm_context;
  bool is_lowered;
  // The total number of files.
  int total_ir_count;
};

struct CheckParseTreesOptions {
  // Options must be set individually, not through initialization.
  explicit CheckParseTreesOptions() = default;

  // Whether to import the prelude.
  bool prelude_import = false;

  // If set, enables verbose output.
  llvm::raw_ostream* vlog_stream = nullptr;

  // Whether fuzzing is being run. Used to disable features we don't want to
  // fuzz.
  bool fuzzing = false;

  // Whether to include each unit in dumps. This is required when dumping
  // (either of `dump_stream` or `raw_dump_stream`), and must have entries based
  // on CheckIRId.
  const FixedSizeValueStore<SemIR::CheckIRId, bool>* include_in_dumps = nullptr;

  // If set, SemIR will be dumped to this.
  llvm::raw_ostream* dump_stream = nullptr;

  // If set, C++ AST will be dumped to this.
  llvm::raw_ostream* dump_cpp_ast_stream = nullptr;

  // When dumping textual SemIR (or printing it to for verbose output), whether
  // to use ranges.
  enum class DumpSemIRRanges : int8_t {
    IfPresent,
    Only,
    Ignore,
  };
  DumpSemIRRanges dump_sem_ir_ranges = DumpSemIRRanges::IfPresent;

  // If set, raw SemIR will be dumped to this.
  llvm::raw_ostream* raw_dump_stream = nullptr;

  // When dumping raw SemIR, whether to include builtins.
  bool dump_raw_sem_ir_builtins = false;

  // If not empty, a raw SemIR dump should be written to this path in the event
  // of a crash.
  llvm::StringRef sem_ir_crash_dump;

  // Whether to use the string form of the fingerprint from mangling instead of
  // the hash form.
  bool mangle_string_fingerprint = false;

  // Whether to share a single Clang ASTContext across all files.
  bool share_cpp_ast = false;

  // Configuration for checking Carbon on behalf of a C++ translation unit
  // that is being compiled by Clang. In this mode, all units share a
  // `CppDomain` hosted by Clang's compilation, as if `share_cpp_ast` were
  // enabled. One unit, identified by the domain's `IsHostUnit`, is a synthetic
  // "host" for the C++ main file: it implicitly imports a set of Carbon
  // libraries, and its C++ code is the C++ main file.
  struct CppHost {
    // The hosted C++ domain, from `InitializeHostedCppDomain`.
    SemIR::CppDomain* cpp_domain = nullptr;
    // The units whose libraries the host imports. Implementation files in this
    // list are ignored.
    llvm::ArrayRef<SemIR::CheckIRId> imports;
  };
  const CppHost* cpp_host = nullptr;
};

// Checks a group of parse trees. This will use imports to decide the order of
// checking.
//
// `units` will only contain units which should be checked, and is not indexed
// by `CheckIRId`.
auto CheckParseTrees(
    llvm::MutableArrayRef<Unit> units,
    const Parse::GetTreeAndSubtreesStore& tree_and_subtrees_getters,
    const SemIR::ShortFileNameStore& short_file_names,
    const SemIR::GetInstNamersStore& inst_namer_getters,
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
    const CheckParseTreesOptions& options,
    std::shared_ptr<clang::CompilerInvocation> clang_invocation) -> void;

// Initializes a C++ domain hosted by an in-progress Clang compilation of a C++
// main file, for use with `CheckParseTreesOptions::cpp_host`.
// `clang_instance` must have begun executing an AST-based frontend action, and
// must not yet have a `Sema`. Returns null on failure.
auto InitializeHostedCppDomain(clang::CompilerInstance& clang_instance,
                               clang::TranslationUnitKind tu_kind,
                               llvm::LLVMContext* llvm_context)
    -> std::unique_ptr<SemIR::CppDomain>;

// Finishes a hosted C++ domain after `CheckParseTrees` returns. This ends the
// translation unit in Clang's `Sema`, but doesn't call the AST consumer's
// `HandleTranslationUnit`; the caller is responsible for that.
auto FinalizeHostedCppDomain(SemIR::CppDomain& domain) -> void;

}  // namespace Carbon::Check

#endif  // CARBON_TOOLCHAIN_CHECK_CHECK_H_
