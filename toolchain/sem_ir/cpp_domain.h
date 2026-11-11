// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_SEM_IR_CPP_DOMAIN_H_
#define CARBON_TOOLCHAIN_SEM_IR_CPP_DOMAIN_H_

#include <memory>
#include <utility>

#include "common/check.h"
#include "common/map.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "toolchain/sem_ir/ids.h"

namespace clang {
class CodeGenerator;
class CompilerInstance;
class DeclContext;
class IdentifierInfo;
class Module;
class NamespaceDecl;
class Parser;
}  // namespace clang

namespace llvm {
class LLVMContext;
}  // namespace llvm

namespace Carbon::SemIR {

// An input Carbon file and its CheckIRId for C++ domain code generation.
struct CppInputFile {
  // The ID used to identify this file within SemIR.
  CheckIRId check_ir_id;
  // The Carbon source filename for this input.
  llvm::StringRef filename;
  // Whether this input IR will be lowered. If not, we don't need to build a
  // Clang CodeGenerator for it.
  bool is_lowered;
};

// A C++ compilation domain, including a live Clang instance that can be used to
// parse more code into that domain. May be shared across multiple Carbon files.
class CppDomain {
 public:
  // A map from parent context and namespace name to semantic namespace, for
  // cross-file deduplication of exported packages and namespaces. We use the
  // same semantic C++ namespace for the same Carbon package and namespace path
  // in every file.
  using SemanticNamespacesMap =
      Map<std::pair<clang::DeclContext*, clang::IdentifierInfo*>,
          clang::NamespaceDecl*>;

  explicit CppDomain(std::shared_ptr<clang::CompilerInstance> clang_instance,
                     std::unique_ptr<clang::Parser> parser,
                     llvm::ArrayRef<CppInputFile> inputs,
                     llvm::ArrayRef<clang::CodeGenerator*> code_generators,
                     llvm::LLVMContext* llvm_context);
  ~CppDomain();

  auto clang_instance() const -> clang::CompilerInstance& {
    return *clang_instance_;
  }
  auto clang_instance_ptr() const -> std::shared_ptr<clang::CompilerInstance> {
    return clang_instance_;
  }
  auto parser() const -> clang::Parser& {
    CARBON_CHECK(parser_, "Parser used after being destroyed");
    return *parser_;
  }
  auto llvm_context() const -> llvm::LLVMContext* { return llvm_context_; }

  // Destroys the parser. This is used by a hosted domain, whose parser must be
  // destroyed before Clang destroys its `Sema`, which can happen before the
  // domain is destroyed.
  auto DestroyParser() -> void;

  auto GetCodeGenerator(CheckIRId check_ir_id) const -> clang::CodeGenerator* {
    auto res = code_generators_.Lookup(check_ir_id);
    CARBON_CHECK(res, "No CodeGenerator found for CheckIRId {0}", check_ir_id);
    return res.value();
  }

  auto file_modules() -> Map<CheckIRId, clang::Module*>& { return modules_; }
  auto header_modules() -> llvm::StringMap<clang::Module*>& {
    return header_modules_;
  }
  auto carbon_namespace() const -> clang::NamespaceDecl* {
    return carbon_namespace_;
  }
  auto set_carbon_namespace(clang::NamespaceDecl* carbon_namespace) -> void {
    carbon_namespace_ = carbon_namespace;
  }
  auto semantic_namespaces() -> SemanticNamespacesMap& {
    return semantic_namespaces_;
  }

  // Associates a Clang code generator with the given CheckIRId. The CheckIRId
  // must not already have a code generator.
  auto AddCodeGenerator(CheckIRId check_ir_id,
                        clang::CodeGenerator* code_generator) -> void {
    auto res = code_generators_.Insert(check_ir_id, code_generator);
    CARBON_CHECK(res.is_inserted(), "Duplicate CheckIRId {0} in CppDomain",
                 check_ir_id);
  }

  // Whether this domain is hosted by a Clang compilation of a C++ main file,
  // rather than being owned by Carbon. In a hosted domain, Clang owns the
  // compiler instance, its diagnostics, and its code generator. The domain is
  // shared by all Carbon units in the compilation, one of which is the host,
  // whose C++ code is the C++ main file being compiled.
  auto is_hosted() const -> bool { return is_hosted_; }

  // Marks this domain as hosted. `initial_clang_error_count` is the number of
  // errors Clang had reported before this translation unit was started.
  auto set_hosted(unsigned initial_clang_error_count) -> void;

  // Sets the host unit of a hosted domain.
  auto set_host_check_ir_id(CheckIRId check_ir_id) -> void {
    CARBON_CHECK(is_hosted());
    host_check_ir_id_ = check_ir_id;
  }

  // Returns whether the given unit is the host unit of a hosted domain.
  auto IsHostUnit(CheckIRId check_ir_id) const -> bool {
    return is_hosted() && check_ir_id == host_check_ir_id_;
  }

  // Whether any Carbon errors were found in units other than the host unit of a
  // hosted domain, all of which are checked before the host unit. If so, the
  // C++ main file isn't parsed.
  auto hosted_carbon_has_errors() const -> bool {
    return hosted_carbon_has_errors_;
  }
  auto set_hosted_carbon_has_errors(bool has_errors) -> void {
    CARBON_CHECK(is_hosted());
    hosted_carbon_has_errors_ = has_errors;
  }

  // Whether Clang has reported any errors in this translation unit, not
  // counting errors from earlier inputs of the same `-cc1` invocation.
  auto hosted_clang_has_errors() const -> bool;

  // Whether the C++ main file of a hosted domain has been parsed, or skipped.
  // After this point, no more C++ code can be added to the translation unit.
  auto hosted_main_file_done() const -> bool { return hosted_main_file_done_; }
  auto set_hosted_main_file_done() -> void {
    CARBON_CHECK(is_hosted());
    CARBON_CHECK(!hosted_main_file_done_, "Main file handled twice");
    hosted_main_file_done_ = true;
  }

 private:
  std::shared_ptr<clang::CompilerInstance> clang_instance_;
  std::unique_ptr<clang::Parser> parser_;
  Map<CheckIRId, clang::CodeGenerator*> code_generators_;
  Map<CheckIRId, clang::Module*> modules_;
  llvm::StringMap<clang::Module*> header_modules_;
  clang::NamespaceDecl* carbon_namespace_ = nullptr;
  SemanticNamespacesMap semantic_namespaces_;
  llvm::LLVMContext* llvm_context_ = nullptr;
  bool is_hosted_ = false;
  CheckIRId host_check_ir_id_ = CheckIRId::None;
  bool hosted_carbon_has_errors_ = false;
  bool hosted_main_file_done_ = false;
  // The number of Clang errors before this translation unit was started.
  unsigned initial_clang_error_count_ = 0;
};

}  // namespace Carbon::SemIR

#endif  // CARBON_TOOLCHAIN_SEM_IR_CPP_DOMAIN_H_
