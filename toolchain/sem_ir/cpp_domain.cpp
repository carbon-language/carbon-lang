// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/sem_ir/cpp_domain.h"

#include "clang/Basic/Diagnostic.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Parse/Parser.h"

namespace Carbon::SemIR {

CppDomain::CppDomain(std::shared_ptr<clang::CompilerInstance> clang_instance,
                     std::unique_ptr<clang::Parser> parser,
                     llvm::ArrayRef<CppInputFile> inputs,
                     llvm::ArrayRef<clang::CodeGenerator*> code_generators,
                     llvm::LLVMContext* llvm_context)
    : clang_instance_(std::move(clang_instance)),
      parser_(std::move(parser)),
      llvm_context_(llvm_context) {
  CARBON_CHECK(inputs.size() == code_generators.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    AddCodeGenerator(inputs[i].check_ir_id, code_generators[i]);
  }
}

CppDomain::~CppDomain() = default;

auto CppDomain::DestroyParser() -> void { parser_.reset(); }

auto CppDomain::set_hosted(unsigned initial_clang_error_count) -> void {
  CARBON_CHECK(clang_instance_);
  is_hosted_ = true;
  initial_clang_error_count_ = initial_clang_error_count;
}

auto CppDomain::hosted_clang_has_errors() const -> bool {
  CARBON_CHECK(is_hosted());
  return clang_instance_->getDiagnostics().getNumErrors() >
         initial_clang_error_count_;
}

}  // namespace Carbon::SemIR
