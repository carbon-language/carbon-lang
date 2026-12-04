// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/CodeGen/ModuleBuilder.h"
#include "common/check.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Linker/Linker.h"
#include "toolchain/lower/clang_global_decl.h"
#include "toolchain/lower/file_context.h"

namespace Carbon::Lower {

// A specialization compiled in another object must observe the same C++
// objects and function addresses as code in the original translation unit.
// Only promote the internal definitions reachable from a generic call.
static auto ShareCppLocals(llvm::ArrayRef<llvm::Function*> roots,
                           llvm::StringRef prefix) -> void {
  llvm::SmallVector<llvm::Constant*> work(roots.begin(), roots.end());
  llvm::SmallPtrSet<llvm::Constant*, 32> seen;
  auto visit_operands = [&](llvm::User* user) {
    for (auto& operand : user->operands()) {
      if (auto* constant = llvm::dyn_cast<llvm::Constant>(operand)) {
        work.push_back(constant);
      }
    }
  };
  while (!work.empty()) {
    auto* value = work.pop_back_val();
    if (!seen.insert(value).second) {
      continue;
    }
    if (auto* object = llvm::dyn_cast<llvm::GlobalObject>(value);
        object && object->hasLocalLinkage() && object->hasName() &&
        !object->isDeclaration() &&
        (llvm::isa<llvm::Function>(object) ||
         !object->hasGlobalUnnamedAddr())) {
      object->setName(prefix + object->getName());
      object->setLinkage(llvm::GlobalValue::LinkOnceODRLinkage);
      object->setVisibility(llvm::GlobalValue::HiddenVisibility);
      if (object->getParent()->getTargetTriple().supportsCOMDAT()) {
        object->setComdat(
            object->getParent()->getOrInsertComdat(object->getName()));
      }
    }
    if (auto* fn = llvm::dyn_cast<llvm::Function>(value)) {
      for (auto& block : *fn) {
        for (auto& inst : block) {
          visit_operands(&inst);
        }
      }
    } else if (auto* global = llvm::dyn_cast<llvm::GlobalVariable>(value)) {
      if (global->hasInitializer()) {
        work.push_back(global->getInitializer());
      }
    } else {
      visit_operands(value);
    }
  }
}

auto FileContext::CppLocalPrefix() -> llvm::StringRef {
  if (cpp_local_prefix_.empty()) {
    cpp_local_prefix_ = mangler_.MangleCppLocalPrefix();
  }
  return cpp_local_prefix_;
}

// Register definitions that Clang can emit in this translation unit.
// Out-of-line external definitions are provided by the original object.
static auto RegisterCppDefinitions(clang::CodeGenerator& code_generator,
                                   const clang::ASTContext& ast) -> void {
  llvm::SmallVector<clang::Decl*> pending;
  llvm::append_range(pending, ast.getTranslationUnitDecl()->decls());
  while (!pending.empty()) {
    auto* decl = pending.pop_back_val();
    if (llvm::isa<clang::NamespaceDecl, clang::LinkageSpecDecl,
                  clang::ExportDecl>(decl)) {
      llvm::append_range(pending,
                         llvm::cast<clang::DeclContext>(decl)->decls());
    } else if (auto* templ =
                   llvm::dyn_cast<clang::FunctionTemplateDecl>(decl)) {
      llvm::append_range(pending, templ->specializations());
    } else if (auto* fn = llvm::dyn_cast<clang::FunctionDecl>(decl)) {
      if (fn->doesThisDeclarationHaveABody() &&
          clang::isDiscardableGVALinkage(ast.GetGVALinkageForFunction(fn))) {
        code_generator.HandleTopLevelDecl(clang::DeclGroupRef(fn));
      }
    } else if (auto* var = llvm::dyn_cast<clang::VarDecl>(decl)) {
      if (var->isThisDeclarationADefinition() &&
          clang::isDiscardableGVALinkage(ast.GetGVALinkageForVariable(var))) {
        code_generator.HandleTopLevelDecl(clang::DeclGroupRef(var));
      }
    }
  }
}

auto FileContext::GetForeignCppFunction(clang::FunctionDecl* decl)
    -> llvm::Function* {
  if (!imported_cpp_codegen_) {
    imported_cpp_codegen_ =
        cpp_file()->CreateCodeGenerator(sem_ir().filename(), llvm_context());
  }
  auto& generator = *imported_cpp_codegen_;
  auto* definition = decl->getDefinition();
  const auto& ast = cpp_file()->ast_context();
  bool local_body = definition && clang::isDiscardableGVALinkage(
                                      ast.GetGVALinkageForFunction(definition));
  if (local_body && imported_cpp_functions_.empty()) {
    RegisterCppDefinitions(generator, ast);
  }
  auto* body = llvm::cast<llvm::Function>(
      generator.GetAddrOfGlobal(CreateGlobalDecl(decl), false));
  if (local_body && !definition->getLexicalDeclContext()->isTranslationUnit() &&
      !definition->getLexicalDeclContext()->isNamespace()) {
    // Implicit members and template specializations need not occur among the
    // namespace's lexical declarations.
    generator.HandleTopLevelDecl(clang::DeclGroupRef(definition));
  }
  auto name = body->getName().str();
  if (local_body && !definition->isExternallyVisible()) {
    name = (CppLocalPrefix() + name).str();
  }
  if (local_body) {
    imported_cpp_functions_.push_back(body);
  }
  auto* use = llvm::cast<llvm::Function>(
      llvm_module()
          .getOrInsertFunction(name, body->getFunctionType())
          .getCallee());
  if (use->isDeclaration()) {
    // Preserve Clang's ABI on the declaration used by Carbon's call site.
    use->setCallingConv(body->getCallingConv());
    use->setAttributes(body->getAttributes());
    use->setDLLStorageClass(body->getDLLStorageClass());
    use->setVisibility(body->getVisibility());
    use->setDSOLocal(body->isDSOLocal());
    if (body->hasExternalWeakLinkage()) {
      use->setLinkage(llvm::GlobalValue::ExternalWeakLinkage);
    }
  }
  return use;
}

auto FileContext::ShareLocalCppFunctions() -> void {
  if (!cpp_generic_functions_.empty()) {
    ShareCppLocals(cpp_generic_functions_, CppLocalPrefix());
  }
}

auto FileContext::LinkImportedCppFunctions() -> void {
  if (!imported_cpp_codegen_) {
    return;
  }
  auto& generator = *imported_cpp_codegen_;
  generator.HandleTranslationUnit(
      const_cast<clang::ASTContext&>(cpp_file()->ast_context()));
  std::unique_ptr<llvm::Module> module(generator.ReleaseModule());
  if (imported_cpp_functions_.empty()) {
    return;
  }
  ShareCppLocals(imported_cpp_functions_, CppLocalPrefix());
  // Appending globals are otherwise linked even with LinkOnlyNeeded. Static
  // initialization and teardown must run only in the original translation unit.
  for (auto name : {"llvm.global_ctors", "llvm.global_dtors", "llvm.used",
                    "llvm.compiler.used"}) {
    if (auto* global = module->getGlobalVariable(name)) {
      global->eraseFromParent();
    }
  }
  CARBON_CHECK(!llvm::Linker::linkModules(llvm_module(), std::move(module),
                                          llvm::Linker::Flags::LinkOnlyNeeded));
}

}  // namespace Carbon::Lower
