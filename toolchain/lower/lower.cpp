// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/lower/lower.h"

#include <memory>
#include <optional>

#include "common/vlog.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Target/TargetMachine.h"
#include "toolchain/lower/context.h"
#include "toolchain/lower/file_context.h"

namespace Carbon::Lower {

auto LowerToLLVM(
    llvm::LLVMContext& llvm_context, const llvm::TargetMachine& target_machine,
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
    const Parse::GetTreeAndSubtreesStore& tree_and_subtrees_getters,
    const SemIR::File& sem_ir, int total_ir_count,
    SemIR::GetInstNamerFn get_inst_namer, const LowerToLLVMOptions& options)
    -> std::unique_ptr<llvm::Module> {
  Context context(
      &llvm_context, std::move(fs), options.want_debug_info,
      &tree_and_subtrees_getters,
      sem_ir.cpp_file() ? sem_ir.cpp_file()->code_generator() : nullptr,
      sem_ir.filename(), total_ir_count, options.opt_level,
      options.mangle_string_fingerprint, options.vlog_stream);

  // Lowering aggregate types depends on the target ABI. Use the same layout
  // here and throughout optimization and code generation.
  context.llvm_module().setTargetTriple(target_machine.getTargetTriple());
  context.llvm_module().setDataLayout(target_machine.createDataLayout());

  const SemIR::InstNamer* inst_namer = nullptr;
  if (options.generate_inst_names) {
    inst_namer = &get_inst_namer();
  }
  context.GetFileContext(&sem_ir, inst_namer).LowerDefinitions();

  std::unique_ptr<llvm::Module> module = std::move(context).Finalize();

  if (options.vlog_stream) {
    CARBON_VLOG_TO(options.vlog_stream, "*** llvm::Module ***\n");
    module->print(*options.vlog_stream, /*AAW=*/nullptr,
                  /*ShouldPreserveUseListOrder=*/false,
                  /*IsForDebug=*/true);
  }

  if (options.llvm_verifier_stream) {
    CARBON_CHECK(!llvm::verifyModule(*module, options.llvm_verifier_stream));
  }

  return module;
}

}  // namespace Carbon::Lower
