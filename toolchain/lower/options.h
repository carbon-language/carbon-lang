// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_LOWER_OPTIONS_H_
#define CARBON_TOOLCHAIN_LOWER_OPTIONS_H_

#include "llvm/Support/raw_ostream.h"

namespace Carbon::Lower {

enum class OptimizationLevel {
  // No optimizations beyond necessary ones like inlining always-inline
  // functions. Corresponds to Clang -O0.
  None,
  // Perform optimizations that make the build faster and don't degrade
  // debugging. Corresponds to Clang -O1 or -Og.
  Debug,
  // Optimize for binary size. Corresponds to Clang -Oz.
  Size,
  // Optimize for program execution speed. Corresponds to Clang -O3.
  Speed,
};

struct LowerToLLVMOptions {
  // Options must be set individually, not through initialization.
  explicit LowerToLLVMOptions() = default;

  // If set, enables LLVM IR verification.
  llvm::raw_ostream* llvm_verifier_stream = nullptr;

  // Whether to include debug info in lowered output.
  bool want_debug_info = false;

  // If set, enables verbose output.
  llvm::raw_ostream* vlog_stream = nullptr;

  // The optimization level to set on lowered functions by default.
  OptimizationLevel opt_level = OptimizationLevel::Debug;

  // Whether to use the string form of the fingerprint for mangling.
  bool mangle_string_fingerprint = false;

  // Whether to generate names for LLVM instructions.
  bool generate_inst_names = false;

  // Whether lowering owns the finalization of the file's Clang code generator,
  // if it has one. When true, lowering finishes the Clang translation unit's
  // code generation and takes ownership of the resulting `llvm::Module`. When
  // false, Carbon code is lowered into the code generator's module, but the
  // code generator is left unfinished and retains ownership of its module.
  // This is used when Clang is driving the compilation, and will itself finish
  // code generation and emit the module.
  //
  // When false, the caller takes on several obligations that lowering would
  // otherwise handle:
  // - `LowerToLLVM` returns null, and doesn't run the verifier or vlog the
  //   module; the caller is responsible for any of these.
  // - Module flags (such as the debug info version) are left to Clang, so
  //   `want_debug_info` should only be set if Clang is also emitting debug
  //   info.
  bool finalize_cpp_code_generator = true;
};

}  // namespace Carbon::Lower

#endif  // CARBON_TOOLCHAIN_LOWER_OPTIONS_H_
