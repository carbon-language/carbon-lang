// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_LANGUAGE_SERVER_LANGUAGE_SERVER_H_
#define CARBON_TOOLCHAIN_LANGUAGE_SERVER_LANGUAGE_SERVER_H_

#include "common/ostream.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "toolchain/base/install_paths.h"
#include "toolchain/diagnostics/consumer.h"

namespace Carbon::LanguageServer {

// Start the language server. `input_stream` and `output_stream` are used by
// LSP; `error_stream` is primarily for errors that don't fit into LSP.
// `vlog_stream` is optional; other parameters are required. Returns true if the
// server cleanly exits.
//
// This is thread-hostile because `clangd::LoggingSession` relies on a global.
auto Run(llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> fs,
         const InstallPaths& installation, FILE* input_stream,
         llvm::raw_ostream& output_stream, llvm::raw_ostream& error_stream,
         llvm::raw_ostream* vlog_stream, Diagnostics::Consumer& consumer,
         bool prelude_import) -> bool;

}  // namespace Carbon::LanguageServer

#endif  // CARBON_TOOLCHAIN_LANGUAGE_SERVER_LANGUAGE_SERVER_H_
