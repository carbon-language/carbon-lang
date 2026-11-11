// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_DRIVER_CPP_HOST_ACTION_H_
#define CARBON_TOOLCHAIN_DRIVER_CPP_HOST_ACTION_H_

#include <memory>

#include "clang/Frontend/FrontendAction.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "toolchain/driver/driver_env.h"

namespace Carbon {

// A Clang frontend action that makes Carbon libraries available to the C++
// translation unit that Clang is compiling.
//
// This wraps the frontend action that Clang would normally run. When that
// action parses the main file into an AST, this action instead:
//
// 1. Compiles the given Carbon files, along with a synthetic Carbon "host"
//    unit that imports all of their libraries.
// 2. While checking the host unit, parses the C++ main file using Clang's
//    `Sema`, with Carbon entities available to C++ name lookup in the `Carbon`
//    namespace.
// 3. Lowers the host unit, which contains any thunks generated for using
//    Carbon entities from C++, into Clang's code generator.
// 4. Hands the translation unit back to Clang to finish, so that Clang emits
//    whatever output it was asked to produce.
//
// Actions that don't parse the main file into an AST, such as preprocessing,
// run unchanged.
class CppHostAction : public clang::WrapperFrontendAction {
 public:
  // `driver_env` and the strings in `carbon_inputs` must outlive the action.
  explicit CppHostAction(std::unique_ptr<clang::FrontendAction> wrapped_action,
                         DriverEnv* driver_env,
                         llvm::ArrayRef<llvm::StringRef> carbon_inputs);
  ~CppHostAction() override;

  auto EndSourceFile() -> void override;

 protected:
  auto ExecuteAction() -> void override;

 private:
  // Returns whether Clang will generate code for this action.
  auto IsCodeGenAction() -> bool;

  // Returns whether Clang wrapped its base action in another action, in which
  // case `WrappedAction` isn't the base action.
  auto IsWrappedByClang() -> bool;

  // Returns whether Carbon inputs are supported for Clang's requested action.
  auto IsSupportedAction() -> bool;

  // Runs the Carbon compilation, including parsing the C++ main file. Returns
  // false if setup or the Carbon compilation fails; C++ errors are recorded in
  // Clang's diagnostics.
  auto RunCarbonCompile() -> bool;

  DriverEnv* driver_env_;
  llvm::SmallVector<llvm::StringRef> carbon_inputs_;

  // Opaque state that must outlive the action's execution, because Clang's AST
  // may continue to refer to it.
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace Carbon

#endif  // CARBON_TOOLCHAIN_DRIVER_CPP_HOST_ACTION_H_
