// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/env.h"

#include <cstdlib>

#include "common/check.h"

namespace Carbon {

auto SetEnv(const char* name, const char* value, bool overwrite) -> void {
#ifdef _WIN32
  if (!overwrite && std::getenv(name) != nullptr) {
    return;
  }
  int result = _putenv_s(name, value);
#else
  int result = setenv(name, value, overwrite ? 1 : 0);
#endif
  CARBON_CHECK(result == 0, "Failed to set environment variable '{0}'", name);
}

auto UnsetEnv(const char* name) -> void {
#ifdef _WIN32
  int result = _putenv_s(name, "");
#else
  int result = unsetenv(name);
#endif
  CARBON_CHECK(result == 0, "Failed to unset environment variable '{0}'", name);
}

}  // namespace Carbon
