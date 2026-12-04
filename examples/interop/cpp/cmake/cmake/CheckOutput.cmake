# Part of the Carbon Language project, under the Apache License v2.0 with LLVM
# Exceptions. See /LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set(expected "42")
if(DEFINED ENV{CARBON_CMAKE_EXPECTED_OUTPUT})
  set(expected "$ENV{CARBON_CMAKE_EXPECTED_OUTPUT}")
endif()

execute_process(
  COMMAND "${PROGRAM}"
  RESULT_VARIABLE status
  OUTPUT_VARIABLE actual
  ERROR_VARIABLE errors
)

if(NOT status STREQUAL "0")
  message(FATAL_ERROR "The mixed program exited with ${status}\n${errors}")
endif()
if(NOT actual STREQUAL "${expected}\n")
  string(REPLACE "\n" "\\n" actual_display "${actual}")
  message(FATAL_ERROR "Expected stdout '${expected}\\n', got '${actual_display}'")
endif()

message(STATUS "Verified stdout: ${expected}")
