# Part of the Carbon Language project, under the Apache License v2.0 with LLVM
# Exceptions. See /LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

file(READ "${EXPECTED}" expected_output)
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "BENCH_CALLBACK_MODE=${MODE}" "${PROGRAM}"
  RESULT_VARIABLE status
  OUTPUT_VARIABLE actual_output
  ERROR_VARIABLE timing
)
if(MODE STREQUAL "row")
  set(callbacks 1478)
else()
  set(callbacks 4)
endif()
if(NOT status EQUAL 0 OR NOT actual_output STREQUAL expected_output OR
   NOT timing MATCHES "^kernel_elapsed_ns=[1-9][0-9]* callbacks=${callbacks} mode=${MODE}\n$")
  message(FATAL_ERROR "Unexpected status ${status} or output:\n${actual_output}\n${timing}")
endif()
