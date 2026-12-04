# Part of the Carbon Language project, under the Apache License v2.0 with LLVM
# Exceptions. See /LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.20)
project(CarbonCMakePrototype LANGUAGES CXX)

find_program(CARBON_EXECUTABLE NAMES carbon REQUIRED)

# Keep the C++ implementation as a normal CMake library.
add_library(legacy_math STATIC legacy_math.cpp)
target_compile_features(legacy_math PRIVATE cxx_std_17)

set(carbon_source "${CMAKE_CURRENT_SOURCE_DIR}/main.carbon")
set(carbon_object "${CMAKE_CURRENT_BINARY_DIR}/main.carbon.o")
set(carbon_depfile "${carbon_object}.d")
set(mixed_executable "${CMAKE_CURRENT_BINARY_DIR}/carbon_demo")

add_custom_command(
  OUTPUT "${carbon_object}"
  COMMAND "${CARBON_EXECUTABLE}" compile
          "--clang-arg=-I${CMAKE_CURRENT_SOURCE_DIR}"
          "--depfile=${carbon_depfile}"
          "--output=${carbon_object}" "${carbon_source}"
  DEPENDS "${CARBON_EXECUTABLE}" "${carbon_source}"
  DEPFILE "${carbon_depfile}"
  COMMENT "Compiling the Carbon consumer"
  VERBATIM
)

# Let Ninja compile the Carbon object while C++ builds the archive.
add_custom_target(carbon_consumer_object DEPENDS "${carbon_object}")

add_custom_command(
  OUTPUT "${mixed_executable}"
  COMMAND "${CARBON_EXECUTABLE}" link "--output=${mixed_executable}"
          "${carbon_object}" -- "$<TARGET_FILE:legacy_math>"
  DEPENDS "${CARBON_EXECUTABLE}" "${carbon_object}" legacy_math
  COMMENT "Linking the mixed Carbon and C++ executable"
  VERBATIM
)

add_custom_target(carbon_demo_build ALL DEPENDS "${mixed_executable}")
add_dependencies(carbon_demo_build carbon_consumer_object)

enable_testing()
add_test(
  NAME mixed_output
  COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=${mixed_executable}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckOutput.cmake"
)
