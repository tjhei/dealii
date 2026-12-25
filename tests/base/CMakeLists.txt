## -----------------------------------------------------------------------------
##
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
## Copyright (C) 2013 - 2023 by the deal.II authors
##
## This file is part of the deal.II library.
##
## Detailed license information governing the source code and contributions
## can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
##
## -----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.13.4)
include(../scripts/setup_testsubproject.cmake)
project(testsuite CXX)
deal_ii_pickup_tests()

# Compile Catch2 once per configuration. Build the runner before concurrent
# CTest jobs can request the same object from independent build processes.
set(catch_groups
  aligned_vector
  array_view
  bounding_box
  convergence_tables
  cpp_utilities
  data_output
  derivative_forms
  full_tensor
  function_objects
  functions
  geometry_info
  graph_coloring
  index_set
  number_traits
  points
  polynomial_bases
  polynomial_spaces
  polynomials
  product_types
  quadrature
  quadrature_rules
  serialization
  table_handler
  table_operations
  tables
  time_integration
  utilities
  vectorization
  )
foreach(mode debug release)
  set(runner base.catch_main.${mode})
  foreach(group IN LISTS catch_groups)
    set(target base.${group}.${mode})
    if(NOT TARGET ${target})
      continue()
    endif()
    if(NOT TARGET ${runner})
      add_library(${runner} STATIC EXCLUDE_FROM_ALL ../catch_main.cc)
      string(TOUPPER "${mode}" config)
      deal_ii_setup_target(${runner} ${config})
      add_test(NAME test_dependency/${runner}
        COMMAND ${CMAKE_COMMAND} --build . --target ${runner})
      set_tests_properties(test_dependency/${runner} PROPERTIES
        FIXTURES_SETUP ${runner} TIMEOUT ${TEST_TIME_LIMIT})
    endif()
    target_link_libraries(${target} ${runner})
    # Each .run_only file already registered one test via deal_ii_pickup_tests().
    set_tests_properties(base/${group}.${mode} PROPERTIES
      FIXTURES_REQUIRED ${runner}
      LABELS "base;catch2")
    target_compile_definitions(${target} PRIVATE
      TEST_NUMDIFF="${NUMDIFF_EXECUTABLE}"
      TEST_BASH="${BASH}"
      TEST_BUILD="${mode}"
      TEST_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/${group}"
      TEST_COMPARE="${CMAKE_CURRENT_SOURCE_DIR}/../scripts/compare_catch_output.sh")
    # Relink to invalidate the cached run when a reference changes.
    file(GLOB references CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/${group}/*.output*")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS
      ${references}
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/compare_catch_output.sh"
      "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/scripts/run_test.sh")
  endforeach()
endforeach()
