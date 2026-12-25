// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#pragma once

#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <filesystem>

#define CATCH_CONFIG_PREFIX_ALL
#include "../contrib/catch.hpp"
#include "tests.h"

extern char **environ;

namespace Testing
{
  // Capture one Catch2 case separately from the framework's console report.
  // Compare explicitly so that unwinding a failed REQUIRE only cleans up.
  class ReferenceOutput
  {
  public:
    ReferenceOutput()
      : name(Catch::getResultCapture().getCurrentTestName())
    {
      std::filesystem::create_directories(name);
      Testing::srand(1);
      file.open(name + "/output");
      CATCH_REQUIRE(file.is_open());
      deallog.attach(file, true, std::ios::showpoint | std::ios::left);
      previous_depth     = deallog.depth_console(0);
      previous_precision = deallog.precision(6);
      previous_flags     = deallog.flags(std::ios::skipws | std::ios::dec |
                                         std::ios::showpoint | std::ios::left);
    }

    ~ReferenceOutput()
    {
      close();
      deal_II_exceptions::enable_abort_on_exception();
    }

    void
    compare()
    {
      close();
      CATCH_REQUIRE(file.good());
      if (std::string(TEST_NUMDIFF).empty())
        {
          CATCH_WARN("numdiff unavailable, skipping output comparison");
          return;
        }
      const auto  reference = std::string(TEST_REFERENCE_DIR) + "/" + name;
      const char *args[]    = {TEST_BASH,
                               TEST_COMPARE,
                               name.c_str(),
                               reference.c_str(),
                               TEST_NUMDIFF,
                               TEST_BUILD,
                               nullptr};
      CATCH_INFO("Output directory: " << std::filesystem::absolute(name));
      pid_t pid;
      CATCH_REQUIRE(posix_spawn(&pid,
                                TEST_BASH,
                                nullptr,
                                nullptr,
                                const_cast<char **>(args),
                                environ) == 0);
      int   status;
      pid_t result;
      do
        result = waitpid(pid, &status, 0);
      while (result == -1 && errno == EINTR);
      CATCH_REQUIRE(result == pid);
      CATCH_REQUIRE(status == 0);
    }

  private:
    void
    close()
    {
      if (file.is_open())
        {
          deallog.precision(previous_precision);
          deallog.flags(previous_flags);
          deallog.detach();
          deallog.depth_console(previous_depth);
          file.close();
        }
    }

    const std::string  name;
    std::ofstream      file;
    unsigned int       previous_depth;
    std::streamsize    previous_precision;
    std::ios::fmtflags previous_flags;
  };
} // namespace Testing

// Run the case in its own function so local destructors finish logging before
// comparison. On an exception (including a failed CATCH_REQUIRE), unwinding
// only restores the log and leaves the original failure to Catch2.
#define DEAL_II_OUTPUT_TEST_CASE(...) \
  DEAL_II_OUTPUT_TEST_CASE_LINE(__LINE__, __VA_ARGS__)
#define DEAL_II_OUTPUT_TEST_CASE_LINE(line, ...) \
  DEAL_II_OUTPUT_TEST_CASE_IMPL(DEAL_II_OUTPUT_BODY(line), __VA_ARGS__)
#define DEAL_II_OUTPUT_BODY(line) dealii_output_test_##line
#define DEAL_II_OUTPUT_TEST_CASE_IMPL(body, ...) \
  static void body();                            \
  CATCH_TEST_CASE(__VA_ARGS__)                   \
  {                                              \
    ::Testing::ReferenceOutput reference_output; \
    body();                                      \
    reference_output.compare();                  \
  }                                              \
  static void body()
