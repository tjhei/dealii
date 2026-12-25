// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2000 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/lazy.h>

#include <iostream>

#include "../catch_output.h"


//
// Test the ensure_initialized() and value_or_initialize() interface of
// Lazy<T>.
//

DEAL_II_OUTPUT_TEST_CASE("lazy_01", "[lazy]")
{
  {
    deallog << "Part 1:" << std::endl;

    Lazy<int> lazy_integer;
    deallog << "lazy_integer.has_value() = " << lazy_integer.has_value()
            << std::endl;

    lazy_integer.ensure_initialized([&]() {
      deallog << "[initializing object]" << std::endl;
      return 42;
    });

    // Lazy computes the result on a different task, which may be on a
    // different thread. To avoid producing unreliable output, make
    // sure we don't say
    //   deallog << "lazy_integer.has_value() = " << lazy_integer.has_value()
    // but the following, where the order of computation and output are
    // clear and well defined:
    deallog << "lazy_integer.has_value() = " +
                 std::to_string(lazy_integer.has_value())
            << std::endl;
    deallog << "lazy_integer.value() = " << lazy_integer.value() << std::endl;

    lazy_integer.ensure_initialized([&]() {
      deallog << "[initializing object] again... not good." << std::endl;
      return -1;
    });

    deallog << "lazy_integer.value() = " + std::to_string(lazy_integer.value())
            << std::endl;
  }

  {
    deallog << "Part 2:" << std::endl;

    Lazy<int> lazy_integer;

    deallog << "lazy_integer.value() = " +
                 std::to_string(lazy_integer.value_or_initialize([&]() {
                   deallog << "... [initializing object] ... " << std::endl;
                   return 42;
                 }))
            << std::endl;
  }

  deallog << "OK!" << std::endl;
}


//
// Test copy, move, and reset semantics of Lazy<T>.
//

DEAL_II_OUTPUT_TEST_CASE("lazy_02", "[lazy]")
{
  Lazy<int> lazy_integer;
  lazy_integer.ensure_initialized([&]() {
    deallog << "... [ initialized ] ... " << std::endl;
    return 42;
  });
  deallog << "Object: " << lazy_integer.value() << std::endl;

  Lazy<int> lazy_integer_2(lazy_integer);
  deallog << "Copied: " << lazy_integer_2.value() << std::endl;

  Lazy<int> lazy_integer_3;
  lazy_integer_3 = lazy_integer_2;
  deallog << "Assigned: " << lazy_integer_3.value() << std::endl;

  Lazy<int> lazy_integer_4 = [&]() {
    Lazy<int> temp = lazy_integer;
    return temp;
  }();
  deallog << "Moved: " << lazy_integer_4.value() << std::endl;

  lazy_integer_4 = [&]() {
    Lazy<int> temp = lazy_integer;
    return temp;
  }();
  deallog << "Moved assigned: " << lazy_integer_4.value() << std::endl;

  deallog << "... [ reset ] ... " << std::endl;
  lazy_integer_4.reset();
  lazy_integer_4.ensure_initialized([&]() {
    deallog << "... [ initialized ] ... " << std::endl;
    return 43;
  });

  deallog << "... [ reset ] ... " << std::endl;
  lazy_integer_4.reset();
  lazy_integer_4.ensure_initialized([&]() {
    deallog << "... [ initialized ] ... " << std::endl;
    return 43;
  });
  deallog << "Reset: " << lazy_integer_4.value() << std::endl;

  deallog << "... [ reset ] ... " << std::endl;
  lazy_integer_4.reset();
  deallog << "value_or_initialize: " +
               std::to_string(lazy_integer_4.value_or_initialize([&]() {
                 deallog << "... [ initialized ] ... " << std::endl;
                 return 45;
               }))
          << std::endl;

  deallog << "OK!" << std::endl;
}


namespace test_lazy_03
{
  //
  // Use Lazy<T> in const context:
  //

  class Container
  {
  public:
    int
    get() const
    {
      lazy_integer.ensure_initialized([]() { return 42; });

      if (lazy_integer.has_value())
        return lazy_integer.value();

      // unreachable
      return lazy_integer.value_or_initialize([]() { return 43; });
    }

  private:
    Lazy<int> lazy_integer;
  };

  CATCH_TEST_CASE("lazy_03", "[lazy]")
  {
    Container foo;

    CATCH_REQUIRE(foo.get() == 42);
  }
} // namespace test_lazy_03


//
// Test move semantics of Lazy<T>.
//

DEAL_II_OUTPUT_TEST_CASE("lazy_05", "[lazy]")
{
  {
    Lazy<int> lazy_integer;
    lazy_integer.ensure_initialized([&]() {
      deallog << "... [ initialized ] ... " << std::endl;
      return 42;
    });
    deallog << "Object: " << lazy_integer.value() << std::endl;

    // Move constructor:
    Lazy<int> lazy_integer_2(std::move(lazy_integer));
    deallog << "Move result: " << lazy_integer_2.value() << std::endl;
    Assert(lazy_integer.has_value() == false, ExcInternalError());
  }

  {
    Lazy<int> lazy_integer;
    lazy_integer.ensure_initialized([&]() {
      deallog << "... [ initialized ] ... " << std::endl;
      return 42;
    });
    deallog << "Object: " << lazy_integer.value() << std::endl;

    // Move assignment
    Lazy<int> lazy_integer_2;
    lazy_integer_2 = std::move(lazy_integer);
    deallog << "Move result: " << lazy_integer_2.value() << std::endl;
    Assert(lazy_integer.has_value() == false, ExcInternalError());
  }


  deallog << "OK!" << std::endl;
}
