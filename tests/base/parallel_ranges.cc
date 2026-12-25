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

#include <deal.II/base/parallel.h>
#include <deal.II/base/thread_management.h>

#include <list>
#include <numeric>
#include <vector>

#include "../catch_output.h"


namespace test_parallel_accumulate
{
  // test parallel::accumulate_from_subranges

  int
  sum(const int begin, const int end)
  {
    int s = 0;
    for (int i = begin; i < end; ++i)
      s += i;
    return s;
  }


  CATCH_TEST_CASE("parallel_accumulate", "[parallel_ranges]")
  {
    const int N = 10000;
    const int s = parallel::accumulate_from_subranges<int>(&sum, 0, N, 10);

    CATCH_REQUIRE(s == N * (N - 1) / 2);
  }
} // namespace test_parallel_accumulate


namespace test_parallel_accumulate_02
{
  // test parallel::accumulate_from_subranges with integral ranges that do not
  // start at zero, random access and bidirectional iterator ranges, empty
  // ranges, floating point results, and calls from within tasks

  void
  test(const bool print)
  {
    // integral range not starting at zero
    {
      const long long s = parallel::accumulate_from_subranges<long long>(
        [](const std::size_t begin, const std::size_t end) {
          long long s = 0;
          for (std::size_t i = begin; i < end; ++i)
            s += i;
          return s;
        },
        std::size_t(17),
        std::size_t(100017),
        10);
      AssertThrow(s == 100017LL * 100016 / 2 - 17 * 16 / 2, ExcInternalError());
      if (print)
        deallog << "integral: " << s << std::endl;
    }

    // random access iterators and floating point accumulation
    {
      std::vector<double> x(100000);
      for (unsigned int i = 0; i < x.size(); ++i)
        x[i] = 1. / (1. + i);
      const double reference = std::accumulate(x.begin(), x.end(), 0.);

      const double s = parallel::accumulate_from_subranges<double>(
        [](const std::vector<double>::const_iterator begin,
           const std::vector<double>::const_iterator end) {
          return std::accumulate(begin, end, 0.);
        },
        x.cbegin(),
        x.cend(),
        100);
      AssertThrow(std::abs(s - reference) < 1e-12 * reference,
                  ExcInternalError());
      if (print)
        deallog << "random access: OK" << std::endl;
    }

    // bidirectional iterators
    {
      const std::list<int> l(5000, 2);
      const int            s = parallel::accumulate_from_subranges<int>(
        [](const std::list<int>::const_iterator begin,
           const std::list<int>::const_iterator end) {
          return std::accumulate(begin, end, 0);
        },
        l.cbegin(),
        l.cend(),
        7);
      AssertThrow(s == 10000, ExcInternalError());
      if (print)
        deallog << "bidirectional: " << s << std::endl;
    }

    // range smaller than the grain size, and an empty range
    {
      const auto length = [](const int begin, const int end) {
        return end - begin;
      };
      AssertThrow(parallel::accumulate_from_subranges<int>(length, 0, 5, 100) ==
                    5,
                  ExcInternalError());
      AssertThrow(parallel::accumulate_from_subranges<int>(length, 3, 3, 1) ==
                    0,
                  ExcInternalError());
      if (print)
        deallog << "small and empty ranges: OK" << std::endl;
    }
  }


  DEAL_II_OUTPUT_TEST_CASE("parallel_accumulate_02", "[parallel_ranges]")
  {
    test(true);

    // Also call the function concurrently from within several tasks:
    Threads::TaskGroup<void> tasks;
    for (unsigned int i = 0; i < 4; ++i)
      tasks += Threads::new_task([]() { test(false); });
    tasks.join_all();

    deallog << "OK" << std::endl;
  }
} // namespace test_parallel_accumulate_02


namespace test_parallel_for_integer_01
{
  // test parallel::ParallelForInteger::apply_parallel, both when called
  // directly and from within tasks

  struct Square : public parallel::ParallelForInteger
  {
    Square(std::vector<double> &values)
      : values(values)
    {}

    void
    apply_to_subrange(const std::size_t begin,
                      const std::size_t end) const override
    {
      for (std::size_t i = begin; i < end; ++i)
        values[i] = static_cast<double>(i) * i;
    }

    std::vector<double> &values;
  };

  void
  test(const std::size_t begin,
       const std::size_t end,
       const std::size_t grain_size,
       const bool        print)
  {
    std::vector<double> values(end + 3, -1.);

    const Square square(values);
    square.apply_parallel(begin, end, grain_size);

    for (std::size_t i = 0; i < values.size(); ++i)
      AssertThrow(values[i] == ((i >= begin && i < end) ?
                                  static_cast<double>(i) * i :
                                  -1.),
                  ExcInternalError());

    if (print)
      deallog << "[" << begin << "," << end << ") with grain size "
              << grain_size << ": OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("parallel_for_integer_01", "[parallel_ranges]")
  {
    test(0, 100000, 1, true);
    test(13, 100000, 1000, true);
    test(0, 10, 100, true);
    test(5, 5, 1, true);

    // Also call the function concurrently from within several tasks:
    Threads::TaskGroup<void> tasks;
    for (unsigned int i = 0; i < 4; ++i)
      tasks += Threads::new_task([]() { test(7, 100000, 10, false); });
    tasks.join_all();

    deallog << "OK" << std::endl;
  }
} // namespace test_parallel_for_integer_01
