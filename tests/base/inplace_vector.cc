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

#include <deal.II/base/std_cxx26/inplace_vector.h>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>

#include <numeric>
#include <vector>

#include "../catch_output.h"
#include "inplace_vector_common.h"

namespace
{
  void
  reset_counters()
  {
    A::n_ctors() = 0;
    A::n_dtors() = 0;
    A::logging() = true;
  }
} // namespace


namespace test_inplace_vector_01
{
  // Test std_cxx26::inplace_vector's constructors.

  template <typename T>
  void
  test_ctors()
  {
    deallog << "default ctor" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "count default ctor" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec(2);
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "count copy ctor" << std::endl;
    {
      T a{};
      if constexpr (std::is_same_v<T, int>)
        a = 42;
      if constexpr (std::is_same_v<T, std::vector<int>>)
        a = {3, 5};
      std_cxx26::inplace_vector<T, 16> vec(2, a);
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "iterator range, copy, and move ctor" << std::endl;
    {
      std::array<T, 2> as{};
      if constexpr (std::is_same_v<T, int>)
        std::iota(as.begin(), as.end(), -11);
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          as[0] = {1, 1, 2};
          as[1] = {3, 5};
        }
      std_cxx26::inplace_vector<T, 16> vec1(as.begin(), as.end());
      print(vec1);
      deallog << std::endl;
      deallog << "copy ctor" << std::endl;
      std_cxx26::inplace_vector<T, 16> vec2(vec1);
      print(vec2);
      deallog << std::endl;
      deallog << "and move ctor" << std::endl;
      std_cxx26::inplace_vector<T, 16> vec3(std::move(vec1));
      deallog << "moved-from:" << std::endl;
      print(vec1);
      deallog << std::endl;
      deallog << "moved-to:" << std::endl;
      print(vec3);
      deallog << std::endl;
    }
    print_counts<T>();

    deallog << "initializer_list ctor" << std::endl;
    {
      std::array<T, 2> as{};
      if constexpr (std::is_same_v<T, int>)
        std::iota(as.begin(), as.end(), -11);
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          as[0] = {1, 1, 2};
          as[1] = {3, 5};
        }
      std_cxx26::inplace_vector<T, 16> vec(
        std::initializer_list<T>{as[0], as[1]});
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_01", "[inplace_vector]")
  {
    reset_counters();


    deallog.push("ctors");
    deallog << std::endl;
    deallog.push("A");
    test_ctors<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_ctors<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_ctors<std::vector<int>>();
    deallog.pop();

    deallog.pop();
  }
} // namespace test_inplace_vector_01


namespace test_inplace_vector_02
{
  // Test std_cxx26::inplace_vector's assignment functions. Similar to
  // inplace_vector_01 (same utilities)

  template <typename T>
  void
  test_assignments()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    deallog << "copy assignment" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec1, vec2(2);
      vec2[0] = as[0];
      vec2[1] = as[1];
      vec1    = vec2;

      print(vec1);
      deallog << std::endl;
      print(vec2);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "move assignment" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec1, vec2(2);
      vec2[0] = as[0];
      vec2[1] = as[1];
      vec1    = std::move(vec2);

      print(vec1);
      deallog << std::endl;
      print(vec2);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "initializer list assignment" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec = {as[0], as[1], as[2]};
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "range assignment" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "count assignment" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(8, as[0]);
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "initializer list assignment 2" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign({as[0], as[1], as[2]});
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_02", "[inplace_vector]")
  {
    reset_counters();


    deallog.push("assignments");
    deallog << std::endl;
    deallog.push("A");
    test_assignments<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_assignments<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_assignments<std::vector<int>>();
    deallog.pop();

    deallog.pop();
  }
} // namespace test_inplace_vector_02


namespace test_inplace_vector_03
{
  // Test inplace_vector serialization

  template <typename T>
  void
  test_serialization()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    // test operator<< and operator>>
    {
      std_cxx26::inplace_vector<T, 32> vec, vec2;
      vec.assign(as.begin(), as.end());
      std::ostringstream              out;
      boost::archive::binary_oarchive oarchive(out);
      oarchive << vec;
      const auto serialization = out.str();
      deallog << "size = " << serialization.size() << std::endl;

      std::istringstream              in(serialization);
      boost::archive::binary_iarchive iarchive(in);
      iarchive >> vec2;

      AssertThrow(vec == vec2, ExcInternalError());
      print(vec2);
      deallog << std::endl;
    }

    // test operator&
    {
      std_cxx26::inplace_vector<T, 32> vec, vec2;
      vec.assign(as.begin(), as.end());
      std::ostringstream              out;
      boost::archive::binary_oarchive oarchive(out);
      oarchive & vec;
      const auto serialization = out.str();
      deallog << "size = " << serialization.size() << std::endl;

      std::istringstream              in(serialization);
      boost::archive::binary_iarchive iarchive(in);
      iarchive & vec2;

      AssertThrow(vec == vec2, ExcInternalError());
      print(vec2);
      deallog << std::endl;
    }

    // test save() and load()
    {
      std_cxx26::inplace_vector<T, 32> vec, vec2;
      vec.assign(as.begin(), as.end());
      std::ostringstream              out;
      boost::archive::binary_oarchive oarchive(out);
      boost::serialization::save(oarchive, vec, 42);
      const auto serialization = out.str();
      deallog << "size = " << serialization.size() << std::endl;

      std::istringstream              in(serialization);
      boost::archive::binary_iarchive iarchive(in);
      boost::serialization::load(iarchive, vec2, 42);

      AssertThrow(vec == vec2, ExcInternalError());
      print(vec2);
      deallog << std::endl;
    }

    // test serialize()
    {
      std_cxx26::inplace_vector<T, 32> vec, vec2;
      vec.assign(as.begin(), as.end());
      std::ostringstream              out;
      boost::archive::binary_oarchive oarchive(out);
      boost::serialization::serialize(oarchive, vec, 42);
      const auto serialization = out.str();
      deallog << "size = " << serialization.size() << std::endl;

      std::istringstream              in(serialization);
      boost::archive::binary_iarchive iarchive(in);
      boost::serialization::serialize(iarchive, vec2, 42);

      AssertThrow(vec == vec2, ExcInternalError());
      print(vec2);
      deallog << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_03", "[inplace_vector]")
  {
    reset_counters();


    deallog.push("serialization");
    deallog << std::endl;
    deallog.push("A");
    test_serialization<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_serialization<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_serialization<std::vector<int>>();
    deallog.pop();

    deallog.pop();
  }
} // namespace test_inplace_vector_03


namespace test_inplace_vector_04
{
  // Test std_cxx26::inplace_vector's emplace_back(), push_back(), and
  // pop_back() functions. We can't use try_emplace_back etc. since those return
  // std::optional<T&>, which was not supported before C++26.

  template <typename T>
  void
  test_emplace_pop_push()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    deallog << "emplace_back" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      auto copy_as = as;
      vec.emplace_back(as[0]);
      vec.emplace_back(std::move(copy_as[1]));
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          vec.emplace_back(5u, 42);
          AssertThrow(copy_as[0].size() == 3, ExcInternalError());
          AssertThrow(copy_as[1].size() == 0, ExcInternalError());
        }
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "push_back" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      auto copy_as = as;
      vec.push_back(copy_as[0]);
      vec.push_back(std::move(copy_as[1]));
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          AssertThrow(copy_as[0].size() == 3, ExcInternalError());
          AssertThrow(copy_as[1].size() == 0, ExcInternalError());
        }
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "pop_back" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      vec.pop_back();
      AssertThrow(vec.size() == 2, ExcInternalError());
      print(vec);
      deallog << std::endl;
      vec.pop_back();
      print(vec);
      AssertThrow(vec.size() == 1, ExcInternalError());
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;


    deallog << "unchecked_emplace_back" << std::endl;
    {
      std_cxx26::inplace_vector<T, 16> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      auto copy_as = as;
      vec.unchecked_emplace_back(copy_as[0]);
      vec.unchecked_emplace_back(std::move(copy_as[1]));
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          vec.unchecked_emplace_back(5u, 42);
          AssertThrow(copy_as[0].size() == 3, ExcInternalError());
          AssertThrow(copy_as[1].size() == 0, ExcInternalError());
        }
      print(vec);
      deallog << std::endl;
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "unchecked_push_back (move)" << std::endl;
    {
      std_cxx26::inplace_vector<T, 6> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      auto copy_as = as;

      for (std::size_t i = 0; i < 3; ++i)
        {
          auto &back =
            vec.unchecked_push_back(std::move(copy_as[i % copy_as.size()]));
          if constexpr (std::is_same_v<T, std::vector<int>>)
            AssertThrow(copy_as[i % copy_as.size()].size() == 0,
                        ExcInternalError());
          AssertThrow(&back == &vec.back(), ExcInternalError());
          print(vec);
          deallog << std::endl;
        }
    }
    print_counts<T>();
    deallog << std::endl;

    deallog << "unchecked_push_back (copy)" << std::endl;
    {
      std_cxx26::inplace_vector<T, 6> vec;
      vec.assign(as.begin(), as.end());
      print(vec);
      deallog << std::endl;
      auto copy_as = as;

      for (std::size_t i = 0; i < 3; ++i)
        {
          auto &back = vec.unchecked_push_back(copy_as[i % copy_as.size()]);
          AssertThrow(&back == &vec.back(), ExcInternalError());
          print(vec);
          deallog << std::endl;
        }
    }
    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_04", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_emplace_pop_push<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_emplace_pop_push<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_emplace_pop_push<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_04


namespace test_inplace_vector_05
{
  // Test std_cxx26::inplace_vector's iterator (begin(), end(), etc.) interface.

  template <typename T>
  void
  test_iterators()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    std_cxx26::inplace_vector<T, 16> vec;
    const auto                      &cvec = vec;
    vec.assign(as.begin(), as.end());
    print(vec);
    deallog << std::endl;
    AssertThrow(vec.begin() + vec.size() == vec.end(), ExcInternalError());
    AssertThrow(cvec.begin() + cvec.size() == cvec.end(), ExcInternalError());
    AssertThrow(vec.cbegin() + vec.size() == vec.cend(), ExcInternalError());
    AssertThrow(vec.rbegin() + vec.size() == vec.rend(), ExcInternalError());
    AssertThrow(cvec.rbegin() + vec.size() == cvec.rend(), ExcInternalError());
    AssertThrow(vec.crbegin() + vec.size() == vec.crend(), ExcInternalError());

    std::size_t i = 0;
    for (auto it = vec.begin(); it != vec.end(); ++it)
      {
        AssertThrow(*it == as[i], ExcInternalError());
        AssertThrow(std::addressof(*it) == std::addressof(vec[i]),
                    ExcInternalError());
        ++i;
      }

    i = 0;
    for (auto it = cvec.begin(); it != cvec.end(); ++it)
      {
        AssertThrow(*it == as[i], ExcInternalError());
        AssertThrow(std::addressof(*it) == std::addressof(cvec[i]),
                    ExcInternalError());
        ++i;
      }

    i = vec.size() - 1;
    for (auto it = vec.rbegin(); it != vec.rend(); ++it)
      {
        AssertThrow(*it == as[i], ExcInternalError());
        AssertThrow(std::addressof(*it) == std::addressof(vec[i]),
                    ExcInternalError());
        --i;
      }

    i = vec.size() - 1;
    for (auto it = cvec.rbegin(); it != cvec.rend(); ++it)
      {
        AssertThrow(*it == as[i], ExcInternalError());
        AssertThrow(std::addressof(*it) == std::addressof(cvec[i]),
                    ExcInternalError());
        --i;
      }

    i = vec.size() - 1;
    for (auto it = vec.crbegin(); it != vec.crend(); ++it)
      {
        AssertThrow(*it == as[i], ExcInternalError());
        AssertThrow(std::addressof(*it) == std::addressof(cvec[i]),
                    ExcInternalError());
        --i;
      }

    if constexpr (!std::is_same_v<T, A>)
      {
        std::sort(vec.begin(), vec.end());
        print(vec);
        deallog << std::endl;

        std::sort(vec.rbegin(), vec.rend());
        print(vec);
        deallog << std::endl;
      }

    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_05", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_iterators<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_iterators<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_iterators<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_05


namespace test_inplace_vector_06
{
  // Test std_cxx26::inplace_vector's capacity (empty(), size(), max_size(),
  // etc.) functions.

  template <typename T>
  void
  test_capacity()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    std_cxx26::inplace_vector<T, 4> vec;

    auto print_sizes = [&]() {
      deallog << "empty    = " << vec.empty() << std::endl;
      deallog << "size     = " << vec.size() << std::endl;
      deallog << "max_size = " << vec.max_size() << std::endl;
      deallog << "capacity = " << vec.capacity() << std::endl;
    };

    print_sizes();
    print(vec);
    deallog << std::endl;

    vec.resize(2);
    print_sizes();
    print(vec);
    deallog << std::endl;

    vec.resize(3, as[0]);
    print_sizes();
    print(vec);
    deallog << std::endl;

    // test no-op functions
    const auto vec2 = vec;
    vec2.shrink_to_fit();
    AssertThrow(vec2 == vec, ExcInternalError());
    vec2.reserve(4);
    AssertThrow(vec2 == vec, ExcInternalError());

    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_06", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_capacity<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_capacity<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_capacity<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_06


namespace test_inplace_vector_07
{
  // Test std_cxx26::inplace_vector's access operators (operator[], at(),
  // front(), etc.)

  template <typename T>
  void
  test_access()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    std_cxx26::inplace_vector<T, 4> vec(as.begin(), as.end());
    const auto                     &cvec = vec;

    for (std::size_t i = 0; i < as.size(); ++i)
      {
        deallog << "vec[" << i << "] = " << vec[i] << std::endl;
        AssertThrow(std::addressof(vec[i]) == std::addressof(vec.at(i)),
                    ExcInternalError());
      }
    AssertThrow(std::addressof(vec[0]) == std::addressof(vec.front()),
                ExcInternalError());
    AssertThrow(std::addressof(vec[2]) == std::addressof(vec.back()),
                ExcInternalError());
    AssertThrow(std::addressof(vec[0]) == vec.data(), ExcInternalError());

    try
      {
        vec.at(42);
      }
    catch (const std::out_of_range &)
      {
        deallog << "caught correct exception" << std::endl;
      }

    deallog << "const versions:" << std::endl;
    for (std::size_t i = 0; i < as.size(); ++i)
      {
        deallog << "vec[" << i << "] = " << cvec[i] << std::endl;
        AssertThrow(std::addressof(cvec[i]) == std::addressof(cvec.at(i)),
                    ExcInternalError());
      }
    AssertThrow(std::addressof(cvec[0]) == std::addressof(cvec.front()),
                ExcInternalError());
    AssertThrow(std::addressof(cvec[2]) == std::addressof(cvec.back()),
                ExcInternalError());
    AssertThrow(std::addressof(cvec[0]) == cvec.data(), ExcInternalError());

    try
      {
        cvec.at(42);
      }
    catch (const std::out_of_range &)
      {
        deallog << "caught correct exception" << std::endl;
      }

    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_07", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_access<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_access<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_access<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_07


namespace test_inplace_vector_08
{
  // Test std_cxx26::inplace_vector's insertion functions (emplace(), insert(),
  // erase(), clear(), and swap())

  template <typename T>
  void
  test_access()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    // emplace
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.emplace(vec.cbegin() + 1);
      print(vec);
      deallog << std::endl;
      vec.emplace(vec.cbegin() + 1, as[2]);
      print(vec);
      deallog << std::endl;
      if constexpr (std::is_same_v<T, std::vector<int>>)
        {
          vec.emplace(vec.cbegin() + 1, 5u, 42);
          print(vec);
          deallog << std::endl;
        }
    }

    // insert value, insert move, and insert count and value
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.insert(vec.cbegin() + 1, as[0]);
      print(vec);
      deallog << std::endl;

      auto copy = as[1];
      vec.insert(vec.cbegin() + 1, std::move(copy));
      if constexpr (std::is_same_v<T, std::vector<int>>)
        AssertThrow(copy.empty(), ExcInternalError());
      print(vec);
      deallog << std::endl;

      auto copy2 = as[2];
      vec.insert(vec.cend(), 3, copy2);
      if constexpr (std::is_same_v<T, std::vector<int>>)
        AssertThrow(copy2 == as[2], ExcInternalError());
      print(vec);
      deallog << std::endl;
    }

    // insert range
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.insert(vec.cbegin() + 1, as.rbegin(), as.rend());
      print(vec);
      deallog << std::endl;
    }

    // insert initializer list
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.insert(vec.cbegin() + 1, {as[0], as[2], as[1]});
      print(vec);
      deallog << std::endl;
    }

    // erase position
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.erase(vec.cend() - 1);
      vec.erase(vec.cbegin());
      print(vec);
      deallog << std::endl;
    }

    // erase iterator range
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.erase(vec.begin() + 1, vec.end());
      print(vec);
      deallog << std::endl;
    }

    // clear
    {
      std_cxx26::inplace_vector<T, 8> vec(as.begin(), as.end());

      vec.clear();
      print(vec);
      deallog << std::endl;
    }

    // swap
    {
      std_cxx26::inplace_vector<T, 8> vec1(as.begin(), as.end()), vec2(5);
      vec1.insert(vec1.end(), as.begin(), as.end());

      vec1.swap(vec2);
      print(vec1);
      deallog << std::endl;

      using std::swap;
      swap(vec1, vec2);
      print(vec1);
      deallog << std::endl;
    }

    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_08", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_access<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_access<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_access<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_08


namespace test_inplace_vector_09
{
  // Test inplace_vector's other free functions (erase() and erase_if())

  template <typename T>
  void
  test_erase()
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    // erase()
    {
      std_cxx26::inplace_vector<T, 16> vec(as.begin(), as.end());
      for (unsigned int i = 0; i < 3; ++i)
        vec.insert(vec.end(), as.begin(), as.end());

      std_cxx26::erase(vec, as[1]);
      print(vec);
      deallog << std::endl;
    }

    // erase_if()
    {
      std_cxx26::inplace_vector<T, 16> vec(as.begin(), as.end());
      for (unsigned int i = 0; i < 3; ++i)
        vec.insert(vec.end(), as.begin(), as.end());

      std_cxx26::erase_if(vec, [&](const auto &a) {
        return a == as[0] || a == as[2];
      });
      print(vec);
      deallog << std::endl;
    }

    print_counts<T>();
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_09", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_erase<A>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_erase<int>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_erase<std::vector<int>>();
    deallog.pop();
  }
} // namespace test_inplace_vector_09


#ifdef DEAL_II_HAVE_CXX20
namespace test_inplace_vector_10
{
  // Test inplace_vector's type traits

  template <typename T, std::size_t N>
  void
  test_type_traits()
  {
    deallog << "is_trivially_copy_constructible_v<T> = "
            << std::is_trivially_copy_constructible_v<T> << std::endl;
    deallog << "is_trivially_copy_constructible_v<inplace_vector<T, " << N
            << ">> = "
            << std::is_trivially_copy_constructible_v<
                 std_cxx26::inplace_vector<T, N>> << std::endl;

    deallog << "is_trivially_move_constructible_v<T> = "
            << std::is_trivially_move_constructible_v<T> << std::endl;
    deallog << "is_trivially_move_constructible_v<inplace_vector<T, " << N
            << ">> = "
            << std::is_trivially_move_constructible_v<
                 std_cxx26::inplace_vector<T, N>> << std::endl;

    deallog << "is_trivially_copy_assignable_v<T> = "
            << std::is_trivially_copy_assignable_v<T> << std::endl;
    deallog << "is_trivially_copy_assignable_v<inplace_vector<T, " << N
            << ">> = "
            << std::is_trivially_copy_assignable_v<
                 std_cxx26::inplace_vector<T, N>> << std::endl;

    deallog << "is_trivially_move_assignable_v<T> = "
            << std::is_trivially_move_assignable_v<T> << std::endl;
    deallog << "is_trivially_move_assignable_v<inplace_vector<T, " << N
            << ">> = "
            << std::is_trivially_move_assignable_v<
                 std_cxx26::inplace_vector<T, N>> << std::endl;

    deallog << "is_trivially_destructible_v<T> = "
            << std::is_trivially_destructible_v<T> << std::endl;
    deallog << "is_trivially_destructible_v<inplace_vector<T, " << N << ">> = "
            << std::is_trivially_destructible_v<
                 std_cxx26::inplace_vector<T, N>> << std::endl;

    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_10", "[inplace_vector]")
  {
    reset_counters();


    deallog << std::endl;
    deallog.push("A");
    test_type_traits<A, 1>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_type_traits<int, 1>();
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_type_traits<std::vector<int>, 1>();
    deallog.pop();
  }
} // namespace test_inplace_vector_10
#endif


namespace test_inplace_vector_11
{
  // Test inplace_vector's comparison operators.

  template <typename T>
  void
  test_compare(const bool different_sizes)
  {
    std::array<T, 3> as{};
    if constexpr (std::is_same_v<T, int>)
      std::iota(as.begin(), as.end(), -11);
    if constexpr (std::is_same_v<T, std::vector<int>>)
      {
        as[0] = {1, 1, 2};
        as[1] = {42};
        as[2] = {3, 5};
      }

    std_cxx26::inplace_vector<T, 16> vec(as.begin(), as.end()), vec2, vec3;
    for (unsigned int i = 0; i < 3; ++i)
      vec.insert(vec.end(), as.begin(), as.end());
    vec2 = vec;
    vec3 = vec;
    if (different_sizes)
      {
        vec2.resize(vec2.size() - 4);
        vec3.push_back(as[0]);
      }

    std::sort(vec2.begin(), vec2.end());
    std::sort(vec3.rbegin(), vec3.rend());

    print(vec);
    deallog << std::endl;
    print(vec2);
    deallog << std::endl;
    print(vec3);
    deallog << std::endl;

    deallog << "vec == vec  = " << (vec == vec) << std::endl;
    deallog << "vec != vec  = " << (vec != vec) << std::endl;
    deallog << "vec < vec   = " << (vec < vec) << std::endl;
    deallog << "vec > vec   = " << (vec > vec) << std::endl;
    deallog << "vec <= vec  = " << (vec <= vec) << std::endl;
    deallog << "vec >= vec  = " << (vec >= vec) << std::endl;

    deallog << "vec == vec2 = " << (vec == vec2) << std::endl;
    deallog << "vec != vec2 = " << (vec != vec2) << std::endl;
    deallog << "vec < vec2  = " << (vec < vec2) << std::endl;
    deallog << "vec > vec2  = " << (vec > vec2) << std::endl;
    deallog << "vec <= vec2 = " << (vec <= vec2) << std::endl;
    deallog << "vec >= vec2 = " << (vec >= vec2) << std::endl;

    deallog << "vec == vec3 = " << (vec == vec3) << std::endl;
    deallog << "vec != vec3 = " << (vec != vec3) << std::endl;
    deallog << "vec < vec3  = " << (vec < vec3) << std::endl;
    deallog << "vec > vec3  = " << (vec > vec3) << std::endl;
    deallog << "vec <= vec3 = " << (vec <= vec3) << std::endl;
    deallog << "vec >= vec3 = " << (vec >= vec3) << std::endl;

    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("inplace_vector_11", "[inplace_vector]")
  {
    reset_counters();


    A::logging() = false;
    deallog << std::endl;
    deallog.push("A");
    test_compare<A>(false);
    test_compare<A>(true);
    deallog.pop();

    deallog << std::endl;
    deallog.push("int");
    test_compare<int>(false);
    test_compare<int>(true);
    deallog.pop();

    deallog << std::endl;
    deallog.push("vector<int>");
    test_compare<std::vector<int>>(false);
    test_compare<std::vector<int>>(true);
    deallog.pop();
  }
} // namespace test_inplace_vector_11
