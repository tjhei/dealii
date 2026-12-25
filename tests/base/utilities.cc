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

#include <deal.II/base/utilities.h>
#include <deal.II/base/vectorization.h>

#include <sstream>

#ifdef DEAL_II_WITH_ZLIB
#  include <boost/iostreams/device/file.hpp>
#  include <boost/iostreams/filter/gzip.hpp>
#  include <boost/iostreams/filtering_stream.hpp>
#endif

#include "../catch_output.h"

// test the functions of JobIdentifier::base_name
DEAL_II_OUTPUT_TEST_CASE("base_name", "[utilities]")
{
  deallog << JobIdentifier::get_dealjobid().base_name("mypath/test.cc")
          << std::endl;
  deallog << JobIdentifier::get_dealjobid().base_name("/foo.bar/mypath/test.cc")
          << std::endl;
}

namespace replace_in_string_01
{
  // test Utilities::replace_in_string

  void
  check(const std::string in,
        const std::string from,
        const std::string to,
        std::string       out)
  {
    CATCH_REQUIRE(Utilities::replace_in_string(in, from, to) == out);
  }

  CATCH_TEST_CASE("replace_in_string_01", "[utilities]")
  {
    check("how are you?", "you", "you all", "how are you all?");
    check("empty from", "", "abc", "empty from");
    check("one two three", "e", "", "on two thr");
    check("one two three", "two", "fortytwo", "one fortytwo three");
    check("how are you?", "how are ", "", "you?");
    check("string string", "string", "", " ");
    check(" same is same", " same", " same", " same is same");
    check("  ", " ", "", "");
    check("", " ", "abc", "");
    check("small SMALL", "LL", "ll", "small SMAll");
  }
} // namespace replace_in_string_01

// test functions in namespace Utilities
DEAL_II_OUTPUT_TEST_CASE("utilities_01", "[utilities]")
{
  deallog << Utilities::int_to_string(42, 4) << std::endl;
  deallog << Utilities::int_to_string(42) << std::endl;
  deallog << Utilities::needed_digits(424) << std::endl;
  deallog << Utilities::needed_digits(0) << std::endl;
  deallog << Utilities::needed_digits(1) << std::endl;
  deallog << Utilities::needed_digits(2) << std::endl;
  deallog << Utilities::needed_digits(10) << std::endl;
  deallog << Utilities::needed_digits(1000000000) << std::endl;
  deallog << Utilities::string_to_int(" 413 ") << std::endl;

  std::vector<std::string> v;
  v.push_back("1");
  v.push_back(" -12");
  v.push_back("+125 ");
  AssertThrow(Utilities::string_to_int(v).size() == 3, ExcInternalError());
  deallog << Utilities::string_to_int(v)[0] << std::endl;
  deallog << Utilities::string_to_int(v)[1] << std::endl;
  deallog << Utilities::string_to_int(v)[2] << std::endl;

  {
    const char *p = "alpha, beta, gamma ";
    AssertThrow(Utilities::split_string_list(p).size() == 3,
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p)[0] == "alpha",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p)[1] == "beta",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p)[2] == "gamma",
                ExcInternalError());
  }

  {
    const char *p = "alpha; beta; gamma ";
    AssertThrow(Utilities::split_string_list(p, ';').size() == 3,
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ';')[0] == "alpha",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ';')[1] == "beta",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ';')[2] == "gamma",
                ExcInternalError());
  }

  {
    const char *p = "alpha;; beta;; gamma ";
    AssertThrow(Utilities::split_string_list(p, ";;").size() == 3,
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ";;")[0] == "alpha",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ";;")[1] == "beta",
                ExcInternalError());
    AssertThrow(Utilities::split_string_list(p, ";;")[2] == "gamma",
                ExcInternalError());
  }

  deallog << Utilities::generate_normal_random_number(13, 44) << ' ';
  deallog << Utilities::generate_normal_random_number(13, 44) << ' ';
  deallog << Utilities::generate_normal_random_number(13, 44) << ' ';
  deallog << std::endl;
}

namespace utilities_02
{
  // test Utilities::fixed_power

  template <int dim>
  void
  test()
  {
    deallog << Utilities::fixed_power<dim>(2) << std::endl;
    deallog << Utilities::fixed_power<dim>(-2) << std::endl;
    deallog << Utilities::fixed_power<dim>(2.5) << std::endl;
    deallog << Utilities::fixed_power<dim>(-2.5) << std::endl;
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_02", "[utilities]")
  {
    test<1>();
    test<2>();
    test<3>();
    test<4>();
  }
} // namespace utilities_02

namespace utilities_02b
{
  // test Utilities::fixed_power for vectorized array

  template <typename VectorizedArrayType>
  void
  do_test(const VectorizedArrayType array)
  {
    deallog << "  test " << VectorizedArrayType::size() << " array elements"
            << std::endl;

    auto exponentiated_array = Utilities::fixed_power<3>(array);

    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      deallog << exponentiated_array[i] << ' ';
    deallog << std::endl;

    exponentiated_array = Utilities::fixed_power<-3>(array);

    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      deallog << exponentiated_array[i] << ' ';
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_02b", "[utilities]")
  {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    do_test(VectorizedArray<double, 8>(2.0));
    do_test(VectorizedArray<float, 16>(2.0));
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    do_test(VectorizedArray<double, 4>(2.0));
    do_test(VectorizedArray<float, 8>(2.0));
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    do_test(VectorizedArray<double, 2>(2.0));
    do_test(VectorizedArray<float, 4>(2.0));
#endif

    do_test(VectorizedArray<double, 1>(2.0));
    do_test(VectorizedArray<float, 1>(2.0));
  }
} // namespace utilities_02b

// test functions in namespace Utilities
DEAL_II_OUTPUT_TEST_CASE("utilities_03", "[utilities]")
{
  deallog << Utilities::string_to_double(" 413 ") << std::endl;

  std::vector<std::string> v;
  v.push_back("1.5");
  v.push_back(" -12.5");
  v.push_back("+125.5 ");
  AssertThrow(Utilities::string_to_double(v).size() == 3, ExcInternalError());
  deallog << Utilities::string_to_double(v)[0] << std::endl;
  deallog << Utilities::string_to_double(v)[1] << std::endl;
  deallog << Utilities::string_to_double(v)[2] << std::endl;
}

// Utilities::get_integer_at_position
DEAL_II_OUTPUT_TEST_CASE("utilities_05", "[utilities]")
{
  int number = 5;
  for (unsigned int i = 0; i < 7; ++i)
    {
      std::ostringstream s;
      s << "test test" << number << "test test";

      AssertThrow(Utilities::get_integer_at_position(s.str(), 9).first ==
                    number,
                  ExcInternalError());
      AssertThrow(Utilities::get_integer_at_position(s.str(), 9).second ==
                    i + 1,
                  ExcInternalError());

      deallog << i << ' '
              << Utilities::get_integer_at_position(s.str(), 9).first
              << std::endl;

      number = number * 10 + i;
    }
}

namespace utilities_06
{
  // verify that Utilities::string_to_int actually catches errors

  void
  verify(const std::string &s)
  {
    bool exception_caught = false;
    try
      {
        Utilities::string_to_int(s);
      }
    catch (...)
      {
        exception_caught = true;
      }
    Assert(exception_caught == true, ExcMessage("Function is broken!"));

    deallog << "Done correctly: " << s << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_06", "[utilities]")
  {
    verify("abc");
    verify("1.23.4");
    verify("1 23 4");
    verify("123abc");
  }
} // namespace utilities_06

namespace utilities_07
{
  // verify that Utilities::string_to_double actually catches errors

  void
  verify(const std::string &s)
  {
    bool exception_caught = false;
    try
      {
        Utilities::string_to_double(s);
      }
    catch (...)
      {
        exception_caught = true;
      }
    Assert(exception_caught == true, ExcMessage("Function is broken!"));

    deallog << "Done correctly: " << s << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_07", "[utilities]")
  {
    verify("abc");
    verify("1.23.4");
    verify("1 23 4");
    verify("123abc");
  }
} // namespace utilities_07

// Utilities::int_to_string produced wrong results with numbers larger
// than 10 digits (including padding)
DEAL_II_OUTPUT_TEST_CASE("utilities_08", "[utilities]")
{
  deallog << Utilities::int_to_string(9, 10) << std::endl;
  deallog << Utilities::int_to_string(99, 10) << std::endl;
  deallog << Utilities::int_to_string(999, 10) << std::endl;
  deallog << Utilities::int_to_string(9999, 10) << std::endl;
  deallog << Utilities::int_to_string(99999, 10) << std::endl;
  deallog << Utilities::int_to_string(999999, 10) << std::endl;
  deallog << Utilities::int_to_string(9999999, 10) << std::endl;
  deallog << Utilities::int_to_string(99999999, 10) << std::endl;
  deallog << Utilities::int_to_string(999999999, 10) << std::endl;
}

// test Utilities::split_string_list with an empty string
DEAL_II_OUTPUT_TEST_CASE("utilities_09", "[utilities]")
{
  // test an empty string -- should yield a list of zero elements with
  // any delimiter
  {
    const char *p = "";
    deallog << Utilities::split_string_list(p).size() << std::endl;
    deallog << Utilities::split_string_list(p, ' ').size() << std::endl;
  }

  // also test a string that consists only of whitespace. this should
  // yield a list of zero elements even if (maybe not very usefully)
  // the delimiter is chosen as a whitespace itself
  {
    const char *p = "  ";
    deallog << Utilities::split_string_list(p).size() << std::endl;
    deallog << Utilities::split_string_list(p, ' ').size() << std::endl;
  }
}

// test Utilities::split_string_list with a string that only contains
// the delimiter and, possibly, spaces
DEAL_II_OUTPUT_TEST_CASE("utilities_10", "[utilities]")
{
  // verify the documented behavior of eating trailing delimiters
  {
    deallog << Utilities::split_string_list(",").size() << std::endl;
    deallog << Utilities::split_string_list(" , ").size() << std::endl;
  }

  {
    deallog << Utilities::split_string_list(",,").size() << std::endl;
    deallog << Utilities::split_string_list(" , , ").size() << std::endl;
  }

  // try some more esoteric cases:
  {
    deallog << Utilities::split_string_list(" , , ", ' ').size() << std::endl;
  }

  {
    deallog << Utilities::split_string_list(" ", ' ').size() << std::endl;
    deallog << Utilities::split_string_list("   ", ' ').size() << std::endl;
  }

  Assert(Utilities::split_string_list(" ; ", ';').size() == 1,
         ExcInternalError());
  Assert(Utilities::split_string_list(" ; ", ';')[0] == "", ExcInternalError());
}

namespace utilities_12
{
  // test Utilities::fixed_power on VectorizedArray, similar to utilities_02

  template <int dim>
  void
  test()
  {
    VectorizedArray<double> v1 = make_vectorized_array(2.);
    v1                         = Utilities::fixed_power<dim>(v1);
    deallog << v1[0] << std::endl;
    v1 = -2;
    v1 = Utilities::fixed_power<dim>(v1);
    deallog << v1[0] << std::endl;
    v1 = 2.5;
    v1 = Utilities::fixed_power<dim>(v1);
    deallog << v1[0] << std::endl;
    VectorizedArray<float> v2 = make_vectorized_array<float>(-2.5);
    v2                        = Utilities::fixed_power<dim>(v2);
    deallog << (double)v2[0] << std::endl;
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_12", "[utilities]")
  {
    test<0>();
    test<1>();
    test<2>();
    test<3>();
    test<4>();
  }
} // namespace utilities_12

namespace utilities_13
{
  // test Utilities::inverse_Hilbert_space_filling_curve in 2D
  // on the following nine points with bits=4:

  //        |
  //     15 |    @---@   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |    |   |   |   |   |   |   |   |   |   |   |   |   |   |   |   |
  //        |    @   @---@   @   @   @---@   @   @   @---@   @   @   @---@   @
  //        |    |           |   |           |   |           |   |           |
  //        |    @---@   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |        |   |           |   |           |   |           |   |
  //        |    @---@   @---@---@---@   @---@   @---@   @---@---@---@   @---@
  //        |    |                           |   |                           |
  //        |    @   @---@---@   @---@---@   @   @   @---@---@   @---@---@   @
  //        |    |   |       |   |       |   |   |   |       |   |       |   |
  // Axes[1]|    @---@   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |            |           |                   |           |
  //        |    @---@   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |    |   |       |   |       |   |   |   |       |   |       |   |
  //        |    @   @---@---@   @---@---@   @---@   @---@---@   @---@---@   @
  //        |    |                                                           |
  //        |    @---@   @---@---@   @---@---@   @---@---@   @---@---@   @---@
  //        |        |   |       |   |       |   |       |   |       |   |
  //        |    @---@   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |    |           |           |           |           |           |
  //        |    @   @---@   @   @---@   @---@   @---@   @---@   @   @---@   @
  //        |    |   |   |   |   |   |       |   |       |   |   |   |   |   |
  //        |    @---@   @---@   @   @---@---@   @---@---@   @   @---@   @---@
  //        |                    |                           |
  //      3 |    5---6   9---@   @   @---@---@   @---@---@   @   @---@   @---@
  //        |    |   |   |   |   |   |       |   |       |   |   |   |   |   |
  //      2 |    4   7---8   @   @---@   @---@   @---@   @---@   @   @---@   @
  //        |    |           |           |           |           |           |
  //      1 |    3---2   @---@   @---@   @---@   @---@   @---@   @---@   @---@
  //        |        |   |       |   |       |   |       |   |       |   |
  //      0 |    0---1   @---@---@   @---@---@   @---@---@   @---@---@   @--255
  //        |
  //         -------------------------------------------------------------------
  //             0   1   2   3          ---> Axes[0]                         15

  void
  test1()
  {
    deallog << "test1:" << std::endl;
    const std::vector<Point<2>> points = {Point<2>(0, 0),
                                          Point<2>(1, 0),
                                          Point<2>(1, 1),
                                          Point<2>(0, 1),
                                          Point<2>(0, 2),
                                          Point<2>(0, 3),
                                          Point<2>(1, 3),
                                          Point<2>(1, 2),
                                          Point<2>(2, 2),
                                          Point<2>(2, 3),
                                          Point<2>(15, 15),
                                          Point<2>(15, 0)};

    const auto res = Utilities::inverse_Hilbert_space_filling_curve(points, 4);

    for (const auto &p : res)
      deallog << p[0] << ' ' << p[1] << std::endl;
  }

  // https://github.com/aditi137/Hilbert/blob/master/Hilbert/test.py
  // test int version in 3D
  void
  test2()
  {
    deallog << "test2:" << std::endl;
    std::vector<std::array<std::uint64_t, 3>> points = {{{5, 10, 20}}};

    const auto res =
      Utilities::inverse_Hilbert_space_filling_curve<3>(points, 5);

    for (const auto &p : res)
      deallog << p[0] << ' ' << p[1] << ' ' << p[2] << std::endl;
  }

  // finally, a quick test of fractional coordinates -> int conversion inside
  // inverse_Hilbert_space_filling_curve():
  template <typename Integer, typename Number>
  void
  test3()
  {
    const int bits_int = std::numeric_limits<Integer>::digits;
    const int bits_num = std::numeric_limits<Number>::digits;

    const int min_bits = std::min(bits_int, bits_num);

    const Integer max =
      (min_bits == bits_int ? std::numeric_limits<Integer>::max() :
                              ((Integer)1 << min_bits) - 1);

    // make sure conversion is within bounds:
    {
      const Number  v = 0.2;
      const Integer i = (Integer)(v * (Number)max);
      Assert(i > 0 && i < max, ExcInternalError());
    }

    {
      const Number  v = 0.7;
      const Integer i = (Integer)(v * (Number)max);
      Assert(i > 0 && i < max, ExcInternalError());
    }

    {
      const Number  v = 0.;
      const Integer i = (Integer)(v * (Number)max);
      Assert(i == 0, ExcInternalError());
    }

    {
      const Number  v = 1.;
      const Integer i = (Integer)(v * (Number)max);
      Assert(i == max, ExcInternalError());
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_13", "[utilities]")
  {
    test1();
    test2();

    test3<std::uint64_t, long double>();
  }
} // namespace utilities_13

// test Utilities::pack_integers() for indices from
// Utilities::inverse_Hilbert_space_filling_curve in 2D on the following points
// with bits=2:

//      3 |    5---6   9---10
//        |    |   |   |   |
//      2 |    4   7---8   11
//        |    |           |
//      1 |    3---2   13--12
//        |        |   |
//      0 |    0---1   14--15
//        |
//         ------------------
//             0   1   2   3
DEAL_II_OUTPUT_TEST_CASE("utilities_14", "[utilities]")
{
  const std::vector<Point<2>> points = {Point<2>(0, 0),
                                        Point<2>(1, 0),
                                        Point<2>(1, 1),
                                        Point<2>(0, 1),
                                        Point<2>(0, 2),
                                        Point<2>(0, 3),
                                        Point<2>(1, 3),
                                        Point<2>(1, 2),
                                        Point<2>(2, 2),
                                        Point<2>(2, 3),
                                        Point<2>(3, 3),
                                        Point<2>(3, 2),
                                        Point<2>(3, 1),
                                        Point<2>(2, 1),
                                        Point<2>(2, 0),
                                        Point<2>(3, 0)};

  const int  bit_depth = 2;
  const auto res =
    Utilities::inverse_Hilbert_space_filling_curve(points, bit_depth);

  for (const auto &p : res)
    deallog << p[0] << ' ' << p[1] << ' '
            << Utilities::pack_integers<2>(p, bit_depth) << std::endl;
}

// test Utilities::type_to_string()
DEAL_II_OUTPUT_TEST_CASE("utilities_15", "[utilities]")
{
  double   a = 1.0;
  int      b = 3;
  Point<2> c;

  deallog << Utilities::type_to_string(a) << std::endl
          << Utilities::type_to_string(b) << std::endl
          << Utilities::type_to_string(c) << std::endl;
}

// test Utilities::inverse_Hilbert_space_filling_curve in 1D
DEAL_II_OUTPUT_TEST_CASE("utilities_16", "[utilities]")
{
  const std::vector<Point<1>> points = {
    Point<1>(1), Point<1>(0), Point<1>(13), Point<1>(-2), Point<1>(22)};

  const int  bit_depth = 5;
  const auto res =
    Utilities::inverse_Hilbert_space_filling_curve(points, bit_depth);

  std::vector<unsigned int> index(points.size());
  for (unsigned int i = 0; i < index.size(); ++i)
    index[i] = i;

  std::sort(index.begin(),
            index.end(),
            [&](const unsigned int &a, const unsigned int &b) {
              AssertIndexRange(a, res.size());
              AssertIndexRange(b, res.size());
              return std::lexicographical_compare(res[a].begin(),
                                                  res[a].end(),
                                                  res[b].begin(),
                                                  res[b].end());
            });

  for (const auto ind : index)
    deallog << points[ind][0] << std::endl;
}

namespace utilities_17
{
  // similar to utilities_14, test
  // Utilities::inverse_Hilbert_space_filling_curve in 3D for point on the
  // planes with bits=2. the test output is made to be exactly the same as
  // utilities_14

  //      3 |    5---6   9---10
  //        |    |   |   |   |
  //      2 |    4   7---8   11
  //        |    |           |
  //      1 |    3---2   13--12
  //        |        |   |
  //      0 |    0---1   14--15
  //        |
  //         ------------------
  //             0   1   2   3

  void
  test(const unsigned int plane = 1)
  {
    Assert(plane < 3, ExcInternalError());
    const std::vector<Point<2>> points = {Point<2>(0, 0),
                                          Point<2>(1, 0),
                                          Point<2>(1, 1),
                                          Point<2>(0, 1),
                                          Point<2>(0, 2),
                                          Point<2>(0, 3),
                                          Point<2>(1, 3),
                                          Point<2>(1, 2),
                                          Point<2>(2, 2),
                                          Point<2>(2, 3),
                                          Point<2>(3, 3),
                                          Point<2>(3, 2),
                                          Point<2>(3, 1),
                                          Point<2>(2, 1),
                                          Point<2>(2, 0),
                                          Point<2>(3, 0)};

    std::vector<Point<3>> points_degenerate(points.size());
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        unsigned int eff_d = 0;
        for (unsigned int d = 0; d < 3; ++d)
          if (d != plane)
            {
              points_degenerate[i][d] = points[i][eff_d];
              ++eff_d;
            }
      }

    const int  bit_depth = 2;
    const auto res =
      Utilities::inverse_Hilbert_space_filling_curve(points_degenerate,
                                                     bit_depth);

    deallog << plane << ':' << std::endl;
    for (const auto &p : res)
      {
        AssertThrow(p[0] == 0, ExcInternalError());
        deallog << p[1] << ' ' << p[2] << ' '
                << Utilities::pack_integers<3>(p, bit_depth) << std::endl;
      }
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_17", "[utilities]")
  {
    test(0);
    test(1);
    test(2);
  }
} // namespace utilities_17

namespace utilities_18
{
  // test Utilities::inverse_Hilbert_space_filling_curve in (effectively) 1D
  // take utilities_16 input and put on a coordinate line in 3D.
  // output is made exactly the same as in utilities_16

  void
  test(unsigned int plane = 1)
  {
    Assert(plane < 3, ExcInternalError());
    const std::vector<Point<1>> points = {
      Point<1>(1), Point<1>(0), Point<1>(13), Point<1>(-2), Point<1>(22)};

    std::vector<Point<3>> points_degenerate(points.size());
    for (unsigned int i = 0; i < points.size(); ++i)
      points_degenerate[i][plane] = points[i][0];

    const int  bit_depth = 5;
    const auto res =
      Utilities::inverse_Hilbert_space_filling_curve(points_degenerate,
                                                     bit_depth);

    std::vector<unsigned int> index(points.size());
    for (unsigned int i = 0; i < index.size(); ++i)
      index[i] = i;

    std::sort(index.begin(),
              index.end(),
              [&](const unsigned int &a, const unsigned int &b) {
                AssertIndexRange(a, res.size());
                AssertIndexRange(b, res.size());
                return std::lexicographical_compare(res[a].begin(),
                                                    res[a].end(),
                                                    res[b].begin(),
                                                    res[b].end());
              });

    deallog << plane << ':' << std::endl;
    for (const auto ind : index)
      {
        AssertThrow(res[ind][0] == 0, ExcInternalError());
        AssertThrow(res[ind][1] == 0, ExcInternalError());
        deallog << points[ind][0] << std::endl;
      }
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_18", "[utilities]")
  {
    test(0);
    test(1);
    test(2);
  }
} // namespace utilities_18

namespace utilities_19
{
  // test Utilities::inverse_Hilbert_space_filling_curve with
  // effective dimension == 0

  template <int dim>
  void
  test()
  {
    deallog << "dim=" << dim << std::endl;
    const std::vector<Point<dim>> points_degenerate = {Point<dim>(),
                                                       Point<dim>(),
                                                       Point<dim>()};

    const int  bit_depth = 5;
    const auto res =
      Utilities::inverse_Hilbert_space_filling_curve(points_degenerate,
                                                     bit_depth);

    for (unsigned int i = 0; i < res.size(); ++i)
      {
        for (unsigned int d = 0; d < dim; ++d)
          deallog << ' ' << res[i][d];

        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_19", "[utilities]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace utilities_19

// test Utilities::pow
CATCH_TEST_CASE("utilities_21", "[utilities]")
{
  constexpr int a = Utilities::pow(100, 2);
  constexpr int b = Utilities::pow(200, 2);
  constexpr int c = Utilities::pow(215, 2);
  constexpr int d = Utilities::pow(216, 2);
  constexpr int e = Utilities::pow(500, 2);
  constexpr int f = Utilities::pow(600, 2);
  constexpr int g = Utilities::pow(700, 2);
  constexpr int h = Utilities::pow(800, 2);
  constexpr int i = Utilities::pow(900, 2);
  constexpr int j = Utilities::pow(215, 3);
  constexpr int k = Utilities::pow(216, 3);
  constexpr int l = Utilities::pow(1285, 3);
  CATCH_REQUIRE(a + b + c + d + e + f + g + h + i + j + k + l == 2144533077);
}

namespace utilities_trim
{
  void
  check(const std::string &input, const std::string &expected)
  {
    CATCH_REQUIRE(Utilities::trim(input) == expected);
  }

  CATCH_TEST_CASE("utilities_trim", "[utilities]")
  {
    check("\r\nHello World\r\n\r", "Hello World");
    check("", "");
    check(" ", "");
    check("    ", "");
    check("  \r\n\v\t\r\n\f  ", "");
    check("  \rmiddle\r\n   ", "middle");
    check("left\v\t\r\n   ", "left");
    check("  \n\v\f\r\nright", "right");
    check(" \t\v\f\t\r\n\r multiple  words with spaces  \v\f\n",
          "multiple  words with spaces");
  }
} // namespace utilities_trim

// test functions in namespace Utilities
DEAL_II_OUTPUT_TEST_CASE("utilities_20", "[utilities]")
{
  double number        = 1.23456789e5;
  double number_1digit = Utilities::truncate_to_n_digits(number, 1);
  double number_2digit = Utilities::truncate_to_n_digits(number, 2);
  double number_3digit = Utilities::truncate_to_n_digits(number, 3);

  deallog << std::endl;
  deallog << "number = " << std::scientific << number << std::endl;
  deallog << "number_1digit = " << std::scientific << number_1digit
          << std::endl;
  deallog << "number_2digit = " << std::scientific << number_2digit
          << std::endl;
  deallog << "number_3digit = " << std::scientific << number_3digit
          << std::endl;

  number        = 0.999999999;
  number_1digit = Utilities::truncate_to_n_digits(number, 1);
  number_2digit = Utilities::truncate_to_n_digits(number, 2);
  number_3digit = Utilities::truncate_to_n_digits(number, 3);

  deallog << std::endl;
  deallog << "number = " << std::scientific << number << std::endl;
  deallog << "number_1digit = " << std::scientific << number_1digit
          << std::endl;
  deallog << "number_2digit = " << std::scientific << number_2digit
          << std::endl;
  deallog << "number_3digit = " << std::scientific << number_3digit
          << std::endl;

  number        = 0.0;
  number_1digit = Utilities::truncate_to_n_digits(number, 1);
  number_2digit = Utilities::truncate_to_n_digits(number, 2);
  number_3digit = Utilities::truncate_to_n_digits(number, 3);

  deallog << std::endl;
  deallog << "number = " << std::scientific << number << std::endl;
  deallog << "number_1digit = " << std::scientific << number_1digit
          << std::endl;
  deallog << "number_2digit = " << std::scientific << number_2digit
          << std::endl;
  deallog << "number_3digit = " << std::scientific << number_3digit
          << std::endl;

  float number_float        = -9.87654321e-6;
  float number_1digit_float = Utilities::truncate_to_n_digits(number_float, 1);
  float number_2digit_float = Utilities::truncate_to_n_digits(number_float, 2);
  float number_3digit_float = Utilities::truncate_to_n_digits(number_float, 3);

  deallog << std::endl;
  deallog << "number = " << std::scientific << number_float << std::endl;
  deallog << "number_1digit = " << std::scientific << number_1digit_float
          << std::endl;
  deallog << "number_2digit = " << std::scientific << number_2digit_float
          << std::endl;
  deallog << "number_3digit = " << std::scientific << number_3digit_float
          << std::endl;
}


namespace test_utilities_04
{
  // test functions in namespace Utilities

  std::vector<std::string>
  split_string(const std::string &text, const char delim = '|')
  {
    std::vector<std::string> result;
    std::string              word;
    std::stringstream        stream(text);
    while (getline(stream, word, delim))
      result.push_back(word);

    return result;
  }


  void
  test_function(const std::string &original_text,
                const unsigned int width,
                const char         delimiter,
                const std::string &result)
  {
    std::vector<std::string> res_vec =
      Utilities::break_text_into_lines(original_text, width, delimiter);

    std::vector<std::string> should_be_vec = split_string(result);


    CATCH_REQUIRE(res_vec == should_be_vec);
  }


  CATCH_TEST_CASE("utilities_04", "[utilities]")
  {
    test_function("test", 80, ' ', "test");
    test_function("test it", 80, ' ', "test it");
    test_function("test it", 5, ' ', "test|it");
    test_function("test it longer", 5, ' ', "test|it|longer");
    test_function(" white  space  too long ", 14, ' ', "white  space|too long");
    test_function(" white  space ", 80, ' ', "white  space");

    test_function("new\nline", 80, ' ', "new|line");
    test_function("new\n\nline\n", 80, ' ', "new||line|");
    test_function("combining whitespace\nand new line",
                  10,
                  ' ',
                  "combining|whitespace|and new|line");

    // Longer words with newlines are tricky:
    test_function("a \nverylongword\nb c", 10, ' ', "a|verylongword|b c");
    test_function("verylongword a\nb c", 10, ' ', "verylongword|a|b c");
  }
} // namespace test_utilities_04


// This tests the implementation of Utilities::to_string for different types.
// Note that the floating point number output might be depend on the system.

CATCH_TEST_CASE("utilities_11", "[utilities]")
{
  const auto i = static_cast<unsigned long long int>(std::pow(2, 33));
  CATCH_REQUIRE(Utilities::to_string(i) == "8589934592");
  CATCH_REQUIRE(Utilities::to_string(i, 11) == "08589934592");

  const auto j = static_cast<unsigned long long int>(std::pow(2, 31));
  CATCH_REQUIRE(Utilities::to_string(j) == "2147483648");

  const int k = static_cast<int>(-std::pow(2, 30));
  CATCH_REQUIRE(Utilities::to_string(k) == "-1073741824");
  CATCH_REQUIRE(Utilities::to_string(k, 12) == "-01073741824");

  const auto l = static_cast<long long int>(-std::pow(2, 35));
  CATCH_REQUIRE(Utilities::to_string(l) == "-34359738368");
  CATCH_REQUIRE(Utilities::to_string(l, 13) == "-034359738368");

  float f(-3.14159265358979323846264338327950288419716939937510);
  CATCH_REQUIRE(Utilities::to_string(f) == "-3.14159274");
  CATCH_REQUIRE(Utilities::to_string(f, 13) == "-003.14159274");

  double d(-3.14159265358979323846264338327950288419716939937510);
  CATCH_REQUIRE(Utilities::to_string(d) == "-3.1415926535897931");
  CATCH_REQUIRE(Utilities::to_string(d, 20) == "-03.1415926535897931");

  long double ld(-3.14159265358979323846264338327950288419716939937510L);
  CATCH_REQUIRE(Utilities::to_string(ld) == "-3.14159265358979323851");
  CATCH_REQUIRE(Utilities::to_string(ld, 24) == "-03.14159265358979323851");

  double ed(-3.1415926535e-115);
  CATCH_REQUIRE(Utilities::to_string(ed) == "-3.1415926534999999e-115");
  CATCH_REQUIRE(Utilities::to_string(ed, 28) == "-00003.1415926534999999e-115");
}


#ifdef DEAL_II_WITH_ZLIB
// test Utilities::compress/decompress on a string

CATCH_TEST_CASE("utilities_compress_decompress_01", "[utilities]")
{
  std::string input        = "deal.II Rocks!";
  auto        compressed   = Utilities::compress(input);
  auto        decompressed = Utilities::decompress(compressed);
  CATCH_REQUIRE(decompressed == input);
}
#endif


#ifdef DEAL_II_WITH_ZLIB
namespace test_boost_iostreams_01
{
  // test that we can use BOOST iostreams

  void
  test()
  {
    // create a stream where we read from gzipped data
    boost::iostreams::filtering_istream in;
    in.push(boost::iostreams::basic_gzip_decompressor<>());
    in.push(
      boost::iostreams::file_source(SOURCE_DIR "/boost_iostreams_01.data.gz"));
    AssertThrow(in, ExcIO());

    // read the two numbers that are in this file
    int    i;
    double d;
    in >> i >> d;

    deallog << i << ' ' << d << std::endl;

    // make sure that we got here just fine but that there is nothing else
    AssertThrow(in, ExcIO());
    in >> i;
    AssertThrow(!in, ExcIO());
  }

  DEAL_II_OUTPUT_TEST_CASE("boost_iostreams_01", "[utilities]")
  {
    test();
  }
} // namespace test_boost_iostreams_01
#endif


namespace test_generate_normal_random_number_01
{
  // test Utilities::generate_random_normal_number. this function is
  // supposed to be thread-safe, so check that a standard measure of
  // normality holds for the numbers produced on different threads

  std::pair<double, double>
  test()
  {
    const double mu    = 13;
    const double sigma = 3;

    unsigned int N          = 1000000;
    double       sum        = 0;
    double       sum_square = 0;
    for (unsigned int i = 0; i < N; ++i)
      {
        const double x = Utilities::generate_normal_random_number(mu, sigma);

        sum += x;
        sum_square += x * x;
      }

    const double mean   = sum / N;
    const double stddev = std::sqrt(sum_square / N - sum / N * sum / N);

    return std::make_pair(mean, stddev);
  }

  DEAL_II_OUTPUT_TEST_CASE("generate_normal_random_number_01", "[utilities]")
  {
    // create 4 threads, run the test function on them
    std::vector<std::future<std::pair<double, double>>> tg;
    tg.push_back(std::async(&test));
    tg.push_back(std::async(&test));
    tg.push_back(std::async(&test));
    tg.push_back(std::async(&test));

    // the random number generator is thread-local, so we should get the
    // same result every time
    auto t0_result = tg[0].get();
    deallog << t0_result.first << ' ' << t0_result.second << std::endl;
    AssertThrow(tg[1].get() == t0_result, ExcInternalError());
    AssertThrow(tg[2].get() == t0_result, ExcInternalError());
    AssertThrow(tg[3].get() == t0_result, ExcInternalError());
  }
} // namespace test_generate_normal_random_number_01
