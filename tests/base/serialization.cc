// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2017 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <boost/serialization/utility.hpp>

#include <array>
#include <cstring>
#include <tuple>

#include "../catch_output.h"

namespace utilities_encode64_decode64_01
{
  // test Utilities::encode_base64/decode_base64 on a few strings

  void
  test(const std::string &input)
  {
    deallog << "Encoding: " << input << std::endl;
    auto encoded = Utilities::encode_base64({input.begin(), input.end()});
    deallog << "Encoded: " << std::string(encoded.begin(), encoded.end())
            << std::endl;
    deallog << "Decoded: " << Utilities::decode_base64(encoded) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_encode64_decode64_01", "[serialization]")
  {
    test("Hello");
    test("deal.II rocks!");
    test("1234");
  }
} // namespace utilities_encode64_decode64_01

namespace utilities_pack_unpack_01
{
  // test Utilities::pack/unpack on some types.

  template <int dim>
  void
  test(const unsigned int &size)
  {
    std::vector<Point<dim>> points(size);

    for (auto &p : points)
      p = random_point<dim>();

    auto buffer = Utilities::pack(points);

    auto unpacked = Utilities::unpack<std::vector<Point<dim>>>(buffer);

    CATCH_REQUIRE(unpacked.size() == points.size());
    for (unsigned int i = 0; i < points.size(); ++i)
      CATCH_REQUIRE(points[i].distance(unpacked[i]) <= 1e-12);
  }

  CATCH_TEST_CASE("utilities_pack_unpack_01", "[serialization]")
  {
    test<1>(10);
    test<2>(10);
    test<3>(10);
  }
} // namespace utilities_pack_unpack_01

namespace utilities_pack_unpack_02
{
  // test Utilities::pack/unpack on some types.

  template <int dim>
  void
  test(const unsigned int &size)
  {
    std::vector<Point<dim>> points(size);
    auto                    a_pair = std::make_pair(1, 3.14);

    for (auto &p : points)
      p = random_point<dim>();

    auto a_tuple = std::make_tuple(a_pair, points);

    auto buffer = Utilities::pack(a_tuple);

    auto tuple_unpacked = Utilities::unpack<decltype(a_tuple)>(buffer);

    auto pair_unpacked   = std::get<0>(tuple_unpacked);
    auto points_unpacked = std::get<1>(tuple_unpacked);

    CATCH_REQUIRE(pair_unpacked == a_pair);
    CATCH_REQUIRE(points_unpacked.size() == points.size());
    for (unsigned int i = 0; i < points.size(); ++i)
      CATCH_REQUIRE(points[i].distance(points_unpacked[i]) <= 1e-12);
  }

  CATCH_TEST_CASE("utilities_pack_unpack_02", "[serialization]")
  {
    test<1>(10);
    test<2>(10);
    test<3>(10);
  }
} // namespace utilities_pack_unpack_02

namespace utilities_pack_unpack_03
{
  // test Utilities::pack/unpack on some types. this test checks that
  // for trivially-copyable (small) types, packing is just a memcpy
  // operation

  struct X
  {
    int    i;
    int    k;
    double d;

    bool
    operator!=(const X &x) const
    {
      return i != x.i || k != x.k || d != x.d;
    }

    template <class Archive>
    void
    serialize(Archive &ar, const unsigned int)
    {
      ar & i & k & d;
    }
  };

  template <typename T>
  void
  check(const T &object)
  {
    const std::vector<char> buffer = Utilities::pack(object);
    if (buffer.size() != sizeof(object))
      deallog << buffer.size() << " should be " << sizeof(object) << '!'
              << std::endl;
    else
      deallog << "same size!" << std::endl;

    if (std::memcmp(buffer.data(), &object, buffer.size()) != 0)
      deallog << "std::memcmp failed!" << std::endl;
    else
      deallog << "std::memcmp passed!" << std::endl;

    if (Utilities::unpack<T>(buffer) != object)
      deallog << "Comparing the objects failed!" << std::endl;
    else
      deallog << "Comparing the objects passed!" << std::endl;

    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_pack_unpack_03", "[serialization]")
  {
    deallog << "std::array:" << std::endl;
    check(std::array<int, 3>{{1, 2, 3}});
    deallog << "struct X:" << std::endl;
    check(X{1, 2, numbers::PI});
    deallog << "double:" << std::endl;
    check(1.);
  }
} // namespace utilities_pack_unpack_03

namespace utilities_pack_unpack_04
{
  // test Utilities::pack/unpack on some types. specifically, make sure
  // that it works on arrays of primitive types

  template <typename T, int N>
  void
  check(const T (&object)[N])
  {
    const std::vector<char> buffer = Utilities::pack(object);
    T                       unpacked[N];
    Utilities::unpack(buffer, unpacked);

    const bool equal_sizes = (buffer.size() == sizeof(T) * N);
    deallog << "Buffer size check: " << (equal_sizes ? "OK" : "Failed")
            << std::endl;
    if (equal_sizes)
      deallog << "memcmp check: "
              << (std::memcmp(buffer.data(), &object, buffer.size()) == 0 ?
                    "OK" :
                    "Failed")
              << std::endl;

    bool equal = true;
    for (unsigned int i = 0; i < N; ++i)
      if (unpacked[i] != object[i])
        {
          equal = false;
          break;
        }
    deallog << "direct cmp: " << (equal ? "OK" : "Failed") << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_pack_unpack_04", "[serialization]")
  {
    // try a small array that is packed by just using memcpy
    double x[3] = {1, 2, 3};
    check(x);

    // now try a much larger array that will actually be serialized
    // using BOOST
    const unsigned int N = 10000;
    double             y[N];
    for (unsigned int i = 0; i < N; ++i)
      y[i] = i;
    check(y);

    deallog << "OK!" << std::endl;
  }
} // namespace utilities_pack_unpack_04

namespace utilities_pack_unpack_05
{
  // test Utilities::pack/unpack on a consecutively built buffer of
  // different types, here an array of doubles and a dealii::Point object.
  // (based upon "utilities_pack_unpack_04")

  template <int N, int dim>
  void
  check(const double (&array)[N], const Point<dim>(&point))
  {
    std::vector<char> buffer;

    // PACK BUFFER
    // add first object to buffer and store buffer size for later separation
    const std::size_t buffer_separator = Utilities::pack(array, buffer);
    // add second object to buffer
    Utilities::pack(point, buffer);

    // UNPACK BUFFER
    double unpacked_array[N];
    Utilities::unpack(buffer.cbegin(),
                      buffer.cbegin() + buffer_separator,
                      unpacked_array);
    Point<dim> unpacked_point =
      Utilities::unpack<Point<dim>>(buffer.cbegin() + buffer_separator,
                                    buffer.cend());

    // TEST RESULTS
    bool equal_array = true;
    for (unsigned int i = 0; i < N; ++i)
      if (array[i] != unpacked_array[i])
        {
          equal_array = false;
          break;
        }
    deallog << "compare array: " << (equal_array ? "OK" : "Failed")
            << std::endl;

    deallog << "compare point: "
            << (point.distance(unpacked_point) < 1e-12 ? "OK" : "Failed")
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("utilities_pack_unpack_05", "[serialization]")
  {
    // try small arrays that are packed by just using memcpy
    Point<3> p1    = random_point<3>();
    double   x1[3] = {1, 2, 3};
    check(x1, p1);

    // now try much larger arrays that will actually be serialized
    // using BOOST
    const unsigned int N  = 10000;
    Point<N>           p2 = random_point<N>();
    double             x2[N];
    for (unsigned int i = 0; i < N; ++i)
      x2[i] = i;
    check(x2, p2);

    deallog << "OK!" << std::endl;
  }
} // namespace utilities_pack_unpack_05

// Make sure that Utilities::pack/unpack can be used on objects that
// are empty, and that the resulting packed string has length zero.
DEAL_II_OUTPUT_TEST_CASE("utilities_pack_unpack_08", "[serialization]")
{
  using Empty = std::tuple<>;

  Empty e;
  deallog << "Size = " << sizeof(e) << std::endl;

  // Pack the object and make sure the packed length is zero
  const std::vector<char> packed = Utilities::pack(e, false);
  deallog << "Packed size = " << packed.size() << std::endl;

  // Then unpack again. The two should be the same -- though one may
  // question what equality of objects of size zero might mean -- and
  // we should check so:
  Empty e2 = Utilities::unpack<Empty>(packed, false);
  Assert(e2 == e, ExcInternalError());

  deallog << "OK" << std::endl;
}
