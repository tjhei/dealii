// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2012 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/fast_transcendental.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/point.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/lac/vector.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <type_traits>
#include <typeinfo>

#include "../catch_output.h"

namespace vectorization_01
{
  // test for arithmetic operations on VectorizedArray

  template <typename Number>
  void
  test()
  {
    // since the number of array elements is system dependent, it is not a good
    // idea to print them to an output file. Instead, check the values manually
    VectorizedArray<Number> a, b, c;
    const unsigned int      n_lanes = VectorizedArray<Number>::size();
    a                               = Number(2.);
    b                               = Number(-1.);
    for (unsigned int i = 0; i < n_lanes; ++i)
      c[i] = Number(i);

    AssertDimension(n_lanes, a.size());
    AssertDimension(a.size(), sizeof(a) / sizeof(Number));
    AssertDimension(VectorizedArray<Number>::size(),
                    sizeof(a) / sizeof(Number));

    deallog << "Addition: ";
    VectorizedArray<Number> d = a + b;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == 1, ExcInternalError());
    deallog << "OK" << std::endl << "Subtraction: ";
    VectorizedArray<Number> e = d - b;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(e[i] == a[i], ExcInternalError());
    deallog << "OK" << std::endl << "Multiplication: ";
    d = a * c;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == a[i] * c[i], ExcInternalError());
    deallog << "OK" << std::endl << "Division: ";
    e = d / a;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(e[i] == c[i], ExcInternalError());
    deallog << "OK" << std::endl << "Multiplication scalar: ";
    a = Number(2.) * a;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(a[i] == 4., ExcInternalError());
    deallog << "OK" << std::endl << "Division scalar left: ";
    d = Number(1.) / a;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == 0.25, ExcInternalError());
    deallog << "OK" << std::endl << "Division scalar right: ";
    e = d / Number(0.25);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(e[i] == 1, ExcInternalError());
    deallog << "OK" << std::endl << "Unary operator -: ";
    d = -c;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == -(Number)i, ExcInternalError());
    deallog << "OK" << std::endl << "Unary operator +: ";
    d = c;
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == i, ExcInternalError());

    deallog << "OK" << std::endl << "Square root: ";
    d = std::sqrt(c);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::sqrt(Number(i))) <
                    std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());

    deallog << "OK" << std::endl << "Absolute value: ";
    d = -c;
    d = std::abs(d);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == Number(i), ExcInternalError());
    deallog << "OK" << std::endl << "Maximum value: ";
    d = std::max(a, c);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == std::max(a[i], c[i]), ExcInternalError());
    deallog << "OK" << std::endl << "Minimum value: ";
    d = std::min(Number(0.5) * a + b, c);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(d[i] == std::min(Number(0.5 * a[i] + b[i]), c[i]),
                  ExcInternalError());

    deallog << "OK" << std::endl << "Sine: ";
    e = std::sin(d);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - std::sin(d[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Arc sine: ";
    d = std::asin(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::asin(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Cosine: ";
    e = std::cos(c);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - std::cos(c[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Arc cosine: ";
    c = std::acos(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(c[i] - std::acos(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Tangent: ";
    d = std::tan(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::tan(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Arc tangent: ";
    d = std::atan(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::atan(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Hyperbolic cosine: ";
    e = std::cosh(c);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - std::cosh(c[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Area hyperbolic cosine: ";
    c = std::acosh(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(c[i] - std::acosh(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Hyperbolic sine: ";
    e = std::sinh(d);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - std::sinh(d[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Area hyperbolic sine: ";
    d = std::asinh(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::asinh(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Hyperbolic tangent: ";
    d = std::tanh(e);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::tanh(e[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Area hyperbolic tangent: ";
    e = std::atanh(d);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - std::atanh(d[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Exponential: ";
    d = std::exp(c - a);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(d[i] - std::exp(c[i] - a[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl << "Logarithm: ";
    e = std::log(d);
    for (unsigned int i = 0; i < n_lanes; ++i)
      AssertThrow(std::fabs(e[i] - (c[i] - a[i])) <
                    10. * std::numeric_limits<Number>::epsilon(),
                  ExcInternalError());
    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_01", "[vectorization]")
  {
    deallog.push("double");
    test<double>();
    deallog.pop();
    deallog.push("float");
    test<float>();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    test<long double>();
    deallog.pop();
  }
} // namespace vectorization_01

// test for AlignedVector<VectorizedArray<double> >
DEAL_II_OUTPUT_TEST_CASE("vectorization_02", "[vectorization]")
{
  using vector_t             = VectorizedArray<double>;
  const unsigned int n_lanes = VectorizedArray<double>::size();
  using VEC                  = AlignedVector<vector_t>;
  std::vector<double> a_ref(4), b_ref;
  VEC                 a(4);
  deallog << "Constructor: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == 0, ExcInternalError());
  deallog << "OK" << std::endl;

  a[2] = 1;
  a.push_back(make_vectorized_array(5.));
  a.push_back(make_vectorized_array(42.));
  a_ref[2] = 1;
  a_ref.push_back(5);
  a_ref.push_back(42);

  VEC b(a);
  b.push_back(make_vectorized_array(27.));
  a.insert_back(b.begin(), b.end());

  // keep reference in sync
  b_ref = a_ref;
  b_ref.push_back(27);
  a_ref.insert(a_ref.end(), b_ref.begin(), b_ref.end());

  deallog << "Insertion: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == a_ref[i], ExcInternalError());
  deallog << "OK" << std::endl;

  a.resize(4);
  deallog << "Shrinking: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == a_ref[i], ExcInternalError());
  deallog << "OK" << std::endl;

  a.reserve(100);
  deallog << "Reserve: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == a_ref[i], ExcInternalError());
  deallog << "OK" << std::endl;

  a     = b;
  a_ref = b_ref;
  deallog << "Assignment: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == a_ref[i], ExcInternalError());
  deallog << "OK" << std::endl;

  // check setting elements for large vectors
  a.resize(0);
  a.resize(100000, make_vectorized_array(1.));
  deallog << "Check large initialization: ";
  for (unsigned int i = 0; i < 100000; ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == 1., ExcInternalError());
  deallog << "OK" << std::endl;

  // check resize for large vectors
  deallog << "Check large resize: ";
  a.resize(200000, make_vectorized_array(2.));
  a.resize(400000);
  for (unsigned int i = 0; i < 100000; ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == 1., ExcInternalError());
  for (unsigned int i = 100000; i < 200000; ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == 2., ExcInternalError());
  for (unsigned int i = 200000; i < 400000; ++i)
    for (unsigned int d = 0; d < n_lanes; ++d)
      AssertThrow(a[i][d] == 0., ExcInternalError());
  deallog << "OK" << std::endl;
}

namespace vectorization_04
{
  // test for VectorizedArray::load and VectorizedArray::store

  template <typename Number, typename VectorizedArrayType>
  void
  test()
  {
    const unsigned int  n_lanes = VectorizedArrayType::size();
    std::vector<Number> values(n_lanes * 5);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = i;
    AlignedVector<VectorizedArrayType> copied(4);

    // test load operation for all possible values of alignment
    for (unsigned int shift = 0; shift < n_lanes; ++shift)
      {
        for (unsigned int i = 0; i < 4; ++i)
          copied[i].load(&values[i * n_lanes + shift]);
        for (unsigned int i = 0; i < 4; ++i)
          for (unsigned int v = 0; v < n_lanes; ++v)
            AssertThrow(copied[i][v] == values[i * n_lanes + v + shift],
                        ExcInternalError());
      }
    deallog << "load OK" << std::endl;

    // test store operation
    std::vector<Number> stored(n_lanes * 5);
    for (unsigned int shift = 0; shift < n_lanes; ++shift)
      {
        for (unsigned int i = 0; i < 4; ++i)
          {
            VectorizedArrayType tmp;
            tmp.load(&values[i * n_lanes]);
            tmp.store(&stored[i * n_lanes + shift]);
          }
        for (unsigned int i = 0; i < 4 * n_lanes; ++i)
          AssertThrow(stored[i + shift] == i, ExcInternalError());
      }
    deallog << "store OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_04", "[vectorization]")
  {
    deallog.push("double <-> VectorizedArray<double, 1>");
    test<double, VectorizedArray<double, 1>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<float, 1>");
    test<float, VectorizedArray<float, 1>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<double, 1>");
    test<float, VectorizedArray<double, 1>>();
    deallog.pop();

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    deallog.push("double <-> VectorizedArray<double, 2>");
    test<double, VectorizedArray<double, 2>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<float, 4>");
    test<float, VectorizedArray<float, 4>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<double, 2>");
    test<float, VectorizedArray<double, 2>>();
    deallog.pop();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    deallog.push("double <-> VectorizedArray<double, 4>");
    test<double, VectorizedArray<double, 4>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<float, 8>");
    test<float, VectorizedArray<float, 8>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<double, 4>");
    test<float, VectorizedArray<double, 4>>();
    deallog.pop();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    deallog.push("double <-> VectorizedArray<double, 8>");
    test<double, VectorizedArray<double, 8>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<float, 16>");
    test<float, VectorizedArray<float, 16>>();
    deallog.pop();
    deallog.push("float <-> VectorizedArray<double, 8>");
    test<float, VectorizedArray<double, 8>>();
    deallog.pop();
#endif

    // test long double and unsigned int: in these cases, the default path of
    // VectorizedArray is taken no matter what was done for double or float
    deallog.push("long double");
    test<long double, VectorizedArray<long double>>();
    deallog.pop();

    deallog.push("unsigned int");
    test<unsigned int, VectorizedArray<unsigned int>>();
    deallog.pop();
  }
} // namespace vectorization_04

namespace vectorization_05
{
  // test transpose operations of vectorized array using the array+offset method
  // with a few different lengths to test multiple variants. similar tests are
  // vectorization_10 and vectorization_15

  template <typename Number, int n_numbers>
  void
  test()
  {
    // since the number of array elements is system dependent, it is not a good
    // idea to print them to an output file. Instead, check the values manually
    const unsigned int      n_lanes = VectorizedArray<Number>::size();
    VectorizedArray<Number> arr[n_numbers];
    Number                  other[n_lanes * n_numbers];
    unsigned int            offsets[n_lanes];
    for (unsigned int v = 0; v < n_lanes; ++v)
      offsets[v] = v * n_numbers;

    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        other[i * n_numbers + j] = i * n_numbers + j + 13;

    vectorized_load_and_transpose(n_numbers, other, offsets, arr);
    unsigned int n_errors = 0;
    for (unsigned int j = 0; j < n_numbers; ++j)
      for (unsigned int i = 0; i < n_lanes; ++i)
        if (arr[j][i] != i * n_numbers + j + 13)
          ++n_errors;
    deallog << "load_and_transpose at          n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      for (unsigned int i = 0; i < n_numbers; ++i)
        {
          for (unsigned int j = 0; j < n_lanes; ++j)
            deallog << arr[i][j] << ' ';
          deallog << std::endl;
        }

    vectorized_transpose_and_store(true, n_numbers, arr, offsets, other);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != 2. * (i * n_numbers + j + 13))
          ++n_errors;
    deallog << "transpose_and_store (  add) at n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      for (unsigned int i = 0; i < n_lanes; ++i)
        {
          for (unsigned int j = 0; j < n_numbers; ++j)
            deallog << other[i * n_numbers + j] << ' ';
          deallog << std::endl;
        }

    vectorized_transpose_and_store(false, n_numbers, arr, offsets, other);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != (i * n_numbers + j + 13))
          ++n_errors;
    deallog << "transpose_and_store (noadd) at n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      for (unsigned int i = 0; i < n_lanes; ++i)
        {
          for (unsigned int j = 0; j < n_numbers; ++j)
            deallog << other[i * n_numbers + j] << ' ';
          deallog << std::endl;
        }
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_05", "[vectorization]")
  {
    deallog.push("double");
    test<double, 1>();
    test<double, 2>();
    test<double, 3>();
    test<double, 4>();
    test<double, 5>();
    test<double, 6>();
    test<double, 7>();
    test<double, 8>();
    test<double, 9>();
    test<double, 10>();
    test<double, 32>();
    deallog.pop();
    deallog.push("float");
    test<float, 1>();
    test<float, 2>();
    test<float, 3>();
    test<float, 4>();
    test<float, 5>();
    test<float, 6>();
    test<float, 7>();
    test<float, 8>();
    test<float, 9>();
    test<float, 10>();
    test<float, 11>();
    test<float, 12>();
    test<float, 13>();
    test<float, 14>();
    test<float, 15>();
    test<float, 16>();
    test<float, 17>();
    test<float, 32>();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    test<long double, 4>();
    deallog.pop();
  }
} // namespace vectorization_05

namespace vectorization_06
{
  // test gather and scatter operations of vectorized array

  template <typename Number>
  void
  test()
  {
    // since the number of array elements is system dependent, it is not a good
    // idea to print them to an output file. Instead, check the values manually
    std::vector<Number> vec(200);
    for (unsigned int i = 0; i < vec.size(); ++i)
      vec[i] = i + 1;

    const unsigned int n_lanes = VectorizedArray<Number>::size();
    unsigned int       indices[n_lanes];
    for (unsigned int i = 0; i < n_lanes; ++i)
      indices[i] = i;
    VectorizedArray<Number> arr;
    arr = Number(-1000);

    arr.gather(&vec[0], indices);
    unsigned int n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      if (arr[i] != i + 1)
        ++n_errors;
    deallog << "gather contiguous #errors:      " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int j = 0; j < n_lanes; ++j)
          deallog << arr[j] << " vs " << j + 1 << "   ";
        deallog << std::endl;
      }

    arr.gather(&vec[2], indices);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      if (arr[i] != i + 3)
        ++n_errors;
    deallog << "gather contiguous #errors:      " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int j = 0; j < n_lanes; ++j)
          deallog << arr[j] << " vs " << j + 3 << "   ";
        deallog << std::endl;
      }

    for (unsigned int i = 0; i < n_lanes; ++i)
      indices[i] = 3 * i + 1;
    arr.gather(&vec[0], indices);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      if (arr[i] != 3 * i + 2)
        ++n_errors;
    deallog << "gather non-contiguous #errors:  " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int j = 0; j < n_lanes; ++j)
          deallog << arr[j] << " vs " << 3 * j + 2 << "   ";
        deallog << std::endl;
      }

    arr.gather(&vec[3], indices);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      if (arr[i] != 3 * i + 5)
        ++n_errors;
    deallog << "gather non-contiguous #errors:  " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int j = 0; j < n_lanes; ++j)
          deallog << arr[j] << " vs " << 3 * j + 5 << "   ";
        deallog << std::endl;
      }

    arr = Number(-1);
    arr.scatter(indices, &vec[0]);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      if (vec[indices[i]] != -1)
        ++n_errors;
    unsigned int *start = &indices[0], *end = start + n_lanes;
    for (unsigned int i = 0; i < vec.size(); ++i)
      if (std::find(start, end, i) == end && vec[i] < 0)
        ++n_errors;
    deallog << "scatter non-contiguous #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int i = 0; i < vec.size(); ++i)
          deallog << vec[i] << ' ';
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_06", "[vectorization]")
  {
    deallog.push("double");
    test<double>();
    deallog.pop();
    deallog.push("float");
    test<float>();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    test<long double>();
    deallog.pop();
  }
} // namespace vectorization_06

// check that operations on tensors of vectorized arrays are properly
// supported
DEAL_II_OUTPUT_TEST_CASE("vectorization_08", "[vectorization]")
{
  Tensor<1, 2, VectorizedArray<double>> t;
  deallog << "Tensor norm: " << t.norm()[0] << std::endl;
  Point<3, VectorizedArray<float>> p;
  deallog << "Point norm: " << p.norm()[0] << std::endl;
  SymmetricTensor<2, 3, VectorizedArray<double>> st2;
  SymmetricTensor<4, 2, VectorizedArray<double>> st4;
  deallog << "Symmetric tensor norm: " << st2.norm()[0] << ' ' << st4.norm()[0]
          << std::endl;
}

namespace vectorization_09
{
  // test VectorizedArray::streaming_store

  template <typename Number>
  void
  test()
  {
    const unsigned int  n_chunks = 50000;
    const unsigned int  n_lanes  = VectorizedArray<Number>::size();
    std::vector<Number> values(n_lanes * n_chunks);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = i;

    // test store operation
    AlignedVector<Number> stored(n_lanes * n_chunks);
    for (unsigned int i = 0; i < n_chunks; ++i)
      {
        VectorizedArray<Number> tmp;
        tmp.load(&values[i * n_lanes]);
        tmp.streaming_store(&stored[i * n_lanes]);
      }
    for (unsigned int i = 0; i < n_chunks * n_lanes; ++i)
      AssertThrow(stored[i] == i, ExcInternalError());
    deallog << "streaming store OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_09", "[vectorization]")
  {
    deallog.push("double");
    test<double>();
    deallog.pop();
    deallog.push("float");
    test<float>();
    deallog.pop();

    // test long double and unsigned int: in these cases, the default path of
    // VectorizedArray is taken no matter what was done for double or float
    deallog.push("long double");
    test<long double>();
    deallog.pop();

    deallog.push("unsigned int");
    test<unsigned int>();
    deallog.pop();
  }
} // namespace vectorization_09

namespace vectorization_10
{
  // test transpose operations of vectorized array using the array+offset method
  // for the set of all supported vectorization widths (otherwise the same as
  // vectorization_05)

  template <typename Number, int n_numbers, int width>
  void
  do_test()
  {
    // since the number of array elements is system dependent, it is not a good
    // idea to print them to an output file. Instead, check the values manually
    const unsigned int n_lanes = VectorizedArray<Number, width>::size();
    VectorizedArray<Number, width> arr[n_numbers];
    Number                         other[n_lanes * n_numbers];
    unsigned int                   offsets[n_lanes];
    for (unsigned int v = 0; v < n_lanes; ++v)
      offsets[v] = v * n_numbers;

    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        other[i * n_numbers + j] = i * n_numbers + j;

    vectorized_load_and_transpose(n_numbers, other, offsets, arr);
    unsigned int n_errors = 0;
    for (unsigned int j = 0; j < n_numbers; ++j)
      for (unsigned int i = 0; i < n_lanes; ++i)
        if (arr[j][i] != i * n_numbers + j)
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "load_and_transpose at          n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_numbers; ++i)
          {
            for (unsigned int j = 0; j < n_lanes; ++j)
              deallog << arr[i][j] << ' ';
            deallog << std::endl;
          }
      }

    vectorized_transpose_and_store(true, n_numbers, arr, offsets, other);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != 2. * (i * n_numbers + j))
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "transpose_and_store (  add) at n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_lanes; ++i)
          {
            for (unsigned int j = 0; j < n_numbers; ++j)
              deallog << other[i * n_numbers + j] << ' ';
            deallog << std::endl;
          }
      }

    vectorized_transpose_and_store(false, n_numbers, arr, offsets, other);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != (i * n_numbers + j))
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "transpose_and_store (noadd) at n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_lanes; ++i)
          {
            for (unsigned int j = 0; j < n_numbers; ++j)
              deallog << other[i * n_numbers + j] << ' ';
            deallog << std::endl;
          }
      }
  }

  template <typename Number, int n_numbers>
  struct Tester
  {
    static void
    test()
    {
      do_test<Number, n_numbers, 1>();
    }
  };

  template <int n_numbers>
  struct Tester<double, n_numbers>
  {
    static void
    test()
    {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test<double, n_numbers, 8>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test<double, n_numbers, 4>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test<double, n_numbers, 2>();
#endif

      do_test<double, n_numbers, 1>();
    }
  };

  template <int n_numbers>
  struct Tester<float, n_numbers>
  {
    static void
    test()
    {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test<float, n_numbers, 16>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test<float, n_numbers, 8>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test<float, n_numbers, 4>();
#endif

      do_test<float, n_numbers, 1>();
    }
  };

  DEAL_II_OUTPUT_TEST_CASE("vectorization_10", "[vectorization]")
  {
    deallog.push("double");
    Tester<double, 1>::test();
    Tester<double, 9>::test();
    Tester<double, 32>::test();
    deallog.pop();
    deallog.push("float");
    Tester<float, 1>::test();
    Tester<float, 17>::test();
    Tester<float, 32>::test();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    Tester<long double, 4>::test();
    deallog.pop();
  }
} // namespace vectorization_10

namespace vectorization_11
{
  // test make_vectorized_array function for all possible value_types and vector
  // lengths

  template <typename VectorizedArrayType>
  void
  do_test(const VectorizedArrayType                      array,
          const typename VectorizedArrayType::value_type number)
  {
    deallog << "  test " << VectorizedArrayType::size() << " array elements"
            << std::endl;
    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      if (array[i] != number)
        deallog << "  problem in element " << i << std::endl;
  }

  template <typename Number>
  struct Tester
  {
    static void
    test()
    {}
  };

  template <>
  struct Tester<double>
  {
    static void
    test()
    {
      do_test(make_vectorized_array<double>(2.0), 2.0);
      do_test(VectorizedArray<double>(2.0), 2.0);

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test(make_vectorized_array<VectorizedArray<double, 8>>(2.0), 2.0);
      do_test(VectorizedArray<double, 8>(2.0), 2.0);
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test(make_vectorized_array<VectorizedArray<double, 4>>(2.0), 2.0);
      do_test(VectorizedArray<double, 4>(2.0), 2.0);
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test(make_vectorized_array<VectorizedArray<double, 2>>(2.0), 2.0);
      do_test(VectorizedArray<double, 2>(2.0), 2.0);
#endif

      do_test(make_vectorized_array<VectorizedArray<double, 1>>(2.0), 2.0);
      do_test(VectorizedArray<double, 1>(2.0), 2.0);
    }
  };

  template <>
  struct Tester<float>
  {
    static void
    test()
    {
      do_test(make_vectorized_array<float>(2.0), 2.0);
      do_test(VectorizedArray<float>(2.0), 2.0);

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test(make_vectorized_array<VectorizedArray<float, 16>>(2.0), 2.0);
      do_test(VectorizedArray<float, 16>(2.0), 2.0);
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test(make_vectorized_array<VectorizedArray<float, 8>>(2.0), 2.0);
      do_test(VectorizedArray<float, 8>(2.0), 2.0);
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test(make_vectorized_array<VectorizedArray<float, 4>>(2.0), 2.0);
      do_test(VectorizedArray<float, 4>(2.0), 2.0);
#endif

      do_test(make_vectorized_array<VectorizedArray<float, 1>>(2.0), 2.0);
      do_test(VectorizedArray<float, 1>(2.0), 2.0);
    }
  };

  DEAL_II_OUTPUT_TEST_CASE("vectorization_11", "[vectorization]")
  {
    deallog << "double:" << std::endl;
    Tester<double>::test();

    deallog << "float:" << std::endl;
    Tester<float>::test();
  }
} // namespace vectorization_11

namespace vectorization_12
{
  // test printing a VectorizedArray object

  template <typename Number>
  void
  test()
  {
    constexpr unsigned int n = VectorizedArray<Number>::size();

    VectorizedArray<Number> a;
    std::stringstream       test_stream;
    for (unsigned int i = 0; i < n; ++i)
      a[i] = (i + 1);
    test_stream << a;

    std::stringstream reference_stream;
    for (unsigned int i = 0; i < n - 1; ++i)
      {
        reference_stream << Number(i + 1) << ' ';
      }
    reference_stream << Number(n);

    if (reference_stream.str() != test_stream.str())
      {
        deallog << "Error: " << test_stream.str() << " should be "
                << reference_stream.str() << std::endl;
        AssertThrow(false, ExcInternalError());
      }
    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_12", "[vectorization]")
  {
    deallog << "Test double: ";
    test<double>();
    deallog << "Test int: ";
    test<int>();
  }
} // namespace vectorization_12

namespace vectorization_13
{
  // test std::pow for vectorized array

  template <typename VectorizedArrayType>
  void
  do_test(const VectorizedArrayType                      array,
          const typename VectorizedArrayType::value_type number)
  {
    deallog << "  test " << VectorizedArrayType::size() << " array elements"
            << std::endl;

    auto exponentiated_array = std::pow(array, number);

    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      deallog << exponentiated_array[i] << ' ';
    deallog << std::endl;
  }

  template <typename VectorizedArrayType>
  void
  do_test(const VectorizedArrayType array, const VectorizedArrayType number)
  {
    deallog << "  test " << VectorizedArrayType::size() << " array elements"
            << std::endl;

    auto exponentiated_array = std::pow(array, number);

    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      deallog << exponentiated_array[i] << ' ';
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_13", "[vectorization]")
  {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    do_test(VectorizedArray<double, 8>(2.0), 3.0);
    do_test(VectorizedArray<float, 16>(2.0), 3.0);

    do_test(VectorizedArray<double, 8>(2.0), VectorizedArray<double, 8>(3.0));
    do_test(VectorizedArray<float, 16>(2.0), VectorizedArray<float, 16>(3.0));
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    do_test(VectorizedArray<double, 4>(2.0), 3.0);
    do_test(VectorizedArray<float, 8>(2.0), 3.0);

    do_test(VectorizedArray<double, 4>(2.0), VectorizedArray<double, 4>(3.0));
    do_test(VectorizedArray<float, 8>(2.0), VectorizedArray<float, 8>(3.0));
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    do_test(VectorizedArray<double, 2>(2.0), 3.0);
    do_test(VectorizedArray<float, 4>(2.0), 3.0);

    do_test(VectorizedArray<double, 2>(2.0), VectorizedArray<double, 2>(3.0));
    do_test(VectorizedArray<float, 4>(2.0), VectorizedArray<float, 4>(3.0));
#endif

    do_test(VectorizedArray<double, 1>(2.0), 3.0);
    do_test(VectorizedArray<float, 1>(2.0), 3.0);

    do_test(VectorizedArray<double, 1>(2.0), VectorizedArray<double, 1>(3.0));
    do_test(VectorizedArray<float, 1>(2.0), VectorizedArray<float, 1>(3.0));
  }
} // namespace vectorization_13

namespace vectorization_14
{
  // test compare_and_apply_mask

  template <typename VectorizedArrayType>
  void
  do_test()
  {
    deallog << "  test " << VectorizedArrayType::size() << " array elements"
            << std::endl;

    VectorizedArrayType left;
    for (unsigned int i = 0; i < VectorizedArrayType::size(); ++i)
      left[i] = i + 1.;

    VectorizedArrayType right(3.);
    VectorizedArrayType true_values(1.);
    VectorizedArrayType false_values(-1.);

    auto result = compare_and_apply_mask<SIMDComparison::equal>(left,
                                                                right,
                                                                true_values,
                                                                false_values);
    deallog << result << std::endl;

    result = compare_and_apply_mask<SIMDComparison::not_equal>(left,
                                                               right,
                                                               true_values,
                                                               false_values);
    deallog << result << std::endl;

    result = compare_and_apply_mask<SIMDComparison::less_than>(left,
                                                               right,
                                                               true_values,
                                                               false_values);
    deallog << result << std::endl;

    result = compare_and_apply_mask<SIMDComparison::less_than_or_equal>(
      left, right, true_values, false_values);
    deallog << result << std::endl;

    result = compare_and_apply_mask<SIMDComparison::greater_than>(left,
                                                                  right,
                                                                  true_values,
                                                                  false_values);
    deallog << result << std::endl;

    result = compare_and_apply_mask<SIMDComparison::greater_than_or_equal>(
      left, right, true_values, false_values);
    deallog << result << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_14", "[vectorization]")
  {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    do_test<VectorizedArray<double, 8>>();
    do_test<VectorizedArray<float, 16>>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    do_test<VectorizedArray<double, 4>>();
    do_test<VectorizedArray<float, 8>>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    do_test<VectorizedArray<double, 2>>();
    do_test<VectorizedArray<float, 4>>();
#endif

    do_test<VectorizedArray<double, 1>>();
    do_test<VectorizedArray<float, 1>>();
  }
} // namespace vectorization_14

namespace vectorization_15
{
  // test transpose operations of vectorized array using the 'multiple-pointer'
  // method for the set of all supported vectorization widths (otherwise the
  // same as vectorization_10)

  template <typename Number, int n_numbers, int width>
  void
  do_test()
  {
    // since the number of array elements is system dependent, it is not a good
    // idea to print them to an output file. Instead, check the values manually
    const unsigned int n_lanes = VectorizedArray<Number, width>::size();
    VectorizedArray<Number, width> arr[n_numbers];
    Number                         other[n_lanes * n_numbers];
    unsigned int                   offsets[n_lanes];
    for (unsigned int v = 0; v < n_lanes; ++v)
      offsets[v] = v * n_numbers;

    std::array<const Number *, width> other_and_offset_const;
    for (unsigned int v = 0; v < width; ++v)
      other_and_offset_const[v] = other + offsets[v];

    std::array<Number *, width> other_and_offset_nonconst;
    for (unsigned int v = 0; v < width; ++v)
      other_and_offset_nonconst[v] = other + offsets[v];

    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        other[i * n_numbers + j] = i * n_numbers + j;

    vectorized_load_and_transpose<Number, width>(n_numbers,
                                                 other_and_offset_const,
                                                 arr);
    unsigned int n_errors = 0;
    for (unsigned int j = 0; j < n_numbers; ++j)
      for (unsigned int i = 0; i < n_lanes; ++i)
        if (arr[j][i] != i * n_numbers + j)
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "load_and_transpose at          n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_numbers; ++i)
          {
            for (unsigned int j = 0; j < n_lanes; ++j)
              deallog << arr[i][j] << ' ';
            deallog << std::endl;
          }
      }

    vectorized_transpose_and_store<Number, width>(true,
                                                  n_numbers,
                                                  arr,
                                                  other_and_offset_nonconst);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != 2. * (i * n_numbers + j))
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "transpose_and_store (  add) at n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_lanes; ++i)
          {
            for (unsigned int j = 0; j < n_numbers; ++j)
              deallog << other[i * n_numbers + j] << ' ';
            deallog << std::endl;
          }
      }

    vectorized_transpose_and_store<Number, width>(false,
                                                  n_numbers,
                                                  arr,
                                                  other_and_offset_nonconst);
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes; ++i)
      for (unsigned int j = 0; j < n_numbers; ++j)
        if (other[i * n_numbers + j] != (i * n_numbers + j))
          ++n_errors;
    if (n_errors > 0)
      {
        deallog << "transpose_and_store (noadd) at n=" << n_numbers
                << " width=" << width << ": #errors: " << n_errors << std::endl;

        for (unsigned int i = 0; i < n_lanes; ++i)
          {
            for (unsigned int j = 0; j < n_numbers; ++j)
              deallog << other[i * n_numbers + j] << ' ';
            deallog << std::endl;
          }
      }
  }

  template <typename Number, int n_numbers>
  struct Tester
  {
    static void
    test()
    {
      do_test<Number, n_numbers, 1>();
    }
  };

  template <int n_numbers>
  struct Tester<double, n_numbers>
  {
    static void
    test()
    {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test<double, n_numbers, 8>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test<double, n_numbers, 4>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test<double, n_numbers, 2>();
#endif

      do_test<double, n_numbers, 1>();
    }
  };

  template <int n_numbers>
  struct Tester<float, n_numbers>
  {
    static void
    test()
    {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
      do_test<float, n_numbers, 16>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
      do_test<float, n_numbers, 8>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
      do_test<float, n_numbers, 4>();
#endif

      do_test<float, n_numbers, 1>();
    }
  };

  DEAL_II_OUTPUT_TEST_CASE("vectorization_15", "[vectorization]")
  {
    deallog.push("double");
    Tester<double, 1>::test();
    Tester<double, 9>::test();
    Tester<double, 32>::test();
    deallog.pop();
    deallog.push("float");
    Tester<float, 1>::test();
    Tester<float, 17>::test();
    Tester<float, 32>::test();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    Tester<long double, 4>::test();
    deallog.pop();
  }
} // namespace vectorization_15

namespace vectorization_16
{
  // test constructor of VectorizedArray with the given initializer list.

  template <typename Number, int width>
  void
  do_test(const std::initializer_list<Number> &list)
  {
    const unsigned int entries = std::distance(list.begin(), list.end());

    if (entries > width)
      return;

    const VectorizedArray<Number, width> vec = list;

    for (unsigned int i = 0; i < entries; ++i)
      CATCH_REQUIRE(vec[i] == i + 1);

    for (unsigned int i = entries; i < width; ++i)
      CATCH_REQUIRE(vec[i] == 0);
  }

  template <typename Number, int width>
  void
  do_test()
  {
    do_test<Number, width>({1});
    do_test<Number, width>({1, 2});
    do_test<Number, width>({1, 2, 3});
    do_test<Number, width>({1, 2, 3, 4});
    do_test<Number, width>({1, 2, 3, 4, 5});
    do_test<Number, width>({1, 2, 3, 4, 5, 6});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14});
    do_test<Number, width>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    do_test<Number, width>(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  }

  CATCH_TEST_CASE("vectorization_16", "[vectorization]")
  {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    do_test<float, 16>();
    do_test<double, 8>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    do_test<float, 8>();
    do_test<double, 4>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    do_test<float, 4>();
    do_test<double, 2>();
#endif

    do_test<float, 1>();
    do_test<double, 1>();
  }
} // namespace vectorization_16

namespace vectorization_18
{
  // test transpose operations of vectorized array using the array+offset method
  // testing different kinds of alignment. similar test to vectorization_05, but
  // stressing the read to different positions

  template <typename Number, int n_numbers>
  void
  test()
  {
    // Create array and check the entries from the loop, to make this
    // independent on VectorizedArray::size()
    const unsigned int n_lanes = VectorizedArray<Number>::size();
    std::array<VectorizedArray<Number>, n_numbers> arr;
    std::array<Number, n_lanes + n_numbers>        other;
    std::array<unsigned int, n_lanes>              offsets;
    for (unsigned int v = 0; v < n_lanes; ++v)
      offsets[v] = v;

    for (unsigned int i = 0; i < n_lanes + n_numbers; ++i)
      other[i] = i + 3;

    vectorized_load_and_transpose(n_numbers,
                                  other.data(),
                                  offsets.data(),
                                  arr.data());
    unsigned int n_errors = 0;
    for (unsigned int j = 0; j < n_numbers; ++j)
      for (unsigned int i = 0; i < n_lanes; ++i)
        if (arr[j][i] != i + j + 3)
          ++n_errors;
    deallog << "load_and_transpose at          n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      for (unsigned int i = 0; i < n_numbers; ++i)
        {
          for (unsigned int j = 0; j < n_lanes; ++j)
            deallog << arr[i][j] << ' ';
          deallog << std::endl;
        }

    // Now read from the array with indices shifted by one, to assess also
    // access of first entry
    vectorized_load_and_transpose(n_numbers,
                                  other.data() + 1,
                                  offsets.data(),
                                  arr.data());
    n_errors = 0;
    for (unsigned int j = 0; j < n_numbers; ++j)
      for (unsigned int i = 0; i < n_lanes; ++i)
        if (arr[j][i] != i + j + 4)
          ++n_errors;
    deallog << "load_and_transpose at          n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      for (unsigned int i = 0; i < n_numbers; ++i)
        {
          for (unsigned int j = 0; j < n_lanes; ++j)
            deallog << arr[i][j] << ' ';
          deallog << std::endl;
        }

    // there is no sense to test the 'add' variant because we would write to
    // overlapping arrays, where we do not want to specify an order in the API
    vectorized_transpose_and_store(
      false, n_numbers, arr.data(), offsets.data(), other.data());
    n_errors = 0;
    for (unsigned int i = 0; i < n_lanes + n_numbers - 1; ++i)
      if (other[i] != (i + 4))
        ++n_errors;
    deallog << "transpose_and_store (noadd) at n=" << n_numbers
            << ": #errors: " << n_errors << std::endl;
    if (n_errors > 0)
      {
        for (unsigned int i = 0; i < n_lanes + n_numbers - 1; ++i)
          deallog << other[i] << ' ';
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_18", "[vectorization]")
  {
    deallog.push("double");
    test<double, 1>();
    test<double, 2>();
    test<double, 3>();
    test<double, 4>();
    test<double, 5>();
    test<double, 6>();
    test<double, 7>();
    test<double, 8>();
    test<double, 9>();
    test<double, 10>();
    test<double, 32>();
    deallog.pop();
    deallog.push("float");
    test<float, 1>();
    test<float, 2>();
    test<float, 3>();
    test<float, 4>();
    test<float, 5>();
    test<float, 6>();
    test<float, 7>();
    test<float, 8>();
    test<float, 9>();
    test<float, 10>();
    test<float, 11>();
    test<float, 12>();
    test<float, 13>();
    test<float, 14>();
    test<float, 15>();
    test<float, 16>();
    test<float, 17>();
    test<float, 32>();
    deallog.pop();

    // test long double: in that case, the default
    // path of VectorizedArray is taken no matter
    // what was done for double or float
    deallog.push("long double");
    test<long double, 4>();
    deallog.pop();
  }
} // namespace vectorization_18

namespace vectorization_iterator_01
{
  // test for arithmetic operations on VectorizedArray

  template <typename Number>
  void
  test_const(const VectorizedArray<Number> &vector)
  {
    unsigned int counter = 0;
    for (const auto v : vector)
      {
        CATCH_REQUIRE(v == vector[counter]);
        ++counter;
      }
    CATCH_REQUIRE(counter == vector.size());
  }

  template <typename Number>
  void
  test_nonconst(VectorizedArray<Number> &vector)
  {
    unsigned int counter = 0;
    for (auto v : vector)
      {
        CATCH_REQUIRE(v == vector[counter]);
        ++counter;
      }
    CATCH_REQUIRE(counter == vector.size());
  }

  template <typename Number>
  void
  test()
  {
    VectorizedArray<Number> vector;

    for (unsigned int v = 0; v < VectorizedArray<Number>::size(); ++v)
      vector[v] = v;

    test_const(vector);
    test_nonconst(vector);
  }

  CATCH_TEST_CASE("vectorization_iterator_01", "[vectorization]")
  {
    test<float>();
    test<double>();
  }
} // namespace vectorization_iterator_01

namespace vectorization_iterator_02
{
  // test for std::max_element and std::distance on VectorizedArray

  template <typename Number>
  void
  test_const(const VectorizedArray<Number> &vector)
  {
    CATCH_REQUIRE(*std::max_element(vector.begin(), vector.end()) ==
                  VectorizedArray<Number>::size() - 1);
    CATCH_REQUIRE(
      std::distance(vector.begin(),
                    std::max_element(vector.begin(), vector.end())) ==
      VectorizedArray<Number>::size() - 1);
    CATCH_REQUIRE(
      std::distance(vector.begin(),
                    vector.begin() + (VectorizedArray<Number>::size() - 1)) ==
      VectorizedArray<Number>::size() - 1);
  }

  template <typename Number>
  void
  test_nonconst(VectorizedArray<Number> &vector)
  {
    CATCH_REQUIRE(*std::max_element(vector.begin(), vector.end()) ==
                  VectorizedArray<Number>::size() - 1);
    CATCH_REQUIRE(
      std::distance(vector.begin(),
                    std::max_element(vector.begin(), vector.end())) ==
      VectorizedArray<Number>::size() - 1);
    CATCH_REQUIRE(
      std::distance(vector.begin(),
                    vector.begin() + (VectorizedArray<Number>::size() - 1)) ==
      VectorizedArray<Number>::size() - 1);

    auto it = vector.begin();
    std::advance(it, VectorizedArray<Number>::size() - 1);
    CATCH_REQUIRE(*it == VectorizedArray<Number>::size() - 1);
  }

  template <typename Number>
  void
  test()
  {
    VectorizedArray<Number> vector;

    for (unsigned int v = 0; v < VectorizedArray<Number>::size(); ++v)
      vector[v] = v;

    test_const(vector);
    test_nonconst(vector);
  }

  CATCH_TEST_CASE("vectorization_iterator_02", "[vectorization]")
  {
    test<float>();
    test<double>();
  }
} // namespace vectorization_iterator_02

namespace vectorization_03
{
  // expression from step-48 that was computed in a wrong way for gcc-4.6.3 with
  // vectorization

  struct Evaluation
  {
    VectorizedArray<double>
    get_value(const unsigned int index) const
    {
      return values[index];
    }

    void
    submit_value(const VectorizedArray<double> val, const unsigned int index)
    {
      if (is_cartesian)
        values[index] = val * cartesian_weight * jac_weight[index];
      else
        values[index] = val * general_weight[index];
    }

    bool                    is_cartesian;
    VectorizedArray<double> cartesian_weight;
    VectorizedArray<double> jac_weight[1];
    VectorizedArray<double> general_weight[1];
    VectorizedArray<double> values[1];
  };

  void
  initialize(Evaluation &eval)
  {
    eval.is_cartesian     = true;
    eval.cartesian_weight = random_value<double>();
    for (unsigned int i = 0; i < 4; ++i)
      eval.cartesian_weight =
        std::max(eval.cartesian_weight,
                 eval.cartesian_weight * eval.cartesian_weight);
    eval.general_weight[0] = 0.2313342 * eval.cartesian_weight;
    eval.jac_weight[0]     = random_value<double>();
  }

  void
  test()
  {
    Evaluation current, old;
    initialize(current);
    initialize(old);
    VectorizedArray<double> weight;
    weight = random_value<double>();

    VectorizedArray<double> vec;
    for (unsigned int v = 0; v < VectorizedArray<double>::size(); ++v)
      vec[v] = random_value<double>();

    current.values[0] = vec;
    old.values[0] =
      vec * 1.112 - std::max(2. * vec - 1., VectorizedArray<double>());

    Vector<double> vector(200);
    vector = 1.2;

    VectorizedArray<double> cur = current.get_value(0);
    VectorizedArray<double> ol  = old.get_value(0);
    current.submit_value(2. * cur - ol - weight * std::sin(cur), 0);

    vector *= 2. * current.get_value(0)[0];

    double error = 0;
    for (unsigned int v = 0; v < VectorizedArray<double>::size(); ++v)
      error += std::abs(current.get_value(0)[v] / (current.cartesian_weight[v] *
                                                   current.jac_weight[0][0]) -
                        (2. * vec[v] - ol[v] - weight[v] * std::sin(vec[v])));
    deallog << "error: " << error << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_03", "[vectorization]")
  {
    deallog << std::setprecision(4);

    test();
  }
} // namespace vectorization_03

namespace vectorization_17
{
  // test the vectorized approximation of exp function.

  template <typename T>
  struct number_type
  {
    using type = T;
  };
  template <typename N, std::size_t W>
  struct number_type<VectorizedArray<N, W>>
  {
    using type = N;
  };

  template <typename Number,
            int                                       pol_degree,
            fast_transcendental::PolynomialEvalScheme pol_eval_scheme>
  void
  do_specific_test()
  {
    using floating_type = typename number_type<Number>::type;

    // The values at indices [0–13] were chosen such that exp(x) evaluates to
    // any finite, non-zero result. To verify correct handling of underflow and
    // overflow, the value at index [14] is chosen so that exp(x) underflows to
    // zero, and the value at index [15] is chosen so that exp(x) overflows to
    // +infinity.
    std::array<floating_type, 16> test_param = {{1.7,
                                                 -9.7,
                                                 37.0,
                                                 5.8,
                                                 23.0,
                                                 -46.5,
                                                 54.9,
                                                 -12.2,
                                                 42.3,
                                                 -78.3,
                                                 34.5,
                                                 72.0,
                                                 -23.4,
                                                 34.4,
                                                 -812.2,
                                                 955.2}};

    deallog << "Polynomial degree " << pol_degree << ". Relative errors: ";

    if constexpr (std::is_floating_point_v<Number>)
      for (unsigned i = 0; i < test_param.size(); ++i)
        {
          if (i > 0)
            deallog << ", ";
          Number v = test_param[i];

          Number exp_approximation = fast_transcendental::
            exp<pol_degree, Number, true, true, pol_eval_scheme>(v);
          Number exp_exact = std::exp(v);
          Number absolute_error =
            v > fast_transcendental::internal::exp_max_abs_x<floating_type> ?
              Number(0.) :
              std::abs(exp_approximation - exp_exact);
          Number relative_error = Number(0.0) == exp_exact ?
                                    absolute_error :
                                    absolute_error / exp_exact;

          relative_error =
            v > fast_transcendental::internal::exp_max_abs_x<floating_type> ?
              exp_approximation :
              relative_error;

          deallog << std::setprecision(10) << relative_error;
        }
    else
      for (unsigned i = 0; i < test_param.size(); i += Number::size())
        {
          if (i > 0)
            deallog << ", ";
          Number v;
          v.load(&test_param[i]);

          Number exp_approximation = fast_transcendental::
            exp<pol_degree, Number, true, true, pol_eval_scheme>(v);
          Number exp_exact = std::exp(v);

          // Computing the relative error for results that are infinity can,
          // depending on the system configuration, trigger a floating-point
          // exception. To avoid this, such values are filtered here and set
          // to 1. Since the test output for this case will later be replaced by
          // the approximated solution anyway, this has no impact on test
          // integrity.
          Number finite_exp_approximation =
            compare_and_apply_mask<SIMDComparison::greater_than>(
              v,
              Number(
                fast_transcendental::internal::exp_max_abs_x<floating_type>),
              Number(1.0),
              exp_approximation);
          Number finite_exp_exact =
            compare_and_apply_mask<SIMDComparison::greater_than>(
              v,
              Number(
                fast_transcendental::internal::exp_max_abs_x<floating_type>),
              Number(1.0),
              exp_exact);

          Number absolute_error =
            std::abs(finite_exp_approximation - finite_exp_exact);
          Number relative_error =
            absolute_error / compare_and_apply_mask<SIMDComparison::equal>(
                               exp_exact, Number(0.0), Number(1.0), exp_exact);

          relative_error = compare_and_apply_mask<SIMDComparison::equal>(
            Number(0.0), exp_exact, absolute_error, relative_error);
          relative_error = compare_and_apply_mask<SIMDComparison::greater_than>(
            v,
            Number(fast_transcendental::internal::exp_max_abs_x<floating_type>),
            exp_approximation,
            relative_error);

          deallog << std::setprecision(10) << relative_error;
        }

    deallog << std::endl;
  }

  template <typename Number, int... ints>
  void
  do_test(std::integer_sequence<int, ints...>)
  {
    using floating_type = typename number_type<Number>::type;

    // The selection of Estrin's scheme for double and Horner's scheme for float
    // is deliberate only to cover both polynomial evaluation mechanisms during
    // testing.
    if constexpr (std::is_same_v<floating_type, double>)
      (do_specific_test<Number,
                        ints,
                        fast_transcendental::PolynomialEvalScheme::estrin>(),
       ...);
    else if constexpr (std::is_same_v<floating_type, float>)
      (do_specific_test<Number,
                        ints,
                        fast_transcendental::PolynomialEvalScheme::horner>(),
       ...);
  }

  template <typename Number>
  void
  do_test()
  {
    if constexpr (std::is_floating_point_v<Number>)
      deallog << "Type: " << typeid(Number).name() << std::endl;
    else
      deallog << "Type: " << typeid(typename Number::value_type).name()
              << ", width: " << Number::size() << std::endl;
    do_test<Number>(std::integer_sequence<int, 3, 4, 5, 6, 7, 8, 9, 10, 11>{});
  }

  DEAL_II_OUTPUT_TEST_CASE("vectorization_17", "[vectorization]")
  {
#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 512
    do_test<dealii::VectorizedArray<float, 16>>();
    do_test<dealii::VectorizedArray<double, 8>>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 256
    do_test<dealii::VectorizedArray<float, 8>>();
    do_test<dealii::VectorizedArray<double, 4>>();
#endif

#if DEAL_II_VECTORIZATION_WIDTH_IN_BITS >= 128
    do_test<dealii::VectorizedArray<float, 4>>();
    do_test<dealii::VectorizedArray<double, 2>>();
#endif
    do_test<dealii::VectorizedArray<float, 1>>();
    do_test<dealii::VectorizedArray<double, 1>>();

    do_test<float>();
    do_test<double>();
  }
} // namespace vectorization_17
