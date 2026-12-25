// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2015 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/ndarray.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/template_constraints.h>
#include <deal.II/base/tensor.h>

#include <complex>
#include <type_traits>
#include <typeinfo>

#include "../catch_output.h"

// test that the ndarray type alias does what it promises to do.
DEAL_II_OUTPUT_TEST_CASE("ndarray", "[product_types]")
{
  dealii::ndarray<double>             r0;
  dealii::ndarray<double, 1>          r1;
  dealii::ndarray<double, 1, 2>       r2;
  dealii::ndarray<double, 1, 2, 3>    r3;
  dealii::ndarray<double, 1, 2, 3, 4> r4;

  static_assert(std::is_same_v<decltype(r0), double>, "types must be the same");
  static_assert(std::is_same_v<decltype(r1), std::array<double, 1>>,
                "types must be the same");
  static_assert(
    std::is_same_v<decltype(r2), std::array<std::array<double, 2>, 1>>,
    "types must be the same");
  static_assert(
    std::is_same<decltype(r3),
                 std::array<std::array<std::array<double, 3>, 2>, 1>>::value,
    "types must be the same");
  static_assert(
    std::is_same<decltype(r4),
                 std::array<std::array<std::array<std::array<double, 4>, 3>, 2>,
                            1>>::value,
    "types must be the same");
}

namespace number_comparators
{
  // check comparators in numbers namespace

  template <typename Number>
  void
  check(const Number &a, const Number &b)
  {
    CATCH_REQUIRE((numbers::values_are_equal(a, b)) == (a == b));
    CATCH_REQUIRE((numbers::values_are_not_equal(a, b)) == (a != b));
    CATCH_REQUIRE((numbers::value_is_zero(a)) == (a == 0.0));
    CATCH_REQUIRE((numbers::value_is_zero(b)) == (b == 0.0));
    CATCH_REQUIRE((numbers::value_is_less_than(a, b)) == (a < b));
    CATCH_REQUIRE((numbers::value_is_less_than_or_equal_to(a, b)) == (a <= b));
    CATCH_REQUIRE((numbers::value_is_greater_than(a, b)) == (a > b));
    CATCH_REQUIRE((numbers::value_is_greater_than_or_equal_to(a, b)) ==
                  (a >= b));
  }

  CATCH_TEST_CASE("number_comparators", "[product_types]")
  {
    check(0.0, 2.5);
    check(2.5, 1.5);
    check(1.5, 1.5);
  }
} // namespace number_comparators

namespace product_type_01
{
  // test ProductType

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    CATCH_REQUIRE(typeid(typename ProductType<T, U>::type) ==
                  typeid(CompareType));
    CATCH_REQUIRE(typeid(typename ProductType<T, U>::type) ==
                  typeid(T() * U()));
  }

  CATCH_TEST_CASE("product_type_01", "[product_types]")
  {
    // check product of scalars
    check<double, double, double>();
    check<float, double, double>();
    check<double, float, double>();

    check<int, int, int>();
    check<int, double, double>();
    check<double, int, double>();

    // check product with Tensor<1,dim>
    check<Tensor<1, 2, double>, double, Tensor<1, 2, double>>();
    check<Tensor<1, 2, float>, double, Tensor<1, 2, double>>();
    check<double, Tensor<1, 2, float>, Tensor<1, 2, double>>();

    // check product with Tensor<2,dim> (which is a different class)
    check<Tensor<2, 2, double>, double, Tensor<2, 2, double>>();
    check<Tensor<2, 2, float>, double, Tensor<2, 2, double>>();
    check<double, Tensor<2, 2, float>, Tensor<2, 2, double>>();

    // check product with std::complex. rather annoyingly, there is no
    // product between std::complex<double> and float, or the other way
    // around, so stay within the same type system
    check<std::complex<double>, double, std::complex<double>>();
    check<std::complex<float>, float, std::complex<float>>();
    check<Tensor<1, 2>,
          std::complex<double>,
          Tensor<1, 2, std::complex<double>>>();
    check<std::complex<double>,
          Tensor<1, 2>,
          Tensor<1, 2, std::complex<double>>>();
  }
} // namespace product_type_01

namespace product_type_01_symmetric
{
  // like _01 but for SymmetricTensor

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    CATCH_REQUIRE(typeid(typename ProductType<T, U>::type) ==
                  typeid(CompareType));
    CATCH_REQUIRE(typeid(typename ProductType<T, U>::type) ==
                  typeid(T() * U()));
  }

  CATCH_TEST_CASE("product_type_01_symmetric", "[product_types]")
  {
    // check product with SymmetricTensor<2,dim>
    check<SymmetricTensor<2, 2, double>,
          double,
          SymmetricTensor<2, 2, double>>();
    check<SymmetricTensor<2, 2, float>,
          double,
          SymmetricTensor<2, 2, double>>();
    check<double,
          SymmetricTensor<2, 2, float>,
          SymmetricTensor<2, 2, double>>();

    // check product with std::complex. rather annoyingly, there is no
    // product between std::complex<double> and float, or the other way
    // around, so stay within the same type system
    check<std::complex<double>, double, std::complex<double>>();
    check<std::complex<float>, float, std::complex<float>>();
    check<SymmetricTensor<2, 2>,
          std::complex<double>,
          SymmetricTensor<2, 2, std::complex<double>>>();
    check<std::complex<double>,
          SymmetricTensor<2, 2>,
          SymmetricTensor<2, 2, std::complex<double>>>();
  }
} // namespace product_type_01_symmetric

namespace product_type_02
{
  // test that the product between a tensor of rank 1 and a scalar
  // results a result type as expected

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
  }

  CATCH_TEST_CASE("product_type_02", "[product_types]")
  {
    // check product of scalars
    check<Tensor<1, 1, double>, double, Tensor<1, 1, double>>();
    check<double, Tensor<1, 1, double>, Tensor<1, 1, double>>();

    check<Tensor<1, 1, double>, float, Tensor<1, 1, double>>();
    check<float, Tensor<1, 1, double>, Tensor<1, 1, double>>();

    check<Tensor<1, 1, double>,
          std::complex<double>,
          Tensor<1, 1, std::complex<double>>>();
    check<std::complex<double>,
          Tensor<1, 1, double>,
          Tensor<1, 1, std::complex<double>>>();

    check<Tensor<1, 1, double>,
          std::complex<float>,
          Tensor<1, 1, std::complex<double>>>();
    check<std::complex<float>,
          Tensor<1, 1, double>,
          Tensor<1, 1, std::complex<double>>>();

    check<Tensor<1, 1, float>,
          std::complex<double>,
          Tensor<1, 1, std::complex<double>>>();
    check<std::complex<double>,
          Tensor<1, 1, float>,
          Tensor<1, 1, std::complex<double>>>();

    check<Tensor<1, 1, float>,
          std::complex<float>,
          Tensor<1, 1, std::complex<float>>>();
    check<std::complex<float>,
          Tensor<1, 1, float>,
          Tensor<1, 1, std::complex<float>>>();
  }
} // namespace product_type_02

namespace product_type_03
{
  // test that the product between a tensor of rank 2 and a scalar
  // results a result type as expected

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
  }

  CATCH_TEST_CASE("product_type_03", "[product_types]")
  {
    // check product of scalars
    check<Tensor<2, 1, double>, double, Tensor<2, 1, double>>();
    check<double, Tensor<2, 1, double>, Tensor<2, 1, double>>();

    check<Tensor<2, 1, double>, float, Tensor<2, 1, double>>();
    check<float, Tensor<2, 1, double>, Tensor<2, 1, double>>();

    check<Tensor<2, 1, double>,
          std::complex<double>,
          Tensor<2, 1, std::complex<double>>>();
    check<std::complex<double>,
          Tensor<2, 1, double>,
          Tensor<2, 1, std::complex<double>>>();

    check<Tensor<2, 1, double>,
          std::complex<float>,
          Tensor<2, 1, std::complex<double>>>();
    check<std::complex<float>,
          Tensor<2, 1, double>,
          Tensor<2, 1, std::complex<double>>>();

    check<Tensor<2, 1, float>,
          std::complex<double>,
          Tensor<2, 1, std::complex<double>>>();
    check<std::complex<double>,
          Tensor<2, 1, float>,
          Tensor<2, 1, std::complex<double>>>();

    check<Tensor<2, 1, float>,
          std::complex<float>,
          Tensor<2, 1, std::complex<float>>>();
    check<std::complex<float>,
          Tensor<2, 1, float>,
          Tensor<2, 1, std::complex<float>>>();
  }
} // namespace product_type_03

namespace product_type_03_symmetric
{
  // like _03 but for SymmetricTensor

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
    CATCH_REQUIRE(typeid(T() * U()) == typeid(CompareType));
  }

  CATCH_TEST_CASE("product_type_03_symmetric", "[product_types]")
  {
    // check product of scalars
    check<SymmetricTensor<2, 1, double>,
          double,
          SymmetricTensor<2, 1, double>>();
    check<double,
          SymmetricTensor<2, 1, double>,
          SymmetricTensor<2, 1, double>>();

    check<SymmetricTensor<2, 1, double>,
          float,
          SymmetricTensor<2, 1, double>>();
    check<float,
          SymmetricTensor<2, 1, double>,
          SymmetricTensor<2, 1, double>>();

    check<SymmetricTensor<2, 1, double>,
          std::complex<double>,
          SymmetricTensor<2, 1, std::complex<double>>>();
    check<std::complex<double>,
          SymmetricTensor<2, 1, double>,
          SymmetricTensor<2, 1, std::complex<double>>>();

    check<SymmetricTensor<2, 1, double>,
          std::complex<float>,
          SymmetricTensor<2, 1, std::complex<double>>>();
    check<std::complex<float>,
          SymmetricTensor<2, 1, double>,
          SymmetricTensor<2, 1, std::complex<double>>>();

    check<SymmetricTensor<2, 1, float>,
          std::complex<double>,
          SymmetricTensor<2, 1, std::complex<double>>>();
    check<std::complex<double>,
          SymmetricTensor<2, 1, float>,
          SymmetricTensor<2, 1, std::complex<double>>>();

    check<SymmetricTensor<2, 1, float>,
          std::complex<float>,
          SymmetricTensor<2, 1, std::complex<float>>>();
    check<std::complex<float>,
          SymmetricTensor<2, 1, float>,
          SymmetricTensor<2, 1, std::complex<float>>>();
  }
} // namespace product_type_03_symmetric

namespace product_type_05
{
  // test that ProductType<double,double> can be resolved. same for
  // ProductType<std::complex<double>,std::complex<double> >

  template <typename T, typename U, typename CompareType>
  void
  check()
  {
    AssertThrow(typeid(typename ProductType<T, U>::type) == typeid(CompareType),
                ExcInternalError());
    AssertThrow(typeid(typename ProductType<T, U>::type) == typeid(T() * U()),
                ExcInternalError());
  }

  DEAL_II_OUTPUT_TEST_CASE("product_type_05", "[product_types]")
  {
    check<double, double, double>();
    deallog << ProductType<double, double>::type(2.345) *
                 ProductType<double, double>::type(3.456)
            << ' ' << ProductType<double, double>::type(2.345 * 3.456)
            << std::endl;

    check<std::complex<double>, std::complex<double>, std::complex<double>>();
    deallog
      << (ProductType<std::complex<double>, std::complex<double>>::type(2.345,
                                                                        1.23) *
          ProductType<std::complex<double>, std::complex<double>>::type(3.456,
                                                                        2.45))
      << ' '
      << (ProductType<std::complex<double>, std::complex<double>>::type(
           std::complex<double>(2.345, 1.23) *
           std::complex<double>(3.456, 2.45)))
      << std::endl;

    deallog << "OK" << std::endl;
  }
} // namespace product_type_05

// Test that mixed floating point type multiplications with std::complex
// are possible.
CATCH_TEST_CASE("product_type_06", "[product_types]")
{
  CATCH_REQUIRE((double() * std::complex<float>()) == std::complex<double>());
  CATCH_REQUIRE((std::complex<float>() * double()) == std::complex<double>());

  CATCH_REQUIRE((float() * std::complex<double>()) == std::complex<double>());
  CATCH_REQUIRE((std::complex<double>() * float()) == std::complex<double>());

  CATCH_REQUIRE((std::complex<double>() * std::complex<float>()) ==
                std::complex<double>());
  CATCH_REQUIRE((std::complex<float>() * std::complex<double>()) ==
                std::complex<double>());
}


#ifdef DEBUG
// test that the product between a tensor and an integer behaves just
// like that of the tensor and the integer-converted-to-double

CATCH_TEST_CASE("product_type_04", "[product_types]")
{
  // try it for a rank-1 tensor
  {
    Tensor<1, 3> t;
    t[0] = 1.23456;
    t[1] = 2.46802;
    t[2] = 3.69258;
    CATCH_REQUIRE(7 * t == 7.0 * t);
    CATCH_REQUIRE(t * 7 == t * 7.0);
    CATCH_REQUIRE(t * 7 == 7 * t);
    CATCH_REQUIRE((t * 7 - (t + t + t + t + t + t + t)).norm() < 1e-12);
  }

  // now also try it for a rank-2 tensor (higher rank tensors are
  // composed of lower-rank tensors)
  {
    Tensor<2, 2> t;
    t[0][0] = 1.23456;
    t[0][1] = 7.87965;
    t[1][0] = 2.64686;
    t[1][1] = 3.35792;
    CATCH_REQUIRE(7 * t == 7.0 * t);
    CATCH_REQUIRE(t * 7 == t * 7.0);
    CATCH_REQUIRE(t * 7 == 7 * t);
    CATCH_REQUIRE((t * 7 - (t + t + t + t + t + t + t)).norm() < 1e-12);
  }
}
#endif


#ifdef DEBUG
// test that the product between a symmetric tensor and an integer behaves just
// like that of the tensor and the integer-converted-to-double

CATCH_TEST_CASE("product_type_04_symmetric", "[product_types]")
{
  {
    SymmetricTensor<2, 2> t;
    t[0][0] = 1.23456;
    t[0][1] = 7.87965;
    t[1][1] = 3.35792;
    CATCH_REQUIRE(7 * t == 7.0 * t);
    CATCH_REQUIRE(t * 7 == t * 7.0);
    CATCH_REQUIRE(t * 7 == 7 * t);
    CATCH_REQUIRE((t * 7 - (t + t + t + t + t + t + t)).norm() < 1e-12);
  }
}
#endif
