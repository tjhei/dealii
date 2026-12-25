// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2006 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/signaling_nan.h>
#include <deal.II/base/table.h>
#include <deal.II/base/tensor.h>

#include <deal.II/lac/vector.h>

#include <cfenv>
#include <limits>
#include <typeinfo>

#include "../catch_output.h"

namespace number_traits_complex
{
  // check numbers::NumberTraits for real data types

  // replace type names found on MAC OS
  std::string
  cleanup_type(const std::string &in)
  {
    std::string ret = in;
    ret =
      Utilities::replace_in_string(ret, "NSt3__17complexIfEE", "St7complexIfE");
    ret =
      Utilities::replace_in_string(ret, "NSt3__17complexIdEE", "St7complexIdE");
    ret =
      Utilities::replace_in_string(ret, "NSt3__17complexIeEE", "St7complexIeE");
    return ret;
  }

  template <typename number>
  void
  check(const number &x)
  {
    deallog << "typeid(x).name() = " << cleanup_type(typeid(x).name())
            << std::endl;

    deallog << "typeid(NumberTraits<number>::real_type).name() = "
            << typeid(typename numbers::NumberTraits<number>::real_type).name()
            << std::endl;

    deallog << numbers::NumberTraits<number>::conjugate(x) << std::endl;

    deallog << numbers::NumberTraits<number>::abs_square(x) << std::endl;

    deallog << numbers::NumberTraits<number>::abs(x) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("number_traits_complex", "[number_traits]")
  {
    deallog << std::setprecision(3);

    check(std::complex<float>(1.5, 2.5));
    check(std::complex<float>(-1.5, -2.5));

    check(std::complex<double>(1.5, 2.5));
    check(std::complex<double>(-1.5, -2.5));

    check(std::complex<long double>(1.5, 2.5));
    check(std::complex<long double>(-1.5, -2.5));
  }
} // namespace number_traits_complex

namespace number_traits_real
{
  // check numbers::NumberTraits for real data types

  template <typename number>
  void
  check(const number &x)
  {
    deallog << "typeid(x).name() = " << typeid(x).name() << std::endl;

    deallog << "typeid(NumberTraits<number>::real_type).name() = "
            << typeid(typename numbers::NumberTraits<number>::real_type).name()
            << std::endl;

    deallog << numbers::NumberTraits<number>::conjugate(x) << std::endl;

    deallog << numbers::NumberTraits<number>::abs_square(x) << std::endl;

    deallog << numbers::NumberTraits<number>::abs(x) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("number_traits_real", "[number_traits]")
  {
    deallog << std::setprecision(3);

    check((float)1.5);
    check((float)-1.5);

    check((double)1.5);
    check((double)-1.5);

    check((long double)1.5);
    check((long double)-1.5);
  }
} // namespace number_traits_real

namespace scalar_01
{
  // check Tensor<0,dim>

  template <typename U, typename V>
  void
  compare(const U &u, const V &v)
  {
    CATCH_REQUIRE(static_cast<double>(u) == static_cast<double>(v));
  }

  CATCH_TEST_CASE("scalar_01", "[number_traits]")
  {
    using T = Tensor<0, 1>;
    T t1(13.), t2(42);

    compare(T(), 0.);
    compare(T(13.), 13.);
    compare(T(t1), 13.);
    compare(static_cast<double>(t1), 13.);
    compare(static_cast<double &>(t1), 13.);
    compare((T() = t1), 13.);
    {
      T t;
      t = 13.;
      compare(t, 13.);
    }
    compare((t1 == t1), true);
    compare((t1 == t2), false);
    compare((t1 != t2), true);
    compare((t1 != t1), false);
    compare((T() += t1), t1);
    compare((T() -= t1), -t1);
    compare(T(13.) *= 3., 39.);
    compare(T(39) /= 3., 13.);
    compare((t1 * t2), 13 * 42);
    compare((t1 + t2), 13 + 42);
    compare((t1 - t2), 13 - 42);
    compare(-t1, -13.);
    compare(T(-12).norm(), 12.);
    compare(T(-12).norm_square(), 12 * 12.);

    t1.clear();
    compare(t1, 0.);
  }
} // namespace scalar_01

namespace signaling_nan_derivative_form
{
  // check numbers::signaling_nan<DerivativeForm>
  //
  // the test only checks that the function can be called. It would have
  // been nicer to output the tensors (which would also verify the
  // correct output type, as well as that indeed *each* element is
  // correctly filled), but outputting a sNaN triggers a floating point
  // exception as well

  template <typename T>
  void
  check()
  {
    numbers::signaling_nan<DerivativeForm<1, 2, 3, T>>();
    numbers::signaling_nan<DerivativeForm<2, 2, 2, T>>();
  }

  CATCH_TEST_CASE("signaling_nan_derivative_form", "[number_traits]")
  {
    CATCH_REQUIRE_NOTHROW(check<float>());
    CATCH_REQUIRE_NOTHROW(check<double>());
  }
} // namespace signaling_nan_derivative_form

namespace signaling_nan_point
{
  // check numbers::signaling_nan<Point>
  //
  // the test only checks that the function can be called. It would have
  // been nicer to output the tensors (which would also verify the
  // correct output type, as well as that indeed *each* element is
  // correctly filled), but outputting a sNaN triggers a floating point
  // exception as well

  template <typename T>
  void
  check()
  {
    numbers::signaling_nan<Point<1, T>>();
    numbers::signaling_nan<Point<2, T>>();
    numbers::signaling_nan<Point<3, T>>();
  }

  CATCH_TEST_CASE("signaling_nan_point", "[number_traits]")
  {
    CATCH_REQUIRE_NOTHROW(check<float>());
    CATCH_REQUIRE_NOTHROW(check<double>());
  }
} // namespace signaling_nan_point

namespace signaling_nan_symmetric_tensor
{
  // check numbers::signaling_nan<SymmetricTensor>
  //
  // the test only checks that the function can be called. It would have
  // been nicer to output the tensors (which would also verify the
  // correct output type, as well as that indeed *each* element is
  // correctly filled), but outputting a sNaN triggers a floating point
  // exception as well

  template <typename T>
  void
  check()
  {
    numbers::signaling_nan<SymmetricTensor<2, 2, T>>();
    numbers::signaling_nan<SymmetricTensor<4, 2, T>>();
  }

  CATCH_TEST_CASE("signaling_nan_symmetric_tensor", "[number_traits]")
  {
    CATCH_REQUIRE_NOTHROW(check<float>());
    CATCH_REQUIRE_NOTHROW(check<double>());
  }
} // namespace signaling_nan_symmetric_tensor

namespace signaling_nan_table
{
  // check Table<2,double> with elements numbers::signaling_nan<double>
  //
  // the test only checks that the function can be called. It would have
  // been nicer to output the tensors (which would also verify the
  // correct output type, as well as that indeed *each* element is
  // correctly filled), but outputting a sNaN triggers a floating point
  // exception as well

  template <typename T>
  void
  check()
  {
    Table<2, T> t;

    t.reinit(2, 3);
    t.fill(numbers::signaling_nan<T>());
  }

  CATCH_TEST_CASE("signaling_nan_table", "[number_traits]")
  {
    CATCH_REQUIRE_NOTHROW(check<float>());
    CATCH_REQUIRE_NOTHROW(check<double>());
  }
} // namespace signaling_nan_table

namespace signaling_nan_tensor
{
  // check numbers::signaling_nan<Tensor>
  //
  // the test only checks that the function can be called. It would have
  // been nicer to output the tensors (which would also verify the
  // correct output type, as well as that indeed *each* element is
  // correctly filled), but outputting a sNaN triggers a floating point
  // exception as well

  template <typename T>
  void
  check()
  {
    numbers::signaling_nan<Tensor<1, 2, T>>();
    numbers::signaling_nan<Tensor<2, 2, T>>();
    numbers::signaling_nan<Tensor<3, 2, T>>();
  }

  CATCH_TEST_CASE("signaling_nan_tensor", "[number_traits]")
  {
    CATCH_REQUIRE_NOTHROW(check<float>());
    CATCH_REQUIRE_NOTHROW(check<double>());
  }
} // namespace signaling_nan_tensor
