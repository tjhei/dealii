// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2016 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/derivative_form.h>

#include <boost/type_traits.hpp>

#include <complex>

#ifdef DEAL_II_TRILINOS_WITH_SACADO
#  include "Sacado.hpp"
#endif

#include "../catch_output.h"

namespace derivative_form_initialization
{
  // Verify that DerivativeForm can be initialized from a
  // Tensor<1,dim,Tensor<order,spacedim>. We used to have a bug where the
  // copy constructor offered Tensor<order,dim,Tensor<1,spacedim> instead,
  // but that was just wrong.

  template <typename Number>
  void
  test()
  {
    // Choose orders and dimensions so that they are all not equal:
    constexpr int order    = 2;
    constexpr int dim      = 1;
    constexpr int spacedim = 3;

    Tensor<order, dim, Number> inner;
    inner[0][0] = 1;
    Tensor<1, spacedim, Tensor<order, dim, Number>> t;
    t[0] = t[1] = t[2] = inner;

    const DerivativeForm<order, dim, spacedim, Number> d(t);

    deallog << "norm: " << d.norm() << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_form_initialization",
                           "[derivative_forms]")
  {
    deallog << "testing float" << std::endl;
    test<float>();

    deallog << "testing double" << std::endl;
    test<double>();
  }
} // namespace derivative_form_initialization

namespace derivative_form_trivial_copy
{
  // Verify that DerivativeForm is trivially copyable.

  // TODO not all compilers that support enough of a subset of C++11 to compile
  // the library (notably GCC 4.8) implement std::is_trivially_copyable. At some
  // point in the future we should use that instead of the boost equivalent.

  template <typename Number>
  void
  test()
  {
    deallog << "DerivativeForm<1, 2, 2> is trivially copyable: "
            << boost::has_trivial_copy<DerivativeForm<1, 2, 2, Number>>::value
            << std::endl;
    deallog << "DerivativeForm<2, 2, 2> is trivially copyable: "
            << boost::has_trivial_copy<DerivativeForm<2, 2, 2, Number>>::value
            << std::endl;
    deallog << "DerivativeForm<2, 2, 3> is trivially copyable: "
            << boost::has_trivial_copy<DerivativeForm<2, 2, 3, Number>>::value
            << std::endl;
    deallog << "DerivativeForm<2, 3, 3> is trivially copyable: "
            << boost::has_trivial_copy<DerivativeForm<2, 3, 3, Number>>::value
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_form_trivial_copy", "[derivative_forms]")
  {
    deallog << std::boolalpha;
    deallog << "testing float" << std::endl;
    test<float>();

    deallog << "testing double" << std::endl;
    test<double>();

    deallog << "testing std::complex<float>" << std::endl;
    test<std::complex<float>>();

    deallog << "testing std::complex<double>" << std::endl;
    test<std::complex<double>>();
  }
} // namespace derivative_form_trivial_copy

namespace derivative_forms_02
{
  // exercise DerivativeForm::norm()

  template <int dim, int spacedim>
  void
  test()
  {
    DerivativeForm<1, dim, spacedim> dF;
    double                           dF_norm_sqr = 0;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          dF[i][j] = (i + 2 * j + 1);
          dF_norm_sqr += (i + 2 * j + 1) * (i + 2 * j + 1);
        }

    DerivativeForm<2, dim, spacedim> ddF;
    double                           ddF_norm_sqr = 0;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          {
            ddF[i][j][k] = (i + 2 * j + 3 * k + 1);
            ddF_norm_sqr += (i + 2 * j + 3 * k + 1) * (i + 2 * j + 3 * k + 1);
          }

    // output the norms of these objects
    deallog << "||dF||: " << dF.norm() << std::endl;
    deallog << "||ddF||: " << ddF.norm() << std::endl;

    Assert(std::fabs(dF.norm() - std::sqrt(dF_norm_sqr)) < 1e-12,
           ExcInternalError());
    Assert(std::fabs(ddF.norm() - std::sqrt(ddF_norm_sqr)) < 1e-12,
           ExcInternalError());
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_forms_02", "[derivative_forms]")
  {
    test<1, 1>();
    test<1, 2>();
    test<1, 3>();
    test<2, 2>();
    test<2, 3>();
    test<3, 3>();
  }
} // namespace derivative_forms_02

namespace derivative_forms_03
{
  // exercise DerivativeForm::norm() for complex data types

  template <int dim, int spacedim>
  void
  test()
  {
    DerivativeForm<1, dim, spacedim, std::complex<double>> dF;
    double                                                 dF_norm_sqr = 0;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          dF[i][j] = std::complex<double>(i + 2 * j + 1, i + 2 * j + 1);
          dF_norm_sqr += (i + 2 * j + 1) * (i + 2 * j + 1) * 2;
        }

    DerivativeForm<2, dim, spacedim, std::complex<double>> ddF;
    double                                                 ddF_norm_sqr = 0;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          {
            ddF[i][j][k] = std::complex<double>(i + 2 * j + 3 * k + 1,
                                                i + 2 * j + 3 * k + 1);
            ddF_norm_sqr +=
              (i + 2 * j + 3 * k + 1) * (i + 2 * j + 3 * k + 1) * 2;
          }

    // output the norms of these objects
    deallog << "||dF||: " << dF.norm() << std::endl;
    deallog << "||ddF||: " << ddF.norm() << std::endl;

    Assert(std::fabs(dF.norm() - std::sqrt(dF_norm_sqr)) < 1e-12,
           ExcInternalError());
    Assert(std::fabs(ddF.norm() - std::sqrt(ddF_norm_sqr)) < 1e-12,
           ExcInternalError());
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_forms_03", "[derivative_forms]")
  {
    test<1, 1>();
    test<1, 2>();
    test<1, 3>();
    test<2, 2>();
    test<2, 3>();
    test<3, 3>();
  }
} // namespace derivative_forms_03

namespace derivative_forms_04
{
  // exercise DerivativeForm::norm() for complex data types

  template <int dim, int spacedim>
  void
  test()
  {
    DerivativeForm<1, dim, spacedim, std::complex<double>> dF;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          dF[i][j] = std::complex<double>(i + 2 * j + 1, i + 2 * j + 1);
        }

    // output the determinants of these objects
    deallog << "det(dF): " << dF.determinant().real() << ' '
            << dF.determinant().imag() << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_forms_04", "[derivative_forms]")
  {
    test<1, 1>();
    test<1, 2>();
    test<1, 3>();
    test<2, 2>();
    test<2, 3>();
    test<3, 3>();
  }
} // namespace derivative_forms_04

namespace derivative_forms_05
{
  // test operator<< for DerivativeForm

  template <int dim, int spacedim>
  void
  test()
  {
    DerivativeForm<1, dim, spacedim> dF;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        dF[i][j] = (i + 2 * j + 1);

    DerivativeForm<2, dim, spacedim> ddF;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          ddF[i][j][k] = (i + 2 * j + 3 * k + 1);

    // output the norms of these objects
    deallog << "dF : " << dF << std::endl;
    deallog << "ddF: " << ddF << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_forms_05", "[derivative_forms]")
  {
    test<1, 1>();
    test<1, 2>();
    test<1, 3>();
    test<2, 2>();
    test<2, 3>();
    test<3, 3>();
  }
} // namespace derivative_forms_05


#ifdef DEAL_II_TRILINOS_WITH_SACADO
namespace test_derivative_forms_01
{
  // Compute the derivative of F: R^dim -> R^spacedim
  // We construct the function F_i, i=[0,spacedim)
  // and we compute the first and second derivatives using
  // Sacado

  using Sdouble  = typename Sacado::Fad::DFad<double>;
  using SSdouble = typename Sacado::Fad::DFad<Sdouble>;

  template <int dim, int spacedim>
  void
  test()
  {
    Tensor<1, dim, SSdouble> x;
    for (unsigned int j = 0; j < dim; ++j)
      {
        // This is for the first derivative
        Sdouble jv = numbers::PI * (j + 1) / 2.0;
        jv.diff(j, dim);
        // Now the second
        x[j] = jv;
        x[j].diff(j, dim);
      }

    Tensor<1, spacedim, SSdouble> F;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        F[i] += std::sin(x[j] + numbers::PI * i / 2);

    DerivativeForm<1, dim, spacedim, Sdouble> dF;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        dF[i][j] = F[i].dx(j);

    DerivativeForm<2, dim, spacedim, double> ddF;
    for (unsigned int i = 0; i < spacedim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          ddF[i][j][k] = dF[i][j].dx(k);

    deallog << "dim = " << dim << ", spacedim = " << spacedim << std::endl;
    deallog << "x  : " << x << std::endl;
    for (unsigned int i = 0; i < spacedim; ++i)
      deallog << "F[" << i << "] : " << F[i] << std::endl;
    for (unsigned int i = 0; i < spacedim; ++i)
      deallog << "dF[" << i << "] : " << dF[i] << std::endl;
    for (unsigned int i = 0; i < spacedim; ++i)
      deallog << "ddF[" << i << "] : " << ddF[i] << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("derivative_forms_01", "[derivative_forms]")
  {
    test<1, 1>();
    test<1, 2>();
    test<1, 3>();
    test<2, 2>();
    test<2, 3>();
    test<3, 3>();
  }
} // namespace test_derivative_forms_01
#endif
