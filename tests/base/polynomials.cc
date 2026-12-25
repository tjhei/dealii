// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2001 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/polynomial.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/lac/full_matrix.h>

#include <iostream>

#include "../catch_output.h"

namespace polynomial1d
{
  // just output a lot of information about various classes implementing
  // 1d-polynomials, to make sure that all changes we make to these classes
  // do not change the results of these classes.

  using namespace Polynomials;

  double
  scalar_product(const Polynomial<double> &p1, const Polynomial<double> &p2)
  {
    unsigned int degree = (p1.degree() + p2.degree()) / 2 + 1;
    QGauss<1>    gauss(degree);

    double sum = 0.;
    for (unsigned int i = 0; i < gauss.size(); ++i)
      {
        double x  = gauss.point(i)[0];
        double P1 = p1.value(x);
        double P2 = p2.value(x);
        sum += gauss.weight(i) * P1 * P2;
      }
    return sum;
  }

  void
  polynomial_arithmetic()
  {
    std::vector<double> c1(4);
    c1[0] = 2;
    c1[1] = 3;
    c1[2] = 5;
    c1[3] = 4;
    Polynomial<double> p1(c1);

    std::vector<double> c2(3);
    c2[0] = .4;
    c2[1] = .7;
    c2[2] = -1.3;
    Polynomial<double> p2(c2);
    Monomial<double>   p3(5);
    deallog << "P1" << std::endl;
    p1.print(deallog.get_file_stream());
    deallog << "P2" << std::endl;
    p2.print(deallog.get_file_stream());
    p1 += p2;
    deallog << "P1+P2" << std::endl;
    p1.print(deallog.get_file_stream());
    p2 += p1;
    deallog << "P1+2P2" << std::endl;
    p2.print(deallog.get_file_stream());
    deallog << "P1+P2+x^5" << std::endl;
    p1 += p3;
    p1.print(deallog.get_file_stream());
    p1 *= 2.;
    deallog << "*2" << std::endl;
    p1.print(deallog.get_file_stream());
    deallog << "*P2" << std::endl;
    p2 *= p1;
    p2.print(deallog.get_file_stream());

    for (unsigned int i = 0; i < 7; ++i)
      {
        deallog << "derive" << std::endl;
        p1 = p1.derivative();
        p1.print(deallog.get_file_stream());
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial1d", "[polynomials]")
  {
    polynomial_arithmetic();

    std::vector<Polynomial<double>> p;
    std::vector<Polynomial<double>> q;

    deallog << "Legendre" << std::endl;

    for (unsigned int i = 0; i < 12; ++i)
      {
        p.push_back(Legendre(i));
      }

    for (unsigned int i = 0; i < p.size(); ++i)
      for (unsigned int j = 0; j <= i; ++j)
        deallog << 'P' << i << " * P" << j << " = "
                << scalar_product(p[i], p[j]) << std::endl;

    deallog << "LagrangeEquidistant" << std::endl;

    p.clear();
    for (unsigned int i = 0; i < 6; ++i)
      {
        p.push_back(LagrangeEquidistant(6, i));
        q.push_back(LagrangeEquidistant(6, i));
      }

    // We add 1.0001 because of bugs in
    // the ostream classes
    for (unsigned int i = 0; i < p.size(); ++i)
      for (unsigned int j = 0; j < p.size(); ++j)
        deallog << 'P' << i << "(x" << j
                << ") = " << p[i].value((double)j / p.size()) + 1.0001
                << std::endl;

    for (unsigned int i = 0; i < p.size(); ++i)
      {
        q[i].scale(.5);
        for (unsigned int j = 0; j < p.size(); ++j)
          {
            double x = (double)j / p.size();
            if (std::fabs(q[i].value(2. * x) - p[i].value(x)) > 1.e-15)
              deallog << "Polynomial " << i << ": Values q(" << 2. * x
                      << ") and p(" << x
                      << ") differ after scale: " << q[i].value(2. * x)
                      << " != " << p[i].value(x) << std::endl;
          }
        q[i].shift((double)1.);
        for (unsigned int j = 0; j < p.size(); ++j)
          {
            double x    = (double)j / p.size();
            double diff = std::fabs(q[i].value(2. * x - 1.) - p[i].value(x));
            if (diff > 1.e-13)
              deallog << "Polynomial " << i << ": Values q(" << 2. * x - 1.
                      << ") and p(" << x << ") differ by 10^"
                      << std::log(diff) / std::log(10.)
                      << " after shift: " << q[i].value(2. * x - 1.)
                      << " != " << p[i].value(x) << std::endl;
          }
      }

    deallog << "Hierarchical" << std::endl;

    p.clear();
    for (unsigned int i = 0; i < 12; ++i)
      {
        p.push_back(Hierarchical(i));
      }

    for (unsigned int i = 0; i < p.size(); ++i)
      {
        deallog << "N0(P" << i << ')' << " = " << p[i].value(0.) << std::endl;
      }

    for (unsigned int i = 0; i < p.size(); ++i)
      {
        deallog << "N1(P" << i << ')' << " = " << p[i].value(1.) << std::endl;
      }

    std::vector<double> values(p.size());

    for (unsigned int j = 2; j < p.size(); ++j)
      {
        double factor = 1.;
        for (unsigned int k = 0; k < j; ++k)
          factor /= 2. * (j - k);

        for (unsigned int i = 0; i < p.size(); ++i)
          {
            p[i].value(.5, values);
            deallog << 'N' << j << "(P" << i << ')' << " = "
                    << values[j] * factor << std::endl;
          }
      }
  }
} // namespace polynomial1d

namespace polynomial_hermite_interpolation
{
  using namespace Polynomials;

  void
  plot(const std::vector<Polynomial<double>> &polynomials)
  {
    LogStream::Prefix("plot");
    const unsigned int n = 8;
    for (unsigned int i = 0; i <= n; ++i)
      {
        const double x = 1. * i / n;
        deallog << x;
        for (unsigned int p = 0; p < polynomials.size(); ++p)
          deallog << '\t' << polynomials[p].value(x);
        deallog << std::endl;
      }
  }

  void
  interpolation_conditions(const std::vector<Polynomial<double>> &polynomials)
  {
    std::vector<double> values(2);
    for (unsigned int i = 0; i < polynomials.size(); ++i)
      {
        polynomials[i].value(0., values);
        deallog << i << "\t 0:\t" << values[0] << '\t' << values[1]
                << std::endl;
        polynomials[i].value(1., values);
        deallog << i << "\t 1:\t" << values[0] << '\t' << values[1]
                << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_hermite_interpolation", "[polynomials]")
  {
    interpolation_conditions(HermiteInterpolation::generate_complete_basis(6));
    plot(HermiteInterpolation::generate_complete_basis(6));
  }
} // namespace polynomial_hermite_interpolation

namespace polynomial_hermite_like
{
  using namespace Polynomials;

  void
  plot(const std::vector<Polynomial<double>> &polynomials)
  {
    LogStream::Prefix("plot");
    const unsigned int n = 8;
    for (unsigned int i = 0; i <= n; ++i)
      {
        const double x = 1. * i / n;
        deallog << x;
        for (unsigned int p = 0; p < polynomials.size(); ++p)
          deallog << '\t' << polynomials[p].value(x);
        deallog << std::endl;
      }
  }

  void
  interpolation_conditions(const std::vector<Polynomial<double>> &polynomials)
  {
    std::vector<double> values(2);
    for (unsigned int i = 0; i < polynomials.size(); ++i)
      {
        polynomials[i].value(0., values);
        deallog << i << "\t 0:\t" << values[0] << '\t' << values[1]
                << std::endl;
        polynomials[i].value(1., values);
        deallog << i << "\t 1:\t" << values[0] << '\t' << values[1]
                << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_hermite_like", "[polynomials]")
  {
    deallog << "degree 1" << std::endl;
    plot(HermiteLikeInterpolation::generate_complete_basis(1));
    deallog << std::endl << "degree 2" << std::endl;
    plot(HermiteLikeInterpolation::generate_complete_basis(2));
    deallog << std::endl << "degree 3" << std::endl;
    interpolation_conditions(
      HermiteLikeInterpolation::generate_complete_basis(3));
    plot(HermiteLikeInterpolation::generate_complete_basis(3));
    deallog << std::endl << "degree 4" << std::endl;
    interpolation_conditions(
      HermiteLikeInterpolation::generate_complete_basis(4));
    plot(HermiteLikeInterpolation::generate_complete_basis(4));
    deallog << std::endl << "degree 6" << std::endl;
    interpolation_conditions(
      HermiteLikeInterpolation::generate_complete_basis(6));
    plot(HermiteLikeInterpolation::generate_complete_basis(6));
    deallog << std::endl << "degree 9" << std::endl;
    interpolation_conditions(
      HermiteLikeInterpolation::generate_complete_basis(9));
    plot(HermiteLikeInterpolation::generate_complete_basis(9));
  }
} // namespace polynomial_hermite_like

// Check the mass matrix of the HermiteLikeInterpolation
DEAL_II_OUTPUT_TEST_CASE("polynomial_hermite_like_mass_1d", "[polynomials]")
{
  for (unsigned int degree = 1; degree < 11; ++degree)
    {
      auto poly =
        Polynomials::HermiteLikeInterpolation::generate_complete_basis(degree);
      QGauss<1>          quad(degree + 1);
      FullMatrix<double> mat(degree + 1, degree + 1);
      for (unsigned int i = 0; i < degree + 1; ++i)
        for (unsigned int j = 0; j < degree + 1; ++j)
          {
            double sum = 0;
            for (unsigned int q = 0; q < quad.size(); ++q)
              sum += poly[i].value(quad.point(q)[0]) *
                     poly[j].value(quad.point(q)[0]) * quad.weight(q);
            if (std::abs(sum) > 1e-15)
              mat(i, j) = sum;
          }

      deallog << "Mass matrix degree " << degree << std::endl;
      mat.print_formatted(deallog.get_file_stream());
      deallog << std::endl;
    }
}
