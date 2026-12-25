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

#include <deal.II/base/polynomial.h>
#include <deal.II/base/polynomial_space.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor_product_polynomials.h>

#include <deal.II/lac/full_matrix.h>

#include <iostream>
#include <vector>
#ifdef DEAL_II_WITH_LAPACK
#  include <deal.II/lac/lapack_full_matrix.h>
#endif

#include "../catch_output.h"

namespace polynomial_jacobi
{
  // check jacobi_polynomial_value and jacobi_polynomial_roots

  using namespace Polynomials;

  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi", "[polynomial_bases]")
  {
    deallog.precision(10);

    for (int alpha = 0; alpha < 3; ++alpha)
      for (int beta = 0; beta < 3; ++beta)
        for (unsigned int degree = 0; degree < 40; ++degree)
          {
            deallog << "Jacobi_" << degree << "^(" << alpha << ',' << beta
                    << ") at 0.3: "
                    << jacobi_polynomial_value(degree, alpha, beta, 0.3)
                    << std::endl;

            deallog << "Roots: ";
            std::vector<double> roots =
              jacobi_polynomial_roots<double>(degree, alpha, beta);

            // assert that roots are increasing
            for (unsigned int i = 1; i < roots.size(); ++i)
              Assert(roots[i] > roots[i - 1], ExcInternalError());
            Assert(roots.size() == 0 || roots.front() > -1.,
                   ExcInternalError());
            Assert(roots.size() == 0 || roots.back() < 1., ExcInternalError());

            for (unsigned int i = 0; i < roots.size(); ++i)
              deallog << roots[i] << ' ';
            deallog << std::endl << std::endl;
          }
  }
} // namespace polynomial_jacobi

namespace polynomial_jacobi_derivative
{
  // check jacobi_polynomial_derivative by approximating the derivative with a
  // finite difference stencil

  using namespace Polynomials;

  double
  get_finite_difference_first_derivative(const double       h,
                                         const unsigned int degree,
                                         const int          alpha,
                                         const int          beta,
                                         const double       x,
                                         const bool         rescale)
  {
    const double deriv =
      (jacobi_polynomial_value(degree, alpha, beta, x + h, rescale) -
       jacobi_polynomial_value(degree, alpha, beta, x - h, rescale)) /
      (2.0 * h);
    return deriv;
  }

  double
  get_finite_difference_second_derivative(const double       h,
                                          const unsigned int degree,
                                          const int          alpha,
                                          const int          beta,
                                          const double       x,
                                          const bool         rescale)
  {
    const double deriv =
      (jacobi_polynomial_value(degree, alpha, beta, x + h, rescale) -
       2.0 * jacobi_polynomial_value(degree, alpha, beta, x, rescale) +
       jacobi_polynomial_value(degree, alpha, beta, x - h, rescale)) /
      (h * h);
    return deriv;
  }

  void
  test(const double tol)
  {
    for (int alpha = 0; alpha < 3; ++alpha)
      for (int beta = 0; beta < 3; ++beta)
        for (unsigned int degree = 0; degree < 6; ++degree)
          for (const double x : {0.3, 1.0 / 3.0, 0.75})
            for (const bool rescale : {true, false})
              {
                deallog << "Jacobi_" << degree << "^(" << alpha << ',' << beta
                        << ")(" << x << ") ";

                // 0th derivative which should return the value
                const double deriv_0 = jacobi_polynomial_kth_derivative(
                  0, degree, alpha, beta, x, rescale);
                const double value =
                  jacobi_polynomial_value(degree, alpha, beta, x, rescale);

                if (std::abs(deriv_0 - value) < tol)
                  deallog << "ok ";
                else
                  deallog << "0th derivative is: " << deriv_0
                          << " while value is: " << value
                          << " giving an error of  "
                          << std::abs(deriv_0 - value) << std::endl;

                // first derivative
                const double deriv =
                  jacobi_polynomial_derivative(degree, alpha, beta, x, rescale);
                const double deriv_approx =
                  get_finite_difference_first_derivative(
                    tol, degree, alpha, beta, x, rescale);

                if (std::abs(deriv - deriv_approx) < tol)
                  deallog << "ok ";
                else
                  deallog << "derivative is: " << deriv
                          << " while finite difference is: " << deriv_approx
                          << " giving an error of  "
                          << std::abs(deriv - deriv_approx) << std::endl;

                // second derivative
                const double second_deriv = jacobi_polynomial_kth_derivative(
                  2, degree, alpha, beta, x, rescale);

                // derivative approximation is 2nd order, so choose somewhat
                // larger h to avoid running into cancellation issues
                const double second_deriv_approx =
                  get_finite_difference_second_derivative(
                    4 * tol, degree, alpha, beta, x, rescale);

                if (std::abs(second_deriv - second_deriv_approx) < tol)
                  deallog << "ok ";
                else
                  deallog << "2nd derivative is: " << second_deriv
                          << " while finite difference is: "
                          << second_deriv_approx << " giving an error of "
                          << std::abs(second_deriv - second_deriv_approx)
                          << std::endl;
                deallog << std::endl;
              }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi_derivative", "[polynomial_bases]")
  {
    deallog.precision(10);

    const double tol = 1e-5;

    test(tol);
  }
} // namespace polynomial_jacobi_derivative

namespace polynomial_jacobi_homogenized
{
  // check jacobi_polynomial_homogenized_value by comparing it to its definition

  using namespace Polynomials;

  void
  test()
  {
    for (int alpha = 0; alpha < 3; ++alpha)
      for (int beta = 0; beta < 3; ++beta)
        for (unsigned int degree = 0; degree < 6; ++degree)
          for (const double x : {0.3, 1.0 / 3.0, 0.75})
            for (const double s : {0.3, 1.0 / 3.0, 0.75})
              {
                deallog << "Jacobi_homogenized_" << degree << "^(" << alpha
                        << ',' << beta << ")(" << x << "," << s << ") ";

                // get the value
                const double value = jacobi_polynomial_homogenized_value(
                  degree, alpha, beta, x, s);

                // compare to the definition Q_degree^(alpha,beta)(x,s) =
                // s^degree
                // * P_degree^(alpha,beta)(x/s)
                const double definition =
                  std::pow(s, degree) *
                  jacobi_polynomial_value(degree, alpha, beta, x / s, true);

                if (std::abs(definition - value) < 1e-12)
                  deallog << "ok ";
                else
                  deallog << "value is: " << value
                          << " while the definition gives: " << definition
                          << " giving an error of  "
                          << std::abs(definition - value) << std::endl;

                deallog << std::endl;
              }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi_homogenized",
                           "[polynomial_bases]")
  {
    deallog.precision(10);

    test();
  }
} // namespace polynomial_jacobi_homogenized

namespace polynomial_jacobi_homogenized_derivative
{
  // check jacobi_polynomial_homogenized_derivative by comparing it to its
  // definition

  using namespace Polynomials;

  void
  test(const double tol)
  {
    for (int alpha = 0; alpha < 3; ++alpha)
      for (int beta = 0; beta < 3; ++beta)
        for (unsigned int degree = 0; degree < 6; ++degree)
          for (const double x : {0.3, 1.0 / 3.0, 0.75})
            for (const double s : {0.3, 1.0 / 3.0, 0.75})
              {
                deallog << "Jacobi_homogenized_" << degree << "^(" << alpha
                        << ',' << beta << ")(" << x << "," << s << ") ";

                // 0th derivative which should return the value
                const double deriv_0 = jacobi_polynomial_homogenized_derivative(
                  0, 0, degree, alpha, beta, x, s);
                const double value = jacobi_polynomial_homogenized_value(
                  degree, alpha, beta, x, s);

                if (std::abs(deriv_0 - value) < 1e-12)
                  deallog << "ok ";
                else
                  deallog << "0th derivative is: " << deriv_0
                          << " while value is: " << value
                          << " giving an error of  "
                          << std::abs(deriv_0 - value) << std::endl;

                // derivative in x
                const double deriv_x = jacobi_polynomial_homogenized_derivative(
                  1, 0, degree, alpha, beta, x, s);
                // definition is Q_degree^(alpha,beta)(x,s) = s^degree *
                // P_degree^(alpha,beta)(x/s)
                const double deriv_definition_x =
                  std::pow(s, degree) *
                  jacobi_polynomial_derivative(
                    degree, alpha, beta, x / s, true) /
                  s;

                if (std::abs(deriv_x - deriv_definition_x) < 1e-12)
                  deallog << "ok ";
                else
                  deallog << "derivative in x is: " << deriv_x
                          << " while result from the definition is: "
                          << deriv_definition_x << " giving an error of  "
                          << std::abs(deriv_x - deriv_definition_x)
                          << std::endl;

                // derivative in s
                const double deriv_s = jacobi_polynomial_homogenized_derivative(
                  0, 1, degree, alpha, beta, x, s);
                const double deriv_definition_s =
                  degree * std::pow(s, degree - 1) *
                    jacobi_polynomial_value(degree, alpha, beta, x / s, true) +
                  std::pow(s, degree) *
                    jacobi_polynomial_derivative(
                      degree, alpha, beta, x / s, true) *
                    x / (s * s) * (-1.0);

                if (std::abs(deriv_s - deriv_definition_s) < 1e-12)
                  deallog << "ok ";
                else
                  deallog << "derivative in s is: " << deriv_s
                          << " while result from the definition is: "
                          << deriv_definition_s << " giving an error of  "
                          << std::abs(deriv_s - deriv_definition_s)
                          << std::endl;

                deallog << std::endl;
              }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi_homogenized_derivative",
                           "[polynomial_bases]")
  {
    deallog.precision(10);

    const double tol = 1e-5;

    test(tol);
  }
} // namespace polynomial_jacobi_homogenized_derivative

namespace polynomial_lagrange
{
  // Test Lagrange interpolation

  using namespace Polynomials;

  void
  check_interpolation(const std::vector<Polynomial<double>> &p,
                      const std::vector<Point<1>>           &x)
  {
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        deallog << i;
        for (unsigned int k = 0; k < x.size(); ++k)
          {
            deallog << '.';
            const double y = p[i].value(x[k][0]);
            if (i == k)
              {
                if (std::fabs(y - 1.) > 2.e-10)
                  deallog << "Error1  lg y=" << std::log10(std::fabs(y - 1.))
                          << std::endl;
              }
            else
              {
                if (std::fabs(y) > 3.e-10)
                  deallog << "Error0  lg y=" << std::log10(std::fabs(y))
                          << std::endl;
              }
          }
        deallog << std::endl;
      }
  }

  void
  check_poly(const Quadrature<1> &q)
  {
    deallog << "Points: " << q.size() << std::endl;
    std::vector<Polynomial<double>> p =
      generate_complete_Lagrange_basis(q.get_points());
    check_interpolation(p, q.get_points());
  }

  void
  check_lge(unsigned int n)
  {
    deallog << "Points: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p =
      LagrangeEquidistant::generate_complete_basis(n);
    std::vector<Point<1>> x(n + 1);
    const double          h = 1. / n;
    for (unsigned int i = 0; i <= n; ++i)
      x[i][0] = h * i;
    check_interpolation(p, x);
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_lagrange", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    QTrapezoid<1> trapez;
    QSimpson<1>   simpson;
    QIterated<1>  equi7(trapez, 6);
    QIterated<1>  equi10(trapez, 9);

    QGauss<1> g2(2);
    QGauss<1> g3(3);
    QGauss<1> g7(7);
    QGauss<1> g10(10);

    QGaussLobatto<1> gl2(2);
    QGaussLobatto<1> gl3(3);
    QGaussLobatto<1> gl4(4);
    QGaussLobatto<1> gl5(5);
    QGaussLobatto<1> gl6(6);
    QGaussLobatto<1> gl7(7);
    QGaussLobatto<1> gl10(10);

    deallog.push("LagrangeEquidistant");
    check_lge(6);
    check_lge(9);
    deallog.pop();
    deallog.push("Equidistant");
    check_poly(trapez);
    check_poly(simpson);
    check_poly(equi7);
    check_poly(equi10);
    deallog.pop();
    deallog.push("Gauss");
    check_poly(g2);
    check_poly(g3);
    check_poly(g7);
    check_poly(g10);
    deallog.pop();
    deallog.push("GaussLobatto");
    check_poly(gl2);
    check_poly(gl3);
    check_poly(gl4);
    check_poly(gl5);
    check_poly(gl6);
    check_poly(gl7);
    check_poly(gl10);
    deallog.pop();
  }
} // namespace polynomial_lagrange

namespace polynomial_lagrange_ops
{
  // Tests operations similar to polynomial_lagrange_order when the polynomial
  // is modified

  using namespace Polynomials;

  void
  check_scale(const std::vector<Polynomial<double>> &p)
  {
    deallog << "Scale operation";
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        Polynomial<double> q      = p[i];
        double             x      = random_value<double>();
        double             factor = 5. * random_value<double>();
        q.scale(factor);
        double value1 = p[i].value(factor * x);
        double value2 = q.value(x);
        if (std::fabs(value1 - value2) >
            std::max(1e-13, 1e-13 * std::fabs(value1)))
          deallog << "Error scale at x=" << x << ": p(t)=" << value1
                  << ", q(x)=" << value2 << std::endl;
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_shift(const std::vector<Polynomial<double>> &p)
  {
    // shift does not work for too high orders
    if (p.size() > 30)
      return;

    deallog << "Shift operation";
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        Polynomial<double> q = p[i];
        double             x = random_value<double>();
        double             a = 10. * (-1. + 2. * random_value<double>());
        q.shift(a);
        double value1 = p[i].value(x + a);
        double value2 = q.value(x);
        if (std::fabs(value1 - value2) >
            std::max(1e-13, 1e-13 * std::fabs(value1)))
          deallog << "Error shift at x=" << x << ": p(t)=" << value1
                  << ", q(x)=" << value2 << std::endl;
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_mult_scalar(const std::vector<Polynomial<double>> &p)
  {
    deallog << "Multiply by scalar";
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        Polynomial<double> q = p[i];
        double             x = random_value<double>();
        double             a = random_value<double>();
        q *= a;
        double value1 = p[i].value(x) * a;
        double value2 = q.value(x);
        if (std::fabs(value1 - value2) >
            std::max(1e-13, 1e-13 * std::fabs(value1)))
          deallog << "Error multiply at x=" << x << ": a*p(x)=" << value1
                  << ", q(x)=" << value2 << std::endl;
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_mult(const std::vector<Polynomial<double>> &p)
  {
    deallog << "Multiply by polynomial";
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        for (unsigned int j = 0; j < p.size(); ++j)
          {
            Polynomial<double> q = p[i];
            q *= p[j];
            double x      = random_value<double>();
            double value1 = p[i].value(x) * p[j].value(x);
            double value2 = q.value(x);
            if (std::fabs(value1 - value2) >
                std::max(1e-13, 1e-13 * std::fabs(value1)))
              deallog << "Error multiply at x=" << x
                      << ": p_1(x)*p_2(x)=" << value1 << ", q(x)=" << value2
                      << std::endl;
          }
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_expand(const std::vector<Polynomial<double>> &p)
  {
    if (p.size() > 10)
      return;
    // this checks whether the Lagrange product
    // form and the usual form with factors for
    // different powers does the same
    // thing. Realize this by adding the
    // polynomial '0' to the current
    // polynomial. That destroys the product form
    // and triggers the usual form. do not do this
    // for higher order because then the standard
    // form is unstable
    deallog << "Expansion operation";
    Monomial<double> zero(0, 0.);
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        Polynomial<double> q = p[i];
        double             x = random_value<double>();
        q += zero;
        double value1 = p[i].value(x);
        double value2 = q.value(x);
        if (std::fabs(value1 - value2) >
            std::max(1e-10, 1e-10 * std::fabs(value1)))
          deallog << "Error expansion at x=" << x << ": p(x)=" << value1
                  << ", q(x)=" << value2 << std::endl;
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_mult_expand(const std::vector<Polynomial<double>> &p)
  {
    if (p.size() > 6)
      return;
    deallog << "Multiply by polynomial expanding";
    Monomial<double> zero(0, 0.);
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        for (unsigned int j = 0; j < p.size(); ++j)
          {
            Polynomial<double> q = p[i];
            q += zero;
            q *= p[j];
            double x      = random_value<double>();
            double value1 = p[i].value(x) * p[j].value(x);
            double value2 = q.value(x);
            if (std::fabs(value1 - value2) >
                std::max(1e-9, 1e-9 * std::fabs(value1)))
              deallog << "Error multiply at x=" << x << ": p_" << i << "(x)*p_"
                      << j << "(x)=" << value1 << ", q(x)=" << value2
                      << std::endl;
          }
        deallog << '.';
      }
    deallog << std::endl;
  }

  void
  check_lge(unsigned int n)
  {
    deallog << "Points: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p =
      LagrangeEquidistant::generate_complete_basis(n);
    check_scale(p);
    check_shift(p);
    check_mult_scalar(p);
    check_mult(p);
    check_expand(p);
    check_mult_expand(p);
    deallog << std::endl;
  }

  void
  check_poly(const Quadrature<1> &q)
  {
    deallog << "Points: " << q.size() << std::endl;
    std::vector<Polynomial<double>> p =
      generate_complete_Lagrange_basis(q.get_points());
    check_scale(p);
    check_shift(p);
    check_mult_scalar(p);
    check_mult(p);
    check_expand(p);
    check_mult_expand(p);
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_lagrange_ops", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    deallog.push("LagrangeEquidistant");
    for (unsigned i = 1; i < 10; i += 2)
      check_lge(i);
    deallog.pop();
    deallog << std::endl;

    // Lagrange elements on GL points have good
    // conditioning, so test to some very high
    // orders
    deallog.push("GaussLobatto");
    for (unsigned i = 1; i < 40; i += 3)
      check_poly(QGaussLobatto<1>(i + 1));
    deallog.pop();
  }
} // namespace polynomial_lagrange_ops

namespace polynomial_lagrange_order
{
  // Similar to polynomial_lagrange, but test Lagrange interpolation for high
  // order with tighter tolerances, in particular the effect of stability of the
  // polynomial evaluation at random points

  using namespace Polynomials;

  void
  check_interpolation(const std::vector<Polynomial<double>> &p,
                      const std::vector<Point<1>>           &x)
  {
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        deallog << i;
        for (unsigned int k = 0; k < x.size(); ++k)
          {
            deallog << '.';
            const double y = p[i].value(x[k][0]);
            if (i == k)
              {
                if (std::fabs(y - 1.) > 1e-13)
                  deallog << "Error1  lg y=" << std::log10(std::fabs(y - 1.))
                          << std::endl;
              }
            else
              {
                if (std::fabs(y) > 1e-13)
                  deallog << "Error0  lg y=" << std::log10(std::fabs(y))
                          << std::endl;
              }
          }
        deallog << std::endl;
      }
  }

  void
  check_constant(const std::vector<Polynomial<double>> &p)
  {
    // check whether the sum of all polynomials in
    // the basis gives one for a given point
    deallog << "Representation of one at random points";
    for (unsigned int j = 0; j < 12; ++j)
      {
        double x     = random_value<double>();
        double value = 0;
        for (unsigned int i = 0; i < p.size(); ++i)
          {
            value += p[i].value(x);
          }
        deallog << '.';
        if (std::fabs(1. - value) > 1e-13)
          deallog << "Error1  lg y=" << std::log10(std::fabs(1. - value))
                  << std::endl;
      }
    deallog << std::endl;
  }

  void
  check_poly(const Quadrature<1> &q)
  {
    deallog << "Points: " << q.size() << std::endl;
    std::vector<Polynomial<double>> p =
      generate_complete_Lagrange_basis(q.get_points());
    check_interpolation(p, q.get_points());
    check_constant(p);
    deallog << std::endl;
  }

  void
  check_lge(unsigned int n)
  {
    deallog << "Points: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p =
      LagrangeEquidistant::generate_complete_basis(n);
    std::vector<Point<1>> x(n + 1);
    const double          h = 1. / n;
    for (unsigned int i = 0; i <= n; ++i)
      x[i][0] = h * i;
    check_interpolation(p, x);
    check_constant(p);
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_lagrange_order", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    deallog.push("LagrangeEquidistant");
    for (unsigned i = 8; i < 18; i += 2)
      check_lge(i);
    deallog.pop();
    deallog << std::endl;

    // Lagrange elements on GL points have good
    // conditioning, so test to some very high
    // orders
    deallog.push("GaussLobatto");
    for (unsigned i = 8; i < 40; i += 3)
      check_poly(QGaussLobatto<1>(i + 1));
    deallog.pop();
  }
} // namespace polynomial_lagrange_order

namespace polynomial_lagrange_product
{
  // Tests correctness of values and derivatives for polynomials derived from
  // Lagrange product form

  using namespace Polynomials;

  void
  check_derivatives(const std::vector<Polynomial<double>> &p,
                    const unsigned int                     n_deriv)
  {
    // check whether the values and derivatives
    // are evaluated correctly some randomly
    // generated points. compare with a polynomial
    // that is not in product form (we get the
    // expanded form by adding a dummy polynomial;
    // addition of polynomials destroys the
    // product form in the current implementation)
    deallog << "Representation of derivatives up to order " << n_deriv - 1
            << std::endl;
    std::vector<double> values(n_deriv), values_ref(n_deriv);
    Monomial<double>    zero(0, 0);
    for (unsigned int j = 0; j < p.size(); ++j)
      {
        double x = random_value<double>();
        p[j].value(x, values);
        Polynomial<double> q = p[j];
        q += zero;
        q.value(x, values_ref);
        for (unsigned int i = 0; i < n_deriv; ++i)
          {
            deallog << '.';
            if (std::fabs(values[i] - values_ref[i]) >
                std::max(1e-11, 1e-11 * std::fabs(values[i])))
              deallog << "Error deriv" << i << "  lg y="
                      << std::log10(std::fabs(values[i] - values_ref[i]))
                      << ", is: " << values[i]
                      << ", should be: " << values_ref[i] << std::endl;
          }
      }
    deallog << std::endl;
  }

  void
  check_poly(const Quadrature<1> &q)
  {
    deallog << "Points: " << q.size() << std::endl;
    std::vector<Polynomial<double>> p =
      generate_complete_Lagrange_basis(q.get_points());
    for (unsigned int i = 1; i < 6; ++i)
      check_derivatives(p, i);
    deallog << std::endl;
  }

  void
  check_lge(unsigned int n)
  {
    deallog << "Points: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p =
      LagrangeEquidistant::generate_complete_basis(n);
    for (unsigned int i = 1; i < 6; ++i)
      check_derivatives(p, i);
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_lagrange_product", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    deallog.push("LagrangeEquidistant");
    for (unsigned i = 1; i < 8; i += 2)
      check_lge(i);
    deallog.pop();
    deallog << std::endl;

    // Lagrange elements on GL points have good
    // conditioning, so test to some very high
    // orders
    deallog.push("GaussLobatto");
    for (unsigned i = 1; i < 8; i += 2)
      check_poly(QGaussLobatto<1>(i + 1));
    deallog.pop();
  }
} // namespace polynomial_lagrange_product

namespace polynomial_legendre_order
{
  // Similar to polynomial_lagrange_order, but for Legendre interpolation
  // This tests the stability of the polynomial evaluation

  using namespace Polynomials;

  void
  check_at_one(const std::vector<Polynomial<double>> &p)
  {
    deallog << "Function value of polynomial at right end point: ";
    for (unsigned int i = 0; i < p.size(); ++i)
      {
        deallog << '.';
        const double y = p[i].value(1.);
        if (std::fabs(y - std::sqrt(2 * i + 1)) > 1e-13 * std::sqrt(2 * i + 1))
          deallog << "Error1  lg y=" << std::log10(std::fabs(y - 1.))
                  << std::endl;
      }
    deallog << std::endl;
  }

  void
  check_poly(const unsigned int n)
  {
    deallog << "Degree: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p = Legendre::generate_complete_basis(n);
    check_at_one(p);
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_legendre_order", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    check_poly(10);
    check_poly(50);
  }
} // namespace polynomial_legendre_order

//
// Author: Andrew McBride
//
// check on the Polynomial::operator -=
DEAL_II_OUTPUT_TEST_CASE("polynomial_minus_equals", "[polynomial_bases]")
{
  deallog << std::setprecision(3);

  //      subtract two equal polynomials up to order p_dim
  //      the result evaluated at an arbitrary point
  //      should always be zero

  //      check polynomials up to order 32
  const unsigned int p_dim = 32;

  std::vector<double> coefficients_a;

  //      arbitrary point
  double evaluation_number = 12.123;

  for (unsigned int pp = 0; pp < p_dim; ++pp)
    {
      coefficients_a.push_back(pp);

      Polynomials::Polynomial<double> test_poly_a(coefficients_a);
      Polynomials::Polynomial<double> test_poly_b(coefficients_a);

      test_poly_b -= test_poly_a;

      deallog << test_poly_b.value(evaluation_number) << std::endl;
    }
}

namespace polynomial_test
{
  // just output a lot of information about various classes implementing
  // polynomials, to make sure that all changes we make to these classes
  // do not change the results of these classes.

  using namespace Polynomials;

  template <int dim, class PolynomialType>
  void
  check_poly(const Point<dim> &x, const PolynomialType &p)
  {
    const unsigned int          n   = p.n();
    const double                eps = 1.0e-14;
    std::vector<double>         values(n);
    std::vector<Tensor<1, dim>> gradients(n);
    std::vector<Tensor<2, dim>> second(n);
    std::vector<Tensor<3, dim>> third(n);
    std::vector<Tensor<4, dim>> fourth(n);

    p.evaluate(x, values, gradients, second, third, fourth);

    for (unsigned int k = 0; k < n; ++k)
      {
        // first make sure the
        // individual functions work in
        // a consistent way

        // Check if compute_value is ok
        double val = p.compute_value(k, x);
        if (std::fabs(val - values[k]) > eps)
          deallog << 'P' << k << ": values differ " << val
                  << " != " << values[k] << std::endl;

        // Check if compute_grad is ok
        Tensor<1, dim> grad = p.template compute_derivative<1>(k, x);
        if ((grad - gradients[k]) * (grad - gradients[k]) > eps * eps)
          deallog << 'P' << k << ": gradients differ " << grad
                  << " != " << gradients[k] << std::endl;

        // Check if compute_grad_grad is ok
        Tensor<2, dim> grad2 = p.template compute_derivative<2>(k, x);
        Tensor<2, dim> diff  = grad2 - second[k];

        if (diff.norm_square() > eps * eps)
          deallog << 'P' << k << ": second derivatives differ " << grad2
                  << " != " << second[k] << std::endl;

        // Check if third derivative is ok
        Tensor<3, dim> grad3 = p.template compute_derivative<3>(k, x);
        if ((grad3 - third[k]).norm_square() > 5e-15 * 5e-15)
          deallog << 'P' << k << ": third derivatives differ " << grad3
                  << " != " << third[k] << std::endl;

        if (diff.norm_square() > eps * eps)
          deallog << 'P' << k << ": second derivatives differ " << grad2
                  << " != " << second[k] << std::endl;

        // Check if third derivative is ok
        Tensor<4, dim> grad4 = p.template compute_derivative<4>(k, x);
        if ((grad3 - third[k]).norm_square() > eps * eps)
          deallog << 'P' << k << ": fourth derivatives differ " << grad4
                  << " != " << fourth[k] << std::endl;

        // finally output values,
        // gradients, etc, to make sure
        // that they are not only
        // consistent, but also
        // correct. Multiply them
        // somewhat to make them
        // significant despite our
        // two-post-dot-digits limit
        values[k] *= std::pow(10., dim);
        gradients[k] *= std::pow(10., dim);

        deallog << 'P' << k << "\t= " << values[k] << "\tgradient\t";
        for (unsigned int d = 0; d < dim; ++d)
          deallog << gradients[k][d] << '\t';
        deallog << "\t2nd\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            deallog << second[k][d1][d2] << '\t';
        deallog << "\t3rd\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            for (unsigned int d3 = 0; d3 < dim; ++d3)
              deallog << third[k][d1][d2][d3] << '\t';
        deallog << "\t4th\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            for (unsigned int d3 = 0; d3 < dim; ++d3)
              for (unsigned int d4 = 0; d4 < dim; ++d4)
                deallog << fourth[k][d1][d2][d3][d4] << '\t';
        deallog << std::endl;
      }
    deallog << std::endl;
  }

  template <int dim>
  void
  check_tensor(const std::vector<Polynomial<double>> &v, const Point<dim> &x)
  {
    deallog.push("Tensor");
    TensorProductPolynomials<dim> p(v);
    check_poly(x, p);
    deallog.pop();
  }

  template <int dim>
  void
  check_poly(const std::vector<Polynomial<double>> &v, const Point<dim> &x)
  {
    deallog.push("Polyno");
    PolynomialSpace<dim> p(v);
    p.output_indices(deallog);
    check_poly(x, p);
    deallog.pop();
  }

  void
  check_dimensions(const std::vector<Polynomial<double>> &p)
  {
    deallog.push("1d");
    check_tensor(p, Point<1>(.5));
    check_poly(p, Point<1>(.5));
    deallog.pop();
    deallog.push("2d");
    check_tensor(p, Point<2>(.5, .2));
    check_poly(p, Point<2>(.5, .2));
    deallog.pop();
    deallog.push("3d");
    check_tensor(p, Point<3>(.5, .2, .3));
    check_poly(p, Point<3>(.5, .2, .3));
    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomial_test", "[polynomial_bases]")
  {
    deallog << std::setprecision(2);

    deallog.push("Lagrange");
    std::vector<Polynomial<double>> p;
    for (unsigned int i = 0; i < 3; ++i)
      p.push_back(LagrangeEquidistant(3, i));

    check_dimensions(p);

    deallog.pop();
    deallog.push("Legendre");

    p.clear();
    for (unsigned int i = 0; i < 3; ++i)
      p.push_back(Legendre(i));

    check_dimensions(p);

    deallog.pop();
    deallog.push("Hierarchical");

    p.clear();
    for (unsigned int i = 0; i < 3; ++i)
      p.push_back(Hierarchical(i));

    check_dimensions(p);

    deallog.pop();
  }
} // namespace polynomial_test


#ifdef DEAL_II_WITH_LAPACK
namespace test_polynomial_jacobi_roots
{
  // check jacobi_polynomial_roots by comparison to eigenvalue problem with
  // LAPACK

  using namespace Polynomials;


  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi_roots", "[polynomial_bases]")
  {
    for (int alpha = 0; alpha < 4; ++alpha)
      for (unsigned int degree = 1; degree < 40; degree += 3)
        {
          const int beta = alpha;
          deallog << "Jacobi_" << degree << "^(" << alpha << ',' << beta << ')'
                  << std::endl;

          std::vector<double> roots =
            jacobi_polynomial_roots<double>(degree, alpha, beta);
          AssertDimension(roots.size(), degree);
          Vector<double>           roots_reference(degree);
          LAPACKFullMatrix<double> eigenvalue_mat(degree, degree);
          for (unsigned int k = 1; k < degree; ++k)
            {
              eigenvalue_mat(k - 1, k) = std::sqrt(
                4. * k * (k + alpha) * (k + beta) * (k + alpha + beta) /
                ((2. * k - 1 + alpha + beta) * (2. * k + alpha + beta) *
                 (2. * k + alpha + beta) * (2. * k + 1 + alpha + beta)));
              eigenvalue_mat(k, k - 1) = eigenvalue_mat(k - 1, k);
              // diagonal entry is zero for alpha=beta
            }
          FullMatrix<double> eigenvectors(roots_reference.size(),
                                          roots_reference.size());
          eigenvalue_mat.compute_eigenvalues_symmetric(
            -1., 1., 1.e-20, roots_reference, eigenvectors);
          deallog << "Roots (implemented vs reference)" << std::endl;
          for (unsigned int i = 0; i < degree; ++i)
            deallog << std::setw(22) << std::setprecision(16) << roots[i]
                    << " (fval = " << std::setw(9) << std::setprecision(3)
                    << jacobi_polynomial_value(degree, alpha, beta, roots[i])
                    << " ) " << std::setw(22) << std::setprecision(16)
                    << 0.5 + 0.5 * roots_reference[i]
                    << " (fval = " << std::setw(9) << std::setprecision(3)
                    << jacobi_polynomial_value(degree,
                                               alpha,
                                               beta,
                                               0.5 + 0.5 * roots_reference[i])
                    << " )" << std::endl;
          deallog << std::endl;
        }
  }
} // namespace test_polynomial_jacobi_roots
#endif


#ifdef DEAL_II_WITH_LAPACK
namespace test_polynomial_jacobi_roots_ld
{
  // check jacobi_polynomial_roots in long double precision by comparison to
  // eigenvalue problem with LAPACK

  using namespace Polynomials;


  DEAL_II_OUTPUT_TEST_CASE("polynomial_jacobi_roots_ld", "[polynomial_bases]")
  {
    for (int alpha = 0; alpha < 4; ++alpha)
      for (unsigned int degree = 1; degree < 40; degree += 3)
        {
          const int beta = alpha;
          deallog << "Jacobi_" << degree << "^(" << alpha << ',' << beta << ')'
                  << std::endl;

          std::vector<long double> roots =
            jacobi_polynomial_roots<long double>(degree, alpha, beta);
          AssertDimension(roots.size(), degree);
          Vector<double>           roots_reference(degree);
          LAPACKFullMatrix<double> eigenvalue_mat(degree, degree);
          for (unsigned int k = 1; k < degree; ++k)
            {
              eigenvalue_mat(k - 1, k) = std::sqrt(
                4. * k * (k + alpha) * (k + beta) * (k + alpha + beta) /
                ((2. * k - 1 + alpha + beta) * (2. * k + alpha + beta) *
                 (2. * k + alpha + beta) * (2. * k + 1 + alpha + beta)));
              eigenvalue_mat(k, k - 1) = eigenvalue_mat(k - 1, k);
              // diagonal entry is zero for alpha=beta
            }
          FullMatrix<double> eigenvectors(roots_reference.size(),
                                          roots_reference.size());
          eigenvalue_mat.compute_eigenvalues_symmetric(
            -1., 1., 1.e-20, roots_reference, eigenvectors);
          deallog << "Roots (implemented vs reference)" << std::endl;
          for (unsigned int i = 0; i < degree; ++i)
            deallog << std::setw(22) << std::setprecision(19) << roots[i]
                    << " (fval = " << std::setw(9) << std::setprecision(3)
                    << jacobi_polynomial_value(degree, alpha, beta, roots[i])
                    << " ) " << std::setw(22) << std::setprecision(19)
                    << 0.5 + 0.5 * roots_reference[i]
                    << " (fval = " << std::setw(9) << std::setprecision(3)
                    << jacobi_polynomial_value(degree,
                                               alpha,
                                               beta,
                                               0.5 + 0.5 * roots_reference[i])
                    << " )" << std::endl;
          deallog << std::endl;
        }
  }
} // namespace test_polynomial_jacobi_roots_ld
#endif


namespace test_hierarchical
{
  // generate a hierarchical basis and display the values of the shape
  // functions at equidistant points. (I needed this output at one point
  // in time, so why not make it a testcase -- WB)

  using namespace Polynomials;


  DEAL_II_OUTPUT_TEST_CASE("hierarchical", "[polynomial_bases]")
  {
    deallog << std::setprecision(3);

    const std::vector<Polynomial<double>> p =
      Hierarchical::generate_complete_basis(10);

    const unsigned int div = 30;
    for (unsigned int i = 0; i <= div; ++i)
      {
        const double x = 1. * i / div;
        deallog << x << ' ';
        for (unsigned int j = 0; j < p.size(); ++j)
          deallog << p[j].value(x) << ' ';
        deallog << std::endl;
      }
  }
} // namespace test_hierarchical
