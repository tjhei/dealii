// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2003 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/point.h>
#include <deal.II/base/tensor_product_polynomials.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/fe/fe_tools.h>

#include <deal.II/lac/vector.h>

#include "../catch_output.h"

namespace anisotropic_1
{
  // check that TensorProducPolynomials and AnisotropicPolynomials
  // compute the same thing if the basis polynomials for the anisotropic
  // class happen to be the same for all coordinate directions

  using namespace Polynomials;

  template <int dim, class PolynomialType1, class PolynomialType2>
  void
  check_poly(const Point<dim>      &x,
             const PolynomialType1 &p,
             const PolynomialType2 &q)
  {
    const unsigned int n = p.n();

    std::vector<double>         values1(n), values2(n);
    std::vector<Tensor<1, dim>> gradients1(n), gradients2(n);
    std::vector<Tensor<2, dim>> second1(n), second2(n);
    std::vector<Tensor<3, dim>> third1(n), third2(n);
    std::vector<Tensor<4, dim>> fourth1(n), fourth2(n);

    p.evaluate(x, values1, gradients1, second1, third1, fourth1);
    q.evaluate(x, values2, gradients2, second2, third2, fourth2);

    for (unsigned int k = 0; k < n; ++k)
      {
        // Check if compute_value is ok
        double val1 = p.compute_value(k, x);
        if (std::fabs(val1 - values1[k]) > 5.0E-12)
          deallog << 'P' << k << ": values differ " << val1
                  << " != " << values1[k] << std::endl;
        double val2 = q.compute_value(k, x);
        if (std::fabs(val2 - values2[k]) > 5.0E-12)
          deallog << 'Q' << k << ": values differ " << val2
                  << " != " << values2[k] << std::endl;
        if (std::fabs(val2 - val1) > 5.0E-12)
          deallog << "PQ" << k << ": values differ " << val1 << " != " << val2
                  << std::endl;

        // Check if compute_grad is ok
        Tensor<1, dim> grad1 = p.template compute_derivative<1>(k, x);
        if ((grad1 - gradients1[k]).norm() > 5.0E-12)
          deallog << 'P' << k << ": gradients differ " << grad1
                  << " != " << gradients1[k] << std::endl;
        Tensor<1, dim> grad2 = q.template compute_derivative<1>(k, x);
        if ((grad2 - gradients2[k]).norm() > 5.0E-12)
          deallog << 'Q' << k << ": gradients differ " << grad1
                  << " != " << gradients2[k] << std::endl;
        if ((grad2 - grad1).norm() > 5.0E-12)
          deallog << "PQ" << k << ": gradients differ " << grad1
                  << " != " << grad2 << std::endl;

        // Check if compute_grad_grad is ok
        Tensor<2, dim> grad_grad1 = p.template compute_derivative<2>(k, x);
        if ((grad_grad1 - second1[k]).norm() > 5.0E-12)
          deallog << 'P' << k << ": second derivatives differ " << grad_grad1
                  << " != " << second1[k] << std::endl;
        Tensor<2, dim> grad_grad2 = q.template compute_derivative<2>(k, x);
        if ((grad_grad2 - second2[k]).norm() > 5.0E-12)
          deallog << 'Q' << k << ": second derivatives differ " << grad_grad2
                  << " != " << second2[k] << std::endl;
        if ((grad_grad2 - grad_grad1).norm() > 5.0E-12)
          deallog << "PQ" << k << ": second derivatives differ " << grad_grad1
                  << " != " << grad_grad2 << std::endl;

        // Check if third derivative is ok
        Tensor<3, dim> third_derivative1 =
          p.template compute_derivative<3>(k, x);
        if ((third_derivative1 - third1[k]).norm() > 5.0E-12)
          deallog << 'P' << k << ": third derivatives differ "
                  << third_derivative1 << " != " << third1[k] << std::endl;
        Tensor<3, dim> third_derivative2 =
          q.template compute_derivative<3>(k, x);
        if ((third_derivative2 - third2[k]).norm() > 5.0E-12)
          deallog << 'Q' << k << ": third derivatives differ "
                  << third_derivative2 << " != " << third2[k] << std::endl;
        if ((third_derivative2 - third_derivative1).norm() > 5.0E-12)
          deallog << "PQ" << k << ": third derivatives differ "
                  << third_derivative1 << " != " << third_derivative2
                  << std::endl;

        // Check if third derivative is ok
        Tensor<4, dim> fourth_derivative1 =
          p.template compute_derivative<4>(k, x);
        if ((fourth_derivative1 - fourth1[k]).norm() > 5.0E-12)
          deallog << 'P' << k << ": fourth derivatives differ "
                  << fourth_derivative1 << " != " << fourth1[k] << std::endl;
        Tensor<4, dim> fourth_derivative2 =
          q.template compute_derivative<4>(k, x);
        if ((fourth_derivative2 - fourth2[k]).norm() > 5.0E-12)
          deallog << 'Q' << k << ": fourth derivatives differ "
                  << fourth_derivative2 << " != " << fourth2[k] << std::endl;
        if ((fourth_derivative2 - fourth_derivative1).norm() > 5.0E-12)
          deallog << "PQ" << k << ": fourth derivatives differ "
                  << fourth_derivative1 << " != " << fourth_derivative2
                  << std::endl;

        // finally output values, gradients, etc, to make sure that they are
        // not only consistent, but also correct.
        values1[k] *= std::pow(10., dim);
        gradients1[k] *= std::pow(10., dim);

        deallog << 'P' << k << "\t= " << values1[k] << "\tgradient\t";
        for (unsigned int d = 0; d < dim; ++d)
          deallog << gradients1[k][d] << '\t';
        deallog << "\t2nd\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            deallog << second1[k][d1][d2] << '\t';
        deallog << "\t3rd\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            for (unsigned int d3 = 0; d3 < dim; ++d3)
              deallog << third1[k][d1][d2][d3] << '\t';
        deallog << "\t4th\t";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            for (unsigned int d3 = 0; d3 < dim; ++d3)
              for (unsigned int d4 = 0; d4 < dim; ++d4)
                deallog << fourth1[k][d1][d2][d3][d4] << '\t';
        deallog << std::endl;
      }
    deallog << std::endl;
  }

  template <int dim>
  void
  check_tensor(const std::vector<Polynomial<double>> &v, const Point<dim> &x)
  {
    TensorProductPolynomials<dim> p(v);

    std::vector<std::vector<Polynomial<double>>> pols(dim, v);
    AnisotropicPolynomials<dim>                  q(pols);

    check_poly(x, p, q);

    const std::vector<unsigned int> renumber =
      FETools::hierarchic_to_lexicographic_numbering<dim>(v.size() - 1);

    p.set_numbering(renumber);
    q.set_numbering(renumber);

    check_poly(x, p, q);
  }

  void
  check_dimensions(const std::vector<Polynomial<double>> &p)
  {
    deallog.push("1d");
    check_tensor(p, Point<1>(.5));
    deallog.pop();

    deallog.push("2d");
    check_tensor(p, Point<2>(.5, .2));
    deallog.pop();

    deallog.push("3d");
    check_tensor(p, Point<3>(.5, .2, .3));
    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("anisotropic_1", "[points]")
  {
    deallog.precision(10);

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
} // namespace anisotropic_1

namespace point_01
{
  // test for Point::operator()

  template <int dim>
  void
  check()
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i;

    for (unsigned int i = 0; i < dim; ++i)
      deallog << p[i] << ' ';
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("point_01", "[points]")
  {
    deallog << std::setprecision(3);

    check<1>();
    check<2>();
    check<3>();
  }
} // namespace point_01

namespace point_02
{
  // test for Point::distance_square()

  template <int dim>
  void
  check()
  {
    Point<dim> p1, p2;
    for (unsigned int i = 0; i < dim; ++i)
      {
        p1[i] = 10.0 + 0.12345 * i;
        p1[i] = 0.5 + 0.6789 * i;
      }

    const double d  = p1.distance(p2);
    const double d2 = p1.distance_square(p2);

    CATCH_REQUIRE(std::abs(d - std::sqrt(d2)) < 1e-10);
  }

  CATCH_TEST_CASE("point_02", "[points]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace point_02

namespace point_03
{
  // test for Point::distance_square() for VectorizedArray numbers

  template <int dim, typename number>
  void
  check()
  {
    VectorizedArray<number>             distance_vec;
    Point<dim, VectorizedArray<number>> p1_vec, p2_vec;

    for (unsigned int v = 0; v < VectorizedArray<number>::size(); ++v)
      {
        Point<dim, number> p1, p2;
        for (unsigned int i = 0; i < dim; ++i)
          {
            p1[i] = 10.0 + 0.12345 * i + 0.987 * v;
            p1[i] = 0.5 + 0.6789 * i - 0.543 * v;

            p1_vec[i][v] = p1[i];
            p2_vec[i][v] = p2[i];
          }

        distance_vec[v] = p1.distance_square(p2);
      }

    const VectorizedArray<number> distance_vec2 =
      p1_vec.distance_square(p2_vec);
    distance_vec -= distance_vec2;
    number diff = 0.;

    for (unsigned int v = 0; v < VectorizedArray<number>::size(); ++v)
      diff += std::abs(distance_vec[v]);

    CATCH_REQUIRE(diff < 2 * std::numeric_limits<number>::epsilon() *
                           VectorizedArray<number>::size() *
                           VectorizedArray<number>::size());
  }

  CATCH_TEST_CASE("point_03", "[points]")
  {
    check<1, float>();
    check<2, float>();
    check<3, float>();

    check<1, double>();
    check<2, double>();
    check<3, double>();
  }
} // namespace point_03

namespace point_04
{
  // test for Point::operator()

  namespace bg = boost::geometry;

  void
  check3d()
  {
    bg::model::point<double, 3, boost::geometry::cs::cartesian> point(-1.0,
                                                                      2.0,
                                                                      0.15);

    Point<3> p(point);

    for (unsigned int i = 0; i < 3; ++i)
      deallog << p[i] << ' ';
    deallog << std::endl;
  }

  void
  check2d()
  {
    bg::model::point<double, 2, bg::cs::cartesian> point(2.0, 3.0);

    Point<2> p(point);

    for (unsigned int i = 0; i < 2; ++i)
      deallog << p[i] << ' ';
    deallog << std::endl;
  }

  void
  check1d()
  {
    bg::model::point<double, 1, bg::cs::cartesian> point(12.0);

    Point<1> p(point);

    deallog << p[0] << ' ';
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("point_04", "[points]")
  {
    deallog << std::setprecision(3);

    check1d();
    check2d();
    check3d();
  }
} // namespace point_04

namespace point_05
{
  // test for Point::operator= with different number types

  template <int dim>
  void
  check()
  {
    {
      Point<dim, float>                p_float;
      Point<dim, double>               p_double;
      Point<dim, std::complex<float>>  p_complex_float;
      Point<dim, std::complex<double>> p_complex_double;

      for (unsigned int i = 0; i < dim; ++i)
        p_float[i] = i;

      p_double         = p_float;
      p_complex_float  = p_float;
      p_complex_double = p_float;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_float[i] << ' ';
      deallog << std::endl;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_double[i] << ' ';
      deallog << std::endl;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_complex_float[i] << ' ';
      deallog << std::endl;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_complex_double[i] << ' ';
      deallog << std::endl;
    }

    {
      Point<dim, double>               p_double;
      Point<dim, std::complex<float>>  p_complex_float;
      Point<dim, std::complex<double>> p_complex_double;

      for (unsigned int i = 0; i < dim; ++i)
        p_double[i] = i + 0.1;

      p_complex_float  = p_double;
      p_complex_double = p_double;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_double[i] << ' ';
      deallog << std::endl;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_complex_float[i] << ' ';
      deallog << std::endl;

      for (unsigned int i = 0; i < dim; ++i)
        deallog << p_complex_double[i] << ' ';
      deallog << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("point_05", "[points]")
  {
    deallog << std::setprecision(3);

    check<1>();
    check<2>();
    check<3>();
  }
} // namespace point_05

namespace point_constexpr
{
  // test for constexpr Point

  template <int dim>
  constexpr bool val =
    Point<dim>((Point<dim>::unit_vector(0) + Point<dim>::unit_vector(0)) -
               2. * Point<dim>::unit_vector(0))[0] == 0.;

  CATCH_TEST_CASE("point_constexpr", "[points]")
  {
    static_assert(val<1>);
    static_assert(val<2>);
    static_assert(val<3>);

    static_assert((Point<1>() / 1.).norm_square() == 0.);
    static_assert(Point<2>{0., 1.}.distance_square(Point<2>{}) == 1.);
    static_assert((-Point<3>{0., 0., 1.}).square() == 1.);
  }
} // namespace point_constexpr
