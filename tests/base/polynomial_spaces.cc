// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2005 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/geometry_info.h>
#include <deal.II/base/job_identifier.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/base/polynomials_adini.h>
#include <deal.II/base/polynomials_bdm.h>
#include <deal.II/base/polynomials_bernardi_raugel.h>
#include <deal.II/base/polynomials_integrated_legendre_sz.h>
#include <deal.II/base/polynomials_raviart_thomas.h>
#include <deal.II/base/polynomials_rt_bubbles.h>
#include <deal.II/base/polynomials_vector_anisotropic.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <vector>

#include "../catch_output.h"

namespace polynomials_adini_01
{
  // evaluate polynomials_adini on the reference cell using a 4x4 grid

  template <int dim>
  void
  check_poly_q(const PolynomialsAdini<dim> &poly)
  {
    std::vector<Point<dim>>     points;
    std::vector<double>         values;
    std::vector<Tensor<1, dim>> grads;
    std::vector<Tensor<2, dim>> grads2;
    std::vector<Tensor<3, dim>> thirds;
    std::vector<Tensor<4, dim>> fourths;

    // set up evaluation points - 4x4 points for cubic
    for (unsigned int i = 0; i < 4; ++i)
      {
        for (unsigned int j = 0; j < 4; ++j)
          {
            Point<dim> p;
            p[0] = 1. / 3. * j;
            p[1] = 1. / 3. * i;
            points.push_back(p);
          }
      }

    // loop over evaluation points
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        values.clear();
        grads.clear();
        grads2.clear();
        thirds.clear();
        fourths.clear();
        values.resize(12);
        grads.resize(12);

        deallog << "Adini<" << dim << "> point " << i << " (" << points[i][0];
        for (unsigned int d = 1; d < dim; ++d)
          deallog << ", " << points[i][d];
        deallog << ')' << std::endl;

        poly.evaluate(points[i], values, grads, grads2, thirds, fourths);

        // loop through shape fxns
        for (unsigned int j = 0; j < 12; ++j)
          {
            deallog << "Adini<" << dim << "> shape fxn " << j << ": ";
            deallog << '\t' << values[j];
            deallog << std::endl;

            deallog << "Adini<" << dim << "> shape grad " << j << ": ";
            for (unsigned int d = 0; d < dim; ++d)
              deallog << '\t' << grads[j][d];
            deallog << std::endl;
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_adini_01", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsAdini<2> p_2d;
    check_poly_q(p_2d);
  }
} // namespace polynomials_adini_01

namespace polynomials_bdm_01
{
  // plot PolynomialsBDM on the reference cell

  template <int dim>
  void
  plot(const PolynomialsBDM<dim> &poly)
  {
    QTrapezoid<1>               base_quadrature;
    QIterated<dim>              quadrature(base_quadrature, poly.degree() + 3);
    std::vector<Tensor<1, dim>> values(poly.n());
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    for (unsigned int k = 0; k < quadrature.size(); ++k)
      {
        if (k % (poly.degree() + 4) == 0)
          deallog << "BDM" << poly.degree() - 1 << '<' << dim << '>'
                  << std::endl;

        deallog << "BDM" << poly.degree() - 1 << '<' << dim << '>' << '\t'
                << quadrature.point(k);
        poly.evaluate(
          quadrature.point(k), values, grads, grads2, thirds, fourths);

        for (unsigned int i = 0; i < poly.n(); ++i)
          for (unsigned int d = 0; d < dim; ++d)
            deallog << '\t' << values[i][d];
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_bdm_01", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsBDM<2> p20(0);
    PolynomialsBDM<2> p21(1);
    PolynomialsBDM<2> p22(2);

    plot(p20);
    plot(p21);
    plot(p22);
  }
} // namespace polynomials_bdm_01

namespace polynomials_bdm_02
{
  // Tests 3D polynomials_BDM grad grad at a collection of points on the unit
  // square

  template <int dim>
  void
  plot(const PolynomialsBDM<dim> &poly)
  {
    const PolynomialSpace<dim> legendre_poly_space =
      Polynomials::Legendre::generate_complete_basis(poly.degree() - 1);

    const Point<3> p0(0, 0, 0);
    const Point<3> p1(0.25, 0.5, 0.75);
    const Point<3> p2(0.75, 0.5, 0.25);
    const Point<3> p3(0.75, 0.25, 0.5);
    const Point<3> p4(1.0, 1.0, 1.0);

    std::vector<Point<3>> points;
    points.push_back(p0);
    points.push_back(p1);
    points.push_back(p2);
    points.push_back(p3);
    points.push_back(p4);

    std::vector<Tensor<1, dim>> values;
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2(poly.n());
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    const unsigned int n_sub = legendre_poly_space.n();

    for (unsigned int k = 0; k < points.size(); ++k)
      {
        if (k % (poly.degree() + 3) == 0)
          deallog << "BDM" << poly.degree() - 1 << '<' << dim << '>'
                  << std::endl;

        unsigned int start = dim * n_sub;

        deallog << "BDM" << poly.degree() - 1 << '<' << dim << '>' << points[k]
                << std::endl;
        poly.evaluate(points[k], values, grads, grads2, thirds, fourths);

        for (unsigned int i = 0; i < poly.degree(); ++i, start += dim)
          for (unsigned int j = 0; j < dim; ++j)
            {
              for (unsigned int d1 = 0; d1 < dim; ++d1)
                for (unsigned int d2 = 0; d2 < dim; ++d2)
                  for (unsigned int d3 = 0; d3 < dim; ++d3)
                    deallog << '\t' << grads2[start + j][d1][d2][d3];
            }
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_bdm_02", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsBDM<3> p31(1);
    PolynomialsBDM<3> p32(2);
    PolynomialsBDM<3> p33(3);

    plot(p31);
    plot(p32);
    plot(p33);
  }
} // namespace polynomials_bdm_02

namespace polynomials_br
{
  // evaluate polynomials_bernardi_raugel on the reference cell
  // watch for the first dim*vertices_per_cell shape functions to
  // yield delta functions when evaluated on the nodes
  // watch for the remaining faces_per_cell shape functions to
  // have magnitude 1 on the face centers

  template <int dim>
  void
  check_poly_q(const PolynomialsBernardiRaugel<dim> &poly)
  {
    const auto reference_cell = ReferenceCells::get_hypercube<dim>();

    std::vector<Point<dim>>     points;
    std::vector<Tensor<1, dim>> values;
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    // set up reference cell vertices
    if (dim == 2)
      {
        for (unsigned int i = 0; i < 2; ++i)
          {
            for (unsigned int j = 0; j < 2; ++j)
              {
                Point<dim> p;
                p[0] = j;
                p[1] = i;
                points.push_back(p);
              }
          }
      }
    else if (dim == 3)
      {
        for (unsigned int i = 0; i < 2; ++i)
          {
            for (unsigned int j = 0; j < 2; ++j)
              {
                for (unsigned int k = 0; k < 2; ++k)
                  {
                    Point<dim> p;
                    p[0] = k;
                    p[1] = j;
                    p[2] = i;
                    points.push_back(p);
                  }
              }
          }
      }

    // loop over vertices
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        values.clear();
        grads.clear();
        grads2.clear();
        thirds.clear();
        fourths.clear();
        values.resize(dim * reference_cell.n_vertices() +
                      reference_cell.n_faces());

        deallog << "BR1<" << dim << "> point " << i << " (" << points[i][0];
        for (unsigned int d = 1; d < dim; ++d)
          deallog << ", " << points[i][d];
        deallog << ')' << std::endl;

        poly.evaluate(points[i], values, grads, grads2, thirds, fourths);

        // loop through the Q_1^d shape functions
        for (unsigned int j = 0; j < dim * reference_cell.n_vertices(); ++j)
          {
            deallog << "BR1<" << dim << "> shape fxn " << j << ": ";
            for (unsigned int d = 0; d < dim; ++d)
              deallog << '\t' << values[j][d];
            deallog << std::endl;
          }
      }
  }

  template <int dim>
  void
  check_poly_bubble(const PolynomialsBernardiRaugel<dim> &poly)
  {
    const auto reference_cell = ReferenceCells::get_hypercube<dim>();

    std::vector<Point<dim>>     points;
    std::vector<Tensor<1, dim>> values;
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    // set up reference cell face midpoints
    for (unsigned int i = 0; i < dim; ++i)
      {
        for (unsigned int j = 0; j < 2; ++j)
          {
            Point<dim> p;
            p[0] = 0.5;
            p[1] = 0.5;
            if (dim == 3)
              p[2] = 0.5;
            p[i] = j;
            points.push_back(p);
          }
      }

    // loop over vertices
    for (unsigned int i = 0; i < points.size(); ++i)
      {
        values.clear();
        grads.clear();
        grads2.clear();
        thirds.clear();
        fourths.clear();
        values.resize(dim * reference_cell.n_vertices() +
                      reference_cell.n_faces());

        deallog << "BR1<" << dim << "> point "
                << (i + reference_cell.n_vertices()) << " (" << points[i][0];
        for (unsigned int d = 1; d < dim; ++d)
          deallog << ", " << points[i][d];
        deallog << ')' << std::endl;

        poly.evaluate(points[i], values, grads, grads2, thirds, fourths);

        // loop through the bubble shape functions
        for (unsigned int j = dim * reference_cell.n_vertices();
             j < dim * reference_cell.n_vertices() + reference_cell.n_faces();
             ++j)
          {
            deallog << "BR1<" << dim << "> shape fxn " << j << ": ";
            for (unsigned int d = 0; d < dim; ++d)
              deallog << '\t' << values[j][d];
            deallog << std::endl;
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_br", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsBernardiRaugel<2> p_2d(1);
    check_poly_q(p_2d);
    check_poly_bubble(p_2d);

    PolynomialsBernardiRaugel<3> p_3d(1);
    check_poly_q(p_3d);
    check_poly_bubble(p_3d);
  }
} // namespace polynomials_br

namespace polynomials_integrated_legendre_sz
{
  // This tests the stability of the polynomial evaluation of
  // IntegratedLegendreSZ.

  using namespace Polynomials;

  void
  check_at_one(const std::vector<Polynomial<double>> &p)
  {
    // Ignore first two polynomials as the integrated Legendre polynomials are
    // only defined for degree > 1, it is only added to maintain the recursive
    // relation.

    deallog << "Function value of polynomial at right end point: ";
    for (unsigned int i = 2; i < p.size(); ++i)
      {
        deallog << '.';
        const double y = p[i].value(1.);
        if (std::fabs(y) > 1e-13)
          deallog << "Error1  lg y=" << std::log10(std::fabs(y)) << std::endl;
      }
    deallog << std::endl;
  }

  void
  check_at_half(const std::vector<Polynomial<double>> &p)
  {
    // Ignore first two polynomials as the integrated Legendre polynomials are
    // only defined for degree > 1, it is only added to maintain the recursive
    // relation.

    deallog << "Function value of polynomial at -0.5 | 0.5:" << std::endl;
    for (unsigned int i = 2; i < p.size(); ++i)
      {
        const double y = p[i].value(0.5);
        const double z = p[i].value(-0.5);
        deallog << y << " | " << z << std::endl;
      }
    deallog << std::endl;
  }

  void
  check_poly(const unsigned int n)
  {
    deallog << "Degree: " << n + 1 << std::endl;
    std::vector<Polynomial<double>> p =
      IntegratedLegendreSZ::generate_complete_basis(n);
    check_at_one(p);
    check_at_half(p);
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_integrated_legendre_sz",
                           "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    check_poly(25);
  }
} // namespace polynomials_integrated_legendre_sz

namespace polynomials_rt
{
  // plot PolynomialsRaviartThomas on the reference cell

  template <int dim>
  void
  plot(const PolynomialsRaviartThomas<dim> &poly)
  {
    QTrapezoid<1>               base_quadrature;
    QIterated<dim>              quadrature(base_quadrature, poly.degree() + 3);
    std::vector<Tensor<1, dim>> values(poly.n());
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    for (unsigned int k = 0; k < quadrature.size(); ++k)
      {
        if (k % (poly.degree() + 4) == 0)
          deallog << "RT" << poly.degree() << '<' << dim << '>' << std::endl;

        deallog << "RT" << poly.degree() << '<' << dim << '>' << '\t'
                << quadrature.point(k);
        poly.evaluate(
          quadrature.point(k), values, grads, grads2, thirds, fourths);

        for (unsigned int i = 0; i < poly.n(); ++i)
          for (unsigned int d = 0; d < dim; ++d)
            deallog << '\t' << values[i][d];
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_rt", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsRaviartThomas<2> p20(0);
    PolynomialsRaviartThomas<2> p21(1);
    PolynomialsRaviartThomas<2> p22(2);

    plot(p20);
    plot(p21);
    plot(p22);

    PolynomialsRaviartThomas<3> p30(0);
    PolynomialsRaviartThomas<3> p31(1);
    PolynomialsRaviartThomas<3> p32(2);

    plot(p30);
    plot(p31);
    plot(p32);
  }
} // namespace polynomials_rt

namespace polynomials_rt_bubbles
{
  // Plot PolynomialsRT_Bubbles on the reference cell

  template <int dim>
  void
  plot(const PolynomialsRT_Bubbles<dim> &poly)
  {
    QTrapezoid<1>               base_quadrature;
    QIterated<dim>              quadrature(base_quadrature, poly.degree() + 2);
    std::vector<Tensor<1, dim>> values(poly.n());
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    for (unsigned int k = 0; k < quadrature.size(); ++k)
      {
        if (k % (poly.degree() + 3) == 0)
          deallog << "RT_Bubbles" << poly.degree() << '<' << dim << '>'
                  << std::endl;

        deallog << "RT_Bubbles" << poly.degree() << '<' << dim << '>' << '\t'
                << quadrature.point(k);
        poly.evaluate(
          quadrature.point(k), values, grads, grads2, thirds, fourths);

        for (unsigned int i = 0; i < poly.n(); ++i)
          for (unsigned int d = 0; d < dim; ++d)
            deallog << '\t' << values[i][d];
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_rt_bubbles", "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    PolynomialsRT_Bubbles<2> p20(1);
    PolynomialsRT_Bubbles<2> p21(2);
    PolynomialsRT_Bubbles<2> p22(3);

    plot(p20);
    plot(p21);
    plot(p22);

    PolynomialsRT_Bubbles<3> p30(1);
    PolynomialsRT_Bubbles<3> p31(2);
    PolynomialsRT_Bubbles<3> p32(3);

    plot(p30);
    plot(p31);
    plot(p32);
  }
} // namespace polynomials_rt_bubbles

namespace polynomials_tensor
{
  // Output function values and derivatives for vector valued
  // polynomials returning Tensor<1,dim> for their values.

  // classes: PolynomialsBDM, PolynomialsRaviartThomas

  template <int dim, class PolynomialType>
  void
  check_point(const Point<dim> &x, const PolynomialType &p)
  {
    const unsigned int          n = p.n();
    std::vector<Tensor<1, dim>> values(n);
    std::vector<Tensor<2, dim>> gradients(n);
    std::vector<Tensor<3, dim>> seconds(0);
    std::vector<Tensor<4, dim>> thirds(0);
    std::vector<Tensor<5, dim>> fourths(0);

    p.evaluate(x, values, gradients, seconds, thirds, fourths);

    deallog << "Point " << x << std::endl;
    for (unsigned int i = 0; i < n; ++i)
      {
        deallog << "p[" << i << "] value ";
        for (unsigned int d = 0; d < dim; ++d)
          deallog << (int)(values[i][d] + .5) << ' ';
        deallog << " first ";
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = 0; d2 < dim; ++d2)
            deallog << (int)(gradients[i][d1][d2] + .5) << ' ';
        deallog << std::endl;
      }
  }

  template <int dim>
  void
  check_bdm()
  {
    Point<dim> x;

    PolynomialsBDM<dim> p1(1);
    PolynomialsBDM<dim> p2(2);
    PolynomialsBDM<dim> p3(3);
    PolynomialsBDM<dim> p4(4);

    x[0] = 2.;
    x[1] = 3.;
    if (dim > 2)
      x[2] = 4;

    check_point(x, p1);
    check_point(x, p2);
    check_point(x, p3);
    check_point(x, p4);
  }

  template <int dim>
  void
  check_rt()
  {
    Point<dim> x;

    PolynomialsRaviartThomas<dim> p0(0);
    PolynomialsRaviartThomas<dim> p1(1);
    PolynomialsRaviartThomas<dim> p2(2);
    PolynomialsRaviartThomas<dim> p3(3);

    x[0] = 2.;
    x[1] = 3.;
    if (dim > 2)
      x[2] = 4;

    check_point(x, p0);
    check_point(x, p1);
    check_point(x, p2);
    check_point(x, p3);
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_tensor", "[polynomial_spaces]")
  {
    deallog << std::setprecision(0);

    deallog.push("BDM");
    check_bdm<2>();
    check_bdm<3>();
    deallog.pop();
    deallog.push("RT");
    check_rt<2>();
    check_rt<3>();
    deallog.pop();
  }
} // namespace polynomials_tensor

namespace polynomials_vector_anisotropic_eval
{
  /**
   * Check that PolynomialsVectorAnisotropic gives the same result irrespective
   * previous content in the result vector for values and derivatives.
   */

  template <int dim>
  void
  plot(const PolynomialsVectorAnisotropic<dim> &poly)
  {
    // choose an evaluation point at some position within the reference cell
    Point<dim> eval_point;
    eval_point[0] = 0.371;
    if (dim > 1)
      eval_point[1] = 0.713;
    if (dim > 2)
      eval_point[2] = 0.137;

    std::vector<Tensor<1, dim>> values(poly.n());
    std::vector<Tensor<2, dim>> grads(poly.n());
    std::vector<Tensor<3, dim>> grads2(poly.n());
    std::vector<Tensor<4, dim>> thirds(poly.n());
    std::vector<Tensor<5, dim>> fourths(poly.n());

    deallog << "VectorAnisotropic" << poly.get_normal_degree()
            << poly.get_tangential_degree() << '<' << dim << '>' << " on point "
            << eval_point << std::endl;

    poly.evaluate(eval_point, values, grads, grads2, thirds, fourths);

    deallog << "values: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << values[i] << std::endl;
    deallog << "grads: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << grads[i] << std::endl;
    deallog << "grads2: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << grads2[i] << std::endl;
    deallog << "thirds: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << thirds[i] << std::endl;
    deallog << "fourths: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << fourths[i] << std::endl;
    deallog << std::endl;

    deallog << "second evaluation" << std::endl;
    // fill some garbage content into the entries
    for (unsigned int i = 0; i < poly.n(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        values[i][d] = 0.2 * i + 0.33333 * d;
    for (unsigned int i = 0; i < poly.n(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int e = 0; e < dim; ++e)
          grads[i][d][e] = 0.2 * i + 0.33333 * d + e / 7.1;
    for (unsigned int i = 0; i < poly.n(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int e = 0; e < dim; ++e)
          for (unsigned int f = 0; f < dim; ++f)
            grads2[i][d][e][f] = 0.2 * i + 0.33333 * d + e / 7.1 - f * 19.2;
    for (unsigned int i = 0; i < poly.n(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int e = 0; e < dim; ++e)
          for (unsigned int f = 0; f < dim; ++f)
            for (unsigned int g = 0; g < dim; ++g)
              thirds[i][d][e][f][g] =
                0.2 * i + 0.33333 * d + e / 7.1 - f * 19.2 + g * 51.7;
    for (unsigned int i = 0; i < poly.n(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int e = 0; e < dim; ++e)
          for (unsigned int f = 0; f < dim; ++f)
            for (unsigned int g = 0; g < dim; ++g)
              for (unsigned int h = 0; h < dim; ++h)
                fourths[i][d][e][f][g][h] = 0.2 * i + 0.33333 * d + e / 7.1 -
                                            f * 19.2 + g * 51.7 - 102 * h;
    poly.evaluate(eval_point, values, grads, grads2, thirds, fourths);

    deallog << "values: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << values[i] << std::endl;
    deallog << "grads: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << grads[i] << std::endl;
    deallog << "grads2: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << grads2[i] << std::endl;
    deallog << "thirds: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << thirds[i] << std::endl;
    deallog << "fourths: " << std::endl;
    for (unsigned int i = 0; i < poly.n(); ++i)
      deallog << fourths[i] << std::endl;
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("polynomials_vector_anisotropic_eval",
                           "[polynomial_spaces]")
  {
    deallog << std::setprecision(8);

    // use Raviart-Thomas elements with some crazy numbering; use degree pair
    // (2,1) in 2D and (1,0) in 3D; the main polynomials are verified by other
    // tests, this test focuses on the second evaluation
    {
      const unsigned int        deg    = 1;
      const unsigned int        n_dofs = 2 * (deg + 1) * (deg + 2);
      std::vector<unsigned int> numbering(n_dofs);
      for (unsigned int i = 0; i < n_dofs / 2; ++i)
        numbering[i] = 2 * i;
      for (unsigned int i = 0; i < n_dofs / 2; ++i)
        numbering[n_dofs / 2 + i] = 2 * i + 1;
      PolynomialsVectorAnisotropic<2> pol(deg + 1, deg, numbering);
      plot(pol);
    }
    {
      const unsigned int        deg    = 0;
      const unsigned int        n_dofs = 3 * (deg + 1) * (deg + 1) * (deg + 2);
      std::vector<unsigned int> numbering(n_dofs);
      for (unsigned int i = 0; i < n_dofs / 3; ++i)
        numbering[i] = 3 * i;
      for (unsigned int i = 0; i < n_dofs / 3; ++i)
        numbering[n_dofs / 3 + i] = 3 * i + 1;
      for (unsigned int i = 0; i < n_dofs / 3; ++i)
        numbering[2 * n_dofs / 3 + i] = 3 * i + 2;
      PolynomialsVectorAnisotropic<3> pol(deg + 1, deg, numbering);
      plot(pol);
    }
  }
} // namespace polynomials_vector_anisotropic_eval


namespace test_polynomials_vector_anisotropic
{
  /**
   * plot Nedelec and Raviart-Thomas polynomials on the reference cell
   * to validate PolynomialsVectorAnisotropic.
   * We use the same numberings which are used by the actual elements.
   */

  template <int dim>
  std::vector<unsigned int>
  get_lexicographic_numbering_RT(const unsigned int normal_degree,
                                 const unsigned int tangential_degree);

  template <int dim>
  std::vector<unsigned int>
  get_lexicographic_numbering_Nedelec(const unsigned int degree);

  template <int dim>
  void
  plot(const PolynomialsVectorAnisotropic<dim> &poly)
  {
    QTrapezoid<1>               base_quadrature;
    QIterated<dim>              quadrature(base_quadrature, poly.degree() + 3);
    std::vector<Tensor<1, dim>> values(poly.n());
    std::vector<Tensor<2, dim>> grads;
    std::vector<Tensor<3, dim>> grads2;
    std::vector<Tensor<4, dim>> thirds;
    std::vector<Tensor<5, dim>> fourths;

    for (unsigned int k = 0; k < quadrature.size(); ++k)
      {
        if (k % (poly.degree() + 4) == 0)
          deallog << "VectorAnisotropic" << poly.get_normal_degree()
                  << poly.get_tangential_degree() << '<' << dim << '>'
                  << std::endl;

        deallog << "VectorAnisotropic" << poly.get_normal_degree()
                << poly.get_tangential_degree() << '<' << dim << '>' << '\t'
                << quadrature.point(k);

        poly.evaluate(
          quadrature.point(k), values, grads, grads2, thirds, fourths);

        for (unsigned int i = 0; i < poly.n(); ++i)
          for (unsigned int d = 0; d < dim; ++d)
            deallog << '\t' << values[i][d];
        deallog << std::endl;
      }
  }


  DEAL_II_OUTPUT_TEST_CASE("polynomials_vector_anisotropic",
                           "[polynomial_spaces]")
  {
    deallog << std::setprecision(3);

    // Generating Nedelec polynomials in 2D
    PolynomialsVectorAnisotropic<2> p201(
      0, 1, get_lexicographic_numbering_Nedelec<2>(0));
    PolynomialsVectorAnisotropic<2> p212(
      1, 2, get_lexicographic_numbering_Nedelec<2>(1));
    PolynomialsVectorAnisotropic<2> p223(
      2, 3, get_lexicographic_numbering_Nedelec<2>(2));

    plot(p201);
    plot(p212);
    plot(p223);

    // Generating Nedelec polynomials in 3D
    PolynomialsVectorAnisotropic<3> p301(
      0, 1, get_lexicographic_numbering_Nedelec<3>(0));
    PolynomialsVectorAnisotropic<3> p312(
      1, 2, get_lexicographic_numbering_Nedelec<3>(1));
    PolynomialsVectorAnisotropic<3> p323(
      2, 3, get_lexicographic_numbering_Nedelec<3>(2));

    plot(p301);
    plot(p312);
    plot(p323);

    // Generating Raviart-Thomas polynomials in 2D
    PolynomialsVectorAnisotropic<2> p210(
      1, 0, get_lexicographic_numbering_RT<2>(1, 0));
    PolynomialsVectorAnisotropic<2> p221(
      2, 1, get_lexicographic_numbering_RT<2>(2, 1));
    PolynomialsVectorAnisotropic<2> p232(
      3, 2, get_lexicographic_numbering_RT<2>(3, 2));

    plot(p210);
    plot(p221);
    plot(p232);

    // Generating Nedelec polynomials in 3D
    PolynomialsVectorAnisotropic<3> p310(
      1, 0, get_lexicographic_numbering_RT<3>(1, 0));
    PolynomialsVectorAnisotropic<3> p321(
      2, 1, get_lexicographic_numbering_RT<3>(2, 1));
    PolynomialsVectorAnisotropic<3> p332(
      3, 2, get_lexicographic_numbering_RT<3>(3, 2));

    plot(p310);
    plot(p321);
    plot(p332);
  }

  template <int dim>
  std::vector<unsigned int>
  get_lexicographic_numbering_RT(const unsigned int normal_degree,
                                 const unsigned int tangential_degree)
  {
    const unsigned int n_dofs_face =
      Utilities::pow(tangential_degree + 1, dim - 1);
    std::vector<unsigned int> lexicographic_numbering;
    // component 1
    for (unsigned int j = 0; j < n_dofs_face; ++j)
      {
        lexicographic_numbering.push_back(j);
        if (normal_degree > 1)
          for (unsigned int i = n_dofs_face * 2 * dim;
               i < n_dofs_face * 2 * dim + normal_degree - 1;
               ++i)
            lexicographic_numbering.push_back(i + j * (normal_degree - 1));
        lexicographic_numbering.push_back(n_dofs_face + j);
      }

    // component 2
    unsigned int layers = (dim == 3) ? tangential_degree + 1 : 1;
    for (unsigned int k = 0; k < layers; ++k)
      {
        unsigned int k_add = k * (tangential_degree + 1);
        for (unsigned int j = n_dofs_face * 2;
             j < n_dofs_face * 2 + tangential_degree + 1;
             ++j)
          lexicographic_numbering.push_back(j + k_add);

        if (normal_degree > 1)
          for (unsigned int i = n_dofs_face * (2 * dim + (normal_degree - 1));
               i < n_dofs_face * (2 * dim + (normal_degree - 1)) +
                     (normal_degree - 1) * (tangential_degree + 1);
               ++i)
            {
              lexicographic_numbering.push_back(i + k_add * tangential_degree);
            }
        for (unsigned int j = n_dofs_face * 3;
             j < n_dofs_face * 3 + tangential_degree + 1;
             ++j)
          lexicographic_numbering.push_back(j + k_add);
      }

    // component 3
    if (dim == 3)
      {
        for (unsigned int i = 4 * n_dofs_face; i < 5 * n_dofs_face; ++i)
          lexicographic_numbering.push_back(i);
        if (normal_degree > 1)
          for (unsigned int i =
                 6 * n_dofs_face + n_dofs_face * 2 * (normal_degree - 1);
               i < 6 * n_dofs_face + n_dofs_face * 3 * (normal_degree - 1);
               ++i)
            lexicographic_numbering.push_back(i);
        for (unsigned int i = 5 * n_dofs_face; i < 6 * n_dofs_face; ++i)
          lexicographic_numbering.push_back(i);
      }

    return lexicographic_numbering;
  }

  template <int dim>
  std::vector<unsigned int>
  get_lexicographic_numbering_Nedelec(const unsigned int degree)
  {
    const unsigned int n_pols = (dim == 2) ?
                                  (degree + 1) * (degree + 2) :
                                  (degree + 1) * (degree + 2) * (degree + 2);

    std::vector<unsigned int> renumber_hierarchic_to_lexicographic;

    // edges 0-3
    for (unsigned int i = 0; i < degree + 1; ++i)
      renumber_hierarchic_to_lexicographic.push_back(n_pols + i * (degree + 2));
    for (unsigned int i = 0; i < degree + 1; ++i)
      renumber_hierarchic_to_lexicographic.push_back(n_pols + degree + 1 +
                                                     i * (degree + 2));
    for (unsigned int i = 0; i < degree + 1; ++i)
      renumber_hierarchic_to_lexicographic.push_back(i);
    for (unsigned int i = 0; i < degree + 1; ++i)
      renumber_hierarchic_to_lexicographic.push_back(
        (degree + 1) * (degree + 1) + i);
    if (dim == 2)
      {
        // quads for 2D
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(j * (degree + 1) +
                                                           i);
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              n_pols + j * (degree + 2) + i);
      }
    else if (dim == 3)
      {
        // edges 4-7
        const unsigned int offset_z =
          (degree + 1) * (degree + 1) * (degree + 2);
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            n_pols + i * (degree + 2) + offset_z);
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            n_pols + degree + 1 + i * (degree + 2) + offset_z);
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(i + offset_z);
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            (degree + 1) * (degree + 1) + i + offset_z);

        // edges 8-11
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            2 * n_pols + i * (degree + 2) * (degree + 2));
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            2 * n_pols + degree + 1 + i * (degree + 2) * (degree + 2));
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            2 * n_pols + (degree + 1) * (degree + 2) +
            i * (degree + 2) * (degree + 2));
        for (unsigned int i = 0; i < degree + 1; ++i)
          renumber_hierarchic_to_lexicographic.push_back(
            2 * n_pols + (degree + 2) * (degree + 2) - 1 +
            i * (degree + 2) * (degree + 2));

        // quad 0
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              n_pols + i * (degree + 2) + j * (degree + 2) * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              2 * n_pols + i * (degree + 2) + j * (degree + 2) * (degree + 2));
        // quad 1
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              n_pols + degree + 1 + i * (degree + 2) +
              j * (degree + 2) * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              2 * n_pols + degree + 1 + i * (degree + 2) +
              j * (degree + 2) * (degree + 2));
        // quad 2
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              i + j * (degree + 2) * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              2 * n_pols + i + j * (degree + 2) * (degree + 2));
        // quad 3
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              (degree + 1) * (degree + 1) + i +
              j * (degree + 2) * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              2 * n_pols + (degree + 1) * (degree + 2) + i +
              j * (degree + 2) * (degree + 2));
        // quad 4
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(i +
                                                           j * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(n_pols + i +
                                                           j * (degree + 2));
        // quad 5
        for (unsigned int j = 1; j < degree + 1; ++j)
          for (unsigned int i = 0; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              (degree + 1) * (degree + 1) * (degree + 2) + i +
              j * (degree + 1));
        for (unsigned int j = 0; j < degree + 1; ++j)
          for (unsigned int i = 1; i < degree + 1; ++i)
            renumber_hierarchic_to_lexicographic.push_back(
              n_pols + (degree + 1) * (degree + 1) * (degree + 2) + i +
              j * (degree + 2));

        // hexes
        for (unsigned int k = 1; k < degree + 1; ++k)
          for (unsigned int j = 1; j < degree + 1; ++j)
            for (unsigned int i = 0; i < degree + 1; ++i)
              renumber_hierarchic_to_lexicographic.push_back(
                k * (degree + 1) * (degree + 2) + j * (degree + 1) + i);
        for (unsigned int k = 1; k < degree + 1; ++k)
          for (unsigned int j = 0; j < degree + 1; ++j)
            for (unsigned int i = 1; i < degree + 1; ++i)
              renumber_hierarchic_to_lexicographic.push_back(
                n_pols + k * (degree + 2) * (degree + 1) + j * (degree + 2) +
                i);
        for (unsigned int k = 0; k < degree + 1; ++k)
          for (unsigned int j = 1; j < degree + 1; ++j)
            for (unsigned int i = 1; i < degree + 1; ++i)
              renumber_hierarchic_to_lexicographic.push_back(
                2 * n_pols + k * (degree + 2) * (degree + 2) +
                j * (degree + 2) + i);
      }

    return Utilities::invert_permutation(renumber_hierarchic_to_lexicographic);
  }
} // namespace test_polynomials_vector_anisotropic
