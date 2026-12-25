// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 1999 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/geometry_info.h>
#include <deal.II/base/qprojector.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/grid/reference_cell.h>

#include <numeric>

#include "../catch_output.h"

namespace qprojector
{
  // Test projection onto lines

  template <int dim>
  void
  check_line(Quadrature<1> &quadrature)
  {
    Point<dim> p1;
    Point<dim> p2;
    p1[0] = 1.;
    p2[0] = 7.;
    if (dim > 1)
      {
        p1[1] = 3;
        p2[1] = -5.;
      }
    if (dim > 2)
      {
        p1[2] = 0;
        p2[2] = 10.;
      }
    Quadrature<dim> q = QProjector<dim>::project_to_line(
      ReferenceCells::get_hypercube<dim>(), quadrature, p1, p2);
    double s = 0.;

    for (unsigned int k = 0; k < q.size(); ++k)
      {
        deallog << k << '\t' << q.point(k) << std::endl;
        s += q.weight(k);
      }
    deallog << "length: " << s << std::endl;
  }

  template <int dim>
  void
  check_face(Quadrature<1> &q1)
  {
    deallog << "Checking dim " << dim << " 1d-points " << q1.size()
            << std::endl;

    Quadrature<dim - 1> subquadrature(q1);
    for (const unsigned int f :
         ReferenceCells::get_hypercube<dim>().face_indices())
      {
        deallog << "Face " << f << std::endl;

        Quadrature<dim> quadrature = QProjector<dim>::project_to_face(
          ReferenceCells::get_hypercube<dim>(),
          subquadrature,
          f,
          numbers::default_geometric_orientation);
        for (unsigned int k = 0; k < quadrature.size(); ++k)
          deallog << quadrature.point(k) << std::endl;
      }

    for (const unsigned int f :
         ReferenceCells::get_hypercube<dim>().face_indices())
      for (unsigned int s = 0;
           s < ReferenceCells::get_hypercube<dim - 1>().n_isotropic_children();
           ++s)
        {
          deallog << "Face " << f << " subface " << s << std::endl;

          Quadrature<dim> quadrature = QProjector<dim>::project_to_face(
            ReferenceCells::get_hypercube<dim>(),
            subquadrature,
            f,
            numbers::default_geometric_orientation);
          for (unsigned int k = 0; k < quadrature.size(); ++k)
            deallog << quadrature.point(k) << std::endl;
        }
  }

  template <int dim>
  void
  check_faces(Quadrature<1> &q1)
  {
    const unsigned int nq = q1.size();

    deallog << "Checking dim " << dim << " 1d-points " << nq << std::endl;


    Quadrature<dim - 1> subquadrature(q1);
    const unsigned int  nqs = subquadrature.size();

    Quadrature<dim> faces = QProjector<dim>::project_to_all_faces(
      ReferenceCells::get_hypercube<dim>(), subquadrature);

    for (const unsigned int f :
         ReferenceCells::get_hypercube<dim>().face_indices())
      {
        deallog << "Face " << f << " orientation false" << std::endl;

        unsigned int offset = QProjector<dim>::DataSetDescriptor::face(
          ReferenceCells::get_hypercube<dim>(),
          f,
          internal::combined_face_orientation(false, false, false),
          nqs);

        for (unsigned int k = 0; k < nqs; ++k)
          deallog << faces.point(offset + k) << std::endl;

        deallog << "Face " << f << " orientation true" << std::endl;

        offset = QProjector<dim>::DataSetDescriptor::face(
          ReferenceCells::get_hypercube<dim>(),
          f,
          internal::combined_face_orientation(true, false, false),
          nqs);

        for (unsigned int k = 0; k < nqs; ++k)
          deallog << faces.point(offset + k) << std::endl;
      }

    /*
    Quadrature<dim> subs =
    QProjector<dim>::project_to_all_subfaces(subquadrature);


    for (unsigned int f=0;f<GeometryInfo<dim>::faces_per_cell;++f)
    for (unsigned int s=0;s<GeometryInfo<dim>::max_children_per_face;++s)
    {

    deallog << "Face " << f << " subface " << s
    << " orientation false"
    << std::endl;

    unsigned int
    offset = QProjector<dim>::DataSetDescriptor::subface(f, s, false, nqs);

    for (unsigned int k=0;k<nqs;++k)
    deallog << faces.point(offset+k) << std::endl;

    deallog << "Face " << f << " subface " << s
    << " orientation true"
    << std::endl;

    offset = QProjector<dim>::DataSetDescriptor::subface(f, s, true, nqs);

    for (unsigned int k=0;k<nqs;++k)
    deallog << faces.point(offset+k) << std::endl;
    }
    */
  }


  void
  check(Quadrature<1> &q)
  {
    deallog << std::endl;
    deallog.push("line");
    check_line<1>(q);
    check_line<2>(q);
    check_line<3>(q);
    deallog.pop();
    deallog.push("face");
    check_face<1>(q);
    check_face<2>(q);
    check_face<3>(q);
    deallog.pop();
    deallog.push("all");
    check_faces<2>(q);
    check_faces<3>(q);
    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("qprojector", "[quadrature_rules]")
  {
    deallog << std::setprecision(2);


    Quadrature<1> none;
    check(none);

    QGauss<1> midpoint(1);
    check(midpoint);

    QTrapezoid<1> trapez;
    check(trapez);

    QSimpson<1> simpson;
    check(simpson);

    QMilne<1> milne;
    check(milne);
  }
} // namespace qprojector

namespace quadrature_simplex_01_codim1
{
  // -----------------------------------------------------------------------------

  // construct a simplex quadrature, and check that the affine transformation
  // gives the correct results in the codimension one case

  // #include "simplex.h"

  template <int dim, int spacedim>
  void
  test(const int degree, const std::array<Point<spacedim>, spacedim> &vertices)
  {
    QGaussSimplex<dim> quad(degree);

    deallog << "# dim = " << dim << std::endl;
    deallog << "# spacedim = " << spacedim << std::endl;

    auto quad2 = quad.compute_affine_transformation(vertices);

    for (auto p : quad2.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area: " << std::setprecision(15)
            << std::accumulate(quad2.get_weights().begin(),
                               quad2.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_01_codim1", "[quadrature_rules]")
  {
    test<1, 2>(1, {{Point<2>(0., 2.), Point<2>(1., 0.)}});
    test<2, 3>(
      1, {{Point<3>(0., 2., 0.), Point<3>(1., 2., 4.), Point<3>(1., 1., 1.)}});
  }
} // namespace quadrature_simplex_01_codim1

namespace quadrature_simplex_02_codim2
{
  // -----------------------------------------------------------------------------

  // construct a simplex quadrature, and check that the affine transformation
  // gives the correct results in the codimension one case

  // #include "simplex.h"

  template <int dim, int spacedim>
  void
  test(const int degree, const std::array<Point<spacedim>, dim + 1> &vertices)
  {
    QGaussSimplex<dim> quad(degree);

    deallog << "# dim = " << dim << std::endl;
    deallog << "# spacedim = " << spacedim << std::endl;

    auto quad2 = quad.compute_affine_transformation(vertices);

    for (auto p : quad2.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area: " << std::setprecision(15)
            << std::accumulate(quad2.get_weights().begin(),
                               quad2.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_02_codim2", "[quadrature_rules]")
  {
    test<1, 3>(1, {{Point<3>(0., 1., 0.), Point<3>(0., 0., 1.)}});
  }
} // namespace quadrature_simplex_02_codim2

namespace quadrature_sorted_test
{
  // sort quadratures according to weights, and verify that they
  // integrate accurately polynomial of increasing order.
  // Verify that weights are actually sorted

  template <int dim>
  void
  fill_vector(std::vector<Quadrature<dim> *> &quadratures)
  {
    quadratures.push_back(new QSorted<dim>(QMidpoint<dim>()));
    quadratures.push_back(new QSorted<dim>(QTrapezoid<dim>()));
    quadratures.push_back(new QSorted<dim>(QSimpson<dim>()));
    quadratures.push_back(new QSorted<dim>(QMilne<dim>()));
    quadratures.push_back(new QSorted<dim>(QWeddle<dim>()));
    for (unsigned int i = 0; i < 9; ++i)
      {
        quadratures.push_back(new QSorted<dim>(QGauss<dim>(i)));
      }
    QMilne<1> q1d;
    quadratures.push_back(new QSorted<dim>(Quadrature<dim>(q1d)));
    for (unsigned int i = 2; i < 8; ++i)
      {
        quadratures.push_back(new QSorted<dim>(QGaussLobatto<dim>(i)));
      }
  }

  template <int dim>
  void
  check_cells(std::vector<Quadrature<dim> *> &quadratures)
  {
    Quadrature<dim> quadrature;
    for (unsigned int n = 0; n < quadratures.size(); ++n)
      {
        quadrature                             = *quadratures[n];
        const std::vector<Point<dim>> &points  = quadrature.get_points();
        const std::vector<double>     &weights = quadrature.get_weights();

        deallog << "Quadrature no." << n;

        unsigned int i              = 0;
        double       quadrature_int = 0;
        double       exact_int      = 0;
        double       err            = 0;

        do
          {
            ++i;

            quadrature_int = 0;
            // Check the polynomial x^i*y^i

            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                double f = 1.;
                switch (dim)
                  {
                    case 3:
                      f *= std::pow(static_cast<double>(points[x][2]), i * 1.0);
                      [[fallthrough]];
                    case 2:
                      f *= std::pow(static_cast<double>(points[x][1]), i * 1.0);
                      [[fallthrough]];
                    case 1:
                      f *= std::pow(static_cast<double>(points[x][0]), i * 1.0);
                  }
                quadrature_int += f * weights[x];
              }

            // the exact integral is 1/(i+1)
            exact_int = 1. / std::pow(static_cast<double>(i + 1), dim);
            err       = std::fabs(quadrature_int - exact_int);
          }
        while (err < 1e-14);
        // Uncomment here for testing
        //      deallog << " (Int " << quadrature_int << ',' << exact_int <<
        //      ')';
        deallog << " is exact for polynomials of degree " << i - 1 << std::endl;
      }
  }


  template <int dim>
  void
  check_faces(const std::vector<Quadrature<dim - 1> *> &quadratures,
              const bool                                sub)
  {
    if (sub)
      deallog.push("subfaces");
    else
      deallog.push("faces");

    for (unsigned int n = 0; n < quadratures.size(); ++n)
      {
        Quadrature<dim> quadrature(
          sub == false ?
            QProjector<dim>::project_to_all_faces(
              ReferenceCells::get_hypercube<dim>(), *quadratures[n]) :
            QProjector<dim>::project_to_all_subfaces(
              ReferenceCells::get_hypercube<dim>(), *quadratures[n]));
        const std::vector<Point<dim>> &points  = quadrature.get_points();
        const std::vector<double>     &weights = quadrature.get_weights();

        deallog << "Quadrature no." << n;

        unsigned int i              = 0;
        long double  quadrature_int = 0;
        double       exact_int      = 0;
        double       err            = 0;

        do
          {
            ++i;

            quadrature_int = 0;
            // Check the polynomial
            // x^i*y^i*z^i

            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                long double f = 1.;
                switch (dim)
                  {
                    case 3:
                      f *= std::pow((long double)points[x][2], i * 1.0L);
                      [[fallthrough]];
                    case 2:
                      f *= std::pow((long double)points[x][1], i * 1.0L);
                      [[fallthrough]];
                    case 1:
                      f *= std::pow((long double)points[x][0], i * 1.0L);
                  }
                quadrature_int += f * weights[x];
              }

            // the exact integral is
            // 1/(i+1)^(dim-1)
            switch (dim)
              {
                case 2:
                  exact_int = 2 * (sub ? 2 : 1) * 2 / (double)(i + 1);
                  break;
                case 3:
                  exact_int =
                    3 * (sub ? (4 + 2 + 2) : 1) * 8 / (double)(i + 1) / (i + 1);
                  break;
              }

            err = std::fabs(quadrature_int - exact_int);
          }
        // for comparison: use factor 8 in case
        // of dim==3, as we integrate 8 times
        // over the whole surface (all
        // combinations of face_orientation,
        // face_flip and face_rotation)
        // but 2 in 2d (only two possible
        // orientations) when we are not using
        // subfaces (same as the previous comment)
        while (err < (dim == 3 ? 8 : (sub ? 1 : 2)) * 2e-14);
        // Uncomment here for testing
        //      deallog << " (Int " << quadrature_int << '-' << exact_int << '='
        //      << err << ')';
        deallog << " is exact for polynomials of degree " << i - 1 << std::endl;
      }
    deallog.pop();
  }

  template <int dim>
  void
  check_quadratures(const std::vector<Quadrature<dim> *> &quadratures)
  {
    for (unsigned int i = 0; i < quadratures.size(); ++i)
      {
        Quadrature<dim> &quad  = *quadratures[i];
        bool             check = true;
        for (unsigned int q = 1; q < quad.size(); ++q)
          if (quad.weight(q) < quad.weight(q - 1))
            {
              check = false;
              break;
            }
        if (check == false)
          {
            deallog
              << "Something went wrong. The qudrature is not properly sorted."
              << std::endl;
            for (unsigned int q = 1; q < quad.size(); ++q)
              {
                deallog << "q(" << q << "): " << quad.point(q) << ", w(" << q
                        << "): " << quad.weight(q) << std::endl;
              }
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_sorted_test", "[quadrature_rules]")
  {
    std::vector<Quadrature<1> *> q1;
    std::vector<Quadrature<2> *> q2;
    std::vector<Quadrature<3> *> q3;
    fill_vector(q1);
    fill_vector(q2);
    fill_vector(q3);

    deallog.push("1d");
    check_cells(q1);
    check_quadratures(q1);
    deallog.pop();

    deallog.push("2d");
    check_cells(q2);
    check_faces<2>(q1, false);
    check_faces<2>(q1, true);
    check_quadratures(q2);
    deallog.pop();

    deallog.push("3d");
    check_cells(q3);
    check_faces<3>(q2, false);
    check_faces<3>(q2, true);
    check_quadratures(q3);
    deallog.pop();

    // delete objects again to avoid
    // messages about memory leaks when
    // using purify or other memory
    // checkers
    for (unsigned int i = 0; i < q1.size(); ++i)
      delete q1[i];
    for (unsigned int i = 0; i < q2.size(); ++i)
      delete q2[i];
    for (unsigned int i = 0; i < q3.size(); ++i)
      delete q3[i];
  }
} // namespace quadrature_sorted_test

namespace quadrature_test
{
  // check accuracy of various quadrature formulas by using them to
  // integrate polynomials of increasing degree, and finding the degree
  // until which they integrate exactly

  template <int dim>
  void
  fill_vector(std::vector<Quadrature<dim> *> &quadratures)
  {
    quadratures.push_back(new QMidpoint<dim>());
    quadratures.push_back(new QTrapezoid<dim>());
    quadratures.push_back(new QSimpson<dim>());
    quadratures.push_back(new QMilne<dim>());
    quadratures.push_back(new QWeddle<dim>());
    for (unsigned int i = 0; i < 9; ++i)
      {
        quadratures.push_back(new QGauss<dim>(i));
      }
    QMilne<1> q1d;
    quadratures.push_back(new Quadrature<dim>(q1d));
    for (unsigned int i = 2; i < 8; ++i)
      {
        quadratures.push_back(new QGaussLobatto<dim>(i));
      }
    for (unsigned int i = 1; i < 9; ++i)
      {
        quadratures.push_back(new QGaussRadau<dim>(i));
        quadratures.push_back(
          new QGaussRadau<dim>(i, QGaussRadau<dim>::EndPoint::right));
      }
  }

  template <int dim>
  void
  check_cells(std::vector<Quadrature<dim> *> &quadratures)
  {
    Quadrature<dim> quadrature;
    for (unsigned int n = 0; n < quadratures.size(); ++n)
      {
        quadrature                             = *quadratures[n];
        const std::vector<Point<dim>> &points  = quadrature.get_points();
        const std::vector<double>     &weights = quadrature.get_weights();

        deallog << "Quadrature no." << n;

        unsigned int i              = 0;
        double       quadrature_int = 0;
        double       exact_int      = 0;
        double       err            = 0;

        do
          {
            ++i;

            quadrature_int = 0;
            // Check the polynomial x^i*y^i

            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                double f = 1.;
                switch (dim)
                  {
                    case 3:
                      f *= std::pow(static_cast<double>(points[x][2]), i * 1.0);
                      [[fallthrough]];
                    case 2:
                      f *= std::pow(static_cast<double>(points[x][1]), i * 1.0);
                      [[fallthrough]];
                    case 1:
                      f *= std::pow(static_cast<double>(points[x][0]), i * 1.0);
                  }
                quadrature_int += f * weights[x];
              }

            // the exact integral is 1/(i+1)
            exact_int = 1. / std::pow(static_cast<double>(i + 1), dim);
            err       = std::fabs(quadrature_int - exact_int);
          }
        while (err < 1e-14);
        // Uncomment here for testing
        //      deallog << " (Int " << quadrature_int << ',' << exact_int <<
        //      ')';
        deallog << " is exact for polynomials of degree " << i - 1 << std::endl;

        if (dim == 1)
          {
            // check the ordering of
            // the quadrature points
            bool in_order = true;
            for (unsigned int x = 1; x < quadrature.size(); ++x)
              {
                if (points[x][0] <= points[x - 1][0])
                  in_order = false;
              }
            if (!in_order)
              for (unsigned int x = 0; x < quadrature.size(); ++x)
                deallog << points[x] << std::endl;
          }
      }
  }


  template <int dim>
  void
  check_faces(const std::vector<Quadrature<dim - 1> *> &quadratures,
              const bool                                sub)
  {
    if (sub)
      deallog.push("subfaces");
    else
      deallog.push("faces");

    for (unsigned int n = 0; n < quadratures.size(); ++n)
      {
        Quadrature<dim> quadrature(
          sub == false ?
            QProjector<dim>::project_to_all_faces(
              ReferenceCells::get_hypercube<dim>(), *quadratures[n]) :
            QProjector<dim>::project_to_all_subfaces(
              ReferenceCells::get_hypercube<dim>(), *quadratures[n]));
        const std::vector<Point<dim>> &points  = quadrature.get_points();
        const std::vector<double>     &weights = quadrature.get_weights();

        deallog << "Quadrature no." << n;

        unsigned int i              = 0;
        long double  quadrature_int = 0;
        double       exact_int      = 0;
        double       err            = 0;

        do
          {
            ++i;

            quadrature_int = 0;
            // Check the polynomial
            // x^i*y^i*z^i

            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                long double f = 1.;
                switch (dim)
                  {
                    case 3:
                      f *= std::pow((long double)points[x][2], i * 1.0L);
                      [[fallthrough]];
                    case 2:
                      f *= std::pow((long double)points[x][1], i * 1.0L);
                      [[fallthrough]];
                    case 1:
                      f *= std::pow((long double)points[x][0], i * 1.0L);
                  }
                quadrature_int += f * weights[x];
              }

            // the exact integral is
            // 1/(i+1)^(dim-1)
            switch (dim)
              {
                case 2:
                  exact_int = 2 * (sub ? 2 : 1) * 2 / (double)(i + 1);
                  break;
                case 3:
                  exact_int =
                    3 * (sub ? (4 + 2 + 2) : 1) * 8 / (double)(i + 1) / (i + 1);
                  break;
              }

            err = std::fabs(quadrature_int - exact_int);
          }
        // for comparison: use factor 8 in case
        // of dim==3, as we integrate 8 times
        // over the whole surface (all
        // combinations of face_orientation,
        // face_flip and face_rotation)
        // but 2 in 2d (only two possible
        // orientations) when we are not using
        // subfaces (same as the previous comment)
        while (err < (dim == 3 ? 8 : (sub ? 1 : 2)) * 2e-14);
        // Uncomment here for testing
        //      deallog << " (Int " << quadrature_int << '-' << exact_int << '='
        //      << err << ')';
        deallog << " is exact for polynomials of degree " << i - 1 << std::endl;
      }
    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_test", "[quadrature_rules]")
  {
    std::vector<Quadrature<1> *> q1;
    std::vector<Quadrature<2> *> q2;
    std::vector<Quadrature<3> *> q3;
    fill_vector(q1);
    fill_vector(q2);
    fill_vector(q3);

    deallog.push("1d");
    check_cells(q1);
    deallog.pop();

    deallog.push("2d");
    check_cells(q2);
    check_faces<2>(q1, false);
    check_faces<2>(q1, true);
    deallog.pop();

    deallog.push("3d");
    check_cells(q3);
    check_faces<3>(q2, false);
    check_faces<3>(q2, true);
    deallog.pop();

    // delete objects again to avoid
    // messages about memory leaks when
    // using purify or other memory
    // checkers
    for (unsigned int i = 0; i < q1.size(); ++i)
      delete q1[i];
    for (unsigned int i = 0; i < q2.size(); ++i)
      delete q2[i];
    for (unsigned int i = 0; i < q3.size(); ++i)
      delete q3[i];
  }
} // namespace quadrature_test


namespace test_quadrature_chebyshev
{
  // check accuracy of the Chebyshev quadrature formulas by using them to
  // integrate polynomials of increasing degree, and finding the degree
  // until which they integrate exactly

  template <typename quadrature_type, unsigned short startn>
  void
  check_quadrature(double *);
  void
  check_GRC_right(double *);


  DEAL_II_OUTPUT_TEST_CASE("quadrature_chebyshev", "[quadrature_rules]")
  {
    // this stores the exact values of \int_0^1 x^i/sqrt(x(1-x)) dx
    static double exact_monomials[32];

    exact_monomials[0]  = 3.141592653589793;
    exact_monomials[1]  = 1.570796326794897;
    exact_monomials[2]  = 1.178097245096172;
    exact_monomials[3]  = 0.9817477042468104;
    exact_monomials[4]  = 0.8590292412159591;
    exact_monomials[5]  = 0.7731263170943632;
    exact_monomials[6]  = 0.7086991240031662;
    exact_monomials[7]  = 0.6580777580029401;
    exact_monomials[8]  = 0.6169478981277563;
    exact_monomials[9]  = 0.5826730148984365;
    exact_monomials[10] = 0.5535393641535147;
    exact_monomials[11] = 0.5283784839647186;
    exact_monomials[12] = 0.5063627137995220;
    exact_monomials[13] = 0.4868872248072327;
    exact_monomials[14] = 0.4694983953498315;
    exact_monomials[15] = 0.4538484488381705;
    exact_monomials[16] = 0.4396656848119776;
    exact_monomials[17] = 0.4267343411410371;
    exact_monomials[18] = 0.4148806094426750;
    exact_monomials[19] = 0.4039626986678677;
    exact_monomials[20] = 0.3938636312011710;
    exact_monomials[21] = 0.3844859256963813;
    exact_monomials[22] = 0.3757476092032817;
    exact_monomials[23] = 0.3675791829162538;
    exact_monomials[24] = 0.3599212832721652;
    exact_monomials[25] = 0.3527228576067219;
    exact_monomials[26] = 0.3459397257296695;
    exact_monomials[27] = 0.3395334345124534;
    exact_monomials[28] = 0.3334703374675882;
    exact_monomials[29] = 0.3277208488905608;
    exact_monomials[30] = 0.3222588347423848;
    exact_monomials[31] = 0.3170611116013786;

    deallog << std::setprecision(8);

    deallog << "* 1d Gauss-Chebyshev" << std::endl;
    check_quadrature<QGaussChebyshev<1>, 1>(&exact_monomials[0]);

    deallog << "* 1d Gauss-Radau-Chebyshev, left endpoint" << std::endl;
    check_quadrature<QGaussRadauChebyshev<1>, 1>(&exact_monomials[0]);

    deallog << "* 1d Gauss-Radau-Chebyshev, right endpoint" << std::endl;
    check_GRC_right(&exact_monomials[0]);

    deallog << "1d Gauss-Lobatto-Chebyshev" << std::endl;
    check_quadrature<QGaussLobattoChebyshev<1>, 2>(&exact_monomials[0]);
  }


  template <typename quadrature_type, unsigned short startn>
  void
  check_quadrature(double *exact_monomials)
  {
    for (unsigned int n = startn; n < 18; ++n)
      {
        quadrature_type              quadrature(n);
        const std::vector<Point<1>> &points  = quadrature.get_points();
        const std::vector<double>   &weights = quadrature.get_weights();


        for (unsigned int i = 0; i < 32; ++i)
          {
            long double quadrature_int = 0;
            double      err            = 0;

            // Check the integral
            // x^i/sqrt(x(1-x))
            long double f = 1.;
            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                f = std::pow(static_cast<long double>(points[x][0]), i * 1.0L);
                quadrature_int += f * static_cast<long double>(weights[x]);
              }
            err = std::fabs(quadrature_int - exact_monomials[i]);
            deallog << "Quadrature order " << n << ", polynomial of degree "
                    << i << ": ";

            if (err < 1.e-14)
              deallog << "exact." << std::endl;
            else
              deallog << "error " << err << std::endl;
          }
      }
  }


  void
  check_GRC_right(double *exact_monomials)
  {
    for (unsigned int n = 1; n < 18; ++n)
      {
        QGaussRadauChebyshev<1> quadrature(
          n, QGaussRadauChebyshev<1>::EndPoint::right);
        const std::vector<Point<1>> &points  = quadrature.get_points();
        const std::vector<double>   &weights = quadrature.get_weights();


        for (unsigned int i = 0; i < 32; ++i)
          {
            long double quadrature_int = 0;
            double      err            = 0;

            // Check the integral
            // x^i/sqrt(x(1-x))
            long double f = 1.;
            for (unsigned int x = 0; x < quadrature.size(); ++x)
              {
                f = std::pow(static_cast<long double>(points[x][0]), i * 1.0L);
                quadrature_int += f * static_cast<long double>(weights[x]);
              }
            err = std::fabs(quadrature_int - exact_monomials[i]);
            deallog << "Quadrature order " << n << ", polynomial of degree "
                    << i << ": ";

            if (err < 2.e-15)
              deallog << "exact." << std::endl;
            else
              deallog << "error " << err << std::endl;
          }
      }
  }
} // namespace test_quadrature_chebyshev


namespace test_quadrature_check_tensor_product
{
  // check the boolean is_tensor_product for all the quadrature classes

  template <int dim>
  void
  check_tensor_product(const std::vector<Quadrature<dim>> & /*quadratures*/,
                       const std::vector<std::string> & /*quadrature_names*/)
  {
    DEAL_II_NOT_IMPLEMENTED();
  }

  template <>
  void
  check_tensor_product(const std::vector<Quadrature<1>> &quadratures,
                       const std::vector<std::string>   &quadrature_names)
  {
    for (unsigned int i = 0; i < quadratures.size(); ++i)
      {
        const Quadrature<1> &quadrature = quadratures[i];
        if (quadrature.is_tensor_product())
          {
            deallog << "1D " << quadrature_names[i];
            const auto &q_basis = quadrature.get_tensor_basis();
            AssertThrow(q_basis.size() == 1, ExcInternalError());
            const auto &q_points  = quadrature.get_points();
            const auto &q_weights = quadrature.get_weights();
            AssertThrow(q_basis[0].size() == q_points.size(),
                        ExcInternalError());
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                AssertThrow(
                  std::abs((q_points[q] - q_basis[0].get_points()[q]).norm()) <
                    1.e-10,
                  ExcInternalError());
                AssertThrow(std::abs(q_weights[q] -
                                     q_basis[0].get_weights()[q]) < 1.e-10,
                            ExcInternalError());
              }
            deallog << " OK" << std::endl;
          }
      }
  }

  template <>
  void
  check_tensor_product(const std::vector<Quadrature<2>> &quadratures,
                       const std::vector<std::string>   &quadrature_names)
  {
    for (unsigned int i = 0; i < quadratures.size(); ++i)
      {
        const Quadrature<2> &quadrature = quadratures[i];
        if (quadrature.is_tensor_product())
          {
            deallog << "2D " << quadrature_names[i];
            const auto &q_basis = quadrature.get_tensor_basis();
            AssertThrow(q_basis.size() == 2, ExcInternalError());
            const auto &q_points  = quadrature.get_points();
            const auto &q_weights = quadrature.get_weights();
            AssertThrow(q_basis[0].size() * q_basis[1].size() ==
                          q_points.size(),
                        ExcInternalError());
            unsigned int q = 0;
            for (unsigned int q2 = 0; q2 < q_basis[0].size(); ++q2)
              for (unsigned int q1 = 0; q1 < q_basis[1].size(); ++q1)
                {
                  AssertThrow(std::abs(q_points[q][0] -
                                       q_basis[0].get_points()[q1][0]) < 1.e-10,
                              ExcInternalError());
                  AssertThrow(std::abs(q_points[q][1] -
                                       q_basis[1].get_points()[q2][0]) < 1.e-10,
                              ExcInternalError());
                  AssertThrow(std::abs((q_weights[q] -
                                        q_basis[0].get_weights()[q1] *
                                          q_basis[1].get_weights()[q2])) <
                                1.e-10,
                              ExcInternalError());
                  ++q;
                }
            deallog << " OK" << std::endl;
          }
      }
  }

  template <>
  void
  check_tensor_product(const std::vector<Quadrature<3>> &quadratures,
                       const std::vector<std::string>   &quadrature_names)
  {
    for (unsigned int i = 0; i < quadratures.size(); ++i)
      {
        const Quadrature<3> &quadrature = quadratures[i];
        if (quadrature.is_tensor_product())
          {
            deallog << "3D " << quadrature_names[i];
            const auto &q_basis = quadrature.get_tensor_basis();
            AssertThrow(q_basis.size() == 3, ExcInternalError());
            const auto &q_points  = quadrature.get_points();
            const auto &q_weights = quadrature.get_weights();
            AssertThrow(q_basis[0].size() * q_basis[1].size() *
                            q_basis[2].size() ==
                          q_points.size(),
                        ExcInternalError());
            unsigned int q = 0;
            for (unsigned int q3 = 0; q3 < q_basis[2].size(); ++q3)
              for (unsigned int q2 = 0; q2 < q_basis[1].size(); ++q2)
                for (unsigned int q1 = 0; q1 < q_basis[0].size(); ++q1)
                  {
                    AssertThrow(std::abs(q_points[q][0] -
                                         q_basis[0].get_points()[q1][0]) <
                                  1.e-10,
                                ExcInternalError());
                    AssertThrow(std::abs(q_points[q][1] -
                                         q_basis[1].get_points()[q2][0]) <
                                  1.e-10,
                                ExcInternalError());
                    AssertThrow(std::abs(q_points[q][2] -
                                         q_basis[2].get_points()[q3][0]) <
                                  1.e-10,
                                ExcInternalError());
                    AssertThrow(std::abs(q_weights[q] -
                                         q_basis[0].get_weights()[q1] *
                                           q_basis[1].get_weights()[q2] *
                                           q_basis[2].get_weights()[q3]) <
                                  1.e-10,
                                ExcInternalError());
                    ++q;
                  }
            deallog << " OK" << std::endl;
          }
      }
  }

  template <int dim>
  void
  fill_quadrature_vector(std::vector<Quadrature<dim>> &quadratures,
                         std::vector<std::string>     &quadrature_names)
  {
    quadratures.push_back(Quadrature<dim>());
    quadrature_names.push_back("Quadrature");

    quadratures.push_back(QIterated<dim>(QGauss<1>(2), 2));
    quadrature_names.push_back("QIterated");

    quadratures.push_back(QGauss<dim>(2));
    quadrature_names.push_back("QGauss");

    quadratures.push_back(QGaussLobatto<dim>(2));
    quadrature_names.push_back("QGaussLobatto");

    quadratures.push_back(QMidpoint<dim>());
    quadrature_names.push_back("QMidPoint");

    quadratures.push_back(QSimpson<dim>());
    quadrature_names.push_back("QSimpson");

    quadratures.push_back(QTrapezoid<dim>());
    quadrature_names.push_back("QTrapezoid");

    quadratures.push_back(QMilne<dim>());
    quadrature_names.push_back("QMilne");

    quadratures.push_back(QWeddle<dim>());
    quadrature_names.push_back("QWeddle");

    quadratures.push_back(QGaussChebyshev<dim>(3));
    quadrature_names.push_back("QGaussChebyshev");

    quadratures.push_back(QGaussRadauChebyshev<dim>(2));
    quadrature_names.push_back("QGaussRadauChebyshev");

    quadratures.push_back(QGaussLobattoChebyshev<dim>(2));
    quadrature_names.push_back("QGaussLobattoChebyshev");

    quadratures.push_back(QSorted<dim>(Quadrature<dim>()));
    quadrature_names.push_back("QSorted");

    quadratures.push_back(QTelles<dim>(1, Point<dim>()));
    quadrature_names.push_back("QTelles");
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_check_tensor_product",
                           "[quadrature_rules]")
  {
    deallog << std::boolalpha;

    Quadrature<1> q;

    std::vector<Quadrature<1>> quadratures_1d;
    std::vector<std::string>   quadrature_names_1d;
    fill_quadrature_vector(quadratures_1d, quadrature_names_1d);
    quadratures_1d.push_back(QAnisotropic<1>(q));
    quadrature_names_1d.push_back("QAnisotropic");
    quadratures_1d.push_back(QGaussLog<1>(1));
    quadrature_names_1d.push_back("QGaussLog");
    quadratures_1d.push_back(QGaussLogR<1>(1));
    quadrature_names_1d.push_back("QGaussLogR");
    check_tensor_product(quadratures_1d, quadrature_names_1d);

    std::vector<Quadrature<2>> quadratures_2d;
    std::vector<std::string>   quadrature_names_2d;
    fill_quadrature_vector(quadratures_2d, quadrature_names_2d);
    quadratures_2d.push_back(QAnisotropic<2>(q, q));
    quadrature_names_2d.push_back("QAnisotropic");
    quadratures_2d.push_back(QGaussOneOverR<2>(1, Point<2>()));
    quadrature_names_2d.push_back("QGaussOneOverR");
    check_tensor_product(quadratures_2d, quadrature_names_2d);

    std::vector<Quadrature<3>> quadratures_3d;
    std::vector<std::string>   quadrature_names_3d;
    fill_quadrature_vector(quadratures_3d, quadrature_names_3d);
    quadratures_3d.push_back(QAnisotropic<3>(q, q, q));
    quadrature_names_3d.push_back("QAnisotropic");
    check_tensor_product(quadratures_3d, quadrature_names_3d);
  }
} // namespace test_quadrature_check_tensor_product
