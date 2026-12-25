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

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/qprojector.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/quadrature_selector.h>
#include <deal.II/base/utilities.h>

#include <deal.II/grid/reference_cell.h>

#include <iomanip>
#include <numeric>
#include <string>

#include "../catch_output.h"
#include "simplex.h"

// check points and weights for Gauss-Lobatto quadrature formula
DEAL_II_OUTPUT_TEST_CASE("gauss_lobatto", "[quadrature]")
{
  for (unsigned int n = 2; n < 20; ++n)
    {
      deallog << "QGaussLobatto(" << n << ')' << std::endl;

      QGaussLobatto<1> q(n);
      for (unsigned int i = 0; i < q.size(); ++i)
        deallog << q.point(i) << ' ' << q.weight(i) << std::endl;

      // the points must be symmetrically located around 0.5
      double p = 0;
      for (unsigned int i = 0; i < q.size(); ++i)
        p += (q.point(i)[0] - 0.5);
      AssertThrow(std::fabs(p) < 1e-12, ExcInternalError());

      // the sum of weights must be one
      double w = 0;
      for (unsigned int i = 0; i < q.size(); ++i)
        w += q.weight(i);
      AssertThrow(std::fabs(w - 1) < 1e-12, ExcInternalError());
    }
}

namespace qprojector_02
{
  // Verify that the quadrature rules created by QProjector::project_to_face()
  // and QProjector::project_to_all_faces() are correct. I calculated the
  // reference values by-hand.

  template <int dim, std::size_t N, typename F>
  void
  test(const ReferenceCell<dim>        reference_cell,
       const hp::QCollection<dim - 1> &quadrature,
       const std::array<double, N>    &integrals,
       const F                        &integrand)
  {
    Assert(reference_cell.n_faces() == N, ExcInternalError());
    const auto all_quadratures =
      QProjector<dim>::project_to_all_faces(reference_cell, quadrature);
    for (const unsigned int face_no : reference_cell.face_indices())
      for (types::geometric_orientation combined_orientation = 0;
           combined_orientation < reference_cell.n_face_orientations(face_no);
           ++combined_orientation)
        {
          const auto offset = QProjector<dim>::DataSetDescriptor::face(
            reference_cell, face_no, combined_orientation, quadrature);
          const Quadrature<dim> face_quadrature =
            QProjector<dim>::project_to_face(
              reference_cell,
              quadrature[quadrature.size() == 1 ? 0 : face_no],
              face_no,
              combined_orientation);
          double integral = 0;
          for (unsigned int qp_n = 0; qp_n < face_quadrature.size(); ++qp_n)
            {
              integral += integrand(face_quadrature.point(qp_n)) *
                          face_quadrature.weight(qp_n);
              Assert(std::abs((all_quadratures.point(offset + qp_n) -
                               face_quadrature.point(qp_n))
                                .norm()) < 1e-14,
                     ExcInternalError());
              Assert(std::abs(all_quadratures.weight(offset + qp_n) -
                              face_quadrature.weight(qp_n)) < 1e-14,
                     ExcInternalError());
            }
          Assert(std::abs(integral - integrals[face_no]) <
                   std::max(std::abs(integral), 1.0) * 1e-14,
                 ExcInternalError());
          deallog << "(face_no, combined_orientation) = (" << face_no << ", "
                  << int(combined_orientation) << ")" << std::endl
                  << "value = " << integral << std::endl;
        }
  }

  DEAL_II_OUTPUT_TEST_CASE("qprojector_02", "[quadrature]")
  {
    // test that we can correctly integrate (x + 1)^2 on each face
    {
      const QGauss<0> quadrature(1);
      const auto      integrand = [&](const Point<1> &p) {
        const double u = p[0] + 1;
        return u * u;
      };
      deallog.push("Line");
      {
        const std::array<double, 2> integrals{{1.0, 4.0}};
        test<1>(ReferenceCells::Line,
                hp::QCollection<0>(quadrature),
                integrals,
                integrand);
      }
      deallog.pop();
    }

    // test that we can correctly integrate (x + 1)^2 * (y + 2)^2 on each face
    {
      const QGauss<1> quadrature(4);
      const auto      integrand = [&](const Point<2> &p) {
        const double u = p[0] + 1, v = p[1] + 2;
        return u * u * v * v;
      };
      deallog.push("Triangle");
      {
        const std::array<double, 3> integrals{
          {28.0 / 3.0, 203.0 / 15.0 * std::sqrt(2.0), 19.0 / 3.0}};
        test<2>(ReferenceCells::Triangle,
                hp::QCollection<1>(quadrature),
                integrals,
                integrand);
      }
      deallog.pop();

      deallog.push("Quadrilateral");
      {
        const std::array<double, 4> integrals{
          {19.0 / 3.0, 76.0 / 3.0, 28.0 / 3.0, 21.0}};
        test<2>(ReferenceCells::Quadrilateral,
                hp::QCollection<1>(quadrature),
                integrals,
                integrand);
      }
      deallog.pop();
    }

    // test that we can correctly integrate (x + 1)^2 (y + 2)^2 + (z + 3)^2 on
    // each face
    {
      const QGauss<2>        quadrature_quadrilateral(4);
      const QGaussSimplex<2> quadrature_triangle(4);
      const auto             integrand = [&](const Point<3> &p) {
        const double u = p[0] + 1.0, v = p[1] + 2.0, w = p[2] + 3.0;
        return u * u * v * v + w * w;
      };
      deallog.push("Tetrahedron");
      {
        const std::array<double, 4> integrals{
          {421.0 / 45.0,
           37.0 / 4.0,
           25.0 / 3.0,
           1879.0 / 180.0 * std::sqrt(3.0)}};
        test<3>(ReferenceCells::Tetrahedron,
                hp::QCollection<2>(quadrature_triangle),
                integrals,
                integrand);
      }
      deallog.pop();

      deallog.push("Pyramid");
      {
        const std::array<double, 5> integrals{{532.0 / 9.0,
                                               533.0 / 45.0 * std::sqrt(2.0),
                                               1037.0 / 45.0 * std::sqrt(2.0),
                                               596.0 / 45.0 * std::sqrt(2.0),
                                               884.0 / 45.0 * std::sqrt(2.0)}};
        test<3>(ReferenceCells::Pyramid,
                hp::QCollection<2>(quadrature_quadrilateral,
                                   quadrature_triangle,
                                   quadrature_triangle,
                                   quadrature_triangle,
                                   quadrature_triangle),
                integrals,
                integrand);
      }
      deallog.pop();

      deallog.push("Wedge");
      {
        const std::array<double, 5> integrals{{421.0 / 45.0,
                                               1157.0 / 90.0,
                                               65.0 / 3.0,
                                               388.0 / 15.0 * std::sqrt(2.0),
                                               56.0 / 3.0}};
        test<3>(ReferenceCells::Wedge,
                hp::QCollection<2>(quadrature_triangle,
                                   quadrature_triangle,
                                   quadrature_quadrilateral,
                                   quadrature_quadrilateral,
                                   quadrature_quadrilateral),
                integrals,
                integrand);
      }
      deallog.pop();

      deallog.push("Hexahedron");
      {
        const std::array<double, 6> integrals{
          {56 / 3.0, 113.0 / 3.0, 65 / 3.0, 100 / 3.0, 214.0 / 9.0, 277 / 9.0}};
        test<3>(ReferenceCells::Hexahedron,
                hp::QCollection<2>(quadrature_quadrilateral),
                integrals,
                integrand);
      }
      deallog.pop();
    }
  }
} // namespace qprojector_02

namespace qprojector_03
{
  // Verify that QProjector::project_to_all_subfaces() produces consistent
  // output before and after replacing QProjector's element-specific code with
  // calls to ReferenceCell functions.

  template <int dim>
  void
  test(const ReferenceCell<dim> reference_cell)
  {
    deallog.push(reference_cell.to_string());

    std::vector<Point<dim - 1>> points(dim == 1 ? 1 : 2);
    std::vector<double> weights(dim == 1 ? 1 : 2,
                                reference_cell.face_reference_cell(0).volume() /
                                  (dim == 1 ? 1.0 : 2.0));
    if constexpr (dim > 1)
      for (unsigned int d = 0; d < dim - 1; ++d)
        {
          points[0][d] = 0.05 + 0.05 * d;
          points[1][d] = 0.15 - 0.075 * d;
        }

    const Quadrature<dim - 1> face_quadrature(points, weights);
    const auto                quadratures =
      QProjector<dim>::project_to_all_subfaces(reference_cell, face_quadrature);

    std::vector<internal::SubfaceCase<dim>> subface_cases;
    if (reference_cell.is_hyper_cube())
      {
        if constexpr (dim == 1)
          {
            subface_cases.push_back(
              internal::SubfacePossibilities<1>::case_isotropic);
          }
        else if constexpr (dim == 2)
          {
            subface_cases.push_back(
              internal::SubfacePossibilities<2>::case_isotropic);
          }
        else
          {
            subface_cases.push_back(internal::SubfacePossibilities<3>::case_x);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_x1y);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_x2y);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_x1y2y);
            subface_cases.push_back(internal::SubfacePossibilities<3>::case_y);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_y1x);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_y2x);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_y1x2x);
            subface_cases.push_back(
              internal::SubfacePossibilities<3>::case_isotropic);
          }
      }
    else
      {
        subface_cases.push_back(
          internal::SubfacePossibilities<dim>::case_isotropic);
      }

    for (unsigned int face_no = 0; face_no < reference_cell.n_faces();
         ++face_no)
      {
        deallog << "face_no = " << face_no << std::endl;
        for (const auto &subface_case : subface_cases)
          {
            const auto n_subfaces =
              reference_cell.is_hyper_cube() ?
                (dim == 1 ? 1 : GeometryInfo<dim>::n_subfaces(subface_case)) :
                reference_cell.face_reference_cell(face_no)
                  .n_isotropic_children();
            for (types::geometric_orientation combined_orientation = 0;
                 combined_orientation <
                 reference_cell.n_face_orientations(face_no);
                 ++combined_orientation)
              for (unsigned int subface_no = 0; subface_no < n_subfaces;
                   ++subface_no)
                {
                  const auto [final_subface_no, final_refinement_case] =
                    reference_cell.equivalent_refinement_case(
                      combined_orientation, subface_case, subface_no);
                  std::vector<Point<dim>> subface_vertices;
                  // at the present time subfaces must have the same
                  // ReferenceCell has the parent face
                  for (const unsigned int &vertex_no :
                       reference_cell.face_reference_cell(face_no)
                         .vertex_indices())
                    subface_vertices.push_back(
                      reference_cell.subface_vertex_location(
                        face_no,
                        final_subface_no,
                        vertex_no,
                        final_refinement_case));
                  const auto subface_bbox =
                    BoundingBox<dim>(subface_vertices).create_extended(1.0e-6);

                  const auto index =
                    QProjector<dim>::DataSetDescriptor::subface(
                      reference_cell,
                      face_no,
                      subface_no,
                      combined_orientation,
                      face_quadrature.size(),
                      subface_case);
                  for (unsigned int qp_n = 0; qp_n < face_quadrature.size();
                       ++qp_n)
                    {
                      deallog << quadratures.point(qp_n + index) << std::endl;
                      // Further verify that the quadrature points are on the
                      // correct face
                      AssertThrow(subface_bbox.point_inside(
                                    quadratures.point(qp_n + index)),
                                  ExcInternalError());
                    }
                }
          }
      }

    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("qprojector_03", "[quadrature]")
  {
    test<1>(ReferenceCells::Line);

    test<2>(ReferenceCells::Triangle);
    test<2>(ReferenceCells::Quadrilateral);

    // test<2>(ReferenceCells::Tetrahedron);
    test<3>(ReferenceCells::Hexahedron);
  }
} // namespace qprojector_03

namespace quadrature_construct_chebyshev
{
  // check that the QGaussChebyshev, QGaussRadauChebyshev and
  // QGaussLobattoChebyshev, can be constructed in all dimensions. Previously,
  // this failed since the base class constructor used required the
  // one-dimensional quadrature formula to integrate constants exactly. This is
  // not true for the classes considered here.

  template <int dim>
  void
  construct_quadrature()
  {
    QGaussChebyshev<dim> q_1(2);
    deallog << "QGaussChebyshev<" << dim << ">: OK" << std::endl;
    QGaussRadauChebyshev<dim> q_2(2);
    deallog << "QGaussRadauChebyshev<" << dim << ">: OK" << std::endl;
    QGaussLobattoChebyshev<dim> q_3(2);
    deallog << "QGaussLobattoChebyshev<" << dim << ">: OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_construct_chebyshev", "[quadrature]")
  {
    construct_quadrature<1>();
    construct_quadrature<2>();
    construct_quadrature<3>();
  }
} // namespace quadrature_construct_chebyshev

namespace quadrature_initialize
{
  // test various Quadrature::initialize functions

  template <int dim>
  void
  compare_quadratures(const Quadrature<dim> &reference,
                      const Quadrature<dim> &check)
  {
    AssertDimension(reference.size(), check.size());
    for (unsigned int i = 0; i < reference.size(); ++i)
      {
        // Check for exact equality because data gets copied, so there should be
        // no roundoff
        if (reference.point(i).distance(check.point(i)) > 0)
          deallog << " error point " << i << reference.point(i) << " vs "
                  << check.point(i);
        if (reference.weight(i) != check.weight(i))
          deallog << " error weight " << i << reference.weight(i) << " vs "
                  << check.weight(i);
      }
    deallog << "OK" << std::endl;
  }

  template <int dim>
  void
  test()
  {
    deallog.push(std::to_string(dim) + "d");
    Quadrature<dim> quadrature_2;
    {
      QGauss<dim> quad(2);
      quadrature_2.initialize(quad.get_points(), quad.get_weights());
      deallog << "Testing initialize(vector&, vector&): ";
      compare_quadratures(quad, quadrature_2);
    }
    {
      QGauss<dim> quad(3);
      quadrature_2.initialize(quad.get_points(), quad.get_weights());
      deallog << "Testing initialize(vector&, vector&): ";
      compare_quadratures(quad, quadrature_2);
    }
    {
      QGauss<dim> quad(2);
      quadrature_2.initialize(make_array_view(quad.get_points()),
                              make_array_view(quad.get_weights()));
      deallog << "Testing initialize(ArrayView, ArrayView): ";
      compare_quadratures(quad, quadrature_2);
    }
    {
      Quadrature<dim> quad(quadrature_2.get_points());
      quadrature_2.initialize(make_array_view(quad.get_points()));
      deallog << "Testing initialize(ArrayView): ";
      compare_quadratures(quad, quadrature_2);
    }
    deallog.pop();
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_initialize", "[quadrature]")
  {
    test<1>();
    test<2>();
  }
} // namespace quadrature_initialize

namespace quadrature_is_tensor_product
{
  // check the boolean is_tensor_product for all the quadrature classes

  template <int dim>
  void
  print_is_tensor_product()
  {
    Quadrature<dim> q_0(std::vector<Point<dim>>{Point<dim>()},
                        std::vector<double>{0.});
    deallog << "Quadrature<" << dim << ">: " << q_0.is_tensor_product()
            << std::endl;

    QIterated<dim> q_1(QGauss<1>(1), 1);
    deallog << "QIterated<" << dim << ">: " << q_1.is_tensor_product()
            << std::endl;

    QGauss<dim> q_2(1);
    deallog << "QGauss<" << dim << ">: " << q_2.is_tensor_product()
            << std::endl;

    QGaussLobatto<dim> q_3(2);
    deallog << "QGaussLobatto<" << dim << ">: " << q_3.is_tensor_product()
            << std::endl;

    QMidpoint<dim> q_4;
    deallog << "QMidpoint<" << dim << ">: " << q_4.is_tensor_product()
            << std::endl;

    QSimpson<dim> q_5;
    deallog << "QSimpson<" << dim << ">: " << q_5.is_tensor_product()
            << std::endl;

    QTrapezoid<dim> q_6;
    deallog << "QTrapezoid<" << dim << ">: " << q_6.is_tensor_product()
            << std::endl;

    QMilne<dim> q_7;
    deallog << "QMilne<" << dim << ">: " << q_7.is_tensor_product()
            << std::endl;

    QWeddle<dim> q_8;
    deallog << "QWeddle<" << dim << ">: " << q_8.is_tensor_product()
            << std::endl;

    QGaussChebyshev<dim> q_9(3);
    deallog << "QGaussChebyshev<" << dim << ">: " << q_9.is_tensor_product()
            << std::endl;

    QGaussRadauChebyshev<dim> q_10(1);
    deallog << "QGaussRadauChebyshev<" << dim
            << ">: " << q_10.is_tensor_product() << std::endl;

    QGaussLobattoChebyshev<dim> q_11(2);
    deallog << "QGaussLobattoChebyshev<" << dim
            << ">: " << q_11.is_tensor_product() << std::endl;

    QSorted<dim> q_16(QGauss<dim>(3));
    deallog << "QSorted<" << dim << ">: " << q_16.is_tensor_product()
            << std::endl;

    QTelles<dim> q_17(1, Point<dim>());
    deallog << "QTelles<" << dim << ">: " << q_17.is_tensor_product()
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_is_tensor_product", "[quadrature]")
  {
    deallog << std::boolalpha;

    QGauss<1> q(1);

    print_is_tensor_product<1>();
    QAnisotropic<1> q_1(q);
    deallog << "QAnisotropic<1>: " << q_1.is_tensor_product() << std::endl;
    QGaussLog<1> q_13(1);
    deallog << "QGaussLog<1>: " << q_13.is_tensor_product() << std::endl;
    QGaussLogR<1> q_14(1);
    deallog << "QGaussLogR<1>: " << q_14.is_tensor_product() << std::endl;

    print_is_tensor_product<2>();
    QAnisotropic<2> q_2(q, q);
    deallog << "QAnisotropic<2>: " << q_2.is_tensor_product() << std::endl;
    QGaussOneOverR<2> q_15(2, Point<2>());
    deallog << "QGaussOneOverR<2>: " << q_15.is_tensor_product() << std::endl;

    print_is_tensor_product<3>();
    QAnisotropic<3> q_3(q, q, q);
    deallog << "QAnisotropic<3>: " << q_3.is_tensor_product() << std::endl;
  }
} // namespace quadrature_is_tensor_product

namespace quadrature_move_01
{
  template <class Quad, typename... Args>
  std::string
  check_q_move(Args &&...args)
  {
    Quad               quad1(args...);
    const unsigned int size1 = quad1.size();

    std::vector<double> weights1 = quad1.get_weights();

    Quad               quad2(std::move(quad1));
    const unsigned int size2 = quad2.size();

    std::vector<double> weights2 = quad2.get_weights();

    if (size1 != size2)
      return "NOPE";

    for (unsigned short i = 0; i < size1; ++i)
      if (std::fabs(weights1[i] - weights2[i]) > 1.0e-16)
        return "NOPE";

    return "OK";
  }

  template <template <int dim> class Quad, typename... Args>
  void
  check_quadrature_move(Args &&...args)
  {
    deallog << check_q_move<Quad<1>>(std::forward<Args>(args)...) << 1 << ' '
            << check_q_move<Quad<2>>(std::forward<Args>(args)...) << 2 << ' '
            << check_q_move<Quad<3>>(std::forward<Args>(args)...) << 3
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_move_01", "[quadrature]")
  {
    check_quadrature_move<QMidpoint>();
    check_quadrature_move<QTrapezoid>();
    check_quadrature_move<QSimpson>();
    check_quadrature_move<QMilne>();
    check_quadrature_move<QWeddle>();

    for (unsigned int p = 2; p < 5; ++p)
      {
        check_quadrature_move<QGauss>(p);
        check_quadrature_move<QGaussLobatto>(p);
      }

    const auto ep = QGaussRadauChebyshev<1>::right;
    for (unsigned int p = 2; p < 5; ++p)
      {
        deallog << "Gauss Log R: " << check_q_move<QGaussLogR<1>>(p)
                << std::endl;
        deallog << "Gauss Radau Chebyshev: "
                << check_q_move<QGaussRadauChebyshev<1>>(p, ep) << std::endl;
      }
  }
} // namespace quadrature_move_01

namespace quadrature_move_02
{
  template <template <int dim> class Quad, int dim, typename... Args>
  std::string
  check_q_assign_move(Args &&...args)
  {
    Quad<dim>                     quad1(args...);
    const unsigned int            size1    = quad1.size();
    const std::vector<double>     weights1 = quad1.get_weights();
    const std::vector<Point<dim>> points1  = quad1.get_points();

    Quadrature<dim> quad2;
    AssertThrow(quad2.size() == 0, ExcInternalError());

    quad2 = std::move(quad1);

    AssertThrow(quad1.size() == 0, ExcInternalError());
    AssertThrow(quad2.size() == size1, ExcInternalError());

    const std::vector<double>     weights2 = quad2.get_weights();
    const std::vector<Point<dim>> points2  = quad2.get_points();
    for (unsigned int i = 0; i < size1; ++i)
      {
        AssertThrow(std::abs(weights1[i] - weights2[i]) < 1.e-16,
                    ExcInternalError());
        AssertThrow((points1[i] - points2[i]).norm() < 1.e-16,
                    ExcInternalError());
      }

    return "OK";
  }

  template <template <int dim> class Quad, typename... Args>
  void
  check_quadrature_assign_move(Args &&...args)
  {
    deallog << check_q_assign_move<Quad, 1>(std::forward<Args>(args)...) << 1
            << ' ' << check_q_assign_move<Quad, 2>(std::forward<Args>(args)...)
            << 2 << ' '
            << check_q_assign_move<Quad, 3>(std::forward<Args>(args)...) << 3
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_move_02", "[quadrature]")
  {
    check_quadrature_assign_move<QMidpoint>();
    check_quadrature_assign_move<QTrapezoid>();
    check_quadrature_assign_move<QSimpson>();
    check_quadrature_assign_move<QMilne>();
    check_quadrature_assign_move<QWeddle>();

    for (unsigned int p = 2; p < 5; ++p)
      {
        check_quadrature_assign_move<QGauss>(p);
        check_quadrature_assign_move<QGaussLobatto>(p);
      }

    const auto ep = QGaussRadauChebyshev<1>::right;
    for (unsigned int p = 2; p < 5; ++p)
      {
        deallog << "Gauss Log R: " << check_q_assign_move<QGaussLogR, 1>(p)
                << std::endl;
        deallog << "Gauss Radau Chebyshev: "
                << check_q_assign_move<QGaussRadauChebyshev, 1>(p, ep)
                << std::endl;
      }
  }
} // namespace quadrature_move_02

namespace quadrature_qiterated_01
{
  // Test QIterated for varying subdivisions.

  template <int dim>
  void
  test(const Quadrature<1> &q_outer, const Quadrature<1> &q_inner)
  {
    QIterated<dim> quad(q_inner, q_outer.get_points());

    for (unsigned int q = 0; q < quad.size(); ++q)
      {
        deallog << quad.point(q) << ' ';
        deallog << quad.weight(q) << ' ';
        deallog << std::endl;
      }
    deallog << std::endl;
  }

  template <int dim>
  void
  test()
  {
    for (unsigned int i = 2; i <= 4; ++i)
      for (unsigned int j = 1; j <= 3; ++j)
        {
          deallog.push("QGaussLobatto<1>(" + std::to_string(i) +
                       ") + QGauss<1>(" + std::to_string(j) + ")");
          test<dim>(QGaussLobatto<1>(i), QGauss<1>(j));
          deallog.pop();
        }

    for (unsigned int i = 2; i <= 4; ++i)
      for (unsigned int j = 2; j <= 3; ++j)
        {
          deallog.push("QGaussLobatto<1>(" + std::to_string(i) +
                       ") + QGaussLobatto<1>(" + std::to_string(j) + ")");
          test<dim>(QGaussLobatto<1>(i), QGaussLobatto<1>(j));
          deallog.pop();
        }
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_qiterated_01", "[quadrature]")
  {
    test<1>();
    test<2>();
  }
} // namespace quadrature_qiterated_01

namespace quadrature_selector
{
  // make sure that the QuadratureSelector works for a selection of
  // arguments

  template <int dim>
  void
  check(const std::string     &name,
        const unsigned int     order,
        const Quadrature<dim> &q)
  {
    Assert(QuadratureSelector<dim>(name, order).get_points() == q.get_points(),
           ExcInternalError());
    deallog << name << ' ' << order << " ok" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_selector", "[quadrature]")
  {
    check("gauss", 2, QGauss<1>(2));
    check("gauss", 2, QGauss<2>(2));
    check("gauss", 2, QGauss<3>(2));

    check("gauss", 2, QGauss<3>(2));
    check("gauss", 6, QGauss<3>(6));
    check("gauss", 10, QGauss<3>(10));

    check("weddle", 0, QWeddle<2>());

    check("gauss_lobatto", 2, QGaussLobatto<1>(2));
    check("gauss_lobatto", 3, QGaussLobatto<2>(3));
    check("gauss_lobatto", 4, QGaussLobatto<3>(4));

    check("gauss_chebyshev", 2, QGaussChebyshev<1>(2));
    check("gauss_chebyshev", 3, QGaussChebyshev<2>(3));
    check("gauss_chebyshev", 4, QGaussChebyshev<3>(4));

    check("gauss_radau_chebyshev", 2, QGaussRadauChebyshev<1>(2));
    check("gauss_radau_chebyshev", 3, QGaussRadauChebyshev<2>(3));
    check("gauss_radau_chebyshev", 4, QGaussRadauChebyshev<3>(4));

    check("gauss_lobatto_chebyshev", 2, QGaussLobattoChebyshev<1>(2));
    check("gauss_lobatto_chebyshev", 3, QGaussLobattoChebyshev<2>(3));
    check("gauss_lobatto_chebyshev", 4, QGaussLobattoChebyshev<3>(4));
  }
} // namespace quadrature_selector

namespace quadrature_simplex_01
{
  // construct a simplex quadrature, and check that we can get an affine
  // transformation out of it.

  template <int dim>
  void
  test(int n)
  {
    QSimplex<dim> quad(QIterated<dim>(QTrapezoid<1>(), n));

    deallog << "# dim = " << dim << std::endl;

    for (auto p : quad.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area: "
            << std::accumulate(quad.get_weights().begin(),
                               quad.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;

    auto quad2 = quad.compute_affine_transformation(get_simplex<dim>());

    for (auto p : quad2.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area 2: "
            << std::accumulate(quad2.get_weights().begin(),
                               quad2.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_01", "[quadrature]")
  {
    test<1>(10);
    test<2>(10);
    test<3>(10);
  }
} // namespace quadrature_simplex_01

namespace quadrature_simplex_02
{
  // construct a simplex quadrature, and check that we can get an affine
  // transformation out of it.

  void
  test(int n)
  {
    const unsigned int dim = 2;

    QTrianglePolar quad(n);

    for (auto p : quad.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area: "
            << std::accumulate(quad.get_weights().begin(),
                               quad.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;

    auto quad2 = quad.compute_affine_transformation(get_simplex<dim>());

    for (auto p : quad2.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area 2: "
            << std::accumulate(quad2.get_weights().begin(),
                               quad2.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_02", "[quadrature]")
  {
    test(10);
  }
} // namespace quadrature_simplex_02

namespace quadrature_simplex_03
{
  // construct an anisotropic simplex quadrature, and check that we can
  // get an affine transformation out of it.

  void
  test(int /*n*/)
  {
    QTrianglePolar quad(QGauss<1>(10), QGauss<1>(5));

    for (auto p : quad.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area: "
            << std::accumulate(quad.get_weights().begin(),
                               quad.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;

    auto quad2 = quad.compute_affine_transformation(get_simplex<2>());

    for (auto p : quad2.get_points())
      deallog << p << std::endl;

    deallog << std::endl
            << "# Area 2: "
            << std::accumulate(quad2.get_weights().begin(),
                               quad2.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_03", "[quadrature]")
  {
    test(10);
  }
} // namespace quadrature_simplex_03

namespace quadrature_simplex_04
{
  // construct an anisotropic simplex quadrature, and check that we can
  // get an affine transformation out of it.

  void
  test(unsigned int n)
  {
    {
      QSplit<2> quad(QTrianglePolar(n), Point<2>(.3, .4));

      for (auto p : quad.get_points())
        deallog << p << std::endl;

      deallog << std::endl
              << "# Area: "
              << std::accumulate(quad.get_weights().begin(),
                                 quad.get_weights().end(),
                                 0.0)
              << std::endl
              << std::endl;

      if (quad.size() == n * n * 4)
        deallog << "# Size OK" << std::endl;
      else
        deallog << "# Size NOT OK" << std::endl;
    }
    {
      QSplit<2> quad(QTrianglePolar(n), Point<2>(0, .2));

      for (auto p : quad.get_points())
        deallog << p << std::endl;

      deallog << std::endl
              << "# Area: "
              << std::accumulate(quad.get_weights().begin(),
                                 quad.get_weights().end(),
                                 0.0)
              << std::endl
              << std::endl;
      if (quad.size() == n * n * 3)
        deallog << "# Size OK" << std::endl;
      else
        deallog << "# Size NOT OK" << std::endl;
    }
    {
      QSplit<2> quad(QTrianglePolar(n), Point<2>(1, 0));

      for (auto p : quad.get_points())
        deallog << p << std::endl;

      deallog << std::endl
              << "# Area: "
              << std::accumulate(quad.get_weights().begin(),
                                 quad.get_weights().end(),
                                 0.0)
              << std::endl
              << std::endl;
      if (quad.size() == n * n * 2)
        deallog << "# Size OK" << std::endl;
      else
        deallog << "# Size NOT OK" << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_04", "[quadrature]")
  {
    test(5);
  }
} // namespace quadrature_simplex_04

namespace quadrature_simplex_05
{
  // construct an anisotropic simplex quadrature, and check that we can
  // get an affine transformation out of it.

  template <int dim, typename stream_type>
  void
  test(int n, const Point<dim> &split_point, stream_type &deallog)
  {
    QSplit<dim> quad(QSimplex<dim>(QIterated<dim>(QTrapezoid<1>(), n)),
                     split_point);

    deallog << std::endl
            << "# dim = " << dim << ", quad size = " << quad.size()
            << ", computed area = "
            << std::accumulate(quad.get_weights().begin(),
                               quad.get_weights().end(),
                               0.0)
            << std::endl
            << std::endl;

    for (auto p : quad.get_points())
      deallog << p << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_05", "[quadrature]")
  {
    test<1>(4, Point<1>(.3), deallog);
    test<2>(4, Point<2>(.3, .4), deallog);
    test<3>(4, Point<3>(.3, .4, .5), deallog);
  }
} // namespace quadrature_simplex_05

// integrates the function *f(x,y)/R, where f(x,y) is a power of x and
// y on the set [0,1]x[0,1]. dim = 2 only.

// all include files needed for the program
DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_06", "[quadrature]")
{
  deallog << std::endl
          << "Calculation of the integral of f(x,y)*1/R on [0,1]x[0,1]"
          << std::endl
          << "for f(x,y) = x^i y^j, with i,j ranging from 0 to 5, and R being"
          << std::endl
          << "the distance from (x,y) to four vertices of the square."
          << std::endl
          << std::endl;

  //       index  m  i  j
  double error[4][6][6][6] = {{{{0}}}};

  for (unsigned int m = 0; m < 6; ++m)
    {
      for (unsigned int index = 0; index < 4; ++index)
        {
          auto split_point = ReferenceCells::get_hypercube<2>().vertex(index);

          QSplit<2> quad(QTrianglePolar(m + 1), split_point);

          for (unsigned int i = 0; i < 6; ++i)
            for (unsigned int j = 0; j < 6; ++j)
              {
                double exact_integral  = exact_integral_one_over_r(index, i, j);
                double approx_integral = 0;

                for (unsigned int q = 0; q < quad.size(); ++q)
                  {
                    double x = quad.point(q)[0];
                    double y = quad.point(q)[1];
                    approx_integral +=
                      (pow(x, (double)i) * pow(y, (double)j) * quad.weight(q) /
                       (quad.point(q) - split_point).norm());
                  }
                error[index][m][i][j] = approx_integral - exact_integral;
              }
        }
    }

  // Now output the results.
  for (unsigned int index = 0; index < 4; ++index)
    {
      deallog << " ===============Vertex Index: " << index
              << " ==============================" << std::endl;
      for (unsigned int i = 0; i < 6; ++i)
        for (unsigned int j = 0; j < 6; ++j)
          {
            deallog << "======= f(x,y) = x^" << i << " y^" << j << std::endl;

            for (unsigned int m = 0; m < 6; ++m)
              deallog << "Order[" << m + 1
                      << "], error = " << error[index][m][i][j] << std::endl;
          }
    }
}

// integrates the function *f(x,y)/R, where f(x,y) is a power of x and
// y on the set [0,1]x[0,1]. dim = 2 only.

// all include files needed for the program
DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_07", "[quadrature]")
{
  deallog << std::endl
          << "Calculation of the integral of f(x,y)*1/R on [0,1]x[0,1]"
          << std::endl
          << "for f(x,y) = x^i y^j, with i,j ranging from 0 to 5, and R being"
          << std::endl
          << "the distance from (x,y) to [0.5,0.5]." << std::endl
          << std::endl;

  //           m  i  j
  double error[5][6][6] = {{{0}}};

  for (unsigned int m = 0; m < 5; ++m)
    {
      auto split_point = Point<2>(.5, .5);

      QSplit<2> quad(QTrianglePolar(m + 1), split_point);

      for (unsigned int i = 0; i < 6; ++i)
        for (unsigned int j = 0; j < 6; ++j)
          {
            double exact_integral  = exact_integral_one_over_r_middle(i, j);
            double approx_integral = 0;

            for (unsigned int q = 0; q < quad.size(); ++q)
              {
                double x = quad.point(q)[0];
                double y = quad.point(q)[1];
                approx_integral +=
                  (pow(x, (double)i) * pow(y, (double)j) * quad.weight(q) /
                   (quad.point(q) - split_point).norm());
              }
            error[m][i][j] = approx_integral - exact_integral;
          }
    }

  for (unsigned int i = 0; i < 6; ++i)
    for (unsigned int j = 0; j < 6; ++j)
      {
        deallog << "======= f(x,y) = x^" << i << " y^" << j << std::endl;

        for (unsigned int m = 0; m < 5; ++m)
          deallog << "Order[" << m + 1 << "], error = " << error[m][i][j]
                  << std::endl;
      }
}

// integrates the function *f(x,y)/R, where f(x,y) is a power of x and
// y on the set [0,1]x[0,1]. dim = 2 only.
// Compare QTrianglePolar and QLachatWatson

// all include files needed for the program
DEAL_II_OUTPUT_TEST_CASE("quadrature_simplex_08", "[quadrature]")
{
  deallog << std::endl
          << "Calculation of the integral of f(x,y)*1/R on [0,1]x[0,1]"
          << std::endl
          << "for f(x,y) = x^i y^j, with i,j ranging from 0 to 5, and R being"
          << std::endl
          << "the distance from (x,y) to [0.5,0.5]." << std::endl
          << std::endl;

  const unsigned int max_order = 5;

  //           m  i  j  quadtype
  double error[max_order][6][6][2] = {{{{0}}}};

  for (unsigned int m = 0; m < max_order; ++m)
    {
      auto split_point = Point<2>(.5, .5);

      QSplit<2> quad(QTrianglePolar(m + 1), split_point);
      QSplit<2> quad_de(QDuffy(m + 1, 1.0), split_point);

      for (unsigned int i = 0; i < 6; ++i)
        for (unsigned int j = 0; j < 6; ++j)
          {
            double exact_integral     = exact_integral_one_over_r_middle(i, j);
            double approx_integral    = 0;
            double approx_integral_de = 0;

            for (unsigned int q = 0; q < quad.size(); ++q)
              {
                double x = quad.point(q)[0];
                double y = quad.point(q)[1];
                approx_integral +=
                  (pow(x, (double)i) * pow(y, (double)j) * quad.weight(q) /
                   (quad.point(q) - split_point).norm());
              }

            for (unsigned int q = 0; q < quad_de.size(); ++q)
              {
                double x = quad_de.point(q)[0];
                double y = quad_de.point(q)[1];
                approx_integral_de +=
                  (pow(x, (double)i) * pow(y, (double)j) * quad_de.weight(q) /
                   (quad_de.point(q) - split_point).norm());
              }

            error[m][i][j][0] = approx_integral - exact_integral;
            error[m][i][j][1] = approx_integral_de - exact_integral;
          }
    }

  for (unsigned int i = 0; i < 6; ++i)
    for (unsigned int j = 0; j < 6; ++j)
      {
        deallog << "======= f(x,y) = x^" << i << " y^" << j << std::endl;

        for (unsigned int m = 0; m < max_order; ++m)
          deallog << "Order[" << m + 1
                  << "], QTrianglePolar error = " << std::setw(15)
                  << error[m][i][j][0]
                  << " QLachatWatson error  = " << error[m][i][j][1]
                  << std::endl;
      }
}
