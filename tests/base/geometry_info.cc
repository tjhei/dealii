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

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/function_restriction.h>
#include <deal.II/base/geometric_utilities.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/tensor_product_polynomials.h>

#include <bitset>

#include "../catch_output.h"

namespace anisotropic_2
{
  // check AnisotropicPolynomials

  using namespace Polynomials;

  using PolVector = std::vector<Polynomial<double>>;

  void
  print_2d(const AnisotropicPolynomials<2> &aniso)
  {
    const unsigned int N = 10, M = 13;
    for (unsigned int i = 0; i <= N; ++i)
      {
        deallog << std::endl;
        for (unsigned int j = 0; j <= M; ++j)
          {
            deallog << 1. * i / N << ' ' << 1. * j / M << ' ';
            for (unsigned int k = 0; k < aniso.n(); ++k)
              deallog << aniso.compute_value(k,
                                             Point<2>(1. * i / N, 1. * j / M))
                      << ' ';
            deallog << std::endl;
            for (unsigned int k = 0; k < aniso.n(); ++k)
              deallog << aniso.compute_grad(k, Point<2>(1. * i / N, 1. * j / M))
                      << ' ';
            deallog << std::endl;
          }
      }
  }

  template <class Pol>
  void
  check_2d()
  {
    // two checks with higher degree in
    // x or y direction
    {
      PolVector                 pols[2] = {Pol::generate_complete_basis(3),
                                           Pol::generate_complete_basis(1)};
      std::vector<PolVector>    p(&pols[0], &pols[2]);
      AnisotropicPolynomials<2> aniso(p);
      print_2d(aniso);
    }
    {
      PolVector                 pols[2] = {Pol::generate_complete_basis(2),
                                           Pol::generate_complete_basis(3)};
      std::vector<PolVector>    p(&pols[0], &pols[2]);
      AnisotropicPolynomials<2> aniso(p);

      print_2d(aniso);
    }
  }

  void
  print_3d(const AnisotropicPolynomials<3> &aniso)
  {
    const unsigned int N = 4, M = 3, P = 5;
    for (unsigned int i = 0; i <= N; ++i)
      {
        deallog << std::endl;
        for (unsigned int j = 0; j <= M; ++j)
          {
            deallog << std::endl;
            for (unsigned int k = 0; k <= P; ++k)
              {
                deallog << 1. * i / N << ' ' << 1. * j / M << ' ' << 1. * k / P;
                for (unsigned int k = 0; k < aniso.n(); ++k)
                  deallog << aniso.compute_value(
                               k, Point<3>(1. * i / N, 1. * j / M, 1. * k / P))
                          << ' ';
                deallog << std::endl;
                for (unsigned int k = 0; k < aniso.n(); ++k)
                  deallog << aniso.compute_grad(
                               k, Point<3>(1. * i / N, 1. * j / M, 1. * k / P))
                          << ' ';
                deallog << std::endl;
              }
          }
      }
  }

  template <class Pol>
  void
  check_3d()
  {
    // three checks with higher degree
    // in x, y or z direction
    {
      PolVector                 pols[3] = {Pol::generate_complete_basis(3),
                                           Pol::generate_complete_basis(1),
                                           Pol::generate_complete_basis(1)};
      std::vector<PolVector>    p(&pols[0], &pols[3]);
      AnisotropicPolynomials<3> aniso(p);
      print_3d(aniso);
    }
    {
      PolVector                 pols[3] = {Pol::generate_complete_basis(1),
                                           Pol::generate_complete_basis(3),
                                           Pol::generate_complete_basis(1)};
      std::vector<PolVector>    p(&pols[0], &pols[3]);
      AnisotropicPolynomials<3> aniso(p);
      print_3d(aniso);
    }
    {
      PolVector                 pols[3] = {Pol::generate_complete_basis(1),
                                           Pol::generate_complete_basis(2),
                                           Pol::generate_complete_basis(3)};
      std::vector<PolVector>    p(&pols[0], &pols[3]);
      AnisotropicPolynomials<3> aniso(p);
      print_3d(aniso);
    }
  }

  template <class Pol>
  void
  check()
  {
    check_2d<Pol>();
    check_3d<Pol>();
  }

  DEAL_II_OUTPUT_TEST_CASE("anisotropic_2", "[geometry_info]")
  {
    deallog.push("Hierarchical");
    check<Hierarchical>();
    deallog.pop();
  }
} // namespace anisotropic_2

namespace coordinate_restriction
{
  /*
   * Test that CoordinateRestriction returns the derivatives of its underlying
   * function truncated correctly.
   */

  namespace
  {
    /*
     * A simple test-function which is constant in space, but varies
     * in each component.
     */
    template <int dim>
    class TestFunction : public Function<dim>
    {
    public:
      double
      value(const Point<dim> &, const unsigned int) const override
      {
        return 1;
      }

      Tensor<1, dim>
      gradient(const Point<dim> &, const unsigned int) const override
      {
        Tensor<1, dim> tensor;
        for (unsigned int i = 0; i < dim; ++i)
          tensor[i] = i + 1;
        return tensor;
      }

      SymmetricTensor<2, dim>
      hessian(const Point<dim> &, const unsigned int) const override
      {
        SymmetricTensor<2, dim> tensor;
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = 0; j < dim; ++j)
            tensor[i][j] = 1 + i + j;

        return tensor;
      }
    };

    /*
     * Create a CoordinateRestriction that has the incoming direction of the
     * above TestFunction restricted. Write value, gradient & hessian
     * to deallog to check that they are truncated as expected.
     */
    template <int dim>
    void
    test_truncates_derivatives_correctly(
      const unsigned int restricted_direction)
    {
      deallog << "Restricted direction = " << restricted_direction << std::endl;

      const TestFunction<dim> function;
      const double            coordinate_value = 0;

      const Functions::CoordinateRestriction<dim - 1> restriction(
        function, restricted_direction, coordinate_value);

      const Point<dim - 1> point;
      const unsigned int   component = 0;

      deallog << "value = " << restriction.value(point, component) << std::endl;
      deallog << "gradient = " << restriction.gradient(point, component)
              << std::endl;
      deallog << "Hessian = " << restriction.hessian(point, component)
              << std::endl;

      deallog << std::endl;
    }

    template <int dim>
    void
    test_all_coordinate_directions()
    {
      deallog << "dim = " << dim << std::endl;
      for (unsigned int direction = 0; direction < dim; ++direction)
        test_truncates_derivatives_correctly<dim>(direction);
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("coordinate_restriction", "[geometry_info]")
  {
    test_all_coordinate_directions<2>();
    test_all_coordinate_directions<3>();
  }
} // namespace coordinate_restriction

namespace coordinate_to_one_dim_higher
{
  /*
   * Lock all possible coordinates in dim + 1. For each locked coordinate, print
   * how the coordinates in dim dimensions map to the coordinates in dim + 1
   * dimensions.
   */
  template <int dim>
  void
  print_what_each_coordinate_maps_to()
  {
    deallog << "dim = " << dim << std::endl;

    for (unsigned int locked = 0; locked < dim + 1; ++locked)
      {
        deallog << "locked coordinate = " << locked << std::endl;
        for (unsigned int i = 0; i < dim; ++i)
          {
            deallog << i << " -> "
                    << internal::coordinate_to_one_dim_higher<dim>(locked, i)
                    << std::endl;
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("coordinate_to_one_dim_higher", "[geometry_info]")
  {
    print_what_each_coordinate_maps_to<1>();
    deallog << std::endl;
    print_what_each_coordinate_maps_to<2>();
  }
} // namespace coordinate_to_one_dim_higher

namespace create_higher_dim_point
{
  namespace
  {
    // Test the function create_higher_dim_point by making sure that we
    // can construct the point (x, y, z),
    const double x = 1, y = 2, z = 3;
    // for each possible component. That is, we test that we get the following
    // results:
    // {point, component, coordinate} ->  result
    //        {(y, z), 0, x}          -> (x, y, z)
    //        {(z, x), 1, y}          -> (x, y, z)
    //        {(y, z), 2, x}          -> (x, y, z)
    //
    // The same thing is done for the 2D case.
    void
    test3D()
    {
      const int dim = 3;
      deallog << "dim=" << dim << std::endl;
      {
        const unsigned int   component = 0;
        const Point<dim - 1> low_dim_point(y, z);
        const Point<dim>     point =
          internal::create_higher_dim_point(low_dim_point, component, x);
        deallog << "Point: " << point << std::endl;
      }
      {
        const unsigned int component = 1;
        // The order (z,x) here follows convention in
        // coordinate_to_one_dim_higher.
        const Point<dim - 1> low_dim_point(z, x);
        const Point<dim>     point =
          internal::create_higher_dim_point(low_dim_point, component, y);
        deallog << "Point: " << point << std::endl;
      }
      {
        const unsigned int component = 2;
        Point<dim - 1>     low_dim_point(x, y);
        Point<dim>         point =
          internal::create_higher_dim_point(low_dim_point, component, z);
        deallog << "Point: " << point << std::endl;
      }
    }

    void
    test2D()
    {
      const int dim = 2;
      deallog << "dim=" << dim << std::endl;
      {
        const unsigned int   component = 0;
        const Point<dim - 1> low_dim_point(y);
        const Point<dim>     point =
          internal::create_higher_dim_point(low_dim_point, component, x);
        deallog << "Point: " << point << std::endl;
      }
      {
        const unsigned int   component = 1;
        const Point<dim - 1> low_dim_point(x);
        const Point<dim>     point =
          internal::create_higher_dim_point(low_dim_point, component, y);
        deallog << "Point: " << point << std::endl;
      }
    }

    void
    test1D()
    {
      const int dim = 1;
      deallog << "dim=" << dim << std::endl;
      const unsigned int   component = 0;
      const Point<dim - 1> low_dim_point;
      const Point<dim>     point =
        internal::create_higher_dim_point(low_dim_point, component, x);
      deallog << "Point: " << point << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("create_higher_dim_point", "[geometry_info]")
  {
    test1D();
    test2D();
    test3D();
  }
} // namespace create_higher_dim_point

namespace geometric_utilities_01
{
  // check GeometricUtilities::Coordinates::to_spherical and
  // GeometricUtilities::Coordinates::from_spherical.

  using namespace dealii::GeometricUtilities::Coordinates;

  template <unsigned int dim, typename T>
  void
  print(T point1, T point2)
  {
    deallog << std::endl << "Point 1: ";
    for (unsigned int i = 0; i < dim; ++i)
      deallog << point1[i] << ' ';

    deallog << std::endl << "Point 2: ";
    for (unsigned int i = 0; i < dim; ++i)
      deallog << point2[i] << ' ';

    deallog << std::endl;
  }

  template <int dim>
  void
  test()
  {
    Assert(dim > 1, ExcNotImplemented());

    const Point<dim> origin;

    std::array<double, dim> sorigin;
    for (unsigned int d = 0; d < dim; ++d)
      sorigin[d] = 0.;

    Point<dim> one;
    for (unsigned int d = 0; d < dim; ++d)
      one[d] = 1.;

    std::array<double, dim> sone;
    sone[0] = std::sqrt(1. * dim);
    sone[1] = numbers::PI / 4;
    if (dim == 3)
      sone[2] = std::acos(1 / std::sqrt(3.));

    print<dim>(to_spherical(origin), sorigin);
    print<dim>(origin, from_spherical(sorigin));

    print<dim>(to_spherical(one), sone);
    print<dim>(one, from_spherical(sone));
  }

  void
  test3d()
  {
    const dealii::Point<3> x(1, 0, 0);
    const dealii::Point<3> y(0, 1, 0);
    const dealii::Point<3> z(0, 0, 1);

    std::array<double, 3> sx;
    sx[0] = 1.;
    sx[1] = 0;
    sx[2] = numbers::PI / 2;
    std::array<double, 3> sy;
    sy[0] = 1;
    sy[1] = numbers::PI / 2;
    sy[2] = numbers::PI / 2;
    std::array<double, 3> sz;
    sz[0] = 1.;
    sz[1] = 0.;
    sz[2] = 0.;

    print<3>(x, from_spherical(sx));
    print<3>(y, from_spherical(sy));
    print<3>(z, from_spherical(sz));

    print<3>(to_spherical(x), sx);
    print<3>(to_spherical(y), sy);
    print<3>(to_spherical(z), sz);

    const Point<3>        dateline(0, -1, 0);
    std::array<double, 3> sdateline;
    sdateline[0] = 1.;
    sdateline[1] = 3 * numbers::PI / 2;
    sdateline[2] = numbers::PI / 2;

    print<3>(dateline, from_spherical(sdateline));
    print<3>(to_spherical(dateline), sdateline);
  }

  DEAL_II_OUTPUT_TEST_CASE("geometric_utilities_01", "[geometry_info]")
  {
    test<2>();
    test<3>();
    test3d();
  }
} // namespace geometric_utilities_01

namespace geometric_utilities_02
{
  // check GeometricUtilities::Coordinates::to_spherical and
  // GeometricUtilities::Coordinates::from_spherical.

  template <int dim>
  void
  test()
  {
    for (double r = 0.1; r < 10; r += 0.35)
      for (double theta = 0; theta < 2 * numbers::PI; theta += numbers::PI / 3.)
        // Note: for phi=0 or Pi, \theta can be arbitrary and thereby we can't
        // have one-to-one correspondence
        for (double phi = 0.01; phi <= numbers::PI; phi += numbers::PI / 4.)
          {
            std::array<double, dim> sp;
            sp[0]        = r;
            sp[1]        = theta;
            sp[2]        = phi;
            Point<dim> p = GeometricUtilities::Coordinates::from_spherical(sp);
            const std::array<double, dim> sp2 =
              GeometricUtilities::Coordinates::to_spherical(p);
            for (unsigned int i = 0; i < dim; ++i)
              CATCH_REQUIRE(std::fabs(sp[i] - sp2[i]) <=
                            std::fabs(sp[i]) * 1e-10);
          }
  }

  CATCH_TEST_CASE("geometric_utilities_02", "[geometry_info]")
  {
    test<3>();
  }
} // namespace geometric_utilities_02

namespace geometry_info_1
{
  // check GeometryInfo::cell_to_child and back

  double
  rand_2()
  {
    return random_value<double>() * 4 - 2.;
  }

  template <int dim>
  void
  test()
  {
    // Output normal directions for each face
    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      {
        deallog << "Face " << f << ": n = ( ";
        for (unsigned int d = 0; d < dim; ++d)
          {
            if (d != 0)
              deallog << " , ";
            if (d == GeometryInfo<dim>::unit_normal_direction[f])
              deallog << GeometryInfo<dim>::unit_normal_orientation[f];
            else
              deallog << '0';
          }
        deallog << " )" << std::endl;
      }

    Point<dim> p;

    for (unsigned int ref_case_no = 1;
         ref_case_no <= RefinementPossibilities<dim>::isotropic_refinement;
         ++ref_case_no)
      {
        RefinementCase<dim> ref_case(ref_case_no);

        deallog << "RefinementCase=" << static_cast<unsigned int>(ref_case)
                << std::endl;
        // generate N random points in
        // [-2:2]^d, and transform them
        // back and forth between mother
        // and child cell
        const unsigned int N = 7;
        for (unsigned int i = 0; i < N; ++i)
          {
            for (unsigned int d = 0; d < dim; ++d)
              p[d] = rand_2();

            deallog << i << ' ' << p << ' '
                    << GeometryInfo<dim>::is_inside_unit_cell(p) << std::endl;
            for (unsigned int c = 0;
                 c < GeometryInfo<dim>::n_children(ref_case);
                 ++c)
              {
                const Point<dim> q =
                  GeometryInfo<dim>::cell_to_child_coordinates(p, c);
                const Point<dim> pp =
                  GeometryInfo<dim>::child_to_cell_coordinates(q, c);

                deallog << "    " << c << " [" << q << "] [" << pp << ']'
                        << std::endl;
                AssertThrow((p - pp).norm_square() < 1e-15 * 1e-15,
                            ExcInternalError());
                AssertThrow(GeometryInfo<dim>::is_inside_unit_cell(p) ==
                              GeometryInfo<dim>::is_inside_unit_cell(pp),
                            ExcInternalError());
              }
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_1", "[geometry_info]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace geometry_info_1

namespace geometry_info_10
{
  // Test GeometryInfo<dim>::unit_tangential_vectors

  template <int dim>
  void
  test()
  {
    for (const unsigned int i : GeometryInfo<dim>::face_indices())
      {
        const Tensor<1, dim> unit_normal_vector =
          GeometryInfo<dim>::unit_normal_vector[i];
        deallog << "Direction " << i << " = " << unit_normal_vector
                << std::endl;

        deallog << "Tangential vectors: ";
        for (const auto t : GeometryInfo<dim>::unit_tangential_vectors[i])
          deallog << t << " ; ";
        deallog << std::endl;
      }
    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_10", "[geometry_info]")
  {
    deallog.push("1d");
    test<1>();
    deallog.pop();
    deallog.push("2d");
    test<2>();
    deallog.pop();
    deallog.push("3d");
    test<3>();
    deallog.pop();
    deallog.push("4d");
    test<4>();
    deallog.pop();
  }
} // namespace geometry_info_10

namespace geometry_info_2
{
  // output all integer values and functions of GeometryInfo

  template <int dim>
  void
  test()
  {
    deallog << "max_children_per_cell "
            << GeometryInfo<dim>::max_children_per_cell << std::endl;
    deallog << "faces_per_cell    " << GeometryInfo<dim>::faces_per_cell
            << std::endl;
    deallog << "max_children_per_face "
            << GeometryInfo<dim>::max_children_per_face << std::endl;
    deallog << "vertices_per_cell " << GeometryInfo<dim>::vertices_per_cell
            << std::endl;
    deallog << "lines_per_cell    " << GeometryInfo<dim>::lines_per_cell
            << std::endl;
    deallog << "quads_per_cell    " << GeometryInfo<dim>::quads_per_cell
            << std::endl;
    deallog << "hexes_per_cell    " << GeometryInfo<dim>::hexes_per_cell
            << std::endl;

    deallog << "vertices_per_face " << GeometryInfo<dim>::vertices_per_face
            << std::endl;
    deallog << "lines_per_face    " << GeometryInfo<dim>::lines_per_face
            << std::endl;
    deallog << "quads_per_face    " << GeometryInfo<dim>::quads_per_face
            << std::endl;

    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      deallog << "face normal" << f << ' '
              << (GeometryInfo<dim>::unit_normal_orientation[f] > 0. ? '+' :
                                                                       '-')
              << 'x' << GeometryInfo<dim>::unit_normal_direction[f]
              << std::endl;

    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      {
        deallog << "face_children" << f << "[true ]";
        for (unsigned int v = 0; v < GeometryInfo<dim>::max_children_per_face;
             ++v)
          deallog << ' '
                  << GeometryInfo<dim>::child_cell_on_face(
                       RefinementCase<dim>::isotropic_refinement, f, v, true);
        deallog << std::endl;
        deallog << "face_children" << f << "[false]";
        for (unsigned int v = 0; v < GeometryInfo<dim>::max_children_per_face;
             ++v)
          deallog << ' '
                  << GeometryInfo<dim>::child_cell_on_face(
                       RefinementCase<dim>::isotropic_refinement, f, v, false);
        deallog << std::endl;
      }

    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      {
        deallog << "face_vertices" << f << "[true ]";
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v)
          deallog << ' '
                  << GeometryInfo<dim>::face_to_cell_vertices(f, v, true);
        deallog << std::endl;
        deallog << "face_vertices" << f << "[false]";
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v)
          deallog << ' '
                  << GeometryInfo<dim>::face_to_cell_vertices(f, v, false);
        deallog << std::endl;
      }

    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      {
        deallog << "face_lines" << f << "[true ]";
        for (unsigned int v = 1; v <= GeometryInfo<dim>::lines_per_face; ++v)
          deallog << ' '
                  << GeometryInfo<dim>::face_to_cell_lines(f, v - 1, true);
        deallog << std::endl;
        deallog << "face_lines" << f << "[false]";
        for (unsigned int v = 1; v <= GeometryInfo<dim>::lines_per_face; ++v)
          deallog << ' '
                  << GeometryInfo<dim>::face_to_cell_lines(f, v - 1, false);
        deallog << std::endl;
      }

    for (unsigned int f = 0; f < GeometryInfo<dim>::lines_per_cell; ++f)
      {
        deallog << "line_vertices" << f;
        for (const unsigned int v : GeometryInfo<1>::vertex_indices())
          deallog << ' ' << GeometryInfo<dim>::line_to_cell_vertices(f, v);
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_2", "[geometry_info]")
  {
    deallog.push("1d");
    test<1>();
    deallog.pop();
    deallog.push("2d");
    test<2>();
    deallog.pop();
    deallog.push("3d");
    test<3>();
    deallog.pop();
  }
} // namespace geometry_info_2

namespace geometry_info_3
{
  // check GeometryInfo::face_to_cell_vertices

  template <int dim>
  void
  test()
  {
    deallog << "Checking in " << dim << 'd' << std::endl;

    for (const unsigned int f : GeometryInfo<dim>::face_indices())
      for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v)
        {
          deallog << "Face " << f << ", vertex=" << v << ": ";
          deallog << GeometryInfo<dim>::face_to_cell_vertices(f, v, true)
                  << std::endl;
        }

    if (dim == 3)
      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v)
          {
            deallog << "Face " << f << ", vertex=" << v
                    << " (reverse orientation): ";
            deallog << GeometryInfo<dim>::face_to_cell_vertices(f, v, false)
                    << std::endl;
          }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_3", "[geometry_info]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace geometry_info_3

namespace geometry_info_4
{
  // check GeometryInfo::d_linear_shape_function

  template <int dim>
  void
  test()
  {
    deallog << "Checking in " << dim << 'd' << std::endl;

    // check phi_i(v_j) = delta_{ij}
    for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          const double phi_i = GeometryInfo<dim>::d_linear_shape_function(
            GeometryInfo<dim>::unit_cell_vertex(v), i);

          deallog << phi_i << std::endl;
          AssertThrow(phi_i == (i == v ? 1 : 0), ExcInternalError());
        }

    // check that
    //    sum_i phi_i(x) == 1
    // at all points. do so at every
    // vertex, and then at the center
    for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
      {
        double s = 0;
        for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
          s += GeometryInfo<dim>::d_linear_shape_function(
            GeometryInfo<dim>::unit_cell_vertex(v), i);
        AssertThrow(s == 1, ExcInternalError());

        deallog << "Sum of shape functions: " << s << std::endl;
      }
    {
      Point<dim> center;
      for (unsigned int i = 0; i < dim; ++i)
        center[i] = 0.5;

      double s = 0;
      for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
        s += GeometryInfo<dim>::d_linear_shape_function(center, i);
      AssertThrow(s == 1, ExcInternalError());

      deallog << "Sum of shape functions: " << s << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_4", "[geometry_info]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace geometry_info_4

namespace geometry_info_5
{
  // check GeometryInfo::d_linear_shape_function_gradient

  template <int dim>
  void
  test()
  {
    deallog << "Checking in " << dim << 'd' << std::endl;

    // check phi_i(v_j) = delta_{ij}
    for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          const Tensor<1, dim> phi_i_grad =
            GeometryInfo<dim>::d_linear_shape_function_gradient(
              GeometryInfo<dim>::unit_cell_vertex(v), i);

          deallog << phi_i_grad << std::endl;
        }

    // check that
    //    sum_i phi_i(x) == const
    // at all points by verifying that the
    // gradient of the sum of shape functions
    // is zero. do so at every vertex, and then
    // at the center
    for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
      {
        Tensor<1, dim> s;
        for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
          s += GeometryInfo<dim>::d_linear_shape_function_gradient(
            GeometryInfo<dim>::unit_cell_vertex(v), i);
        AssertThrow(s.norm() == 0, ExcInternalError());

        deallog << "Sum of shape functions: " << s << std::endl;
      }
    {
      Point<dim> center;
      for (unsigned int i = 0; i < dim; ++i)
        center[i] = 0.5;

      Tensor<1, dim> s;
      for (const unsigned int i : GeometryInfo<dim>::vertex_indices())
        s += GeometryInfo<dim>::d_linear_shape_function_gradient(center, i);
      AssertThrow(s.norm() == 0, ExcInternalError());

      deallog << "Sum of shape functions: " << s << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_5", "[geometry_info]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace geometry_info_5

namespace geometry_info_6
{
  // check GeometryInfo::alternating_form_at_vertices

  template <int dim>
  void
  test()
  {
    deallog << "Checking in " << dim << 'd' << std::endl;

    // check the determinant of the
    // transformation for the reference
    // cell. the determinant should be one in
    // that case
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);

      Tensor<0, dim> determinants[GeometryInfo<dim>::vertices_per_cell];
      GeometryInfo<dim>::alternating_form_at_vertices(vertices, determinants);
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          deallog << "Reference cell: " << determinants[v] << std::endl;
          AssertThrow(static_cast<double>(determinants[v]) == 1,
                      ExcInternalError());
        }
    }

    // try the same, but move squash the cell
    // in the x-direction by a factor of 10
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
          vertices[v][0] /= 10;
        }

      Tensor<0, dim> determinants[GeometryInfo<dim>::vertices_per_cell];
      GeometryInfo<dim>::alternating_form_at_vertices(vertices, determinants);
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          deallog << "Squashed cell: " << determinants[v] << std::endl;
          AssertThrow(static_cast<double>(determinants[v]) == 0.1,
                      ExcInternalError());
        }
    }

    // try the same, but move squash the cell
    // in the x-direction by a factor of 10 and
    // rotate it around the z-axis (unless in
    // 1d)
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
          vertices[v][0] /= 10;

          if (dim > 1)
            {
              std::swap(vertices[v][0], vertices[v][1]);
              vertices[v][1] *= -1;
            }
        }

      Tensor<0, dim> determinants[GeometryInfo<dim>::vertices_per_cell];
      GeometryInfo<dim>::alternating_form_at_vertices(vertices, determinants);
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          deallog << "Squashed+rotated cell: " << determinants[v] << std::endl;
          AssertThrow(static_cast<double>(determinants[v]) == 0.1,
                      ExcInternalError());
        }
    }

    // pinched cell
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
      vertices[1] /= 10;

      Tensor<0, dim> determinants[GeometryInfo<dim>::vertices_per_cell];
      GeometryInfo<dim>::alternating_form_at_vertices(vertices, determinants);
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        deallog << "Pinched cell: " << determinants[v] << std::endl;
    }

    // inverted cell
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
      std::swap(vertices[0], vertices[1]);

      Tensor<0, dim> determinants[GeometryInfo<dim>::vertices_per_cell];
      GeometryInfo<dim>::alternating_form_at_vertices(vertices, determinants);
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        deallog << "Inverted cell: " << determinants[v] << std::endl;
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_6", "[geometry_info]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace geometry_info_6

namespace geometry_info_7
{
  // check GeometryInfo::alternating_form_at_vertices for the faces of cells

  template <int dim>
  void
  test()
  {
    deallog << "Checking in " << dim << 'd' << std::endl;

    // check the determinant of the
    // transformation for the reference
    // cell. the determinant should be one in
    // that case
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);

      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        {
          Point<dim> face_vertices[GeometryInfo<dim>::vertices_per_face];
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            face_vertices[v] =
              vertices[GeometryInfo<dim>::face_to_cell_vertices(f, v)];

          Tensor<1, dim>
            alternating_forms[GeometryInfo<dim>::vertices_per_face];
          GeometryInfo<dim - 1>::alternating_form_at_vertices(
            face_vertices, alternating_forms);
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            {
              deallog << "Reference cell: face " << f << ": "
                      << alternating_forms[v] << std::endl;
              AssertThrow(alternating_forms[v].norm() == 1, ExcInternalError());
            }
        }
    }

    // try the same, but move squash the cell
    // in the x-direction by a factor of 10
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
          vertices[v][0] /= 10;
        }

      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        {
          Point<dim> face_vertices[GeometryInfo<dim>::vertices_per_face];
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            face_vertices[v] =
              vertices[GeometryInfo<dim>::face_to_cell_vertices(f, v)];
          Tensor<1, dim>
            alternating_forms[GeometryInfo<dim>::vertices_per_face];
          GeometryInfo<dim - 1>::alternating_form_at_vertices(
            face_vertices, alternating_forms);
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            {
              deallog << "Squashed cell: face " << f << ": "
                      << alternating_forms[v] << std::endl;
              // faces 0,1 should be
              // unaffected, but all
              // other faces are
              // squashed
              if (f < 2)
                {
                  AssertThrow(alternating_forms[v].norm() == 1,
                              ExcInternalError());
                }
              else
                {
                  AssertThrow(alternating_forms[v].norm() == 0.1,
                              ExcInternalError());
                }
            }
        }
    }

    // try the same, but move squash the cell
    // in the x-direction by a factor of 10 and
    // rotate it around the z-axis (unless in
    // 1d)
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
          vertices[v][0] /= 10;

          if (dim > 1)
            {
              std::swap(vertices[v][0], vertices[v][1]);
              vertices[v][1] *= -1;
            }
        }

      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        {
          Point<dim> face_vertices[GeometryInfo<dim>::vertices_per_face];
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            face_vertices[v] =
              vertices[GeometryInfo<dim>::face_to_cell_vertices(f, v)];
          Tensor<1, dim>
            alternating_forms[GeometryInfo<dim>::vertices_per_face];
          GeometryInfo<dim - 1>::alternating_form_at_vertices(
            face_vertices, alternating_forms);
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            {
              deallog << "Squashed+rotated cell: face " << f << ": "
                      << alternating_forms[v] << std::endl;

              // in 2d and 3d, faces 0,1 should be unaffected (just like for the
              // squashed cell, the rotation has nothing to do with face numbers
              // though the direction of the alternating form vector would have
              // rotated along)
              if (f < 2)
                {
                  AssertThrow(alternating_forms[v].norm() == 1,
                              ExcInternalError());
                }
              else
                {
                  AssertThrow(alternating_forms[v].norm() == 0.1,
                              ExcInternalError());
                }
            }
        }
    }

    // pinched cell
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
      vertices[1] /= 10;

      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        {
          Point<dim> face_vertices[GeometryInfo<dim>::vertices_per_face];
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            face_vertices[v] =
              vertices[GeometryInfo<dim>::face_to_cell_vertices(f, v)];
          Tensor<1, dim>
            alternating_forms[GeometryInfo<dim>::vertices_per_face];
          GeometryInfo<dim - 1>::alternating_form_at_vertices(
            face_vertices, alternating_forms);
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            deallog << "Pinched cell: face " << f << ": "
                    << alternating_forms[v] << std::endl;
        }
    }

    // inverted cell
    {
      Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell];
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        vertices[v] = GeometryInfo<dim>::unit_cell_vertex(v);
      std::swap(vertices[0], vertices[1]);

      for (const unsigned int f : GeometryInfo<dim>::face_indices())
        {
          Point<dim> face_vertices[GeometryInfo<dim>::vertices_per_face];
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            face_vertices[v] =
              vertices[GeometryInfo<dim>::face_to_cell_vertices(f, v)];

          Tensor<1, dim>
            alternating_forms[GeometryInfo<dim>::vertices_per_face];
          GeometryInfo<dim - 1>::alternating_form_at_vertices(
            face_vertices, alternating_forms);
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face;
               ++v)
            deallog << "Inverted cell: face " << f << ": "
                    << alternating_forms[v] << std::endl;
        }
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_7", "[geometry_info]")
  {
    test<2>();
    test<3>();
  }
} // namespace geometry_info_7

namespace geometry_info_8
{
  //
  // Test GeometryInfo<dim>::face_to_cell_vertices
  // for correct behavior under face_orientation face_flip and face_rotation
  //

  template <int dim>
  void
  test_vertices()
  {
    deallog << dim << "D:" << std::endl;

    for (const unsigned int i : GeometryInfo<dim>::face_indices())
      {
        deallog << "face " << i << ':' << std::endl;

        for (unsigned int o = 0; o < 8; ++o)
          {
            const std::bitset<3> orientation = o;

            deallog << "orientation " << orientation[0] << ", flip "
                    << orientation[1] << ", rotation " << orientation[2] << ':'
                    << std::endl
                    << "    ";

            for (unsigned int j = 0; j < GeometryInfo<dim>::vertices_per_face;
                 ++j)
              {
                deallog
                  << " (" << j << " -> "
                  << GeometryInfo<dim>::face_to_cell_vertices(
                       i, j, orientation[0], orientation[1], orientation[2])
                  << " )";
              }
            deallog << std::endl;
          }
      }
  }

  template <int dim>
  void
  test_lines()
  {
    deallog << dim << "D:" << std::endl;

    for (const unsigned int i : GeometryInfo<dim>::face_indices())
      {
        deallog << "face " << i << ':' << std::endl;

        for (unsigned int o = 0; o < 8; ++o)
          {
            const std::bitset<3> orientation = o;

            deallog << "orientation " << orientation[0] << ", flip "
                    << orientation[1] << ", rotation " << orientation[2] << ':'
                    << std::endl
                    << "    ";

            for (unsigned int j = 0; j < GeometryInfo<dim>::lines_per_face; ++j)
              {
                deallog << " (" << j << " -> "
                        << GeometryInfo<dim>::face_to_cell_lines(i,
                                                                 j,
                                                                 orientation[0],
                                                                 orientation[1],
                                                                 orientation[2])
                        << " )";
              }
            deallog << std::endl;
          }
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_8", "[geometry_info]")
  {
    deallog << std::endl
            << "GeometryInfo<dim>::face_to_cell_vertices:" << std::endl;

    test_vertices<1>();
    test_vertices<2>();
    test_vertices<3>();

    deallog << std::endl
            << std::endl
            << "GeometryInfo<dim>::face_to_cell_lines:" << std::endl;

    test_lines<2>();
    test_lines<3>();
  }
} // namespace geometry_info_8

namespace geometry_info_9
{
  // Test GeometryInfo<dim>::unit_normal_vector

  DeclException3(ExcWrongValue,
                 double,
                 double,
                 double,
                 << arg1 << " != " << arg2 << " with delta = " << arg3);

  template <int dim>
  void
  test()
  {
    for (const unsigned int i : GeometryInfo<dim>::face_indices())
      {
        const Tensor<1, dim> unit_normal_vector =
          GeometryInfo<dim>::unit_normal_vector[i];
        deallog << "Direction " << i << " = " << unit_normal_vector
                << std::endl;
        // check consistency with other arrays within GeometryInfo
        for (unsigned int j = 0; j < dim; ++j)
          {
            const double obtained = unit_normal_vector[j];
            const double expected =
              (j == GeometryInfo<dim>::unit_normal_direction[i]) ?
                static_cast<double>(
                  GeometryInfo<dim>::unit_normal_orientation[i]) :
                0;
            AssertThrow(obtained == expected,
                        ExcWrongValue(obtained, expected, obtained - expected));
          }
      }
    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("geometry_info_9", "[geometry_info]")
  {
    deallog.push("1d");
    test<1>();
    deallog.pop();
    deallog.push("2d");
    test<2>();
    deallog.pop();
    deallog.push("3d");
    test<3>();
    deallog.pop();
  }
} // namespace geometry_info_9

namespace point_restriction
{
  /*
   * Test that PointRestriction returns the derivatives of its underlying
   * function truncated correctly.
   */

  namespace
  {
    /*
     * A simple test-function which is constant in space, but varies
     * in each gradient component, and on the diagonal of the Hessian.
     */
    template <int dim>
    class TestFunction : public Function<dim>
    {
    public:
      double
      value(const Point<dim> &, const unsigned int) const override
      {
        return 1;
      }

      Tensor<1, dim>
      gradient(const Point<dim> &, const unsigned int) const override
      {
        Tensor<1, dim> tensor;
        for (unsigned int i = 0; i < dim; ++i)
          tensor[i] = i + 1;
        return tensor;
      }

      SymmetricTensor<2, dim>
      hessian(const Point<dim> &, const unsigned int) const override
      {
        SymmetricTensor<2, dim> tensor;
        for (unsigned int i = 0; i < dim; ++i)
          tensor[i][i] = i + 1;

        return tensor;
      }
    };

    /*
     * Create a PointRestriction that has the incoming direction open and has
     * the above TestFunction as underlying function. Check that the values that
     *
     * PointRestriction::values
     * PointRestriction::gradient
     * PointRestriction::hessian
     *
     * return are
     *
     * value
     * gradient[open_direction]
     * hessian[open_direction][open_direction]
     *
     * where value, gradient and hessian are the values from TestFunction.
     */
    template <int dim>
    void
    test_truncates_derivatives_correctly(const unsigned int open_direction)
    {
      deallog << "open direction = " << open_direction << std::endl;
      const Point<dim - 1>    locked_point;
      const TestFunction<dim> function;

      const Functions::PointRestriction<dim - 1> restriction(function,
                                                             open_direction,
                                                             locked_point);

      const Point<1>     point;
      const unsigned int component = 0;

      deallog << restriction.value(point, component) << std::endl;
      deallog << restriction.gradient(point, component) << std::endl;
      deallog << restriction.hessian(point, component) << std::endl;

      deallog << std::endl;
    }

    template <int dim>
    void
    test_all_coordinate_directions()
    {
      deallog << "dim = " << dim << std::endl;

      for (unsigned int direction = 0; direction < dim; ++direction)
        test_truncates_derivatives_correctly<dim>(direction);
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("point_restriction", "[geometry_info]")
  {
    test_all_coordinate_directions<2>();
    test_all_coordinate_directions<3>();
  }
} // namespace point_restriction
