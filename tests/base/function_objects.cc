// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2007 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/auto_derivative_function.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/flow_function.h>
#include <deal.II/base/function.h>
#include <deal.II/base/function_bessel.h>
#include <deal.II/base/function_derivative.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/function_signed_distance.h>
#include <deal.II/base/function_spherical.h>
#include <deal.II/base/function_tools.h>
#include <deal.II/base/geometric_utilities.h>
#include <deal.II/base/incremental_function.h>
#include <deal.II/base/job_identifier.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <boost/core/demangle.hpp>

#include <string>
#include <typeinfo>
#include <vector>

#include "../catch_output.h"
#include "functions.h"

// Verify that the new C++17 Bessel function produces equivalent output to jn.
DEAL_II_OUTPUT_TEST_CASE("bessel_function_values", "[function_objects]")
{
  for (unsigned int order = 0; order < 3; order += 1)
    for (double wave_n = 0.; wave_n < 4.0; wave_n += 1.5)
      for (double x = 1.0; x < 2.0; x += 0.5)
        for (double y = 2.0; y < 3.0; y += 0.5)
          {
            Functions::Bessel1<2> bessel(order, wave_n, Point<2>(x, y));

            const Point<2> new_point(x + 0.1, y + 0.1);
            deallog << "value at (" << new_point[0] << ", " << new_point[1]
                    << ") = " << bessel.value(new_point) << std::endl;
            deallog << "gradient at (" << new_point[0] << ", " << new_point[1]
                    << ") = " << bessel.gradient(new_point) << std::endl;
          }
}

namespace function_derivative
{
  // Check automatic differentiation

  template <int dim>
  void
  check_derivative_order(const std::vector<Tensor<1, dim>> &gradients,
                         FunctionDerivative<dim>           &df,
                         const Quadrature<dim>             &quadrature,
                         const unsigned int                 direction,
                         const double                       order)
  {
    std::vector<double> derivatives(quadrature.size());
    std::vector<double> differences(quadrature.size());

    // Compute derivatives with one
    // step size and store errors
    df.set_h(1.e-2);
    df.value_list(quadrature.get_points(), derivatives);
    for (unsigned int i = 0; i < gradients.size(); ++i)
      differences[i] = gradients[i][direction] - derivatives[i];

    df.set_h(5.e-3);
    df.value_list(quadrature.get_points(), derivatives);

    // Expected reduction
    const double expected = std::pow(.5, order);

    for (unsigned int i = 0; i < gradients.size(); ++i)
      {
        const double reduction =
          std::fabs(gradients[i][direction] - derivatives[i]) /
          std::fabs(differences[i]);
        if (reduction > 1.2 * expected || reduction < .8 * expected)
          deallog << "Derivative error " << direction << ' ' << order << ' '
                  << i << "   " << reduction << std::endl;
      }
  }

  template <int dim>
  void
  check_hessian_order(const std::vector<double> &values,
                      FunctionDerivative<dim>   &df,
                      const Quadrature<dim>     &quadrature,
                      const Point<dim>          &k,
                      const unsigned int         direction,
                      const double               order)
  {
    std::vector<Tensor<1, dim>> derivatives(quadrature.size());
    std::vector<Tensor<1, dim>> differences(quadrature.size());

    const double h = (order < 3) ? 1.e-2 : 1.e-1;
    // Compute derivatives with one
    // step size and store errors
    df.set_h(h);
    df.gradient_list(quadrature.get_points(), derivatives);
    for (unsigned int i = 0; i < values.size(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        // Use what we know about
        // derivatives of the sine wave
        differences[i][d] =
          -values[i] * k[direction] * k[d] - derivatives[i][d];

    df.set_h(h / 2.);
    df.gradient_list(quadrature.get_points(), derivatives);

    // Expected reduction
    const double expected = std::pow(.5, order);

    for (unsigned int i = 0; i < values.size(); ++i)
      for (unsigned int d = 0; d < dim; ++d)
        {
          const double reduction =
            std::fabs(-values[i] * k[direction] * k[d] - derivatives[i][d]) /
            std::fabs(differences[i][d]);
          if (reduction > 1.2 * expected || reduction < .8 * expected)
            deallog << "Hessian error " << direction << ' ' << d << ' ' << order
                    << ' ' << i << "   " << reduction << "   " << expected
                    << "   " << differences[i][d] << std::endl;
        }
  }

  template <int dim>
  void
  check_sine(unsigned int nquad)
  {
    QGauss<dim> quadrature(nquad);

    Point<dim> wave_vector;
    for (unsigned int d = 0; d < dim; ++d)
      wave_vector[d] = d + 2.;

    Functions::FourierSineFunction<dim> f(wave_vector);

    std::vector<double>         values(quadrature.size());
    std::vector<Tensor<1, dim>> gradients(quadrature.size());

    f.value_list(quadrature.get_points(), values);
    f.gradient_list(quadrature.get_points(), gradients);

    // Check derivatives in all directions
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << "Direction " << d << std::endl;
        Point<dim> dir;
        dir[d] = 1.;
        deallog.push("Euler");
        FunctionDerivative<dim> df(f, dir, 1.e-4);
        check_derivative_order(gradients, df, quadrature, d, 2);
        check_hessian_order(values, df, quadrature, wave_vector, d, 2);
        deallog.pop();
        deallog.push("UpwindEuler");
        df.set_formula(FunctionDerivative<dim>::UpwindEuler);
        check_derivative_order(gradients, df, quadrature, d, 1);
        check_hessian_order(values, df, quadrature, wave_vector, d, 1);
        deallog.pop();
        deallog.push("FourthOrder");
        df.set_formula(FunctionDerivative<dim>::FourthOrder);
        check_derivative_order(gradients, df, quadrature, d, 4);
        check_hessian_order(values, df, quadrature, wave_vector, d, 4);
        deallog.pop();
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("function_derivative", "[function_objects]")
  {
    check_sine<2>(3);
    check_sine<3>(3);
  }
} // namespace function_derivative

// Check FunctionFromFunctionObjects implementation

// Test the lambda function object.
DEAL_II_OUTPUT_TEST_CASE("function_from_function_objects_01",
                         "[function_objects]")
{
  // Scalar function:
  auto val1 = [](const Point<2> &p) { return p.square(); };
  auto val2 = [](const Point<2> &p) { return 2 * p[0]; };

  auto grad1 = [](const Point<2> &p) { return 2 * Tensor<1, 2>(p); };
  auto grad2 = [](const Point<2> &) { return 2 * Tensor<1, 2>({1, 0}); };

  FunctionFromFunctionObjects<2> fun1({val1});
  FunctionFromFunctionObjects<2> fun2({val1, val2});

  FunctionFromFunctionObjects<2> fun3({val1}, {grad1});
  FunctionFromFunctionObjects<2> fun4({val1, val2}, {grad1, grad2});

  Point<2> p(1, 2);

  deallog << fun1.value(p) << std::endl;

  Vector<double> v(2);
  fun2.vector_value(p, v);
  deallog << v(0) << ' ' << v(1) << std::endl;

  deallog << fun3.gradient(p) << std::endl;

  std::vector<Tensor<1, 2>> g(2);
  fun4.vector_gradient(p, g);
  deallog << g[0] << ", " << g[1] << std::endl;
}

namespace function_signed_distance_01
{
  /**
   * Test the classes Functions::SignedDistance::Sphere and
   * Functions::SignedDistance::Plane, by creating an object of each class and
   * calling the value, gradient and hessian functions at a point where we know
   * what the function values should be.
   */

  namespace
  {
    template <int dim>
    void
    print_derivatives_at_point(const Function<dim> &function,
                               const Point<dim>    &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "value = " << function.value(point) << std::endl;
      deallog << "gradient = " << function.gradient(point) << std::endl;
      deallog << "Hessian = " << function.hessian(point) << std::endl;
    }

    template <int dim>
    void
    test_sphere_level_set()
    {
      deallog << "test_sphere_level_set" << std::endl;

      const Point<dim> center;
      const double     radius = 1;

      const Functions::SignedDistance::Sphere<dim> level_set(center, radius);

      Point<dim> point;
      point[0] = 2 * radius;

      print_derivatives_at_point(level_set, point);
    }

    template <int dim>
    void
    test_plane_level_set()
    {
      deallog << "test_plane_level_set" << std::endl;

      const Point<dim>     point_in_plane;
      const Tensor<1, dim> normal = Point<dim>::unit_vector(0);

      const Functions::SignedDistance::Plane<dim> level_set(point_in_plane,
                                                            normal);

      Point<dim> point;
      for (unsigned int i = 0; i < dim; ++i)
        point[i] = 1;

      print_derivatives_at_point(level_set, point);
    }

    template <int dim>
    void
    run_test()
    {
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;
      test_sphere_level_set<dim>();
      deallog << std::endl;
      test_plane_level_set<dim>();
      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("function_signed_distance_01", "[function_objects]")
  {
    run_test<1>();
    run_test<2>();
    run_test<3>();
  }
} // namespace function_signed_distance_01

namespace function_signed_distance_02
{
  /**
   * Test the class Functions::SignedDistance::Ellipsoid by creating an object
   * of the class and calling the value function at points where we know what
   * the function values should be.
   */

  namespace
  {
    template <int dim>
    void
    print_value_and_gradient_at_point(const Function<dim> &function,
                                      const Point<dim>    &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "value = " << function.value(point) << std::endl;
      deallog << "gradient = " << function.gradient(point) << std::endl;
    }

    void
    test_ellipsoid_signed_distance_1d()
    {
      static constexpr int dim = 1;

      deallog << "test_ellipsoid_signed_distance" << std::endl;
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      const Point<dim>              center(1.);
      const std::array<double, dim> radii{{2.}};

      const Functions::SignedDistance::Ellipsoid<dim> ellipsoid(center, radii);

      deallog << "center" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, center);
      deallog << "inside" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(0.));
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(1.5));
      deallog << "on ellipse" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(-1.));
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(3.));
      deallog << "outside" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(-2.));
      print_value_and_gradient_at_point(ellipsoid, Point<dim>(6.));

      deallog << std::endl;
    }

    void
    test_ellipsoid_signed_distance_2d()
    {
      static constexpr int dim = 2;

      deallog << "test_ellipsoid_signed_distance" << std::endl;
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      const Point<dim>              center(3., 2.);
      const std::array<double, dim> radii{{1., 2.}};

      const Functions::SignedDistance::Ellipsoid<dim> ellipsoid(center, radii);

      deallog << "center" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, center);
      deallog << "inside" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, {3., 1.});
      print_value_and_gradient_at_point(ellipsoid, {3.5, 2.});
      print_value_and_gradient_at_point(ellipsoid, {3.1, 1.9});
      deallog << "on ellipse" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, {2., 2.});
      print_value_and_gradient_at_point(ellipsoid, {3., 4.});
      print_value_and_gradient_at_point(ellipsoid, {2.5, 2. + std::sqrt(3.)});
      deallog << "outside" << std::endl;
      print_value_and_gradient_at_point(ellipsoid, {3., -1.});
      print_value_and_gradient_at_point(ellipsoid, {-1., 2.});
      print_value_and_gradient_at_point(ellipsoid, {0., 0.});
      print_value_and_gradient_at_point(ellipsoid, {4., 5.});

      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("function_signed_distance_02", "[function_objects]")
  {
    test_ellipsoid_signed_distance_1d();
    test_ellipsoid_signed_distance_2d();
  }
} // namespace function_signed_distance_02

namespace function_signed_distance_03
{
  /**
   * Test the class Functions::SignedDistance::Rectangle by creating an object
   * of the class and calling the value function at points where we know what
   * the function values should be.
   */

  namespace
  {
    template <int dim>
    void
    print_value_at_point(const Function<dim> &function, const Point<dim> &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "value = " << function.value(point) << std::endl;
    }

    void
    test_rectangle_signed_distance_1d()
    {
      static constexpr int dim = 1;

      deallog << "test_rectangle_signed_distance" << std::endl;
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      const Point<dim> bl(0);
      const Point<dim> tr(1);
      const Point<dim> center(0.5);

      const Functions::SignedDistance::Rectangle<dim> rectangle(bl, tr);

      deallog << "center" << std::endl;
      print_value_at_point(rectangle, center);
      deallog << "inside" << std::endl;
      print_value_at_point(rectangle, Point<dim>(0.25));
      print_value_at_point(rectangle, Point<dim>(0.75));
      deallog << "on rectangle" << std::endl;
      print_value_at_point(rectangle, bl);
      print_value_at_point(rectangle, tr);
      deallog << "outside" << std::endl;
      print_value_at_point(rectangle, Point<dim>(-0.5));
      print_value_at_point(rectangle, Point<dim>(1.5));

      deallog << std::endl;
    }

    void
    test_rectangle_signed_distance_2d()
    {
      static constexpr int dim = 2;

      deallog << "test_rectangle_signed_distance" << std::endl;
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      const Point<dim> bl(0, 0);
      const Point<dim> tr(1, 1);
      const Point<dim> center(0.5, 0.5);

      const Functions::SignedDistance::Rectangle<dim> rectangle(bl, tr);

      deallog << "center" << std::endl;
      print_value_at_point(rectangle, center);
      deallog << "inside" << std::endl;
      print_value_at_point(rectangle, Point<dim>(0.25, 0.25));
      print_value_at_point(rectangle, Point<dim>(0.75, 0.25));
      print_value_at_point(rectangle, Point<dim>(0.75, 0.75));
      print_value_at_point(rectangle, Point<dim>(0.25, 0.75));
      deallog << "on rectangle" << std::endl;
      print_value_at_point(rectangle, Point<dim>(0., 0.5));
      print_value_at_point(rectangle, Point<dim>(1.0, 0.5));
      print_value_at_point(rectangle, Point<dim>(1.0, 0.5123));
      print_value_at_point(rectangle, Point<dim>(0.0, 0.5123));
      deallog << "outside" << std::endl;

      for (double step = 0; step < 2.1; step += 0.5)
        {
          print_value_at_point(rectangle, Point<dim>(step, -1));
          print_value_at_point(rectangle, Point<dim>(step, 2));
        }
      for (double step = 0; step < 2.1; step += 0.5)
        {
          print_value_at_point(rectangle, Point<dim>(-1, step));
          print_value_at_point(rectangle, Point<dim>(2, step));
        }

      deallog << std::endl;
    }

    void
    test_rectangle_signed_distance_3d()
    {
      static constexpr int dim = 3;

      deallog << "test_rectangle_signed_distance" << std::endl;
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      const Point<dim> bl(0, 0, 0);
      const Point<dim> tr(1, 1, 1);
      const Point<dim> center(0.5, 0.5, 0.5);

      const Functions::SignedDistance::Rectangle<dim> rectangle(bl, tr);

      deallog << "center" << std::endl;
      print_value_at_point(rectangle, center);
      deallog << "inside" << std::endl;
      print_value_at_point(rectangle, Point<dim>(0.25, 0.25, 0.25));
      print_value_at_point(rectangle, Point<dim>(0.75, 0.25, 0.25));
      print_value_at_point(rectangle, Point<dim>(0.75, 0.75, 0.25));
      print_value_at_point(rectangle, Point<dim>(0.25, 0.75, 0.25));
      deallog << "on rectangle" << std::endl;
      print_value_at_point(rectangle, Point<dim>(0., 0.5, 0.5));
      print_value_at_point(rectangle, Point<dim>(0.5, 0., 0.5));
      print_value_at_point(rectangle, Point<dim>(0.5, 0.5, 0.));
      print_value_at_point(rectangle, Point<dim>(1., 0.5, 0.5));
      print_value_at_point(rectangle, Point<dim>(0.5, 1., 0.5));
      print_value_at_point(rectangle, Point<dim>(0.5, 0.5, 1.));
      deallog << "outside" << std::endl;
      print_value_at_point(rectangle, Point<dim>(-1, 0, 0));
      print_value_at_point(rectangle, Point<dim>(2, 0, 0));
      print_value_at_point(rectangle, Point<dim>(0, -1, 0));
      print_value_at_point(rectangle, Point<dim>(0, 2, 0));
      print_value_at_point(rectangle, Point<dim>(0, 0, -1));
      print_value_at_point(rectangle, Point<dim>(0, 0, 2));
      print_value_at_point(rectangle, Point<dim>(0, -1, 2));
      print_value_at_point(rectangle, Point<dim>(-1, 2, 0));
      print_value_at_point(rectangle, Point<dim>(2, 0, -1));
      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("function_signed_distance_03", "[function_objects]")
  {
    test_rectangle_signed_distance_1d();
    test_rectangle_signed_distance_2d();
    test_rectangle_signed_distance_3d();
  }
} // namespace function_signed_distance_03

namespace function_signed_distance_04
{
  /**
   * Test the classes Functions::SignedDistance::ZalesakDisk by creating an
   * object of each class and calling the value functions at a point where we
   * know what the function values should be.
   */

  namespace
  {
    template <int dim>
    void
    print_values_at_point(const Function<dim> &function,
                          const Point<dim>    &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "value = " << function.value(point) << std::endl;
    }

    template <int dim>
    void
    test_disk_level_set()
    {
      deallog << "test_zalesak_disk_level_set" << std::endl;

      const Point<dim> center;
      const double     radius = 1;

      const Functions::SignedDistance::ZalesakDisk<dim> level_set(
        center, radius, radius * 0.5, 0.75 * radius);

      {
        Point<dim> p;

        deallog << "center" << std::endl;
        print_values_at_point(level_set, p);
        deallog << "inside" << std::endl;
        p[0] += 0.1;
        print_values_at_point(level_set, p);
        p[0] = 0.3;
        print_values_at_point(level_set, p);
      }
      deallog << "notch" << std::endl;
      Point<dim> p;
      p[dim - 1]              = -0.45;
      p[std::max(0, dim - 2)] = -0.1;
      print_values_at_point(level_set, p);
      deallog << "outside" << std::endl;
      p[dim - 1] = -2;
      print_values_at_point(level_set, p);
      p[dim - 1]              = -1.2;
      p[0]                    = -0.3;
      p[std::max(0, dim - 2)] = -0.3;
      print_values_at_point(level_set, p);
      p[dim - 1]              = -2;
      p[0]                    = 0;
      p[std::max(0, dim - 2)] = 0;
      print_values_at_point(level_set, p);
      p[dim - 1] = 2;
      print_values_at_point(level_set, p);
      p[0] = -2;
      print_values_at_point(level_set, p);
      p[0] = 2;
      print_values_at_point(level_set, p);
    }

    template <int dim>
    void
    run_test()
    {
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;
      test_disk_level_set<dim>();
      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("function_signed_distance_04", "[function_objects]")
  {
    run_test<1>();
    run_test<2>();
    run_test<3>();
  }
} // namespace function_signed_distance_04

namespace function_signed_distance_05
{
  /**
   * Test the class Functions::SignedDistance::InfiniteCylinder by creating an
   * object and evaluating the level set at points where the expected values
   * are known.
   */

  // set this flag to true to enable vtu output for visualizing the level set.
  constexpr bool enable_vtu = false;

  namespace
  {
    template <int dim>
    void
    print_values_at_point(const Function<dim> &function,
                          const Point<dim>    &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "value = " << function.value(point) << std::endl;
    }

    template <int dim>
    void
    print_gradient_at_point(const Function<dim> &function,
                            const Point<dim>    &point)
    {
      deallog << "point = " << point << std::endl;
      deallog << "gradient = " << function.gradient(point) << std::endl;
    }

    template <int dim>
    void
    output_signed_distance_vtu(const Function<dim> &signed_distance,
                               const std::string   &filename)
    {
      if (not enable_vtu)
        return;

      Triangulation<dim> triangulation;
      GridGenerator::hyper_cube(triangulation, -3, 3);
      triangulation.refine_global(5);

      FE_Q<dim>       fe(1);
      DoFHandler<dim> dof_handler(triangulation);
      dof_handler.distribute_dofs(fe);

      Vector<double> values(dof_handler.n_dofs());

      VectorTools::interpolate(dof_handler, signed_distance, values);

      DataOut<dim> data_out;
      data_out.attach_dof_handler(dof_handler);
      data_out.add_data_vector(values, "signed_distance");

      data_out.build_patches();

      std::ofstream output(filename);
      data_out.write_vtu(output);
    }

    template <int dim>
    void
    test_infinite_cylinder_signed_distance()
    {
      deallog << "test_infinite_cylinder_signed_distance" << std::endl;

      const Point<dim> axis_point;

      Tensor<1, dim> axis;
      axis[dim - 1] = 1.0; // align with last coordinate direction

      const double radius = 1.0;

      const Functions::SignedDistance::InfiniteCylinder<dim> signed_distance(
        radius, axis, axis_point);

      output_signed_distance_vtu<dim>(signed_distance,
                                      "cylinder_dim" + std::to_string(dim) +
                                        ".vtu");
      Point<dim> p;

      // ---------------------------------------------------------
      deallog << "on axis (singular case)" << std::endl;
      p = Point<dim>();
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "inside" << std::endl;
      p    = Point<dim>();
      p[0] = 0.5; // r = 0.5 < 1
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "on surface" << std::endl;
      p    = Point<dim>();
      p[0] = 1.0; // r = 1
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "outside" << std::endl;
      p    = Point<dim>();
      p[0] = 2.0; // r = 2
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "diagonal in cross-section" << std::endl;
      p = Point<dim>();
      if (dim > 1)
        {
          p[0] = 1.0;
          p[1] = 1.0; // r = sqrt(2)
        }
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "shift along axis" << std::endl;
      p          = Point<dim>();
      p[0]       = 0.5;
      p[dim - 1] = 10.0; // move along axis
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "far outside" << std::endl;
      p    = Point<dim>();
      p[0] = 3.0;
      if (dim > 1)
        p[1] = 4.0; // r = 5
      print_values_at_point(signed_distance, p);

      deallog << "gradient tests" << std::endl;

      {
        p    = Point<dim>();
        p[0] = 1.0;

        deallog << "surface point in x-direction" << std::endl;
        print_gradient_at_point(signed_distance, p);
      }

      {
        p    = Point<dim>();
        p[0] = 2.0;

        deallog << "outside point in x-direction" << std::endl;
        print_gradient_at_point(signed_distance, p);
      }

      if (dim > 1)
        {
          p    = Point<dim>();
          p[0] = 1.0;
          p[1] = 1.0;

          deallog << "diagonal cross-section point" << std::endl;
          print_gradient_at_point(signed_distance, p);
        }

      {
        p          = Point<dim>();
        p[0]       = 1.0;
        p[dim - 1] = 10.0;

        deallog << "shifted along axis" << std::endl;
        print_gradient_at_point(signed_distance, p);
      }
    }

    template <int dim>
    void
    test_infinite_cylinder_signed_distance_shifted_axis()
    {
      deallog << "shifted + angled axis test" << std::endl;

      Point<dim> axis_point;
      axis_point[0] = 1.0;
      if (dim > 1)
        axis_point[1] = -1.0;

      Tensor<1, dim> axis;
      if (dim == 1)
        axis[0] = 1.0;
      else
        {
          axis[0] = 1.0;
          axis[1] = 1.0;
          if (dim > 2)
            axis[2] = 0.0;
          axis /= axis.norm();
        }

      const double radius = 1.0;

      const Functions::SignedDistance::InfiniteCylinder<dim> signed_distance(
        radius, axis, axis_point);

      output_signed_distance_vtu<dim>(signed_distance,
                                      "cylinder_shifted_dim" +
                                        std::to_string(dim) + ".vtu");

      // ---------------------------------------------------------
      deallog << "point on axis" << std::endl;
      Point<dim> p = axis_point;
      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "point on surface (orthogonal direction)" << std::endl;

      Point<dim> n;
      if (dim > 1)
        {
          // construct a vector orthogonal to axis in 2D/3D
          n[0] = axis[1];
          n[1] = -axis[0];
          if (dim > 2)
            n[2] = 0.0;

          n /= n.norm();
        }
      else
        n[0] = 0.0;

      p = axis_point;
      for (unsigned int i = 0; i < dim; ++i)
        p[i] += radius * n[i];

      print_values_at_point(signed_distance, p);
      print_gradient_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "inside point" << std::endl;

      p = axis_point;
      for (unsigned int i = 0; i < dim; ++i)
        p[i] += 0.5 * radius * n[i];

      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "outside point" << std::endl;

      p = axis_point;
      for (unsigned int i = 0; i < dim; ++i)
        p[i] += 2.0 * radius * n[i];

      print_values_at_point(signed_distance, p);

      // ---------------------------------------------------------
      deallog << "shift along axis" << std::endl;

      p = axis_point;
      for (unsigned int i = 0; i < dim; ++i)
        p[i] += 0.5 * radius * n[i];

      for (unsigned int i = 0; i < dim; ++i)
        p[i] += 5.0 * axis[i]; // move along axis

      print_values_at_point(signed_distance, p);
      print_gradient_at_point(signed_distance, p);
    }

    template <int dim>
    void
    run_test()
    {
      deallog << "dim = " << dim << std::endl;
      deallog << std::endl;

      test_infinite_cylinder_signed_distance<dim>();
      test_infinite_cylinder_signed_distance_shifted_axis<dim>();

      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("function_signed_distance_05", "[function_objects]")
  {
    run_test<2>();
    run_test<3>();
  }
} // namespace function_signed_distance_05

namespace functions_incremental_01
{
  // test IncrementalFunction

  // homogeneous linear in time function
  template <int dim>
  class MyFunc : public Function<dim>
  {
  public:
    MyFunc(const double a, const double b)
      : Function<dim>(dim)
      , a(a)
      , b(b)
    {}

    virtual double
    value(const Point<dim> & /*p*/,
          const unsigned int component = 0) const override
    {
      (void)component;
      return a * this->get_time() + b;
    }

    virtual void
    vector_value(const Point<dim> & /*p*/,
                 Vector<double> &values) const override
    {
      for (unsigned int i = 0; i < dim; ++i)
        values[i] = a * this->get_time() + b;
    }

  private:
    const double a;
    const double b;
  };

  template <int dim>
  void
  check()
  {
    Vector<double> v1(dim);
    Vector<double> v2(dim);
    Vector<double> v3(dim);

    const Point<dim> point;

    MyFunc<dim>                         func(0.5, 10);
    Functions::IncrementalFunction<dim> inc(func);

    // default delta is zero:
    inc.set_time(1.0);

    std::vector<std::pair<double, double>> time_delta = {{1.0, 0.}, {1.0, 0.2}};

    for (auto &el : time_delta)
      {
        deallog << "time = " << el.first << " delta = " << el.second
                << std::endl;
        func.set_time(el.first);
        func.vector_value(point, v1);
        v1.print(deallog.get_file_stream());
        deallog << '-' << std::endl;

        func.set_time(el.first - el.second);
        func.vector_value(point, v2);
        v2.print(deallog.get_file_stream());
        deallog << '=' << std::endl;

        inc.set_time(el.first);
        inc.set_decrement(el.second);
        inc.vector_value(point, v3);
        v3.print(deallog.get_file_stream());

        v1.add(-1, v2);
        v1.add(-1, v3);
        AssertThrow(v1.l2_norm() == 0., ExcInternalError());
      }

    deallog << "Ok" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_incremental_01", "[function_objects]")
  {
    check<2>();
  }
} // namespace functions_incremental_01

namespace functions_incremental_02
{
  // Check that IncrementalFunction resets the wrapped function time
  // to its original state.

  // homogeneous linear in time function
  template <int dim>
  class MyFunc : public Function<dim>
  {
  public:
    MyFunc(const double a, const double b)
      : Function<dim>(dim)
      , a(a)
      , b(b)
    {}

    virtual double
    value(const Point<dim> & /*p*/,
          const unsigned int component = 0) const override
    {
      (void)component;
      return a * this->get_time() + b;
    }

    virtual void
    vector_value(const Point<dim> & /*p*/,
                 Vector<double> &values) const override
    {
      for (unsigned int i = 0; i < dim; ++i)
        values[i] = a * this->get_time() + b;
    }

  private:
    const double a;
    const double b;
  };

  template <int dim>
  void
  check()
  {
    Vector<double> v1(dim);
    Vector<double> v2(dim);
    Vector<double> v3(dim);

    const Point<dim> point;

    MyFunc<dim>                         func(0.5, 10);
    MyFunc<dim>                         func2(0.5, 10);
    Functions::IncrementalFunction<dim> inc(func2);

    // Original time state:
    func2.set_time(7.0);
    deallog << "Wrapped func time (before): " << func2.get_time() << std::endl;

    std::vector<std::pair<double, double>> time_delta = {{1.0, 0.}, {1.0, 0.2}};

    for (auto &el : time_delta)
      {
        deallog << "time = " << el.first << " delta = " << el.second
                << std::endl;
        func.set_time(el.first);
        func.vector_value(point, v1);
        v1.print(deallog.get_file_stream());
        deallog << '-' << std::endl;

        func.set_time(el.first - el.second);
        func.vector_value(point, v2);
        v2.print(deallog.get_file_stream());
        deallog << '=' << std::endl;

        inc.set_time(el.first);
        inc.set_decrement(el.second);
        inc.vector_value(point, v3);
        v3.print(deallog.get_file_stream());

        v1.add(-1, v2);
        v1.add(-1, v3);
        AssertThrow(v1.l2_norm() == 0., ExcInternalError());
      }

    // Final time state (should be the same as the initial state:
    deallog << "Wrapped func time (after): " << func2.get_time() << std::endl;

    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_incremental_02", "[function_objects]")
  {
    check<2>();
  }
} // namespace functions_incremental_02

namespace functions_incremental_03
{
  // Check that IncrementalFunction use correct number of components

  template <int dim>
  void
  check(const unsigned int n_comp = 3)
  {
    Functions::ZeroFunction<dim>        func(n_comp);
    Functions::IncrementalFunction<dim> inc(func);

    CATCH_REQUIRE(inc.n_components == n_comp);
  }

  CATCH_TEST_CASE("functions_incremental_03", "[function_objects]")
  {
    check<2>();
  }
} // namespace functions_incremental_03

namespace functions_singularity
{
  // Check Singularity functions and SingularityGrad functions for

  template <int dim>
  void
  check_function_consistency(const Function<dim> &f,
                             const Function<dim> &gradf,
                             unsigned int         sub)
  {
    QMidpoint<1>   mid;
    QIterated<dim> quadrature(mid, sub);

    std::vector<Tensor<1, dim>>              fg1(quadrature.size());
    std::vector<std::vector<Tensor<1, dim>>> fg2(
      quadrature.size(), std::vector<Tensor<1, dim>>(1));

    std::vector<double>         g1(quadrature.size());
    std::vector<Vector<double>> g2(quadrature.size(), Vector<double>(dim));

    // Derivative values are in fg1,
    // fg2, g1, and g2
    f.gradient_list(quadrature.get_points(), fg1, 0);
    f.vector_gradient_list(quadrature.get_points(), fg2);
    gradf.vector_value_list(quadrature.get_points(), g2);
    deallog << "Gradient consistency ";

    for (unsigned int d = 0; d < dim; ++d)
      {
        gradf.value_list(quadrature.get_points(), g1, d);
        for (unsigned int i = 0; i < g1.size(); ++i)
          {
            if (std::fabs(g1[i] - g2[i](d)) > 1.e-14)
              deallog << ' ' << i << ':' << g1[i] - g2[i](d);
            if (std::fabs(g1[i] - fg2[i][0][d]) > 1.e-14)
              deallog << ' ' << i << ';' << g1[i] - fg2[i][0][d];
            if (std::fabs(g1[i] - fg1[i][d]) > 1.e-14)
              deallog << ' ' << i << '#' << g1[i] - fg1[i][d];
          }
      }
    deallog << std::endl;
  }

  template <int dim>
  void
  check_function_derivative(const Functions::FlowFunction<dim> &f,
                            unsigned int                        sub,
                            std::ostream                       &out)
  {
    DerivativeTestFunction<dim> dtest1(f, 1.e-2);
    DerivativeTestFunction<dim> dtest2(f, 2.e-2);
    // Prepare a vector with a single
    // patch stretching over the cube
    // [-1,1]^dim
    std::vector<DataOutBase::Patch<dim, dim>> patches(1);
    unsigned int                              vertex_number = 0;
    for (unsigned int iz = 0; iz < ((dim > 2) ? 2 : 1); ++iz)
      for (unsigned int iy = 0; iy < ((dim > 1) ? 2 : 1); ++iy)
        for (unsigned int ix = 0; ix < 2; ++ix)
          {
            if (dim > 0)
              patches[0].vertices[vertex_number](0) = -1. + 2. * ix;
            if (dim > 1)
              patches[0].vertices[vertex_number](1) = -1. + 2. * iy;
            if (dim > 2)
              patches[0].vertices[vertex_number](2) = -1. + 2. * iz;
            ++vertex_number;
          }
    for (const unsigned int i :
         ReferenceCells::get_hypercube<dim>().face_indices())
      patches[0].neighbors[i] = numbers::invalid_unsigned_int;
    patches[0].patch_index          = 0;
    patches[0].n_subdivisions       = sub;
    patches[0].points_are_available = false;

    vertex_number = 1;
    for (unsigned int d = 0; d < dim; ++d)
      vertex_number *= (sub + 1);
    patches[0].data.reinit(f.n_components, vertex_number);

    // Build the vector of quadrature points;
    std::vector<Point<dim>> points(vertex_number);
    const double            h = 2. / sub;
    vertex_number             = 0;
    for (unsigned int iz = 0; iz <= ((dim > 2) ? sub : 0); ++iz)
      for (unsigned int iy = 0; iy <= ((dim > 1) ? sub : 0); ++iy)
        for (unsigned int ix = 0; ix <= sub; ++ix)
          {
            if (dim > 0)
              points[vertex_number](0) = -1. + ix * h;
            if (dim > 1)
              points[vertex_number](1) = -1. + iy * h;
            if (dim > 2)
              points[vertex_number](2) = -1. + iz * h;
            ++vertex_number;
          }

    std::vector<Vector<double>>      values(points.size(),
                                            Vector<double>(f.n_components));
    std::vector<std::vector<double>> values2(
      f.n_components, std::vector<double>(points.size()));
    f.vector_value_list(points, values);
    f.vector_values(points, values2);
    for (unsigned int i = 0; i < values.size(); ++i)
      for (unsigned int j = 0; j < values[i].size(); ++j)
        {
          // generate data, but
          // truncate too small values
          // to avoid output that
          // depends on round-off
          if (std::fabs(values[i](j)) > 1e-10)
            patches[0].data(j, i) = values[i](j);
          else
            patches[0].data(j, i) = 0;
          if (values[i](j) != values2[j][i])
            deallog << "Error values (" << i << ',' << j
                    << ") : " << values[i](j) << " != " << values2[j][i]
                    << std::endl;
        }

    deallog << "Gradients ";
    // Compute gradients and difference approximations
    std::vector<std::vector<Tensor<1, dim>>> gradients(
      f.n_components, std::vector<Tensor<1, dim>>(points.size()));
    std::vector<std::vector<Tensor<1, dim>>> gradients1(
      points.size(), std::vector<Tensor<1, dim>>(f.n_components));
    std::vector<std::vector<Tensor<1, dim>>> gradients2(
      points.size(), std::vector<Tensor<1, dim>>(f.n_components));

    f.vector_gradients(points, gradients);
    dtest1.vector_gradient_list(points, gradients1);
    dtest2.vector_gradient_list(points, gradients2);

    // Compare gradients and difference quotients
    for (unsigned int k = 0; k < gradients.size(); ++k)
      for (unsigned int i = 0; i < gradients[k].size(); ++i)
        {
          // Compute difference
          Tensor<1, dim> d1 = gradients1[i][k] - gradients[k][i];
          Tensor<1, dim> d2 = gradients2[i][k] - gradients[k][i];

          // If the difference is
          // already small, we are fine
          if (d1.norm() > 1.e-13)
            {
              // Check for
              // convergence. For full
              // 4th order, gradients2
              // should be 16 times as
              // large, so let's be a
              // bit generous
              if (d2.norm() < 12. * d1.norm())
                {
                  deallog << "Gradient error: point " << i << " (" << points[i]
                          << " )"
                          << " comp "
                          << k
                          //      << " norms " << d1.norm() << ' ' << d2.norm()
                          << std::endl;
                  for (unsigned int d = 0; d < dim; ++d)
                    deallog << ' ' << gradients[k][i][d] << ' '
                            << gradients1[i][k][d] << std::endl;
                }
            }
        }
    deallog << "tested" << std::endl;

    // Check if divergence is zero
    deallog << "Divergence ";

    for (unsigned int k = 0; k < points.size(); ++k)
      {
        double div = 0.;
        for (unsigned int d = 0; d < dim; ++d)
          div += gradients[d][k][d];
        if (std::fabs(div) > 1.e-13)
          deallog << "Divergence " << k << ' ' << div << std::endl;
      }
    deallog << "tested" << std::endl;

    f.vector_laplacian_list(points, values);
    f.vector_laplacians(points, values2);
    double sum = 0.;
    for (unsigned int i = 0; i < values.size(); ++i)
      for (unsigned int j = 0; j < values[i].size(); ++j)
        {
          sum += values[i](j) * values[i](j);
          if (values[i](j) != values2[j][i])
            deallog << "Error values (" << i << ',' << j
                    << ") : " << values[i](j) << " != " << values2[j][i]
                    << std::endl;
        }
    deallog << "Laplacians " << std::sqrt(sum) / points.size() << std::endl;

    std::vector<std::string> names(f.n_components);
    for (unsigned int i = 0; i < names.size(); ++i)
      {
        names[i] = std::string("comp");
      }

    DataOutBase::DXFlags                                             dxflags;
    DataOutBase::GnuplotFlags                                        gflags;
    std::vector<std::tuple<unsigned int, unsigned int, std::string>> vectors;
    if (dim == 2)
      DataOutBase::write_gnuplot(patches, names, vectors, gflags, out);
    else
      DataOutBase::write_dx(patches, names, vectors, dxflags, out);
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_singularity", "[function_objects]")
  {
    Functions::LSingularityFunction     fl;
    Functions::LSingularityGradFunction flg;
    // Use odd number of points to
    // avoid lines with
    // discontinuous derivatives.
    deallog << "Functions::LSingularityFunction" << std::endl;
    check_function_value_consistency(fl, 5);
    check_function_gradient_consistency(fl, 5);
    deallog << "Functions::LSingularityGradFunction" << std::endl;
    check_function_value_consistency(flg, 5);
    check_function_consistency(fl, flg, 5);
  }
} // namespace functions_singularity

namespace functions_spherical_01
{
  // test value, gradient and hessian of a Functions::Spherical as
  // compared to radially symmetric function.

  // reference function f(x) = exp (-Z*r)
  template <int dim>
  class ExpFunc : public Function<dim>
  {
  public:
    ExpFunc(const Point<dim> &origin, const double &Z)
      : Function<dim>(1)
      , origin(origin)
      , Z(Z)
    {}

    double
    value(const Point<dim> &point,
          const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, dim> dist = point - origin;
      const double   r    = dist.norm();
      return std::exp(-Z * r);
    }

    Tensor<1, dim>
    gradient(const Point<dim> &p,
             const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, dim> dist = p - origin;
      const double   r    = dist.norm();
      Assert(r > 0.0, ExcMessage("r is not positive"));
      dist /= r;
      return -Z * std::exp(-Z * r) * dist;
    }

    SymmetricTensor<2, dim>
    hessian(const Point<dim> &p,
            const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, dim> dir = p - origin;
      const double   r   = dir.norm();
      Assert(r > 0.0, ExcMessage("r is not positive"));
      dir /= r;
      SymmetricTensor<2, dim> dir_x_dir;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = i; j < dim; ++j)
          dir_x_dir[i][j] = dir[i] * dir[j];

      return Z * std::exp(-Z * r) *
             ((Z + 1.0 / r) * dir_x_dir - unit_symmetric_tensor<dim>() / r);
    }

  private:
    const Point<dim> origin;
    const double     Z;
  };

  // same as above but using Functions::Spherical
  template <int dim>
  class ExpFunc2 : public Functions::Spherical<dim>
  {
  public:
    ExpFunc2(const Point<dim> &origin, const double &Z)
      : Functions::Spherical<dim>(origin)
      , Z(Z)
    {}

  private:
    double
    svalue(const std::array<double, dim> &sp, const unsigned int) const override
    {
      return std::exp(-Z * sp[0]);
    }

    std::array<double, dim>
    sgradient(const std::array<double, dim> &sp,
              const unsigned int) const override
    {
      std::array<double, dim> res;
      res[0] = -Z * std::exp(-Z * sp[0]);
      for (unsigned int i = 1; i < dim; ++i)
        res[i] = 0.;
      return res;
    }

    std::array<double, 6>
    shessian(const std::array<double, dim> &sp,
             const unsigned int) const override
    {
      std::array<double, 6> res;
      res[0] = Z * Z * std::exp(-Z * sp[0]);
      for (unsigned int i = 1; i < 6; ++i)
        res[i] = 0.;
      return res;
    }

    const double Z;
  };

  template <int dim>
  void
  check()
  {
    Point<dim>   center;
    const double Z = 2.5;
    center[1]      = 2.0;
    if (dim > 2)
      center[2] = -1.5;

    ExpFunc<dim>  func(center, Z);
    ExpFunc2<dim> func2(center, Z);

    for (double r = 0.1; r < 10; r += 0.35)
      for (double theta = 0; theta < 2 * numbers::PI; theta += numbers::PI / 3.)
        for (double phi = 0.01; phi <= numbers::PI; phi += numbers::PI / 4.)
          {
            std::array<double, dim> sp;
            sp[0]        = r;
            sp[1]        = theta;
            sp[2]        = phi;
            Point<dim> p = GeometricUtilities::Coordinates::from_spherical(sp);
            for (unsigned int i = 0; i < dim; ++i)
              p[i] += center[i];

            // check values:
            const double v1 = func.value(p);
            const double v2 = func2.value(p);
            AssertThrow(std::fabs(v1 - v2) <= std::abs(v1) * 1e-10,
                        ExcInternalError());

            // check gradients:
            const Tensor<1, dim> g1 = func.gradient(p);
            const Tensor<1, dim> g2 = func2.gradient(p);
            const Tensor<1, dim> gd = g1 - g2;
            CATCH_REQUIRE(gd.norm() <= g1.norm() * 1e-10);

            // check hessian:
            const SymmetricTensor<2, dim> h1 = func.hessian(p);
            const SymmetricTensor<2, dim> h2 = func2.hessian(p);
            const SymmetricTensor<2, dim> dh = h1 - h2;
            CATCH_REQUIRE(dh.norm() <= h1.norm() * 1e-10);
          }
  }

  CATCH_TEST_CASE("functions_spherical_01", "[function_objects]")
  {
    check<3>();
  }
} // namespace functions_spherical_01

namespace functions_spherical_02
{
  // test value, gradient and Hessian of a Functions::Spherical
  // for the case of Px orbital
  // (sqrt(3/4pi) sin(phi) cos(theta) == sqrt(3/pi)*x/r)
  // multiplied with r*r.

  /* MWE in Maxima:

  spherical:
  f: r*r*cos(theta)*sin(phi);
  [diff(f,r), diff(f,theta), diff(f,phi)];
  [diff(f,r,2), diff(f,theta,2), diff(f,phi,2), diff(f,r,1,theta,1),
  diff(f,r,1,phi,1), diff (f,theta,1,phi,1)];

  Cartesian:

  assume(r>0);
  srule: [r= sqrt(x*x+y*y+z*z)];
  srule2: [sqrt(x*x+y*y+z*z) = r, x*x+y*y+z*z = r^2, expand((x*x+y*y+z*z)^2) =
  r^4]; f: subst(srule,r*r*x/r); df: fullratsimp([diff(f,x), diff(f,y),
  diff(f,z)]); df2 :(subst(srule2,expand(df))); ddf : fullratsimp([diff(f,x,2),
  diff(f,y,2), diff(f,z,2), diff(f,x,1,y,1), diff(f,x,1,z,1), diff(f,y,1,z,1)]);
  ddf2: (subst(srule2,expand(ddf)));

   */

  template <int dim>
  class RefFunc : public Function<dim>
  {
  public:
    RefFunc(const Point<dim> origin = Point<dim>())
      : Function<dim>(1)
      , origin(origin)
    {}

    double
    value(const Point<dim> &point,
          const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, dim> dist = point - origin;
      const double   r    = dist.norm();
      return r * dist[0];
    }

    Tensor<1, dim>
    gradient(const Point<dim> &p,
             const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, dim> dist = p - origin;
      const double   r    = dist.norm();
      Assert(r > 0.0, ExcMessage("r is not positive"));
      Tensor<1, dim> res;
      const double   x  = dist[0];
      const double   y  = dist[1];
      const double   z  = dist[2];
      const double   x2 = x * x;
      const double   y2 = y * y;
      const double   z2 = z * z;

      res[0] = z2 / r + y2 / r + (2. * x2) / r;
      res[1] = (x * y) / r;
      res[2] = (x * z) / r;

      return res;
    }

    SymmetricTensor<2, dim>
    hessian(const Point<dim> &p,
            const unsigned int /*component*/ = 0) const override
    {
      const Tensor<1, dim> dist = p - origin;
      const double         r    = dist.norm();
      Assert(r > 0.0, ExcMessage("r is not positive"));
      const double x  = dist[0];
      const double y  = dist[1];
      const double z  = dist[2];
      const double z2 = z * z;
      const double y2 = y * y;
      const double x2 = x * x;
      const double x3 = x2 * x;
      const double z3 = z2 * z;
      const double y3 = y2 * y;
      const double r3 = r * r * r;

      SymmetricTensor<2, dim> res;
      res[0][0] = (3. * x * z2) / r3 + (3 * x * y2) / r3 + (2. * x3) / r3;
      res[1][1] = (x * z2) / r3 + x3 / r3;
      res[2][2] = (x * y2) / r3 + x3 / r3;
      res[0][1] = (y * z2) / r3 + y3 / r3;
      res[0][2] = z3 / r3 + (y2 * z) / r3;
      res[1][2] = -(x * y * z) / r3;

      return res;
    }

  private:
    const Point<dim> origin;
  };

  // same as above but using Functions::Spherical
  template <int dim>
  class SphFunc : public Functions::Spherical<dim>
  {
  public:
    SphFunc(const Point<dim> origin = Point<dim>())
      : Functions::Spherical<dim>(origin)
    {}

  private:
    double
    svalue(const std::array<double, dim> &sp, const unsigned int) const override
    {
      return sp[0] * sp[0] * std::cos(sp[1]) * std::sin(sp[2]);
    }

    std::array<double, dim>
    sgradient(const std::array<double, dim> &sp,
              const unsigned int) const override
    {
      std::array<double, dim> res;
      const double            r     = sp[0];
      const double            theta = sp[1];
      const double            phi   = sp[2];
      res[0]                        = 2. * sin(phi) * r * cos(theta);
      res[1]                        = -sin(phi) * r * r * sin(theta);
      res[2]                        = cos(phi) * r * r * cos(theta);
      return res;
    }

    std::array<double, 6>
    shessian(const std::array<double, dim> &sp,
             const unsigned int) const override
    {
      std::array<double, 6> res;
      const double          r     = sp[0];
      const double          theta = sp[1];
      const double          phi   = sp[2];
      const double          r2    = r * r;
      res[0]                      = 2. * sin(phi) * cos(theta);
      res[1]                      = -sin(phi) * r2 * cos(theta);
      res[2]                      = -sin(phi) * r2 * cos(theta);
      res[3]                      = -2. * sin(phi) * r * sin(theta);
      res[4]                      = 2. * cos(phi) * r * cos(theta);
      res[5]                      = -cos(phi) * r2 * sin(theta);
      return res;
    }
  };

  template <int dim>
  void
  check()
  {
    Point<dim> center;
    center[1] = 2.0;
    if (dim > 2)
      center[2] = -1.5;

    RefFunc<dim> func(center);
    SphFunc<dim> func2(center);

    for (double r = 0.1; r < 10; r += 0.35)
      for (double theta = 0; theta < 2 * numbers::PI; theta += numbers::PI / 3.)
        for (double phi = 0.01; phi <= numbers::PI; phi += numbers::PI / 4.)
          {
            std::array<double, dim> sp;
            sp[0]        = r;
            sp[1]        = theta;
            sp[2]        = phi;
            Point<dim> p = GeometricUtilities::Coordinates::from_spherical(sp);
            for (unsigned int i = 0; i < dim; ++i)
              p[i] += center[i];

            // check values:
            const double v1 = func.value(p);
            const double v2 = func2.value(p);
            AssertThrow(std::fabs(v1 - v2) <= std::abs(v1) * 1e-10,
                        ExcInternalError());

            // check gradients:
            const Tensor<1, dim> g1 = func.gradient(p);
            const Tensor<1, dim> g2 = func2.gradient(p);
            const Tensor<1, dim> gd = g1 - g2;
            CATCH_REQUIRE(gd.norm() <= g1.norm() * 1e-10);

            // check hessian:
            const SymmetricTensor<2, dim> h1 = func.hessian(p);
            const SymmetricTensor<2, dim> h2 = func2.hessian(p);
            const SymmetricTensor<2, dim> dh = h1 - h2;
            CATCH_REQUIRE(dh.norm() <= h1.norm() * 1e-10);
          }
  }

  CATCH_TEST_CASE("functions_spherical_02", "[function_objects]")
  {
    check<3>();
  }
} // namespace functions_spherical_02

namespace auto_derivative_function
{
  // test the class that generates derivatives of function objects by
  // finite differencing

  template <int dim>
  class AutoSinExp : public AutoDerivativeFunction<dim>
  {
  public:
    AutoSinExp();
    virtual ~AutoSinExp()
    {}

    double
    value(const Point<dim> &p, const unsigned int component = 0) const override;

    /**
     * n_components=2. First
     * component=0, second component
     * filled by @p{value} function.
     */
    void
    vector_value(const Point<dim> &p, Vector<double> &values) const override;
  };

  template <int dim>
  AutoSinExp<dim>::AutoSinExp()
    : AutoDerivativeFunction<dim>(1e-6, 2)
  {}

  template <int dim>
  double
  AutoSinExp<dim>::value(const Point<dim> &p, const unsigned int) const
  {
    return std::sin(2 * p[0]) * std::exp(3 * p[1]);
  }


  template <int dim>
  void
  AutoSinExp<dim>::vector_value(const Point<dim> &p,
                                Vector<double>   &values) const
  {
    Assert(values.size() == this->n_components,
           ExcDimensionMismatch(values.size(), this->n_components));
    values(0) = 0;
    values(1) = value(p);
  }

  /*----------------------------------------------------------*/

  template <int dim>
  class ExactSinExp : public AutoSinExp<dim>
  {
  public:
    ExactSinExp()
    {}
    ~ExactSinExp()
    {}

    Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;

    void
    vector_gradient(
      const Point<dim>                     &p,
      typename std::vector<Tensor<1, dim>> &gradients) const override;
  };

  template <int dim>
  Tensor<1, dim>
  ExactSinExp<dim>::gradient(const Point<dim> &p, const unsigned int) const
  {
    Tensor<1, dim> grad;
    grad[0] = 2 * std::cos(2 * p[0]) * std::exp(3 * p[1]);
    grad[1] = 3 * std::sin(2 * p[0]) * std::exp(3 * p[1]);
    return grad;
  }


  template <int dim>
  void
  ExactSinExp<dim>::vector_gradient(
    const Point<dim>                     &p,
    typename std::vector<Tensor<1, dim>> &gradients) const
  {
    Assert(gradients.size() == this->n_components,
           ExcDimensionMismatch(gradients.size(), this->n_components));

    gradients[0].clear();
    gradients[1] = gradient(p);
  }

  DEAL_II_OUTPUT_TEST_CASE("auto_derivative_function", "[function_objects]")
  {
    deallog << std::setprecision(4);

    const unsigned int      dim = 2;
    AutoSinExp<dim>         auto_function;
    ExactSinExp<dim>        exact_function;
    Point<dim>              p(0.23, 0.1);
    std::vector<Point<dim>> ps(1, p);

    Tensor<1, dim> u_grad = exact_function.gradient(p);


    AutoDerivativeFunction<dim>::DifferenceFormula formula;
    const double                                   h_base = 0.1;
    for (unsigned int order = 1; order < 5; ++order)
      {
        formula = AutoDerivativeFunction<dim>::get_formula_of_order(order);
        auto_function.set_formula(formula);
        deallog << "order=" << order << ",  formula=" << formula << std::endl;
        ConvergenceTable history;

        unsigned int factor = 1;
        for (unsigned int i = 0; i < 6; ++i, factor *= 2)
          {
            history.add_value("f", factor);
            history.omit_column_from_convergence_rate_evaluation("f");

            auto_function.set_h(h_base / factor);

            // Test of gradient function
            Tensor<1, dim> a_grad = auto_function.gradient(p);
            a_grad -= u_grad;
            double value = std::sqrt(a_grad * a_grad);
            history.add_value("grad", value);
            history.set_scientific("grad", true);
            history.set_precision("grad", 2);

            // Test of gradient_list
            // function
            std::vector<Tensor<1, dim>> a_grads(1);
            auto_function.gradient_list(ps, a_grads);
            a_grads[0] -= u_grad;
            value = std::sqrt(a_grads[0] * a_grads[0]);
            history.add_value("grads[0]", value);
            history.set_scientific("grads[0]", true);
            history.set_precision("grads[0]", 2);

            // Test of vector_gradient
            // function
            std::vector<Tensor<1, dim>> a_vgrad(2);
            auto_function.vector_gradient(p, a_vgrad);
            a_vgrad[1] -= u_grad;
            value = std::sqrt(a_vgrad[1] * a_vgrad[1]);
            history.add_value("vgrad[1]", value);
            history.set_scientific("vgrad[1]", true);
            history.set_precision("vgrad[1]", 2);

            // Test of
            // vector_gradient_list
            // function
            std::vector<std::vector<Tensor<1, dim>>> a_vgrads(
              1, std::vector<Tensor<1, dim>>(2));
            auto_function.vector_gradient_list(ps, a_vgrads);
            a_vgrads[0][1] -= u_grad;
            value = std::sqrt(a_vgrads[0][1] * a_vgrads[0][1]);
            history.add_value("vgrads[1]", value);
            history.set_scientific("vgrads[1]", true);
            history.set_precision("vgrads[1]", 2);
          }
        history.evaluate_all_convergence_rates(
          ConvergenceTable::reduction_rate);
        history.write_text(deallog.get_file_stream());
      }
  }
} // namespace auto_derivative_function


namespace test_taylor_estimate_function_bounds
{
  /*
   * Test taylor_estimate_function_bounds, by calling it with a function and a
   * box such that the function bounds are simple to compute.
   */

  namespace
  {

    /**
     * Returns a bounding box with different side lengths, 2*h_i, in all
     * directions. Here, h_i = 1/(1 + i), i.e. the box is
     * [-1, 1] x [-1/2, 1/2] x [-1/3, 1/3] in 3D.
     */
    template <int dim>
    BoundingBox<dim>
    create_box()
    {
      std::pair<Point<dim>, Point<dim>> lower_upper_corner;
      for (unsigned int i = 0; i < dim; ++i)
        {
          lower_upper_corner.first[i]  = -1.0 / (i + 1);
          lower_upper_corner.second[i] = 1.0 / (i + 1);
        }

      return BoundingBox<dim>(lower_upper_corner);
    }

    /*
     * The Taylor expansion multiplies the gradient entries with h_i,
     * and the Hessian entries with h_i * h_j, where h_i is the half the
     * side length of the of the box in the ith coordinate direction. Choose the
     * gradient and Hessian as
     *
     * grad[i] = 1 / h_i,
     * hessian[i][j] = 1 / (h_i * h_j),
     *
     * to get function bounds that are simple to compute.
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
        Tensor<1, dim> grad;
        for (unsigned int i = 0; i < dim; ++i)
          grad[i] = i + 1;

        return grad;
      }

      SymmetricTensor<2, dim>
      hessian(const Point<dim> &, const unsigned int) const override
      {
        SymmetricTensor<2, dim> hess;
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = 0; j < dim; ++j)
            hess[i][j] = (i + 1) * (j + 1);

        return hess;
      }
    };

    void
    print_bounds(const std::pair<double, double> &bounds)
    {
      deallog << '[' << bounds.first << ", " << bounds.second << ']'
              << std::endl;
    }

    /**
     * Call taylor_estimate_function_bounds with the above TestFunction and
     * the box returned by create_box. Print the computed bounds to deallog.
     */
    template <int dim>
    void
    run_test()
    {
      deallog << dim << 'D' << std::endl;

      const TestFunction<dim> function;
      const BoundingBox<dim>  box = create_box<dim>();

      std::pair<double, double>                  value_bounds;
      std::array<std::pair<double, double>, dim> gradient_bounds;
      FunctionTools::taylor_estimate_function_bounds<dim>(function,
                                                          box,
                                                          value_bounds,
                                                          gradient_bounds);

      deallog << "value: ";
      print_bounds(value_bounds);

      for (unsigned int i = 0; i < dim; ++i)
        {
          deallog << "gradient[" << i << "]: ";
          print_bounds(gradient_bounds[i]);
        }
      deallog << std::endl;
    }
  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("taylor_estimate_function_bounds",
                           "[function_objects]")
  {
    run_test<1>();
    run_test<2>();
    run_test<3>();
  }
} // namespace test_taylor_estimate_function_bounds
