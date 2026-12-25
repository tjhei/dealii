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
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/flow_function.h>
#include <deal.II/base/function.h>
#include <deal.II/base/function_bessel.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/job_identifier.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor_function.h>

#include <deal.II/lac/vector.h>

#include <boost/core/demangle.hpp>

#include <complex>
#include <string>
#include <typeinfo>
#include <vector>

#include "../catch_output.h"

// This helper uses the deal.II types and test utilities above.
#include "functions.h"

namespace functions_01
{
  // Check consistency of function implementations

  template <typename FunctionType, typename... Args>
  void
  check(Args... args)
  {
    FunctionType f(args...);
    std::string  function_name = boost::core::demangle(typeid(f).name());
    // remove the preceding dealii:: to match older output
    function_name.erase(0, sizeof("dealii::") - 1 /*remember the NUL*/);
    deallog << function_name << std::endl;
    check_function_value_consistency(f, 5);
    check_function_gradient_consistency(f, 5);
    check_gradient(f, 5);
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_01", "[functions]")
  {
    check<Functions::SquareFunction<1>>();
    check<Functions::SquareFunction<2>>();
    check<Functions::SquareFunction<3>>();
    check<Functions::CosineFunction<1>>();
    check<Functions::CosineFunction<2>>();
    check<Functions::CosineFunction<3>>();
    check<Functions::CosineGradFunction<1>>();
    check<Functions::CosineGradFunction<2>>();
    check<Functions::CosineGradFunction<3>>();
    check<Functions::ExpFunction<1>>();
    check<Functions::ExpFunction<2>>();
    check<Functions::ExpFunction<3>>();
    // Bessel1 is only implemented in 2D right now
    // check<Functions::Bessel1<1>>(3, 2.0, Point<1>(1.0));
    check<Functions::Bessel1<2>>(3, 2.0, Point<2>(1.0, 2.0));
    // check<Functions::Bessel1<3>>(3, 2.0, Point<2>(1.0, 2.0));
    // check(Functions::Bessel1<3>);
  }
} // namespace functions_01

namespace functions_02
{
  // Check methods of the Q1WedgeFunction
  // 1-dim does not exist
  // 2-dim Q1WedgeFunction = xy
  // 3-dim Q1WedgeFunction = xy

  template <int dim>
  void
  check_values(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i + 1;
    deallog << f.value(p) << std::endl;
    deallog << " values checked" << std::endl;
  }

  template <int dim>
  void
  check_value_list(const Function<dim> &f)
  {
    const unsigned int      max_points = 3;
    std::vector<Point<dim>> point_vector(max_points);
    for (unsigned int j = 0; j < max_points; ++j)
      {
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = j + 1;
        point_vector[j] = p;
      }
    std::vector<double> values(max_points);
    f.value_list(point_vector, values);
    for (unsigned int j = 0; j < max_points; ++j)
      deallog << values[j] << std::endl;
    deallog << " value_list checked" << std::endl;
  }

  template <int dim>
  void
  check_vector_value_list(const Function<dim> &f)
  {
    const unsigned int      max_points = 3;
    std::vector<Point<dim>> point_vector(max_points);
    for (unsigned int j = 0; j < max_points; ++j)
      {
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = j + 1;
        point_vector[j] = p;
      }
    std::vector<Vector<double>> values(max_points, Vector<double>(1));
    f.vector_value_list(point_vector, values);
    for (unsigned int j = 0; j < max_points; ++j)
      deallog << values[j](0) << std::endl;
    deallog << " vector_value_list checked" << std::endl;
  }

  template <int dim>
  void
  check_gradients(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      {
        p[i] = i + 3;
      }
    Tensor<1, dim> grads = f.gradient(p);
    for (unsigned int i = 0; i < dim; ++i)
      {
        deallog << i << "-der: " << grads[i] << std::endl;
      }
    deallog << " gradients checked" << std::endl;
  }

  template <int dim>
  void
  check_gradient_list(const Function<dim> &f)
  {
    const unsigned int      max_points = 3;
    std::vector<Point<dim>> point_vector(max_points);
    for (unsigned int j = 0; j < max_points; ++j)
      {
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = j + 1;
        point_vector[j] = p;
      }
    std::vector<Tensor<1, dim>> grads(max_points);
    f.gradient_list(point_vector, grads);
    for (unsigned int j = 0; j < max_points; ++j)
      deallog << grads[j] << std::endl;
    deallog << " gradient_list checked" << std::endl;
  }

  template <int dim>
  void
  check_vector_gradient_list(const Function<dim> &f)
  {
    const unsigned int      max_points = 3;
    std::vector<Point<dim>> point_vector(max_points);
    for (unsigned int j = 0; j < max_points; ++j)
      {
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = j + 1;
        point_vector[j] = p;
      }
    std::vector<std::vector<Tensor<1, dim>>> gradients(
      max_points, std::vector<Tensor<1, dim>>(1));
    f.vector_gradient_list(point_vector, gradients);
    for (unsigned int j = 0; j < max_points; ++j)
      deallog << gradients[j][0] << std::endl;
    deallog << " vector_gradient_list checked" << std::endl;
  }

  template <int dim>
  void
  check_laplacian(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i + 1;
    Assert(std::fabs(f.laplacian(p)) < 1e-12, ExcInternalError());
  }

  template <int dim>
  void
  check_laplacian_list(const Function<dim> &f)
  {
    const unsigned int      max_points = 3;
    std::vector<Point<dim>> point_vector(max_points);
    for (unsigned int j = 0; j < max_points; ++j)
      {
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = j + 1;
        point_vector[j] = p;
      }
    std::vector<double> values(max_points);
    f.laplacian_list(point_vector, values);
    for (unsigned int j = 0; j < max_points; ++j)
      Assert(std::fabs(values[j]) < 1e-12, ExcInternalError());
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_02", "[functions]")
  {
    if (true)
      {
        deallog << " Functions::Q1WedgeFunction<2>" << std::endl;
        check_values(Functions::Q1WedgeFunction<2>());
        check_values(Functions::Q1WedgeFunction<3>());
        check_value_list(Functions::Q1WedgeFunction<2>());
        check_value_list(Functions::Q1WedgeFunction<3>());
        check_vector_value_list(Functions::Q1WedgeFunction<2>());
        check_vector_value_list(Functions::Q1WedgeFunction<3>());
        check_gradients(Functions::Q1WedgeFunction<2>());
        check_gradients(Functions::Q1WedgeFunction<3>());
        check_gradient_list(Functions::Q1WedgeFunction<2>());
        check_gradient_list(Functions::Q1WedgeFunction<3>());
        check_vector_gradient_list(Functions::Q1WedgeFunction<2>());
        check_vector_gradient_list(Functions::Q1WedgeFunction<3>());
        check_laplacian(Functions::Q1WedgeFunction<2>());
        check_laplacian(Functions::Q1WedgeFunction<3>());
      }
  }
} // namespace functions_02

namespace functions_03
{
  // Checking the PillowFunction

  template <int dim>
  void
  check_value(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i;

    deallog << f.value(p) << std::endl;
    deallog << "values checked" << std::endl;
  }

  template <int dim>
  void
  check_value_list(const Function<dim> &f)
  {
    const unsigned int      max_number_of_points = 5;
    std::vector<Point<dim>> points(max_number_of_points);

    for (unsigned int i = 0; i < max_number_of_points; ++i)
      {
        Point<dim> p;
        for (unsigned int j = 0; j < dim; ++j)
          p[j] = i + 1;

        points[i] = p;
      }
    std::vector<double> values(max_number_of_points);
    f.value_list(points, values);

    for (unsigned int j = 0; j < max_number_of_points; ++j)
      deallog << values[j] << std::endl;

    deallog << " value_list checked" << std::endl;
  }

  template <int dim>
  void
  check_gradient(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i;

    deallog << f.gradient(p) << std::endl;
    deallog << " gradients checked" << std::endl;
  }

  template <int dim>
  void
  check_gradient_list(const Function<dim> &f)
  {
    const unsigned int      max_number_of_points = 5;
    std::vector<Point<dim>> points(max_number_of_points);

    for (unsigned int i = 0; i < max_number_of_points; ++i)
      {
        Point<dim> p;
        for (unsigned int j = 0; j < dim; ++j)
          p[j] = i + 1;

        points[i] = p;
      }
    std::vector<Tensor<1, dim>> tensors(max_number_of_points);
    f.gradient_list(points, tensors);

    for (unsigned int j = 0; j < max_number_of_points; ++j)
      deallog << tensors[j] << std::endl;

    deallog << " gradient_list checked" << std::endl;
  }

  template <int dim>
  void
  check_laplacian(const Function<dim> &f)
  {
    Point<dim> p;
    for (unsigned int i = 0; i < dim; ++i)
      p[i] = i;

    deallog << f.laplacian(p) << std::endl;
    deallog << " laplacians checked" << std::endl;
  }

  template <int dim>
  void
  check_laplacian_list(const Function<dim> &f)
  {
    const unsigned int      max_number_of_points = 5;
    std::vector<Point<dim>> points(max_number_of_points);

    for (unsigned int i = 0; i < max_number_of_points; ++i)
      {
        Point<dim> p;
        for (unsigned int j = 0; j < dim; ++j)
          p[j] = i + 1;

        points[i] = p;
      }
    std::vector<double> values(max_number_of_points);
    f.laplacian_list(points, values);

    for (unsigned int j = 0; j < max_number_of_points; ++j)
      deallog << values[j] << std::endl;

    deallog << " laplacian_list checked" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_03", "[functions]")
  {
    deallog << "Functions PillowFunction" << std::endl;
    check_value(Functions::PillowFunction<1>());
    check_value(Functions::PillowFunction<2>());
    check_value(Functions::PillowFunction<3>());

    check_value_list(Functions::PillowFunction<1>());
    check_value_list(Functions::PillowFunction<2>());
    check_value_list(Functions::PillowFunction<3>());

    check_gradient(Functions::PillowFunction<1>());
    check_gradient(Functions::PillowFunction<2>());
    check_gradient(Functions::PillowFunction<3>());

    check_gradient_list(Functions::PillowFunction<1>());
    check_gradient_list(Functions::PillowFunction<2>());
    check_gradient_list(Functions::PillowFunction<3>());

    check_laplacian(Functions::PillowFunction<1>());
    check_laplacian(Functions::PillowFunction<2>());
    check_laplacian(Functions::PillowFunction<3>());

    check_laplacian_list(Functions::PillowFunction<1>());
    check_laplacian_list(Functions::PillowFunction<2>());
    check_laplacian_list(Functions::PillowFunction<3>());
  }
} // namespace functions_03

namespace functions_04
{
  // Plot flow functions in library and check their consistency

  template <int dim>
  void
  check_function(const Functions::FlowFunction<dim> &f,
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
              patches[0].vertices[vertex_number][0] = -1. + 2. * ix;
            if (dim > 1)
              patches[0].vertices[vertex_number][1] = -1. + 2. * iy;
            if (dim > 2)
              patches[0].vertices[vertex_number][2] = -1. + 2. * iz;
            ++vertex_number;
          }
    for (const unsigned int i :
         ReferenceCells::get_hypercube<dim>().face_indices())
      patches[0].neighbors[i] = numbers::invalid_unsigned_int;
    patches[0].patch_index          = 0;
    patches[0].n_subdivisions       = sub;
    patches[0].reference_cell       = ReferenceCells::get_hypercube<dim>();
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
              points[vertex_number][0] = -1. + ix * h;
            if (dim > 1)
              points[vertex_number][1] = -1. + iy * h;
            if (dim > 2)
              points[vertex_number][2] = -1. + iz * h;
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

    DataOutBase::DXFlags      dxflags;
    DataOutBase::GnuplotFlags gflags;

    std::vector<
      std::tuple<unsigned int,
                 unsigned int,
                 std::string,
                 DataComponentInterpretation::DataComponentInterpretation>>
      vectors;
    if (dim == 2)
      DataOutBase::write_gnuplot(patches, names, vectors, gflags, out);
    else
      DataOutBase::write_dx(patches, names, vectors, dxflags, out);
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_04", "[functions]")
  {
    if (true)
      {
        deallog << " Functions::StokesCosine<2>" << std::endl;
        Functions::StokesCosine<2> f(1.);
        check_function(f, 4, deallog.get_file_stream());
      }

    if (true)
      {
        deallog << " Functions::StokesCosine<3>" << std::endl;
        Functions::StokesCosine<3> f(1.);
        check_function(f, 4, deallog.get_file_stream());
      }

    if (true)
      {
        deallog << "Functions::StokesLSingularity" << std::endl;
        Functions::StokesLSingularity f;
        // Use odd number of points to
        // avoid lines with
        // discontinuous derivatives.
        check_function(f, 5, deallog.get_file_stream());
      }

    if (true)
      {
        deallog << "Functions::Kovasznay" << std::endl;
        Functions::Kovasznay f(10.);
        check_function(f, 4, deallog.get_file_stream());
      }

    if (true)
      {
        deallog << "Functions::PoisseuilleFlow<2>" << std::endl;
        Functions::PoisseuilleFlow<2> f(.8, 10.);
        check_function(f, 4, deallog.get_file_stream());
      }

    if (true)
      {
        deallog << "Functions::PoisseuilleFlow<3>" << std::endl;
        Functions::PoisseuilleFlow<3> f(.8, 10.);
        check_function(f, 4, deallog.get_file_stream());
      }
  }
} // namespace functions_04

namespace functions_05
{
  // Test ScalarFunctionFromFunctionObject

  template <int dim>
  void
  check1()
  {
    ScalarFunctionFromFunctionObject<dim> object(&Point<dim>::norm);

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        CATCH_REQUIRE(object.value(p) == p.norm());
      }
  }

  template <int dim>
  void
  check2()
  {
    Point<dim> q;
    for (unsigned int d = 0; d < dim; ++d)
      q[d] = d;

    ScalarFunctionFromFunctionObject<dim> object(
      std::bind(&Point<dim>::distance, q, std::placeholders::_1));

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        CATCH_REQUIRE(object.value(p) == q.distance(p));
      }
  }

  CATCH_TEST_CASE("functions_05", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();

    check2<1>();
    check2<2>();
    check2<3>();
  }
} // namespace functions_05

namespace functions_06
{
  // Test VectorFunctionFromScalarFunctionObject

  template <int dim>
  void
  check1()
  {
    VectorFunctionFromScalarFunctionObject<dim> object(&Point<dim>::norm, 1, 3);

    CATCH_REQUIRE(object.n_components == 3);

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < 3; ++c)
          CATCH_REQUIRE(object.value(p, c) == (c == 1 ? p.norm() : 0));

        Vector<double> v(3);
        object.vector_value(p, v);
        for (unsigned int c = 0; c < 3; ++c)
          CATCH_REQUIRE(v(c) == (c == 1 ? p.norm() : 0));
      }
  }

  template <int dim>
  void
  check2()
  {
    Point<dim> q;
    for (unsigned int d = 0; d < dim; ++d)
      q[d] = d;

    ScalarFunctionFromFunctionObject<dim> object(
      std::bind(&Point<dim>::distance, q, std::placeholders::_1));

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        CATCH_REQUIRE(object.value(p) == q.distance(p));
      }
  }

  CATCH_TEST_CASE("functions_06", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();

    check2<1>();
    check2<2>();
    check2<3>();
  }
} // namespace functions_06

namespace functions_07
{
  // synthesize the laplacian_list function out of repeated calls to
  // laplacian

  template <int dim>
  class F : public Function<dim>
  {
  public:
    double
    laplacian(const Point<dim> &p, const unsigned int c) const override
    {
      CATCH_REQUIRE(c == 0);
      return p.norm();
    }
  };

  template <int dim>
  void
  check()
  {
    std::vector<Point<dim>> points;
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = d;
        points.push_back(p);
      }

    F<dim>              f;
    std::vector<double> laplacians(10);
    f.laplacian_list(points, laplacians);

    for (unsigned int i = 0; i < 10; ++i)
      CATCH_REQUIRE(points[i].norm() == laplacians[i]);
  }

  CATCH_TEST_CASE("functions_07", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_07

namespace functions_08
{
  // Test VectorFunctionFromTensorFunction

  template <int dim>
  class X : public TensorFunction<1, dim>
  {
  public:
    Tensor<1, dim>
    value(const Point<dim> &p) const override
    {
      return p;
    }
  };

  template <int dim>
  void
  check1()
  {
    X<dim>                                x;
    VectorFunctionFromTensorFunction<dim> object(x, 1, dim + 2);

    CATCH_REQUIRE(object.n_components == dim + 2);

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(object.value(p, c) == 0);
            }
          else
            {
              CATCH_REQUIRE(object.value(p, c) == p[c - 1]);
            }

        Vector<double> v(dim + 2);
        object.vector_value(p, v);
        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(v(c) == 0);
            }
          else
            {
              CATCH_REQUIRE(v(c) == p[c - 1]);
            }
      }
  }

  CATCH_TEST_CASE("functions_08", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();
  }
} // namespace functions_08

namespace functions_08_gradient
{
  // Test VectorFunctionFromTensorFunction gradient

  template <int dim>
  class X : public TensorFunction<1, dim>
  {
  public:
    Tensor<2, dim>
    gradient(const Point<dim> &p) const override
    {
      Tensor<2, dim> T;
      for (unsigned int d = 0; d < dim; ++d)
        T[d] = d * p;
      return T;
    }
  };

  template <int dim>
  void
  check1()
  {
    X<dim>                                x;
    VectorFunctionFromTensorFunction<dim> object(x, 1, dim + 2);

    CATCH_REQUIRE(object.n_components == dim + 2);

    Tensor<1, dim> T;

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(object.gradient(p, c) == T);
            }
          else
            {
              CATCH_REQUIRE(object.gradient(p, c) == (c - 1) * p);
            }

        std::vector<Tensor<1, dim>> v(dim + 2);
        object.vector_gradient(p, v);
        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(v[c] == T);
            }
          else
            {
              CATCH_REQUIRE(v[c] == (c - 1) * p);
            }
      }
  }

  CATCH_TEST_CASE("functions_08_gradient", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();
  }
} // namespace functions_08_gradient

namespace functions_09
{
  // Test ConstantTensorFunction

  // Fill a tensor with values:
  template <int rank, int dim>
  struct FillTensor
  {
    static void
    fill_tensor(Tensor<rank, dim> &tensor, int base)
    {
      for (int i = 0; i < dim; ++i)
        FillTensor<rank - 1, dim>::fill_tensor(tensor[i], 10 * base + i);
    }
  };

  template <int dim>
  struct FillTensor<1, dim>
  {
    static void
    fill_tensor(Tensor<1, dim> &tensor, int base)
    {
      for (int i = 0; i < dim; ++i)
        tensor[i] = 10 * base + i;
    }
  };

  // Print a tensor of arbitrary rank to the console:
  template <int rank, int dim>
  struct PrintTensor
  {
    static void
    print_tensor(const Tensor<rank, dim> &tensor)
    {
      for (int i = 0; i < dim; ++i)
        {
          PrintTensor<rank - 1, dim>::print_tensor(tensor[i]);
          deallog << ' ';
        }
    }
  };

  template <int dim>
  struct PrintTensor<1, dim>
  {
    static void
    print_tensor(const Tensor<1, dim> &tensor)
    {
      for (int i = 0; i < dim; ++i)
        deallog << tensor[i] << ' ';
    }
  };

  template <int rank, int dim>
  void
  check()
  {
    deallog << "ConstantTensorFunction<" << rank << ", " << dim
            << ">:" << std::endl;

    Tensor<rank, dim> value;
    FillTensor<rank, dim>::fill_tensor(value, 0);

    ConstantTensorFunction<rank, dim> tensor_function(value);
    TensorFunction<rank, dim>        *foo = &tensor_function;

    Point<dim> point;
    for (int i = 0; i < dim; ++i)
      point[i] = i;

    deallog << "->value:" << std::endl;
    PrintTensor<rank, dim>::print_tensor(foo->value(point));
    deallog << std::endl;

    deallog << "->gradient:" << std::endl;
    PrintTensor<rank + 1, dim>::print_tensor(foo->gradient(point));
    deallog << std::endl;

    std::vector<Point<dim>> points;
    points.push_back(point);

    for (int i = 0; i < dim; ++i)
      point[i] = dim - i;
    points.push_back(point);

    std::vector<Tensor<rank, dim>>     tensors;
    std::vector<Tensor<rank + 1, dim>> gradients;
    tensors.resize(2);
    gradients.resize(2);

    deallog << "->value_list:" << std::endl;
    foo->value_list(points, tensors);
    PrintTensor<rank, dim>::print_tensor(tensors[0]);
    deallog << std::endl;
    PrintTensor<rank, dim>::print_tensor(tensors[1]);
    deallog << std::endl;

    deallog << "->gradient_list:" << std::endl;
    foo->gradient_list(points, gradients);
    PrintTensor<rank + 1, dim>::print_tensor(gradients[0]);
    deallog << std::endl;
    PrintTensor<rank + 1, dim>::print_tensor(gradients[1]);
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_09", "[functions]")
  {
    check<1, 1>();
    check<2, 1>();
    check<3, 1>();
    check<4, 1>();

    check<1, 2>();
    check<2, 2>();
    check<3, 2>();
    check<4, 2>();

    check<1, 3>();
    check<2, 3>();
    check<3, 3>();
    check<4, 3>();
  }
} // namespace functions_09

namespace functions_10
{
  // Test InterpolatedTensorProductGridData

  // now interpolate the function x*y*z onto points. note that this function is
  // (bi/tri)linear and so we can later know what the correct value is that the
  // function should provide
  Table<1, double>
  fill(const std::array<std::vector<double>, 1> &coordinates)
  {
    Table<1, double> data(coordinates[0].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      data[i] = coordinates[0][i];
    return data;
  }

  Table<2, double>
  fill(const std::array<std::vector<double>, 2> &coordinates)
  {
    Table<2, double> data(coordinates[0].size(), coordinates[1].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        data[i][j] = coordinates[0][i] * coordinates[1][j];
    return data;
  }

  Table<3, double>
  fill(const std::array<std::vector<double>, 3> &coordinates)
  {
    Table<3, double> data(coordinates[0].size(),
                          coordinates[1].size(),
                          coordinates[2].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        for (unsigned int k = 0; k < coordinates[2].size(); ++k)
          data[i][j][k] =
            coordinates[0][i] * coordinates[1][j] * coordinates[2][k];
    return data;
  }

  template <int dim>
  void
  check()
  {
    // have coordinate arrays that span an interval starting at d+1
    // d+5 nonuniform intervals
    std::array<std::vector<double>, dim> coordinates;
    for (unsigned int d = 0; d < dim; ++d)
      for (unsigned int i = 0; i < d + 5; ++i)
        coordinates[d].push_back(d + 1 + 1. * i * i);

    const Table<dim, double> data = fill(coordinates);

    Functions::InterpolatedTensorProductGridData<dim> f(coordinates, data);

    // now choose a number of randomly chosen points inside the box and
    // verify that the function values and gradients returned are correct
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] =
            coordinates[d][0] + (random_value<double>()) *
                                  (coordinates[d].back() - coordinates[d][0]);

        double exact_value = 1;
        for (unsigned int d = 0; d < dim; ++d)
          exact_value *= p[d];

        CATCH_REQUIRE(std::fabs(exact_value - f.value(p)) < 1e-12);

        Tensor<1, dim> exact_gradient;
        for (unsigned int d = 0; d < dim; ++d)
          {
            exact_gradient[d] = 1.0;
            for (unsigned int k = 0; k < dim; ++k)
              exact_gradient[d] *= (k == d) ? 1.0 : p[k];
          }

        CATCH_REQUIRE((exact_gradient - f.gradient(p)).norm() < 1e-12);
      }

    // now also verify that it computes values outside the box correctly, as
    // documented
    double value_at_bottom_left = 1;
    for (unsigned int d = 0; d < dim; ++d)
      value_at_bottom_left *= coordinates[d][0];

    CATCH_REQUIRE(std::fabs(f.value(Point<dim>()) - value_at_bottom_left) <
                  1e-12);

    Point<dim> top_right;
    double     value_at_top_right = 1;
    for (unsigned int d = 0; d < dim; ++d)
      {
        top_right[d] = 1000;
        value_at_top_right *= coordinates[d].back();
      }
    CATCH_REQUIRE(std::fabs(f.value(top_right) - value_at_top_right) < 1e-12);
  }

  CATCH_TEST_CASE("functions_10", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_10

namespace functions_10_move
{
  // Test InterpolatedTensorProductGridData
  //
  // Like the _10 test, but using the move constructor that moves the
  // data from the initializing tables into the
  // InterpolatedTensorProductGridData object.

  // now interpolate the function x*y*z onto points. note that this function is
  // (bi/tri)linear and so we can later know what the correct value is that the
  // function should provide
  Table<1, double>
  fill(const std::array<std::vector<double>, 1> &coordinates)
  {
    Table<1, double> data(coordinates[0].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      data[i] = coordinates[0][i];
    return data;
  }

  Table<2, double>
  fill(const std::array<std::vector<double>, 2> &coordinates)
  {
    Table<2, double> data(coordinates[0].size(), coordinates[1].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        data[i][j] = coordinates[0][i] * coordinates[1][j];
    return data;
  }

  Table<3, double>
  fill(const std::array<std::vector<double>, 3> &coordinates)
  {
    Table<3, double> data(coordinates[0].size(),
                          coordinates[1].size(),
                          coordinates[2].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        for (unsigned int k = 0; k < coordinates[2].size(); ++k)
          data[i][j][k] =
            coordinates[0][i] * coordinates[1][j] * coordinates[2][k];
    return data;
  }

  template <int dim>
  void
  check()
  {
    // have coordinate arrays that span an interval starting at d+1
    // d+5 nonuniform intervals
    std::array<std::vector<double>, dim> coordinates;
    for (unsigned int d = 0; d < dim; ++d)
      for (unsigned int i = 0; i < d + 5; ++i)
        coordinates[d].push_back(d + 1 + 1. * i * i);

    const std::array<std::vector<double>, dim> coordinates_backup = coordinates;

    Table<dim, double> data = fill(coordinates);

    Functions::InterpolatedTensorProductGridData<dim> f(std::move(coordinates),
                                                        std::move(data));

    // Verify that the data has really been moved
    for (unsigned int d = 0; d < dim; ++d)
      CATCH_REQUIRE(data.size()[d] == 0);
    for (unsigned int d = 0; d < dim; ++d)
      CATCH_REQUIRE(coordinates[d].size() == 0);

    // now choose a number of randomly chosen points inside the box and
    // verify that the function values and gradients returned are correct
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = coordinates_backup[d][0] +
                 (random_value<double>()) *
                   (coordinates_backup[d].back() - coordinates_backup[d][0]);

        double exact_value = 1;
        for (unsigned int d = 0; d < dim; ++d)
          exact_value *= p[d];

        CATCH_REQUIRE(std::fabs(exact_value - f.value(p)) < 1e-12);

        Tensor<1, dim> exact_gradient;
        for (unsigned int d = 0; d < dim; ++d)
          {
            exact_gradient[d] = 1.0;
            for (unsigned int k = 0; k < dim; ++k)
              exact_gradient[d] *= (k == d) ? 1.0 : p[k];
          }

        CATCH_REQUIRE((exact_gradient - f.gradient(p)).norm() < 1e-12);
      }

    // now also verify that it computes values outside the box correctly, as
    // documented
    double value_at_bottom_left = 1;
    for (unsigned int d = 0; d < dim; ++d)
      value_at_bottom_left *= coordinates_backup[d][0];

    CATCH_REQUIRE(std::fabs(f.value(Point<dim>()) - value_at_bottom_left) <
                  1e-12);

    Point<dim> top_right;
    double     value_at_top_right = 1;
    for (unsigned int d = 0; d < dim; ++d)
      {
        top_right[d] = 1000;
        value_at_top_right *= coordinates_backup[d].back();
      }
    CATCH_REQUIRE(std::fabs(f.value(top_right) - value_at_top_right) < 1e-12);
  }

  CATCH_TEST_CASE("functions_10_move", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_10_move

namespace functions_11
{
  // Test InterpolatedUniformGridData

  // now interpolate the function x*y*z onto points. note that this function is
  // (bi/tri)linear and so we can later know what the correct value is that the
  // function should provide
  Table<1, double>
  fill(const std::array<std::vector<double>, 1> &coordinates)
  {
    Table<1, double> data(coordinates[0].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      data[i] = coordinates[0][i];
    return data;
  }

  Table<2, double>
  fill(const std::array<std::vector<double>, 2> &coordinates)
  {
    Table<2, double> data(coordinates[0].size(), coordinates[1].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        data[i][j] = coordinates[0][i] * coordinates[1][j];
    return data;
  }

  Table<3, double>
  fill(const std::array<std::vector<double>, 3> &coordinates)
  {
    Table<3, double> data(coordinates[0].size(),
                          coordinates[1].size(),
                          coordinates[2].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        for (unsigned int k = 0; k < coordinates[2].size(); ++k)
          data[i][j][k] =
            coordinates[0][i] * coordinates[1][j] * coordinates[2][k];
    return data;
  }

  template <int dim>
  void
  check()
  {
    // have coordinate arrays that span an interval starting at d+1
    // d+5 nonuniform intervals
    std::array<std::pair<double, double>, dim> intervals;
    std::array<unsigned int, dim>              n_subintervals;
    for (unsigned int d = 0; d < dim; ++d)
      {
        intervals[d]      = std::make_pair(d + 2., 2 * d + 5.);
        n_subintervals[d] = d + 1 + d * d;
      }

    std::array<std::vector<double>, dim> coordinates;
    for (unsigned int d = 0; d < dim; ++d)
      {
        const double x = intervals[d].first;
        const double dx =
          (intervals[d].second - intervals[d].first) / n_subintervals[d];

        for (unsigned int i = 0; i < n_subintervals[d] + 1; ++i)
          coordinates[d].push_back(x + dx * i);
      }

    const Table<dim, double> data = fill(coordinates);

    Functions::InterpolatedUniformGridData<dim> f(intervals,
                                                  n_subintervals,
                                                  data);

    // now choose a number of randomly chosen points inside the box and
    // verify that the functions returned are correct
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] =
            coordinates[d][0] + (random_value<double>()) *
                                  (coordinates[d].back() - coordinates[d][0]);

        double exact_value = 1;
        for (unsigned int d = 0; d < dim; ++d)
          exact_value *= p[d];

        CATCH_REQUIRE(std::fabs(exact_value - f.value(p)) < 1e-12);
      }

    // now also verify that it computes values outside the box correctly, as
    // documented
    double value_at_bottom_left = 1;
    for (unsigned int d = 0; d < dim; ++d)
      value_at_bottom_left *= coordinates[d][0];

    CATCH_REQUIRE(std::fabs(f.value(Point<dim>()) - value_at_bottom_left) <
                  1e-12);

    Point<dim> top_right;
    double     value_at_top_right = 1;
    for (unsigned int d = 0; d < dim; ++d)
      {
        top_right[d] = 1000;
        value_at_top_right *= coordinates[d].back();
      }
    CATCH_REQUIRE(std::fabs(f.value(top_right) - value_at_top_right) < 1e-12);
  }

  CATCH_TEST_CASE("functions_11", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_11

namespace functions_11_gradient
{
  // Test InterpolatedUniformGridData::gradient

  // now interpolate the function x*y*z onto points. note that this function is
  // (bi/tri)linear and so we can later know what the correct value is that the
  // function should provide
  Table<1, double>
  fill(const std::array<std::vector<double>, 1> &coordinates)
  {
    Table<1, double> data(coordinates[0].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      data[i] = coordinates[0][i];
    return data;
  }

  Table<2, double>
  fill(const std::array<std::vector<double>, 2> &coordinates)
  {
    Table<2, double> data(coordinates[0].size(), coordinates[1].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        data[i][j] = coordinates[0][i] * coordinates[1][j];
    return data;
  }

  Table<3, double>
  fill(const std::array<std::vector<double>, 3> &coordinates)
  {
    Table<3, double> data(coordinates[0].size(),
                          coordinates[1].size(),
                          coordinates[2].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        for (unsigned int k = 0; k < coordinates[2].size(); ++k)
          data[i][j][k] =
            coordinates[0][i] * coordinates[1][j] * coordinates[2][k];
    return data;
  }

  template <int dim>
  void
  check()
  {
    // have coordinate arrays that span an interval starting at d+1
    // d+5 nonuniform intervals
    std::array<std::pair<double, double>, dim> intervals;
    std::array<unsigned int, dim>              n_subintervals;
    for (unsigned int d = 0; d < dim; ++d)
      {
        intervals[d]      = std::make_pair(d + 2., 2 * d + 5.);
        n_subintervals[d] = d + 1 + d * d;
      }

    std::array<std::vector<double>, dim> coordinates;
    for (unsigned int d = 0; d < dim; ++d)
      {
        const double x = intervals[d].first;
        const double dx =
          (intervals[d].second - intervals[d].first) / n_subintervals[d];

        for (unsigned int i = 0; i < n_subintervals[d] + 1; ++i)
          coordinates[d].push_back(x + dx * i);
      }

    const Table<dim, double> data = fill(coordinates);

    Functions::InterpolatedUniformGridData<dim> f(intervals,
                                                  n_subintervals,
                                                  data);

    // now choose a number of randomly chosen points inside the box and
    // verify that the functions returned are correct
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] =
            coordinates[d][0] + (random_value<double>()) *
                                  (coordinates[d].back() - coordinates[d][0]);

        // The function is x*y*z, so we can compute the gradient pretty easily
        Tensor<1, dim> exact_gradient;
        for (unsigned int d = 0; d < dim; ++d)
          {
            exact_gradient[d] = 1;
            for (unsigned int e = 0; e < dim; ++e)
              if (e != d)
                exact_gradient[d] *= p[e];
          }

        CATCH_REQUIRE((exact_gradient - f.gradient(p)).norm() < 1e-12);
      }
  }

  CATCH_TEST_CASE("functions_11_gradient", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_11_gradient

namespace functions_11_move
{
  // Test InterpolatedUniformGridData
  //
  // Like the _11 test, but using the move constructor that moves the
  // data from the initializing tables into the
  // InterpolatedTensorProductGridData object.

  // now interpolate the function x*y*z onto points. note that this function is
  // (bi/tri)linear and so we can later know what the correct value is that the
  // function should provide
  Table<1, double>
  fill(const std::array<std::vector<double>, 1> &coordinates)
  {
    Table<1, double> data(coordinates[0].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      data[i] = coordinates[0][i];
    return data;
  }

  Table<2, double>
  fill(const std::array<std::vector<double>, 2> &coordinates)
  {
    Table<2, double> data(coordinates[0].size(), coordinates[1].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        data[i][j] = coordinates[0][i] * coordinates[1][j];
    return data;
  }

  Table<3, double>
  fill(const std::array<std::vector<double>, 3> &coordinates)
  {
    Table<3, double> data(coordinates[0].size(),
                          coordinates[1].size(),
                          coordinates[2].size());
    for (unsigned int i = 0; i < coordinates[0].size(); ++i)
      for (unsigned int j = 0; j < coordinates[1].size(); ++j)
        for (unsigned int k = 0; k < coordinates[2].size(); ++k)
          data[i][j][k] =
            coordinates[0][i] * coordinates[1][j] * coordinates[2][k];
    return data;
  }

  template <int dim>
  void
  check()
  {
    // have coordinate arrays that span an interval starting at d+1
    // d+5 nonuniform intervals
    std::array<std::pair<double, double>, dim> intervals;
    std::array<unsigned int, dim>              n_subintervals;
    for (unsigned int d = 0; d < dim; ++d)
      {
        intervals[d]      = std::make_pair(d + 2., 2 * d + 5.);
        n_subintervals[d] = d + 1 + d * d;
      }

    std::array<std::vector<double>, dim> coordinates;
    for (unsigned int d = 0; d < dim; ++d)
      {
        const double x = intervals[d].first;
        const double dx =
          (intervals[d].second - intervals[d].first) / n_subintervals[d];

        for (unsigned int i = 0; i < n_subintervals[d] + 1; ++i)
          coordinates[d].push_back(x + dx * i);
      }

    Table<dim, double> data = fill(coordinates);

    Functions::InterpolatedUniformGridData<dim> f(std::move(intervals),
                                                  std::move(n_subintervals),
                                                  std::move(data));

    // Verify that the data has really been moved
    for (unsigned int d = 0; d < dim; ++d)
      CATCH_REQUIRE(data.size()[d] == 0);

    // now choose a number of randomly chosen points inside the box and
    // verify that the functions returned are correct
    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] =
            coordinates[d][0] + (random_value<double>()) *
                                  (coordinates[d].back() - coordinates[d][0]);

        double exact_value = 1;
        for (unsigned int d = 0; d < dim; ++d)
          exact_value *= p[d];

        CATCH_REQUIRE(std::fabs(exact_value - f.value(p)) < 1e-12);
      }

    // now also verify that it computes values outside the box correctly, as
    // documented
    double value_at_bottom_left = 1;
    for (unsigned int d = 0; d < dim; ++d)
      value_at_bottom_left *= coordinates[d][0];

    CATCH_REQUIRE(std::fabs(f.value(Point<dim>()) - value_at_bottom_left) <
                  1e-12);

    Point<dim> top_right;
    double     value_at_top_right = 1;
    for (unsigned int d = 0; d < dim; ++d)
      {
        top_right[d] = 1000;
        value_at_top_right *= coordinates[d].back();
      }
    CATCH_REQUIRE(std::fabs(f.value(top_right) - value_at_top_right) < 1e-12);
  }

  CATCH_TEST_CASE("functions_11_move", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_11_move

namespace functions_12
{
  // Test Polynomial

  template <int dim>
  void
  check()
  {
    unsigned int n_mon = 3;

    Table<2, double> exponents(n_mon, dim);

    for (unsigned int i = 0; i < n_mon; ++i)
      for (unsigned int d = 0; d < dim; ++d)
        exponents[i][d] = i + d;

    std::vector<double> coeffs(n_mon);
    for (unsigned int i = 0; i < n_mon; ++i)
      coeffs[i] = std::pow(-1.0, static_cast<double>(i)) * (i + 1);

    Functions::Polynomial<dim> poly(exponents, coeffs);

    Point<dim> p;
    for (unsigned int d = 0; d < dim; ++d)
      p[d] = d;

    deallog << dim << "-D check" << std::endl;
    deallog << "Polynomial: ";
    for (unsigned int i = 0; i < n_mon; ++i)
      {
        deallog << coeffs[i];
        for (unsigned int d = 0; d < dim; ++d)
          deallog << " x" << d << '^' << exponents[i][d];
        if (i < n_mon - 1)
          deallog << " + ";
      }
    deallog << std::endl;
    deallog << "Point: ";
    for (unsigned int d = 0; d < dim; ++d)
      deallog << p[d] << ' ';
    deallog << std::endl;

    deallog << "Value: " << poly.value(p) << std::endl;
    deallog << " values checked" << std::endl;

    deallog << "Gradient: " << poly.gradient(p) << std::endl;
    deallog << " gradients checked" << std::endl;
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_12", "[functions]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace functions_12

namespace functions_14
{
  // Check IdentityFunction

  template <int dim>
  void
  check_value(const Function<dim> &f)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = i;

        deallog << f.value(p, d) << std::endl;
      }
    deallog << " values checked" << std::endl;
  }

  template <int dim>
  void
  check_value_list(const Function<dim> &f)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        const unsigned int      max_number_of_points = 5;
        std::vector<Point<dim>> points(max_number_of_points);

        for (unsigned int i = 0; i < max_number_of_points; ++i)
          {
            Point<dim> p;
            for (unsigned int j = 0; j < dim; ++j)
              p[j] = i + 1;

            points[i] = p;
          }
        std::vector<double> values(max_number_of_points);
        f.value_list(points, values, d);

        for (unsigned int j = 0; j < max_number_of_points; ++j)
          deallog << values[j] << std::endl;
      }

    deallog << " value_list checked" << std::endl;
  }

  template <int dim>
  void
  check_gradient(const Function<dim> &f)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = i;

        deallog << f.gradient(p, d) << std::endl;
      }
    deallog << " gradients checked" << std::endl;
  }

  template <int dim>
  void
  check_gradient_list(const Function<dim> &f)
  {
    const unsigned int      max_number_of_points = 5;
    std::vector<Point<dim>> points(max_number_of_points);

    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        for (unsigned int i = 0; i < max_number_of_points; ++i)
          {
            Point<dim> p;
            for (unsigned int j = 0; j < dim; ++j)
              p[j] = i + 1;

            points[i] = p;
          }
        std::vector<Tensor<1, dim>> tensors(max_number_of_points);
        f.gradient_list(points, tensors, d);

        for (unsigned int j = 0; j < max_number_of_points; ++j)
          deallog << tensors[j] << std::endl;
      }

    deallog << " gradient_list checked" << std::endl;
  }

  template <int dim>
  void
  check_laplacian(const Function<dim> &f)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        Point<dim> p;
        for (unsigned int i = 0; i < dim; ++i)
          p[i] = i;

        deallog << f.laplacian(p, d) << std::endl;
      }
    deallog << " laplacians checked" << std::endl;
  }

  template <int dim>
  void
  check_laplacian_list(const Function<dim> &f)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << " d = " << d << std::endl;
        const unsigned int      max_number_of_points = 5;
        std::vector<Point<dim>> points(max_number_of_points);

        for (unsigned int i = 0; i < max_number_of_points; ++i)
          {
            Point<dim> p;
            for (unsigned int j = 0; j < dim; ++j)
              p[j] = i + 1;

            points[i] = p;
          }
        std::vector<double> values(max_number_of_points);
        f.laplacian_list(points, values, d);

        for (unsigned int j = 0; j < max_number_of_points; ++j)
          deallog << values[j] << std::endl;
      }

    deallog << " laplacian_list checked" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("functions_14", "[functions]")
  {
    deallog << "Functions IdentityFunction" << std::endl;
    check_value(Functions::IdentityFunction<1>());
    check_value(Functions::IdentityFunction<2>());
    check_value(Functions::IdentityFunction<3>());

    check_value_list(Functions::IdentityFunction<1>());
    check_value_list(Functions::IdentityFunction<2>());
    check_value_list(Functions::IdentityFunction<3>());

    check_gradient(Functions::IdentityFunction<1>());
    check_gradient(Functions::IdentityFunction<2>());
    check_gradient(Functions::IdentityFunction<3>());

    check_gradient_list(Functions::IdentityFunction<1>());
    check_gradient_list(Functions::IdentityFunction<2>());
    check_gradient_list(Functions::IdentityFunction<3>());

    check_gradient(Functions::IdentityFunction<1>());
    check_gradient(Functions::IdentityFunction<2>());
    check_gradient(Functions::IdentityFunction<3>());

    check_gradient_list(Functions::IdentityFunction<1>());
    check_gradient_list(Functions::IdentityFunction<2>());
    check_gradient_list(Functions::IdentityFunction<3>());

    check_laplacian(Functions::IdentityFunction<1>());
    check_laplacian(Functions::IdentityFunction<2>());
    check_laplacian(Functions::IdentityFunction<3>());

    check_laplacian_list(Functions::IdentityFunction<1>());
    check_laplacian_list(Functions::IdentityFunction<2>());
    check_laplacian_list(Functions::IdentityFunction<3>());
  }
} // namespace functions_14

namespace functions_15
{
  // Test ScalarFunctionFromFunctionObject with functions with and without
  // time dependency.

  template <int dim>
  void
  check1()
  {
    ScalarFunctionFromFunctionObject<dim> object(
      [](const auto &p) { return p.norm(); });

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        CATCH_REQUIRE(object.value(p) == p.norm());
      }
  }

  template <int dim>
  void
  check2()
  {
    ScalarFunctionFromFunctionObject<dim> object(
      [](const auto t, const auto &p) { return p.norm() * t; });

    for (unsigned int i = 0; i < 10; ++i)
      {
        object.set_time(i);

        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        CATCH_REQUIRE(object.value(p) == (p.norm() * static_cast<double>(i)));
      }
  }

  CATCH_TEST_CASE("functions_15", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();

    check2<1>();
    check2<2>();
    check2<3>();
  }
} // namespace functions_15

namespace functions_16
{
  // Test VectorFunctionFromTensorFunctionObject

  template <int dim>
  void
  check1()
  {
    const auto x = [](const Point<dim> &p) -> Tensor<1, dim> { return p; };

    VectorFunctionFromTensorFunctionObject<dim> object(x, 1, dim + 2);

    CATCH_REQUIRE(object.n_components == dim + 2);

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(object.value(p, c) == 0);
            }
          else
            {
              CATCH_REQUIRE(object.value(p, c) == p[c - 1]);
            }

        Vector<double> v(dim + 2);
        object.vector_value(p, v);
        for (unsigned int c = 0; c < dim + 2; ++c)
          if (c == 0 || c == dim + 1)
            {
              CATCH_REQUIRE(v(c) == 0);
            }
          else
            {
              CATCH_REQUIRE(v(c) == p[c - 1]);
            }
      }
  }

  CATCH_TEST_CASE("functions_16", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();
  }
} // namespace functions_16

namespace functions_17
{
  // Test ScalarFunctionFromFunctionObject with functions with and without
  // time dependency (see functions_15.cc).

  template <int dim>
  void
  check1()
  {
    const unsigned int n_components = 2;

    FunctionFromFunctionObjects<dim> object(
      [](const auto &p, const auto c) { return p.norm() * (c + 1); },
      n_components);

    for (unsigned int i = 0; i < 10; ++i)
      {
        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < n_components; ++c)
          CATCH_REQUIRE(object.value(p, c) == (p.norm() * (c + 1)));
      }
  }

  template <int dim>
  void
  check2()
  {
    const unsigned int n_components = 2;

    FunctionFromFunctionObjects<dim> object(
      [](const auto t, const auto &p, const auto c) {
        return p.norm() * (c + 1) * t;
      },
      n_components);

    for (unsigned int i = 0; i < 10; ++i)
      {
        object.set_time(i);

        Point<dim> p;
        for (unsigned int d = 0; d < dim; ++d)
          p[d] = i + d;

        for (unsigned int c = 0; c < n_components; ++c)
          CATCH_REQUIRE(object.value(p, c) ==
                        (p.norm() * (c + 1) * static_cast<double>(i)));
      }
  }

  CATCH_TEST_CASE("functions_17", "[functions]")
  {
    check1<1>();
    check1<2>();
    check1<3>();

    check2<1>();
    check2<2>();
    check2<3>();
  }
} // namespace functions_17


#ifdef DEAL_II_WITH_COMPLEX_VALUES
namespace test_functions_13
{
  // Check for support of std::complex<double> as Number template argument

  template <typename Number>
  class MyFunctionTime : public dealii::FunctionTime<Number>
  {};

  template <int dim, typename Number>
  class MyFunction : public dealii::Function<dim, Number>
  {};

  template <int rank, int dim, typename Number>
  class MyTensorFunction : public dealii::TensorFunction<rank, dim, Number>
  {};

  CATCH_TEST_CASE("functions_13", "[functions]")
  {
    MyFunctionTime<std::complex<double>> function_time_1;
    static_assert(std::is_same<decltype(function_time_1.get_time()),
                               std::complex<double>>::value,
                  "Wrong return type for FunctionTime<double>::get_time().");
    MyFunctionTime<std::complex<float>> function_time_2;
    static_assert(std::is_same<decltype(function_time_2.get_time()),
                               std::complex<float>>::value,
                  "Wrong return type for FunctionTime<float>::get_time().");

    MyFunction<1, std::complex<double>> function_1;
    static_assert(std::is_same_v<decltype(function_1.get_time()), double>,
                  "Wrong return type for Function<double>::get_time().");
    MyFunction<2, std::complex<float>> function_2;
    static_assert(std::is_same_v<decltype(function_2.get_time()), float>,
                  "Wrong return type for Function<float>::get_time().");

    MyTensorFunction<1, 1, std::complex<double>> tensor_function_1;
    static_assert(
      std::is_same_v<decltype(tensor_function_1.get_time()), double>,
      "Wrong return type for TensorFunction<double>::get_time().");
    MyTensorFunction<2, 2, std::complex<float>> tensor_function_2;
    static_assert(std::is_same_v<decltype(tensor_function_2.get_time()), float>,
                  "Wrong return type for TensorFunction<float>::get_time().");
  }
} // namespace test_functions_13
#endif
