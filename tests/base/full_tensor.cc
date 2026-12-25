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

#include <deal.II/base/tensor.h>

#include "../catch_output.h"

// test full 2x2 tensors
CATCH_TEST_CASE("full_tensor_01", "[full_tensor]")
{
  Tensor<2, 2> t;
  t[0][0] = 1;
  t[1][1] = 2;
  t[0][1] = 4;
  t[1][0] = 4;
  // make sure transposition doesn't change
  // anything
  CATCH_REQUIRE(t == transpose(t));

  // check norm of tensor
  CATCH_REQUIRE(std::fabs(t.norm() - std::sqrt(1. * 1 + 2 * 2 + 2 * 4 * 4)) <
                1e-14);
}

// test full 3x3 tensors
CATCH_TEST_CASE("full_tensor_02", "[full_tensor]")
{
  Tensor<2, 3> t;
  t[0][0] = 1;
  t[1][1] = 2;
  t[2][2] = 3;
  t[0][1] = 4;
  t[1][0] = 4;
  t[0][2] = 5;
  t[2][0] = 5;
  t[1][2] = 6;
  t[2][1] = 6;

  CATCH_REQUIRE(t[0][1] == t[1][0]);

  // make sure transposition doesn't change
  // anything
  CATCH_REQUIRE(t == transpose(t));

  // check norm of tensor
  CATCH_REQUIRE(
    std::fabs(t.norm() - std::sqrt(1. * 1 + 2 * 2 + 3 * 3 + 2 * 4 * 4 +
                                   2 * 5 * 5 + 2 * 6 * 6)) < 1e-14);
}

// test full 2x2x2x2 tensors
DEAL_II_OUTPUT_TEST_CASE("full_tensor_03", "[full_tensor]")
{
  deallog << std::setprecision(3);

  Tensor<4, 2> t;
  t[0][0][0][0] = 1;
  t[1][1][1][1] = 2;
  t[0][1][0][1] = 3;
  t[1][0][1][0] = 3;

  AssertThrow(t[0][1][0][1] == t[1][0][1][0], ExcInternalError());

  // check norm of tensor
  deallog << t.norm() << std::endl;

  // make sure norm is induced by scalar
  // product
  double norm_sqr = 0;
  for (unsigned int i = 0; i < 2; ++i)
    for (unsigned int j = 0; j < 2; ++j)
      for (unsigned int k = 0; k < 2; ++k)
        for (unsigned int l = 0; l < 2; ++l)
          norm_sqr += t[i][j][k][l] * t[i][j][k][l];

  AssertThrow(std::fabs(t.norm() * t.norm() - norm_sqr) < 1e-14,
              ExcInternalError());

  deallog << "OK" << std::endl;
}

// test full 3x3x3x3 tensors
DEAL_II_OUTPUT_TEST_CASE("full_tensor_04", "[full_tensor]")
{
  deallog << std::setprecision(3);

  Tensor<4, 3> t;
  t[0][0][0][0] = 1;
  t[1][1][1][1] = 2;
  t[0][1][0][1] = 3;
  t[1][0][1][0] = 3;

  AssertThrow(t[0][1][0][1] == t[1][0][1][0], ExcInternalError());

  // check norm of tensor
  deallog << t.norm() << std::endl;

  // make sure norm is induced by scalar
  // product
  double norm_sqr = 0;
  for (unsigned int i = 0; i < 2; ++i)
    for (unsigned int j = 0; j < 2; ++j)
      for (unsigned int k = 0; k < 2; ++k)
        for (unsigned int l = 0; l < 2; ++l)
          norm_sqr += t[i][j][k][l] * t[i][j][k][l];
  AssertThrow(std::fabs(t.norm() * t.norm() - norm_sqr) < 1e-14,
              ExcInternalError());

  deallog << "OK" << std::endl;
}

namespace full_tensor_05
{
  // make sure the tensor t_ijkl=delta_ik delta_jl
  // actually maps a rank-2 tensor onto twice itself

  template <int dim>
  void
  test()
  {
    Tensor<4, dim> t;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          for (unsigned int l = 0; l < dim; ++l)
            t[i][j][k][l] = ((i == k) && (j == l) ? 1 : 0);

    Tensor<2, dim> a, b;
    a[0][0] = 1;
    a[1][1] = 2;
    a[0][1] = 3;

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          double tmp_ij = 0;
          for (unsigned int k = 0; k < dim; ++k)
            for (unsigned int l = 0; l < dim; ++l)
              {
                deallog << i << ' ' << j << ' ' << k << ' ' << l << ": "
                        << t[i][j][k][l] << ' ' << a[k][l] << std::endl;
                tmp_ij += t[i][j][k][l] * a[k][l];
              }
          b[i][j] = tmp_ij;
        }

    AssertThrow(a == b, ExcInternalError());

    // try the same thing with scaled
    // tensors etc
    t *= 2;
    b.clear();
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          double tmp_ij = 0;
          for (unsigned int k = 0; k < dim; ++k)
            for (unsigned int l = 0; l < dim; ++l)
              tmp_ij += t[i][j][k][l] * a[k][l];
          b[i][j] = tmp_ij;
        }

    AssertThrow(a == b / 2, ExcInternalError());
  }

  DEAL_II_OUTPUT_TEST_CASE("full_tensor_05", "[full_tensor]")
  {
    deallog << std::setprecision(3);

    test<2>();
    test<3>();

    deallog << "OK" << std::endl;
  }
} // namespace full_tensor_05

namespace full_tensor_06
{
  // make sure a tensor similar to the elasticity tensor for the
  // isotropic case works as expected by comparing with a full tensor

  template <int dim>
  void
  test()
  {
    const double   lambda = 5, mu = 7;
    Tensor<4, dim> ts;
    Tensor<4, dim> ta;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          ta[i][j][i][j] += mu;
          ta[i][j][j][i] += mu;
          ta[i][i][j][j] += lambda;
        }
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int k = 0; k < dim; ++k)
          for (unsigned int l = 0; l < dim; ++l)
            ts[i][j][k][l] = ta[i][j][k][l];

    Tensor<2, dim> as, bs;
    Tensor<2, dim> aa, ba;

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        as[i][j] = aa[i][j] = (1. + (i + 1) * (j + 1));

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          double tmp_ij = 0;
          for (unsigned int k = 0; k < dim; ++k)
            for (unsigned int l = 0; l < dim; ++l)
              {
                deallog << i << ' ' << j << ' ' << k << ' ' << l << ": "
                        << ta[i][j][k][l] << ' ' << ts[i][j][k][l] << ' '
                        << aa[k][l] << ' ' << as[k][l] << std::endl;
                tmp_ij += ts[i][j][k][l] * as[k][l];
              }
          bs[i][j] = tmp_ij;
        }
    ba = double_contract<2, 0, 3, 1>(ta, aa);

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        {
          AssertThrow(as[i][j] == aa[i][j], ExcInternalError());
          AssertThrow(bs[i][j] == ba[i][j], ExcInternalError());
        }
  }

  DEAL_II_OUTPUT_TEST_CASE("full_tensor_06", "[full_tensor]")
  {
    deallog << std::setprecision(3);

    test<2>();
    test<3>();

    deallog << "OK" << std::endl;
  }
} // namespace full_tensor_06

namespace full_tensor_08
{
  // a stress test using repeated multiplication of tensors

  template <int dim>
  void
  test()
  {
    const double   lambda = 1.5, mu = 1.7;
    Tensor<2, dim> t;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        t[i][j] = (1. + (i + lambda) * (mu + 13));

    Tensor<2, dim> a;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        a[i][j] = (1. + (i + 1) * (j + 1));

    // stress test the whole thing many
    // times. normalize in each step to
    // make sure the result remains
    // representable in floating point
    // arithmetic. essentially, this
    // invokes the power method to
    // compute the largest eigenvector
    // (eigentensor in this case)
    for (unsigned int i = 0; i < 1000000; ++i)
      {
        a = t * a;
        a /= a.norm();
      }

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        deallog << i << ' ' << j << ' ' << a[i][j] << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("full_tensor_08", "[full_tensor]")
  {
    deallog << std::setprecision(3);

    test<2>();
    test<3>();

    deallog << "OK" << std::endl;
  }
} // namespace full_tensor_08

namespace full_tensor_09
{
  // test the determinant code

  template <int dim>
  void
  test()
  {
    Tensor<2, dim> t;

    // choose the same symmetric tensor
    // as in symmetric_tensor_09
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = i; j < dim; ++j)
        t[i][j] = t[j][i] = (1. + (i + 1) * (j * 2));

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        deallog << i << ' ' << j << ' ' << t[i][j] << std::endl;

    deallog << determinant(t) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("full_tensor_09", "[full_tensor]")
  {
    deallog << std::setprecision(3);

    test<2>();
    test<3>();

    deallog << "OK" << std::endl;
  }
} // namespace full_tensor_09

namespace full_tensor_10
{
  // test the determinant code for n>3

  template <int dim>
  void
  test()
  {
    Tensor<2, dim> t;

    // choose the same symmetric tensor
    // as in symmetric_tensor_10
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        t[i][j] = random_value<double>();

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        deallog << "A[" << i + 1 << ',' << j + 1 << "] := " << t[i][j] << ';'
                << std::endl;

    deallog << determinant(t) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("full_tensor_10", "[full_tensor]")
  {
    deallog << std::setprecision(3);

    test<4>();
    test<5>();
    test<6>();
    test<7>();
    test<8>();

    deallog << "OK" << std::endl;
  }
} // namespace full_tensor_10
