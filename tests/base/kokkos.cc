// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2019 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#define CATCH_CONFIG_EXTERNAL_INTERFACES
#include <deal.II/base/kokkos.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/vector_memory.h>

#include "../catch_output.h"

namespace
{
  // User code owns Kokkos for the entire test run. Kokkos cannot be
  // reinitialized after finalization between individual cases.
  struct KokkosSession : Catch::TestEventListenerBase
  {
    using Catch::TestEventListenerBase::TestEventListenerBase;

    Kokkos::ScopeGuard guard;
  };
  CATCH_REGISTER_LISTENER(KokkosSession)
} // namespace

CATCH_TEST_CASE("kokkos_01", "[kokkos]")
{
  CATCH_REQUIRE(Kokkos::is_initialized());
  GrowingVectorMemory<
    LinearAlgebra::distributed::Vector<double, MemorySpace::Host>>{};
  GrowingVectorMemory<
    LinearAlgebra::distributed::Vector<float, MemorySpace::Host>>{};

  internal::ensure_kokkos_initialized();
  CATCH_REQUIRE_FALSE(internal::dealii_initialized_kokkos);
}

namespace kokkos_point
{
  template <int dim, typename Number>
  void
  test_gpu()
  {
    const unsigned int n_tests = 16;

    Kokkos::View<Number *, MemorySpace::Default::kokkos_space> check("check",
                                                                     n_tests);

    using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;
    ExecutionSpace exec;
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        Point<dim, Number> p_1;
        check[0] = p_1.norm_square();
        Point<dim, Number> p_2(Tensor<1, dim, Number>{});
        check[1] = p_2.norm_square();
        if (dim == 1)
          {
            Point<dim, Number> p(1.);
            check[2] = p.norm_square();
          }
        if (dim == 2)
          {
            Point<dim, Number> p(.6, .8);
            check[2] = p.norm_square();
          }
        if (dim == 3)
          {
            Point<dim, Number> p(.48, .64, .6);
            check[2] = p.norm_square();
          }

        auto p_3 = Point<dim, Number>::unit_vector(0);
        check[3] = p_3.norm_square();

        auto entry_1 = p_1[0];
        check[4]     = entry_1;
        p_1[0]       = Number{1.};
        check[5]     = p_1.norm_square();
        auto p_4     = p_1 + Tensor<1, dim, Number>{};
        check[6]     = p_4.norm_square();
        auto p_5     = p_1 - Tensor<1, dim, Number>{};
        check[7]     = p_5.norm_square();
        auto t_1     = p_1 - p_2;
        check[8]     = t_1.norm_square();
        auto p_6     = -p_3;
        check[9]     = p_6.norm_square();
        auto p_7     = p_4 / 2.;
        check[10]    = p_7.norm_square();
        auto p_8     = p_7 * 5.;
        check[11]    = p_8.norm_square();

        auto s_1  = p_1 * t_1;
        check[12] = s_1;
        auto s_2  = p_2.square();
        check[13] = s_2;
        auto s_3  = p_3.distance(p_5);
        check[14] = s_3;
        auto s_4  = p_4.distance_square(p_1);
        check[15] = s_4;
      });

    auto check_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, check);

    const double tolerance = std::is_same_v<Number, double> ? 1.e-14 : 2e-7;
    CATCH_REQUIRE(std::abs(check_host[0] - 0.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[1] - 0.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[2] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[3] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[4] - 0.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[5] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[6] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[7] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[8] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[9] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[10] - .25) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[11] - 6.25) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[12] - 1.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[13] - 0.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[14] - 0.) < tolerance);
    CATCH_REQUIRE(std::abs(check_host[15] - 0.) < tolerance);
  }

  CATCH_TEST_CASE("kokkos_point", "[kokkos]")
  {
    test_gpu<1, double>();
    test_gpu<2, double>();
    test_gpu<3, double>();
    test_gpu<1, float>();
    test_gpu<2, float>();
    test_gpu<3, float>();
  }
} // namespace kokkos_point

namespace kokkos_tensor_01
{
  void
  test_cpu()
  {
    double             a[3][3] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    const unsigned int dim     = 3;
    Tensor<2, dim>     t;
    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        t[i][j] = a[i][j];

    for (unsigned int i = 0; i < dim; ++i)
      for (unsigned int j = 0; j < dim; ++j)
        CATCH_REQUIRE(t[i][j] == i * dim + j + 1.);

    CATCH_REQUIRE(t.norm_square() == 285.);
    CATCH_REQUIRE(std::abs(t.norm() - std::sqrt(285.)) < 1e-12);
  }

  void
  test_gpu()
  {
    const unsigned int                                       dim = 3;
    Kokkos::View<double, MemorySpace::Default::kokkos_space> norm_dev(
      "norm_dev");
    double                                                   norm_host;
    Kokkos::View<double, MemorySpace::Default::kokkos_space> norm_square_dev(
      "norm_square_dev");
    double norm_square_host;
    Kokkos::View<Tensor<2, dim>, MemorySpace::Default::kokkos_space> t_dev(
      "t_dev");

    using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;
    ExecutionSpace exec;

    // Launch the kernels.
    Kokkos::parallel_for(
      Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<2>>({{0, 0}},
                                                             {{dim, dim}}),
      KOKKOS_LAMBDA(int i, int j) { t_dev()[i][j] = j + i * dim + 1.; });
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        norm_dev()        = t_dev().norm();
        norm_square_dev() = t_dev().norm_square();
      });

    // Copy the result to the host
    Kokkos::deep_copy(norm_host, norm_dev);
    Kokkos::deep_copy(norm_square_host, norm_square_dev);

    CATCH_REQUIRE(norm_square_host == 285.);
    CATCH_REQUIRE(std::abs(norm_host - std::sqrt(285.)) < 1e-12);
  }

  CATCH_TEST_CASE("kokkos_tensor_01", "[kokkos]")
  {
    test_cpu();

    test_gpu();
  }
} // namespace kokkos_tensor_01

namespace kokkos_tensor_02
{
  template <int rank, int dim, typename Number>
  struct InitFunctor;

  template <int dim, typename Number>
  struct InitFunctor<0, dim, Number>
  {
    Kokkos::View<Tensor<0, dim, Number>, MemorySpace::Default::kokkos_space> t;

    KOKKOS_FUNCTION void
    operator()(int) const
    {
      t() = 1.;
    }
  };

  template <int dim, typename Number>
  struct InitFunctor<1, dim, Number>
  {
    Kokkos::View<Tensor<1, dim, Number>, MemorySpace::Default::kokkos_space> t;

    KOKKOS_FUNCTION void
    operator()(int k) const
    {
      t()[k] = k + 1.;
    }
  };

  template <int dim, typename Number>
  struct InitFunctor<2, dim, Number>
  {
    Kokkos::View<Tensor<2, dim, Number>, MemorySpace::Default::kokkos_space> t;

    KOKKOS_FUNCTION void
    operator()(int k) const
    {
      int i     = k / dim;
      int j     = k % dim;
      t()[i][j] = k + 1.;
    }
  };

  template <int rank, int dim, typename Number>
  void
  test_gpu()
  {
    const double tolerance = 1.e-8;

    Kokkos::View<Tensor<rank, dim, Number>, MemorySpace::Default::kokkos_space>
      t_dev("t_dev");
    Kokkos::View<Tensor<rank, dim, Number>, MemorySpace::Default::kokkos_space>
      t1_dev("t1_dev");
    Kokkos::View<Tensor<rank, dim, Number>, MemorySpace::Default::kokkos_space>
      t2_dev("t2_dev");

    Tensor<rank, dim, Number> t_host;
    Tensor<rank, dim, Number> t1_host;
    Tensor<rank, dim, Number> t2_host;

    Tensor<rank, dim, Number> reference_host;

    using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;
    ExecutionSpace exec;

    // Initialize
    Kokkos::parallel_for(Kokkos::RangePolicy<ExecutionSpace>(
                           exec, 0, Utilities::fixed_power<dim>(rank)),
                         InitFunctor<rank, dim, Number>{t_dev});
    Kokkos::deep_copy(reference_host, t_dev);

    // Test multiplication.
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        t1_dev() = t_dev() * Number(2.);
        t2_dev() = Number(2.) * t_dev();
        t_dev() *= 2.;
      });
    Kokkos::deep_copy(t_host, t_dev);
    Kokkos::deep_copy(t1_host, t1_dev);
    Kokkos::deep_copy(t2_host, t2_dev);

    reference_host *= 2;
    CATCH_REQUIRE((t_host - reference_host).norm() < tolerance);
    CATCH_REQUIRE((t1_host - reference_host).norm() < tolerance);
    CATCH_REQUIRE((t2_host - reference_host).norm() < tolerance);

    // Test division.
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        t1_dev() = t_dev() / Number(2.);
        t_dev() /= 2.;
        t2_dev() = t1_dev();
      });
    Kokkos::deep_copy(t_host, t_dev);
    Kokkos::deep_copy(t1_host, t1_dev);

    reference_host /= 2.;
    CATCH_REQUIRE((t_host - reference_host).norm() < tolerance);
    CATCH_REQUIRE((t1_host - reference_host).norm() < tolerance);

    // Test summation
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        t2_dev() += t_dev();
        t1_dev() = t1_dev() + t_dev();
      });
    Kokkos::deep_copy(t1_host, t1_dev);
    Kokkos::deep_copy(t2_host, t2_dev);

    reference_host *= 2.;
    CATCH_REQUIRE((t1_host - reference_host).norm() < tolerance);
    CATCH_REQUIRE((t2_host - reference_host).norm() < tolerance);

    // Test subtraction
    Kokkos::parallel_for(
      Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
        t2_dev() -= t_dev();
        t1_dev() = t1_dev() - t_dev();
      });
    Kokkos::deep_copy(t1_host, t1_dev);
    Kokkos::deep_copy(t2_host, t2_dev);

    reference_host /= 2.;
    CATCH_REQUIRE((t1_host - reference_host).norm() < tolerance);
    CATCH_REQUIRE((t2_host - reference_host).norm() < tolerance);

    // Miscellaneous
    {
      Kokkos::View<Number, MemorySpace::Default::kokkos_space> check_1(
        "check_1");
      Kokkos::View<Number, MemorySpace::Default::kokkos_space> check_2(
        "check_2");
      Kokkos::View<Number, MemorySpace::Default::kokkos_space> check_3(
        "check_3");
      Kokkos::View<Number, MemorySpace::Default::kokkos_space> check_4(
        "check_4");
      Kokkos::View<Number, MemorySpace::Default::kokkos_space> check_5(
        "check_5");

      Kokkos::parallel_for(
        Kokkos::RangePolicy<ExecutionSpace>(exec, 0, 1), KOKKOS_LAMBDA(int) {
          // constructors
          typename Tensor<rank, dim, Number>::array_type array{};
          Tensor<rank, dim, Number>                      dummy_1(array);
          check_1() = dummy_1.norm_square();
          Tensor<rank, dim, Number> dummy_2;
          check_2()                         = dummy_2.norm_square();
          Tensor<rank, dim, Number> dummy_3 = dummy_2;
          check_3()                         = dummy_3.norm_square();

          // access
          Tensor<rank + 1, dim, Number>   initializer_1;
          const Tensor<rank, dim, Number> dummy_5 = initializer_1[0];
          check_4()                               = dummy_5.norm_square();

          // assignment
          dummy_2   = dummy_3;
          check_5() = dummy_2.norm_square();
        });

      Number check_1_host, check_2_host, check_3_host, check_4_host,
        check_5_host;

      Kokkos::deep_copy(check_1_host, check_1);
      Kokkos::deep_copy(check_2_host, check_2);
      Kokkos::deep_copy(check_3_host, check_3);
      Kokkos::deep_copy(check_4_host, check_4);
      Kokkos::deep_copy(check_5_host, check_5);

      CATCH_REQUIRE(std::abs(check_1_host) < tolerance);
      CATCH_REQUIRE(std::abs(check_2_host) < tolerance);
      CATCH_REQUIRE(std::abs(check_3_host) < tolerance);
      CATCH_REQUIRE(std::abs(check_4_host) < tolerance);
      CATCH_REQUIRE(std::abs(check_5_host) < tolerance);
    }
  }

  CATCH_TEST_CASE("kokkos_tensor_02", "[kokkos]")
  {
    test_gpu<0, 3, double>();
    test_gpu<1, 3, double>();
    test_gpu<2, 3, double>();
    test_gpu<0, 3, float>();
    test_gpu<1, 3, float>();
    test_gpu<2, 3, float>();
  }
} // namespace kokkos_tensor_02
