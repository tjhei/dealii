// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2016 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/discrete_time.h>
#include <deal.II/base/time_stepping.h>

#include <deal.II/lac/vector.h>

#include "../catch_output.h"

namespace discrete_time_1
{
  // Basic tests for class DiscreteTime

  void
  print_time(const DiscreteTime &time)
  {
    if (time.is_at_start())
      deallog << "Simulation started" << std::endl;
    deallog << "Current time = " << time.get_current_time()
            << ", next = " << time.get_next_time()
            << ", previous = " << time.get_previous_time()
            << ", step number = " << time.get_step_number()
            << ", next step size = " << time.get_next_step_size()
            << ", previous step size = " << time.get_previous_step_size()
            << std::endl;
    if (time.is_at_end())
      deallog << "Simulation ended" << std::endl;
  }

  void
  test_from_start_to_end()
  {
    LogStream::Prefix p("Start to end");

    DiscreteTime time(/*start_time*/ 0.,
                      /*end_time*/ 1.5,
                      /*desired_start_step_size*/ 0.123);

    deallog << "Start time = " << time.get_start_time() << std::endl;
    deallog << "End time = " << time.get_end_time() << std::endl;
    print_time(time);
    while (time.get_current_time() != time.get_end_time())
      {
        time.advance_time();
        print_time(time);
      }
    time.restart();
    deallog << "Restarted" << std::endl;
    print_time(time);
    deallog << "OK" << std::endl;
  }

  void
  test_adjust_time_step_size()
  {
    LogStream::Prefix p("Adjust time step size");

    DiscreteTime time(/*start_time*/ 0.4,
                      /*end_time*/ 2.1,
                      /*desired_start_step_size*/ 0.15);
    print_time(time);
    time.advance_time();
    print_time(time);
    time.set_next_step_size(0.36);
    time.advance_time();
    print_time(time);
    time.advance_time();
    print_time(time);
    time.set_desired_next_step_size(0.61);
    time.advance_time();
    print_time(time);
    time.advance_time(); // Here we reach the end time.
    print_time(time);
    // If we call time.advance_time() one more time, it fails an assertion
    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("discrete_time_1", "[time_integration]")
  {
    test_from_start_to_end();
    test_adjust_time_step_size();
  }
} // namespace discrete_time_1

namespace time_stepping_02
{
  // Check that the time step can be increased when using an embedded method.
  // Bug reported by Vaibhav Palkar on the mailing list.

  Vector<double>
  f(const double /*t*/, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 1.0;

    return values;
  }

  double
  my(const double t)
  {
    return t;
  }

  void
  test(TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> &solver,
       std::function<Vector<double>(const double, const Vector<double> &)> f,
       std::function<double(const double)>                                 my)
  {
    double         initial_time = 0.0, final_time = 1.0;
    double         time_step    = 0.1;
    unsigned int   size         = 1;
    unsigned int   n_time_steps = 0;
    double         time         = initial_time;
    Vector<double> solution(size);
    for (unsigned int i = 0; i < size; ++i)
      solution[i] = my(initial_time);


    while (time < final_time)
      {
        if (time + time_step > final_time)
          time_step = final_time - time;
        time      = solver.evolve_one_time_step(f, time, time_step, solution);
        time_step = solver.get_status().delta_t_guess;
        ++n_time_steps;
      }

    deallog << n_time_steps << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("time_stepping_02", "[time_integration]")
  {
    deallog << "HEUN_EULER steps:" << std::endl;
    TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> he(
      TimeStepping::HEUN_EULER);
    test(he, f, my);

    deallog << "Fehlberg steps:" << std::endl;
    TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> fehl(
      TimeStepping::FEHLBERG);
    test(fehl, f, my);

    deallog << "Tsitouras5 steps:" << std::endl;
    TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> tsit5_embedded(
      TimeStepping::TSITOURAS5);
    test(tsit5_embedded, f, my);
  }
} // namespace time_stepping_02

// test the coefficients of the low-storage Runge-Kutta methods in TimeStepping
DEAL_II_OUTPUT_TEST_CASE("time_stepping_03", "[time_integration]")
{
  const std::vector<double> bi = {{1153189308089. / 22510343858157.,
                                   1772645290293. / 4653164025191.,
                                   -1672844663538. / 4480602732383.,
                                   2114624349019. / 3568978502595.,
                                   5198255086312. / 14908931495163.}};
  std::vector<double>       ai;
  ai = {{970286171893. / 4311952581923.,
         6584761158862. / 12103376702013.,
         2251764453980. / 15575788980749.,
         26877169314380. / 34165994151039.}};

  deallog << "Check low-storage Runge-Kutta coefficients" << std::endl;
  TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk54(
    TimeStepping::LOW_STORAGE_RK_STAGE5_ORDER4);
  std::vector<double> a, b, c;
  lsrk54.get_coefficients(a, b, c);

  double sum_previous_bi = 0.;
  for (unsigned int i = 0; i < b.size(); ++i)
    {
      if (i != b.size() - 1)
        Assert(std::fabs(a[i] - ai[i]) < 1e-10, ExcInternalError());
      Assert(std::fabs(b[i] - bi[i]) < 1e-10, ExcInternalError());

      if (i > 0)
        {
          const double ci = sum_previous_bi + ai[i - 1];
          deallog << " c: " << c[i] - ci << std::endl;
          sum_previous_bi += bi[i - 1];
        }
      else
        deallog << " c: " << c[0] << std::endl;
    }
}


namespace test_time_stepping_01
{
  // test Runge-Kutta methods in TimeStepping with a) a polynomial with expected
  // error 0 and b) convergence order for y=0.1*exp(t^2)

  Vector<double>
  f1(const double /*t*/, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 1.0;

    return values;
  }

  Vector<double>
  f2(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 2.0 * t;

    return values;
  }

  Vector<double>
  f3(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 3.0 * t * t;

    return values;
  }

  Vector<double>
  f4(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 4.0 * t * t * t;

    return values;
  }

  Vector<double>
  f5(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 5.0 * t * t * t * t;

    return values;
  }

  Vector<double>
  f6(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = 6.0 * t * t * t * t * t;

    return values;
  }


  Vector<double>
  my_rhs_function(const double t, const Vector<double> &y)
  {
    Vector<double> values(y);
    for (unsigned int i = 0; i < values.size(); ++i)
      values[i] = y[i] * 2.0 * t;

    return values;
  }

  Vector<double>
  id_minus_tau_J_inv1(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  Vector<double>
  id_minus_tau_J_inv2(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  Vector<double>
  id_minus_tau_J_inv3(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  Vector<double>
  id_minus_tau_J_inv4(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  Vector<double>
  id_minus_tau_J_inv5(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  Vector<double>
  id_minus_tau_J_inv6(const double /*t*/,
                      const double /*tau*/,
                      const Vector<double> &y)
  {
    return y;
  }

  double
  my1(const double t)
  {
    return t;
  }

  double
  my2(const double t)
  {
    return t * t;
  }

  double
  my3(const double t)
  {
    return t * t * t;
  }

  double
  my4(const double t)
  {
    return t * t * t * t;
  }

  double
  my5(const double t)
  {
    return t * t * t * t * t;
  }

  double
  my6(const double t)
  {
    return t * t * t * t * t * t;
  }

  double
  my_exact_solution(const double t)
  {
    return 0.1 * std::exp(t * t);
  }

  void
  test(TimeStepping::RungeKutta<Vector<double>> &solver,
       std::function<Vector<double>(const double, const Vector<double> &)> f,
       std::function<Vector<double>(const double,
                                    const double,
                                    const Vector<double> &)> id_minus_tau_J_inv,
       std::function<double(const double)>                   my)
  {
    unsigned int n_time_steps = 1;
    unsigned int size         = 1;
    double       initial_time = 0.0, final_time = 1.0;
    double       time_step =
      (final_time - initial_time) / static_cast<double>(n_time_steps);
    double         time = initial_time;
    Vector<double> solution(size);
    Vector<double> exact_solution(size);
    for (unsigned int i = 0; i < size; ++i)
      {
        solution[i]       = my(initial_time);
        exact_solution[i] = my(final_time);
      }

    for (unsigned int i = 0; i < n_time_steps; ++i)
      time = solver.evolve_one_time_step(
        f, id_minus_tau_J_inv, time, time_step, solution);

    Vector<double> error(exact_solution);
    error.sadd(1.0, -1.0, solution);
    double error_norm = error.l2_norm();
    deallog << error_norm << std::endl;
  }

  void
  test2(TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> &solver,
        std::function<Vector<double>(const double, const Vector<double> &)> f,
        std::function<
          Vector<double>(const double, const double, const Vector<double> &)>
                                            id_minus_tau_J_inv,
        std::function<double(const double)> my)
  {
    double         initial_time = 0.0, final_time = 1.0;
    double         time_step = 1.0;
    unsigned int   size      = 1;
    double         time      = initial_time;
    Vector<double> solution(size);
    Vector<double> exact_solution(size);
    for (unsigned int i = 0; i < size; ++i)
      {
        solution[i]       = my(initial_time);
        exact_solution[i] = my(final_time);
      }


    while (time < final_time)
      {
        if (time + time_step > final_time)
          time_step = final_time - time;
        time = solver.evolve_one_time_step(
          f, id_minus_tau_J_inv, time, time_step, solution);
        time_step = solver.get_status().delta_t_guess;
      }

    Vector<double> error(exact_solution);
    error.sadd(1.0, -1.0, solution);
    double error_norm = error.l2_norm();
    deallog << error_norm << std::endl;
  }


  void
  test_convergence(
    TimeStepping::RungeKutta<Vector<double>>                           &solver,
    std::function<Vector<double>(const double, const Vector<double> &)> f,
    std::function<Vector<double>(const double,
                                 const double,
                                 const Vector<double> &)> id_minus_tau_J_inv,
    std::function<double(const double)>                   my)
  {
    std::vector<double> errors;
    double              initial_time = 0.0, final_time = 1.0;
    unsigned int        size = 1;
    Vector<double>      solution(size);
    Vector<double>      exact_solution(size);
    for (unsigned int i = 0; i < size; ++i)
      {
        exact_solution[i] = my(final_time);
      }

    deallog << "convergence rate" << std::endl;
    for (unsigned int cycle = 0; cycle < 8; ++cycle)
      {
        unsigned int n_time_steps = Utilities::pow(2u, cycle);
        double       time_step =
          (final_time - initial_time) / static_cast<double>(n_time_steps);
        double time = initial_time;
        for (unsigned int i = 0; i < size; ++i)
          solution[i] = my(initial_time);

        for (unsigned int i = 0; i < n_time_steps; ++i)
          time = solver.evolve_one_time_step(
            f, id_minus_tau_J_inv, time, time_step, solution);

        Vector<double> error(exact_solution);
        error.sadd(1.0, -1.0, solution);
        double error_norm = error.l2_norm();
        errors.push_back(error_norm);
        if (error_norm > 1e-13 && cycle > 1)
          deallog << std::setprecision(4) << "dt " << std::setw(10) << time_step
                  << " error " << std::setw(10) << errors[cycle] << " rate "
                  << std::setw(10)
                  << std::log(std::fabs(errors[cycle - 1] / errors[cycle])) /
                       std::log(2.)
                  << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("time_stepping_01", "[time_integration]")
  {
    // deallog.precision(4);
    {
      deallog << "Forward Euler" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> fe(
        TimeStepping::FORWARD_EULER);
      test(fe, f1, id_minus_tau_J_inv1, my1);

      deallog << "Runge-Kutta third order (Heun-Euler)" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk2(
        TimeStepping::HEUN_EULER);
      test(rk2, f2, id_minus_tau_J_inv2, my2);

      deallog << "Runge-Kutta third order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk3(
        TimeStepping::RK_THIRD_ORDER);
      test(rk3, f3, id_minus_tau_J_inv3, my3);

      deallog << "Strong Stability Preserving Runge-Kutta third order"
              << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> ssp_rk3(
        TimeStepping::SSP_THIRD_ORDER);
      test(ssp_rk3, f3, id_minus_tau_J_inv3, my3);

      deallog << "Runge-Kutta fourth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk4(
        TimeStepping::RK_CLASSIC_FOURTH_ORDER);
      test(rk4, f4, id_minus_tau_J_inv4, my4);

      deallog << "Runge-Kutta fifth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk5(
        TimeStepping::RK_FIFTH_ORDER);
      test(rk5, f5, id_minus_tau_J_inv5, my5);

      deallog << "Runge-Kutta sixth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk6(
        TimeStepping::RK_SIXTH_ORDER);
      test(rk5, f6, id_minus_tau_J_inv6, my6);

      deallog << "Low-storage Runge-Kutta stage 1 order 1" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk11(
        TimeStepping::FORWARD_EULER);
      test(lsrk11, f1, id_minus_tau_J_inv1, my1);

      deallog << "Low-storage Runge-Kutta stage 2 order 2" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk22(
        TimeStepping::HEUN_EULER);
      test(lsrk22, f2, id_minus_tau_J_inv2, my2);

      deallog << "Low-storage Runge-Kutta stage 3 order 3" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk33(
        TimeStepping::LOW_STORAGE_RK_STAGE3_ORDER3);
      test(lsrk33, f3, id_minus_tau_J_inv3, my3);

      deallog << "Low-storage Runge-Kutta stage 5 order 4" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk54(
        TimeStepping::LOW_STORAGE_RK_STAGE5_ORDER4);
      test(lsrk54, f4, id_minus_tau_J_inv4, my4);

      deallog << "Low-storage Runge-Kutta stage 7 order 4" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk74(
        TimeStepping::LOW_STORAGE_RK_STAGE7_ORDER4);
      test(lsrk74, f4, id_minus_tau_J_inv4, my4);

      deallog << "Low-storage Runge-Kutta stage 9 order 5" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk95(
        TimeStepping::LOW_STORAGE_RK_STAGE9_ORDER5);
      test(lsrk95, f5, id_minus_tau_J_inv5, my5);

      deallog << "Backward Euler" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> be(
        TimeStepping::BACKWARD_EULER);
      test(be, f1, id_minus_tau_J_inv1, my1);

      deallog << "Implicit midpoint" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> im(
        TimeStepping::IMPLICIT_MIDPOINT);
      test(im, f2, id_minus_tau_J_inv2, my2);

      deallog << "Crank-Nicolson" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> cn(
        TimeStepping::CRANK_NICOLSON);
      test(cn, f2, id_minus_tau_J_inv2, my2);

      deallog << "SDIRK" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> sdirk(
        TimeStepping::SDIRK_TWO_STAGES);
      test(sdirk, f2, id_minus_tau_J_inv2, my2);

      deallog << "Heun-Euler" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> he(
        TimeStepping::HEUN_EULER);
      test2(he, f2, id_minus_tau_J_inv2, my2);

      deallog << "Bogacki-Shampine" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> bs(
        TimeStepping::BOGACKI_SHAMPINE);
      test2(bs, f3, id_minus_tau_J_inv3, my3);

      deallog << "DOPRI" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> dopri(
        TimeStepping::DOPRI);
      test2(dopri, f5, id_minus_tau_J_inv5, my5);

      deallog << "Fehlberg" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> fehlberg(
        TimeStepping::FEHLBERG);
      test2(fehlberg, f5, id_minus_tau_J_inv5, my5);

      deallog << "Cash-Karp" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> ck(
        TimeStepping::CASH_KARP);
      test2(ck, f5, id_minus_tau_J_inv5, my5);

      // Tsitouras5 Adaptive Embedded Test
      deallog << "Tsitouras5" << std::endl;
      TimeStepping::EmbeddedExplicitRungeKutta<Vector<double>> tsit5_embedded(
        TimeStepping::TSITOURAS5);
      test2(tsit5_embedded, f5, id_minus_tau_J_inv5, my5);

      // Tsitouras5 Fixed-Step Explicit Test
      deallog << "Explicit Tsitouras5" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> tsit5_explicit(
        TimeStepping::TSITOURAS5);
      test(tsit5_explicit, f5, id_minus_tau_J_inv5, my5);
    }

    {
      deallog << "Forward Euler first order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk1(
        TimeStepping::FORWARD_EULER);
      test_convergence(rk1,
                       my_rhs_function,
                       id_minus_tau_J_inv1,
                       my_exact_solution);

      deallog << "Runge-Kutta second order (Heun-Euler)" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk2(
        TimeStepping::HEUN_EULER);
      test_convergence(rk2,
                       my_rhs_function,
                       id_minus_tau_J_inv2,
                       my_exact_solution);

      deallog << "Runge-Kutta third order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk3(
        TimeStepping::RK_THIRD_ORDER);
      test_convergence(rk3,
                       my_rhs_function,
                       id_minus_tau_J_inv3,
                       my_exact_solution);

      deallog << "Strong Stability Preserving Runge-Kutta third order"
              << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> ssp_rk3(
        TimeStepping::SSP_THIRD_ORDER);
      test_convergence(ssp_rk3,
                       my_rhs_function,
                       id_minus_tau_J_inv3,
                       my_exact_solution);

      deallog << "Runge-Kutta fourth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk4(
        TimeStepping::RK_CLASSIC_FOURTH_ORDER);
      test_convergence(rk4,
                       my_rhs_function,
                       id_minus_tau_J_inv4,
                       my_exact_solution);

      deallog << "Runge-Kutta fifth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk5(
        TimeStepping::RK_FIFTH_ORDER);
      test_convergence(rk5,
                       my_rhs_function,
                       id_minus_tau_J_inv5,
                       my_exact_solution);

      deallog << "Runge-Kutta sixth order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> rk6(
        TimeStepping::RK_SIXTH_ORDER);
      test_convergence(rk6,
                       my_rhs_function,
                       id_minus_tau_J_inv6,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 1 order 1" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk11(
        TimeStepping::FORWARD_EULER);
      test_convergence(lsrk11,
                       my_rhs_function,
                       id_minus_tau_J_inv1,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 2 order 2" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk22(
        TimeStepping::HEUN_EULER);
      test_convergence(lsrk22,
                       my_rhs_function,
                       id_minus_tau_J_inv2,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 3 order 3" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk33(
        TimeStepping::LOW_STORAGE_RK_STAGE3_ORDER3);
      test_convergence(lsrk33,
                       my_rhs_function,
                       id_minus_tau_J_inv3,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 5 order 4" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk54(
        TimeStepping::LOW_STORAGE_RK_STAGE5_ORDER4);
      test_convergence(lsrk54,
                       my_rhs_function,
                       id_minus_tau_J_inv4,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 7 order 4" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk74(
        TimeStepping::LOW_STORAGE_RK_STAGE7_ORDER4);
      test_convergence(lsrk74,
                       my_rhs_function,
                       id_minus_tau_J_inv4,
                       my_exact_solution);

      deallog << "Low-storage Runge-Kutta stage 9 order 5" << std::endl;
      TimeStepping::LowStorageRungeKutta<Vector<double>> lsrk95(
        TimeStepping::LOW_STORAGE_RK_STAGE9_ORDER5);
      test_convergence(lsrk95,
                       my_rhs_function,
                       id_minus_tau_J_inv5,
                       my_exact_solution);

      deallog << "Backward Euler first order" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> be(
        TimeStepping::BACKWARD_EULER);
      test_convergence(be,
                       my_rhs_function,
                       id_minus_tau_J_inv1,
                       my_exact_solution);

      deallog << "Implicit midpoint second order" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> im(
        TimeStepping::IMPLICIT_MIDPOINT);
      test_convergence(im,
                       my_rhs_function,
                       id_minus_tau_J_inv2,
                       my_exact_solution);

      deallog << "Crank-Nicolson second order" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> cn(
        TimeStepping::CRANK_NICOLSON);
      test_convergence(cn,
                       my_rhs_function,
                       id_minus_tau_J_inv2,
                       my_exact_solution);

      deallog << "SDIRK second order" << std::endl;
      TimeStepping::ImplicitRungeKutta<Vector<double>> sdirk(
        TimeStepping::SDIRK_TWO_STAGES);
      test_convergence(sdirk,
                       my_rhs_function,
                       id_minus_tau_J_inv2,
                       my_exact_solution);

      // Tsitouras 5th order explicit convergence test
      deallog << "Embedded Tsitouras5 5th order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> embedded_tsit5(
        TimeStepping::TSITOURAS5);
      test_convergence(embedded_tsit5,
                       my_rhs_function,
                       id_minus_tau_J_inv5,
                       my_exact_solution);

      deallog << "Explicit Tsitouras5 5th order" << std::endl;
      TimeStepping::ExplicitRungeKutta<Vector<double>> explicit_tsit5(
        TimeStepping::TSITOURAS5);
      test_convergence(explicit_tsit5,
                       my_rhs_function,
                       id_minus_tau_J_inv5,
                       my_exact_solution);
    }
  }
} // namespace test_time_stepping_01
