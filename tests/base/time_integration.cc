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
