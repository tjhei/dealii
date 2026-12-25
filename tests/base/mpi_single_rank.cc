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

#define CATCH_CONFIG_EXTERNAL_INTERFACES
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>

#include "../catch_output.h"
#include "mpi_create_partitioning_01.h"
#include "mpi_evenly_distributed_partitioning_01.h"
#include "mpi_some_to_some_03.h"
#ifdef DEAL_II_WITH_P4EST
#  include "mpi_noncontiguous_partitioner_02.h"
#endif

namespace
{
  // MPI can only be initialized once per process, even when Catch2
  // selects a subset of cases or changes their order.
  struct MPISession : Catch::TestEventListenerBase
  {
    using Catch::TestEventListenerBase::TestEventListenerBase;

    // Give deal.II and its dependencies a valid argv without Catch2 flags.
    char                             program[16]  = "mpi_single_rank";
    char                            *arguments[2] = {program, nullptr};
    int                              argc         = 1;
    char                           **argv         = arguments;
    Utilities::MPI::MPI_InitFinalize mpi{argc, argv, 1};
  };
  CATCH_REGISTER_LISTENER(MPISession)
} // namespace

DEAL_II_OUTPUT_TEST_CASE("mpi_create_partitioning_01", "[mpi]")
{
  const LogStream::Prefix rank("0");
  mpi_create_partitioning_01::test();
}

DEAL_II_OUTPUT_TEST_CASE("mpi_evenly_distributed_partitioning_01", "[mpi]")
{
  const LogStream::Prefix rank("0");
  mpi_evenly_distributed_partitioning_01::test();
}

DEAL_II_OUTPUT_TEST_CASE("mpi_some_to_some_03", "[mpi]")
{
  const LogStream::Prefix rank("0");
  mpi_some_to_some_03::test();
}

#ifdef DEAL_II_WITH_P4EST
DEAL_II_OUTPUT_TEST_CASE("mpi_noncontiguous_partitioner_02", "[mpi]")
{
  const LogStream::Prefix rank("0");
  const MPI_Comm          comm = MPI_COMM_WORLD;

  mpi_noncontiguous_partitioner_02::test_dim<2>(comm, /*do_revert=*/false);
  mpi_noncontiguous_partitioner_02::test_dim<2>(comm, /*do_revert=*/true);
}
#endif

// Check that we can catch all MPI-1 error codes and print appropriate
// exception messages to the screen.
DEAL_II_OUTPUT_TEST_CASE("mpi_exceptions", "[mpi]")
{
  std::vector<int> mpi_error_codes;
  mpi_error_codes.push_back(MPI_ERR_BUFFER);
  mpi_error_codes.push_back(MPI_ERR_COUNT);
  mpi_error_codes.push_back(MPI_ERR_TYPE);
  mpi_error_codes.push_back(MPI_ERR_TAG);
  mpi_error_codes.push_back(MPI_ERR_COMM);
  mpi_error_codes.push_back(MPI_ERR_RANK);
  mpi_error_codes.push_back(MPI_ERR_REQUEST);
  mpi_error_codes.push_back(MPI_ERR_ROOT);
  mpi_error_codes.push_back(MPI_ERR_GROUP);
  mpi_error_codes.push_back(MPI_ERR_OP);
  mpi_error_codes.push_back(MPI_ERR_TOPOLOGY);
  mpi_error_codes.push_back(MPI_ERR_UNKNOWN);
  mpi_error_codes.push_back(MPI_ERR_OTHER);
  mpi_error_codes.push_back(MPI_ERR_INTERN);
  mpi_error_codes.push_back(MPI_ERR_LASTCODE);

  for (unsigned int i = 0; i < mpi_error_codes.size(); ++i)
    {
      try
        {
          throw ExcMPI(mpi_error_codes[i]);
        }
      catch (const ExceptionBase &exc)
        {
          deallog << exc.get_exc_name() << std::endl;
          exc.print_info(deallog.get_file_stream());
        }
    }
}

namespace timer_05
{
  // burn computer time

  double s = 0.;
  void
  burn(unsigned int n)
  {
    for (unsigned int i = 0; i < n; ++i)
      {
        for (unsigned int j = 1; j < 100000; ++j)
          {
            s += 1. / j * i;
          }
      }
  }

  // check that the MinMaxAvg is set to a default, unpopulated state.
  void
  assert_min_max_avg_invalid(const Utilities::MPI::MinMaxAvg &data)
  {
    // we want to explicitly check that some things are signaling NaNs, so
    // disable FP exceptions if they are on
#if defined(DEBUG) && defined(DEAL_II_HAVE_FP_EXCEPTIONS)
    const int previous = fedisableexcept(FE_INVALID);
#endif

    const bool all_nan =
      std::isnan(data.min) && std::isnan(data.max) && std::isnan(data.avg);
#if defined(DEBUG) && defined(DEAL_II_HAVE_FP_EXCEPTIONS)
    if (previous != -1 && (previous & FE_INVALID))
      feenableexcept(FE_INVALID);
#endif
    CATCH_REQUIRE(all_nan);
    CATCH_REQUIRE(data.min_index == numbers::invalid_unsigned_int);
    CATCH_REQUIRE(data.max_index == numbers::invalid_unsigned_int);
  }

  // check that the MinMaxAvg values are reasonable.
  void
  assert_min_max_avg_valid(const Utilities::MPI::MinMaxAvg &data)
  {
    CATCH_REQUIRE(data.min > 0.);
    CATCH_REQUIRE(data.max >= data.min);
    CATCH_REQUIRE(data.avg >= data.min);
    CATCH_REQUIRE(data.min_index != numbers::invalid_unsigned_int);
    CATCH_REQUIRE(data.max_index != numbers::invalid_unsigned_int);
  }

  void
  test_timer(Timer &t)
  {
    burn(50);

    const double old_wall_time = t.wall_time();
    CATCH_REQUIRE(old_wall_time > 0.);
    const double old_cpu_time = t.cpu_time();
    CATCH_REQUIRE(old_cpu_time > 0.);
    assert_min_max_avg_invalid(t.get_last_lap_wall_time_data());
    assert_min_max_avg_invalid(t.get_accumulated_wall_time_data());

    burn(50);
    t.stop();
    CATCH_REQUIRE(t.cpu_time() > 0.);
    assert_min_max_avg_valid(t.get_last_lap_wall_time_data());
    assert_min_max_avg_valid(t.get_accumulated_wall_time_data());

    CATCH_REQUIRE(t.wall_time() > old_wall_time);
    CATCH_REQUIRE(t.cpu_time() > old_cpu_time);
    CATCH_REQUIRE(t.last_wall_time() > 0.);
    CATCH_REQUIRE(t.last_cpu_time() > 0.);

    t.reset();
    CATCH_REQUIRE(t.wall_time() == 0.);
    CATCH_REQUIRE(t.cpu_time() == 0.);
    assert_min_max_avg_invalid(t.get_last_lap_wall_time_data());
    assert_min_max_avg_invalid(t.get_accumulated_wall_time_data());
  }

  CATCH_TEST_CASE("timer_05", "[mpi][timer]")
  {
    Timer t1(MPI_COMM_WORLD, false);
    Timer t2(MPI_COMM_WORLD, true);
    test_timer(t1);
    test_timer(t2);
  }
} // namespace timer_05
