// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2010 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/segment_data_out.h>
#include <deal.II/base/table_handler.h>

#include <limits>
#include <string>
#include <vector>

#include "../catch_output.h"

// test the functions of ConditionalOStream
DEAL_II_OUTPUT_TEST_CASE("conditional_ostream", "[data_output]")
{
  ConditionalOStream o(deallog.get_file_stream(), true);
  o << "Yes" << std::endl;
  deallog << o.is_active() << std::endl;

  o.set_condition(false);
  o << "No" << std::endl;
  deallog << o.is_active() << std::endl;
}

namespace segment_data_out_01
{
  // Test SegmentDataOut with vector of line segments (pairs of points).

  template <int spacedim>
  void
  test()
  {
    const unsigned int                                       N = 3;
    std::vector<std::pair<Point<spacedim>, Point<spacedim>>> segments(N);

    // Create some test line segments
    for (unsigned int i = 0; i < N; ++i)
      {
        Point<spacedim> start, end;
        for (unsigned int d = 0; d < spacedim; ++d)
          {
            start[d] = static_cast<double>(i);
            end[d]   = static_cast<double>(i + 1);
          }
        segments[i] = std::make_pair(start, end);
      }

    std::string fname = "segments_" + std::to_string(spacedim) + ".vtk";
    {
      std::ofstream            ofile(fname);
      SegmentDataOut<spacedim> data_out;
      DataOutBase::VtkFlags    flags;
      flags.print_date_and_time = false;
      data_out.set_flags(flags);
      data_out.build_patches(segments);
      data_out.write_vtk(ofile);
    }
    cat_file(fname.c_str());
  }

  DEAL_II_OUTPUT_TEST_CASE("segment_data_out_01", "[data_output]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace segment_data_out_01

namespace segment_data_out_02
{
  // Test SegmentDataOut with line segments and attached data.

  template <int spacedim>
  void
  test()
  {
    const unsigned int                                       N = 3;
    std::vector<std::pair<Point<spacedim>, Point<spacedim>>> segments(N);
    std::vector<std::vector<double>> datasets(N, std::vector<double>(2));

    // Create some test line segments with associated data
    for (unsigned int i = 0; i < N; ++i)
      {
        Point<spacedim> start, end;
        for (unsigned int d = 0; d < spacedim; ++d)
          {
            start[d] = static_cast<double>(i);
            end[d]   = static_cast<double>(i + 1);
          }
        segments[i] = std::make_pair(start, end);

        // Attach some data: segment id and length
        datasets[i][0] = static_cast<double>(i);
        datasets[i][1] = start.distance(end);
      }

    std::string fname =
      "segments_with_data_" + std::to_string(spacedim) + ".vtk";
    {
      std::ofstream            ofile(fname);
      SegmentDataOut<spacedim> data_out;
      DataOutBase::VtkFlags    flags;
      std::vector<std::string> names = {"segment_id", "length"};
      flags.print_date_and_time      = false;
      data_out.set_flags(flags);
      data_out.build_patches(segments, datasets, names);
      data_out.write_vtk(ofile);
    }
    cat_file(fname.c_str());
  }

  DEAL_II_OUTPUT_TEST_CASE("segment_data_out_02", "[data_output]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace segment_data_out_02

// verify that the flags we set for precision when printing stuff from
// a table do not affect the precision flags set for the stream to
// which we print
DEAL_II_OUTPUT_TEST_CASE("table_handler_12", "[data_output]")
{
  // set precision on the output
  // stream to 4 digits
  deallog.get_file_stream() << std::setprecision(4);

  // but then set precision on the
  // table output to 2
  TableHandler table;
  table.add_value("key", 0.123456789);
  table.set_precision("key", 2);

  // now output the table...
  table.write_text(deallog.get_file_stream());
  // ...and then output some other
  // number, hopefully with 4 digits
  // of precision
  deallog.get_file_stream() << 0.123456789 << std::endl;
}
