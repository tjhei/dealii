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

#include <deal.II/base/convergence_table.h>
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_convergence_table.h>
#include <deal.II/base/table_handler.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <map>
#include <string>
#include <vector>

#include "../catch_output.h"

// test the method evaluate_convergence_rates with argument
// reference_column_key, assuming data coming from 2d
DEAL_II_OUTPUT_TEST_CASE("convergence_table_01", "[convergence_tables]")
{
  ConvergenceTable table;
  ConvergenceTable table_2;

  for (unsigned int i = 1; i <= 4; ++i)
    {
      table.add_value("error", 3. * i);
      table.add_value("key", i);
      table_2.add_value("error", std::pow(1. / sqrt(i), 4.));
      table_2.add_value("key", i);
    }

  table.evaluate_convergence_rates("error",
                                   "key",
                                   ConvergenceTable::reduction_rate);
  table_2.evaluate_convergence_rates("error",
                                     "key",
                                     ConvergenceTable::reduction_rate_log2);

  // output
  table.write_text(deallog.get_file_stream());
  table_2.write_text(deallog.get_file_stream());
}

// test the method evaluate_all_convergence_rates with argument
// reference_column_key,
DEAL_II_OUTPUT_TEST_CASE("convergence_table_02", "[convergence_tables]")
{
  ConvergenceTable table;

  for (unsigned int i = 1; i <= 4; ++i)
    {
      table.add_value("error", 1. / sqrt(i));
      table.add_value("error2", std::pow(1. / sqrt(i), 2.));
      table.add_value("error3", std::pow(1. / sqrt(i), 3.));
      table.add_value("error4", std::pow(1. / sqrt(i), 4.));
      table.add_value("key", i);
    }
  table.omit_column_from_convergence_rate_evaluation("key");
  table.evaluate_all_convergence_rates("key",
                                       ConvergenceTable::reduction_rate_log2);

  // output
  table.write_text(deallog.get_file_stream());
}

// like _02, but with auto fill mode set on the underlying table
DEAL_II_OUTPUT_TEST_CASE("convergence_table_03", "[convergence_tables]")
{
  ConvergenceTable table;
  table.set_auto_fill_mode(true);

  for (unsigned int i = 1; i <= 4; ++i)
    {
      table.add_value("error", 1. / sqrt(i));
      table.add_value("error2", std::pow(1. / sqrt(i), 2.));
      table.add_value("error3", std::pow(1. / sqrt(i), 3.));
      table.add_value("error4", std::pow(1. / sqrt(i), 4.));
      table.add_value("key", i);
    }
  table.omit_column_from_convergence_rate_evaluation("key");
  table.evaluate_all_convergence_rates("key",
                                       ConvergenceTable::reduction_rate_log2);

  // output
  table.write_text(deallog.get_file_stream());
}

// test the method evaluate_convergence_rates with argument
// reference_column_key and data from various dimension where the reference
// data must be scaled by dimension

// data generated from a run of step-7 with Q2 elements for 1D, 2D and Q1
// elements for 3D
DEAL_II_OUTPUT_TEST_CASE("convergence_table_04", "[convergence_tables]")
{
  ConvergenceTable table_1;
  ConvergenceTable table_2;
  ConvergenceTable table_3;

  deallog << "Testing 1D data" << std::endl;
  table_1.add_value("n_cells", 16);
  table_1.add_value("error", 4.841e-04);
  table_1.add_value("n_cells", 24);
  table_1.add_value("error", 1.446e-04);
  table_1.add_value("n_cells", 32);
  table_1.add_value("error", 6.120e-05);
  table_1.add_value("n_cells", 48);
  table_1.add_value("error", 1.817e-05);
  table_1.add_value("n_cells", 64);
  table_1.add_value("error", 7.672e-06);
  table_1.add_value("n_cells", 96);
  table_1.add_value("error", 2.274e-06);
  table_1.add_value("n_cells", 128);
  table_1.add_value("error", 9.597e-07);
  table_1.set_scientific("error", true);
  table_1.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate);
  table_1.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate_log2,
                                     1);
  table_1.write_text(deallog.get_file_stream());

  deallog << std::endl << "Testing 2d data" << std::endl;
  table_2.add_value("n_cells", 64);
  table_2.add_value("error", 7.755e-03);
  table_2.add_value("n_cells", 144);
  table_2.add_value("error", 2.326e-03);
  table_2.add_value("n_cells", 256);
  table_2.add_value("error", 9.969e-04);
  table_2.add_value("n_cells", 576);
  table_2.add_value("error", 2.987e-04);
  table_2.add_value("n_cells", 1024);
  table_2.add_value("error", 1.265e-04);
  table_2.add_value("n_cells", 2304);
  table_2.add_value("error", 3.759e-05);
  table_2.add_value("n_cells", 4096);
  table_2.add_value("error", 1.587e-05);
  table_2.set_scientific("error", true);
  table_2.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate);
  table_2.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate_log2,
                                     2);
  table_2.write_text(deallog.get_file_stream());

  deallog << std::endl << "Testing 3d data" << std::endl;
  table_3.add_value("n_cells", 512);
  table_3.add_value("error", 5.791e-02);
  table_3.add_value("n_cells", 1728);
  table_3.add_value("error", 2.624e-02);
  table_3.add_value("n_cells", 4096);
  table_3.add_value("error", 1.480e-02);
  table_3.add_value("n_cells", 13824);
  table_3.add_value("error", 6.587e-03);
  table_3.add_value("n_cells", 32768);
  table_3.add_value("error", 3.708e-03);
  table_3.add_value("n_cells", 110592);
  table_3.add_value("error", 1.649e-03);
  table_3.add_value("n_cells", 262144);
  table_3.add_value("error", 9.275e-04);
  table_3.set_scientific("error", true);
  table_3.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate);
  table_3.evaluate_convergence_rates("error",
                                     "n_cells",
                                     ConvergenceTable::reduction_rate_log2,
                                     3);
  table_3.write_text(deallog.get_file_stream());
}

// test the method evaluate_convergence_rates with key column given by
// 64 bit dof indices
DEAL_II_OUTPUT_TEST_CASE("convergence_table_05", "[convergence_tables]")
{
  ConvergenceTable t;

  const std::uint64_t t1 = 100;
  const std::uint64_t t2 = 400;
  t.add_value("cells", t1);
  t.add_value("error", 0.1);
  t.add_value("cells", t2);
  t.add_value("error", 0.025);
  t.evaluate_convergence_rates("error",
                               "cells",
                               ConvergenceTable::reduction_rate_log2,
                               2);
  t.write_text(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_01", "[convergence_tables]")
{
  ParsedConvergenceTable table;

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FE_Q<2>       fe(1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Output standard parameters for ParsedConvergenceTable class
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_02", "[convergence_tables]")
{
  ParsedConvergenceTable table;

  ParameterHandler prm;
  table.add_parameters(prm);

  prm.log_parameters(deallog);
}

// Test the functionality of the ParsedConvergenceTable class for
// non scalar functions.
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_03", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u", "v"},
                               {{VectorTools::L2_norm},
                                {VectorTools::H1_norm}});

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>                  fe(FE_Q<2>(1), 2);
  DoFHandler<2>                dh(tria);
  Functions::CosineFunction<2> exact(2);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// vector functions, single component
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_04", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u", "u"}, {{VectorTools::L2_norm}});

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>                  fe(FE_Q<2>(1), 2);
  DoFHandler<2>                dh(tria);
  Functions::CosineFunction<2> exact(2);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// vector function + scalar function
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_05", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u", "u", "p"},
                               {{VectorTools::H1_norm},
                                {VectorTools::L2_norm}});

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 3);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(3);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// custom error computations
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_07", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u"}, {{}});

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      auto           cycle = [&]() { return (i + 1) * 1.0; };
      table.add_extra_column("cycle", cycle);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// custom error computations, with no extra columns.
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_08", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u"}, {{}});

  ParameterHandler prm;
  table.add_parameters(prm);

  std::string input = "set Extra columns = \n";

  prm.parse_input_from_string(input);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());

      auto cycle = [&]() { return (i + 1) * 1.0; };
      table.add_extra_column("cycle", cycle);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// custom error computations, time rates
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_09", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u"}, {{}});

  ParameterHandler prm;
  table.add_parameters(prm);

  std::string input = "set Extra columns = \n"
                      "set Rate key = dt\n";

  prm.parse_input_from_string(input);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());

      auto cycle = [&]() { return (i + 1) * 1.0; };
      auto dt    = [&]() { return 1.0 / (i * i + 1); };

      table.add_extra_column("cycle", cycle);
      table.add_extra_column("dt", dt);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}

// Test the functionality of the ParsedConvergenceTable class for
// custom error computations, writing to files
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_10", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u"}, {{}});

  ParameterHandler prm;
  table.add_parameters(prm);

  std::string input = "set Extra columns = dofs, cells\n"
                      "set Rate key = dt\n";

  prm.parse_input_from_string(input);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());

      auto cycle = [&]() { return (i + 1) * 1.0; };
      auto dt    = [&]() { return i + 1.0; };

      table.add_extra_column("cycle", cycle);
      table.add_extra_column("dt", dt, false);
      table.error_from_exact(dh, sol, exact);
    }

  input = "set Error file name = error.txt\n";
  prm.parse_input_from_string(input);
  table.output_table();
  cat_file("error.txt");

  input = "set Error file name = error.org\n";
  prm.parse_input_from_string(input);
  table.output_table();
  cat_file("error.org");

  input = "set Error file name = error.tex\n";
  prm.parse_input_from_string(input);
  table.output_table();
  cat_file("error.tex");
}

// Test the functionality of the ParsedConvergenceTable class for differences
// between finite element solutions
DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_11", "[convergence_tables]")
{
  ParsedConvergenceTable table;

  ParameterHandler prm;
  table.add_parameters(prm);
  prm.set("Rate key", "");
  prm.set("Rate mode", "none");

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FE_Q<2>       fe(1);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(1);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      Vector<double> sol2(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      sol2 = 1e-3;
      sol2 -= sol;
      table.difference(dh, sol, sol2);
    }
  table.output_table(deallog.get_file_stream());
}

namespace parsed_convergence_table_12
{
  // Check errors and differences on simplex meshes with explicit and default
  // mappings. On the unit cube, x_0 has L1 norm 1/2, L2 norm sqrt(1/3), and
  // H1 norm sqrt(4/3), independently of the dimension.

  template <int dim>
  void
  check()
  {
    deallog << "dim = " << dim << std::endl;

    Triangulation<dim> cube, triangulation;
    GridGenerator::hyper_cube(cube);
    GridGenerator::convert_hypercube_to_simplex_mesh(cube, triangulation);

    FE_SimplexP<dim> fe(1);
    MappingFE<dim>   mapping(fe);
    DoFHandler<dim>  dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    Tensor<1, dim> exponents;
    exponents[0] = 1;
    Functions::Monomial<dim> exact(exponents);
    Vector<double>           zero(dof_handler.n_dofs());
    Vector<double>           solution(dof_handler.n_dofs());
    VectorTools::interpolate(mapping, dof_handler, exact, solution);

    ParsedConvergenceTable table(
      {"u"},
      {{VectorTools::L1_norm, VectorTools::L2_norm, VectorTools::H1_norm}});
    ParameterHandler prm;
    table.add_parameters(prm);
    prm.set("Extra columns", "");
    prm.set("Rate key", "");
    prm.set("Rate mode", "none");

    table.error_from_exact(mapping, dof_handler, zero, exact);
    table.error_from_exact(dof_handler, zero, exact);
    table.difference(mapping, dof_handler, solution, zero);
    table.difference(dof_handler, solution, zero);
    table.output_table(deallog.get_file_stream());
  }

  DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_12",
                           "[convergence_tables]")
  {
    check<2>();
    check<3>();
  }
} // namespace parsed_convergence_table_12


// Test the functionality of the ParsedConvergenceTable class for
// vector function + scalar function, ignore second component

DEAL_II_OUTPUT_TEST_CASE("parsed_convergence_table_06", "[convergence_tables]")
{
  ParsedConvergenceTable table({"u", "u", "p"}, {{VectorTools::H1_norm}, {}});

  ParameterHandler prm;
  table.add_parameters(prm);

  Triangulation<2> tria;
  GridGenerator::hyper_cube(tria);

  FESystem<2>   fe(FE_Q<2>(1), 3);
  DoFHandler<2> dh(tria);

  Functions::CosineFunction<2> exact(3);

  for (unsigned int i = 0; i < 5; ++i)
    {
      tria.refine_global(1);
      dh.distribute_dofs(fe);
      Vector<double> sol(dh.n_dofs());
      VectorTools::interpolate(dh, exact, sol);
      table.error_from_exact(dh, sol, exact);
    }
  table.output_table(deallog.get_file_stream());
}
