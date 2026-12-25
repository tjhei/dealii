// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2013 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/graph_coloring.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/hp/fe_values.h>

#include <deal.II/lac/vector.h>

#include <set>
#include <vector>

#include "../catch_output.h"

namespace graph_coloring_01
{
  // Check that graph coloring works on uniform mesh with a uniform polynomial
  // order.

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(2);
    FE_Q<dim>       fe(2);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    // Create the coloring
    typename DoFHandler<dim>::active_cell_iterator cell(
      dof_handler.begin_active());
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring(GraphColoring::make_graph_coloring(
        cell,
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>)));

    // Output the coloring
    for (unsigned int color = 0; color < coloring.size(); ++color)
      {
        deallog << "Color: " << color << std::endl;
        for (unsigned int i = 0; i < coloring[color].size(); ++i)
          for (unsigned int j = 0; j < dim; ++j)
            deallog << coloring[color][i]->center()[j] << ' ';
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("graph_coloring_01", "[graph_coloring]")
  {
    deallog << std::setprecision(4);
    deallog << std::fixed;

    check<2>();
  }
} // namespace graph_coloring_01

namespace graph_coloring_02
{
  // Check that graph coloring works on adapted mesh with a uniform polynomial
  // order.

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(2);
    FE_Q<dim>       fe(2);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    // Create an adapted mesh
    typename DoFHandler<dim>::active_cell_iterator cell =
      dof_handler.begin_active();
    for (; cell < dof_handler.end(); ++cell)
      {
        if ((cell->center()[0] == 0.625) && (cell->center()[1] == 0.625))
          cell->set_refine_flag();
      }
    triangulation.execute_coarsening_and_refinement();
    dof_handler.distribute_dofs(fe);

    // Create the coloring
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring(GraphColoring::make_graph_coloring(
        dof_handler.begin_active(),
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>)));

    // Output the coloring
    for (unsigned int color = 0; color < coloring.size(); ++color)
      {
        deallog << "Color: " << color << std::endl;
        for (unsigned int i = 0; i < coloring[color].size(); ++i)
          for (unsigned int j = 0; j < dim; ++j)
            deallog << coloring[color][i]->center()[j] << ' ';
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("graph_coloring_02", "[graph_coloring]")
  {
    deallog << std::setprecision(4);
    deallog << std::fixed;

    check<2>();
  }
} // namespace graph_coloring_02

namespace graph_coloring_02a
{
  // Like _02, but verify that the elements in each partition really do
  // not conflict

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(2);
    FE_Q<dim>       fe(2);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    // Create an adapted mesh
    typename DoFHandler<dim>::active_cell_iterator cell =
      dof_handler.begin_active();
    for (; cell < dof_handler.end(); ++cell)
      {
        if ((cell->center()[0] == 0.625) &&
            ((dim < 2) || (cell->center()[1] == 0.625)) &&
            ((dim < 3) || (cell->center()[2] == 0.625)))
          cell->set_refine_flag();
      }
    triangulation.execute_coarsening_and_refinement();
    dof_handler.distribute_dofs(fe);

    // Create the coloring
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring(GraphColoring::make_graph_coloring(
        dof_handler.begin_active(),
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>)));

    // verify that within each color, there is no conflict
    for (unsigned int color = 0; color < coloring.size(); ++color)
      for (unsigned int i = 0; i < coloring[color].size(); ++i)
        {
          std::vector<types::global_dof_index> conflicts_i =
            get_conflict_indices_cfem<dim>(coloring[color][i]);
          std::sort(conflicts_i.begin(), conflicts_i.end());

          for (unsigned int j = i + 1; j < coloring[color].size(); ++j)
            {
              std::vector<types::global_dof_index> conflicts_j =
                get_conflict_indices_cfem<dim>(coloring[color][j]);
              std::sort(conflicts_j.begin(), conflicts_j.end());

              // compute intersection of index sets
              std::vector<types::global_dof_index> intersection(
                std::max(conflicts_i.size(), conflicts_j.size()));
              std::vector<types::global_dof_index>::iterator p =
                std::set_intersection(conflicts_i.begin(),
                                      conflicts_i.end(),
                                      conflicts_j.begin(),
                                      conflicts_j.end(),
                                      intersection.begin());
              // verify that there is no intersection
              CATCH_REQUIRE(p == intersection.begin());
            }
        }
  }

  CATCH_TEST_CASE("graph_coloring_02a", "[graph_coloring]")
  {
    check<1>();
    check<2>();
    check<3>();
  }
} // namespace graph_coloring_02a

namespace graph_coloring_03
{
  // Check that graph coloring works on hp-mesh.

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(2);
    hp::FECollection<dim> fe_collection;
    for (unsigned int degree = 1; degree < 4; ++degree)
      fe_collection.push_back(FE_Q<dim>(degree));
    DoFHandler<dim>                                dof_handler(triangulation);
    typename DoFHandler<dim>::active_cell_iterator cell =
      dof_handler.begin_active();
    for (unsigned int degree = 1; cell != dof_handler.end(); ++cell, ++degree)
      cell->set_active_fe_index(degree % 3);
    dof_handler.distribute_dofs(fe_collection);

    // Create an adapted mesh
    for (cell = dof_handler.begin_active(); cell < dof_handler.end(); ++cell)
      if ((cell->center()[0] == 0.625) && (cell->center()[1] == 0.625))
        cell->set_refine_flag();

    triangulation.execute_coarsening_and_refinement();
    dof_handler.distribute_dofs(fe_collection);

    // Create the coloring
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring(GraphColoring::make_graph_coloring(
        dof_handler.begin_active(),
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>)));

    // Output the coloring
    for (unsigned int color = 0; color < coloring.size(); ++color)
      {
        deallog << "Color: " << color << std::endl;
        for (unsigned int i = 0; i < coloring[color].size(); ++i)
          for (unsigned int j = 0; j < dim; ++j)
            deallog << coloring[color][i]->center()[j] << ' ';
        deallog << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("graph_coloring_03", "[graph_coloring]")
  {
    deallog << std::setprecision(4);
    deallog << std::fixed;

    check<2>();
  }
} // namespace graph_coloring_03

namespace graph_coloring_04
{
  // Check that graph coloring colors every cells.

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices(const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    Triangulation<dim> triangulation;
    GridGenerator::hyper_shell(
      triangulation, Point<dim>(), 1, 2, (dim == 3) ? 96 : 12, true);

    triangulation.refine_global(3);

    for (unsigned int i = 0; i < 3; ++i)
      {
        Vector<float> estimated_error_per_cell(triangulation.n_active_cells());
        for (unsigned int i = 0; i < estimated_error_per_cell.size(); ++i)
          estimated_error_per_cell(i) = i;
        GridRefinement::refine_and_coarsen_fixed_fraction(
          triangulation, estimated_error_per_cell, 0.3, 0.1);
        triangulation.execute_coarsening_and_refinement();
      }

    FE_Q<dim>       fe(1);
    DoFHandler<dim> stokes_dof_handler(triangulation);
    stokes_dof_handler.distribute_dofs(fe);

    for (typename DoFHandler<dim>::active_cell_iterator cell =
           stokes_dof_handler.begin_active();
         cell != stokes_dof_handler.end();
         ++cell)
      cell->clear_user_flag();
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring = GraphColoring::make_graph_coloring(
        stokes_dof_handler.begin_active(),
        stokes_dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices<dim>));

    for (unsigned int c = 0; c < coloring.size(); ++c)
      for (unsigned int i = 0; i < coloring[c].size(); ++i)
        coloring[c][i]->set_user_flag();

    for (typename DoFHandler<dim>::active_cell_iterator cell =
           stokes_dof_handler.begin_active();
         cell != stokes_dof_handler.end();
         ++cell)
      CATCH_REQUIRE(cell->user_flag_set() == true);
  }

  CATCH_TEST_CASE("graph_coloring_04", "[graph_coloring]")
  {
    check<2>();
  }
} // namespace graph_coloring_04

namespace graph_coloring_05
{
  // Check that graph coloring works on adapted mesh with a uniform polynomial
  // order.

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(2);
    FE_Q<dim>       fe(2);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    // Create an adapted mesh
    typename DoFHandler<dim>::active_cell_iterator cell =
      dof_handler.begin_active();
    for (; cell < dof_handler.end(); ++cell)
      {
        if ((cell->center()[0] == 0.625) && (cell->center()[1] == 0.625))
          cell->set_refine_flag();
      }
    triangulation.execute_coarsening_and_refinement();
    dof_handler.distribute_dofs(fe);

    // Create the coloring
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring(GraphColoring::make_graph_coloring(
        dof_handler.begin_active(),
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>)));

    // Check that a color does not contain a conflict index twice
    for (unsigned int color = 0; color < coloring.size(); ++color)
      {
        std::set<types::global_dof_index> color_set;
        for (unsigned int i = 0; i < coloring[color].size(); ++i)
          {
            std::vector<types::global_dof_index> dofs =
              get_conflict_indices_cfem<dim>(coloring[color][i]);
            for (unsigned int j = 0; j < dofs.size(); ++j)
              {
                CATCH_REQUIRE(color_set.insert(dofs[j]).second);
              }
          }
      }
  }

  CATCH_TEST_CASE("graph_coloring_05", "[graph_coloring]")
  {
    check<2>();
  }
} // namespace graph_coloring_05

namespace graph_coloring_06
{
  // Output the sizes of colors

  template <int dim>
  std::vector<types::global_dof_index>
  get_conflict_indices_cfem(
    const typename DoFHandler<dim>::active_cell_iterator &it)
  {
    std::vector<types::global_dof_index> local_dof_indices(
      it->get_fe().dofs_per_cell);
    it->get_dof_indices(local_dof_indices);

    return local_dof_indices;
  }

  template <int dim>
  void
  check()
  {
    deallog << "dim=" << dim << std::endl;

    // Create the Triangulation and the DoFHandler
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation, -1, 1);
    triangulation.refine_global(2);
    FE_Q<dim>       fe(2);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    // Create an adapted mesh
    for (unsigned int l = 0; l < 11 - 2 * dim; ++l)
      {
        typename DoFHandler<dim>::active_cell_iterator cell =
          dof_handler.begin_active();
        for (; cell < dof_handler.end(); ++cell)
          if (cell->center().distance(Point<dim>()) < cell->diameter())
            cell->set_refine_flag();
        triangulation.execute_coarsening_and_refinement();
      }
    dof_handler.distribute_dofs(fe);

    deallog << "Total number of cells = " << triangulation.n_active_cells()
            << std::endl;

    // Create the coloring
    std::vector<std::vector<typename DoFHandler<dim>::active_cell_iterator>>
      coloring = GraphColoring::make_graph_coloring(
        dof_handler.begin_active(),
        dof_handler.end(),
        std::function<std::vector<types::global_dof_index>(
          const typename DoFHandler<dim>::active_cell_iterator &)>(
          &get_conflict_indices_cfem<dim>));

    for (unsigned int color = 0; color < coloring.size(); ++color)
      deallog << coloring[color].size() << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("graph_coloring_06", "[graph_coloring]")
  {
    deallog << std::setprecision(4);
    deallog << std::fixed;

    check<1>();
    check<2>();
    check<3>();
  }
} // namespace graph_coloring_06
