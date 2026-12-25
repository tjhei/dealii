// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2009 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/index_set.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <stdlib.h>

#include "../catch_output.h"

// test IndexSet::is_element
DEAL_II_OUTPUT_TEST_CASE("index_set_01", "[index_set]")
{
  IndexSet index_set(20);
  index_set.add_range(2, 4);
  index_set.add_range(12, 18);
  index_set.add_index(6);
  index_set.add_index(8);
  index_set.add_index(14);
  index_set.add_index(16);

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_02", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);
  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  AssertThrow(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;

  index_set.add_index(6);
  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  AssertThrow(index_set.is_contiguous() == false, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_03", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  AssertThrow(index_set.is_contiguous() == false, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_04", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.compress();

  index_set.add_index(5);

  index_set.add_index(6);
  index_set.add_index(7);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_05", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.compress();

  index_set.add_index(5);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_06", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.compress();

  index_set.add_index(1);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_07", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(5);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::is_contiguous and compress()
DEAL_II_OUTPUT_TEST_CASE("index_set_08", "[index_set]")
{
  IndexSet index_set(10);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(5);
  index_set.add_index(2);
  index_set.add_index(7);

  deallog << (index_set.is_contiguous() ? "true" : "false") << std::endl;
  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::n_elements()
CATCH_TEST_CASE("index_set_09", "[index_set]")
{
  IndexSet index_set(20);
  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.add_index(9);

  CATCH_REQUIRE(index_set.n_elements() == 6);
}

// test indexing in IndexSet variables for a contiguous range
DEAL_II_OUTPUT_TEST_CASE("index_set_10", "[index_set]")
{
  IndexSet index_set(20);

  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(5);

  for (unsigned int i = 0; i < index_set.n_elements(); ++i)
    {
      deallog << index_set.nth_index_in_set(i) << std::endl;
      AssertThrow(index_set.index_within_set(index_set.nth_index_in_set(i)) ==
                    i,
                  ExcInternalError());
    }
  deallog << "OK" << std::endl;

  for (unsigned int i = 0; i < index_set.size(); ++i)
    if (index_set.is_element(i))
      deallog << i << ' ' << index_set.index_within_set(i) << std::endl;
}

// test IndexSet::add_indices
DEAL_II_OUTPUT_TEST_CASE("index_set_11", "[index_set]")
{
  IndexSet index_set(10);

  {
    const unsigned int array[] = {2, 3, 4};
    index_set.add_indices((const unsigned int *)array,
                          array + sizeof(array) / sizeof(array[0]));
  }
  {
    const unsigned int array[] = {7, 6};
    index_set.add_indices((const unsigned int *)array,
                          array + sizeof(array) / sizeof(array[0]));
  }

  Assert(index_set.is_contiguous() == false, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;

  {
    const unsigned int array[] = {5};
    index_set.add_indices((const unsigned int *)array,
                          array + sizeof(array) / sizeof(array[0]));
  }

  Assert(index_set.is_contiguous() == true, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;

  deallog << "OK" << std::endl;
}

// test indexing in IndexSet variables for a non-contiguous range
DEAL_II_OUTPUT_TEST_CASE("index_set_12", "[index_set]")
{
  IndexSet index_set(20);

  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(9);

  for (unsigned int i = 0; i < index_set.n_elements(); ++i)
    {
      deallog << index_set.nth_index_in_set(i) << std::endl;
      Assert(index_set.index_within_set(index_set.nth_index_in_set(i)) == i,
             ExcInternalError());
    }
  deallog << "OK" << std::endl;

  for (unsigned int i = 0; i < index_set.size(); ++i)
    if (index_set.is_element(i))
      deallog << i << ' ' << index_set.index_within_set(i) << std::endl;
}

// test IndexSet::operator &
DEAL_II_OUTPUT_TEST_CASE("index_set_13", "[index_set]")
{
  IndexSet is1(20);
  IndexSet is2(20);

  is1.add_index(2);
  is1.add_index(3);
  is1.add_index(4);
  is1.add_index(6);
  is1.add_index(7);

  is2.add_range(4, 9);

  IndexSet is3 = is1 & is2;

  for (unsigned int i = 0; i < is3.size(); ++i)
    {
      deallog << i << ' ' << (is3.is_element(i) ? "true" : "false")
              << std::endl;

      AssertThrow((is1.is_element(i) && is2.is_element(i)) == is3.is_element(i),
                  ExcInternalError());
    }

  // some sanity tests
  AssertThrow((is1 & is2) == (is2 & is1), ExcInternalError());
  AssertThrow((is1 & is3) == (is2 & is3), ExcInternalError());
  AssertThrow((is1 & is3) == is3, ExcInternalError());
  AssertThrow((is3 & is1) == is3, ExcInternalError());
  AssertThrow((is3 & is3) == is3, ExcInternalError());

  deallog << "OK" << std::endl;
}

// test IndexSet::operator &
DEAL_II_OUTPUT_TEST_CASE("index_set_14", "[index_set]")
{
  IndexSet is1(100);
  IndexSet is2(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    {
      is1.add_index(Testing::rand() % is1.size());
      is2.add_index(Testing::rand() % is2.size());
    }

  IndexSet is3 = is1 & is2;

  deallog << "Set sizes: " << is1.n_elements() << ' ' << is2.n_elements() << ' '
          << is3.n_elements() << std::endl;

  for (unsigned int i = 0; i < is3.size(); ++i)
    {
      deallog << i << ' ' << (is3.is_element(i) ? "true" : "false")
              << std::endl;

      AssertThrow((is1.is_element(i) && is2.is_element(i)) == is3.is_element(i),
                  ExcInternalError());
    }

  // some sanity tests
  AssertThrow((is1 & is2) == (is2 & is1), ExcInternalError());
  AssertThrow((is1 & is3) == (is2 & is3), ExcInternalError());
  AssertThrow((is1 & is3) == is3, ExcInternalError());
  AssertThrow((is3 & is1) == is3, ExcInternalError());
  AssertThrow((is3 & is3) == is3, ExcInternalError());

  deallog << "OK" << std::endl;
}

// test IndexSet::subtract_set
DEAL_II_OUTPUT_TEST_CASE("index_set_15", "[index_set]")
{
  IndexSet is1(100);
  IndexSet is2(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    {
      is1.add_index(Testing::rand() % is1.size());
      is2.add_index(Testing::rand() % is2.size());
    }

  IndexSet is3 = is1;
  is3.subtract_set(is2);

  deallog << "Set sizes: " << is1.n_elements() << ' ' << is2.n_elements() << ' '
          << is3.n_elements() << std::endl;

  is1.print(deallog);
  is2.print(deallog);
  is3.print(deallog);

  for (unsigned int i = 0; i < is3.size(); ++i)
    {
      AssertThrow((is1.is_element(i) && !is2.is_element(i)) ==
                    is3.is_element(i),
                  ExcInternalError());
    }

  IndexSet empty(100);
  is3 = is1;
  is3.subtract_set(empty);

  AssertThrow(is3 == is1, ExcInternalError());

  is3.subtract_set(is1);
  AssertThrow(is3 == empty, ExcInternalError());

  deallog << "OK" << std::endl;
}

// test IndexSet::subtract_set further
DEAL_II_OUTPUT_TEST_CASE("index_set_16", "[index_set]")
{
  IndexSet is1(100);
  IndexSet is2(100);

  is1.add_range(0, 10);
  is1.add_range(20, 100);

  is2.add_range(0, 50);
  //  is2.add_range(10,15);

  IndexSet is3 = is1;
  is3.subtract_set(is2);

  is1.print(deallog);
  is2.print(deallog);
  is3.print(deallog);

  for (unsigned int i = 0; i < is3.size(); ++i)
    {
      AssertThrow((is1.is_element(i) && !is2.is_element(i)) ==
                    is3.is_element(i),
                  ExcInternalError());
    }

  deallog << is3.index_within_set(51) << std::endl;
  AssertThrow(is3.index_within_set(51) == 1, ExcInternalError());

  deallog << "OK" << std::endl;
}

// test IndexSet::n_intervals
DEAL_II_OUTPUT_TEST_CASE("index_set_17", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    {
      is1.add_index(Testing::rand() % is1.size());
    }

  is1.compress();

  deallog << "Number of intervals: " << is1.n_intervals() << std::endl;

  is1.print(deallog);

  deallog << "OK" << std::endl;
}

// test IndexSet::get_view
DEAL_II_OUTPUT_TEST_CASE("index_set_18", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    is1.add_index(Testing::rand() % is1.size());

  is1.compress();

  IndexSet is2 = is1.get_view(20, 50);

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);
  deallog << "View of index set between 20 and 50: " << std::endl;
  is2.print(deallog);

  deallog << "OK" << std::endl;
}

// test IndexSet::get_index_vector()
DEAL_II_OUTPUT_TEST_CASE("index_set_19", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    is1.add_index(Testing::rand() % is1.size());

  const std::vector<types::global_dof_index> indices = is1.get_index_vector();

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);

  deallog << "List of indices: " << std::endl;
  for (unsigned int i = 0; i < indices.size(); ++i)
    deallog << indices[i] << ' ';
  deallog << std::endl;

  for (unsigned int i = 0; i < indices.size(); ++i)
    Assert(is1.index_within_set(indices[i]) == i, ExcInternalError());

  deallog << "OK" << std::endl;
}

namespace index_set_20
{
  // test IndexSet::add_indices(IndexSet)

  void
  testor(IndexSet &a, IndexSet &other, bool verbose = true)
  {
    IndexSet merged(a);

    merged.add_indices(other);

    if (verbose)
      {
        deallog << "Original index set: " << std::endl;
        a.print(deallog);
        deallog << "other index set: " << std::endl;
        other.print(deallog);
        deallog << "merged index set: " << std::endl;
        merged.print(deallog);
      }

    for (unsigned int i = 0; i < merged.size(); ++i)
      {
        Assert(merged.is_element(i) == (a.is_element(i) || other.is_element(i)),
               ExcInternalError());
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_20", "[index_set]")
  {
    const int size = 10;

    IndexSet empty(size);
    IndexSet id(size);

    id.add_index(3);
    id.add_index(4);
    id.add_index(7);

    deallog << "* add empty: " << std::endl;
    testor(id, empty);

    deallog << "* add self: " << std::endl;
    testor(id, id);

    deallog << "* add id2: " << std::endl;
    IndexSet id2(size);
    id2.add_index(0);
    id2.add_index(2);
    id2.add_index(3);
    testor(id, id2);

    deallog << "* random tests... " << std::endl;
    for (unsigned int i = 0; i < 10; ++i)
      {
        const int size = 100;
        IndexSet  a(size);
        IndexSet  b(size);
        for (unsigned int i = 0; i < 9 * a.size() / 10; ++i)
          {
            a.add_index(Testing::rand() % a.size());
            b.add_index(Testing::rand() % a.size());
          }
        testor(a, b, false);
      }
  }
} // namespace index_set_20

namespace index_set_20_offset
{
  // test IndexSet::add_indices(IndexSet)

  void
  testor(IndexSet &a, IndexSet &other, unsigned int offset, bool verbose)
  {
    IndexSet merged(a);

    merged.add_indices(other, offset);

    if (verbose)
      {
        deallog << "Original index set: " << std::endl;
        a.print(deallog);
        deallog << "other index set: " << std::endl;
        other.print(deallog);
        deallog << "merged index set: " << std::endl;
        merged.print(deallog);
      }

    for (unsigned int i = 0; i < merged.size(); ++i)
      {
        Assert(merged.is_element(i) ==
                 (a.is_element(i) ||
                  (i >= offset && other.is_element(i - offset))),
               ExcInternalError());
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_20_offset", "[index_set]")
  {
    const int size = 10;

    IndexSet empty(size);
    IndexSet id(size);

    id.add_index(3);
    id.add_index(4);
    id.add_index(7);

    deallog << "* add empty: " << std::endl;
    testor(id, empty, 2, true);

    deallog << "* add self: " << std::endl;
    testor(id, id, 2, true);

    deallog << "* add id2: " << std::endl;
    IndexSet id2(size);
    id2.add_index(0);
    id2.add_index(2);
    id2.add_index(3);
    testor(id, id2, 3, true);
  }
} // namespace index_set_20_offset

// test IndexSet::clear
DEAL_II_OUTPUT_TEST_CASE("index_set_21", "[index_set]")
{
  IndexSet index_set(20);
  index_set.add_range(2, 4);
  index_set.add_range(12, 18);
  index_set.add_index(6);
  index_set.add_index(8);
  index_set.add_index(14);
  index_set.add_index(16);

  // clear the IndexSet and then set elements
  // again
  index_set.clear();

  index_set.add_range(2, 4);
  index_set.add_range(12, 18);
  index_set.add_index(6);
  index_set.add_index(8);
  index_set.add_index(14);
  index_set.add_index(16);

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// test IndexSet::fill_binary_vector
DEAL_II_OUTPUT_TEST_CASE("index_set_22", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    is1.add_index(Testing::rand() % is1.size());

  std::vector<bool> zeros_and_ones(is1.size());
  is1.fill_binary_vector(zeros_and_ones);

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);

  for (unsigned int i = 0; i < is1.size(); ++i)
    Assert(is1.is_element(i) == zeros_and_ones[i], ExcInternalError());

  deallog << "OK" << std::endl;
}

// we managed to get a function as simple as IndexSet::operator== wrong -- who
// knew?
CATCH_TEST_CASE("index_set_23", "[index_set]")
{
  IndexSet is1(100), is2(100);

  is1.add_range(0, 10);
  is2.add_range(0, 20);

  CATCH_REQUIRE((is1 == is2) == false);
  CATCH_REQUIRE((is1 != is2) == true);
}

// Check that the move constructor for `IndexSet` works properly
DEAL_II_OUTPUT_TEST_CASE("index_set_24", "[index_set]")
{
  IndexSet is1(100);
  is1.add_range(0, 10);
  is1.add_range(30, 40);

  deallog << is1.size() << ", " << is1.n_elements() << std::endl;

  // Test that move construction works correctly and that the moved object is
  // restored to the default state
  IndexSet is2 = std::move(is1);

  deallog << is2.size() << ", " << is2.n_elements() << std::endl;
  deallog << is1.size() << ", " << is1.n_elements() << std::endl;

  // Test that re-initializing the moved variable works
  is1.set_size(200);
  is1.add_range(90, 110);
  is1.add_range(130, 140);
  is1.add_range(145, 150);

  deallog << is1.size() << ", " << is1.n_elements() << std::endl;

  // Test that move assignment works correctly and that the moved object is
  // restored to the default state
  is2 = std::move(is1);
  deallog << is2.size() << ", " << is2.n_elements() << std::endl;
  deallog << is1.size() << ", " << is1.n_elements() << std::endl;
}

// Check that pop_back() for `IndexSet` works properly
CATCH_TEST_CASE("index_set_27", "[index_set]")
{
  const unsigned int size = 100;

  IndexSet locally_owned(size);
  locally_owned.add_range(0, size);

  CATCH_REQUIRE(locally_owned.nth_index_in_set(5) == 5);
}

// test IndexSet::index_within_set () for global indices which are not
// part of a contiguous index set.
// This test has exactly the same output as index_set_10
DEAL_II_OUTPUT_TEST_CASE("index_set_28", "[index_set]")
{
  IndexSet index_set(20);

  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(5);

  for (IndexSet::size_type i = 0; i < index_set.n_elements(); ++i)
    {
      deallog << index_set.nth_index_in_set(i) << std::endl;

      AssertThrow(index_set.index_within_set(index_set.nth_index_in_set(i) ==
                                             i),
                  ExcInternalError());
    }
  deallog << "OK" << std::endl;

  for (IndexSet::size_type i = 0; i < index_set.size(); ++i)
    {
      const IndexSet::size_type i_out  = index_set.index_within_set(i);
      const bool                within = (i_out != numbers::invalid_dof_index);
      AssertThrow(within == index_set.is_element(i), ExcInternalError());

      if (within)
        deallog << i << ' ' << i_out << std::endl;
    }
}

// test IndexSet::index_within_set () for global indices which are not
// part of a non-contiguous index set.
// This test has exactly the same output as index_set_12
DEAL_II_OUTPUT_TEST_CASE("index_set_29", "[index_set]")
{
  IndexSet index_set(20);

  index_set.add_index(2);
  index_set.add_index(3);
  index_set.add_index(4);

  index_set.add_index(6);
  index_set.add_index(7);

  index_set.compress();

  index_set.add_index(9);

  for (IndexSet::size_type i = 0; i < index_set.n_elements(); ++i)
    {
      deallog << index_set.nth_index_in_set(i) << std::endl;

      AssertThrow(index_set.index_within_set(index_set.nth_index_in_set(i) ==
                                             i),
                  ExcInternalError());
    }
  deallog << "OK" << std::endl;

  for (IndexSet::size_type i = 0; i < index_set.size(); ++i)
    {
      const IndexSet::size_type i_out  = index_set.index_within_set(i);
      const bool                within = (i_out != numbers::invalid_dof_index);
      AssertThrow(within == index_set.is_element(i), ExcInternalError());

      if (within)
        deallog << i << ' ' << i_out << std::endl;
    }
}

// test IndexSet::index_within_set () for an empty index set
CATCH_TEST_CASE("index_set_30", "[index_set]")
{
  IndexSet index_set(20);

  index_set.compress();

  CATCH_REQUIRE(index_set.index_within_set(2) == numbers::invalid_dof_index);
}

namespace index_set_31
{
  // test IndexSet::split_by_block ()

  template <int dim>
  void
  test()
  {
    Triangulation<dim> triangulation;
    GridGenerator::hyper_cube(triangulation);
    triangulation.refine_global(1);

    FESystem<dim>   fe(FE_Q<dim>(2), dim, FE_Q<dim>(1), 1);
    DoFHandler<dim> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);

    std::vector<unsigned int> block_component(dim + 1, 0);
    block_component[dim] = 1;
    DoFRenumbering::component_wise(dof_handler, block_component);

    const std::vector<types::global_dof_index> dofs_per_block =
      DoFTools::count_dofs_per_fe_block(dof_handler, block_component);

    const std::vector<IndexSet> partition =
      dof_handler.locally_owned_dofs().split_by_block(dofs_per_block);
    for (unsigned int i = 0; i < 2; ++i)
      {
        partition[i].print(deallog);
      }

    deallog << "OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_31", "[index_set]")
  {
    test<2>();
    test<3>();
  }
} // namespace index_set_31

// Test how IndexSet::add_indices deals with duplicate indices to be added
DEAL_II_OUTPUT_TEST_CASE("index_set_32", "[index_set]")
{
  IndexSet index_set(10);

  {
    const unsigned int array[] = {2, 2, 2, 3, 4, 6, 8, 8};
    index_set.add_indices((const unsigned int *)array,
                          array + sizeof(array) / sizeof(array[0]));
  }

  Assert(index_set.is_contiguous() == false, ExcInternalError());

  for (unsigned int i = 0; i < index_set.size(); ++i)
    deallog << i << ' ' << (index_set.is_element(i) ? "true" : "false")
            << std::endl;
}

// Test that IndexSet::add_index runs in linear complexity when adding the
// same indices many times
CATCH_TEST_CASE("index_set_33", "[index_set]")
{
  IndexSet set(20);

  // Choose a large number of entries, which would time-out for quadratic
  // complexity
  for (unsigned int t = 0; t < 200000; ++t)
    for (unsigned int i = 4; i < 15; ++i)
      set.add_index(i);

  set.compress();
  CATCH_REQUIRE(set.n_elements() == 11);
}

// test IndexSet::is_subset_of()
CATCH_TEST_CASE("index_set_34", "[index_set]")
{
  // Create an index set that has about 30% of its possible indices:
  const unsigned int N = 1000;
  IndexSet           index_set(N);
  for (unsigned int i = 0; i < N / 3; ++i)
    index_set.add_index(random_value<unsigned int>(0, N - 1));
  index_set.compress();

  // Test that the set is a subset of itself:
  CATCH_REQUIRE(index_set.is_subset_of(index_set));

  // Now take out one value after the other in some random order, and
  // make sure that the result is a subset of the original set (and
  // that the original one is *not* a subset (because it must be a
  // superset):
  const IndexSet original = index_set;
  while (index_set.is_empty() == false)
    {
      IndexSet to_remove(N);
      to_remove.add_index(index_set.nth_index_in_set(
        random_value<unsigned int>(0, index_set.n_elements() - 1)));
      to_remove.compress();

      index_set.subtract_set(to_remove);

      CATCH_REQUIRE(index_set.is_subset_of(original) == true);
      CATCH_REQUIRE(original.is_subset_of(index_set) == false);
    }
}

// Ensure that we can compare IndexSet objects against the empty
// object. (Comparisons between IndexSet objects of different sizes
// are otherwise not allowed.)
CATCH_TEST_CASE("index_set_35", "[index_set]")
{
  IndexSet is1(100);
  IndexSet is2;

  CATCH_REQUIRE((is1 == is2) == false);
  CATCH_REQUIRE((is2 != is1) == true);
  CATCH_REQUIRE((is1 == is2) == false);
  CATCH_REQUIRE((is2 != is1) == true);
}

// test IndexSet::get_view(IndexSet) with a mask that is identical to
// the one used in the _18 test just that it is given as an IndexSet
// rather than a single range.
DEAL_II_OUTPUT_TEST_CASE("index_set_36", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    is1.add_index(Testing::rand() % is1.size());

  is1.compress();

  IndexSet mask(100);
  mask.add_range(20, 50);

  const IndexSet is2 = is1.get_view(mask);
  Assert(is2.size() == mask.n_elements(), ExcInternalError());

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);
  deallog << "View of index set between 20 and 50: " << std::endl;
  is2.print(deallog);

  deallog << "OK" << std::endl;
}

// test IndexSet::get_view(IndexSet) with a mask that is not just a
// single range.
DEAL_II_OUTPUT_TEST_CASE("index_set_37", "[index_set]")
{
  IndexSet is1(100);

  // randomly add 90 elements to each
  // set, some of which may be
  // repetitions of previous ones
  for (unsigned int i = 0; i < 9 * is1.size() / 10; ++i)
    is1.add_index(Testing::rand() % is1.size());

  IndexSet mask(100);
  mask.add_range(20, 40);
  mask.add_range(60, 80);
  mask.compress();

  const IndexSet is2 = is1.get_view(mask);
  Assert(is2.size() == mask.n_elements(), ExcInternalError());

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);
  deallog << "Mask: " << std::endl;
  mask.print(deallog);
  deallog << "View of index set between 20-40 and 60-80: " << std::endl;
  is2.print(deallog);

  deallog << "OK" << std::endl;
}

// Test IndexSet::get_view(IndexSet) with a mask that is not just a
// single range.
//
// This test is for the specific example given in the documentation of
// the function we test.
DEAL_II_OUTPUT_TEST_CASE("index_set_38", "[index_set]")
{
  IndexSet is1(100);
  is1.add_range(20, 40);
  is1.compress();

  IndexSet mask(100);
  for (unsigned int i = 0; i < is1.size(); ++i)
    if (i % 2 == 1)
      mask.add_index(i);
  mask.compress();

  const IndexSet is2 = is1.get_view(mask);
  Assert(is2.size() == mask.n_elements(), ExcInternalError());

  deallog << "Original index set: " << std::endl;
  is1.print(deallog);
  deallog << "Mask: " << std::endl;
  mask.print(deallog);
  deallog << "View of index set among the odd numbers: " << std::endl;
  is2.print(deallog);

  deallog << "OK" << std::endl;
}

// test IndexSet::contiguous_tensor_product()
DEAL_II_OUTPUT_TEST_CASE("index_set_contiguous_tensor_product_01",
                         "[index_set]")
{
  IndexSet set(10);
  set.add_index(2);
  set.add_range(4, 7);

  set.print(deallog);

  const auto tensor2 = set.tensor_product(complete_index_set(2));
  deallog << "Size: " << tensor2.size() << ": ";
  tensor2.print(deallog);

  const auto tensor3 = set.tensor_product(complete_index_set(3));
  deallog << "Size: " << tensor3.size() << ": ";
  tensor3.print(deallog);

  IndexSet other(5);
  other.add_range(0, 3);
  const auto tensor4 = set.tensor_product(other);
  deallog << "Size: " << tensor4.size() << ": ";
  tensor4.print(deallog);
}

// Test the invariant that IndexSet::is_empty() is the same as
// IndexSet::n_elements()==0.
CATCH_TEST_CASE("index_set_empty", "[index_set]")
{
  IndexSet index_set(20);

  CATCH_REQUIRE(index_set.is_empty() == (index_set.n_elements() == 0));

  index_set.add_range(2, 4);
  CATCH_REQUIRE(index_set.is_empty() == (index_set.n_elements() == 0));

  index_set.add_index(6);
  CATCH_REQUIRE(index_set.is_empty() == (index_set.n_elements() == 0));

  index_set.clear();

  CATCH_REQUIRE(index_set.is_empty() == (index_set.n_elements() == 0));
}

namespace index_set_iterate_01
{
  // test IndexSet iterators

  void
  test(IndexSet &index_set)
  {
    index_set.print(deallog);

    Assert((int)index_set.n_intervals() ==
             index_set.end_intervals() - index_set.begin_intervals(),
           ExcInternalError());

    IndexSet::IntervalIterator endit = index_set.end_intervals();
    Assert(!endit->is_valid(), ExcInternalError());

    // print intervals
    for (IndexSet::IntervalIterator it = index_set.begin_intervals();
         it != endit;
         ++it)
      {
        if (it->n_elements() == 1)
          deallog << *(it->begin()) << ' ';
        else
          deallog << '[' << *(it->begin()) << ',' << it->last() << "] ";
      }
    deallog << std::endl;

    // print entries
    {
      for (IndexSet::ElementIterator it = index_set.begin();
           it != index_set.end();
           ++it)
        deallog << *it << ' ';
      deallog << std::endl;
    }

    // check comparison, distance, and n_elements:
    unsigned int c = 0;
    for (IndexSet::IntervalIterator it = index_set.begin_intervals();
         it != endit;
         ++it, ++c)
      {
        IndexSet::IntervalIterator it2 = it;
        Assert(it == it2, ExcInternalError());
        Assert(it - it2 == 0, ExcInternalError());
        Assert(endit != it, ExcInternalError());
        Assert(it != endit, ExcInternalError());

        IndexSet::IntervalIterator it3 = it2++;
        Assert(it == it3, ExcInternalError());
        Assert(it2 - it3 == 1, ExcInternalError());
        Assert(it3 < it2, ExcInternalError());
        Assert(++it3 == it2, ExcInternalError());

        Assert(it->is_valid(), ExcInternalError());

        Assert(it < endit, ExcInternalError());
        Assert(!(it < it), ExcInternalError());

        Assert((it - index_set.begin_intervals()) == (int)c,
               ExcInternalError());
        Assert((index_set.begin_intervals() - it) == -(int)c,
               ExcInternalError());

        deallog << c << ": n_el: " << it->n_elements() << std::endl;
      }

    // ElementIterator checks
    {
      IndexSet::ElementIterator it = index_set.begin();

      unsigned int c = 0;
      for (; it != index_set.end(); ++it, ++c)
        {
          Assert(it < index_set.end(), ExcInternalError());

          IndexSet::ElementIterator it2 = it;
          Assert(it == it2, ExcInternalError());
          Assert(!(it < it2), ExcInternalError());
          IndexSet::ElementIterator it3 = it2++;
          Assert(it == it3, ExcInternalError());
          Assert(it < it2, ExcInternalError());
          Assert(it != it2, ExcInternalError());

          Assert((it - index_set.begin()) == c, ExcInternalError());
          Assert((index_set.begin() - it) == -(int)c, ExcInternalError());
        }
    }

    // pre vs post increment
    {
      IndexSet::ElementIterator it  = index_set.begin();
      IndexSet::ElementIterator it2 = index_set.begin();

      for (; it != index_set.end(); ++it, it2++)
        Assert(it == it2, ExcInternalError());
    }

    // pre vs post increment, part 2
    {
      IndexSet::IntervalIterator it  = index_set.begin_intervals();
      IndexSet::IntervalIterator it2 = index_set.begin_intervals();

      for (; it != index_set.end_intervals(); ++it, it2++)
        Assert(it == it2, ExcInternalError());
    }

    // Assignment
    {
      IndexSet::IntervalIterator it = index_set.begin_intervals();
      Assert(it->is_valid() || index_set.n_elements() == 0, ExcInternalError());
      it = index_set.end_intervals();
      Assert(!it->is_valid(), ExcInternalError());
    }

    // Construct empty iterator
    {
      IndexSet::IntervalIterator it;
      Assert(!it->is_valid(), ExcInternalError());
      it = index_set.begin_intervals();
      Assert(it->is_valid() || index_set.n_elements() == 0, ExcInternalError());
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_iterate_01", "[index_set]")
  {
    IndexSet index_set(20);
    index_set.add_range(2, 4);
    index_set.add_range(12, 18);
    index_set.add_index(6);
    index_set.add_index(8);
    index_set.add_index(9);
    index_set.add_index(16);

    test(index_set);

    IndexSet empty(42);
    test(empty);
  }
} // namespace index_set_iterate_01

namespace index_set_iterate_02
{
  // test IndexSet::at()

  void
  test(IndexSet &index_set, unsigned int n)
  {
    deallog << "n=" << n;

    IndexSet::ElementIterator it = index_set.at(n);

    deallog << " end?" << (it == index_set.end());
    if (it != index_set.end())
      {
        deallog << " value=" << *it;
      }

    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_iterate_02", "[index_set]")
  {
    IndexSet index_set(20);
    index_set.add_range(2, 5);
    index_set.add_index(9);

    index_set.print(deallog);

    test(index_set, 0);
    test(index_set, 2);
    test(index_set, 3);
    test(index_set, 4);
    test(index_set, 7);
    test(index_set, 9);
    test(index_set, 15);

    IndexSet empty(42);
    empty.print(deallog);
    test(empty, 6);
  }
} // namespace index_set_iterate_02

// test IndexSet::read() and write()
CATCH_TEST_CASE("index_set_readwrite_01", "[index_set]")
{
  IndexSet is1(100);

  is1.add_range(0, 10);
  is1.add_range(20, 100);

  std::ofstream out("a.idxset");
  is1.write(out);
  IndexSet      is2;
  std::ifstream in("a.idxset");
  is2.read(in);

  CATCH_REQUIRE(is1 == is2);

  IndexSet is3(11);
  is3.add_range(3, 5);
  std::ifstream in2("a.idxset");
  is3.read(in2);

  CATCH_REQUIRE(is1 == is3);

  std::remove("a.idxset");
}

// test IndexSet::block_read() and block_write()
CATCH_TEST_CASE("index_set_readwrite_02", "[index_set]")
{
  IndexSet is1(100);

  is1.add_range(0, 10);
  is1.add_range(20, 100);

  {
    std::ofstream out("a.idxset");
    is1.block_write(out);
  }

  IndexSet      is2;
  std::ifstream in("a.idxset");
  is2.block_read(in);

  CATCH_REQUIRE(is1 == is2);

  IndexSet is3(11);
  is3.add_range(3, 5);
  std::ifstream in2("a.idxset");
  is3.block_read(in2);

  CATCH_REQUIRE(is1 == is3);

  std::remove("a.idxset");
}

// document a bug in IndexSet::block_read() and block_write(),
// because largest_range was not serialized/reset.
DEAL_II_OUTPUT_TEST_CASE("index_set_readwrite_03", "[index_set]")
{
  IndexSet is1(250);
  is1.add_range(125, 200);
  is1.add_range(0, 75);

  {
    std::ofstream out("a.idxset");
    is1.block_write(out);
  }

  IndexSet      is2;
  std::ifstream in("a.idxset");
  is2.block_read(in);

  Assert(is1 == is2, ExcInternalError());

  deallog << is1.is_element(4) << ' ' << is2.is_element(4) << std::endl;

  deallog << "OK" << std::endl;

  std::remove("a.idxset");
}

#ifdef DEAL_II_WITH_64BIT_INDICES
namespace index_set_64bit_01
{
  void
  print(const IndexSet &s)
  {
    deallog << "IndexSet: size " << s.size() << "\n"
            << "n_elements " << s.n_elements() << "\n"
            << "n_intervals " << s.n_intervals() << "\n"
            << "largest_range_starting_index "
            << s.largest_range_starting_index() << "\n"
            << "is_element(1) " << s.is_element(1) << "\n";

    deallog << "contents:" << std::endl;
    s.print(deallog.get_file_stream());
  }

  DEAL_II_OUTPUT_TEST_CASE("index_set_64bit_01", "[index_set]")
  {
    const unsigned long long base   = 10000000000ull; // 10 billion
    const unsigned long long N      = 5 * base;
    const unsigned long long large  = 2 * base;
    const unsigned long long large2 = 3 * base;
    const unsigned long long large3 = 4 * base;

    {
      deallog << "* complete:" << std::endl;
      IndexSet s = complete_index_set(N);
      Assert(s.size() == N, ExcInternalError());
      Assert(s.n_elements() == N, ExcInternalError());
      print(s);

      IndexSet::size_type x = s.index_within_set(large2);
      deallog << "global: " << large2 << " index_within_set: " << x
              << std::endl;
      IndexSet::size_type y = s.nth_index_in_set(large2);
      deallog << "local: " << large2 << " nth_index_in_set: " << y << std::endl;
    }
    {
      deallog << "* interval far in:" << std::endl;
      IndexSet s(N);
      s.add_range(large, large2);
      Assert(s.size() == N, ExcInternalError());
      print(s);

      IndexSet::size_type x = s.index_within_set(large + 1);
      deallog << "global: " << large + 1 << " index_within_set: " << x
              << std::endl;
      IndexSet::size_type y = s.nth_index_in_set(3);
      deallog << "local: " << 3 << " nth_index_in_set: " << y << std::endl;
    }
    {
      deallog << "get view:" << std::endl;
      IndexSet s(N);
      s.add_range(large, large2);
      s = s.get_view(large - 1, large2 - 1);
      print(s);
    }
    {
      deallog << "* complete minus interval:" << std::endl;
      IndexSet s = complete_index_set(N);
      IndexSet other(N);
      other.add_range(large, large2);
      s.subtract_set(other);

      Assert(s.size() == N, ExcInternalError());
      print(s);

      IndexSet::size_type x = s.index_within_set(large2 + 1);
      deallog << "global: " << large2 + 1 << " index_within_set: " << x
              << std::endl;
      IndexSet::size_type y = s.nth_index_in_set(x);
      deallog << "local: " << x << " nth_index_in_set: " << y << std::endl;
    }

    {
      deallog << "* add_indices far in:" << std::endl;
      IndexSet s(N);
      IndexSet other(10);
      other.add_index(1);
      other.add_range(4, 7);
      s.add_indices(other, large);
      Assert(s.size() == N, ExcInternalError());
      print(s);
    }

    {
      deallog << "* two large ranges:" << std::endl;
      IndexSet s(N);
      s.add_range(1, large / 2);
      s.add_range(large, large3);
      print(s);

      IndexSet::size_type x = s.index_within_set(large2);
      deallog << "global: " << large2 << " index_within_set: " << x
              << std::endl;
      IndexSet::size_type y = s.nth_index_in_set(x);
      deallog << "local: " << x << " nth_index_in_set: " << y << std::endl;
    }
  }
} // namespace index_set_64bit_01
#endif
