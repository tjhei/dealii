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

#include <deal.II/base/table.h>

#include <boost/core/demangle.hpp>

#include <numeric>

#include "../catch_output.h"

namespace table_06
{
  // check that Table<N,ComplicatedType> works properties (this really tests the
  // data type underlying the values field of Table and that
  // fill()/resize_fast() works properly).

  // NOTE: The number of calls to the constructor/destructor depends on the
  // actual implementation of TableBase. When that is changed, this test will
  // typically fail even if the implementation of TableBase is correct. When
  // adjusting the output, make sure to check this test with valgrind.

  // make function virtual to ensure that the function table is correctly copied
  class FunctionBase
  {
  public:
    virtual ~FunctionBase()
    {}

    virtual void
    do_test() = 0;
  };

  class Function : public FunctionBase
  {
  public:
    Function()
      : size_(2)
    {
      deallog << "Construct object" << std::endl;
    }

    Function(const Function &f)
      : size_(f.size_)
      , vec(f.vec)
    {
      deallog << "Copy construct object" << std::endl;
    }

    virtual ~Function() override
    {
      deallog << "Destruct with size " << vec.size() << std::endl;
    }

    virtual void
    do_test() override
    {
      vec.resize(size_++);
      deallog << "Resize vector to " << vec.size() << std::endl;
    }

  private:
    unsigned int              size_;
    std::vector<unsigned int> vec;
  };

  DEAL_II_OUTPUT_TEST_CASE("table_06", "[table_operations]")
  {
    dealii::Table<2, Function> table;
    table.reinit(dealii::TableIndices<2>(2, 1));
    table[1][0].do_test();
    table[0][0].do_test();
    table.reinit(dealii::TableIndices<2>(1, 1), false);
    table[0][0].do_test();
    table.reinit(dealii::TableIndices<2>(1, 1), true);
    table[0][0].do_test();
    table.reinit(0, 0);
    table.reinit(dealii::TableIndices<2>(2, 2));
    table[0][1].do_test();
  }
} // namespace table_06

namespace table_07
{
  // check that Table<N,T> works for types that can not be copy constructed

  class T
  {
  public:
    T()
    {
      deallog << "Default construct." << std::endl;
    }
    T(const T &) = delete;
    T(T &&)
    {
      deallog << "Move construct." << std::endl;
    }

    T &
    operator=(const T &) = delete;
    T &
    operator=(T &&)
    {
      deallog << "Move assign." << std::endl;
      return *this;
    }
  };

  DEAL_II_OUTPUT_TEST_CASE("table_07", "[table_operations]")
  {
    dealii::Table<2, T> table(2, 2);

    dealii::Table<2, T> table2;
    table2 = std::move(table); // should not create new objects

    table.clear();
    Assert(table.empty() == true, ExcInternalError());

    deallog << "OK" << std::endl;
  }
} // namespace table_07

DEAL_II_OUTPUT_TEST_CASE("table_move", "[table_operations]")
{
  const unsigned int     entries[] = {1, 2, 3, 4, 5, 6};
  Table<2, unsigned int> t(2, 3);
  t.fill(entries, true);

  deallog << "Sizes: " << t.size(0) << ", " << t.size(1) << std::endl;
  deallog << "Contents:" << std::endl;
  for (unsigned int i = 0; i < t.size(0); ++i)
    {
      for (unsigned int j = 0; j < t.size(1); ++j)
        deallog << t[i][j] << ' ';
      deallog << std::endl;
    }

  Table<2, unsigned int> s = std::move(t);

  deallog << "Sizes of moved-to table: " << s.size(0) << ", " << s.size(1)
          << std::endl;
  deallog << "Sizes of moved-from table: " << t.size(0) << ", " << t.size(1)
          << std::endl;

  deallog << "Contents of moved-to table:" << std::endl;
  for (unsigned int i = 0; i < s.size(0); ++i)
    {
      for (unsigned int j = 0; j < s.size(1); ++j)
        deallog << s[i][j] << ' ';
      deallog << std::endl;
    }

  const TableIndices<2> new_size(4, 2);
  s.reinit(new_size);
  const unsigned int new_entries[] = {1, 2, 3, 4, 5, 6, 7, 8};
  s.fill(new_entries, true);

  deallog << "Sizes of new table: " << s.size(0) << ", " << s.size(1)
          << std::endl;
  deallog << "Contents of new table:" << std::endl;
  for (unsigned int i = 0; i < s.size(0); ++i)
    {
      for (unsigned int j = 0; j < s.size(1); ++j)
        deallog << s[i][j] << ' ';
      deallog << std::endl;
    }

  t = std::move(s);

  deallog << "Sizes of moved-to table: " << t.size(0) << ", " << t.size(1)
          << std::endl;
  deallog << "Sizes of moved-from table: " << s.size(0) << ", " << s.size(1)
          << std::endl;

  deallog << "Contents of moved-to table:" << std::endl;
  for (unsigned int i = 0; i < t.size(0); ++i)
    {
      for (unsigned int j = 0; j < t.size(1); ++j)
        deallog << t[i][j] << ' ';
      deallog << std::endl;
    }
}

namespace transpose_table_iterators_0
{
  // Check some basic behavior of the TransposeTable iterators

  template <typename Container>
  void
  test()
  {
    Container table(3, 4);

    auto it = table.begin();
    auto t2 = it;
    deallog << std::boolalpha;
    deallog << boost::core::demangle(typeid(Container).name()) << std::endl;
    deallog << "++it == it:           " << (++table.begin() == table.begin())
            << std::endl;
    deallog << "++it != it:           " << (++table.begin() != table.begin())
            << std::endl;
    deallog << "it++ == it:           " << (table.begin()++ == table.begin())
            << std::endl;
    deallog << "it++ != it + 1:       "
            << (table.begin()++ != table.begin() + 1) << std::endl;
    deallog << "++(++it) == it + 2:   "
            << (++(++table.begin()) == table.begin() + 2) << std::endl;
    deallog << "it++ == it + 1:       "
            << (table.begin()++ == table.begin() + 1) << std::endl;
    deallog << "--(++it) == it:       "
            << (--(++table.begin()) == table.begin()) << std::endl;
    deallog << "(it--)-- == it:       " << ((table.end()--)-- == table.end())
            << std::endl;
    deallog << "end - 5 <= end:       " << ((table.end() - 5) <= table.end())
            << std::endl;
    deallog << "end <= end:           " << (table.end() <= table.end())
            << std::endl;
    deallog << "end >= end:           " << (table.end() >= table.end())
            << std::endl;
    deallog << "begin + 5 >= begin:   "
            << ((table.begin() + 5) >= table.begin()) << std::endl;
    deallog << "begin + 5 <= begin:   "
            << ((table.begin() + 5) <= table.begin()) << std::endl;
    deallog << "end - begin:          " << table.end() - table.begin()
            << std::endl;
    deallog << "begin - end:          " << table.begin() - table.end()
            << std::endl;
    deallog << "(begin + 2) - begin:  " << (table.begin() + 2) - table.begin()
            << std::endl;
    deallog << "begin + 6 < begin:    " << ((table.begin() + 6) < table.begin())
            << std::endl;
    deallog << "begin < begin + 1:    " << (table.begin() < (table.begin() + 6))
            << std::endl;
    deallog << "end - 5 < begin:      " << ((table.end() - 6) < table.begin())
            << std::endl;
    t2 = it + 5;
    deallog << "it+5 == (t2 = (it+5)):" << (it + 5 == t2) << std::endl;
    const auto it2 = table.end() - 5;
    deallog << "end - 5 position:     " << it2->row() << ", " << it2->column()
            << std::endl;
    const auto it3 = table.begin() + 5;
    deallog << "begin + 5 position:   " << it3->row() << ", " << it3->column()
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("transpose_table_iterators_0", "[table_operations]")
  {
    // Test an empty table
    {
      TransposeTable<double> transpose_table;
      Assert(transpose_table.begin() == transpose_table.end(),
             ExcMessage(
               "The beginning and end iterators should be equal for an "
               "empty table."));
      TransposeTable<double>::const_iterator begin = transpose_table.begin();
      TransposeTable<double>::const_iterator end   = transpose_table.end();
      Assert(begin == end,
             ExcMessage("The beginning and end const iterators should"
                        " be equal for an empty table."));
    }

    // test some things with accessors
    {
      TransposeTable<double> table(2, 2);

      MatrixTableIterators::Accessor<
        TransposeTable<double>,
        true,
        MatrixTableIterators::Storage::column_major>
        a3(&table, 2);
      MatrixTableIterators::Accessor<
        TransposeTable<double>,
        false,
        MatrixTableIterators::Storage::column_major>
        a4(&table, 2);
      deallog << "Accessors refer to the same entry: "
              << (&(MatrixTableIterators::Accessor<
                      TransposeTable<double>,
                      true,
                      MatrixTableIterators::Storage::column_major>(a4)
                      .value()) == &(a3.value()))
              << std::endl;
    }

    // test a non-empty rectangular table
    test<TransposeTable<double>>();
    test<const TransposeTable<TransposeTable<double>>>();

    {
      // check that we can convert
      TransposeTable<double>                 table(3, 4);
      TransposeTable<double>::iterator       it0 = table.begin();
      TransposeTable<double>::const_iterator it1 = it0;
      deallog << "converted iterators are equal: " << (it1 == it0) << std::endl;
    }

    deallog << "OK" << std::endl;
  }
} // namespace transpose_table_iterators_0

// Check usage of TransposeTable iterators with the table itself
DEAL_II_OUTPUT_TEST_CASE("transpose_table_iterators_1", "[table_operations]")
{
  deallog << std::boolalpha;

  // test a non-empty rectangular table
  TransposeTable<double> table(3, 4);
  std::iota(table.begin(), table.end(), 1.0);
  for (const auto &entry : table)
    {
      deallog << entry.row() << ", " << entry.column() << ", " << entry.value()
              << std::endl;
    }

  deallog << "backwards order:" << std::endl;
  auto it = table.end() - 1;
  for (; it >= table.begin(); --it)
    {
      deallog << it->row() << ", " << it->column() << ", " << it->value()
              << std::endl;
    }
  deallog << "iterator is one before the beginning: "
          << (it == table.begin() - 1) << std::endl;

  deallog << "every other entry:" << std::endl;
  it = table.begin();
  for (; it < table.end(); it += 2)
    {
      deallog << it->row() << ", " << it->column() << ", " << it->value()
              << std::endl;
    }

  // print every other entry
  it = table.end() - 1;
  deallog << "every other entry:" << std::endl;
  for (; it >= table.begin(); it -= 2)
    {
      deallog << it->row() << ", " << it->column() << ", " << it->value()
              << std::endl;
    }

  // test some type equalities
  static_assert(
    std::is_same_v<decltype(table.begin()->value()), double &>,
    "The iterator value for a non-const table should not be const.");
  static_assert(
    std::is_same_v<decltype(table.end()->value()), double &>,
    "The iterator value for a non-const table should not be const.");

  const TransposeTable<double> &ref = table;
  static_assert(std::is_same_v<decltype(ref.begin()->value()), const double &>,
                "The iterator value for a constant table should be const.");
  static_assert(std::is_same_v<decltype(ref.end()->value()), const double &>,
                "The iterator value for a constant table should be const.");

  deallog << "OK" << std::endl;
}
