// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2002 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/table.h>
#include <deal.II/base/tensor.h>

#include <deal.II/lac/vector.h>

#include "../catch_output.h"

namespace table
{
  // check equivalence of operator[] and operator() on table objects

  const int entries[] = {11, 12, 13, 21, 22, 23, 31, 32, 33, 58, 65, 78,
                         80, 83, 87, 91, 1,  2,  3,  4,  6,  8,  10, 14};

  DEAL_II_OUTPUT_TEST_CASE("table", "[tables]")
  {
    deallog << std::fixed;
    deallog << std::setprecision(0);

    // a square table
    if (true)
      {
        Table<2, double> Td(3, 3);
        Table<2, int>    Ti(3, 3);

        for (unsigned int i = 0; i < 9; ++i)
          {
            Td[i / 3][i % 3] = entries[i];
            Ti[i / 3][i % 3] = entries[i];
          };

        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            {
              AssertThrow(Td[i][j] == Td(i, j), ExcInternalError());
              AssertThrow(Ti[i][j] == Ti(i, j), ExcInternalError());
              AssertThrow(Ti[i][j] == Td(i, j), ExcInternalError());

              AssertThrow(*(Td[i].begin() + j) == Td(i, j), ExcInternalError());
              AssertThrow(*(Ti[i].begin() + j) == Ti(i, j), ExcInternalError());
              AssertThrow(*(Ti[i].begin() + j) == Td(i, j), ExcInternalError());

              AssertThrow(&*(Td[i].begin() + j) == &Td(i, j),
                          ExcInternalError());
              AssertThrow(&*(Ti[i].begin() + j) == &Ti(i, j),
                          ExcInternalError());

              deallog << i << ' ' << j << ' ' << Td[i][j] << " ok" << std::endl;
            };
      };

    // a rectangular table
    if (true)
      {
        Table<2, double> Td(4, 3);
        Table<2, int>    Ti(4, 3);

        for (unsigned int i = 0; i < 12; ++i)
          {
            Td(i / 3, i % 3) = entries[i];
            Ti(i / 3, i % 3) = entries[i];
          };

        for (unsigned int i = 0; i < 4; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            {
              AssertThrow(Td[i][j] == Td(i, j), ExcInternalError());
              AssertThrow(Ti[i][j] == Ti(i, j), ExcInternalError());
              AssertThrow(Ti[i][j] == Td(i, j), ExcInternalError());

              AssertThrow(*(Td[i].begin() + j) == Td(i, j), ExcInternalError());
              AssertThrow(*(Ti[i].begin() + j) == Ti(i, j), ExcInternalError());
              AssertThrow(*(Ti[i].begin() + j) == Td(i, j), ExcInternalError());

              AssertThrow(&*(Td[i].begin() + j) == &Td(i, j),
                          ExcInternalError());
              AssertThrow(&*(Ti[i].begin() + j) == &Ti(i, j),
                          ExcInternalError());

              deallog << i << ' ' << j << ' ' << Td[i][j] << " ok" << std::endl;
            };

        for (unsigned int i = 0; i < 4; ++i)
          AssertThrow(Td[i].end() - Td[i].begin() == 3, ExcInternalError());
      };

    // a transposed rectangular table
    if (true)
      {
        TransposeTable<float> Td(4, 3);
        TransposeTable<int>   Ti(4, 3);

        // Fill the float matrix in row
        // first ordering
        for (unsigned int i = 0; i < 12; ++i)
          {
            Td(i / 3, i % 3) = entries[i];
          };

        // This fills the integer
        // matrix in column first
        // ordering
        Ti.fill(entries);
        // Output both matrices...
        // They should be different
        for (unsigned int i = 0; i < 4; ++i)
          {
            for (unsigned int j = 0; j < 3; ++j)
              {
                deallog << '\t' << Ti(i, j) << '/' << Td(i, j);
              }
            deallog << std::endl;
          }
      }

    // a 1d-table
    if (true)
      {
        const unsigned int N = 10;
        Table<1, double>   Td(N);
        Table<1, int>      Ti(N);

        for (unsigned int i = 0; i < N; ++i)
          {
            Td(i) = entries[i];
            Ti(i) = entries[i];
          };

        for (unsigned int i = 0; i < N; ++i)
          {
            AssertThrow(Td[i] == Td(i), ExcInternalError());
            AssertThrow(Ti[i] == Ti(i), ExcInternalError());
            AssertThrow(Ti[i] == Td(i), ExcInternalError());

            deallog << i << ' ' << Td[i] << " ok" << std::endl;
          };
      };

    // a 3d-table
    if (true)
      {
        const unsigned int I = 4, J = 3, K = 2;
        Table<3, double>   Td(I, J, K);
        Table<3, int>      Ti(I, J, K);

        unsigned int index = 0;
        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k, ++index)
              {
                Td(i, j, k) = entries[index];
                Ti(i, j, k) = entries[index];
              };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              {
                AssertThrow(Td[i][j][k] == Td(i, j, k), ExcInternalError());
                AssertThrow(Ti[i][j][k] == Ti(i, j, k), ExcInternalError());
                AssertThrow(Ti[i][j][k] == Td(i, j, k), ExcInternalError());

                AssertThrow(*(Td[i][j].begin() + k) == Td(i, j, k),
                            ExcInternalError());
                AssertThrow(*(Ti[i][j].begin() + k) == Ti(i, j, k),
                            ExcInternalError());
                AssertThrow(*(Ti[i][j].begin() + k) == Td(i, j, k),
                            ExcInternalError());

                AssertThrow(&*(Td[i][j].begin() + k) == &Td(i, j, k),
                            ExcInternalError());
                AssertThrow(&*(Ti[i][j].begin() + k) == &Ti(i, j, k),
                            ExcInternalError());

                deallog << i << ' ' << j << ' ' << k << ' ' << Td[i][j][k]
                        << " ok" << std::endl;
              };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            AssertThrow(Td[i][j].end() - Td[i][j].begin() ==
                          static_cast<signed int>(K),
                        ExcInternalError());
      };

    // a 4d-table
    if (true)
      {
        const unsigned int I = 5, J = 4, K = 3, L = 2;
        Table<4, double>   Td(I, J, K, L);
        Table<4, int>      Ti(I, J, K, L);

        unsigned int index = 0;
        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l, ++index)
                {
                  // Take a simple
                  // number generator
                  // rather than
                  // dreaming up lots
                  // of `arbitrary'
                  // numbers in the
                  // entries array
                  Td(i, j, k, l) = 2 * index + 1;
                  Ti(i, j, k, l) = 2 * index + 1;
                };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                {
                  AssertThrow(Td[i][j][k][l] == Td(i, j, k, l),
                              ExcInternalError());
                  AssertThrow(Ti[i][j][k][l] == Ti(i, j, k, l),
                              ExcInternalError());
                  AssertThrow(Ti[i][j][k][l] == Td(i, j, k, l),
                              ExcInternalError());

                  AssertThrow(*(Td[i][j][k].begin() + l) == Td(i, j, k, l),
                              ExcInternalError());
                  AssertThrow(*(Ti[i][j][k].begin() + l) == Ti(i, j, k, l),
                              ExcInternalError());
                  AssertThrow(*(Ti[i][j][k].begin() + l) == Td(i, j, k, l),
                              ExcInternalError());

                  AssertThrow(&*(Td[i][j][k].begin() + l) == &Td(i, j, k, l),
                              ExcInternalError());
                  AssertThrow(&*(Ti[i][j][k].begin() + l) == &Ti(i, j, k, l),
                              ExcInternalError());

                  deallog << i << ' ' << j << ' ' << k << ' ' << l << ' '
                          << Td[i][j][k][l] << " ok" << std::endl;
                };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              AssertThrow(Td[i][j][k].end() - Td[i][j][k].begin() ==
                            static_cast<signed int>(L),
                          ExcDimensionMismatch(Td[i][j][k].end() -
                                                 Td[i][j][k].begin(),
                                               static_cast<signed int>(L)));
      };

    // 5d-table
    if (true)
      {
        const unsigned int I = 6, J = 2, K = 3, L = 4, M = 5;
        Table<5, double>   Td(I, J, K, L, M);
        Table<5, int>      Ti(I, J, K, L, M);

        unsigned int index = 0;
        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                for (unsigned int m = 0; m < M; ++m, ++index)
                  {
                    Td(i, j, k, l, m) = 2 * index + 1;
                    Ti(i, j, k, l, m) = 2 * index + 1;
                  };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                for (unsigned int m = 0; m < M; ++m)
                  {
                    AssertThrow(Td[i][j][k][l][m] == Td(i, j, k, l, m),
                                ExcInternalError());
                    AssertThrow(Ti[i][j][k][l][m] == Ti(i, j, k, l, m),
                                ExcInternalError());
                    AssertThrow(Ti[i][j][k][l][m] == Td(i, j, k, l, m),
                                ExcInternalError());

                    AssertThrow(*(Td[i][j][k][l].begin() + m) ==
                                  Td(i, j, k, l, m),
                                ExcInternalError());
                    AssertThrow(*(Ti[i][j][k][l].begin() + m) ==
                                  Ti(i, j, k, l, m),
                                ExcInternalError());
                    AssertThrow(*(Ti[i][j][k][l].begin() + m) ==
                                  Td(i, j, k, l, m),
                                ExcInternalError());

                    AssertThrow(&*(Td[i][j][k][l].begin() + m) ==
                                  &Td(i, j, k, l, m),
                                ExcInternalError());
                    AssertThrow(&*(Ti[i][j][k][l].begin() + m) ==
                                  &Ti(i, j, k, l, m),
                                ExcInternalError());

                    deallog << i << ' ' << j << ' ' << k << ' ' << l << ' ' << m
                            << ' ' << Td[i][j][k][l][m] << " ok" << std::endl;
                  };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                AssertThrow(Td[i][j][k][l].end() - Td[i][j][k][l].begin() ==
                              static_cast<signed int>(M),
                            ExcDimensionMismatch(Td[i][j][k][l].end() -
                                                   Td[i][j][k][l].begin(),
                                                 static_cast<signed int>(M)));
      };

    // a 6d-table
    if (true)
      {
        const unsigned int I = 6, J = 2, K = 4, L = 3, M = 5, N = 7;
        Table<6, double>   Td(I, J, K, L, M, N);
        Table<6, int>      Ti(I, J, K, L, M, N);

        unsigned int index = 0;
        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                for (unsigned int m = 0; m < M; ++m)
                  for (unsigned int n = 0; n < N; ++n, ++index)
                    {
                      Td(i, j, k, l, m, n) = 2 * index + 1;
                      Ti(i, j, k, l, m, n) = 2 * index + 1;
                    };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                for (unsigned int m = 0; m < M; ++m)
                  for (unsigned int n = 0; n < N; ++n)
                    {
                      AssertThrow(Td[i][j][k][l][m][n] == Td(i, j, k, l, m, n),
                                  ExcInternalError());
                      AssertThrow(Ti[i][j][k][l][m][n] == Ti(i, j, k, l, m, n),
                                  ExcInternalError());
                      AssertThrow(Ti[i][j][k][l][m][n] == Td(i, j, k, l, m, n),
                                  ExcInternalError());

                      AssertThrow(*(Td[i][j][k][l][m].begin() + n) ==
                                    Td(i, j, k, l, m, n),
                                  ExcInternalError());
                      AssertThrow(*(Ti[i][j][k][l][m].begin() + n) ==
                                    Ti(i, j, k, l, m, n),
                                  ExcInternalError());
                      AssertThrow(*(Ti[i][j][k][l][m].begin() + n) ==
                                    Td(i, j, k, l, m, n),
                                  ExcInternalError());

                      AssertThrow(&*(Td[i][j][k][l][m].begin() + n) ==
                                    &Td(i, j, k, l, m, n),
                                  ExcInternalError());
                      AssertThrow(&*(Ti[i][j][k][l][m].begin() + n) ==
                                    &Ti(i, j, k, l, m, n),
                                  ExcInternalError());

                      deallog << i << ' ' << j << ' ' << k << ' ' << l << ' '
                              << m << ' ' << n << ' ' << Td[i][j][k][l][m][n]
                              << " ok" << std::endl;
                    };

        for (unsigned int i = 0; i < I; ++i)
          for (unsigned int j = 0; j < J; ++j)
            for (unsigned int k = 0; k < K; ++k)
              for (unsigned int l = 0; l < L; ++l)
                for (unsigned int m = 0; m < M; ++m)
                  AssertThrow(Td[i][j][k][l][m].end() -
                                  Td[i][j][k][l][m].begin() ==
                                static_cast<signed int>(N),
                              ExcDimensionMismatch(Td[i][j][k][l][m].end() -
                                                     Td[i][j][k][l][m].begin(),
                                                   static_cast<signed int>(N)));
      };
  }
} // namespace table

// check TableBase::fill
DEAL_II_OUTPUT_TEST_CASE("table_02", "[tables]")
{
  deallog << std::fixed;
  deallog << std::setprecision(0);

  // rank=1
  {
    deallog << "rank=1" << std::endl;

    const double entries[] = {1, 2, 3};

    Table<1, double> t(3);
    t.fill(entries, true);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      deallog << t[i] << ' ';
    deallog << std::endl;

    // passing false as second argument shouldn't
    // make a difference for rank-1 tables
    t.fill(entries, false);
    for (unsigned int i = 0; i < t.size()[0]; ++i)
      deallog << t[i] << ' ';
    deallog << std::endl;
  }

  // rank=2
  {
    deallog << "rank=2" << std::endl;

    const double entries[] = {1, 2, 3, 4, 5, 6};

    // create a 2x3 table from this
    Table<2, double> t(2, 3);
    t.fill(entries, true);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          deallog << t[i][j] << ' ';
        deallog << std::endl;
      }

    // same data, same table, but filled in transpose ordering
    t.fill(entries, false);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          deallog << t[i][j] << ' ';
        deallog << std::endl;
      }
  }

  // rank=3
  {
    deallog << "rank=3" << std::endl;

    const double entries[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    // create a 2x3x2 table from this
    Table<3, double> t(2, 3, 2);
    t.fill(entries, true);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          {
            deallog << '(';
            for (unsigned int k = 0; k < t.size()[2]; ++k)
              deallog << t[i][j][k] << ' ';
            deallog << ')';
          }
        deallog << std::endl;
      }

    // same data, same table, but filled in transpose ordering
    t.fill(entries, false);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          {
            deallog << '(';
            for (unsigned int k = 0; k < t.size()[2]; ++k)
              deallog << t[i][j][k] << ' ';
            deallog << ')';
          }
        deallog << std::endl;
      }
  }
}

// check TableBase::fill using an istream_iterator
DEAL_II_OUTPUT_TEST_CASE("table_03", "[tables]")
{
  deallog << std::fixed;
  deallog << std::setprecision(0);

  const std::string elements = "1 2 3 4 5 6";
  {
    // create a 2x3 table from this
    Table<2, double>   t(2, 3);
    std::istringstream in1(elements);
    t.fill(std::istream_iterator<double>(in1), true);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          deallog << t[i][j] << ' ';
        deallog << std::endl;
      }

    // same data, same table, but filled in transpose ordering
    std::istringstream in2(elements);
    t.fill(std::istream_iterator<double>(in2), false);

    for (unsigned int i = 0; i < t.size()[0]; ++i)
      {
        for (unsigned int j = 0; j < t.size()[1]; ++j)
          deallog << t[i][j] << ' ';
        deallog << std::endl;
      }
  }
}

// like_02, but don't just check TableBase::fill but instead use the
// constructors that already initialize
DEAL_II_OUTPUT_TEST_CASE("table_04", "[tables]")
{
  deallog << std::fixed;
  deallog << std::setprecision(0);

  // rank=1
  {
    deallog << "rank=1" << std::endl;

    const double entries[] = {1, 2, 3};

    {
      Table<1, double> t(3, entries, true);

      for (unsigned int i = 0; i < t.size()[0]; ++i)
        deallog << t[i] << ' ';
      deallog << std::endl;
    }

    // passing false as second argument shouldn't
    // make a difference for rank-1 tables
    {
      Table<1, double> t(3, entries, false);
      for (unsigned int i = 0; i < t.size()[0]; ++i)
        deallog << t[i] << ' ';
      deallog << std::endl;
    }
  }

  // rank=2
  {
    deallog << "rank=2" << std::endl;

    const double entries[] = {1, 2, 3, 4, 5, 6};

    // create a 2x3 table from this
    {
      Table<2, double> t(2, 3, entries, true);

      for (unsigned int i = 0; i < t.size()[0]; ++i)
        {
          for (unsigned int j = 0; j < t.size()[1]; ++j)
            deallog << t[i][j] << ' ';
          deallog << std::endl;
        }
    }

    // same data, same table, but filled in transpose ordering
    {
      Table<2, double> t(2, 3, entries, false);

      for (unsigned int i = 0; i < t.size()[0]; ++i)
        {
          for (unsigned int j = 0; j < t.size()[1]; ++j)
            deallog << t[i][j] << ' ';
          deallog << std::endl;
        }
    }
  }

  // rank=3
  {
    deallog << "rank=3" << std::endl;

    const double entries[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    // create a 2x3x2 table from this
    {
      Table<3, double> t(2, 3, 2, entries, true);

      for (unsigned int i = 0; i < t.size()[0]; ++i)
        {
          for (unsigned int j = 0; j < t.size()[1]; ++j)
            {
              deallog << '(';
              for (unsigned int k = 0; k < t.size()[2]; ++k)
                deallog << t[i][j][k] << ' ';
              deallog << ')';
            }
          deallog << std::endl;
        }
    }

    // same data, same table, but filled in transpose ordering
    {
      Table<3, double> t(2, 3, 2, entries, false);

      for (unsigned int i = 0; i < t.size()[0]; ++i)
        {
          for (unsigned int j = 0; j < t.size()[1]; ++j)
            {
              deallog << '(';
              for (unsigned int k = 0; k < t.size()[2]; ++k)
                deallog << t[i][j][k] << ' ';
              deallog << ')';
            }
          deallog << std::endl;
        }
    }
  }
}

namespace table_05
{
  // check that Table<{1,2,3},T>::reinit(TableIndices) work

  template <int dim>
  void
  test()
  {
    dealii::TableIndices<dim> new_size;
    for (unsigned int d = 0; d < dim; ++d)
      new_size[d] = 5;

    dealii::Table<dim, int> unrolled;
    unrolled.reinit(new_size);

    unrolled.clear();
    CATCH_REQUIRE(unrolled.empty() == true);
  }

  CATCH_TEST_CASE("table_05", "[tables]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace table_05

// check TableIndices in various ways
CATCH_TEST_CASE("table_indices_01", "[tables]")
{
  const TableIndices<2> t1(84, 42);
  TableIndices<2>       t2;
  t2[0] = 84;
  t2[1] = 42;

  CATCH_REQUIRE(t1 == t2);
  CATCH_REQUIRE(t1[0] == t2[0]);
  CATCH_REQUIRE(t1[1] == t2[1]);

  CATCH_REQUIRE(!(t1 != t2));

  t2.sort();
  CATCH_REQUIRE(t1 != t2);
  CATCH_REQUIRE(t1[0] == t2[1]);
  CATCH_REQUIRE(t1[1] == t2[0]);
}
