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

#include <deal.II/base/data_out_base.h>
#include <deal.II/base/table_handler.h>

#include <string>
#include <vector>

#include "../catch_output.h"

// test the method set_tex_table_caption
// it creates a caption for the whole table
DEAL_II_OUTPUT_TEST_CASE("table_handler_01", "[table_handler]")
{
  TableHandler table;

  for (unsigned int i = 1; i <= 10; ++i)
    {
      table.add_value("numbers", i);
      table.add_value("squares", i * i);
      table.add_value("square roots", sqrt(i));
    }

  table.set_tex_table_caption("This is a caption text with \\LaTeX{} symbols");

  // output
  table.write_tex(deallog.get_file_stream());
}

// test output of tables with columns in a variety of data types
DEAL_II_OUTPUT_TEST_CASE("table_handler_02", "[table_handler]")
{
  TableHandler table;

  // have keys that we rotate in each row to
  // make sure that individual entries in the
  // same column really have different data
  // types
  std::string keys[4] = {"key1", "key2", "key3", "key4"};

  for (unsigned int i = 0; i < 10; ++i)
    {
      table.add_value(keys[(0 + i) % 4], i);
      table.add_value(keys[(1 + i) % 4], sqrt(i));
      table.add_value(keys[(2 + i) % 4], 'a' + i);
      table.add_value(keys[(3 + i) % 4], std::string("abc-") + "0123456789"[i]);
    }

  // output
  table.write_text(deallog.get_file_stream());
}

// make sure we print something at all when an entry in the table corresponds
// to the empty string
DEAL_II_OUTPUT_TEST_CASE("table_handler_03", "[table_handler]")
{
  TableHandler table;

  std::string keys[3] = {"key1", "key2", "key3"};

  table.add_value(keys[0], 0);
  table.add_value(keys[1], std::string(""));
  table.add_value(keys[2], std::string("a"));

  table.write_text(deallog.get_file_stream());
}

// pad columns if we don't fill them in each iteration
DEAL_II_OUTPUT_TEST_CASE("table_handler_04", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 13);
  table.add_value(keys[2], std::string("a"));

  table.write_text(deallog.get_file_stream());
}

// pad columns if we don't fill them in each iteration. also fill them below
// the last element if we create output
DEAL_II_OUTPUT_TEST_CASE("table_handler_05", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 13);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream());
}

// use the alternative format for the headers in TableHandler::write_text
DEAL_II_OUTPUT_TEST_CASE("table_handler_06", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 13);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream(),
                   TableHandler::table_with_separate_column_description);
}

// make sure a TableHandler can be copied
DEAL_II_OUTPUT_TEST_CASE("table_handler_07", "[table_handler]")
{
  /* Like in _06 */
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 13);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  /* Now copy and write the file from the copy */
  TableHandler table2;
  table2 = table;

  // produce output. hope that row 4 is
  // completely padded
  table2.write_text(deallog.get_file_stream(),
                    TableHandler::table_with_separate_column_description);
}

// make sure a TableHandler can be copied, this time using the copy
// constructor
DEAL_II_OUTPUT_TEST_CASE("table_handler_08", "[table_handler]")
{
  /* Like in _06 */
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 13);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  /* Now copy and write the file from the copy */
  TableHandler table2(table);

  // produce output. hope that row 4 is
  // completely padded
  table2.write_text(deallog.get_file_stream(),
                    TableHandler::table_with_separate_column_description);
}

// use the alternative format for the headers in TableHandler::write_text
DEAL_II_OUTPUT_TEST_CASE("table_handler_09", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 113);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream(),
                   TableHandler::simple_table_with_separate_column_description);
}

// test changing header style after adding entries
DEAL_II_OUTPUT_TEST_CASE("table_handler_10", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 123.456);
  table.add_value(keys[2], std::string("abc"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream(),
                   TableHandler::table_with_separate_column_description);

  table.set_scientific(keys[0], true);
  table.set_precision(keys[1], 1);

  table.write_text(deallog.get_file_stream(),
                   TableHandler::table_with_separate_column_description);
}

// test output of supercolumns
DEAL_II_OUTPUT_TEST_CASE("table_handler_11", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[] = {"key1", "key2", "key3", "key4", "key5"};

  table.add_value(keys[0], 0.0);
  table.add_value(keys[0], 1.0);
  table.add_value(keys[1], 123.456);
  table.add_value(keys[2], std::string("abc"));
  table.add_value(keys[3], std::string("A"));
  table.add_value(keys[4], 123456789.0);

  table.add_column_to_supercolumn("key1", "short");
  table.add_column_to_supercolumn("key2", "short");
  table.add_column_to_supercolumn("key3", "very_long_supercolumn");
  table.add_column_to_supercolumn("key4", "very_long_supercolumn");

  table.write_text(deallog.get_file_stream(),
                   TableHandler::table_with_separate_column_description);

  deallog << std::endl;

  table.write_text(deallog.get_file_stream(), TableHandler::table_with_headers);
}

// use the org-mode in TableHandler::write_text
DEAL_II_OUTPUT_TEST_CASE("table_handler_13", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);
  // now fill row 3 completely
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 113);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // now clear the partial row above
  table.clear_current_row();

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream(), TableHandler::org_mode_table);

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // produce output. hope that we get 3 rows
  table.write_text(deallog.get_file_stream(), TableHandler::org_mode_table);
}

// test TableHandler::start_new_row()
DEAL_II_OUTPUT_TEST_CASE("table_handler_14", "[table_handler]")
{
  TableHandler table;
  table.set_auto_fill_mode(true);

  std::string keys[3] = {"key1", "key2", "key3"};

  // fill rows 1 and 2 partially
  table.add_value(keys[0], 0);
  table.add_value(keys[0], 1);

  // now fill row 3 completely, using auto_fill_mode
  table.add_value(keys[0], 2);
  table.add_value(keys[1], 113);
  table.add_value(keys[2], std::string("a"));

  // now again fill row 4 partially
  table.add_value(keys[0], 1);

  // and start a new row that also fills the remaining columns
  table.start_new_row();

  // do it again:
  table.add_value(keys[0], 2);
  table.start_new_row();

  // produce output. hope that row 4 is
  // completely padded
  table.write_text(deallog.get_file_stream(), TableHandler::org_mode_table);
}

// test TableHandler::declare_column()
DEAL_II_OUTPUT_TEST_CASE("table_handler_15", "[table_handler]")
{
  TableHandler table;

  // declare columns either directly, or by adding a value
  table.declare_column("key1");
  table.add_value("key2", 0);
  table.declare_column("key3");

  // finish that row (even though there is something only in column 2)
  // and output the whole shebang
  table.start_new_row();

  table.write_text(deallog.get_file_stream(), TableHandler::org_mode_table);
}
