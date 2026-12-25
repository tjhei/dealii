// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2000 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/function_parser.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/tensor_function_parser.h>
#include <deal.II/base/thread_management.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/lac/vector.h>

#include <deal.II/matrix_free/matrix_free.h>

#include <iostream>
#include <map>
#include <random>

#include "../catch_output.h"


// This program tests the functionality of the function parser
// wrapper.

DEAL_II_OUTPUT_TEST_CASE("function_parser", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "x,y";

  // Define the expressions of the vector_valued function.
  std::vector<std::string> expressions;
  expressions.push_back("sin(2*pi*x)");
  expressions.push_back("cos(2*pi*y*x)");
  expressions.push_back("if(x<.5,y,exp(x))");
  expressions.push_back("if(x<.5,y,exp(x)*exp(x*y))");

  // Concatenate the declared expressions, to test the second way of
  // initializing
  std::string concatenated = "cos(pi*y)";
  // Now test each possibility
  for (unsigned int i = 1; i <= expressions.size(); ++i)
    {
      try
        {
          {
            FunctionParser<2> function(i);
            function.initialize(variables, expressions, constants);
            deallog << "Initialize Succeeded with dim = 2, " << i
                    << " components, " << expressions.size() << " expressions, "
                    << variables << " as variables." << std::endl;
          }
        }
      catch (...)
        {
          deallog << "Initialize Failed with dim = 2, " << i << " components, "
                  << expressions.size() << " expressions, " << variables
                  << " as variables." << std::endl;
        }

      try
        {
          {
            FunctionParser<2> function_bis(i);
            function_bis.initialize(variables, concatenated, constants);
            deallog << "Initialize Succeeded with dim = 2, " << i
                    << " components, " << concatenated << " as function and "
                    << variables << " as variables." << std::endl;
          }
        }
      catch (...)
        {
          deallog << "Initialize Failed with dim = 2, " << i << " components, "
                  << concatenated << " as function and " << variables
                  << " as variables." << std::endl;
        }

      concatenated += "; " + expressions[i - 1];
    }
}


// This program tests the functionality of the function parser
// wrapper with respect to the ability to deal with units.
// because units are deprecated and muparser can not deal with this,
// recycle the test to use constants instead of units

DEAL_II_OUTPUT_TEST_CASE("function_parser_02", "[function_parsers]")
{
  std::vector<std::string>      function(1);
  std::map<std::string, double> constants;

  constants["PI"] = numbers::PI;
  constants["cm"] = 10;
  constants["m"]  = 1000;

  Point<2> point(2.0, 3.0);

  // initialized with units
  FunctionParser<2> fp;
  function[0] = "x * cm + y * m + PI";
  fp.initialize(FunctionParser<2>::default_variable_names(),
                function,
                constants);

  deallog << "Function " << '[' << function[0] << ']' << " @point " << '['
          << point << ']' << " is " << '[' << fp.value(point) << ']'
          << std::endl;

  // now initialize with a function
  // that's a string, not vector of
  // strings
  FunctionParser<2> fp4;
  fp4.initialize(FunctionParser<2>::default_variable_names(),
                 function[0],
                 constants);

  deallog << "Function " << '[' << function[0] << ']' << " @point " << '['
          << point << ']' << " is " << '[' << fp4.value(point) << ']'
          << std::endl;

  // now initialize a function without
  // units to check backwards
  // compatibility
  FunctionParser<2> fp2;
  function[0] = "x + y + PI";
  fp2.initialize(FunctionParser<2>::default_variable_names(),
                 function,
                 constants);
  deallog << "Function " << '[' << function[0] << ']' << " @point " << '['
          << point << ']' << " is " << '[' << fp2.value(point) << ']'
          << std::endl;

  // same as above but the function is
  // a string, not a vector
  FunctionParser<2> fp3;
  fp3.initialize(FunctionParser<2>::default_variable_names(),
                 function[0],
                 constants);

  deallog << "Function " << '[' << function[0] << ']' << " @point " << '['
          << point << ']' << " is " << '[' << fp3.value(point) << ']'
          << std::endl;
}


// functionparser: check if you can change the expression in an existing object

CATCH_TEST_CASE("function_parser_03", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "s,t";

  FunctionParser<2> fp;
  fp.initialize("s,t", "s*t+1", constants);

  double value = fp.value(Point<2>(2.0, 2.5));
  CATCH_REQUIRE(std::abs(1.0 + 2.0 * 2.5 - value) < 1e-10);

  std::vector<std::string> expressions;
  expressions.push_back("sin(2*mypi*x)+y");
  constants["mypi"] = numbers::PI;
  fp.initialize("x,y", expressions, constants);
  double value1 = fp.value(Point<2>(1.0, 2.5), 0);
  CATCH_REQUIRE(std::abs(2.5 - value1) < 1e-10);
}


namespace test_function_parser_04
{
  // functionparser: TBB

  FunctionParser<2> fp;

  struct scratch_data
  {};

  struct copy_data
  {
    int value;
    copy_data()
      : value(0)
    {}
  };


  void
  assemble(const std::vector<int>::iterator &it,
           scratch_data & /*scratch*/,
           copy_data &data)
  {
    double s     = *it;
    double value = fp.value(Point<2>(s, 2.5));
    Assert(std::abs(1.0 + s * 2.5 - value) < 1e-10, ExcMessage("wrong value"));

    data.value = (std::abs(1.0 + s * 2.5 - value) < 1e-10) ? 1 : 0;
  }

  void
  copy(int &value, const copy_data &data)
  {
    value += data.value;
  }


  void
  test2()
  {
    std::map<std::string, double> constants;
    constants["c"] = 1.0;
    fp.initialize("s,t", "s*t+c", constants);

    std::vector<int> v(10000);
    for (unsigned int i = 0; i < v.size(); ++i)
      v[i] = i;

    int result = 0;
    WorkStream::run(v.begin(),
                    v.end(),
                    &assemble,
                    std::bind(&copy, std::ref(result), std::placeholders::_1),
                    scratch_data(),
                    copy_data());

    CATCH_REQUIRE(static_cast<unsigned int>(result) == v.size());
  }


  CATCH_TEST_CASE("function_parser_04", "[function_parsers]")
  {
    test2();
  }
} // namespace test_function_parser_04


namespace test_function_parser_05
{
  // simple function parser example (this is the basis for the example code in
  // the documentation)

  void
  test1()
  {
    // set up problem:
    std::string                   variables  = "x,y";
    std::string                   expression = "cos(x)+sqrt(y)";
    std::map<std::string, double> constants;

    // FunctionParser with 2 variables and 1 component:
    FunctionParser<2> fp(1);
    fp.initialize(variables, expression, constants);

    // Point at which we want to evaluate the function
    Point<2> point(0.0, 4.0);

    // evaluate the expression at 'point':
    double result = fp.value(point);

    deallog << "Function '" << expression << "'"
            << " @ " << point << " is " << result << std::endl;
  }


  void
  test2()
  {
    // Define some constants that will be used by the function parser
    std::map<std::string, double> constants;
    constants["pi"] = numbers::PI;

    // Define the variables that will be used inside the expressions
    std::string variables = "x,y,z";

    // Define the expressions of the individual components of a
    // vector valued function with two components:
    std::vector<std::string> expressions(2);
    expressions[0] = "sin(2*pi*x)+sinh(pi*z)";
    expressions[1] = "sin(2*pi*y)*exp(x^2)";

    // function parser with 3 variables and 2 components
    FunctionParser<3> vector_function(2);

    // And populate it with the newly created objects.
    vector_function.initialize(variables, expressions, constants);

    // Point at which we want to evaluate the function
    Point<3> point(0.0, 1.0, 1.0);

    // This Vector will store the result
    Vector<double> result(2);

    // Fill 'result' by evaluating the function
    vector_function.vector_value(point, result);

    // We can also only evaluate the 2nd component:
    double c = vector_function.value(point, 1);

    // Output the evaluated function
    deallog << "Function '" << expressions[0] << ',' << expressions[1] << "'"
            << " @ " << point << " is " << std::flush;
    result.print(deallog.get_file_stream(), 4, false);
    deallog << "DEAL::" << std::endl;
  }


  DEAL_II_OUTPUT_TEST_CASE("function_parser_05", "[function_parsers]")
  {
    test1();
    test2();
  }
} // namespace test_function_parser_05


namespace test_function_parser_06
{
  // various checks (compatibility functionparser -> muparser)

  void
  eval(const std::string &exp, const Point<2> &p, double expected)
  {
    std::string                   variables = "x,y";
    std::map<std::string, double> constants;

    FunctionParser<2> fp(1);
    fp.initialize(variables, exp, constants);

    double result = fp.value(p);
    deallog << "'" << exp << "' @ " << p << " is " << result << " ( expected "
            << expected << " )" << std::endl;
    if (fabs(result - expected) > 1e-10)
      deallog << "ERROR!" << std::endl;
  }


  void
  test()
  {
    eval("if(x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(0.5, 0.0), 0.5);
    eval("if(x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(-2.0, 0.0), 0.0);
    eval("if(x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(42.0, 0.0), 1.0);

    eval("if(x<1.0 | y<1.0,0,y)", Point<2>(0.5, 1.5), 0.0);
    eval("if(x<1.0 | y<1.0,0,y)", Point<2>(1.5, 1.5), 1.5);
    eval("if(x<1.0 | y<1.0,0,y)", Point<2>(1.5, 0.5), 0.0);
    eval("if(x<1.0 | y<1.0,0,y)", Point<2>(0.5, -2), 0.0);

    eval("if(x<1.0 & y<1.0,0,y)", Point<2>(1.5, -2.0), -2.0);

    double x, y;
    x = 1.0;
    y = -3.1;
    eval("atan2(x,y)", Point<2>(x, y), atan2(x, y));
    x = -1.0;
    y = 3.1;
    eval("atan2(x,y)", Point<2>(x, y), atan2(x, y));

    eval("if(x==1.0,0,y)", Point<2>(1.0, -2.0), 0.0);
    eval("if(x==1.0,0,y)", Point<2>(1.1, -2.0), -2.0);

    eval("int(2.1)", Point<2>(1.1, -2.0), 2.0);
    eval("int(-3.8)", Point<2>(1.1, -2.0), -4.0);

    eval("abs(-2.3)", Point<2>(0, 0), 2.3);
    eval("acos(0.5)", Point<2>(0, 0), acos(0.5));
    eval("acosh(1.5)", Point<2>(0, 0), acosh(1.5));
    eval("asin(0.5)", Point<2>(0, 0), asin(0.5));
    eval("asinh(0.5)", Point<2>(0, 0), asinh(0.5));
    eval("atan(0.5)", Point<2>(0, 0), atan(0.5));
    eval("atanh(0.5)", Point<2>(0, 0), atanh(0.5));
    eval("ceil(0.5)", Point<2>(0, 0), ceil(0.5));
    eval("cos(0.5)", Point<2>(0, 0), cos(0.5));
    eval("cosh(0.5)", Point<2>(0, 0), cosh(0.5));
    eval("cot(0.5)", Point<2>(0, 0), 1.0 / tan(0.5));
    eval("csc(0.5)", Point<2>(0, 0), 1.0 / sin(0.5));
    eval("exp(0.5)", Point<2>(0, 0), exp(0.5));
    eval("floor(0.5)", Point<2>(0, 0), floor(0.5));
    eval("log(0.5)", Point<2>(0, 0), log(0.5));
    eval("log10(0.5)", Point<2>(0, 0), log(0.5) / log(10.0));
    eval("sec(0.5)", Point<2>(0, 0), 1.0 / cos(0.5));
    eval("sin(0.5)", Point<2>(0, 0), sin(0.5));
    eval("sinh(0.5)", Point<2>(0, 0), sinh(0.5));
    eval("sqrt(0.5)", Point<2>(0, 0), sqrt(0.5));
    eval("tan(0.5)", Point<2>(0, 0), tan(0.5));
    eval("tanh(0.5)", Point<2>(0, 0), tanh(0.5));
    eval("pow (9.0, 0.5)", Point<2>(0, 0), 3.0);
  }

  DEAL_II_OUTPUT_TEST_CASE("function_parser_06", "[function_parsers]")
  {
    test();
  }
} // namespace test_function_parser_06


namespace test_function_parser_07
{
  // like _06, but ensure that we can not only parse "if(cond,yes,no)" but also
  // "if (cond,yes,no)", i.e., including the whitespace between function and
  // argument list

  void
  eval(const std::string &exp, const Point<2> &p, double expected)
  {
    std::string                   variables = "x,y";
    std::map<std::string, double> constants;

    FunctionParser<2> fp(1);
    fp.initialize(variables, exp, constants);

    double result = fp.value(p);
    deallog << "'" << exp << "' @ " << p << " is " << result << " ( expected "
            << expected << " )" << std::endl;
    if (fabs(result - expected) > 1e-10)
      deallog << "ERROR!" << std::endl;
  }


  void
  test()
  {
    eval("if   (x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(0.5, 0.0), 0.5);
    eval("if   (x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(-2.0, 0.0), 0.0);
    eval("if   (x<0.0,0.0,if(x>1.0,1.0,x))", Point<2>(42.0, 0.0), 1.0);

    eval("if   (x<1.0 | y<1.0,0,y)", Point<2>(0.5, 1.5), 0.0);
    eval("if   (x<1.0 | y<1.0,0,y)", Point<2>(1.5, 1.5), 1.5);
    eval("if   (x<1.0 | y<1.0,0,y)", Point<2>(1.5, 0.5), 0.0);
    eval("if   (x<1.0 | y<1.0,0,y)", Point<2>(0.5, -2), 0.0);

    eval("if   (x<1.0 & y<1.0,0,y)", Point<2>(1.5, -2.0), -2.0);

    double x, y;
    x = 1.0;
    y = -3.1;
    eval("atan2 (x,y)", Point<2>(x, y), atan2(x, y));
    x = -1.0;
    y = 3.1;
    eval("atan2 (x,y)", Point<2>(x, y), atan2(x, y));

    eval("if   (x==1.0,0,y)", Point<2>(1.0, -2.0), 0.0);
    eval("if   (x==1.0,0,y)", Point<2>(1.1, -2.0), -2.0);

    eval("int (2.1)", Point<2>(1.1, -2.0), 2.0);
    eval("int (-3.8)", Point<2>(1.1, -2.0), -4.0);

    eval("abs (-2.3)", Point<2>(0, 0), 2.3);
    eval("acos (0.5)", Point<2>(0, 0), acos(0.5));
    eval("acosh (1.5)", Point<2>(0, 0), acosh(1.5));
    eval("asin (0.5)", Point<2>(0, 0), asin(0.5));
    eval("asinh (0.5)", Point<2>(0, 0), asinh(0.5));
    eval("atan (0.5)", Point<2>(0, 0), atan(0.5));
    eval("atanh (0.5)", Point<2>(0, 0), atanh(0.5));
    eval("ceil (0.5)", Point<2>(0, 0), ceil(0.5));
    eval("cos (0.5)", Point<2>(0, 0), cos(0.5));
    eval("cosh (0.5)", Point<2>(0, 0), cosh(0.5));
    eval("cot (0.5)", Point<2>(0, 0), 1.0 / tan(0.5));
    eval("csc (0.5)", Point<2>(0, 0), 1.0 / sin(0.5));
    eval("exp (0.5)", Point<2>(0, 0), exp(0.5));
    eval("floor (0.5)", Point<2>(0, 0), floor(0.5));
    eval("log (0.5)", Point<2>(0, 0), log(0.5));
    eval("log10 (0.5)", Point<2>(0, 0), log(0.5) / log(10.0));
    eval("sec (0.5)", Point<2>(0, 0), 1.0 / cos(0.5));
    eval("sin (0.5)", Point<2>(0, 0), sin(0.5));
    eval("sinh (0.5)", Point<2>(0, 0), sinh(0.5));
    eval("sqrt (0.5)", Point<2>(0, 0), sqrt(0.5));
    eval("tan (0.5)", Point<2>(0, 0), tan(0.5));
    eval("tanh (0.5)", Point<2>(0, 0), tanh(0.5));
  }

  DEAL_II_OUTPUT_TEST_CASE("function_parser_07", "[function_parsers]")
  {
    test();
  }
} // namespace test_function_parser_07


namespace test_function_parser_08
{
  // simple function parser test for erfc functionality.

  void
  test1()
  {
    // set up problem:
    std::string                   variables  = "x,y";
    std::string                   expression = "erfc(x)+erfc(y)";
    std::map<std::string, double> constants;

    // FunctionParser with 2 variables and 1 component:
    FunctionParser<2> fp(1);
    fp.initialize(variables, expression, constants);

    // Point at which we want to evaluate the function
    Point<2> point(0.1, -0.7);

    // evaluate the expression at 'point':
    double result = fp.value(point);

    deallog << "Function '" << expression << "'"
            << " @ " << point << " is " << result << std::endl;
  }


  void
  test2()
  {
    // Define some constants that will be used by the function parser
    std::map<std::string, double> constants;
    constants["pi"] = numbers::PI;

    // Define the variables that will be used inside the expressions
    std::string variables = "x,y,z";

    // Define the expressions of the individual components of a
    // vector valued function with two components:
    std::vector<std::string> expressions(2);
    expressions[0] = "erfc(pi*z)";
    expressions[1] = "sin(2*pi*y)*erfc(x^2)";

    // function parser with 3 variables and 2 components
    FunctionParser<3> vector_function(2);

    // And populate it with the newly created objects.
    vector_function.initialize(variables, expressions, constants);

    // Point at which we want to evaluate the function
    Point<3> point(0.0, 1.0, 1.0);

    // This Vector will store the result
    Vector<double> result(2);

    // Fill 'result' by evaluating the function
    vector_function.vector_value(point, result);

    // We can also only evaluate the 2nd component:
    double c = vector_function.value(point, 1);

    Assert(c == result[1], ExcInternalError());

    // Output the evaluated function
    deallog << "Function '" << expressions[0] << ',' << expressions[1] << "'"
            << " @ " << point << " is " << result << std::endl;
  }


  DEAL_II_OUTPUT_TEST_CASE("function_parser_08", "[function_parsers]")
  {
    test1();
    test2();
  }
} // namespace test_function_parser_08


namespace test_function_parser_09
{
  // test rand function

  double
  eval(const std::string &exp)
  {
    std::string                   variables = "x,y";
    std::map<std::string, double> constants;

    FunctionParser<2> fp(1);
    fp.initialize(variables, exp, constants);

    Point<2> p;

    return fp.value(p);
  }


  bool
  satisfies_randomness(std::vector<double> &v)
  {
    // check that consecutive numbers are not the same
    for (unsigned int i = 1; i < v.size(); ++i)
      if (v[i - 1] == v[i])
        return false;
    // Check that the numbers are between 0 and 1
    return std::all_of(v.begin(), v.end(), [](double n) {
      return (n >= 0.) && (n <= 1.);
    });
  }


  CATCH_TEST_CASE("function_parser_09", "[function_parsers]")
  {
    std::vector<double> rands{eval("rand_seed(10)"),
                              eval("rand()"),
                              eval("rand_seed(10)"),
                              eval("rand_seed(10)")};

    CATCH_REQUIRE(satisfies_randomness(rands));
  }
} // namespace test_function_parser_09


namespace test_function_parser_10
{
  // test rand function and expression only constructor

  double
  eval(const std::string &exp)
  {
    FunctionParser<2> fp(exp);

    Point<2> p;

    return fp.value(p);
  }


  bool
  satisfies_randomness(std::vector<double> &v)
  {
    // check that consecutive numbers are not the same
    for (unsigned int i = 1; i < v.size(); ++i)
      if (v[i - 1] == v[i])
        return false;
    // Check that the numbers are between 0 and 1
    return std::all_of(v.begin(), v.end(), [](double n) {
      return (n >= 0.) && (n <= 1.);
    });
  }


  CATCH_TEST_CASE("function_parser_10", "[function_parsers]")
  {
    std::vector<double> rands{eval("rand_seed(10)"),
                              eval("rand()"),
                              eval("rand_seed(10)"),
                              eval("rand_seed(10)")};

    CATCH_REQUIRE(satisfies_randomness(rands));
  }
} // namespace test_function_parser_10


namespace test_function_parser_11
{
  // test expression only constructor with vector based function

  double
  eval(const std::string &exp, unsigned int comp)
  {
    FunctionParser<2> fp(exp);

    Point<2> p;

    return fp.value(p, comp);
  }


  CATCH_TEST_CASE("function_parser_11", "[function_parsers]")
  {
    for (unsigned int i = 0; i < 2; ++i)
      {
        double random = eval("rand(); rand()", i);
        CATCH_REQUIRE(0.0 <= random);
        CATCH_REQUIRE(random <= 1.0);
      }
  }
} // namespace test_function_parser_11


namespace test_function_parser_12
{
  // Document a bug that rand_seed() in the FunctionParser always
  // returns the same value.

  // This is copied from the FunctionParser implementation
  double
  mu_rand_seed(double seed)
  {
    std::uniform_real_distribution<> uniform_distribution(0., 1.);

    static std::map<double, std::mt19937> rng_map;

    if (rng_map.find(seed) == rng_map.end())
      rng_map[seed] = std::mt19937(static_cast<unsigned int>(seed));

    return uniform_distribution(rng_map[seed]);
  }


  CATCH_TEST_CASE("function_parser_12", "[function_parsers]")
  {
    double                        seed      = 1;
    std::string                   variables = "x,y";
    std::map<std::string, double> constants;

    FunctionParser<2> fp(1);
    fp.initialize(variables, "rand_seed(1)", constants);
    Point<2> p;

    for (int i = 0; i < 10; ++i)
      {
        const double manual  = mu_rand_seed(seed);
        const double from_fp = fp.value(p);
        CATCH_REQUIRE(abs(manual - from_fp) < 1e-16);
      }
  }
} // namespace test_function_parser_12


namespace test_function_parser_13
{
  // This program tests the functionality of imposing a default expression
  // when declaring a ParsedFunction. This functionality is tested for
  // functions with 1, 2 and 3 components and when the default expression is
  // not explicitly specified.

  void
  test()
  {
    // set up problem:
    ParameterHandler             prm;
    Functions::ParsedFunction<3> fct_1(1);
    Functions::ParsedFunction<3> fct_2(2);
    Functions::ParsedFunction<3> fct_3(3);

    std::string expression_1 = "1000";
    std::string expression_3 = "10;10;10";

    // Declare
    prm.enter_subsection("Function 1");
    fct_1.declare_parameters(prm, 1, expression_1);
    prm.leave_subsection();

    prm.enter_subsection("Function 2");
    fct_2.declare_parameters(prm, 2);
    prm.leave_subsection();

    prm.enter_subsection("Function 3");
    fct_3.declare_parameters(prm, 3, expression_3);
    prm.leave_subsection();


    // Parse
    prm.enter_subsection("Function 1");
    fct_1.parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("Function 2");
    fct_2.parse_parameters(prm);
    prm.leave_subsection();

    prm.enter_subsection("Function 3");
    fct_3.parse_parameters(prm);
    prm.leave_subsection();


    // Dummy point
    const Point<3> p;

    const double   result_1 = fct_1.value(p);
    Vector<double> result_2(2);
    Vector<double> result_3(3);

    fct_2.vector_value(p, result_2);
    fct_3.vector_value(p, result_3);

    deallog << "Function 1 '" << expression_1 << "' is " << result_1
            << std::endl;

    deallog << "Function 2 '' is " << result_2 << std::endl;

    deallog << "Function 3 '" << expression_3 << "' is " << result_3
            << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("function_parser_13", "[function_parsers]")
  {
    test();
  }
} // namespace test_function_parser_13


// This program tests the functionality of the function parser
// wrapper.

// Test initializtaion and evaluation of timedependent function in 2d.
DEAL_II_OUTPUT_TEST_CASE("tensor_function_parser_01", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "x,y,t";

  // Define the expressions of the vector_valued function.
  std::vector<std::string> expressions;
  expressions.push_back("cos(2*pi*(x*y+t))");
  expressions.push_back("sin(2*pi*(x*y+t))");
  expressions.push_back("-sin(2*pi*(x*y+t))");
  expressions.push_back("cos(2*pi*(x*y+t))");

  // Test time dependent function
  try
    {
      {
        TensorFunctionParser<2, 2> tensor_function;
        tensor_function.initialize(variables,
                                   expressions,
                                   constants,
                                   /* time dependent */ true);

        deallog << "Initialize Succeeded with dim = 2, rank = 2, "
                << expressions.size() << " expressions, " << variables
                << " as variables." << std::endl;
      }
    }
  catch (...)
    {
      deallog << "Initialization or Evaluation Failed with dim = 2, rank = 2, "
              << expressions.size() << " expressions, " << variables
              << " as variables." << std::endl;
    }
}


// This program tests the functionality of the function parser
// wrapper.

// Test initializtaion and evaluation of timedependent function in 2d.
DEAL_II_OUTPUT_TEST_CASE("tensor_function_parser_02", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "x,y";

  // Define the expressions of the vector_valued function.
  std::vector<std::string> expressions;
  expressions.push_back("cos(2*pi*(x*y))");
  expressions.push_back("sin(2*pi*(x*y))");
  expressions.push_back("-sin(2*pi*(x*y))");
  expressions.push_back("cos(2*pi*(x*y))");

  // Test time dependent function
  try
    {
      {
        TensorFunctionParser<2, 2> tensor_function;
        tensor_function.initialize(variables,
                                   expressions,
                                   constants,
                                   /* time dependent */ false);

        deallog << "Initialize Succeeded with dim = 2, rank = 2, "
                << expressions.size() << " expressions, " << variables
                << " as variables." << std::endl;
      }
    }
  catch (...)
    {
      deallog << "Initialization or Evaluation Failed with dim = 2, rank = 2, "
              << expressions.size() << " expressions, " << variables
              << " as variables." << std::endl;
    }
}


// This program tests the functionality of the function parser
// wrapper.

// Test initializtaion and evaluation of timedependent function in 2d.
DEAL_II_OUTPUT_TEST_CASE("tensor_function_parser_03", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "x,y,t";

  // Define the expressions of the vector_valued function.
  std::vector<std::string> expressions;
  expressions.push_back("cos(2*pi*(x*y+t))");
  expressions.push_back("sin(2*pi*(x*y+t))");
  expressions.push_back("-sin(2*pi*(x*y+t))");
  expressions.push_back("cos(2*pi*(x*y+t))");

  Point<2> p(0.5, 0.5); // evaluation point

  // Test time dependent function
  try
    {
      {
        TensorFunctionParser<2, 2> tensor_function;
        tensor_function.initialize(variables,
                                   expressions,
                                   constants,
                                   /* time dependent */ true);

        deallog << "Initialize Succeeded with dim = 2, rank = 2, "
                << expressions.size() << " expressions, " << variables
                << " as variables." << std::endl;

        for (unsigned int t = 0; t < 5; ++t)
          {
            tensor_function.set_time(t);
            deallog << "Value at p = (0.5,0.5):   " << std::endl
                    << tensor_function.value(p)[0][0] << "   "
                    << tensor_function.value(p)[0][1] << std::endl
                    << tensor_function.value(p)[1][0] << "   "
                    << tensor_function.value(p)[1][1] << "   at time t = " << t
                    << std::endl;
          }
      }
    }
  catch (...)
    {
      deallog << "Initialization or Evaluation Failed with dim = 2, rank = 2, "
              << expressions.size() << " expressions, " << variables
              << " as variables." << std::endl;
    }
}


// This program tests the functionality of the function parser
// wrapper.

// Test initializtaion and evaluation of timedependent function in 2d.
DEAL_II_OUTPUT_TEST_CASE("tensor_function_parser_04", "[function_parsers]")
{
  // Define some constants that will be used by the function parser
  std::map<std::string, double> constants;
  constants["pi"] = numbers::PI;

  // Define the variables that will be used inside the expressions
  std::string variables = "x,y,t";

  // Define the expressions of the vector_valued function.
  std::vector<std::string> expressions;
  expressions.push_back("cos(2*pi*(x*y+t+0.5))");
  expressions.push_back("sin(2*pi*(x*y-t+0.5))");

  Point<2> p(0.5, 0.5); // evaluation point

  // Test time dependent function
  try
    {
      {
        TensorFunctionParser<1, 2> tensor_function;
        tensor_function.initialize(variables,
                                   expressions,
                                   constants,
                                   /* time dependent */ true);

        deallog << "Initialize Succeeded with dim = 2, rank = 1, "
                << expressions.size() << " expressions, " << variables
                << " as variables." << std::endl;

        for (unsigned int t = 0; t < 5; ++t)
          {
            tensor_function.set_time(t);
            deallog << "Value at p = (0.5,0.5): " << std::endl
                    << tensor_function.value(p)[0] << "   "
                    << tensor_function.value(p)[1] << "   at time t = " << t
                    << std::endl;
          }
      }
    }
  catch (...)
    {
      deallog << "Initialization or Evaluation Failed with dim = 2, rank = 2, "
              << expressions.size() << " expressions, " << variables
              << " as variables." << std::endl;
    }
}
