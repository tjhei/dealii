// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2014 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/mutable_bind.h>
#include <deal.II/base/point.h>
#include <deal.II/base/scope_exit.h>
#include <deal.II/base/std_cxx20/functional.h>

#include <boost/math/special_functions/erf.hpp>

#include <algorithm>
#include <memory>
#include <tuple>

#include "../catch_output.h"

// when updating BOOST to 1.56 in the summer of 2014, we thought we
// could get rid of BOOST.fusion. but this doesn't work for some users
// since boost/math/special_functions/erf.hpp uses it. this test is a
// reminder that we can't do this again in the future
CATCH_TEST_CASE("boost_fusion", "[cpp_utilities]")
{
  CATCH_REQUIRE(std::abs(boost::math::erf(0.5) - 0.520500) <= 1e-6);
}

namespace dynamic_unique_cast
{
  // test dynamic_unique_cast

  class B
  {
  public:
    virtual ~B()
    {}
  };

  class D : public B
  {};

  void
  test()
  {
    // Create a pointer to D
    std::unique_ptr<D> d = std::make_unique<D>();

    // See that we can successfully downcast to B
    std::unique_ptr<B> b = Utilities::dynamic_unique_cast<B>(std::move(d));

    // Ownership now rests with b, but it's still a D. Verify this:
    CATCH_REQUIRE(d.get() == nullptr);
    CATCH_REQUIRE(b.get() != nullptr);
    CATCH_REQUIRE(dynamic_cast<D *>(b.get()) != nullptr);

    // Check that we can again upcast to D:
    std::unique_ptr<D> dd = Utilities::dynamic_unique_cast<D>(std::move(b));

    // Ownership now rests with b, but it's still a D. Verify this:
    CATCH_REQUIRE(b.get() == nullptr);
    CATCH_REQUIRE(dd.get() != nullptr);
  }

  void
  invalid_test()
  {
    // Create a pointer to B
    std::unique_ptr<B> b = std::make_unique<B>();

    // Check that we can indeed not upcast to D:
    CATCH_REQUIRE_THROWS_AS(Utilities::dynamic_unique_cast<D>(std::move(b)),
                            std::bad_cast);
  }

  CATCH_TEST_CASE("dynamic_unique_cast", "[cpp_utilities]")
  {
    test();
    invalid_test();
  }
} // namespace dynamic_unique_cast

namespace mutable_bind_01
{
  // test the implementation of the Utilities::mutable_bind function

  void
  example_function(const Point<2> &p, const double &d, const unsigned int i = 3)
  {
    deallog << "P: " << p << ", d: " << d << ", i: " << i << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("mutable_bind_01", "[cpp_utilities]")
  {
    auto exp = Utilities::mutable_bind(example_function);
    exp();

    exp.set_arguments(std::make_tuple(Point<2>(.5, .5), 2.0, 3));
    exp();

    exp.parse_arguments("2.0 , 2.0 : 1.0 : 4");
    exp();

    exp.set_arguments(Point<2>(.3, .3), 2.0, 5);
    exp();

    auto exp1 =
      Utilities::mutable_bind(example_function, Point<2>(.8, .8), 4.0, 10);
    exp1();
  }
} // namespace mutable_bind_01

namespace mutable_bind_02
{
  // test the implementation of the Utilities::mutable_bind function. Make
  // sure it works for std::function objects.

  void
  example_function(const Point<2> &p, const double &d, const unsigned int i = 3)
  {
    deallog << "P: " << p << ", d: " << d << ", i: " << i << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("mutable_bind_02", "[cpp_utilities]")
  {
    Point<2> p(.1, .1);

    std::function<void(const double, const unsigned int)> reduced_function =
      [&p](const double d, const unsigned int i) { example_function(p, d, i); };

    auto exp = Utilities::mutable_bind(reduced_function);
    exp();

    exp.set_arguments(std::make_tuple(2.0, 3));
    exp();

    exp.parse_arguments("1.0 : 4");
    exp();

    exp.set_arguments(2.0, 5);
    exp();

    auto exp1 = Utilities::mutable_bind(reduced_function, 4.0, 10);
    exp1();
  }
} // namespace mutable_bind_02

namespace scope_exit_01
{
  // Check that ScopeExit works in both regular return statements and
  // via `throw` statements.

  void
  f1()
  {
    ScopeExit s(
      []() { deallog << "Exiting function regularly." << std::endl; });

    return;
  }

  void
  f2()
  {
    ScopeExit s(
      []() { deallog << "Exiting function via throw." << std::endl; });

    throw 123;
  }

  void
  f3()
  {
    ScopeExit s(
      []() { deallog << "Exiting function regularly." << std::endl; });

    try
      {
        throw 123;
      }
    catch (...)
      {
        // just eat the exception and return regularly
        deallog << "Caught exception. Making it go away." << std::endl;
      }
  }

  DEAL_II_OUTPUT_TEST_CASE("scope_exit_01", "[cpp_utilities]")
  {
    f1();

    try
      {
        f2();
      }
    catch (int i)
      {
        deallog << "Caught int=" << i << std::endl;
      }

    f3();
  }
} // namespace scope_exit_01

namespace stdcxx14_constexpr_min_max
{
  // test the implementation of theh constexpr min/max functions
  // in case deal.II is compiled with C++14 support, we only test
  // the STL.

  constexpr bool
  comp(const int &a, const int &b)
  {
    return b < a;
  }

  DEAL_II_OUTPUT_TEST_CASE("stdcxx14_constexpr_min_max", "[cpp_utilities]")
  {
    constexpr int max_1 = std::max(0, 1);
    deallog << max_1 << std::endl;
    constexpr int max_2 = std::max(3, 2, comp);
    deallog << max_2 << std::endl;

    constexpr int min_1 = std::min(1, 2);
    deallog << min_1 << std::endl;
    constexpr int min_2 = std::min(1, 2, comp);
    deallog << min_2 << std::endl;

    deallog << "OK" << std::endl;
  }
} // namespace stdcxx14_constexpr_min_max

namespace unique_ptr_01
{
  // counter for how many objects of type X there are
  int counter = 0;

  struct X
  {
    X()
    {
      ++counter;
    }

    X(const X &)
    {
      ++counter;
    }

    ~X()
    {
      --counter;
    }
  };

  CATCH_TEST_CASE("unique_ptr_01", "[cpp_utilities]")
  {
    // test with plain new/delete
    {
      CATCH_REQUIRE(counter == 0);
      {
        X *p = new X;
        CATCH_REQUIRE(counter == 1);
        delete p;
      }
      CATCH_REQUIRE(counter == 0);
    }

    // test with plain unique_ptr
    {
      CATCH_REQUIRE(counter == 0);
      {
        std::unique_ptr<X> p(new X);
        CATCH_REQUIRE(counter == 1);
      }
      CATCH_REQUIRE(counter == 0);
    }

    // test with plain unique_ptr, but also copy stuff. this only works
    // with move constructors, so test only in C++11 mode
    {
      CATCH_REQUIRE(counter == 0);
      {
        std::unique_ptr<X> p(new X);
        CATCH_REQUIRE(counter == 1);

        std::unique_ptr<X> q = std::move(p);
        CATCH_REQUIRE(counter == 1);
      }
      CATCH_REQUIRE(counter == 0);
    }
  }
} // namespace unique_ptr_01


namespace test_mutable_bind_03
{
  // test the implementation of the Utilities::mutable_bind function with
  // std::bind objects

  void
  example_function(const Point<2> &p, const double &d, const unsigned int i = 3)
  {
    deallog << "P: " << p << ", d: " << d << ", i: " << i << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("mutable_bind_03", "[cpp_utilities]")
  {
    const Point<2> p(1, 2);

    Utilities::MutableBind<void, double, unsigned int> exp = {
      std::bind(example_function,
                std::cref(p),
                std::placeholders::_1,
                std::placeholders::_2),
      {}};

    exp();
    exp.set_arguments(3.0, 4);
    exp();
  }
} // namespace test_mutable_bind_03


namespace test_mutable_bind_04
{
  // test the implementation of the Utilities::mutable_bind function with
  // std::bind objects and std::cref

  void
  example_function(const Point<2> &p, const double &d, const unsigned int i = 3)
  {
    deallog << "P: " << p << ", d: " << d << ", i: " << i << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("mutable_bind_04", "[cpp_utilities]")
  {
    const Point<2> p(1, 2);
    const Point<2> p2(2, 3);

    Utilities::MutableBind<void,
                           std::reference_wrapper<const Point<2>>,
                           double,
                           unsigned int>
      exp(std::bind(example_function,
                    std::placeholders::_1,
                    std::placeholders::_2,
                    std::placeholders::_3),
          std::cref(p),
          3.0,
          4);

    exp.set_arguments(std::cref(p), 3.0, 4);
    exp(); // executes example_function(p, 3.0, 4);
    exp.set_arguments(std::cref(p2), 4.0, 5);
    exp(); // executes example_function(p2, 4.0, 5);
  }
} // namespace test_mutable_bind_04


namespace test_std_cxx20_functional
{
  namespace
  {
    //! Helper type which is move-only.
    struct MoveOnly
    {
      explicit MoveOnly(int i)
        : i{i}
      {}

      MoveOnly(const MoveOnly &)     = delete;
      MoveOnly(MoveOnly &&) noexcept = default;

      MoveOnly &
      operator=(const MoveOnly &) = delete;
      MoveOnly &
      operator=(MoveOnly &&) = default;

      ~MoveOnly() = default;

      int i;
    };


    // use an interesting signature with move-only types to test that perfect
    // forwarding works correctly
    void
    evaluate(
      const std::function<int(double, const MoveOnly &, MoveOnly &&)> &fn)
    {
      double   d{0.0};
      MoveOnly m1{1};
      MoveOnly m2{2};
      fn(d, m1, std::move(m2));
    }

    //! Test class which creates callable member functions and passes them to
    //! evaluate()
    class Test
    {
    public:
      void
      run()
      {
        auto f = std_cxx20::bind_front(&Test::member, this);
        f(0.0, MoveOnly{1}, MoveOnly{2});
        evaluate(std_cxx20::bind_front(&Test::member, this));
        evaluate(std_cxx20::bind_front(&Test::const_member, this));
      }

      void
      run_const() const
      {
        evaluate(std_cxx20::bind_front(&Test::const_member, this));
      }

    private:
      int
      member(double d, const MoveOnly &ref, const MoveOnly &mov)
      {
        deallog << d << " " << ref.i << " " << mov.i << std::endl;
        return 0;
      }

      int
      const_member(double d, const MoveOnly &ref, MoveOnly &&mov) const
      {
        deallog << d << " " << ref.i << " " << mov.i << std::endl;
        return 0;
      }
    };


    void
    f(int a, double b)
    {
      deallog << a << " "
              << " " << b << std::endl;
    }

    void
    f2(int a, MoveOnly &&b)
    {
      deallog << a << " "
              << " " << b.i << std::endl;
    }

  } // namespace

  DEAL_II_OUTPUT_TEST_CASE("std_cxx20_functional", "[cpp_utilities]")
  {
    Test test{};
    test.run();
    test.run_const();

    std_cxx20::bind_front(f)(1, 2.0);
    std_cxx20::bind_front(f2, 1)(MoveOnly{2});
  }
} // namespace test_std_cxx20_functional
