// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2015 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/array_view.h>
#include <deal.II/base/signaling_nan.h>
#include <deal.II/base/table.h>

#include <boost/container/static_vector.hpp>

#include <array>
#include <deque>
#include <type_traits>

#include "../catch_output.h"

CATCH_TEST_CASE("array_view_01", "[ArrayView]")
{
  std::vector<int> v(10);

  ArrayView<int> a(&v[4], 3); // writable view
  a[2] = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[6] == 42);

  ArrayView<const int> a2(&v[4], 3); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  ArrayView<const int> a3(a); // readable view, converted from 'a'
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_02", "[ArrayView]")
{
  std::vector<int> v(10);

  ArrayView<int> a = make_array_view(v, 4, 3); // writable view
  a[2]             = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[6] == 42);

  ArrayView<const int> a2 = make_array_view(v, 4, 3); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  ArrayView<const int> a3(a); // readable view, converted from 'a'
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_03", "[ArrayView]")
{
  std::vector<int> v(10);

  ArrayView<int> a = make_array_view(v); // writable view
  a[2]             = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[2] == 42);

  ArrayView<const int> a2 = make_array_view(v); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  ArrayView<const int> a3 =
    make_array_view(const_cast<const std::vector<int> &>(v));
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_04", "[ArrayView]")
{
  Table<2, int> v(10, 8);

  ArrayView<int> a = make_array_view(v, 4); // writable view to whole row
  a[2]             = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[4][2] == 42);

  ArrayView<const int> a2 = make_array_view(v, 4); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  // also check a different way of creating a readable view
  ArrayView<const int> a3 =
    make_array_view(const_cast<const Table<2, int> &>(v), 4);
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_05", "[ArrayView]")
{
  Table<2, int> v(8, 10);

  ArrayView<int> a =
    make_array_view(v, 4, 7, 3); // writable view to part of a row
  a[2] = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[4][9] == 42);

  ArrayView<const int> a2 = make_array_view(v, 4, 7, 3); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  // also check a different way of creating a readable view
  ArrayView<const int> a3 =
    make_array_view(const_cast<const Table<2, int> &>(v), 4, 7, 3);
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_06", "[ArrayView]")
{
  std::vector<int> v(10);

  ArrayView<int> a(&v[4], 0);
  ArrayView<int> b = a;
  CATCH_REQUIRE(b.empty());

  ArrayView<int> c(nullptr, 0);
  ArrayView<int> d = c;
  CATCH_REQUIRE(d.empty());
}

namespace
{
  template <typename ElementType>
  void
  const_foo(const ArrayView<const std::vector<ElementType>> &view)
  {
    CATCH_REQUIRE(view[0][0] == 1);
  }

  template <typename ElementType>
  void
  foo(const ArrayView<std::vector<ElementType>> &view)
  {
    CATCH_REQUIRE(view[0][0] == 1);
  }
} // namespace

CATCH_TEST_CASE("array_view_07", "[ArrayView]")
{
  std::vector<std::vector<int>> v(1, std::vector<int>(1, 1));
  // this doesn't work
  // const_foo(make_array_view(v));
  const_foo(make_const_array_view(v));
  foo(make_array_view(v));
  // this doesn't work
  // foo(make_const_array_view(v));
}

namespace
{
  template <typename T>
  constexpr bool
  is_const_reference()
  {
    return std::is_reference_v<T> &&
           std::is_const_v<std::remove_reference_t<T>>;
  }
} // namespace

CATCH_TEST_CASE("array_view_08", "[ArrayView]")
{
  // test for a mutable view of a mutable vector
  {
    std::vector<int> v(10);
    ArrayView<int>   a(&v[4], 3);
    CATCH_REQUIRE(a.begin() == &v[4]);
    CATCH_REQUIRE(a.end() == &v[7]);

    static_assert(std::is_reference_v<decltype(*a.begin())>,
                  "type should be a reference");
    static_assert(std::is_reference_v<decltype(*a.end())>,
                  "type should be a reference");
    static_assert(!is_const_reference<decltype(*a.begin())>(),
                  "type should not be const");
    static_assert(!is_const_reference<decltype(*a.end())>(),
                  "type should not be const");
  }

  // and an immutable view of a mutable vector
  {
    std::vector<int>           v(10);
    const ArrayView<const int> a(&v[4], 3);
    CATCH_REQUIRE(a.begin() == &v[4]);
    CATCH_REQUIRE(a.end() == &v[7]);

    static_assert(is_const_reference<decltype(*a.begin())>(),
                  "type should be const reference");
    static_assert(is_const_reference<decltype(*a.end())>(),
                  "type should be const reference");
  }

  // and an immutable view of an immutable vector
  {
    const std::vector<int>     v(10, 42);
    const ArrayView<const int> a(&v[4], 3);
    CATCH_REQUIRE(a.begin() == &v[4]);
    CATCH_REQUIRE(a.end() == &v[7]);

    static_assert(is_const_reference<decltype(*a.begin())>(),
                  "type should be const reference");
    static_assert(is_const_reference<decltype(*a.end())>(),
                  "type should be const reference");
  }
}

DEAL_II_OUTPUT_TEST_CASE("array_view_09", "[ArrayView]")
{
  deal_II_exceptions::disable_abort_on_exception();

  // test on a built-in array
  {
    int  v[10];
    auto a = make_array_view(std::begin(v) + 1, std::end(v));
    CATCH_REQUIRE(a.begin() == v + 1);
    CATCH_REQUIRE(a.end() == v + sizeof(v) / sizeof(v[0]));
    CATCH_REQUIRE(a.begin() + 2 == &v[3]);
    a[2] = 42;
    CATCH_REQUIRE(v[3] == 42);

    // check that we cannot create a backwards array
    try
      {
        make_array_view(std::end(v), std::begin(v));
      }
    catch (const ExceptionBase &exc)
      {
        deallog << exc.get_exc_name() << std::endl;
      }
  }

  // test on the std::array class template
  {
    std::array<double, 10> v;
    std::fill(v.begin(), v.end(), 42.0);
    const std::array<double, 10> &v2 = v;
    const auto                    a  = make_array_view(v2.begin(), v2.end());
    static_assert(is_const_reference<decltype(*a.begin())>(),
                  "type needs to be const");
    static_assert(is_const_reference<decltype(*a.end())>(),
                  "type needs to be const");

    v[5] = 10;
    CATCH_REQUIRE(a[5] == 10);
  }

  // test for a vector (preserve iterator constness)
  {
    std::vector<double> v(10);
    std::fill(v.begin(), v.end(), 42.0);
    auto a = make_array_view(v.cbegin() + 2, v.cend());
    // a needs to be ArrayView<const double>
    static_assert(!std::is_const_v<decltype(a)>,
                  "a should not be const (but has const value)");
    static_assert(std::is_const_v<decltype(a)::value_type>,
                  "a::value_type needs to be const");
    static_assert(is_const_reference<decltype(*a.begin())>(),
                  "type needs to be const");
    static_assert(is_const_reference<decltype(*a.end())>(),
                  "type needs to be const");
    v[2] = 10.0;
    CATCH_REQUIRE(a[0] == v[2]);
  }

  // test for a (new in boost 1.54) vector class
  {
    boost::container::static_vector<double, 20> v(10);
    std::fill(v.begin(), v.end(), 42.0);

    const auto a = make_array_view(v.cbegin() + 2, v.cend());
    CATCH_REQUIRE(a.size() + 2 == v.size());
    // some older versions of boost (1.57 in particular) do not implement
    // static_vector::cbegin() and static_vector::cend() correctly, so ignore
    // the type checking in that case
#if BOOST_VERSION >= 106200
    // a needs to be const ArrayView<const double>
    static_assert(std::is_const_v<decltype(a)>,
                  "a should not be const (but has const value)");
    static_assert(std::is_const_v<decltype(a)::value_type>,
                  "a::value_type needs to be const");
    static_assert(is_const_reference<decltype(*a.begin())>(),
                  "type needs to be const");
    static_assert(is_const_reference<decltype(*a.end())>(),
                  "type needs to be const");
#endif
    v[2] = 10.0;
    CATCH_REQUIRE(a[0] == v[2]);

    // check that we cannot create a backwards array
    try
      {
        make_array_view(std::end(v), std::begin(v));
      }
    catch (const ExceptionBase &exc)
      {
        deallog << exc.get_exc_name() << std::endl;
      }
      // we only trigger the exception in debug mode
      // just output the expected error message in release mode
      // to make CTest happy
#ifndef DEBUG
    deallog
      << "ExcMessage(\"The beginning of the array view needs to be before the end.\")"
      << std::endl;
    deallog
      << "ExcMessage(\"The beginning of the array view needs to be before the end.\")"
      << std::endl;
#endif
  }

  deallog << "OK" << std::endl;
}

CATCH_TEST_CASE("array_view_10", "[ArrayView]")
{
  // converting a non-const vector to an ArrayView to const or
  // non-const data should work
  {
    std::vector<double>     v(10);
    ArrayView<double>       a1(v);
    ArrayView<const double> a2(v);
    CATCH_REQUIRE(a1.data() == v.data());
    CATCH_REQUIRE(a2.data() == v.data());
  }

  // converting a const vector to an ArrayView to const
  // data should work.
  //
  // converting to an ArrayView<double> will not work
  {
    const std::vector<double> v(10);
    ArrayView<const double>   a2(v);
    CATCH_REQUIRE(a2.data() == v.data());
  }
}

CATCH_TEST_CASE("array_view_11", "[ArrayView]")
{
  {
    std::vector<int> arr = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ArrayView<int>   view(arr); // writable view
    for (auto &el : view)
      ++el;

    int i = 0;
    for (auto &&it = arr.cbegin(); it != arr.cend(); ++it, ++i)
      CATCH_REQUIRE(*it == i + 1);
  }

  {
    std::vector<int>     arr = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const ArrayView<int> view(arr); // writable view
    for (auto &el : view)
      ++el;

    int i = 0;
    for (auto &&it = arr.cbegin(); it != arr.cend(); ++it, ++i)
      CATCH_REQUIRE(*it == i + 1);
  }
}

DEAL_II_OUTPUT_TEST_CASE("array_view_12", "[ArrayView]")
{
  std::vector<int>     arr1 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  ArrayView<int>       view1(arr1);
  ArrayView<const int> view1_const(arr1);

  std::vector<int>     arr2 = {0, 1, 2, 3, 4};
  ArrayView<int>       view2(arr2);
  ArrayView<const int> view2_const(arr2);

  deallog << std::boolalpha;

  deallog << "view1==view1: " << (view1 == view1) << '\n';
  deallog << "view1!=view1: " << (view1 != view1) << '\n';
  deallog << "view1==view1_const: " << (view1 == view1_const) << '\n';
  deallog << "view1!=view1_const: " << (view1 != view1_const) << '\n';
  deallog << "view1==view2: " << (view1 == view2) << '\n';
  deallog << "view1!=view2: " << (view1 != view2) << '\n';
  deallog << "view1==view2_const: " << (view1 == view2_const) << '\n';
  deallog << "view1!=view2_const: " << (view1 != view2_const) << std::endl;

  deallog << "view1_const==view1: " << (view1_const == view1) << '\n';
  deallog << "view1_const!=view1: " << (view1_const != view1) << '\n';
  deallog << "view1_const==view1_const: " << (view1_const == view1_const)
          << '\n';
  deallog << "view1_const!=view1_const: " << (view1_const != view1_const)
          << '\n';
  deallog << "view1_const==view2: " << (view1_const == view2) << '\n';
  deallog << "view1_const!=view2: " << (view1_const != view2) << '\n';
  deallog << "view1_const==view2_const: " << (view1_const == view2_const)
          << '\n';
  deallog << "view1_const!=view2_const: " << (view1_const != view2_const)
          << std::endl;

  deallog << "view2==view1: " << (view2 == view1) << '\n';
  deallog << "view2!=view1: " << (view2 != view1) << '\n';
  deallog << "view2==view1_const: " << (view2 == view1_const) << '\n';
  deallog << "view2!=view1_const: " << (view2 != view1_const) << '\n';
  deallog << "view2==view2: " << (view2 == view2) << '\n';
  deallog << "view2!=view2: " << (view2 != view2) << '\n';
  deallog << "view2==view2_const: " << (view2 == view2_const) << '\n';
  deallog << "view2!=view2_const: " << (view2 != view2_const) << std::endl;

  deallog << "view2_const==view1: " << (view2_const == view1) << '\n';
  deallog << "view2_const!=view1: " << (view2_const != view1) << '\n';
  deallog << "view2_const==view1_const: " << (view2_const == view1_const)
          << '\n';
  deallog << "view2_const!=view1_const: " << (view2_const != view1_const)
          << '\n';
  deallog << "view2_const==view2: " << (view2_const == view2) << '\n';
  deallog << "view2_const!=view2: " << (view2_const != view2) << '\n';
  deallog << "view2_const==view2_const: " << (view2_const == view2_const)
          << '\n';
  deallog << "view2_const!=view2_const: " << (view2_const != view2_const)
          << std::endl;
}

#ifdef DEBUG
namespace
{
  template <typename T>
  void
  check_contiguity(const T &t)
  {
    try
      {
        make_array_view(std::begin(t), std::end(t));
      }
    catch (ExceptionBase &e)
      {
        deallog << e.get_exc_name() << std::endl;
      }
  }
} // namespace

DEAL_II_OUTPUT_TEST_CASE("array_view_13", "[ArrayView]")
{
  deal_II_exceptions::disable_abort_on_exception();

  auto d1  = std::deque<int>(2);
  auto d2  = std::deque<int>(4000);
  int  c[] = {1, 2, 3};
  auto a   = std::array<int, 3>{{1, 2, 3}};
  auto s   = std::string{"Hello world!"};
  auto v   = std::vector<int>{
    1,
    2,
    3,
  };

  deallog << "Testing std::deque<int>(2)" << std::endl;
  check_contiguity(d1);
  deallog << "Testing std::deque<int>(4000)" << std::endl;
  check_contiguity(d2);
  deallog << "Testing int c[3]{1,2,3}" << std::endl;
  check_contiguity(c);
  deallog << "Testing std::array<int, 3> {{ 1,2,3}}" << std::endl;
  check_contiguity(a);
  deallog << "Testing std::string {\"Hello world!\"}" << std::endl;
  check_contiguity(s);
  deallog << "Testing std::vector<int>{1,2,3}" << std::endl;
  check_contiguity(v);
}
#endif

CATCH_TEST_CASE("array_view_14", "[ArrayView]")
{
  std::vector<int> v(10);

  ArrayView<int> a;
  a.reinit(&v[4], 3); // writable view
  a[2] = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[6] == 42);

  ArrayView<const int> a2;
  a2.reinit(&v[4], 3); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  ArrayView<const int> a3(a); // readable view, converted from 'a'
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_15", "[ArrayView]")
{
  int v = 9;

  ArrayView<int> a1(v); // writable view

  CATCH_REQUIRE(a1.size() == 1);
  CATCH_REQUIRE(a1[0] == 9);
  v = 10;
  CATCH_REQUIRE(a1[0] == 10);
  a1[0] = 11;
  CATCH_REQUIRE(a1[0] == 11);

  ArrayView<int> a2(v); // writable view

  CATCH_REQUIRE(a2.size() == 1);
  CATCH_REQUIRE(a2[0] == 11);
}

CATCH_TEST_CASE("array_view_16", "[ArrayView]")
{
  std::array<int, 10> v;

  ArrayView<int> a(&v[4], 3); // writable view
  a[2] = 42;

  CATCH_REQUIRE(a[2] == 42);
  CATCH_REQUIRE(v[6] == 42);

  ArrayView<const int> a2(&v[4], 3); // readable view
  CATCH_REQUIRE(a2[2] == 42);

  ArrayView<const int> a3(a); // readable view, converted from 'a'
  CATCH_REQUIRE(a3[2] == 42);
}

CATCH_TEST_CASE("array_view_17", "[ArrayView]")
{
  int v[10];

  {
    ArrayView<int> a(&v[4], 3); // writable view
    a[2] = 42;

    CATCH_REQUIRE(a[2] == 42);
    CATCH_REQUIRE(v[6] == 42);
  }

  {
    ArrayView<int> a(v); // writable view
    a[1] = 43;

    CATCH_REQUIRE(v[1] == 43);
    CATCH_REQUIRE(a[6] == 42);
  }

  {
    ArrayView<const int> a2(&v[4], 3); // readable view
    CATCH_REQUIRE(a2[2] == 42);
  }

  {
    ArrayView<const int> a2(v); // readable view
    CATCH_REQUIRE(a2[1] == 43);
    CATCH_REQUIRE(a2[6] == 42);
  }
}

CATCH_TEST_CASE("array_view_18", "[ArrayView]")
{
  std::array<int, 10> v;

  {
    ArrayView<int> a(&v[4], 3); // writable view
    a[2] = 42;

    CATCH_REQUIRE(a[2] == 42);
    CATCH_REQUIRE(v[6] == 42);
  }

  {
    ArrayView<int> a = make_array_view(v); // writable view
    a[1]             = 43;

    CATCH_REQUIRE(v[1] == 43);
    CATCH_REQUIRE(a[6] == 42);
  }

  {
    ArrayView<const int> a2(&v[4], 3); // readable view
    CATCH_REQUIRE(a2[2] == 42);
  }

  {
    ArrayView<const int> a2 = make_array_view(v); // readable view
    CATCH_REQUIRE(a2[1] == 43);
    CATCH_REQUIRE(a2[6] == 42);
  }
}

CATCH_TEST_CASE("array_view_19", "[ArrayView]")
{
  AlignedVector<int> v(10, 1.0);

  {
    ArrayView<int> a(&v[4], 3); // writable view
    a[2] = 42;

    CATCH_REQUIRE(a[2] == 42);
    CATCH_REQUIRE(v[6] == 42);
  }

  {
    ArrayView<int> a = make_array_view(v); // writable view
    a[1]             = 43;

    CATCH_REQUIRE(v[1] == 43);
    CATCH_REQUIRE(a[6] == 42);
  }

  {
    ArrayView<const int> a2(&v[4], 3); // readable view
    CATCH_REQUIRE(a2[2] == 42);
  }

  {
    ArrayView<const int> a2 = make_array_view(v); // readable view
    CATCH_REQUIRE(a2[1] == 43);
    CATCH_REQUIRE(a2[6] == 42);
  }

  {
    // writable view on subrange
    ArrayView<int> a2 = make_array_view(v, 1, 7);
    a2[0]             = 44;
    CATCH_REQUIRE(a2[0] == 44);
    CATCH_REQUIRE(a2[5] == 42);
  }

  {
    // readable view on subrange
    ArrayView<const int> a2 = make_array_view(v, 1, 7);
    CATCH_REQUIRE(a2[0] == 44);
    CATCH_REQUIRE(a2[5] == 42);
  }
}

CATCH_TEST_CASE("array_view_20", "[ArrayView]")
{
  std::vector<int> v(10);
  ArrayView<int>   a(v);
  CATCH_REQUIRE(!a.empty());

  std::vector<int> x;
  ArrayView<int>   b(x);
  CATCH_REQUIRE(b.empty());
}

namespace
{
  void
  print_view(const ArrayView<const int> &a)
  {
    deallog << "Size=" << a.size() << std::endl;
    for (const auto &i : a)
      deallog << "  " << i << std::endl;
  }
} // namespace

DEAL_II_OUTPUT_TEST_CASE("array_view_21", "[ArrayView]")
{
  print_view({});
  print_view({1, 2, 3});
}

CATCH_TEST_CASE("array_view_22", "[ArrayView]")
{
  {
    boost::container::small_vector<int, 24> arr = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ArrayView<int> view(arr); // writable view
    for (auto &el : view)
      ++el;

    int i = 0;
    for (auto &&it = arr.cbegin(); it != arr.cend(); ++it, ++i)
      CATCH_REQUIRE(*it == i + 1);
  }

  {
    boost::container::small_vector<int, 24> arr = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const ArrayView<int> view(arr); // writable view
    for (auto &el : view)
      ++el;

    int i = 0;
    for (auto &&it = arr.cbegin(); it != arr.cend(); ++it, ++i)
      CATCH_REQUIRE(*it == i + 1);
  }
}


// Test that is_contiguous works correctly for arrays that contain
// signaling NaNs. In the first version of the is_contiguous() helper
// function, we compared the *objects* pointed to, as opposed to the
// *addresses* of these objects. This required (i) that these objects
// have an operator==, and (ii) that a==a for any object 'a'. The
// latter is not true if 'a' is a double that contains a
// signaling_nan<double>(), and consequently, the is_contiguous()
// function returned false for arrays with such entries.
//
// The failure of the function to recognize that the array elements
// are contiguous led to downstream failures of make_array_view().

CATCH_TEST_CASE("is_contiguous_nan", "[array_view]")
{
  std::vector<double> tmp(2);
  tmp[0] = numbers::signaling_nan<double>();
  tmp[1] = numbers::signaling_nan<double>();
  CATCH_REQUIRE(
    internal::ArrayViewHelper::is_contiguous(tmp.begin(), tmp.end()));
}


// test that is_contiguous works correctly for pointers

CATCH_TEST_CASE("is_contiguous_pointers", "[array_view]")
{
  constexpr int *p = nullptr;
  constexpr int *q = nullptr;

  // the following code would fail if we tried to call the
  // non-constexpr version of the function, so this really must be the
  // pointer overload which we know always returns true
  constexpr bool b = internal::ArrayViewHelper::is_contiguous(p, q);

  CATCH_REQUIRE(b);
}
