// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2012 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/table.h>

#include <atomic>
#include <deque>
#include <string>
#include <vector>

#include "../catch_output.h"

// test for AlignedVector<unsigned int> which tests the basic stuff in the
// aligned vector
DEAL_II_OUTPUT_TEST_CASE("aligned_vector_01", "[aligned_vector]")
{
  using VEC = AlignedVector<unsigned int>;
  VEC a(4);
  deallog << "Constructor: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a[2] = 1;
  a.push_back(5);
  a.push_back(42);

  VEC b(a);
  b.push_back(27);
  a.insert_back(b.begin(), b.end());

  // Check the range constructor with and without conversion.
  {
    VEC c(b.begin(), b.end());
    AssertThrow(c == b, ExcInternalError());

    std::vector<int> temp(b.begin(), b.end());
    VEC              d(temp.begin(), temp.end());
    AssertThrow(c == d, ExcInternalError());
  }

  // Check the range constructor with a random-access iterator which is not
  // contiguous
  {
    // Use a large enough deque to guarantee that we have multiple blocks
    std::deque<unsigned int> temp(8192);
    std::iota(temp.begin(), temp.end(), 0u);

    VEC e(temp.begin(), temp.end());
    AssertThrow(std::equal(e.begin(), e.end(), temp.begin()),
                ExcInternalError());
  }

  // Also check large insertions for equality and iterator position
  {
    std::deque<unsigned int> temp(8192);
    std::iota(temp.begin(), temp.end(), 0u);

    VEC        f(temp.begin(), temp.begin() + temp.size() / 4);
    const auto it0 =
      f.insert(f.end(), temp.begin() + temp.size() / 2, temp.end());
    AssertThrow(static_cast<std::size_t>(it0 - f.begin()) == temp.size() / 4,
                ExcInternalError());
    AssertThrow(*it0 == temp[temp.size() / 2], ExcInternalError());
    AssertThrow(*(it0 - 1) == temp[temp.size() / 4 - 1], ExcInternalError());
    AssertThrow(f.back() == temp.back(), ExcInternalError());

    const auto it1 = f.insert(f.begin() + temp.size() / 4,
                              temp.begin() + temp.size() / 4,
                              temp.begin() + temp.size() / 2);
    AssertThrow(static_cast<std::size_t>(it1 - f.begin()) == temp.size() / 4,
                ExcInternalError());
    AssertThrow(*it1 == temp[temp.size() / 4], ExcInternalError());
    AssertThrow(std::equal(f.begin(), f.end(), temp.begin()),
                ExcInternalError());
  }

  deallog << "back Insertion: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  {
    AlignedVector<unsigned short> temp(4);
    std::fill(temp.begin(), temp.end(), 42u);
    a.insert(a.begin() + 4, temp.begin(), temp.end());
  }
  deallog << "Insertion at position 4: ";

  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  deallog << "Memory Shrinking: ";
  deallog << a.memory_consumption() << " to ";
  a.resize(4);
  a.shrink_to_fit();
  deallog << a.memory_consumption() << std::endl;
  deallog << "Shrinking: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a.reserve(100);
  deallog << "Reserve: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a = b;
  deallog << "Assignment: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  // check setting elements for large vectors
  a.resize(0);
  a.resize(100000, 1);
  deallog << "Check large initialization: ";
  for (unsigned int i = 0; i < 100000; ++i)
    AssertDimension(a[i], 1);
  deallog << "OK" << std::endl;

  // check resize for large vectors
  deallog << "Check large resize: ";
  a.resize(200000, 2);
  a.resize(400000);
  for (unsigned int i = 0; i < 100000; ++i)
    AssertDimension(a[i], 1);
  for (unsigned int i = 100000; i < 200000; ++i)
    AssertDimension(a[i], 2);
  for (unsigned int i = 200000; i < 400000; ++i)
    AssertDimension(a[i], 0);
  deallog << "OK" << std::endl;
}

namespace aligned_vector_02
{
  // test for AlignedVector<AlignedVector<unsigned int> >

  using VEC    = AlignedVector<unsigned int>;
  using VECVEC = AlignedVector<VEC>;
  void
  print_vec(VECVEC &v)
  {
    for (unsigned int i = 0; i < v.size(); ++i)
      {
        deallog << '[';
        for (unsigned int j = 0; j < v[i].size(); ++j)
          deallog << v[i][j] << ' ';
        deallog << ']';
      }
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_02", "[aligned_vector]")
  {
    using VEC = AlignedVector<unsigned int>;
    VEC a(4);
    a[0] = 2;
    a[1] = 1;
    a[2] = 42;
    VECVEC v(2);
    deallog << "Constructor: ";
    print_vec(v);

    v[0] = a;
    v[1] = a;

    deallog << "Assignment: ";
    print_vec(v);

    VECVEC w(v);
    deallog << "Assignment vector: ";
    print_vec(w);
    deallog << "Data consistency after assignment: ";
    print_vec(v);

    a[1] = 41;
    a.push_back(100);
    v.push_back(a);
    deallog << "Insertion: ";
    print_vec(v);

    v.resize(1);
    deallog << "Shrinking: ";
    print_vec(v);

    v.reserve(100);
    deallog << "Reserve: ";
    print_vec(v);

    v.resize(10);
    deallog << "Resize: ";
    print_vec(v);

    v.resize(0);
    deallog << "Clear: ";
    print_vec(v);
  }
} // namespace aligned_vector_02

// test for AlignedVector<bool>
DEAL_II_OUTPUT_TEST_CASE("aligned_vector_03", "[aligned_vector]")
{
  using VEC = AlignedVector<bool>;
  VEC a(4);
  deallog << "Constructor: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a[2] = true;
  a.push_back(true);
  a.push_back(false);

  VEC b(a);
  b.push_back(true);
  a.insert_back(b.begin(), b.end());

  deallog << "Insertion: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a.resize(4);
  deallog << "Shrinking: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a.reserve(100);
  deallog << "Reserve: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a = b;
  deallog << "Assignment: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  // check setting elements for large vectors
  a.resize(0);
  a.resize(100000, true);
  deallog << "Check large initialization: ";
  for (unsigned int i = 0; i < 100000; ++i)
    AssertDimension(a[i], true);
  deallog << "OK" << std::endl;

  // check resize for large vectors
  deallog << "Check large resize: ";
  a.resize(200000, false);
  a.resize(400000, true);
  for (unsigned int i = 0; i < 100000; ++i)
    AssertDimension(a[i], true);
  for (unsigned int i = 100000; i < 200000; ++i)
    AssertDimension(a[i], false);
  for (unsigned int i = 200000; i < 400000; ++i)
    AssertDimension(a[i], true);
  deallog << "OK" << std::endl;
}

namespace aligned_vector_04
{
  // check that AlignedVector::fill() does correctly call the destructor and
  // constructor on a complicated class

  // NOTE: The number of calls to the constructor/destructor depends on the
  // actual implementation of AlignedVector. When that is changed, this test
  // will typically fail even if the implementation in AlignedVector is
  // otherwise correct. When adjusting the output, make sure to check this test
  // with valgrind.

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

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_04", "[aligned_vector]")
  {
    AlignedVector<Function> vec;
    vec.resize(2);
    vec[1].do_test();
    vec[0].do_test();
    vec[0].do_test();
    vec.fill(Function());
    vec.resize(1);
    vec[0].do_test();
    vec.resize(3);
    vec[0].do_test();
    vec.fill(Function());
    vec[0].do_test();
  }
} // namespace aligned_vector_04

namespace aligned_vector_05
{
  // test for AlignedVector::push_back

  // dummy class without default constructor
  class foo
  {
  public:
    foo(const unsigned int a)
      : vec(1, a)
    {}
    foo(const foo &bar)
      : vec(bar.vec)
    {}
    foo &
    operator=(const foo &bar)
    {
      vec = bar.vec;
      return *this;
    }

    unsigned int
    element() const
    {
      return vec[0];
    }

  private:
    AlignedVector<unsigned int> vec;
  };

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_05", "[aligned_vector]")
  {
    AlignedVector<foo> vec;
    vec.push_back(foo(3));
    vec.resize(2, foo(6));
    deallog << vec[0].element() << ' ' << vec[1].element() << std::endl;
    vec[1] = foo(13);
    deallog << vec[0].element() << ' ' << vec[1].element() << std::endl;
    vec.reserve(3);
    deallog << vec[0].element() << ' ' << vec[1].element() << std::endl;
  }
} // namespace aligned_vector_05

// Test for AlignedVector<AlignedVector<unsigned int> >, which
// uncovered a difficult-to-track bug in the move assignment operator
// related to the destruction of element objects.
DEAL_II_OUTPUT_TEST_CASE("aligned_vector_07", "[aligned_vector]")
{
  AlignedVector<unsigned int> a(1);
  a[0] = 42;

  AlignedVector<AlignedVector<unsigned int>> v(1);
  v[0] = a;

  deallog << "Resizing..." << std::endl;
  v.resize(2);
  a[0] = 932;
  v[1] = a;

  deallog << "Shrinking..." << std::endl;
  v.resize(1);

  deallog << "Checking: size=" << v[0].size() << ", element=" << v[0][0]
          << std::endl;

  deallog << "Clearing..." << std::endl;
  v.clear();

  deallog << "OK" << std::endl;
}

namespace aligned_vector_08
{
  // Test AlignedVector::insert() when called repeatedly: it should reuse the
  // existing capacity and only reallocate a logarithmic number of times, rather
  // than reallocating (and moving the whole array) on every call. Also check
  // correctness against std::vector for trivially and non-trivially copyable
  // types, for different insertion positions, and for different iterator types.

  // A non-trivially copyable type that tracks the number of live objects so
  // that we can detect leaks and double destructions. AlignedVector moves and
  // copies large arrays in parallel, so the counter has to be atomic.
  struct Tracked
  {
    static std::atomic<int> n_alive;

    Tracked(const int v = 0)
      : value(std::to_string(v))
    {
      ++n_alive;
    }

    Tracked(const Tracked &other)
      : value(other.value)
    {
      ++n_alive;
    }

    Tracked(Tracked &&other) noexcept
      : value(std::move(other.value))
    {
      ++n_alive;
    }

    Tracked &
    operator=(const Tracked &) = default;

    ~Tracked()
    {
      --n_alive;
    }

    bool
    operator==(const Tracked &other) const
    {
      return value == other.value;
    }

    std::string value;
  };

  std::atomic<int> Tracked::n_alive = 0;

  template <typename T>
  void
  check_equal(const AlignedVector<T> &a, const std::vector<T> &b)
  {
    AssertThrow(a.size() == b.size(), ExcInternalError());
    for (std::size_t i = 0; i < b.size(); ++i)
      AssertThrow(a[i] == b[i], ExcInternalError());
  }

  template <typename T>
  void
  test_repeated_insert()
  {
    const unsigned int n = 10000;

    // insert at the end, one element at a time
    {
      AlignedVector<T> a;
      std::vector<T>   b;
      unsigned int     n_reallocations = 0;
      for (unsigned int i = 0; i < n; ++i)
        {
          const T    value(i);
          const auto old_data = a.data();
          const auto it       = a.insert(a.end(), &value, &value + 1);
          b.insert(b.end(), value);
          AssertThrow(it == a.end() - 1, ExcInternalError());
          if (a.data() != old_data)
            ++n_reallocations;
        }
      check_equal(a, b);
      deallog << "insert at end: size " << a.size()
              << ", few reallocations: " << (n_reallocations <= 20)
              << std::endl;
    }

    // insert at the front and in the middle, one and several elements at a
    // time
    {
      AlignedVector<T> a;
      std::vector<T>   b;
      for (unsigned int i = 0; i < 500; ++i)
        {
          const T    values[3] = {T(i), T(i + 1000), T(i + 2000)};
          const auto n_values  = 1 + i % 3;

          auto it = a.insert(a.begin(), values, values + n_values);
          b.insert(b.begin(), values, values + n_values);
          AssertThrow(it == a.begin(), ExcInternalError());

          const auto offset = a.size() / 2;
          it = a.insert(a.begin() + offset, values, values + n_values);
          b.insert(b.begin() + offset, values, values + n_values);
          AssertThrow(it == a.begin() + offset, ExcInternalError());
        }
      check_equal(a, b);
      deallog << "insert at front and middle: size " << a.size() << std::endl;
    }

    // insert ranges from other containers: pointers into another AlignedVector
    // and iterators of a std::vector
    {
      AlignedVector<T> a;
      std::vector<T>   b;
      AlignedVector<T> other;
      std::vector<T>   other_std;
      for (unsigned int i = 0; i < 8; ++i)
        {
          other.push_back(T(100 + i));
          other_std.push_back(T(200 + i));
        }
      for (unsigned int i = 0; i < 50; ++i)
        {
          const auto offset = a.size() / 3;
          a.insert(a.begin() + offset, other.begin(), other.end());
          b.insert(b.begin() + offset, other.begin(), other.end());
          a.insert(a.begin() + offset, other_std.begin() + 2, other_std.end());
          b.insert(b.begin() + offset, other_std.begin() + 2, other_std.end());
        }
      check_equal(a, b);
      deallog << "insert from other containers: size " << a.size() << std::endl;
    }

    // inserting an empty range should do nothing
    {
      AlignedVector<T>     a(3);
      const std::vector<T> empty;
      const auto           old_data = a.data();
      const auto it = a.insert(a.begin() + 1, empty.begin(), empty.end());
      AssertThrow(it == a.begin() + 1, ExcInternalError());
      AssertThrow(a.size() == 3, ExcInternalError());
      AssertThrow(a.data() == old_data, ExcInternalError());
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_08", "[aligned_vector]")
  {
    deallog << "unsigned int" << std::endl;
    test_repeated_insert<unsigned int>();

    deallog << "Tracked" << std::endl;
    test_repeated_insert<Tracked>();
    deallog << "live objects: " << Tracked::n_alive.load() << std::endl;
  }
} // namespace aligned_vector_08

namespace aligned_vector_data
{
  // test AlignedVector::data

  template <typename Container>
  void
  test_array_empty(Container &array)
  {
    CATCH_REQUIRE(array.begin() == array.end());
    CATCH_REQUIRE(array.end() == array.data());
    CATCH_REQUIRE(array.data() == nullptr);
  }

  template <typename Container>
  void
  test_array_single(Container &array)
  {
    CATCH_REQUIRE(array.begin() + 1 == array.end());
    CATCH_REQUIRE(array.end() - 1 == array.data());
    CATCH_REQUIRE(array.data() == &array[0]);
  }

  template <typename T>
  void
  test()
  {
    AlignedVector<T>        array;
    const AlignedVector<T> &const_array = array;
    test_array_empty(array);
    test_array_empty(const_array);

    array.push_back(T{});
    test_array_single(array);
    test_array_single(const_array);
  }

  CATCH_TEST_CASE("aligned_vector_data", "[aligned_vector]")
  {
    test<int>();
    test<long double>();
    test<AlignedVector<double>>();
  }
} // namespace aligned_vector_data

namespace aligned_vector_memory_01
{
  // Test AlignedVector. This class does some complex data management,
  // explicitly allocating objects with placement-new expressions and
  // explicitly releasing memory. Make sure this is all works as
  // expected.

  int object_number     = 0;
  int objects_destroyed = 0;

  class C
  {
  public:
    C()
    {
      object_number = ::aligned_vector_memory_01::object_number++;
      deallog << "Default constructor. Object number " << object_number
              << std::endl;
    }

    C(const C &c)
    {
      object_number = ::aligned_vector_memory_01::object_number++;
      deallog << "copy constructor from " << c.object_number
              << ". Object number " << object_number << std::endl;
    }

    C(const C &&c)
    {
      object_number = ::aligned_vector_memory_01::object_number++;
      deallog << "move constructor from " << c.object_number
              << ". Object number " << object_number << std::endl;
    }

    ~C()
    {
      deallog << "destructor. Object number " << object_number << std::endl;
      ++objects_destroyed;
    }

    template <typename Archive>
    void
    serialize(Archive &ar, const unsigned int)
    {
      ar & object_number;
    }

  private:
    unsigned int object_number;
  };

  void
  test()
  {
    {
      deallog << "Check 1:" << std::endl;
      AlignedVector<C> v(2);
    }

    {
      deallog << "Check 2:" << std::endl;
      AlignedVector<C> v(2);
      v.resize(0);
    }

    {
      deallog << "Check 3:" << std::endl;
      AlignedVector<C> v(2);
      v.resize(1);
      v.resize(3);
    }
  }

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_memory_01", "[aligned_vector]")
  {
    test();

    deallog << "Objects created: " << object_number << std::endl;
    deallog << "Objects destroyed: " << objects_destroyed << std::endl;
  }
} // namespace aligned_vector_memory_01

namespace aligned_vector_memory_02
{
  // Check for a bug in memory management in class Table (which uses
  // AlignedVector) that had crept in at some point.

  int object_number     = 0;
  int objects_destroyed = 0;

  class C
  {
  public:
    C()
    {
      object_number = ::aligned_vector_memory_02::object_number++;
      deallog << "default constructor. Object number " << object_number
              << std::endl;
    }

    C(const C &c)
    {
      object_number = ::aligned_vector_memory_02::object_number++;
      deallog << "copy constructor from " << c.object_number
              << ". Object number " << object_number << std::endl;
    }

    C(const C &&c)
    {
      object_number = ::aligned_vector_memory_02::object_number++;
      deallog << "move constructor from " << c.object_number
              << ". Object number " << object_number << std::endl;
    }

    C &
    operator=(const C &c)
    {
      deallog << "copy operator called for " << object_number << " <- "
              << c.object_number << std::endl;
      return *this;
    }

    C &
    operator=(const C &&c)
    {
      deallog << "move operator called for " << object_number
              << " <- std::move(" << c.object_number << ')' << std::endl;
      return *this;
    }

    ~C()
    {
      deallog << "destructor. Object number " << object_number << std::endl;
      ++objects_destroyed;
    }

  private:
    unsigned int object_number;
  };

  void
  test()
  {
    deallog << "---- Creating outer table" << std::endl;
    Table<1, C> table(1);

    // Copy the object, then destroy the copy again.
    {
      deallog << "---- Cloning outer table" << std::endl;
      Table<1, C> x(table);
      deallog << "---- Destroying the clone" << std::endl;
    }

    deallog << "---- Destroying the source table" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("aligned_vector_memory_02", "[aligned_vector]")
  {
    test();

    deallog << "Objects created: " << object_number << std::endl;
    deallog << "Objects destroyed: " << objects_destroyed << std::endl;
  }
} // namespace aligned_vector_memory_02

// test for C++11 move operations on AlignedVector<unsigned int>
DEAL_II_OUTPUT_TEST_CASE("aligned_vector_move", "[aligned_vector]")
{
  using VEC = AlignedVector<unsigned int>;

  VEC a(4, 2);

  deallog << "Size: " << a.size() << std::endl;

  VEC b = std::move(a);

  deallog << "Size of new VEC: " << b.size() << std::endl;
  deallog << "Size of moved VEC: " << a.size() << std::endl;

  deallog << "Contents of new VEC: ";
  for (unsigned int i = 0; i < b.size(); ++i)
    deallog << b[i] << ' ';
  deallog << std::endl;

  a.resize(6, 42);

  deallog << "Size of moved VEC after resize: " << a.size() << std::endl;

  deallog << "Contents of new VEC: ";
  for (unsigned int i = 0; i < a.size(); ++i)
    deallog << a[i] << ' ';
  deallog << std::endl;

  a = std::move(b);

  deallog << "Size of move-assigned VEC: " << a.size() << std::endl;
  deallog << "Size of moved VEC: " << b.size() << std::endl;
}

// Make sure that we don't get into trouble for a vector that is empty
// -- the AlignedVector class uses a custom deleter that aborts if the
// object is not storing any data, but this deleter should not be
// called in that case.
CATCH_TEST_CASE("aligned_vector_06", "[aligned_vector]")
{
  {
    AlignedVector<int> i;

    CATCH_REQUIRE(i.empty());
  }

  {
    AlignedVector<int> i;
    i.resize(0); // Do not allocate any elements here either

    CATCH_REQUIRE(i.empty());
  }

  {
    AlignedVector<int> i(0);

    CATCH_REQUIRE(i.empty());
  }
}
