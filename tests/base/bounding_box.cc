// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2017 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/bounding_box_data_out.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/point.h>
#include <deal.II/base/std_cxx20/iota_view.h>
#include <deal.II/base/utilities.h>

#include <deal.II/boost_adaptors/bounding_box.h>
#include <deal.II/boost_adaptors/point.h>

#include <deal.II/numerics/rtree.h>

#include <iostream>
#include <vector>

#include "../catch_output.h"

namespace bounding_box_1
{
  // test for BoundingBox<unsigned int spacedim> which test basic stuff:
  // creation in various dimensions and checking for points inside

  template <int spacedim>
  void
  test_bounding_box()
  {
    BoundingBox<spacedim> a;
    deallog << "Empty constructor: " << std::endl;
    deallog << a.get_boundary_points().first << std::endl;
    deallog << a.get_boundary_points().second << std::endl;

    std::pair<Point<spacedim>, Point<spacedim>> boundaries;

    for (int i = 0; i < spacedim; ++i)
      {
        boundaries.first[i]  = 0.2 - i * 0.2;
        boundaries.second[i] = 0.8 + i * 0.8;
      }

    BoundingBox<spacedim> b(boundaries);
    deallog << "Boundary points: " << std::endl;
    deallog << b.get_boundary_points().first << std::endl;
    deallog << b.get_boundary_points().second << std::endl;

    deallog << "Boundary points are inside: "
            << b.point_inside(boundaries.first) << ' '
            << b.point_inside(boundaries.second) << std::endl;

    std::vector<Point<spacedim>> test_points;

    // To guarantee points are inside we take a convex combination
    double c;
    for (int t = 0; t < 5; ++t)
      {
        Point<spacedim> test_pt;
        c = (1 + t) / 5.0;
        for (unsigned int i = 0; i < spacedim; ++i)
          test_pt[i] = boundaries.first[i] * c + boundaries.second[i] * (1 - c);

        test_points.push_back(test_pt);
      }

    deallog << "Points inside: " << std::endl;
    for (unsigned int i = 0; i < test_points.size(); ++i)
      deallog << test_points[i]
              << " is inside: " << b.point_inside(test_points[i]) << std::endl;

    deallog << std::endl;

    // Verify that we get the same box when we use all those points together
    {
      test_points.push_back(boundaries.first);
      test_points.push_back(boundaries.second);

      BoundingBox<spacedim> b2(test_points);
      deallog << "Boxes should be equal : " << (b2 == b) << std::endl;
    }

    test_points.clear();

    // To create outside points we take a non-convex combination
    for (int t = 0; t < 5; ++t)
      {
        Point<spacedim> test_pt;
        c = (1 + t) * 2.5;
        if (t % 2 == 0)
          c = -c; // Changing the sign sometimes..
        for (unsigned int i = 0; i < spacedim; ++i)
          test_pt[i] = boundaries.first[i] * c + boundaries.second[i] * c;

        test_points.push_back(test_pt);
      }

    deallog << "Points outside:" << std::endl;
    for (unsigned int i = 0; i < test_points.size(); ++i)
      deallog << test_points[i]
              << " is inside: " << b.point_inside(test_points[i]) << std::endl;

    // Similarly, verify that we get different boxes since some points are
    // outside:
    {
      BoundingBox<spacedim> b2(test_points);
      deallog << "Boxes should not be equal : " << (b2 != b) << std::endl;
    }
    deallog << std::endl;

    // Initialize box with point
    {
      Point<spacedim> p;
      for (unsigned int i = 0; i < spacedim; ++i)
        p[i] = i + 1;

      BoundingBox<spacedim> b(p);
      deallog << "Boundary points: " << std::endl;
      deallog << b.get_boundary_points().first << std::endl;
      deallog << b.get_boundary_points().second << std::endl;
    }
    deallog << std::endl;

    // Initialize box with box
    {
      BoundingBox<spacedim> bb(b);
      deallog << "Boundary points: " << std::endl;
      deallog << bb.get_boundary_points().first << std::endl;
      deallog << bb.get_boundary_points().second << std::endl;
    }
    deallog << std::endl;

    // Initialize box with box
    {
      BoundingBox<spacedim> bb;
      bb = b;
      deallog << "Boundary points: " << std::endl;
      deallog << bb.get_boundary_points().first << std::endl;
      deallog << bb.get_boundary_points().second << std::endl;
    }
    deallog << std::endl;
  }

  void
  test_unitary()
  {
    std::pair<Point<3>, Point<3>> boundaries;

    for (int i = 0; i < 3; ++i)
      {
        boundaries.second[i] = 1.0;
      }

    BoundingBox<3> b(boundaries);
    deallog << "Boundary points:" << std::endl;
    deallog << b.get_boundary_points().first << std::endl;
    deallog << b.get_boundary_points().second << std::endl;

    Point<3> p1(1.0, 0, 0);
    Point<3> p2(0, 1.0, 0);
    Point<3> p3(0, 0, 1.0);

    deallog << "Checking if all vertices are inside: "
            << b.point_inside(boundaries.first) << ' '
            << b.point_inside(boundaries.second) << std::endl;

    deallog << b.point_inside(p1) << ' ' << b.point_inside(p2) << ' '
            << b.point_inside(p3) << ' ' << b.point_inside(p1 + p2) << ' '
            << b.point_inside(p2 + p3) << ' ' << b.point_inside(p1 + p3) << ' '
            << std::endl;

    double eps = std::numeric_limits<double>::epsilon();
    AssertThrow(b.point_inside(Point<3>(0.0, 0.0, 1.0 + 1.0 * eps),
                               10. * eps) == true,
                ExcMessage("failed."));
    AssertThrow(b.point_inside(Point<3>(0.0, 0.0, 1.0 + 10. * eps),
                               1.0 * eps) == false,
                ExcMessage("failed."));
    AssertThrow(b.point_inside(Point<3>(0.0 - 1.0 * eps, 0.0, 0.0),
                               10. * eps) == true,
                ExcMessage("failed."));
    AssertThrow(b.point_inside(Point<3>(0.0 - 10. * eps, 0.0, 0.0),
                               1.0 * eps) == false,
                ExcMessage("failed."));
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_1", "[bounding_box]")
  {
    deallog << "Test: Bounding Box class " << std::endl;
    deallog << "Test for dimension 1" << std::endl;
    test_bounding_box<1>();

    deallog << std::endl << "Test for dimension 2" << std::endl;
    test_bounding_box<2>();

    deallog << std::endl << "Test for dimension 3" << std::endl;
    test_bounding_box<3>();

    deallog << std::endl << "Test for dimension 3, unitary box" << std::endl;
    test_unitary();
  }
} // namespace bounding_box_1

namespace bounding_box_2
{
  // test for BoundingBox<unsigned int spacedim> which tests the functions
  // volume and merge_with of the class

  template <int spacedim>
  void
  test_bounding_box()
  {
    BoundingBox<spacedim> a;
    deallog << "Empty BoundingBox: " << std::endl;
    deallog << a.volume() << std::endl;

    std::pair<Point<spacedim>, Point<spacedim>> unit;
    for (int i = 0; i < spacedim; ++i)
      {
        unit.first[i]  = 0.0;
        unit.second[i] = 1.0;
      }

    BoundingBox<spacedim> b(unit);
    deallog << "Bounding box boundaries: " << std::endl;
    deallog << b.get_boundary_points().first << std::endl;
    deallog << b.get_boundary_points().second << std::endl;
    deallog << " Boundary Box volume: " << b.volume() << std::endl;
    b.merge_with(a);
    deallog << "Merging it with 0: volume " << b.volume() << std::endl;
    deallog << "Boundary points:" << std::endl;
    deallog << b.get_boundary_points().first << std::endl;
    deallog << b.get_boundary_points().second << std::endl;

    for (int i = 0; i < spacedim; ++i)
      {
        unit.first[i]  = 1.0;
        unit.second[i] = 2.0 + i;
      }

    BoundingBox<spacedim> c(unit);
    deallog << "Bounding box boundaries: " << std::endl;
    deallog << c.get_boundary_points().first << std::endl;
    deallog << c.get_boundary_points().second << std::endl;
    deallog << c.volume() << std::endl;
    c.merge_with(b);
    deallog << "Merging it with previous: volume " << c.volume() << std::endl;
    deallog << "Boundary points:" << std::endl;
    deallog << c.get_boundary_points().first << std::endl;
    deallog << c.get_boundary_points().second << std::endl;
    deallog << "End test for dimension " << spacedim << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_2", "[bounding_box]")
  {
    deallog << "Test: Bounding Box class merge and volume functions"
            << std::endl;
    deallog << std::endl << "Test for dimension 1" << std::endl;
    test_bounding_box<1>();

    deallog << std::endl << "Test for dimension 2" << std::endl;
    test_bounding_box<2>();

    deallog << std::endl << "Test for dimension 3" << std::endl;
    test_bounding_box<3>();
  }
} // namespace bounding_box_2

namespace bounding_box_3
{
  // test for BoundingBox<unsigned int spacedim> which tests the function
  // get_neighbor_type

  template <int spacedim>
  void
  test_bounding_box()
  {
    std::pair<Point<spacedim>, Point<spacedim>> unit;
    for (int i = 0; i < spacedim; ++i)
      {
        unit.first[i]  = 0.0;
        unit.second[i] = 1.0;
      }

    BoundingBox<spacedim> a(unit);

    deallog << "Bounding box boundaries A: " << std::endl;
    deallog << a.get_boundary_points().first << std::endl;
    deallog << a.get_boundary_points().second << std::endl;
    deallog << "Is neighbor of itself: " << (int)a.get_neighbor_type(a)
            << std::endl;

    // This is a simple neighbor
    std::pair<Point<spacedim>, Point<spacedim>> second;
    for (int i = 0; i < spacedim; ++i)
      {
        second.first[i]  = 1.0;
        second.second[i] = 2.0;
      }

    BoundingBox<spacedim> b(second);

    deallog << "Bounding box boundaries B: " << std::endl;
    deallog << b.get_boundary_points().first << std::endl;
    deallog << b.get_boundary_points().second << std::endl;

    deallog << "Is neighbor A with B: " << (int)a.get_neighbor_type(b)
            << std::endl;
    deallog << "Is neighbor B with A: " << (int)b.get_neighbor_type(a)
            << std::endl;
    deallog << "Is neighbor B with B: " << (int)b.get_neighbor_type(b)
            << std::endl;

    // Testing the two 3d only cases
    if (spacedim == 3)
      {
        std::pair<Point<spacedim>, Point<spacedim>> second_1;
        second_1.first[0]  = 0.0;
        second_1.second[0] = 1.0;
        for (int i = 1; i < spacedim; ++i)
          {
            second_1.first[i]  = 1.0;
            second_1.second[i] = 2.0;
          }
        BoundingBox<spacedim> b_1(second_1);

        deallog << "Bounding box boundaries B1: " << std::endl;
        deallog << b_1.get_boundary_points().first << std::endl;
        deallog << b_1.get_boundary_points().second << std::endl;

        deallog << "Is neighbor A with B1: " << (int)a.get_neighbor_type(b_1)
                << std::endl;
        deallog << "Is neighbor B1 with A: " << (int)b_1.get_neighbor_type(a)
                << std::endl;
        deallog << "Is neighbor B1 with B: " << (int)b_1.get_neighbor_type(b_1)
                << std::endl;

        // Case of partial edge which is still simple neighbor
        // Note: in dimension 1 everything is only either not neighbor or
        // mergeable neighbor
        second_1.first[0] = 0.2;

        BoundingBox<spacedim> b_2(second_1);

        deallog << "Bounding box boundaries B2: " << std::endl;
        deallog << b_2.get_boundary_points().first << std::endl;
        deallog << b_2.get_boundary_points().second << std::endl;

        deallog << "Is neighbor A with B2: " << (int)a.get_neighbor_type(b_2)
                << std::endl;
        deallog << "Is neighbor B2 with A: " << (int)b_2.get_neighbor_type(a)
                << std::endl;
        deallog << "Is neighbor B2 with B: " << (int)b_2.get_neighbor_type(b_2)
                << std::endl;

        // Case which is attached_neighbor

        second_1.first[0] = 0.0;
        second_1.first[2] = 0.8;

        BoundingBox<spacedim> b_3(second_1);

        deallog << "Bounding box boundaries B3: " << std::endl;
        deallog << b_3.get_boundary_points().first << std::endl;
        deallog << b_3.get_boundary_points().second << std::endl;

        deallog << "Is neighbor A with B3: " << (int)a.get_neighbor_type(b_3)
                << std::endl;
        deallog << "Is neighbor B3 with A: " << (int)b_3.get_neighbor_type(a)
                << std::endl;
        deallog << "Is neighbor B3 with B: " << (int)b_3.get_neighbor_type(b_3)
                << std::endl;
      }

    // C contains both A and B
    BoundingBox<spacedim> c(std::make_pair(unit.first, second.second));
    deallog << "Bounding box boundaries C: " << std::endl;
    deallog << c.get_boundary_points().first << std::endl;
    deallog << c.get_boundary_points().second << std::endl;

    deallog << "Is neighbor C with B: " << (int)c.get_neighbor_type(b)
            << std::endl;
    deallog << "Is neighbor B with C: " << (int)b.get_neighbor_type(c)
            << std::endl;
    deallog << "Is neighbor A with C: " << (int)a.get_neighbor_type(c)
            << std::endl;
    deallog << "Is neighbor C with A: " << (int)c.get_neighbor_type(a)
            << std::endl;
    deallog << "Is neighbor C with C: " << (int)c.get_neighbor_type(c)
            << std::endl;

    // D contains A, intersects with B
    unit.second *= 1.4;
    BoundingBox<spacedim> d(unit);

    deallog << "Bounding box boundaries D: " << std::endl;
    deallog << d.get_boundary_points().first << std::endl;
    deallog << d.get_boundary_points().second << std::endl;

    deallog << "Is neighbor D with A: " << (int)d.get_neighbor_type(a)
            << std::endl;
    deallog << "Vice-versa: " << (int)a.get_neighbor_type(d) << std::endl;
    deallog << "Is neighbor D with B: " << (int)d.get_neighbor_type(b)
            << std::endl;
    deallog << "Vice-versa: " << (int)b.get_neighbor_type(d) << std::endl;
    deallog << "Is neighbor D with C: " << (int)d.get_neighbor_type(c)
            << std::endl;
    deallog << "Vice-versa: " << (int)c.get_neighbor_type(d) << std::endl;
    deallog << "Is neighbor D with D: " << (int)d.get_neighbor_type(d)
            << std::endl;

    for (int i = 0; i < spacedim; ++i)
      {
        second.first[i]  = -10.0;
        second.second[i] = -8.0;
      }

    // E is separated from all others
    BoundingBox<spacedim> e(second);

    deallog << "Bounding box boundaries E: " << std::endl;
    deallog << e.get_boundary_points().first << std::endl;
    deallog << e.get_boundary_points().second << std::endl;

    deallog << "Is neighbor E with A: " << (int)e.get_neighbor_type(a)
            << std::endl;
    deallog << "Vice-versa: " << (int)a.get_neighbor_type(e) << std::endl;
    deallog << "Is neighbor E with B: " << (int)e.get_neighbor_type(b)
            << std::endl;
    deallog << "Vice-versa: " << (int)b.get_neighbor_type(e) << std::endl;
    deallog << "Is neighbor E with C: " << (int)e.get_neighbor_type(c)
            << std::endl;
    deallog << "Vice-versa: " << (int)c.get_neighbor_type(e) << std::endl;
    deallog << "Is neighbor E with D: " << (int)e.get_neighbor_type(d)
            << std::endl;
    deallog << "Vice-versa: " << (int)d.get_neighbor_type(e) << std::endl;
    deallog << "Is neighbor E with E: " << (int)e.get_neighbor_type(e)
            << std::endl;

    // A and F are mergeable because one next to the other
    for (int i = 0; i < spacedim; ++i)
      {
        second.first[i]  = 0.0;
        second.second[i] = 1.0;
      }
    second.first[0] += 1.0;
    second.second[0] += 1.0;

    BoundingBox<spacedim> f(second);

    deallog << "Bounding box boundaries F: " << std::endl;
    deallog << f.get_boundary_points().first << std::endl;
    deallog << f.get_boundary_points().second << std::endl;

    deallog << "Is neighbor F with A: " << (int)f.get_neighbor_type(a)
            << std::endl;
    deallog << "Vice-versa: " << (int)a.get_neighbor_type(f) << std::endl;
    deallog << "Is neighbor F with B: " << (int)f.get_neighbor_type(b)
            << std::endl;
    deallog << "Vice-versa: " << (int)b.get_neighbor_type(f) << std::endl;
    deallog << "Is neighbor F with C: " << (int)f.get_neighbor_type(c)
            << std::endl;
    deallog << "Vice-versa: " << (int)c.get_neighbor_type(f) << std::endl;
    deallog << "Is neighbor F with D: " << (int)f.get_neighbor_type(d)
            << std::endl;
    deallog << "Vice-versa: " << (int)d.get_neighbor_type(f) << std::endl;
    deallog << "Is neighbor F with E: " << (int)f.get_neighbor_type(e)
            << std::endl;
    deallog << "Vice-versa: " << (int)e.get_neighbor_type(f) << std::endl;
    deallog << "Is neighbor F with F: " << (int)f.get_neighbor_type(f)
            << std::endl;

    deallog << "End test for dimension " << spacedim << std::endl;
    deallog << std::endl;

    // G is mergeable with A and F and C..
    second.first[0] -= 0.2;
    second.second[0] -= 0.2;

    BoundingBox<spacedim> g(second);

    deallog << "Bounding box boundaries G: " << std::endl;
    deallog << g.get_boundary_points().first << std::endl;
    deallog << g.get_boundary_points().second << std::endl;

    deallog << "Is neighbor G with A: " << (int)g.get_neighbor_type(a)
            << std::endl;
    deallog << "Vice-versa: " << (int)a.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with B: " << (int)g.get_neighbor_type(b)
            << std::endl;
    deallog << "Vice-versa: " << (int)b.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with C: " << (int)g.get_neighbor_type(c)
            << std::endl;
    deallog << "Vice-versa: " << (int)c.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with D: " << (int)g.get_neighbor_type(d)
            << std::endl;
    deallog << "Vice-versa: " << (int)d.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with E: " << (int)g.get_neighbor_type(e)
            << std::endl;
    deallog << "Vice-versa: " << (int)e.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with F: " << (int)g.get_neighbor_type(f)
            << std::endl;
    deallog << "Vice-versa: " << (int)f.get_neighbor_type(g) << std::endl;
    deallog << "Is neighbor G with G: " << (int)g.get_neighbor_type(g)
            << std::endl;

    deallog << "End test for dimension " << spacedim << std::endl;
    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_3", "[bounding_box]")
  {
    deallog << "Test: Bounding Box class Is neighbor and volume functions"
            << std::endl;
    deallog << std::endl << "Test for dimension 1" << std::endl;
    test_bounding_box<1>();

    deallog << std::endl << "Test for dimension 2" << std::endl;
    test_bounding_box<2>();

    deallog << std::endl << "Test for dimension 3" << std::endl;
    test_bounding_box<3>();
  }
} // namespace bounding_box_3

namespace bounding_box_4
{
  // testing serialize function for class BoundingBox

  template <int spacedim>
  void
  test(const unsigned int &size)
  {
    std::vector<BoundingBox<spacedim>> b_boxes(size);

    for (auto &b : b_boxes)
      {
        auto p1 = random_point<spacedim>();
        auto p2 = p1;
        for (unsigned int i = 0; i < spacedim; ++i)
          p2[i] += i;
        b = BoundingBox<spacedim>(std::make_pair(p1, p2));
      }

    auto buffer = Utilities::pack(b_boxes);

    auto unpacked =
      Utilities::unpack<std::vector<BoundingBox<spacedim>>>(buffer);

    CATCH_REQUIRE(unpacked.size() == b_boxes.size());
    for (unsigned int i = 0; i < b_boxes.size(); ++i)
      {
        const auto &b_points = b_boxes[i].get_boundary_points();
        const auto &u_points = unpacked[i].get_boundary_points();
        CATCH_REQUIRE(b_points.first.distance(u_points.first) <= 1e-12);
        CATCH_REQUIRE(b_points.second.distance(u_points.second) <= 1e-12);
      }
  }

  CATCH_TEST_CASE("bounding_box_4", "[bounding_box]")
  {
    test<1>(10);
    test<2>(20);
    test<3>(30);
  }
} // namespace bounding_box_4

namespace bounding_box_5
{
  // test BoundingBox::extend() and BoundingBox::create_extend()

  template <int dim>
  void
  test()
  {
    Point<dim> p0, p1;
    for (unsigned int d = 0; d < dim; ++d)
      p1[d] = 1;

    BoundingBox<dim> box({p0, p1});

    const auto box1 = box.create_extended(.5);

    deallog << "New points: " << box1.get_boundary_points().first << ", "
            << box1.get_boundary_points().second << std::endl;

    box.extend(.5);

    deallog << "New points: " << box.get_boundary_points().first << ", "
            << box.get_boundary_points().second << std::endl;

    const auto box2 = box.create_extended(-.8);

    deallog << "New points: " << box2.get_boundary_points().first << ", "
            << box2.get_boundary_points().second << std::endl;

    box.extend(-.8);

    deallog << "New points: " << box.get_boundary_points().first << ", "
            << box.get_boundary_points().second << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_5", "[bounding_box]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace bounding_box_5

namespace bounding_box_6
{
  // Test the following functions of the BoundingBox class
  // cross_section
  // center
  // side_length
  // child
  // vertex
  // bounds
  // and the non-member but related function create_unit_bounding_box
  // Each function is tested in the function named test_{member_function_name}.

  // Print the bounds of the incoming box to deallog.
  template <int dim>
  void
  print_box(const BoundingBox<dim> &box)
  {
    for (unsigned int d = 0; d < dim; ++d)
      {
        if (d > 0)
          deallog << 'x';
        deallog << '[' << box.lower_bound(d) << ", " << box.upper_bound(d)
                << ']';
      }
    deallog << std::endl;
  }

  // Construct the cross section orthogonal to all axes and print them.
  template <int dim>
  void
  test_cross_section()
  {
    deallog << "test_cross_section" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      {
        lower_upper_corners.first[d]  = -(d + 1);
        lower_upper_corners.second[d] = d + 1;
      }

    const BoundingBox<dim> box(lower_upper_corners);

    for (unsigned int d = 0; d < dim; ++d)
      {
        deallog << "orthogonal to " << d << std::endl;
        const BoundingBox<dim - 1> cross_section = box.cross_section(d);
        print_box(cross_section);
      }
  }

  // It doesn't make sense to test the cross section in 1D so skip it:
  template <>
  void
  test_cross_section<1>()
  {}

  // Compute and print the center of the box.
  template <int dim>
  void
  test_center()
  {
    deallog << "test_center" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      lower_upper_corners.second[d] = 1;

    const BoundingBox<dim> box(lower_upper_corners);

    deallog << "center " << box.center() << std::endl;
  }

  // Print all side lengths of a box.
  template <int dim>
  void
  test_side_length()
  {
    deallog << "test_side_length" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      lower_upper_corners.second[d] = d + 1;

    const BoundingBox<dim> box(lower_upper_corners);

    for (unsigned int d = 0; d < dim; ++d)
      deallog << box.side_length(d) << ' ';
    deallog << std::endl;
  }

  // Construct all possible children of a box and print them.
  template <int dim>
  void
  test_child()
  {
    deallog << "test_child" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      {
        lower_upper_corners.first[d]  = -(d + 1);
        lower_upper_corners.second[d] = (d + 1);
      }

    const BoundingBox<dim> box(lower_upper_corners);

    for (unsigned int i = 0;
         i < ReferenceCells::get_hypercube<dim>().n_isotropic_children();
         ++i)
      {
        deallog << "child " << i << std::endl;
        const BoundingBox<dim> child = box.child(i);
        print_box(child);
      }
  }

  // Print all the vertices of a box.
  template <int dim>
  void
  test_vertex()
  {
    deallog << "test_vertex" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      {
        lower_upper_corners.first[d]  = -(d + 1);
        lower_upper_corners.second[d] = d + 1;
      }

    const BoundingBox<dim> box(lower_upper_corners);

    for (const unsigned int i :
         ReferenceCells::get_hypercube<dim>().vertex_indices())
      {
        deallog << "vertex " << i << " = " << box.vertex(i) << std::endl;
      }
  }

  // Print the results of the bounds function for all coordinate directions.
  template <int dim>
  void
  test_bounds()
  {
    deallog << "test_bounds" << std::endl;

    std::pair<Point<dim>, Point<dim>> lower_upper_corners;
    for (int d = 0; d < dim; ++d)
      {
        lower_upper_corners.first[d]  = -(d + 1);
        lower_upper_corners.second[d] = d + 1;
      }

    const BoundingBox<dim> box(lower_upper_corners);

    for (unsigned int i = 0; i < dim; ++i)
      {
        const BoundingBox<1> bounds = box.bounds(i);
        deallog << "Bounds in direction " << i << std::endl;
        print_box(bounds);
      }
  }

  // Test that we can call the create_unit_box function.
  template <int dim>
  void
  test_create_unit_bounding_box()
  {
    deallog << "test_create_unit_bounding_box" << std::endl;
    BoundingBox<dim> box = create_unit_bounding_box<dim>();
    print_box(box);
  }

  template <int dim>
  void
  run_test()
  {
    deallog << "dim = " << dim << std::endl;

    test_cross_section<dim>();
    deallog << std::endl;

    test_center<dim>();
    deallog << std::endl;

    test_side_length<dim>();
    deallog << std::endl;

    test_child<dim>();
    deallog << std::endl;

    test_vertex<dim>();
    deallog << std::endl;

    test_bounds<dim>();
    deallog << std::endl;

    test_create_unit_bounding_box<dim>();
    deallog << std::endl;

    deallog << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_6", "[bounding_box]")
  {
    run_test<1>();
    run_test<2>();
    run_test<3>();
  }
} // namespace bounding_box_6

namespace bounding_box_7
{
  // Test the following functions of the BoundingBox class
  // unit_to_real
  // real_to_unit

  using iota = std_cxx20::ranges::iota_view<unsigned int, unsigned int>;

  template <int dim>
  void
  test()
  {
    const unsigned int n_boxes  = 3;
    const unsigned int n_points = 3;

    const auto unit_box = create_unit_bounding_box<dim>();

    for ([[maybe_unused]] auto i : iota(0, n_boxes))
      {
        const auto box = random_box<dim>();
        // Check that all vertices get transformed correctly
        for (const unsigned int v :
             ReferenceCells::get_hypercube<dim>().vertex_indices())
          {
            const auto vertex      = unit_box.vertex(v);
            const auto real_vertex = box.unit_to_real(vertex);
            if (real_vertex.distance(box.vertex(v)) > 1e-10)
              deallog << "Error: " << vertex << " -> " << real_vertex
                      << " != " << box.vertex(v) << std::endl;

            const auto unit_vertex = box.real_to_unit(real_vertex);
            if (unit_vertex.distance(vertex) > 1e-10)
              deallog << "Error: " << real_vertex << " -> " << unit_vertex
                      << " != " << vertex << std::endl;
          }

        // Now check random points
        for ([[maybe_unused]] auto j : iota(0, n_points))
          {
            const auto unit_point   = random_point<dim>();
            const auto real_point   = box.unit_to_real(unit_point);
            const auto real_to_unit = box.real_to_unit(real_point);

            if (real_to_unit.distance(unit_point) > 1e-10)
              deallog << "Error: " << unit_point << " -> " << real_point
                      << " -> " << real_to_unit << " != " << unit_point
                      << std::endl;
          }
      }
    deallog << "Spacedim " << dim << " OK" << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_7", "[bounding_box]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace bounding_box_7

namespace bounding_box_8
{
  // test for BoundingBox<int dim> which tests the function
  // has_overlap_with()

  BoundingBox<1>
  generate_bbox(const double left, const double right)
  {
    Point<1> p1;
    Point<1> p2;

    p1[0] = left;
    p2[0] = right;

    BoundingBox<1> bbox(std::make_pair(p1, p2));

    return bbox;
  }

  void
  test_bounding_box(const double left_a,
                    const double right_a,
                    const double left_b,
                    const double right_b,
                    const double tolerance)
  {
    const auto bbox_a = generate_bbox(left_a, right_a);
    const auto bbox_b = generate_bbox(left_b, right_b);

    deallog << "Bounding box A: ";
    deallog << "[" << bbox_a.get_boundary_points().first << ", "
            << bbox_a.get_boundary_points().second << "]" << std::endl;
    deallog << "Bounding box B: ";
    deallog << "[" << bbox_b.get_boundary_points().first << ", "
            << bbox_b.get_boundary_points().second << "]" << std::endl;
    deallog << "Has overlap with: "
            << bbox_a.has_overlap_with(bbox_b, tolerance) << std::endl;
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_8", "[bounding_box]")
  {
    test_bounding_box(1.0, 2.0, 2.0, 3.0, 1e-12);
    test_bounding_box(1.0, 2.0, 2.0 + 1e-11, 3.0, 1e-12);
    test_bounding_box(1.0, 2.0, 2.0 + 1e-11, 3.0, 1e-10);

    test_bounding_box(-1.0, 0.0, 0.0, 1.0, 1e-12);
    test_bounding_box(-1.0, 0.0, 0.0 + 1e-11, 1.0, 1e-12);
    test_bounding_box(-1.0, 0.0, 0.0 + 1e-11, 1.0, 1e-10);

    test_bounding_box(-2.0, -1.0, -1.0, 0.0, 1e-12);
    test_bounding_box(-2.0, -1.0, -1.0 + 1e-11, 0.0, 1e-12);
    test_bounding_box(-2.0, -1.0, -1.0 + 1e-11, 0.0, 1e-10);
  }
} // namespace bounding_box_8

namespace bounding_box_data_out_01
{
  // Test BoundingBoxDataOut with vector of bounding boxes.

  template <int dim>
  void
  test()
  {
    const unsigned int            N = 2;
    std::vector<BoundingBox<dim>> boxes(N);

    Point<dim> ones;
    for (unsigned int i = 0; i < dim; ++i)
      ones[i] = 1;

    for (auto &box : boxes)
      {
        const auto c = random_point<dim>();
        const auto d = random_value();
        box          = BoundingBox<dim>(
          {Point<dim>(c - d * ones), Point<dim>(c + d * ones)});
      }

    std::string fname = "boxes_" + std::to_string(dim) + ".vtk";
    {
      std::ofstream           ofile(fname);
      BoundingBoxDataOut<dim> data_out;
      DataOutBase::VtkFlags   flags;
      flags.print_date_and_time = false;
      data_out.set_flags(flags);
      data_out.build_patches(boxes);
      data_out.write_vtk(ofile);
    }
    cat_file(fname.c_str());
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_data_out_01", "[bounding_box]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace bounding_box_data_out_01

namespace bounding_box_data_out_02
{
  // Test BoundingBoxDataOut with an rtree of std::pair<BoundingBox<dim>, int>.

  template <int dim>
  void
  test()
  {
    const unsigned int N = 3;
    // Use a non-trivial object, convertible to BoundingBox by boost:
    std::vector<std::pair<BoundingBox<dim>, unsigned int>> boxes(N);

    Point<dim> ones;
    for (unsigned int i = 0; i < dim; ++i)
      ones[i] = 1;

    unsigned int i = 0;
    for (auto &box : boxes)
      {
        const auto c = random_point<dim>();
        const auto d = random_value();
        box = std::make_pair(BoundingBox<dim>({Point<dim>(c - d * ones),
                                               Point<dim>(c + d * ones)}),
                             i++);
      }

    const auto tree = pack_rtree(boxes);

    std::string fname = "boxes_" + std::to_string(dim) + ".vtk";
    {
      std::ofstream           ofile(fname);
      BoundingBoxDataOut<dim> data_out;
      DataOutBase::VtkFlags   flags;
      flags.print_date_and_time = false;
      data_out.set_flags(flags);
      data_out.build_patches(tree);
      data_out.write_vtk(ofile);
    }
    cat_file(fname.c_str());
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_data_out_02", "[bounding_box]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace bounding_box_data_out_02

namespace bounding_box_data_out_03
{
  // Test BoundingBoxDataOut with an rtree of std::pair<BoundingBox<dim>, int>,
  // and output also as data the second entry of the pair.

  template <int dim>
  void
  test()
  {
    const unsigned int N = 3;
    // Use a non-trivial object, convertible to BoundingBox by boost:
    std::vector<std::pair<BoundingBox<dim>, unsigned int>> boxes(N);

    Point<dim> ones;
    for (unsigned int i = 0; i < dim; ++i)
      ones[i] = 1;

    unsigned int i = 0;
    for (auto &box : boxes)
      {
        const auto c = random_point<dim>();
        const auto d = random_value();
        box = std::make_pair(BoundingBox<dim>({Point<dim>(c - d * ones),
                                               Point<dim>(c + d * ones)}),
                             i++);
      }

    const auto tree = pack_rtree(boxes);

    std::vector<std::vector<double>> datasets(boxes.size(),
                                              std::vector<double>(1));

    {
      unsigned i = 0;
      for (auto p : tree)
        datasets[i++][0] = p.second;
    }

    std::string fname = "boxes_" + std::to_string(dim) + ".vtk";
    {
      std::ofstream            ofile(fname);
      BoundingBoxDataOut<dim>  data_out;
      DataOutBase::VtkFlags    flags;
      std::vector<std::string> names = {"id"};
      flags.print_date_and_time      = false;
      data_out.set_flags(flags);
      data_out.build_patches(tree);
      data_out.add_datasets(datasets, names);
      data_out.write_vtk(ofile);
    }
    cat_file(fname.c_str());
  }

  DEAL_II_OUTPUT_TEST_CASE("bounding_box_data_out_03", "[bounding_box]")
  {
    test<1>();
    test<2>();
    test<3>();
  }
} // namespace bounding_box_data_out_03
