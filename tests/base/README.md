# Grouped base tests

CTest schedules each Catch2 group as one test per build configuration.
From the deal.II build directory, refresh the test list, list the groups,
and run them in parallel with

```sh
cmake --build . --target setup_tests_base
ctest -N -L '^catch2$' -R '^base/'
ctest -j 8 -L '^catch2$' -R '^base/' --output-on-failure
```

CTest automatically includes the shared runner build fixture. To run
just the IndexSet group, use

```sh
ctest --test-dir tests/base -R '^base/index_set[.]' --output-on-failure
```

To rerun a single case without using CTest's cached output, run the built
executable from its working directory. For example, from
`tests/base/index_set.debug/serial` in the build tree, use

```sh
../index_set.debug --list-test-names-only
../index_set.debug index_set_03
../index_set.debug --order rand --rng-seed 2026
```

Use `CATCH_TEST_CASE` and `CATCH_REQUIRE` for direct checks. For a case
with reference output, use `DEAL_II_OUTPUT_TEST_CASE` and write to `deallog`:

```cpp
DEAL_II_OUTPUT_TEST_CASE("index_set_example", "[index_set]")
{
  IndexSet indices(10);
  indices.add_range(2, 5);
  indices.print(deallog.get_file_stream());
}
```

The wrapper compares output after local objects have been destroyed.
A fatal assertion or exception skips comparison and restores the log.
The case name supplies the filename, so use a unique, filesystem-safe name. Place
references under `<group>/<case>.output` and alternatives alongside them
as `<case>.output.<variant>`. The helper normalizes and compares each case
independently and keeps failure details in the case's output directory.

## Conditional tests

CMake applies filename conditions to the group's top-level `.unittest`
file. For example, `example.with_zlib=on.unittest` enables the whole
`example.cc` group only in builds with zlib. For one conditional case
inside a group, guard its registration, helpers and any optional includes
in C++. See `index_set_64bit_01` in `index_set.cc` for a feature guard
and `array_view_13` in `array_view.cc` for a Debug-only case.

Nested references do not control test selection. The comparison helper
prefers `<case>.debug.output` or `<case>.release.output` when present,
then falls back to `<case>.output`. Suffixes after `.output` specify
acceptable alternatives, not feature requirements.

## Adding a group

For a new group, include `../catch_output.h` in `example.cc` and add an
empty `example.unittest` file beside it. Test discovery automatically
links the shared runner and adds the `catch2` label. Use `.run_only` for
standalone programs with their own main that need no output comparison.
The runner in `../catch_main.cc` supplies main once per
build configuration. Cases in the same group share process state and
a working directory. Keep MPI, expected failures and tests requiring a
fresh process as standalone programs.
