#!/bin/bash
## -----------------------------------------------------------------------------
##
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
## Copyright (C) 2026 by the deal.II authors
##
## This file is part of the deal.II library.
##
## Detailed license information governing the source code and contributions
## can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
##
## -----------------------------------------------------------------------------

set -eu
scripts="$(dirname "$0")/../../cmake/scripts"
cd "$1"
reference="$2.output"
if [[ -f "$2.$4.output" ]]; then
    reference="$2.$4.output"
fi
perl -pi "$scripts/normalize.pl" output
exec bash "$scripts/run_test.sh" diff "$1" "$3" "$reference"
