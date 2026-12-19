// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/facet/convert_facet_type_to_facet_value.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/facet/convert_facet_type_to_facet_value.carbon

// --- convert_facet_value_to_facet_value.carbon
library "[[@TEST_NAME]]";

interface Eats {}
interface Animal {}

// TODO: This may be rejected in the future.
// https://github.com/carbon-language/carbon-lang/issues/4853
impl Animal as Eats {}

fn Feed(unused generic e: Eats) {}
fn F() {
  Feed(Animal);
}

// --- fail_facet_value_to_facet_type.carbon
library "[[@TEST_NAME]]";

interface Eats {}
interface Animal {}

// TODO: This may be rejected in the future.
// https://github.com/carbon-language/carbon-lang/issues/4853
impl Animal as Eats {}

fn Feed(unused generic e: Eats) {}
class Goat {}
impl Goat as Animal {}

fn F() {
  // CHECK:STDERR:        ╭─┤ fail_facet_value_to_facet_type.carbon:[[@LINE+13]]:8
  // CHECK:STDERR:        │ fn Feed(unused generic e: Eats) {}
  // CHECK:STDERR:        ·                        ───┬───
  // CHECK:STDERR:        ·                           ╰──┤ initializing generic parameter `e` declared here
  // CHECK:STDERR:        ·                              │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Feed(Goat as Animal);
  // CHECK:STDERR:        ·        ┳━━━━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot convert type `Goat as Animal` that implements `Animal`
  // CHECK:STDERR:        ·           ┃        into type implementing `Eats`
  // CHECK:STDERR:        ·           ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Feed(Goat as Animal);
}

// --- fail_convert_multi_interface_facet_value_to_facet_value.carbon
library "[[@TEST_NAME]]";

interface Eats {}
interface Animal {}
interface Climbs {}

// TODO: This may be rejected in the future.
// https://github.com/carbon-language/carbon-lang/issues/4853
impl Animal as Eats {}

fn Feed(unused generic e: Eats) {}
class Goat {}
impl Goat as Animal {}
impl Goat as Climbs {}

// These are expected to fail:
// https://github.com/carbon-language/carbon-lang/issues/4853#issuecomment-2707673344
fn F() {
  // CHECK:STDERR:        ╭─┤ fail_convert_multi_interface_facet_value_to_facet_value.carbon:[[@LINE+13]]:8
  // CHECK:STDERR:        │ fn Feed(unused generic e: Eats) {}
  // CHECK:STDERR:        ·                        ───┬───
  // CHECK:STDERR:        ·                           ╰──┤ initializing generic parameter `e` declared here
  // CHECK:STDERR:        ·                              │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Feed(Goat as (Animal & Climbs));
  // CHECK:STDERR:        ·        ┳━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot convert type `Goat as Animal & Climbs` that implements
  // CHECK:STDERR:        ·           ┃        `Animal & Climbs` into type implementing `Eats`
  // CHECK:STDERR:        ·           ┃        [ConversionFailureFacetToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Feed(Goat as (Animal & Climbs));

  // CHECK:STDERR:        ╭─┤ fail_convert_multi_interface_facet_value_to_facet_value.carbon:[[@LINE+13]]:8
  // CHECK:STDERR:        │ fn Feed(unused generic e: Eats) {}
  // CHECK:STDERR:        ·                        ───┬───
  // CHECK:STDERR:        ·                           ╰──┤ initializing generic parameter `e` declared here
  // CHECK:STDERR:        ·                              │ [InitializingGenericParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   Feed(Animal & Climbs);
  // CHECK:STDERR:        ·        ┳━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·        ┗━━┫ error: cannot convert type `Animal & Climbs` into type implementing
  // CHECK:STDERR:        ·           ┃        `Eats`
  // CHECK:STDERR:        ·           ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  Feed(Animal & Climbs);
}
