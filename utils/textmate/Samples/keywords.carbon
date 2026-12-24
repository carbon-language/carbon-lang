// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// --- operators

>>= <=> <<= ->? &= ^= := :? == => != >= >> <= <> << <- -= -> -- %= |= += ++ /=
*= ~= & @ ^ : = ! > < - % . | + ? / * ~ \
and as impls in like not old or typeof where

// --- special-keywords

assert assume break case continue else for if match return returned then todo
while
default =>

// --- introducer-keywords

adapt alias choice class constraint fn import inline interface invariant let
library match_first namespace observe require var
base
export
impl
package

// --- modifier-keywords

abstract cold const debug eval extend extern final generic musteval noinline
override partial private protected ref runtime static template unproven unsafe
unused val verify virtual
assume pre
assume post
base class
default
export import
impl fn
impl library
impl package

// --- misc-keywords

decreases destroy each expand forall form friend post pre
exists (i: u64 in s)
fn destroy
...expand
.base

// --- self-keywords

self Self

// --- package-roots

Core Cpp Lean

// --- underscore

;
_
_some_var
