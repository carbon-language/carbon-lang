// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/int.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/class/access/init_access.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/class/access/init_access.carbon

// --- exported_private.carbon
library "exported_private";

class ExportedSecret {
  private var x: i32;
}

class ExportedSecretWithDefault {
  var pub: i32;
  private var priv: i32 = 1;
}

// --- fail_private_return.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn ReturnSecret() -> Secret {
  // CHECK:STDERR:        ╭─┤ fail_private_return.carbon:[[@LINE+15]]:10
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn ReturnSecret() -> Secret {
  // CHECK:STDERR:        ·                      ───┬──
  // CHECK:STDERR:        ·                         ╰──┤ return type declared here [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return {.x = 1};
  // CHECK:STDERR:        ·          ━━━━┳━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·                 ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return {.x = 1};
}

// --- fail_private_return_partial.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn ReturnPartialSecret() -> partial Secret {
  // CHECK:STDERR:        ╭─┤ fail_private_return_partial.carbon:[[@LINE+16]]:10
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn ReturnPartialSecret() -> partial Secret {
  // CHECK:STDERR:        ·                             ───────┬──────
  // CHECK:STDERR:        ·                                    ╰──┤ return type declared here
  // CHECK:STDERR:        ·                                       │ [ReturnTypeDeclaredHere]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return {.x = 1};
  // CHECK:STDERR:        ·          ━━━━┳━━━
  // CHECK:STDERR:        ·              ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·                 ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return {.x = 1};
}

// --- fail_private_var_init.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_private_var_init.carbon:[[@LINE+13]]:27
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused c1: Secret = {.x = 1};
  // CHECK:STDERR:        ·   ──────────┬──────────   ┳━━━━━━━
  // CHECK:STDERR:        ·             │             ┗━━┫ error: cannot access private member `x` of type
  // CHECK:STDERR:        ·             │                ┃        `Secret`
  // CHECK:STDERR:        ·             │                ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·             ╰──────────────────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused c1: Secret = {.x = 1};
}

// --- fail_private_as.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_private_as.carbon:[[@LINE+11]]:3
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   {.x = 1} as Secret;
  // CHECK:STDERR:        ·   ━━━━┳━━━
  // CHECK:STDERR:        ·       ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·          ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  {.x = 1} as Secret;
}

// --- fail_private_named_struct.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn Run() {
  let s: {.x: i32} = {.x = 1};
  // CHECK:STDERR:        ╭─┤ fail_private_named_struct.carbon:[[@LINE+13]]:27
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused c2: Secret = s;
  // CHECK:STDERR:        ·   ──────────┬──────────   ┳
  // CHECK:STDERR:        ·             │             ┗━━┫ error: cannot access private member `x` of type
  // CHECK:STDERR:        ·             │                ┃        `Secret`
  // CHECK:STDERR:        ·             │                ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·             ╰──────────────────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused c2: Secret = s;
}

// --- fail_private_param.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn TakeSecret(unused s: Secret) {}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_private_param.carbon:[[@LINE+16]]:14
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │ fn TakeSecret(unused s: Secret) {}
  // CHECK:STDERR:        ·                      ────┬────
  // CHECK:STDERR:        ·                          ╰──┤ initializing function parameter
  // CHECK:STDERR:        ·                             │ [InCallToFunctionParam]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   TakeSecret({.x = 1});
  // CHECK:STDERR:        ·              ━━━━┳━━━
  // CHECK:STDERR:        ·                  ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·                     ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  TakeSecret({.x = 1});
}

// --- fail_private_assign.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
  fn Make() -> Self { return {.x = 0}; }
}

fn Run() {
  var c1: Secret = Secret.Make();
  // CHECK:STDERR:        ╭─┤ fail_private_assign.carbon:[[@LINE+11]]:8
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   c1 = {.x = 2};
  // CHECK:STDERR:        ·        ━━━━┳━━━
  // CHECK:STDERR:        ·            ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·               ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  c1 = {.x = 2};
}

// --- fail_private_const.carbon
library "[[@TEST_NAME]]";

base class Secret {
  private var x: i32;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_private_const.carbon:[[@LINE+13]]:32
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   let unused k: const Secret = {.x = 1};
  // CHECK:STDERR:        ·              ───────┬───────   ┳━━━━━━━
  // CHECK:STDERR:        ·                     │          ┗━━┫ error: cannot access private member `x` of
  // CHECK:STDERR:        ·                     │             ┃        type `Secret`
  // CHECK:STDERR:        ·                     │             ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·                     ╰───────────────┤ initializing this binding [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  let unused k: const Secret = {.x = 1};
}

// --- private_default_omitted.carbon
library "[[@TEST_NAME]]";

class WithDefault {
  var pub: i32;
  private var priv: i32 = 1;
}

fn Run() {
  // TODO: The design currently says that all fields must be accessible.
  var unused d1: WithDefault = {.pub = 2};
}

// --- fail_private_default_explicit.carbon
library "[[@TEST_NAME]]";

class WithDefault {
  var pub: i32;
  private var priv: i32 = 1;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_private_default_explicit.carbon:[[@LINE+13]]:32
  // CHECK:STDERR:        │   private var priv: i32 = 1;
  // CHECK:STDERR:        ·               ──┬─
  // CHECK:STDERR:        ·                 ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused d2: WithDefault = {.pub = 2, .priv = 3};
  // CHECK:STDERR:        ·   ─────────────┬────────────   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·                │               ┗━━┫ error: cannot access private member `priv`
  // CHECK:STDERR:        ·                │                  ┃        of type `WithDefault`
  // CHECK:STDERR:        ·                │                  ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·                ╰────────────────────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused d2: WithDefault = {.pub = 2, .priv = 3};
}

// --- fail_protected_base_field_init.carbon
library "[[@TEST_NAME]]";

base class Base {
  protected var x: i32;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_protected_base_field_init.carbon:[[@LINE+13]]:24
  // CHECK:STDERR:        │   protected var x: i32;
  // CHECK:STDERR:        ·                 ┬
  // CHECK:STDERR:        ·                 ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused b: Base = {.x = 1};
  // CHECK:STDERR:        ·   ─────────┬────────   ┳━━━━━━━
  // CHECK:STDERR:        ·            │           ┗━━┫ error: cannot access protected member `x` of type
  // CHECK:STDERR:        ·            │              ┃        `Base`
  // CHECK:STDERR:        ·            │              ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·            ╰────────────────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused b: Base = {.x = 1};
}

// --- fail_protected_derived_field_init.carbon
library "[[@TEST_NAME]]";

base class Base {
  protected var x: i32;
}

class Derived {
  extend base: Base;
  var y: i32;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_protected_derived_field_init.carbon:[[@LINE+14]]:37
  // CHECK:STDERR:        │   protected var x: i32;
  // CHECK:STDERR:        ·                 ┬
  // CHECK:STDERR:        ·                 ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused d1: Derived = {.base = {.x = 1}, .y = 2};
  // CHECK:STDERR:        ·   ───────────┬──────────            ┳━━━━━━━
  // CHECK:STDERR:        ·              │                      ┗━━┫ error: cannot access protected member
  // CHECK:STDERR:        ·              │                         ┃        `x` of type `Base`
  // CHECK:STDERR:        ·              │                         ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·              ╰───────────────────────────┤ initializing this variable
  // CHECK:STDERR:        ·                                          │ [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused d1: Derived = {.base = {.x = 1}, .y = 2};
}

// --- protected_derived_default_field_init.carbon
library "[[@TEST_NAME]]";

base class BaseWithDefault {
  protected var x: i32 = 1;
}

class DerivedWithDefault {
  extend base: BaseWithDefault;
}

fn Run() {
  // TODO: The design currently says that all fields must be accessible.
  var unused d2: DerivedWithDefault = {.base = {}};
}

// --- fail_derived_private_base_field_init.carbon
library "[[@TEST_NAME]]";

base class Base {
  private var x: i32;
}

class Derived {
  extend base: Base;
  fn Make() -> Self {
    // CHECK:STDERR:        ╭─┤ fail_derived_private_base_field_init.carbon:[[@LINE+15]]:21
    // CHECK:STDERR:        │   private var x: i32;
    // CHECK:STDERR:        ·               ┬
    // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR:        │   fn Make() -> Self {
    // CHECK:STDERR:        ·                ──┬─
    // CHECK:STDERR:        ·                  ╰──┤ return type declared here [ReturnTypeDeclaredHere]
    // CHECK:STDERR:        ┆
    // CHECK:STDERR: ->     │     return {.base = {.x = 1}};
    // CHECK:STDERR:        ·                     ━┳━━━━━━
    // CHECK:STDERR:        ·                      ┗━━┫ error: cannot access private member `x` of type `Base`
    // CHECK:STDERR:        ·                         ┃        [ClassInvalidMemberAccess]
    // CHECK:STDERR:        ╰────
    // CHECK:STDERR:
    return {.base = {.x = 1}};
  }
}

// --- fail_generic_private_field_init.carbon
library "[[@TEST_NAME]]";

class Box(T: type) {
  private var x: T;
}

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_generic_private_field_init.carbon:[[@LINE+13]]:28
  // CHECK:STDERR:        │   private var x: T;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   var unused b: Box(i32) = {.x = 1};
  // CHECK:STDERR:        ·   ───────────┬──────────   ┳━━━━━━━
  // CHECK:STDERR:        ·              │             ┗━━┫ error: cannot access private member `x` of type
  // CHECK:STDERR:        ·              │                ┃        `Box(i32)`
  // CHECK:STDERR:        ·              │                ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·              ╰──────────────────┤ initializing this variable [InPatternInit]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused b: Box(i32) = {.x = 1};
}

// --- fail_import_private_field_init.carbon
library "[[@TEST_NAME]]";
import library "exported_private";

fn Run() {
  // CHECK:STDERR:        ╭─┤ fail_import_private_field_init.carbon:[[@LINE+15]]:35
  // CHECK:STDERR: ->     │   var unused s1: ExportedSecret = {.x = 1};
  // CHECK:STDERR:        ·   ──────────────┬──────────────   ┳━━━━━━━
  // CHECK:STDERR:        ·                 │                 ┗━━┫ error: cannot access private member `x`
  // CHECK:STDERR:        ·                 │                    ┃        of type `ExportedSecret`
  // CHECK:STDERR:        ·                 │                    ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ·                 ╰──────────────────────┤ initializing this variable
  // CHECK:STDERR:        ·                                        │ [InPatternInit]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ exported_private.carbon
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused s1: ExportedSecret = {.x = 1};
}

// --- import_private_default_field_init.carbon
library "[[@TEST_NAME]]";
import library "exported_private";

fn Run() {
  // TODO: The design currently says that all fields must be accessible.
  var unused s2: ExportedSecretWithDefault = {.pub = 2};
}

// --- fail_template_private_field_init.carbon
library "[[@TEST_NAME]]";

class Secret {
  private var x: i32;
}

fn MakeT(template T: type) -> T {
  // CHECK:STDERR:        ╭─┤ fail_template_private_field_init.carbon:[[@LINE+16]]:3
  // CHECK:STDERR:        │   private var x: i32;
  // CHECK:STDERR:        ·               ┬
  // CHECK:STDERR:        ·               ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR: ->     │   return {.x = 1};
  // CHECK:STDERR:        ·   ━━━━━━━━┳━━━━━━━
  // CHECK:STDERR:        ·           ┗━━┫ error: cannot access private member `x` of type `Secret`
  // CHECK:STDERR:        ·              ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        │   var unused s: Secret = MakeT(Secret);
  // CHECK:STDERR:        ·                          ──┬──
  // CHECK:STDERR:        ·                            ╰──┤ in monomorphization of `MakeT(Secret)` here
  // CHECK:STDERR:        ·                               │ [ResolvingSpecificHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  return {.x = 1};
}

fn Run() {
  var unused s: Secret = MakeT(Secret);
}

// --- allowed_init_access.carbon
library "[[@TEST_NAME]]";

interface Maker {
  fn Make() -> Self;
}

class Friend;

base class PrivateBase {
  private var x: i32;
  fn Make() -> Self { return {.x = 1}; }
  fn MakePartial() -> partial Self { return {.x = 1}; }
  fn MakeOutOfLine() -> Self;
  fn MakeConst() -> const Self { return {.x = 1}; }

  class Inner {
    fn MakeOuter() -> PrivateBase { return {.x = 2}; }
  }

  impl as Maker {
    fn Make() -> Self { return {.x = 3}; }
  }

  friend Friend;
}

fn PrivateBase.MakeOutOfLine() -> Self {
  return {.x = 4};
}

class Friend {
  fn Make() -> PrivateBase { return {.x = 5}; }
  fn MakeOutOfLine() -> PrivateBase;
}

fn Friend.MakeOutOfLine() -> PrivateBase {
  return {.x = 6};
}

class PublicDerived {
  extend base: PrivateBase;
  var y: i32;
}

base class ProtectedBase {
  protected var x: i32;
}

class ProtectedDerived {
  extend base: ProtectedBase;
  var y: i32;
  fn Make() -> Self {
    return {.base = {.x = 1}, .y = 2};
  }
}

class Box(T: Core.Copy) {
  private var x: T;
  fn Make(v: T) -> Self { return {.x = v}; }
}

class TemplateSecret {
  private var x: i32;
  fn MakeT[template T: type](v: T) -> Self {
    return {.x = v};
  }
}

fn Run() {
  var unused d: PublicDerived = {.base = PrivateBase.MakePartial(), .y = 2};
  var unused pd: ProtectedDerived = ProtectedDerived.Make();
  var unused b: Box(i32) = Box(i32).Make(7);
  let eight: i32 = 8;
  var unused ts: TemplateSecret = TemplateSecret.MakeT(eight);
}
