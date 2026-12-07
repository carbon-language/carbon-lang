// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/parts/bool.carbon
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/parts/copy.carbon
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/parts/destroy.carbon
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/parts/int_literal.carbon

// --- min_prelude/parts/int.carbon

package Core library "prelude/parts/int";

export import library "prelude/parts/bool";
export import library "prelude/parts/copy";
export import library "prelude/parts/destroy";
export import library "prelude/parts/int_literal";

private fn MakeInt(size: IntLiteral) -> type = "int.make_type_signed";

class Int(N: IntLiteral) {
  adapt MakeInt(N);
}

// Copy.

impl forall [N: IntLiteral] Int(N) as Copy {
  fn Op(self) -> Self = "primitive_copy";
}

// Conversions.

impl forall [To: IntLiteral] IntLiteral as ImplicitAs(Int(To)) {
  fn Convert(self) -> Int(To) = "int.convert_checked";
}

final impl forall [From: IntLiteral] Int(From) as ImplicitAs(IntLiteral) {
  fn Convert(self) -> IntLiteral = "int.convert_checked";
}

// TODO: Remove these once ImplicitAs extends As.
impl forall [To: IntLiteral] IntLiteral as As(Int(To)) {
  fn Convert(self) -> Int(To) = "int.convert_checked";
}

final impl forall [From: IntLiteral] Int(From) as As(IntLiteral) {
  fn Convert(self) -> IntLiteral = "int.convert_checked";
}

// Negate.

final impl forall [N: IntLiteral]
    Int(N) as Negate where .Result = Self {
  fn Op(self) -> Self = "int.snegate";
}

// Arithmetic.

interface SubAssignWith(Other: type) {
  fn Op(ref self, other: Other);
}

impl forall [N: IntLiteral, U: ImplicitAs(Int(N))]
    Int(N) as SubAssignWith(U) {
  fn Op(ref self, other: Self) = "int.ssub_assign";
}

// Compare.

interface OrderedWith(Other: type) {
  // Compare.
  fn Less(self, other: Other) -> bool;
  fn LessOrEquivalent(self, other: Other) -> bool;
  fn Greater(self, other: Other) -> bool;
  fn GreaterOrEquivalent(self, other: Other) -> bool;
}

impl forall [N: IntLiteral, T: ImplicitAs(Int(N))] Int(N) as OrderedWith(T) {
  // TODO: fn Compare
  fn Less(self, other: Self) -> bool = "int.less";
  fn LessOrEquivalent(self, other: Self) -> bool = "int.less_eq";
  fn Greater(self, other: Self) -> bool = "int.greater";
  fn GreaterOrEquivalent(self, other: Self) -> bool = "int.greater_eq";
}
