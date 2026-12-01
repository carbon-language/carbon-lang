// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/full.carbon
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/lower/testdata/operators/overloaded.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/lower/testdata/operators/overloaded.carbon

class Number {
  var is_positive: bool;
}

impl Number as Core.Negate where .Result = Number {
  fn Op(self: Number) -> Number {
    return {.is_positive = not self.is_positive};
  }
}
impl Number as Core.MulWith(Number) where .Result = Number {
  fn Op(self: Number, other: Number) -> Number {
    return {.is_positive = (self.is_positive and other.is_positive) or
                            (not self.is_positive and not other.is_positive)};
  }
}
impl Number as Core.Div {
  fn Op(self: Number, other: Number) -> Number {
    return self * other;
  }
}
impl Number as Core.MulAssign {
  fn Op(ref self: Number, other: Number) {
    self.is_positive = (self.is_positive and other.is_positive) or
                       (not self.is_positive and not other.is_positive);
  }
}

fn Calculate(a: Number, b: Number) -> Number {
  return -a * b;
}

fn CalculateDiv(a: Number, b: Number) -> Number {
  return a / b;
}

fn CalculateMulAssign(ref a: Number, b: Number) {
  a *= b;
}

fn GenericMul[T: Core.Mul](a: T, b: T) -> T {
  return a * b;
}

fn GenericDiv[T: Core.Div](a: T, b: T) -> T {
  return a / b;
}

fn GenericMulAssign[T: Core.MulAssign](ref a: T, b: T) {
  a *= b;
}

fn GenericArithmetic[
    T: Core.Copy & Core.Destroy & Core.Add & Core.Sub & Core.Mul & Core.Div &
       Core.Mod & Core.AddAssign & Core.SubAssign & Core.MulAssign &
       Core.DivAssign & Core.ModAssign](ref a: T, b: T) -> T {
  a += b;
  a -= b;
  a *= b;
  a /= b;
  a %= b;
  return (a + b) - (a * b) + (a / b) + (a % b);
}

fn GenericBitwise[
    T: Core.Copy & Core.Destroy & Core.BitAnd & Core.BitOr & Core.BitXor &
       Core.LeftShift & Core.RightShift & Core.BitAndAssign &
       Core.BitOrAssign & Core.BitXorAssign & Core.LeftShiftAssign &
       Core.RightShiftAssign](ref a: T, b: T) -> T {
  a &= b;
  a |= b;
  a ^= b;
  a <<= b;
  a >>= b;
  return ((a & b) | (a ^ b)) | ((a << b) ^ (a >> b));
}

fn TestGeneric(a: Number, b: Number, ref c: Number, ref x: u32, y: u32) {
  let _: Number = GenericMul(a, b);
  let _: Number = GenericDiv(a, b);
  GenericMulAssign(ref c, b);
  let _: u32 = GenericArithmetic(ref x, y);
  let _: u32 = GenericBitwise(ref x, y);
}

// CHECK:STDOUT: ; ---
// CHECK:STDOUT: ; ModuleID = 'overloaded.carbon'
// CHECK:STDOUT: source_filename = "overloaded.carbon"
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.Number.Main:Negate.Core"(ptr sret({ i1 }) %return, ptr %self) #0 !dbg !16 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc19_36.1.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !21
// CHECK:STDOUT:   %.loc19_36.2 = load i8, ptr %.loc19_36.1.is_positive, align 1, !dbg !21
// CHECK:STDOUT:   %.loc19_36.21 = trunc i8 %.loc19_36.2 to i1, !dbg !21
// CHECK:STDOUT:   %.loc19_28 = xor i1 %.loc19_36.21, true, !dbg !22
// CHECK:STDOUT:   %.loc19_48.2.is_positive = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !23
// CHECK:STDOUT:   %.loc19_48.3 = zext i1 %.loc19_28 to i8, !dbg !23
// CHECK:STDOUT:   store i8 %.loc19_48.3, ptr %.loc19_48.2.is_positive, align 1, !dbg !23
// CHECK:STDOUT:   ret void, !dbg !24
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.Number.Main:MulWith.124acaad20680602.Core"(ptr sret({ i1 }) %return, ptr %self, ptr %other) #0 !dbg !26 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc24_33.1.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !33
// CHECK:STDOUT:   %.loc24_33.2 = load i8, ptr %.loc24_33.1.is_positive, align 1, !dbg !33
// CHECK:STDOUT:   %.loc24_33.21 = trunc i8 %.loc24_33.2 to i1, !dbg !33
// CHECK:STDOUT:   br i1 %.loc24_33.21, label %and.rhs.loc24, label %and.result.loc24, !dbg !33
// CHECK:STDOUT:
// CHECK:STDOUT: and.rhs.loc24:                                    ; preds = %entry
// CHECK:STDOUT:   %.loc24_55.1.is_positive = getelementptr inbounds nuw i8, ptr %other, i64 0, !dbg !34
// CHECK:STDOUT:   %.loc24_55.2 = load i8, ptr %.loc24_55.1.is_positive, align 1, !dbg !34
// CHECK:STDOUT:   %.loc24_55.22 = trunc i8 %.loc24_55.2 to i1, !dbg !34
// CHECK:STDOUT:   br label %and.result.loc24, !dbg !33
// CHECK:STDOUT:
// CHECK:STDOUT: and.result.loc24:                                 ; preds = %and.rhs.loc24, %entry
// CHECK:STDOUT:   %0 = phi i1 [ false, %entry ], [ %.loc24_55.22, %and.rhs.loc24 ]
// CHECK:STDOUT:   %.loc24_69.1 = xor i1 %0, true, !dbg !35
// CHECK:STDOUT:   br i1 %.loc24_69.1, label %or.rhs, label %or.result, !dbg !35
// CHECK:STDOUT:
// CHECK:STDOUT: or.rhs:                                           ; preds = %and.result.loc24
// CHECK:STDOUT:   %.loc25_38.1.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !36
// CHECK:STDOUT:   %.loc25_38.2 = load i8, ptr %.loc25_38.1.is_positive, align 1, !dbg !36
// CHECK:STDOUT:   %.loc25_38.23 = trunc i8 %.loc25_38.2 to i1, !dbg !36
// CHECK:STDOUT:   %.loc25_30 = xor i1 %.loc25_38.23, true, !dbg !37
// CHECK:STDOUT:   br i1 %.loc25_30, label %and.rhs.loc25, label %and.result.loc25, !dbg !37
// CHECK:STDOUT:
// CHECK:STDOUT: and.rhs.loc25:                                    ; preds = %or.rhs
// CHECK:STDOUT:   %.loc25_64.1.is_positive = getelementptr inbounds nuw i8, ptr %other, i64 0, !dbg !38
// CHECK:STDOUT:   %.loc25_64.2 = load i8, ptr %.loc25_64.1.is_positive, align 1, !dbg !38
// CHECK:STDOUT:   %.loc25_64.24 = trunc i8 %.loc25_64.2 to i1, !dbg !38
// CHECK:STDOUT:   %.loc25_55 = xor i1 %.loc25_64.24, true, !dbg !39
// CHECK:STDOUT:   br label %and.result.loc25, !dbg !37
// CHECK:STDOUT:
// CHECK:STDOUT: and.result.loc25:                                 ; preds = %and.rhs.loc25, %or.rhs
// CHECK:STDOUT:   %1 = phi i1 [ false, %or.rhs ], [ %.loc25_55, %and.rhs.loc25 ]
// CHECK:STDOUT:   br label %or.result, !dbg !35
// CHECK:STDOUT:
// CHECK:STDOUT: or.result:                                        ; preds = %and.result.loc25, %and.result.loc24
// CHECK:STDOUT:   %2 = phi i1 [ true, %and.result.loc24 ], [ %1, %and.result.loc25 ]
// CHECK:STDOUT:   %.loc25_77.2.is_positive = getelementptr inbounds nuw i8, ptr %return, i64 0, !dbg !40
// CHECK:STDOUT:   %.loc25_77.3 = zext i1 %2 to i8, !dbg !40
// CHECK:STDOUT:   store i8 %.loc25_77.3, ptr %.loc25_77.2.is_positive, align 1, !dbg !40
// CHECK:STDOUT:   ret void, !dbg !41
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.Number.Main:DivWith.124acaad20680602.Core"(ptr sret({ i1 }) %return, ptr %self, ptr %other) #0 !dbg !43 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:MulWith.124acaad20680602.Core"(ptr %return, ptr %self, ptr %other), !dbg !50
// CHECK:STDOUT:   ret void, !dbg !52
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @"_COp.Number.Main:MulAssignWith.124acaad20680602.Core"(ptr %self, ptr %other) #0 !dbg !54 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc35_9.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !59
// CHECK:STDOUT:   %.loc35_29.1.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !60
// CHECK:STDOUT:   %.loc35_29.2 = load i8, ptr %.loc35_29.1.is_positive, align 1, !dbg !60
// CHECK:STDOUT:   %.loc35_29.21 = trunc i8 %.loc35_29.2 to i1, !dbg !60
// CHECK:STDOUT:   br i1 %.loc35_29.21, label %and.rhs.loc35, label %and.result.loc35, !dbg !60
// CHECK:STDOUT:
// CHECK:STDOUT: and.rhs.loc35:                                    ; preds = %entry
// CHECK:STDOUT:   %.loc35_51.1.is_positive = getelementptr inbounds nuw i8, ptr %other, i64 0, !dbg !61
// CHECK:STDOUT:   %.loc35_51.2 = load i8, ptr %.loc35_51.1.is_positive, align 1, !dbg !61
// CHECK:STDOUT:   %.loc35_51.22 = trunc i8 %.loc35_51.2 to i1, !dbg !61
// CHECK:STDOUT:   br label %and.result.loc35, !dbg !60
// CHECK:STDOUT:
// CHECK:STDOUT: and.result.loc35:                                 ; preds = %and.rhs.loc35, %entry
// CHECK:STDOUT:   %0 = phi i1 [ false, %entry ], [ %.loc35_51.22, %and.rhs.loc35 ]
// CHECK:STDOUT:   %.loc35_65.1 = xor i1 %0, true, !dbg !62
// CHECK:STDOUT:   br i1 %.loc35_65.1, label %or.rhs, label %or.result, !dbg !62
// CHECK:STDOUT:
// CHECK:STDOUT: or.rhs:                                           ; preds = %and.result.loc35
// CHECK:STDOUT:   %.loc36_33.1.is_positive = getelementptr inbounds nuw i8, ptr %self, i64 0, !dbg !63
// CHECK:STDOUT:   %.loc36_33.2 = load i8, ptr %.loc36_33.1.is_positive, align 1, !dbg !63
// CHECK:STDOUT:   %.loc36_33.23 = trunc i8 %.loc36_33.2 to i1, !dbg !63
// CHECK:STDOUT:   %.loc36_25 = xor i1 %.loc36_33.23, true, !dbg !64
// CHECK:STDOUT:   br i1 %.loc36_25, label %and.rhs.loc36, label %and.result.loc36, !dbg !64
// CHECK:STDOUT:
// CHECK:STDOUT: and.rhs.loc36:                                    ; preds = %or.rhs
// CHECK:STDOUT:   %.loc36_59.1.is_positive = getelementptr inbounds nuw i8, ptr %other, i64 0, !dbg !65
// CHECK:STDOUT:   %.loc36_59.2 = load i8, ptr %.loc36_59.1.is_positive, align 1, !dbg !65
// CHECK:STDOUT:   %.loc36_59.24 = trunc i8 %.loc36_59.2 to i1, !dbg !65
// CHECK:STDOUT:   %.loc36_50 = xor i1 %.loc36_59.24, true, !dbg !66
// CHECK:STDOUT:   br label %and.result.loc36, !dbg !64
// CHECK:STDOUT:
// CHECK:STDOUT: and.result.loc36:                                 ; preds = %and.rhs.loc36, %or.rhs
// CHECK:STDOUT:   %1 = phi i1 [ false, %or.rhs ], [ %.loc36_50, %and.rhs.loc36 ]
// CHECK:STDOUT:   br label %or.result, !dbg !62
// CHECK:STDOUT:
// CHECK:STDOUT: or.result:                                        ; preds = %and.result.loc36, %and.result.loc35
// CHECK:STDOUT:   %2 = phi i1 [ true, %and.result.loc35 ], [ %1, %and.result.loc36 ]
// CHECK:STDOUT:   %3 = zext i1 %2 to i8, !dbg !59
// CHECK:STDOUT:   store i8 %3, ptr %.loc35_9.is_positive, align 1, !dbg !59
// CHECK:STDOUT:   ret void, !dbg !67
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCalculate.Main(ptr sret({ i1 }) %return, ptr %a, ptr %b) #0 !dbg !69 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc41_10.1.temp = alloca { i1 }, align 1, !dbg !77
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc41_10.1.temp), !dbg !77
// CHECK:STDOUT:   call void @"_COp.Number.Main:Negate.Core"(ptr %.loc41_10.1.temp, ptr %a), !dbg !77
// CHECK:STDOUT:   call void @"_COp.Number.Main:MulWith.124acaad20680602.Core"(ptr %return, ptr %.loc41_10.1.temp, ptr %b), !dbg !77
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.7f8479fbb1a0ad0f(ptr %.loc41_10.1.temp), !dbg !77
// CHECK:STDOUT:   ret void, !dbg !81
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCalculateDiv.Main(ptr sret({ i1 }) %return, ptr %a, ptr %b) #0 !dbg !83 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:DivWith.124acaad20680602.Core"(ptr %return, ptr %a, ptr %b), !dbg !90
// CHECK:STDOUT:   ret void, !dbg !92
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CCalculateMulAssign.Main(ptr %a, ptr %b) #0 !dbg !94 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:MulAssignWith.124acaad20680602.Core"(ptr %a, ptr %b), !dbg !99
// CHECK:STDOUT:   ret void, !dbg !101
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define void @_CTestGeneric.Main(ptr %a, ptr %b, ptr %c, ptr %x, i32 %y) #0 !dbg !103 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc90_34.5.temp = alloca { i1 }, align 1, !dbg !116
// CHECK:STDOUT:   %.loc91_34.5.temp = alloca { i1 }, align 1, !dbg !121
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc90_34.5.temp), !dbg !116
// CHECK:STDOUT:   call void @_CGenericMul.Main.d08cf41c1315b1dc(ptr %.loc90_34.5.temp, ptr %a, ptr %b), !dbg !116
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc91_34.5.temp), !dbg !121
// CHECK:STDOUT:   call void @_CGenericDiv.Main.14ed27a6ee9f03fc(ptr %.loc91_34.5.temp, ptr %a, ptr %b), !dbg !121
// CHECK:STDOUT:   call void @_CGenericMulAssign.Main.14ed27a6ee9f03fc(ptr %c, ptr %b), !dbg !127
// CHECK:STDOUT:   %GenericArithmetic.call = call i32 @_CGenericArithmetic.Main.5ca27a73e80d6b45(ptr %x, i32 %y), !dbg !131
// CHECK:STDOUT:   %GenericBitwise.call = call i32 @_CGenericBitwise.Main.f92613992234a1d6(ptr %x, i32 %y), !dbg !139
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.7f8479fbb1a0ad0f(ptr %.loc91_34.5.temp), !dbg !121
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.7f8479fbb1a0ad0f(ptr %.loc90_34.5.temp), !dbg !116
// CHECK:STDOUT:   ret void, !dbg !142
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
// CHECK:STDOUT: declare void @llvm.lifetime.start.p0(ptr captures(none)) #1
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.7f8479fbb1a0ad0f(ptr %t) #0 !dbg !145 {
// CHECK:STDOUT:   ret void, !dbg !150
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CGenericMul.Main.d08cf41c1315b1dc(ptr sret({ i1 }) %return, ptr %a, ptr %b) #0 !dbg !152 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:MulWith.124acaad20680602.Core"(ptr %return, ptr %a, ptr %b), !dbg !159
// CHECK:STDOUT:   ret void, !dbg !161
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CGenericDiv.Main.14ed27a6ee9f03fc(ptr sret({ i1 }) %return, ptr %a, ptr %b) #0 !dbg !163 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:DivWith.124acaad20680602.Core"(ptr %return, ptr %a, ptr %b), !dbg !170
// CHECK:STDOUT:   ret void, !dbg !172
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CGenericMulAssign.Main.14ed27a6ee9f03fc(ptr %a, ptr %b) #0 !dbg !174 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   call void @"_COp.Number.Main:MulAssignWith.124acaad20680602.Core"(ptr %a, ptr %b), !dbg !179
// CHECK:STDOUT:   ret void, !dbg !181
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CGenericArithmetic.Main.5ca27a73e80d6b45(ptr %a, i32 %b) #0 !dbg !183 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc73_13.2.temp = alloca i32, align 4, !dbg !202
// CHECK:STDOUT:   %.loc73_23.2.temp = alloca i32, align 4, !dbg !204
// CHECK:STDOUT:   %.loc73_18.2.temp = alloca i32, align 4, !dbg !206
// CHECK:STDOUT:   %.loc73_33.2.temp = alloca i32, align 4, !dbg !207
// CHECK:STDOUT:   %.loc73_28.2.temp = alloca i32, align 4, !dbg !206
// CHECK:STDOUT:   %.loc73_43.2.temp = alloca i32, align 4, !dbg !209
// CHECK:STDOUT:   call void @"_COp:thunk:AddAssignWith.03689a112aff8ff9.Core:UInt.9452f4c51951679b.Core:AddAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !190
// CHECK:STDOUT:   call void @"_COp:thunk:SubAssignWith.746c0460e15898f0.Core:UInt.9452f4c51951679b.Core:SubAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !194
// CHECK:STDOUT:   call void @"_COp:thunk:MulAssignWith.d888a541870a2f88.Core:UInt.9452f4c51951679b.Core:MulAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !196
// CHECK:STDOUT:   call void @"_COp:thunk:DivAssignWith.4e62faba5c1dc840.Core:UInt.9452f4c51951679b.Core:DivAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !198
// CHECK:STDOUT:   call void @"_COp:thunk:ModAssignWith.a30eea9c8c788e29.Core:UInt.9452f4c51951679b.Core:ModAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !200
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_13.2.temp), !dbg !202
// CHECK:STDOUT:   %.loc73_11 = load i32, ptr %a, align 4, !dbg !202
// CHECK:STDOUT:   %AddWith.WithSelf.Op.call.loc73_13 = add i32 %.loc73_11, %b, !dbg !202
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_23.2.temp), !dbg !204
// CHECK:STDOUT:   %.loc73_21 = load i32, ptr %a, align 4, !dbg !204
// CHECK:STDOUT:   %MulWith.WithSelf.Op.call = mul i32 %.loc73_21, %b, !dbg !204
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_18.2.temp), !dbg !206
// CHECK:STDOUT:   store i32 %AddWith.WithSelf.Op.call.loc73_13, ptr %.loc73_13.2.temp, align 4, !dbg !202
// CHECK:STDOUT:   %.loc73_13.4 = load i32, ptr %.loc73_13.2.temp, align 4, !dbg !202
// CHECK:STDOUT:   store i32 %MulWith.WithSelf.Op.call, ptr %.loc73_23.2.temp, align 4, !dbg !204
// CHECK:STDOUT:   %.loc73_23.4 = load i32, ptr %.loc73_23.2.temp, align 4, !dbg !204
// CHECK:STDOUT:   %SubWith.WithSelf.Op.call = sub i32 %.loc73_13.4, %.loc73_23.4, !dbg !206
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_33.2.temp), !dbg !207
// CHECK:STDOUT:   %.loc73_31 = load i32, ptr %a, align 4, !dbg !207
// CHECK:STDOUT:   %DivWith.WithSelf.Op.call = udiv i32 %.loc73_31, %b, !dbg !207
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_28.2.temp), !dbg !206
// CHECK:STDOUT:   store i32 %SubWith.WithSelf.Op.call, ptr %.loc73_18.2.temp, align 4, !dbg !206
// CHECK:STDOUT:   %.loc73_18.4 = load i32, ptr %.loc73_18.2.temp, align 4, !dbg !206
// CHECK:STDOUT:   store i32 %DivWith.WithSelf.Op.call, ptr %.loc73_33.2.temp, align 4, !dbg !207
// CHECK:STDOUT:   %.loc73_33.4 = load i32, ptr %.loc73_33.2.temp, align 4, !dbg !207
// CHECK:STDOUT:   %AddWith.WithSelf.Op.call.loc73_28 = add i32 %.loc73_18.4, %.loc73_33.4, !dbg !206
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc73_43.2.temp), !dbg !209
// CHECK:STDOUT:   %.loc73_41 = load i32, ptr %a, align 4, !dbg !209
// CHECK:STDOUT:   %ModWith.WithSelf.Op.call = urem i32 %.loc73_41, %b, !dbg !209
// CHECK:STDOUT:   store i32 %AddWith.WithSelf.Op.call.loc73_28, ptr %.loc73_28.2.temp, align 4, !dbg !206
// CHECK:STDOUT:   %.loc73_28.4 = load i32, ptr %.loc73_28.2.temp, align 4, !dbg !206
// CHECK:STDOUT:   store i32 %ModWith.WithSelf.Op.call, ptr %.loc73_43.2.temp, align 4, !dbg !209
// CHECK:STDOUT:   %.loc73_43.4 = load i32, ptr %.loc73_43.2.temp, align 4, !dbg !209
// CHECK:STDOUT:   %AddWith.WithSelf.Op.call.loc73_38 = add i32 %.loc73_28.4, %.loc73_43.4, !dbg !206
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_43.2.temp), !dbg !209
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_28.2.temp), !dbg !206
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_33.2.temp), !dbg !207
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_18.2.temp), !dbg !206
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_23.2.temp), !dbg !204
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc73_13.2.temp), !dbg !202
// CHECK:STDOUT:   ret i32 %AddWith.WithSelf.Op.call.loc73_38, !dbg !213
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @_CGenericBitwise.Main.f92613992234a1d6(ptr %a, i32 %b) #0 !dbg !215 {
// CHECK:STDOUT: entry:
// CHECK:STDOUT:   %.loc86_14.2.temp = alloca i32, align 4, !dbg !232
// CHECK:STDOUT:   %.loc86_24.2.temp = alloca i32, align 4, !dbg !234
// CHECK:STDOUT:   %.loc86_19.2.temp = alloca i32, align 4, !dbg !236
// CHECK:STDOUT:   %.loc86_36.2.temp = alloca i32, align 4, !dbg !237
// CHECK:STDOUT:   %.loc86_47.2.temp = alloca i32, align 4, !dbg !239
// CHECK:STDOUT:   %.loc86_42.2.temp = alloca i32, align 4, !dbg !241
// CHECK:STDOUT:   call void @"_COp:thunk:BitAndAssignWith.8b3ad9f7b42a617b.Core:UInt.9452f4c51951679b.Core:BitAndAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !222
// CHECK:STDOUT:   call void @"_COp:thunk:BitOrAssignWith.2640c3c555bf1274.Core:UInt.9452f4c51951679b.Core:BitOrAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !224
// CHECK:STDOUT:   call void @"_COp:thunk:BitXorAssignWith.0bc4e9852e2182b6.Core:UInt.9452f4c51951679b.Core:BitXorAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !226
// CHECK:STDOUT:   call void @"_COp:thunk:LeftShiftAssignWith.07eab5aac2f19589.Core:UInt.9452f4c51951679b.Core:LeftShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !228
// CHECK:STDOUT:   call void @"_COp:thunk:RightShiftAssignWith.6142f39d2fc5fb60.Core:UInt.9452f4c51951679b.Core:RightShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %a, i32 %b), !dbg !230
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_14.2.temp), !dbg !232
// CHECK:STDOUT:   %.loc86_12 = load i32, ptr %a, align 4, !dbg !232
// CHECK:STDOUT:   %BitAndWith.WithSelf.Op.call = and i32 %.loc86_12, %b, !dbg !232
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_24.2.temp), !dbg !234
// CHECK:STDOUT:   %.loc86_22 = load i32, ptr %a, align 4, !dbg !234
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.call.loc86_24 = xor i32 %.loc86_22, %b, !dbg !234
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_19.2.temp), !dbg !236
// CHECK:STDOUT:   store i32 %BitAndWith.WithSelf.Op.call, ptr %.loc86_14.2.temp, align 4, !dbg !232
// CHECK:STDOUT:   %.loc86_14.4 = load i32, ptr %.loc86_14.2.temp, align 4, !dbg !232
// CHECK:STDOUT:   store i32 %BitXorWith.WithSelf.Op.call.loc86_24, ptr %.loc86_24.2.temp, align 4, !dbg !234
// CHECK:STDOUT:   %.loc86_24.4 = load i32, ptr %.loc86_24.2.temp, align 4, !dbg !234
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.call.loc86_19 = or i32 %.loc86_14.4, %.loc86_24.4, !dbg !236
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_36.2.temp), !dbg !237
// CHECK:STDOUT:   %.loc86_34 = load i32, ptr %a, align 4, !dbg !237
// CHECK:STDOUT:   %LeftShiftWith.WithSelf.Op.call = shl i32 %.loc86_34, %b, !dbg !237
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_47.2.temp), !dbg !239
// CHECK:STDOUT:   %.loc86_45 = load i32, ptr %a, align 4, !dbg !239
// CHECK:STDOUT:   %RightShiftWith.WithSelf.Op.call = lshr i32 %.loc86_45, %b, !dbg !239
// CHECK:STDOUT:   call void @llvm.lifetime.start.p0(ptr %.loc86_42.2.temp), !dbg !241
// CHECK:STDOUT:   store i32 %LeftShiftWith.WithSelf.Op.call, ptr %.loc86_36.2.temp, align 4, !dbg !237
// CHECK:STDOUT:   %.loc86_36.4 = load i32, ptr %.loc86_36.2.temp, align 4, !dbg !237
// CHECK:STDOUT:   store i32 %RightShiftWith.WithSelf.Op.call, ptr %.loc86_47.2.temp, align 4, !dbg !239
// CHECK:STDOUT:   %.loc86_47.4 = load i32, ptr %.loc86_47.2.temp, align 4, !dbg !239
// CHECK:STDOUT:   %BitXorWith.WithSelf.Op.call.loc86_42 = xor i32 %.loc86_36.4, %.loc86_47.4, !dbg !241
// CHECK:STDOUT:   store i32 %BitOrWith.WithSelf.Op.call.loc86_19, ptr %.loc86_19.2.temp, align 4, !dbg !236
// CHECK:STDOUT:   %.loc86_19.4 = load i32, ptr %.loc86_19.2.temp, align 4, !dbg !236
// CHECK:STDOUT:   store i32 %BitXorWith.WithSelf.Op.call.loc86_42, ptr %.loc86_42.2.temp, align 4, !dbg !241
// CHECK:STDOUT:   %.loc86_42.4 = load i32, ptr %.loc86_42.2.temp, align 4, !dbg !241
// CHECK:STDOUT:   %BitOrWith.WithSelf.Op.call.loc86_30 = or i32 %.loc86_19.4, %.loc86_42.4, !dbg !242
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_42.2.temp), !dbg !241
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_19.2.temp), !dbg !236
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_47.2.temp), !dbg !239
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_36.2.temp), !dbg !237
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_24.2.temp), !dbg !234
// CHECK:STDOUT:   call void @_CSelfDestruct.Core.ff339b9821763c59(ptr %.loc86_14.2.temp), !dbg !232
// CHECK:STDOUT:   ret i32 %BitOrWith.WithSelf.Op.call.loc86_30, !dbg !243
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:AddAssignWith.03689a112aff8ff9.Core:UInt.9452f4c51951679b.Core:AddAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !246 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !250
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !250
// CHECK:STDOUT:   %3 = add i32 %2, %1, !dbg !250
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !250
// CHECK:STDOUT:   ret void, !dbg !250
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:SubAssignWith.746c0460e15898f0.Core:UInt.9452f4c51951679b.Core:SubAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !254 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !258
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !258
// CHECK:STDOUT:   %3 = sub i32 %2, %1, !dbg !258
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !258
// CHECK:STDOUT:   ret void, !dbg !258
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:MulAssignWith.d888a541870a2f88.Core:UInt.9452f4c51951679b.Core:MulAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !260 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !264
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !264
// CHECK:STDOUT:   %3 = mul i32 %2, %1, !dbg !264
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !264
// CHECK:STDOUT:   ret void, !dbg !264
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:DivAssignWith.4e62faba5c1dc840.Core:UInt.9452f4c51951679b.Core:DivAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !266 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !270
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !270
// CHECK:STDOUT:   %3 = udiv i32 %2, %1, !dbg !270
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !270
// CHECK:STDOUT:   ret void, !dbg !270
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:ModAssignWith.a30eea9c8c788e29.Core:UInt.9452f4c51951679b.Core:ModAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !272 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !276
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !276
// CHECK:STDOUT:   %3 = urem i32 %2, %1, !dbg !276
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !276
// CHECK:STDOUT:   ret void, !dbg !276
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr void @_CSelfDestruct.Core.ff339b9821763c59(ptr %t) #0 !dbg !278 {
// CHECK:STDOUT:   ret void, !dbg !283
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:BitAndAssignWith.8b3ad9f7b42a617b.Core:UInt.9452f4c51951679b.Core:BitAndAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !285 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !289
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !289
// CHECK:STDOUT:   %3 = and i32 %2, %1, !dbg !289
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !289
// CHECK:STDOUT:   ret void, !dbg !289
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:BitOrAssignWith.2640c3c555bf1274.Core:UInt.9452f4c51951679b.Core:BitOrAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !291 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !295
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !295
// CHECK:STDOUT:   %3 = or i32 %2, %1, !dbg !295
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !295
// CHECK:STDOUT:   ret void, !dbg !295
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:BitXorAssignWith.0bc4e9852e2182b6.Core:UInt.9452f4c51951679b.Core:BitXorAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !297 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !301
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !301
// CHECK:STDOUT:   %3 = xor i32 %2, %1, !dbg !301
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !301
// CHECK:STDOUT:   ret void, !dbg !301
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:LeftShiftAssignWith.07eab5aac2f19589.Core:UInt.9452f4c51951679b.Core:LeftShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !303 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !307
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !307
// CHECK:STDOUT:   %3 = shl i32 %2, %1, !dbg !307
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !307
// CHECK:STDOUT:   ret void, !dbg !307
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: alwaysinline nounwind
// CHECK:STDOUT: define linkonce_odr void @"_COp:thunk:RightShiftAssignWith.6142f39d2fc5fb60.Core:UInt.9452f4c51951679b.Core:RightShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712"(ptr %self, i32 %other) #2 !dbg !309 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %other), !dbg !313
// CHECK:STDOUT:   %2 = load i32, ptr %self, align 4, !dbg !313
// CHECK:STDOUT:   %3 = lshr i32 %2, %1, !dbg !313
// CHECK:STDOUT:   store i32 %3, ptr %self, align 4, !dbg !313
// CHECK:STDOUT:   ret void, !dbg !313
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa"(i32 %self) #0 !dbg !315 {
// CHECK:STDOUT:   %1 = call i32 @"_CConvert.UInt.9452f4c51951679b.Core:FromUInt.180681b028ad46dc.Core.29b9f977f12c3f24"(i32 %self), !dbg !321
// CHECK:STDOUT:   ret i32 %1, !dbg !322
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @"_CConvert.UInt.9452f4c51951679b.Core:FromUInt.180681b028ad46dc.Core.29b9f977f12c3f24"(i32 %from) #0 !dbg !324 {
// CHECK:STDOUT:   %1 = call i32 @"_CAsUInt.UInt.9452f4c51951679b.Core:AnyUInt.Core.be1e879c1ad406d8"(i32 %from), !dbg !329
// CHECK:STDOUT:   ret i32 %1, !dbg !331
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; Function Attrs: nounwind
// CHECK:STDOUT: define linkonce_odr i32 @"_CAsUInt.UInt.9452f4c51951679b.Core:AnyUInt.Core.be1e879c1ad406d8"(i32 %self) #0 !dbg !333 {
// CHECK:STDOUT:   ret i32 %self, !dbg !339
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: ; uselistorder directives
// CHECK:STDOUT: uselistorder ptr @llvm.lifetime.start.p0, { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 13, 12 }
// CHECK:STDOUT: uselistorder ptr @_CSelfDestruct.Core.7f8479fbb1a0ad0f, { 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @_CSelfDestruct.Core.ff339b9821763c59, { 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT: uselistorder ptr @"_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa", { 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 }
// CHECK:STDOUT:
// CHECK:STDOUT: attributes #0 = { nounwind }
// CHECK:STDOUT: attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
// CHECK:STDOUT: attributes #2 = { alwaysinline nounwind }
// CHECK:STDOUT:
// CHECK:STDOUT: !llvm.dbg.cu = !{!5}
// CHECK:STDOUT: !llvm.module.flags = !{!2, !3}
// CHECK:STDOUT:
// CHECK:STDOUT: !2 = !{i32 7, !"Dwarf Version", i32 5}
// CHECK:STDOUT: !3 = !{i32 2, !"Debug Info Version", i32 3}
// CHECK:STDOUT: !4 = !DIFile(filename: "overloaded.carbon", directory: "")
// CHECK:STDOUT: !5 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, producer: "carbon", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
// CHECK:STDOUT: !6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_unsigned)
// CHECK:STDOUT: !7 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)
// CHECK:STDOUT: !8 = !{!7, !7}
// CHECK:STDOUT: !9 = !DISubroutineType(types: !8)
// CHECK:STDOUT: !10 = !{!7, !7, !7}
// CHECK:STDOUT: !11 = !DISubroutineType(types: !10)
// CHECK:STDOUT: !12 = !{null, !7, !7}
// CHECK:STDOUT: !13 = !DISubroutineType(types: !12)
// CHECK:STDOUT: !14 = !{null, !7, !7, !7, !6, !6}
// CHECK:STDOUT: !15 = !DISubroutineType(types: !14)
// CHECK:STDOUT: !16 = distinct !DISubprogram(name: "Op", linkageName: "_COp.Number.Main:Negate.Core", scope: null, file: !4, line: 18, type: !9, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !25)
// CHECK:STDOUT: !17 = !DILocalVariable(arg: 1, scope: !16, type: !7)
// CHECK:STDOUT: !21 = !DILocation(line: 19, column: 32, scope: !16)
// CHECK:STDOUT: !22 = !DILocation(line: 19, column: 28, scope: !16)
// CHECK:STDOUT: !23 = !DILocation(line: 19, column: 12, scope: !16)
// CHECK:STDOUT: !24 = !DILocation(line: 19, column: 5, scope: !16)
// CHECK:STDOUT: !25 = !{!17}
// CHECK:STDOUT: !26 = distinct !DISubprogram(name: "Op", linkageName: "_COp.Number.Main:MulWith.124acaad20680602.Core", scope: null, file: !4, line: 23, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !42)
// CHECK:STDOUT: !27 = !DILocalVariable(arg: 1, scope: !26, type: !7)
// CHECK:STDOUT: !28 = !DILocalVariable(arg: 2, scope: !26, type: !7)
// CHECK:STDOUT: !33 = !DILocation(line: 24, column: 29, scope: !26)
// CHECK:STDOUT: !34 = !DILocation(line: 24, column: 50, scope: !26)
// CHECK:STDOUT: !35 = !DILocation(line: 24, column: 28, scope: !26)
// CHECK:STDOUT: !36 = !DILocation(line: 25, column: 34, scope: !26)
// CHECK:STDOUT: !37 = !DILocation(line: 25, column: 30, scope: !26)
// CHECK:STDOUT: !38 = !DILocation(line: 25, column: 59, scope: !26)
// CHECK:STDOUT: !39 = !DILocation(line: 25, column: 55, scope: !26)
// CHECK:STDOUT: !40 = !DILocation(line: 24, column: 12, scope: !26)
// CHECK:STDOUT: !41 = !DILocation(line: 24, column: 5, scope: !26)
// CHECK:STDOUT: !42 = !{!27, !28}
// CHECK:STDOUT: !43 = distinct !DISubprogram(name: "Op", linkageName: "_COp.Number.Main:DivWith.124acaad20680602.Core", scope: null, file: !4, line: 29, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !53)
// CHECK:STDOUT: !44 = !DILocalVariable(arg: 1, scope: !43, type: !7)
// CHECK:STDOUT: !45 = !DILocalVariable(arg: 2, scope: !43, type: !7)
// CHECK:STDOUT: !50 = !DILocation(line: 30, column: 12, scope: !43)
// CHECK:STDOUT: !52 = !DILocation(line: 30, column: 5, scope: !43)
// CHECK:STDOUT: !53 = !{!44, !45}
// CHECK:STDOUT: !54 = distinct !DISubprogram(name: "Op", linkageName: "_COp.Number.Main:MulAssignWith.124acaad20680602.Core", scope: null, file: !4, line: 34, type: !13, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !68)
// CHECK:STDOUT: !55 = !DILocalVariable(arg: 1, scope: !54, type: !7)
// CHECK:STDOUT: !56 = !DILocalVariable(arg: 2, scope: !54, type: !7)
// CHECK:STDOUT: !59 = !DILocation(line: 35, column: 5, scope: !54)
// CHECK:STDOUT: !60 = !DILocation(line: 35, column: 25, scope: !54)
// CHECK:STDOUT: !61 = !DILocation(line: 35, column: 46, scope: !54)
// CHECK:STDOUT: !62 = !DILocation(line: 35, column: 24, scope: !54)
// CHECK:STDOUT: !63 = !DILocation(line: 36, column: 29, scope: !54)
// CHECK:STDOUT: !64 = !DILocation(line: 36, column: 25, scope: !54)
// CHECK:STDOUT: !65 = !DILocation(line: 36, column: 54, scope: !54)
// CHECK:STDOUT: !66 = !DILocation(line: 36, column: 50, scope: !54)
// CHECK:STDOUT: !67 = !DILocation(line: 34, column: 3, scope: !54)
// CHECK:STDOUT: !68 = !{!55, !56}
// CHECK:STDOUT: !69 = distinct !DISubprogram(name: "Calculate", linkageName: "_CCalculate.Main", scope: null, file: !4, line: 40, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !82)
// CHECK:STDOUT: !70 = !DILocalVariable(arg: 1, scope: !69, type: !7)
// CHECK:STDOUT: !71 = !DILocalVariable(arg: 2, scope: !69, type: !7)
// CHECK:STDOUT: !77 = !DILocation(line: 41, column: 10, scope: !69)
// CHECK:STDOUT: !79 = !{null, !7}
// CHECK:STDOUT: !80 = !DISubroutineType(types: !79)
// CHECK:STDOUT: !81 = !DILocation(line: 41, column: 3, scope: !69)
// CHECK:STDOUT: !82 = !{!70, !71}
// CHECK:STDOUT: !83 = distinct !DISubprogram(name: "CalculateDiv", linkageName: "_CCalculateDiv.Main", scope: null, file: !4, line: 44, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !93)
// CHECK:STDOUT: !84 = !DILocalVariable(arg: 1, scope: !83, type: !7)
// CHECK:STDOUT: !85 = !DILocalVariable(arg: 2, scope: !83, type: !7)
// CHECK:STDOUT: !90 = !DILocation(line: 45, column: 10, scope: !83)
// CHECK:STDOUT: !92 = !DILocation(line: 45, column: 3, scope: !83)
// CHECK:STDOUT: !93 = !{!84, !85}
// CHECK:STDOUT: !94 = distinct !DISubprogram(name: "CalculateMulAssign", linkageName: "_CCalculateMulAssign.Main", scope: null, file: !4, line: 48, type: !13, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !102)
// CHECK:STDOUT: !95 = !DILocalVariable(arg: 1, scope: !94, type: !7)
// CHECK:STDOUT: !96 = !DILocalVariable(arg: 2, scope: !94, type: !7)
// CHECK:STDOUT: !99 = !DILocation(line: 49, column: 3, scope: !94)
// CHECK:STDOUT: !101 = !DILocation(line: 48, column: 1, scope: !94)
// CHECK:STDOUT: !102 = !{!95, !96}
// CHECK:STDOUT: !103 = distinct !DISubprogram(name: "TestGeneric", linkageName: "_CTestGeneric.Main", scope: null, file: !4, line: 89, type: !15, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !143)
// CHECK:STDOUT: !104 = !DILocalVariable(arg: 1, scope: !103, type: !7)
// CHECK:STDOUT: !105 = !DILocalVariable(arg: 2, scope: !103, type: !7)
// CHECK:STDOUT: !106 = !DILocalVariable(arg: 3, scope: !103, type: !7)
// CHECK:STDOUT: !107 = !DILocalVariable(arg: 4, scope: !103, type: !6)
// CHECK:STDOUT: !108 = !DILocalVariable(arg: 5, scope: !103, type: !6)
// CHECK:STDOUT: !116 = !DILocation(line: 90, column: 19, scope: !103)
// CHECK:STDOUT: !121 = !DILocation(line: 91, column: 19, scope: !103)
// CHECK:STDOUT: !127 = !DILocation(line: 92, column: 3, scope: !103)
// CHECK:STDOUT: !131 = !DILocation(line: 93, column: 16, scope: !103)
// CHECK:STDOUT: !132 = !{!6, !6, !6}
// CHECK:STDOUT: !133 = !DISubroutineType(types: !132)
// CHECK:STDOUT: !139 = !DILocation(line: 94, column: 16, scope: !103)
// CHECK:STDOUT: !142 = !DILocation(line: 89, column: 1, scope: !103)
// CHECK:STDOUT: !143 = !{!104, !105, !106, !107, !108}
// CHECK:STDOUT: !144 = !DIFile(filename: "{{.*}}/prelude/destroy.carbon", directory: "")
// CHECK:STDOUT: !145 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.7f8479fbb1a0ad0f", scope: null, file: !144, line: 35, type: !80, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !151)
// CHECK:STDOUT: !146 = !DILocalVariable(arg: 1, scope: !145, type: !7)
// CHECK:STDOUT: !150 = !DILocation(line: 35, column: 1, scope: !145)
// CHECK:STDOUT: !151 = !{!146}
// CHECK:STDOUT: !152 = distinct !DISubprogram(name: "GenericMul", linkageName: "_CGenericMul.Main.d08cf41c1315b1dc", scope: null, file: !4, line: 52, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !162)
// CHECK:STDOUT: !153 = !DILocalVariable(arg: 1, scope: !152, type: !7)
// CHECK:STDOUT: !154 = !DILocalVariable(arg: 2, scope: !152, type: !7)
// CHECK:STDOUT: !159 = !DILocation(line: 53, column: 10, scope: !152)
// CHECK:STDOUT: !161 = !DILocation(line: 53, column: 3, scope: !152)
// CHECK:STDOUT: !162 = !{!153, !154}
// CHECK:STDOUT: !163 = distinct !DISubprogram(name: "GenericDiv", linkageName: "_CGenericDiv.Main.14ed27a6ee9f03fc", scope: null, file: !4, line: 56, type: !11, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !173)
// CHECK:STDOUT: !164 = !DILocalVariable(arg: 1, scope: !163, type: !7)
// CHECK:STDOUT: !165 = !DILocalVariable(arg: 2, scope: !163, type: !7)
// CHECK:STDOUT: !170 = !DILocation(line: 57, column: 10, scope: !163)
// CHECK:STDOUT: !172 = !DILocation(line: 57, column: 3, scope: !163)
// CHECK:STDOUT: !173 = !{!164, !165}
// CHECK:STDOUT: !174 = distinct !DISubprogram(name: "GenericMulAssign", linkageName: "_CGenericMulAssign.Main.14ed27a6ee9f03fc", scope: null, file: !4, line: 60, type: !13, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !182)
// CHECK:STDOUT: !175 = !DILocalVariable(arg: 1, scope: !174, type: !7)
// CHECK:STDOUT: !176 = !DILocalVariable(arg: 2, scope: !174, type: !7)
// CHECK:STDOUT: !179 = !DILocation(line: 61, column: 3, scope: !174)
// CHECK:STDOUT: !181 = !DILocation(line: 60, column: 1, scope: !174)
// CHECK:STDOUT: !182 = !{!175, !176}
// CHECK:STDOUT: !183 = distinct !DISubprogram(name: "GenericArithmetic", linkageName: "_CGenericArithmetic.Main.5ca27a73e80d6b45", scope: null, file: !4, line: 64, type: !133, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !214)
// CHECK:STDOUT: !184 = !DILocalVariable(arg: 1, scope: !183, type: !6)
// CHECK:STDOUT: !185 = !DILocalVariable(arg: 2, scope: !183, type: !6)
// CHECK:STDOUT: !190 = !DILocation(line: 68, column: 3, scope: !183)
// CHECK:STDOUT: !192 = !{null, !6, !6}
// CHECK:STDOUT: !193 = !DISubroutineType(types: !192)
// CHECK:STDOUT: !194 = !DILocation(line: 69, column: 3, scope: !183)
// CHECK:STDOUT: !196 = !DILocation(line: 70, column: 3, scope: !183)
// CHECK:STDOUT: !198 = !DILocation(line: 71, column: 3, scope: !183)
// CHECK:STDOUT: !200 = !DILocation(line: 72, column: 3, scope: !183)
// CHECK:STDOUT: !202 = !DILocation(line: 73, column: 11, scope: !183)
// CHECK:STDOUT: !204 = !DILocation(line: 73, column: 21, scope: !183)
// CHECK:STDOUT: !206 = !DILocation(line: 73, column: 10, scope: !183)
// CHECK:STDOUT: !207 = !DILocation(line: 73, column: 31, scope: !183)
// CHECK:STDOUT: !209 = !DILocation(line: 73, column: 41, scope: !183)
// CHECK:STDOUT: !211 = !{null, !6}
// CHECK:STDOUT: !212 = !DISubroutineType(types: !211)
// CHECK:STDOUT: !213 = !DILocation(line: 73, column: 3, scope: !183)
// CHECK:STDOUT: !214 = !{!184, !185}
// CHECK:STDOUT: !215 = distinct !DISubprogram(name: "GenericBitwise", linkageName: "_CGenericBitwise.Main.f92613992234a1d6", scope: null, file: !4, line: 76, type: !133, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !244)
// CHECK:STDOUT: !216 = !DILocalVariable(arg: 1, scope: !215, type: !6)
// CHECK:STDOUT: !217 = !DILocalVariable(arg: 2, scope: !215, type: !6)
// CHECK:STDOUT: !222 = !DILocation(line: 81, column: 3, scope: !215)
// CHECK:STDOUT: !224 = !DILocation(line: 82, column: 3, scope: !215)
// CHECK:STDOUT: !226 = !DILocation(line: 83, column: 3, scope: !215)
// CHECK:STDOUT: !228 = !DILocation(line: 84, column: 3, scope: !215)
// CHECK:STDOUT: !230 = !DILocation(line: 85, column: 3, scope: !215)
// CHECK:STDOUT: !232 = !DILocation(line: 86, column: 12, scope: !215)
// CHECK:STDOUT: !234 = !DILocation(line: 86, column: 22, scope: !215)
// CHECK:STDOUT: !236 = !DILocation(line: 86, column: 11, scope: !215)
// CHECK:STDOUT: !237 = !DILocation(line: 86, column: 34, scope: !215)
// CHECK:STDOUT: !239 = !DILocation(line: 86, column: 45, scope: !215)
// CHECK:STDOUT: !241 = !DILocation(line: 86, column: 33, scope: !215)
// CHECK:STDOUT: !242 = !DILocation(line: 86, column: 10, scope: !215)
// CHECK:STDOUT: !243 = !DILocation(line: 86, column: 3, scope: !215)
// CHECK:STDOUT: !244 = !{!216, !217}
// CHECK:STDOUT: !245 = !DIFile(filename: "{{.*}}/prelude/types/uint.carbon", directory: "")
// CHECK:STDOUT: !246 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:AddAssignWith.03689a112aff8ff9.Core:UInt.9452f4c51951679b.Core:AddAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 393, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !253)
// CHECK:STDOUT: !247 = !DILocalVariable(arg: 1, scope: !246, type: !6)
// CHECK:STDOUT: !248 = !DILocalVariable(arg: 2, scope: !246, type: !6)
// CHECK:STDOUT: !250 = !DILocation(line: 393, column: 3, scope: !246)
// CHECK:STDOUT: !251 = !{!6, !6}
// CHECK:STDOUT: !252 = !DISubroutineType(types: !251)
// CHECK:STDOUT: !253 = !{!247, !248}
// CHECK:STDOUT: !254 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:SubAssignWith.746c0460e15898f0.Core:UInt.9452f4c51951679b.Core:SubAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 438, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !259)
// CHECK:STDOUT: !255 = !DILocalVariable(arg: 1, scope: !254, type: !6)
// CHECK:STDOUT: !256 = !DILocalVariable(arg: 2, scope: !254, type: !6)
// CHECK:STDOUT: !258 = !DILocation(line: 438, column: 3, scope: !254)
// CHECK:STDOUT: !259 = !{!255, !256}
// CHECK:STDOUT: !260 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:MulAssignWith.d888a541870a2f88.Core:UInt.9452f4c51951679b.Core:MulAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 428, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !265)
// CHECK:STDOUT: !261 = !DILocalVariable(arg: 1, scope: !260, type: !6)
// CHECK:STDOUT: !262 = !DILocalVariable(arg: 2, scope: !260, type: !6)
// CHECK:STDOUT: !264 = !DILocation(line: 428, column: 3, scope: !260)
// CHECK:STDOUT: !265 = !{!261, !262}
// CHECK:STDOUT: !266 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:DivAssignWith.4e62faba5c1dc840.Core:UInt.9452f4c51951679b.Core:DivAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 413, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !271)
// CHECK:STDOUT: !267 = !DILocalVariable(arg: 1, scope: !266, type: !6)
// CHECK:STDOUT: !268 = !DILocalVariable(arg: 2, scope: !266, type: !6)
// CHECK:STDOUT: !270 = !DILocation(line: 413, column: 3, scope: !266)
// CHECK:STDOUT: !271 = !{!267, !268}
// CHECK:STDOUT: !272 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:ModAssignWith.a30eea9c8c788e29.Core:UInt.9452f4c51951679b.Core:ModAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 423, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !277)
// CHECK:STDOUT: !273 = !DILocalVariable(arg: 1, scope: !272, type: !6)
// CHECK:STDOUT: !274 = !DILocalVariable(arg: 2, scope: !272, type: !6)
// CHECK:STDOUT: !276 = !DILocation(line: 423, column: 3, scope: !272)
// CHECK:STDOUT: !277 = !{!273, !274}
// CHECK:STDOUT: !278 = distinct !DISubprogram(name: "SelfDestruct", linkageName: "_CSelfDestruct.Core.ff339b9821763c59", scope: null, file: !144, line: 35, type: !212, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !284)
// CHECK:STDOUT: !279 = !DILocalVariable(arg: 1, scope: !278, type: !6)
// CHECK:STDOUT: !283 = !DILocation(line: 35, column: 1, scope: !278)
// CHECK:STDOUT: !284 = !{!279}
// CHECK:STDOUT: !285 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:BitAndAssignWith.8b3ad9f7b42a617b.Core:UInt.9452f4c51951679b.Core:BitAndAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 398, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !290)
// CHECK:STDOUT: !286 = !DILocalVariable(arg: 1, scope: !285, type: !6)
// CHECK:STDOUT: !287 = !DILocalVariable(arg: 2, scope: !285, type: !6)
// CHECK:STDOUT: !289 = !DILocation(line: 398, column: 3, scope: !285)
// CHECK:STDOUT: !290 = !{!286, !287}
// CHECK:STDOUT: !291 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:BitOrAssignWith.2640c3c555bf1274.Core:UInt.9452f4c51951679b.Core:BitOrAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 403, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !296)
// CHECK:STDOUT: !292 = !DILocalVariable(arg: 1, scope: !291, type: !6)
// CHECK:STDOUT: !293 = !DILocalVariable(arg: 2, scope: !291, type: !6)
// CHECK:STDOUT: !295 = !DILocation(line: 403, column: 3, scope: !291)
// CHECK:STDOUT: !296 = !{!292, !293}
// CHECK:STDOUT: !297 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:BitXorAssignWith.0bc4e9852e2182b6.Core:UInt.9452f4c51951679b.Core:BitXorAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 408, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !302)
// CHECK:STDOUT: !298 = !DILocalVariable(arg: 1, scope: !297, type: !6)
// CHECK:STDOUT: !299 = !DILocalVariable(arg: 2, scope: !297, type: !6)
// CHECK:STDOUT: !301 = !DILocation(line: 408, column: 3, scope: !297)
// CHECK:STDOUT: !302 = !{!298, !299}
// CHECK:STDOUT: !303 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:LeftShiftAssignWith.07eab5aac2f19589.Core:UInt.9452f4c51951679b.Core:LeftShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 418, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !308)
// CHECK:STDOUT: !304 = !DILocalVariable(arg: 1, scope: !303, type: !6)
// CHECK:STDOUT: !305 = !DILocalVariable(arg: 2, scope: !303, type: !6)
// CHECK:STDOUT: !307 = !DILocation(line: 418, column: 3, scope: !303)
// CHECK:STDOUT: !308 = !{!304, !305}
// CHECK:STDOUT: !309 = distinct !DISubprogram(name: "Op", linkageName: "_COp:thunk:RightShiftAssignWith.6142f39d2fc5fb60.Core:UInt.9452f4c51951679b.Core:RightShiftAssignWith.1d47ea6b06d1da31.Core.17a45d1efeed2712", scope: null, file: !245, line: 433, type: !193, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !314)
// CHECK:STDOUT: !310 = !DILocalVariable(arg: 1, scope: !309, type: !6)
// CHECK:STDOUT: !311 = !DILocalVariable(arg: 2, scope: !309, type: !6)
// CHECK:STDOUT: !313 = !DILocation(line: 433, column: 3, scope: !309)
// CHECK:STDOUT: !314 = !{!310, !311}
// CHECK:STDOUT: !315 = distinct !DISubprogram(name: "Convert", linkageName: "_CConvert.UInt.9452f4c51951679b.Core:ImplicitAs.3260578ee2895055.Core.06558c4d3a81f7aa", scope: null, file: !245, line: 88, type: !252, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !323)
// CHECK:STDOUT: !316 = !DILocalVariable(arg: 1, scope: !315, type: !6)
// CHECK:STDOUT: !321 = !DILocation(line: 89, column: 12, scope: !315)
// CHECK:STDOUT: !322 = !DILocation(line: 89, column: 5, scope: !315)
// CHECK:STDOUT: !323 = !{!316}
// CHECK:STDOUT: !324 = distinct !DISubprogram(name: "Convert", linkageName: "_CConvert.UInt.9452f4c51951679b.Core:FromUInt.180681b028ad46dc.Core.29b9f977f12c3f24", scope: null, file: !245, line: 72, type: !252, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !332)
// CHECK:STDOUT: !325 = !DILocalVariable(arg: 1, scope: !324, type: !6)
// CHECK:STDOUT: !329 = !DILocation(line: 74, column: 17, scope: !324)
// CHECK:STDOUT: !331 = !DILocation(line: 74, column: 5, scope: !324)
// CHECK:STDOUT: !332 = !{!325}
// CHECK:STDOUT: !333 = distinct !DISubprogram(name: "AsUInt", linkageName: "_CAsUInt.UInt.9452f4c51951679b.Core:AnyUInt.Core.be1e879c1ad406d8", scope: null, file: !245, line: 60, type: !252, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !340)
// CHECK:STDOUT: !334 = !DILocalVariable(arg: 1, scope: !333, type: !6)
// CHECK:STDOUT: !339 = !DILocation(line: 60, column: 29, scope: !333)
// CHECK:STDOUT: !340 = !{!334}
// CHECK:STDOUT:
