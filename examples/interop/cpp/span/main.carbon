// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import Cpp library "span_api.h";

// The subview is local to this function. Its backing array belongs to Run.
fn FillTail(view: Cpp.span_demo.IntSpan, expected: i32*) -> bool {
  let tail: Cpp.span_demo.IntSpan = Cpp.span_demo.Subspan(view, 1, 2);
  if (Cpp.span_demo.Size(tail) != 2 or
      not Cpp.span_demo.HasDataAt(tail, expected)) {
    return false;
  }
  Cpp.span_demo.Fill(tail, 88);
  return true;
}

fn CheckReadOnly(view: Cpp.span_demo.ConstIntSpan,
                 expected: Cpp.span_demo.ConstIntPtr) -> i32 {
  if (not Cpp.span_demo.SameAddress(view.data(), expected)) {
    return 10;
  }
  if (view.size() != 3) {
    return 11;
  }
  let first: i32 = view[0];
  let second: i32 = view[1];
  let third: i32 = view[2];
  if (first != 3 or second != 5 or third != 8) {
    return 12;
  }
  return 0;
}

inline Cpp '''
int RunCppOwnedSpan() {
  return span_demo::CheckCppOwnedSpan(&Carbon::CheckReadOnly);
}
''';

fn Run() -> i32 {
  // The array owns the elements. None of the borrowed views escape Run.
  var buffer: array(i32, 3) = (11, 22, 33);
  let data: i32* = &buffer[0];
  let view: Cpp.span_demo.IntSpan = Cpp.span_demo.MakeSpan(data, 3);
  if (Cpp.span_demo.Size(view) != 3) {
    return 1;
  }
  if (not Cpp.span_demo.HasDataAt(view, data)) {
    return 2;
  }

  buffer[1] = 77;
  if (Cpp.span_demo.ReadAt(view, 1) != 77) {
    return 3;
  }
  Cpp.span_demo.Fill(view, 12);
  if (buffer[0] != 12 or buffer[1] != 12 or buffer[2] != 12) {
    return 4;
  }

  if (not FillTail(view, &buffer[1])) {
    return 5;
  }
  if (buffer[0] != 12 or buffer[1] != 88 or buffer[2] != 88) {
    return 6;
  }

  // An empty view may still carry a valid data pointer. A default-constructed
  // empty span instead has a null pointer.
  let empty: Cpp.span_demo.IntSpan = Cpp.span_demo.MakeSpan(data, 0);
  if (Cpp.span_demo.Size(empty) != 0 or
      not Cpp.span_demo.HasDataAt(empty, data)) {
    return 7;
  }
  let default_empty: Cpp.span_demo.IntSpan = Cpp.span_demo.DefaultEmpty();
  if (Cpp.span_demo.Size(default_empty) != 0 or
      not Cpp.span_demo.HasNullData(default_empty)) {
    return 8;
  }
  Cpp.span_demo.Fill(empty, 100);
  Cpp.span_demo.Fill(default_empty, 100);
  if (buffer[0] != 12 or buffer[1] != 88 or buffer[2] != 88) {
    return 9;
  }
  return Cpp.RunCppOwnedSpan();
}
