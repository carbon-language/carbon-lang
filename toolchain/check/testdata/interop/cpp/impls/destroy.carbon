// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// INCLUDE-FILE: toolchain/testing/testdata/min_prelude/convert.carbon
// EXTRA-ARGS: --clang-arg=--std=c++20
//
// AUTOUPDATE
// TIP: To test this file alone, run:
// TIP:   bazel test //toolchain/testing:file_test --test_arg=--file_tests=toolchain/check/testdata/interop/cpp/impls/destroy.carbon
// TIP: To dump output, run:
// TIP:   bazel run //toolchain/testing:file_test -- --dump_output --file_tests=toolchain/check/testdata/interop/cpp/impls/destroy.carbon

// --- types.h

class PublicDestructor {
 public:
  ~PublicDestructor();
};

class TrivialDestructor {
 public:
  ~TrivialDestructor() = default;
};

template<int N = 0>
class AmbiguousDestructorT {
 public:
  ~AmbiguousDestructorT() requires (N != 1);
  ~AmbiguousDestructorT() requires (N != 2);
};

using AmbiguousDestructor = AmbiguousDestructorT<>;

class DeletedDestructor {
 public:
  ~DeletedDestructor() = delete;
};

class PrivateDestructor {
 private:
  ~PrivateDestructor();
};

class ProtectedDestructor {
 protected:
  ~ProtectedDestructor();
};

// --- destroy_destroyable.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

// Dump the whole file so we can see that the trivial destructor maps to a
// "no_op" builtin.
//@include-in-dumps

fn PublicDestroy() {
  var unused a: Cpp.PublicDestructor = {};
}

fn TrivialDestroy() {
  var unused a: Cpp.TrivialDestructor = {};
}

// --- fail_todo_destroy_protected_base_destructor.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

class Derived {
  extend base: Cpp.ProtectedDestructor;
}

fn DestroyClassWithProtectedBaseDestructor() {
  //@dump-sem-ir-begin
  // CHECK:STDERR:        ╭─┤ fail_todo_destroy_protected_base_destructor.carbon:[[@LINE+13]]:3
  // CHECK:STDERR: ->     │   var unused a: Derived = {.base = {}};
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access protected member `<C++ destructor>` of type
  // CHECK:STDERR:        ·      ┃        `Cpp.ProtectedDestructor`
  // CHECK:STDERR:        ·      ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~ProtectedDestructor();
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: Derived = {.base = {}};
  //@dump-sem-ir-end
}

// --- fail_destroy_private_base_destructor.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

class Derived {
  extend base: Cpp.PrivateDestructor;
}

fn DestroyClassWithPrivateBaseDestructor() {
  //@dump-sem-ir-begin
  // TODO: We should not allow this, as the destructor of the base class is private.
  // CHECK:STDERR:        ╭─┤ fail_destroy_private_base_destructor.carbon:[[@LINE+37]]:3
  // CHECK:STDERR: ->     │   var unused a: Derived = {.base = {}};
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access private member `<C++ destructor>` of type
  // CHECK:STDERR:        ·      ┃        `Cpp.PrivateDestructor`
  // CHECK:STDERR:        ·      ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~PrivateDestructor();
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╷ ╭── included from: fail_destroy_nondestroyable.carbon [InCppInclude]
  // CHECK:STDERR:        ├─┤ ./types.h:13:7
  // CHECK:STDERR: ->     │ class AmbiguousDestructorT {
  // CHECK:STDERR:        ·       ┳
  // CHECK:STDERR:        ·       ┗━━┫ error: destructor of class 'AmbiguousDestructorT<>' is ambiguous
  // CHECK:STDERR:        ·       │  ┃        [CppInteropParseError]
  // CHECK:STDERR:        ·       ╰────┤ in instantiation of template class 'AmbiguousDestructorT<>'
  // CHECK:STDERR:        ·            │ requested here
  // CHECK:STDERR:        ·            │ [CppInteropParseNote]
  // CHECK:STDERR:        │  public:
  // CHECK:STDERR:        │   ~AmbiguousDestructorT() requires (N != 1);
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ candidate function [CppInteropParseNote]
  // CHECK:STDERR:        │   ~AmbiguousDestructorT() requires (N != 2);
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ candidate function [CppInteropParseNote]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ fail_destroy_nondestroyable.carbon
  // CHECK:STDERR:        │   var unused a: Cpp.AmbiguousDestructor = {};
  // CHECK:STDERR:        ·                 ──────┬────────────────
  // CHECK:STDERR:        ·                       ╰──┤ in completion of type `Cpp.AmbiguousDestructorT` here
  // CHECK:STDERR:        ·                          │ [InTypeCompletion]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: Derived = {.base = {}};
  //@dump-sem-ir-end
}

// --- fail_destroy_nondestroyable.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

fn AmbiguousDestroy() {
  var unused a: Cpp.AmbiguousDestructor = {};
}

fn DeletedDestroy() {
  // CHECK:STDERR:        ╭─┤ fail_destroy_nondestroyable.carbon:[[@LINE+26]]:3
  // CHECK:STDERR: ->     │   var unused a: Cpp.DeletedDestructor = {};
  // CHECK:STDERR:        ·   ┳
  // CHECK:STDERR:        ·   ┗━━┫ error: attempt to use a deleted function [CppInteropParseError]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~DeletedDestructor() = delete;
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ '~DeletedDestructor' has been explicitly marked deleted here
  // CHECK:STDERR:        ·      │ [CppInteropParseNote]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_destroy_nondestroyable.carbon:[[@LINE+14]]:3
  // CHECK:STDERR: ->     │   var unused a: Cpp.DeletedDestructor = {};
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `Cpp.DeletedDestructor` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: Cpp.DeletedDestructor = {};
}

fn PrivateDestroy() {
  // CHECK:STDERR:        ╭─┤ fail_destroy_nondestroyable.carbon:[[@LINE+13]]:3
  // CHECK:STDERR: ->     │   var unused a: Cpp.PrivateDestructor = {};
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access private member `<C++ destructor>` of type
  // CHECK:STDERR:        ·      ┃        `Cpp.PrivateDestructor`
  // CHECK:STDERR:        ·      ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~PrivateDestructor();
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: Cpp.PrivateDestructor = {};
}

fn ProtectedDestroy() {
  // CHECK:STDERR:        ╭─┤ fail_destroy_nondestroyable.carbon:[[@LINE+13]]:3
  // CHECK:STDERR: ->     │   var unused a: Cpp.ProtectedDestructor = {};
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot access protected member `<C++ destructor>` of type
  // CHECK:STDERR:        ·      ┃        `Cpp.ProtectedDestructor`
  // CHECK:STDERR:        ·      ┃        [ClassInvalidMemberAccess]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~ProtectedDestructor();
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ declared here [ClassMemberDeclaration]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var unused a: Cpp.ProtectedDestructor = {};
}

// --- destroy_generically.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

fn Destroy[T: Core.Copy & Core.Destroy](c: T) {
  var unused d: T = c;
}

fn DoDestroy() {
  Destroy({} as Cpp.PublicDestructor);
}

class Wrap(T: Core.Destroy) {}

fn EqualWitnesses(p: Wrap(Cpp.PublicDestructor)*) -> Wrap(Cpp.PublicDestructor)* {
  return p;
}

// --- fail_no_destroy.carbon

library "[[@TEST_NAME]]";

import Cpp library "types.h";

class AdaptNoDestroy {
  adapt Cpp.DeletedDestructor;
}

fn Make() -> AdaptNoDestroy;

fn F() {
  // TODO: either completely remove Clang diagnostic, or attach a note
  // similar to Clang's note to `ConversionFailureTypeToFacet`.
  // CHECK:STDERR:        ╭─┤ fail_no_destroy.carbon:[[@LINE+26]]:3
  // CHECK:STDERR: ->     │   var _: AdaptNoDestroy = Make();
  // CHECK:STDERR:        ·   ┳
  // CHECK:STDERR:        ·   ┗━━┫ error: attempt to use a deleted function [CppInteropParseError]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ ./types.h
  // CHECK:STDERR:        │   ~DeletedDestructor() = delete;
  // CHECK:STDERR:        ·   ┬
  // CHECK:STDERR:        ·   ╰──┤ '~DeletedDestructor' has been explicitly marked deleted here
  // CHECK:STDERR:        ·      │ [CppInteropParseNote]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  // CHECK:STDERR:        ╭─┤ fail_no_destroy.carbon:[[@LINE+14]]:3
  // CHECK:STDERR: ->     │   var _: AdaptNoDestroy = Make();
  // CHECK:STDERR:        ·   ┳━━━━━━━━━━━━━━━━━━━━
  // CHECK:STDERR:        ·   ┗━━┫ error: cannot convert type `AdaptNoDestroy` into type implementing
  // CHECK:STDERR:        ·      ┃        `Core.Destroy`
  // CHECK:STDERR:        ·      ┃        [ConversionFailureTypeToFacet]
  // CHECK:STDERR:        ┆
  // CHECK:STDERR:        ├─┤ min_prelude/parts/destroy.carbon
  // CHECK:STDERR:        │ fn SelfDestruct[T: Destroy](ref t: T) {
  // CHECK:STDERR:        ·    ──────┬─────
  // CHECK:STDERR:        ·          ╰──┤ while deducing parameters of generic declared here
  // CHECK:STDERR:        ·             │ [DeductionGenericHere]
  // CHECK:STDERR:        ╰────
  // CHECK:STDERR:
  var _: AdaptNoDestroy = Make();
}

// --- fail_nontrivial_cpp_class.carbon
library "[[@TEST_NAME]]";

import Cpp inline '''
struct NonTrivial {
  ~NonTrivial();
};
''';

// CHECK:STDERR:        ╭─┤ fail_nontrivial_cpp_class.carbon:[[@LINE+10]]:30
// CHECK:STDERR: ->     │ let X: Core.TrivialDestroy = Cpp.NonTrivial;
// CHECK:STDERR:        ·     ───────────┬──────────   ┳━━━━━━━━━━━━━
// CHECK:STDERR:        ·                │             ┗━━┫ error: cannot convert type `Cpp.NonTrivial`
// CHECK:STDERR:        ·                │                ┃        into type implementing
// CHECK:STDERR:        ·                │                ┃        `Core.TrivialDestroy`
// CHECK:STDERR:        ·                │                ┃        [ConversionFailureTypeToFacet]
// CHECK:STDERR:        ·                ╰──────────────────┤ initializing this binding [InPatternInit]
// CHECK:STDERR:        ╰────
// CHECK:STDERR:
let X: Core.TrivialDestroy = Cpp.NonTrivial;

// --- trivial_cpp_enum.carbon
library "[[@TEST_NAME]]";

import Cpp inline '''
enum E { A };
enum class EC { A };
''';

let X: Core.TrivialDestroy = Cpp.E;
let Y: Core.TrivialDestroy = Cpp.EC;

// CHECK:STDOUT: --- destroy_destroyable.carbon = $destroy_destroyable
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %PublicDestroy.type: type = fn_type @PublicDestroy [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %PublicDestroy: %PublicDestroy.type = struct_value () [concrete]
// CHECK:STDOUT:   %PublicDestructor: type = class_type @PublicDestructor [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete]
// CHECK:STDOUT:   %pattern_type.bdc: type = pattern_type %PublicDestructor [concrete]
// CHECK:STDOUT:   %a.patt.e26: %pattern_type.bdc = ref_binding_pattern a [concrete]
// CHECK:STDOUT:   %a.var_patt.17b: %pattern_type.bdc = var_pattern %a.patt.e26 [concrete]
// CHECK:STDOUT:   %empty_struct: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %PublicDestructor.val: %PublicDestructor = struct_value () [concrete]
// CHECK:STDOUT:   %TrivialDestroyImpl.type: type = facet_type <@TrivialDestroyImpl> [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %Self.c7a: %SubobjectDestroy.type = symbolic_binding Self, 0 [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.141: type = fn_type @SubobjectDestroy.WithSelf.Op, @SubobjectDestroy.WithSelf(%Self.c7a) [symbolic]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.572: %SubobjectDestroy.WithSelf.Op.type.141 = struct_value () [symbolic]
// CHECK:STDOUT:   %DestroyImpl.type: type = facet_type <@DestroyImpl> [concrete]
// CHECK:STDOUT:   %PublicDestructor.cpp_destructor.type: type = fn_type @PublicDestructor.cpp_destructor [concrete]
// CHECK:STDOUT:   %PublicDestructor.cpp_destructor: %PublicDestructor.cpp_destructor.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.867: <witness> = custom_witness (), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %custom_witness.fe1: <witness> = custom_witness (%PublicDestructor.cpp_destructor), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.235: %SubobjectDestroy.type = facet_value %PublicDestructor, (%custom_witness.fe1) [concrete]
// CHECK:STDOUT:   %SelfDestruct.type: type = fn_type @SelfDestruct [concrete]
// CHECK:STDOUT:   %SelfDestruct: %SelfDestruct.type = struct_value () [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.6e2: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.235) [concrete]
// CHECK:STDOUT:   %Destroy.facet.61a: %Destroy.type = facet_value %PublicDestructor, (%custom_witness.fe1, %DestroyImpl.impl_witness.6e2) [concrete]
// CHECK:STDOUT:   %SelfDestruct.specific_fn.337: <specific function> = specific_function %SelfDestruct, @SelfDestruct(%Destroy.facet.61a) [concrete]
// CHECK:STDOUT:   %TrivialDestroy.type.78d: type = fn_type @TrivialDestroy.loc14 [concrete]
// CHECK:STDOUT:   %TrivialDestroy: %TrivialDestroy.type.78d = struct_value () [concrete]
// CHECK:STDOUT:   %TrivialDestructor: type = class_type @TrivialDestructor [concrete]
// CHECK:STDOUT:   %pattern_type.a12: type = pattern_type %TrivialDestructor [concrete]
// CHECK:STDOUT:   %a.patt.b64: %pattern_type.a12 = ref_binding_pattern a [concrete]
// CHECK:STDOUT:   %a.var_patt.d25: %pattern_type.a12 = var_pattern %a.patt.b64 [concrete]
// CHECK:STDOUT:   %TrivialDestructor.val: %TrivialDestructor = struct_value () [concrete]
// CHECK:STDOUT:   %self.param_patt.e73: %pattern_type.a12 = ref_param_pattern [concrete]
// CHECK:STDOUT:   %self.patt.01e: %pattern_type.a12 = wrapper_binding_pattern self, %self.param_patt.e73 [concrete]
// CHECK:STDOUT:   %TrivialDestructor.cpp_destructor.type: type = fn_type @TrivialDestructor.cpp_destructor [concrete]
// CHECK:STDOUT:   %TrivialDestructor.cpp_destructor: %TrivialDestructor.cpp_destructor.type = struct_value () [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.a8b: %SubobjectDestroy.type = facet_value %TrivialDestructor, (%custom_witness.867) [concrete]
// CHECK:STDOUT:   %TrivialDestructor.Op.type: type = fn_type @TrivialDestructor.Op [concrete]
// CHECK:STDOUT:   %TrivialDestructor.Op: %TrivialDestructor.Op.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.576: <witness> = custom_witness (%TrivialDestructor.Op), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.4b6: %SubobjectDestroy.type = facet_value %TrivialDestructor, (%custom_witness.576) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.6c7: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.4b6) [concrete]
// CHECK:STDOUT:   %Destroy.facet.9df: %Destroy.type = facet_value %TrivialDestructor, (%custom_witness.576, %DestroyImpl.impl_witness.6c7) [concrete]
// CHECK:STDOUT:   %SelfDestruct.specific_fn.292: <specific function> = specific_function %SelfDestruct, @SelfDestruct(%Destroy.facet.9df) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core: <namespace> = namespace file.%Core.import, [concrete] {
// CHECK:STDOUT:     .TrivialDestroyImpl = %Core.TrivialDestroyImpl
// CHECK:STDOUT:     .SubobjectDestroy = %Core.SubobjectDestroy
// CHECK:STDOUT:     .DestroyImpl = %Core.DestroyImpl
// CHECK:STDOUT:     .SelfDestruct = %Core.SelfDestruct
// CHECK:STDOUT:     import Core//prelude
// CHECK:STDOUT:     import Core//prelude/...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Cpp: <namespace> = namespace file.%Cpp.import_cpp, [concrete] {
// CHECK:STDOUT:     .PublicDestructor = %PublicDestructor.decl
// CHECK:STDOUT:     .TrivialDestructor = %TrivialDestructor.decl
// CHECK:STDOUT:     import Cpp//...
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %PublicDestructor.decl: type = class_decl @PublicDestructor [concrete = constants.%PublicDestructor] {} {}
// CHECK:STDOUT:   %Core.TrivialDestroyImpl: type = import_ref Core//prelude/parts/destroy, TrivialDestroyImpl, loaded [concrete = constants.%TrivialDestroyImpl.type]
// CHECK:STDOUT:   %Core.SubobjectDestroy: type = import_ref Core//prelude/parts/destroy, SubobjectDestroy, loaded [concrete = constants.%SubobjectDestroy.type]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.decl: @SubobjectDestroy.WithSelf.%SubobjectDestroy.WithSelf.Op.type (%SubobjectDestroy.WithSelf.Op.type.141) = fn_decl @SubobjectDestroy.WithSelf.Op [symbolic = @SubobjectDestroy.WithSelf.%SubobjectDestroy.WithSelf.Op (constants.%SubobjectDestroy.WithSelf.Op.572)] {} {}
// CHECK:STDOUT:   %Core.DestroyImpl: type = import_ref Core//prelude/parts/destroy, DestroyImpl, loaded [concrete = constants.%DestroyImpl.type]
// CHECK:STDOUT:   %Core.SelfDestruct: %SelfDestruct.type = import_ref Core//prelude/parts/destroy, SelfDestruct, loaded [concrete = constants.%SelfDestruct]
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT:   %TrivialDestructor.decl: type = class_decl @TrivialDestructor [concrete = constants.%TrivialDestructor] {} {}
// CHECK:STDOUT:   %TrivialDestructor.cpp_destructor.decl: %TrivialDestructor.cpp_destructor.type = fn_decl @TrivialDestructor.cpp_destructor [concrete = constants.%TrivialDestructor.cpp_destructor] {
// CHECK:STDOUT:     %self.param_patt: %pattern_type.a12 = ref_param_pattern [concrete = constants.%self.param_patt.e73]
// CHECK:STDOUT:     %self.patt: %pattern_type.a12 = wrapper_binding_pattern self, %self.param_patt [concrete = constants.%self.patt.01e]
// CHECK:STDOUT:   } {
// CHECK:STDOUT:     %self.param: ref %TrivialDestructor = ref_param call_param0
// CHECK:STDOUT:     %self: ref %TrivialDestructor = wrapper_binding self, %self.param
// CHECK:STDOUT:   }
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: file {
// CHECK:STDOUT:   package: <namespace> = namespace [concrete] {
// CHECK:STDOUT:     .Core = imports.%Core
// CHECK:STDOUT:     .Cpp = imports.%Cpp
// CHECK:STDOUT:     .PublicDestroy = %PublicDestroy.decl
// CHECK:STDOUT:     .TrivialDestroy = %TrivialDestroy.decl
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Core.import = import Core
// CHECK:STDOUT:   %Cpp.import_cpp = import_cpp {
// CHECK:STDOUT:     import Cpp "types.h"
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %PublicDestroy.decl: %PublicDestroy.type = fn_decl @PublicDestroy [concrete = constants.%PublicDestroy] {} {}
// CHECK:STDOUT:   %TrivialDestroy.decl: %TrivialDestroy.type.78d = fn_decl @TrivialDestroy.loc14 [concrete = constants.%TrivialDestroy] {} {}
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @PublicDestructor {
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   import Cpp//...
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: class @TrivialDestructor {
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete = constants.%empty_struct_type]
// CHECK:STDOUT:   %complete_type: <witness> = complete_type_witness %empty_struct_type [concrete = constants.%complete_type]
// CHECK:STDOUT:   complete_type_witness = %complete_type
// CHECK:STDOUT:
// CHECK:STDOUT: !members:
// CHECK:STDOUT:   import Cpp//...
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @PublicDestroy() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.var: ref %PublicDestructor = var_storage %a.var_patt
// CHECK:STDOUT:   %.loc11_41.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc11_41.2: init %PublicDestructor to %a.var = class_init () [concrete = constants.%PublicDestructor.val]
// CHECK:STDOUT:   %.loc11_3.1: init %PublicDestructor = converted %.loc11_41.1, %.loc11_41.2 [concrete = constants.%PublicDestructor.val]
// CHECK:STDOUT:   assign %a.var, %.loc11_3.1
// CHECK:STDOUT:   %.loc11_20: type = splice_block %PublicDestructor.ref [concrete = constants.%PublicDestructor] {
// CHECK:STDOUT:     %Cpp.ref: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %PublicDestructor.ref: type = name_ref PublicDestructor, imports.%PublicDestructor.decl [concrete = constants.%PublicDestructor]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a: ref %PublicDestructor = wrapper_binding a, %a.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.bdc = ref_binding_pattern a [concrete = constants.%a.patt.e26]
// CHECK:STDOUT:     %a.var_patt: %pattern_type.bdc = var_pattern %a.patt [concrete = constants.%a.var_patt.17b]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc11_3.1: %Destroy.type = facet_value constants.%PublicDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.6e2) [concrete = constants.%Destroy.facet.61a]
// CHECK:STDOUT:   %.loc11_3.2: %Destroy.type = converted constants.%PublicDestructor, %Destroy.facet.loc11_3.1 [concrete = constants.%Destroy.facet.61a]
// CHECK:STDOUT:   %Destroy.facet.loc11_3.2: %Destroy.type = facet_value constants.%PublicDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.6e2) [concrete = constants.%Destroy.facet.61a]
// CHECK:STDOUT:   %.loc11_3.3: %Destroy.type = converted constants.%PublicDestructor, %Destroy.facet.loc11_3.2 [concrete = constants.%Destroy.facet.61a]
// CHECK:STDOUT:   %SelfDestruct.specific_fn: <specific function> = specific_function constants.%SelfDestruct, @SelfDestruct(constants.%Destroy.facet.61a) [concrete = constants.%SelfDestruct.specific_fn.337]
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%a.var)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @PublicDestructor.cpp_destructor(%self.param: ref %PublicDestructor);
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TrivialDestroy.loc14() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.var: ref %TrivialDestructor = var_storage %a.var_patt
// CHECK:STDOUT:   %.loc15_42.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct]
// CHECK:STDOUT:   %.loc15_42.2: init %TrivialDestructor to %a.var = class_init () [concrete = constants.%TrivialDestructor.val]
// CHECK:STDOUT:   %.loc15_3.1: init %TrivialDestructor = converted %.loc15_42.1, %.loc15_42.2 [concrete = constants.%TrivialDestructor.val]
// CHECK:STDOUT:   assign %a.var, %.loc15_3.1
// CHECK:STDOUT:   %.loc15_20: type = splice_block %TrivialDestructor.ref [concrete = constants.%TrivialDestructor] {
// CHECK:STDOUT:     %Cpp.ref: <namespace> = name_ref Cpp, imports.%Cpp [concrete = imports.%Cpp]
// CHECK:STDOUT:     %TrivialDestructor.ref: type = name_ref TrivialDestructor, imports.%TrivialDestructor.decl [concrete = constants.%TrivialDestructor]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %a: ref %TrivialDestructor = wrapper_binding a, %a.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.a12 = ref_binding_pattern a [concrete = constants.%a.patt.b64]
// CHECK:STDOUT:     %a.var_patt: %pattern_type.a12 = var_pattern %a.patt [concrete = constants.%a.var_patt.d25]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc15_3.1: %Destroy.type = facet_value constants.%TrivialDestructor, (constants.%custom_witness.576, constants.%DestroyImpl.impl_witness.6c7) [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %.loc15_3.2: %Destroy.type = converted constants.%TrivialDestructor, %Destroy.facet.loc15_3.1 [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %Destroy.facet.loc15_3.2: %Destroy.type = facet_value constants.%TrivialDestructor, (constants.%custom_witness.576, constants.%DestroyImpl.impl_witness.6c7) [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %.loc15_3.3: %Destroy.type = converted constants.%TrivialDestructor, %Destroy.facet.loc15_3.2 [concrete = constants.%Destroy.facet.9df]
// CHECK:STDOUT:   %SelfDestruct.specific_fn: <specific function> = specific_function constants.%SelfDestruct, @SelfDestruct(constants.%Destroy.facet.9df) [concrete = constants.%SelfDestruct.specific_fn.292]
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%a.var)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TrivialDestructor.cpp_destructor(%self.param: ref %TrivialDestructor) = "no_op";
// CHECK:STDOUT:
// CHECK:STDOUT: fn @TrivialDestructor.Op(%self.param: ref %TrivialDestructor) [thunk imports.%TrivialDestructor.cpp_destructor.decl for imports.%SubobjectDestroy.WithSelf.Op.decl, @SubobjectDestroy.WithSelf.Op(constants.%SubobjectDestroy.facet.a8b)] {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %Op.ref: %TrivialDestructor.cpp_destructor.type = name_ref Op, imports.%TrivialDestructor.cpp_destructor.decl [concrete = constants.%TrivialDestructor.cpp_destructor]
// CHECK:STDOUT:   %TrivialDestructor.cpp_destructor.bound: <bound method> = bound_method %self.param, %Op.ref
// CHECK:STDOUT:   %TrivialDestructor.cpp_destructor.call: init %empty_tuple.type = call %TrivialDestructor.cpp_destructor.bound(%self.param)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_todo_destroy_protected_base_destructor.carbon = $fail_todo_destroy_protected_base_destructor
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Derived: type = class_type @Derived [concrete]
// CHECK:STDOUT:   %ProtectedDestructor: type = class_type @ProtectedDestructor [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Derived.elem: type = unbound_element_type %Derived, %ProtectedDestructor [concrete]
// CHECK:STDOUT:   %struct_type.base.454: type = struct_type {.base: %ProtectedDestructor} [concrete]
// CHECK:STDOUT:   %pattern_type.746: type = pattern_type %Derived [concrete]
// CHECK:STDOUT:   %a.patt: %pattern_type.746 = ref_binding_pattern a [concrete]
// CHECK:STDOUT:   %a.var_patt: %pattern_type.746 = var_pattern %a.patt [concrete]
// CHECK:STDOUT:   %empty_struct.a40: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %struct_type.base.f5e: type = struct_type {.base: %empty_struct_type} [concrete]
// CHECK:STDOUT:   %struct: %struct_type.base.f5e = struct_value (%empty_struct.a40) [concrete]
// CHECK:STDOUT:   %.a6c: type = partial_type %ProtectedDestructor [concrete]
// CHECK:STDOUT:   %empty_struct.ec1: %.a6c = struct_value () [concrete]
// CHECK:STDOUT:   %ProtectedDestructor.val: %ProtectedDestructor = struct_value () [concrete]
// CHECK:STDOUT:   %Derived.val: %Derived = struct_value (%ProtectedDestructor.val) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %ProtectedDestructor.cpp_destructor.type: type = fn_type @ProtectedDestructor.cpp_destructor [concrete]
// CHECK:STDOUT:   %ProtectedDestructor.cpp_destructor: %ProtectedDestructor.cpp_destructor.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.fe1: <witness> = custom_witness (%ProtectedDestructor.cpp_destructor), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b8c: %SubobjectDestroy.type = facet_value %ProtectedDestructor, (%custom_witness.fe1) [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a25: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b8c) [concrete]
// CHECK:STDOUT:   %Destroy.facet.388: %Destroy.type = facet_value %ProtectedDestructor, (%custom_witness.fe1, %DestroyImpl.impl_witness.a25) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc25_3.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b85: %SubobjectDestroy.type = facet_value %Derived, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a97: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b85) [concrete]
// CHECK:STDOUT:   %Destroy.facet.680: %Destroy.type = facet_value %Derived, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.a97) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @DestroyClassWithProtectedBaseDestructor() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.var: ref %Derived = var_storage %a.var_patt
// CHECK:STDOUT:   %.loc25_37.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct.a40]
// CHECK:STDOUT:   %.loc25_38.1: %struct_type.base.f5e = struct_literal (%.loc25_37.1) [concrete = constants.%struct]
// CHECK:STDOUT:   %.loc25_38.2: ref %.a6c = class_element_access %a.var, element0
// CHECK:STDOUT:   %.loc25_37.2: init %.a6c to %.loc25_38.2 = class_init () [concrete = constants.%empty_struct.ec1]
// CHECK:STDOUT:   %.loc25_38.3: init %.a6c = converted %.loc25_37.1, %.loc25_37.2 [concrete = constants.%empty_struct.ec1]
// CHECK:STDOUT:   %.loc25_38.4: init %ProtectedDestructor = as_compatible %.loc25_38.3 [concrete = constants.%ProtectedDestructor.val]
// CHECK:STDOUT:   %.loc25_38.5: init %Derived to %a.var = class_init (%.loc25_38.4) [concrete = constants.%Derived.val]
// CHECK:STDOUT:   %.loc25_3.1: init %Derived = converted %.loc25_38.1, %.loc25_38.5 [concrete = constants.%Derived.val]
// CHECK:STDOUT:   assign %a.var, %.loc25_3.1
// CHECK:STDOUT:   %Derived.ref: type = name_ref Derived, file.%Derived.decl [concrete = constants.%Derived]
// CHECK:STDOUT:   %a: ref %Derived = wrapper_binding a, %a.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.746 = ref_binding_pattern a [concrete = constants.%a.patt]
// CHECK:STDOUT:     %a.var_patt: %pattern_type.746 = var_pattern %a.patt [concrete = constants.%a.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc25_3.1: %Destroy.type = facet_value constants.%Derived, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.a97) [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %.loc25_3.2: %Destroy.type = converted constants.%Derived, %Destroy.facet.loc25_3.1 [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %Destroy.facet.loc25_3.2: %Destroy.type = facet_value constants.%Derived, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.a97) [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %.loc25_3.3: %Destroy.type = converted constants.%Derived, %Destroy.facet.loc25_3.2 [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%a.var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc25_3.1(%self.param: ref %struct_type.base.454) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc25_3.1: ref %ProtectedDestructor = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc25_3.1: %Destroy.type = facet_value constants.%ProtectedDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.a25) [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %.loc25_3.2: %Destroy.type = converted constants.%ProtectedDestructor, %Destroy.facet.loc25_3.1 [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %Destroy.facet.loc25_3.2: %Destroy.type = facet_value constants.%ProtectedDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.a25) [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %.loc25_3.3: %Destroy.type = converted constants.%ProtectedDestructor, %Destroy.facet.loc25_3.2 [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc25_3.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc25_3.2(%self.param: ref %Derived) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %base.ref: %Derived.elem = name_ref base, @Derived.%.loc7 [concrete = @Derived.%.loc7]
// CHECK:STDOUT:   %.loc25_3.1: ref %ProtectedDestructor = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc25_3.1: %Destroy.type = facet_value constants.%ProtectedDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.a25) [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %.loc25_3.2: %Destroy.type = converted constants.%ProtectedDestructor, %Destroy.facet.loc25_3.1 [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %Destroy.facet.loc25_3.2: %Destroy.type = facet_value constants.%ProtectedDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.a25) [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   %.loc25_3.3: %Destroy.type = converted constants.%ProtectedDestructor, %Destroy.facet.loc25_3.2 [concrete = constants.%Destroy.facet.388]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc25_3.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: --- fail_destroy_private_base_destructor.carbon = $fail_destroy_private_base_destructor
// CHECK:STDOUT:
// CHECK:STDOUT: constants {
// CHECK:STDOUT:   type: type = facet_type <type> [concrete]
// CHECK:STDOUT:   %Derived: type = class_type @Derived [concrete]
// CHECK:STDOUT:   %PrivateDestructor: type = class_type @PrivateDestructor [concrete]
// CHECK:STDOUT:   %empty_struct_type: type = struct_type {} [concrete]
// CHECK:STDOUT:   %empty_tuple.type: type = tuple_type () [concrete]
// CHECK:STDOUT:   %Derived.elem: type = unbound_element_type %Derived, %PrivateDestructor [concrete]
// CHECK:STDOUT:   %struct_type.base.9aa: type = struct_type {.base: %PrivateDestructor} [concrete]
// CHECK:STDOUT:   %pattern_type.746: type = pattern_type %Derived [concrete]
// CHECK:STDOUT:   %a.patt: %pattern_type.746 = ref_binding_pattern a [concrete]
// CHECK:STDOUT:   %a.var_patt: %pattern_type.746 = var_pattern %a.patt [concrete]
// CHECK:STDOUT:   %empty_struct.a40: %empty_struct_type = struct_value () [concrete]
// CHECK:STDOUT:   %struct_type.base.f5e: type = struct_type {.base: %empty_struct_type} [concrete]
// CHECK:STDOUT:   %struct: %struct_type.base.f5e = struct_value (%empty_struct.a40) [concrete]
// CHECK:STDOUT:   %.c73: type = partial_type %PrivateDestructor [concrete]
// CHECK:STDOUT:   %empty_struct.d8b: %.c73 = struct_value () [concrete]
// CHECK:STDOUT:   %PrivateDestructor.val: %PrivateDestructor = struct_value () [concrete]
// CHECK:STDOUT:   %Derived.val: %Derived = struct_value (%PrivateDestructor.val) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.type: type = facet_type <@SubobjectDestroy> [concrete]
// CHECK:STDOUT:   %PrivateDestructor.cpp_destructor.type: type = fn_type @PrivateDestructor.cpp_destructor [concrete]
// CHECK:STDOUT:   %PrivateDestructor.cpp_destructor: %PrivateDestructor.cpp_destructor.type = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.fe1: <witness> = custom_witness (%PrivateDestructor.cpp_destructor), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.dca: %SubobjectDestroy.type = facet_value %PrivateDestructor, (%custom_witness.fe1) [concrete]
// CHECK:STDOUT:   %Destroy.type: type = facet_type <@Destroy> [concrete]
// CHECK:STDOUT:   %T.c7a: %SubobjectDestroy.type = symbolic_binding T, 0 [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.type.37b: type = fn_type @T.as_type.as.DestroyImpl.impl.Op, @T.as_type.as.DestroyImpl.impl(%T.c7a) [symbolic]
// CHECK:STDOUT:   %T.as_type.as.DestroyImpl.impl.Op.ccd: %T.as_type.as.DestroyImpl.impl.Op.type.37b = struct_value () [symbolic]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.932: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.dca) [concrete]
// CHECK:STDOUT:   %Destroy.facet.f81: %Destroy.type = facet_value %PrivateDestructor, (%custom_witness.fe1, %DestroyImpl.impl_witness.932) [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.type.6870fd.2: type = fn_type @SubobjectDestroy.WithSelf.Op.loc50_3.2 [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.WithSelf.Op.30f1ee.2: %SubobjectDestroy.WithSelf.Op.type.6870fd.2 = struct_value () [concrete]
// CHECK:STDOUT:   %custom_witness.b80ef6.2: <witness> = custom_witness (%SubobjectDestroy.WithSelf.Op.30f1ee.2), @SubobjectDestroy [concrete]
// CHECK:STDOUT:   %SubobjectDestroy.facet.b85: %SubobjectDestroy.type = facet_value %Derived, (%custom_witness.b80ef6.2) [concrete]
// CHECK:STDOUT:   %DestroyImpl.impl_witness.a97: <witness> = impl_witness imports.%DestroyImpl.impl_witness_table.a29, @T.as_type.as.DestroyImpl.impl(%SubobjectDestroy.facet.b85) [concrete]
// CHECK:STDOUT:   %Destroy.facet.680: %Destroy.type = facet_value %Derived, (%custom_witness.b80ef6.2, %DestroyImpl.impl_witness.a97) [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: imports {
// CHECK:STDOUT:   %Core.import_ref.d14: @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op.type (%T.as_type.as.DestroyImpl.impl.Op.type.37b) = import_ref Core//prelude/parts/destroy, loc{{\d+_\d+}}, loaded [symbolic = @T.as_type.as.DestroyImpl.impl.%T.as_type.as.DestroyImpl.impl.Op (constants.%T.as_type.as.DestroyImpl.impl.Op.ccd)]
// CHECK:STDOUT:   %DestroyImpl.impl_witness_table.a29 = impl_witness_table (%Core.import_ref.d14), @T.as_type.as.DestroyImpl.impl [concrete]
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @DestroyClassWithPrivateBaseDestructor() {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %a.var: ref %Derived = var_storage %a.var_patt
// CHECK:STDOUT:   %.loc50_37.1: %empty_struct_type = struct_literal () [concrete = constants.%empty_struct.a40]
// CHECK:STDOUT:   %.loc50_38.1: %struct_type.base.f5e = struct_literal (%.loc50_37.1) [concrete = constants.%struct]
// CHECK:STDOUT:   %.loc50_38.2: ref %.c73 = class_element_access %a.var, element0
// CHECK:STDOUT:   %.loc50_37.2: init %.c73 to %.loc50_38.2 = class_init () [concrete = constants.%empty_struct.d8b]
// CHECK:STDOUT:   %.loc50_38.3: init %.c73 = converted %.loc50_37.1, %.loc50_37.2 [concrete = constants.%empty_struct.d8b]
// CHECK:STDOUT:   %.loc50_38.4: init %PrivateDestructor = as_compatible %.loc50_38.3 [concrete = constants.%PrivateDestructor.val]
// CHECK:STDOUT:   %.loc50_38.5: init %Derived to %a.var = class_init (%.loc50_38.4) [concrete = constants.%Derived.val]
// CHECK:STDOUT:   %.loc50_3.1: init %Derived = converted %.loc50_38.1, %.loc50_38.5 [concrete = constants.%Derived.val]
// CHECK:STDOUT:   assign %a.var, %.loc50_3.1
// CHECK:STDOUT:   %Derived.ref: type = name_ref Derived, file.%Derived.decl [concrete = constants.%Derived]
// CHECK:STDOUT:   %a: ref %Derived = wrapper_binding a, %a.var
// CHECK:STDOUT:   name_binding_decl {
// CHECK:STDOUT:     %a.patt: %pattern_type.746 = ref_binding_pattern a [concrete = constants.%a.patt]
// CHECK:STDOUT:     %a.var_patt: %pattern_type.746 = var_pattern %a.patt [concrete = constants.%a.var_patt]
// CHECK:STDOUT:   }
// CHECK:STDOUT:   %Destroy.facet.loc50_3.1: %Destroy.type = facet_value constants.%Derived, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.a97) [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %.loc50_3.2: %Destroy.type = converted constants.%Derived, %Destroy.facet.loc50_3.1 [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %Destroy.facet.loc50_3.2: %Destroy.type = facet_value constants.%Derived, (constants.%custom_witness.b80ef6.2, constants.%DestroyImpl.impl_witness.a97) [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   %.loc50_3.3: %Destroy.type = converted constants.%Derived, %Destroy.facet.loc50_3.2 [concrete = constants.%Destroy.facet.680]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%a.var)
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc50_3.1(%self.param: ref %struct_type.base.9aa) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %.loc50_3.1: ref %PrivateDestructor = struct_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc50_3.1: %Destroy.type = facet_value constants.%PrivateDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.932) [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %.loc50_3.2: %Destroy.type = converted constants.%PrivateDestructor, %Destroy.facet.loc50_3.1 [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %Destroy.facet.loc50_3.2: %Destroy.type = facet_value constants.%PrivateDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.932) [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %.loc50_3.3: %Destroy.type = converted constants.%PrivateDestructor, %Destroy.facet.loc50_3.2 [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc50_3.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
// CHECK:STDOUT: fn @SubobjectDestroy.WithSelf.Op.loc50_3.2(%self.param: ref %Derived) {
// CHECK:STDOUT: !entry:
// CHECK:STDOUT:   %base.ref: %Derived.elem = name_ref base, @Derived.%.loc7 [concrete = @Derived.%.loc7]
// CHECK:STDOUT:   %.loc50_3.1: ref %PrivateDestructor = class_element_access %self.param, element0
// CHECK:STDOUT:   %Destroy.facet.loc50_3.1: %Destroy.type = facet_value constants.%PrivateDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.932) [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %.loc50_3.2: %Destroy.type = converted constants.%PrivateDestructor, %Destroy.facet.loc50_3.1 [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %Destroy.facet.loc50_3.2: %Destroy.type = facet_value constants.%PrivateDestructor, (constants.%custom_witness.fe1, constants.%DestroyImpl.impl_witness.932) [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   %.loc50_3.3: %Destroy.type = converted constants.%PrivateDestructor, %Destroy.facet.loc50_3.2 [concrete = constants.%Destroy.facet.f81]
// CHECK:STDOUT:   <elided>
// CHECK:STDOUT:   %SelfDestruct.call: init %empty_tuple.type = call %SelfDestruct.specific_fn(%.loc50_3.1)
// CHECK:STDOUT:   return
// CHECK:STDOUT: }
// CHECK:STDOUT:
