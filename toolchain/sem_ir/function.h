// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_SEM_IR_FUNCTION_H_
#define CARBON_TOOLCHAIN_SEM_IR_FUNCTION_H_

#include <variant>

#include "toolchain/base/canonical_value_store.h"
#include "toolchain/base/value_store.h"
#include "toolchain/sem_ir/builtin_function_kind.h"
#include "toolchain/sem_ir/clang_decl.h"
#include "toolchain/sem_ir/entity_with_params_base.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/inst_categories.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::SemIR {

// Function-specific fields.
struct FunctionFields {
  // Kinds of special functions. See `Function::Set*` for details on each; these
  // shouldn't be assigned directly (but are used for reads/switches).
  enum class SpecialFunctionKind : uint8_t {
    // A regular function.
    None,
    // A builtin function. `special_function_kind_data` is the corresponding
    // `BuiltinFunctionKind`.
    Builtin,
    // A synthesized function generated for a custom witness.
    // `special_function_kind_data` is the corresponding
    // `GeneratedFunctionId`, which holds data for canonicalization,
    // mangling, and the `BuiltinFunctionKind` for the function body, if any.
    Generated,
    // A thunk that adapts a function with one signature to have another
    // signature, by forwarding the arguments and return value, with implicit
    // conversions applied as necessary. `special_function_kind_data` is the
    // corresponding `ThunkId`. A call to this function can generally be
    // rewritten as a call to its target function, after performing the
    // intermediate parameter conversions.
    Thunk,
    // A thunk for calling to or from C++, with an intentionally-simple ABI so
    // that it can be called across the language barrier. `Context::clang_decls`
    // can be used to find the corresponding C++ function, which will have the
    // same mangled name.
    //
    // `special_function_kind_data` is the corresponding `ThunkId`, whose
    // `callee_id` is the `InstId` of the wrapped function and whose
    // `specific_id` is the specific of the wrapped function if it is generic.
    // If the wrapped function is in Carbon, the Carbon version of the thunk
    // will be a definition. If the wrapped function is in C++, the C++ version
    // of the thunk will be a definition.
    CppThunk,
    // A function that was imported from C++, for which we generated a
    // `CppThunk`. `special_function_kind_data` is the `InstId` of that thunk.
    HasCppThunk,
    // A thunk that calls a C++ function pointer. `special_function_kind_data`
    // is unused.
    CppFunctionPointerThunk,
  };

  // Kinds of virtual modifiers that can apply to functions.
  enum class VirtualModifier : uint8_t { None, Virtual, Abstract, Override };

  // Kinds of evaluation modifiers that can apply to functions.
  enum class EvaluationMode : uint8_t { None, Eval, MustEval };

  // Kinds of interface modifiers that can apply to functions.
  // TODO: turn into a CARBON_ENUM for more convenient checks.
  enum class InterfaceModifier : uint8_t { None, Default, Final };

  // Kinds of deduced return. For a function whose return type is deduced from
  // its body, this is the category of the return form, which is specified
  // explicitly, as in `-> ref auto`.
  enum class DeducedReturnKind : uint8_t {
    // The return type is not deduced.
    None,
    // `-> auto` or `-> var auto`.
    Init,
    // `-> ref auto`.
    Ref,
    // `-> val auto`.
    Value,
  };

  // The following members always have values, and do not change throughout the
  // lifetime of the function. The exception is a function with a deduced return
  // type: its `Call` parameters, parameter pattern block and return
  // information are extended once, when the return type is deduced. See
  // `has_pending_deduced_return_type`.

  // This block consists of references to the `*ParamPattern` insts that
  // represent the function's `Call` parameters. The "`Call` parameters" are the
  // parameters corresponding to the arguments that are passed to a `Call` inst,
  // so they do not include compile-time parameters, but they do include the
  // return slot.
  //
  // The parameters appear in declaration order: `self` (if present), then the
  // explicit runtime parameters, then the return parameters (which are
  // "declared" by the function's return type declaration).
  InstBlockId call_param_patterns_id;

  // This block consists of references to the `AnyParam` insts that correspond
  // to call_param_patterns_id. This is not populated on imported functions,
  // because it is relevant only for a function definition.
  InstBlockId call_params_id;

  // The index ranges within the `Call` parameters that correspond to the
  // implicit parameters, explicit parameters, and return.
  //
  // Those sub-ranges are represented in terms of their end indices, but for
  // convenience and clarity it provides `begin`, `end`, and `size` accessors
  // for all three ranges, which should be preferred over directly accessing the
  // fields. The accessors follow STL conventions but with indices rather than
  // iterators (because they can index into `call_params`,
  // `call_param_patterns`, and the argument list): all indices in a range are
  // greater than or equal to `begin`, and less than `end`.
  class CallParamIndexRanges {
   public:
    // A CallParamIndexRanges representing an entity with no `Call` parameters.
    static const CallParamIndexRanges Empty;
    constexpr CallParamIndexRanges()
        : implicit_end_(CallParamIndex(0)),
          explicit_end_(CallParamIndex(0)),
          return_end_(CallParamIndex(0)) {}

    // Constructs a CallParamIndexRanges with the given end indices. None
    // of the arguments can be CallParamIndex::None.
    constexpr CallParamIndexRanges(CallParamIndex implicit_end,
                                   CallParamIndex explicit_end,
                                   CallParamIndex return_end)
        : implicit_end_(implicit_end),
          explicit_end_(explicit_end),
          return_end_(return_end) {
      CARBON_CHECK(implicit_end_.has_value() && explicit_end_.has_value() &&
                   return_end_.has_value());
    }

    auto implicit_size() const -> int { return implicit_end_.index; }
    auto implicit_begin() const -> CallParamIndex { return CallParamIndex(0); }
    auto implicit_end() const -> CallParamIndex { return implicit_end_; }

    auto explicit_size() const -> int {
      return explicit_end_.index - implicit_end_.index;
    }
    auto explicit_begin() const -> CallParamIndex { return implicit_end_; }
    auto explicit_end() const -> CallParamIndex { return explicit_end_; }

    auto return_size() const -> int {
      return return_end_.index - explicit_end_.index;
    }
    auto return_begin() const -> CallParamIndex { return explicit_end_; }
    auto return_end() const -> CallParamIndex { return return_end_; }

   private:
    CallParamIndex implicit_end_;
    CallParamIndex explicit_end_;
    CallParamIndex return_end_;
  };

  CallParamIndexRanges call_param_ranges;

  // The inst representing the type component of return_form_inst_id.
  // TODO: remove this in favor of return_form_inst_id.
  TypeInstId return_type_inst_id;

  // The inst representing the function's explicitly declared return form, if
  // any.
  InstId return_form_inst_id;

  // The parameter pattern inst that is declared by the function's return
  // specifier. This will be a ReturnSlotPattern, or None if the function
  // doesn't have a return specifier. It may or may not be used, depending on
  // whether the type has an in-place initializing representation.
  //
  // TODO: Extend this to support composite return forms.
  InstId return_pattern_id;

  // This block consists of `ObserveId`s declared inside the function body.
  ObserveBlockId observe_block_id = ObserveBlockId::None;

  // Which kind of special function this is, if any. This is used in cases where
  // a special function would otherwise be indistinguishable from a normal
  // function.
  SpecialFunctionKind special_function_kind = SpecialFunctionKind::None;

  // Which, if any, virtual modifier (virtual, abstract, or impl) is applied to
  // this function.
  VirtualModifier virtual_modifier = VirtualModifier::None;

  // The index of the vtable slot for this virtual function. -1 if the function
  // is not in the vtable. A function with `virtual_modifier != None` may still
  // have `virtual_index == -1` if the corresponding vtable entry is a thunk.
  int32_t virtual_index = -1;

  // Which, if any, evaluation modifier (eval or musteval) is applied to this
  // function.
  EvaluationMode evaluation_mode = EvaluationMode::None;

  // Which, if any, interface modifier is applied to this function.
  InterfaceModifier interface_modifier = InterfaceModifier::None;

  // Whether, and how, the function's return type is deduced from its body, as
  // in `-> auto`. Until the return type is deduced, the function has no return
  // information; see `has_pending_deduced_return_type`.
  DeducedReturnKind deduced_return_kind = DeducedReturnKind::None;

  // The `self` parameter pattern, if any. This is the first pattern in
  // `param_patterns_id` (from EntityWithParamsBase).
  InstId self_param_id = InstId::None;

  // Data that is specific to the special function kind. Use
  // `non_generated_builtin_function_kind()`, `generated_function_id()`,
  // `thunk_id()`, `cpp_thunk_id()`, or `cpp_thunk_decl_id()` to access this.
  AnyRawId special_function_kind_data = AnyRawId(AnyRawId::NoneIndex);

  // The following members are accumulated throughout the function definition.

  // A list of the statically reachable code blocks in the body of the
  // function, in lexical order. The first block is the entry block. This will
  // be empty for declarations that don't have a visible definition.
  llvm::SmallVector<InstBlockId> body_block_ids = {};

  friend auto operator<<(llvm::raw_ostream& out, InterfaceModifier modifier)
      -> llvm::raw_ostream& {
    using enum InterfaceModifier;
    switch (modifier) {
      case None:
        return out << "none";
      case Default:
        return out << "default";
      case Final:
        return out << "final";
    }

    CARBON_FATAL("unhandled `ImplModifier` during printing");
  }

  friend auto operator<<(llvm::raw_ostream& out, DeducedReturnKind kind)
      -> llvm::raw_ostream& {
    using enum DeducedReturnKind;
    switch (kind) {
      case None:
        return out << "none";
      case Init:
        return out << "init";
      case Ref:
        return out << "ref";
      case Value:
        return out << "value";
    }

    CARBON_FATAL("unhandled `DeducedReturnKind` during printing");
  }
};

inline constexpr FunctionFields::CallParamIndexRanges
    FunctionFields::CallParamIndexRanges::Empty;

// A function. See EntityWithParamsBase regarding the inheritance here.
struct Function : public EntityWithParamsBase,
                  public FunctionFields,
                  public Printable<Function> {
  struct ParamPatternInfo {
    InstId inst_id;
    AnyParamPattern inst;
    EntityNameId entity_name_id;
  };

  auto Print(llvm::raw_ostream& out) const -> void {
    out << "{";
    PrintBaseFields(out);
    if (call_param_patterns_id.has_value()) {
      out << ", call_param_patterns_id: " << call_param_patterns_id;
    }
    if (call_params_id.has_value()) {
      out << ", call_params_id: " << call_params_id;
    }
    if (return_type_inst_id.has_value()) {
      out << ", return_type_inst_id: " << return_type_inst_id;
    }
    if (return_type_inst_id.has_value()) {
      out << ", return_form_inst_id: " << return_form_inst_id;
    }
    if (return_pattern_id.has_value()) {
      out << ", return_pattern_id: " << return_pattern_id;
    }
    if (auto builtin_kind = non_generated_builtin_function_kind();
        builtin_kind != BuiltinFunctionKind::None) {
      out << ", builtin: " << builtin_kind;
    }
    if (auto generated_id = generated_function_id(); generated_id.has_value()) {
      out << ", generated_function_id: " << generated_id;
    }
    if (auto thunk_id_val = thunk_id(); thunk_id_val.has_value()) {
      out << ", thunk: " << thunk_id_val;
    }
    if (auto cpp_thunk_decl_id_val = cpp_thunk_decl_id();
        cpp_thunk_decl_id_val.has_value()) {
      out << ", cpp_thunk_decl: " << cpp_thunk_decl_id_val;
    }
    if (auto cpp_thunk_id_val = cpp_thunk_id(); cpp_thunk_id_val.has_value()) {
      out << ", cpp_thunk: " << cpp_thunk_id_val;
    }
    if (interface_modifier != InterfaceModifier::None) {
      out << ", interface_modifier: " << interface_modifier;
    }
    if (deduced_return_kind != DeducedReturnKind::None) {
      out << ", deduced_return_kind: " << deduced_return_kind;
    }
    if (!body_block_ids.empty()) {
      out << llvm::formatv(
          ", body: [{0}]",
          llvm::make_range(body_block_ids.begin(), body_block_ids.end()));
    }
    out << "}";
  }

  // Returns the builtin function kind for this Builtin function, or None if
  // this is not a builtin function. Note that Generated functions may also
  // have a BuiltinFunctionKind, but this returns None for Generated
  // functions. Use GetBuiltinFunctionKind to get the builtin function kind for
  // all special functions.
  auto non_generated_builtin_function_kind() const -> BuiltinFunctionKind {
    return special_function_kind == SpecialFunctionKind::Builtin
               ? BuiltinFunctionKind::FromInt(special_function_kind_data.index)
               : BuiltinFunctionKind::None;
  }

  // Returns the ID of the GeneratedFunction. It holds a key used to
  // canonicalize Generated functions so that we use the same function across
  // all files.
  auto generated_function_id() const -> GeneratedFunctionId {
    return special_function_kind == SpecialFunctionKind::Generated
               ? GeneratedFunctionId(special_function_kind_data.index)
               : GeneratedFunctionId::None;
  }

  // Returns the ThunkId for this thunk function, or None if it's not a thunk.
  auto thunk_id() const -> ThunkId {
    return special_function_kind == SpecialFunctionKind::Thunk
               ? ThunkId(special_function_kind_data.index)
               : ThunkId::None;
  }

  // Returns the declaration of the thunk that should be called to call this
  // function, or None if this function is not a C++ function that requires
  // calling a thunk.
  auto cpp_thunk_decl_id() const -> InstId {
    return special_function_kind == SpecialFunctionKind::HasCppThunk
               ? InstId(special_function_kind_data.index)
               : InstId::None;
  }

  // Returns the ThunkId for this C++ thunk function, or None if it's not a
  // C++ thunk.
  auto cpp_thunk_id() const -> ThunkId {
    return special_function_kind == SpecialFunctionKind::CppThunk
               ? ThunkId(special_function_kind_data.index)
               : ThunkId::None;
  }

  // Gets the BuiltinFunctionKind for the function, if it has one. This applies
  // to both Builtin and Generated special functions.
  auto GetBuiltinFunctionKind(const File& file) const -> BuiltinFunctionKind;

  // Returns whether this function's return type is to be deduced from its
  // body, but has not been deduced yet. This is the case only between the
  // function's declaration and the end of its body, or its first `returned
  // var`. In this state, the function has no return information, and
  // querying its return type or form is an error.
  auto has_pending_deduced_return_type() const -> bool {
    return has_deduced_return_type() && !return_form_inst_id.has_value();
  }

  // Returns whether this function's return type is deduced from its body.
  auto has_deduced_return_type() const -> bool {
    return deduced_return_kind != DeducedReturnKind::None;
  }

  // Gets the declared return type for a specific version of this function, or
  // the canonical return type for the original declaration no specific is
  // specified.  Returns `None` if no return type was specified, in which
  // case the effective return type is an empty tuple. The function must not
  // have an undeduced return type.
  auto GetDeclaredReturnType(const File& file,
                             SpecificId specific_id = SpecificId::None) const
      -> TypeId;

  // Gets the canonical declared return form for a specific version of this
  // function, or for the original declaration if no specific is specified.
  // Returns `None` if the function was declared without a return form, in which
  // case the effective return form is an empty tuple initializing expression.
  // The function must not have an undeduced return type.
  auto GetDeclaredReturnForm(const File& file,
                             SpecificId specific_id = SpecificId::None) const
      -> InstId;

  // When merging a declaration and definition, prefer things which would point
  // at the definition for diagnostics. Note that merging parameter default
  // values needs more context, so doesn't happen here.
  auto MergeDefinition(const Function& definition) -> void {
    EntityWithParamsBase::MergeBaseDefinition(definition);
    call_param_patterns_id = definition.call_param_patterns_id;
    call_params_id = definition.call_params_id;
    return_type_inst_id = definition.return_type_inst_id;
    return_form_inst_id = definition.return_form_inst_id;
    return_pattern_id = definition.return_pattern_id;
    self_param_id = definition.self_param_id;
  }

  // Sets that this function is a builtin function.
  auto SetBuiltinFunction(BuiltinFunctionKind kind) -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    special_function_kind = SpecialFunctionKind::Builtin;
    special_function_kind_data = AnyRawId(kind.AsInt());
  }

  // Sets that this function is generated function for a custom witness. The
  // generated function data may include a BuiltinFunctionKind if the body is a
  // builtin.
  auto SetGenerated(GeneratedFunctionId generated_function_id) -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    special_function_kind = SpecialFunctionKind::Generated;
    special_function_kind_data = AnyRawId(generated_function_id.index);
  }

  // Sets that this function is a thunk.
  auto SetThunk(ThunkId thunk_id) -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    special_function_kind = SpecialFunctionKind::Thunk;
    special_function_kind_data = AnyRawId(thunk_id.index);
  }

  // Sets that this function is a C++ interop thunk.
  auto SetCppThunk(ThunkId thunk_id) -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    CARBON_CHECK(thunk_id.has_value());
    special_function_kind = SpecialFunctionKind::CppThunk;
    special_function_kind_data = AnyRawId(thunk_id.index);
  }

  // Sets that this function is a thunk for a C++ function pointer.
  auto SetCppFunctionPointerThunk() -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    special_function_kind = SpecialFunctionKind::CppFunctionPointerThunk;
  }

  // Sets that this function is a C++ function that should be called using a C++
  // thunk.
  auto SetHasCppThunk(InstId decl_id) -> void {
    CARBON_CHECK(special_function_kind == SpecialFunctionKind::None);
    special_function_kind = SpecialFunctionKind::HasCppThunk;
    special_function_kind_data = AnyRawId(decl_id.index);
  }
};

using FunctionStore = ValueStore<FunctionId, Function, Tag<CheckIRId>>;

class File;

// Information about a callee that's a C++ overload set.
struct CalleeCppOverloadSet {
  // The overload set.
  CppOverloadSetId cpp_overload_set_id;
  // The bound `self` parameter. `None` if not a method.
  InstId self_id;
};

// Information about a callee that's `ErrorInst`.
struct CalleeError {};

// Information about a callee that's a function.
struct CalleeFunction {
  // The function.
  FunctionId function_id;
  // The specific that contains the function.
  SpecificId enclosing_specific_id;
  // The specific for the callee itself, in a resolved call.
  SpecificId resolved_specific_id;
  // The bound `Self` facet. `None` if not a bound interface member.
  InstId self_type_id;
  // The bound `self` argument. `None` if not a method.
  InstId self_id;
};

// Information about a callee that's a C++ function pointer.
struct CalleeCppFunctionPointer {
  ClangFunctionPointerTypeId function_type_id;
};

// Information about a callee that may be a generic type, or could be an
// invalid callee.
struct CalleeNonFunction {};

// A variant combining the callee forms.
using Callee = std::variant<CalleeCppFunctionPointer, CalleeCppOverloadSet,
                            CalleeError, CalleeFunction, CalleeNonFunction>;

// Given a callee expression in a function call, attempt to convert the callee
// to a `BoundMethod`, minimally unwrapping it while doing so.
auto TryGetCalleeAsBoundMethod(const File& sem_ir, InstId callee_id,
                               SpecificId caller_specific_id)
    -> std::optional<BoundMethod>;

// Returns information for the function corresponding to callee_id in
// caller_specific_id.
auto GetCallee(const File& sem_ir, InstId callee_id,
               SpecificId caller_specific_id = SpecificId::None) -> Callee;

// Returns information for the function corresponding to callee_id in
// caller_specific_id, where the callee instruction and the caller specific may
// be in different files. Returns the file in which the callee entity was found
// and the callee information in that file.
auto GetCallee(const File& callee_ir, InstId callee_id,
               const File& caller_specific_ir, SpecificId caller_specific_id)
    -> std::pair<const File*, Callee>;

// Like `GetCallee`, but restricts to the `Function` callee kind.
//
// It is invalid to call this with a callee that has an error inside it.
auto GetCalleeAsFunction(const File& sem_ir, InstId callee_id,
                         SpecificId caller_specific_id = SpecificId::None)
    -> CalleeFunction;

// Cross-file version of `GetCalleeAsFunction`.
auto GetCalleeAsFunction(const File& callee_ir, InstId callee_id,
                         const File& caller_specific_ir,
                         SpecificId caller_specific_id)
    -> std::pair<const File*, CalleeFunction>;

struct DecomposedVirtualFunction {
  // The canonical instruction from the `fn_decl_const_id`.
  InstId fn_decl_id;
  // The constant for the underlying instruction.
  ConstantId fn_decl_const_id;
  // The function.
  FunctionId function_id;
  // The specific for the function.
  SpecificId specific_id;
};

// Returns information for the virtual function table entry instruction.
auto DecomposeVirtualFunction(const File& sem_ir, InstId fn_decl_id,
                              SpecificId base_class_specific_id)
    -> DecomposedVirtualFunction;

// The key holds values used to canonicalize generated functions for custom
// witnesses globally across files. The payload holds a link to the Generated
// function, as well as any extra fields for a Generated function. This can be
// used for deduping generating functions in order to keep only a single
// canonical copy, and for generating a mangled name that will be the same for
// all files.
struct GeneratedFunction : public Printable<GeneratedFunction> {
  struct CanonicalKey {
    // The Interface from Core.
    SemIR::SpecificInterfaceId specific_interface_id;
    // The self type for the operation.
    //
    // TODO: If the above becomes an Interface-with-Self specific, then this
    // separate ID can be removed.
    SemIR::TypeId self_type_id;
    // The name of the function in the Core interface specified by the specific.
    SemIR::NameId name_id;
    // TODO: Also include parameters to support overloaded functions. Then use
    // them in mangling.

    auto operator==(const CanonicalKey& rhs) const -> bool = default;
  };
  CanonicalKey canonical_key;

  // The canonical FunctionId for this Generated special function. There will
  // only be one Function for a given Key value. This will contain the canonical
  // values shared (with local ID mappings) across all files.
  SemIR::FunctionId function_id;
  // The owning declaration of the canonical generated Function. This will be
  // local to, and thus different, in each file.
  SemIR::InstId decl_id;
  // The builtin function to execute when called. This will be None if the
  // Function has a generated body.
  SemIR::BuiltinFunctionKind builtin_function_kind;

  auto GetAsKey() const -> const CanonicalKey& { return canonical_key; }

  auto Print(llvm::raw_ostream& out) const -> void {
    out << "{";
    out << "specific_interface_id: " << canonical_key.specific_interface_id
        << ", name_id: " << canonical_key.name_id
        << ", function_id: " << function_id << ", decl_id: " << decl_id
        << ", builtin_function_kind: " << builtin_function_kind;
    out << "}";
  }
};

using GeneratedFunctionStore =
    CanonicalValueStore<GeneratedFunctionId, GeneratedFunction::CanonicalKey,
                        Tag<CheckIRId>, GeneratedFunction>;

}  // namespace Carbon::SemIR

namespace Carbon {
extern template class ValueStore<SemIR::FunctionId, SemIR::Function,
                                 Tag<SemIR::CheckIRId>>;
extern template class CanonicalValueStore<
    SemIR::GeneratedFunctionId, SemIR::GeneratedFunction::CanonicalKey,
    Tag<SemIR::CheckIRId>, SemIR::GeneratedFunction>;
}  // namespace Carbon

#endif  // CARBON_TOOLCHAIN_SEM_IR_FUNCTION_H_
