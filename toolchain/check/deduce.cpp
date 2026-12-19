// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/check/deduce.h"

#include "llvm/ADT/SmallBitVector.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/check/context.h"
#include "toolchain/check/convert.h"
#include "toolchain/check/generic.h"
#include "toolchain/check/pattern.h"
#include "toolchain/check/subst.h"
#include "toolchain/check/type.h"
#include "toolchain/diagnostics/diagnostic.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/impl.h"
#include "toolchain/sem_ir/pattern.h"
#include "toolchain/sem_ir/type.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::Check {

namespace {
// A list of pairs of (instruction from generic, corresponding instruction from
// call to of generic) for which we still need to perform deduction, along with
// methods to add and pop pending deductions from the list. Deductions are
// popped in order from most- to least-recently pushed, with the intent that
// they are visited in depth-first order, although the order is not expected to
// matter except when it influences which error is diagnosed.
class DeductionWorklist {
 public:
  // `context` must not be null.
  explicit DeductionWorklist(Context* context) : context_(context) {}

  struct PendingDeduction {
    SemIR::InstId param;
    SemIR::InstId arg;
    bool want_value;
    SemIR::LocId param_loc_id;
    // Where the argument this deduction descended from was written. `arg` is
    // often a canonicalized inst with no location, or a conversion located at
    // the whole call, so diagnostics use this location instead.
    SemIR::LocId original_arg_loc_id;
  };

  // Adds a single (param, arg) deduction. `original_arg_loc_id` is where the
  // argument this deduction descends from was written; `None` means `arg` is
  // that argument.
  auto Add(SemIR::InstId param, SemIR::InstId arg, bool want_value,
           SemIR::LocId original_arg_loc_id,
           SemIR::LocId param_loc_id = SemIR::LocId::None) -> void {
    if (!param_loc_id.has_value()) {
      param_loc_id = SemIR::LocId(param);
    }
    if (!original_arg_loc_id.has_value()) {
      original_arg_loc_id = SemIR::LocId(arg);
    }
    deductions_.push_back({.param = param,
                           .arg = arg,
                           .want_value = want_value,
                           .param_loc_id = param_loc_id,
                           .original_arg_loc_id = original_arg_loc_id});
  }

  // Adds a single (param, arg) deduction of a specific.
  auto Add(SemIR::SpecificId param, SemIR::SpecificId arg,
           SemIR::LocId original_arg_loc_id) -> void {
    if (!param.has_value() || !arg.has_value()) {
      return;
    }
    auto& param_specific = context_->specifics().Get(param);
    auto& arg_specific = context_->specifics().Get(arg);
    if (param_specific.generic_id != arg_specific.generic_id) {
      // TODO: Decide whether to error on this or just treat the specific as
      // non-deduced. For now we treat it as non-deduced.
      return;
    }
    AddAll(param_specific.args_id, arg_specific.args_id, /*want_value=*/true,
           original_arg_loc_id);
  }

  // Adds a list of (param, arg) deductions. These are added in reverse order so
  // they are popped in forward order.
  template <typename ElementId>
  auto AddAll(llvm::ArrayRef<ElementId> params, llvm::ArrayRef<ElementId> args,
              bool want_value, SemIR::LocId original_arg_loc_id) -> void {
    if (params.size() != args.size()) {
      // TODO: Decide whether to error on this or just treat the parameter list
      // as non-deduced. For now we treat it as non-deduced.
      return;
    }
    for (auto [param, arg] : llvm::reverse(llvm::zip_equal(params, args))) {
      Add(param, arg, want_value, original_arg_loc_id);
    }
  }

  auto AddAll(SemIR::InstBlockId params, llvm::ArrayRef<SemIR::InstId> args,
              bool want_value, SemIR::LocId original_arg_loc_id) -> void {
    AddAll(context_->inst_blocks().Get(params), args, want_value,
           original_arg_loc_id);
  }

  auto AddAll(SemIR::StructTypeFieldsId params, SemIR::StructTypeFieldsId args,
              SemIR::LocId original_arg_loc_id) -> void {
    const auto& param_fields = context_->struct_type_fields().Get(params);
    const auto& arg_fields = context_->struct_type_fields().Get(args);
    if (param_fields.size() != arg_fields.size()) {
      // TODO: Decide whether to error on this or just treat the parameter list
      // as non-deduced. For now we treat it as non-deduced.
      return;
    }
    // Don't do deduction unless the names match in order.
    // TODO: Support reordering of names.
    for (auto [param, arg] : llvm::zip_equal(param_fields, arg_fields)) {
      if (param.name_id != arg.name_id) {
        return;
      }
    }
    for (auto [param, arg] :
         llvm::reverse(llvm::zip_equal(param_fields, arg_fields))) {
      Add(param.type_inst_id, arg.type_inst_id, /*want_value=*/true,
          original_arg_loc_id);
    }
  }

  auto AddAll(SemIR::InstBlockId params, SemIR::InstBlockId args,
              bool want_value, SemIR::LocId original_arg_loc_id) -> void {
    AddAll(context_->inst_blocks().Get(params),
           context_->inst_blocks().Get(args), want_value, original_arg_loc_id);
  }

  // Adds a (param, arg) pair for an instruction argument, given its kind.
  auto AddInstArg(SemIR::IdAndKind param, int32_t arg, bool want_value,
                  SemIR::LocId original_arg_loc_id) -> void {
    CARBON_KIND_SWITCH(param) {
      case SemIR::IdKind::None:
      case SemIR::IdKind::For<SemIR::ClassId>:
      case SemIR::IdKind::For<SemIR::IntKind>:
        break;
      case CARBON_KIND(SemIR::InstId inst_id): {
        Add(inst_id, SemIR::InstId(arg), want_value, original_arg_loc_id);
        break;
      }
      case CARBON_KIND(SemIR::TypeInstId inst_id): {
        Add(inst_id, SemIR::InstId(arg), want_value, original_arg_loc_id);
        break;
      }
      case CARBON_KIND(SemIR::StructTypeFieldsId fields_id): {
        AddAll(fields_id, SemIR::StructTypeFieldsId(arg), original_arg_loc_id);
        break;
      }
      case CARBON_KIND(SemIR::InstBlockId inst_block_id): {
        AddAll(inst_block_id, SemIR::InstBlockId(arg), want_value,
               original_arg_loc_id);
        break;
      }
      case CARBON_KIND(SemIR::SpecificId specific_id): {
        Add(specific_id, SemIR::SpecificId(arg), original_arg_loc_id);
        break;
      }
      default:
        CARBON_FATAL("unexpected argument kind");
    }
  }

  // Returns whether we have completed all deductions.
  auto Done() -> bool { return deductions_.empty(); }

  // Pops the next deduction. Requires `!Done()`.
  auto PopNext() -> PendingDeduction { return deductions_.pop_back_val(); }

 private:
  Context* context_;
  llvm::SmallVector<PendingDeduction> deductions_;
};

// State that is tracked throughout the deduction process.
class DeductionContext {
 public:
  // Preparse to perform deduction. If an enclosing specific or self type
  // are provided, adds the corresponding arguments as known arguments that will
  // not be deduced. `context` must not be null.
  DeductionContext(Context* context, SemIR::LocId loc_id,
                   SemIR::GenericId generic_id,
                   SemIR::SpecificId enclosing_specific_id, bool diagnose);

  auto context() const -> Context& { return *context_; }

  // Adds a pending deduction of `param` from the argument `arg`.
  auto Add(SemIR::InstId param, SemIR::InstId arg, bool want_value) -> void {
    worklist_.Add(param, arg, want_value,
                  /*original_arg_loc_id=*/SemIR::LocId::None);
  }

  template <typename ParamT, typename ArgT>
  auto Add(ParamT param, ArgT arg) -> void {
    worklist_.Add(param, arg, /*original_arg_loc_id=*/SemIR::LocId::None);
  }

  // Same as `Add` but for an array or block of operands.
  auto AddAll(SemIR::InstBlockId param, llvm::ArrayRef<SemIR::InstId> arg,
              bool want_value) -> void {
    worklist_.AddAll(param, arg, want_value,
                     /*original_arg_loc_id=*/SemIR::LocId::None);
  }

  template <typename ElementId>
  auto AddAll(llvm::ArrayRef<ElementId> params, llvm::ArrayRef<ElementId> args,
              bool want_value) -> void {
    worklist_.AddAll(params, args, want_value,
                     /*original_arg_loc_id=*/SemIR::LocId::None);
  }

  // Performs all deductions in the deduction worklist. Returns whether
  // deduction succeeded.
  auto Deduce() -> bool;

  // Returns whether every generic parameter has a corresponding deduced generic
  // argument. If not, issues a suitable diagnostic.
  auto CheckDeductionIsComplete() -> bool;

  // Forms a specific corresponding to the deduced generic with the deduced
  // argument list. Must not be called before deduction is complete.
  auto MakeSpecific() -> SemIR::SpecificId;

 private:
  auto NoteInitializingParam(SemIR::InstId param_id, SemIR::LocId loc_id,
                             auto& builder) -> void {
    if (auto param = context().insts().TryGetAs<SemIR::SymbolicBindingPattern>(
            param_id)) {
      CARBON_DIAGNOSTIC_LABEL(
          InitializingGenericParam,
          "initializing generic parameter `{0}` declared here", SemIR::NameId);
      builder.Attach(
          loc_id, InitializingGenericParam,
          context().entity_names().Get(param->entity_name_id).name_id);
    } else {
      NoteGenericHere(context(), generic_id_, builder);
    }
  }

  Context* context_;
  SemIR::LocId loc_id_;
  SemIR::GenericId generic_id_;
  bool diagnose_;

  DeductionWorklist worklist_;

  llvm::SmallVector<SemIR::InstId> result_arg_ids_;
  llvm::SmallVector<Substitution> substitutions_;
  SemIR::CompileTimeBindIndex first_deduced_index_;
  // Non-deduced indexes, indexed by parameter index - first_deduced_index_.
  llvm::SmallBitVector non_deduced_indexes_;
};

}  // namespace

static auto NoteGenericHere(Context& context, SemIR::GenericId generic_id,
                            DiagnosticBuilder& diag) -> void {
  CARBON_DIAGNOSTIC_LABEL(DeductionGenericHere,
                          "while deducing parameters of generic declared here");
  diag.Attach(LocIdForDiagnostics::DeclaredName(
                  context.generics().Get(generic_id).decl_id),
              DeductionGenericHere);
}

DeductionContext::DeductionContext(Context* context, SemIR::LocId loc_id,
                                   SemIR::GenericId generic_id,
                                   SemIR::SpecificId enclosing_specific_id,
                                   bool diagnose)
    : context_(context),
      loc_id_(loc_id),
      generic_id_(generic_id),
      diagnose_(diagnose),
      worklist_(context),
      first_deduced_index_(0) {
  CARBON_CHECK(generic_id.has_value(),
               "Performing deduction for non-generic entity");

  // Initialize the deduced arguments to `None`.
  result_arg_ids_.resize(
      context->inst_blocks()
          .Get(context->generics().Get(generic_id_).bindings_id)
          .size(),
      SemIR::InstId::None);

  if (enclosing_specific_id.has_value()) {
    // Copy any outer generic arguments from the specified instance and prepare
    // to substitute them into the function declaration.
    auto args = context->inst_blocks().Get(
        context->specifics().Get(enclosing_specific_id).args_id);
    llvm::copy(args, result_arg_ids_.begin());

    // TODO: Subst is linear in the length of the substitutions list. Change
    // it so we can pass in an array mapping indexes to substitutions instead.
    substitutions_.reserve(args.size() + result_arg_ids_.size());
    for (auto [i, subst_inst_id] : llvm::enumerate(args)) {
      substitutions_.push_back(
          {.bind_id = SemIR::CompileTimeBindIndex(i),
           .replacement_id = context->constant_values().Get(subst_inst_id)});
    }
    first_deduced_index_ = SemIR::CompileTimeBindIndex(args.size());
  }

  non_deduced_indexes_.resize(result_arg_ids_.size() -
                              first_deduced_index_.index);
}

auto DeductionContext::Deduce() -> bool {
  while (!worklist_.Done()) {
    auto [param_id, arg_id, want_value, param_loc_id, original_arg_loc_id] =
        worklist_.PopNext();

    if (param_id == SemIR::ErrorInst::InstId) {
      return false;
    }
    // TODO: Bail out if there's nothing to deduce: if we're not in a pattern
    // and the parameter doesn't have a symbolic constant value.

    auto param = context().insts().Get(param_id);
    auto param_type_id = param.type_id();
    if (param_type_id == SemIR::ErrorInst::TypeId) {
      return false;
    }
    if (context().types().Is<SemIR::PatternType>(param_type_id)) {
      param_type_id = SemIR::ExtractExpectedScrutineeType(context().sem_ir(),
                                                          param_type_id);
    } else if (context().types().Is<SemIR::FacetType>(param_type_id)) {
      // Given `fn F[G: Interface](g: G)`, the type of `g` is `G as type`. For
      // deduction, we want to ignore the `as type`, and check that the argument
      // can convert to the FacetType of the canonical facet.
      param_id = GetCanonicalFacet(context().sem_ir(), param_id);
      param = context().insts().Get(param_id);
      param_type_id = param.type_id();
    }

    // When the parameter is a symbolic binding, we want a corresponding value,
    // not just to walk the type.
    want_value |= param.Is<SemIR::SymbolicBindingPattern>();

    // If the parameter has a symbolic type, deduce against that.
    if (param_type_id.is_symbolic()) {
      // TODO: This looks liable to add redundant work (possibly even
      // exponential amounts of it) in some of the cases handled below.
      worklist_.Add(context().types().GetTypeInstId(param_type_id),
                    context().types().GetTypeInstId(
                        context().insts().Get(arg_id).type_id()),
                    /*want_value=*/true, original_arg_loc_id);
    } else if (want_value) {
      // The argument (e.g. a TupleLiteral of types) may be convertible to a
      // compile-time value (e.g. TupleType) that we can decompose further.
      // So we do this conversion here, even though we will later try convert
      // again when we have deduced all of the bindings.
      Diagnostics::ContextScope diagnostic_context(
          &context().emitter(), [&](auto& builder) {
            if (diagnose_) {
              NoteInitializingParam(param_id, param_loc_id, builder);
            }
          });
      // `want_value` is only set within types and the arguments for symbolic
      // bindings, so this should never perform a runtime conversion.
      arg_id = diagnose_ ? ConvertToValueOfType(context(), loc_id_, arg_id,
                                                param_type_id)
                         : TryConvertToValueOfType(context(), loc_id_, arg_id,
                                                   param_type_id);
      if (arg_id == SemIR::ErrorInst::InstId) {
        return false;
      }
    }

    // Attempt to match `param_inst` against `arg_id`. If the match succeeds,
    // this should `continue` the outer loop. On `break`, we will try to desugar
    // the parameter to continue looking for a match.
    auto param_inst = context().insts().Get(param_id);
    CARBON_KIND_SWITCH(param_inst) {
      // Deducing a symbolic binding pattern from an argument deduces the
      // binding as having that constant value. For example, deducing
      // `(generic T: type)` against `(i32)` deduces `T` to be `i32`. This only
      // arises when initializing a generic parameter from an explicitly
      // specified argument, and in this case, the argument is required to be a
      // compile-time constant.
      case CARBON_KIND(SemIR::SymbolicBindingPattern bind): {
        auto& entity_name = context().entity_names().Get(bind.entity_name_id);
        auto index = entity_name.bind_index();
        if (!index.has_value()) {
          break;
        }
        CARBON_CHECK(
            index >= first_deduced_index_ &&
                static_cast<size_t>(index.index) < result_arg_ids_.size(),
            "Unexpected index {0} for symbolic binding pattern; "
            "expected to be in range [{1}, {2})",
            index.index, first_deduced_index_.index, result_arg_ids_.size());
        CARBON_CHECK(!result_arg_ids_[index.index].has_value(),
                     "Deduced a value for parameter prior to its declaration");

        auto arg_const_inst_id =
            context().constant_values().GetConstantInstId(arg_id);
        if (!arg_const_inst_id.has_value()) {
          if (diagnose_) {
            CARBON_DIAGNOSTIC(CompTimeArgumentNotConstant, Error,
                              "argument for generic parameter is not a "
                              "compile-time constant");
            auto diag =
                context().emitter().Build(loc_id_, CompTimeArgumentNotConstant);
            NoteInitializingParam(param_id, param_loc_id, diag);
            diag.Emit();
          }
          return false;
        }

        result_arg_ids_[index.index] = arg_const_inst_id;
        // This parameter index should not be deduced if it appears later.
        non_deduced_indexes_[index.index - first_deduced_index_.index] = true;
        continue;
      }

      // Deducing a symbolic binding appearing within an expression against a
      // constant value deduces the binding as having that value. For example,
      // deducing `[T: type](x: T)` against `("foo")` deduces `T` as `String`.
      case CARBON_KIND(SemIR::SymbolicBinding bind): {
        auto& entity_name = context().entity_names().Get(bind.entity_name_id);
        auto index = entity_name.bind_index();
        if (!index.has_value() || index < first_deduced_index_ ||
            non_deduced_indexes_[index.index - first_deduced_index_.index]) {
          break;
        }

        CARBON_CHECK(static_cast<size_t>(index.index) < result_arg_ids_.size(),
                     "Deduced value for unexpected index {0}; expected to "
                     "deduce {1} arguments.",
                     index, result_arg_ids_.size());
        auto arg_const_inst_id =
            context().constant_values().GetConstantInstId(arg_id);
        if (arg_const_inst_id.has_value()) {
          if (result_arg_ids_[index.index].has_value() &&
              result_arg_ids_[index.index] != arg_const_inst_id) {
            if (diagnose_) {
              // TODO: Include the two different deduced values.
              CARBON_DIAGNOSTIC(DeductionInconsistent, Error,
                                "inconsistent deductions for value of generic "
                                "parameter `{0}`",
                                SemIR::NameId);
              CARBON_DIAGNOSTIC_LABEL(
                  DeductionInconsistentArg,
                  "conflicting value for `{0}` deduced from this argument",
                  SemIR::NameId);
              auto diag = context().emitter().Build(
                  loc_id_, DeductionInconsistent, entity_name.name_id);
              if (original_arg_loc_id.has_value()) {
                diag.Attach(original_arg_loc_id, DeductionInconsistentArg,
                            entity_name.name_id);
              }
              NoteGenericHere(context(), generic_id_, diag);
              diag.Emit();
            }
            return false;
          }
          result_arg_ids_[index.index] = arg_const_inst_id;
        }
        continue;
      }

      case SemIR::StructValue::Kind:
        // TODO: Match field name order between param and arg.
        break;

        // TODO: Handle more cases.

      default:
        if (param_inst.kind().deduce_through()) {
          // Various kinds of parameter should match an argument of the same
          // form, if the operands all match.
          auto arg_inst = context().insts().Get(arg_id);
          if (arg_inst.kind() != param_inst.kind()) {
            break;
          }
          worklist_.AddInstArg(param_inst.arg0_and_kind(), arg_inst.arg0(),
                               want_value, original_arg_loc_id);
          worklist_.AddInstArg(param_inst.arg1_and_kind(), arg_inst.arg1(),
                               want_value, original_arg_loc_id);
          continue;
        }
        break;
    }

    // We didn't manage to deduce against the syntactic form of the parameter.
    // Convert it to a canonical constant value and try deducing against that.
    auto param_const_id = context().constant_values().Get(param_id);
    if (!param_const_id.has_value() || !param_const_id.is_symbolic()) {
      // It's not a symbolic constant. There's nothing here to deduce.
      continue;
    }
    auto param_const_inst_id =
        context().constant_values().GetInstId(param_const_id);
    if (param_const_inst_id != param_id) {
      worklist_.Add(param_const_inst_id, arg_id, want_value,
                    original_arg_loc_id, param_loc_id);
      continue;
    }
  }

  return true;
}

// Gets the entity name of a generic binding. The generic binding may be an
// imported instruction. Returns `None` if an ErrorInst is encountered.
static auto GetEntityNameForGenericBinding(Context& context,
                                           SemIR::InstId binding_id)
    -> SemIR::NameId {
  // If `binding_id` is imported (or referenced indirectly perhaps in the
  // future), it may not have an entity name. Get a canonical local instruction
  // from its constant value which does.
  binding_id = context.constant_values().GetConstantInstId(binding_id);
  if (binding_id == SemIR::ErrorInst::InstId) {
    return SemIR::NameId::None;
  }

  if (auto bind_name =
          context.insts().TryGetAs<SemIR::AnyBinding>(binding_id)) {
    return context.entity_names().Get(bind_name->entity_name_id).name_id;
  } else {
    CARBON_FATAL("Instruction without entity name in generic binding position");
  }
}

auto DeductionContext::CheckDeductionIsComplete() -> bool {
  // Check we deduced an argument value for every parameter, and convert each
  // argument to match the final parameter type after substituting any deduced
  // types it depends on.
  for (auto&& [i, deduced_arg_id] :
       llvm::enumerate(llvm::MutableArrayRef(result_arg_ids_)
                           .drop_front(first_deduced_index_.index))) {
    auto binding_index = first_deduced_index_.index + i;
    auto binding_id = context().inst_blocks().Get(
        context().generics().Get(generic_id_).bindings_id)[binding_index];
    if (!deduced_arg_id.has_value()) {
      auto name_id = GetEntityNameForGenericBinding(context(), binding_id);
      if (diagnose_ && name_id.has_value()) {
        CARBON_DIAGNOSTIC(DeductionIncomplete, Error,
                          "cannot deduce value for generic parameter `{0}`",
                          SemIR::NameId);
        CARBON_DIAGNOSTIC_LABEL(DeductionIncompleteParam,
                                "no value was deduced for this parameter");
        auto diag =
            context().emitter().Build(loc_id_, DeductionIncomplete, name_id);
        diag.Attach(SemIR::LocId(binding_id), DeductionIncompleteParam);
        NoteGenericHere(context(), generic_id_, diag);
        diag.Emit();
      }
      return false;
    }

    // If the binding is symbolic it can refer to other earlier bindings in the
    // same generic, or from an enclosing specific. Substitute to replace those
    // and get a non-symbolic type in order for us to know the final type that
    // the argument needs to be converted to.
    //
    // Note that when typechecking a checked generic, the arguments can
    // still be symbolic, so the substitution would also be symbolic. We are
    // unable to get the final type for symbolic bindings until deducing with
    // non-symbolic arguments.
    //
    // TODO: If arguments of different values, but that _convert to_ the same
    // value, are deduced for the same symbolic binding, then we will fail
    // typechecking in Deduce() with conflicting types via the
    // `DeductionInconsistent` diagnostic. If we defer that check until after
    // all conversions are done (after the code below) then we won't diagnose
    // that incorrectly.
    auto binding_type_id = context().insts().Get(binding_id).type_id();
    if (binding_type_id.is_symbolic()) {
      Diagnostics::ContextScope diagnostic_context(
          &context().emitter(), [&](auto& builder) {
            if (diagnose_) {
              NoteInitializingParam(binding_id, SemIR::LocId(binding_id),
                                    builder);
            }
          });

      {
        // A diagnostic from substituting the generic arguments known so far
        // into this parameter's type gets a label on the call or impl lookup
        // being deduced for, naming the parameter.
        auto name_id = GetEntityNameForGenericBinding(context(), binding_id);
        Diagnostics::ContextScope diag_context(
            &context().emitter(), [&](auto& builder) {
              if (!name_id.has_value()) {
                return;
              }
              CARBON_DIAGNOSTIC_LABEL(
                  SubstitutingGenericParamType,
                  "while substituting generic arguments into the type of `{0}`",
                  SemIR::NameId);
              builder.Attach(loc_id_, SubstitutingGenericParamType, name_id);
            });
        auto param_type_const_id =
            SubstConstant(context(), SemIR::LocId(binding_id),
                          binding_type_id.AsConstantId(), substitutions_);
        CARBON_CHECK(param_type_const_id.has_value());
        binding_type_id =
            context().types().GetTypeIdForTypeConstantId(param_type_const_id);
      }

      auto converted_arg_id =
          diagnose_ ? ConvertToValueOfType(context(), loc_id_, deduced_arg_id,
                                           binding_type_id)
                    : TryConvertToValueOfType(context(), loc_id_,
                                              deduced_arg_id, binding_type_id);
      // The conversion of the argument to the parameter type can fail after
      // applying the enclosing specific, in which case deduction fails.
      if (converted_arg_id == SemIR::ErrorInst::InstId) {
        return false;
      }

      // Replace the deduced arg with its value converted to the parameter
      // type. The conversion of the argument type must produce a constant value
      // to be used in deduction.
      if (auto const_inst_id =
              context().constant_values().GetConstantInstId(converted_arg_id);
          const_inst_id.has_value()) {
        deduced_arg_id = const_inst_id;
      } else {
        if (diagnose_) {
          CARBON_DIAGNOSTIC(RuntimeConversionDuringCompTimeDeduction, Error,
                            "compile-time value requires runtime conversion, "
                            "constructing value of type {0}",
                            SemIR::TypeId);
          auto diag = context().emitter().Build(
              loc_id_, RuntimeConversionDuringCompTimeDeduction,
              binding_type_id);
          NoteGenericHere(context(), generic_id_, diag);
          diag.Emit();
        }
        deduced_arg_id = SemIR::ErrorInst::InstId;
      }
    }

    substitutions_.push_back(
        {.bind_id = SemIR::CompileTimeBindIndex(binding_index),
         .replacement_id = context().constant_values().Get(deduced_arg_id)});
  }
  return true;
}

auto DeductionContext::MakeSpecific() -> SemIR::SpecificId {
  // TODO: Convert the deduced values to the types of the bindings.

  return Check::MakeSpecific(context(), loc_id_, generic_id_, result_arg_ids_);
}

auto DeduceGenericCallArguments(
    Context& context, SemIR::LocId loc_id, SemIR::GenericId generic_id,
    SemIR::SpecificId enclosing_specific_id,
    [[maybe_unused]] SemIR::InstBlockId implicit_param_patterns_id,
    SemIR::InstBlockId param_patterns_id, SemIR::InstId self_id,
    llvm::ArrayRef<SemIR::InstId> arg_ids) -> SemIR::SpecificId {
  DeductionContext deduction(&context, loc_id, generic_id,
                             enclosing_specific_id,
                             /*diagnose=*/true);

  auto argument_count = arg_ids.size();
  // Prepare to perform deduction of the parameters against the explicit
  // arguments. When `self` is provided as the method-call receiver it is
  // prepended to the explicit argument list to match the leading `self`
  // parameter pattern.
  llvm::ArrayRef<SemIR::InstId> self_refs = {};
  if (self_id.has_value()) {
    self_refs = self_id;
    ++argument_count;
  }

  auto param_patterns_block =
      context.inst_blocks().GetOrEmpty(param_patterns_id);

  // If we are short on arguments, check if we can append default values for
  // deduction.
  llvm::SmallVector<SemIR::InstId> default_values;
  for (auto i = argument_count; i < param_patterns_block.size(); ++i) {
    auto default_value =
        ExtractParameterDefault(context, param_patterns_block[i]);
    if (!default_value.has_value()) {
      break;
    }
    default_values.push_back(
        context.constant_values().GetInstId(default_value));
  }

  deduction.AddAll(
      param_patterns_block,
      llvm::ArrayRef<SemIR::InstId>(
          llvm::to_vector<8>(llvm::concat<const SemIR::InstId>(
              llvm::concat<const SemIR::InstId>(self_refs, arg_ids),
              default_values))),
      /*want_value=*/false);

  if (!deduction.Deduce() || !deduction.CheckDeductionIsComplete()) {
    return SemIR::SpecificId::None;
  }

  return deduction.MakeSpecific();
}

auto DeduceImplArguments(Context& context, SemIR::LocId loc_id,
                         SemIR::ImplId impl_id, SemIR::ConstantId self_id,
                         SemIR::SpecificId constraint_specific_id)
    -> SemIR::SpecificId {
  const auto& impl = context.impls().Get(impl_id);
  DeductionContext deduction(&context, loc_id, impl.generic_id,
                             /*enclosing_specific_id=*/SemIR::SpecificId::None,
                             /*diagnose=*/false);

  // Prepare to perform deduction of the type and interface. Use the canonical
  // `self_id` to save a trip through the deduce loop, which will then need to
  // get the canonical instruction.
  deduction.Add(context.constant_values().GetConstantInstId(impl.self_id),
                context.constant_values().GetInstId(self_id),
                /*want_value=*/true);
  deduction.Add(impl.interface.specific_id, constraint_specific_id);

  // TODO: Deduce has side effects in the semir by generating `Converted`
  // instructions, and may also introduce intermediate states like
  // `FacetAccessType`. We should stop generating those when deducing for impl
  // lookup, but for now we discard them by pushing an InstBlock on the stack
  // and dropping it right after. We also need to avoid adding those dropped
  // instructions to any enclosing generic, so we push a fresh generic region.
  context.inst_block_stack().Push();
  context.generic_region_stack().Push({.generic_id = SemIR::GenericId::None});

  bool success = deduction.Deduce() && deduction.CheckDeductionIsComplete();

  context.generic_region_stack().Pop();
  context.inst_block_stack().PopAndDiscard();

  if (!success) {
    return SemIR::SpecificId::None;
  }
  return deduction.MakeSpecific();
}

}  // namespace Carbon::Check
