// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "toolchain/sem_ir/declared_facet_type.h"

#include "common/set.h"
#include "toolchain/base/canonical_value_store_impl.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/base/value_store_impl.h"
#include "toolchain/sem_ir/file.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/typed_insts.h"

namespace Carbon::SemIR {

template <typename VecT>
static auto CombineVectors(VecT& vec, const VecT& lhs, const VecT& rhs) {
  vec.reserve(lhs.size() + rhs.size());
  llvm::append_range(vec,
                     llvm::concat<const typename VecT::value_type>(lhs, rhs));
}

auto DeclaredFacetType::Combine(const DeclaredFacetType& lhs,
                                const DeclaredFacetType& rhs)
    -> DeclaredFacetType {
  DeclaredFacetType declared_facet_type;
  CombineVectors(declared_facet_type.constraints, lhs.constraints,
                 rhs.constraints);
  declared_facet_type.other_requirements =
      lhs.other_requirements || rhs.other_requirements;
  return declared_facet_type;
}

auto DeclaredFacetType::ExtendedOnly(
    const DeclaredFacetType& declared_facet_type) -> DeclaredFacetType {
  llvm::SmallVector<Constraint> extended;
  for (auto c : declared_facet_type.constraints) {
    CARBON_KIND_SWITCH(c) {
      case CARBON_KIND(ExtendsInterface i): {
        extended.push_back(i);
        break;
      }
      case CARBON_KIND(ExtendsNamedConstraint c): {
        extended.push_back(c);
        break;
      }
      default:
        break;
    }
  }
  return {.constraints = std::move(extended)};
}

auto DeclaredFacetType::TryAsSingleExtend() const
    -> std::optional<SingleExtendFacetType> {
  std::optional<SingleExtendFacetType> out;
  if (other_requirements) {
    return out;
  }
  for (auto c : constraints) {
    CARBON_KIND_SWITCH(c) {
      case CARBON_KIND(ExtendsInterface i): {
        if (out) {
          return std::nullopt;
        }
        out = i.specific_interface;
        break;
      }
      case CARBON_KIND(ExtendsNamedConstraint c): {
        if (out) {
          return std::nullopt;
        }
        out = c.specific_named_constraint;
        break;
      }
      default:
        out = {};
        return out;
    }
  }
  return out;
}

auto DeclaredFacetType::IsExtendedOnly() const -> bool {
  for (auto c : constraints) {
    if (!std::holds_alternative<ExtendsInterface>(c) &&
        !std::holds_alternative<ExtendsNamedConstraint>(c)) {
      return false;
    }
  }
  return !other_requirements;
}

auto DeclaredFacetType::Canonicalize() -> void {
  // TODO: Canonicalize `A & B` the same as `B & A`. See issue #2409.

  // Drop duplicate constraints.
  Set<Constraint> seen;
  size_t keep_size = 0;
  for (size_t i = 0; i < constraints.size(); ++i) {
    if (!seen.Insert(constraints[i]).is_inserted()) {
      // This is a duplicate constraint. We will overwrite it, so don't
      // include it in `keep_size`.
      continue;
    }
    if (keep_size < i) {
      // We're overwriting removed elements. Shift things down past the last
      // element we're keeping.
      constraints[keep_size] = constraints[i];
    }
    ++keep_size;
  }
  constraints.truncate(keep_size);
}

auto DeclaredFacetType::Print(llvm::raw_ostream& out) const -> void {
  out << "{";
  llvm::ListSeparator outer_sep;

  auto for_each = [&](auto&& constraints, llvm::StringRef label, auto func) {
    bool first = true;
    llvm::ListSeparator sep;
    for (auto c : constraints) {
      if (first) {
        out << outer_sep << label << ": [";
        first = false;
      }
      func(c, sep);
    }
    if (!first) {
      out << "]";
    }
  };

  for_each(Only<ExtendsInterface>(), "extends interface",
           [&](auto i, llvm::ListSeparator& sep) -> void {
             out << sep << i.specific_interface.interface_id;
             if (i.specific_interface.specific_id.has_value()) {
               out << "(" << i.specific_interface.specific_id << ")";
             }
           });
  for_each(Only<ImplsInterface>(), "self impls interface",
           [&](auto i, llvm::ListSeparator& sep) {
             out << sep << i.specific_interface.interface_id;
             if (i.specific_interface.specific_id.has_value()) {
               out << "(" << i.specific_interface.specific_id << ")";
             }
           });
  for_each(Only<ExtendsNamedConstraint>(), "extends named constraint",
           [&](auto c, llvm::ListSeparator& sep) {
             out << sep << c.specific_named_constraint.named_constraint_id;
             if (c.specific_named_constraint.specific_id.has_value()) {
               out << "(" << c.specific_named_constraint.specific_id << ")";
             }
           });
  for_each(Only<ImplsNamedConstraint>(), "self impls named constraint",
           [&](auto c, llvm::ListSeparator& sep) {
             out << sep << c.specific_named_constraint.named_constraint_id;
             if (c.specific_named_constraint.specific_id.has_value()) {
               out << "(" << c.specific_named_constraint.specific_id << ")";
             }
           });
  for_each(Only<TypeImplsInterface>(), "type impls interface",
           [&](auto t, llvm::ListSeparator& sep) {
             out << sep << t.self_type;
             out << " impls " << t.specific_interface.interface_id;
             if (t.specific_interface.specific_id.has_value()) {
               out << "(" << t.specific_interface.specific_id << ")";
             }
           });
  for_each(Only<TypeImplsNamedConstraint>(), "type impls named constraint",
           [&](auto t, llvm::ListSeparator& sep) {
             out << sep << t.self_type;
             out << " impls "
                 << t.specific_named_constraint.named_constraint_id;
             if (t.specific_named_constraint.specific_id.has_value()) {
               out << "(" << t.specific_named_constraint.specific_id << ")";
             }
           });
  for_each(Only<Rewrite>(), "rewrites", [&](auto r, llvm::ListSeparator& sep) {
    out << sep << r.lhs_id << ": " << r.rhs_id;
  });

  if (other_requirements) {
    out << outer_sep << "TODO requirements: true";
  }

  out << "}";
}

}  // namespace Carbon::SemIR

namespace Carbon {
template class CanonicalValueStore<SemIR::DeclaredFacetTypeId,
                                   SemIR::DeclaredFacetType,
                                   Tag<SemIR::CheckIRId>>;
template class ValueStore<SemIR::DeclaredFacetTypeId, SemIR::DeclaredFacetType,
                          Tag<SemIR::CheckIRId>>;
}  // namespace Carbon
