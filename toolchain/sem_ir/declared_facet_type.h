// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_SEM_IR_DECLARED_FACET_TYPE_H_
#define CARBON_TOOLCHAIN_SEM_IR_DECLARED_FACET_TYPE_H_

#include <variant>

#include "common/enum_mask_base.h"
#include "common/hashing.h"
#include "llvm/ADT/StringExtras.h"
#include "toolchain/base/canonical_value_store.h"
#include "toolchain/base/kind_switch.h"
#include "toolchain/sem_ir/ids.h"
#include "toolchain/sem_ir/specific_interface.h"
#include "toolchain/sem_ir/specific_named_constraint.h"

namespace Carbon::SemIR {

class File;

// A representation of a facet type that extends a single interface or
// named constraint.
using SingleExtendFacetType =
    std::variant<SpecificInterface, SpecificNamedConstraint>;

// The canonical description of a FacetType. Contains the interfaces, named
// constraints, and any constraints on types that are part of the facet type.
// All values within are canonical in order for comparison to be used for
// type equality.
//
// The structure keeps separate dependencies on interfaces and named
// constraints, even though named constraints ultimately just name interfaces,
// as it provides a canonical but otherwise unprocessed representation of the
// facet type.
//
// The flattening of the named constraints into interfaces is done by forming
// the IdentifiedFacetType for a specific Self type.
struct DeclaredFacetType : Printable<DeclaredFacetType> {
  // Returns a DeclaredFacetType that combines `lhs` and `rhs`. It is not
  // canonicalized, so that it can be further modified by the caller if desired.
  static auto Combine(const DeclaredFacetType& lhs,
                      const DeclaredFacetType& rhs) -> DeclaredFacetType;

  // Returns a DeclaredFacetType that only contains constraints that are
  // extended by the facet type. It is not canonicalized, so that it can be
  // further modified by the caller if desired.
  static auto ExtendedOnly(const DeclaredFacetType& declared_facet_type)
      -> DeclaredFacetType;

  struct ExtendsInterface {
    SpecificInterface specific_interface;
    friend auto operator==(const ExtendsInterface& lhs,
                           const ExtendsInterface& rhs) -> bool = default;
  };
  struct ImplsInterface {
    SpecificInterface specific_interface;
    friend auto operator==(const ImplsInterface& lhs, const ImplsInterface& rhs)
        -> bool = default;
  };
  struct ExtendsNamedConstraint {
    SpecificNamedConstraint specific_named_constraint;
    friend auto operator==(const ExtendsNamedConstraint& lhs,
                           const ExtendsNamedConstraint& rhs) -> bool = default;
  };
  struct ImplsNamedConstraint {
    SpecificNamedConstraint specific_named_constraint;
    friend auto operator==(const ImplsNamedConstraint& lhs,
                           const ImplsNamedConstraint& rhs) -> bool = default;
  };
  // Requirements on types other than the generic self.
  struct TypeImplsInterface {
    // A facet that is required to implement the interface. Must be a canonical
    // instruction to ensure comparison works correctly.
    InstId self_type;
    SpecificInterface specific_interface;
    friend auto operator==(const TypeImplsInterface& lhs,
                           const TypeImplsInterface& rhs) -> bool = default;
  };
  struct TypeImplsNamedConstraint {
    // A facet that is required to implement the constraint. Must be a canonical
    // instruction to ensure comparison works correctly.
    InstId self_type;
    SpecificNamedConstraint specific_named_constraint;
    friend auto operator==(const TypeImplsNamedConstraint& lhs,
                           const TypeImplsNamedConstraint& rhs)
        -> bool = default;
  };
  // Rewrite constraints of the form `.T = U`.
  //
  // The InstIds here must be canonical instructions (which come from the
  // instruction in a constant value) in order to ensure comparison works
  // correctly.
  struct Rewrite {
    InstId lhs_id;
    InstId rhs_id;
    friend auto operator==(const Rewrite& lhs, const Rewrite& rhs)
        -> bool = default;
  };

  using Constraint =
      std::variant<ExtendsInterface, ImplsInterface, ExtendsNamedConstraint,
                   ImplsNamedConstraint, TypeImplsInterface,
                   TypeImplsNamedConstraint, Rewrite>;

  // TODO: Canonicalize `A & B` the same as `B & A`. See issue #2409.
  llvm::SmallVector<Constraint> constraints;
  // TODO: Add same-type constraints.
  // TODO: Remove once all requirements are supported.
  bool other_requirements = false;

  // Deduplicates constraints. Call after building the value, and then don't
  // mutate this value afterwards.
  auto Canonicalize() -> void;

  auto Print(llvm::raw_ostream& out) const -> void;

  // In some cases, a facet type is expected to represent a single interface or
  // named constraint. For example, an interface declaration, or an associated
  // constant are associated with a facet type that will always be a single
  // interface with no other requirements. This returns the single interface or
  // named constraint that this facet type represents, or `std::nullopt` if it
  // has any other requirements.
  auto TryAsSingleExtend() const -> std::optional<SingleExtendFacetType>;

  // Returns whether the facet type only contains constraints that are extended
  // by the facet type. If true, `ExtendedOnly()` would be a no-op.
  auto IsExtendedOnly() const -> bool;

  // Returns a range of all the constraints of type `ConstraintT`.
  template <class ConstraintT>
  auto Only() const -> auto {
    auto filter = [](const DeclaredFacetType::Constraint& c) -> bool {
      return std::holds_alternative<ConstraintT>(c);
    };
    auto map =
        [](const DeclaredFacetType::Constraint& c) -> const ConstraintT& {
      return std::get<ConstraintT>(c);
    };
    return llvm::map_range(llvm::make_filter_range(constraints, filter), map);
  }

  friend auto operator==(const DeclaredFacetType& lhs,
                         const DeclaredFacetType& rhs) -> bool = default;
};

using DeclaredFacetTypeStore =
    CanonicalValueStore<DeclaredFacetTypeId, DeclaredFacetType, Tag<CheckIRId>>;

// See common/hashing.h.
inline auto CarbonHashValue(const DeclaredFacetType::Constraint& value)
    -> HashCode {
  Hasher hasher;
  hasher.HashRaw(value.index());
  CARBON_KIND_SWITCH(value) {
    case CARBON_KIND(DeclaredFacetType::ExtendsInterface i): {
      hasher.HashRaw(i.specific_interface);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::ImplsInterface i): {
      hasher.HashRaw(i.specific_interface);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::ExtendsNamedConstraint c): {
      hasher.HashRaw(c.specific_named_constraint);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::ImplsNamedConstraint c): {
      hasher.HashRaw(c.specific_named_constraint);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::TypeImplsInterface t): {
      hasher.HashRaw(t.self_type);
      hasher.HashRaw(t.specific_interface);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::TypeImplsNamedConstraint t): {
      hasher.HashRaw(t.self_type);
      hasher.HashRaw(t.specific_named_constraint);
      break;
    }
    case CARBON_KIND(DeclaredFacetType::Rewrite r): {
      hasher.HashRaw(r.lhs_id);
      hasher.HashRaw(r.rhs_id);
      break;
    }
  }
  return static_cast<HashCode>(hasher);
}

inline auto CarbonHashValue(const DeclaredFacetType& value) -> HashCode {
  Hasher hasher;
  hasher.HashArray(llvm::ArrayRef(value.constraints));
  hasher.HashRaw(value.other_requirements);
  return static_cast<HashCode>(hasher);
}

}  // namespace Carbon::SemIR

namespace Carbon {
extern template class CanonicalValueStore<SemIR::DeclaredFacetTypeId,
                                          SemIR::DeclaredFacetType,
                                          Tag<SemIR::CheckIRId>>;
extern template class ValueStore<SemIR::DeclaredFacetTypeId,
                                 SemIR::DeclaredFacetType,
                                 Tag<SemIR::CheckIRId>>;
}  // namespace Carbon

#endif  // CARBON_TOOLCHAIN_SEM_IR_DECLARED_FACET_TYPE_H_
