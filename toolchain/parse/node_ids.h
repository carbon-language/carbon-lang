// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_PARSE_NODE_IDS_H_
#define CARBON_TOOLCHAIN_PARSE_NODE_IDS_H_

#include <algorithm>
#include <array>
#include <type_traits>

#include "toolchain/base/index_base.h"
#include "toolchain/lex/token_index.h"
#include "toolchain/parse/node_category.h"
#include "toolchain/parse/node_kind.h"

namespace Carbon::Parse {

// Represents an invalid node id of any type
struct NoneNodeId {};

// A lightweight handle representing a node in the tree.
//
// Objects of this type are small and cheap to copy and store. They don't
// contain any of the information about the node, and serve as a handle that
// can be used with the underlying tree to query for detailed information.
struct NodeId : public IdBase<NodeId> {
  static constexpr llvm::StringLiteral Label = "node";

  // We give NodeId a bit in addition to TokenIndex in order to account for
  // virtual nodes, where a token may produce two nodes.
  static constexpr int32_t Bits = Lex::TokenIndex::Bits + 1;

  // The maximum ID, non-inclusive.
  static constexpr int Max = 1 << Bits;

  // A node ID with no value.
  static constexpr NoneNodeId None;

  constexpr explicit NodeId(int32_t index) : IdBase(index) {
    CARBON_DCHECK(index < Max, "Index out of range: {0}", index);
  }

  explicit(false) constexpr NodeId(NoneNodeId /*none*/) : IdBase(NoneIndex) {}
};

// For looking up the type associated with a given id type.
template <typename T>
struct NodeForId;

// `<KindName>Id` is a typed version of `NodeId` that references a node of kind
// `<KindName>`:
template <const NodeKind& K>
struct NodeIdForKind : public NodeId {
  // NOLINTNEXTLINE(readability-identifier-naming)
  static const NodeKind& Kind;

  // Provide a factory function for construction from `NodeId`. This doesn't
  // validate the type, so it's unsafe.
  static constexpr auto UnsafeMake(NodeId node_id) -> NodeIdForKind {
    return NodeIdForKind(node_id);
  }

  explicit(false) constexpr NodeIdForKind(NoneNodeId /*none*/)
      : NodeId(NoneIndex) {}

 private:
  // Private to prevent accidental explicit construction from an untyped
  // NodeId.
  explicit constexpr NodeIdForKind(NodeId node_id) : NodeId(node_id) {}
};
template <const NodeKind& K>
const NodeKind& NodeIdForKind<K>::Kind = K;

#define CARBON_PARSE_NODE_KIND(KindName) \
  using KindName##Id = NodeIdForKind<NodeKind::KindName>;
#include "toolchain/parse/node_kind.def"

// NodeId that matches any NodeKind whose `category()` overlaps with `Category`.
template <NodeCategory::RawEnumType Category>
struct NodeIdInCategory : public NodeId {
  // Provide a factory function for construction from `NodeId`. This doesn't
  // validate the type, so it's unsafe.
  static constexpr auto UnsafeMake(NodeId node_id) -> NodeIdInCategory {
    return NodeIdInCategory(node_id);
  }

  // Support conversion from `NodeIdForKind<Kind>` if Kind's category
  // overlaps with `Category`.
  template <const NodeKind& Kind>
  explicit(false) NodeIdInCategory(NodeIdForKind<Kind> node_id)
      : NodeId(node_id) {
    CARBON_CHECK(Kind.category().HasAnyOf(Category));
  }

  explicit(false) constexpr NodeIdInCategory(NoneNodeId /*none*/)
      : NodeId(NoneIndex) {}

 private:
  // Private to prevent accidental explicit construction from an untyped
  // NodeId.
  explicit constexpr NodeIdInCategory(NodeId node_id) : NodeId(node_id) {}
};

// Aliases for `NodeIdInCategory` to describe particular categories of nodes.
using AnyDeclId = NodeIdInCategory<NodeCategory::Decl>;
using AnyExprId = NodeIdInCategory<NodeCategory::Expr>;
using AnyImplAsId = NodeIdInCategory<NodeCategory::ImplAs>;
using AnyMemberAccessId =
    NodeIdInCategory<NodeCategory::MemberName | NodeCategory::MemberExpr |
                     NodeCategory::IntConst>;
using AnyModifierId = NodeIdInCategory<NodeCategory::Modifier>;
using AnyPatternId =
    NodeIdInCategory<NodeCategory::Pattern | NodeCategory::Expr>;
using AnyStatementId =
    NodeIdInCategory<NodeCategory::Statement | NodeCategory::Decl>;
using AnyRequireImplsId = NodeIdInCategory<NodeCategory::RequireImpls>;
using AnyRequirementId = NodeIdInCategory<NodeCategory::Requirement>;
using AnyObserveOperatorId = NodeIdInCategory<NodeCategory::ObserveOperator>;
using AnyObserveOperandId =
    NodeIdInCategory<NodeCategory::Expr | NodeCategory::ObserveOperator>;
using AnyNonExprNameId = NodeIdInCategory<NodeCategory::NonExprName>;
using AnyPackageNameId = NodeIdInCategory<NodeCategory::PackageName>;
using AnyReturnSpecifierId = NodeIdInCategory<NodeCategory::ReturnSpecifier>;

namespace Internal {
template <typename T>
concept IsNodeKind = std::same_as<std::remove_cvref_t<T>, NodeKind> ||
                     std::same_as<std::remove_cvref_t<T>, NodeKind::Definition>;

template <typename T>
concept IsTypedNode = requires {
  { T::Kind } -> IsNodeKind;
};

template <typename T>
inline constexpr bool IsNodeIdForKind = false;
template <const NodeKind& K>
inline constexpr bool IsNodeIdForKind<NodeIdForKind<K>> = true;

template <typename T>
inline constexpr bool IsNodeIdInCategory = false;
template <NodeCategory::RawEnumType Category>
inline constexpr bool IsNodeIdInCategory<NodeIdInCategory<Category>> = true;

// Specialized below, after `NodeIdOneOf` is defined.
template <typename T>
inline constexpr bool IsNodeIdOneOf = false;
}  // namespace Internal

// The node kinds that `T` can refer to, as a static array of
// `NodeKind::RawEnumType`. `T` can be a typed node, `NodeIdForKind`,
// `NodeIdInCategory`, or `NodeIdOneOf`.
//
// For a `NodeIdInCategory`, this depends on the typed node definitions, so it
// can only be used after typed_nodes.h is included.
template <typename T>
inline constexpr auto NodeIdKinds =
    std::array<NodeKind::RawEnumType, 1>{T::Kind};

namespace Internal {
// Returns whether the typed node for `IdT` has a category that overlaps with
// `Category`. `IdT` is a template parameter so that the `NodeForId` lookup is
// deferred until this is instantiated, which must be after the typed nodes are
// defined.
template <NodeCategory::RawEnumType Category, typename IdT>
constexpr auto IsInCategory() -> bool {
  constexpr bool HasTypedNode = requires { sizeof(NodeForId<IdT>); };
  static_assert(HasTypedNode,
                "The node kinds in a category are only available after "
                "including typed_nodes.h");
  // Avoid a second, less clear error after the `static_assert`.
  if constexpr (HasTypedNode) {
    return NodeForId<IdT>::TypedNode::Kind.category().HasAnyOf(Category);
  } else {
    return false;
  }
}

// Returns the node kinds whose category overlaps with `Category`.
template <NodeCategory::RawEnumType Category>
constexpr auto NodeKindsInCategory() {
  // Compute the size of the result array.
  constexpr int Count =
#define CARBON_PARSE_NODE_KIND(Name) IsInCategory<Category, Name##Id>() +
#include "toolchain/parse/node_kind.def"
      0;
  std::array<NodeKind::RawEnumType, Count> kinds = {};
  auto* out = kinds.data();
#define CARBON_PARSE_NODE_KIND(Name)        \
  if (IsInCategory<Category, Name##Id>()) { \
    *out++ = NodeKind::Name;                \
  }
#include "toolchain/parse/node_kind.def"
  return kinds;
}
}  // namespace Internal

template <NodeCategory::RawEnumType Category>
inline constexpr auto NodeIdKinds<NodeIdInCategory<Category>> =
    Internal::NodeKindsInCategory<Category>();

namespace Internal {
// Concatenates `NodeIdKinds` of each `T`.
template <typename... T>
constexpr auto ConcatNodeIdKinds() {
  std::array<NodeKind::RawEnumType, (NodeIdKinds<T>.size() + ...)> kinds = {};
  auto* out = kinds.data();
  ((out = std::copy(NodeIdKinds<T>.begin(), NodeIdKinds<T>.end(), out)), ...);
  return kinds;
}
}  // namespace Internal

// NodeId with kind that matches one of the `T::Kind`s. Each `T` may also be a
// `NodeIdInCategory` or another `NodeIdOneOf`, in which case all of its kinds
// are matched.
template <typename... T>
  requires(sizeof...(T) >= 2 &&
           ((Internal::IsTypedNode<T> || Internal::IsNodeIdInCategory<T> ||
             Internal::IsNodeIdOneOf<T>) &&
            ...))
struct NodeIdOneOf : public NodeId {
 private:
  // True if `kind` is one of `NodeIdKinds<NodeIdOneOf>`.
  static constexpr auto Contains(NodeKind::RawEnumType kind) -> bool {
    const auto& kinds = NodeIdKinds<NodeIdOneOf>;
    return std::find(kinds.begin(), kinds.end(), kind) != kinds.end();
  }

  // True if every kind `OtherT` can refer to is one of this type's kinds.
  template <typename OtherT>
  static constexpr bool IsSubset = std::all_of(
      NodeIdKinds<OtherT>.begin(), NodeIdKinds<OtherT>.end(), Contains);

  // Private to prevent accidental explicit construction from an untyped
  // NodeId.
  explicit constexpr NodeIdOneOf(NodeId node_id) : NodeId(node_id) {}

 public:
  // Provide a factory function for construction from `NodeId`. This doesn't
  // validate the type, so it's unsafe.
  static constexpr auto UnsafeMake(NodeId node_id) -> NodeIdOneOf {
    return NodeIdOneOf(node_id);
  }

  // Supports conversion from a `NodeIdForKind`, `NodeIdInCategory`, or
  // `NodeIdOneOf` that can only refer to kinds this can refer to.
  template <typename OtherT>
    requires((Internal::IsNodeIdForKind<OtherT> ||
              Internal::IsNodeIdInCategory<OtherT> ||
              Internal::IsNodeIdOneOf<OtherT>) &&
             IsSubset<OtherT>)
  explicit(false) NodeIdOneOf(OtherT node_id) : NodeId(node_id) {}

  explicit(false) constexpr NodeIdOneOf(NoneNodeId /*none*/)
      : NodeId(NoneIndex) {}
};

template <typename... T>
inline constexpr bool Internal::IsNodeIdOneOf<NodeIdOneOf<T...>> = true;

template <typename... T>
inline constexpr auto NodeIdKinds<NodeIdOneOf<T...>> =
    Internal::ConcatNodeIdKinds<T...>();

using AnyClassDeclId =
    NodeIdOneOf<ClassDeclId, ClassDefinitionStartId,
                // TODO: This may be wrong? But we have choice types produce a
                // class, so they are a form of class decls. This avoids
                // duplicating all of SemIR::ClassDecl.
                ChoiceDefinitionStartId>;
using AnyFunctionDeclId =
    NodeIdOneOf<FunctionDeclId, FunctionDefinitionStartId,
                FunctionTerseDefinitionStartId,
                BuiltinFunctionDefinitionStartId, LambdaDefinitionStartId,
                LambdaTerseDefinitionStartId>;
using AnyFunctionDefinitionStartId =
    NodeIdOneOf<FunctionDefinitionStartId, FunctionTerseDefinitionStartId>;
using AnyFunctionDefinitionId =
    NodeIdOneOf<FunctionDefinitionId, FunctionTerseDefinitionId,
                BuiltinFunctionDefinitionId>;
using AnyLambdaDefinitionStartId =
    NodeIdOneOf<LambdaDefinitionStartId, LambdaTerseDefinitionStartId>;
using AnyImplDeclId = NodeIdOneOf<ImplDeclId, ImplDefinitionStartId>;
using AnyInterfaceDeclId =
    NodeIdOneOf<InterfaceDeclId, InterfaceDefinitionStartId>;
using AnyNamedConstraintDeclId =
    NodeIdOneOf<NamedConstraintDeclId, NamedConstraintDefinitionStartId>;
using AnyNamespaceId =
    NodeIdOneOf<NamespaceId, ImportDeclId, LibraryDeclId, PackageDeclId>;
using AnyPackagingDeclId =
    NodeIdOneOf<ImportDeclId, LibraryDeclId, PackageDeclId>;
using AnyPointerDeferenceExprId =
    NodeIdOneOf<PrefixOperatorStarId, PointerMemberAccessExprId>;
using AnyRuntimeBindingPatternName =
    NodeIdOneOf<IdentifierNameNotBeforeSignatureId, SelfValueNameId,
                UnderscoreNameId>;
using AnyPrimitiveFormIdId =
    NodeIdOneOf<RefPrimitiveFormId, VarPrimitiveFormId, ValPrimitiveFormId>;
using AnyTerseFunctionDefinitionId =
    NodeIdOneOf<FunctionTerseDefinitionId, LambdaTerseDefinitionId>;

// NodeId with kind that is anything but T::Kind.
template <typename T>
struct NodeIdNot : public NodeId {
  constexpr explicit NodeIdNot(NodeId node_id) : NodeId(node_id) {}
  explicit(false) constexpr NodeIdNot(NoneNodeId /*none*/)
      : NodeId(NoneIndex) {}
};

// Note that the support for extracting these types using the `Tree::Extract*`
// functions is defined in `extract.cpp`.

// How much of a node's source a diagnostic location for it covers.
enum class LocExtent : int8_t {
  // Every token descending from the node.
  Subtree,
  // The node's own token alone.
  Token,
  // The last name among the node's direct children, which for a declaration
  // is the name it declares: a qualifier's name is a child of the qualifier.
  // A node with no name among its direct children, such as an `impl`, covers
  // its subtree.
  DeclaredName,
};

}  // namespace Carbon::Parse

#endif  // CARBON_TOOLCHAIN_PARSE_NODE_IDS_H_
