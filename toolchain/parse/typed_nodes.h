// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_TOOLCHAIN_PARSE_TYPED_NODES_H_
#define CARBON_TOOLCHAIN_PARSE_TYPED_NODES_H_

#include <optional>

#include "toolchain/lex/token_index.h"
#include "toolchain/parse/node_ids.h"
#include "toolchain/parse/node_kind.h"

namespace Carbon::Parse {

// Helpers for defining different kinds of parse nodes.
// ----------------------------------------------------

// A pair of a list item and its optional following comma.
template <typename Element, typename Comma>
struct ListItem {
  Element value;
  std::optional<Comma> comma;
};

// A list of items, parameterized by the kind of the elements and comma.
template <typename Element, typename Comma>
using CommaSeparatedList = llvm::SmallVector<ListItem<Element, Comma>>;

// This class provides a shorthand for defining parse node kinds for leaf nodes.
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category = NodeCategory::None>
struct LeafNode {
  static constexpr auto Kind =
      KindT.Define({.category = Category, .child_count = 0});

  TokenKind token;
};

// ----------------------------------------------------------------------------
// Each node kind (in node_kind.def) should have a corresponding type defined
// here which describes the expected child structure of that parse node.
//
// Each of these types should start with a `static constexpr Kind` member
// initialized by calling `Define` on the corresponding `NodeKind`, and passing
// in the `NodeCategory` of that kind. This will both associate the category
// with the node kind and create the necessary kind object for the typed node.
//
// This should be followed by field declarations that describe the child nodes,
// in order, that occur in the parse tree. The `Extract...` functions on the
// parse tree use struct reflection on these fields to guide the extraction of
// the child nodes from the tree into an object of this type with these fields
// for convenient access.
//
// The types of these fields are special and describe the specific child node
// structure of the parse node. Many of these types are defined in `node_ids.h`.
//
// Valid primitive types here are:
// - `NodeId` to match any single child node
// - `FooId` to require that child to have kind `NodeKind::Foo`
// - `AnyCatId` to require that child to have a kind in category `Cat`
// - `NodeIdOneOf<A, B>` to require the child to have kind `NodeKind::A` or
// `NodeKind::B`
// - `NodeIdNot<A>` to match any single child whose kind is not `NodeKind::A`
//
// There a few, restricted composite field types allowed that compose types in
// various ways, where all of the `T`s and `U`s below are themselves valid field
// types:
// - `llvm::SmallVector<T>` to match any number of children matching `T`
// - `std::optional<T>` to match 0 or 1 children matching `T`
// - `std::tuple<T...>` to match children matching `T...`
// - Any provided `Aggregate` type that is a simple aggregate type such as
// `struct Aggregate { T x; U y; }`,
//   to match children with types `T` and `U`.
//
// In addition to the fields describing the child nodes, each parse node should
// also have exactly one field that describes the token corresponding to the
// parse node itself. This field should have the name `token`. The type of the
// field should be `Lex::*TokenIndex`, describing the kind of the token, such as
// `Lex::SemiTokenIndex` for a `;` token. If the parse node can correspond to
// any kind of token, `Lex::TokenIndex` can be used instead, but should only be
// used when the node kind is either not used in a finished tree, such as
// `Placeholder`, or is always invalid, such as `InvalidParse`. The location of
// the field relative to the child nodes indicates the location within the
// corresponding grammar production where the token appears.
// ----------------------------------------------------------------------------

// Error nodes
// -----------

// An invalid parse. Used to balance the parse tree. This type is here only to
// ensure we have a type for each parse node kind. This node kind always has an
// error, so can never be extracted.
using InvalidParse = LeafNode<NodeKind::InvalidParse, Lex::TokenIndex,
                              NodeCategory::Decl | NodeCategory::Expr>;

// An invalid subtree. Always has an error so can never be extracted.
using InvalidParseStart =
    LeafNode<NodeKind::InvalidParseStart, Lex::TokenIndex>;
struct InvalidParseSubtree {
  static constexpr auto Kind = NodeKind::InvalidParseSubtree.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = InvalidParseStart::Kind});

  InvalidParseStartId start;
  llvm::SmallVector<NodeIdNot<InvalidParseStart>> extra;
  Lex::TokenIndex token;
};

// A placeholder node to be replaced; it will never exist in a valid parse tree.
// Its token kind is not enforced even when valid.
using Placeholder = LeafNode<NodeKind::Placeholder, Lex::TokenIndex>;

// File nodes
// ----------

// The start of the file.
using FileStart = LeafNode<NodeKind::FileStart, Lex::FileStartTokenIndex>;

// The end of the file.
using FileEnd = LeafNode<NodeKind::FileEnd, Lex::FileEndTokenIndex>;

// General-purpose nodes
// ---------------------

// An empty declaration, such as `;`.
using EmptyDecl =
    LeafNode<NodeKind::EmptyDecl, Lex::SemiTokenIndex, NodeCategory::Decl>;

// A name that may be immediately followed by a signature (i.e. parameter lists
// and/or a return specifier). There may be false positives, because we make
// this determination based on the context and a single token of lookahead.
using IdentifierNameMaybeBeforeSignature =
    LeafNode<NodeKind::IdentifierNameMaybeBeforeSignature,
             Lex::IdentifierTokenIndex,
             NodeCategory::MemberName | NodeCategory::NonExprName>;

// A name that is known not to be immediately followed by a signature (i.e.
// parameter lists and/or a return specifier).
using IdentifierNameNotBeforeSignature =
    LeafNode<NodeKind::IdentifierNameNotBeforeSignature,
             Lex::IdentifierTokenIndex,
             NodeCategory::MemberName | NodeCategory::NonExprName>;

// A name in an expression context.
using IdentifierNameExpr =
    LeafNode<NodeKind::IdentifierNameExpr, Lex::IdentifierTokenIndex,
             NodeCategory::Expr>;

// The `self` value and `Self` type identifier keywords. Typically of the form
// `self: Self`.
using SelfValueName =
    LeafNode<NodeKind::SelfValueName, Lex::SelfValueIdentifierTokenIndex>;
using SelfValueNameExpr =
    LeafNode<NodeKind::SelfValueNameExpr, Lex::SelfValueIdentifierTokenIndex,
             NodeCategory::Expr>;
using SelfTypeNameExpr =
    LeafNode<NodeKind::SelfTypeNameExpr, Lex::SelfTypeIdentifierTokenIndex,
             NodeCategory::Expr>;

// The `base` value keyword, introduced by `base: B`. Typically referenced in
// an expression, as in `x.base` or `{.base = ...}`, but can also be used as a
// declared name, as in `{.base: partial B}`.
using BaseName =
    LeafNode<NodeKind::BaseName, Lex::BaseTokenIndex, NodeCategory::MemberName>;

// The `_` token, when used in the name position of a binding pattern.
using UnderscoreName =
    LeafNode<NodeKind::UnderscoreName, Lex::UnderscoreTokenIndex,
             NodeCategory::NonExprName>;

// The `_` token, when used as the field in a struct pattern.
using PatternListUnderscoreField =
    LeafNode<NodeKind::PatternListUnderscoreField, Lex::UnderscoreTokenIndex>;

// A name qualifier with parameters, such as `A(T: type).` or
// `A[T: type](N: T).`.
struct IdentifierNameQualifierWithParams {
  static constexpr auto Kind =
      NodeKind::IdentifierNameQualifierWithParams.Define(
          {.bracketed_by = IdentifierNameMaybeBeforeSignature::Kind});

  IdentifierNameMaybeBeforeSignatureId name;
  std::optional<ImplicitParamListId> implicit_params;
  std::optional<ExplicitParamListId> params;
  Lex::PeriodTokenIndex token;
};

// A name qualifier without parameters, such as `A.`.
struct IdentifierNameQualifierWithoutParams {
  static constexpr auto Kind =
      NodeKind::IdentifierNameQualifierWithoutParams.Define(
          {.bracketed_by = IdentifierNameNotBeforeSignature::Kind});

  IdentifierNameNotBeforeSignatureId name;
  Lex::PeriodTokenIndex token;
};

// A complete name in a declaration: `A.C(T: type).F(n: i32)`.
// Note that this includes the parameters of the entity itself.
struct DeclName {
  llvm::SmallVector<NodeIdOneOf<IdentifierNameQualifierWithParams,
                                IdentifierNameQualifierWithoutParams>>
      qualifiers;
  AnyNonExprNameId name;
  std::optional<ImplicitParamListId> implicit_params;
  std::optional<ExplicitParamListId> params;
};

// Library, package, import, export
// --------------------------------

// Various keywords in an expression.
using CoreNameExpr =
    LeafNode<NodeKind::CoreNameExpr, Lex::CoreTokenIndex, NodeCategory::Expr>;
using CppNameExpr =
    LeafNode<NodeKind::CppNameExpr, Lex::CppTokenIndex, NodeCategory::Expr>;
using PackageExpr =
    LeafNode<NodeKind::PackageExpr, Lex::PackageTokenIndex, NodeCategory::Expr>;

// The name of a package or library for `package`, `import`, and `library`.
using IdentifierPackageName =
    LeafNode<NodeKind::IdentifierPackageName, Lex::IdentifierTokenIndex,
             NodeCategory::PackageName>;
using CorePackageName = LeafNode<NodeKind::CorePackageName, Lex::CoreTokenIndex,
                                 NodeCategory::PackageName>;
using CppPackageName = LeafNode<NodeKind::CppPackageName, Lex::CppTokenIndex,
                                NodeCategory::PackageName>;
using LibraryName =
    LeafNode<NodeKind::LibraryName, Lex::StringLiteralTokenIndex>;
using DefaultLibrary =
    LeafNode<NodeKind::DefaultLibrary, Lex::DefaultTokenIndex>;

using PackageIntroducer =
    LeafNode<NodeKind::PackageIntroducer, Lex::PackageTokenIndex>;

// `library` in `package` or `import`.
struct LibrarySpecifier {
  static constexpr auto Kind =
      NodeKind::LibrarySpecifier.Define({.child_count = 1});

  Lex::LibraryTokenIndex token;
  NodeIdOneOf<LibraryName, DefaultLibrary> name;
};

using InlineImportBody =
    LeafNode<NodeKind::InlineImportBody, Lex::StringLiteralTokenIndex>;

// `inline` in `import`.
struct InlineImportSpecifier {
  static constexpr auto Kind =
      NodeKind::InlineImportSpecifier.Define({.child_count = 1});

  Lex::InlineTokenIndex token;
  InlineImportBodyId body;
};

using InlineIntroducer =
    LeafNode<NodeKind::InlineIntroducer, Lex::InlineTokenIndex>;
struct InlineCppDecl {
  static constexpr auto Kind = NodeKind::InlineCppDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = InlineIntroducer::Kind});

  InlineIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  CppNameExprId cpp_name;
  InlineImportBodyId body;
  Lex::SemiTokenIndex token;
};

// First line of the file, such as:
//   `impl package MyPackage library "MyLibrary";`
struct PackageDecl {
  static constexpr auto Kind =
      NodeKind::PackageDecl.Define({.category = NodeCategory::Decl,
                                    .bracketed_by = PackageIntroducer::Kind});

  PackageIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AnyPackageNameId name;
  std::optional<LibrarySpecifierId> library;
  Lex::SemiTokenIndex token;
};

// `import [TheirPackage] [library "TheirLibrary" | inline "code"];`
using ImportIntroducer =
    LeafNode<NodeKind::ImportIntroducer, Lex::ImportTokenIndex>;
struct ImportDecl {
  static constexpr auto Kind = NodeKind::ImportDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = ImportIntroducer::Kind});

  ImportIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  std::optional<AnyPackageNameId> name;
  std::optional<LibrarySpecifierId> library;
  std::optional<InlineImportSpecifierId> inline_specifier;
  Lex::SemiTokenIndex token;
};

// `library` as declaration.
using LibraryIntroducer =
    LeafNode<NodeKind::LibraryIntroducer, Lex::LibraryTokenIndex>;
struct LibraryDecl {
  static constexpr auto Kind =
      NodeKind::LibraryDecl.Define({.category = NodeCategory::Decl,
                                    .bracketed_by = LibraryIntroducer::Kind});

  LibraryIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  NodeIdOneOf<LibraryName, DefaultLibrary> library_name;
  Lex::SemiTokenIndex token;
};

// `export` as a declaration.
using ExportIntroducer =
    LeafNode<NodeKind::ExportIntroducer, Lex::ExportTokenIndex>;
struct ExportDecl {
  static constexpr auto Kind = NodeKind::ExportDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = ExportIntroducer::Kind});

  ExportIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  Lex::SemiTokenIndex token;
};

// MatchFirst nodes
// ---------------

using MatchFirstIntroducer =
    LeafNode<NodeKind::MatchFirstIntroducer, Lex::MatchFirstTokenIndex>;

struct MatchFirstDefinitionStart {
  static constexpr auto Kind = NodeKind::MatchFirstDefinitionStart.Define(
      {.bracketed_by = MatchFirstIntroducer::Kind});
  MatchFirstIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  Lex::OpenCurlyBraceTokenIndex token;
};

// A match_first block: `match_first { ... }`.
struct MatchFirst {
  static constexpr auto Kind = NodeKind::MatchFirst.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = MatchFirstDefinitionStart::Kind});

  MatchFirstDefinitionStartId start;
  llvm::SmallVector<AnyDeclId> members;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Namespace nodes
// ---------------

using NamespaceStart =
    LeafNode<NodeKind::NamespaceStart, Lex::NamespaceTokenIndex>;

// A namespace: `namespace N;`.
struct Namespace {
  static constexpr auto Kind = NodeKind::Namespace.Define(
      {.category = NodeCategory::Decl, .bracketed_by = NamespaceStart::Kind});

  NamespaceStartId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  Lex::SemiTokenIndex token;
};

// Pattern nodes
// -------------

// An unused pattern: `unused pattern`.
struct UnusedPattern {
  static constexpr auto Kind = NodeKind::UnusedPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 1});

  Lex::UnusedTokenIndex token;
  AnyPatternId inner;
};

using DefaultValueUnspecified =
    LeafNode<NodeKind::DefaultValueUnspecified, Lex::UnderscoreTokenIndex,
             NodeCategory::Expr>;

struct DefaultValueExprStart {
  static constexpr auto Kind =
      NodeKind::DefaultValueExprStart.Define({.child_count = 0});
  // This is a virtual token. The `=` token is owned by the
  // DefaultValuePattern node.
  Lex::EqualTokenIndex token;
};

// A pattern with a default value specified: `pattern = expr`.
struct DefaultValuePattern {
  static constexpr auto Kind = NodeKind::DefaultValuePattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 3});

  AnyPatternId pattern;
  Lex::EqualTokenIndex token;
  DefaultValueExprStartId start;
  AnyExprId default_value_expr;
};

// A ref binding name: `ref name`.
struct RefBindingName {
  static constexpr auto Kind =
      NodeKind::RefBindingName.Define({.child_count = 1});

  Lex::RefTokenIndex token;
  AnyRuntimeBindingPatternName name;
};

// An explicit `runtime` keyword on a runtime binding: `runtime name`. The
// keyword is preserved so its token is accounted for and the check phase can
// see that the binding's phase was written explicitly. It is only meaningful
// where it overrides a generic contextual default; where it is redundant or
// invalid it is diagnosed (by the parser or by the check phase), but the
// binding remains well-formed.
struct RuntimeBindingName {
  static constexpr auto Kind =
      NodeKind::RuntimeBindingName.Define({.child_count = 1});

  Lex::RuntimeTokenIndex token;
  AnyRuntimeBindingPatternName name;
};

struct BindingPatternTypeStart {
  static constexpr auto Kind =
      NodeKind::BindingPatternTypeStart.Define({.child_count = 0});
  // This is a virtual token. The `:` or `:?` token is owned by the enclosing
  // BindingPattern node.
  Lex::TokenIndex token;
};

// A binding pattern, such as `name: Type`, that isn't inside a `var` pattern.
struct LetBindingPattern {
  static constexpr auto Kind = NodeKind::LetBindingPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 3});

  // TODO: is there some way to reuse AnyRuntimeBindingPatternName here?
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfValueName, UnderscoreName,
              RefBindingName, RuntimeBindingName>
      name;
  BindingPatternTypeStartId introducer;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

// A `self` binding whose type is omitted, such as `fn F(self)` or
// `fn F(ref self)`. The type is implicitly `Self`; checking treats this exactly
// like a `self: Self` binding. There is no type node, so the whole binding
// sits on the one `self` token.
struct SelfBindingPattern {
  static constexpr auto Kind = NodeKind::SelfBindingPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 1});

  Lex::SelfValueIdentifierTokenIndex token;
  NodeIdOneOf<SelfValueName, RefBindingName> name;
};

// A binding pattern, such as `name: Type`, that is inside a `var` pattern.
struct VarBindingPattern {
  static constexpr auto Kind = NodeKind::VarBindingPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 3});

  // TODO: is there some way to reuse AnyRuntimeBindingPatternName here?
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfValueName, UnderscoreName,
              RuntimeBindingName>
      name;
  BindingPatternTypeStartId introducer;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

// A form binding pattern, such as `name:? Form`.
struct FormBindingPattern {
  static constexpr auto Kind = NodeKind::FormBindingPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 3});

  AnyRuntimeBindingPatternName name;
  BindingPatternTypeStartId introducer;
  Lex::ColonQuestionTokenIndex token;
  AnyExprId type;
};

// A template binding name: `template T`.
struct TemplateBindingName {
  static constexpr auto Kind =
      NodeKind::TemplateBindingName.Define({.child_count = 1});

  Lex::TemplateTokenIndex token;
  AnyRuntimeBindingPatternName name;
};

struct CompileTimeBindingPatternTypeStart {
  static constexpr auto Kind =
      NodeKind::CompileTimeBindingPatternTypeStart.Define({.child_count = 0});
  // This is a virtual token. The `:` token is owned by the
  // CompileTimeBindingPattern node.
  Lex::ColonTokenIndex token;
};

// `name: Type` in a context where the binding is a checked or template generic
// (for example, a deduced `[]` parameter, a parameter of a compile-time entity,
// or an explicit parameter marked `generic`/`template`).
struct CompileTimeBindingPattern {
  static constexpr auto Kind = NodeKind::CompileTimeBindingPattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 3});

  // TODO: is there some way to reuse AnyRuntimeBindingPatternName here?
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfValueName, UnderscoreName,
              TemplateBindingName>
      name;
  CompileTimeBindingPatternTypeStartId introducer;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

using TuplePatternStart =
    LeafNode<NodeKind::TuplePatternStart, Lex::OpenParenTokenIndex>;
using PatternListComma =
    LeafNode<NodeKind::PatternListComma, Lex::CommaTokenIndex>;

// A parenthesized pattern that isn't an explicit parameter list.
struct ParenPattern {
  static constexpr auto Kind =
      NodeKind::ParenPattern.Define({.category = NodeCategory::Pattern,
                                     .bracketed_by = TuplePatternStart::Kind,
                                     .child_count = 2});

  TuplePatternStartId left_paren;
  AnyPatternId inner;
  Lex::CloseParenTokenIndex token;
};

// A tuple pattern that isn't an explicit parameter list: `(a: i32, b: i32)`.
struct TuplePattern {
  static constexpr auto Kind =
      NodeKind::TuplePattern.Define({.category = NodeCategory::Pattern,
                                     .bracketed_by = TuplePatternStart::Kind});

  TuplePatternStartId left_paren;
  CommaSeparatedList<AnyPatternId, PatternListCommaId> params;
  Lex::CloseParenTokenIndex token;
};

using ExplicitParamListStart =
    LeafNode<NodeKind::ExplicitParamListStart, Lex::OpenParenTokenIndex>;

// An explicit parameter list: `(a: i32, b: i32)`.
struct ExplicitParamList {
  static constexpr auto Kind = NodeKind::ExplicitParamList.Define(
      {.bracketed_by = ExplicitParamListStart::Kind});

  ExplicitParamListStartId left_paren;
  CommaSeparatedList<AnyPatternId, PatternListCommaId> params;
  Lex::CloseParenTokenIndex token;
};

using ImplicitParamListStart = LeafNode<NodeKind::ImplicitParamListStart,
                                        Lex::OpenSquareBracketTokenIndex>;

// An implicit parameter list: `[T: type]`.
struct ImplicitParamList {
  static constexpr auto Kind = NodeKind::ImplicitParamList.Define(
      {.bracketed_by = ImplicitParamListStart::Kind});

  ImplicitParamListStartId left_square;
  CommaSeparatedList<AnyPatternId, PatternListCommaId> params;
  Lex::CloseSquareBracketTokenIndex token;
};

// Function nodes
// --------------

using FunctionIntroducer =
    LeafNode<NodeKind::FunctionIntroducer, Lex::FnTokenIndex>;

// A return type: `-> i32`.
struct ReturnType {
  static constexpr auto Kind = NodeKind::ReturnType.Define(
      {.category = NodeCategory::ReturnSpecifier, .child_count = 1});

  Lex::MinusGreaterTokenIndex token;
  AnyExprId type;
};

// A return form: `->? form(var i32)`
struct ReturnForm {
  static constexpr auto Kind = NodeKind::ReturnForm.Define(
      {.category = NodeCategory::ReturnSpecifier, .child_count = 1});

  Lex::MinusGreaterQuestionTokenIndex token;
  AnyExprId type;
};

// A function signature: `fn F() -> i32`.
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category>
struct FunctionSignature {
  static constexpr auto Kind = KindT.Define(
      {.category = Category, .bracketed_by = FunctionIntroducer::Kind});

  FunctionIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  std::optional<AnyReturnSpecifierId> return_type;
  TokenKind token;
};

using FunctionDecl = FunctionSignature<NodeKind::FunctionDecl,
                                       Lex::SemiTokenIndex, NodeCategory::Decl>;
using FunctionDefinitionStart =
    FunctionSignature<NodeKind::FunctionDefinitionStart,
                      Lex::OpenCurlyBraceTokenIndex, NodeCategory::None>;

// A function definition: `fn F() -> i32 { ... }`.
struct FunctionDefinition {
  static constexpr auto Kind = NodeKind::FunctionDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = FunctionDefinitionStart::Kind});

  FunctionDefinitionStartId signature;
  llvm::SmallVector<AnyStatementId> body;
  Lex::CloseCurlyBraceTokenIndex token;
};

using FunctionTerseDefinitionStart =
    FunctionSignature<NodeKind::FunctionTerseDefinitionStart,
                      Lex::EqualGreaterTokenIndex, NodeCategory::None>;

// A terse function definition: `fn F() => expr;`.
struct FunctionTerseDefinition {
  static constexpr auto Kind = NodeKind::FunctionTerseDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = FunctionTerseDefinitionStart::Kind,
       .child_count = 2});

  FunctionTerseDefinitionStartId signature;
  AnyExprId body;
  Lex::SemiTokenIndex token;
};

using BuiltinFunctionDefinitionStart =
    FunctionSignature<NodeKind::BuiltinFunctionDefinitionStart,
                      Lex::EqualTokenIndex, NodeCategory::None>;
using BuiltinName =
    LeafNode<NodeKind::BuiltinName, Lex::StringLiteralTokenIndex>;

// A builtin function definition: `fn F() -> i32 = "builtin name";`
struct BuiltinFunctionDefinition {
  static constexpr auto Kind = NodeKind::BuiltinFunctionDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = BuiltinFunctionDefinitionStart::Kind});

  BuiltinFunctionDefinitionStartId signature;
  BuiltinNameId builtin_name;
  Lex::SemiTokenIndex token;
};

// `alias` nodes
// -------------

using AliasIntroducer =
    LeafNode<NodeKind::AliasIntroducer, Lex::AliasTokenIndex>;
using AliasInitializer =
    LeafNode<NodeKind::AliasInitializer, Lex::EqualTokenIndex>;

// An `alias` declaration: `alias a = b;`.
struct Alias {
  static constexpr auto Kind = NodeKind::Alias.Define(
      {.category = NodeCategory::Decl, .bracketed_by = AliasIntroducer::Kind});

  AliasIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  AliasInitializerId equals;
  AnyExprId initializer;
  Lex::SemiTokenIndex token;
};

// `let` nodes
// -----------

using LetIntroducer = LeafNode<NodeKind::LetIntroducer, Lex::LetTokenIndex>;
using LetInitializer = LeafNode<NodeKind::LetInitializer, Lex::EqualTokenIndex>;

// A `let` declaration: `let a: i32 = 5;`.
struct LetDecl {
  static constexpr auto Kind = NodeKind::LetDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = LetIntroducer::Kind});

  LetIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AnyPatternId pattern;

  struct Initializer {
    LetInitializerId equals;
    AnyExprId initializer;
  };
  std::optional<Initializer> initializer;
  Lex::SemiTokenIndex token;
};

// Associated constant nodes
//
// TODO: remove these nodes and parse associated constants as regular
// `let`s instead. This will make associated constant parsing mirror how
// class vars are handled; see
// https://github.com/carbon-language/carbon-lang/pull/7188.
using AssociatedConstantIntroducer =
    LeafNode<NodeKind::AssociatedConstantIntroducer, Lex::LetTokenIndex>;
using AssociatedConstantInitializer =
    LeafNode<NodeKind::AssociatedConstantInitializer, Lex::EqualTokenIndex>;

struct AssociatedConstantNameAndType {
  static constexpr auto Kind = NodeKind::AssociatedConstantNameAndType.Define(
      {.category = NodeCategory::Pattern, .child_count = 2});

  AnyRuntimeBindingPatternName name;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

// An associated constant declaration: `let a: i32;`.
struct AssociatedConstantDecl {
  static constexpr auto Kind = NodeKind::AssociatedConstantDecl.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = AssociatedConstantIntroducer::Kind});

  AssociatedConstantIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AssociatedConstantNameAndTypeId pattern;

  struct Initializer {
    AssociatedConstantInitializerId equals;
    AnyExprId initializer;
  };
  std::optional<Initializer> initializer;
  Lex::SemiTokenIndex token;
};

// `var` nodes
// -----------

using VariableIntroducer =
    LeafNode<NodeKind::VariableIntroducer, Lex::VarTokenIndex>;
using ReturnedModifier =
    LeafNode<NodeKind::ReturnedModifier, Lex::ReturnedTokenIndex,
             NodeCategory::Modifier>;
using VariableInitializer =
    LeafNode<NodeKind::VariableInitializer, Lex::EqualTokenIndex>;

// A `var` declaration: `var a: i32;` or `var a: i32 = 5;`.
struct VariableDecl {
  static constexpr auto Kind =
      NodeKind::VariableDecl.Define({.category = NodeCategory::Decl,
                                     .bracketed_by = VariableIntroducer::Kind});

  VariableIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  std::optional<ReturnedModifierId> returned;
  VariablePatternId pattern;

  struct Initializer {
    VariableInitializerId equals;
    AnyExprId value;
  };
  std::optional<Initializer> initializer;
  Lex::SemiTokenIndex token;
};

// A `var` pattern.
struct VariablePattern {
  static constexpr auto Kind = NodeKind::VariablePattern.Define(
      {.category = NodeCategory::Pattern, .child_count = 1});

  Lex::VarTokenIndex token;
  AnyPatternId inner;
};

// Statement nodes
// ---------------

using CodeBlockStart =
    LeafNode<NodeKind::CodeBlockStart, Lex::OpenCurlyBraceTokenIndex>;

// A code block: `{ statement; statement; ... }`.
struct CodeBlock {
  static constexpr auto Kind =
      NodeKind::CodeBlock.Define({.bracketed_by = CodeBlockStart::Kind});

  CodeBlockStartId left_brace;
  llvm::SmallVector<AnyStatementId> statements;
  Lex::CloseCurlyBraceTokenIndex token;
};

using LambdaIntroducer =
    LeafNode<NodeKind::LambdaIntroducer, Lex::FnTokenIndex>;

template <const NodeKind& KindT, typename TokenKind>
struct LambdaSignature {
  static constexpr auto Kind =
      KindT.Define({.bracketed_by = LambdaIntroducer::Kind});

  LambdaIntroducerId introducer;
  std::optional<ImplicitParamListId> implicit_params;
  std::optional<ExplicitParamListId> explicit_params;
  std::optional<AnyReturnSpecifierId> return_type;
  TokenKind token;
};

using LambdaDefinitionStart = LambdaSignature<NodeKind::LambdaDefinitionStart,
                                              Lex::OpenCurlyBraceTokenIndex>;

struct Lambda {
  static constexpr auto Kind =
      NodeKind::Lambda.Define({.category = NodeCategory::Expr,
                               .bracketed_by = LambdaDefinitionStart::Kind});

  LambdaDefinitionStartId signature;
  llvm::SmallVector<AnyStatementId> body;
  Lex::CloseCurlyBraceTokenIndex token;
};

using LambdaTerseDefinitionStart =
    LambdaSignature<NodeKind::LambdaTerseDefinitionStart,
                    Lex::EqualGreaterTokenIndex>;

struct LambdaTerseDefinition {
  static constexpr auto Kind = NodeKind::LambdaTerseDefinition.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = LambdaTerseDefinitionStart::Kind,
       .child_count = 2});

  LambdaTerseDefinitionStartId signature;
  AnyExprId body;
  Lex::FnTokenIndex token;
};

// An expression statement: `F(x);`.
struct ExprStatement {
  static constexpr auto Kind = NodeKind::ExprStatement.Define(
      {.category = NodeCategory::Statement, .child_count = 1});

  AnyExprId expr;
  Lex::SemiTokenIndex token;
};

using BreakStatementStart =
    LeafNode<NodeKind::BreakStatementStart, Lex::BreakTokenIndex>;

// A break statement: `break;`.
struct BreakStatement {
  static constexpr auto Kind = NodeKind::BreakStatement.Define(
      {.category = NodeCategory::Statement,
       .bracketed_by = BreakStatementStart::Kind,
       .child_count = 1});

  BreakStatementStartId introducer;
  Lex::SemiTokenIndex token;
};

using ContinueStatementStart =
    LeafNode<NodeKind::ContinueStatementStart, Lex::ContinueTokenIndex>;

// A continue statement: `continue;`.
struct ContinueStatement {
  static constexpr auto Kind = NodeKind::ContinueStatement.Define(
      {.category = NodeCategory::Statement,
       .bracketed_by = ContinueStatementStart::Kind,
       .child_count = 1});

  ContinueStatementStartId introducer;
  Lex::SemiTokenIndex token;
};

using ReturnStatementStart =
    LeafNode<NodeKind::ReturnStatementStart, Lex::ReturnTokenIndex>;
using ReturnVarModifier = LeafNode<NodeKind::ReturnVarModifier,
                                   Lex::VarTokenIndex, NodeCategory::Modifier>;

// A return statement: `return;` or `return expr;` or `return var;`.
struct ReturnStatement {
  static constexpr auto Kind = NodeKind::ReturnStatement.Define(
      {.category = NodeCategory::Statement,
       .bracketed_by = ReturnStatementStart::Kind});

  ReturnStatementStartId introducer;
  // TODO: This should be optional<OneOf<AnyExprId, ReturnVarModifierId>>,
  // but we don't have support for OneOf between a node kind and a category.
  std::optional<AnyExprId> expr;
  std::optional<ReturnVarModifierId> var;
  Lex::SemiTokenIndex token;
};

using ForHeaderStart =
    LeafNode<NodeKind::ForHeaderStart, Lex::OpenParenTokenIndex>;

// The `... in` portion of a `for` statement.
struct ForIn {
  static constexpr auto Kind = NodeKind::ForIn.Define({.child_count = 1});

  AnyPatternId pattern;
  Lex::InTokenIndex token;
};

// The `(... in ...)` portion of a `for` statement.
struct ForHeader {
  static constexpr auto Kind =
      NodeKind::ForHeader.Define({.bracketed_by = ForHeaderStart::Kind});

  ForHeaderStartId introducer;
  ForInId var;
  AnyExprId range;
  Lex::CloseParenTokenIndex token;
};

// A complete `for (...) { ... }` statement.
struct ForStatement {
  static constexpr auto Kind =
      NodeKind::ForStatement.Define({.category = NodeCategory::Statement,
                                     .bracketed_by = ForHeader::Kind,
                                     .child_count = 2});

  Lex::ForTokenIndex token;
  ForHeaderId header;
  CodeBlockId body;
};

using IfConditionStart =
    LeafNode<NodeKind::IfConditionStart, Lex::OpenParenTokenIndex>;

// The condition portion of an `if` statement: `(expr)`.
struct IfCondition {
  static constexpr auto Kind = NodeKind::IfCondition.Define(
      {.bracketed_by = IfConditionStart::Kind, .child_count = 2});

  IfConditionStartId left_paren;
  AnyExprId condition;
  Lex::CloseParenTokenIndex token;
};

using IfStatementElse =
    LeafNode<NodeKind::IfStatementElse, Lex::ElseTokenIndex>;

// An `if` statement: `if (expr) { ... } else { ... }`.
struct IfStatement {
  static constexpr auto Kind = NodeKind::IfStatement.Define(
      {.category = NodeCategory::Statement, .bracketed_by = IfCondition::Kind});

  Lex::IfTokenIndex token;
  IfConditionId head;
  CodeBlockId then;

  struct Else {
    IfStatementElseId else_token;
    NodeIdOneOf<CodeBlock, IfStatement> body;
  };
  std::optional<Else> else_clause;
};

using WhileConditionStart =
    LeafNode<NodeKind::WhileConditionStart, Lex::OpenParenTokenIndex>;

// The condition portion of a `while` statement: `(expr)`.
struct WhileCondition {
  static constexpr auto Kind = NodeKind::WhileCondition.Define(
      {.bracketed_by = WhileConditionStart::Kind, .child_count = 2});

  WhileConditionStartId left_paren;
  AnyExprId condition;
  Lex::CloseParenTokenIndex token;
};

// A `while` statement: `while (expr) { ... }`.
struct WhileStatement {
  static constexpr auto Kind =
      NodeKind::WhileStatement.Define({.category = NodeCategory::Statement,
                                       .bracketed_by = WhileCondition::Kind,
                                       .child_count = 2});

  Lex::WhileTokenIndex token;
  WhileConditionId head;
  CodeBlockId body;
};

// The start of a pack expansion: `...`. This marks the beginning of the
// expanded region.
using PackExpansionStart =
    LeafNode<NodeKind::PackExpansionStart, Lex::PeriodPeriodPeriodTokenIndex>;

// A statement pack expansion: `... statement`.
struct PackExpansionStatement {
  static constexpr auto Kind = NodeKind::PackExpansionStatement.Define(
      {.category = NodeCategory::Statement,
       .bracketed_by = PackExpansionStart::Kind,
       .child_count = 2});

  PackExpansionStartId start;
  AnyStatementId body;
  // This is a virtual token. The `...` token is owned by the
  // PackExpansionStart node.
  Lex::PeriodPeriodPeriodTokenIndex token;
};

using MatchConditionStart =
    LeafNode<NodeKind::MatchConditionStart, Lex::OpenParenTokenIndex>;

struct MatchCondition {
  static constexpr auto Kind = NodeKind::MatchCondition.Define(
      {.bracketed_by = MatchConditionStart::Kind, .child_count = 2});

  MatchConditionStartId left_paren;
  AnyExprId condition;
  Lex::CloseParenTokenIndex token;
};

using MatchIntroducer =
    LeafNode<NodeKind::MatchIntroducer, Lex::MatchTokenIndex>;
struct MatchStatementStart {
  static constexpr auto Kind = NodeKind::MatchStatementStart.Define(
      {.bracketed_by = MatchIntroducer::Kind, .child_count = 2});

  MatchIntroducerId introducer;
  MatchConditionId condition;
  Lex::OpenCurlyBraceTokenIndex token;
};

using MatchCaseIntroducer =
    LeafNode<NodeKind::MatchCaseIntroducer, Lex::CaseTokenIndex>;
using MatchCaseGuardIntroducer =
    LeafNode<NodeKind::MatchCaseGuardIntroducer, Lex::IfTokenIndex>;
using MatchCaseGuardStart =
    LeafNode<NodeKind::MatchCaseGuardStart, Lex::OpenParenTokenIndex>;

struct MatchCaseGuard {
  static constexpr auto Kind = NodeKind::MatchCaseGuard.Define(
      {.bracketed_by = MatchCaseGuardIntroducer::Kind, .child_count = 3});

  MatchCaseGuardIntroducerId introducer;
  MatchCaseGuardStartId left_paren;
  AnyExprId condition;
  Lex::CloseParenTokenIndex token;
};

struct MatchCase {
  static constexpr auto Kind =
      NodeKind::MatchCase.Define({.bracketed_by = MatchCaseIntroducer::Kind});

  MatchCaseIntroducerId introducer;
  AnyPatternId pattern;
  std::optional<MatchCaseGuardId> guard;
  Lex::EqualGreaterTokenIndex token;
};

using MatchDefaultIntroducer =
    LeafNode<NodeKind::MatchDefaultIntroducer, Lex::DefaultTokenIndex>;

struct MatchDefault {
  static constexpr auto Kind = NodeKind::MatchDefault.Define(
      {.bracketed_by = MatchDefaultIntroducer::Kind, .child_count = 1});

  MatchDefaultIntroducerId introducer;
  Lex::EqualGreaterTokenIndex token;
};

struct MatchHandlerStart {
  static constexpr auto Kind =
      NodeKind::MatchHandlerStart.Define({.child_count = 1});

  NodeIdOneOf<MatchCase, MatchDefault> label;
  Lex::OpenCurlyBraceTokenIndex token;
};

struct MatchHandler {
  static constexpr auto Kind =
      NodeKind::MatchHandler.Define({.bracketed_by = MatchHandlerStart::Kind});

  MatchHandlerStartId head;
  llvm::SmallVector<AnyStatementId> statements;
  Lex::CloseCurlyBraceTokenIndex token;
};

// A `match` statement: `match (expr) { case (...) => {...} default => {...}}`.
struct MatchStatement {
  static constexpr auto Kind = NodeKind::MatchStatement.Define(
      {.category = NodeCategory::Statement,
       .bracketed_by = MatchStatementStart::Kind});

  MatchStatementStartId head;

  llvm::SmallVector<MatchHandlerId> handlers;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Expression nodes
// ----------------

using ArrayExprKeyword =
    LeafNode<NodeKind::ArrayExprKeyword, Lex::ArrayTokenIndex>;

using ArrayExprOpenParen =
    LeafNode<NodeKind::ArrayExprOpenParen, Lex::OpenParenTokenIndex>;

using ArrayExprComma = LeafNode<NodeKind::ArrayExprComma, Lex::CommaTokenIndex>;

// An array type, `array(T, N)`.
struct ArrayExpr {
  static constexpr auto Kind = NodeKind::ArrayExpr.Define(
      {.category = NodeCategory::Expr, .child_count = 5});

  ArrayExprKeywordId keyword;
  ArrayExprOpenParenId start;
  AnyExprId type;
  ArrayExprCommaId comma;
  AnyExprId bound;
  Lex::CloseParenTokenIndex token;
};

struct RefPrimitiveForm {
  static constexpr auto Kind = NodeKind::RefPrimitiveForm.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  Lex::RefTokenIndex token;
  AnyExprId type;
};

struct VarPrimitiveForm {
  static constexpr auto Kind = NodeKind::VarPrimitiveForm.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  Lex::VarTokenIndex token;
  AnyExprId type;
};

struct ValPrimitiveForm {
  static constexpr auto Kind = NodeKind::ValPrimitiveForm.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  Lex::ValTokenIndex token;
  AnyExprId type;
};

using FormLiteralKeyword =
    LeafNode<NodeKind::FormLiteralKeyword, Lex::FormTokenIndex>;

using FormLiteralOpenParen =
    LeafNode<NodeKind::FormLiteralOpenParen, Lex::OpenParenTokenIndex>;

// A `form` literal: `form(ref i32)`
struct FormLiteral {
  static constexpr auto Kind = NodeKind::FormLiteral.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = NodeKind::FormLiteralKeyword,
       .child_count = 3});

  FormLiteralKeywordId keyword;
  FormLiteralOpenParenId start;
  AnyPrimitiveFormIdId category;
  Lex::CloseParenTokenIndex token;
};

using TypeOfExprKeyword =
    LeafNode<NodeKind::TypeOfExprKeyword, Lex::TypeOfTokenIndex>;

using TypeOfExprOpenParen =
    LeafNode<NodeKind::TypeOfExprOpenParen, Lex::OpenParenTokenIndex>;

// A `typeof` expression: `typeof(expr)`.
struct TypeOfExpr {
  static constexpr auto Kind =
      NodeKind::TypeOfExpr.Define({.category = NodeCategory::Expr,
                                   .bracketed_by = NodeKind::TypeOfExprKeyword,
                                   .child_count = 3});

  TypeOfExprKeywordId keyword;
  TypeOfExprOpenParenId start;
  AnyExprId operand;
  Lex::CloseParenTokenIndex token;
};

// The opening portion of an indexing expression: `a[`.
//
// TODO: Consider flattening this into `IndexExpr`.
struct IndexExprStart {
  static constexpr auto Kind =
      NodeKind::IndexExprStart.Define({.child_count = 1});

  AnyExprId sequence;
  Lex::OpenSquareBracketTokenIndex token;
};

// An indexing expression, such as `a[1]`.
struct IndexExpr {
  static constexpr auto Kind =
      NodeKind::IndexExpr.Define({.category = NodeCategory::Expr,
                                  .bracketed_by = IndexExprStart::Kind,
                                  .child_count = 2});

  IndexExprStartId start;
  AnyExprId index;
  Lex::CloseSquareBracketTokenIndex token;
};

using ParenExprStart =
    LeafNode<NodeKind::ParenExprStart, Lex::OpenParenTokenIndex>;

// A parenthesized expression: `(a)`.
struct ParenExpr {
  static constexpr auto Kind = NodeKind::ParenExpr.Define(
      {.category = NodeCategory::Expr | NodeCategory::MemberExpr,
       .bracketed_by = ParenExprStart::Kind,
       .child_count = 2});

  ParenExprStartId start;
  AnyExprId expr;
  Lex::CloseParenTokenIndex token;
};

using TupleLiteralStart =
    LeafNode<NodeKind::TupleLiteralStart, Lex::OpenParenTokenIndex>;
using TupleLiteralComma =
    LeafNode<NodeKind::TupleLiteralComma, Lex::CommaTokenIndex>;

// A tuple literal: `()`, `(a, b, c)`, or `(a,)`.
struct TupleLiteral {
  static constexpr auto Kind =
      NodeKind::TupleLiteral.Define({.category = NodeCategory::Expr,
                                     .bracketed_by = TupleLiteralStart::Kind});

  TupleLiteralStartId start;
  CommaSeparatedList<AnyExprId, TupleLiteralCommaId> elements;
  Lex::CloseParenTokenIndex token;
};

// The opening portion of a call expression: `F(`.
//
// TODO: Consider flattening this into `CallExpr`.
struct CallExprStart {
  static constexpr auto Kind =
      NodeKind::CallExprStart.Define({.child_count = 1});

  AnyExprId callee;
  Lex::OpenParenTokenIndex token;
};

// A call expression: `F(a, b, c)`.
struct CallExpr {
  static constexpr auto Kind = NodeKind::CallExpr.Define(
      {.category = NodeCategory::Expr, .bracketed_by = CallExprStart::Kind});

  CallExprStartId start;
  CommaSeparatedList<AnyExprId, TupleLiteralCommaId> arguments;
  Lex::CloseParenTokenIndex token;
};

// A member access expression: `a.b` or `a.(b)`.
struct MemberAccessExpr {
  static constexpr auto Kind = NodeKind::MemberAccessExpr.Define(
      {.category = NodeCategory::Expr, .child_count = 2});

  AnyExprId lhs;
  Lex::PeriodTokenIndex token;
  AnyMemberAccessId rhs;
};

// An indirect member access expression: `a->b` or `a->(b)`.
struct PointerMemberAccessExpr {
  static constexpr auto Kind = NodeKind::PointerMemberAccessExpr.Define(
      {.category = NodeCategory::Expr, .child_count = 2});

  AnyExprId lhs;
  Lex::MinusGreaterTokenIndex token;
  AnyMemberAccessId rhs;
};

// A prefix operator expression.
template <const NodeKind& KindT, typename TokenKind>
struct PrefixOperator {
  static constexpr auto Kind =
      KindT.Define({.category = NodeCategory::Expr, .child_count = 1});

  TokenKind token;
  AnyExprId operand;
};

// An infix operator expression.
template <const NodeKind& KindT, typename TokenKind>
struct InfixOperator {
  static constexpr auto Kind =
      KindT.Define({.category = NodeCategory::Expr, .child_count = 2});

  AnyExprId lhs;
  TokenKind token;
  AnyExprId rhs;
};

// A postfix operator expression.
template <const NodeKind& KindT, typename TokenKind>
struct PostfixOperator {
  static constexpr auto Kind =
      KindT.Define({.category = NodeCategory::Expr, .child_count = 1});

  AnyExprId operand;
  TokenKind token;
};

// An `unsafe` modifier: `a unsafe <operator> b`. This is modeled in the parse
// tree as a postfix operator applied to `a`.
struct UnsafeModifier {
  static constexpr auto Kind = NodeKind::UnsafeModifier.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  AnyExprId operand;
  Lex::UnsafeTokenIndex token;
};

// Literals, operators, and modifiers

#define CARBON_PARSE_NODE_KIND(Name)
#define CARBON_PARSE_NODE_KIND_TOKEN_LITERAL(Name, LexTokenKind)       \
  using Name = LeafNode<NodeKind::Name, Lex::LexTokenKind##TokenIndex, \
                        NodeCategory::Expr>;
#define CARBON_PARSE_NODE_KIND_TOKEN_MODIFIER(Name)             \
  using Name##Modifier =                                        \
      LeafNode<NodeKind::Name##Modifier, Lex::Name##TokenIndex, \
               NodeCategory::Modifier>;
#define CARBON_PARSE_NODE_KIND_PREFIX_OPERATOR(Name) \
  using PrefixOperator##Name =                       \
      PrefixOperator<NodeKind::PrefixOperator##Name, Lex::Name##TokenIndex>;
#define CARBON_PARSE_NODE_KIND_INFIX_OPERATOR(Name) \
  using InfixOperator##Name =                       \
      InfixOperator<NodeKind::InfixOperator##Name, Lex::Name##TokenIndex>;
#define CARBON_PARSE_NODE_KIND_POSTFIX_OPERATOR(Name) \
  using PostfixOperator##Name =                       \
      PostfixOperator<NodeKind::PostfixOperator##Name, Lex::Name##TokenIndex>;
#include "toolchain/parse/node_kind.def"

using IntLiteral = LeafNode<NodeKind::IntLiteral, Lex::IntLiteralTokenIndex,
                            NodeCategory::Expr | NodeCategory::IntConst>;

// `extern` as a standalone modifier.
using ExternModifier = LeafNode<NodeKind::ExternModifier, Lex::ExternTokenIndex,
                                NodeCategory::Modifier>;

// `extern library <owning_library>` modifiers.
struct ExternModifierWithLibrary {
  static constexpr auto Kind = NodeKind::ExternModifierWithLibrary.Define(
      {.category = NodeCategory::Modifier, .child_count = 1});

  Lex::ExternTokenIndex token;
  LibrarySpecifierId library;
};

// The first operand of a short-circuiting infix operator: `a and` or `a or`.
// The complete operator expression will be an InfixOperator with this as the
// `lhs`.
// TODO: Make this be a template if we ever need to write generic code to cover
// both cases at once, say in check.
struct ShortCircuitOperandAnd {
  static constexpr auto Kind =
      NodeKind::ShortCircuitOperandAnd.Define({.child_count = 1});

  AnyExprId operand;
  // This is a virtual token. The `and` token is owned by the
  // ShortCircuitOperatorAnd node.
  Lex::AndTokenIndex token;
};

struct ShortCircuitOperandOr {
  static constexpr auto Kind =
      NodeKind::ShortCircuitOperandOr.Define({.child_count = 1});

  AnyExprId operand;
  // This is a virtual token. The `or` token is owned by the
  // ShortCircuitOperatorOr node.
  Lex::OrTokenIndex token;
};

struct ShortCircuitOperatorAnd {
  static constexpr auto Kind = NodeKind::ShortCircuitOperatorAnd.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = ShortCircuitOperandAnd::Kind,
       .child_count = 2});

  ShortCircuitOperandAndId lhs;
  Lex::AndTokenIndex token;
  AnyExprId rhs;
};

struct ShortCircuitOperatorOr {
  static constexpr auto Kind = NodeKind::ShortCircuitOperatorOr.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = ShortCircuitOperandOr::Kind,
       .child_count = 2});

  ShortCircuitOperandOrId lhs;
  Lex::OrTokenIndex token;
  AnyExprId rhs;
};

// The `if` portion of an `if` expression: `if expr`.
struct IfExprIf {
  static constexpr auto Kind = NodeKind::IfExprIf.Define({.child_count = 1});

  Lex::IfTokenIndex token;
  AnyExprId condition;
};

// The `then` portion of an `if` expression: `then expr`.
struct IfExprThen {
  static constexpr auto Kind = NodeKind::IfExprThen.Define({.child_count = 1});

  Lex::ThenTokenIndex token;
  AnyExprId result;
};

// A full `if` expression: `if expr then expr else expr`.
struct IfExprElse {
  static constexpr auto Kind =
      NodeKind::IfExprElse.Define({.category = NodeCategory::Expr,
                                   .bracketed_by = IfExprIf::Kind,
                                   .child_count = 3});

  IfExprIfId start;
  IfExprThenId then;
  Lex::ElseTokenIndex token;
  AnyExprId else_result;
};

// A `where` expression (TODO: `require` and `observe` declarations)

// The `Self` in a context where it is treated as a name rather than an
// expression, such as `.Self`.
using SelfTypeName =
    LeafNode<NodeKind::SelfTypeName, Lex::SelfTypeIdentifierTokenIndex>;

// `.Member` or `.Self` in an expression context, used in `where` and `require`
// clauses.
// TODO: Do we want to support `.1`, a designator for accessing a tuple member?
struct DesignatorExpr {
  static constexpr auto Kind = NodeKind::DesignatorExpr.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  Lex::PeriodTokenIndex token;
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfTypeName> name;
};

// `.Member` on the LHS of a rewrite requirement.
struct RewriteDesignatorExpr {
  static constexpr auto Kind = NodeKind::RewriteDesignatorExpr.Define(
      {.category = NodeCategory::Expr, .child_count = 1});

  Lex::PeriodTokenIndex token;
  IdentifierNameNotBeforeSignatureId name;
};

struct RequirementEqual {
  static constexpr auto Kind = NodeKind::RequirementEqual.Define(
      {.category = NodeCategory::Requirement, .child_count = 2});
  RewriteDesignatorExprId lhs;
  Lex::EqualTokenIndex token;
  AnyExprId rhs;
};

struct RequirementEqualEqual {
  static constexpr auto Kind = NodeKind::RequirementEqualEqual.Define(
      {.category = NodeCategory::Requirement, .child_count = 2});
  AnyExprId lhs;
  Lex::EqualEqualTokenIndex token;
  AnyExprId rhs;
};

struct RequirementImpls {
  static constexpr auto Kind = NodeKind::RequirementImpls.Define(
      {.category = NodeCategory::Requirement, .child_count = 2});
  AnyExprId lhs;
  Lex::ImplsTokenIndex token;
  AnyExprId rhs;
};

// An `and` token separating requirements in a `where` expression.
using RequirementAnd = LeafNode<NodeKind::RequirementAnd, Lex::AndTokenIndex>;

struct WhereOperand {
  static constexpr auto Kind =
      NodeKind::WhereOperand.Define({.child_count = 1});
  AnyExprId type;
  // This is a virtual token. The `where` token is owned by the
  // WhereExpr node.
  Lex::WhereTokenIndex token;
};

struct WhereExpr {
  static constexpr auto Kind = NodeKind::WhereExpr.Define(
      {.category = NodeCategory::Expr, .bracketed_by = WhereOperand::Kind});
  WhereOperandId introducer;
  Lex::WhereTokenIndex token;
  CommaSeparatedList<AnyRequirementId, RequirementAndId> requirements;
};

// Where assignment declaration nodes
// --------------------------------

using WhereAssignmentIntroducer =
    LeafNode<NodeKind::WhereAssignmentIntroducer, Lex::WhereTokenIndex>;

using WhereAssignmentOperator =
    LeafNode<NodeKind::WhereAssignmentOperator, Lex::EqualTokenIndex>;

struct WhereAssignmentDecl {
  static constexpr auto Kind = NodeKind::WhereAssignmentDecl.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = WhereAssignmentIntroducer::Kind});
  WhereAssignmentIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  IdentifierNameNotBeforeSignatureId lhs;
  WhereAssignmentOperatorId op;
  AnyExprId rhs;
  Lex::SemiTokenIndex token;
};

// Choice nodes
// ------------

using ChoiceIntroducer =
    LeafNode<NodeKind::ChoiceIntroducer, Lex::ChoiceTokenIndex>;

struct ChoiceSignature {
  static constexpr auto Kind = NodeKind::ChoiceDefinitionStart.Define(
      {.category = NodeCategory::None, .bracketed_by = ChoiceIntroducer::Kind});

  ChoiceIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  Lex::OpenCurlyBraceTokenIndex token;
};

using ChoiceDefinitionStart = ChoiceSignature;

using ChoiceAlternativeListComma =
    LeafNode<NodeKind::ChoiceAlternativeListComma, Lex::CommaTokenIndex>;

struct ChoiceDefinition {
  static constexpr auto Kind = NodeKind::ChoiceDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = ChoiceDefinitionStart::Kind});

  ChoiceDefinitionStartId signature;
  struct Alternative {
    AnyNonExprNameId name;
    std::optional<ExplicitParamListId> parameters;
  };
  CommaSeparatedList<Alternative, ChoiceAlternativeListCommaId> alternatives;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Struct type and value literals
// ----------------------------------------

// `{`
using StructLiteralStart =
    LeafNode<NodeKind::StructLiteralStart, Lex::OpenCurlyBraceTokenIndex>;
using StructTypeLiteralStart =
    LeafNode<NodeKind::StructTypeLiteralStart, Lex::OpenCurlyBraceTokenIndex>;
// `,`
using StructLiteralComma =
    LeafNode<NodeKind::StructLiteralComma, Lex::CommaTokenIndex>;
using StructTypeLiteralComma =
    LeafNode<NodeKind::StructTypeLiteralComma, Lex::CommaTokenIndex>;

// `.a`
// This is shared for struct literals and type literals in order to reduce
// lookahead for parse (the `=` versus `:` would require lookahead of 2).
struct StructFieldDesignator {
  static constexpr auto Kind =
      NodeKind::StructFieldDesignator.Define({.child_count = 1});

  Lex::PeriodTokenIndex token;
  NodeIdOneOf<IdentifierNameNotBeforeSignature, BaseName> name;
};

// `.a = 0`
struct StructLiteralField {
  static constexpr auto Kind = NodeKind::StructLiteralField.Define(
      {.bracketed_by = StructFieldDesignator::Kind, .child_count = 2});

  StructFieldDesignatorId designator;
  Lex::EqualTokenIndex token;
  AnyExprId expr;
};

// `.a: i32`
struct StructTypeLiteralField {
  static constexpr auto Kind = NodeKind::StructTypeLiteralField.Define(
      {.bracketed_by = StructFieldDesignator::Kind, .child_count = 2});

  StructFieldDesignatorId designator;
  Lex::ColonTokenIndex token;
  AnyExprId type_expr;
};

// Struct literals, such as `{.a = 0}`.
struct StructLiteral {
  static constexpr auto Kind = NodeKind::StructLiteral.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = StructLiteralStart::Kind});

  StructLiteralStartId start;
  CommaSeparatedList<StructLiteralFieldId, StructLiteralCommaId> fields;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Struct type literals, such as `{.a: i32}`.
struct StructTypeLiteral {
  static constexpr auto Kind = NodeKind::StructTypeLiteral.Define(
      {.category = NodeCategory::Expr,
       .bracketed_by = StructTypeLiteralStart::Kind});

  StructTypeLiteralStartId start;
  CommaSeparatedList<StructTypeLiteralFieldId, StructTypeLiteralCommaId> fields;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Struct Patterns
// ----------------------------------------

using StructPatternStart =
    LeafNode<NodeKind::StructPatternStart, Lex::OpenCurlyBraceTokenIndex>;

// shorthand let binding in a struct pattern such as `let {a: i32}`.
struct StructPatternFieldLetBindingPattern {
  static constexpr auto Kind =
      NodeKind::StructPatternFieldLetBindingPattern.Define(
          {.category = NodeCategory::Pattern, .child_count = 3});

  // TODO: is there some way to reuse AnyRuntimeBindingPatternName here?
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfValueName, UnderscoreName,
              RefBindingName, RuntimeBindingName>
      name;
  BindingPatternTypeStartId introducer;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

// shorthand var binding in a struct pattern such as `var {a: i32}`.
struct StructPatternFieldVarBindingPattern {
  static constexpr auto Kind =
      NodeKind::StructPatternFieldVarBindingPattern.Define(
          {.category = NodeCategory::Pattern, .child_count = 3});

  // TODO: is there some way to reuse AnyRuntimeBindingPatternName here?
  NodeIdOneOf<IdentifierNameNotBeforeSignature, SelfValueName, UnderscoreName,
              RuntimeBindingName>
      name;
  BindingPatternTypeStartId introducer;
  Lex::ColonTokenIndex token;
  AnyExprId type;
};

// `.a = pattern`
struct StructPatternDesignatedField {
  static constexpr auto Kind = NodeKind::StructPatternDesignatedField.Define(
      {.bracketed_by = StructFieldDesignator::Kind, .child_count = 2});

  StructFieldDesignatorId name;
  Lex::EqualTokenIndex token;
  AnyPatternId pattern;
};

using StructPatternFieldId =
    NodeIdOneOf<StructPatternDesignatedField,
                StructPatternFieldLetBindingPattern, VariablePattern,
                StructPatternFieldVarBindingPattern, UnusedPattern,
                PatternListUnderscoreField, DefaultValuePattern>;

struct StructPattern {
  static constexpr auto Kind = NodeKind::StructPattern.Define(
      {.category = NodeCategory::Pattern,
       .bracketed_by = StructPatternStart::Kind});

  StructPatternStartId left_brace;

  CommaSeparatedList<StructPatternFieldId, PatternListCommaId> fields;

  Lex::CloseCurlyBraceTokenIndex token;
};

// `class` declarations and definitions
// ------------------------------------

// `class`
using ClassIntroducer =
    LeafNode<NodeKind::ClassIntroducer, Lex::ClassTokenIndex>;

// A class signature `class C`
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category>
struct ClassSignature {
  static constexpr auto Kind = KindT.Define(
      {.category = Category, .bracketed_by = ClassIntroducer::Kind});

  ClassIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  TokenKind token;
};

// `class C;`
using ClassDecl = ClassSignature<NodeKind::ClassDecl, Lex::SemiTokenIndex,
                                 NodeCategory::Decl>;
// `class C {`
using ClassDefinitionStart =
    ClassSignature<NodeKind::ClassDefinitionStart,
                   Lex::OpenCurlyBraceTokenIndex, NodeCategory::None>;

// `class C { ... }`
struct ClassDefinition {
  static constexpr auto Kind = NodeKind::ClassDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = ClassDefinitionStart::Kind});

  ClassDefinitionStartId signature;
  llvm::SmallVector<AnyDeclId> members;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Adapter declaration
// -------------------

// `adapt`
using AdaptIntroducer =
    LeafNode<NodeKind::AdaptIntroducer, Lex::AdaptTokenIndex>;
// `adapt SomeType;`
struct AdaptDecl {
  static constexpr auto Kind = NodeKind::AdaptDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = AdaptIntroducer::Kind});

  AdaptIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AnyExprId adapted_type;
  Lex::SemiTokenIndex token;
};

// Base class declaration
// ----------------------

// `base`
using BaseIntroducer = LeafNode<NodeKind::BaseIntroducer, Lex::BaseTokenIndex>;
using BaseColon = LeafNode<NodeKind::BaseColon, Lex::ColonTokenIndex>;
// `extend base: BaseClass;`
struct BaseDecl {
  static constexpr auto Kind = NodeKind::BaseDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = BaseIntroducer::Kind});

  BaseIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  BaseColonId colon;
  AnyExprId base_class;
  Lex::SemiTokenIndex token;
};

// Friend declaration
// ------------------

using FriendIntroducer =
    LeafNode<NodeKind::FriendIntroducer, Lex::FriendTokenIndex>;

struct FriendDecl {
  static constexpr auto Kind = NodeKind::FriendDecl.Define(
      {.category = NodeCategory::Decl, .bracketed_by = FriendIntroducer::Kind});

  FriendIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;

  // TODO: figure out the more general syntax for the name part of a friend
  // declaration.
  IdentifierNameExprId name;

  Lex::SemiTokenIndex token;
};

// Interface declarations and definitions
// --------------------------------------

// `interface`
using InterfaceIntroducer =
    LeafNode<NodeKind::InterfaceIntroducer, Lex::InterfaceTokenIndex>;

// `interface I`
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category>
struct InterfaceSignature {
  static constexpr auto Kind = KindT.Define(
      {.category = Category, .bracketed_by = InterfaceIntroducer::Kind});

  InterfaceIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  TokenKind token;
};

// `interface I;`
using InterfaceDecl =
    InterfaceSignature<NodeKind::InterfaceDecl, Lex::SemiTokenIndex,
                       NodeCategory::Decl>;
// `interface I {`
using InterfaceDefinitionStart =
    InterfaceSignature<NodeKind::InterfaceDefinitionStart,
                       Lex::OpenCurlyBraceTokenIndex, NodeCategory::None>;

// `interface I { ... }`
struct InterfaceDefinition {
  static constexpr auto Kind = NodeKind::InterfaceDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = InterfaceDefinitionStart::Kind});

  InterfaceDefinitionStartId signature;
  llvm::SmallVector<AnyDeclId> members;
  Lex::CloseCurlyBraceTokenIndex token;
};

// `require`...`impls` statements
// ------------------------------

// `require`
using RequireIntroducer =
    LeafNode<NodeKind::RequireIntroducer, Lex::RequireTokenIndex>;

// `impls` with no type before it
using RequireDefaultSelfImpls =
    LeafNode<NodeKind::RequireDefaultSelfImpls, Lex::ImplsTokenIndex,
             NodeCategory::RequireImpls>;

// `<type> impls`.
struct RequireTypeImpls {
  static constexpr auto Kind = NodeKind::RequireTypeImpls.Define(
      {.category = NodeCategory::RequireImpls, .child_count = 1});

  AnyExprId type_expr;
  Lex::ImplsTokenIndex token;
};

// `require T impls I where...`
struct RequireDecl {
  static constexpr auto Kind =
      NodeKind::RequireDecl.Define({.category = NodeCategory::Decl,
                                    .bracketed_by = RequireIntroducer::Kind});

  RequireIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AnyRequireImplsId impls;
  AnyExprId facet_type;
  Lex::SemiTokenIndex token;
};

// `observe` declarations
// --------------------------------

// `observe`
using ObserveIntroducer =
    LeafNode<NodeKind::ObserveIntroducer, Lex::ObserveTokenIndex>;

// `==`
struct ObserveEqualEqual {
  static constexpr auto Kind = NodeKind::ObserveEqualEqual.Define(
      {.category = NodeCategory::ObserveOperator, .child_count = 2});

  AnyObserveOperandId lhs;
  Lex::EqualEqualTokenIndex token;
  AnyExprId rhs;
};

// `impls`
struct ObserveImpls {
  static constexpr auto Kind = NodeKind::ObserveImpls.Define(
      {.category = NodeCategory::ObserveOperator, .child_count = 2});

  AnyObserveOperandId lhs;
  Lex::ImplsTokenIndex token;
  AnyExprId rhs;
};

// `observe T == U impls I`
struct ObserveDecl {
  static constexpr auto Kind =
      NodeKind::ObserveDecl.Define({.category = NodeCategory::Decl,
                                    .bracketed_by = ObserveIntroducer::Kind});

  ObserveIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  AnyObserveOperatorId op;
  Lex::SemiTokenIndex token;
};

// `impl`...`as` declarations and definitions
// ------------------------------------------

// `impl`
using ImplIntroducer = LeafNode<NodeKind::ImplIntroducer, Lex::ImplTokenIndex>;

// `forall`
using Forall = LeafNode<NodeKind::Forall, Lex::ForallTokenIndex>;

// `forall [...]`
struct ImplForall {
  ForallId forall;
  ImplicitParamListId params;
};

// `as` with no type before it
using ImplDefaultSelfAs = LeafNode<NodeKind::ImplDefaultSelfAs,
                                   Lex::AsTokenIndex, NodeCategory::ImplAs>;

// `<type> as`
struct ImplTypeAs {
  static constexpr auto Kind = NodeKind::ImplTypeAs.Define(
      {.category = NodeCategory::ImplAs, .child_count = 1});

  AnyExprId type_expr;
  Lex::AsTokenIndex token;
};

// `impl T as I`
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category>
struct ImplSignature {
  static constexpr auto Kind = KindT.Define(
      {.category = Category, .bracketed_by = ImplIntroducer::Kind});

  ImplIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  std::optional<ImplForall> forall;
  AnyImplAsId as;
  AnyExprId interface;
  TokenKind token;
};

// `impl T as I;`
using ImplDecl =
    ImplSignature<NodeKind::ImplDecl, Lex::SemiTokenIndex, NodeCategory::Decl>;
// `impl T as I {`
using ImplDefinitionStart =
    ImplSignature<NodeKind::ImplDefinitionStart, Lex::OpenCurlyBraceTokenIndex,
                  NodeCategory::None>;

// `impl T as I { ... }`
struct ImplDefinition {
  static constexpr auto Kind = NodeKind::ImplDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = ImplDefinitionStart::Kind});

  ImplDefinitionStartId signature;
  llvm::SmallVector<AnyDeclId> members;
  Lex::CloseCurlyBraceTokenIndex token;
};

// Named constraint declarations and definitions
// ---------------------------------------------

// `constraint`
using NamedConstraintIntroducer =
    LeafNode<NodeKind::NamedConstraintIntroducer, Lex::ConstraintTokenIndex>;

// `constraint NC`
template <const NodeKind& KindT, typename TokenKind,
          NodeCategory::RawEnumType Category>
struct NamedConstraintSignature {
  static constexpr auto Kind = KindT.Define(
      {.category = Category, .bracketed_by = NamedConstraintIntroducer::Kind});

  NamedConstraintIntroducerId introducer;
  llvm::SmallVector<AnyModifierId> modifiers;
  DeclName name;
  TokenKind token;
};

// `constraint NC;`
using NamedConstraintDecl =
    NamedConstraintSignature<NodeKind::NamedConstraintDecl, Lex::SemiTokenIndex,
                             NodeCategory::Decl>;
// `constraint NC {`
using NamedConstraintDefinitionStart =
    NamedConstraintSignature<NodeKind::NamedConstraintDefinitionStart,
                             Lex::OpenCurlyBraceTokenIndex, NodeCategory::None>;

// `constraint NC { ... }`
struct NamedConstraintDefinition {
  static constexpr auto Kind = NodeKind::NamedConstraintDefinition.Define(
      {.category = NodeCategory::Decl,
       .bracketed_by = NamedConstraintDefinitionStart::Kind});

  NamedConstraintDefinitionStartId signature;
  llvm::SmallVector<AnyDeclId> members;
  Lex::CloseCurlyBraceTokenIndex token;
};

// `$0`
using PositionalParamExpr =
    LeafNode<NodeKind::PositionalParamExpr, Lex::DollarIntLiteralTokenIndex,
             NodeCategory::Expr>;

// ---------------------------------------------------------------------------

// A complete source file. Note that there is no corresponding parse node for
// the file. The file is instead the complete contents of the parse tree.
struct File {
  FileStartId start;
  llvm::SmallVector<AnyDeclId> decls;
  FileEndId end;
};

// Define `Foo` as the node type for the ID type `FooId`.
#define CARBON_PARSE_NODE_KIND(KindName) \
  template <>                            \
  struct NodeForId<KindName##Id> {       \
    using TypedNode = KindName;          \
  };
#include "toolchain/parse/node_kind.def"

}  // namespace Carbon::Parse

#endif  // CARBON_TOOLCHAIN_PARSE_TYPED_NODES_H_
