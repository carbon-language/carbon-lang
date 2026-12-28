# Words

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

<!-- toc -->

## Table of contents

-   [Overview](#overview)
-   [Keywords](#keywords)
    -   [Type literals](#type-literals)
    -   [Identifiers](#identifiers)
    -   [Raw identifiers](#raw-identifiers)
-   [Alternatives considered](#alternatives-considered)
-   [References](#references)

<!-- tocstop -->

## Overview

A _word_ is a lexical element formed from a sequence of letters or letter-like
characters, such as `fn` or `Foo` or `Int`, optionally preceded by `r#`.

The exact lexical form of words has not yet been settled. However, Carbon will
follow lexical conventions for identifiers based on
[Unicode Annex #31](https://unicode.org/reports/tr31/).

Carbon source files, including comments and string literals, are required to be
in Unicode Normalization Form C (NFC).

## Keywords

<!--
Keep in sync:
- utils/highlightjs/highlightjs_carbon_lang.js
- utils/tree_sitter/queries/highlights.scm
- utils/vim/syntax/carbon.vim
- utils/vscode/carbon.tmLanguage.json
-->

The following words are interpreted as keywords:

-   `abstract`
-   `adapt`
-   `alias`
-   `and`
-   `array`
-   `as`
-   `auto`
-   `base`
-   `bool`
-   `break`
-   `Core`
-   `case`
-   `char`
-   `choice`
-   `class`
-   `const`
-   `constraint`
-   `continue`
-   `default`
-   `each`
-   `else`
-   `expand`
-   `export`
-   `extend`
-   `extern`
-   `false`
-   `final`
-   `fn`
-   `for`
-   `forall`
-   `friend`
-   `generic`
-   `if`
-   `impl`
-   `impls`
-   `import`
-   `in`
-   `interface`
-   `let`
-   `library`
-   `like`
-   `match`
-   `namespace`
-   `none`
-   `not`
-   `observe`
-   `or`
-   `override`
-   `package`
-   `partial`
-   `private`
-   `protected`
-   `ref`
-   `require`
-   `return`
-   `returned`
-   `runtime`
-   `Self`
-   `self`
-   `static`
-   `template`
-   `then`
-   `true`
-   `type`
-   `typeof`
-   `unused`
-   `val`
-   `var`
-   `virtual`
-   `where`
-   `while`
-   `_`

### Type literals

A word starting with `i`, `u`, or `f`, followed by a decimal integer, is a
[_numeric type literal_](/docs/design/expressions/literals.md#numeric-type-literals).

### Identifiers

A word is interpreted as an _identifier_ if it is neither a keyword nor a type
literal.

### Raw identifiers

A _raw identifier_ is a word starting with `r#`. A raw identifier is equivalent
to the word following the `r#` prefix, except that it is always interpreted as
an identifier, even if it would otherwise be a keyword or type literal.

Raw identifiers can be used to specify identifiers which have the same spelling
as keywords; for example, `r#impl`. This can be useful when interoperating with
C++ code that uses identifiers that are keywords in Carbon, and when migrating
between versions of Carbon.

The word doesn't need to be a keyword, in order to support forwards
compatibility when a keyword is planned to be added. If `word` is an identifier,
then `word` and `r#word` have the same meaning.

## Alternatives considered

Overview:

-   [Character encoding: We could restrict words to ASCII.](/proposals/p000142-unicode-source-files.md#character-encoding-1)
-   [Normalization form alternatives considered](/proposals/p000142-unicode-source-files.md#normalization-forms)

Type literals:

-   [Use C++ type keywords with LP64 convention](/proposals/p002015-numeric-type-literal-syntax.md#c-lp64-convention)
-   [Use full type name with length suffix](/proposals/p002015-numeric-type-literal-syntax.md#type-name-with-length-suffix)
-   [Use uppercase for type names](/proposals/p002015-numeric-type-literal-syntax.md#uppercase-suffixes)
-   [Support additional bit widths](/proposals/p002015-numeric-type-literal-syntax.md#additional-bit-sizes)

Raw identifiers:

-   [Other raw identifier syntaxes](/proposals/p003797-raw-identifier-syntax.md#other-raw-identifier-syntaxes)
-   [Restrict raw identifier syntax to current and future keywords](/proposals/p003797-raw-identifier-syntax.md#restrict-raw-identifier-syntax-to-current-and-future-keywords)
-   [Don't require syntax for references to raw identifiers](/proposals/p003797-raw-identifier-syntax.md#dont-require-syntax-for-references-to-raw-identifiers)
-   [Don't provide raw identifier syntax](/proposals/p003797-raw-identifier-syntax.md#dont-provide-raw-identifier-syntax)

Place-set keywords:

-   [Contextual keywords or alternative spellings for special place-set roots](/proposals/p008369-safety-core-places-const-on-place-sets-and-place-set-argument-syntax.md#contextual-keywords-or-alternative-spellings-for-special-place-set-roots)

## References

-   Proposal
    [#142: Unicode source files](https://github.com/carbon-language/carbon-lang/pull/142)
-   Proposal
    [#2015: Numeric type literal syntax](https://github.com/carbon-language/carbon-lang/pull/2015)
-   Proposal
    [#3797: Raw identifier syntax](https://github.com/carbon-language/carbon-lang/pull/3797)
-   Proposal
    [#8369: Safety: Core places, const on place sets, and place-set argument syntax](https://github.com/carbon-language/carbon-lang/pull/8369)
