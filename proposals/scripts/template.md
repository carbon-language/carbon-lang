# TODO

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

[Pull request](https://github.com/carbon-language/carbon-lang/pull/####)

<!-- toc -->

## Table of contents

-   [TODO: Initial proposal setup](#todo-initial-proposal-setup)
-   [Abstract](#abstract)
-   [Problem](#problem)
-   [Background](#background)
-   [Proposal](#proposal)
-   [Details](#details)
-   [Rationale](#rationale)
-   [Alternatives considered](#alternatives-considered)

<!-- tocstop -->

## TODO: Initial proposal setup

> TIP: Run `./new_proposal.py 'TITLE'` to do new proposal setup (quote safely
> for your shell if the title contains backticks or apostrophes).

1.  Copy this template to `new.md`, and create a commit.
2.  Create a draft GitHub pull request, to get a pull request number.
    -   Add the `proposal` label to the pull request.
3.  Rename `new.md` to `/proposals/p######-slug.md`, where `######` is the
    6-digit zero-padded pull request number and `slug` is a slugified version of
    the title.
4.  Update the title of the proposal (the `TODO` on line 1).
5.  Update the `####` in the `[Pull request]` link above.
6.  Delete this section, and run `prek run --files <files>` (or
    `./scripts/jj_prek.sh` from the repository root in Jujutsu workspaces) to
    update the table of contents and verify naming and formatting.

TODOs indicate where content should be updated for a proposal. See
[Carbon Governance and Evolution](/docs/project/evolution.md) for more details.

## Abstract

TODO: Describe, in a succinct paragraph, the gist of this document. This
paragraph is reproduced in the PR description, so avoid relative and
intra-document links (use full GitHub URLs or plain text in this file; bare
same-repository `#123` references auto-link only in the PR description).

## Problem

TODO: What concrete problem or use case are you trying to solve (not just
"Carbon lacks X")? How important is that problem? Who is impacted by it?

## Background

TODO: What upfront context do readers need to understand this problem and your
approach (such as prior proposals, discussions, or prior art)? Link to existing
design docs inline instead of recapping unrelated features. Omit this section if
no separate background is needed.

## Proposal

TODO: Briefly and at a high level, how do you propose to solve the problem, and
why will that solve it? If this PR also updates living documentation, note that
here.

## Details

TODO: Explain the proposed solution in enough detail to validate follow-up PRs,
except where this PR's living documentation updates already do (see
[marking deferred updates](/docs/project/evolution.md#what-goes-in-the-proposal-document)).
Omit this section if Proposal already covers the complete change.

## Rationale

TODO: How does this proposal advance Carbon's goals and principles? Rather than
restating earlier sections, connect the motivation to the sections of
[`/docs/project/goals.md`](/docs/project/goals.md) or documents in
[`/docs/project/principles`](/docs/project/principles) that directly apply
(usually 1 to 3), and note any goal-level tradeoffs. Delete unused examples
below -- this list is not a checklist:

-   [Community and culture](/docs/project/goals.md#community-and-culture)
-   [Language tools and ecosystem](/docs/project/goals.md#language-tools-and-ecosystem)
-   [Performance-critical software](/docs/project/goals.md#performance-critical-software)
-   [Software and language evolution](/docs/project/goals.md#software-and-language-evolution)
-   [Code that is easy to read, understand, and write](/docs/project/goals.md#code-that-is-easy-to-read-understand-and-write)
-   [Practical safety and testing mechanisms](/docs/project/goals.md#practical-safety-and-testing-mechanisms)
-   [Fast and scalable development](/docs/project/goals.md#fast-and-scalable-development)
-   [Modern OS platforms, hardware architectures, and environments](/docs/project/goals.md#modern-os-platforms-hardware-architectures-and-environments)
-   [Interoperability with and migration from existing C++ code](/docs/project/goals.md#interoperability-with-and-migration-from-existing-c-code)

## Alternatives considered

TODO: What real alternatives did you consider? In a `###` subsection titled
after each rejected alternative (or group of closely related variants), describe
the alternative, its tradeoffs (including costs of the chosen design it would
avoid), and why this proposal was preferred. Link to any alternatives settled in
other accepted proposals.
