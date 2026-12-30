---
name: Proposals
description:
    Instructions for writing, submitting, and managing Carbon evolution
    proposals.
---

# Proposals

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

## Overview

This skill provides instructions and best practices for working with proposals.
Only create a proposal when explicitly directed as part of the task.

Make sure to confirm the desired title for the proposal as that will govern the
filename.

AI assistants must not mutate GitHub state (see
[the GitHub CLI usage skill](/.agents/skills/github_cli/SKILL.md) and
[the GitHub issues skill](/.agents/skills/github_issues/SKILL.md)): ask the user
to run `./proposals/scripts/new_proposal.py`, file or label issues, and update
PR descriptions.

## Create a new proposal

1.  **Have the user create the draft PR**: Ask the user to run
    `./proposals/scripts/new_proposal.py "Title"`, which creates a branch,
    pushes, and opens a draft PR. If the user wants to draft locally before
    opening the PR, follow the manual setup steps in
    `proposals/scripts/template.md` instead of the script (which expects a clean
    working tree in Git and starts a new change from `trunk` in Jujutsu).
2.  **Proposal file**: The file will be named `proposals/p######-slug.md`,
    where `######` is the 6-digit zero-padded GitHub pull request number and
    `slug` is a slugified version of the proposal title.
3.  **Template**: Follow the structure in `proposals/scripts/template.md`,
    noting each section's `TODO` guidance. Remove template `TODO` placeholders
    and replace placeholder PR numbers (`####`, `p######`) -- including in
    living-doc `TODO` comments -- once the PR number is known.
4.  **Abstract and PR description**: Write a bulleted skeleton in the Abstract
    section -- including a clear statement that it is a skeleton to be used as a
    starting point for a human-authored abstract, along with any links likely to
    appear in it -- for the user to replace in their own words and apply as the
    PR description (see
    [Keep the PR description in sync with the abstract](#keep-the-pr-description-in-sync-with-the-abstract)).
5.  **Pre-review checks**: Run `prek run --files <files>` (or
    `./scripts/jj_prek.sh` in Jujutsu workspaces; see
    [the prek skill](/.agents/skills/prek/SKILL.md)) to verify proposal naming,
    update the table of contents, check markdown links and Google Developer
    Documentation style, and format with `rumdl`. After renaming or removing a
    living-doc heading or file, also run `prek run check-links -a` (or
    `./scripts/jj_prek.sh check-links -a`) to catch broken links from unchanged
    files.

> [!IMPORTANT] Do _not_ mark the PR ready for review. The user must have the
> opportunity to review the proposal produced before asking for any review.

## Writing style and best practices

-   **Skimmable**: Use
    [BLUF](<https://en.wikipedia.org/wiki/BLUF_(communication)>) (Bottom Line Up
    Front) or
    [Inverted Pyramid](<https://en.wikipedia.org/wiki/Inverted_pyramid_(journalism)>)
    style. Keep it brief, focused, and technical, without compressing phrasing
    so tightly that important words or qualifiers are lost (such as whether
    something is permitted versus required).
-   **Match existing proposal style**: Review [existing proposals](/proposals)
    (preferring more recent ones with higher numbers) to understand the expected
    style, wording, and nature of content to include.
-   **Omit sections that add nothing**: Not every proposal needs every template
    section. Omit Background when no separate upfront context is needed beyond
    Problem, and omit Details when Proposal already covers the complete change.
-   **Avoid redundant explanations across sections**: Do not repeat the same
    explanation or design summary across multiple sections without adding new
    information, beyond Abstract summarizing the proposal and Proposal
    summarizing Details (re-citing an issue or proposal where locally relevant
    is fine). Keep each section's content aligned with what its heading
    promises.
-   **Stay factual and use established terminology**: Use existing design-doc
    terms instead of coining near-synonyms, and verify claims about current
    behavior against the design docs, accepted proposals, or toolchain source.
    Distinguish adopted language design from current toolchain implementation
    status or unmerged proposals. Compare concretely with current proposals in
    the same area when relevant, but do not speculate about unproposed changes
    or include tangential discussion trivia that does not clarify the design.
-   **Check existing proposals and issues**: Before describing an area as
    undesigned future work or citing related work, use read-only `gh` commands
    to check open proposals (`proposal` label) and leads issues
    (`"leads question"` label) so existing proposals and discussions are cited
    accurately.
-   **Links and historical permanence**: Proposals are permanent historical
    records of a change; do not change the content of previously accepted
    proposals when superseding past decisions (update living documentation in a
    new proposal instead). However, if your living-doc changes break links in
    older proposals, repoint those broken links to `trunk` commit-SHA
    permalinks.
    -   Outside Abstract, link to current living docs using repository-relative
        paths (`/docs/...`, `/toolchain/docs/...`). For issues and proposals,
        follow
        [the language design style guide's linking rules](/docs/project/design_style_guide.md#linking):
        link to an issue or whole proposal using its GitHub URL
        (`[#123: title](https://github.com/carbon-language/carbon-lang/pull/123)`),
        and link to a specific section of an accepted proposal using its
        repository-relative path and anchor
        (`/proposals/p######-slug.md#section`). The one exception is a
        deferred-update `> **TODO:**` callout in living docs, which links to the
        proposal file (`/proposals/p######-slug.md`) per
        [the evolution process](/docs/project/evolution.md#what-goes-in-the-proposal-document).
    -   When referring to the pre-change state of a document that this PR
        modifies or removes, use a `trunk` commit-SHA permalink
        (`https://github.com/carbon-language/carbon-lang/blob/<trunk-sha>/...`)
        -- or quote the relevant text briefly _instead of_ linking -- so the
        reference remains accurate after merge and does not point to an unpushed
        local SHA or break link checks.
    -   When referencing another proposal that has not merged, link to its
        GitHub PR URL (never an unlanded `/proposals/p######-slug.md` path) and
        explicitly state its actual status (pending, deferred, or declined)
        rather than presenting it as adopted Carbon design.

## Background

The Background section provides the context a reader needs up front to
understand the problem and the proposed approach, such as directly relevant
prior proposals, design discussions, or prior art in other languages.

-   **Do not recap every Carbon feature the proposal uses**: It is a non-goal
    for Background to explain all existing Carbon language rules or prior
    proposals touched by the proposal. Summarize existing rules here only when
    they are the direct subject of the change or are needed up front to follow
    the problem and overall design; otherwise, link to them inline in the
    Proposal, Details, or Alternatives considered section where they apply.
-   **Group related background coherently**: Do not dump unrelated kinds of
    context -- such as existing language rules, toolchain implementation status,
    and prior art from other languages -- into a single unintroduced bullet
    list. Separate distinct topics into paragraphs, subsections, or cohesive
    lists introduced by a lead-in sentence that states what the items have in
    common.

## Proposal, Details, and living documentation

Keep a clean split between the proposal document (what is changing, why it is
changing, and why alternatives were rejected) and living documentation
(`/docs/design/`, `/docs/project/`, `/toolchain/docs/`, and similar) describing
the end-state design. Apply the update-versus-defer choice per affected document
or section -- a single PR can update some docs directly while deferring others.
Follow
[the evolution process](/docs/project/evolution.md#what-goes-in-the-proposal-document)
and, for `/docs/design/`,
[the language design style guide](/docs/project/design_style_guide.md):

-   **Updating living docs in the same PR (include when feasible)**: Put the
    complete end-state specification, including the key motivating rationale for
    its choices, in the relevant living doc, written in present tense and
    limited to what this proposal adopts (do not include unaccepted designs from
    other proposals). Keep the proposal focused on _what changes_ and concise
    pointers to the updated sections rather than duplicating that specification.
    Check affected docs for passages that become stale or superseded, and link
    back to the proposal from relevant Alternatives considered or References
    sections per
    [the language design style guide](/docs/project/design_style_guide.md#document-structure).
-   **Deferring doc updates**: For any affected document or section whose update
    is deferred to follow-up PRs, specify the proposed design in the proposal
    thoroughly enough to validate those PRs, and add granular `> **TODO:**`
    callouts close to each specific passage that needs updating (including
    placeholder documents if needed, rather than one vague file-level TODO),
    linking to the proposal file (for example, `> **TODO:** Document ... adopted
    in [#1234](/proposals/p001234-example.md)`). For pervasive changes across
    many documents, usually defer the doc edits and skip `TODO` callouts; ask
    the user to file a GitHub tracking issue and link it from the proposal.
-   **Future work and open questions**: Use an optional `## Future work` section
    for deferred follow-up directions (linking existing pending proposals or
    issues when they exist), not for permanent non-goals. Ask the user to factor
    substantive unresolved design questions into `"leads question"`-labeled
    GitHub issues per
    [the evolution process](/docs/project/evolution.md#open-questions) rather
    than leaving them unresolved only inside the proposal; if an open question
    remains while drafting, call it out explicitly and link any tracking issue.

## Rationale

The Rationale section connects the proposal's motivation back to Carbon's stated
goals and principles, rather than restating the full motivation from earlier
sections. Link directly to specific sections of
[`/docs/project/goals.md`](/docs/project/goals.md), documents in
[`/docs/project/principles`](/docs/project/principles), or area-specific goal
documents such as
[`/docs/design/generics/goals.md`](/docs/design/generics/goals.md) and
[`/docs/design/interoperability/philosophy_and_goals.md`](/docs/design/interoperability/philosophy_and_goals.md)
using repository-relative links.

-   **Include only goals and principles that directly apply**: Omit any goal
    that is largely irrelevant or only tangentially affected. Most proposals
    cite 1 to 3 goals or principles, and focused changes often cite just one.
    Even broad, cross-cutting proposals rarely cite more than 4 or 5.
-   **Cite principles directly when they fit best**: Principles such as
    `information_accumulation.md`, `low_context_sensitivity.md`, `one_way.md`,
    or `progressive_disclosure.md` can be cited alongside top-level goals or on
    their own when they best capture the motivation.
-   **Acknowledge meaningful goal-level tradeoffs**: When a proposal creates
    tension with or imposes a cost on a relevant goal, such as adding C++
    migration friction to improve readability or compile times, note that
    tradeoff alongside that goal instead of framing every cited goal as an
    unambiguous win. Do not include an unaffected goal merely to state that the
    proposal has no impact on it, unless avoiding a regression in that goal was
    an actual design constraint. Do not add a catch-all "known costs and
    tradeoffs" list in Rationale; document design behavior in Proposal, Details,
    or living docs, and design-choice tradeoffs in Alternatives considered.
-   **Keep it brief**: State how the proposal connects to each cited goal or
    principle in a sentence or two without restating detailed rules from the
    Problem, Proposal, or Details sections. Use either a concise bulleted list
    (optionally grouped by goals and principles) or 1 to 3 short paragraphs with
    inline links; brief prose is often cleaner when only one or two goals or
    principles apply.

> [!IMPORTANT] Do _not_ try to justify every goal listed in
> `proposals/scripts/template.md`. That list is a set of example links to choose
> from, not a checklist to complete. Skip irrelevant or unaffected goals rather
> than stretching to invent tenuous justifications.

## Alternatives considered and leads decisions

Most proposals involve meaningful alternatives; carefully document the real
alternatives considered and why each was not selected.

-   **Cover every real alternative, and only those**: Give each substantive
    choice the real alternatives it was chosen over, including minor ones raised
    in discussion or rejected early, and, when changing the current design,
    keeping the status quo if it represents a genuine tradeoff (such as avoiding
    complexity). Draw alternatives from the leads issue, design discussions,
    earlier proposals, or the user -- do _not_ invent synthetic or strawman
    options with no plausible advocates just to pad the section. If an
    alternative seems missing, ask the user rather than inventing one. If
    alternatives were settled elsewhere, note that briefly and link to the
    source when one exists; if there are none, say so in a sentence or omit the
    section.
-   **Be specific**: Don't be vague about any alternative or why it was
    rejected.
-   **Connect to goals or principles**: In addition to the Rationale section,
    one of the best rationale structures for rejecting an alternative connects
    that choice back to the relevant Carbon goals or principles.
-   **Frame around real tradeoffs**: Explain each alternative's genuine
    advantages and disadvantages without fabricating ones that do not exist.
    Specify _what_ the design does (including edge cases and caveats) in
    Proposal, Details, or the updated living documentation, and place _why_ a
    concrete cost of the chosen design was accepted in the subsection for the
    alternative that would avoid it.
-   **Where relevant, cite the leads issue** that decides against an
    alternative, in addition to summarizing the key points, tradeoffs, and
    rationale for the decision.

> [!IMPORTANT] Don't just list alternatives as bare bullets: create a `###`
> subsection for each alternative (or group of closely related variants, such as
> naming candidates) describing the alternative, its genuine advantages and
> disadvantages, and the core reason it was rejected.

## Building from a leads issue

Sometimes a proposal is specifically documenting and formalizing a decided leads
issue. When this is the case, carefully research that leads issue, reading the
original issue text and every comment on the issue. Also read any linked Google
documents, linked issues, examples, gists, or other supplemental information
cited.

-   **Summarize the leads issue**: Ensure you provide a high level summary of
    the _decided_ direction of the leads issue as the proposal.
-   **Capture and document** every key aspect of the decision made and factor
    that led to the decision. It is important that the proposal stands alone,
    and the leads issue is merely cited for context and history.
-   **Stay grounded**: Only include alternatives, rationale, and arguments based
    on what you find in the issue and related documents. No new information
    should be in the proposal.

Use read-only `gh` commands to query leads issues and inspect all comments
(`--comments`). Follow any mentioned links to gather more data. Refer to
[the GitHub CLI usage skill](/.agents/skills/github_cli/SKILL.md) and
[the GitHub issues skill](/.agents/skills/github_issues/SKILL.md) for detailed
instructions.

Ask the user to clarify any aspects of the leads issue that are unclear rather
than continuing to edit the proposal. If there are questions that you don't find
an answer to in the issue, ask this to the user and let them provide an answer
that you use as the basis of what to include.

## Examples are golden

Heavily leverage examples to illustrate both the specifics of the design and
what is changing. For rules that distinguish valid from invalid code, show both
accepted and rejected cases when useful, clearly marking the expected outcome in
comments. When updating living documentation in the same PR, put comprehensive
end-state and corner-case examples in the living doc and keep proposal examples
focused on illustrating the change or contrasting alternatives. Keep Carbon
snippets valid under current syntax except where explicitly illustrating an
error, historical syntax being replaced, proposed syntax, or a rejected
alternative; focus comments on what each part of the example illustrates.

## Keep the PR description in sync with the abstract

Because the Abstract is reproduced verbatim in the pull request description:

-   **Keep Abstract succinct and self-contained for GitHub**: Aim for a concise
    paragraph (or short summary), and avoid relative links (`/docs/...`,
    `p######-slug.md`), which do not resolve in GitHub PR descriptions. Use full
    GitHub URLs or plain text instead.
-   **Keep Abstract and PR description human-authored and in sync**: Per
    [Carbon's AI and LLM principles](/proposals/p007694-ai-and-llm-principles.md#communication-and-discussion-between-contributors-must-be-human-authored),
    PR descriptions are contributor communication that must be primarily
    human-authored, and the proposal Abstract becomes the PR description. When
    drafting a new proposal, write a bulleted skeleton in the Abstract section
    prefixed with a clear statement that it is a skeleton to be used as a
    starting point for a human-authored abstract (for example,
    `TODO: This is a skeleton to be used as a starting point for a human-authored abstract.`),
    including any links likely to be included (using full GitHub URLs rather
    than relative links), and help edit on request once the user writes the
    Abstract in their own words. Whenever the Abstract changes or differs from
    the PR description (excluding PR-only tags such as `Assisted-by:`), flag the
    mismatch and provide the synced PR description text for the user to review
    and apply.
-   **Include `Assisted-by:` in the PR description**: Make sure the PR
    description contains an `Assisted-by:` tag accurately identifying the AI
    tool used, and preserves any other PR-only tags at the end of the
    description that are not part of the Abstract.
