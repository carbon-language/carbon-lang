# Gemini & AI Assistant Guide for Carbon

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

This document provides high-density technical context for AI assistants
contributing to the Carbon Language project.

## General instructions

-   **Communication**: Be concise, professional, and technical. Use GitHub-style
    markdown.
-   **Verification**: Always run relevant tests.

## Bazel usage

> [!IMPORTANT] Always use `bazelisk` instead of `bazel` for all commands in the
> Carbon project. Refer to the
> [Bazel usage skill](/.agents/skills/bazel/SKILL.md) for detailed instructions.

## Version control

> [!IMPORTANT] Never rewrite the history of commits in any pull request that has
> been sent for review or has received review comments (including a draft PR
> that already has comments), or commits shared with another author's dependent
> PR. Reviewers track a PR by its commits, and rewriting them discards their
> in-progress review. Unreviewed draft PRs with no comments -- including a stack
> of unreviewed draft PRs by the same author when all affected PRs are updated
> together -- are not covered by this ban, though you must still ask before
> rewriting history in any case. Refer to the
> [Jujutsu (jj) usage skill](/.agents/skills/jj/SKILL.md) for details.
