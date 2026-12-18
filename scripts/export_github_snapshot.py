#!/usr/bin/env python3
"""Exports Carbon governance issues and PRs from GitHub GraphQL to JSON.

Uses only the Python standard library so it can run directly on developer
workstations (via `gh api graphql` or `GITHUB_TOKEN`) and inside GitHub Actions
(`GITHUB_TOKEN`) without third-party dependencies.
"""

__copyright__ = """
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import dataclasses
import datetime
import functools
import http.client
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

JsonObject = dict[str, Any]
GraphQLRunner = Callable[[str, Mapping[str, Any]], JsonObject]

SCHEMA_VERSION = 1
DEFAULT_REPO = "carbon-language/carbon-lang"
DEFAULT_OUTPUT_PATH = "github_snapshot.json"
DEFAULT_ISSUE_LABELS: tuple[str, ...] = (
    "leads question",
    "needs design doc update",
    "design idea",
)
DEFAULT_PR_LABELS: tuple[str, ...] = (
    "proposal",
    "needs design doc update",
)
DEFAULT_PAGE_SIZE = 25
DEFAULT_PR_PAGE_SIZE = 10
DEFAULT_NESTED_PAGE_SIZE = 20
DEFAULT_FILE_MODE = 0o644
_GITHUB_API_HOST = "api.github.com"
_GITHUB_GRAPHQL_PATH = "/graphql"
_USER_AGENT = "carbon-design-index-exporter/1.0"
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_ADAPTIVE_HALVING_MARKERS: tuple[str, ...] = (
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
    "Something went wrong",
    "timed out",
)
_MAX_ATTEMPTS = 2
_INITIAL_BACKOFF_SECONDS = 2.0

_LABELS_QUERY = """
  query RepoLabels($owner: String!, $name: String!, $cursor: String) {
    repository(owner: $owner, name: $name) {
      labels(first: 100, after: $cursor) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          name
          description
          color
        }
      }
    }
  }
"""

_ISSUES_PAGE_QUERY = """
  query IssuesByLabel(
    $owner: String!,
    $name: String!,
    $label: String!,
    $pageSize: Int!,
    $nestedSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      issues(
        labels: [$label],
        states: [OPEN, CLOSED],
        first: $pageSize,
        after: $cursor,
        orderBy: {field: CREATED_AT, direction: ASC}
      ) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          number
          title
          url
          state
          stateReason
          createdAt
          updatedAt
          closedAt
          author {
            login
          }
          labels(first: 30) {
            nodes {
              name
            }
          }
          assignees(first: 20) {
            nodes {
              login
            }
          }
          milestone {
            title
            number
            state
          }
          body
          comments(first: $nestedSize) {
            totalCount
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              id
              url
              author {
                login
              }
              createdAt
              updatedAt
              isMinimized
              body
            }
          }
          timelineItems(
            first: $nestedSize,
            itemTypes: [
              CROSS_REFERENCED_EVENT,
              CLOSED_EVENT,
              LABELED_EVENT,
              UNLABELED_EVENT,
              REOPENED_EVENT
            ]
          ) {
            totalCount
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              __typename
              ... on CrossReferencedEvent {
                createdAt
                actor {
                  login
                }
                source {
                  __typename
                  ... on Issue {
                    number
                    title
                    state
                    url
                  }
                  ... on PullRequest {
                    number
                    title
                    state
                    mergedAt
                    url
                  }
                }
              }
              ... on ClosedEvent {
                createdAt
                stateReason
                actor {
                  login
                }
                closer {
                  __typename
                  ... on PullRequest {
                    number
                    title
                    mergedAt
                    url
                  }
                  ... on Commit {
                    oid
                    url
                  }
                }
              }
              ... on LabeledEvent {
                createdAt
                actor {
                  login
                }
                label {
                  name
                }
              }
              ... on UnlabeledEvent {
                createdAt
                actor {
                  login
                }
                label {
                  name
                }
              }
              ... on ReopenedEvent {
                createdAt
                stateReason
                actor {
                  login
                }
              }
            }
          }
        }
      }
    }
  }
"""

_ISSUE_COMMENTS_QUERY = """
  query IssueCommentsPage(
    $owner: String!,
    $name: String!,
    $number: Int!,
    $nestedSize: Int!,
    $cursor: String!
  ) {
    repository(owner: $owner, name: $name) {
      issue(number: $number) {
        comments(first: $nestedSize, after: $cursor) {
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            id
            url
            author {
              login
            }
            createdAt
            updatedAt
            isMinimized
            body
          }
        }
      }
    }
  }
"""

_ISSUE_TIMELINE_QUERY = """
  query IssueTimelinePage(
    $owner: String!,
    $name: String!,
    $number: Int!,
    $nestedSize: Int!,
    $cursor: String!
  ) {
    repository(owner: $owner, name: $name) {
      issue(number: $number) {
        timelineItems(
          first: $nestedSize,
          after: $cursor,
          itemTypes: [
            CROSS_REFERENCED_EVENT,
            CLOSED_EVENT,
            LABELED_EVENT,
            UNLABELED_EVENT,
            REOPENED_EVENT
          ]
        ) {
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            __typename
            ... on CrossReferencedEvent {
              createdAt
              actor {
                login
              }
              source {
                __typename
                ... on Issue {
                  number
                  title
                  state
                  url
                }
                ... on PullRequest {
                  number
                  title
                  state
                  mergedAt
                  url
                }
              }
            }
            ... on ClosedEvent {
              createdAt
              stateReason
              actor {
                login
              }
              closer {
                __typename
                ... on PullRequest {
                  number
                  title
                  mergedAt
                  url
                }
                ... on Commit {
                  oid
                  url
                }
              }
            }
            ... on LabeledEvent {
              createdAt
              actor {
                login
              }
              label {
                name
              }
            }
            ... on UnlabeledEvent {
              createdAt
              actor {
                login
              }
              label {
                name
              }
            }
            ... on ReopenedEvent {
              createdAt
              stateReason
              actor {
                login
              }
            }
          }
        }
      }
    }
  }
"""

_PRS_PAGE_QUERY = """
  query PullRequestsByLabel(
    $owner: String!,
    $name: String!,
    $label: String!,
    $pageSize: Int!,
    $nestedSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      pullRequests(
        labels: [$label],
        states: [OPEN, CLOSED, MERGED],
        first: $pageSize,
        after: $cursor,
        orderBy: {field: CREATED_AT, direction: ASC}
      ) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          number
          title
          url
          state
          isDraft
          createdAt
          updatedAt
          closedAt
          mergedAt
          author {
            login
          }
          mergedBy {
            login
          }
          mergeCommit {
            oid
          }
          labels(first: 30) {
            nodes {
              name
            }
          }
          milestone {
            title
            number
            state
          }
          body
          closingIssuesReferences(first: 20) {
            nodes {
              number
              title
              state
              url
            }
          }
          files(first: $nestedSize) {
            totalCount
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              path
              changeType
            }
          }
          comments(first: $nestedSize) {
            totalCount
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              id
              url
              author {
                login
              }
              createdAt
              updatedAt
              isMinimized
              body
            }
          }
          timelineItems(
            first: $nestedSize,
            itemTypes: [
              CROSS_REFERENCED_EVENT,
              CLOSED_EVENT,
              LABELED_EVENT,
              UNLABELED_EVENT,
              REOPENED_EVENT
            ]
          ) {
            totalCount
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              __typename
              ... on CrossReferencedEvent {
                createdAt
                actor {
                  login
                }
                source {
                  __typename
                  ... on Issue {
                    number
                    title
                    state
                    url
                  }
                  ... on PullRequest {
                    number
                    title
                    state
                    mergedAt
                    url
                  }
                }
              }
              ... on ClosedEvent {
                createdAt
                actor {
                  login
                }
              }
              ... on LabeledEvent {
                createdAt
                actor {
                  login
                }
                label {
                  name
                }
              }
              ... on UnlabeledEvent {
                createdAt
                actor {
                  login
                }
                label {
                  name
                }
              }
              ... on ReopenedEvent {
                createdAt
                actor {
                  login
                }
              }
            }
          }
        }
      }
    }
  }
"""

_PR_MINIMAL_PAGE_QUERY = """
  query PullRequestsMinimalByLabel(
    $owner: String!,
    $name: String!,
    $label: String!,
    $pageSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      pullRequests(
        labels: [$label],
        states: [OPEN, CLOSED, MERGED],
        first: $pageSize,
        after: $cursor,
        orderBy: {field: CREATED_AT, direction: ASC}
      ) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          number
          title
          url
          state
          isDraft
          createdAt
          updatedAt
          closedAt
          mergedAt
          author {
            login
          }
          mergedBy {
            login
          }
          mergeCommit {
            oid
          }
          labels(first: 30) {
            nodes {
              name
            }
          }
          milestone {
            title
            number
            state
          }
          body
          closingIssuesReferences(first: 20) {
            nodes {
              number
              title
              state
              url
            }
          }
        }
      }
    }
  }
"""

_PR_COMMENTS_QUERY = """
  query PullRequestCommentsPage(
    $owner: String!,
    $name: String!,
    $number: Int!,
    $nestedSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      pullRequest(number: $number) {
        comments(first: $nestedSize, after: $cursor) {
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            id
            url
            author {
              login
            }
            createdAt
            updatedAt
            isMinimized
            body
          }
        }
      }
    }
  }
"""

_PR_TIMELINE_QUERY = """
  query PullRequestTimelinePage(
    $owner: String!,
    $name: String!,
    $number: Int!,
    $nestedSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      pullRequest(number: $number) {
        timelineItems(
          first: $nestedSize,
          after: $cursor,
          itemTypes: [
            CROSS_REFERENCED_EVENT,
            CLOSED_EVENT,
            LABELED_EVENT,
            UNLABELED_EVENT,
            REOPENED_EVENT
          ]
        ) {
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            __typename
            ... on CrossReferencedEvent {
              createdAt
              actor {
                login
              }
              source {
                __typename
                ... on Issue {
                  number
                  title
                  state
                  url
                }
                ... on PullRequest {
                  number
                  title
                  state
                  mergedAt
                  url
                }
              }
            }
            ... on ClosedEvent {
              createdAt
              actor {
                login
              }
            }
            ... on LabeledEvent {
              createdAt
              actor {
                login
              }
              label {
                name
              }
            }
            ... on UnlabeledEvent {
              createdAt
              actor {
                login
              }
              label {
                name
              }
            }
            ... on ReopenedEvent {
              createdAt
              actor {
                login
              }
            }
          }
        }
      }
    }
  }
"""

_PR_FILES_QUERY = """
  query PullRequestFilesPage(
    $owner: String!,
    $name: String!,
    $number: Int!,
    $nestedSize: Int!,
    $cursor: String
  ) {
    repository(owner: $owner, name: $name) {
      pullRequest(number: $number) {
        files(first: $nestedSize, after: $cursor) {
          totalCount
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            path
            changeType
          }
        }
      }
    }
  }
"""


class GitHubExportError(RuntimeError):
    """A GitHub GraphQL export failure."""


@dataclasses.dataclass(frozen=True)
class ExportConfig:
    """Configuration for a GitHub governance snapshot export.

    Attributes:
      owner: GitHub repository owner login (e.g., 'carbon-language').
      repo_name: GitHub repository name (e.g., 'carbon-lang').
      issue_labels: Labels whose issues (open and closed) are exported.
      pr_labels: Labels whose pull requests (open, closed, merged) are exported.
      page_size: Number of top-level issues requested per GraphQL page.
      pr_page_size: Number of top-level PRs requested per GraphQL page.
      nested_page_size: Number of nested comments/events/files per GraphQL page.
      max_pr_files: Maximum changed file paths to collect per PR.
      verbose: Whether to emit progress updates to stderr.
    """

    owner: str
    repo_name: str
    issue_labels: tuple[str, ...] = DEFAULT_ISSUE_LABELS
    pr_labels: tuple[str, ...] = DEFAULT_PR_LABELS
    page_size: int = DEFAULT_PAGE_SIZE
    pr_page_size: int = DEFAULT_PR_PAGE_SIZE
    nested_page_size: int = DEFAULT_NESTED_PAGE_SIZE
    max_pr_files: int = 200
    verbose: bool = True


def parse_repo_slug(repo_slug: str) -> tuple[str, str]:
    """Splits and validates an 'owner/name' GitHub repository slug."""
    parts = repo_slug.strip().split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Repository must be in 'owner/name' format; got {repo_slug!r}"
        )
    return parts[0], parts[1]


def _extract_login(actor_node: Mapping[str, Any] | None) -> str | None:
    """Returns the actor login, or None when absent (e.g., ghost user)."""
    if not actor_node:
        return None
    login = actor_node.get("login")
    return str(login) if login else None


def _normalize_comment(raw_comment: Mapping[str, Any]) -> JsonObject:
    """Normalizes a GraphQL IssueComment node into a compact JSON record."""
    return {
        "id": raw_comment.get("id"),
        "url": raw_comment.get("url"),
        "author": _extract_login(raw_comment.get("author")),
        "created_at": raw_comment.get("createdAt"),
        "updated_at": raw_comment.get("updatedAt"),
        "is_minimized": bool(raw_comment.get("isMinimized", False)),
        "body": raw_comment.get("body") or "",
    }


def _normalize_timeline_event(
    raw_event: Mapping[str, Any] | None,
) -> JsonObject | None:
    """Normalizes a GraphQL timeline event node, or returns None if empty."""
    if not raw_event:
        return None
    event_type = raw_event.get("__typename")
    if not event_type:
        return None
    normalized: JsonObject = {
        "type": event_type,
        "created_at": raw_event.get("createdAt"),
        "actor": _extract_login(raw_event.get("actor")),
    }
    if event_type in ("LabeledEvent", "UnlabeledEvent"):
        label_node = raw_event.get("label") or {}
        normalized["label"] = label_node.get("name")
    elif event_type == "ClosedEvent":
        if "stateReason" in raw_event:
            normalized["state_reason"] = raw_event.get("stateReason")
        closer = raw_event.get("closer")
        if isinstance(closer, Mapping):
            closer_type = closer.get("__typename")
            if closer_type == "PullRequest":
                normalized["closer"] = {
                    "type": "PullRequest",
                    "number": closer.get("number"),
                    "title": closer.get("title"),
                    "merged_at": closer.get("mergedAt"),
                    "url": closer.get("url"),
                }
            elif closer_type == "Commit":
                normalized["closer"] = {
                    "type": "Commit",
                    "oid": closer.get("oid"),
                    "url": closer.get("url"),
                }
    elif event_type == "ReopenedEvent":
        if "stateReason" in raw_event:
            normalized["state_reason"] = raw_event.get("stateReason")
    elif event_type == "CrossReferencedEvent":
        source = raw_event.get("source")
        if isinstance(source, Mapping):
            normalized["source"] = {
                "type": source.get("__typename"),
                "number": source.get("number"),
                "title": source.get("title"),
                "state": source.get("state"),
                "merged_at": source.get("mergedAt"),
                "url": source.get("url"),
            }
    return normalized


def _normalize_milestone(
    milestone_node: Mapping[str, Any] | None,
) -> JsonObject | None:
    """Normalizes a GraphQL Milestone node, or returns None if unset."""
    if not milestone_node:
        return None
    return {
        "title": milestone_node.get("title"),
        "number": milestone_node.get("number"),
        "state": milestone_node.get("state"),
    }


def _check_graphql_payload(payload: Mapping[str, Any]) -> JsonObject:
    """Validates a parsed GraphQL response body and returns its data mapping."""
    errors = payload.get("errors")
    if errors:
        raise GitHubExportError(f"GitHub GraphQL returned errors: {errors}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise GitHubExportError(
            f"GitHub GraphQL response missing data object: {payload!r}"
        )
    return data


def _execute_https_graphql(
    query: str,
    variables: Mapping[str, Any],
    *,
    token: str,
    timeout_seconds: int = 45,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> JsonObject:
    """Executes a GraphQL query against api.github.com using stdlib HTTPS."""
    request_body = json.dumps({"query": query, "variables": variables}).encode(
        "utf-8"
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": _USER_AGENT,
    }
    backoff = _INITIAL_BACKOFF_SECONDS
    last_error: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        connection = http.client.HTTPSConnection(
            _GITHUB_API_HOST, timeout=timeout_seconds
        )
        try:
            connection.request(
                "POST", _GITHUB_GRAPHQL_PATH, body=request_body, headers=headers
            )
            response = connection.getresponse()
            raw_bytes = response.read()
        except (OSError, http.client.HTTPException) as exc:
            last_error = exc
            if attempt < _MAX_ATTEMPTS:
                sleep_fn(backoff)
                backoff *= 2
                continue
            raise GitHubExportError(
                f"HTTPS GraphQL request failed after {_MAX_ATTEMPTS} "
                f"attempts: {exc}"
            ) from exc
        finally:
            connection.close()

        if (
            response.status in _RETRYABLE_HTTP_STATUSES
            and attempt < _MAX_ATTEMPTS
        ):
            retry_after = response.getheader("Retry-After")
            delay = (
                float(retry_after)
                if retry_after and retry_after.isdigit()
                else backoff
            )
            sleep_fn(delay)
            backoff *= 2
            continue

        if response.status != 200:
            snippet = raw_bytes.decode("utf-8", errors="replace")[:400]
            raise GitHubExportError(
                f"HTTPS GraphQL request returned HTTP {response.status}: "
                f"{snippet}"
            )

        parsed = json.loads(raw_bytes.decode("utf-8"))
        return _check_graphql_payload(parsed)

    raise GitHubExportError(
        f"HTTPS GraphQL request exhausted retries: {last_error}"
    )


def _execute_gh_graphql(
    query: str,
    variables: Mapping[str, Any],
    *,
    gh_binary: str = "gh",
    timeout_seconds: int = 60,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> JsonObject:
    """Executes a GraphQL query via `gh api graphql --input -`."""
    request_body = json.dumps({"query": query, "variables": variables})
    backoff = _INITIAL_BACKOFF_SECONDS
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        completed = subprocess.run(
            [gh_binary, "api", "graphql", "--input", "-"],
            input=request_body,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if completed.returncode == 0:
            parsed = json.loads(completed.stdout)
            return _check_graphql_payload(parsed)

        stderr_text = completed.stderr.strip()
        is_transient = any(
            marker in stderr_text
            for marker in (
                "HTTP 502",
                "HTTP 503",
                "HTTP 504",
                "HTTP 429",
                "EOF",
            )
        )
        if is_transient and attempt < _MAX_ATTEMPTS:
            sleep_fn(backoff)
            backoff *= 2
            continue
        raise GitHubExportError(
            f"`gh api graphql` failed (exit {completed.returncode}): "
            f"{stderr_text}"
        )

    raise GitHubExportError("`gh api graphql` exhausted retries.")


def build_graphql_runner(
    transport: str,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> GraphQLRunner:
    """Returns a GraphQL execution callable for the requested transport."""
    if transport not in ("auto", "https", "gh"):
        raise ValueError(f"Unsupported transport: {transport!r}")

    active_env = os.environ if env is None else env
    token = (
        active_env.get("GITHUB_TOKEN")
        or active_env.get("GH_TOKEN")
        or active_env.get("GITHUB_ACCESS_TOKEN")
        or ""
    ).strip()

    if transport in ("auto", "https") and token:
        return functools.partial(_execute_https_graphql, token=token)
    if transport == "https":
        raise GitHubExportError(
            'Transport "https" requires GITHUB_TOKEN (or GH_TOKEN) in env.'
        )

    gh_binary = which_fn("gh")
    if gh_binary:
        return functools.partial(_execute_gh_graphql, gh_binary=gh_binary)
    if transport == "gh":
        raise GitHubExportError(
            'Transport "gh" requested, but `gh` CLI was not found on PATH.'
        )
    raise GitHubExportError(
        "No GitHub credentials found: set GITHUB_TOKEN/GH_TOKEN or install and "
        "authenticate `gh` (`gh auth login`)."
    )


def _paginate_nested(
    runner: GraphQLRunner,
    *,
    query: str,
    base_variables: Mapping[str, Any],
    container_key: str,
    field_key: str,
    initial_connection: Mapping[str, Any] | None,
    max_items: int | None = None,
) -> tuple[list[Any], bool]:
    """Collects all pages of a nested GraphQL connection.

    Args:
      runner: GraphQL query executor.
      query: Follow-up GraphQL query string accepting `$cursor`.
      base_variables: Fixed query variables (`owner`, `name`, `number`, etc.).
      container_key: Top-level repository field (`issue` or `pullRequest`).
      field_key: Nested connection field (`comments`, `timelineItems`, `files`).
      initial_connection: First page connection already fetched inline, or None.
      max_items: Optional upper cap on items collected; None means unlimited.

    Returns:
      Tuple of `(nodes, truncated)` where `truncated` is True only if
      `max_items` stopped pagination before `hasNextPage` became False.
    """
    if not initial_connection:
        return [], False
    nodes: list[Any] = [
        node
        for node in initial_connection.get("nodes") or []
        if node is not None
    ]
    page_info = initial_connection.get("pageInfo") or {}
    has_next = bool(page_info.get("hasNextPage"))
    cursor = page_info.get("endCursor")

    while has_next and cursor:
        if max_items is not None and len(nodes) >= max_items:
            return nodes[:max_items], True
        variables = dict(base_variables)
        variables["cursor"] = cursor
        data = runner(query, variables)
        container = (data.get("repository") or {}).get(container_key) or {}
        connection = container.get(field_key) or {}
        page_nodes = [
            node for node in connection.get("nodes") or [] if node is not None
        ]
        nodes.extend(page_nodes)
        page_info = connection.get("pageInfo") or {}
        has_next = bool(page_info.get("hasNextPage"))
        cursor = page_info.get("endCursor")

    if max_items is not None and len(nodes) > max_items:
        return nodes[:max_items], True
    return nodes, False


def _export_labels(
    runner: GraphQLRunner, config: ExportConfig
) -> list[JsonObject]:
    """Fetches all repository labels."""
    labels: list[JsonObject] = []
    cursor: str | None = None
    while True:
        data = runner(
            _LABELS_QUERY,
            {"owner": config.owner, "name": config.repo_name, "cursor": cursor},
        )
        connection = (data.get("repository") or {}).get("labels") or {}
        for node in connection.get("nodes") or []:
            if not node:
                continue
            labels.append(
                {
                    "name": node.get("name"),
                    "description": node.get("description") or "",
                    "color": node.get("color") or "",
                }
            )
        page_info = connection.get("pageInfo") or {}
        if not page_info.get("hasNextPage") or not page_info.get("endCursor"):
            break
        cursor = page_info["endCursor"]
    labels.sort(key=lambda item: str(item.get("name") or "").lower())
    return labels


def _is_adaptive_timeout_error(exc: GitHubExportError) -> bool:
    """Returns True if `exc` indicates a GitHub GraphQL backend timeout/502."""
    message = str(exc)
    return any(marker in message for marker in _ADAPTIVE_HALVING_MARKERS)


def _fetch_page_with_adaptive_halving(
    runner: GraphQLRunner,
    *,
    query: str,
    owner: str,
    repo_name: str,
    label: str,
    cursor: str | None,
    page_size: int,
    nested_size: int,
    kind_label: str,
    verbose: bool,
    minimal_query: str | None = None,
) -> tuple[JsonObject, bool]:
    """Executes a paginated query, halving page/nested sizes on HTTP 502/504.

    Args:
      runner: GraphQL query executor.
      query: Full page query accepting `$pageSize` and `$nestedSize`.
      owner: Repository owner.
      repo_name: Repository name.
      label: Label filter being paginated.
      cursor: GraphQL pagination cursor, or None for the first page.
      page_size: Initial top-level page size.
      nested_size: Initial inline nested connection page size.
      kind_label: Short label for stderr diagnostics (e.g., `'prs'`).
      verbose: Whether to print retry diagnostics to stderr.
      minimal_query: Optional fallback query without inline nested connections
        when even `page_size=1` times out on a single heavy item.

    Returns:
      Tuple of `(data, used_minimal_query)`.
    """
    cur_page = max(1, page_size)
    cur_nested = max(1, nested_size)
    while True:
        try:
            data = runner(
                query,
                {
                    "owner": owner,
                    "name": repo_name,
                    "label": label,
                    "pageSize": cur_page,
                    "nestedSize": cur_nested,
                    "cursor": cursor,
                },
            )
            return data, False
        except GitHubExportError as exc:
            if not _is_adaptive_timeout_error(exc):
                raise
            if cur_page > 1:
                cur_page = max(1, cur_page // 2)
                if verbose:
                    print(
                        f"[{kind_label}: {label}] timeout/502 at "
                        f"cursor={cursor!r}; retrying with "
                        f"page_size={cur_page}, nested_size={cur_nested}",
                        file=sys.stderr,
                    )
                continue
            if cur_nested > 5:
                cur_nested = max(5, cur_nested // 2)
                if verbose:
                    print(
                        f"[{kind_label}: {label}] timeout/502 at page_size=1; "
                        f"retrying with nested_size={cur_nested}",
                        file=sys.stderr,
                    )
                continue
            if minimal_query is not None:
                if verbose:
                    print(
                        f"[{kind_label}: {label}] falling back to minimal "
                        f"metadata query at cursor={cursor!r} (page_size=1)",
                        file=sys.stderr,
                    )
                data = runner(
                    minimal_query,
                    {
                        "owner": owner,
                        "name": repo_name,
                        "label": label,
                        "pageSize": 1,
                        "cursor": cursor,
                    },
                )
                return data, True
            raise


def _fetch_nested_from_scratch(
    runner: GraphQLRunner,
    *,
    query: str,
    base_variables: Mapping[str, Any],
    container_key: str,
    field_key: str,
    max_items: int | None = None,
) -> tuple[list[Any], int, bool]:
    """Fetches a nested connection from cursor=None (minimal fallback)."""
    variables = dict(base_variables)
    variables["cursor"] = None
    data = runner(query, variables)
    container = (data.get("repository") or {}).get(container_key) or {}
    first_conn = container.get(field_key) or {}
    total_count = int(first_conn.get("totalCount", 0))
    nodes, truncated = _paginate_nested(
        runner,
        query=query,
        base_variables=base_variables,
        container_key=container_key,
        field_key=field_key,
        initial_connection=first_conn,
        max_items=max_items,
    )
    return nodes, total_count or len(nodes), truncated


def _export_issues(
    runner: GraphQLRunner, config: ExportConfig
) -> list[JsonObject]:
    """Fetches and deduplicates issues matching any configured issue label."""
    issues_by_number: dict[int, JsonObject] = {}
    for label in config.issue_labels:
        cursor: str | None = None
        fetched_for_label = 0
        while True:
            data, _ = _fetch_page_with_adaptive_halving(
                runner,
                query=_ISSUES_PAGE_QUERY,
                owner=config.owner,
                repo_name=config.repo_name,
                label=label,
                cursor=cursor,
                page_size=config.page_size,
                nested_size=config.nested_page_size,
                kind_label="issues",
                verbose=config.verbose,
            )
            connection = (data.get("repository") or {}).get("issues") or {}
            total_count = connection.get("totalCount", 0)
            raw_nodes = connection.get("nodes") or []
            fetched_for_label += len(raw_nodes)
            if config.verbose:
                print(
                    f"[issues: {label}] fetched "
                    f"{fetched_for_label}/{total_count}",
                    file=sys.stderr,
                )

            for raw_issue in raw_nodes:
                if not raw_issue:
                    continue
                number = int(raw_issue["number"])
                if number in issues_by_number:
                    continue
                nested_vars = {
                    "owner": config.owner,
                    "name": config.repo_name,
                    "number": number,
                    "nestedSize": config.nested_page_size,
                }
                raw_comments, _ = _paginate_nested(
                    runner,
                    query=_ISSUE_COMMENTS_QUERY,
                    base_variables=nested_vars,
                    container_key="issue",
                    field_key="comments",
                    initial_connection=raw_issue.get("comments"),
                )
                raw_timeline, _ = _paginate_nested(
                    runner,
                    query=_ISSUE_TIMELINE_QUERY,
                    base_variables=nested_vars,
                    container_key="issue",
                    field_key="timelineItems",
                    initial_connection=raw_issue.get("timelineItems"),
                )
                normalized_timeline = [
                    ev
                    for raw_ev in raw_timeline
                    if (ev := _normalize_timeline_event(raw_ev)) is not None
                ]
                issues_by_number[number] = {
                    "number": number,
                    "title": raw_issue.get("title") or "",
                    "url": raw_issue.get("url") or "",
                    "state": raw_issue.get("state") or "",
                    "state_reason": raw_issue.get("stateReason"),
                    "created_at": raw_issue.get("createdAt"),
                    "updated_at": raw_issue.get("updatedAt"),
                    "closed_at": raw_issue.get("closedAt"),
                    "author": _extract_login(raw_issue.get("author")),
                    "labels": sorted(
                        str(lbl["name"])
                        for lbl in (raw_issue.get("labels") or {}).get("nodes")
                        or []
                        if lbl and lbl.get("name")
                    ),
                    "assignees": sorted(
                        str(user["login"])
                        for user in (raw_issue.get("assignees") or {}).get(
                            "nodes"
                        )
                        or []
                        if user and user.get("login")
                    ),
                    "milestone": _normalize_milestone(
                        raw_issue.get("milestone")
                    ),
                    "body": raw_issue.get("body") or "",
                    "comments": [_normalize_comment(c) for c in raw_comments],
                    "timeline": normalized_timeline,
                }

            page_info = connection.get("pageInfo") or {}
            if not page_info.get("hasNextPage") or not page_info.get(
                "endCursor"
            ):
                break
            cursor = page_info["endCursor"]

    return [issues_by_number[num] for num in sorted(issues_by_number)]


def _export_pull_requests(
    runner: GraphQLRunner, config: ExportConfig
) -> list[JsonObject]:
    """Fetches and deduplicates all PRs matching any configured PR label."""
    prs_by_number: dict[int, JsonObject] = {}
    for label in config.pr_labels:
        cursor: str | None = None
        fetched_for_label = 0
        while True:
            data, used_minimal = _fetch_page_with_adaptive_halving(
                runner,
                query=_PRS_PAGE_QUERY,
                owner=config.owner,
                repo_name=config.repo_name,
                label=label,
                cursor=cursor,
                page_size=config.pr_page_size,
                nested_size=config.nested_page_size,
                kind_label="prs",
                verbose=config.verbose,
                minimal_query=_PR_MINIMAL_PAGE_QUERY,
            )
            connection = (data.get("repository") or {}).get(
                "pullRequests"
            ) or {}
            total_count = connection.get("totalCount", 0)
            raw_nodes = connection.get("nodes") or []
            fetched_for_label += len(raw_nodes)
            if config.verbose:
                print(
                    f"[prs: {label}] fetched {fetched_for_label}/{total_count}",
                    file=sys.stderr,
                )

            for raw_pr in raw_nodes:
                if not raw_pr:
                    continue
                number = int(raw_pr["number"])
                if number in prs_by_number:
                    continue
                nested_vars = {
                    "owner": config.owner,
                    "name": config.repo_name,
                    "number": number,
                    "nestedSize": config.nested_page_size,
                }
                if used_minimal:
                    raw_comments, _, _ = _fetch_nested_from_scratch(
                        runner,
                        query=_PR_COMMENTS_QUERY,
                        base_variables=nested_vars,
                        container_key="pullRequest",
                        field_key="comments",
                    )
                    raw_timeline, _, _ = _fetch_nested_from_scratch(
                        runner,
                        query=_PR_TIMELINE_QUERY,
                        base_variables=nested_vars,
                        container_key="pullRequest",
                        field_key="timelineItems",
                    )
                    raw_files, files_total_count, files_truncated = (
                        _fetch_nested_from_scratch(
                            runner,
                            query=_PR_FILES_QUERY,
                            base_variables=nested_vars,
                            container_key="pullRequest",
                            field_key="files",
                            max_items=config.max_pr_files,
                        )
                    )
                else:
                    raw_comments, _ = _paginate_nested(
                        runner,
                        query=_PR_COMMENTS_QUERY,
                        base_variables=nested_vars,
                        container_key="pullRequest",
                        field_key="comments",
                        initial_connection=raw_pr.get("comments"),
                    )
                    raw_timeline, _ = _paginate_nested(
                        runner,
                        query=_PR_TIMELINE_QUERY,
                        base_variables=nested_vars,
                        container_key="pullRequest",
                        field_key="timelineItems",
                        initial_connection=raw_pr.get("timelineItems"),
                    )
                    files_connection = raw_pr.get("files") or {}
                    raw_files, files_truncated = _paginate_nested(
                        runner,
                        query=_PR_FILES_QUERY,
                        base_variables=nested_vars,
                        container_key="pullRequest",
                        field_key="files",
                        initial_connection=files_connection,
                        max_items=config.max_pr_files,
                    )
                    files_total_count = files_connection.get(
                        "totalCount", len(raw_files)
                    )
                normalized_timeline = [
                    ev
                    for raw_ev in raw_timeline
                    if (ev := _normalize_timeline_event(raw_ev)) is not None
                ]
                closing_issues = [
                    {
                        "number": ref.get("number"),
                        "title": ref.get("title"),
                        "state": ref.get("state"),
                        "url": ref.get("url"),
                    }
                    for ref in (
                        raw_pr.get("closingIssuesReferences") or {}
                    ).get("nodes")
                    or []
                    if ref
                ]
                merge_commit = raw_pr.get("mergeCommit") or {}
                prs_by_number[number] = {
                    "number": number,
                    "title": raw_pr.get("title") or "",
                    "url": raw_pr.get("url") or "",
                    "state": raw_pr.get("state") or "",
                    "is_draft": bool(raw_pr.get("isDraft", False)),
                    "created_at": raw_pr.get("createdAt"),
                    "updated_at": raw_pr.get("updatedAt"),
                    "closed_at": raw_pr.get("closedAt"),
                    "merged_at": raw_pr.get("mergedAt"),
                    "author": _extract_login(raw_pr.get("author")),
                    "merged_by": _extract_login(raw_pr.get("mergedBy")),
                    "merge_commit_oid": merge_commit.get("oid"),
                    "labels": sorted(
                        str(lbl["name"])
                        for lbl in (raw_pr.get("labels") or {}).get("nodes")
                        or []
                        if lbl and lbl.get("name")
                    ),
                    "milestone": _normalize_milestone(raw_pr.get("milestone")),
                    "body": raw_pr.get("body") or "",
                    "closing_issues": closing_issues,
                    "files": [
                        {
                            "path": file_node.get("path"),
                            "change_type": file_node.get("changeType"),
                        }
                        for file_node in raw_files
                    ],
                    "files_total_count": files_total_count,
                    "files_truncated": files_truncated,
                    "comments": [_normalize_comment(c) for c in raw_comments],
                    "timeline": normalized_timeline,
                }

            page_info = connection.get("pageInfo") or {}
            if not page_info.get("hasNextPage") or not page_info.get(
                "endCursor"
            ):
                break
            cursor = page_info["endCursor"]

    return [prs_by_number[num] for num in sorted(prs_by_number)]


def export_snapshot(
    runner: GraphQLRunner,
    config: ExportConfig,
    *,
    now_fn: Callable[[], datetime.datetime] | None = None,
) -> JsonObject:
    """Exports labels, governance issues, and proposal PRs as a JSON object."""
    timestamp_dt = (
        now_fn()
        if now_fn is not None
        else datetime.datetime.now(datetime.timezone.utc)
    )
    exported_at = timestamp_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    labels = _export_labels(runner, config)
    issues = _export_issues(runner, config)
    pull_requests = _export_pull_requests(runner, config)
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": exported_at,
        "repository": f"{config.owner}/{config.repo_name}",
        "issue_labels": list(config.issue_labels),
        "pr_labels": list(config.pr_labels),
        "counts": {
            "labels": len(labels),
            "issues": len(issues),
            "pull_requests": len(pull_requests),
        },
        "labels": labels,
        "issues": issues,
        "pull_requests": pull_requests,
    }


def write_snapshot_atomic(
    snapshot: Mapping[str, Any],
    output_path: pathlib.Path,
    *,
    file_mode: int = DEFAULT_FILE_MODE,
) -> None:
    """Writes snapshot JSON atomically via a same-directory temporary file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(snapshot, indent=2, sort_keys=False) + "\n"
    temp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = pathlib.Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.chmod(temp_path, file_mode)
        os.replace(temp_path, output_path)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export Carbon GitHub issues and proposal PRs via GraphQL into a "
            "single JSON snapshot."
        )
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=(
            f"GitHub repository in owner/name format (default: {DEFAULT_REPO})."
        ),
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT_PATH,
        help=(
            'Destination JSON path, or "-" for stdout '
            f"(default: {DEFAULT_OUTPUT_PATH})."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "gh", "https"),
        default="auto",
        help=(
            "GraphQL transport: auto (GITHUB_TOKEN/GH_TOKEN HTTPS if set, else "
            "gh CLI), gh, or https."
        ),
    )
    parser.add_argument(
        "--issue-label",
        dest="issue_labels",
        action="append",
        help="Issue label to export (repeatable; overrides defaults).",
    )
    parser.add_argument(
        "--pr-label",
        dest="pr_labels",
        action="append",
        help="Pull request label to export (repeatable; overrides defaults).",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=DEFAULT_PAGE_SIZE,
        help=(
            f"Top-level issue GraphQL page size (default: {DEFAULT_PAGE_SIZE})."
        ),
    )
    parser.add_argument(
        "--pr-page-size",
        type=int,
        default=DEFAULT_PR_PAGE_SIZE,
        help=(
            "Top-level pull request GraphQL page size "
            f"(default: {DEFAULT_PR_PAGE_SIZE})."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages on stderr.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    owner, repo_name = parse_repo_slug(args.repo)
    config = ExportConfig(
        owner=owner,
        repo_name=repo_name,
        issue_labels=tuple(args.issue_labels or DEFAULT_ISSUE_LABELS),
        pr_labels=tuple(args.pr_labels or DEFAULT_PR_LABELS),
        page_size=args.page_size,
        pr_page_size=args.pr_page_size,
        verbose=not args.quiet,
    )
    runner = build_graphql_runner(args.transport)
    snapshot = export_snapshot(runner, config)
    if args.out == "-":
        sys.stdout.write(json.dumps(snapshot, indent=2) + "\n")
    else:
        out_path = pathlib.Path(args.out)
        write_snapshot_atomic(snapshot, out_path)
        if config.verbose:
            counts = snapshot["counts"]
            print(
                f"Wrote {out_path} ({counts['issues']} issues, "
                f"{counts['pull_requests']} PRs, {counts['labels']} labels).",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
