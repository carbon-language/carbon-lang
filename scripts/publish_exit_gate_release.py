#!/usr/bin/env -S uv run --script

# /// script
# requires-python = ">=3.12"
# ///


"""Stages a Carbon release tarball in Artifact Registry and triggers Exit Gate.

Uploads the built release archive to the project's Google Artifact Registry
generic repository and writes a version-scoped JSON manifest to GCS so Google's
OSS Exit Gate publishes the corresponding GitHub Release asynchronously.
"""

__copyright__ = """
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_GCP_PROJECT = "oss-exit-gate-prod"
_AR_LOCATION = "us"
_AR_REPOSITORY = "carbon-lang--githubreleases"
_PACKAGE_NAME = "carbon-lang"
_MANIFEST_BUCKET = (
    "gs://oss-exit-gate-prod-projects-bucket/"
    "carbon-lang/githubreleases/manifests"
)


@dataclass(frozen=True)
class _ReleaseConfig:
    artifact: Path
    commit: str
    is_draft: bool
    is_latest: bool
    is_prerelease: bool
    name: str
    run_attempt: str
    run_id: str
    tag: str
    version: str


def _parse_args(argv: Sequence[str] | None = None) -> _ReleaseConfig:
    """Parses and validates command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        required=True,
        help="Path to the release tarball to upload.",
    )
    parser.add_argument(
        "--commit",
        required=True,
        help="Full 40-character commit SHA for the release tag.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Human-readable GitHub Release title.",
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="Git tag name to publish (for example, v0.0.0-0.nightly...).",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="Release version string used to version the staged package.",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="GitHub Actions run ID used for unique manifest naming.",
    )
    parser.add_argument(
        "--run-attempt",
        required=True,
        help="GitHub Actions run attempt used for unique manifest naming.",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Create the GitHub Release as a draft.",
    )
    parser.add_argument(
        "--prerelease",
        action="store_true",
        help="Mark the GitHub Release as a prerelease.",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Mark the GitHub Release as latest (invalid with draft or "
        "prerelease).",
    )
    ns = parser.parse_args(argv)

    config = _ReleaseConfig(
        artifact=Path(str(ns.artifact)),
        commit=str(ns.commit),
        is_draft=bool(ns.draft),
        is_latest=bool(ns.latest),
        is_prerelease=bool(ns.prerelease),
        name=str(ns.name),
        run_attempt=str(ns.run_attempt),
        run_id=str(ns.run_id),
        tag=str(ns.tag),
        version=str(ns.version),
    )

    if not config.artifact.is_file() or config.artifact.stat().st_size == 0:
        parser.error(f"Artifact must be a non-empty file: {config.artifact}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", config.commit):
        parser.error(
            f"--commit must be a 40-character hex SHA, got: {config.commit!r}"
        )
    if config.is_latest and (config.is_draft or config.is_prerelease):
        parser.error("--latest cannot be combined with --draft or --prerelease")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", config.run_id):
        parser.error(f"Invalid --run-id: {config.run_id!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", config.run_attempt):
        parser.error(f"Invalid --run-attempt: {config.run_attempt!r}")
    if not config.tag or not config.name:
        parser.error("--tag and --name must be non-empty")
    return config


def _sanitize_ar_version(version: str) -> str:
    """Normalizes a version string to match Artifact Registry constraints."""
    normalized = re.sub(r"[+/]", "-", version.strip().lower())
    normalized = re.sub(r"[^a-z0-9._-]", "-", normalized)
    normalized = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", normalized)
    if not normalized:
        raise ValueError(f"Version {version!r} is empty after normalization.")
    return normalized


def _run_gcloud(args: Sequence[str]) -> None:
    """Runs a gcloud subcommand, raising on failure."""
    subprocess.run(["gcloud", *args], check=True)


def _list_resource_names(args: Sequence[str]) -> list[str]:
    """Returns the `name` fields from a JSON-formatted gcloud list command."""
    result = subprocess.run(
        ["gcloud", *args, "--format=json"],
        check=True,
        capture_output=True,
        text=True,
    )
    raw = result.stdout.strip()
    if not raw:
        return []
    items = json.loads(raw)
    if not isinstance(items, list):
        raise RuntimeError(f"Unexpected gcloud JSON response: {raw!r}")
    names: list[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str):
                names.append(name)
    return names


def _delete_existing_version(pkg_version: str) -> None:
    """Deletes a prior staged copy of `pkg_version` in Artifact Registry.

    OSS Exit Gate removes staged artifacts automatically after a successful
    publish, but keeps them in Artifact Registry when a prior run fails or is
    abandoned so the release can be retried. Clearing an existing entry for this
    exact version prevents upload conflicts when re-running a failed release for
    the same day/version, without interfering with any other in-flight release.
    Combined with `publish_all: false` in the manifest, stale artifacts left
    behind by earlier failed versions are also never published.
    """
    repo_args = [
        f"--project={_GCP_PROJECT}",
        f"--location={_AR_LOCATION}",
        f"--repository={_AR_REPOSITORY}",
    ]
    packages = _list_resource_names(
        ["artifacts", "packages", "list", *repo_args]
    )
    pkg_suffix = f"/packages/{_PACKAGE_NAME}"
    if not any(p == _PACKAGE_NAME or p.endswith(pkg_suffix) for p in packages):
        return

    versions = _list_resource_names(
        [
            "artifacts",
            "versions",
            "list",
            *repo_args,
            f"--package={_PACKAGE_NAME}",
        ]
    )
    ver_suffix = f"/versions/{pkg_version}"
    if not any(v == pkg_version or v.endswith(ver_suffix) for v in versions):
        return

    _run_gcloud(
        [
            "artifacts",
            "versions",
            "delete",
            pkg_version,
            *repo_args,
            f"--package={_PACKAGE_NAME}",
            "--quiet",
        ]
    )


def _build_manifest(
    config: _ReleaseConfig, pkg_version: str
) -> dict[str, object]:
    """Builds a version-scoped OSS Exit Gate GitHub Releases manifest."""
    return {
        "publish_all": False,
        "publishing_groups": [
            {"packages": [{"name": _PACKAGE_NAME, "version": pkg_version}]}
        ],
        "registry_config": {
            "github_releases": {
                "name": config.name,
                "tag": config.tag,
                "commit": config.commit,
                "is_latest": config.is_latest,
                "is_draft": config.is_draft,
                "is_prerelease": config.is_prerelease,
            }
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    config = _parse_args(argv)
    pkg_version = _sanitize_ar_version(config.version)

    _delete_existing_version(pkg_version)

    temp_root = os.environ.get("RUNNER_TEMP") or None
    # TemporaryDirectory uses mode 0o700 and cleans up both the staged tarball
    # copy and manifest on exit.
    with tempfile.TemporaryDirectory(
        prefix="exit-gate-stage-", dir=temp_root
    ) as tmp:
        tmp_path = Path(tmp)
        stage_dir = tmp_path / "artifacts"
        stage_dir.mkdir(mode=0o700)
        shutil.copy2(config.artifact, stage_dir / config.artifact.name)

        _run_gcloud(
            [
                "artifacts",
                "generic",
                "upload",
                f"--project={_GCP_PROJECT}",
                f"--location={_AR_LOCATION}",
                f"--repository={_AR_REPOSITORY}",
                f"--package={_PACKAGE_NAME}",
                f"--version={pkg_version}",
                f"--source-directory={stage_dir}",
            ]
        )

        manifest_name = (
            f"manifest-{pkg_version}-{config.run_id}-{config.run_attempt}.json"
        )
        manifest_path = tmp_path / manifest_name
        manifest = _build_manifest(config, pkg_version)
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        _run_gcloud(
            [
                "storage",
                "cp",
                "--if-generation-match=0",
                str(manifest_path),
                f"{_MANIFEST_BUCKET}/{manifest_name}",
            ]
        )


if __name__ == "__main__":
    main()
