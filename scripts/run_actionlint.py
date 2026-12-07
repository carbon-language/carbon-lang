#!/usr/bin/env -S uv run --script

# /// script
# requires-python = ">=3.12"
# ///


"""Runs actionlint on GitHub workflow files, mainly for prek."""

__copyright__ = """
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import scripts_utils


def main() -> None:
    actionlint = scripts_utils.get_release(scripts_utils.Release.ACTIONLINT)
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / ".git").exists():
        # Does not return.
        os.execv(actionlint, [actionlint, *sys.argv[1:]])

    # actionlint requires a `.git` entry alongside `.github/workflows` to
    # detect the project root (ignoring `GIT_DIR` and `.jj`), which fails in
    # non-colocated jj workspaces. Run it from a temporary root with a dummy
    # `.git` directory and symlinks to the repo entries so workflow discovery
    # and local action checks still work without modifying the workspace.
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / ".git").mkdir()
        for entry in repo_root.iterdir():
            if entry.name == ".git":
                continue
            (tmp_path / entry.name).symlink_to(
                entry, target_is_directory=entry.is_dir()
            )
        result = subprocess.run([actionlint, *sys.argv[1:]], cwd=tmp_path)
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
