#!/usr/bin/env python3
"""Utility to delete generated keypoints output.

Default target: <repo-root>/data/keypoints

Features:
- Safe by default: performs a dry-run unless --yes is provided.
- Accepts --path to override target directory.
- Verifies target lives under the repository directory to avoid accidental deletes.
- Printed summary of removed files/directories.

Usage examples:
  # dry-run (default)
  python tools/asl-pipeline/scripts/clean_keypoints.py

  # actually delete without prompt
  python tools/asl-pipeline/scripts/clean_keypoints.py --yes

  # delete a custom path (will still validate it's inside the repo)
  python tools/asl-pipeline/scripts/clean_keypoints.py --path data/keypoints --yes
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def repo_root() -> Path:
    # assume this script lives in tools/asl-pipeline/scripts/ and repo root is three parents up
    return (Path(__file__).resolve().parent.parent.parent.parent)


def is_safe_to_remove(target: Path, repo: Path) -> bool:
    try:
        # ensure target is inside repo
        repo = repo.resolve()
        target = target.resolve()
        return os.path.commonpath([str(repo)]) == os.path.commonpath([str(repo), str(target)])
    except Exception:
        return False


def confirm(prompt: str) -> bool:
    try:
        resp = input(prompt + ' [y/N]: ').strip().lower()
        return resp == 'y' or resp == 'yes'
    except KeyboardInterrupt:
        return False


def remove_target(target: Path) -> int:
    """Remove target directory (recursively). Returns number of top-level entries removed (files/dirs)."""
    if not target.exists():
        print(f"Target does not exist: {target}")
        return 0

    # count total top-level children to report
    if target.is_dir():
        entries = list(target.iterdir())
    else:
        entries = [target]

    # perform removal
    try:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return len(entries)
    except Exception as e:
        print(f"Error removing {target}: {e}")
        return -1


def main(argv=None):
    p = argparse.ArgumentParser(description="Delete generated keypoints output (safe defaults).")
    p.add_argument('--path', '-p', default=None, help='Target path to delete (relative to repo root or absolute). Defaults to data/keypoints')
    p.add_argument('--yes', '-y', action='store_true', help='Skip confirmation and perform deletion')
    p.add_argument('--dry-run', action='store_true', default=False, help='Show what would be deleted but do not delete')
    args = p.parse_args(argv)

    repo = repo_root()
    default_target = repo / 'data' / 'keypoints'
    target = Path(args.path) if args.path else default_target
    if not target.is_absolute():
        target = (repo / target).resolve()

    print(f"Repository root: {repo}")
    print(f"Resolved target   : {target}")

    if not is_safe_to_remove(target, repo):
        print("Refusing to remove: target is outside the repository or path could not be validated.")
        sys.exit(2)

    if not target.exists():
        print("Target does not exist; nothing to do.")
        return 0

    # show summary
    if target.is_dir():
        children = list(target.iterdir())
        print(f"Target is a directory with {len(children)} top-level entries:")
        for c in children[:50]:
            print(f"  - {c.name}")
        if len(children) > 50:
            print(f"  ... and {len(children)-50} more entries")
    else:
        print(f"Target is a file: {target.name}")

    if args.dry_run:
        print("Dry-run: no changes will be made.")
        return 0

    if not args.yes:
        ok = confirm(f"Delete '{target}' and all its contents?")
        if not ok:
            print('Aborted by user.')
            return 1

    n = remove_target(target)
    if n >= 0:
        print(f"Removed target: {target} (top-level entries removed: {n})")
        return 0
    else:
        print("Removal failed; see message above.")
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
