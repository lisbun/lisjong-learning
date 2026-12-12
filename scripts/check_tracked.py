"""Check the Git index before commit and in CI. Never print a path or match."""

import re
import subprocess
import sys

SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    rb"|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"
    rb"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    rb"|(?i:\b(?:api[_-]?key|access[_-]?token|token|password|secret)[\"']?"
    rb"\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{12,})"
    rb"|(?i:\bbearer\s+[A-Za-z0-9_./+=-]{16,})"
)


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def check():
    if git("rev-parse", "--show-prefix").strip():
        sys.exit("Run this check at the repository root.")
    if git("diff", "--name-only", "-z", "--", ".gitignore", ":(glob)**/.gitignore"):
        sys.exit("Blocked: stage or restore .gitignore changes before checking.")
    if git("-c", "core.ignoreCase=true", "ls-files", "-ci", "-z", "--exclude-per-directory=.gitignore"):
        sys.exit("Blocked: the index contains an ignored file.")
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        info, path = entry.split(b"\t", 1)
        mode, oid, stage = info.split()
        if mode not in (b"100644", b"100755") or stage != b"0":
            sys.exit("Blocked: non-regular or unmerged entry.")
        data = git("cat-file", "blob", oid.decode("ascii"))
        if b"\0" in data or data.startswith(b"version https://git-lfs.github.com/spec/"):
            sys.exit("Blocked: binary or LFS pointer.")
        if SECRET.search(path) or SECRET.search(data):
            sys.exit("Blocked: possible credential. Stop and review privately.")


if __name__ == "__main__":
    try:
        check()
    except (OSError, subprocess.CalledProcessError, ValueError):
        sys.exit("Blocked: could not inspect the Git index.")
