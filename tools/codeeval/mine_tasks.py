#!/usr/bin/env python3
"""Mine coding-eval tasks (roadmap 7.20.1) from local git repos, SWE-bench style.

A candidate is a non-merge "fix" commit that changes both implementation and test
files. It becomes a task only if, on a fresh export of the parent commit with the
commit's TEST files laid over it, the tests FAIL, and with the commit's
implementation files laid over as well they PASS (fail-to-pass, verified by
running them). Repositories are only read (git archive / git show).

The task file stores repo paths relative to --root plus commit hashes, never code.

Usage:
  mine_tasks.py --root ~/src --repo app-a --repo app-b --out tasks.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

TEST_RE = re.compile(r"(^|/)(tests?|__tests__|spec)/|\.(test|spec)\.[cm]?[jt]sx?$")
CODE_RE = re.compile(r"\.[cm]?[jt]sx?$")
MAX_CODE_FILES = 3
MAX_CODE_LINES = 80


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def runner_for(repo):
    """Test command prefix for the repo's own runner (single-package repos only)."""
    try:
        pkg = json.load(open(os.path.join(repo, "package.json")))
    except (OSError, ValueError):
        return None
    if pkg.get("workspaces"):
        return None
    test = (pkg.get("scripts") or {}).get("test", "")
    if "vitest" in test:
        return ["node_modules/.bin/vitest", "run"]
    if "jest" in test:
        return ["node_modules/.bin/jest"]
    if re.search(r"node\s+--import\s+tsx\s+--test", test):
        return ["node", "--import", "tsx", "--test"]
    return None


def export(repo, commit, dest):
    """Fresh tree of `commit` in `dest`, sharing the checkout's node_modules."""
    os.makedirs(dest, exist_ok=True)
    tar = subprocess.run(["git", "-C", repo, "archive", commit], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", dest], input=tar.stdout, check=True)
    # A real node_modules dir whose entries link into the checkout's: packages stay
    # shared and untouched, while tools that write caches into node_modules
    # (vitest's .vite-temp) write into the scratch dir instead of the repo.
    nm = os.path.join(repo, "node_modules")
    local = os.path.join(dest, "node_modules")
    if os.path.isdir(nm) and not os.path.exists(local):
        os.mkdir(local)
        for entry in os.listdir(nm):
            if not entry.startswith(".vite"):
                os.symlink(os.path.join(nm, entry), os.path.join(local, entry))


def overlay(repo, commit, files, dest):
    for f in files:
        target = os.path.join(dest, f)
        r = subprocess.run(["git", "-C", repo, "show", f"{commit}:{f}"], capture_output=True)
        if r.returncode != 0:            # deleted in the commit
            if os.path.exists(target):
                os.remove(target)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(r.stdout)


def run_tests(cmd, files, cwd, timeout):
    try:
        r = subprocess.run(cmd + files, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, CI="1", FORCE_COLOR="0"))
        return r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def candidates(repo, limit):
    log = git(repo, "log", "--no-merges", "-i", "-E", "--grep=^(fix|bug)", "--format=%H", f"-n{limit}")
    for sha in log.split():
        parents = git(repo, "rev-list", "--parents", "-n1", sha).split()[1:]
        if len(parents) != 1:
            continue
        stat = git(repo, "show", "--numstat", "--format=", sha)
        tests, code, code_lines = [], [], 0
        for line in stat.splitlines():
            parts = line.split("\t")
            if len(parts) != 3 or parts[0] == "-":
                continue
            add, rem, path = int(parts[0]), int(parts[1]), parts[2]
            if TEST_RE.search(path):
                if CODE_RE.search(path):
                    tests.append(path)
            elif CODE_RE.search(path):
                code.append(path)
                code_lines += add + rem
        if tests and code and len(code) <= MAX_CODE_FILES and code_lines <= MAX_CODE_LINES:
            yield sha, parents[0], tests, code, code_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory that holds the repos")
    ap.add_argument("--repo", action="append", required=True, help="repo dir relative to --root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-repo", type=int, default=8, help="max verified tasks per repo")
    ap.add_argument("--scan", type=int, default=200, help="fix commits scanned per repo")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    root = os.path.expanduser(args.root)
    tasks = json.load(open(args.out)) if os.path.exists(args.out) else []
    have = {t["commit"] for t in tasks}
    for rel in args.repo:
        repo = os.path.join(root, rel)
        cmd = runner_for(repo)
        if cmd is None:
            print(f"[{rel}] skipped: no supported single-package test runner", flush=True)
            continue
        kept = sum(1 for t in tasks if t["repo"] == rel)
        for sha, parent, tests, code, lines in candidates(repo, args.scan):
            if kept >= args.per_repo:
                break
            if sha in have:
                continue
            work = tempfile.mkdtemp(prefix="codeeval-mine-")
            try:
                export(repo, parent, work)
                overlay(repo, sha, tests, work)
                present = [t for t in tests if os.path.exists(os.path.join(work, t))]
                ok_before, _ = run_tests(cmd, present, work, args.timeout)
                if ok_before or not present:
                    verdict = "tests already pass on the parent" if ok_before else "no test file left"
                    print(f"[{rel}] {sha[:8]} rejected: {verdict}", flush=True)
                    continue
                overlay(repo, sha, code, work)
                ok_after, tail = run_tests(cmd, present, work, args.timeout)
                if not ok_after:
                    print(f"[{rel}] {sha[:8]} rejected: tests fail with the fix too", flush=True)
                    continue
            finally:
                shutil.rmtree(work, ignore_errors=True)
            subject, _, body = git(repo, "show", "-s", "--format=%s%n%b", sha).partition("\n")
            tasks.append({
                "id": f"{rel}-{sha[:8]}", "repo": rel, "commit": sha, "parent": parent,
                "test_files": present, "code_files": code, "code_lines": lines,
                "test_cmd": cmd, "title": subject.strip(), "body": body.strip()[:1500],
            })
            have.add(sha)
            kept += 1
            print(f"[{rel}] {sha[:8]} KEPT ({len(code)} files, {lines} lines): {subject.strip()[:70]}", flush=True)
            json.dump(tasks, open(args.out, "w"), indent=1, ensure_ascii=False)
    json.dump(tasks, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"{len(tasks)} tasks in {args.out}")


if __name__ == "__main__":
    sys.exit(main())
