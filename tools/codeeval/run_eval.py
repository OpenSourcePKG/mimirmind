#!/usr/bin/env python3
"""Run the coding eval (roadmap 7.20.1): Claude Code -> Bifröst -> MimirMind.

Per task: export the parent commit of a mined fix (mine_tasks.py) into a scratch
dir, lay the commit's failing tests over it, let Claude Code (headless, isolated
config, restricted tools) fix it through a local Bifröst bridge, then restore the
test files and run them. Results go to <data>/results/<model>/<task>.json.

Metrics: solved, turns, tool calls, invalid tool calls, loops (same tool + input
3x or more), TTFT of the first turn (cold) and of later turns (warm), wall time,
input/cached/output tokens.

Network endpoints are arguments or environment, never constants in this file:
  run_eval.py --data DIR --model kolibri1 --upstream https://127.0.0.1:18080/v1 \
              --key "$KEY" --bifrost ~/src/bifrost [--task ID ...] [--limit N]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mine_tasks import export, overlay  # noqa: E402

ALLOWED_TOOLS = [
    "Read", "Edit", "Write", "Glob", "Grep", "TodoWrite",
    "Bash(node_modules/.bin/*)", "Bash(node *)", "Bash(npx *)", "Bash(npm test*)", "Bash(npm run *)",
    "Bash(grep *)", "Bash(sed -n *)", "Bash(head *)", "Bash(tail *)",
    "Bash(ls *)", "Bash(cat *)",
]
# Claude Code and the tests run in a throwaway container: only the task dir and
# the config dir are writable, node / Claude Code / node_modules are mounted
# read-only, and the network is a bridge that only needs to reach Bifröst.
CC_HOME = "/usr/lib/node_modules/@anthropic-ai/claude-code"
DISALLOWED_TOOLS = ["WebFetch", "WebSearch"]


def wait_http(url, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return True
        except OSError:
            time.sleep(0.3)
    return False


def start_bifrost(args, log_path):
    env = dict(os.environ, PORT=str(args.port), UPSTREAM_BASE_URL=args.upstream,
               UPSTREAM_API_KEY=args.key, UPSTREAM_MODEL=args.model,
               DEFAULT_MAX_TOKENS="4096", LOG_LEVEL="info")
    if args.insecure:
        env["NODE_TLS_REJECT_UNAUTHORIZED"] = "0"
    log = open(log_path, "a")
    p = subprocess.Popen(["node", "dist/server.js"], cwd=os.path.expanduser(args.bifrost),
                         env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    if not wait_http(f"http://127.0.0.1:{args.port}/health"):
        p.terminate()
        raise RuntimeError("bifrost did not come up, see " + log_path)
    return p


def wait_upstream(args, timeout=600):
    """The upstream must answer (any HTTP status) before a task starts."""
    import ssl
    ctx = ssl._create_unverified_context() if args.insecure else None
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(args.upstream.rstrip("/").rsplit("/v1", 1)[0] + "/health",
                                   timeout=10, context=ctx)
            return True
        except urllib.error.HTTPError:
            return True
        except OSError:
            time.sleep(15)
    return False


def prompt_for(task):
    files = " ".join(task["test_files"])
    cmd = " ".join(task["test_cmd"] + task["test_files"])
    return (f"Bug report: {task['title']}\n\n"
            f"These tests currently fail: {files}\n"
            f"Fix the implementation so that they pass. Do not modify the test files. "
            f"Run the tests with `{cmd}` to check your fix.")


def tool_key(block):
    return hashlib.sha1((block.get("name", "") + json.dumps(block.get("input"), sort_keys=True))
                        .encode()).hexdigest()


def repo_node_modules(task, args):
    """The checkout's node_modules the task dir links into (mounted read-only)."""
    return os.path.realpath(os.path.join(os.path.expanduser(args.root), task["repo"], "node_modules"))


def run_claude(task, work, args, cfg_dir):
    nm = repo_node_modules(task, args)
    name = f"codeeval-{os.getpid()}-{task['id']}"
    envs = {"HOME": cfg_dir, "CLAUDE_CONFIG_DIR": cfg_dir,
            "ANTHROPIC_BASE_URL": f"http://{args.bridge_host}:{args.port}",
            "ANTHROPIC_API_KEY": "codeeval", "ANTHROPIC_MODEL": args.model,
            "ANTHROPIC_SMALL_FAST_MODEL": args.model, "ANTHROPIC_DEFAULT_SONNET_MODEL": args.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": args.model, "ANTHROPIC_DEFAULT_HAIKU_MODEL": args.model,
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "CI": "1"}
    cmd = ["docker", "run", "--rm", "-i", "--name", name, "--user", f"{os.getuid()}:{os.getgid()}",
           "--add-host", "host.docker.internal:host-gateway", "--memory", "8g", "--pids-limit", "512",
           "-v", f"{work}:{work}", "-v", f"{cfg_dir}:{cfg_dir}", "-v", f"{nm}:{nm}:ro",
           "-v", "/usr/bin/node:/usr/local/bin/node:ro", "-v", f"{CC_HOME}:{CC_HOME}:ro", "-w", work]
    for k, v in envs.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [args.image, f"{CC_HOME}/bin/claude.exe", "-p", prompt_for(task),
            "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "--max-turns", str(args.max_turns), "--strict-mcp-config", "--no-session-persistence",
            "--model", args.model, "--permission-mode", "acceptEdits",
            "--allowedTools", *ALLOWED_TOOLS, "--disallowedTools", *DISALLOWED_TOOLS]
    t0 = time.time()
    events = []
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    timed_out = False
    try:
        for line in p.stdout:
            now = time.time() - t0
            try:
                events.append((now, json.loads(line)))
            except ValueError:
                continue
            if now > args.task_timeout:
                timed_out = True
                break
    finally:
        if p.poll() is None:
            subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
        p.wait()
    return events, time.time() - t0, timed_out


def sandbox_tests(task, work, args):
    """Grade in the sandbox too: the tests now execute model-written code."""
    nm = repo_node_modules(task, args)
    cmd = ["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
           "--memory", "8g", "--pids-limit", "512", "-e", "CI=1", "-e", "FORCE_COLOR=0",
           "-e", f"HOME={work}", "-v", f"{work}:{work}", "-v", f"{nm}:{nm}:ro",
           "-v", "/usr/bin/node:/usr/local/bin/node:ro", "-w", work, args.image,
           *task["test_cmd"], *task["test_files"]]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


LEAK_RE = re.compile(r"<tool_call>|</tool_call>|<function=|<parameter=|<tool_calls>|\{\"function\"\s*:")


def leaked_tool_calls(events):
    """Assistant text blocks that carry tool-call markup the server did not turn into a
    tool_use block: the client sees prose, so the agent stalls or ends the task."""
    n = 0
    for _, ev in events:
        if ev.get("type") == "assistant":
            for b in (ev.get("message") or {}).get("content") or []:
                if b.get("type") == "text" and LEAK_RE.search(b.get("text") or ""):
                    n += 1
    return n


def analyse(events):
    """Turns, tool calls, tool errors, loops and per-turn TTFT from stream-json events."""
    m = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "invalid_tool_calls": 0, "loops": 0,
         "ttft": [], "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "result": None}
    turn_start, first_delta, seen, msg_ids = 0.0, None, {}, set()
    for t, ev in events:
        typ = ev.get("type")
        if typ == "stream_event":
            e = ev.get("event") or {}
            if e.get("type") == "message_start":
                turn_start, first_delta = t, None
                u = (e.get("message") or {}).get("usage") or {}
                m["input_tokens"] += u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                m["cached_tokens"] += u.get("cache_read_input_tokens", 0)
            elif e.get("type") == "content_block_delta" and first_delta is None:
                first_delta = t
                m["ttft"].append(round(first_delta - turn_start, 2))
            elif e.get("type") == "message_delta":
                m["output_tokens"] += ((e.get("usage") or {}).get("output_tokens") or 0)
        elif typ == "assistant":
            msg_id = (ev.get("message") or {}).get("id")
            if msg_id not in msg_ids:        # one event per content block
                msg_ids.add(msg_id)
                m["turns"] += 1
            for b in (ev.get("message") or {}).get("content") or []:
                if b.get("type") == "tool_use":
                    m["tool_calls"] += 1
                    k = tool_key(b)
                    seen[k] = seen.get(k, 0) + 1
                    if seen[k] == 3:
                        m["loops"] += 1
        elif typ == "user":
            for b in (ev.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error"):
                    m["tool_errors"] += 1
                    txt = json.dumps(b.get("content"))
                    if any(s in txt for s in ("InputValidationError", "Invalid tool", "No such tool",
                                              "not available", "Tool use interrupted")):
                        m["invalid_tool_calls"] += 1
        elif typ == "result":
            m["result"] = {k: ev.get(k) for k in ("subtype", "num_turns", "is_error")}
    m["leaked_tool_calls"] = leaked_tool_calls(events)
    ttft = m.pop("ttft")
    m["ttft_cold"] = ttft[0] if ttft else None
    m["ttft_warm_median"] = statistics.median(ttft[1:]) if len(ttft) > 1 else None
    return m


def bifrost_says(log_path, offset, needle):
    """True when Bifröst logged `needle` after `offset` (i.e. during this task). A prompt the
    upstream rejects as too long is a model/context limit, so it is graded, not dropped."""
    try:
        with open(log_path, errors="replace") as fh:
            fh.seek(offset)
            return needle in fh.read()
    except OSError:
        return False


def run_task(task, args, root, out_dir):
    repo = os.path.join(root, task["repo"])
    work = tempfile.mkdtemp(prefix=f"codeeval-{task['id']}-")
    cfg = tempfile.mkdtemp(prefix="codeeval-cfg-")
    blog = os.path.join(out_dir, "bifrost.log")
    blog_at = os.path.getsize(blog) if os.path.exists(blog) else 0
    try:
        export(repo, task["parent"], work)
        overlay(repo, task["commit"], task["test_files"], work)
        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        subprocess.run(["git", "add", "-A"], cwd=work, check=True)
        subprocess.run(["git", "-c", "user.name=codeeval", "-c", "user.email=codeeval@localhost",
                        "commit", "-qm", "task start"], cwd=work, check=True)
        events, wall, timed_out = run_claude(task, work, args, cfg)
        changed = subprocess.run(["git", "status", "--porcelain"], cwd=work, capture_output=True,
                                 text=True).stdout.splitlines()
        touched_tests = [c[3:] for c in changed if c[3:] in task["test_files"]]
        overlay(repo, task["commit"], task["test_files"], work)   # graded against the real tests
        solved, tail = sandbox_tests(task, work, args)
        metrics = analyse(events)
        overflow = bifrost_says(blog, blog_at, "prompt too long")
        if metrics["ttft_cold"] is None and not overflow:   # no model token: a broken link, not a result
            for suffix in (".json", ".events.jsonl"):
                if os.path.exists(os.path.join(out_dir, task["id"] + suffix)):
                    os.remove(os.path.join(out_dir, task["id"] + suffix))
            return {"infra_error": True}
        rec = {"task": task["id"], "model": args.model, "solved": solved, "wall_s": round(wall, 1),
               "timed_out": timed_out, "changed_files": len(changed), "touched_tests": touched_tests,
               "context_overflow": overflow, **metrics, "test_tail": tail[-600:]}
        with open(os.path.join(out_dir, f"{task['id']}.json"), "w") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False)
        with open(os.path.join(out_dir, f"{task['id']}.events.jsonl"), "w") as fh:
            for t, ev in events:
                if ev.get("type") != "stream_event":
                    fh.write(json.dumps({"t": round(t, 2), **ev}, ensure_ascii=False) + "\n")
        return rec
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(cfg, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with tasks.json; results/ is written here")
    ap.add_argument("--root", default="~/Dokumente/Projekte/github", help="repos root used when mining")
    ap.add_argument("--model", required=True)
    ap.add_argument("--upstream", default=os.environ.get("CODEEVAL_UPSTREAM"))
    ap.add_argument("--key", default=os.environ.get("CODEEVAL_KEY"))
    ap.add_argument("--bifrost", required=True, help="Bifröst checkout (built, dist/server.js)")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--image", default="mimirmind-cpu-testbuilder:local",
                    help="glibc image for the sandbox (Claude Code + node are mounted)")
    ap.add_argument("--bridge-host", default="host.docker.internal",
                    help="how the sandbox reaches Bifröst on the host")
    ap.add_argument("--insecure", action="store_true", help="accept a self-signed upstream cert")
    ap.add_argument("--task", action="append", help="only these task ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--task-timeout", type=int, default=900, help="seconds per task")
    ap.add_argument("--resume", action="store_true", help="skip tasks that already have a result")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute event-derived counters of stored results, no model calls")
    ap.add_argument("--oracle", action="store_true",
                    help="only check the grading: each task must fail without and pass with its fix")
    args = ap.parse_args()
    if not args.oracle and not args.rescore and (not args.upstream or not args.key):
        ap.error("--upstream and --key (or CODEEVAL_UPSTREAM / CODEEVAL_KEY) are required")

    data = os.path.expanduser(args.data)
    tasks = json.load(open(os.path.join(data, "tasks.json")))
    if args.task:
        tasks = [t for t in tasks if t["id"] in args.task]
    if args.limit:
        tasks = tasks[:args.limit]
    if args.oracle:
        return oracle_check(tasks, args)
    out_dir = os.path.join(data, "results", args.model)
    if args.rescore:
        return rescore(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    bif = start_bifrost(args, os.path.join(out_dir, "bifrost.log"))
    try:
        for i, task in enumerate(tasks, 1):
            if args.resume and os.path.exists(os.path.join(out_dir, f"{task['id']}.json")):
                continue
            if not wait_upstream(args):
                print(f"[{i}/{len(tasks)}] upstream unreachable for 10 min, stopping", flush=True)
                break
            rec = run_task(task, args, os.path.expanduser(args.root), out_dir)
            if rec.get("infra_error"):
                print(f"[{i}/{len(tasks)}] {task['id']:28s} INFRA ERROR (no model reply), result dropped",
                      flush=True)
                continue
            print(f"[{i}/{len(tasks)}] {task['id']:28s} solved={rec['solved']!s:5s} turns={rec['turns']:2d} "
                  f"tools={rec['tool_calls']:2d} invalid={rec['invalid_tool_calls']} loops={rec['loops']} "
                  f"ttft={rec['ttft_cold']}/{rec['ttft_warm_median']} wall={rec['wall_s']}s", flush=True)
    finally:
        os.killpg(bif.pid, signal.SIGTERM)
    summarize(out_dir)


def oracle_check(tasks, args):
    """Grade every task in the sandbox without and with the real fix: it must fail
    without and pass with, or the harness (not the model) is broken."""
    root, bad = os.path.expanduser(args.root), 0
    for task in tasks:
        repo = os.path.join(root, task["repo"])
        work = tempfile.mkdtemp(prefix=f"codeeval-oracle-{task['id']}-")
        try:
            export(repo, task["parent"], work)
            overlay(repo, task["commit"], task["test_files"], work)
            before, _ = sandbox_tests(task, work, args)
            overlay(repo, task["commit"], task["code_files"], work)
            after, tail = sandbox_tests(task, work, args)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        ok = (not before) and after
        bad += not ok
        print(f"ORACLE {'OK ' if ok else 'BAD'} {task['id']:28s} without_fix={'pass' if before else 'fail'} "
              f"with_fix={'pass' if after else 'fail'}" + ("" if ok else f" | {tail[-200:]!r}"), flush=True)
    print(f"ORACLE {len(tasks) - bad}/{len(tasks)}")
    return 1 if bad else 0


def rescore(out_dir):
    for f in sorted(os.listdir(out_dir)):
        if not f.endswith(".events.jsonl"):
            continue
        rec_path = os.path.join(out_dir, f[:-len(".events.jsonl")] + ".json")
        if not os.path.exists(rec_path):
            continue
        events = [(0.0, json.loads(l)) for l in open(os.path.join(out_dir, f)) if l.strip()]
        rec = json.load(open(rec_path))
        rec["leaked_tool_calls"] = leaked_tool_calls(events)
        with open(rec_path, "w") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False)
    summarize(out_dir)


def summarize(out_dir):
    recs = [json.load(open(os.path.join(out_dir, f))) for f in sorted(os.listdir(out_dir))
            if f.endswith(".json") and not f.startswith("summary")]
    if not recs:
        return
    def med(key):
        v = [r[key] for r in recs if r.get(key) is not None]
        return round(statistics.median(v), 2) if v else None
    s = {"tasks": len(recs), "solved": sum(r["solved"] for r in recs),
         "tool_calls": sum(r["tool_calls"] for r in recs),
         "invalid_tool_calls": sum(r["invalid_tool_calls"] for r in recs),
         "loops": sum(r["loops"] for r in recs), "timeouts": sum(r["timed_out"] for r in recs),
         "touched_tests": sum(bool(r["touched_tests"]) for r in recs),
         "leaked_tool_calls": sum(r.get("leaked_tool_calls", 0) for r in recs),
         "tasks_with_leaks": sum(bool(r.get("leaked_tool_calls")) for r in recs),
         "context_overflows": sum(bool(r.get("context_overflow")) for r in recs),
         "ttft_cold_median": med("ttft_cold"), "ttft_warm_median": med("ttft_warm_median"),
         "wall_median": med("wall_s")}
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps(s))


if __name__ == "__main__":
    sys.exit(main())
