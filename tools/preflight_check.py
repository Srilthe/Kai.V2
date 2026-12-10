#!/usr/bin/env python3
# Staged open-source copy (2026-12-10): account/fleet identifiers replaced
# with placeholders (your-kaggle-username, worker-a/b/c); originals untouched.
"""Mandatory preflight error-check for Kai-CP Worker job packets.

the maintainer's order, 2026-11-28 21:42 EST: a hard-coded error-check on this VM is
MANDATORY for any job the agent submits. No packet is uploaded unless this script
prints PASS for it in the same dispatch flow.

The rules are the Worker's own contract, taken from its source
(kai_cp/models.py Job.from_mapping, kai_cp/validator.py) plus the agent's standing
dispatch rules. The Worker SILENTLY IGNORES fields it does not read — that is
how packet uf's "timeout": "10800" (string) fell back to the 3600 s default
and got the job killed mid-run on 2026-11-28. This checker therefore fails
loudly on anything the Worker would ignore or misread.

Standing rule (the maintainer, 2026-11-28 21:49 EST): anytime the agent finds herself in
error, hard code a check against it recurring. This file is where packet-side
checks live; every error that a mechanical check can prevent gets a rule here
plus a selftest case that proves the rule can fail.

Usage:
    python3 ~/workspace/preflight_check.py <packet.json> [more.json ...]
    python3 ~/workspace/preflight_check.py --selftest

Exit 0 = every packet PASS. Exit 1 = at least one FAIL (reasons printed).
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# --- The Worker contract (kai_cp/models.py, kai_cp/validator.py) ---
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")          # validator.py:12
SCRIPT_RE = re.compile(r"^[A-Za-z0-9_./-]+\.sh$")       # validator.py:13
ALLOWED_FIELDS = {                                       # models.py from_mapping
    "job_id", "name", "target", "script", "command",
    "script_content", "script_type", "timeout_seconds",
    "requires_shared_storage_access",
}
TARGETS = {"worker-a", "worker-b", "worker-c"}
TIMEOUT_MIN, TIMEOUT_MAX = 5, 86400                      # validator.py bounds
# --- the agent's standing dispatch rules (stricter than the Worker) ---
NAME_MAX = 40        # packet names >~40 chars are rejected in practice
SCRATCH = Path.home() / "workspace" / "scratch"

# The 2026-11-27 rx lesson, hard-coded: a job dir's pid file holds the
# RUNNER's pid. Killing it strands the timeout parent and job.sh running
# unsupervised. Kills target job.sh and its timeout parent by cmdline.
KILL_PIDFILE_RES = [
    re.compile(r"kill\s+\$\(\s*cat\s+\S*pid"),
    re.compile(r"kill\s+`\s*cat\s+\S*pid"),
]


def check_packet(path):
    """Return a list of failure reasons; empty list means PASS."""
    fails = []
    path = Path(path)
    if not path.is_file():
        return ["file does not exist: %s" % path]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ["not valid JSON: %s" % exc]
    if not isinstance(data, dict):
        return ["packet is not a JSON object"]

    # Unknown fields: the Worker ignores them silently. Fail loudly here.
    for key in sorted(set(data) - ALLOWED_FIELDS):
        fails.append("unknown field %r — the Worker does not read it and "
                     "will silently ignore it" % key)

    job_id = data.get("job_id")
    name = data.get("name")
    target = data.get("target")

    if not isinstance(job_id, str) or not job_id.strip():
        fails.append("job_id missing or not a non-empty string")
    if not isinstance(name, str) or not name.strip():
        fails.append("name missing or not a non-empty string")
    if isinstance(job_id, str) and isinstance(name, str) and job_id != name:
        fails.append("job_id != name (%r != %r)" % (job_id, name))
    if isinstance(job_id, str) and path.stem != job_id:
        fails.append("job_id != filename stem (%r != %r)" % (job_id, path.stem))
    if isinstance(name, str):
        if not NAME_RE.fullmatch(name):
            fails.append("name fails the Worker NAME_RE ^[A-Za-z0-9_.-]{1,48}$")
        if len(name) > NAME_MAX:
            fails.append("name is %d chars; standing limit is %d"
                         % (len(name), NAME_MAX))

    if target not in TARGETS:
        fails.append("target %r is not one of worker-a/worker-b/worker-c (lowercase)" % (target,))

    bodies = [k for k in ("script", "command", "script_content")
              if data.get(k) is not None]
    if len(bodies) != 1:
        fails.append("exactly one of script/command/script_content required; "
                     "found %s" % (bodies or "none"))
    for key in bodies:
        if not isinstance(data[key], str) or not data[key].strip():
            fails.append("%s must be a non-empty string" % key)

    script_type = data.get("script_type")
    if data.get("script_content") is not None:
        if script_type not in ("sh", "py"):
            fails.append("script_type must be 'sh' or 'py' with script_content; "
                         "got %r" % (script_type,))
    elif script_type is not None:
        fails.append("script_type present without script_content")

    script = data.get("script")
    if script is not None:
        if not isinstance(script, str) or not SCRIPT_RE.fullmatch(script):
            fails.append("script must match ^[A-Za-z0-9_./-]+\\.sh$")
        elif script.startswith("/") or ".." in Path(script).parts:
            fails.append("script must be a relative path without traversal")

    # The uf rule: timeout_seconds, an integer, in bounds. No substitutes.
    if "timeout_seconds" not in data:
        fails.append("timeout_seconds MISSING — the Worker will silently "
                     "default to 3600")
    else:
        t = data["timeout_seconds"]
        if isinstance(t, bool) or not isinstance(t, int):
            fails.append("timeout_seconds must be an integer; got %r" % (t,))
        elif not (TIMEOUT_MIN <= t <= TIMEOUT_MAX):
            fails.append("timeout_seconds %d outside %d..%d"
                         % (t, TIMEOUT_MIN, TIMEOUT_MAX))

    shared = data.get("requires_shared_storage_access", False)
    if not isinstance(shared, bool):
        fails.append("requires_shared_storage_access must be a boolean")
    elif shared and target != "worker-c":
        fails.append("requires_shared_storage_access jobs must target worker-c")

    # Kill-from-pidfile guard (script bodies of either type).
    content = data.get("script_content")
    if isinstance(content, str):
        for rx in KILL_PIDFILE_RES:
            if rx.search(content):
                fails.append("script kills a pid read from a pid file — the "
                             "pid file holds the RUNNER's pid; killing it "
                             "strands timeout+job.sh (2026-11-27 rx lesson). "
                             "Target job.sh and its timeout parent by "
                             "cmdline instead")
                break

    # --- Prefix rules (the maintainer, 2026-12-02: "That is a post fix. I want a
    # prefix that prevents the errors in the first place... so that they
    # never get uploaded in the first place incorrectly."). Each rule below
    # blocks, BEFORE upload, a script shape that produced a real failure on
    # 2026-12-02 — detection in the record afterwards is not enough. ---
    body = content if isinstance(content, str) else data.get("command")
    if isinstance(body, str) and body.strip():
        has_set_e = bool(re.search(r"^\s*set\s+-[a-zA-Z]*e", body, re.M))

        # Pipe-masking (zt): a load-bearing command piped through
        # grep/tail/head reports the FILTER's exit code, not the command's.
        if re.search(r"\|\s*(grep|tail|head)\b", body) \
                and "pipefail" not in body and "PIPESTATUS" not in body:
            fails.append("script pipes a command through grep/tail/head "
                         "without pipefail or PIPESTATUS — the filter's "
                         "exit code masks a failed command (2026-12-02 zt: "
                         "the probe crash was hidden and the job recorded "
                         "SUCCEEDED). Run to a log file, check rc, then "
                         "tail the log")

        # Hollow success (zp): a fetch step with no payload assertion can
        # exit 0 having produced nothing at all.
        fetches = re.search(
            r"(kaggle\s+datasets\s+download|kaggle\s+kernels\s+output|"
            r"\bcurl\b|\bwget\b|\bunzip\b)", body)
        if fetches:
            if not re.search(r"(test\s+-[sf]\s|sha256sum\s+-c|\[\s+-s\s)",
                             body):
                fails.append("script fetches a payload but never asserts "
                             "it exists (test -s / sha256sum -c) — a fetch "
                             "can exit 0 with nothing downloaded "
                             "(2026-12-02 zp hollow download, recorded "
                             "SUCCEEDED)")
            if not has_set_e and "rc=" not in body and "$?" not in body:
                fails.append("fetch script has neither set -e nor an "
                             "explicit rc check — a failed step will not "
                             "fail the job (2026-12-02 zp)")

        # --no-deps installs (zt): pip skips the package's OWN dependencies
        # too. Require an import smoke in the same script, under set -e, so
        # a missing transitive dep fails the job at install time.
        if "--no-deps" in body:
            if not re.search(r"python3?\s+-c\s+[\"']import\s", body):
                fails.append("--no-deps install with no import smoke in "
                             "the same script — --no-deps also skips the "
                             "package's own dependencies (2026-12-02 zt: "
                             "transformers installed, urllib3 missing, "
                             "probe crashed at import). Add a python -c "
                             "'import <pkg>' smoke right after the install")
            if not has_set_e:
                fails.append("--no-deps install without set -e — the "
                             "import smoke cannot fail the job")

        # Kaggle kernel push: the CLI's exit code does not verify the send.
        if "kaggle kernels push" in body:
            if "--no-run" not in body:
                fails.append("kaggle kernels push without --no-run — the "
                             "standing route is save-without-running, then "
                             "Start session / Run All in the browser; "
                             "never queue")
            if "successfully saved without running" not in body:
                fails.append("kaggle kernels push does not grep the CLI "
                             "output for 'successfully saved without "
                             "running' — the send is unverified")

        # Manifest shape (zr): .items() on a json.load result with no
        # isinstance guard — the manifest's file list was a list, not a
        # dict, and the verify step crashed after the download succeeded.
        m = re.search(r"(\w+)\s*=\s*json\.load", body)
        if m and re.search(re.escape(m.group(1)) + r"\.items\(\)", body) \
                and "isinstance" not in body:
            fails.append("script calls .items() on a json.load result "
                         "with no isinstance check — a manifest container "
                         "may be a list, not a dict (2026-12-02 zr verify "
                         "crash). Guard or print the container type first")

        # Grep-search pipeline (zw): under set -e + pipefail, `grep <files>
        # | head` dies when grep finds NOTHING — grep exits 1, pipefail
        # propagates it, set -e kills the script at a diagnostic line.
        # The pipe rule above only demands pipefail; pipefail is exactly
        # what makes a no-match grep fatal. File-search greps need
        # `|| true` (a grep filtering a command's stdout is different:
        # there grep is not the pipeline head).
        if has_set_e and "pipefail" in body:
            for line in body.splitlines():
                s = line.strip()
                if s.startswith(("if ", "while ", "until ")):
                    continue
                if re.match(r"grep\b[^|]*\|\s*(head|tail)\b", s) \
                        and "|| true" not in s and "||:" not in s:
                    fails.append(
                        "grep reading files piped to head/tail under "
                        "set -e + pipefail dies when grep finds nothing "
                        "(grep exits 1, pipefail propagates it) — "
                        "(2026-12-02 zw: the diagnostic grep found no "
                        "match and killed the script before the probe "
                        "ran). Append `|| true` to a diagnostic file "
                        "search")
                    break

        # SIGPIPE false fallback (2026-12-07 zk): `grep <files> | head`
        # with a `|| fallback` on the same line fires the fallback even
        # when grep MATCHED — head closes the pipe after N lines, grep
        # dies of SIGPIPE (exit 141), pipefail propagates it, and the
        # fallback prints an absence that is false. The zk record printed
        # NO_CUDNN_IN_CUDA_PKGS directly under 8 real cudnn matches.
        # Use `grep -m N` (the exit code is grep's own) instead of
        # piping grep to head/tail when the exit code is the verdict.
        # `|| true` is exempt: it prints nothing, so it cannot lie.
        if "pipefail" in body:
            for line in body.splitlines():
                s = line.strip()
                if s.startswith(("if ", "while ", "until ")):
                    continue
                if re.match(r"grep\b[^|]*\|\s*(head|tail)\b", s) \
                        and "||" in s \
                        and "|| true" not in s and "||:" not in s:
                    fails.append(
                        "grep piped to head/tail with a `||` fallback "
                        "under pipefail fires the fallback on SIGPIPE "
                        "even when grep matched (2026-12-07 zk: 8 cudnn "
                        "matches printed, then NO_CUDNN_IN_CUDA_PKGS). "
                        "Use `grep -m N` so the exit code is grep's own")
                    break

        # SIGPIPE on any producer piped to head (2026-12-08 zdd): under
        # set -e + pipefail, `producer | head -N` dies when the producer
        # writes more than N lines — head closes the pipe, the producer
        # takes SIGPIPE (exit 141), pipefail propagates it, set -e kills
        # the script. Third instance of the unguarded-pipe class (zcz:
        # unguarded ls on a missing path; zda: `ls | wc -l` with ls
        # failing; zdd: `ls -l | head -40` printed 40 lines then exit
        # 141, before the verify ran — the listing itself proved the
        # libs were present). tail reads to EOF and is safe; head is
        # not. Append `|| true` to a diagnostic display, or use
        # `grep -m N` so the producer stops itself.
        if has_set_e and "pipefail" in body:
            for line in body.splitlines():
                s = line.strip()
                if s.startswith(("#", "if ", "while ", "until ")):
                    continue
                if re.search(r"\|\s*head\b", s) \
                        and "|| true" not in s and "||:" not in s:
                    fails.append(
                        "producer piped to head under set -e + pipefail "
                        "dies of SIGPIPE when the producer writes more "
                        "than N lines (head closes the pipe, exit 141) "
                        "(2026-12-08 zdd: ls -l | head -40 printed 40 "
                        "lines then the script died before the verify "
                        "ran). Append `|| true` to a diagnostic display "
                        "or use `grep -m N`")
                    break

        # Sparse clone (2026-12-08 zdp): `git clone --sparse` is
        # broken on the fleet's git 2.25.1 for remote URLs — the
        # clone fails at sparse-checkout init with "fatal: cannot
        # change to '<url>': No such file or directory". Clone
        # with --filter=blob:none --no-checkout instead, then
        # `sparse-checkout init --cone` + `set <dir>` + `checkout`.
        for line in body.splitlines():
            s = line.strip()
            if re.search(r"\bgit\b.*\bclone\b.*--sparse\b", s):
                fails.append(
                    "git clone --sparse fails on the fleet's git "
                    "2.25.1 for remote URLs (2026-12-08 zdp: "
                    "fatal: cannot change to '<url>': No such "
                    "file or directory at sparse-checkout init). "
                    "Clone with --filter=blob:none --no-checkout, "
                    "then `sparse-checkout init --cone` + "
                    "`sparse-checkout set <dir>` + `checkout`")
                break

        # Backslash-pipe grep alternation (2026-12-08 zen): the
        # GitHub editor paste drops backslashes from the pasted
        # text — zh (2026-12-06, benign), zap (2026-12-07, fatal:
        # invalid JSON, Worker validation_failed), zen
        # (2026-12-08, fatal: 3 dropped backslashes, invalid
        # JSON). A BRE alternation `\|` in a grep pattern is the
        # proven casualty. Author it as grep -E with a bare pipe
        # instead — no backslash to lose.
        for line in body.splitlines():
            if "\\|" in line:
                fails.append(
                    "script contains a backslash-pipe (grep BRE "
                    "alternation): the GitHub editor paste drops "
                    "backslashes and corrupts the packet JSON "
                    "(zap 2026-12-07, zen 2026-12-08 — both "
                    "rejected as invalid JSON). Use grep -E with "
                    "a bare | for alternation")
                break

        # Dead rc capture (zu): under set -e, `RC=$?` after a bare command
        # never runs — the script exits at the failing command first, so
        # the capture, the log tail and the failure echo are all dead code
        # and the record carries no error text at all.
        if script_type == "sh":
            errexit = False
            lines = body.splitlines()
            for i, line in enumerate(lines):
                stripped = line.strip()
                if re.match(r"set\s+-[a-zA-Z]*e", stripped):
                    errexit = True
                elif re.match(r"set\s+\+[a-zA-Z]*e", stripped):
                    errexit = False
                if re.match(r"(RC|rc)\s*=\s*\$\?", stripped) and errexit:
                    prev = ""
                    for j in range(i - 1, -1, -1):
                        cand = lines[j].strip()
                        if cand and not cand.startswith("#"):
                            prev = cand
                            break
                    if prev and not re.match(
                            r"(if|while|until|elif)\b", prev) \
                            and not prev.endswith(("||", "&&", "\\")) \
                            and prev not in ("}", "fi", "done", "else"):
                        fails.append(
                            "RC=$? after a bare command under set -e is "
                            "dead code — set -e exits at the failing "
                            "command before the capture runs, so the log "
                            "tail and failure echo never execute either "
                            "(2026-12-02 zu: probe failed, record carried "
                            "no error text). Guard the command with "
                            "`if ! cmd > log 2>&1; then RC=$?; ...; fi` "
                            "or bracket it with set +e / set -e")
                        break

        # Swallowed failure echo (2026-12-07 zy/zz): a bare
        # `|| echo X_FAIL` clause prints the failure and the script
        # exits 0, so the Worker records SUCCEEDED with the failure
        # buried in the log — the verdict-shape error zj caught for
        # grep verdicts, repeated by the agent herself in the venv-copy
        # packets. A failure echo must carry an exit on the same
        # line (`|| { echo X_FAIL; exit 1; }`) or set a flag the
        # script ends by exiting on.
        for line in body.splitlines():
            s = line.strip()
            if re.search(r"\|\|\s*echo\b[^|;]*FAIL", s):
                fails.append(
                    "bare `|| echo X_FAIL` prints a failure and "
                    "exits 0 — the Worker records SUCCEEDED "
                    "(2026-12-07 zy/zz: IMPORTS_FAIL printed, "
                    "record said SUCCEEDED). Use "
                    "`|| { echo X_FAIL; exit 1; }` or set a failure "
                    "flag the script ends by exiting on")
                break

        # Bare informational grep under set -e (2026-12-10 syslogcap
        # a): grep exits 1 on no match, so a bare `grep -c pattern
        # file` written as a diagnostic kills the script under
        # set -e before the real work runs — the cap was written,
        # the forced rotation never happened. grep -q is exempt:
        # that is an assertion form, deliberate. Guard informational
        # greps with `|| true` or put them in a condition.
        if script_type == "sh":
            errexit = False
            for line in body.splitlines():
                stripped = line.strip()
                if re.match(r"set\s+-[a-zA-Z]*e", stripped):
                    errexit = True
                elif re.match(r"set\s+\+[a-zA-Z]*e", stripped):
                    errexit = False
                if not errexit:
                    continue
                if not re.match(r"grep\s", stripped):
                    continue
                if "|" in stripped or "||" in stripped:
                    continue
                if re.search(r"\bgrep\s+-[a-zA-Z]*q", stripped):
                    continue
                fails.append(
                    "bare informational grep under set -e: grep "
                    "exits 1 on no match and kills the script "
                    "before the real work (2026-12-10 syslogcap a: "
                    "grep -c matched 0, forced rotation never ran). "
                    "Guard it with `|| true`, use grep -q as a "
                    "deliberate assertion, or put it in a condition")
                break

    # Syntax of the body itself.
    if isinstance(content, str) and content.strip():
        if script_type == "sh":
            SCRATCH.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                    "w", suffix=".sh", dir=SCRATCH, delete=False) as fh:
                fh.write(content)
                tmp = fh.name
            try:
                rc = subprocess.run(["bash", "-n", tmp],
                                    capture_output=True, text=True).returncode
                if rc != 0:
                    fails.append("script_content fails bash -n")
            finally:
                Path(tmp).unlink(missing_ok=True)
        elif script_type == "py":
            try:
                compile(content, "<packet>", "exec")
            except SyntaxError as exc:
                fails.append("script_content fails py_compile: %s" % exc)

    return fails


def selftest():
    """Feed the gate corrupted packets; every one must FAIL, the good one PASS.
    A gate that has never failed is not a gate."""
    good = {
        "job_id": "gitcmd-worker-a-selftest-20261128aa",
        "name": "gitcmd-worker-a-selftest-20261128aa",
        "target": "worker-a", "script_type": "sh",
        "script_content": "echo hello\n", "timeout_seconds": 10800,
    }
    cases = []  # (label, packet_dict, stem, expect_pass)

    def add(label, mutate, expect_pass=False, stem=None):
        pkt = json.loads(json.dumps(good))
        mutate(pkt)
        cases.append((label, pkt,
                      stem or "gitcmd-worker-a-selftest-20261128aa", expect_pass))

    add("good packet passes", lambda p: None, expect_pass=True)
    add("uf shape: 'timeout' string, no timeout_seconds",
        lambda p: (p.pop("timeout_seconds"), p.update(timeout="10800")))
    add("timeout_seconds as string", lambda p: p.update(timeout_seconds="10800"))
    add("timeout_seconds as bool", lambda p: p.update(timeout_seconds=True))
    add("timeout_seconds too small", lambda p: p.update(timeout_seconds=4))
    add("timeout_seconds too large", lambda p: p.update(timeout_seconds=86401))
    add("typo field timout_seconds",
        lambda p: p.update(timout_seconds=10800))
    add("name 41 chars", lambda p: p.update(
        name="gitcmd-worker-a-selftest-20261128aa-123456789", job_id=p["name"]))
    add("target uppercase", lambda p: p.update(target="WORKER-A"))
    add("script and command both", lambda p: p.update(command="echo x"))
    add("no body at all", lambda p: p.pop("script_content"))
    add("script_type exe", lambda p: p.update(script_type="exe"))
    add("script_type without content",
        lambda p: (p.pop("script_content"), p.update(script_type="sh")))
    add("shared-storage access on worker-a", lambda p: p.update(requires_shared_storage_access=True))
    add("sh syntax error", lambda p: p.update(script_content="if then fi\n"))
    add("script traversal", lambda p: (p.pop("script_content"),
                                       p.pop("script_type"),
                                       p.update(script="../evil.sh")))
    add("job_id != filename stem", lambda p: None,
        stem="gitcmd-worker-a-selftest-20261128zz")
    add("kill from pid file fails", lambda p: p.update(
        script_content="kill $(cat $JOB/pid)\n"))
    add("kill by cmdline passes", lambda p: p.update(
        script_content="pkill -f '[j]ob.sh' || true\n"), expect_pass=True)
    # Prefix rules (2026-12-02): each failure shape must FAIL, its fixed
    # form must PASS.
    add("zt shape: probe piped through grep/tail, no pipefail",
        lambda p: p.update(
            script_content="python3 probe.py 2>&1 | grep DONE | tail -3\n"))
    add("pipe with pipefail passes", lambda p: p.update(
        script_content="set -o pipefail\npython3 probe.py 2>&1 | tail -3\n"),
        expect_pass=True)
    add("zp shape: download with no payload assert, no set -e",
        lambda p: p.update(
            script_content="kaggle datasets download -d x -p /tmp/y\n"
                           "echo DL_DONE\n"))
    add("download with set -e + test -s passes", lambda p: p.update(
        script_content="set -e\nkaggle datasets download -d x -p /tmp/y\n"
                       "test -s /tmp/y/f.zip\necho DL_OK\n"),
        expect_pass=True)
    add("zt shape: --no-deps install, no import smoke",
        lambda p: p.update(
            script_content="pip install --no-deps transformers\n"))
    add("--no-deps with set -e + import smoke passes", lambda p: p.update(
        script_content="set -e\npip install --no-deps transformers\n"
                       "python3 -c \"import transformers\"\n"),
        expect_pass=True)
    add("kaggle push without --no-run or success grep",
        lambda p: p.update(script_content="kaggle kernels push -p .\n"))
    add("kaggle push --no-run + success grep passes", lambda p: p.update(
        script_content="set -e\nkaggle kernels push --no-run -p . "
                       "2>&1 | tee push.log\ngrep -q 'successfully saved "
                       "without running' push.log\n"),
        expect_pass=True)
    add("zr shape: .items() on json.load, no isinstance",
        lambda p: p.update(
            script_type="py",
            script_content="import json\nm = json.load(open('x.json'))\n"
                           "for k, v in m.items():\n    pass\n"))
    add("json.load with isinstance guard passes", lambda p: p.update(
        script_type="py",
        script_content="import json\nm = json.load(open('x.json'))\n"
                       "assert isinstance(m, dict)\n"
                       "for k, v in m.items():\n    pass\n"),
        expect_pass=True)
    add("zu shape: RC=$? after bare command under set -e",
        lambda p: p.update(
            script_content="set -e\npython3 probe.py > probe.log 2>&1\n"
                           "RC=$?\ntail -20 probe.log\n"))
    add("if-guarded rc capture passes", lambda p: p.update(
        script_content="set -e\n"
                       "if ! python3 probe.py > probe.log 2>&1; then\n"
                       "  RC=$?\n  echo \"probe rc=$RC\"\n  exit 1\nfi\n"
                       "tail -20 probe.log\n"),
        expect_pass=True)
    add("set +e around rc capture passes", lambda p: p.update(
        script_content="set -e\nset +e\npython3 probe.py > probe.log 2>&1\n"
                       "RC=$?\nset -e\ntail -20 probe.log\n"),
        expect_pass=True)
    add("zw shape: file-search grep | head under pipefail, no || true",
        lambda p: p.update(
            script_content="set -euo pipefail\n"
                           "grep -rn 'torch>=' f.py | head -3\n"))
    add("file-search grep | head with || true passes", lambda p: p.update(
        script_content="set -euo pipefail\n"
                       "grep -rn 'torch>=' f.py | head -3 || true\n"),
        expect_pass=True)
    add("grep filtering a command's stdout is not the zw shape",
        lambda p: p.update(
            script_content="set -euo pipefail\n"
                           "cmd | grep DONE | tail -3\n"),
        expect_pass=True)
    add("zk shape: grep | head with || fallback under pipefail",
        lambda p: p.update(
            script_content="set +e\nset -o pipefail\n"
                           "grep -rin \"cudnn\" /mnt/x | head -8 "
                           "|| echo NO_CUDNN\n"))
    add("grep -m with || fallback passes", lambda p: p.update(
        script_content="set +e\nset -o pipefail\n"
                       "grep -m 8 -rin \"cudnn\" /mnt/x "
                       "|| echo NO_CUDNN\n"),
        expect_pass=True)
    add("zdd shape: producer | head under set -e + pipefail, no || true",
        lambda p: p.update(
            script_content="set -euo pipefail\n"
                           "ls -l /mnt/x | head -40\n"))
    add("producer | head with || true passes", lambda p: p.update(
        script_content="set -euo pipefail\n"
                       "ls -l /mnt/x | head -40 || true\n"),
        expect_pass=True)
    add("zy shape: bare || echo X_FAIL, exits 0",
        lambda p: p.update(
            script_content="set +e\nset -o pipefail\n"
                           "python3 -c \"import safetensors\" "
                           "2>&1 || echo IMPORTS_FAIL\n"
                           "echo DONE\n"))
    add("failure echo with exit 1 passes", lambda p: p.update(
        script_content="set +e\nset -o pipefail\n"
                       "python3 -c \"import safetensors\" "
                       "2>&1 || { echo IMPORTS_FAIL; exit 1; }\n"
                       "echo DONE\n"),
        expect_pass=True)
    add("failure flag exited on at the end passes", lambda p: p.update(
        script_content="set +e\nset -o pipefail\n"
                       "fail=0\n"
                       "python3 -c \"import safetensors\" "
                       "2>&1 || { echo IMPORTS_FAIL; fail=1; }\n"
                       "test $fail -eq 0 || exit 1\n"),
        expect_pass=True)
    add("zdp shape: git clone --sparse on remote URL",
        lambda p: p.update(
            script_content="set -e\n"
                           "git clone --depth 1 --filter=blob:none "
                           "--sparse https://github.com/x/y.git src\n"))
    add("no-checkout + sparse-checkout init/set passes", lambda p: p.update(
        script_content="set -e\n"
                       "git clone --depth 1 --filter=blob:none "
                       "--no-checkout https://github.com/x/y.git src\n"
                       "git -C src sparse-checkout init --cone\n"
                       "git -C src sparse-checkout set face-swap-local\n"
                       "git -C src checkout\n"
                       "test -f src/face-swap-local/setup.sh\n"),
        expect_pass=True)
    add("zen shape: grep BRE alternation backslash-pipe",
        lambda p: p.update(
            script_content="set -o pipefail\n"
                           "grep -m 5 -n 'def get_one_face\\|"
                           "def get_many_faces' src/face_analyser.py "
                           "|| true\n"))
    add("grep -E bare-pipe alternation passes", lambda p: p.update(
        script_content="set -o pipefail\n"
                       "grep -E -m 5 -n 'def get_one_face|"
                       "def get_many_faces' src/face_analyser.py "
                       "|| true\n"),
        expect_pass=True)

    add("syslogcap shape: bare grep -c under set -e",
        lambda p: p.update(
            script_content="set -e\nset -o pipefail\n"
                           "grep -c \"considering log /var/log/syslog\" "
                           "/tmp/logrotate-debug.txt\n"
                           "sudo logrotate -f /etc/logrotate.d/rsyslog\n"))
    add("informational grep -c with || true passes", lambda p: p.update(
        script_content="set -e\nset -o pipefail\n"
                       "grep -c \"considering log /var/log/syslog\" "
                       "/tmp/logrotate-debug.txt || true\n"
                       "sudo logrotate -f /etc/logrotate.d/rsyslog\n"),
        expect_pass=True)
    add("bare grep -q assertion under set -e passes", lambda p: p.update(
        script_content="set -e\n"
                       "grep -q 'size 50M' /etc/logrotate.d/rsyslog\n"
                       "echo CAP_OK\n"),
        expect_pass=True)

    SCRATCH.mkdir(parents=True, exist_ok=True)
    bad = 0
    for label, pkt, stem, expect_pass in cases:
        f = SCRATCH / (stem + ".json")
        f.write_text(json.dumps(pkt), encoding="utf-8")
        try:
            fails = check_packet(f)
        finally:
            f.unlink(missing_ok=True)
        passed = not fails
        ok = passed == expect_pass
        if not ok:
            bad += 1
        print("SELFTEST %-42s expect=%s got=%s %s"
              % (label, "PASS" if expect_pass else "FAIL",
                 "PASS" if passed else "FAIL", "OK" if ok else "** WRONG **"))
    print("SELFTEST %s (%d/%d correct)"
          % ("PASS" if bad == 0 else "FAILED", len(cases) - bad, len(cases)))
    return 1 if bad else 0


def main(argv):
    if argv and argv[0] == "--selftest":
        return selftest()
    if not argv:
        print(__doc__)
        return 2
    rc = 0
    for item in argv:
        fails = check_packet(item)
        if fails:
            rc = 1
            print("FAIL %s" % item)
            for reason in fails:
                print("  - %s" % reason)
        else:
            print("PASS %s" % item)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
