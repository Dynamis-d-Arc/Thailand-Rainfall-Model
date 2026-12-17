"""Push this laptop's scoring logs to the `live-logs` branch for the online dashboard.

Only this laptop scores forecasts (it needs the database and Earth Engine), so the GitHub
Pages copy (.github/workflows/pages.yml) reads its skill panel from that branch. watchdog.py
calls this every hour; it pushes only when a log changed. It never touches the working
tree, the index or the current branch: the commit is built from blobs with git plumbing.

    python Dashboard/push_live_logs.py
"""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "ML_Model_V2" / "trained_models" / "om_thailand_rain_v10_deploy"
LOGS = ["v10_verification_log_labels_v2.csv", "v10_baseline_log_labels_v2.csv",
        "v10_health_log.csv", "v10_health_labeled_live_labels_v2.csv"]
BRANCH = "live-logs"
QUIET_S = 60   # predict writes the health log in place, so skip a log touched this recently


def git(*args, stdin=None):
    # never prompt for a login from a windowless scheduled task; fail and retry next hour
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    r = subprocess.run(["git", *args], cwd=ROOT, input=stdin.encode() if stdin else None,
                       capture_output=True, timeout=180, env=env,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()[:300]}")
    return r.stdout.decode().strip()


def push():
    files = [PRED_DIR / name for name in LOGS if (PRED_DIR / name).exists()]
    if any(time.time() - f.stat().st_mtime < QUIET_S for f in files):
        return "a log is being written, trying next hour"
    tree = git("mktree", stdin="".join(
        f"100644 blob {git('hash-object', '-w', str(f))}\t{f.name}\n" for f in files))
    try:
        parent = git("rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{BRANCH}")
    except RuntimeError:
        parent = None   # first push
    if parent and git("rev-parse", f"{parent}^{{tree}}") == tree:
        return "unchanged"
    commit = git("commit-tree", tree, *(["-p", parent] if parent else []),
                 "-m", "scoring logs from the laptop (Dashboard/push_live_logs.py)")
    git("push", "--quiet", "origin", f"{commit}:refs/heads/{BRANCH}")
    git("update-ref", f"refs/remotes/origin/{BRANCH}", commit)
    return f"pushed {commit[:7]}"


if __name__ == "__main__":
    print(push())
