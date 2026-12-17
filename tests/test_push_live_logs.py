"""push_live_logs must publish the logs to their own branch, skip an unchanged push, chain
later pushes on the last one, and leave the working tree and current branch alone.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_push_live_logs.py -q
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Dashboard"))
import push_live_logs as pll  # noqa: E402


def run(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def test_push_branch_only(tmp_path, monkeypatch):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    run(tmp_path, "init", "--quiet", "--bare", str(remote))
    run(tmp_path, "init", "--quiet", "-b", "main", str(repo))
    run(repo, "config", "user.name", "t")
    run(repo, "config", "user.email", "t@example.com")
    run(repo, "remote", "add", "origin", str(remote))
    (repo / "keep.txt").write_text("user work\n")
    logs = repo / "logs"
    logs.mkdir()
    for name in pll.LOGS:
        (logs / name).write_text("issue_local,x\n2026-12-17 10:00:00,1\n")
        os.utime(logs / name, (1, 1))   # old enough to pass the quiet period
    monkeypatch.setattr(pll, "ROOT", repo)
    monkeypatch.setattr(pll, "PRED_DIR", logs)

    assert pll.push().startswith("pushed")
    assert sorted(run(remote, "ls-tree", "--name-only", "live-logs").split()) == sorted(pll.LOGS)
    assert pll.push() == "unchanged"

    with open(logs / pll.LOGS[0], "a") as f:
        f.write("2026-12-17 11:00:00,2\n")
    os.utime(logs / pll.LOGS[0], (1, 1))
    assert pll.push().startswith("pushed")
    assert run(remote, "rev-list", "--count", "live-logs") == "2"
    assert "11:00" in run(remote, "show", f"live-logs:{pll.LOGS[0]}")

    os.utime(logs / pll.LOGS[0])   # just written: wait for the next hour
    assert pll.push().startswith("a log is being written")
    # nothing of the user's was touched: no commit on main, nothing staged
    assert run(repo, "status", "--porcelain") == "?? keep.txt\n?? logs/"
    assert subprocess.run(["git", "rev-parse", "--verify", "--quiet", "main"], cwd=repo).returncode == 1
