"""Build the static GitHub Pages copy of the dashboard (run by .github/workflows/pages.yml).

The page only reads JSON from data/, so the online copy needs no server: this converts the
cloud prediction CSVs with the server's own code. Nothing here touches the live models.
The skill panel and the labelled IR-health months come from the logs committed to main,
so online they are only as fresh as the last data commit; the hourly live IR proxy is
rebuilt from the prediction CSVs, so it stays current.

    python Dashboard/build_pages.py <dir with v10_predictions_*.csv> <site dir>
"""
import json
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd

import rainwatch_server as server

LOGS = ["v10_verification_log_labels_v2.csv", "v10_baseline_log_labels_v2.csv",
        "v10_health_log.csv", "v10_health_labeled_live_labels_v2.csv"]


def health_row(df):
    """The live IR proxy row that Thailand_Rain_V10_deploy.py predict logs, from its CSV."""
    valid = df["hw_valid"].to_numpy() > 0
    cold = df["hw_cold235_env_lag1"].to_numpy() > 0
    flagged = df["flag_h1_1.0mm"].to_numpy() == 1
    share = lambda mask: round(float(cold[mask].mean()), 4) if mask.any() else None
    return {"issue_local": str(df["issue_local"].iloc[0]),
            "ir_valid_share": round(float(valid.mean()), 4),
            "cold235_share_all": share(valid),
            "cold235_share_flagged": share(valid & flagged),
            "n_flagged_h1_10": int(flagged.sum())}


def add_health_rows(work, csvs):
    """Fill the hours the committed health log lacks (the cloud job does not publish it)."""
    path = work / "v10_health_log.csv"
    logged = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["issue_local"])
    have = set(logged["issue_local"].astype(str))
    rows = []
    for p in csvs:
        df = pd.read_csv(p)
        if str(df["issue_local"].iloc[0]) not in have:
            rows.append(health_row(df))
    if rows:
        logged = pd.concat([logged, pd.DataFrame(rows)], ignore_index=True)
    logged.sort_values("issue_local").to_csv(path, index=False)


def main(csv_dir, site):
    data = site / "data"
    data.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    for name in LOGS:
        if (server.PRED_DIR / name).exists():
            shutil.copy2(server.PRED_DIR / name, work)
    cutoff = f"{server.bkk_now() - timedelta(days=server.RETENTION_DAYS):%Y%m%d_%H%M}"
    csvs = [p for p in sorted(csv_dir.glob("v10_predictions_*.csv"))
            if p.stem.removeprefix("v10_predictions_") >= cutoff]
    if not csvs:
        sys.exit(f"no prediction CSVs newer than {cutoff} in {csv_dir}")
    for p in csvs:
        shutil.copy2(p, work)
    add_health_rows(work, csvs)

    server.PRED_DIR, server.DATA = work, data
    stamps = server.convert_all()
    # Score the 14 days up to the newest graded hour, not up to now: the committed log can be
    # a week old, and against the wall clock the panel would show its whole history instead.
    vlog = work / "v10_verification_log_labels_v2.csv"
    if vlog.exists():
        newest = pd.read_csv(vlog, usecols=["issue_local"], parse_dates=["issue_local"])["issue_local"].max()
        graded_at = (newest + timedelta(hours=6 + server.VERIFY_MIN_AGE_H)).to_pydatetime()
        wall_clock, server.bkk_now = server.bkk_now, lambda: graded_at
        try:
            server.build_verification(stamps)
        finally:
            server.bkk_now = wall_clock

    shutil.copy2(Path(server.__file__).with_name("index.html"), site / "index.html")
    # cloud forecasts land about 25 past the hour and the site redeploys a few minutes later
    (data / "status.json").write_text(json.dumps(
        {"predict_enabled": True, "running": False, "last_error": None, "run_minute": 30,
         "built": server.bkk_now().isoformat(timespec="seconds")}))
    print(f"built {len(stamps)} hours, latest {stamps[-1]}, into {site}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
