"""The online dashboard rebuilds the hourly IR-health proxy from prediction CSVs; it must give
the same numbers that predict itself logged for those hours.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_build_pages.py -q
"""
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Dashboard"))
import build_pages  # noqa: E402
from rainwatch_server import PRED_DIR  # noqa: E402


def test_health_row_matches_predict_log():
    logged = pd.read_csv(PRED_DIR / "v10_health_log.csv").set_index("issue_local")
    checked = 0
    # archived snapshots are kept forever; the log has rows only for this PC's own runs
    for path in sorted((PRED_DIR / "archive").glob("v10_predictions_*.csv.gz"))[-72:]:
        df = pd.read_csv(path)
        issue = str(df["issue_local"].iloc[0])
        if df["written_by"].iloc[0] != "local" or issue not in logged.index:
            continue
        row, want = build_pages.health_row(df), logged.loc[issue]
        for col in ["ir_valid_share", "cold235_share_all", "cold235_share_flagged", "n_flagged_h1_10"]:
            got, exp = row[col], want[col]
            assert (got is None and math.isnan(exp)) or abs(got - exp) < 1e-9, (issue, col, got, exp)
        checked += 1
    assert checked >= 5, checked
