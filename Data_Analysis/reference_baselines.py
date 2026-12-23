"""How far is the nationwide model above two simple references on the same rows?

Scores the stored V13 out-of-fold probabilities beside
  raw_ecmwf    the archived ECMWF rain summed over the target window, used directly as the score
  climatology  how often the target was met in that cell, calendar month and hour, counted from
               the other two-month blocks only (shrunk to their base rate by 5 pseudo-rows)
No model is fitted.

    python Data_Analysis/reference_baselines.py

Outputs: ML_Model_V2/trained_models/om_thailand_rain_v20_reference_baselines_labels_v2/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Thailand_Rain_V3 as v3  # noqa: E402
from BKK_Rain_V3 import FEATURE_COLUMNS, PROJECT_ROOT, TARGET_NAMES, TARGETS, log  # noqa: E402

CACHE = v3.CACHE
OUTPUT_DIR = PROJECT_ROOT / "ML_Model_V2" / "trained_models" / f"om_thailand_rain_v20_reference_baselines_{v3.LABEL_VERSION}"
WET_MONTHS = [5, 6, 7, 8, 9, 10]
PSEUDO_ROWS = 5


def rain_ahead(unit_id, hour):
    """Archived ECMWF rain for the hours t+1..t+6. Open-Meteo stamps an hour by its END, so
    stamps t+1..t+h cover the label window [t, t+h). The panel keeps every 4th hour, so the
    values come from the lag columns of the same cell's rows at t+4 and t+8."""
    x = np.load(CACHE / "base_X.npy", mmap_mode="r")
    cols = [FEATURE_COLUMNS.index(c) for c in
            ("precipitation", "precipitation_lag_1h", "precipitation_lag_2h", "precipitation_lag_3h")]
    rain = np.empty((len(hour), 4), dtype="float32")
    for a in range(0, len(hour), 400_000):
        rain[a:a + 400_000] = np.asarray(x[a:a + 400_000])[:, cols]
    key = unit_id.astype("int64") * 10**7 + hour
    order = np.argsort(key)
    ranked = key[order]

    def row_at(ahead):
        pos = np.clip(np.searchsorted(ranked, key + ahead), 0, len(ranked) - 1)
        return np.where(ranked[pos] == key + ahead, order[pos], -1)

    r4, r8 = row_at(4), row_at(8)
    out = np.column_stack([rain[r4, 3], rain[r4, 2], rain[r4, 1], rain[r4, 0], rain[r8, 3], rain[r8, 2]])
    out[(r4 < 0) | (r8 < 0)] = np.nan
    return out


def climatology(y, group, fold, n_groups):
    """Out-of-fold event frequency per group, never counting the block being scored."""
    total, count = np.bincount(group, y, n_groups), np.bincount(group, minlength=n_groups)
    out = np.empty(len(y))
    for f in np.unique(fold):
        m = fold == f
        s = total - np.bincount(group[m], y[m], n_groups)
        c = count - np.bincount(group[m], minlength=n_groups)
        out[m] = ((s + PSEUDO_ROWS * y[~m].mean()) / (c + PSEUDO_ROWS))[group[m]]
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    y = np.load(CACHE / "y.npy")
    unit_id = np.load(CACHE / "unit_id.npy")
    stamp = pd.DatetimeIndex(np.load(CACHE / "forecast_time.npy"))
    hour = stamp.to_numpy().astype("datetime64[h]").astype("int64")
    om = np.load(CACHE / "oof_cal_om_only.npy", mmap_mode="r")
    hw = np.load(CACHE / "oof_cal_hw_allseason.npy", mmap_mode="r")
    ahead = rain_ahead(unit_id, hour)
    month_index = stamp.year.to_numpy() * 12 + stamp.month.to_numpy() - 1
    fold = (month_index - month_index.min()) // 2          # the 13 two-month blocks
    assert len(np.unique(fold)) == 13
    hours, hour_slot = np.unique(stamp.hour, return_inverse=True)
    cells, cell = np.unique(unit_id, return_inverse=True)
    group = (cell * 12 + stamp.month.to_numpy() - 1) * len(hours) + hour_slot
    complete = np.isfinite(ahead).all(axis=1)
    wet = np.isin(stamp.month, WET_MONTHS)
    log(f"{complete.sum():,} of {len(y):,} rows have ECMWF rain for the whole window")

    rows = []
    for i, (name, (horizon, _)) in enumerate(zip(TARGET_NAMES, TARGETS)):
        truth = y[:, i].astype("float64")
        scores = {"raw_ecmwf": ahead[:, :horizon].sum(axis=1),
                  "climatology": climatology(truth, group, fold, len(cells) * 12 * len(hours)),
                  "om_only": np.asarray(om[:, i], dtype="float64"),
                  "hw_allseason": np.asarray(hw[:, i], dtype="float64")}
        for part, m in [("all", complete), ("wet_season", complete & wet)]:
            t = truth[m]
            row = {"target": name, "slice": part, "rows": int(m.sum()), "base_rate": t.mean()}
            row |= {f"{k}_roc": roc_auc_score(t, s[m]) for k, s in scores.items()}
            brier = {k: np.mean((s[m] - t) ** 2) for k, s in scores.items() if k != "raw_ecmwf"}
            brier["constant"] = t.mean() * (1 - t.mean())
            row |= {f"{k}_brier": v for k, v in brier.items()}
            row["bss_vs_constant"] = 1 - brier["hw_allseason"] / brier["constant"]
            row["bss_vs_climatology"] = 1 - brier["hw_allseason"] / brier["climatology"]
            rows.append(row)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_DIR / "reference_baselines.csv", index=False)
    (OUTPUT_DIR / "reference_baselines_metadata.json").write_text(json.dumps({
        "question": "Does the nationwide model beat the raw ECMWF rain and climatology on the cross-validation rows?",
        "method": "stored V13 out-of-fold probabilities, identical rows for every column",
        "caveats": ["raw ECMWF rain is an amount, so it is ranked (ROC-AUC) and has no Brier score",
                    "archived ECMWF values can come from a fresher run than a live forecast would have, "
                    "which favours the raw ECMWF column"],
    }, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
