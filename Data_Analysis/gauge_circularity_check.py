"""Does the Himawari gain survive a grader that never saw infrared?

IMERG, the label source, blends geostationary infrared into its estimate, so part of the
gain from Himawari IR features could be the label agreeing with itself. TMD rain gauges
are independent of any satellite. This scores the stored V13 out-of-fold probabilities
(IR model `hw_allseason` vs the `om_only` control) on the grid cells that contain a
Bangkok-region gauge, twice on identical rows: against the IMERG label and against a
gauge label built on the same window [t, t+h). No model is fitted.

    python Data_Analysis/gauge_circularity_check.py [n_bootstrap]

Outputs: ML_Model_V2/trained_models/om_thailand_rain_v19_gauge_check_labels_v2/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Thailand_Rain_V3 as v3  # noqa: E402
from BKK_Rain_V3 import PROJECT_ROOT, TARGET_NAMES, TARGETS, log  # noqa: E402

CACHE = v3.CACHE
OUTPUT_DIR = PROJECT_ROOT / "ML_Model_V2" / "trained_models" / f"om_thailand_rain_v19_gauge_check_{v3.LABEL_VERSION}"
UTC_OFFSET_HOURS = 7    # panel time is Asia/Bangkok, TMD utc_time is UTC (as in BKK_Rain_V5)
HALF_CELL_DEG = 0.125   # a gauge belongs to a 25 km cell when within half a cell of its centre
# The gauge stamp is taken as the hour it starts, like IMERG's. That is an assumption, so the
# gauge label is also built one hour early and one hour late and all three are reported.
STAMP_SHIFTS = [0, -1, 1]


def gauge_cell_hours():
    """Hourly max precipitation over the gauges inside each grid cell, local time."""
    with psycopg2.connect(**v3.DB_CONFIG) as conn:
        gauges = pd.read_sql(
            f"""SELECT station, utc_time + interval '{UTC_OFFSET_HOURS} hour' AS t_local,
                       avg(latitude) AS lat, avg(longitude) AS lon, avg(precipitation_mm) AS mm
                FROM "BKK_TMD_WEATHER_DATA"
                WHERE precipitation_mm >= 0 AND utc_time >= '2024-06-28'
                GROUP BY station, utc_time""", conn)
    grid = pd.read_csv(CACHE / "th_grid.csv")
    stations = gauges.groupby("station")[["lat", "lon"]].first()
    d_lat = np.abs(stations["lat"].to_numpy()[:, None] - grid["latitude"].to_numpy()[None, :])
    d_lon = np.abs(stations["lon"].to_numpy()[:, None] - grid["longitude"].to_numpy()[None, :])
    nearest = (d_lat + d_lon).argmin(axis=1)
    inside = (d_lat[np.arange(len(stations)), nearest] <= HALF_CELL_DEG) & \
             (d_lon[np.arange(len(stations)), nearest] <= HALF_CELL_DEG)
    stations["grid_number"] = np.where(inside, grid["grid_number"].to_numpy()[nearest], -1)
    log(f"{inside.sum()} of {len(stations)} gauges fall inside {stations.loc[inside, 'grid_number'].nunique()} grid cells")
    gauges = gauges.join(stations["grid_number"], on="station")
    gauges = gauges[gauges["grid_number"] >= 0]
    wide = gauges.pivot_table(index="t_local", columns="grid_number", values="mm", aggfunc="max")
    return wide.asfreq("h"), stations  # gap-free hourly index; missing hours stay NaN


def gauge_labels(wide, unit_id, forecast_time, shift):
    """1/0 per panel row and target, NaN unless every hour of the window has a gauge report."""
    out = np.full((len(unit_id), len(TARGETS)), np.nan, dtype="float32")
    position = wide.index.get_indexer(pd.DatetimeIndex(forecast_time)) + shift
    for cell in wide.columns:
        rows = np.flatnonzero((unit_id == cell) & (position >= 0))
        series = wide[cell].to_numpy()
        for i, (horizon, threshold) in enumerate(TARGETS):
            window = np.stack([series[np.clip(position[rows] + k, 0, len(series) - 1)] for k in range(horizon)])
            valid = np.isfinite(window).all(axis=0) & (position[rows] + horizon <= len(series))
            out[rows[valid], i] = (window[:, valid].max(axis=0) >= threshold)
    return out


def main(n_boot=1000):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    y = np.load(CACHE / "y.npy")
    tf = np.load(CACHE / "forecast_time.npy")
    unit_id = np.load(CACHE / "unit_id.npy")
    hw = np.load(CACHE / "oof_cal_hw_allseason.npy")
    om = np.load(CACHE / "oof_cal_om_only.npy")
    wide, stations = gauge_cell_hours()
    stations.to_csv(OUTPUT_DIR / "gauge_cells.csv")
    day = pd.DatetimeIndex(tf).normalize().to_numpy()
    rng = np.random.default_rng(19)

    rows = []
    for shift in STAMP_SHIFTS:
        g = gauge_labels(wide, unit_id, tf, shift)
        for i, name in enumerate(TARGET_NAMES):
            m = np.flatnonzero(np.isfinite(g[:, i]) & np.isfinite(hw[:, i]) & np.isfinite(om[:, i]))
            graders = {"imerg": y[m, i].astype("int8"), "gauge": g[m, i].astype("int8")}
            row = {"gauge_stamp_shift_h": shift, "target": name, "rows": len(m),
                   "days": int(len(np.unique(day[m]))), "cells": int(len(np.unique(unit_id[m]))),
                   "label_agreement": round(float((graders["imerg"] == graders["gauge"]).mean()), 4)}
            # day-block bootstrap: all rows of a local day move together
            days, day_index = np.unique(day[m], return_inverse=True)
            members = [np.flatnonzero(day_index == d) for d in range(len(days))]
            for grader, truth in graders.items():
                row[f"{grader}_base_rate"] = round(float(truth.mean()), 4)
                row[f"{grader}_om_roc"] = round(float(roc_auc_score(truth, om[m, i])), 4)
                row[f"{grader}_hw_roc"] = round(float(roc_auc_score(truth, hw[m, i])), 4)
                row[f"{grader}_ir_gain"] = round(row[f"{grader}_hw_roc"] - row[f"{grader}_om_roc"], 4)
                if shift == 0:
                    gains = []
                    for _ in range(n_boot):
                        pick = np.concatenate([members[d] for d in rng.integers(0, len(days), len(days))])
                        if truth[pick].min() == truth[pick].max():
                            continue
                        gains.append(roc_auc_score(truth[pick], hw[m, i][pick])
                                     - roc_auc_score(truth[pick], om[m, i][pick]))
                    row[f"{grader}_ir_gain_lo95"], row[f"{grader}_ir_gain_hi95"] = (
                        round(float(v), 4) for v in np.percentile(gains, [2.5, 97.5]))
            rows.append(row)
            log(f"shift {shift:+d} {name}: IR gain vs IMERG {row['imerg_ir_gain']:+.4f}, "
                f"vs gauge {row['gauge_ir_gain']:+.4f} ({len(m):,} rows)")
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "gauge_check.csv", index=False)
    meta = {
        "question": "Is the Himawari IR gain still there when the grader is a rain gauge, which no satellite feeds?",
        "method": "stored V13 out-of-fold probabilities (hw_allseason vs om_only), identical rows, "
                  "cells containing a TMD gauge; gauge label = max gauge in the cell >= threshold in every "
                  "hour-complete window [t, t+h); IMERG label = the panel's labels_v2",
        "n_bootstrap": n_boot, "interval": "95% day-block bootstrap, stamp shift 0 only",
        "caveats": ["Bangkok region only; the gauge table ends 2026-06-24 and has no Jan-Apr 2026",
                    "a gauge is a point and the cell is ~25 km, so the gauge label misses rain elsewhere "
                    "in the cell; ROC against gauges is expected to be lower for both models",
                    "gauge stamp convention assumed, see gauge_stamp_shift_h for the sensitivity"],
    }
    (OUTPUT_DIR / "gauge_check_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(table[table["gauge_stamp_shift_h"] == 0].drop(columns=["gauge_stamp_shift_h"]).to_string(index=False))
    print(table.pivot(index="target", columns="gauge_stamp_shift_h", values="gauge_ir_gain").loc[TARGET_NAMES])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
