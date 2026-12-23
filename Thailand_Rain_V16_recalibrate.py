# %% [markdown]
# # Thailand_Rain_V16 — correcting live percentages that run too high
#
# The live any-rain probabilities are higher than the observed rain frequency since the
# 2026-10-28 fit, mostly in central Thailand. This experiment learns a correction from past live
# forecasts and scores it on later days. It never refits, replaces or re-thresholds the live
# models (frozen 2026-10-30); it only reads prediction files and IMERG.
#
# Corrections, all two-parameter logistic maps on logit(p), so order inside a region is kept:
#   national   one map per target
#   regional   one map per target and latitude band (south <11N, centre 11-15N, north >15N)
#   local      regional plus one offset per cell, shrunk towards zero
#
# Walk-forward: the forecasts of local day D are corrected by maps fitted only on issues whose
# 6 h window ended at least 24 h before D began. The first 14 days are for fitting only.
#
# Usage:
#     python Thailand_Rain_V16_recalibrate.py build      # join live forecasts with IMERG
#     python Thailand_Rain_V16_recalibrate.py evaluate   # walk-forward scores + bootstrap
#     python Thailand_Rain_V16_recalibrate.py fit        # maps from all data, for inspection only
#
# ## Result (2026-12-16, labels_v2; v16_scores.csv, v16_reliability.csv, v16_split.json)
#
# Test 2026-11-11 .. 2026-12-15: 830 issues, 691,390 rows. Intervals are 95% day-block bootstrap.
# - Any rain (0.1 mm): `local` is best. Brier falls at every horizon nationally (h1 0.0546 ->
#   0.0511, h3 0.0770 -> 0.0712, h6 0.1035 -> 0.0940), all intervals below zero, and pooled ROC
#   does not fall.
# - Nine Bangkok cells, h6: mean forecast 0.486 -> 0.265 against 0.156 observed. Better, still
#   too high. Pooled ROC there slips 0.753 -> 0.734.
# - Alerts re-thresholded on past days, Bangkok h6 any rain: alert rate 0.59 -> 0.28, but caught
#   rain 0.85 -> 0.64. False alarms are still 0.64 of alerts.
# - 1.0 mm: no clear national gain at any horizon, and `national` is worse in the centre at h3
#   and h6. Leave these targets uncorrected.
# - The bias is recent. Bangkok V13 OOF means match observed over 2024-07..2026-07 (h6 any rain
#   0.547 vs 0.561) but run high from 2026-04 on, and ran low in 2025-11. A correction must keep
#   refitting on recent days; `v16_maps_not_live.json` is a snapshot for inspection.
# - Five test weeks in one season, graded on provisional IMERG. The design was chosen after the
#   overall bias had been seen on this period, so confirm it on days after 2026-12-15.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Dashboard"))

import verify_imerg as verify                                               # noqa: E402
from BKK_Rain_V3 import PROBABILITY_THRESHOLDS_TO_TEST, TARGET_NAMES, log  # noqa: E402
from compare_providers import BKK_GRIDS                                     # noqa: E402

OUTPUT_DIR = (ROOT / "ML_Model_V2" / "trained_models"
              / f"om_thailand_rain_v16_recalibrate_{verify.LABEL_VERSION}")
PAIRS_PATH = OUTPUT_DIR / "v16_pairs.joblib"          # regenerable, gitignored
LIVE_BUILD = "2026-10-28 02:59:33"
MIN_FIT_DAYS = 14
GAP_H = verify.MAX_LEAD + 24
CELL_PRIOR = 20.0     # pseudo-information; about 8 days of hourly rows at p(1-p) = 0.1
DIN_DAENG_GRID = 183
VARIANTS = ["national", "regional", "local"]
BINS = 10


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.001, 0.999)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def bands(lat):
    return np.digitize(lat, [11.0, 15.0])     # 0 south, 1 centre, 2 north


# %%
def phase_build():
    issues = [i for i in verify.prediction_issues() if i[1] >= pd.Timestamp(LIVE_BUILD).floor("h")]
    conn = verify.psycopg2.connect(**verify.DB_CONFIG)
    try:
        pmax, _ = verify.load_labels(conn, issues[0][1], issues[-1][1] + pd.Timedelta(hours=6))
    finally:
        conn.close()
    frames = []
    for _, issue, path in issues:
        pred = pd.read_csv(path)
        hours = verify.lead_hours(issue)
        if "model_build" not in pred or str(pred["model_build"].iloc[0]) != LIVE_BUILD:
            continue
        if not all(h in pmax.columns for h in hours):
            continue
        mm = pmax[hours].reindex(pred["grid_number"]).to_numpy(dtype=float)
        if not np.isfinite(mm).all():
            continue
        out = {"grid": pred["grid_number"], "band": bands(pred["latitude"]), "t": issue}
        for name, h, thr in verify.targets_from_columns(pred.columns):
            out[f"p_{name}"] = pred[f"p_{name}"]
            out[f"flag_{name}"] = pred[f"flag_{name}"]
            out[f"y_{name}"] = (mm[:, :h] >= thr).any(axis=1).astype("int8")
        frames.append(pd.DataFrame(out))
    pairs = pd.concat(frames, ignore_index=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_pickle(PAIRS_PATH, compression=None)
    log(f"{pairs['t'].nunique():,} issues, {len(pairs):,} rows, {pairs['t'].min()} .. {pairs['t'].max()}")


# %%
def fit_line(z, y):
    """Logistic (intercept, slope) of y on z; rows are pooled by score value for speed."""
    from sklearn.linear_model import LogisticRegression
    g = pd.DataFrame({"z": np.round(z, 6), "y": y}).groupby("z")["y"].agg(["sum", "size"])
    zz = np.tile(g.index.to_numpy(), 2)[:, None]
    w = np.concatenate([g["sum"], g["size"] - g["sum"]]).astype(float)
    yy = np.repeat([1, 0], len(g))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(zz[w > 0], yy[w > 0], sample_weight=w[w > 0])
    a, b = float(m.intercept_[0]), float(m.coef_[0, 0])
    assert b > 0, f"correction would reverse the ranking (slope {b:.3f})"
    return a, b


def fit_maps(z, y, band, grid):
    national = fit_line(z, y)
    regional = {int(b): fit_line(z[band == b], y[band == b]) for b in np.unique(band)}
    p = apply_maps({"regional": regional}, "regional", z, band, grid)
    s = pd.DataFrame({"g": grid, "r": y - p, "i": p * (1 - p)}).groupby("g").sum()
    cells = (s["r"] / (s["i"] + CELL_PRIOR)).to_dict()      # one shrunken Newton step
    return {"national": national, "regional": regional, "cells": cells}


def apply_maps(maps, variant, z, band, grid):
    if variant == "national":
        a, b = maps["national"]
        return expit(a + b * z)
    ab = np.array([maps["regional"][k] for k in range(3)])
    s = ab[band, 0] + ab[band, 1] * z
    if variant == "local":
        s = s + pd.Series(grid).map(maps["cells"]).fillna(0.0).to_numpy()
    return expit(s)


def best_f1_threshold(p, y):
    """BKK_Rain_V3.pick_threshold from one histogram."""
    cand = np.asarray(PROBABILITY_THRESHOLDS_TO_TEST, dtype=float)
    k = np.searchsorted(cand, p, side="right")
    tp = np.bincount(k, y, len(cand) + 1)[::-1].cumsum()[::-1][1:]
    n = np.bincount(k, minlength=len(cand) + 1)[::-1].cumsum()[::-1][1:]
    return float(cand[np.argmax(2 * tp / (n + y.sum()))])


def fit_rows(t, day):
    """Issues whose labels are complete at least 24 h before `day` starts."""
    return t <= np.datetime64(day) - np.timedelta64(GAP_H, "h")


def walk_forward(d):
    t = d["t"].to_numpy()
    day = d["t"].dt.normalize().to_numpy()
    days = np.unique(day)
    test_days = days[days >= days[0] + np.timedelta64(MIN_FIT_DAYS, "D")]
    band, grid = d["band"].to_numpy(), d["grid"].to_numpy()
    test = day >= test_days[0]
    out = d.loc[test, ["grid", "band", "t"]].copy()
    for name in TARGET_NAMES:
        z, y = logit(d[f"p_{name}"]), d[f"y_{name}"].to_numpy()
        corrected = {v: np.full(len(d), np.nan) for v in VARIANTS}
        flags = {v: np.zeros(len(d), dtype="int8") for v in VARIANTS}
        for D in test_days:
            past, now = fit_rows(t, D), day == D
            maps = fit_maps(z[past], y[past], band[past], grid[past])
            for v in VARIANTS:
                thr = best_f1_threshold(apply_maps(maps, v, z[past], band[past], grid[past]), y[past])
                corrected[v][now] = apply_maps(maps, v, z[now], band[now], grid[now])
                flags[v][now] = corrected[v][now] >= thr
        out[f"y_{name}"] = y[test]
        out[f"live|{name}"], out[f"flag|live|{name}"] = d.loc[test, f"p_{name}"], d.loc[test, f"flag_{name}"]
        for v in VARIANTS:
            out[f"{v}|{name}"], out[f"flag|{v}|{name}"] = corrected[v][test], flags[v][test]
        log(f"  walked {name}")
    assert not out.isna().any().any()
    return out


def day_sums(p, y, day_idx, n_days):
    """Per-day Brier sum, count and per-bin forecast-minus-observed sums."""
    b = np.minimum((p * BINS).astype(int), BINS - 1)
    gap = np.bincount(day_idx * BINS + b, p - y, n_days * BINS).reshape(n_days, BINS)
    return np.bincount(day_idx, (p - y) ** 2, n_days), np.bincount(day_idx, minlength=n_days), gap


def brier_ece(sums, w):
    sq, n, gap = sums
    return np.array([w @ sq, np.abs(w @ gap).sum()]) / (w @ n)


def phase_evaluate(n_reps=1000):
    from sklearn.metrics import roc_auc_score
    o = walk_forward(pd.read_pickle(PAIRS_PATH, compression=None))
    log(f"test {o['t'].min()} .. {o['t'].max()}, {o['t'].nunique()} issues, {len(o):,} rows")
    areas = {"Thailand": np.ones(len(o), bool), "south": o["band"] == 0, "centre": o["band"] == 1,
             "north": o["band"] == 2, "Bangkok 9 cells": o["grid"].isin(BKK_GRIDS),
             "Din Daeng cell": o["grid"] == DIN_DAENG_GRID}
    rng = np.random.default_rng(160)
    rows, rel = [], []
    for area, mask in areas.items():
        a = o[mask]
        days, di = np.unique(a["t"].dt.normalize(), return_inverse=True)
        draws = np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
                          for _ in range(n_reps)]).astype(float)
        for name in TARGET_NAMES:
            y = a[f"y_{name}"].to_numpy().astype(float)
            sums = {v: day_sums(a[f"{v}|{name}"].to_numpy(), y, di, len(days)) for v in ["live", *VARIANTS]}
            boot_live = np.array([brier_ece(sums["live"], w) for w in draws])
            for v in ["live", *VARIANTS]:
                p, f = a[f"{v}|{name}"].to_numpy(), a[f"flag|{v}|{name}"].to_numpy() == 1
                brier, ece = brier_ece(sums[v], np.ones(len(days)))
                diff = np.array([brier_ece(sums[v], w) for w in draws]) - boot_live
                lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
                rows.append({"area": area, "target": name, "variant": v, "rows": len(a), "days": len(days),
                             "mean_forecast": p.mean(), "observed_rate": y.mean(), "brier": brier,
                             "brier_minus_live_low": lo[0], "brier_minus_live_high": hi[0], "ece": ece,
                             "ece_minus_live_low": lo[1], "ece_minus_live_high": hi[1],
                             "roc_auc": roc_auc_score(y, p), "alert_rate": f.mean(),
                             "caught": f[y == 1].mean(), "false_alarm_ratio": (y[f] == 0).mean() if f.any() else np.nan})
                b = np.minimum((p * BINS).astype(int), BINS - 1)
                for k, g in pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b"):
                    rel.append({"area": area, "target": name, "variant": v, "bin": k / BINS,
                                "n": len(g), "mean_forecast": g["p"].mean(), "observed_rate": g["y"].mean()})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUTPUT_DIR / "v16_scores.csv", index=False)
    pd.DataFrame(rel).to_csv(OUTPUT_DIR / "v16_reliability.csv", index=False)
    (OUTPUT_DIR / "v16_split.json").write_text(json.dumps({
        "live_build": LIVE_BUILD, "label_version": verify.LABEL_VERSION, "min_fit_days": MIN_FIT_DAYS,
        "gap_hours": GAP_H, "cell_prior": CELL_PRIOR, "test": f"{o['t'].min()} .. {o['t'].max()}",
        "issues": int(o["t"].nunique()), "rows": len(o), "bootstrap": f"{n_reps} day blocks"}, indent=2))
    pd.set_option("display.width", 220)
    print(scores.drop(columns=["rows", "days"]).round(4).to_string(index=False))


# %%
def phase_fit():
    d = pd.read_pickle(PAIRS_PATH, compression=None)
    maps = {n: fit_maps(logit(d[f"p_{n}"]), d[f"y_{n}"].to_numpy(), d["band"].to_numpy(), d["grid"].to_numpy())
            for n in TARGET_NAMES}
    (OUTPUT_DIR / "v16_maps_not_live.json").write_text(json.dumps(
        {"fitted_on": f"{d['t'].min()} .. {d['t'].max()}", "maps": maps}, indent=1))
    stamp, _, path = verify.prediction_issues()[-1]
    pred = pd.read_csv(path).query("grid_number == @DIN_DAENG_GRID")
    for n in TARGET_NAMES:
        z, b, g = logit(pred[f"p_{n}"]), bands(pred["latitude"]), pred["grid_number"].to_numpy()
        log(f"{stamp} Din Daeng {n}: live {pred[f'p_{n}'].iloc[0]:.2f} -> "
            + ", ".join(f"{v} {apply_maps(maps[n], v, z, b, g)[0]:.2f}" for v in VARIANTS))


if __name__ == "__main__":
    phases = {"build": phase_build, "evaluate": phase_evaluate, "fit": phase_fit}
    if len(sys.argv) != 2 or sys.argv[1] not in phases:
        raise SystemExit("use build | evaluate | fit")
    phases[sys.argv[1]]()
