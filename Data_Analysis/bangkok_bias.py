"""Bangkok light-rain diagnostic. No fitting or imports of production models.

From repo root run python Data_Analysis/bangkok_bias.py extract once with local
Postgres, then run without arguments for an offline replay from the snapshot.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "ML_Model_V2/trained_models"
DEPLOY = MODELS / "om_thailand_rain_v10_deploy"
OUT = MODELS / "om_thailand_rain_v17_bangkok_labels_v2"
PANEL = OUT / "matched_windows.csv.gz"
BUILD = "2026-10-28 02:59:33"
GRIDS = [168, 169, 170, 182, 183, 184, 198, 199, 200]
START = pd.Timestamp("2026-11-11")
END = pd.Timestamp("2026-12-15 19:00")
HOURS = (1, 3, 6)


def extract():
    sys.path.insert(0, str(ROOT / "Dashboard"))
    import verify_imerg as verify

    with verify.psycopg2.connect(**verify.DB_CONFIG) as conn:
        conn.set_session(readonly=True)
        with conn.cursor() as cur:
            cur.execute("""
                SELECT grid_number, local_observation_time, precipitation_pixelmax_mm,
                       run_type, source_service, fetched_at AT TIME ZONE 'Asia/Bangkok'
                FROM "IMERG_THAILAND_DATA"
                WHERE grid_number = ANY(%s) AND is_complete_hour
                  AND local_observation_time BETWEEN '2024-10-28' AND '2026-12-16 00:00'
                  AND EXTRACT(MONTH FROM local_observation_time) IN (10,11,12)
                ORDER BY grid_number, local_observation_time
            """, (GRIDS,))
            obs = pd.DataFrame(cur.fetchall(), columns=["grid","t","mm","run","source","fetched"])
    obs["mm"] = obs.mm.astype(float)
    obs["gee"] = obs.source.str.startswith("Google").astype(int)
    obs["final"] = obs.run.eq("permanent").astype(int)
    obs = obs.set_index(["grid","t"])
    assert obs.index.is_unique
    pieces = []
    for stamp, issue, path in verify.prediction_issues():
        if not pd.Timestamp(BUILD).floor("h") <= issue <= END:
            continue
        f = pd.read_csv(path)
        if "model_build" not in f or f.model_build.iloc[0] != BUILD:
            continue
        f = f[f.grid_number.isin(GRIDS)].copy()
        assert sorted(f.grid_number) == GRIDS and f.label_version.eq("labels_v2").all()
        assert pd.to_datetime(f.issue_local).eq(issue).all()
        f["grid"], f["t"] = f.grid_number, issue
        pieces.append(f[["grid","t","hw_valid","hw_cold235_env_lag1"] +
                        [k for k in f if k.startswith(("p_h","om_p_h","flag_h"))]])
    a = pd.concat(pieces, ignore_index=True).sort_values(["t","grid"])
    assert not a.duplicated(["grid","t"]).any()
    log = pd.read_csv(DEPLOY / "v10_verification_log_labels_v2.csv",
                      parse_dates=["issue_local","scored_at"])
    log = log[log.model_build.eq(BUILD) & log.issue_local.isin(a.t)]
    assert log.groupby("issue_local").target.nunique().eq(6).all()
    a["scored"] = a.t.map(log.groupby("issue_local").scored_at.max())
    for year in [2024, 2025, 2026]:
        t = a.t - pd.DateOffset(years=2026-year)
        z = [obs.reindex(pd.MultiIndex.from_arrays([a.grid, t + pd.Timedelta(hours=i)]))
             for i in range(6)]
        mm = np.column_stack([v.mm for v in z])
        assert np.isfinite(mm).all()
        if year == 2026:
            fetched = np.column_stack([v.fetched for v in z]).max(axis=1)
            a["latest_fetch"] = pd.Series(fetched,index=a.index).groupby(a.t).transform("max")
            assert a[["latest_fetch","scored"]].notna().all().all()
        for h in HOURS:
            a[f"mm{year}_{h}"] = mm[:, :h].max(axis=1)
        a[f"gee{year}"] = np.column_stack([v.gee for v in z]).min(axis=1)
        a[f"final{year}"] = np.column_stack([v.final for v in z]).min(axis=1)
    OUT.mkdir(exist_ok=True, parents=True)
    a.to_csv(PANEL, index=False, compression={"method":"gzip","mtime":0})
    print(len(a), a.t.min(), a.t.max())


def shift(p, delta):
    p = np.clip(p, 0.0001, 0.9999)
    return 1 / (1 + ((1 - p) / p) * np.exp(-delta))


def offset(p, y):
    # One shared log-odds shift across the nine cells, per horizon.
    lo, hi = -8., 8.
    rate = y.mean()
    for _ in range(32):
        mid = (lo + hi) / 2
        if shift(p, mid).mean() > rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def walk(a):
    blocks, fits = [], []
    for day, now in a[a.t >= START].groupby(a.t.dt.normalize()):
        eligible = a.t <= day - pd.Timedelta(hours=30)
        past = a[eligible & (a.scored < day) & (a.latest_fetch < day)]
        assert not past.empty
        assert past.t.max() + pd.Timedelta(hours=6) <= day - pd.Timedelta(days=1)
        out = now.copy()
        last = 0
        for h in HOURS:
            col = f"p_h{h}_0.1mm"
            y = (past[f"mm2026_{h}"] >= 0.1).to_numpy()
            delta = offset(past[col].to_numpy(), y)
            # Enforce nested 0.1 mm forecasts and a floor at the corresponding
            # live 1 mm probability. Never modify any original probability or flag.
            last = np.maximum(np.maximum(last, now[f"p_h{h}_1.0mm"].to_numpy()),
                              shift(now[col].to_numpy(), delta))
            out[f"candidate_{h}"] = last
            out[f"past_rate_{h}"] = y.mean()
            fits.append(dict(day=day, horizon=h, last_issue=past.t.max(),
                             latest_fetch=past.latest_fetch.max(), last_score=past.scored.max(),
                             excluded_issues=(eligible.sum()-len(past))//len(GRIDS),
                             rows=len(past), rate=y.mean(), shift=delta))
        blocks.append(out)
    return pd.concat(blocks), pd.DataFrame(fits)


def report():
    from sklearn.metrics import roc_auc_score
    a = pd.read_csv(PANEL, parse_dates=["t","latest_fetch","scored"], float_precision="round_trip")
    assert not a.duplicated(["grid","t"]).any()
    assert (a.groupby("t").size() == len(GRIDS)).all() and set(a.grid) == set(GRIDS)
    assert a.t.max() == END and a.t.min() == pd.Timestamp("2026-10-28 03:00")
    b, fits = walk(a)
    assert b.t.nunique() == 830 and b.final2026.eq(0).all()
    fits.to_csv(OUT / "daily_fits.csv", index=False)
    scores, hist, slices = [], [], []
    days, ix = np.unique(b.t.dt.normalize(), return_inverse=True)
    draws = np.random.default_rng(170).integers(len(days), size=(5000,len(days)))
    counts = np.bincount(ix)[draws].sum(axis=1)
    for h, threshold in zip(HOURS, [.35, .40, .40]):
        name = f"h{h}_0.1mm"
        p, q = b[f"p_{name}"], b[f"p_h{h}_1.0mm"]
        mm = b[f"mm2026_{h}"]
        y = (mm >= 0.1).astype(float)
        for yr in [2024,2025,2026]:
            m = b[f"mm{yr}_{h}"]
            hist.append(dict(h=h, year=yr, rows=len(m), any_rain=(m>=.1).mean(),
                             light_only=((m>=.1)&(m<1)).mean(), at_least_1=(m>=1).mean(),
                             permanent=b[f"final{yr}"].mean(), gee_only=b[f"gee{yr}"].mean()))
        for variant, prob in [("live",p), ("no_IR",b[f"om_p_{name}"]),
                              ("past_rate",b[f"past_rate_{h}"]), ("offset",b[f"candidate_{h}"])]:
            assert np.isfinite(prob).all()
            sq = (prob-y)**2
            change = np.bincount(ix, weights=sq-(p-y)**2)[draws].sum(axis=1)/counts
            lo, hi = np.percentile(change,[2.5,97.5])
            row = dict(h=h, variant=variant, mean=prob.mean(), observed=y.mean(),
                       brier=sq.mean(), delta_low=lo, delta_high=hi, auc=roc_auc_score(y,prob))
            if variant in ("live","offset"):
                flags = (b[f"flag_{name}"].astype(bool) if variant=="live" else prob>=threshold)
                row.update(threshold=threshold, alerts=flags.sum(), caught=int(y[flags].sum()),
                           events=int(y.sum()), recall=y[flags].sum()/y.sum(),
                           false_share=1-y[flags].mean(), implied_light=(prob-q).mean(),
                           mean_1mm=q.mean(), crossings=(prob<q).sum())
            scores.append(row)
        for group, keys in {
            "grid": b.grid, "six_hour_block_start": b.t.dt.hour//6*6,
            "all_gee": b.gee2026, "valid_ir": b.hw_valid,
            "probability_upper": pd.cut(p,[-.01,.1,.3,.5,.7,.9,1],labels=[.1,.3,.5,.7,.9,1]),
            "week_from_start": (b.t-START).dt.days//7+1,
            "cloud": np.where(b.hw_valid==0,"missing",
                              np.where(b.hw_cold235_env_lag1>0,"cold","no_cold"))
        }.items():
            for key, part in b.groupby(keys, observed=True):
                i = part.index
                slices.append(dict(h=h, group=group, value=key, n=len(i), live=p[i].mean(),
                                   observed=y[i].mean(), no_ir=part[f"om_p_{name}"].mean(),
                                   offset=part[f"candidate_{h}"].mean(),
                                   brier_live=((p[i]-y[i])**2).mean(),
                                   brier_offset=((part[f"candidate_{h}"]-y[i])**2).mean()))
    for rows, filename in [(scores,"scores"),(hist,"history"),(slices,"slices")]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"{filename}.csv",index=False)
        if filename!="slices":
            print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv)==1:
        report()
    elif sys.argv[1:]==["extract"]:
        extract()
    else:
        raise SystemExit("Run with extract for a database snapshot or no arguments to replay.")
