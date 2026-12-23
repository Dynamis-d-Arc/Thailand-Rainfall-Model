"""Run from the repository root with Python, pandas and NumPy. Reads saved scores only."""
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / Path("ML_Model_V2/trained_models/om_thailand_rain_v10_deploy")
build = "2026-10-28 02:59:33"
start, stop = "2026-10-31", "2026-12-16"  # Bangkok, exclusive stop
references = ["om_only", "climatology", "persistence_lag6h", "persistence_raw"]
targets = [f"h{h}_{mm}mm" for mm in ("0.1", "1.0") for h in (1, 3, 6)]


def scores(name):
    data = pd.read_csv(folder / f"v10_{name}_log_labels_v2.csv", parse_dates=["issue_local"])
    return data.loc[(data.model_build == build) & (data.issue_local >= start)
                    & (data.issue_local < stop)].copy()


def report():
    live, refs = scores("verification"), scores("baseline")
    assert live.provisional_share.eq(1).all()
    live["baseline"] = "live"
    data = pd.concat([live, refs[refs.baseline.isin(references)]], ignore_index=True)
    assert data.n.eq(833).all() and data.coverage.eq(1).all()
    assert (data.issue_local.dt.strftime("%Y%m%d_%H%M") == data.stamp).all()
    assert (data.tp + data.fn + data.fp + data.tn == data.n).all()
    assert data.assign(wet=data.tp + data.fn).groupby(["stamp","target"]).wet.nunique().eq(1).all()
    wide = data.pivot(index="issue_local", columns=["target","baseline"], values="brier")
    wide = wide.reindex(columns=pd.MultiIndex.from_product([targets, ["live"] + references])).dropna()
    assert len(wide) == 1090, "Snapshot changed. Review the sample before quoting this brief."
    print(f"{len(wide)} common issues, {len(wide)*833:,} cell forecasts per target")

    delays = []
    for issue in wide.index:
        file = folder / f"v10_predictions_{issue:%Y%m%d_%H%M}.csv"
        if not file.exists():
            file = folder / "archive" / (file.name + ".gz")
        with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf-8-sig") as f:
            row = next(csv.DictReader(f))
        assert row["model_build"] == build and row["label_version"] == "labels_v2"
        assert pd.Timestamp(row["issue_local"]) == issue
        delays.append((pd.Timestamp(row["written_local"]) - issue).total_seconds() / 60)
    print("Minutes from window start to saved file timestamp (min, median, p90, max)",
          np.round(np.percentile(delays,[0,50,90,100]),2))

    # Resample paired calendar days. Use sums so a missing hour does not reweight an issue.
    days = wide.groupby(wide.index.normalize()).sum()
    rng = np.random.default_rng(20261217)
    draws = rng.integers(0, len(days), (10000, len(days)))
    rows = []
    for target in targets:
        x = live.loc[(live.target == target) & live.issue_local.isin(wide.index)]
        tp, fp, fn, tn = x[["tp","fp","fn","tn"]].sum()
        mean = wide[target].mean()
        sampled = days[target][["live","om_only"]].to_numpy()[draws].sum(axis=1)
        low, high = np.percentile(1 - sampled[:,0] / sampled[:,1], [2.5, 97.5])
        rows.append(dict(target=target, issues=len(x), days=len(days),
                         **{f"brier_{k}": v for k,v in mean.items()},
                         reduction_vs_om=1-mean.live/mean.om_only, ci_low=low, ci_high=high,
                         recall=tp/(tp+fn), false_alarm_ratio=fp/(tp+fp),
                         prevalence=(tp+fn)/(tp+fp+fn+tn),tp=tp,fp=fp,fn=fn,tn=tn))
    print(pd.DataFrame(rows).to_csv(index=False, float_format="%.6f"))
    print("Files written at least an hour late", sum(np.array(delays) >= 60))
    for limit in (60, 30):
        early = wide.loc[np.array(delays) < limit]
        means = early.mean().unstack()
        print(f"Written before minute {limit} ({len(early)} issues), relative Brier reduction")
        print((1 - means.live / means.om_only).round(5))


if __name__ == "__main__":
    report()
