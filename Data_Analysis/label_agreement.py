"""How often do the gauge, IMERG and Open-Meteo agree that an hour is rainy? (Jaccard Index)

Reads the 7,157 Bangkok station-hours saved by compare_v0_v1_on_imerg.py, where all three
records exist. No database and no model needed.

    python Data_Analysis/label_agreement.py

Writes report_evidence/label_agreement_jaccard.csv. `old` is the IMERG label window those rows
were saved with, one hour late (Docs/label_fix_2026-10-27.md). `corrected` moves IMERG back one hour,
on the rows whose previous hour is also present.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAIRS = [("tmd", "imerg"), ("om", "imerg"), ("tmd", "om")]


def jaccard(a, b):
    return (a & b).sum() / (a | b).sum()


def main():
    rows = pd.read_csv(HERE / "v0_v1_common_rows.csv.gz", parse_dates=["t_local"])
    imerg = [c for c in rows if c.startswith("imerg_label_")]
    # stamps are hour starts, so the corrected label at t is the one saved at t-1
    earlier = rows[["station", "t_local"] + imerg].assign(t_local=rows.t_local + pd.Timedelta("1h"))
    fixed = rows.drop(columns=imerg).merge(earlier, on=["station", "t_local"])
    out = [{"imerg_window": window, "horizon_h": h, "pair": f"{a}~{b}", "rows": len(d),
            "jaccard": round(jaccard(d[f"{a}_label_{h}h"] == 1, d[f"{b}_label_{h}h"] == 1), 3)}
           for window, d in [("old", rows), ("corrected", fixed)] for h in (1, 2, 3, 6) for a, b in PAIRS]
    table = pd.DataFrame(out)
    table.to_csv(HERE / "report_evidence" / "label_agreement_jaccard.csv", index=False)
    print(table.pivot(index=["imerg_window", "rows", "horizon_h"], columns="pair", values="jaccard"))


if __name__ == "__main__":
    assert jaccard(pd.Series([True, True, False]), pd.Series([True, False, False])) == 0.5
    main()
