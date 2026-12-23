"""Purely offline checks of date cutoffs and output constraints."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Data_Analysis import bangkok_bias as bb


def test_known_shift():
    p = np.linspace(0.02, 0.99, 300)
    assert abs(bb.offset(p, bb.shift(p, -1.5)) + 1.5) < 1e-6


def test_no_future_information():
    a = pd.read_csv(bb.PANEL, parse_dates=["t","scored","latest_fetch"])
    original = a.copy()
    out, fits = bb.walk(a)
    pd.testing.assert_frame_equal(a, original)
    assert (fits.last_score < fits.day).all()
    assert (fits.latest_fetch < fits.day).all()
    assert (fits.last_issue + pd.Timedelta(hours=30) <= fits.day).all()
    # Change every label not known at the first midnight, including late arrivals.
    unavailable = ((a.scored >= bb.START) | (a.latest_fetch >= bb.START)
                   | (a.t > bb.START - pd.Timedelta(hours=30)))
    for h in bb.HOURS:
        a.loc[unavailable, f"mm2026_{h}"] = 50
        assert (out[f"candidate_{h}"] >= out[f"p_h{h}_1.0mm"]).all()
        assert out[f"candidate_{h}"].between(0,1).all()
    assert (out.candidate_1 <= out.candidate_3).all()
    assert (out.candidate_3 <= out.candidate_6).all()
    changed, _ = bb.walk(a[a.t < bb.START + pd.Timedelta(days=1)])
    pd.testing.assert_frame_equal(changed.filter(like="candidate_"),
                                  out.loc[changed.index].filter(like="candidate_"))
