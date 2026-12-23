"""V16: the correction recovers a known bias and never sees the day it corrects.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_v16_recalibrate.py -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import BKK_Rain_V3 as protocol                 # noqa: E402
import Thailand_Rain_V16_recalibrate as v16    # noqa: E402


def sample(n=60_000):
    rng = np.random.default_rng(0)
    p = np.round(rng.uniform(0.02, 0.98, n), 3)
    band, grid = rng.integers(0, 3, n), rng.integers(0, 30, n)
    shift = np.array([0.0, -1.5, -0.5])[band]
    y = (rng.random(n) < v16.expit(shift + v16.logit(p))).astype("int8")
    return p, band, grid, y


def test_recovers_regional_bias():
    p, band, grid, y = sample()
    z = v16.logit(p)
    maps = v16.fit_maps(z, y, band, grid)
    for b, want in enumerate([0.0, -1.5, -0.5]):
        assert abs(maps["regional"][b][0] - want) < 0.1
        assert abs(maps["regional"][b][1] - 1) < 0.1
    for v in ("regional", "local"):
        q = v16.apply_maps(maps, v, z, band, grid)
        assert abs(q[band == 1].mean() - y[band == 1].mean()) < 0.01


def test_fit_rows_end_before_the_test_day():
    t = np.arange("2026-11-01", "2026-11-12", dtype="datetime64[h]")
    last = t[v16.fit_rows(t, "2026-11-10")].max()
    assert last + np.timedelta64(6 + 24, "h") == np.datetime64("2026-11-10T00")


def test_threshold_matches_protocol():
    p, _, _, y = sample(5_000)
    assert v16.best_f1_threshold(p, y) == protocol.pick_threshold(p, y)
