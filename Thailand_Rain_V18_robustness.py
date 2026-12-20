# %% [markdown]
# # Thailand_Rain_V18 — checks nobody had run on the live recipe
#
# One target at a time (`h1_1.0mm` by default; `V18_TARGET=h3_1.0mm` for a
# HistGradientBoosting target), the 78 live features, the V13 all-season panel and its
# 2-month blocked folds with the 24 h purge. Nothing here touches `deploy/`.
#
#  - `search`: 12 random settings of the target's live algorithm plus the live one, scored
#              on 3 *selection* folds.
#  - `seeds`:  the live settings refitted on 5 seeds, scored on 6 *report* folds the search
#              never scored; seed 42 also gets permutation importance on held-out rows.
#  - `tuned`:  the search winner refitted on the same 6 report folds.
#  - `algos`:  other learning algorithms on the same 6 report folds, untuned. `mlp_torch`
#              needs PyTorch, so it only runs in the Linux container (see
#              BKK_Rain_algo_compare.py); everywhere else it is skipped and its stored
#              predictions are reused.
#  - `report`: everything side by side on identical rows, beside the seed-to-seed spread.
#
#     python Thailand_Rain_V18_robustness.py            # search seeds tuned report, resumes
#     python Thailand_Rain_V18_robustness.py algos report
#     SMOKE=1 python Thailand_Rain_V18_robustness.py    # every 20th row, separate outputs

# %%
import gc
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import Thailand_Rain_V3 as v3
from BKK_Rain_V3 import (CALIBRATION_FRACTION, MIN_FOLD_ROWS, MODEL_PLAN, PURGE_HOURS, RANDOM_STATE,
                         TARGET_NAMES, TARGETS, log, purged_train_mask)
from Thailand_Rain_V3 import CACHE
from Thailand_Rain_V10_deploy import ALL_FEATURES, PROJECT_ROOT

warnings.filterwarnings("ignore", message="X does not have valid feature names")
SMOKE = os.getenv("SMOKE") == "1"
TAG = "_smoke" if SMOKE else ""
STEP = 20 if SMOKE else 1
OUTPUT_DIR = (PROJECT_ROOT / "ML_Model_V2" / "trained_models"
              / f"om_thailand_rain_v18_robustness_{v3.LABEL_VERSION}{TAG}")
TARGET = os.getenv("V18_TARGET", "h1_1.0mm")
TI = TARGET_NAMES.index(TARGET)
MODEL = MODEL_PLAN[TARGETS[TI][0]]  # the live plan: lightgbm at 1 h, hist_gradient_boosting at 3 and 6 h
SUFFIX = "" if TARGET == "h1_1.0mm" else f"_{TARGET}"
# The live settings (BKK_Rain_V3.fit_predict_calibrated). LightGBM's subsample is inert there:
# it only bags when subsample_freq > 0, so the search also tries switching it on. The last two
# HistGradientBoosting entries are scikit-learn's defaults, written out for the search table.
DEFAULTS = {
    "lightgbm": dict(n_estimators=500, learning_rate=0.04, num_leaves=63, min_child_samples=80,
                     subsample=0.85, subsample_freq=0, colsample_bytree=0.85, reg_lambda=1.0),
    "hist_gradient_boosting": dict(learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
                                   l2_regularization=0.05, min_samples_leaf=20, max_features=1.0),
    "xgboost": {}, "random_forest": {}, "logistic": {},
}
SPACES = {
    "lightgbm": dict(n_estimators=[300, 500, 1000], learning_rate=[0.02, 0.04, 0.08],
                     num_leaves=[31, 63, 127, 255], min_child_samples=[40, 80, 200],
                     subsample=[0.7, 0.85], subsample_freq=[0, 1], colsample_bytree=[0.6, 0.85, 1.0],
                     reg_lambda=[0.0, 1.0, 10.0]),
    "hist_gradient_boosting": dict(learning_rate=[0.03, 0.06, 0.1], max_iter=[250, 500, 1000],
                                   max_leaf_nodes=[15, 31, 63, 127], l2_regularization=[0.0, 0.05, 1.0],
                                   min_samples_leaf=[20, 80, 200], max_features=[0.6, 0.85, 1.0]),
}
LIVE, SPACE = DEFAULTS[MODEL], SPACES[MODEL]
N_RANDOM = 12
# shortcut: the search fits on 1,000,000 sampled rows per fold to keep 39 fits near an hour;
# the report-fold fits use every row. Lift the cap for a wider search on a bigger machine.
SEARCH_ROWS = 1_000_000 // STEP
PERM_ROWS = 100_000 // STEP
# shortcut: a forest or a scaled logistic fit on 3.4 million rows does not fit in this laptop's
# free memory, so they train on a row sample (as in BKK_Rain_algo_compare); calibration and
# test rows are the full sets.
ALGO_ROWS = {"random_forest": 300_000 // STEP, "logistic": 300_000 // STEP}
ALL_ALGOS = ["lightgbm", "hist_gradient_boosting", "xgboost", "random_forest", "logistic", "mlp_torch"]
ALGOS = os.getenv("V18_ALGOS", ",".join(ALL_ALGOS)).split(",")  # which ones the algos phase fits
MLP_CONFIGS = [(256, 1e-3), (512, 3e-4)]  # (units in each of 3 hidden layers, learning rate)
MLP_MAX_EPOCHS, MLP_PATIENCE, MLP_BATCH = 2 if SMOKE else 30, 3, 4096
SELECT_POS, REPORT_POS = [1, 4, 11], [0, 2, 5, 7, 9, 12]  # of the 13 blocks, in time order
SEEDS = [42, 1, 2, 3, 4]
IR_COLUMNS = list(range(66, len(ALL_FEATURES)))


def out(name):
    stem, ext = name.rsplit(".", 1)
    return OUTPUT_DIR / f"{stem}{SUFFIX}.{ext}"


def oof_path(name):
    return CACHE / f"oof_cal_v18{SUFFIX}_{name}{TAG}.npy"


def load():
    x = np.ascontiguousarray(np.concatenate(
        [np.load(CACHE / "base_X.npy")[::STEP], np.load(CACHE / "hw_block_offset0.npy")[::STEP]], axis=1))
    assert x.shape[1] == len(ALL_FEATURES)
    y = np.load(CACHE / "y.npy")[::STEP, TI]
    tf = np.load(CACHE / "forecast_time.npy")[::STEP]
    key = v3.block_keys(tf)
    folds = sorted(int(v) for v in np.unique(key) if (key == v).sum() >= MIN_FOLD_ROWS // STEP)
    assert len(folds) == 13, f"expected the 13 V13 blocks, found {len(folds)}"
    return x, y, tf, key, folds


def make_model(algorithm, params, seed, y_fit):
    weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    if algorithm == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="binary", random_state=seed, n_jobs=-1, verbose=-1,
                              scale_pos_weight=weight, **params)
    if algorithm == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **params)
    if algorithm == "xgboost":  # LightGBM's live settings mirrored, as in BKK_Rain_algo_compare
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=500, learning_rate=0.04, tree_method="hist", grow_policy="lossguide",
                             max_leaves=63, max_depth=0, subsample=0.85, colsample_bytree=0.85,
                             reg_lambda=1.0, scale_pos_weight=weight, random_state=seed, n_jobs=-1)
    if algorithm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features="sqrt",
                                      random_state=seed, n_jobs=-1)
    if algorithm == "logistic":  # the IR columns have gaps; a linear model needs them filled and flagged
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(max_iter=300))
    raise SystemExit(f"unknown algorithm {algorithm!r}")


def split_calibration(train_index, seed, max_rows=None):
    shuffled = np.random.default_rng(seed).permutation(train_index)
    calib_size = int(len(shuffled) * CALIBRATION_FRACTION)
    return np.sort(shuffled[:calib_size]), np.sort(shuffled[calib_size:][:max_rows])


def fit_calibrated(x, y, train_index, algorithm, params, seed, max_rows=None):
    """The V3 recipe (12% random calibration rows, isotonic) with algorithm, settings and seed exposed."""
    from sklearn.isotonic import IsotonicRegression
    calib_index, fit_index = split_calibration(train_index, seed, max_rows)
    model = make_model(algorithm, params, seed, y[fit_index])
    model.fit(x[fit_index], y[fit_index])
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(model.predict_proba(x[calib_index])[:, 1], y[calib_index])
    return model, isotonic


def metrics(y_true, p):
    base = float(y_true.mean())
    return {"rows": int(len(y_true)), "base_rate": round(base, 4),
            "roc_auc": float(roc_auc_score(y_true, p)), "pr_auc": float(average_precision_score(y_true, p)),
            "brier_skill": float(1 - brier_score_loss(y_true, p) / (base * (1 - base)))}


def fold_indices(fold, key, tf):
    test_mask = key == fold
    train = np.flatnonzero(purged_train_mask(test_mask, tf, np.timedelta64(PURGE_HOURS, "h")))
    return np.flatnonzero(test_mask), train


def append_row(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


# %%
def configs():
    rng = np.random.default_rng(RANDOM_STATE + 18)
    return [LIVE] + [{k: rng.choice(v).item() for k, v in SPACE.items()} for _ in range(N_RANDOM)]


def phase_search(x, y, tf, key, folds):
    path = out("v18_search.csv")
    done = set(map(tuple, pd.read_csv(path)[["config", "fold"]].values)) if path.exists() else set()
    for c, params in enumerate(configs()):
        for fold in (folds[i] for i in SELECT_POS):
            if (c, fold) in done:
                continue
            t0 = time.time()
            test, train = fold_indices(fold, key, tf)
            model, isotonic = fit_calibrated(x, y, train, MODEL, params, RANDOM_STATE, SEARCH_ROWS)
            p = isotonic.predict(model.predict_proba(x[test])[:, 1])
            row = {"config": c, "fold": fold, "span": v3.block_label(fold, tf), **params,
                   **metrics(y[test], p), "fit_seconds": round(time.time() - t0, 1)}
            append_row(path, row)
            log(f"  search config {c} fold {row['span']}: ROC {row['roc_auc']:.4f} ({row['fit_seconds']:.0f} s)")
            del model
            gc.collect()


def best_config():
    search = pd.read_csv(out("v18_search.csv"))
    mean = search.groupby("config")["roc_auc"].mean()
    assert search.groupby("config").size().eq(len(SELECT_POS)).all() and len(mean) == N_RANDOM + 1, \
        "search is incomplete"
    return int(mean.idxmax()), mean


def permutation_importance(model, x, y, test, fold, span):
    """ROC lost when one held-out column (or the whole IR block) is shuffled. Raw scores:
    isotonic calibration is monotone, so it cannot change a ROC."""
    rng = np.random.default_rng([RANDOM_STATE, fold])
    rows = np.sort(rng.choice(test, min(PERM_ROWS, len(test)), replace=False))
    xs, ys = x[rows], y[rows]
    base = roc_auc_score(ys, model.predict_proba(xs)[:, 1])
    groups = [(name, [j]) for j, name in enumerate(ALL_FEATURES)]
    groups += [("ALL 12 IR FEATURES", IR_COLUMNS), ("ALL 66 OPEN-METEO FEATURES", list(range(66)))]
    for name, columns in groups:
        keep = xs[:, columns].copy()
        xs[:, columns] = keep[rng.permutation(len(xs))]
        drop = base - roc_auc_score(ys, model.predict_proba(xs)[:, 1])
        xs[:, columns] = keep
        append_row(out("v18_permutation_importance.csv"),
                   {"fold": fold, "span": span, "feature": name, "rows": len(rows),
                    "base_roc": round(base, 5), "roc_drop": round(drop, 5)})


def fit_report_folds(x, y, tf, key, folds, algorithm, params, seed, name, importance=False, max_rows=None):
    """Out-of-fold calibrated probabilities on the report folds, one fold at a time."""
    path = oof_path(name)
    oof = np.load(path) if path.exists() else np.full(len(y), np.nan, dtype="float32")
    for fold in (folds[i] for i in REPORT_POS):
        test, train = fold_indices(fold, key, tf)
        if np.isfinite(oof[test]).all():
            continue
        t0 = time.time()
        model, isotonic = fit_calibrated(x, y, train, algorithm, params, seed, max_rows)
        oof[test] = isotonic.predict(model.predict_proba(x[test])[:, 1])
        if importance:
            permutation_importance(model, x, y, test, fold, v3.block_label(fold, tf))
        np.save(path, oof)
        log(f"  {name} fold {v3.block_label(fold, tf)}: ROC {roc_auc_score(y[test], oof[test]):.4f} "
            f"({(time.time() - t0) / 60:.1f} min)")
        del model
        gc.collect()


# %%
def run_mlp_torch(x, y, tf, key, folds):
    """A plain feed-forward network on the same 78 columns (the panel keeps every 4th hour, so
    there is no hourly sequence for an LSTM). Standardised inputs, gaps zero-filled and flagged,
    AdamW, dropout, early stopping on the three selection folds, which are whole 2-month blocks
    and never report folds. It therefore trains on three blocks fewer than the trees."""
    import torch
    from sklearn.isotonic import IsotonicRegression

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"  mlp_torch on {device}, torch {torch.__version__}")
    path = oof_path("algo_mlp_torch")
    oof = np.load(path) if path.exists() else np.full(len(y), np.nan, dtype="float32")
    purge = np.timedelta64(PURGE_HOURS, "h")
    val_mask = np.isin(key, [folds[i] for i in SELECT_POS])
    raw = torch.as_tensor(x, device=device)
    gap_columns = torch.isnan(raw).any(dim=0)
    y_gpu = torch.as_tensor(y.astype("float32"), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    torch.manual_seed(RANDOM_STATE)

    def logits(net, index):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(xs[c]).squeeze(1) for c in torch.as_tensor(index, device=device).split(65536)])

    for fold in (folds[i] for i in REPORT_POS):
        test, train = fold_indices(fold, key, tf)
        if np.isfinite(oof[test]).all():
            continue
        t0 = time.time()
        val_index = train[val_mask[train]]
        pool = np.flatnonzero(purged_train_mask(val_mask | (key == fold), tf, purge))
        calib_index, fit_index = split_calibration(pool, RANDOM_STATE)
        fit_gpu = torch.as_tensor(fit_index, device=device)
        sample = raw[fit_gpu[torch.randperm(len(fit_gpu), device=device)[:500_000]]]
        mean = torch.nanmean(sample, dim=0)
        std = torch.sqrt(torch.nanmean((sample - mean) ** 2, dim=0)) + 1e-6
        xs = torch.cat([torch.nan_to_num(((raw - mean) / std).clamp(-10, 10)),
                        torch.isnan(raw[:, gap_columns]).float()], dim=1)
        y_val = y_gpu[torch.as_tensor(val_index, device=device)]

        best = (np.inf, None, None, None)
        for units, lr in MLP_CONFIGS:
            layers, width = [], xs.shape[1]
            for _ in range(3):
                layers += [torch.nn.Linear(width, units), torch.nn.ReLU(), torch.nn.Dropout(0.2)]
                width = units
            net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1)).to(device)
            optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
            config_best, stale = np.inf, 0
            for epoch in range(1, MLP_MAX_EPOCHS + 1):
                net.train()
                total, batches = 0.0, fit_gpu[torch.randperm(len(fit_gpu), device=device)].split(MLP_BATCH)
                for batch in batches:
                    optimiser.zero_grad()
                    loss = loss_fn(net(xs[batch]).squeeze(1), y_gpu[batch])
                    loss.backward()
                    optimiser.step()
                    total += float(loss)
                current = float(loss_fn(logits(net, val_index), y_val))
                append_row(out("v18_mlp_torch_epochs.csv"),
                           {"fold": fold, "span": v3.block_label(fold, tf), "units": units, "lr": lr,
                            "epoch": epoch, "train_loss": total / len(batches), "val_loss": current})
                if current < config_best - 1e-5:
                    config_best, stale = current, 0
                    if current < best[0]:
                        best = (current, (units, lr), epoch,
                                {k: v.detach().clone() for k, v in net.state_dict().items()})
                        best_net = net
                else:
                    stale += 1
                    if stale >= MLP_PATIENCE:
                        break
        best_net.load_state_dict(best[3])
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(torch.sigmoid(logits(best_net, calib_index)).cpu().numpy(), y[calib_index])
        oof[test] = isotonic.predict(torch.sigmoid(logits(best_net, test)).cpu().numpy())
        np.save(path, oof)
        log(f"  mlp_torch fold {v3.block_label(fold, tf)}: ROC {roc_auc_score(y[test], oof[test]):.4f}, chose "
            f"{best[1]} at epoch {best[2]}, fit rows {len(fit_index):,} ({(time.time() - t0) / 60:.1f} min)")
        del xs, best_net, net
        gc.collect()


def phase_algos(x, y, tf, key, folds):
    for algorithm in ALGOS:
        if algorithm == MODEL:
            continue  # the live algorithm is the seed-42 run
        if algorithm == "mlp_torch":
            try:
                import torch  # noqa: F401
            except (ImportError, OSError) as error:  # Smart App Control blocks its DLLs on this laptop
                log(f"mlp_torch skipped, PyTorch will not load here: {str(error)[:80]}")
                continue
            run_mlp_torch(x, y, tf, key, folds)
        else:
            fit_report_folds(x, y, tf, key, folds, algorithm, DEFAULTS[algorithm], RANDOM_STATE,
                             f"algo_{algorithm}", max_rows=ALGO_ROWS.get(algorithm))


# %%
def phase_report(y, tf, key, folds):
    report_folds = [folds[i] for i in REPORT_POS]
    mask = np.isin(key, report_folds)
    best, search_mean = best_config()
    series = {"v13_stored": np.load(CACHE / "oof_cal_hw_allseason.npy")[::STEP, TI]} if not SMOKE else {}
    series |= {f"live_seed{s}": np.load(oof_path(f"seed{s}")) for s in SEEDS}
    if best != 0:
        series["tuned"] = np.load(oof_path("tuned"))
    series |= {f"algo_{a}": np.load(oof_path(f"algo_{a}")) for a in ALL_ALGOS if oof_path(f"algo_{a}").exists()}

    rows = []
    for name, oof in series.items():
        if not np.isfinite(oof[mask]).all():
            log(f"{name} has not finished every report fold; left out")
            continue
        rows.append({"run": name, "span": "6 REPORT FOLDS", **metrics(y[mask], oof[mask])})
        rows += [{"run": name, "span": v3.block_label(f, tf), **metrics(y[key == f], oof[key == f])}
                 for f in report_folds]
    table = pd.DataFrame(rows)
    table.to_csv(out("v18_report_folds.csv"), index=False)
    pooled = table[table["span"] == "6 REPORT FOLDS"].set_index("run")
    seeds = pooled.loc[[f"live_seed{s}" for s in SEEDS], ["roc_auc", "pr_auc", "brier_skill"]]

    # Self-check: this script's own refit of the live recipe must land on the stored V13 number.
    if not SMOKE:
        gap = abs(pooled.loc["live_seed42", "roc_auc"] - pooled.loc["v13_stored", "roc_auc"])
        assert gap < 0.003, f"seed-42 refit differs from the stored V13 out-of-fold ROC by {gap:.4f}"

    summary = {"target": TARGET, "live_algorithm": MODEL, "report_rows": int(mask.sum()),
               "seed_mean": seeds.mean().round(5).to_dict(), "seed_std": seeds.std(ddof=1).round(5).to_dict(),
               "seed_range": (seeds.max() - seeds.min()).round(5).to_dict(),
               "search_best_config": best, "search_best_params": configs()[best],
               "search_mean_roc_live": round(float(search_mean[0]), 5),
               "search_mean_roc_best": round(float(search_mean[best]), 5)}
    for name in pooled.index[pooled.index.str.startswith(("tuned", "algo_"))]:
        summary[f"{name}_minus_live_seed42"] = (seeds.columns.to_series().map(
            lambda m: round(float(pooled.loc[name, m] - pooled.loc["live_seed42", m]), 5)).to_dict())
    importance = (pd.read_csv(out("v18_permutation_importance.csv"))
                  .groupby("feature")["roc_drop"].agg(["mean", "min", "max"]).round(5)
                  .sort_values("mean", ascending=False))
    importance.to_csv(out("v18_permutation_importance_mean.csv"))
    summary |= {
        "protocol": "V13 panel and 2-month blocks, 24 h purge, 12% random calibration rows, isotonic; "
                    f"search scored on blocks {SELECT_POS} with {SEARCH_ROWS:,} sampled fit rows, "
                    f"everything else on blocks {REPORT_POS} with all rows",
        "caveats": ["one target of six per run",
                    f"{N_RANDOM} random settings is a small search, not an optimum",
                    "permutation importance splits credit between correlated columns; read the two "
                    "ALL rows for the block-level answer",
                    "no confidence interval on the differences; compare them with seed_range",
                    f"algo_ runs are untuned; random_forest and logistic fit on {ALGO_ROWS} sampled rows; "
                    f"mlp_torch tries {MLP_CONFIGS} (units, learning rate), early-stops on blocks "
                    f"{SELECT_POS} and so trains on three blocks fewer"],
        "smoke": SMOKE}
    out("v18_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pooled[["rows", "roc_auc", "pr_auc", "brier_skill"]].round(4).to_string())
    print(json.dumps({k: summary[k] for k in summary if k.startswith(("seed", "search", "tuned", "algo"))}, indent=2))
    print(importance.head(15).to_string())
    log(f"saved to {OUTPUT_DIR}")


# %%
if __name__ == "__main__":
    phases = sys.argv[1:] or ["search", "seeds", "tuned", "report"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y, tf, key, folds = load()
    log(f"{TARGET} ({MODEL}): {len(y):,} rows x {x.shape[1]} features, base rate {y.mean():.4f}, phases {phases}")
    if "search" in phases:
        phase_search(x, y, tf, key, folds)
    if "seeds" in phases:
        for seed in SEEDS:
            fit_report_folds(x, y, tf, key, folds, MODEL, LIVE, seed, f"seed{seed}",
                             importance=seed == RANDOM_STATE)
    if "tuned" in phases:
        best, _ = best_config()
        if best == 0:
            log("the live settings won the search; nothing to refit")
        else:
            fit_report_folds(x, y, tf, key, folds, MODEL, configs()[best], RANDOM_STATE, "tuned")
    if "algos" in phases:
        phase_algos(x, y, tf, key, folds)
    if "report" in phases:
        phase_report(y, tf, key, folds)
