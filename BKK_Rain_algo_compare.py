# %% [markdown]
# # BKK_Rain_algo_compare — is the choice of learning algorithm what matters?
#
# Every experiment from V1 on used LightGBM at 1 h and HistGradientBoosting at 3 and 6 h,
# and no other algorithm was ever fitted. This run holds everything else fixed and swaps
# only the algorithm, on the V3 `om_only` panel (66 Open-Meteo features, labels_v2, leave-
# one-year-out CV, 24 h purge, 12% random calibration split, isotonic calibration), so the
# numbers sit beside `om_bkk_rain_v3_imerg_history_labels_v2/v3_oof_results.csv`.
#
# | algorithm | rows it trains on | note |
# |---|---|---|
# | `lightgbm`, `hist_gradient_boosting` | all | V3's own fit function, here on all six targets |
# | `xgboost` | all | LightGBM's settings mirrored (500 trees, 63 leaves, lr 0.04) |
# | `random_forest`, `logistic` | 300,000 sampled per fit | see the shortcut comment |
#
# | `lstm` | all | one network per fold with six outputs; reads each cell's last 12 hourly rows |
# | `lstm_torch` | all but one validation year | same windows, PyTorch, early stopping, 3 sizes tried |
#
# No algorithm is tuned; the reference never was either. The LSTM is written in NumPy
# (Smart App Control on this laptop blocks PyTorch's libraries) and its hand-written
# backward pass is checked against finite differences before every run.
#
#     python BKK_Rain_algo_compare.py                  # all five, resumes per algorithm
#     python BKK_Rain_algo_compare.py xgboost logistic # a subset
#     SMOKE=1 python BKK_Rain_algo_compare.py          # every 20th row, separate outputs
#
# `lstm_torch` needs PyTorch, which Smart App Control stops this laptop's Windows from loading,
# so it runs in a Linux container on the laptop's GPU (Docker Desktop, started by the user):
#     docker build -t rain-torch - < Dockerfile with: FROM pytorch/pytorch:latest
#                                   RUN pip install "numpy<2" pandas scikit-learn psycopg2-binary
#     docker run --rm --gpus all -v "<repo>:/work" -w /work rain-torch python BKK_Rain_algo_compare.py lstm_torch
# Its stored predictions are reused by every later run on Windows.

# %%
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import BKK_Rain_V3 as V3
from BKK_Rain_V3 import (CACHE, CALIBRATION_FRACTION, LABEL_VERSION, MIN_FOLD_ROWS, PROJECT_ROOT,
                         PURGE_HOURS, RANDOM_STATE, TARGET_NAMES, TARGETS, log, purged_train_mask,
                         score_probabilities)

SMOKE = os.getenv("SMOKE") == "1"
TAG = "_smoke" if SMOKE else ""
OUTPUT_DIR = PROJECT_ROOT / "ML_Model_V2" / "trained_models" / f"om_bkk_rain_algo_compare_{LABEL_VERSION}{TAG}"
ALGORITHMS = ["xgboost", "random_forest", "logistic", "lightgbm", "hist_gradient_boosting", "lstm",
              "lstm_torch"]
LSTM_STEPS, LSTM_HIDDEN, LSTM_EPOCHS, LSTM_BATCH, LSTM_LR = 12, 64, 5, 2048, 1e-3
# (hidden units, layers, learning rate); best validation loss wins. A first run with 64x1, 128x2
# and 256x2 at 0.001 overfitted from epoch 1 in every size, hence the smaller and slower ones.
TORCH_SIZES = [(32, 1, 3e-4), (64, 1, 3e-4), (64, 1, 1e-3), (128, 2, 3e-4)]
TORCH_MAX_EPOCHS, TORCH_PATIENCE = 2 if SMOKE else 40, 4
# shortcut: random forest and logistic train on a row sample because a forest on 2 million
# rows does not fit in this laptop's ~3 GB of free memory; lift it on a bigger machine.
SAMPLE_ROWS = {"random_forest": 300_000, "logistic": 300_000}


def fit_predict_calibrated(x_train, y_train, x_test, algorithm, rng, sample_rng):
    """V3's fit/calibrate recipe with the estimator swapped; same calibration split draw."""
    if algorithm in ("lightgbm", "hist_gradient_boosting"):
        return V3.fit_predict_calibrated(x_train, y_train, x_test, algorithm, rng)
    from sklearn.isotonic import IsotonicRegression

    n = len(y_train)
    calib_size = int(n * CALIBRATION_FRACTION)
    shuffled = rng.permutation(n)
    calib_index, fit_index = shuffled[:calib_size], shuffled[calib_size:]
    if algorithm in SAMPLE_ROWS and len(fit_index) > SAMPLE_ROWS[algorithm]:
        fit_index = sample_rng.choice(fit_index, SAMPLE_ROWS[algorithm], replace=False)

    if algorithm == "xgboost":
        from xgboost import XGBClassifier
        positives = max(int((y_train[fit_index] == 1).sum()), 1)
        model = XGBClassifier(
            n_estimators=500, learning_rate=0.04, tree_method="hist", grow_policy="lossguide",
            max_leaves=63, max_depth=0, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            scale_pos_weight=float((y_train[fit_index] == 0).sum() / positives),
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    elif algorithm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features="sqrt",
                                       random_state=RANDOM_STATE, n_jobs=-1)
    elif algorithm == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    else:
        raise SystemExit(f"unknown algorithm {algorithm!r}; use {ALGORITHMS}")

    model.fit(x_train[fit_index], y_train[fit_index])
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    isotonic.fit(model.predict_proba(x_train[calib_index])[:, 1], y_train[calib_index])
    raw_test = model.predict_proba(x_test)[:, 1].astype("float32")
    cal_test = isotonic.predict(raw_test).astype("float32")
    del model, isotonic
    gc.collect()
    return raw_test, cal_test


def run_algorithm(algorithm, x, y, forecast_time, year_key, year_folds):
    purge = np.timedelta64(PURGE_HOURS, "h")
    rng = np.random.default_rng(RANDOM_STATE)  # same draw order as V3's om_only run
    sample_rng = np.random.default_rng(RANDOM_STATE + 1)
    oof_raw = np.full(y.shape, np.nan, dtype="float32")
    oof_cal = np.full(y.shape, np.nan, dtype="float32")
    fit_log = []
    for year in year_folds:
        test_mask = year_key == year
        train_mask = purged_train_mask(test_mask, forecast_time, purge)
        x_train, x_test = x[train_mask], x[test_mask]
        log(f"  {algorithm} fold {year}: test {test_mask.sum():,} train {train_mask.sum():,}")
        for i in range(len(TARGETS)):
            t0 = time.time()
            raw, cal = fit_predict_calibrated(x_train, y[train_mask, i], x_test, algorithm, rng, sample_rng)
            oof_raw[test_mask, i], oof_cal[test_mask, i] = raw, cal
            fit_log.append({"algorithm": algorithm, "fold": str(year), "target": TARGET_NAMES[i],
                            "train_rows": int(train_mask.sum()),
                            "fit_rows_cap": SAMPLE_ROWS.get(algorithm), "fit_seconds": time.time() - t0})
            log(f"    {TARGET_NAMES[i]:12} {(time.time() - t0) / 60:.1f} min")
        del x_train, x_test
        gc.collect()
    np.save(CACHE / f"oof_cal_algo_{algorithm}{TAG}.npy", oof_cal)
    np.save(CACHE / f"oof_raw_algo_{algorithm}{TAG}.npy", oof_raw)
    pd.DataFrame(fit_log).to_csv(OUTPUT_DIR / f"algo_fit_log_{algorithm}.csv", index=False)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def lstm_init(features, hidden, outputs, rng, dtype="float32"):
    k = 1.0 / np.sqrt(hidden)
    p = {"Wx": rng.uniform(-k, k, (features, 4 * hidden)), "Wh": rng.uniform(-k, k, (hidden, 4 * hidden)),
         "b": np.zeros(4 * hidden), "Wo": rng.uniform(-k, k, (hidden, outputs)), "bo": np.zeros(outputs)}
    p["b"][hidden:2 * hidden] = 1.0  # forget gate starts open
    return {name: value.astype(dtype) for name, value in p.items()}


def lstm_forward(p, xw, keep=False):
    """xw is (batch, steps, features), oldest step first. Returns logits and the tape."""
    hidden = p["Wh"].shape[0]
    xs = np.ascontiguousarray(xw.transpose(1, 0, 2))  # contiguous per step, or BLAS is skipped
    h = np.zeros((xw.shape[0], hidden), dtype=xw.dtype)
    c = np.zeros_like(h)
    tape = []
    for t in range(xw.shape[1]):
        z = xs[t] @ p["Wx"] + h @ p["Wh"] + p["b"]
        i, f, o = (_sigmoid(z[:, k * hidden:(k + 1) * hidden]) for k in range(3))
        g = np.tanh(z[:, 3 * hidden:])
        c_new = f * c + i * g
        tanh_c = np.tanh(c_new)
        if keep:
            tape.append((h, c, i, f, o, g, tanh_c))
        h, c = o * tanh_c, c_new
    return h @ p["Wo"] + p["bo"], (tape, h, xs)


def lstm_loss_and_grads(p, xw, y):
    """Mean binary cross-entropy over batch and outputs, and its gradients (BPTT)."""
    logits, (tape, h_last, xs) = lstm_forward(p, xw, keep=True)
    loss = float(np.mean(np.logaddexp(0, logits) - y * logits))
    d_logits = (_sigmoid(logits) - y) / logits.size
    grads = {"Wo": h_last.T @ d_logits, "bo": d_logits.sum(axis=0),
             "Wx": np.zeros_like(p["Wx"]), "Wh": np.zeros_like(p["Wh"]), "b": np.zeros_like(p["b"])}
    dh, dc = d_logits @ p["Wo"].T, 0.0
    for t in range(xw.shape[1] - 1, -1, -1):
        h_prev, c_prev, i, f, o, g, tanh_c = tape[t]
        dc = dc + dh * o * (1 - tanh_c ** 2)
        dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f),
                             dh * tanh_c * o * (1 - o), dc * i * (1 - g ** 2)], axis=1)
        grads["Wx"] += xs[t].T @ dz
        grads["Wh"] += h_prev.T @ dz
        grads["b"] += dz.sum(axis=0)
        dh, dc = dz @ p["Wh"].T, dc * f
    return loss, grads


def lstm_gradient_check():
    """The backward pass is hand-written, so compare it with finite differences."""
    rng = np.random.default_rng(0)
    p = lstm_init(5, 3, 2, rng, dtype="float64")
    xw, y = rng.normal(size=(4, 3, 5)), rng.integers(0, 2, (4, 2)).astype("float64")
    _, grads = lstm_loss_and_grads(p, xw, y)
    worst = 0.0
    for name, value in p.items():
        for index in np.ndindex(value.shape):
            keep = value[index]
            value[index] = keep + 1e-5
            up = lstm_loss_and_grads(p, xw, y)[0]
            value[index] = keep - 1e-5
            down = lstm_loss_and_grads(p, xw, y)[0]
            value[index] = keep
            worst = max(worst, abs((up - down) / 2e-5 - grads[name][index]))
    assert worst < 1e-7, f"LSTM gradient check failed, worst error {worst:.2e}"
    return worst


def previous_row(forecast_time, unit_id):
    order = np.lexsort((forecast_time, unit_id))
    prev = np.arange(len(order))
    same_unit = unit_id[order[1:]] == unit_id[order[:-1]]
    prev[order[1:][same_unit]] = order[:-1][same_unit]
    return prev


def run_lstm_torch(x, y, forecast_time, unit_id, year_key, year_folds):
    """The same 12-step windows as `run_lstm`, trained properly: three sizes, AdamW, dropout,
    early stopping on a whole held-out training year (random rows would leak: neighbouring
    hours of one storm). The winning size's best epoch is calibrated and scored as usual."""
    import torch
    from sklearn.isotonic import IsotonicRegression

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"  lstm_torch on {device}, torch {torch.__version__}")
    prev = previous_row(forecast_time, unit_id)
    steps = [np.arange(len(prev))]
    for _ in range(LSTM_STEPS - 1):
        steps.append(prev[steps[-1]])
    window_rows = torch.as_tensor(np.stack(steps[::-1], axis=1), device=device)  # oldest first
    y_gpu = torch.as_tensor(y.astype("float32"), device=device)

    class Net(torch.nn.Module):
        def __init__(self, hidden, layers):
            super().__init__()
            self.lstm = torch.nn.LSTM(x.shape[1], hidden, layers, batch_first=True,
                                      dropout=0.2 if layers > 1 else 0.0)
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(hidden, y.shape[1]))

        def forward(self, rows):
            return self.head(self.lstm(x_gpu[window_rows[rows]])[0][:, -1])

    def predict(net, index):
        net.eval()
        with torch.no_grad():
            return torch.cat([torch.sigmoid(net(chunk)) for chunk in
                              torch.as_tensor(index, device=device).split(16384)]).cpu().numpy()

    def val_loss(net, index):
        net.eval()
        with torch.no_grad():
            chunks = torch.as_tensor(index, device=device).split(16384)
            return sum(float(loss_fn(net(c), y_gpu[c])) * len(c) for c in chunks) / len(index)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    purge = np.timedelta64(PURGE_HOURS, "h")
    rng = np.random.default_rng(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    oof_raw = np.full(y.shape, np.nan, dtype="float32")
    oof_cal = np.full(y.shape, np.nan, dtype="float32")
    fit_log, epoch_log = [], []
    for year in year_folds:
        t0 = time.time()
        test_index = np.flatnonzero(year_key == year)
        train_mask = purged_train_mask(year_key == year, forecast_time, purge)
        val_year = max(v for v in year_folds if v != year)
        val_index = np.flatnonzero(train_mask & (year_key == val_year))
        # the 24 h purge again, now between the validation year and the rows the network trains on
        fit_pool = np.flatnonzero(purged_train_mask(year_key == val_year, forecast_time, purge) & train_mask)
        shuffled = rng.permutation(len(fit_pool))
        calib_size = int(len(fit_pool) * CALIBRATION_FRACTION)
        calib_index, fit_index = fit_pool[shuffled[:calib_size]], fit_pool[shuffled[calib_size:]]
        mean, std = np.nanmean(x[fit_index], axis=0), np.nanstd(x[fit_index], axis=0) + 1e-6
        x_gpu = torch.as_tensor(np.nan_to_num(np.clip((x - mean) / std, -10, 10)).astype("float32"), device=device)
        fit_gpu = torch.as_tensor(fit_index, device=device)

        best = (np.inf, None, None, None)  # validation loss, size, epoch, weights
        for hidden, layers, lr in TORCH_SIZES:
            net = Net(hidden, layers).to(device)
            optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
            size_best, stale = np.inf, 0
            for epoch in range(1, TORCH_MAX_EPOCHS + 1):
                net.train()
                total, batches = 0.0, fit_gpu[torch.randperm(len(fit_gpu), device=device)].split(LSTM_BATCH)
                for batch in batches:
                    optimiser.zero_grad()
                    loss = loss_fn(net(batch), y_gpu[batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimiser.step()
                    total += float(loss)
                current = val_loss(net, val_index)
                epoch_log.append({"fold": str(year), "hidden": hidden, "layers": layers, "lr": lr, "epoch": epoch,
                                  "train_loss": total / len(batches), "val_loss": current})
                log(f"    lstm_torch fold {year} {hidden}x{layers} lr {lr} epoch {epoch}: train "
                    f"{total / len(batches):.4f} val {current:.4f} ({(time.time() - t0) / 60:.1f} min)")
                if current < size_best - 1e-5:
                    size_best, stale = current, 0
                    if current < best[0]:
                        best = (current, (hidden, layers, lr), epoch,
                                {k: v.detach().clone() for k, v in net.state_dict().items()})
                else:
                    stale += 1
                    if stale >= TORCH_PATIENCE:
                        break
            del net, optimiser

        net = Net(*best[1][:2]).to(device)
        net.load_state_dict(best[3])
        raw_calib, raw_test = predict(net, calib_index), predict(net, test_index)
        oof_raw[test_index] = raw_test
        for i in range(y.shape[1]):
            isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            isotonic.fit(raw_calib[:, i], y[calib_index, i])
            oof_cal[test_index, i] = isotonic.predict(raw_test[:, i])
        fit_log.append({"algorithm": "lstm_torch", "fold": str(year), "target": "all six",
                        "train_rows": int(len(fit_index)), "fit_rows_cap": None,
                        "fit_seconds": time.time() - t0, "device": device, "validation_year": str(val_year),
                        "chosen_hidden": best[1][0], "chosen_layers": best[1][1], "chosen_lr": best[1][2],
                        "chosen_epoch": best[2],
                        "val_loss": best[0]})
        log(f"  lstm_torch fold {year}: chose {best[1]} at epoch {best[2]}, {(time.time() - t0) / 60:.1f} min")
        del net, x_gpu
        gc.collect()
    np.save(CACHE / f"oof_cal_algo_lstm_torch{TAG}.npy", oof_cal)
    np.save(CACHE / f"oof_raw_algo_lstm_torch{TAG}.npy", oof_raw)
    pd.DataFrame(fit_log).to_csv(OUTPUT_DIR / "algo_fit_log_lstm_torch.csv", index=False)
    pd.DataFrame(epoch_log).to_csv(OUTPUT_DIR / "algo_lstm_torch_epochs.csv", index=False)


def run_lstm(x, y, forecast_time, unit_id, year_key, year_folds):
    """One LSTM per fold, six sigmoid outputs, same purge / calibration split / isotonic."""
    from sklearn.isotonic import IsotonicRegression

    log(f"  lstm gradient check passed, worst error {lstm_gradient_check():.1e}")
    # prev[i] = the same cell's previous row (itself at a cell's first row), so a window is
    # built by following prev 11 times. 56 gaps of up to 7 h exist in 2.45M rows; ignored.
    prev = previous_row(forecast_time, unit_id)

    def windows(index):
        steps = [index]
        for _ in range(LSTM_STEPS - 1):
            steps.append(prev[steps[-1]])
        block = x[np.stack(steps[::-1], axis=1)]  # (batch, steps, features), oldest first
        return np.clip((block - mean) / std, -10, 10)

    def predict(index):
        return np.concatenate([_sigmoid(lstm_forward(params, windows(chunk))[0])
                               for chunk in np.array_split(index, max(len(index) // 16384, 1))])

    purge = np.timedelta64(PURGE_HOURS, "h")
    rng = np.random.default_rng(RANDOM_STATE)
    oof_raw = np.full(y.shape, np.nan, dtype="float32")
    oof_cal = np.full(y.shape, np.nan, dtype="float32")
    fit_log = []
    for year in year_folds:
        t0 = time.time()
        test_index = np.flatnonzero(year_key == year)
        train_index = np.flatnonzero(purged_train_mask(year_key == year, forecast_time, purge))
        shuffled = rng.permutation(len(train_index))
        calib_size = int(len(train_index) * CALIBRATION_FRACTION)
        calib_index, fit_index = train_index[shuffled[:calib_size]], train_index[shuffled[calib_size:]]
        mean, std = x[fit_index].mean(axis=0), x[fit_index].std(axis=0) + 1e-6

        params = lstm_init(x.shape[1], LSTM_HIDDEN, y.shape[1], rng)
        moment1 = {k: np.zeros_like(v) for k, v in params.items()}
        moment2 = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        for epoch in range(LSTM_EPOCHS):
            total, batches = 0.0, np.array_split(rng.permutation(fit_index), len(fit_index) // LSTM_BATCH)
            for batch in batches:
                loss, grads = lstm_loss_and_grads(params, windows(batch), y[batch].astype("float32"))
                step += 1
                for k in params:  # Adam
                    moment1[k] = 0.9 * moment1[k] + 0.1 * grads[k]
                    moment2[k] = 0.999 * moment2[k] + 0.001 * grads[k] ** 2
                    params[k] -= (LSTM_LR * (moment1[k] / (1 - 0.9 ** step))
                                  / (np.sqrt(moment2[k] / (1 - 0.999 ** step)) + 1e-8)).astype("float32")
                total += loss
            log(f"    lstm fold {year} epoch {epoch + 1}/{LSTM_EPOCHS} loss {total / len(batches):.4f} "
                f"({(time.time() - t0) / 60:.1f} min)")

        raw_calib, raw_test = predict(calib_index), predict(test_index)
        oof_raw[test_index] = raw_test
        for i in range(y.shape[1]):
            isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            isotonic.fit(raw_calib[:, i], y[calib_index, i])
            oof_cal[test_index, i] = isotonic.predict(raw_test[:, i])
        fit_log.append({"algorithm": "lstm", "fold": str(year), "target": "all six",
                        "train_rows": int(len(train_index)), "fit_rows_cap": None,
                        "fit_seconds": time.time() - t0})
        log(f"  lstm fold {year}: {(time.time() - t0) / 60:.1f} min")
        gc.collect()
    np.save(CACHE / f"oof_cal_algo_lstm{TAG}.npy", oof_cal)
    np.save(CACHE / f"oof_raw_algo_lstm{TAG}.npy", oof_raw)
    pd.DataFrame(fit_log).to_csv(OUTPUT_DIR / "algo_fit_log_lstm.csv", index=False)


def main(algorithms):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    step = 20 if SMOKE else 1
    x = np.load(CACHE / "base_X.npy")[::step]
    y = np.load(CACHE / "y.npy")[::step]
    forecast_time = np.load(CACHE / "forecast_time.npy")[::step]
    unit_id = np.load(CACHE / "unit_id.npy")[::step]
    year_key = pd.to_datetime(forecast_time).year.to_numpy()
    min_rows = MIN_FOLD_ROWS // step
    year_folds = [int(v) for v in np.unique(year_key) if (year_key == v).sum() >= min_rows]
    log(f"folds {year_folds}   rows {len(y):,}   algorithms {algorithms}")

    for algorithm in algorithms:
        if (CACHE / f"oof_cal_algo_{algorithm}{TAG}.npy").exists():
            log(f"{algorithm}: out-of-fold predictions already stored, skipping the fits")
            continue
        if algorithm == "lstm":
            from threadpoolctl import threadpool_limits
            with threadpool_limits(4):  # OpenBLAS at 16 threads is ~20x slower on these shapes
                run_lstm(x, y, forecast_time, unit_id, year_key, year_folds)
        elif algorithm == "lstm_torch":
            try:
                import torch  # noqa: F401
            except (ImportError, OSError) as error:  # Smart App Control blocks its DLLs on this laptop
                log(f"lstm_torch skipped, PyTorch will not load here: {error}")
                continue
            run_lstm_torch(x, y, forecast_time, unit_id, year_key, year_folds)
        else:
            run_algorithm(algorithm, x, y, forecast_time, year_key, year_folds)
    del x
    gc.collect()

    done = [a for a in ALGORITHMS if (CACHE / f"oof_cal_algo_{a}{TAG}.npy").exists()]
    rows = []
    for algorithm in done:
        for label in ("cal", "raw"):
            oof = np.load(CACHE / f"oof_{label}_algo_{algorithm}{TAG}.npy")
            rows += score_probabilities(oof, y, year_key, year_folds,
                                        "calibrated" if label == "cal" else "raw", algorithm)
    results = pd.DataFrame(rows).rename(columns={"config": "algorithm"})
    results.to_csv(OUTPUT_DIR / "algo_oof_results.csv", index=False)
    fit_log = pd.concat([pd.read_csv(OUTPUT_DIR / f"algo_fit_log_{a}.csv") for a in done])
    fit_log.to_csv(OUTPUT_DIR / "algo_fit_log.csv", index=False)

    calibrated = results[results["probabilities"] == "calibrated"]
    table = {m: calibrated.pivot(index="target", columns="algorithm", values=m).loc[TARGET_NAMES, done]
             for m in ("roc_auc", "pr_auc", "brier_skill")}
    reference = pd.read_csv(V3.OUTPUT_DIR / "v3_oof_results.csv")
    reference = reference[(reference["config"] == "om_only")
                          & (reference["probabilities"] == "calibrated")].set_index("target")
    for metric, frame in table.items():
        if not SMOKE:
            frame.insert(0, "v3_reference", reference[metric])
        frame.to_csv(OUTPUT_DIR / f"algo_{metric}_comparison.csv")
        log(f"=== {metric} (calibrated, out-of-fold) ===")
        print(frame.round(4).to_string())

    # Self-check: V3's own model plan re-fitted here must reproduce V3's stored numbers.
    if not SMOKE:
        for target, horizon in zip(TARGET_NAMES, [h for h, _ in TARGETS]):
            planned = V3.MODEL_PLAN[horizon]
            if planned in done:
                gap = abs(table["roc_auc"].loc[target, planned] - reference.loc[target, "roc_auc"])
                assert gap < 0.002, f"{target}: {planned} differs from the V3 reference by {gap:.4f}"
        log("self-check passed: the re-fitted V3 plan matches the stored V3 reference")

    metadata = {
        "purpose": "Same panel, folds, calibration and labels as V3 om_only; only the learning "
                   "algorithm changes.",
        "panel": "V3 om_only: 66 Open-Meteo features, Bangkok 56 cells, labels_v2",
        "protocol": "leave-one-year-out CV, 24 h purge, 12% random calibration split, isotonic",
        "rows": int(len(y)), "year_folds": [str(v) for v in year_folds], "algorithms": done,
        "row_sample_per_fit": SAMPLE_ROWS, "smoke": SMOKE,
        "mean_fit_seconds": fit_log.groupby("algorithm")["fit_seconds"].mean().round(1).to_dict(),
        "caveats": [
            "No algorithm was tuned; xgboost mirrors the LightGBM settings.",
            "random_forest and logistic train on 300,000 sampled rows per fit (memory limit); "
            "their calibration and test rows are the full sets.",
            "Bangkok panel without the Himawari features; not the nationwide live model.",
            f"lstm: one layer, {LSTM_HIDDEN} units, last {LSTM_STEPS} hourly rows of the same 66 "
            f"features, {LSTM_EPOCHS} epochs, one network per fold with six outputs; its "
            "fit_seconds is per fold for all six targets, the others are per target.",
            "lstm is a NumPy implementation on the CPU, gradient-checked, Adam, lr 0.001, batch 2048.",
            f"lstm_torch: PyTorch LSTM on the same windows; {TORCH_SIZES} (hidden, layers, learning rate) tried per "
            f"fold, AdamW (weight decay 0.01), dropout 0.2, early stopping (patience {TORCH_PATIENCE}) on one held-out training "
            "year, so it trains on one year fewer than the other algorithms; see algo_fit_log_lstm_torch.csv.",
        ],
        "results": results.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "algo_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"saved to {OUTPUT_DIR}")


# %%
if __name__ == "__main__":
    main(sys.argv[1:] or ALGORITHMS)
