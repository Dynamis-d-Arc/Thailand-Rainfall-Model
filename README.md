# Thailand Rainfall Model

Hourly rain nowcast for Thailand on a 25 km grid of 833 cells. For every cell it
gives the probability of rain (at least 0.1 mm and at least 1.0 mm) in the next
1, 3 and 6 hours. A capstone project.

- **Live map (read-only):** https://dynamis-d-arc.github.io/Thailand-Rainfall-Model
- **Inputs:** Open-Meteo forecast variables and Himawari-9 infrared cloud-top
  features, both free.
- **Labels:** NASA IMERG satellite rainfall.
- **Models:** LightGBM (1 hour) and HistGradientBoosting (3 and 6 hours),
  isotonic-calibrated.

## Where things are

| What | Where |
|---|---|
| Orientation for the whole repo | [AGENTS.md](AGENTS.md) |
| Latest narrative of what was done and found | [Docs/handover_2026-08-12.md](Docs/handover_2026-08-12.md) |
| Live model: fit, verify, predict | `Thailand_Rain_V10_deploy.py` |
| Packaged models and prediction logs | `ML_Model_V2/trained_models/om_thailand_rain_v10_deploy/` |
| Dashboard, watchdog, verification | [Dashboard/README.md](Dashboard/README.md) |
| Hourly cloud prediction | `.github/workflows/hourly-predict.yml` |
| Experiments, one script per version | root `BKK_Rain_V*.py`, `Thailand_Rain_V*.py` |
| Stored results of each experiment | `ML_Model_V2/trained_models/<experiment_name>/` |
| The label correction of 27 Oct 2026 | [Docs/label_fix_2026-10-27.md](Docs/label_fix_2026-10-27.md) |

Root-level `*.ipynb` files are the July 2026 exploration and are superseded.
The `predictions` branch holds output only.

## Running it

**Predict (no database needed).** This is what the hourly GitHub Actions job does:

```
pip install -r requirements-ci.txt
python Thailand_Rain_V10_deploy.py predict
```

**Experiments and the dashboard** need the local Postgres database that the
scripts in `OM_Script/`, `IMERG_Script/` and `DB_Script/` fill. The connection
comes from `PGHOST`, `PGPORT`, `PGDATABASE` and `PGUSER` (defaults: localhost,
5432, `postgres`, `postgres`). No password is stored in the code. Supply it with
the `PGPASSWORD` environment variable or a
[pgpass file](https://www.postgresql.org/docs/current/libpq-pgpass.html).

## Known limits

- IMERG arrives hours late, so live forecasts cannot use observed rain.
- Infrared sees cloud-top temperature, not rain, so warm low-cloud rain is
  missed. This hurt the 2026 wet season.
- Live any-rain percentages run too high. Corrections have been tested offline
  only, because the live build is frozen for a prospective evaluation.
