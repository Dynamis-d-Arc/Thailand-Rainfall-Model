# V17 · Bangkok 0.1 mm probability replay

This folder is an offline experiment. No scheduler or dashboard reads these results. The live build is identified in snapshots by `2026-10-28 02:59:33`. Its 1 mm predictions and all original thresholds stay fixed.

## Reproduce the experiment

From the project root, run `python Data_Analysis/bangkok_bias.py` with pandas, NumPy and scikit-learn. The included `matched_windows.csv.gz` is enough. Run `python -m pytest tests/test_bangkok_bias.py -q` to check the cutoffs, unchanged inputs and nested forecasts.

The optional `python Data_Analysis/bangkok_bias.py extract` rebuilds this experiment's input file using a read-only PostgreSQL transaction, the corrected verification log and local forecast CSVs including archived ones. Database revisions or later fetch timestamps can change the result. Preserve the original extract for comparison if refreshing it. All times are Bangkok local.

## Design

- Each record represents one of the nine Bangkok cells from `Dashboard/compare_providers.py` at an issue time. For year Y, `mmY_h` is the largest IMERG hourly wettest-pixel total across h hours starting at that calendar date and time in Y. It is not a multi-hour sum. `geeY` and `finalY` describe whether all six hours used Earth Engine and permanent records, respectively.
- Historical comparisons in `history.csv` match the month, day, hour and grid to the same 830 test issues. The 2024 and 2025 records never enter the correction. The 2026 labels are provisional. [NASA's transition notice](https://gpm.nasa.gov/data/news/imerg-v08-transition-schedule) identifies potential discontinuities in the record. These comparisons cannot identify the physical cause of the change.
- The first issue was 28 October 2026 at 03:00. Evaluation runs from 11 November through 15 December at 19:00, matching V16. At midnight use only past issues at least 30 hours old whose six targets have been verified and whose nine cells and six observation hours were fetched before midnight. Use the latest recorded fetch time even if a later refresh may have overwritten an earlier timestamp. This is conservative. `daily_fits.csv` reports the actual cutoffs and how many issues the extra availability checks excluded. V16 used a fixed time buffer alone. Its reported results are not a controlled comparison of the two correction methods.
- Fit one intercept per horizon across the nine cells. Clip p to [0.0001, 0.9999], then choose a shift between −8 and 8 by bisection so the mean sigmoid(logit(p) + shift) matches past event frequency. Use the entire available history of the frozen build. At prediction time take the maximum of that value, the corresponding live 1 mm probability and the adjusted shorter-window probability. These constraints can change the fitted mean. There is no adjustment to 1 mm outputs.
- `scores.csv` compares the original probabilities, the no-infrared reference, a constant past event rate updated each day and the proposed offset. The interval columns are the 2.5th and 97.5th percentiles of the paired Brier difference versus live in 5,000 whole-day resamples. The interval describes this sample and can be too narrow for multi-day systems. Alert counts for the offset simulate keeping the V13 cutoffs. `slices.csv` splits results by cell, clock time, source, infrared availability, probability, week and cloud signal. Probability bins include their upper edge.

## Next evaluation

Freeze this specification before testing on the next 30 complete days after 17 December 2026. Keep new results separate from this snapshot. Compare all three horizons on matched hours and report missing hours. Use six-hour Brier difference versus live as the primary measure, with daily-block intervals. Compare weekly bias and detection as safeguards, including the wettest weeks. Repeat across seasons. The sample here was already inspected when the method was designed.

Keep alert policy separate. At the present six-hour cutoff V17 would miss 438 extra positive cell windows in the replay. Determine a minimum detection requirement with the intended users before testing alternative thresholds on a separate calibration period. No live change is justified by this replay alone.
