# Archived results

- `original_statistical_report.txt` is the original report, unchanged.
- `original_regression_output.txt` contains the original notebook's printed regression statistics.
- The original scatter/regression figures appear in `../visualizations/original/`.

## Interpreting the two sets of simple regressions

The original report lists p-values from simple regressions with available observations (the three selected predictors are confirmed in the original notebook). Its exact per-predictor sample sizes and row-level inputs were not provided. The notebook's final cell explicitly fits all simple regressions using the complete-case sample from multiple regression, so the results are different. For example, infant mortality had a p-value of 0.011685 in the original available-data regression and 0.769884 in the complete-case regression.

The final notebook cell reports an inflation R² of 0.2804 and a multiple regression R² of 0.9481 on the common sample. These are in-sample values, not predictive accuracy. The reported overall model p-value is 0.001027. None of the individual multivariate coefficients had a p-value below 0.05.

The revised script calculates both simple-regression tables and their sample sizes, and saves a new report instead of overwriting original results. The raw original CSV was not supplied, so the archived numerical results were not independently recomputed.
