# Calibration methods

`ProbCalib` learns a mapping from predicted probabilities and labels on a
separate calibration set.

## Binary

- `isotonic_linear` (default) uses the blocks from isotonic regression as bins
  for a non-decreasing piecewise-linear mapping. Each segment passes through
  the point given by the bin's mean predicted probability and observed positive
  rate, and the slopes are chosen to reduce jumps between segments. If the
  isotonic fit produces more than `max_bins` blocks, it merges neighboring
  blocks until the limit is met. You can supply starting edges such as
  `bins=[0, 0.3, 0.7, 1]`. The fit still pools intervals as needed for
  monotonicity and skips `max_bins` when `bins` is supplied.
- `isotonic` pools neighboring groups of scores when their observed positive
  rates decrease as scores increase. It assigns each resulting block its
  observed positive rate and interpolates linearly between fitted thresholds.
  Scores outside the training range use the value of the nearest threshold.
  The `max_bins` and `bins` options work as in `isotonic_linear`.
- `sigmoid` (Platt scaling) fits a logistic curve with a slope and an intercept.
  By default, the fit uses the log odds of the predicted probability and
  includes a small penalty on the slope in the log-loss objective. Set
  `calibrate_logits=False` to fit the curve directly on the probabilities.
- `temperature_scaling` divides the log odds by one fitted temperature `T` and
  converts the result back to a probability. The fit chooses `T` by minimizing
  binary log loss. Values above `1` move predictions toward `0.5`, and values
  below `1` move them away from `0.5`.

## Multiclass

- `temperature_scaling` (default) divides the log probabilities for every class
  by the same temperature `T`, then applies softmax to each row. The fit
  chooses `T` by minimizing multiclass log loss. Values above `1` flatten the
  distribution, and values below `1` sharpen it.
- `sigmoid` fits one logistic curve directly on the pooled class probabilities.
  It learns a slope and an intercept and constrains the slope to be
  non-negative.
- `isotonic_linear` fits one non-decreasing piecewise-linear curve from the
  isotonic blocks of the pooled class probabilities. `ProbCalib` caps the fit
  at 10 blocks by default. Set `max_bins=None` to use all blocks.

For multiclass `sigmoid` and `isotonic_linear`, each sample contributes one
score per class, with target `1` for the true class and `0` for the others. At
prediction time, both methods apply their fitted curve to every class
probability and normalize each row.

All three methods **preserve the order of class probabilities within each row**,
allowing ties after calibration. The calibrated probabilities **sum to one in
every row**.
