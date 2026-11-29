"""Training statistics shared by multiclass calibrators."""

import numpy as np

from ...base import calibration_bins


def _store_class_statistics(calibrator, probs, labels):
    """Store training ranges, class rates and observed bin points."""
    n_classes = probs.shape[1]
    class_bins = np.stack([
        calibration_bins(probs[:, class_id], labels == class_id)
        for class_id in range(n_classes)
    ])
    vars(calibrator).update(
        prob_min_=probs.min(axis=0),
        prob_max_=probs.max(axis=0),
        prob_mean_=probs.mean(axis=0),
        class_rates_=np.bincount(labels, minlength=n_classes) / labels.size,
        class_bins_=class_bins,
    )
