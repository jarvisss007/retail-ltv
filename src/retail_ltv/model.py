"""Two-stage LightGBM: P(active90) x E(spend180 | returned). PREREG.md, model 3."""
from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier

from .features import build_features
from .snapshot import CHURN_DAYS, DEV_CUTOFFS, targets

SEED = 20261202


def usable_cutoffs(test_cutoff, horizon_days: int = CHURN_DAYS, candidates=DEV_CUTOFFS) -> list[str]:
    """Training snapshots whose whole target window ends before the test cutoff (no peeking)."""
    t = pd.Timestamp(test_cutoff)
    return [c for c in candidates if pd.Timestamp(c) + pd.Timedelta(days=horizon_days) <= t]


def training_set(tx: pd.DataFrame, cutoffs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack one snapshot per cutoff: features X and targets y, same row order."""
    xs, ys = [], []
    for c in cutoffs:
        xs.append(build_features(tx, c).assign(cutoff=c))
        ys.append(targets(tx, c).assign(cutoff=c))
    X = pd.concat(xs).set_index("cutoff", append=True)
    y = pd.concat(ys).set_index("cutoff", append=True)
    return X, y


def fit_classifier(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> LGBMClassifier:
    """Stage 1: will the customer buy again in 90 days? Class weights handle the imbalance."""
    clf = LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=seed, verbose=-1,
    )
    return clf.fit(X, y)


def fit_two_stage(train_frames):
    raise NotImplementedError("Mission 1.8: add the spend model.")


def predict_ltv(model, features):
    raise NotImplementedError("Mission 1.8.")
