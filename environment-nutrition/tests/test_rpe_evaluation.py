"""Synthetic-fixture tests for the Phase-4 RPE evaluation protocol (RQ2).

These check the leakage guards, baselines, CI and ΔMAE plumbing on SYNTHETIC data.
They are not research findings and make no accuracy claim about the real model.
"""

import numpy as np

from ml.rpe_evaluation import (
    cluster_bootstrap_mae_ci,
    cold_start_folds,
    delta_mae,
    evaluate,
    personal_mean,
    population_mean,
    sklearn_model,
    warm_start_split,
)


def _synthetic(n_athletes=8, per=10, seed=1):
    """Each athlete has a stable personal RPE offset; env feature adds mild signal."""
    rng = np.random.default_rng(seed)
    groups, times, X, y = [], [], [], []
    for a in range(n_athletes):
        offset = 4.0 + 0.4 * a  # strong per-athlete offset
        for t in range(per):
            temp = rng.uniform(20, 36)
            intensity = rng.uniform(5, 10)
            noise = rng.normal(0, 0.3)
            rpe = offset + 0.08 * (temp - 27) + 0.25 * (intensity - 7) + noise
            groups.append(f"a{a}")
            times.append(t)
            X.append([temp, intensity])
            y.append(np.clip(rpe, 1, 10))
    return np.array(X), np.array(y), np.array(groups, dtype=object), np.array(times)


def test_cold_start_folds_never_share_an_athlete():
    _, _, groups, _ = _synthetic()
    folds = cold_start_folds(groups, n_splits=4, seed=0)
    assert len(folds) >= 2
    for train_idx, test_idx in folds:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))


def test_warm_start_test_sessions_are_after_training_sessions():
    _, _, groups, times = _synthetic()
    train_idx, test_idx = warm_start_split(groups, times, test_fraction=0.3)
    assert len(train_idx) > 0 and len(test_idx) > 0
    for g in np.unique(groups[test_idx]):
        tr = times[train_idx[groups[train_idx] == g]]
        te = times[test_idx[groups[test_idx] == g]]
        assert te.min() >= tr.max()


def test_personal_mean_beats_population_mean_with_strong_offsets():
    X, y, groups, times = _synthetic()
    pop = evaluate(X, y, groups, population_mean(), scheme="warm_start", times=times, n_boot=50)
    per = evaluate(X, y, groups, personal_mean(), scheme="warm_start", times=times, n_boot=50)
    assert per["metrics"]["MAE"] < pop["metrics"]["MAE"]
    # participant-aware CI brackets the point MAE
    ci = per["mae_ci_participant_aware"]
    assert ci["ci_lower"] <= ci["mae"] <= ci["ci_upper"]


def test_env_feature_delta_mae_and_sklearn_predictor():
    from sklearn.linear_model import Ridge

    X, y, groups, times = _synthetic()
    X_no_env = X[:, [1]]  # intensity only
    with_env = evaluate(X, y, groups, sklearn_model(lambda: Ridge()),
                        scheme="cold_start", n_splits=4, n_boot=50)
    without_env = evaluate(X_no_env, y, groups, sklearn_model(lambda: Ridge()),
                          scheme="cold_start", n_splits=4, n_boot=50)
    d = delta_mae(with_env, without_env)
    assert isinstance(d, float)  # sign is an empirical finding, not asserted here


def test_cluster_bootstrap_ci_orders_correctly():
    y_true = np.array([5, 6, 7, 5, 6, 7], dtype=float)
    y_pred = np.array([5.5, 6.5, 6.5, 4.5, 6.0, 7.5], dtype=float)
    groups = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)
    ci = cluster_bootstrap_mae_ci(y_true, y_pred, groups, n_boot=200, seed=3)
    assert ci["ci_lower"] <= ci["mae"] <= ci["ci_upper"]
    assert ci["n_groups"] == 2
