"""
ml/rpe_evaluation.py  (Phase 4 — offline research evaluation, RQ2)

Compares pre-session RPE predictors under two leakage-controlled protocols and
quantifies whether measured environmental features help:

Predictors (uniform fit_predict interface, so baselines and sklearn models mix):
  * population_mean  - predict the training-set mean for everyone.
  * personal_mean    - per-athlete training mean (global-mean fallback for unseen athletes).
  * sklearn_model    - any regressor factory (Ridge, ElasticNet, GradientBoosting, ...).
  * linear_mixed      - optional; only if statsmodels is installed (not a hard dependency).

Validation:
  * cold-start  - athlete-grouped K-fold: no athlete appears in both train and test.
  * warm-start  - per athlete, earliest sessions train / latest sessions test (chronological).

Both splitters assert their leakage guard. Metrics reuse ml.pp1_metrics
(R2 / MAE / RMSE / ±1 RPE hit-rate); plus ΔMAE vs a baseline and a PARTICIPANT-AWARE
(cluster) bootstrap 95% CI for MAE. Targets (cold-start ±1 ≥60%, warm-start ≥70%,
warm-start MAE ≤1.0) are aims, not guarantees; report negative results honestly.

No real sessions exist yet; synthetic fixtures (tests/) are kept strictly separate
from any real finding. Do NOT fabricate results or claim 100% accuracy.
Student ID: IT23166660
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ml.pp1_metrics import regression_summary

# A predictor: (X_train, y_train, g_train, X_test, g_test) -> y_pred for the test rows.
Predictor = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# --------------------------------------------------------------------------------------
# Predictors
# --------------------------------------------------------------------------------------
def population_mean() -> Predictor:
    def _fp(X_tr, y_tr, g_tr, X_te, g_te):
        return np.full(len(X_te), float(np.mean(y_tr)))
    return _fp


def personal_mean() -> Predictor:
    def _fp(X_tr, y_tr, g_tr, X_te, g_te):
        global_mean = float(np.mean(y_tr))
        per_group: Dict[object, float] = {}
        for g in np.unique(g_tr):
            per_group[g] = float(np.mean(y_tr[g_tr == g]))
        return np.array([per_group.get(g, global_mean) for g in g_te], dtype=float)
    return _fp


def sklearn_model(factory: Callable[[], object]) -> Predictor:
    def _fp(X_tr, y_tr, g_tr, X_te, g_te):
        model = factory()
        model.fit(X_tr, y_tr)
        return np.asarray(model.predict(X_te), dtype=float)
    return _fp


def linear_mixed_available() -> bool:
    try:
        import statsmodels.api  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Leakage-controlled splitters
# --------------------------------------------------------------------------------------
def cold_start_folds(groups: Sequence, n_splits: int = 5, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Athlete-grouped K-fold. Each athlete's rows land entirely in one test fold."""
    groups = np.asarray(groups, dtype=object)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    shuffled = uniq.copy()
    rng.shuffle(shuffled)
    n_splits = max(2, min(n_splits, len(uniq)))
    fold_of_group = {g: i % n_splits for i, g in enumerate(shuffled)}
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        test_mask = np.array([fold_of_group[g] == k for g in groups])
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        # Leakage guard: train and test share no athlete.
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
        folds.append((train_idx, test_idx))
    return folds


def warm_start_split(
    groups: Sequence, times: Sequence, test_fraction: float = 0.3, min_train_per_group: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Per athlete, the latest `test_fraction` of sessions are test, earlier ones train."""
    groups = np.asarray(groups, dtype=object)
    order_time = np.asarray(times)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        idx = idx[np.argsort(order_time[idx], kind="stable")]
        n = len(idx)
        n_test = int(round(n * test_fraction))
        n_test = min(max(n_test, 0), max(n - min_train_per_group, 0))
        split = n - n_test
        train_idx.extend(idx[:split].tolist())
        test_idx.extend(idx[split:].tolist())
    train_idx_arr = np.array(sorted(train_idx), dtype=int)
    test_idx_arr = np.array(sorted(test_idx), dtype=int)
    # Leakage guard: every test session is no earlier than its athlete's latest training session.
    for g in np.unique(groups[test_idx_arr]) if len(test_idx_arr) else []:
        tr_t = order_time[train_idx_arr[groups[train_idx_arr] == g]]
        te_t = order_time[test_idx_arr[groups[test_idx_arr] == g]]
        if len(tr_t) and len(te_t):
            assert np.min(te_t) >= np.max(tr_t)
    return train_idx_arr, test_idx_arr


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def _oof_predictions(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, predictor: Predictor,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold predictions concatenated across folds."""
    y_true_all, y_pred_all, g_all = [], [], []
    for train_idx, test_idx in folds:
        y_pred = predictor(X[train_idx], y[train_idx], groups[train_idx], X[test_idx], groups[test_idx])
        y_true_all.append(y[test_idx])
        y_pred_all.append(np.asarray(y_pred, dtype=float))
        g_all.append(groups[test_idx])
    return (np.concatenate(y_true_all), np.concatenate(y_pred_all), np.concatenate(g_all))


def cluster_bootstrap_mae_ci(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray,
    n_boot: int = 1000, seed: int = 0, alpha: float = 0.05,
) -> Dict[str, float]:
    """Participant-aware 95% CI for MAE: resample athletes (clusters), not rows."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups, dtype=object)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    point = float(np.mean(np.abs(y_true - y_pred)))
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_group[g] for g in chosen])
        boots.append(float(np.mean(np.abs(y_true[rows] - y_pred[rows]))))
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return {"mae": point, "ci_lower": lo, "ci_upper": hi, "n_groups": int(len(uniq))}


def evaluate(
    X: np.ndarray, y: Sequence[float], groups: Sequence, predictor: Predictor,
    scheme: str = "cold_start", times: Optional[Sequence] = None,
    n_splits: int = 5, seed: int = 0, n_boot: int = 500,
) -> Dict[str, object]:
    """Run one predictor under one protocol and return metrics + participant-aware CI."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups, dtype=object)
    if scheme == "cold_start":
        folds = cold_start_folds(groups, n_splits=n_splits, seed=seed)
    elif scheme == "warm_start":
        if times is None:
            raise ValueError("warm_start requires `times`")
        folds = [warm_start_split(groups, times)]
    else:
        raise ValueError(f"Unknown scheme '{scheme}'")

    y_true, y_pred, g_oof = _oof_predictions(X, y, groups, predictor, folds)
    summary = regression_summary(y_true, y_pred)
    ci = cluster_bootstrap_mae_ci(y_true, y_pred, g_oof, n_boot=n_boot, seed=seed)
    return {
        "scheme": scheme,
        "metrics": summary,
        "mae_ci_participant_aware": ci,
        "n_test_rows": int(len(y_true)),
    }


def delta_mae(result_with: Dict[str, object], result_without: Dict[str, object]) -> float:
    """ΔMAE = MAE(without env) − MAE(with env). Positive means env features helped."""
    return float(result_without["metrics"]["MAE"]) - float(result_with["metrics"]["MAE"])
