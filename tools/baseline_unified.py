# -*- coding: utf-8 -*-
"""Protocol-aligned evaluation harness for baseline detectors and for the
proposed method itself.

Design goal: every row of the comparison table is produced by the *same* code
path, on the *same* frames, with the *same* calibration rule, so that no row
depends on which historical script produced it.

Alignment with the main pipeline (main.py):

  * data          : <data_root>/<env>/train.csv and test.csv, the exact files
                    the main pipeline reads.
  * windows       : `slide_win` consecutive frames flattened, stride 1.
  * fit/val split : training windows are split into the first 80% (fit) and the
                    last 20% (validation), matching
                    train_use_len = int(n*(1-val_ratio)), val_use_len = int(n*val_ratio).
  * test frames   : the main pipeline evaluates test.csv frames 10..999 (990
                    frames, start_idx).  Baseline test scores are sliced the same
                    way, so a baseline row and a main-result row share the
                    identical label vector.
  * calibration   : thresholds are percentiles of the detector score on the
                    validation split only.  Two operating points are reported:
                      - val P99         (1% false-positive target)
                      - val FPR anchor  (realised validation FPR of the
                                         historical GDN-T threshold, i.e. the
                                         same operating *point* at which the
                                         proposed method is compared)
  * labels        : `attack` column of test.csv, cross-checked against the
                    companion label_*.npy when present.

Nothing from the test split - not even its labels - enters fitting or
calibration.

Usage:
    python tools/baseline_unified.py -envs HR10 HR20 HR30 HR40 HR50 HR90 -with-main
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ALIGN_DROP = 10        # main pipeline evaluates test frames >= start_idx
MAIN_LEVELS = ('L0', 'L1', 'L2')
SEEDED = ('IsolationForest', 'GMM-LogLik', 'OCSVM')
ALL_METHODS = ('PCA-Recon', 'kNN-Dist', 'LOF', 'IsolationForest', 'HBOS',
               'GMM-LogLik', 'Mahalanobis', 'OCSVM')


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_env(data_root, env):
    """Read one environment exactly the way the main pipeline does."""
    env_dir = os.path.join(data_root, env)
    train_df = pd.read_csv(os.path.join(env_dir, 'train.csv'), sep=',', index_col=0)
    test_df = pd.read_csv(os.path.join(env_dir, 'test.csv'), sep=',', index_col=0)

    label_col = 'attack'
    if label_col not in test_df.columns:
        raise RuntimeError(f'{env}: expected an "{label_col}" column in test.csv')

    if label_col in train_df.columns:
        y_train = train_df[label_col].to_numpy().astype(int)
    else:
        y_train = np.zeros(train_df.shape[0], dtype=int)
    y_test = test_df[label_col].to_numpy().astype(int)
    X_train = train_df.drop(columns=[label_col], errors='ignore').to_numpy(dtype=np.float64)
    X_test = test_df.drop(columns=[label_col]).to_numpy(dtype=np.float64)

    label_npy = os.path.join(env_dir, 'label_Hidden_Load_Redistribution_118.npy')
    if os.path.exists(label_npy):
        ref = np.load(label_npy).ravel().astype(int)
        if ref.shape[0] == y_test.shape[0] and not np.array_equal(ref, y_test):
            print(f'  [warn] {env}: label_*.npy disagrees with test.csv "attack" '
                  f'in {int((ref != y_test).sum())} frames; using test.csv')

    if y_train.any():
        print(f'  [warn] {env}: train.csv carries {int(y_train.sum())} labelled frames')
    return X_train, y_train, X_test, y_test


def windows_padded(X, win):
    """Row t holds frames [t-win+1 .. t]; leading rows repeat the first frame."""
    if win <= 1:
        return X.copy()
    n = X.shape[0]
    padded = np.vstack([np.repeat(X[:1], win - 1, axis=0), X])
    return np.stack([padded[t:t + win].reshape(-1) for t in range(n)])


def windows_full(X, win):
    """Only rows with a complete history, i.e. t = win-1 .. n-1."""
    if win <= 1:
        return X.copy()
    return np.stack([X[t - win + 1:t + 1].reshape(-1) for t in range(win - 1, len(X))])


# --------------------------------------------------------------------------- #
# detectors
# --------------------------------------------------------------------------- #
class HBOS:
    """Histogram-based outlier score: sum of per-feature negative log densities."""

    def __init__(self, n_bins=20):
        self.n_bins = n_bins

    def fit(self, X):
        self.edges_, self.log_density_ = [], []
        for j in range(X.shape[1]):
            col = X[:, j]
            lo, hi = np.percentile(col, [0.5, 99.5])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = col.min(), col.max()
            if hi <= lo:
                hi = lo + 1.0
            hist, edges = np.histogram(col, bins=self.n_bins, range=(lo, hi))
            p = (hist + 1.0) / (hist.sum() + self.n_bins)
            self.edges_.append(edges)
            self.log_density_.append(np.log(p + 1e-12))
        return self

    def score_samples(self, X):
        out = np.zeros(X.shape[0])
        for j in range(X.shape[1]):
            idx = np.clip(np.digitize(X[:, j], self.edges_[j]) - 1, 0, self.n_bins - 1)
            out -= self.log_density_[j][idx]
        return out


def robust_mahalanobis_scorer(X_fit):
    mu = X_fit.mean(axis=0)
    cov = np.atleast_2d(np.cov(X_fit, rowvar=False))
    cov = cov + (0.1 * np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
    prec = np.linalg.pinv(cov)

    def score(X):
        d = X - mu
        return np.einsum('ij,jk,ik->i', d, prec, d)

    return score


def build_detector(name, X, seed):
    """Fit one detector on X; return a function mapping X' -> anomaly score."""
    pca_dim = int(min(64, max(4, X.shape[1] // 8)))
    if name == 'PCA-Recon':
        m = PCA(n_components=pca_dim, random_state=seed).fit(X)
        return lambda Z: np.sum((Z - m.inverse_transform(m.transform(Z))) ** 2, axis=1)
    if name == 'kNN-Dist':
        nn = NearestNeighbors(n_neighbors=min(5, X.shape[0])).fit(X)
        return lambda Z: nn.kneighbors(Z, return_distance=True)[0].mean(axis=1)
    if name == 'LOF':
        m = LocalOutlierFactor(n_neighbors=min(20, X.shape[0] - 1), novelty=True).fit(X)
        return lambda Z: -m.score_samples(Z)
    if name == 'IsolationForest':
        m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(X)
        return lambda Z: -m.score_samples(Z)
    if name == 'HBOS':
        m = HBOS().fit(X)
        return lambda Z: m.score_samples(Z)
    if name == 'GMM-LogLik':
        k = min(4, max(1, X.shape[0] // 250))
        m = GaussianMixture(n_components=k, covariance_type='diag',
                            reg_covar=1e-4, random_state=seed).fit(X)
        return lambda Z: -m.score_samples(Z)
    if name == 'OCSVM':
        m = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(X)
        return lambda Z: -m.decision_function(Z)
    if name == 'Mahalanobis':
        return robust_mahalanobis_scorer(X)
    raise KeyError(name)


# --------------------------------------------------------------------------- #
# linear AR predictor, scored exactly like the main pipeline
# --------------------------------------------------------------------------- #
def ar_ridge_scores(W_fit, W_val, W_test, win, topk=5):
    """Separate "how good is the predictor" from "how much does the aggregation
    rule contribute": the main pipeline's residual post-processing (validation
    median/IQR standardisation, 4-step smoothing, top-k frame aggregation) is
    applied to a plain ridge autoregressor."""
    if win <= 1:
        return {}
    Xf, yf = W_fit[:, :-4], W_fit[:, -4:]
    Xv, yv = W_val[:, :-4], W_val[:, -4:]
    Xt, yt = W_test[:, :-4], W_test[:, -4:]
    model = Ridge(alpha=1.0).fit(Xf, yf)

    def resid(X, Y):
        return np.abs(model.predict(X) - Y)

    r_val, r_test = resid(Xv, yv), resid(Xt, yt)
    med = np.median(r_val, axis=0)
    iqr = np.percentile(r_val, 75, axis=0) - np.percentile(r_val, 25, axis=0)
    denom = np.abs(iqr) + 1e-2
    z_val, z_test = (r_val - med) / denom, (r_test - med) / denom

    def smooth(z):
        out = z.copy()
        for i in range(3, len(z)):
            out[i] = z[i - 3:i + 1].mean(axis=0)
        return out

    def topk_sum(z):
        k = min(topk, z.shape[1])
        idx = np.argpartition(z, z.shape[1] - k, axis=1)[:, -k:]
        return np.take_along_axis(z, idx, axis=1).sum(axis=1)

    z_val_s, z_test_s = smooth(z_val), smooth(z_test)

    def mse(A, B):
        return np.mean((model.predict(A) - B) ** 2, axis=1)

    return {
        'AR-Ridge(MSE)': (mse(Xv, yv), mse(Xt, yt)),
        'AR-Ridge(topk5)': (topk_sum(z_val_s), topk_sum(z_test_s)),
    }


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def metrics_at(y, score, thr, tag):
    pred = (score > thr).astype(int)
    normal = y == 0
    return {
        f'f1_{tag}': f1_score(y, pred, zero_division=0),
        f'prec_{tag}': precision_score(y, pred, zero_division=0),
        f'rec_{tag}': recall_score(y, pred, zero_division=0),
        f'fpr_{tag}': float(pred[normal].mean()) if normal.any() else 0.0,
        f'npred_{tag}': int(pred.sum()),
    }


def best_f1(y, score):
    order = np.argsort(-score)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum() + 1e-12)
    return float(np.max(f1)) if len(f1) else 0.0


def score_all(y, s_val, s_test, anchor_fpr):
    """Threshold-free metrics plus two validation-calibrated operating points."""
    if not np.isfinite(s_test).all() or s_test.std() == 0.0:
        m = {'auc_roc': 0.5, 'auc_pr': float(y.mean()), 'best_f1': 0.0, 'thr': np.nan,
             'thr_anchor': np.nan}
        for tag in ('p99', 'anchor'):
            m.update({f'f1_{tag}': 0.0, f'prec_{tag}': 0.0, f'rec_{tag}': 0.0,
                      f'fpr_{tag}': 0.0, f'npred_{tag}': 0})
        return m
    m = {'auc_roc': float(roc_auc_score(y, s_test)),
         'auc_pr': float(average_precision_score(y, s_test)),
         'best_f1': best_f1(y, s_test)}
    thr = float(np.percentile(s_val, 99.0))
    m.update(metrics_at(y, s_test, thr, 'p99'))
    m['thr'] = thr
    thr_a = float(np.percentile(s_val, 100.0 * (1.0 - anchor_fpr)))
    m.update(metrics_at(y, s_test, thr_a, 'anchor'))
    m['thr_anchor'] = thr_a
    return m


# --------------------------------------------------------------------------- #
# one environment
# --------------------------------------------------------------------------- #
def evaluate_env(args, env, anchor_fpr):
    X_train, _, X_test, y_full = load_env(args.data_root, env)
    rows = []
    for win in args.win:
        W_all = windows_full(X_train, win)
        n_fit = int(len(W_all) * (1.0 - args.val_ratio))
        W_fit_raw, W_val_raw = W_all[:n_fit], W_all[n_fit:]
        W_test_raw = windows_padded(X_test, win)[ALIGN_DROP:]

        scaler = StandardScaler().fit(W_fit_raw)
        W_fit, W_val, W_test = (scaler.transform(A)
                                for A in (W_fit_raw, W_val_raw, W_test_raw))

        y = y_full[ALIGN_DROP:]          # identical label vector as the main method

        scorers = {}
        scorer_seeds = {}
        for name in args.methods:
            if name == 'AR-Ridge':
                for key, pair in ar_ridge_scores(
                        W_fit, W_val, W_test, win).items():
                    scorers[key] = [pair]
                    scorer_seeds[key] = [0]
                continue
            seeds = args.seeds if name in SEEDED else [0]
            pairs = []
            for sd in seeds:
                score_fn = build_detector(name, W_fit, sd)
                pairs.append((score_fn(W_val), score_fn(W_test)))
            scorers[name] = pairs
            scorer_seeds[name] = list(seeds)

        for name, pairs in scorers.items():
            per_seed = [score_all(y, sv, st, anchor_fpr) for sv, st in pairs]
            agg = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
            agg.update(env=env, method=name, win=win, n_seeds=len(per_seed),
                       n_test=int(len(y)), n_pos=int(y.sum()),
                       base_rate=float(y.mean()), source='baseline')
            rows.append(agg)
            np.savez_compressed(
                os.path.join(
                    args.out, 'scores',
                    f'classic_{safe_name(name)}_{safe_name(env)}_win{win}.npz'),
                val=np.stack([pair[0] for pair in pairs]),
                val_normal=np.stack([pair[0] for pair in pairs]),
                test=np.stack([pair[1] for pair in pairs]),
                labels=y,
                seeds=np.asarray(scorer_seeds[name], dtype=int),
            )
    return rows


def safe_name(value):
    return ''.join(
        char if char.isalnum() or char in ('-', '_') else '_'
        for char in str(value))


def main_method_rows(args, env, anchor_fpr):
    pattern = args.main_glob.format(env=env)
    files = sorted(glob.glob(pattern))
    if not files:
        print(f'  [skip] no main-method scores for {env} ({pattern})')
        return []
    rows = []
    for lvl in MAIN_LEVELS:
        per_seed = []
        for path in files:
            d = np.load(path, allow_pickle=True)
            y = np.asarray(d['labels']).astype(int)
            per_seed.append(score_all(y, np.asarray(d[f'{lvl}_val'], dtype=float),
                                      np.asarray(d[f'{lvl}_test'], dtype=float),
                                      anchor_fpr))
        agg = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
        agg.update(env=env,
                   method={'L0': 'GDN-T (L0)', 'L1': '+Magnitude (L1)',
                           'L2': '+Tail (L2)'}[lvl],
                   win=args.slide_win, n_seeds=len(per_seed), n_test=int(len(y)),
                   n_pos=int(y.sum()), base_rate=float(y.mean()), source='main')
        rows.append(agg)
    return rows


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-data_root', type=str,
                    default='data/load_redistribution/HR')
    ap.add_argument('-envs', type=str, nargs='+',
                    default=['HR10', 'HR20', 'HR30', 'HR40', 'HR50', 'HR90'])
    ap.add_argument('-win', type=int, nargs='+', default=[5])
    ap.add_argument('-slide_win', type=int, default=5)
    ap.add_argument('-val_ratio', type=float, default=0.2)
    ap.add_argument('-seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('-anchor_fpr', type=float, default=0.6130653266331658,
                    help='realised validation FPR of the historical GDN-T threshold, '
                         'i.e. the operating point the proposed method is compared at')
    ap.add_argument('-methods', type=str, nargs='+', default=None)
    ap.add_argument('-with-main', action='store_true',
                    help='also score the saved main-method results (L0/L1/L2)')
    ap.add_argument('-main_glob', type=str,
                    default='results/tail_eval_{env}_seed*.npz')
    ap.add_argument('-out', type=str, default='results/baseline_unified')
    args = ap.parse_args()

    methods = args.methods if args.methods else list(ALL_METHODS) + ['AR-Ridge']
    args.methods = methods

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, 'scores'), exist_ok=True)
    t0 = time.time()
    rows = []
    for env in args.envs:
        print(f'== {env} (win={args.win})')
        env_rows = evaluate_env(args, env, args.anchor_fpr)
        if args.with_main:
            env_rows += main_method_rows(args, env, args.anchor_fpr)
        rows.extend(env_rows)
        for r in sorted(env_rows, key=lambda r: -r['auc_pr']):
            print(f'   {r["method"]:<18} AUC={r["auc_roc"]:.4f} PR-AUC={r["auc_pr"]:.4f} '
                  f'bestF1={r["best_f1"]:.4f} '
                  f'F1@P99={r["f1_p99"]:.4f}(fpr={r["fpr_p99"]:.3f}) '
                  f'F1@anchor={r["f1_anchor"]:.4f}(fpr={r["fpr_anchor"]:.3f})')

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, 'baseline_unified_v2.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nwrote {out_csv}  ({time.time() - t0:.1f}s)')

    print('\n=== mean over environments ===')
    piv = df.pivot_table(index='method', values=['auc_roc', 'auc_pr', 'best_f1',
                                                 'f1_p99', 'f1_anchor'], aggfunc='mean')
    print(piv.sort_values('auc_pr', ascending=False).round(4).to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
