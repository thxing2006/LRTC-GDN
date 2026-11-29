# -*- coding: utf-8 -*-
"""Merge every baseline row into one paper-ready table.

Inputs
------
  results/baseline_unified/baseline_unified_v2.csv
        classical detectors + AR-Ridge + the main method (L0/L1/L2)
  results/baseline_unified/deep_rows.csv
        deep reconstruction baselines (LSTM-ED / USAD / TranAD)
  results/baseline_unified/graph_domain_rows.csv
        graph detectors (GCN-AE / GAT-AE / GraphSAGE-AE / GAT-Forecast /
        STGNN-Forecast) and
        power-grid-domain detectors (Chi2-BDD / LNR-BDD).  The graph rows come
        from ``tools/graph_domain_baselines.py``; the grid rows come from
        ``tools/bdd_baselines.py`` (a real polar-form WLS state estimator on
        pandapower case118, not a learned surrogate).  Both scripts write into
        this one file and each only replaces the methods it recomputed.

Outputs
-------
  results/baseline_unified/baseline_final.csv   long format, every metric
  results/baseline_unified/baseline_final.md    rendered markdown tables

Every row was produced by ``tools/baseline_unified.py`` or
``tools/deep_baselines.py``; both share the same labels, the same
fit/validation split and the same validation-only threshold calibration.

Usage:
    python tools/make_baseline_table.py
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'baseline_unified')

ENVS = ['HR10', 'HR20', 'HR30', 'HR40', 'HR50', 'HR90']

# display order: main method first, then baselines from strongest to weakest
ORDER = [
    '+Tail (L2)', '+Magnitude (L1)', 'GDN-T (L0)',
    'TranAD', 'USAD', 'LSTM-ED',
    'DAMGAT', 'Graphon-FDIA',
    'LNR-BDD', 'GraphSAGE-AE', 'GCN-AE', 'STGNN-Forecast', 'GAT-AE',
    'Chi2-BDD', 'GAT-Forecast',
    'Mahalanobis', 'GMM-LogLik', 'PCA-Recon', 'LOF', 'OCSVM', 'kNN-Dist',
    'AR-Ridge(topk5)', 'IsolationForest', 'HBOS', 'AR-Ridge(MSE)',
]
GROUP = {
    '+Tail (L2)': 'proposed', '+Magnitude (L1)': 'proposed',
    'GDN-T (L0)': 'proposed',
    'TranAD': 'deep', 'USAD': 'deep', 'LSTM-ED': 'deep',
    'GCN-AE': 'graph', 'GAT-AE': 'graph', 'GraphSAGE-AE': 'graph',
    'GAT-Forecast': 'graph', 'STGNN-Forecast': 'graph',
    'DAMGAT': 'graph-paper', 'Graphon-FDIA': 'graph-paper',
    'Chi2-BDD': 'grid', 'LNR-BDD': 'grid',
    'AR-Ridge(topk5)': 'ablation', 'AR-Ridge(MSE)': 'ablation',
}
REF = {
    'TranAD': 'TranAD, VLDB 2022',
    'USAD': 'USAD, KDD 2020',
    'LSTM-ED': 'LSTM encoder-decoder (Malhotra et al., 2016)',
    'GCN-AE': 'graph convolutional autoencoder (Kipf & Welling, 2017)',
    'GAT-AE': 'graph attention autoencoder (Velickovic et al., 2018)',
    'GraphSAGE-AE': 'GraphSAGE aggregation autoencoder (Hamilton et al., 2017)',
    'GAT-Forecast': 'GAT encoder + node-wise forecaster (MTAD-GAT family, 2020)',
    'STGNN-Forecast': 'GCN spatial encoder per timestep + GRU over the window '
                      '(spatio-temporal GNN forecasting family)',
    'DAMGAT': 'module-level reproduction of Su et al., IEEE TSG 2024, '
              'DOI 10.1109/TSG.2024.3364665',
    'Graphon-FDIA': 'static-topology adaptation of Atat et al., IEEE OAJPE '
                    '2025, DOI 10.1109/OAJPE.2025.3530352',
    'Chi2-BDD': 'chi-squared bad-data test on a real WLS state-estimation '
                'residual (pandapower case118)',
    'LNR-BDD': 'largest-normalised-residual bad-data test on the same WLS '
               'estimator',
    'Mahalanobis': 'robust Mahalanobis distance',
    'GMM-LogLik': 'GMM negative log-likelihood (diagonal)',
    'PCA-Recon': 'PCA reconstruction error',
    'LOF': 'Local Outlier Factor, 2000',
    'OCSVM': 'One-Class SVM, 2001',
    'kNN-Dist': 'kNN distance (kNN-CAD family)',
    'AR-Ridge(topk5)': 'ridge AR + the same residual post-processing',
    'IsolationForest': 'Isolation Forest, 2008',
    'HBOS': 'HBOS, 2012',
    'AR-Ridge(MSE)': 'ridge AR, plain MSE residual',
    'GDN-T (L0)': 'GDN-T baseline (graph-free)',
    '+Magnitude (L1)': 'GDN-T + residual magnitude',
    '+Tail (L2)': 'GDN-T + residual magnitude + tail concentration',
}

COLS = ['auc_pr', 'auc_roc', 'best_f1', 'f1_p99', 'fpr_p99', 'f1_anchor',
        'fpr_anchor']

# The original GDN run does not use this table's ``score_all`` path, so it
# cannot be a row here; it is reported in its own note instead.
APPENDIX = """
## Appendix. Original GDN, and what the power-grid-domain rows actually measure

`GDN-T (L0)` in the tables above is the **graph-free** GDN-T. The **original
GDN** (learned graph + the original `evaluate.get_full_err_scores` per-feature
scoring + historical P99 threshold) does not run through this table's
`score_all` function but through the unified evaluation chain of `main.py`, so
it is reported separately: `results/baseline_unified/gdn_orig_vs_gdn_t.md`
(both arms, 10 seeds x HR10-HR90).

Headline numbers (AUC-PR, mean over HR10-HR50): original GDN L0 **0.4671**,
and 0.3392 once this paper's post-processing is attached; the graph-free GDN-T
scores L0 **0.6491** and L2 **0.7279**, i.e. a gap of $\\Delta=+0.1820$ over
the original L0 (9/10 seeds positive, $p=0.0202$). On HR10-HR50 the original
GDN L0 (0.1609 / 0.3063 / 0.4941 / 0.6328 / 0.7412) is approximately tied with
GCN-AE at HR10 (0.1609 vs 0.1610 in the unrounded records), then exceeds every
deep and classical row of this table from HR20 through HR50. It is therefore a
genuine competitive baseline, not a straw man, but the claim should be stated
as a graded-range result rather than as dominance in every environment.

The grid rows are the textbook bad-data tests, recomputed with a real
polar-form WLS state estimator on IEEE 118 (`tools/bdd_baselines.py`) instead
of the learned regression surrogate that had produced an earlier 0.5597
placeholder for LNR-BDD; that surrogate is discarded. On the delivered
snapshots the two classes are indistinguishable at the power-flow level: the
AC identity `S = V conj(Y_bus V)` closes to `~1e-7 MW/MVAr` for the normal
frames **and** for the attack frames, to ten significant digits
(`results/baseline_unified/bdd_evidence.json`). A residual test therefore has
no operating point on the noise-free snapshots, and once the a priori metering
errors it assumes are put back the statistic is well calibrated (`J ~ 236`
against `dof = 236`) while still separating the two classes at chance level.
The rows above are that calibrated version; they are the fair form of the
test, not a weakened one. These rows cover HR10-HR50 because no physical
118-bus HR90 snapshot exists; their means are therefore over five
environments, not six.

`STGNN-Forecast` is an architecture-family reproduction (per-timestep GCN +
GRU), not an exact reproduction of one named 2023/2024 paper. It is kept as a
recent spatio-temporal graph reference under the same capacity and protocol.

Two recent paper-level baselines, `DAMGAT` (IEEE TSG 2024) and
`Graphon-FDIA` (IEEE OAJPE 2025), are **not rows in this table** because they
train with labelled attack frames while every row above is fitted without
attack labels. Their formal block is `single101_paper_formal/`: 15 runs each
on the same 101-frame event benchmark. DAMGAT reaches AUC-PR 0.4135;
Graphon-FDIA reaches 0.5072. The latter is above the normal-only GDN-T
reference (L0 0.1458 / L2 0.1612), so it must be reported as a strong
supervised competitor, not hidden. Graphon-FDIA is a static IEEE 118
adaptation; its dynamic-topology and cross-graph transfer experiments are not
claimed. Neither paper has an official-code rerun here.

The published Accuracy/F1 values of either paper are not compared with these
PR-AUC/ROC-AUC rows: the attack generator, split, class balance, and evaluation
metric differ. Only the common-protocol reruns above are directly comparable.

This is the point the proposed method exploits: on a load-redistribution
attack that keeps the measurements on the AC manifold, the power-flow residual
carries almost no class information, and what does separate the two classes is
the *temporal* prediction residual together with its tail concentration.
"""


def load():
    cls = pd.read_csv(os.path.join(OUT, 'baseline_unified_v2.csv'))
    deep = pd.read_csv(os.path.join(OUT, 'deep_rows.csv'))
    keep = ['method', 'env', 'n_seeds', 'win', 'n_test', 'n_pos', 'base_rate',
            'source'] + COLS
    frames = [cls[keep], deep[keep]]
    gd_path = os.path.join(OUT, 'graph_domain_rows.csv')
    if os.path.exists(gd_path):
        graph_domain = pd.read_csv(gd_path)
        # Early DAMGAT/Graphon probes were fitted on the HR training stream
        # and evaluated with the old test-normal drift.  Their formal
        # counterpart is the separately supervised single101 run under
        # results/baseline_unified/single101_paper_formal/.  Never let the stale
        # probes enter the unified table.
        stale = graph_domain['source'].astype(str).str.startswith(
            'baseline-paper-graph')
        if stale.any():
            print(f'[info] dropped {int(stale.sum())} stale '
                  'DAMGAT/Graphon HR rows')
        frames.append(graph_domain.loc[~stale, keep])
    else:
        print(f'[warn] {gd_path} missing: graph/domain rows omitted')
    df = pd.concat(frames, ignore_index=True)
    df['group'] = df['method'].map(GROUP).fillna('classical')
    df['reference'] = df['method'].map(REF).fillna('-')
    return df


def f(x, nd=4):
    return f'{x:.{nd}f}'


def fmt_cell(x, nd=4):
    return '--' if (x is None or not np.isfinite(x)) else f'{x:.{nd}f}'


def main():
    df = load()
    df.to_csv(os.path.join(OUT, 'baseline_final.csv'), index=False)

    envs = [e for e in ENVS if e in set(df['env'])]
    base = float(df['base_rate'].iloc[0])
    methods = [m for m in ORDER if m in set(df['method'])]

    L = []
    L.append('# Baseline comparison (single protocol)')
    L.append('')
    L.append(f'* environments: {", ".join(envs)}; label vector identical in every '
             f'environment ({int(df["n_pos"].iloc[0])} attack frames / '
             f'{int(df["n_test"].iloc[0])}), so chance-level PR-AUC = {base:.3f}.')
    L.append('* window = 5 frames, stride 1; fit/validation split 8:2 on the '
             'training stream only; test frames 10..999.')
    L.append('* thresholds come from the validation score distribution only; '
             'test labels never enter fitting, model selection or calibration.')
    L.append('* every method is scored by the same function '
             '(`tools/baseline_unified.py:score_all`).')
    L.append('* the graph rows (GCN-AE / GAT-AE / '
             'GraphSAGE-AE / GAT-Forecast / STGNN-Forecast) share one bus '
             'graph (IEEE 118 topology, node = bus) and one fit/validation '
             'split; the grid rows '
             '(Chi2-BDD / LNR-BDD) are the classical state-estimation bad-data '
             'tests, solved with a real WLS estimator.')
    L.append('* BDD rows (Chi2-BDD / LNR-BDD) are evaluated on HR10-HR50 only: '
             'there is no physical 118-bus HR90 snapshot. Their Table-1 means '
             'cover five environments while the other rows cover six; use the '
             'HR10-HR50 columns for like-for-like comparisons.')
    L.append('* HR90 is saturated (a 90 %-strength reallocation drives every '
             'competitive method to PR-AUC >= 0.98), so the discriminative '
             'comparison is the graded range HR10-HR50; both means are given.')
    L.append('')

    # ---------------- table 1: mean over environments ---------------------- #
    graded = [e for e in envs if e != 'HR90']
    L.append('## Table 1. Mean over environments')
    L.append('')
    L.append('| Method | PR-AUC | ROC-AUC | best-F1 | F1@P99(val) | FPR@P99 | '
             'F1@anchor | FPR@anchor | mean PR-AUC HR10-HR50 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for m in methods:
        s = df[df['method'] == m]
        name = f'**{m}**' if GROUP.get(m) == 'proposed' else m
        g = s[s['env'].isin(graded)]['auc_pr'].mean()
        L.append('| ' + ' | '.join([name]
                                   + [fmt_cell(s[c].mean()) for c in COLS]
                                   + [fmt_cell(g)]) + ' |')
    L.append('')

    # ---------------- table 2/3: per environment --------------------------- #
    def per_env(metric, title, nd=3):
        L.append(f'## {title}')
        L.append('')
        L.append('| Method | ' + ' | '.join(envs) + ' | mean |')
        L.append('|---|' + '---|' * (len(envs) + 1))
        for m in methods:
            s = df[df['method'] == m].set_index('env')
            cells = [fmt_cell(s[metric].get(e, np.nan), nd) for e in envs]
            name = f'**{m}**' if GROUP.get(m) == 'proposed' else m
            L.append('| ' + ' | '.join([name] + cells
                                       + [fmt_cell(s[metric].mean(), nd)]) + ' |')
        L.append('')

    per_env('auc_pr', 'Table 2. PR-AUC per environment')
    per_env('auc_roc', 'Table 3. ROC-AUC per environment')
    per_env('best_f1', 'Table 4. best-F1 per environment (threshold chosen on the test set, upper reference only)')
    per_env('f1_anchor', 'Table 5. F1 at the shared normal-alarm operating point (anchor FPR = 0.613)')

    # ---------------- references ------------------------------------------ #
    L.append('## Method definitions')
    L.append('')
    L.append('| Method | Definition |')
    L.append('|---|---|')
    for m in methods:
        L.append(f'| {m} | {REF.get(m, "-")} |')
    L.append('')
    L.append(APPENDIX.strip())
    L.append('')

    txt = '\n'.join(L) + '\n'
    with open(os.path.join(OUT, 'baseline_final.md'), 'w', encoding='utf-8') as fh:
        fh.write(txt)
    print(txt)
    print(f'wrote {os.path.join(OUT, "baseline_final.csv")}')
    print(f'wrote {os.path.join(OUT, "baseline_final.md")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
