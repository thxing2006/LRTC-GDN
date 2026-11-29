# -*- coding: utf-8 -*-
"""Deep reconstruction baselines scored on the *same* protocol as
``tools/baseline_unified.py``.

Every row produced here obeys the following contract, which mirrors the main
pipeline (``main.py``):

  * data            : the very same ``<env>/train.csv`` and ``<env>/test.csv``.
  * window          : ``slide_win = 5`` frames, stride 1; the score of a window
                      is attributed to its **last** frame.
  * fit/val split   : the first ``int(0.8 * n_windows)`` training windows are
                      used for fitting, the remaining ones only for threshold
                      calibration and early stopping.
  * test alignment  : the main pipeline reports test frames ``start_idx = 10``
                      .. 999 (990 frames).  Test scores are sliced the same way,
                      so every row shares the identical label vector.
  * calibration     : thresholds are percentiles of the *validation* score
                      distribution; test data never enters fitting, model
                      selection, or calibration.

Because ``train.csv`` is byte-identical in every HR directory (verified by the
script), each model is trained once per seed and then applied to all
environments.

Usage:
    python tools/deep_baselines.py -methods LSTM-ED USAD TranAD -seeds 0 1 2
"""

import argparse
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_unified import (ALIGN_DROP, load_env, score_all,   # noqa: E402
                              windows_full)

WIN = 5
ALL_DEEP = ('LSTM-ED', 'USAD', 'TranAD')


# --------------------------------------------------------------------------- #
# window helpers
# --------------------------------------------------------------------------- #
def build_windows(X, win):
    """(N, win, n_features); window i holds frames i .. i+win-1."""
    return np.stack([X[i:i + win] for i in range(len(X) - win + 1)])


def test_scores_aligned(scores, win):
    """Window i is attributed to frame i+win-1; keep frames >= ALIGN_DROP."""
    return scores[ALIGN_DROP - win + 1:]


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class LSTMED(nn.Module):
    """LSTM encoder-decoder rejecting the window it is given."""

    def __init__(self, d, hidden=128, latent=32):
        super().__init__()
        self.enc = nn.LSTM(d, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_latent(h[-1])
        h0 = torch.tanh(self.from_latent(z))
        c0 = torch.zeros_like(h0)
        dec_in = h0.unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(dec_in, (h0.unsqueeze(0).contiguous(),
                                 c0.unsqueeze(0).contiguous()))
        return self.out(y)


class USADNet(nn.Module):
    """USAD (Audibert et al., KDD 2020): shared encoder, two decoders."""

    def __init__(self, in_dim, hidden=100, latent=20):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, latent))
        self.dec1 = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                  nn.Linear(hidden, in_dim), nn.Sigmoid())
        self.dec2 = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                  nn.Linear(hidden, in_dim), nn.Sigmoid())


class PosEnc(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=64):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.drop(x + self.pe[:, :x.shape[1]])


class TranADNet(nn.Module):
    """Transformer encoder-decoder with two decoders (TranAD, VLDB 2022)."""

    def __init__(self, d, win, d_model=64, nhead=2):
        super().__init__()
        self.emb = nn.Linear(d, d_model)
        self.pos = PosEnc(d_model)
        layer_kw = dict(d_model=d_model, nhead=nhead, dim_feedforward=64,
                        dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_kw), num_layers=1)
        self.dec1 = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer_kw), num_layers=1)
        self.dec2 = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer_kw), num_layers=1)
        self.out = nn.Linear(d_model, d)

    def forward(self, x, second_pass=False):
        z = self.pos(self.emb(x))
        e = self.enc(z)
        x1 = self.out(self.dec1(z, e))
        if not second_pass:
            return x1
        z2 = self.pos(self.emb(x1))
        e2 = self.enc(z2)
        x2 = self.out(self.dec2(z2, e2))
        return x1, x2


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _loader(windows, batch, shuffle, seed=None):
    t = torch.tensor(windows, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed if seed is not None else 0)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(t), batch_size=batch, shuffle=shuffle,
        generator=g if shuffle else None)


def fit_lstmed(fit, val, d, seed, epochs, batch, device, patience=8):
    torch.manual_seed(seed)
    model = LSTMED(d).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.MSELoss()
    best, best_state, wait = np.inf, None, 0
    tr = _loader(fit, batch, True, seed)
    va = _loader(val, batch, False)
    for ep in range(epochs):
        model.train()
        for (b,) in tr:
            b = b.to(device)
            opt.zero_grad()
            loss = lossf(model(b), b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(lossf(model(b.to(device)), b.to(device)))
                                for (b,) in va]))
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)

    def score(Z):
        with torch.no_grad():
            b = torch.tensor(Z, dtype=torch.float32).to(device)
            r = (model(b) - b) ** 2
        return r.mean(dim=(1, 2)).cpu().numpy()

    return model, score


def fit_usad(fit, val, seed, epochs, batch, device, patience=8):
    torch.manual_seed(seed)
    in_dim = fit.shape[1] * fit.shape[2]
    Ffit = fit.reshape(len(fit), -1).astype(np.float32)
    Fval = val.reshape(len(val), -1).astype(np.float32)
    # USAD expects standardised inputs inside [0,1]-ish: min-max per column on fit
    lo, hi = Ffit.min(axis=0), Ffit.max(axis=0)
    scale = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    Ffit_n = (Ffit - lo) / scale
    Fval_n = (Fval - lo) / scale

    model = USADNet(in_dim).to(device)
    opt1 = torch.optim.Adam(list(model.encoder.parameters())
                            + list(model.dec1.parameters()), lr=1e-3)
    opt2 = torch.optim.Adam(list(model.encoder.parameters())
                            + list(model.dec2.parameters()), lr=1e-3)
    tr = _loader(Ffit_n[:, None, :], batch, True, seed)
    va = _loader(Fval_n[:, None, :], batch, False)
    half = max(1, epochs // 2)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        n = ep + 1 if ep < half else ep + 1 - half
        model.train()
        for (b,) in tr:
            b = b.to(device).squeeze(1)
            z = model.encoder(b)
            w1 = model.dec1(z)
            w2 = model.dec2(z)
            l1 = (1 / n) * torch.mean((b - w1) ** 2) \
                + (1 - 1 / n) * torch.mean((b - w2) ** 2)
            l2 = (1 / n) * torch.mean((b - w1) ** 2) \
                - (1 - 1 / n) * torch.mean((b - w2) ** 2)
            # both backward passes must run before either step(), otherwise the
            # shared encoder parameters are already updated when the second
            # graph is traversed
            opt1.zero_grad(); opt2.zero_grad()
            l1.backward(retain_graph=True)
            l2.backward()
            opt1.step(); opt2.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            cnt = 0
            for (b,) in va:
                b = b.to(device).squeeze(1)
                z = model.encoder(b)
                w1, w2 = model.dec1(z), model.dec2(z)
                vl += float(torch.mean((b - w1) ** 2)
                            + torch.mean((b - w2) ** 2)) * len(b)
                cnt += len(b)
            vl /= max(cnt, 1)
        if vl < best - 1e-7:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)

    def score(Z):
        F = Z.reshape(len(Z), -1).astype(np.float32)
        Fn = (F - lo) / scale
        with torch.no_grad():
            b = torch.tensor(Fn, dtype=torch.float32).to(device)
            z = model.encoder(b)
            w1, w2 = model.dec1(z), model.dec2(z)
            s = 0.5 * torch.mean((b - w1) ** 2, dim=1) \
                + 0.5 * torch.mean((b - model.dec2(model.encoder(w1))) ** 2, dim=1)
        return s.cpu().numpy()

    return model, score


def fit_tranad(fit, val, d, seed, epochs, batch, device, patience=8):
    torch.manual_seed(seed)
    win = fit.shape[1]
    model = TranADNet(d, win).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr = _loader(fit, batch, True, seed)
    va = _loader(val, batch, False)
    half = max(1, epochs // 2)
    best, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        n = ep + 1 if ep < half else ep + 1 - half
        model.train()
        for (b,) in tr:
            b = b.to(device)
            if ep < half:
                x1 = model(b)
                loss = (1 / n) * torch.mean((b[:, -1, :] - x1[:, -1, :]) ** 2)
            else:
                x1, x2 = model(b, second_pass=True)
                loss = (1 / n) * torch.mean((b[:, -1, :] - x1[:, -1, :]) ** 2) \
                    - (1 - 1 / n) * torch.mean((b[:, -1, :] - x2[:, -1, :]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([
                float(torch.mean((b.to(device)[:, -1, :]
                                  - model(b.to(device))[:, -1, :]) ** 2))
                for (b,) in va]))
        if vl < best - 1e-7:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)

    def score(Z):
        with torch.no_grad():
            b = torch.tensor(Z, dtype=torch.float32).to(device)
            r = (model(b)[:, -1, :] - b[:, -1, :]) ** 2
        return r.mean(dim=1).cpu().numpy()

    return model, score


FITTERS = {'LSTM-ED': fit_lstmed, 'USAD': fit_usad, 'TranAD': fit_tranad}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-data_root', type=str,
                    default='data/load_redistribution/HR')
    ap.add_argument('-envs', type=str, nargs='+',
                    default=['HR10', 'HR20', 'HR30', 'HR40', 'HR50', 'HR90'])
    ap.add_argument('-methods', type=str, nargs='+', default=list(ALL_DEEP))
    ap.add_argument('-seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('-epochs', type=int, default=30)
    ap.add_argument('-batch', type=int, default=128)
    ap.add_argument('-val_ratio', type=float, default=0.2)
    ap.add_argument('-anchor_fpr', type=float, default=0.6130653266331658)
    ap.add_argument('-device', type=str, default='cuda')
    ap.add_argument('-out', type=str, default='results/baseline_unified')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available()
                          and args.device.startswith('cuda') else 'cpu')
    root = args.data_root

    # ---- shared training set, with an explicit identity check ---------------- #
    hashes, Xtrain = {}, None
    for env in args.envs:
        p = os.path.join(root, env, 'train.csv')
        h = hashlib.md5(open(p, 'rb').read()).hexdigest()
        hashes[env] = h
    uniq = set(hashes.values())
    print(f'train.csv md5 per env: {hashes}')
    if len(uniq) != 1:
        raise RuntimeError('train.csv differs across environments; '
                           'per-environment training would be required')

    X_ref, _, X_test_ref, y_ref = load_env(root, args.envs[0])
    n_rows, d = X_ref.shape
    print(f'train frames={n_rows}  channels={d}  window={WIN}  device={device}')

    W_all = build_windows(X_ref, WIN)          # (n_frames - win + 1, win, d)
    n_fit = int(len(W_all) * (1.0 - args.val_ratio))
    fit_w, val_w = W_all[:n_fit], W_all[n_fit:]

    # per-channel standardisation, fitted on the fit split only
    mu = fit_w.reshape(-1, d).mean(axis=0)
    sd = fit_w.reshape(-1, d).std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)

    os.makedirs(args.out, exist_ok=True)

    # preload every environment's test set once (csv parsing dominates runtime)
    env_test = {}
    for env in args.envs:
        _, _, X_te, y_full = load_env(root, env)      # train, y_train, test, y_test
        env_test[env] = (build_windows(X_te, WIN), y_full[ALIGN_DROP:])

    rows = []
    for method in args.methods:
        per_env = {env: {'val': [], 'test': []} for env in args.envs}
        for seed in args.seeds:
            t0 = time.time()
            fit_s = ((fit_w - mu) / sd).astype(np.float32)
            val_s = ((val_w - mu) / sd).astype(np.float32)
            if method == 'LSTM-ED':
                _, score_fn = fit_lstmed(fit_s, val_s, d, seed, args.epochs,
                                         args.batch, device)
            elif method == 'USAD':
                _, score_fn = fit_usad(fit_s, val_s, seed, args.epochs,
                                       args.batch, device)
            elif method == 'TranAD':
                _, score_fn = fit_tranad(fit_s, val_s, d, seed, args.epochs,
                                         args.batch, device)
            else:
                raise KeyError(method)
            s_val = score_fn(val_s)
            for env in args.envs:
                te_w, _ = env_test[env]
                te_s = ((te_w - mu) / sd).astype(np.float32)
                s_test = test_scores_aligned(score_fn(te_s), WIN)
                per_env[env]['val'].append(s_val)
                per_env[env]['test'].append(s_test)
            print(f'  {method} seed={seed}: trained in {time.time() - t0:.1f}s '
                  f'val_mean={s_val.mean():.4f}')

        for env in args.envs:
            y = env_test[env][1]
            per_seed = [score_all(y, sv, st, args.anchor_fpr)
                        for sv, st in zip(per_env[env]['val'], per_env[env]['test'])]
            if len(per_seed) != len(per_env[env]['test']):
                raise RuntimeError('alignment bug')
            agg = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
            agg.update(env=env, method=method, win=WIN, n_seeds=len(per_seed),
                       n_test=int(len(y)), n_pos=int(y.sum()),
                       base_rate=float(y.mean()), source='baseline-deep')
            rows.append(agg)
            # keep the raw scores for auditing
            np.savez_compressed(
                os.path.join(args.out, f'deep_{method}_{env}.npz'),
                val=np.stack(per_env[env]['val']),
                val_normal=np.stack(per_env[env]['val']),
                test=np.stack(per_env[env]['test']),
                labels=y, seeds=np.array(args.seeds))
            print(f'   {env:5s} {method:8s} PR-AUC={agg["auc_pr"]:.4f} '
                  f'ROC={agg["auc_roc"]:.4f} F1@anchor={agg["f1_anchor"]:.4f}')

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, 'deep_rows.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nwrote {out_csv}')
    piv = df.pivot_table(index='method', values=['auc_roc', 'auc_pr', 'best_f1',
                                                 'f1_anchor'], aggfunc='mean')
    print(piv.round(4).to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
