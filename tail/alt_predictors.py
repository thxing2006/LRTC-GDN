# -*- coding: utf-8 -*-
"""残差生成器消融：把预测残差的来源从 GDN-T 换成其它纯时间/重构预测器。

对齐规则严格照抄 ``datasets/TimeDataset.py`` 与 ``main.py`` 的 ``get_loaders``：

* 训练流的窗口帧为 ``i = win, win+1, ..., T_train-1``，输入 ``X[i-win:i]``，目标 ``X[i]``；
* 其中前 ``int(N*(1-val_ratio))`` 个窗口是 train 段，其余是 val 段（``shuffle=False``）；
* 测试流的窗口帧为 ``i = win, ..., T_test-1``。

预测器**只在 ``X_train`` 的 train 段上拟合**（``ctx['fit_X'] = X_train``），
不接触 val/test，因此与主流程的泄漏约束一致。
换掉预测器之后，下游（分通道、L50 稳健归一化、残差 AE、``w*``、尾部集中度、
定位通道）全部沿用 ``tail/ladder_evaluator.py`` 的原实现，差异只来自残差源本身。
"""

import numpy as np


def window_layout(T_train, T_test, win, val_ratio):
    """返回 (train_frames, val_frames, test_frames)，与 main.py 的划分逐帧一致。"""
    n = T_train - win
    train_use_len = int(n * (1 - val_ratio))
    val_use_len = int(n * val_ratio)
    train_frames = np.arange(win, win + train_use_len)
    val_frames = np.arange(win + train_use_len, win + train_use_len + val_use_len)
    test_frames = np.arange(win, T_test)
    return train_frames, val_frames, test_frames


def _windows(X, frames, win):
    return np.stack([X[i - win:i] for i in frames], axis=0).astype(np.float64)


def _predict_persistence(X, frames, win, ctx):
    return X[frames - 1].astype(np.float64)


def _predict_ar_ridge(X, frames, win, ctx):
    from sklearn.linear_model import Ridge

    fit_X = ctx['fit_X']
    train_w = _windows(fit_X, ctx['train_frames'], win).reshape(len(ctx['train_frames']), -1)
    train_y = fit_X[ctx['train_frames']].astype(np.float64)
    model = Ridge(alpha=ctx.get('ridge_alpha', 1.0))
    model.fit(train_w, train_y)
    cur_w = _windows(X, frames, win).reshape(len(frames), -1)
    return model.predict(cur_w)


def _predict_pca(X, frames, win, ctx):
    from sklearn.decomposition import PCA

    fit = ctx['fit_X'][ctx['train_frames']].astype(np.float64)
    pca = PCA(n_components=ctx.get('pca_dim', 32), random_state=0)
    pca.fit(fit)
    return pca.inverse_transform(pca.transform(X[frames].astype(np.float64)))


def _predict_lstm(X, frames, win, ctx):
    import torch
    import torch.nn as nn

    torch.manual_seed(ctx.get('seed', 0))
    device = ctx.get('device', 'cpu')
    n_feat = X.shape[1]
    hidden = ctx.get('lstm_hidden', 64)
    epochs = ctx.get('lstm_epochs', 30)
    batch = ctx.get('lstm_batch', 256)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
            self.head = nn.Linear(hidden, n_feat)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    tr_frames = ctx['train_frames']
    fit_X = ctx['fit_X']
    xtr = torch.tensor(_windows(fit_X, tr_frames, win), dtype=torch.float32, device=device)
    ytr = torch.tensor(fit_X[tr_frames].astype(np.float64), dtype=torch.float32, device=device)

    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=ctx.get('lstm_lr', 1e-3))
    loss_fn = nn.MSELoss()
    n = xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        net.train()
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = loss_fn(net(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(frames), 512):
            chunk = frames[s:s + 512]
            xb = torch.tensor(_windows(X, chunk, win), dtype=torch.float32, device=device)
            out.append(net(xb).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


PREDICTORS = {
    'persistence': _predict_persistence,
    'ar_ridge': _predict_ar_ridge,
    'pca': _predict_pca,
    'lstm': _predict_lstm,
}


def build_alt_predictions(X_train, X_test, win, val_ratio=0.2, source='ar_ridge',
                          seed=0, device='cpu', X_calibration=None,
                          calibration_frames=None, **kwargs):
    """返回 {'train'|'val'|'test': (pred, true)}，形状均为 [n_frames, n_feat]。"""
    if source not in PREDICTORS:
        raise ValueError(f'未知预测器 {source}，可选 {sorted(PREDICTORS)}')

    train_frames, val_frames, test_frames = window_layout(
        X_train.shape[0], X_test.shape[0], win, val_ratio)
    ctx = {
        'train_frames': train_frames,
        # 拟合源始终是训练流；test/val 分支只做预测，避免用被评估的流自己拟合。
        'fit_X': np.asarray(X_train, dtype=np.float64),
        'seed': seed,
        'device': device,
    }
    ctx.update(kwargs)

    fn = PREDICTORS[source]
    out = {}
    streams = [('train', X_train, train_frames),
               ('val', X_train, val_frames),
               ('test', X_test, test_frames)]
    if X_calibration is not None or calibration_frames is not None:
        if X_calibration is None or calibration_frames is None:
            raise ValueError(
                "X_calibration and calibration_frames must be provided together")
        cal_frames = np.asarray(calibration_frames, dtype=np.int64)
        if cal_frames.size == 0:
            raise ValueError("calibration_frames is empty")
        if np.min(cal_frames) < win or np.max(cal_frames) >= len(X_calibration):
            raise ValueError("calibration_frames fall outside X_calibration")
        streams.append(('calibration', X_calibration, cal_frames))

    for name, X, frames in streams:
        pred = fn(X, frames, win, ctx)
        true = X[frames].astype(np.float64)
        out[name] = (pred, true)
    return out
