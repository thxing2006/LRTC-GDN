# -*- coding: utf-8 -*-
import numpy as np
import torch


def compute_mag_and_tail(ae_models, residuals_list, device, tail_k=3):
    T = residuals_list[0].shape[0]
    C = len(residuals_list)
    mag = np.zeros((T, C))
    tail = np.zeros((T, C))

    for c in range(C):
        model = ae_models[c]
        model.eval()
        x = torch.tensor(residuals_list[c], dtype=torch.float32).to(device)
        with torch.no_grad():
            err = model.get_reconstruction_error(x).cpu().numpy()

        sorted_e = -np.sort(-err, axis=1)
        T1 = sorted_e[:, 0]
        Tk = sorted_e[:, tail_k - 1]
        mag[:, c] = T1
        tail[:, c] = T1 / (Tk + 1e-8)

    return mag, tail