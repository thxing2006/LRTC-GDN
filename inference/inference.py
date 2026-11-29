import numpy as np
import torch
import torch.nn as nn
import time

from util.time import *
from util.env import *


def inference(model, dataloader):

    loss_func = nn.MSELoss(
        reduction='mean'
    )

    device = get_device()

    test_loss_list = []

    predicted_list = []
    ground_list = []
    labels_list = []

    model.eval()

    if len(dataloader) == 0:
        raise RuntimeError(
            "test_dataloader 没有产生任何 batch，"
            "请检查 test_dataset、slide_win、slide_stride。"
        )

    warmup_iter = iter(dataloader)

    try:
        warmup_batch = next(
            warmup_iter
        )
    except StopIteration:
        raise RuntimeError(
            "DataLoader 为空。"
        )

    if len(warmup_batch) == 5:
        warmup_x, _, _, warmup_edge_index, _ = warmup_batch
    else:
        warmup_x, _, _, warmup_edge_index = warmup_batch

    warmup_x = warmup_x.to(
        device=device,
        dtype=torch.float32
    )

    warmup_edge_index = warmup_edge_index.to(
        device=device,
        dtype=torch.long
    )

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()

    warmup_start = time.time()

    with torch.no_grad():
        _ = model(
            warmup_x,
            warmup_edge_index
        )

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()

    total_test_start = time.time()

    with torch.no_grad():

        for batch_idx, batch in enumerate(
            dataloader
        ):

            if len(batch) == 5:
                x, y, labels, edge_index, _ = batch
            else:
                x, y, labels, edge_index = batch

            x = x.to(
                device=device,
                dtype=torch.float32
            )

            y = y.to(
                device=device,
                dtype=torch.float32
            )

            labels = labels.to(
                device=device,
                dtype=torch.float32
            )

            edge_index = edge_index.to(
                device=device,
                dtype=torch.long
            )

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()

            predicted = model(
                x,
                edge_index
            )

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()

            loss = loss_func(
                predicted,
                y
            )

            labels_expand = (
                labels
                .unsqueeze(1)
                .expand(
                    -1,
                    predicted.shape[1]
                )
            )

            predicted_list.append(
                predicted.detach().cpu()
            )

            ground_list.append(
                y.detach().cpu()
            )

            labels_list.append(
                labels_expand.detach().cpu()
            )

            test_loss_list.append(
                loss.item()
            )

    if len(test_loss_list) == 0:
        raise RuntimeError(
            "test_loss_list 为空，DataLoader 没有产生 batch。"
        )

    test_predicted = torch.cat(
        predicted_list,
        dim=0
    )

    test_ground = torch.cat(
        ground_list,
        dim=0
    )

    test_labels = torch.cat(
        labels_list,
        dim=0
    )

    test_predicted_list = (
        test_predicted
        .numpy()
        .tolist()
    )

    test_ground_list = (
        test_ground
        .numpy()
        .tolist()
    )

    test_labels_list = (
        test_labels
        .numpy()
        .tolist()
    )

    avg_loss = (
        sum(test_loss_list)
        / len(test_loss_list)
    )

    total_test_time = (
        time.time()
        - total_test_start
    )

    print(
        f"GDN 测试完成，耗时 {total_test_time:.2f} 秒，平均 Loss: {avg_loss:.8f}"
    )

    return avg_loss, [
        test_predicted_list,
        test_ground_list,
        test_labels_list
    ]