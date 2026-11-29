# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class ChannelAE(nn.Module):
    """逐通道残差自编码器。

    hidden_dim：
        > 0  两层结构 node -> hidden -> bottleneck（默认 32，原实现）
        == 0 单层线性瓶颈 node -> bottleneck，用于架构消融中的"深度"对照
    bottleneck_dim：瓶颈维度（默认 8，原实现）

    默认参数下与前向计算与历史实现**完全一致**（Architecture ablation 之外的
    所有既有结果不受影响）。
    """

    def __init__(self, node_num=118, hidden_dim=32, bottleneck_dim=8):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        if hidden_dim and hidden_dim > 0:
            self.encoder = nn.Sequential(
                nn.Linear(node_num, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, bottleneck_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, node_num),
            )
            self.depth = 2
        else:
            # 深度消融：去掉隐藏层，退化为单层线性自编码器
            self.encoder = nn.Sequential(nn.Linear(node_num, bottleneck_dim))
            self.decoder = nn.Sequential(nn.Linear(bottleneck_dim, node_num))
            self.depth = 1

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def get_reconstruction_error(self, x):
        return torch.abs(x - self.forward(x))
