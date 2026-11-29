# -*- coding: utf-8 -*-
"""
双分支定位模块（修正版）
- GDN 定位: 基于节点级重构残差
- PCA 定位: 基于节点级协方差重构残差
- 线路级定位: 将节点异常映射到线路
- 支持 Top-K 输出和准确率计算
- 新增 Node Recall@K 评估
"""

import numpy as np
import torch


# ============================================================
# 节点级定位
# ============================================================

def gdn_node_localization(test_result, node_num=118, feature_per_node=4):
    """
    基于 GDN 的节点级定位

    输入:
        test_result: GDN 测试结果 [predictions, ground_truth, labels]
                     其中 predictions 形状为 (T, node_num * feature_per_node)
        node_num: 节点数，默认 118
        feature_per_node: 每节点特征数，默认 4

    输出:
        node_scores: (T, node_num) 每个节点每个时间步的异常分数
    """
    if len(test_result) < 2:
        raise ValueError("test_result 必须至少包含 predictions 和 ground_truth")

    predictions = np.array(test_result[0])
    ground_truth = np.array(test_result[1])

    if predictions.ndim != 2:
        raise ValueError(f"predictions 应为 2 维 (T, D)，当前维度为 {predictions.ndim}")
    expected_dim = node_num * feature_per_node
    if predictions.shape[1] != expected_dim:
        raise ValueError(
            f"predictions 特征维度应为 {expected_dim}，实际为 {predictions.shape[1]}"
        )

    residuals = np.abs(predictions - ground_truth)
    residuals = residuals.reshape(-1, node_num, feature_per_node)
    node_scores = np.linalg.norm(residuals, axis=2)
    return node_scores


def pca_node_localization(X_test, pca_model, node_num=118, feature_per_node=4):
    """
    基于 PCA 的节点级定位

    输入:
        X_test: 测试集原始数据 (T, node_num * feature_per_node)
        pca_model: 训练好的 PCA 模型
        node_num: 节点数，默认 118
        feature_per_node: 每节点特征数，默认 4

    输出:
        node_scores: (T, node_num) 每个节点每个时间步的异常分数
    """
    if X_test.ndim != 2:
        raise ValueError(f"X_test 应为 2 维 (T, D)，当前维度为 {X_test.ndim}")

    expected_dim = node_num * feature_per_node
    if X_test.shape[1] != expected_dim:
        # 跨系统兼容：按实际特征维度推导母线数（D = n_bus × feature_per_node），
        # 不再硬性要求 118。118 系统下该分支不触发，行为与历史完全一致。
        if X_test.shape[1] % feature_per_node != 0:
            raise ValueError(
                f"X_test 特征维度 {X_test.shape[1]} 不能被 feature_per_node="
                f"{feature_per_node} 整除，无法推导母线数"
            )
        derived = X_test.shape[1] // feature_per_node
        print(f"[pca_node_localization] 特征维度 {X_test.shape[1]} != 默认 "
              f"{expected_dim}，按数据推导 node_num={derived}")
        node_num = derived

    X_recon = pca_model.inverse_transform(pca_model.transform(X_test))
    residuals = np.abs(X_test - X_recon)
    residuals = residuals.reshape(-1, node_num, feature_per_node)
    node_scores = np.linalg.norm(residuals, axis=2)
    return node_scores


# ============================================================
# 线路级定位
# ============================================================

def get_line_anomaly_scores(node_scores, line_from, line_to, method='avg'):
    """
    将节点级异常分数映射到线路级

    输入:
        node_scores: (T, 118) 节点异常分数
        line_from: list 线路起点母线索引
        line_to: list 线路终点母线索引
        method: 'avg' 或 'max' 或 'product' 或 'diff'

    输出:
        line_scores: (T, num_lines) 线路异常分数
    """
    num_lines = len(line_from)
    if num_lines != len(line_to):
        raise ValueError("line_from 和 line_to 长度必须一致")

    n_nodes = node_scores.shape[1]
    line_scores = np.zeros((node_scores.shape[0], num_lines))

    for i in range(num_lines):
        raw_from = int(line_from[i])
        raw_to = int(line_to[i])

        # 尝试 1-based -> 0-based
        from_bus = raw_from - 1
        to_bus = raw_to - 1
        if from_bus >= n_nodes or to_bus >= n_nodes:
            from_bus = raw_from
            to_bus = raw_to

        if from_bus < 0 or from_bus >= n_nodes or to_bus < 0 or to_bus >= n_nodes:
            continue

        if method == 'avg':
            line_scores[:, i] = (node_scores[:, from_bus] + node_scores[:, to_bus]) / 2
        elif method == 'max':
            line_scores[:, i] = np.maximum(node_scores[:, from_bus], node_scores[:, to_bus])
        elif method == 'product':
            line_scores[:, i] = node_scores[:, from_bus] * node_scores[:, to_bus]
        elif method == 'diff':
            line_scores[:, i] = np.abs(node_scores[:, from_bus] - node_scores[:, to_bus])
        else:
            raise ValueError(f"未知方法: {method}")

    return line_scores


def get_top_k_lines(line_scores, line_from, line_to, k=10):
    """
    获取 Top-K 异常线路
    """
    avg_scores = np.mean(line_scores, axis=0)
    top_indices = np.argsort(-avg_scores)[:k]
    top_scores = avg_scores[top_indices]

    top_info = []
    for idx in top_indices:
        top_info.append({
            'line_idx': idx,
            'from_bus': int(line_from[idx]),
            'to_bus': int(line_to[idx]),
            'score': avg_scores[idx]
        })

    return top_indices, top_scores, top_info


# ============================================================
# 通用 Top-K 工具
# ============================================================

def get_top_k_nodes(node_scores, k=5):
    """
    获取每个时间步的 Top-K 异常节点

    输入:
        node_scores: (T, node_num) 节点异常分数
        k: 输出前 k 个最异常节点

    输出:
        top_nodes: (T, k) 每个时间步的 Top-K 节点索引
        top_scores: (T, k) 对应的分数
    """
    top_indices = np.argsort(-node_scores, axis=1)[:, :k]
    top_scores = np.take_along_axis(node_scores, top_indices, axis=1)
    return top_indices, top_scores


def localization_accuracy(top_nodes, true_attack_nodes, k=3):
    """
    计算定位准确率：真实攻击节点是否在 Top-K 中（Hit@K）

    输入:
        top_nodes: (T, k) 每个时间步预测的 Top-K 节点
        true_attack_nodes: list 或 array 真实攻击节点
        k: 评估 Top-K 准确率

    输出:
        accuracy: 命中率
        hit_times: 命中的时间步数
        total_times: 总攻击时间步数
    """
    true_set = set(true_attack_nodes)
    hits = 0
    total = len(top_nodes)

    for t in range(total):
        pred_set = set(top_nodes[t, :k])
        if len(pred_set & true_set) > 0:
            hits += 1

    return hits / total if total > 0 else 0, hits, total


def node_recall_at_k(top_nodes, true_attack_nodes, k=3):
    """
    计算 Node Recall@K：
    对每个真实攻击节点，统计其在所有攻击时间步中进入 Top-K 的频率，
    然后对所有攻击节点取平均。

    输入:
        top_nodes: (T, K) 每个时间步预测的 Top-K 节点
        true_attack_nodes: list 真实攻击节点
        k: 评估 Top-K 召回

    输出:
        mean_recall: 平均节点召回率
        recall_per_node: dict，每个攻击节点的召回率
    """
    true_nodes = list(set(true_attack_nodes))
    recall_per_node = {}
    total = len(top_nodes)

    for node in true_nodes:
        hit_count = 0
        for t in range(total):
            if node in top_nodes[t, :k]:
                hit_count += 1
        recall_per_node[node] = hit_count / total if total > 0 else 0.0

    mean_recall = np.mean(list(recall_per_node.values())) if recall_per_node else 0.0
    return mean_recall, recall_per_node


# ============================================================
# 定位报告
# ============================================================

def print_localization_report(top_nodes, node_scores, true_attack_nodes=None, top_k=10):
    """
    打印节点定位报告
    """
    print("\n" + "=" * 70)
    print("节点定位报告")
    print("=" * 70)

    avg_scores = np.mean(node_scores, axis=0)
    top_nodes_global = np.argsort(-avg_scores)[:top_k]

    print(f"\n所有攻击时刻平均异常分数 Top-{top_k}:")
    for rank, node in enumerate(top_nodes_global, 1):
        print(f"  {rank}. BUS{node}: {avg_scores[node]:.6f}")

    if true_attack_nodes is not None:
        print(f"\n真实攻击节点: {true_attack_nodes}")
        print(f"{'Top-K':<8} {'命中率':<12} {'命中/总数':<12} {'Node Recall@K':<16}")
        print("-" * 55)
        for k in [1, 3, 5]:
            acc, hits, total = localization_accuracy(top_nodes, true_attack_nodes, k)
            node_rec, _ = node_recall_at_k(top_nodes, true_attack_nodes, k)
            print(f"Top-{k:<4} {acc:.2%}     {hits}/{total:<12} {node_rec:.2%}")


def print_line_anomaly_report(line_scores, line_from, line_to, top_k=10,
                              threshold_warning=0.7, threshold_monitor=0.5):
    """
    打印线路异常报告
    """
    avg_scores = np.mean(line_scores, axis=0)
    top_indices = np.argsort(-avg_scores)[:top_k]

    print("\n" + "=" * 70)
    print("线路异常报告（拓扑错误检测）")
    print("=" * 70)
    print(f"{'排名':<6} {'线路':<10} {'连接':<20} {'异常分数':<12} {'状态'}")
    print("-" * 70)

    for rank, idx in enumerate(top_indices, 1):
        from_bus = int(line_from[idx])
        to_bus = int(line_to[idx])
        score = avg_scores[idx]

        if score > threshold_warning:
            status = "[WARN] 紧急检查"
        elif score > threshold_monitor:
            status = "[CHECK] 建议检查"
        else:
            status = "[MONITOR] 监控"

        print(f"{rank:<6} {idx:<10} BUS{from_bus}--BUS{to_bus:<10} {score:.6f}   {status}")

    return top_indices, avg_scores[top_indices]


# ============================================================
# 线路准确率评估
# ============================================================

def line_localization_accuracy(top_lines, true_lines, k=3):
    """
    计算线路定位准确率
    """
    true_set = set(true_lines)
    hits = 0
    total = len(top_lines)

    for t in range(total):
        pred_set = set(top_lines[t, :k])
        if len(pred_set & true_set) > 0:
            hits += 1

    return hits / total if total > 0 else 0, hits, total
