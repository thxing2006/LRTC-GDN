import numpy as np
from util.data import *
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score


def get_full_err_scores(test_result, val_result):

    np_test_result = np.array(test_result)
    np_val_result = np.array(val_result)

    all_scores = None
    all_normals = None

    feature_num = np_test_result.shape[-1]

    labels = np_test_result[2, :, 0].tolist()

    for i in range(feature_num):

        test_re_list = np_test_result[:2, :, i]

        val_re_list = np_val_result[:2, :, i]

        scores = get_err_scores(
            test_re_list,
            val_re_list
        )

        normal_dist = get_err_scores(
            val_re_list,
            val_re_list
        )

        if all_scores is None:

            all_scores = scores

            all_normals = normal_dist

        else:

            all_scores = np.vstack(
                (
                    all_scores,
                    scores
                )
            )

            all_normals = np.vstack(
                (
                    all_normals,
                    normal_dist
                )
            )

    return all_scores, all_normals


def get_err_scores(test_res, val_res):
    test_predict, test_gt = test_res
    val_predict, val_gt = val_res

    n_err_mid, n_err_iqr = get_err_median_and_iqr(
        val_predict,
        val_gt
    )

    test_delta = np.abs(
        np.subtract(
            np.array(test_predict).astype(np.float64),
            np.array(test_gt).astype(np.float64)
        )
    )

    epsilon = 1e-2

    err_scores = (
        test_delta - n_err_mid
    ) / (
        np.abs(n_err_iqr) + epsilon
    )

    smoothed_err_scores = np.zeros(err_scores.shape)
    before_num = 3

    for i in range(before_num, len(err_scores)):
        smoothed_err_scores[i] = np.mean(
            err_scores[i-before_num:i+1]
        )

    return smoothed_err_scores


def get_final_err_scores(test_result, val_result, topk=20):

    test_scores, _ = get_full_err_scores(
        test_result,
        val_result
    )

    feature_num = test_scores.shape[0]

    topk_indices = np.argpartition(
        test_scores,
        range(feature_num-topk, feature_num),
        axis=0
    )[-topk:]

    total_topk_err_scores = np.sum(
        np.take_along_axis(
            test_scores,
            topk_indices,
            axis=0
        ),
        axis=0
    )

    return total_topk_err_scores


def get_val_performance_data(
    total_err_scores,
    normal_scores,
    gt_labels,
    topk=1
):

    total_features = total_err_scores.shape[0]

    topk_indices = np.argpartition(
        total_err_scores,
        range(total_features-topk-1,total_features),
        axis=0
    )[-topk:]

    total_topk_err_scores = np.sum(
        np.take_along_axis(
            total_err_scores,
            topk_indices,
            axis=0
        ),
        axis=0
    )

    threshold = np.percentile(
        normal_scores,
        99.0
    )

    pred_labels = np.zeros(
        len(total_topk_err_scores)
    )

    pred_labels[
        total_topk_err_scores > threshold
    ] = 1

    pre = precision_score(
        gt_labels,
        pred_labels,
        zero_division=0
    )

    rec = recall_score(
        gt_labels,
        pred_labels,
        zero_division=0
    )

    f1 = f1_score(
        gt_labels,
        pred_labels,
        zero_division=0
    )

    auc_score = roc_auc_score(
        gt_labels,
        total_topk_err_scores
    )

    return (
        f1,
        pre,
        rec,
        auc_score,
        threshold
    )


def get_best_performance_data(
    total_err_scores,
    gt_labels,
    topk=1
):

    total_features = total_err_scores.shape[0]

    topk_indices = np.argpartition(
        total_err_scores,
        range(total_features-topk-1,total_features),
        axis=0
    )[-topk:]

    total_topk_err_scores = np.sum(
        np.take_along_axis(
            total_err_scores,
            topk_indices,
            axis=0
        ),
        axis=0
    )

    final_topk_fmeas, thresholds = eval_scores(
        total_topk_err_scores,
        gt_labels,
        400,
        return_thresold=True
    )

    th_i = final_topk_fmeas.index(
        max(final_topk_fmeas)
    )

    threshold = thresholds[th_i]

    pred_labels = np.zeros(
        len(total_topk_err_scores)
    )

    pred_labels[
        total_topk_err_scores > threshold
    ] = 1

    pre = precision_score(
        gt_labels,
        pred_labels,
        zero_division=0
    )

    rec = recall_score(
        gt_labels,
        pred_labels,
        zero_division=0
    )

    auc_score = roc_auc_score(
        gt_labels,
        total_topk_err_scores
    )

    return (
        max(final_topk_fmeas),
        pre,
        rec,
        auc_score,
        threshold
    )


def get_f1_scores(
    total_err_scores,
    gt_labels,
    topk=1
):

    total_features = total_err_scores.shape[0]

    topk_indices = np.argpartition(
        total_err_scores,
        range(total_features-topk-1,total_features),
        axis=0
    )[-topk:]

    total_topk_err_scores = []

    for i,indexs in enumerate(
        topk_indices.T
    ):

        score = sum(
            [
                total_err_scores[index,i]
                for index in indexs
            ]
        )

        total_topk_err_scores.append(
            score
        )

    final_topk_fmeas = eval_scores(
        total_topk_err_scores,
        gt_labels,
        400
    )

    return final_topk_fmeas


def get_loss(
    predict,
    gt
):

    return eval_mseloss(
        predict,
        gt
    )


def fuse_score(
    gdn_score,
    lof_score,
    alpha=0.8
):

    gdn_score = np.array(
        gdn_score,
        dtype=np.float64
    )

    lof_score = np.array(
        lof_score,
        dtype=np.float64
    )

    def normalize(x):

        return (
            x - np.min(x)
        ) / (
            np.max(x)-np.min(x)+1e-8
        )

    gdn_score = normalize(
        gdn_score
    )

    lof_score = normalize(
        lof_score
    )

    final_score = (
        alpha*gdn_score
        +
        (1-alpha)*lof_score
    )

    return final_score


def get_lof_node_score(
    sample,
    train_data,
    knn_model,
    node_num=118,
    feature_num=4
):

    distances, indices = knn_model.kneighbors(
        sample.reshape(1,-1)
    )

    neighbors = train_data[
        indices[0]
    ]

    mean_neighbor = np.mean(
        neighbors,
        axis=0
    )

    diff = (
        sample - mean_neighbor
    )

    diff = diff.reshape(
        node_num,
        feature_num
    )

    node_score = np.linalg.norm(
        diff,
        axis=1
    )

    return node_score


def fuse_node_score(
    gdn_node_score,
    lof_node_score,
    beta=0.5
):

    gdn_node_score = np.array(
        gdn_node_score
    )

    lof_node_score = np.array(
        lof_node_score
    )

    def norm(x):

        return (
            x-np.min(x)
        )/(
            np.max(x)-np.min(x)+1e-8
        )

    return (
        beta*norm(gdn_node_score)
        +
        (1-beta)*norm(lof_node_score)
    )