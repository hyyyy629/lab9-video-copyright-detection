# -*- coding: utf-8 -*-
"""14.3.2 特征 L2 正则化；14.3.3 视频（帧）相似度匹配。"""
import numpy as np
from scipy.spatial.distance import cdist


def l2_normalize(features):
    """L2 归一化：限制特征幅度，使余弦相似度可直接由内积计算。"""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # 避免零向量除零
    return (features / norms).astype(np.float32)


def cal_sims(query_features, refer_features):
    """余弦距离 -> 相似度，并按相似度降序排列。"""
    dist = cdist(query_features, refer_features, metric="cosine")
    dist = np.nan_to_num(dist, nan=1.0, posinf=1.0, neginf=1.0)
    sim = 1.0 - dist
    unsorted_sims = sim

    sorted_sims = []
    for i in range(sim.shape[0]):
        order = np.argsort(sim[i])[::-1]
        sorted_sims.append([(int(j), float(sim[i, j])) for j in order])
    return sorted_sims, unsorted_sims


def cal_dists(query_features, refer_features):
    """余弦距离矩阵：内积即归一化后的余弦相似度，距离 = 1 - 相似度。"""
    sims = np.dot(query_features, refer_features.T)
    unsorted_dists = 1.0 - sims
    idxs = np.argsort(unsorted_dists, axis=1)
    rows = np.dot(
        np.arange(idxs.shape[0]).reshape((idxs.shape[0], 1)),
        np.ones((1, idxs.shape[1]), dtype=int),
    )
    sorted_dists = unsorted_dists[rows, idxs]
    return idxs, unsorted_dists, sorted_dists
