# -*- coding: utf-8 -*-
"""14.3.4 帧级相似度匹配：基于有向无环图最长路径的帧对齐。"""
import networkx as nx

from similarity import cal_dists


def get_frame_alignment(query_features, refer_features,
                        top_K=5, min_sim=0.80, max_step=10):
    """计算两段视频关键帧之间的最优对齐路径。"""
    node_pair2id, node_id2pair = {}, {}
    node_id2pair[0] = (-1, -1)          # 虚拟源点
    node_pair2id[(-1, -1)] = 0
    node_num = 1

    DG = nx.DiGraph()
    DG.add_node(0)

    idxs, unsorted_dists, sorted_dists = cal_dists(query_features, refer_features)
    nq, nr = query_features.shape[0], refer_features.shape[0]

    # 1) 为相似度达标的帧对建立节点
    for qf_idx in range(nq):
        for i in range(top_K):
            rf_idx = int(idxs[qf_idx][i])
            sim = 1.0 - sorted_dists[qf_idx][i]
            if sim < min_sim:
                break
            node_id2pair[node_num] = (qf_idx, rf_idx)
            node_pair2id[(qf_idx, rf_idx)] = node_num
            DG.add_node(node_num)
            node_num += 1

    # 2) 虚拟汇点
    sink_pair = (nq, nr)
    node_id2pair[node_num] = sink_pair
    node_pair2id[sink_pair] = node_num
    DG.add_node(node_num)
    sink_id = node_num
    node_num += 1

    # 3) 节点间连边：两维序号均递增，且跨度不超过 max_step
    for i in range(0, node_num - 1):
        for j in range(i + 1, node_num - 1):
            pair_i, pair_j = node_id2pair[i], node_id2pair[j]
            if (pair_j[0] > pair_i[0] and pair_j[1] > pair_i[1]
                    and pair_j[0] - pair_i[0] <= max_step
                    and pair_j[1] - pair_i[1] <= max_step):
                qf_idx, rf_idx = pair_j
                DG.add_edge(i, j, weight=1.0 - unsorted_dists[qf_idx][rf_idx])

    # 4) 内部节点 -> 汇点
    for i in range(0, node_num - 1):
        if (sink_pair[0] > node_id2pair[i][0] and sink_pair[1] > node_id2pair[i][1]
                and sink_pair[0] - node_id2pair[i][0] <= max_step
                and sink_pair[1] - node_id2pair[i][1] <= max_step):
            DG.add_edge(i, sink_id, weight=0.0)

    # 5) DAG 最长路径
    longest_path = nx.dag_longest_path(DG)
    if 0 in longest_path:
        longest_path.remove(0)
    if sink_id in longest_path:
        longest_path.remove(sink_id)

    path_query = [node_id2pair[node_id][0] for node_id in longest_path]
    path_refer = [node_id2pair[node_id][1] for node_id in longest_path]

    score = 0.0
    for qf_idx, rf_idx in zip(path_query, path_refer):
        score += 1.0 - unsorted_dists[qf_idx][rf_idx]
    return path_query, path_refer, float(score)
