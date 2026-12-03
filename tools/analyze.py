# -*- coding: utf-8 -*-
"""实验九结果分析：初筛得分、相似度热力图、对齐路径、阈值敏感性。"""
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

CODE = str(Path(__file__).parent.parent / "code")
sys.path.insert(0, CODE)
import config
from keyframe_extractor import KeyFrameExtractor
from feature_extractor import Img2Vec
from similarity import l2_normalize, cal_dists
from train import train

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

WORK = Path(__file__).parent
OUT = WORK / "figs"
OUT.mkdir(exist_ok=True)
TRUTH = {"q1": "r2", "q2": "r3", "q3": "r1", "q4": None}


def load_features():
    cache = WORK / "features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["features"].item(), z["qtimes"].item(), z["rtimes"].item(), z["timing"].item()
    ex = KeyFrameExtractor(WORK / "frames")
    t0 = time.perf_counter()
    qf, qt = ex.extract_all(WORK / "data" / "query")
    rf, rt = ex.extract_all(WORK / "data" / "refer")
    kf_time = time.perf_counter() - t0
    enc = Img2Vec(batch_size=config.BATCH_SIZE)
    t1 = time.perf_counter()
    feats = {}
    for d in (qf, rf):
        for vid, paths in d.items():
            feats[vid] = l2_normalize(enc.get_vec(paths))
    feat_time = time.perf_counter() - t1
    n_frames = sum(v.shape[0] for v in feats.values())
    timing = {"keyframe_extract_s": round(kf_time, 2),
              "feature_extract_s": round(feat_time, 2),
              "n_frames": int(n_frames),
              "fps_per_s": round(n_frames / feat_time, 2)}
    np.savez(cache, features=np.array(feats, dtype=object),
             qtimes=np.array(qt, dtype=object), rtimes=np.array(rt, dtype=object),
             timing=np.array(timing, dtype=object))
    return feats, qt, rt, timing


def main():
    feats, qtimes, rtimes, timing = load_features()
    qs, rs = sorted(qtimes), sorted(rtimes)
    res = {"timing": timing, "counts": {}, "pre_scores": {}, "matches": {}, "truth": TRUTH}

    for vid in qs + rs:
        res["counts"][vid] = int(feats[vid].shape[0])
    print("帧数：", res["counts"])
    print("耗时：", timing)

    # 1) 初筛得分矩阵
    pre = np.zeros((len(qs), len(rs)))
    for i, q in enumerate(qs):
        for j, r in enumerate(rs):
            _, _, sd = cal_dists(feats[q], feats[r])
            pre[i, j] = float(np.sum(sd[:, 0]))
    res["pre_scores"] = {q: {r: round(float(pre[i, j]), 4) for j, r in enumerate(rs)}
                         for i, q in enumerate(qs)}
    print("初筛得分：", json.dumps(res["pre_scores"], ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=300)
    x = np.arange(len(qs))
    w = 0.8 / len(rs)
    for j, r in enumerate(rs):
        ax.bar(x + j * w - 0.4 + w / 2, pre[:, j], w * 0.92, label=r)
    ax.set_xticks(x, qs)
    ax.set_xlabel("短视频 query", labelpad=6)
    ax.set_ylabel("每帧最近邻余弦距离之和")
    ax.set_title("初筛得分对比（越小越相似）")
    ax.legend(fontsize=7.5, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), frameon=False, handlelength=1.2, columnspacing=1.2)
    ax.grid(axis="y", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "pre_screen.png")
    plt.close(fig)

    # 2) 默认参数下的匹配结果
    t0 = time.perf_counter()
    buf = io.StringIO()
    with redirect_stdout(buf):
        results = train(feats, qs, rs, qtimes, rtimes)
    res["match_time_s"] = round(time.perf_counter() - t0, 3)
    res["log"] = buf.getvalue().strip()
    res["matches"] = {}
    for q, (r, tq, tr, score, pairs) in results.items():
        res["matches"][q] = {
            "refer": r,
            "query_ms": list(tq) if tq else None,
            "refer_ms": list(tr) if tr else None,
            "score": round(float(score), 4),
            "pairs": [[int(a), int(b)] for a, b in pairs],
            "correct": r == TRUTH[q],
        }
    print(res["log"])

    # 2.1) 每条匹配的路径统计（帧对数、平均帧相似度）
    srcdist = {}
    for q, m in res["matches"].items():
        if m["refer"] and m["pairs"]:
            _, sd, _ = cal_dists(feats[q], feats[m["refer"]])
            sims = [1.0 - sd[a, b] for a, b in m["pairs"]]
            m["n_pairs"] = len(m["pairs"])
            m["mean_sim"] = round(float(np.mean(sims)), 4)
            m["min_sim_path"] = round(float(np.min(sims)), 4)
    # 2.2) 平均相似度后置校验：过滤“零散低相似度”误匹配
    post = []
    for thr in [0.85, 0.90, 0.92, 0.95, 0.97]:
        ok = fp = 0
        kept = {}
        for q, m in res["matches"].items():
            keep = bool(m["refer"]) and m["mean_sim"] >= thr and m["n_pairs"] >= 3
            if keep:
                kept[q] = m["refer"]
                if m["refer"] == TRUTH[q]:
                    ok += 1
                else:
                    fp += 1
            else:
                kept[q] = None
        post.append({"mean_thr": thr, "correct": ok, "false_positive": fp, "pred": kept})
    res["post_filter"] = post
    print("后置校验：", json.dumps(post, ensure_ascii=False))

    labels = list(res["matches"])
    mean_sims = [res["matches"][q].get("mean_sim", 0.0) for q in labels]
    colors = ["#2ca02c" if res["matches"][q]["correct"] else "#d62728" for q in labels]
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=300)
    ax.bar(labels, mean_sims, color=colors, width=0.55)
    for i, v in enumerate(mean_sims):
        ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)
    ax.axhline(0.92, color="#7f7f7f", ls="--", lw=1, label="平均相似度阈值 0.92")
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("对齐路径平均帧相似度")
    ax.set_title("各匹配结果的路径平均相似度（绿=正确，红=误匹配）")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "mean_sim.png")
    plt.close(fig)

    # 3) q1 vs r2 相似度热力图 + 对齐路径
    q, r = "q1", "r2"
    _, simd, _ = cal_dists(feats[r], feats[q])   # 行=refer, 列=query
    sim = 1.0 - simd
    pairs = res["matches"][q]["pairs"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    im = ax.imshow(sim, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    if pairs:
        ax.plot([a for a, b in pairs], [b for a, b in pairs], "o-",
                color="#d62728", ms=3.5, lw=1.2, label="对齐路径（DAG 最长路径）")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=1)
    ax.set_xlabel("query 帧序号")
    ax.set_ylabel("refer 帧序号")
    ax.set_title("q1 与 r2 的帧相似度矩阵及对齐路径")
    fig.colorbar(im, ax=ax, label="余弦相似度")
    fig.tight_layout()
    fig.savefig(OUT / "heatmap.png")
    plt.close(fig)

    # 4) 对齐路径折线
    fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=300)
    for qid, color in zip(["q1", "q2", "q3"], ["#1f77b4", "#2ca02c", "#ff7f0e"]):
        m = res["matches"][qid]
        if m["pairs"]:
            ax.plot([b for a, b in m["pairs"]], [a for a, b in m["pairs"]],
                    "o-", color=color, ms=3, label=f"{qid} → {m['refer']}")
    ax.set_xlabel("refer 帧序号")
    ax.set_ylabel("query 帧序号")
    ax.set_title("对齐路径：两维序号同步递增")
    ax.invert_yaxis()
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "path.png")
    plt.close(fig)

    # 5) min_sim 阈值敏感性
    sweep = []
    for ms in [0.80, 0.85, 0.90, 0.95, 0.97]:
        with redirect_stdout(io.StringIO()):
            r2 = train(feats, qs, rs, qtimes, rtimes, min_sim=ms)
        tp = sum(1 for k, v in r2.items() if v[0] == TRUTH[k])
        fp = sum(1 for k, v in r2.items() if v[0] is not None and v[0] != TRUTH[k])
        lens = [len(v[4]) for v in r2.values() if v[4]]
        sweep.append({"min_sim": ms, "correct": tp, "false_positive": fp,
                      "avg_frames": round(float(np.mean(lens)), 2) if lens else 0.0,
                      "pred": {k: v[0] for k, v in r2.items()}})
    res["sweep"] = sweep
    print("阈值扫描：", json.dumps(sweep, ensure_ascii=False))

    fig, ax1 = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    ax1.plot([s["min_sim"] for s in sweep], [s["correct"] for s in sweep], "o-",
             color="#1f77b4", label="正确匹配数（共 3 个正样本）")
    ax1.plot([s["min_sim"] for s in sweep], [s["false_positive"] for s in sweep], "s--",
             color="#d62728", label="误匹配数")
    ax1.set_xlabel("帧级最低相似度 min_sim")
    ax1.set_ylabel("视频数")
    ax1.grid(ls="--", alpha=0.4)
    ax1.legend(fontsize=8, loc="center left")
    ax1.set_title("min_sim 对匹配精度的影响")
    fig.tight_layout()
    fig.savefig(OUT / "sweep.png")
    plt.close(fig)

    # 6) 关键帧与侵权视频帧对比（按对齐帧对取样）
    qf = sorted((WORK / "frames" / "q1").glob("*.jpg"))
    rf = sorted((WORK / "frames" / "r2").glob("*.jpg"))
    pick = [pairs[i] for i in (0, 2, 4, 6) if i < len(pairs)] if pairs else [(0, 0)]
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.3), dpi=300)
    for k in range(4):
        for row in (0, 1):
            axes[row, k].axis("off")
    for k, (qa, ra) in enumerate(pick[:4]):
        axes[0, k].imshow(cv2.cvtColor(cv2.imread(str(qf[qa])), cv2.COLOR_BGR2RGB))
        axes[0, k].set_title(f"q1 第 {qa} 帧（裁剪+噪声）", fontsize=7.5)
        axes[1, k].imshow(cv2.cvtColor(cv2.imread(str(rf[ra])), cv2.COLOR_BGR2RGB))
        axes[1, k].set_title(f"r2 第 {ra} 帧（对齐帧）", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "frames_compare.png")
    plt.close(fig)

    # 7) 归一化前后向量范数与相似度
    raw_feat = None
    res["note"] = {"pair_sim_top": round(float(max((1.0 - simd).ravel())), 4)}
    (WORK / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("==> 结果写入 results.json，图表写入 figs/")


if __name__ == "__main__":
    main()
