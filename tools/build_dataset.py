# -*- coding: utf-8 -*-
"""构造自建 MP4 数据集：refer 为版权长视频，query 为经过侵权变换的短视频片段。"""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from scene_gen import make_scene, SCENES

ROOT = Path(__file__).parent / "data"
FPS = 8


def apply_transforms(frame, mode, rng):
    """模拟常见侵权变换：裁剪、gamma、亮度、噪声、镜像。"""
    h, w = frame.shape[:2]
    if mode == "crop":
        cut_w, cut_h = int(w * 0.12), int(h * 0.12)
        frame = frame[cut_h:h - cut_h, cut_w:w - cut_w]
        frame = cv2.resize(frame, (w, h))
        frame = np.clip(frame.astype(np.float32) * 1.05 + 12, 0, 255)
    elif mode == "gamma":
        frame = np.clip(255.0 * (frame.astype(np.float32) / 255.0) ** 0.85, 0, 255)
    elif mode == "mirror":
        frame = cv2.flip(frame, 1)
        frame = np.clip(255.0 * (frame.astype(np.float32) / 255.0) ** 1.1, 0, 255)
    noise = rng.normal(0, 5, frame.shape)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def write_video(path, frames):
    """先用 OpenCV 写出中间文件，再用 FFmpeg 编码为 H.264（GOP=2，便于 I 帧抽取）。"""
    tmp = str(path) + ".tmp.mp4"
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp,
         "-c:v", "libx264", "-g", "2", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    Path(tmp).unlink(missing_ok=True)


def build(n_refer=60, n_query=20):
    if ROOT.exists():
        shutil.rmtree(ROOT)
    (ROOT / "query").mkdir(parents=True)
    (ROOT / "refer").mkdir(parents=True)

    refer_scene = {"r1": "B", "r2": "A", "r3": "C", "r4": "D"}
    refer_frames = {}
    for vid, key in refer_scene.items():
        frames = make_scene(*SCENES[key], n=n_refer)
        if vid == "r2":  # 长视频开头插入 5 帧片头模板
            title = np.zeros_like(frames[0])
            title[:] = (35, 35, 35)
            cv2.putText(title, "COPYRIGHT VIDEO", (40, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 3)
            frames = [title.copy() for _ in range(5)] + frames
        refer_frames[vid] = frames
        write_video(ROOT / "refer" / f"{vid}.mp4", frames)

    plan = {"q1": ("r2", 24, "crop"), "q2": ("r3", 16, "gamma"), "q3": ("r1", 30, "mirror")}
    rng = np.random.default_rng(2024)
    for qid, (rid, start, mode) in plan.items():
        seg = refer_frames[rid][start:start + n_query]
        out = [apply_transforms(f, mode, rng) for f in seg]
        write_video(ROOT / "query" / f"{qid}.mp4", out)

    # 负样本：画面内容不在任何版权长视频中
    e_frames = make_scene((60, 60, 60), (250, 250, 250), n=n_query)
    for i in range(n_query):
        e_frames[i] = np.clip(e_frames[i].astype(np.float32)
                              + rng.normal(0, 12, e_frames[i].shape), 0, 255).astype(np.uint8)
    write_video(ROOT / "query" / "q4.mp4", e_frames)

    print("==> 自建数据集完成：", ROOT)
    for p in sorted((ROOT / "query").glob("*.mp4")) + sorted((ROOT / "refer").glob("*.mp4")):
        cap = cv2.VideoCapture(str(p))
        print(f"   {p.parent.name}/{p.name}: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} 帧, "
              f"{cap.get(cv2.CAP_PROP_FPS):.0f} fps, "
              f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}")
        cap.release()


if __name__ == "__main__":
    build()
