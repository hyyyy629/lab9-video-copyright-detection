# -*- coding: utf-8 -*-
"""生成实验用的程序化“场景帧”，用于构造自建 MP4 视频数据。"""
import numpy as np
import cv2


def make_scene(base, accent, n, size=(360, 640)):
    """按场景配色生成 n 帧画面：渐变背景 + 移动几何体 + 纹理噪声。"""
    W, H = size
    frames = []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / W, yy / H
    rng = np.random.default_rng(sum(int(c) for c in base) % 10000)
    tex = rng.normal(0, 6, (H, W, 1))
    for i in range(n):
        g = (xn * 0.7 + yn * 0.3)[:, :, None]
        grad = np.array(base, np.float32)[None, None, :] * (0.55 + 0.45 * g)
        img = grad + tex
        cx = int((0.15 + 0.7 * (i / max(n - 1, 1))) * W)
        cy = int((0.35 + 0.25 * np.sin(i / 3.0)) * H)
        cv2.circle(img, (cx, cy), 55, tuple(int(c) for c in accent), -1)
        cv2.rectangle(img, (int(0.06 * W), int(0.72 * H)),
                      (int(0.06 * W) + 120, int(0.72 * H) + 60),
                      tuple(int(c) for c in accent[::-1]), -1)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return frames


SCENES = {
    "A": ((205, 90, 55), (60, 110, 210)),
    "B": ((70, 165, 120), (240, 240, 230)),
    "C": ((140, 80, 165), (245, 215, 90)),
    "D": ((95, 105, 125), (225, 135, 70)),
}
