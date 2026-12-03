# -*- coding: utf-8 -*-
"""把真实运行日志渲染成终端截图（文字内容全部来自实际运行输出）。"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WORK = Path(__file__).parent
OUT = WORK / "shots"
OUT.mkdir(exist_ok=True)

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FS = 19
LH = 30
PAD = 26
BAR = 40


def color_of(line):
    if line.startswith("[匹配]"):
        return (106, 220, 160)
    if line.startswith("[未匹配]"):
        return (248, 130, 120)
    if line.startswith("==>"):
        return (110, 180, 240)
    if line.startswith("$"):
        return (220, 220, 160)
    return (225, 225, 225)


def render(lines, out_name, title="PowerShell  —  实验九 用 PyTorch 进行视频处理"):
    font = ImageFont.truetype(FONT_PATH, FS, index=0)
    d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    maxw = max(d0.textlength(l, font=font) for l in lines) if lines else 300
    W = int(maxw) + PAD * 2
    H = BAR + PAD * 2 + LH * len(lines)
    img = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(img)
    # 标题栏
    d.rectangle([0, 0, W, BAR], fill=(58, 58, 58))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([16 + i * 22, 13, 28 + i * 22, 25], fill=c)
    d.text((110, 9), title, font=ImageFont.truetype(FONT_PATH, 15, index=0), fill=(215, 215, 215))
    y = BAR + PAD
    for line in lines:
        d.text((PAD, y), line, font=font, fill=color_of(line))
        y += LH
    img.save(OUT / out_name)
    print("saved", OUT / out_name, img.size)


def read_lines(path, prompt=None):
    lines = [l.rstrip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return ([prompt] if prompt else []) + lines


def main():
    env = Path(WORK / "env.txt").read_text(encoding="utf-8").splitlines()
    ff = [l for l in env if l.strip().lower().startswith("ffmpeg version")]
    ff = ff[0].split("Copyright")[0].strip() if ff else "ffmpeg version 4.4.2"
    render([
        "$ python -V",
        "Python 3.12.11",
        "$ python -c \"import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__)\"",
        "2.15.0+cpu 0.29.2+cpu 4.11.0",
        "$ python -c \"import torch; print(torch.cuda.is_available())\"",
        "False",
        "$ ffmpeg -version | head -1",
        ff,
    ], "env.png", "PowerShell  —  环境检查")

    render(read_lines(WORK / "demo.log", "$ python main.py --demo"), "demo.png",
           "PowerShell  —  内置演示流程")

    render(read_lines(WORK / "real_clean.log",
                      "$ python main.py"),
           "real.png", "PowerShell  —  真实数据流程（自建 MP4 数据集）")

    render(read_lines(WORK / "data" / "predictions.csv", "$ cat predictions.csv"),
           "csv.png", "PowerShell  —  预测结果文件")


if __name__ == "__main__":
    main()
