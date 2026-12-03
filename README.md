# 实验九 用 PyTorch 进行视频处理 —— 短视频版权检测

重庆财经学院　神经网络与深度学习B　实验九（综合型 / 必做，4 学时）
作者：贺云　学号：2024900331　指导教师：闫欢

## 一、实验目标

用 ResNet-18 提取关键帧的语义特征，在 L2 归一化后用余弦距离做两级检索，
判断短视频 query 是否截取自长视频 refer，并给出对齐的帧序号与毫秒区间。

处理链路共五步：

1. 关键帧抽取（FFmpeg 取 I 帧，OpenCV 兜底）
2. ResNet-18 特征提取（layer4 全局平均池化，512 维）
3. L2 归一化，余弦相似度退化为内积
4. 初筛：对每条 query 计算与全部 refer 的最近邻距离之和，选 Top-K 候选
5. 细筛：DAG 最长路径对齐（双维序号严格递增 + max_step 跨度约束），输出时间段

## 二、目录结构

```
.
├─ code/                  实验主程序
│  ├─ config.py           参数与路径配置
│  ├─ dataset.py          视频读取与帧封装
│  ├─ keyframe_extractor.py   关键帧抽取（ffmpeg I 帧 / OpenCV 兜底）
│  ├─ feature_extractor.py    ResNet-18 特征提取
│  ├─ similarity.py       余弦距离、初筛打分
│  ├─ frame_alignment.py  DAG 最长路径对齐
│  ├─ train.py            特征模型准备（ImageNet 预训练权重）
│  └─ main.py             主流程入口
├─ tools/                 数据构建与结果分析脚本
│  ├─ scene_gen.py        合成视频场景生成
│  ├─ build_dataset.py    生成 4 条 query + 4 条 refer 的 MP4 数据集
│  ├─ analyze.py          结果统计与绘图（输出 results.json）
│  └─ make_shots.py       将运行日志渲染为终端截图
├─ requirements.txt
└─ README.md
```

## 三、环境

Linux / Windows 均可，CPU 足够（本实验在 2 核 3 GB 的 Linux 上完成）：

```
pip install -r requirements.txt
```

实际验证版本：Python 3.12.11、torch 2.15.0+cpu、torchvision 0.29.2+cpu、
opencv-python 4.11.0、scipy 1.17.1、networkx 3.7、numpy 1.26.4、ffmpeg 4.4.2。

## 四、运行

```bash
# 1. 内置演示数据（无需数据集，用于和指导书结果对照）
cd code
python main.py --demo
# 期望：q1 -> r2 得分 2.991，query[500-3000ms]，refer[1000-3000ms]，q2/q3 未匹配

# 2. 自建数据集后跑完整流程
python ../tools/build_dataset.py --out ../data
python main.py --data-root ../data
# 结果写入 ../data/predictions.csv

# 3. 结果分析
python ../tools/analyze.py
```

## 五、主要结果

自建数据集：4 条 query（10~11 帧）、4 条 refer（30~33 帧），共 164 个关键帧。
默认参数 Top-K=3、min_sim=0.85、max_step=10。

| query | 命中 | 得分 | query 区间 | refer 区间 | 帧对 | 平均相似度 |
|---|---|---|---|---|---|---|
| q1 | r2 | 7.535 | 250–2000 ms | 1375–7375 ms | 8 | 0.9419 |
| q2 | r3 | 9.917 | 0–2250 ms | 2000–4250 ms | 10 | 0.9917 |
| q3 | r1 | 9.748 | 0–2250 ms | 2250–7000 ms | 10 | 0.9748 |
| q4（负样本） | r3（误判） | 7.098 | 0–2250 ms | 2250–7000 ms | 8 | 0.8873 |

初筛得分三条正样本 Top-1 全中；细筛耗时 0.007 s，瓶颈在抽帧 I/O（61.76 s）。

## 六、已知问题与改进

1. **mp4v 解码丢帧**：OpenCV 写出的 mp4v 视频在本环境解码不稳定（20 帧只读出 2~3 帧），
   改为 OpenCV 写中间文件 + ffmpeg libx264 重编码后恢复正常。
2. **tqdm 抢行丢日志**：进度条与 print 共用一行，管道过滤时会吞掉整条业务日志，
   改为结果以 CSV 结构化落盘。
3. **负样本假相似**：q4 平均相似度 0.8873 仍能拼出路径，说明逐帧阈值只控制单次匹配；
   把 min_sim 提到 0.90 或追加"路径平均相似度 ≥ 0.92"后置校验，可 3 正 0 误。
