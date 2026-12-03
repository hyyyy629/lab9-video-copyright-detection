# -*- coding: utf-8 -*-
"""14.3.1 ResNet-18 提取关键帧特征（Img2Vec）。"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

import config
from dataset import MyDataset


class Img2Vec:
    """图片 -> 512 维特征向量。"""

    def __init__(self, model_name="resnet18", batch_size=config.BATCH_SIZE):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        weights = models.ResNet18_Weights.DEFAULT if model_name == "resnet18" else None
        self.model = models.resnet18(weights=weights)
        self.extraction_layer = self.model.layer4
        self.model.to(self.device)
        self.model.eval()

        self.transformer = transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])

    def get_vec(self, img_paths):
        if isinstance(img_paths, (str, bytes)):
            img_paths = [img_paths]
        img_paths = list(img_paths)
        if len(img_paths) == 0:
            return np.zeros((0, config.FEATURE_DIM), dtype=np.float32)

        data_loader = DataLoader(
            MyDataset(img_paths, transform=self.transformer),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

        embeddings = []

        def _append_data(module, inp, output):
            embeddings.append(output.detach().cpu().numpy())

        handle = self.extraction_layer.register_forward_hook(_append_data)
        with torch.no_grad():
            for batch_x, _ in tqdm(data_loader, desc="提取帧特征", leave=False):
                batch_x = batch_x.to(self.device)
                self.model(batch_x)
        handle.remove()

        if not embeddings:
            return np.zeros((len(img_paths), config.FEATURE_DIM), dtype=np.float32)

        features = np.concatenate(embeddings, axis=0)
        # layer4 输出 (N, 512, H, W)，全局平均池化后为 (N, 512)
        features = features.mean(axis=(2, 3))
        return features.astype(np.float32)
