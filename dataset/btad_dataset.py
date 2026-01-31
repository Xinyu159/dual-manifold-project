# dataset/btad_dataset.py
#!/usr/bin/env python3
# dataset/btad_dataset.py

import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from typing import Optional

from .base_dataset import BaseDataset, DatasetSplit


class BTADDataset(BaseDataset):
    def __init__(self, root_dir, class_name, split=DatasetSplit.TRAIN,
                 transform=None, load_masks: bool = False, **kwargs):
        """
        BTAD数据集 - 支持分割任务

        Args:
            root_dir: 数据根目录
            class_name: 类别名称
            split: 数据集分割
            transform: 图像变换
            load_masks: 是否加载掩码
        """
        super().__init__(root_dir, class_name, split, transform, load_masks)

        # 加载数据
        self.samples = self._load_data()

        print(
            f"✅ BTADDataset [{split}] - 类别: {class_name}, 样本数: {len(self.samples)}")
        if self.samples:
            sample = self.samples[0]
            print(f"   示例: {os.path.basename(sample['image_path'])}")

    def _load_data(self) -> list:
        """加载BTAD数据列表"""
        data = []
        class_dir = os.path.join(self.source, self.class_name)
        split_dir = os.path.join(class_dir, self.split)

        if not os.path.exists(split_dir):
            print(f"⚠️ 目录不存在: {split_dir}")
            return data

        # 获取所有子类型
        anomaly_types = [d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d))]

        for anomaly in anomaly_types:
            anomaly_path = os.path.join(split_dir, anomaly)
            image_files = [f for f in os.listdir(anomaly_path)
                           if f.endswith(('.bmp', '.png', '.jpg', '.jpeg'))]

            for img_file in image_files:
                img_path = os.path.join(anomaly_path, img_file)
                is_anomaly = 1 if anomaly != "ok" else 0

                data.append({
                    "image_path": img_path,
                    "label": is_anomaly,
                    "anomaly_type": anomaly,
                    "base_name": Path(img_file).stem
                })

        return data

    def _load_mask(self, image_path: str) -> Optional[np.ndarray]:
        """加载BTAD掩码"""
        if not self.load_masks or self.split != "test":
            return None

        # 查找对应的样本信息
        sample_info = None
        for sample in self.samples:
            if sample["image_path"] == image_path:
                sample_info = sample
                break

        if not sample_info:
            return np.zeros((1, 336, 336), dtype=np.float32)

        anomaly_type = sample_info["anomaly_type"]
        base_name = sample_info["base_name"]

        # 如果是正常图像，没有掩码
        if anomaly_type == "ok":
            return np.zeros((1, 336, 336), dtype=np.float32)

        # 构建掩码路径
        mask_dir = os.path.join(
            self.source, self.class_name, "ground_truth", anomaly_type)
        if not os.path.exists(mask_dir):
            print(f"⚠️ 掩码目录不存在: {mask_dir}")
            return np.zeros((1, 336, 336), dtype=np.float32)

        # 尝试不同格式的掩码文件
        mask_candidates = [
            f"{base_name}.png",
            f"{base_name}.bmp",
            f"{base_name}_mask.png",
            f"{base_name}_mask.bmp"
        ]

        for mask_file in mask_candidates:
            mask_path = os.path.join(mask_dir, mask_file)
            if os.path.exists(mask_path):
                try:
                    mask_img = Image.open(mask_path).convert("L")
                    mask_np = np.array(mask_img).astype(np.float32) / 255.0
                    mask_np = np.expand_dims(mask_np, axis=0)
                    return mask_np
                except Exception as e:
                    print(f"⚠️ 加载掩码失败 {mask_path}: {e}")

        # 如果没有找到掩码，返回全零
        return np.zeros((1, 336, 336), dtype=np.float32)

    def __getitem__(self, idx):
        """重写以保持向后兼容性"""
        item = super().__getitem__(idx)

        # 查找对应的样本信息以获取异常类型
        sample_info = self.samples[idx]

        return {
            "image": item["image"],
            "is_anomaly": item["is_anomaly"],
            "label": item["is_anomaly"],
            "image_path": item["image_path"],
            "anomaly_type": sample_info["anomaly_type"]
        }
