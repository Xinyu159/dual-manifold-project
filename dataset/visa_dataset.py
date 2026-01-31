#!/usr/bin/env python3
# dataset/visa_dataset.py

import os
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from typing import Optional
from glob import glob

from .base_dataset import BaseDataset, DatasetSplit, OMSDataMode


class VisaDataset(BaseDataset):
    def __init__(self, source, classname, split=DatasetSplit.TRAIN,
                 transform=None, load_masks: bool = False,
                 oms_mode=OMSDataMode.TRAIN, **kwargs):
        super().__init__(source, classname, split, transform, load_masks)

        # 1. 加载元数据 (meta.json)
        # 这是 VisA 的官方标准，我们必须遵循它来划分 Train/Test
        meta_path = os.path.join(source, 'meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"❌ meta.json not found in {source}")

        with open(meta_path, 'r') as f:
            self.meta_info = json.load(f)

        # 2. 获取对应的列表
        split_name = 'train' if split == DatasetSplit.TRAIN else 'test'
        data_list = self.meta_info.get(split_name, {}).get(classname, [])

        # 3. 构建样本
        self.samples = []
        for item in data_list:
            img_path = os.path.join(self.source, item['img_path'])
            self.samples.append({
                "image_path": img_path,
                "label": int(item['anomaly']),
                "anomaly_type": item.get('type', 'unknown'),
                "meta_info": item
            })

        print(f"✅ VisaDataset [{split}] (标准模式) - 类别: {classname}")
        print(f"   📊 统计: 总计={len(self.samples)} (遵循 meta.json)")

    def _load_data(self) -> list:
        return self.samples

    def _load_mask(self, image_path: str) -> Optional[np.ndarray]:
        """加载Visa掩码 - 路径推断强力版"""
        if not self.load_masks or self.split != "test":
            return None

        # 1. 正常样本 (Normal) 直接返回全黑
        # 你的路径结构里，正常样本都在 /Normal/ 文件夹下
        if "/Normal/" in image_path or "\\Normal\\" in image_path:
            return np.zeros((1, 336, 336), dtype=np.float32)

        # 2. 异常样本路径推断
        # 目标: .../Data/Images/Anomaly/000.JPG -> .../Data/Masks/Anomaly/000.png
        try:
            path_obj = Path(image_path)
            parts = list(path_obj.parts)

            # 找到 'Images' 目录并在路径中将其替换为 'Masks'
            if "Images" in parts:
                idx = parts.index("Images")
                parts[idx] = "Masks"

                # 重组路径，并强制将后缀改为 .png (忽略原本是 .JPG 还是 .jpg)
                mask_path_obj = Path(*parts).with_suffix(".png")
                mask_path = str(mask_path_obj)

                if os.path.exists(mask_path):
                    mask_img = Image.open(mask_path).convert("L")
                    mask_np = np.array(mask_img).astype(np.float32)

                    # 数值修复: 0-1 转 0-255 计算逻辑
                    if mask_np.max() > 1.0:
                        mask_np = mask_np / 255.0

                    mask_np = np.expand_dims(mask_np, axis=0)
                    # 二值化
                    mask_np = (mask_np > 0.5).astype(np.float32)
                    return mask_np

        except Exception as e:
            print(f"⚠️ Mask inference error: {e}")

        # 3. 如果推断失败，尝试查 meta.json (备用)
        return self._load_mask_from_meta(image_path)

    def _load_mask_from_meta(self, image_path):
        """备用：从 meta.json 加载"""
        for sample in self.samples:
            if sample["image_path"] == image_path:
                meta_info = sample["meta_info"]
                mask_rel_path = meta_info.get('mask_path')

                if mask_rel_path and mask_rel_path != "null":
                    mask_path = os.path.join(self.source, mask_rel_path)
                    if os.path.exists(mask_path):
                        try:
                            mask_img = Image.open(mask_path).convert("L")
                            mask_np = np.array(mask_img).astype(np.float32)
                            if mask_np.max() > 1.0:
                                mask_np = mask_np / 255.0
                            mask_np = np.expand_dims(mask_np, axis=0)
                            mask_np = (mask_np > 0.5).astype(np.float32)
                            return mask_np
                        except:
                            pass
        return np.zeros((1, 336, 336), dtype=np.float32)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        return {
            "image": item["image"],
            "mask": item.get("mask", torch.zeros((1, 336, 336))),
            "is_anomaly": item["is_anomaly"],
            "label": item["is_anomaly"],
            "image_path": item["image_path"]
        }
