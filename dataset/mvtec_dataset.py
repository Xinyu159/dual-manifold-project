# dataset/mvtec_dataset.py
#!/usr/bin/env python3
# dataset/mvtec_dataset.py

import os
from pathlib import Path
from PIL import Image
import torch
import numpy as np
from torchvision import transforms
from typing import Optional

from .base_dataset import BaseDataset, DatasetSplit, OMSDataMode


class MVTecDataset(BaseDataset):
    def __init__(self, source: str, classname: str,
                 transform=None,
                 split=DatasetSplit.TRAIN,
                 load_masks: bool = False,
                 **kwargs):
        """
        MVTec数据集 - 支持分割任务
        
        Args:
            source: 数据根目录
            classname: 类别名称
            transform: 图像变换
            split: 数据集分割
            load_masks: 是否加载掩码（用于分割任务）
        """
        super().__init__(source, classname, split, transform, load_masks)
        
        # 加载数据
        self.samples = self._load_data()
        
        print(f"✅ MVTecDataset [{split}] - 类别: {classname}, 样本数: {len(self.samples)}")
        if self.samples:
            print(f"   示例: {self.samples[0]['image_path']}")
    
    def _load_data(self) -> list:
        """加载MVTec数据列表"""
        data = []
        base = Path(self.source) / self.class_name / self.split
        
        if not base.exists():
            print(f"⚠️ 目录不存在: {base}")
            return data
        
        # 遍历所有子目录
        for anomaly in sorted(os.listdir(base)):
            anomaly_dir = base / anomaly
            if not anomaly_dir.is_dir():
                continue
            
            for f in sorted(os.listdir(anomaly_dir)):
                if f.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = str(anomaly_dir / f)
                    is_anomaly = 1 if anomaly != "good" else 0
                    
                    data.append({
                        "image_path": img_path,
                        "label": is_anomaly,
                        "anomaly_type": anomaly,
                    })
        
        return data
    
    def _load_mask(self, image_path: str) -> Optional[np.ndarray]:
        """加载MVTec掩码"""
        if not self.load_masks or self.split != "test":
            return None
        
        # 解析路径以找到掩码
        path_parts = Path(image_path).parts
        anomaly_type = path_parts[-2]  # 异常类型目录
        
        # 如果是正常图像，没有掩码
        if anomaly_type == "good":
            return np.zeros((1, 336, 336), dtype=np.float32)
        
        # 构建掩码路径
        mask_filename = Path(image_path).stem
        mask_filename = f"{mask_filename}_mask.png"
        
        # 尝试不同的掩码路径模式
        possible_paths = [
            Path(self.source) / self.class_name / "ground_truth" / anomaly_type / mask_filename,
            Path(self.source) / self.class_name / "ground_truth" / anomaly_type / Path(image_path).name,
            Path(image_path).parent.parent.parent / "ground_truth" / anomaly_type / mask_filename,
            Path(image_path).parent.parent.parent / "ground_truth" / anomaly_type / Path(image_path).name,
        ]
        
        for mask_path in possible_paths:
            if mask_path.exists():
                try:
                    mask_img = Image.open(str(mask_path)).convert("L")
                    # 转换为numpy数组并归一化
                    mask_np = np.array(mask_img).astype(np.float32) / 255.0
                    # 添加通道维度
                    mask_np = np.expand_dims(mask_np, axis=0)
                    return mask_np
                except Exception as e:
                    print(f"⚠️ 加载掩码失败 {mask_path}: {e}")
        
        # 如果没有找到掩码，返回全零
        print(f"⚠️ 未找到掩码: {image_path}")
        return np.zeros((1, 336, 336), dtype=np.float32)
    
    def __getitem__(self, idx):
        """重写以保持向后兼容性"""
        item = super().__getitem__(idx)
        
        # 保持原始返回格式的兼容性
        if "mask" in item:
            return {
                "image": item["image"],
                "mask": item["mask"],
                "is_anomaly": item["is_anomaly"],
                "image_path": item["image_path"]
            }
        else:
            return {
                "image": item["image"],
                "is_anomaly": item["is_anomaly"],
                "image_path": item["image_path"]
            }


class MVTecADDataset(MVTecDataset):
    """兼容旧版本的MVTecADDataset"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def __getitem__(self, idx):
        """保持evaluate_online.py的接口兼容性"""
        d = super().__getitem__(idx)
        # 返回元组格式 (image, mask, label)
        return d["image"], d.get("mask", torch.zeros((1, 336, 336))), d["is_anomaly"]