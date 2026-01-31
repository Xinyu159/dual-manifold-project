# dataset/base_dataset.py
"""
基础数据集类 - 提供统一的接口用于分割任务
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union
import torch
from PIL import Image
import numpy as np


class BaseDataset(ABC):
    """基础数据集抽象类"""
    
    def __init__(self, source: str, class_name: str, split: str, 
                 transform=None, load_masks: bool = False):
        """
        初始化基础数据集
        
        Args:
            source: 数据根目录
            class_name: 类别名称
            split: 数据集分割 ('train' 或 'test')
            transform: 图像变换
            load_masks: 是否加载掩码（用于分割任务）
        """
        self.source = source
        self.class_name = class_name
        self.split = split
        self.transform = transform
        self.load_masks = load_masks
        
        # 数据列表
        self.samples: List[Dict] = []
        
        # 缓存
        self._image_cache = {}
        self._mask_cache = {}
    
    @abstractmethod
    def _load_data(self) -> List[Dict]:
        """加载数据列表 - 子类必须实现"""
        pass
    
    @abstractmethod
    def _load_mask(self, image_path: str) -> Optional[np.ndarray]:
        """加载掩码 - 子类必须实现"""
        pass
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """获取数据项"""
        sample = self.samples[idx]
        
        # 加载图像
        image_path = sample["image_path"]
        if image_path in self._image_cache:
            image = self._image_cache[image_path]
        else:
            try:
                image = Image.open(image_path).convert("RGB")
                self._image_cache[image_path] = image
            except Exception as e:
                print(f"❌ Error loading image {image_path}: {e}")
                # 创建空白图像作为占位符
                image = Image.new("RGB", (336, 336), color="white")
        
        # 应用变换
        if self.transform:
            image_tensor = self.transform(image)
        else:
            # 默认变换
            from torchvision import transforms
            image_tensor = transforms.Compose([
                transforms.Resize((336, 336)),
                transforms.ToTensor(),
            ])(image)
        
        # 准备返回数据
        item = {
            "image": image_tensor,
            "image_path": image_path,
            "label": sample["label"],
            "is_anomaly": sample["label"],
        }
        
        # 如果需要加载掩码
        if self.load_masks and self.split == "test":
            mask = self._load_mask(image_path)
            if mask is not None:
                # 转换为tensor
                mask_tensor = torch.from_numpy(mask).float()
                # 确保掩码与图像尺寸匹配
                if mask_tensor.shape[-2:] != image_tensor.shape[-2:]:
                    mask_tensor = torch.nn.functional.interpolate(
                        mask_tensor.unsqueeze(0), 
                        size=image_tensor.shape[-2:],
                        mode="nearest"
                    ).squeeze(0)
                item["mask"] = mask_tensor
            else:
                # 如果没有掩码，创建全零掩码
                item["mask"] = torch.zeros_like(image_tensor[:1])
        
        return item
    
    def get_all_masks(self) -> List[np.ndarray]:
        """获取所有掩码（用于评估）"""
        masks = []
        for sample in self.samples:
            mask = self._load_mask(sample["image_path"])
            if mask is not None:
                masks.append(mask)
        return masks


class DatasetSplit:
    """数据集分割枚举"""
    TRAIN = "train"
    TEST = "test"


class OMSDataMode:
    """OMS数据模式枚举"""
    TRAIN = "train"
    ZERO_SHOT = "zero_shot"