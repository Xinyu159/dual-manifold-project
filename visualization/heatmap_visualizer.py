# visualization/heatmap_visualizer.py
"""
热力图可视化模块 - 增强版
生成分割结果的可视化，特别优化了与 GT 的轮廓对比，方便诊断分辨率问题。
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import cv2
import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union
import warnings

warnings.filterwarnings('ignore')


class HeatmapVisualizer:
    """
    热力图可视化器 - 生成高质量的分割可视化结果
    """

    def __init__(self,
                 cmap_name: str = 'jet',
                 alpha: float = 0.5,
                 save_dpi: int = 300,
                 font_size: int = 10,
                 figsize: Tuple[int, int] = (18, 10)):
        """
        初始化热力图可视化器
        """
        self.cmap_name = cmap_name
        self.alpha = alpha
        self.save_dpi = save_dpi
        self.font_size = font_size
        self.figsize = figsize

        # 设置matplotlib字体
        plt.rcParams['font.size'] = font_size
        plt.rcParams['font.family'] = 'DejaVu Sans'

        # 定义自定义颜色映射
        self._create_custom_colormaps()

    def _create_custom_colormaps(self):
        """创建自定义颜色映射"""
        # 异常检测专用颜色映射（红-黄-绿）
        anomaly_colors = [(0, 'green'), (0.5, 'yellow'), (1, 'red')]
        self.anomaly_cmap = LinearSegmentedColormap.from_list(
            'anomaly', anomaly_colors)

        # 二值掩码颜色映射（黑-白）
        binary_colors = [(0, 'black'), (1, 'white')]
        self.binary_cmap = LinearSegmentedColormap.from_list(
            'binary', binary_colors)

    def create_heatmap_overlay(self,
                               original_image: np.ndarray,
                               heatmap: np.ndarray,
                               threshold: float = 0.5,
                               normalize_heatmap: bool = True) -> np.ndarray:
        """创建热力图叠加图"""
        # 确保尺寸匹配
        if heatmap.shape[:2] != original_image.shape[:2]:
            heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)

        # 归一化热力图 (Min-Max)
        # 这对于可视化非常重要，即使分数很低也能看到分布
        if normalize_heatmap:
            min_val, max_val = heatmap.min(), heatmap.max()
            if max_val > min_val:
                heatmap = (heatmap - min_val) / (max_val - min_val + 1e-8)
            else:
                heatmap = np.zeros_like(heatmap)

        # 应用颜色映射
        if self.cmap_name == 'anomaly':
            heatmap_colored = self.anomaly_cmap(heatmap)[:, :, :3]
        else:
            heatmap_colored = plt.get_cmap(self.cmap_name)(heatmap)[:, :, :3]

        # 叠加
        overlay = original_image * (1 - self.alpha) + \
            heatmap_colored * self.alpha
        overlay = np.clip(overlay, 0, 1)

        return overlay

    def create_comparison_figure(self,
                                 original_image: Union[np.ndarray, torch.Tensor],
                                 ground_truth_mask: Optional[Union[np.ndarray, torch.Tensor]],
                                 predicted_heatmap: Union[np.ndarray, torch.Tensor],
                                 predicted_binary_mask: Optional[Union[np.ndarray,
                                                                       torch.Tensor]] = None,
                                 threshold: float = 0.5,
                                 title: str = "Anomaly Segmentation Analysis") -> plt.Figure:
        """
        创建对比诊断图 (2行3列)
        row 1: 原图 | GT Mask | 预测热力图(Jet)
        row 2: 热力图叠加 | 诊断视图(热力图+GT轮廓) | 二值化预测
        """
        # 1. 准备数据
        img_np = self._prepare_image(original_image, denormalize=True)
        heatmap_np = self._prepare_heatmap(predicted_heatmap)

        # 2. 处理 GT Mask
        if ground_truth_mask is not None:
            gt_np = self._prepare_binary_mask(ground_truth_mask)
            if gt_np.shape[:2] != img_np.shape[:2]:
                gt_np = cv2.resize(gt_np, (img_np.shape[1], img_np.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
        else:
            gt_np = np.zeros(img_np.shape[:2], dtype=np.float32)

        # 3. 处理二值化预测
        if predicted_binary_mask is None:
            # 如果没给二值掩码，我们在内部做一个简单的归一化后阈值分割
            norm_heatmap = (heatmap_np - heatmap_np.min()) / \
                (heatmap_np.max() - heatmap_np.min() + 1e-8)
            binary_np = (norm_heatmap > threshold).astype(np.float32)
        else:
            binary_np = self._prepare_binary_mask(predicted_binary_mask)

        # 4. 创建叠加图
        overlay_heatmap = self.create_heatmap_overlay(
            img_np, heatmap_np, normalize_heatmap=True)

        # 5. 创建诊断视图：热力图 + GT 轮廓 (关键！)
        # 这能让你清楚看到“光斑”是否包住了“细线”
        diagnostic_view = overlay_heatmap.copy()
        if gt_np.max() > 0:
            gt_uint8 = (gt_np * 255).astype(np.uint8)
            contours, _ = cv2.findContours(
                gt_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # 在图上画出 GT 的轮廓 (亮青色，宽度2)
            # 将浮点图转为 uint8 才能画 cv2
            diag_uint8 = (diagnostic_view * 255).astype(np.uint8)
            cv2.drawContours(diag_uint8, contours, -1, (0, 255, 255), 2)
            diagnostic_view = diag_uint8.astype(np.float32) / 255.0

        # === 绘图 ===
        fig, axes = plt.subplots(2, 3, figsize=self.figsize)
        axes = axes.flatten()

        # [0] 原图
        axes[0].imshow(img_np)
        axes[0].set_title('1. Original Image')
        axes[0].axis('off')

        # [1] Ground Truth
        axes[1].imshow(gt_np, cmap='gray')
        axes[1].set_title('2. Ground Truth (White=Anomaly)')
        axes[1].axis('off')

        # [2] 预测热力图 (Raw Heatmap)
        im2 = axes[2].imshow(heatmap_np, cmap=self.cmap_name)
        axes[2].set_title('3. Predicted Heatmap (Raw)')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # [3] 热力图叠加
        axes[3].imshow(overlay_heatmap)
        axes[3].set_title(f'4. Prediction Overlay')
        axes[3].axis('off')

        # [4] 诊断视图 (重点)
        axes[4].imshow(diagnostic_view)
        axes[4].set_title('5. Diagnostics (Red=Pred, Cyan=GT)')
        axes[4].axis('off')

        # [5] 最终二值化
        axes[5].imshow(binary_np, cmap='gray')
        axes[5].set_title(f'6. Binary Prediction (Th={threshold})')
        axes[5].axis('off')

        fig.suptitle(title, fontsize=16, y=0.98)
        plt.tight_layout()

        return fig

    def save_visualization(self, fig: plt.Figure, save_path: Union[str, Path], close_figure: bool = True):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.save_dpi,
                    bbox_inches='tight', pad_inches=0.1)
        if close_figure:
            plt.close(fig)
        print(f"✅ Visualization saved: {save_path}")

    def _prepare_image(self, image: Union[np.ndarray, torch.Tensor], denormalize: bool = True) -> np.ndarray:
        """准备图像数据 + CLIP 反归一化"""
        if isinstance(image, torch.Tensor):
            image = image.cpu().detach().numpy()

        image_np = np.asarray(image, dtype=np.float32)

        # [C, H, W] -> [H, W, C]
        if len(image_np.shape) == 3 and image_np.shape[0] in [1, 3]:
            image_np = np.transpose(image_np, (1, 2, 0))
        elif len(image_np.shape) == 2:
            image_np = np.expand_dims(image_np, axis=-1)

        # 单通道转三通道
        if image_np.shape[-1] == 1:
            image_np = np.repeat(image_np, 3, axis=-1)

        # CLIP 反归一化 (Mean/Std)
        # 只有当图片看起来像被归一化过(有负数或很小)时才执行
        if denormalize and (image_np.min() < 0 or image_np.max() < 2.0):
            mean = np.array([0.48145466, 0.4578275, 0.40821073])
            std = np.array([0.26862954, 0.26130258, 0.27577711])
            image_np = image_np * std + mean

        return np.clip(image_np, 0, 1)

    def _prepare_heatmap(self, heatmap: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        if isinstance(heatmap, torch.Tensor):
            heatmap = heatmap.cpu().detach().numpy()
        heatmap = np.asarray(heatmap, dtype=np.float32)
        if heatmap.ndim == 3:
            heatmap = heatmap.squeeze()
        return heatmap

    def _prepare_binary_mask(self, mask: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().detach().numpy()
        mask = np.asarray(mask, dtype=np.float32)
        if mask.ndim == 3:
            mask = mask.squeeze()
        return (mask > 0.5).astype(np.float32)

    def visualize_heatmap(self, pixel_scores, original_image=None, save_path=None):
        """兼容旧接口的简单可视化"""
        # 如果调用者用了旧接口，我们内部转调新接口生成更详细的图
        # 但要注意参数适配
        fig = self.create_comparison_figure(
            original_image=original_image if original_image is not None else np.zeros_like(
                pixel_scores),
            ground_truth_mask=None,
            predicted_heatmap=pixel_scores,
            title="Heatmap Visualization"
        )
        if save_path:
            self.save_visualization(fig, save_path)
        else:
            plt.show()
            plt.close(fig)
