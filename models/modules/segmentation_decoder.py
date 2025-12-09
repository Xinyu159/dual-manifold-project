"""
分割解码器模块 - 锐化增强版 (Sharpening & Edge-Guided)
针对 VisA Candle 等细微划痕优化：
1. 移除高斯平滑 (Sigma=0)，保持像素级锐度。
2. 引入非线性锐化 (Power Scaling)，压制背景噪声。
3. 增强边缘引导权重，强制高亮划痕区域。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SegmentationDecoder(nn.Module):
    def __init__(self, patch_size=14, image_size=336, device="cuda"):
        super().__init__()
        self.image_size = image_size
        self.device = device

        # 1. 移除高斯平滑
        # 对于追求高 AP 的细微划痕，任何平滑都是一种破坏
        self.sigma = 0
        self.smoothing = None  # 彻底关闭平滑

        # 2. Sobel 边缘提取算子
        self.sobel_x = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sobel_y = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)

        sobel_kernel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_kernel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.sobel_x.weight.data = sobel_kernel_x
        self.sobel_y.weight.data = sobel_kernel_y
        self.sobel_x.requires_grad = False
        self.sobel_y.requires_grad = False

        self.to(device)

    def extract_edges(self, images):
        """从原图中提取边缘强度"""
        if images.shape[1] == 3:
            gray = images.mean(dim=1, keepdim=True)
        else:
            gray = images

        grad_x = self.sobel_x(gray)
        grad_y = self.sobel_y(gray)
        magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)

        # 增强边缘对比度
        # 使用 sigmoid 将弱边缘也拉起来
        magnitude = torch.sigmoid(magnitude * 10.0)
        return magnitude

    def forward(self, patch_scores, original_images=None):
        """
        Args:
            patch_scores: [B, H_patch, W_patch]
            original_images: [B, 3, H, W]
        """
        # 1. 维度调整
        if len(patch_scores.shape) == 2:
            h = w = int(patch_scores.shape[1] ** 0.5)
            patch_scores = patch_scores.view(patch_scores.shape[0], h, w)
        x = patch_scores.unsqueeze(1)

        # 2. 上采样 (双线性插值)
        # 注意：这里我们不平滑，保持插值后的原始状态
        x = F.interpolate(x, size=(self.image_size, self.image_size),
                          mode='bilinear', align_corners=False)

        # 3. 边缘引导细化 (Edge-Guided Refinement) - 强力版
        if original_images is not None:
            if original_images.device != x.device:
                original_images = original_images.to(x.device)

            edges = self.extract_edges(original_images)

            # 处理多尺度导致的尺寸不匹配
            if edges.shape[-2:] != x.shape[-2:]:
                edges = F.interpolate(edges, size=x.shape[-2:],
                                      mode='bilinear', align_corners=False)

            # === [核心修改] 强力边缘融合 ===
            # 逻辑：
            # 1. (1 + 3 * edges): 边缘处的权重是背景的 4 倍！这会极大地拉高划痕处的分数。
            # 2. x ** 2: 非线性锐化。假设 x 在 0-1 之间，
            #    0.8^2 = 0.64 (保留), 0.2^2 = 0.04 (抑制)。
            #    这能有效去除背景里那些淡淡的噪声光斑。

            # 先归一化到 0-1 以便进行幂运算
            min_v = x.min()
            max_v = x.max()
            if max_v > min_v:
                x_norm = (x - min_v) / (max_v - min_v + 1e-8)
            else:
                x_norm = x

            # 非线性锐化 + 边缘加权
            x = (x_norm ** 2) * (0.5 + 3.0 * edges)

        return x

    # 保持原有的 visualize_heatmap 以兼容旧代码
    def visualize_heatmap(self, pixel_scores, original_image=None, save_path=None):
        import matplotlib.pyplot as plt
        import cv2
        if isinstance(pixel_scores, torch.Tensor):
            pixel_scores = pixel_scores.squeeze().cpu().numpy()
        min_v, max_v = pixel_scores.min(), pixel_scores.max()
        if max_v > min_v:
            pixel_scores = (pixel_scores - min_v) / (max_v - min_v)
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(pixel_scores, cmap='jet')
        plt.colorbar()
        if original_image is not None:
            plt.subplot(1, 2, 2)
            if isinstance(original_image, torch.Tensor):
                original_image = original_image.squeeze().permute(1, 2, 0).cpu().numpy()
                mean = np.array([0.48145466, 0.4578275, 0.40821073])
                std = np.array([0.26862954, 0.26130258, 0.27577711])
                original_image = (original_image * std + mean).clip(0, 1)
            heatmap_colored = cv2.applyColorMap(
                (pixel_scores * 255).astype(np.uint8), cv2.COLORMAP_JET)
            original_image_u8 = (original_image * 255).astype(np.uint8)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(
                original_image_u8, 0.6, heatmap_colored, 0.4, 0)
            plt.imshow(overlay)
        if save_path:
            plt.savefig(save_path)
        plt.close()
