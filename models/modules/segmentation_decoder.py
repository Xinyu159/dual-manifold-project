"""
分割解码器模块 - 边缘引导增强版 (Edge-Guided)
修正：解决多尺度推理时的维度不匹配问题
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

        # 1. 高斯平滑 (Sigma=1 保留细节)
        self.sigma = 1
        if self.sigma > 0:
            kernel_size = 2 * int(4.0 * self.sigma + 0.5) + 1
            self.smoothing = nn.Conv2d(
                1, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
            self.smoothing.weight.data = self._get_gaussian_kernel(
                kernel_size, self.sigma)
            self.smoothing.weight.requires_grad = False
        else:
            self.smoothing = None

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

    def _get_gaussian_kernel(self, kernel_size, sigma):
        coords = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
        grid = coords.reshape(-1, 1) ** 2 + coords.reshape(1, -1) ** 2
        kernel = torch.exp(-grid / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, kernel_size, kernel_size)

    def extract_edges(self, images):
        """从原图中提取边缘强度"""
        if images.shape[1] == 3:
            gray = images.mean(dim=1, keepdim=True)
        else:
            gray = images

        grad_x = self.sobel_x(gray)
        grad_y = self.sobel_y(gray)
        magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        magnitude = torch.sigmoid(magnitude * 4.0)
        return magnitude

    def forward(self, patch_scores, original_images=None):
        """
        Args:
            patch_scores: [B, H_patch, W_patch]
            original_images: [B, 3, H, W] (尺寸可能随 scale 变化)
        """
        # 1. 维度调整
        if len(patch_scores.shape) == 2:
            h = w = int(patch_scores.shape[1] ** 0.5)
            patch_scores = patch_scores.view(patch_scores.shape[0], h, w)
        x = patch_scores.unsqueeze(1)

        # 2. 上采样插值 (固定到 image_size, 如 336)
        x = F.interpolate(x, size=(self.image_size, self.image_size),
                          mode='bilinear', align_corners=False)

        # 3. 高斯平滑
        if self.smoothing is not None:
            x = self.smoothing(x)

        # 4. 边缘引导细化
        if original_images is not None:
            if original_images.device != x.device:
                original_images = original_images.to(x.device)

            edges = self.extract_edges(original_images)

            # === [关键修复] ===
            # 如果原图是大尺度的(如504)，edges也是504
            # 必须将其下采样回 x 的尺寸(336)，才能相乘
            if edges.shape[-2:] != x.shape[-2:]:
                edges = F.interpolate(edges, size=x.shape[-2:],
                                      mode='bilinear', align_corners=False)

            x = x * (0.7 + 0.3 * edges)

        return x

    # visualize_heatmap 保持不变，为了节省篇幅这里省略，保留原文件中的即可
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
