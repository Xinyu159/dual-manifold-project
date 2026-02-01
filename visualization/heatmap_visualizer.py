import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from pathlib import Path


class HeatmapVisualizer:
    def __init__(self, save_dpi=150):
        self.save_dpi = save_dpi

    def _prepare_image(self, image):
        if isinstance(image, torch.Tensor):
            image = image.cpu().detach().numpy().transpose(1, 2, 0)
        # CLIP 反归一化
        if image.min() < 0:
            mean = np.array([0.48145466, 0.4578275, 0.40821073])
            std = np.array([0.26862954, 0.26130258, 0.27577711])
            image = image * std + mean
        return np.clip(image, 0, 1)

    def create_paper_comparison(self, images, gts, preds, save_path):
        """
        生成 Image | GT | Ours 三列对比
        背景变暗 (0.3系数)，异常区域纯红高亮
        """
        num = len(images)
        fig, axes = plt.subplots(num, 3, figsize=(9, 3 * num))
        if num == 1:
            axes = axes.reshape(1, 3)

        for i in range(num):
            img = self._prepare_image(images[i])
            gt = gts[i].squeeze() > 0.5
            # 预测分数归一化后二值化
            p = preds[i].squeeze()
            p_norm = (p - p.min()) / (p.max() - p.min() + 1e-8)
            pred_mask = p_norm > 0.5

            # 第一列：原图
            axes[i, 0].imshow(img)
            # 第二列：GT 红色叠加 (背景变暗)
            gt_overlay = img * 0.3
            gt_overlay[gt] = [1, 0, 0]  # 红色
            axes[i, 1].imshow(gt_overlay)
            # 第三列：预测 红色叠加 (背景变暗)
            pred_overlay = img * 0.3
            pred_overlay[pred_mask] = [1, 0, 0]  # 红色
            axes[i, 2].imshow(pred_overlay)

            for j in range(3):
                axes[i, j].axis('off')

        plt.subplots_adjust(wspace=0.05, hspace=0.05)
        plt.savefig(save_path, dpi=self.save_dpi, bbox_inches='tight')
        plt.close()
        print(f"✅ Paper-style visualization saved: {save_path}")
