# metrics/pro_metric.py
"""
PRO (Per-Region Overlap) 指标计算 - 标准 PRO-AUC 实现
符合 MVTec AD 官方评估标准 (集成至 FPR=0.3)
"""

import numpy as np
from skimage import measure
from sklearn.metrics import auc
import pandas as pd


def calculate_pro_metric(masks: np.ndarray, scores: np.ndarray, num_thresholds: int = 200, fpr_limit: float = 0.3) -> float:
    """
    计算 PRO-AUC 分数 (Per-Region Overlap)

    Args:
        masks (np.ndarray): 二值化掩码 (0 或 1), 形状 [N, H, W]
        scores (np.ndarray): 异常评分图, 形状 [N, H, W], 范围 [0, 1]
        num_thresholds (int): 采样阈值数量
        fpr_limit (float): FPR 积分上限 (MVTec 标准为 0.3)

    Returns:
        float: 归一化后的 PRO-AUC 分数
    """
    # 1. 数据预处理
    masks = masks.squeeze()
    scores = scores.squeeze()

    assert masks.shape == scores.shape, f"Shape mismatch: {masks.shape} vs {scores.shape}"

    # 2. 标记连通区域 (Ground Truth Regions)
    # 使用 skimage.measure.label 标记所有图片的连通域
    # 为了处理多张图，我们将图片索引作为区分
    gt_regions = []  # 存储: (image_idx, region_mask_indices, region_area)

    total_pixels = masks.size
    normal_pixels = total_pixels - masks.sum()

    for idx in range(len(masks)):
        if masks[idx].max() == 0:
            continue  # 跳过正常图片

        labeled, num_features = measure.label(
            masks[idx], return_num=True, connectivity=2)
        for region_id in range(1, num_features + 1):
            region_mask = (labeled == region_id)
            gt_regions.append({
                'idx': idx,
                'mask': region_mask,  # 布尔掩码
                'area': region_mask.sum()
            })

    if not gt_regions:
        print("⚠️ Warning: No anomaly regions found in Ground Truth. PRO is undefined (returning 0.0).")
        return 0.0

    # 3. 生成阈值列表
    # 在 scores 的范围内线性采样
    min_score, max_score = scores.min(), scores.max()
    thresholds = np.linspace(min_score, max_score, num_thresholds)

    # 4. 计算 PRO 曲线和 FPR
    pros = []
    fprs = []

    for th in thresholds:
        # 二值化预测
        binary_pred = scores > th

        # --- 计算 PRO (当前阈值) ---
        overlap_ratios = []
        for region in gt_regions:
            idx = region['idx']
            # 获取该区域内的预测结果
            pred_in_region = binary_pred[idx] & region['mask']
            overlap = pred_in_region.sum()
            overlap_ratios.append(overlap / region['area'])

        current_pro = np.mean(overlap_ratios)
        pros.append(current_pro)

        # --- 计算 FPR (当前阈值) ---
        # FP: 预测为1 但 真实为0
        # 只在正常像素区域计算 FPR
        fp_pixels = np.logical_and(binary_pred, (masks == 0)).sum()
        current_fpr = fp_pixels / normal_pixels
        fprs.append(current_fpr)

    # 5. 计算 AUC (对 FPR 进行积分)
    pros = np.array(pros)
    fprs = np.array(fprs)

    # 按 FPR 排序 (从小到大)
    sorted_idxs = np.argsort(fprs)
    fprs = fprs[sorted_idxs]
    pros = pros[sorted_idxs]

    # 截断到 fpr_limit
    target_idx = np.searchsorted(fprs, fpr_limit)

    if target_idx == 0:
        return 0.0

    # 获取积分范围内的点
    fprs_crop = fprs[:target_idx]
    pros_crop = pros[:target_idx]

    # 添加截断点 (线性插值) 以保证积分精确到 limit
    if target_idx < len(fprs):
        fpr_prev, fpr_next = fprs[target_idx-1], fprs[target_idx]
        pro_prev, pro_next = pros[target_idx-1], pros[target_idx]

        # 插值
        alpha = (fpr_limit - fpr_prev) / (fpr_next - fpr_prev + 1e-8)
        pro_interp = pro_prev + alpha * (pro_next - pro_prev)

        fprs_crop = np.append(fprs_crop, fpr_limit)
        pros_crop = np.append(pros_crop, pro_interp)

    # 计算 AUC 并归一化 (除以 fpr_limit)
    pro_auc = auc(fprs_crop, pros_crop)
    pro_score = pro_auc / fpr_limit

    return pro_score
