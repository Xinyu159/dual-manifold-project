# metrics/segmentation_metrics.py
"""
分割指标计算模块 - 实现与MuSc论文相同的4个分割指标
指标说明：
1. pixel-AUROC: 像素级ROC曲线下面积
2. pixel-AP: 像素级平均精度
3. pixel-F1-max: 像素级最大F1分数
4. PRO: 按区域重叠度（Per-Region Overlap）
"""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import warnings
from typing import Dict, Tuple, List, Optional

# 忽略部分警告
warnings.filterwarnings('ignore')


def calculate_segmentation_metrics(masks: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """
    计算所有分割指标（除PRO外）
    
    Args:
        masks: 真实掩码，形状为 [N, H, W] 或 [N, 1, H, W]，值为0或1
        scores: 预测分数，形状为 [N, H, W] 或 [N, 1, H, W]，值为[0,1]之间的概率
    
    Returns:
        包含4个指标（不含PRO）的字典
    """
    # 确保输入形状正确
    masks, scores = _validate_inputs(masks, scores)
    
    # 展平以便计算
    masks_flat = masks.ravel()
    scores_flat = scores.ravel()
    
    metrics = {}
    
    # 1. 计算pixel-AUROC
    if len(np.unique(masks_flat)) > 1:
        try:
            pixel_auroc = roc_auc_score(masks_flat, scores_flat)
            metrics['pixel-AUROC'] = pixel_auroc * 100  # 转换为百分比
        except Exception as e:
            print(f"⚠️ 计算pixel-AUROC失败: {e}")
            metrics['pixel-AUROC'] = 0.0
    else:
        metrics['pixel-AUROC'] = 0.0
    
    # 2. 计算pixel-AP
    if len(np.unique(masks_flat)) > 1:
        try:
            pixel_ap = average_precision_score(masks_flat, scores_flat)
            metrics['pixel-AP'] = pixel_ap * 100  # 转换为百分比
        except Exception as e:
            print(f"⚠️ 计算pixel-AP失败: {e}")
            metrics['pixel-AP'] = 0.0
    else:
        metrics['pixel-AP'] = 0.0
    
    # 3. 计算pixel-F1-max
    if len(np.unique(masks_flat)) > 1:
        try:
            precision, recall, thresholds = precision_recall_curve(masks_flat, scores_flat)
            # 计算F1分数
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            # 找到最大F1分数
            max_f1 = np.max(f1_scores[np.isfinite(f1_scores)])
            metrics['pixel-F1-max'] = max_f1 * 100  # 转换为百分比
        except Exception as e:
            print(f"⚠️ 计算pixel-F1-max失败: {e}")
            metrics['pixel-F1-max'] = 0.0
    else:
        metrics['pixel-F1-max'] = 0.0
    
    return metrics


def calculate_segmentation_metrics_with_pro(masks: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """
    计算所有分割指标（包括PRO）
    
    Args:
        masks: 真实掩码，形状为 [N, H, W] 或 [N, 1, H, W]，值为0或1
        scores: 预测分数，形状为 [N, H, W] 或 [N, 1, H, W]，值为[0,1]之间的概率
    
    Returns:
        包含5个指标的字典（包括PRO）
    """
    # 计算基本指标
    metrics = calculate_segmentation_metrics(masks, scores)
    
    # 计算PRO指标
    try:
        from .pro_metric import calculate_pro_score
        pro_score = calculate_pro_score(masks, scores)
        metrics['PRO'] = pro_score * 100  # 转换为百分比
    except Exception as e:
        print(f"⚠️ 计算PRO指标失败: {e}")
        metrics['PRO'] = 0.0
    
    return metrics


def _validate_inputs(masks: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    验证和规范化输入
    
    Args:
        masks: 真实掩码
        scores: 预测分数
    
    Returns:
        规范化后的 (masks, scores)
    """
    # 转换为numpy数组
    masks = np.asarray(masks, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    
    # 确保形状一致
    assert masks.shape == scores.shape, f"掩码形状{masks.shape}与分数形状{scores.shape}不一致"
    
    # 如果是4维数组 [N, 1, H, W]，压缩为3维 [N, H, W]
    if len(masks.shape) == 4:
        masks = masks.squeeze(1)
        scores = scores.squeeze(1)
    
    # 确保是3维数组 [N, H, W]
    assert len(masks.shape) == 3, f"掩码应为3维数组，实际为{masks.shape}"
    assert len(scores.shape) == 3, f"分数应为3维数组，实际为{scores.shape}"
    
    # 确保掩码是二值的（0或1）
    unique_vals = np.unique(masks)
    if len(unique_vals) > 2:
        print(f"⚠️ 警告: 掩码不是二值的，值范围: {unique_vals[:10]}...")
        # 尝试二值化
        masks = (masks > 0.5).astype(np.float32)
    
    # 确保分数在合理范围内
    if scores.min() < 0 or scores.max() > 1:
        print(f"⚠️ 警告: 分数范围超出[0,1]，正在归一化")
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    
    return masks, scores


def visualize_threshold_effect(masks: np.ndarray, scores: np.ndarray, 
                               thresholds: List[float] = None):
    """
    可视化不同阈值下的分割效果
    
    Args:
        masks: 真实掩码
        scores: 预测分数
        thresholds: 阈值列表，默认为[0.1, 0.3, 0.5, 0.7, 0.9]
    """
    import matplotlib.pyplot as plt
    
    masks, scores = _validate_inputs(masks, scores)
    
    if thresholds is None:
        thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    n_samples = min(3, len(masks))
    n_thresholds = len(thresholds)
    
    fig, axes = plt.subplots(n_samples, n_thresholds + 2, figsize=(15, n_samples * 3))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        # 显示原始图像（这里用掩码替代，实际应用中应使用原始图像）
        axes[i, 0].imshow(masks[i], cmap='gray', vmin=0, vmax=1)
        axes[i, 0].set_title(f"真实掩码")
        axes[i, 0].axis('off')
        
        # 显示预测分数图
        axes[i, 1].imshow(scores[i], cmap='jet', vmin=0, vmax=1)
        axes[i, 1].set_title(f"预测分数")
        axes[i, 1].axis('off')
        
        # 显示不同阈值下的二值化结果
        for j, threshold in enumerate(thresholds):
            binary_pred = (scores[i] > threshold).astype(np.float32)
            axes[i, j + 2].imshow(binary_pred, cmap='gray', vmin=0, vmax=1)
            axes[i, j + 2].set_title(f"阈值={threshold}")
            axes[i, j + 2].axis('off')
    
    plt.suptitle("不同阈值下的分割效果", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()


def calculate_image_level_metrics(masks: np.ndarray, scores: np.ndarray, 
                                  aggregation_method: str = 'max') -> Dict[str, float]:
    """
    计算图像级别的指标（将像素级分数聚合为图像级分数）
    
    Args:
        masks: 真实掩码 [N, H, W]
        scores: 预测分数 [N, H, W]
        aggregation_method: 聚合方法，可选 'max', 'mean', 'percentile_95'
    
    Returns:
        图像级别的分类指标
    """
    masks, scores = _validate_inputs(masks, scores)
    
    # 将像素级分数聚合为图像级分数
    image_scores = []
    image_labels = []
    
    for i in range(len(masks)):
        mask = masks[i]
        score_map = scores[i]
        
        # 图像级标签：如果有任何异常像素，则为异常
        image_label = 1 if np.any(mask > 0.5) else 0
        image_labels.append(image_label)
        
        # 聚合方法
        if aggregation_method == 'max':
            image_score = np.max(score_map)
        elif aggregation_method == 'mean':
            image_score = np.mean(score_map)
        elif aggregation_method == 'percentile_95':
            image_score = np.percentile(score_map, 95)
        else:
            raise ValueError(f"未知的聚合方法: {aggregation_method}")
        
        image_scores.append(image_score)
    
    image_scores = np.array(image_scores)
    image_labels = np.array(image_labels)
    
    # 计算图像级指标
    metrics = {}
    
    if len(np.unique(image_labels)) > 1:
        try:
            # AUROC
            auroc = roc_auc_score(image_labels, image_scores)
            metrics['image-AUROC'] = auroc * 100
            
            # AP
            ap = average_precision_score(image_labels, image_scores)
            metrics['image-AP'] = ap * 100
            
            # F1-max
            precision, recall, _ = precision_recall_curve(image_labels, image_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            f1_max = np.max(f1_scores[np.isfinite(f1_scores)])
            metrics['image-F1-max'] = f1_max * 100
            
        except Exception as e:
            print(f"⚠️ 计算图像级指标失败: {e}")
            metrics['image-AUROC'] = 0.0
            metrics['image-AP'] = 0.0
            metrics['image-F1-max'] = 0.0
    else:
        metrics['image-AUROC'] = 0.0
        metrics['image-AP'] = 0.0
        metrics['image-F1-max'] = 0.0
    
    return metrics