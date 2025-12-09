#!/usr/bin/env python3
"""
分类专用评估脚本 (Image-Level)
功能：
1. 加载双流形 CLIP 骨干网络
2. 加载 Faiss 知识库
3. 计算图像级异常分数 (Image-Level Anomaly Score)
4. 计算 AUROC/AP/F1-max
5. 保存 metrics.json 供流水线汇总
"""

from utils.logger import Logger
from models.modules.AdaptiveKB import AdaptiveKB, load_backbone
from dataset.btad_dataset import BTADDataset
from dataset.visa_dataset import VisaDataset
from dataset.mvtec_dataset import MVTecDataset, DatasetSplit
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import os
import sys
import json
from tqdm import tqdm
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))


def setup_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_ac_metrics(all_labels, all_scores):
    """计算分类指标"""
    if len(np.unique(all_labels)) < 2:
        print("⚠️ 警告: 标签只有一种类别，无法计算AUROC。")
        threshold = np.median(all_scores)
        predictions = (all_scores > threshold).astype(int)
        accuracy = np.mean(predictions == all_labels)
        return {"AUROC-cls": accuracy * 100, "AP-cls": 0.0, "F1-max-cls": 0.0}

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
        # AUROC
        auroc = roc_auc_score(all_labels, all_scores)

        # AP
        ap = average_precision_score(all_labels, all_scores)

        # F1-max
        precision, recall, _ = precision_recall_curve(all_labels, all_scores)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        f1_max = np.max(f1_scores[np.isfinite(f1_scores)])

        return {
            "AUROC-cls": auroc * 100,
            "AP-cls": ap * 100,
            "F1-max-cls": f1_max * 100
        }
    except Exception as e:
        print(f"❌ 指标计算错误: {e}")
        return {"AUROC-cls": 0.0, "AP-cls": 0.0, "F1-max-cls": 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["dataset"]
    path_cfg = cfg["paths"]
    bb_cfg = cfg["backbone"]

    eval_scales = cfg["method"].get("eval_scales", [1.0])
    class_name = ds_cfg["class_name"]
    dataset_name = ds_cfg.get("name", "mvtec")

    log_dir = path_cfg["log_dir"].format(class_name=class_name)
    logger = Logger(log_dir=log_dir, log_filename="classification.log")

    device = cfg.get("device", "cuda")
    setup_seed(cfg.get("seed", 42))

    logger.info(f"🚀 [Stage 3] 分类评估 ({dataset_name.upper()}): {class_name}")

    # 加载骨干网络
    backbone = load_backbone(bb_cfg, ds_cfg, device=device)
    clip_transform = backbone.get_transform()

    # 加载知识库
    kb_path = path_cfg["kb"].format(class_name=class_name)
    try:
        kb = AdaptiveKB.load(kb_path, device=device)
    except FileNotFoundError:
        logger.error(f"❌ KB not found: {kb_path}")
        return

    # 创建数据集 (不需要加载掩码)
    if dataset_name == "visa":
        dataset = VisaDataset(source=ds_cfg["source"], classname=class_name,
                              split=DatasetSplit.TEST, transform=clip_transform, load_masks=False)
    elif dataset_name == "btad":
        dataset = BTADDataset(root_dir=ds_cfg["source"], class_name=class_name,
                              split=DatasetSplit.TEST, transform=clip_transform, load_masks=False)
    else:
        dataset = MVTecDataset(
            source=ds_cfg["source"],
            classname=class_name,
            split=DatasetSplit.TEST,
            resize=ds_cfg.get("resize", 336),
            imagesize=ds_cfg.get("imagesize", 336),
            transform=clip_transform,
            load_masks=False,
            return_tuple=False  # 推荐使用 Dict 模式
        )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=ds_cfg.get("batch_size", 6),
        shuffle=False,
        num_workers=ds_cfg.get("num_workers", 2)
    )

    all_img_scores = []
    all_labels = []

    logger.info(f"🔍 分类推理中... 总样本数: {len(dataset)}")

    for batch in tqdm(loader, desc="Classification Inference"):
        # 数据解包
        if isinstance(batch, dict):
            imgs = batch["image"].to(device)
            labels = batch["is_anomaly"].numpy()
        else:
            imgs = batch[0].to(device)
            labels = batch[2].numpy()  # 假设 idx 2 是 label

        batch_ensemble_scores = []

        # 多尺度推理
        for scale in eval_scales:
            if scale == 1.0:
                imgs_scaled = imgs
            else:
                new_size = int(imgs.shape[-1] * scale)
                imgs_scaled = F.interpolate(imgs, size=(
                    new_size, new_size), mode='bilinear', align_corners=False)

            with torch.no_grad():
                patch_feats, cls_feats = backbone(imgs_scaled)
                patch_feats = F.normalize(patch_feats, dim=1)
                cls_feats = F.normalize(cls_feats, dim=1)

                B, C, _, _ = patch_feats.shape

                # 1. Local Score (Patch-based)
                patch_flat = patch_feats.permute(
                    0, 2, 3, 1).reshape(-1, C).cpu().numpy()
                patch_dists = kb.compute_anomaly_scores(
                    patch_flat).reshape(B, -1)

                # Top-K Pooling
                k_ratio = 0.03
                top_k = max(1, int(patch_dists.shape[1] * k_ratio))
                if top_k > 1:
                    real_top_k = min(top_k, 10)  # 这里的 10 是经验值，可根据 config 调整
                    local_scores = np.sort(patch_dists, axis=1)[
                        :, -real_top_k:].mean(axis=1)
                else:
                    local_scores = patch_dists.max(axis=1)

                # 2. Global Score (CLS-based)
                cls_flat = cls_feats.cpu().numpy()
                global_scores = kb.compute_anomaly_scores(cls_flat)

                # 3. Dual-Manifold Fusion
                # 权重通常为 0.5/0.5 或 0.8/0.2，这里保持之前的 0.8/0.2
                scale_img_scores = 0.8 * local_scores + 0.2 * global_scores
                batch_ensemble_scores.append(scale_img_scores)

        # 多尺度平均
        final_img_scores = np.mean(np.array(batch_ensemble_scores), axis=0)

        all_img_scores.append(final_img_scores)
        all_labels.append(labels)

    # 合并结果
    all_img_scores = np.concatenate(all_img_scores)
    all_labels = np.concatenate(all_labels)

    # 计算指标
    print(f"\n📊 计算分类指标...")
    print(f"   正常样本: {np.sum(all_labels==0)}")
    print(f"   异常样本: {np.sum(all_labels==1)}")

    metrics = calculate_ac_metrics(all_labels, all_img_scores)
    logger.log_metrics(metrics)

    # 打印结果
    print(f"\n✅ 分类评估结果 ({class_name}):")
    for k, v in metrics.items():
        print(f"   {k}: {v:.2f}%")

    # =======================================================
    # [新增] 保存 JSON 结果 (关键步骤)
    # =======================================================
    results_dir = Path(path_cfg["results_dir"]) / "classification_only"
    results_dir.mkdir(parents=True, exist_ok=True)

    # metrics 字典里的值已经是百分比了 (calculate_ac_metrics 里乘过 100)
    # 所以这里直接保存即可，不需要再乘 100
    json_path = results_dir / f"{class_name}_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"💾 指标已保存至: {json_path}")
    logger.finish()


if __name__ == "__main__":
    main()
