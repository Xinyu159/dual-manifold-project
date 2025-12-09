#!/usr/bin/env python3
"""
分割专用评估脚本 - 最终集成版
功能：
1. 集成新的 HeatmapVisualizer (生成诊断图)。
2. 集成 Edge-Guided Decoder (传递 original_images)。
3. 执行 Global Normalization。
4. 正确计算并保存指标。
"""

from metrics.segmentation_metrics import calculate_segmentation_metrics
from utils.logger import Logger
from models.modules.segmentation_decoder import SegmentationDecoder
from models.modules.AdaptiveKB import AdaptiveKB, load_backbone
from dataset.btad_dataset import BTADDataset
from dataset.visa_dataset import VisaDataset
from dataset.mvtec_dataset import MVTecDataset, DatasetSplit
# 引入新的可视化器
from visualization.heatmap_visualizer import HeatmapVisualizer

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import json
import os
import sys
from tqdm import tqdm
from pathlib import Path
from metrics.pro_metric import calculate_pro_metric

sys.path.append(str(Path(__file__).parent.parent))


def setup_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--visualize", action="store_true", help="可视化分割结果")
    parser.add_argument("--visualize_dir", type=str,
                        default="visualization_seg", help="可视化结果保存目录")
    parser.add_argument("--save_results", action="store_true", help="保存分割结果")
    parser.add_argument("--num_visualize", type=int,
                        default=20, help="可视化样本数量")  # 默认多看几张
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
    logger = Logger(log_dir=log_dir, log_filename="segmentation.log")

    device = cfg.get("device", "cuda")
    setup_seed(cfg.get("seed", 42))

    logger.info(f"🚀 分割评估 ({dataset_name.upper()}): {class_name}")

    # 1. 加载骨干和 KB
    backbone = load_backbone(bb_cfg, ds_cfg, device=device)
    # clip_transform = backbone.get_transform() # 不再直接使用 backbone transform
    # 我们需要在 Dataset 内部处理 transform，或者这里获取
    # 为了兼容之前的代码，这里保持原样，假设 Dataset 会处理
    clip_transform = backbone.get_transform()

    kb_path = path_cfg["kb"].format(class_name=class_name)
    try:
        kb = AdaptiveKB.load(kb_path, device=device)
    except FileNotFoundError:
        logger.error(f"❌ KB not found: {kb_path}")
        return

    # 2. 初始化解码器
    segmentation_decoder = SegmentationDecoder(
        patch_size=14,
        image_size=ds_cfg.get("imagesize", 336),
        device=device
    )
    segmentation_decoder.eval()

    # 3. 初始化可视化器 (如果需要)
    visualizer = None
    if args.visualize:
        visualizer = HeatmapVisualizer(
            cmap_name='jet',
            alpha=0.5,
            save_dpi=150,
            figsize=(18, 10)  # 宽一点，放下6张图
        )
        visualize_dir = Path(args.visualize_dir) / class_name
        visualize_dir.mkdir(parents=True, exist_ok=True)

    # 4. 加载数据集
    if dataset_name == "visa":
        dataset = VisaDataset(source=ds_cfg["source"], classname=class_name,
                              split=DatasetSplit.TEST, transform=clip_transform, load_masks=True)
    elif dataset_name == "btad":
        dataset = BTADDataset(root_dir=ds_cfg["source"], class_name=class_name,
                              split=DatasetSplit.TEST, transform=clip_transform, load_masks=True)
    else:
        dataset = MVTecDataset(source=ds_cfg["source"], classname=class_name,
                               split=DatasetSplit.TEST, transform=clip_transform, load_masks=True, return_tuple=False)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=ds_cfg.get("batch_size", 6), shuffle=False, num_workers=2
    )

    all_pixel_scores = []
    all_masks = []
    all_img_paths = []

    logger.info(f"🔍 推理中... Total: {len(dataset)}")

    visualize_count = 0

    # 5. 推理循环
    for batch_idx, batch in enumerate(tqdm(loader, desc="Inference")):
        # 解包数据
        if isinstance(batch, dict):
            imgs = batch["image"].to(device)
            labels = batch["is_anomaly"].numpy()
            masks = batch["mask"].numpy() if "mask" in batch else None
            img_paths = batch["image_path"] if "image_path" in batch else [
                f"b{batch_idx}_{i}" for i in range(len(imgs))]
        else:
            imgs = batch[0].to(device)
            if len(batch) >= 3:
                masks = batch[1].numpy()
                labels = batch[2].numpy()
            else:
                masks = None
                labels = batch[1].numpy()
            img_paths = [f"b{batch_idx}_{i}" for i in range(len(imgs))]

        batch_pixel_scores_list = []

        # 多尺度
        for scale in eval_scales:
            if scale == 1.0:
                imgs_scaled = imgs
            else:
                new_size = int(imgs.shape[-1] * scale)
                imgs_scaled = F.interpolate(imgs, size=(
                    new_size, new_size), mode='bilinear', align_corners=False)

            with torch.no_grad():
                patch_feats, _ = backbone(imgs_scaled)
                patch_feats = F.normalize(patch_feats, dim=1)
                B, C, H_patch, W_patch = patch_feats.shape

                patch_flat = patch_feats.permute(
                    0, 2, 3, 1).reshape(-1, C).cpu().numpy()
                patch_dists = kb.compute_anomaly_scores(
                    patch_flat).reshape(B, -1)

                patch_dists_tensor = torch.from_numpy(
                    patch_dists.reshape(B, H_patch, W_patch)).to(device)

                # === [关键调用] 传递原图给 Decoder 做边缘引导 ===
                # 注意：如果做了多尺度，这里最好传 resize 后的图
                pixel_scores = segmentation_decoder(
                    patch_dists_tensor, original_images=imgs_scaled)

                pixel_scores_np = pixel_scores.cpu().numpy()
                if pixel_scores_np.ndim == 4 and pixel_scores_np.shape[1] == 1:
                    pixel_scores_np = pixel_scores_np.squeeze(1)

                batch_pixel_scores_list.append(pixel_scores_np)

        # 平均多尺度结果
        scale_pixel_scores = np.mean(np.array(batch_pixel_scores_list), axis=0)
        all_pixel_scores.append(scale_pixel_scores)

        if masks is not None:
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks.squeeze(1)
            masks = (masks > 0.5).astype(int)
            all_masks.append(masks)

        all_img_paths.extend(img_paths)

        # === 可视化逻辑 ===
        if args.visualize and visualize_count < args.num_visualize:
            for i in range(len(imgs)):
                if visualize_count >= args.num_visualize:
                    break
                # 只画异常样本，或者前几张正常样本
                if labels[i] == 1:
                    img_name = Path(img_paths[i]).stem
                    save_path = visualize_dir / f"{img_name}_analysis.png"

                    # 调用新的可视化器生成诊断图
                    fig = visualizer.create_comparison_figure(
                        original_image=imgs[i],  # Tensor
                        ground_truth_mask=masks[i] if masks is not None else None,
                        predicted_heatmap=scale_pixel_scores[i],
                        title=f"Sample: {img_name}"
                    )
                    visualizer.save_visualization(fig, str(save_path))
                    visualize_count += 1

    # 6. 后处理与指标计算
    all_pixel_scores_np = np.concatenate(all_pixel_scores, axis=0)
    all_masks_np = np.concatenate(all_masks, axis=0) if all_masks else None

    # === [全局归一化] 提升 AP/F1 ===
    if all_pixel_scores_np is not None:
        print(f"📊 执行全局分数归一化 (Min-Max)...")
        min_val = all_pixel_scores_np.min()
        max_val = all_pixel_scores_np.max()
        if max_val > min_val:
            all_pixel_scores_np = (
                all_pixel_scores_np - min_val) / (max_val - min_val)

    print(f"\n📊 统计: N={len(all_pixel_scores_np)}")

    if all_masks_np is not None:
        print(f"   Score Shape: {all_pixel_scores_np.shape}")

        # 计算基础指标
        seg_metrics = calculate_segmentation_metrics(
            all_masks_np, all_pixel_scores_np)

        # 计算 PRO
        print(f"⏳ 计算 PRO-segm...")
        try:
            from metrics.pro_metric import calculate_pro_metric
            pro_score = calculate_pro_metric(
                all_masks_np, all_pixel_scores_np, num_thresholds=200, fpr_limit=0.3)
            seg_metrics["PRO-segm"] = pro_score * 100.0
        except:
            seg_metrics["PRO-segm"] = 0.0

        logger.log_metrics(seg_metrics)

        # 保存 JSON
        results_dir = Path(path_cfg["results_dir"]) / "segmentation_only"
        results_dir.mkdir(parents=True, exist_ok=True)

        formatted_metrics = {
            "AUROC-segm": seg_metrics.get("pixel-AUROC", 0.0),
            "F1-max-segm": seg_metrics.get("pixel-F1-max", 0.0),
            "AP-segm": seg_metrics.get("pixel-AP", 0.0),
            "PRO-segm": seg_metrics.get("PRO-segm", 0.0)
        }

        json_path = results_dir / f"{class_name}_metrics.json"
        with open(json_path, "w") as f:
            json.dump(formatted_metrics, f, indent=4)
        print(f"✅ Metrics saved: {json_path}")

        # 保存 TXT
        with open(results_dir / f"{class_name}_segmentation.txt", "w") as f:
            f.write(f"Class: {class_name}\nmetrics:\n")
            for k, v in seg_metrics.items():
                f.write(f"  {k}: {v:.4f}\n")

        # 打印到控制台
        print(f"\n✅ Final Results ({class_name}):")
        for k, v in seg_metrics.items():
            print(f"   {k}: {v:.2f}%")

    else:
        logger.warning("No masks found, skipping metrics.")

    logger.finish()


if __name__ == "__main__":
    main()
