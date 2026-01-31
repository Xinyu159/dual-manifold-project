#!/usr/bin/env python3
from metrics.pro_metric import calculate_pro_metric
from metrics.segmentation_metrics import calculate_segmentation_metrics
from visualization.heatmap_visualizer import HeatmapVisualizer
from dataset.mvtec_dataset import MVTecDataset, DatasetSplit
from models.modules.AdaptiveKB import AdaptiveKB, load_backbone
from models.modules.segmentation_decoder import SegmentationDecoder
import os
import sys
import yaml
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import DataLoader

# 自动选择 GPU


def auto_select_gpu():
    if not torch.cuda.is_available():
        return "cpu"
    max_free = 0
    best_idx = 0
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > max_free:
            max_free = free
            best_idx = i
    os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
    return "cuda:0"


DEVICE = auto_select_gpu()
sys.path.append(str(Path(__file__).parent.parent))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num_vis", type=int, default=5, help="展示多少个异常样本")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    class_name = cfg["dataset"]["class_name"]

    # 1. 加载模型
    backbone = load_backbone(cfg["backbone"], cfg["dataset"], device=DEVICE)
    kb = AdaptiveKB.load(cfg["paths"]["kb"].format(
        class_name=class_name), device=DEVICE)
    decoder = SegmentationDecoder(
        patch_size=14, image_size=cfg["dataset"]["imagesize"], device=DEVICE)
    decoder.eval()

    # 2. 数据集
    dataset = MVTecDataset(source=cfg["dataset"]["source"], classname=class_name,
                           split=DatasetSplit.TEST, transform=backbone.get_transform(), load_masks=True)
    # 336分辨率建议 batch_size=1
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    all_scores, all_masks, vis_data = [], [], {"img": [], "gt": [], "pred": []}
    visualizer = HeatmapVisualizer()

    print(f"🚀 Evaluating {class_name}...")
    for batch in tqdm(loader):
        imgs = batch["image"].to(DEVICE)
        masks = batch["mask"].numpy()
        labels = batch["is_anomaly"].numpy()

        with torch.no_grad():
            # --- 适配 a0a7600 版本：解包 3 个返回值 ---
            patch_feats, cls_feats, geo = backbone(imgs)

            B, C, H, W = patch_feats.shape
            patch_flat = patch_feats.permute(
                0, 2, 3, 1).reshape(-1, C).cpu().numpy()

            # KB 检索
            raw_dist = kb.compute_anomaly_scores(patch_flat)
            raw_dist_hw = torch.from_numpy(
                raw_dist.reshape(B, H, W)).to(DEVICE).float()

            # Decoder 还原
            pixel_scores = decoder(
                raw_dist_hw, original_images=imgs).cpu().numpy().squeeze(1)

        all_scores.append(pixel_scores)
        all_masks.append(masks)

        # 收集异常样本用于可视化
        for i in range(len(labels)):
            if labels[i] == 1 and len(vis_data["img"]) < args.num_vis:
                vis_data["img"].append(imgs[i].cpu())
                vis_data["gt"].append(masks[i])
                vis_data["pred"].append(pixel_scores[i])

    # 3. 指标计算
    all_scores_np = np.concatenate(all_scores, axis=0).squeeze()
    all_masks_np = (np.concatenate(all_masks, axis=0).squeeze()
                    > 0.5).astype(np.int8)

    # 全局归一化
    s_min, s_max = all_scores_np.min(), all_scores_np.max()
    all_scores_np = (all_scores_np - s_min) / (s_max - s_min + 1e-8)

    print("📊 Calculating Metrics...")
    metrics = calculate_segmentation_metrics(all_masks_np, all_scores_np)
    metrics["PRO"] = calculate_pro_metric(all_masks_np, all_scores_np) * 100

    print(f"\nFinal Results [{class_name}]:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}")

    # 4. 生成论文对比图
    if vis_data["img"]:
        vis_dir = Path("results/vis_paper")
        vis_dir.mkdir(parents=True, exist_ok=True)
        # 对可视化样本应用全局归一化系数
        norm_preds = [(p - s_min)/(s_max - s_min + 1e-8)
                      for p in vis_data["pred"]]
        visualizer.create_paper_comparison(
            vis_data["img"], vis_data["gt"], norm_preds,
            save_path=vis_dir / f"{class_name}_paper.png"
        )


if __name__ == "__main__":
    main()
