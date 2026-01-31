#!/usr/bin/env python3
# zero_shot_bootstrap.py

from models.backbone.clip_wrapper import OpenClipWrapper
from dataset.mvtec_dataset import MVTecDataset, DatasetSplit, OMSDataMode
from dataset.visa_dataset import VisaDataset
from dataset.btad_dataset import BTADDataset
from utils.logger import Logger
import torchvision.transforms.functional as TF
import torchvision
from tqdm import tqdm
import random
import yaml
import numpy as np
import torch
import pickle
import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so top-level packages (e.g. `models`) can be imported
# when running this script directly (python scripts/zero_shot_bootstrap.py).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# Local project imports (after inserting project root into sys.path)

torchvision.disable_beta_transforms_warning()


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["dataset"]
    path_cfg = cfg["paths"]
    class_name = ds_cfg["class_name"]
    dataset_name = ds_cfg.get("name", "mvtec")

    log_dir = path_cfg["log_dir"].format(class_name=class_name)
    logger = Logger(log_dir=log_dir, log_filename="workflow.log")

    logger.info(
        f"🚀 [Stage 1] Feature Extraction ({dataset_name.upper()}): {class_name}")

    device = cfg.get("device", "cuda")
    setup_seed(cfg.get("seed", 42))

    target_size = ds_cfg.get("imagesize", 336)
    model_path = cfg["backbone"].get("path", "ViT-L-14-336")

    try:
        model = OpenClipWrapper(model_name=model_path,
                                target_size=target_size, device=device)
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        return

    clip_transform = model.get_transform()

    # ✅ 数据集分发逻辑 (移除AIGC)
    if dataset_name == "visa":
        dataset = VisaDataset(
            source=ds_cfg["source"], classname=class_name, split=DatasetSplit.TRAIN,
            transform=clip_transform, oms_mode=OMSDataMode.ZERO_SHOT
        )
    elif dataset_name == "btad":
        dataset = BTADDataset(
            root_dir=ds_cfg["source"],
            class_name=class_name,
            split=DatasetSplit.TRAIN,
            transform=clip_transform
        )
    else:
        dataset = MVTecDataset(
            source=ds_cfg["source"], classname=class_name, split=DatasetSplit.TRAIN,
            transform=clip_transform, oms_mode=OMSDataMode.ZERO_SHOT
        )

    num_samples_cfg = cfg["method"].get("num_normal_samples", -1)
    if num_samples_cfg == -1:
        num_samples = len(dataset)
        indices = np.arange(len(dataset))
    else:
        num_samples = min(num_samples_cfg, len(dataset))
        indices = np.random.choice(
            len(dataset), size=num_samples, replace=False)

    aug_cfg = cfg["augmentation"]
    few_shot_limit = aug_cfg.get("few_shot_threshold", 10)
    is_few_shot = (num_samples <= few_shot_limit)
    active_rotation_angles = []

    if aug_cfg["use_manifold_aug"] and is_few_shot:
        if aug_cfg["rotation"]["enabled"]:
            active_rotation_angles.extend(
                aug_cfg["rotation"].get("angles", []))

    all_features = []

    logger.info("🔍 Extracting Patch & Global features...")
    for idx in tqdm(indices, desc="Bootstrap"):
        sample = dataset[idx]
        img_tensor = sample["image"]

        augmentations = [img_tensor]
        for angle in active_rotation_angles:
            augmentations.append(TF.rotate(img_tensor, angle))

        for aug_img in augmentations:
            input_tensor = aug_img.unsqueeze(0).to(device)

            with torch.no_grad():
                patch_feats, cls_feats = model(input_tensor)

            # 1. Patch Stream
            B, C, H, W = patch_feats.shape
            patch_flat = patch_feats.permute(0, 2, 3, 1).reshape(-1, C)
            patch_flat = torch.nn.functional.normalize(patch_flat, dim=-1)

            # 2. Global Stream
            cls_flat = torch.nn.functional.normalize(cls_feats, dim=-1)

            # 混合存储
            combined = torch.cat([patch_flat, cls_flat], dim=0)
            all_features.append(combined.cpu().numpy())

    if len(all_features) > 0:
        features_np = np.vstack(all_features)
    else:
        logger.error("No features extracted!")
        return

    save_path = path_cfg["features"].format(class_name=class_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, features_np)

    kb_path = path_cfg["kb"].format(class_name=class_name)
    kb_placeholder = {
        "class_name": class_name,
        "input_dim": features_np.shape[1]
    }
    with open(kb_path, "wb") as f:
        pickle.dump(kb_placeholder, f)

    logger.info(f"💾 Features saved: {features_np.shape}")
    logger.finish()


if __name__ == "__main__":
    main()
