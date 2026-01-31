#!/usr/bin/env python3
# build_kng_kb.py
from utils.logger import Logger
from models.modules.AdaptiveKB import AdaptiveKB
import argparse
import numpy as np
import yaml
import os
import sys
from pathlib import Path
import random
import torch

# Ensure project root is on sys.path when running this script directly
_PROJECT_ROOT = str(Path(__file__).parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # 1. 初始化 Logger
    path_cfg = cfg["paths"]
    method_cfg = cfg["method"]
    class_name = cfg["dataset"]["class_name"]

    log_dir = path_cfg["log_dir"].format(class_name=class_name)
    logger = Logger(log_dir=log_dir, log_filename="workflow.log")  # 追加写同一文件

    logger.info(f"🚀 [Stage 2] Build Knowledge Base: {class_name}")

    # 2. 设置环境
    setup_seed(cfg.get("seed", 42))

    # 3. 加载特征
    feat_path = path_cfg["features"].format(class_name=class_name)
    kb_path = path_cfg["kb"].format(class_name=class_name)

    if not os.path.exists(feat_path):
        logger.error(f"Feature file not found: {feat_path}")
        return

    selected_features = np.load(feat_path)
    logger.info(f"🧮 Loaded {selected_features.shape[0]} patches")

    # 4. 配置 KB
    mem_size = method_cfg.get("memory_bank_size")
    knn_k = method_cfg.get("knn_k")

    if mem_size is None or knn_k is None:
        logger.error("Missing memory_bank_size or knn_k in config")
        raise ValueError("Missing Config")

    logger.info(f"🔧 Init AdaptiveKB: Size={mem_size}, K={knn_k}")

    kb = AdaptiveKB(
        memory_bank_size=mem_size,
        knn_k=knn_k,
        device="cpu"
    )

    # 5. 拟合
    kb.fit(selected_features)

    # 6. 保存
    kb.save(kb_path)
    logger.info("✅ KB Built and Saved")
    logger.finish()


if __name__ == "__main__":
    main()
