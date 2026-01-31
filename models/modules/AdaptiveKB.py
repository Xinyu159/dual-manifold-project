# models/modules/AdaptiveKB.py
"""
注意：这个文件直接从您提供的代码复制，确保知识库机制保持不变
"""

import os
import pickle
import numpy as np
import torch
from sklearn.preprocessing import normalize
import faiss

# ✅ 引入 Wrapper
from models.backbone.clip_wrapper import OpenClipWrapper

# ==========================================
# 1. 骨干网络加载器 (修复参数错误)
# ==========================================


def load_backbone(backbone_cfg, dataset_cfg, device="cuda"):
    """
    使用 OpenClipWrapper 加载模型
    """
    # 优先从 config 读取路径
    # 如果 config 里没写 path，就默认用短名字，Wrapper 内部会处理
    model_name = backbone_cfg.get("path", "ViT-L-14-336")

    # 优先读取 336 (离线版最佳分辨率)
    target_size = dataset_cfg.get("imagesize", 336)

    print(f"🔄 Loading Backbone: {model_name} | Res: {target_size}")

    # ✅ 修正：离线版 Wrapper 不需要 pretrained 参数
    model = OpenClipWrapper(
        model_name=model_name,
        target_size=target_size,
        device=device
    )
    return model

# ==========================================
# 2. 自适应知识库 (保持 Faiss GPU 逻辑)
# ==========================================


class AdaptiveKB:
    def __init__(self, memory_bank_size=None, knn_k=None, device="cuda"):
        self.target_size = memory_bank_size
        self.k = knn_k
        self.device = device
        self.index = None
        self.memory_bank = None
        self.input_dim = None

    def fit(self, features: np.ndarray):
        if self.target_size is None or self.k is None:
            raise ValueError("AdaptiveKB 未正确初始化")

        # L2 归一化
        features = normalize(features, axis=1).astype(np.float32)
        N, D = features.shape
        self.input_dim = D  # ✅ 记录维度

        # 采样
        if N > self.target_size:
            indices = np.random.choice(N, size=self.target_size, replace=False)
            self.memory_bank = features[indices]
        else:
            self.memory_bank = features

        # 构建索引
        self._build_index()

    def _build_index(self):
        # 建立 CPU 索引
        self.index = faiss.IndexFlatL2(self.input_dim)

        # 尝试迁移到 GPU
        if self.device.startswith("cuda"):
            try:
                # 你的环境现在装了 faiss-gpu，这里应该能成功
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            except Exception as e:
                print(
                    f"⚠️ Warning: Faiss GPU init failed, using CPU. Error: {e}")

        self.index.add(self.memory_bank)

    def compute_anomaly_scores(self, query_features: np.ndarray):
        if self.index is None:
            raise RuntimeError("KB 未初始化")

        query = normalize(query_features, axis=1).astype(np.float32)
        D_sq, _ = self.index.search(query, self.k)
        return np.sqrt(D_sq).mean(axis=1)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # 如果是 GPU 索引，保存前可能需要转回 CPU 数据（Pickle 不支持 GPU 对象）
        # 但我们这里只保存了 self.memory_bank (numpy array)，所以是安全的
        # 保存时同时兼容历史字段名（如 'bank' / 'size'）以便向后可读
        state = {
            "memory_bank": self.memory_bank,
            "bank": self.memory_bank,
            "params": {
                "target_size": self.target_size,
                "size": self.target_size,
                "k": self.k,
                "input_dim": self.input_dim
            }
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path, device="cuda"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"KB not found: {path}")

        with open(path, "rb") as f:
            state = pickle.load(f)
        # 向后兼容：旧版本可能直接 pickle 出 numpy array，或使用不同字段名
        params = None
        memory_bank = None

        if isinstance(state, dict):
            params = state.get("params")
            memory_bank = state.get("memory_bank", state.get("bank"))
            # 如果没有 params，但有顶层的 size/k 字段，也尝试使用它们
            if params is None:
                top_k = state.get("k")
                top_size = state.get("target_size", state.get("size"))
                top_input_dim = state.get("input_dim")
                if any(v is not None for v in (top_k, top_size, top_input_dim)):
                    params = {
                        "target_size": top_size,
                        "k": top_k if top_k is not None else 1,
                        "input_dim": top_input_dim
                    }
        else:
            # 可能旧版本直接保存了 memory bank 数组
            memory_bank = state

        if params is None and memory_bank is None:
            raise RuntimeError(
                f"无法解析 KB 文件: {path}. 内容缺少 'params' 与 memory bank 信息。")

        # 提取参数并补默认值
        if params is None:
            params = {}

        tgt_size = params.get("target_size", params.get("size"))
        k_val = params.get("k", 1)

        kb = cls(
            memory_bank_size=tgt_size,
            knn_k=k_val,
            device=device
        )

        if memory_bank is None:
            memory_bank = state.get("memory_bank") if isinstance(
                state, dict) else None

        kb.memory_bank = memory_bank

        # 如果没有 input_dim，尝试从 memory_bank 推断
        if kb.memory_bank is not None:
            try:
                kb.input_dim = params.get("input_dim", kb.memory_bank.shape[1])
            except Exception:
                kb.input_dim = params.get("input_dim")
        else:
            kb.input_dim = params.get("input_dim")

        if kb.memory_bank is None:
            raise RuntimeError(f"KB 文件加载后 memory_bank 为空: {path}")

        # 重建索引
        kb._build_index()
        print(
            f"✅ Loaded KB from {path}: bank_size={kb.memory_bank.shape[0]}, input_dim={kb.input_dim}, k={kb.k}")
        return kb