# Dual-Manifold Anomaly Detection with Segmentation Extension

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**双流形异常检测与分割扩展** - 基于双流形特征和自适应知识库的工业异常检测系统，现已扩展支持像素级异常分割。

## 📋 项目概述

本项目基于双流形特征提取和自适应知识库（AdaptiveKB）构建，实现了零样本工业异常检测。在原有分类功能基础上，扩展了像素级异常分割能力，提供与MuSc论文一致的分割指标评估。

### 🎯 核心特性

- **双流形特征提取**：同时提取patch级局部特征和global级全局特征
- **自适应知识库**：动态构建和更新特征记忆库，支持高效KNN检索
- **零样本学习**：无需训练，直接利用测试样本进行异常检测
- **分割扩展**：新增像素级异常分割功能，支持4个关键分割指标
- **多数据集支持**：MVTec AD、BTAD、ViSA数据集完整支持
- **可视化系统**：提供丰富的结果可视化工具

### 📊 分割指标（与MuSc对齐）

- **pixel-AUROC**：像素级ROC曲线下面积
- **pixel-AP**：像素级平均精度
- **pixel-F1-max**：像素级最大F1分数
- **PRO**：按区域重叠度（Per-Region Overlap）

## 🏗️ 项目结构
dual-manifold-project/
├── configs/ # 配置文件
│ ├── mvtec.yaml # MVTec AD配置文件
│ ├── visa.yaml # ViSA配置文件
│ └── btad.yaml # BTAD配置文件
├── data/ # 数据目录（软连接）
│ ├── mvtec_ad -> /media/Storage3/.../
│ ├── visa -> /media/Storage3/.../
│ └── BTech_Dataset_transformed -> /media/Storage3/.../
├── dataset/ # 数据集模块
│ ├── base_dataset.py # 基础数据集类
│ ├── mvtec_dataset.py # MVTec数据集
│ ├── visa_dataset.py # ViSA数据集
│ └── btad_dataset.py # BTAD数据集
├── models/ # 模型模块
│ ├── backbone/
│ │ └── clip_wrapper.py # 双流形特征提取
│ └── modules/
│ ├── AdaptiveKB.py # 自适应知识库
│ └── segmentation_decoder.py # 分割解码器
├── scripts/ # 运行脚本
│ ├── zero_shot_bootstrap.py # 特征提取
│ ├── build_kng_kb.py # 知识库构建
│ ├── evaluate_online.py # 评估脚本（分类+分割）
│ └── evaluate_segmentation.py # 分割专用评估
├── metrics/ # 指标计算
│ ├── segmentation_metrics.py # 分割指标
│ └── pro_metric.py # PRO指标
├── utils/ # 工具模块
│ └── logger.py # 日志系统
├── visualization/ # 可视化模块
│ └── heatmap_visualizer.py # 热力图可视化
├── log/ # 日志和结果目录
├── run_pipeline.sh # 一键运行脚本
└── requirements.txt # 依赖包列表


## ⚙️ 环境配置

### 1. 安装依赖

```bash
# 创建虚拟环境（可选）
conda create -n dual-manifold python=3.8
conda activate dual-manifold

# 安装PyTorch（根据CUDA版本选择）
pip install torch torchvision torchaudio

# 安装项目依赖
pip install -r requirements.txt

# 安装FAISS（GPU版本）
pip install faiss-gpu

# 其他依赖
pip install scikit-learn pillow matplotlib tqdm pyyaml opencv-python