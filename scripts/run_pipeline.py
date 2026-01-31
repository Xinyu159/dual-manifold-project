import os
import yaml
import argparse
import subprocess
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time

# 定义数据集配置
DATASETS = {
    "mvtec": {
        "root": "./data/mvtec_ad",
        "config_template": "./configs/mvtec_base.yaml",
        "results_root": "log/results"
    },
    "visa": {
        "root": "./data/visa",
        "config_template": "./configs/visa_base.yaml",
        "results_root": "log/results_visa"
    },
    "btad": {
        "root": "./data/BTech_Dataset_transformed",
        "config_template": "./configs/btad_base.yaml",
        "results_root": "log/results_btad"
    }
}

# 定义流水线步骤 (脚本模块名)
PIPELINE_STEPS = [
    ("Bootstrap", "scripts.zero_shot_bootstrap"),
    ("Build KB", "scripts.build_kng_kb"),
    ("Eval Class", "scripts.evaluate_online"),
    ("Eval Seg", "scripts.evaluate_segmentation")
]


def get_classes(data_root):
    """自动扫描目录获取类别"""
    root = Path(data_root)
    if not root.exists():
        print(f"❌ 错误: 路径不存在 {root}")
        return []
    return sorted([d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith('.')])


def run_pipeline(dataset_name, target_classes=None, skip_bootstrap=False):
    info = DATASETS.get(dataset_name)
    if not info:
        return

    # 1. 准备类别
    available_classes = get_classes(info["root"])
    run_list = [
        c for c in available_classes if c in target_classes] if target_classes else available_classes

    if not run_list:
        print("⚠️ 没有找到要运行的类别")
        return

    print(f"\n🚀 启动全自动流水线: {dataset_name.upper()} (共 {len(run_list)} 类)")

    # 读取模板
    with open(info["config_template"], 'r') as f:
        config_data = yaml.safe_load(f)

    all_results = []
    failed_classes = []

    # 2. 循环运行每个类别
    for cls in tqdm(run_list, desc=f"Pipeline {dataset_name}"):
        print(f"\n{'='*50}")
        print(f"🔹 正在处理类别: {cls}")
        print(f"{'='*50}")

        # --- A. 生成临时配置 ---
        config_data['dataset']['class_name'] = str(cls)
        temp_config_path = f"./configs/temp_{dataset_name}_pipeline.yaml"
        with open(temp_config_path, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False)

        current_metrics = {"class": cls}
        step_failed = False

        # --- B. 依次执行 4 个步骤 ---
        for step_name, script_module in PIPELINE_STEPS:
            # 如果指定跳过 Bootstrap 且当前是 Bootstrap 步骤
            if skip_bootstrap and step_name == "Bootstrap":
                continue

            print(f"   👉 正在执行: {step_name} ...")
            cmd = ["python", "-m", script_module, "--config", temp_config_path]

            # 只有最后一步分割需要 --save_results (可选)
            if step_name == "Eval Seg":
                cmd.append("--save_results")

            try:
                # 运行命令，check=True 表示如果报错立即停止当前类别的后续步骤
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError:
                print(f"❌ {cls} 在步骤 [{step_name}] 失败！跳过该类别后续步骤。")
                failed_classes.append(cls)
                step_failed = True
                break  # 退出步骤循环，处理下一个类别

        if step_failed:
            continue

        # --- C. 收集结果 (读取 JSON) ---
        # 1. 读取分类结果
        cls_json = Path(info["results_root"]) / \
            "classification_only" / f"{str(cls)}_metrics.json"
        if cls_json.exists():
            with open(cls_json, 'r') as f:
                current_metrics.update(json.load(f))

        # 2. 读取分割结果
        seg_json = Path(info["results_root"]) / \
            "segmentation_only" / f"{str(cls)}_metrics.json"
        if seg_json.exists():
            with open(seg_json, 'r') as f:
                current_metrics.update(json.load(f))

        all_results.append(current_metrics)

    # 清理临时文件
    if os.path.exists(temp_config_path):
        os.remove(temp_config_path)

    # 3. 生成汇总大表
    if all_results:
        df = pd.DataFrame(all_results)

        # 确保列顺序：Class -> Classification Metrics -> Segmentation Metrics
        desired_order = ["class", "AUROC-cls", "F1-max-cls", "AP-cls",
                         "AUROC-segm", "F1-max-segm", "AP-segm", "PRO-segm"]
        cols = [c for c in desired_order if c in df.columns] + \
            [c for c in df.columns if c not in desired_order]
        df = df[cols]

        # 排序
        df = df.sort_values(by="class")

        # 计算均值
        mean_row = df.select_dtypes(include=['number']).mean()
        mean_row['class'] = 'Mean'
        df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
        df = df.round(1)

        print(f"\n📊 {dataset_name.upper()} Pipeline Final Summary:")
        print(df.to_string(index=False))

        save_path = Path(info["results_root"]) / \
            f"FINAL_PIPELINE_SUMMARY_{dataset_name}.csv"
        df.to_csv(save_path, index=False)
        print(f"💾 完整汇总表格已保存: {save_path}")

    if failed_classes:
        print(f"\n⚠️ 失败列表: {failed_classes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mvtec",
                        choices=["mvtec", "visa", "btad", "all"])
    parser.add_argument("--classes", nargs="+", help="指定运行类别，例如: bottle cable")
    parser.add_argument("--skip_bootstrap",
                        action="store_true", help="跳过特征提取步骤（如果特征已存在）")

    args = parser.parse_args()

    if args.dataset == "all":
        for ds in ["mvtec", "visa", "btad"]:
            run_pipeline(ds, args.classes, args.skip_bootstrap)
    else:
        run_pipeline(args.dataset, args.classes, args.skip_bootstrap)
