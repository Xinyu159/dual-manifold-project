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
        "config_template": "./configs/mvtec.yaml",
        "results_subdir": "log/results/segmentation_only"  # 对应配置文件里的 save_dir
    },
    "visa": {
        "root": "./data/visa",
        "config_template": "./configs/visa.yaml",
        "results_subdir": "log/results_visa/segmentation_only"
    },
    "btad": {
        "root": "./data/BTech_Dataset_transformed",
        "config_template": "./configs/btad.yaml",
        "results_subdir": "log/results_btad/segmentation_only"
    }
}


def get_classes(data_root):
    """自动扫描目录获取类别"""
    root = Path(data_root)
    if not root.exists():
        print(f"❌ 错误: 路径不存在 {root}")
        return []
    return sorted([d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith('.')])


def run_evaluation_and_collect(dataset_name, target_classes=None):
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

    print(f"\n🚀 开始处理 {dataset_name.upper()} 数据集 (共 {len(run_list)} 类)")

    # 读取模板
    with open(info["config_template"], 'r') as f:
        config_data = yaml.safe_load(f)

    # 结果容器
    all_results = []
    failed_classes = []

    # 2. 循环运行
    pbar = tqdm(run_list, desc=f"Evaluating {dataset_name}")
    for cls in pbar:
        pbar.set_postfix({"Class": cls})

        # --- A. 生成临时配置 ---
        config_data['dataset']['class_name'] = str(cls)
        temp_config_path = f"./configs/temp_{dataset_name}_run.yaml"
        with open(temp_config_path, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False)

        # --- B. 运行评估脚本 ---
        # 注意：这里会阻塞直到该类别跑完
        cmd = [
            "python", "-m", "scripts.evaluate_segmentation",
            "--config", temp_config_path
        ]

        try:
            # capture_output=False 让日志直接打印到控制台，方便你看进度
            subprocess.run(cmd, check=True)  # 如果报错会抛出异常

            # --- C. 读取刚刚生成的 JSON 结果 ---
            result_json_path = Path(
                info["results_subdir"]) / f"{str(cls)}_metrics.json"

            if result_json_path.exists():
                with open(result_json_path, 'r') as f:
                    metrics = json.load(f)

                # 添加类别名
                metrics["class"] = cls
                all_results.append(metrics)
            else:
                print(f"⚠️ 未找到结果文件: {result_json_path}")
                failed_classes.append(cls)

        except subprocess.CalledProcessError:
            print(f"❌ {cls} 运行出错")
            failed_classes.append(cls)
        except Exception as e:
            print(f"❌ 未知错误: {e}")
            failed_classes.append(cls)

    # 清理临时文件
    if os.path.exists(temp_config_path):
        os.remove(temp_config_path)

    # 3. 生成汇总表格 (Pandas)
    if all_results:
        df = pd.DataFrame(all_results)

        # 设置 'class' 为第一列
        cols = ['class'] + [c for c in df.columns if c != 'class']
        df = df[cols]

        # 按类别名排序
        df = df.sort_values(by="class")

        # --- 计算 Mean (均值) ---
        mean_row = df.select_dtypes(include=['number']).mean()
        mean_row['class'] = 'Mean'

        # 将 Mean 行添加到最后
        df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)

        # 设置保留小数位 (例如保留1位小数)
        df = df.round(1)

        # --- 打印表格 ---
        print(f"\n📊 {dataset_name.upper()} Final Results Table:")
        print("=" * 60)
        print(df.to_string(index=False))
        print("=" * 60)

        # --- 保存 CSV ---
        save_path = Path(info["results_subdir"]) / \
            f"FINAL_SUMMARY_{dataset_name}.csv"
        df.to_csv(save_path, index=False)
        print(f"💾 汇总表格已保存: {save_path}")

    if failed_classes:
        print(f"\n⚠️ 以下类别运行失败: {failed_classes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["mvtec", "visa", "btad", "all"])
    parser.add_argument("--classes", nargs="+", help="指定运行类别")
    args = parser.parse_args()

    if args.dataset == "all":
        for ds in ["mvtec", "visa", "btad"]:
            run_evaluation_and_collect(ds, args.classes)
    else:
        run_evaluation_and_collect(args.dataset, args.classes)
