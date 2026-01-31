# utils/logger.py
"""
日志工具类 - 完全复用已有文件
"""

import logging
import os
import sys
import time
import json
from datetime import datetime


class Logger:
    def __init__(self, log_dir, name="experiment", log_filename=None):
        """
        Args:
            log_dir: 日志保存目录
            name: Logger 的名字
            log_filename: 指定日志文件名，如果不指定则按时间自动生成
        """
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        # 如果不指定文件名，就用 main.log，或者按时间戳生成
        if log_filename is None:
            log_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        self.log_path = os.path.join(self.log_dir, log_filename)

        # 初始化 Python logging
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        # 清除旧的 handlers 防止重复
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        formatter = logging.Formatter(
            '[%(asctime)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 1. 文件 Handler (追加模式)
        fh = logging.FileHandler(self.log_path, mode='a', encoding='utf-8')
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        # 2. 控制台 Handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        self.start_time = time.time()

    def info(self, msg):
        self.logger.info(msg)

    def warning(self, msg):
        self.logger.warning(f"⚠️ {msg}")

    def error(self, msg):
        self.logger.error(f"❌ {msg}")

    def log_config(self, cfg):
        """漂亮地打印配置参数"""
        self.info("=" * 40)
        self.info("🔧 Experiment Configuration:")
        self.info(json.dumps(cfg, indent=4, ensure_ascii=False))
        self.info("=" * 40)

    def log_metrics(self, metrics_dict):
        """记录指标"""
        self.info("-" * 40)
        self.info("📊 Evaluation Metrics:")
        for k, v in metrics_dict.items():
            self.info(f"  {k:<15}: {v:.4f}")
        self.info("-" * 40)

    def finish(self):
        """结束记录，打印总耗时"""
        duration = time.time() - self.start_time
        hours = int(duration // 3600)
        mins = int((duration % 3600) // 60)
        secs = int(duration % 60)
        self.info(
            f"✅ Finished! Total Time: {hours:02d}h {mins:02d}m {secs:02d}s")
        self.info(f"💾 Log saved to: {self.log_path}\n")