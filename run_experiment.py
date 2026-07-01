"""
实验运行脚本：用于运行k-path GNN实验
"""
import os
import random
import numpy as np
import torch

from dataset import prepare_dataset
from training import run_training_phase, run_testing_phase


def set_seed(seed=42):
    """固定随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def start_exp(config, training_config):
    """启动单个实验"""
    print("\n" + "#" * 40 + f"\n# 开始实验 {training_config['id']}\n" + "#" * 40)
    training_results = run_training_phase(config, training_config)
    test_results = run_testing_phase(config, training_config, training_results)
    return training_results, test_results


# ============== 基础配置 (从 exp.ipynb 迁移) ==============
BASIC_CONFIG = {
    "project_path": "./gnn_k6_50k_new",
    "data_generation": {
        "k": 6,
        "n_nodes_min": 10,
        "n_nodes_max": 30,
        "num_edges_min": 25,
        "num_edges_max": 65,
        "num_train_graphs": 50000,
        "num_val_graphs": 400,
        "embed_rate": 0.0,
        "nocolor": False,
        "input_dim": 6
    },
    "model": {
        "k": 6,
    }
}


# ============== 实验配置 (从 exp.ipynb 迁移: sum_2n) ==============
TRAIN_CONFIG = {
    "id": "sum_2n",
    "learning_rate": 0.002,
    "epochs": 200,
    "batch_size": 1024,
    "frozen_gnn": True,
    "shared": True,
    "hidden_dim_ratio": 2,
    "q": 2048,
    "mlp": False,
    "jk": False,
    "norm": True
}


if __name__ == "__main__":
    # 使用 exp.ipynb 相同的随机种子
    set_seed(1110011)

    # 创建项目目录
    os.makedirs(BASIC_CONFIG["project_path"], exist_ok=True)

    # 准备数据集
    prepare_dataset(BASIC_CONFIG)

    # 运行实验
    print("\n" + "=" * 60)
    print("运行 GNN 训练实验 (sum_2n)")
    print("=" * 60)
    train_results, test_results = start_exp(BASIC_CONFIG, TRAIN_CONFIG)

    print("\n实验完成!")
