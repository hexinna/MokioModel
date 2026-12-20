import math
import random
import numpy as np
import torch


# ==================== 训练用的小工具 ====================
# 作用：训练脚本里反复要用、但和模型本身无关的几个小函数，单独放在这里


def get_device():
    # 自动选设备：有 NVIDIA 显卡用 cuda，Mac 用 mps，都没有就用 cpu
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed=42):
    # 固定随机种子：每次运行的随机数都一样，结果可以复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_lr(step, total, lr, warmup_ratio=0.0):
    # 学习率调度：先 warmup 从 0 慢慢升到 lr，再按 cosine 曲线慢慢降到 lr 的 10%
    #   step：当前第几步（从 1 开始）  total：总步数  lr：最大学习率
    warmup = int(warmup_ratio * total)
    if step <= warmup:                                   # 1. warmup 阶段：线性上升
        return lr * step / warmup
    progress = (step - warmup) / max(1, total - warmup)  # 2. 之后：走了多少比例（0 → 1）
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))   # cos 从 1 到 -1，lr 从 lr 降到 0.1*lr


def count_params(model):
    # 统计模型参数量（单位：百万 M）
    return sum(p.numel() for p in model.parameters()) / 1e6
