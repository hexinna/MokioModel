# ==================== SFT 脚本（全参数微调） ====================
# 作用：在预训练好的模型上，用对话数据接着训练，让模型学会"对话"
# 和预训练脚本只有 3 处不同（标了【SFT】）：
#   1. 数据换成 SFTDataset（只在回答上算 loss）
#   2. 先加载预训练的权重，不从随机开始
#   3. 学习率小很多（5e-4 → 1e-5），只是微调，不能改太猛
# 运行（要在 trainer 文件夹里，并且先有 ../out/pretrain_512.pth）：
#   Mac 上试跑：python train_full_sft.py --max_samples 200
#   GPU 上完整训练：python train_full_sft.py
import os
import sys
import time
import argparse
import torch
from contextlib import nullcontext
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 让下面能 import 上一层文件夹里的代码
from model.model import MokioMindConfig, MokioMindForCausalLM
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_device, set_seed, get_lr, count_params


# ---------- 1. 训练设置（可以在命令行里改，比如 --batch_size 16） ----------
parser = argparse.ArgumentParser()
parser.add_argument("--data_path", default="../dataset/sft_t2t_mini.jsonl")
parser.add_argument("--from_weight", default="../out/pretrain_512.pth")   # 【SFT】从哪个权重开始
parser.add_argument("--out_dir", default="../out")
parser.add_argument("--epochs", type=int, default=2)            # 整个数据集过几遍
parser.add_argument("--batch_size", type=int, default=16)       # 一次喂几条
parser.add_argument("--lr", type=float, default=1e-5)           # 【SFT】学习率小很多
parser.add_argument("--warmup_ratio", type=float, default=0.0)  # warmup 占总步数的比例
parser.add_argument("--accum_steps", type=int, default=1)       # 梯度累积：攒几步再更新一次
parser.add_argument("--grad_clip", type=float, default=1.0)     # 梯度裁剪的上限
parser.add_argument("--max_len", type=int, default=768)         # 对话比较长         # 每条数据的长度
parser.add_argument("--max_samples", type=int, default=0)       # 只用前几条数据（0 = 全部），Mac 上试跑用
parser.add_argument("--log_every", type=int, default=10)        # 每几步打印一次
parser.add_argument("--save_every", type=int, default=1000)     # 每几步保存一次
args = parser.parse_args()


# ---------- 2. 准备：设备、模型、数据、优化器 ----------
set_seed(42)
device = get_device()

tok = AutoTokenizer.from_pretrained("../model")                 # 分词器
config = MokioMindConfig()
model = MokioMindForCausalLM(config)
model.load_state_dict(torch.load(args.from_weight, map_location="cpu"))   # 【SFT】加载预训练好的权重
model = model.to(device)                                         # 搬到 GPU / mps 上
print(f"设备: {device}   模型参数: {count_params(model):.1f}M")

ds = SFTDataset(args.data_path, tok, args.max_len)          # 数据集
if args.max_samples > 0:
    ds = Subset(ds, range(args.max_samples))                     # 只取前 max_samples 条
loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)   # 每次取 batch_size 条，打乱顺序
total_steps = args.epochs * len(loader)
print(f"数据: {len(ds)} 条   每轮 {len(loader)} 步   共 {total_steps} 步")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)    # 优化器：负责根据梯度更新参数

# 混合精度：有 NVIDIA 显卡时用 bf16 计算，更快更省显存；Mac / CPU 上用普通的 float32
autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


# ---------- 3. 训练循环 ----------
os.makedirs(args.out_dir, exist_ok=True)
save_path = f"{args.out_dir}/full_sft_{config.hidden_size}.pth"
model.train()
step = 0
start = time.time()
for epoch in range(args.epochs):
    for x, y in loader:
        step += 1
        x, y = x.to(device), y.to(device)

        # 3.1 设置这一步的学习率（先升后降）
        lr = get_lr(step, total_steps, args.lr, args.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # 3.2 前向：算 loss
        with autocast:
            loss = model(x, labels=y).loss
        # 3.3 反向：算梯度（除以 accum_steps，因为要攒几步的梯度加在一起）
        (loss / args.accum_steps).backward()

        # 3.4 每攒够 accum_steps 步，更新一次参数
        if step % args.accum_steps == 0 or step == total_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)   # 梯度裁剪：防止梯度太大
            optimizer.step()                                                    # 更新参数
            optimizer.zero_grad()                                               # 清空梯度，准备下一轮

        # 3.5 打印进度
        if step % args.log_every == 0 or step == total_steps:
            used = time.time() - start
            left = used / step * (total_steps - step) / 60
            print(f"epoch {epoch + 1} | step {step}/{total_steps} | loss {loss.item():.4f} | lr {lr:.6f} | 还剩约 {left:.1f} 分钟")

        # 3.6 定期保存权重
        if step % args.save_every == 0 or step == total_steps:
            torch.save({k: v.half() for k, v in model.state_dict().items()}, save_path)   # 存成半精度，文件小一半

print(f"训练完成，权重保存在 {save_path}")
