# ==================== LoRA 脚本 ====================
# 作用：在 SFT 好的模型上，冻住原模型，只训练 LoRA 的 A、B（约 1% 参数），学一个新领域
# 和 SFT 脚本只有 4 处不同（标了【LoRA】）：
#   1. 从 full_sft 权重开始
#   2. 挂上 LoRA，并冻住原模型（只有 A、B 会更新）
#   3. 优化器只管 LoRA 参数，学习率 1e-4（比 SFT 大，因为参数少、从 0 开始学）
#   4. 只保存 LoRA 的参数（几百 KB）
# 数据格式和 SFT 一样（对话），所以直接用 SFTDataset
# 运行（要在 trainer 文件夹里，并且先有 ../out/full_sft_512.pth）：
#   Mac 上试跑：python train_lora.py --data_path ../dataset/sft_t2t_mini.jsonl --max_samples 64
#   GPU 上完整训练：python train_lora.py（需要先下载 ../dataset/lora_medical.jsonl）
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
from model.model_lora import apply_lora, save_lora              # 【LoRA】
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_device, set_seed, get_lr, count_params


# ---------- 1. 训练设置（可以在命令行里改，比如 --batch_size 16） ----------
parser = argparse.ArgumentParser()
parser.add_argument("--data_path", default="../dataset/lora_medical.jsonl")   # 【LoRA】领域数据（医疗问答）
parser.add_argument("--from_weight", default="../out/full_sft_512.pth")   # 【LoRA】从 SFT 好的模型开始
parser.add_argument("--lora_name", default="lora_medical")     # 【LoRA】存成什么名字
parser.add_argument("--rank", type=int, default=16)            # 【LoRA】A、B 中间的维度 r
parser.add_argument("--out_dir", default="../out")
parser.add_argument("--epochs", type=int, default=10)           # 整个数据集过几遍
parser.add_argument("--batch_size", type=int, default=32)       # 一次喂几条
parser.add_argument("--lr", type=float, default=1e-4)           # 【LoRA】比 SFT 大
parser.add_argument("--warmup_ratio", type=float, default=0.0)  # warmup 占总步数的比例
parser.add_argument("--accum_steps", type=int, default=1)       # 梯度累积：攒几步再更新一次
parser.add_argument("--grad_clip", type=float, default=1.0)     # 梯度裁剪的上限
parser.add_argument("--max_len", type=int, default=340)         # 每条数据的长度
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
model.load_state_dict(torch.load(args.from_weight, map_location="cpu"))   # 【LoRA】加载 SFT 好的权重
model = model.to(device)                                         # 搬到 GPU / mps 上

apply_lora(model, rank=args.rank)                                # 【LoRA】给方阵 Linear 挂上 A、B
for name, p in model.named_parameters():                         # 【LoRA】冻住原模型：
    p.requires_grad = ".lora." in name                           #   名字里有 .lora. 的才训练
lora_params = [p for p in model.parameters() if p.requires_grad]
n_lora = sum(p.numel() for p in lora_params)
print(f"设备: {device}   模型参数: {count_params(model):.1f}M   LoRA 参数: {n_lora / 1e6:.3f}M（{n_lora / sum(p.numel() for p in model.parameters()):.2%}）")

ds = SFTDataset(args.data_path, tok, args.max_len)          # 数据集
if args.max_samples > 0:
    ds = Subset(ds, range(args.max_samples))                     # 只取前 max_samples 条
loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)   # 每次取 batch_size 条，打乱顺序
total_steps = args.epochs * len(loader)
print(f"数据: {len(ds)} 条   每轮 {len(loader)} 步   共 {total_steps} 步")

optimizer = torch.optim.AdamW(lora_params, lr=args.lr)          # 【LoRA】优化器只管 LoRA 参数

# 混合精度：有 NVIDIA 显卡时用 bf16 计算，更快更省显存；Mac / CPU 上用普通的 float32
autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


# ---------- 3. 训练循环 ----------
os.makedirs(args.out_dir, exist_ok=True)
save_path = f"{args.out_dir}/{args.lora_name}_{config.hidden_size}.pth"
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
            torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)          # 梯度裁剪：防止梯度太大
            optimizer.step()                                                    # 更新参数
            optimizer.zero_grad()                                               # 清空梯度，准备下一轮

        # 3.5 打印进度
        if step % args.log_every == 0 or step == total_steps:
            used = time.time() - start
            left = used / step * (total_steps - step) / 60
            print(f"epoch {epoch + 1} | step {step}/{total_steps} | loss {loss.item():.4f} | lr {lr:.6f} | 还剩约 {left:.1f} 分钟")

        # 3.6 定期保存权重
        if step % args.save_every == 0 or step == total_steps:
            save_lora(model, save_path)                                          # 【LoRA】只存 A、B

print(f"训练完成，权重保存在 {save_path}")
