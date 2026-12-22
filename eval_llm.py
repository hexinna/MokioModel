# ==================== 推理脚本：和模型聊天 ====================
# 作用：加载训练好的权重，在终端里输入问题，模型一个字一个字地回答
# 运行（要在 mokiomind 文件夹里）：
#   和 SFT 模型聊天：python eval_llm.py
#   看预训练模型续写：python eval_llm.py --weight pretrain
#   加上 LoRA：      python eval_llm.py --lora lora_medical
import argparse
import torch
from transformers import AutoTokenizer, TextStreamer

from model.model import MokioMindConfig, MokioMindForCausalLM
from model.model_lora import apply_lora, load_lora
from trainer.trainer_utils import get_device


# ---------- 1. 设置 ----------
parser = argparse.ArgumentParser()
parser.add_argument("--weight", default="full_sft")        # 用哪个权重：pretrain 或 full_sft
parser.add_argument("--lora", default="")                  # 要不要加 LoRA，比如 lora_medical（空 = 不加）
parser.add_argument("--rank", type=int, default=16)        # LoRA 的 r，必须和训练时（train_lora.py 默认 16）一样
parser.add_argument("--max_new_tokens", type=int, default=512)   # 最多生成几个 token
parser.add_argument("--temperature", type=float, default=0.85)   # 越大越随机
parser.add_argument("--top_p", type=float, default=0.85)
args = parser.parse_args()


# ---------- 2. 加载模型 ----------
device = get_device()
tok = AutoTokenizer.from_pretrained("./model")
config = MokioMindConfig()
model = MokioMindForCausalLM(config)
model.load_state_dict(torch.load(f"./out/{args.weight}_{config.hidden_size}.pth", map_location="cpu"))
if args.lora:                                               # 加 LoRA：先挂上 A、B，再把训练好的 A、B 读进来
    apply_lora(model, rank=args.rank)
    load_lora(model, f"./out/{args.lora}_{config.hidden_size}.pth")
model = model.to(device).eval()                             # eval()：推理模式（不训练）
print(f"已加载 {args.weight}" + (f" + {args.lora}" if args.lora else "") + f"，设备 {device}。输入 exit 退出\n")

streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)   # 生成一个字就打印一个字


# ---------- 3. 聊天循环 ----------
while True:
    question = input("👤: ").strip()
    if question in ("exit", "quit"):
        break

    # 3.1 把问题变成模型认识的格式
    if args.weight == "pretrain":
        text = tok.bos_token + question                     # 预训练模型不会对话，只会接着往下写
    else:                                                   # SFT 模型：套上对话模板
        messages = [{"role": "user", "content": question}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    x = tok(text, return_tensors="pt")

    # 3.2 生成回答
    print("🤖: ", end="")
    with torch.no_grad():                                   # 推理不需要算梯度，省内存
        model.generate(
            inputs=x["input_ids"].to(device),
            attention_mask=x["attention_mask"].to(device),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=tok.eos_token_id,
            streamer=streamer,
        )
    print()
