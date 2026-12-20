import json
import random
import torch
from torch.utils.data import Dataset


# ==================== PretrainDataset：预训练数据 ====================
# 作用：把一段段文字，变成 (x, y)
#   {"text": "秋日早晨，清风拂面……"}
#   x：[1, 3530, 1424, ..., 2, 0, 0, 0]           ← bos + 编号 + eos，后面补 pad
#   y：[1, 3530, 1424, ..., 2, -100, -100, -100]  ← pad 的位置是 -100，不算 loss
class PretrainDataset(Dataset):
    def __init__(self, path, tok, max_len=512):
        self.tok = tok              # 分词器
        self.max_len = max_len      # 每条的固定长度
        with open(path, encoding="utf-8") as f:
            self.texts = [json.loads(line)["text"] for line in f]   # 每行取出 "text"

    def __len__(self):
        return len(self.texts)      # 一共几条

    def __getitem__(self, i):
        tok = self.tok
        ids = tok(self.texts[i], add_special_tokens=False).input_ids   # 1. 文字 → 编号
        ids = ids[: self.max_len - 2]                                   # 2. 太长就截断（留 2 个位置给 bos、eos）
        ids = [tok.bos_token_id] + ids + [tok.eos_token_id]             # 3. 前后加 bos、eos
        n_pad = self.max_len - len(ids)                                 # 4. 还差几个
        x = torch.tensor(ids + [tok.pad_token_id] * n_pad)              #    x 补 pad
        y = torch.tensor(ids + [-100] * n_pad)                          #    y 补 -100
        return x, y


# ==================== SFTDataset：对话数据 ====================
# 作用：把一段段对话，变成 (x, y)，并且【只在 assistant 的回答上算 loss】
#   {"conversations": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}
#   → 套模板：<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n你好！<|im_end|>\n
#   y：用户的话、模板符号、pad 都是 -100；只有回答部分保留原编号
class SFTDataset(Dataset):
    def __init__(self, path, tok, max_len=1024):
        self.tok = tok
        self.max_len = max_len
        with open(path, encoding="utf-8") as f:
            self.chats = [json.loads(line)["conversations"] for line in f]   # 每行取出一段对话
        # 回答的开头标记、结尾标记（对应的编号），用来找出哪一段是回答
        self.start = tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids
        self.end = tok("<|im_end|>\n", add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.chats)

    def __getitem__(self, i):
        tok = self.tok
        text = tok.apply_chat_template(self.chats[i], tokenize=False)   # 1. 对话 → 带标记的一整段文字
        if random.random() < 0.8:                                       #    80% 删掉空的思考标签
            text = text.replace("<think>\n\n</think>\n\n", "")
        ids = tok(text, add_special_tokens=False).input_ids[: self.max_len]   # 2. 文字 → 编号，太长截断
        y = self.mask(ids)                                              # 3. 只保留回答部分
        n_pad = self.max_len - len(ids)                                 # 4. 补齐
        x = torch.tensor(ids + [tok.pad_token_id] * n_pad)
        y = torch.tensor(y + [-100] * n_pad)
        return x, y

    def mask(self, ids):
        # 只有回答部分保留原编号，其余都是 -100
        y = [-100] * len(ids)
        s, e = len(self.start), len(self.end)
        i = 0
        while i < len(ids):
            if ids[i : i + s] == self.start:                 # 找到回答的开头
                j = i + s
                while j < len(ids) and ids[j : j + e] != self.end:
                    j += 1                                   # 往后走到结尾标记
                j = min(j + e, len(ids))                     # 结尾标记也要学（学会什么时候停）
                y[i + s : j] = ids[i + s : j]                # 这段是回答，保留
                i = j
            else:
                i += 1
        return y
