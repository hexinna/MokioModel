import torch
import torch.nn as nn


# ==================== LoRA：低秩适配 ====================
# 作用：原来的 Linear 权重 W 冻住不动，旁边加一条小路 B·A，只训练小路
#   输出 = W·x + B·A·x × scale
#   A：in_dim → rank（压小）    B：rank → out_dim（放大回来）
# 初始化：A 随机，B 全 0 → 刚加上时 B·A·x = 0，模型和原来一模一样
class LoRA(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, alpha=None):
        super().__init__()
        self.A = nn.Linear(in_dim, rank, bias=False)    # 压小：512 → 8
        self.B = nn.Linear(rank, out_dim, bias=False)   # 放大：8 → 512
        self.scale = (alpha or rank) / rank             # 缩放系数 α/r，默认 1
        nn.init.normal_(self.A.weight, std=0.02)        # A：随机小数
        nn.init.zeros_(self.B.weight)                   # B：全 0

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


# ==================== 给模型挂上 LoRA ====================
# 找到模型里所有"方阵"Linear（输入维度 = 输出维度，比如 q_proj、o_proj 都是 512→512），
# 给每个挂一个 LoRA，并把它的 forward 改成：原输出 + LoRA 输出
def apply_lora(model, rank=8):
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            module.lora = LoRA(module.in_features, module.out_features, rank).to(module.weight.device)
            old_forward = module.forward                       # 记住原来的 forward

            def new_forward(x, old=old_forward, lora=module.lora):
                return old(x) + lora(x)                        # W·x + B·A·x

            module.forward = new_forward                       # 换成新的 forward


# ==================== 保存 / 加载 LoRA ====================
# 只存 LoRA 的那一点参数（名字里带 ".lora."），文件很小
def save_lora(model, path):
    state = {k: v for k, v in model.state_dict().items() if ".lora." in k}
    torch.save(state, path)


def load_lora(model, path):
    # strict=False：文件里只有 LoRA 的参数，其他参数不用管
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
