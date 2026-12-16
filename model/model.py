from transformers import PretrainedConfig


class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#继承nn.module类
class RMSNorm(nn.Module):
#__init__初始化
    def __init__(self, dim:int,eps=1e-6):
        super(RMSNorm, self).__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

#_norm
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
#forward
    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x) 
 
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6):
 
    # 计算所有维度位置的频率
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # 不同位置的q,k向量乘不同的m，这里生成0,1,2,...,end-1
    t = torch.arange(end, device=freqs.device)
    # 外积得到(end, dim/2) 第i行对应适用于token位置i的q，k
    freqs = torch.outer(t, freqs).float()
    # 计算cos和sin，并拼接成(end, dim)
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin
 
 
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
 
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed



# ==================== GQA：把 KV 头复制成和 Q 头一样多 ====================
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # x: (batch, seq_len, kv头数, head_dim)
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:  # 头数一样，就是普通 MHA，不用复制
        return x
    return (
        x[:, :, :, None, :]                                          # (bs, slen, kv头, 1, hd)  插一个新维度
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)      # (bs, slen, kv头, n_rep, hd)  每个 kv 头复制 n_rep 份
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)    # (bs, slen, q头数, hd)  合并成 q 的头数
    )


# ==================== Attention（GQA + RoPE + KV Cache） ====================
class Attention(nn.Module):
    def __init__(self, config: MokioMindConfig):
        super().__init__()
        # kv 头数：没设置就等于 q 头数（退化成 MHA）
        self.num_key_value_heads = (
            config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        )
        self.n_local_heads = config.num_attention_heads          # q 头数，默认 8
        self.n_local_kv_heads = self.num_key_value_heads         # kv 头数，默认 2
        self.n_rep = self.n_local_heads // self.n_local_kv_heads # 每个 kv 头被几个 q 头共享，默认 4
        self.head_dim = config.hidden_size // config.num_attention_heads  # 每个头的维度，512/8 = 64
        self.is_causal = True                                    # 因果 mask：只能看前面的 token

        # 4 个线性层（没有 bias）
        self.q_proj = nn.Linear(config.hidden_size, self.n_local_heads * self.head_dim, bias=False)     # 512 -> 8*64
        self.k_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim, bias=False)  # 512 -> 2*64
        self.v_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim, bias=False)  # 512 -> 2*64
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim, config.hidden_size, bias=False)     # 8*64 -> 512

        # QK-Norm：对每个头的 q、k 先做 RMSNorm，让训练更稳（Qwen3 的做法，官方 MiniMind 也用）
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.attn_dropout = nn.Dropout(config.dropout)   # 用在注意力权重上
        self.resid_dropout = nn.Dropout(config.dropout)  # 用在输出上
        self.dropout = config.dropout
        # 能用 PyTorch 自带的高效注意力（flash）就用
        self.flash = hasattr(F, "scaled_dot_product_attention") and config.flash_attention

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # x: (batch, seq_len, hidden)
        bsz, seq_len, _ = x.shape

        # 1. 线性投影得到 q, k, v
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # 2. 拆成多头：(bsz, seq_len, 头数, head_dim)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # 3. QK-Norm
        xq, xk = self.q_norm(xq), self.k_norm(xk)

        # 4. RoPE：只转 q 和 k，v 不转
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # 5. KV Cache：把之前缓存的 k、v 拼在前面（沿 seq_len 维）
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None   # 存的是复制前的 kv（只有 2 个头，省显存）

        # 6. GQA 复制 kv 头，并把"头"换到第 1 维：(bsz, 头数, seq_len, head_dim)
        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        # 7. 计算注意力
        if (
            self.flash
            and seq_len > 1
            and (not self.is_causal or past_key_value is None)
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            # 快速路径：PyTorch 内置，结果和下面手写的一样
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
            )
        else:
            # 手写路径：softmax(Q K^T / sqrt(d) + mask) V
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)  # (bsz, 头, q长度, k长度)
            if self.is_causal:
                # 上三角（不含对角线）填 -inf：不能看未来的 token
                # 只作用在最后 seq_len 列；有 KV Cache 时前面的历史 token 都能看
                scores[:, :, :, -seq_len:] += torch.full(
                    (seq_len, seq_len), float("-inf"), device=scores.device
                ).triu(1)
            if attention_mask is not None:
                # padding mask：attention_mask 里为 0 的位置（填充的 token）加一个很大的负数
                scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv   # (bsz, 头, seq_len, head_dim)

        # 8. 合并多头：(bsz, seq_len, 头*head_dim)，再过输出投影
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv
