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
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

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


# ==================== FeedForward（SwiGLU） ====================
class FeedForward(nn.Module):
    def __init__(self, config: MokioMindConfig):
        super().__init__()
        # 1. 算中间维度：Config 里没给就按 LLaMA 的 8/3 倍算，再向上取到 64 的倍数
        if config.intermediate_size is None:
            intermediate_size = int(config.hidden_size * 8 / 3)                  # 512*8/3 → 1365
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)  # → 1408
        # 2. 三个线性层
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 512 → 1408，"开关"路
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)    # 512 → 1408，"内容"路
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)  # 1408 → 512，缩回来
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # x: (bsz, seq_len, 512)
        # down( SiLU(gate(x)) * up(x) )，* 是逐元素相乘
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


# ==================== MiniMindBlock：一层 Transformer ====================
class MokioMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MokioMindConfig):
        super().__init__()
        self.layer_id = layer_id                                                            # 第几层（0~7）
        self.self_attn = Attention(config)                                                  # 交流
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)          # Attention 前的 Norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps) # FFN 前的 Norm
        self.mlp = FeedForward(config)                                                      # 消化（MoE 暂不实现）

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states                                   # 存一份原输入，做残差
        hidden_states, present_key_value = self.self_attn(         # Norm → Attention
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states = hidden_states + residual                   # 残差
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))  # Norm → FFN → 残差
        return hidden_states, present_key_value


# ==================== MokioMindModel：模型主体 ====================
# 作用：把 Embedding + 8 层 Block + 最后的 Norm 串成一条流水线
#   input_ids (bsz, seq) → Embedding → Block×8 → RMSNorm → (bsz, seq, 512)
# 分工：Block 管"一层里面"的事；Model 管"层与层之间"和"所有层都要用"的事
#   - 头：Embedding，把 token 编号变成 512 维向量
#   - 中间：数据依次穿过 8 层 Block（核心）
#   - 尾：最后再做一次 RMSNorm，让输出数值稳定
#   - 公共准备：RoPE 的 cos/sin 算一次、切一次，8 层共用；KV Cache 分发给每层，再收集回来
# 注意：输出还只是每个位置的 512 维向量，变成"对 6400 个词的打分"和算 loss 是 CausalLM 的工作
class MokioMindModel(nn.Module):
    def __init__(self, config: MokioMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)             # 查表：编号 → 512 维向量
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MokioMindBlock(l, config) for l in range(self.num_hidden_layers)])  # 8 层
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)                    # 最后的 Norm
        # RoPE 的 cos/sin：所有位置提前算好一次，8 层共用
        head_dim = config.hidden_size // config.num_attention_heads
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=head_dim, end=config.max_position_embeddings, theta=config.rope_theta)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        past_key_values = past_key_values or [None] * len(self.layers)              # 没有缓存就每层放一个 None
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # 已经处理过几个 token

        hidden_states = self.dropout(self.embed_tokens(input_ids))                  # (bsz, seq) → (bsz, seq, 512)

        # 切出当前这几个位置的 cos/sin
        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length],
        )

        presents = []                                                                # 收集每层新的 KV Cache
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )
            presents.append(present)

        hidden_states = self.norm(hidden_states)
        aux_loss = hidden_states.new_zeros(1).squeeze()    # MoE 的辅助损失，没用 MoE 就是 0（给训练脚本留接口）
        return hidden_states, presents, aux_loss


# ==================== MokioMindForCausalLM：完整语言模型 ====================
# 作用：模型主体 + 输出头（lm_head），把每个位置的 512 维向量变成"对 6400 个词的打分"，并算 loss
#   input_ids (bsz, seq) → MokioMindModel → (bsz, seq, 512) → lm_head → logits (bsz, seq, 6400)
#   训练时传入 labels：logits 和 labels 错开一位，算交叉熵（预测下一个 token）
# 输入输出：
#   训练：input_ids + labels → loss    （拿去反向传播）
#   推理：input_ids          → logits  （取最后一个位置，选下一个字）
# 继承 PreTrainedModel + GenerationMixin：可以用 HF 的 save_pretrained / from_pretrained / generate
class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: MokioMindConfig = None):
        self.config = config or MokioMindConfig()
        super().__init__(self.config)
        self.model = MokioMindModel(self.config)                                             # 主体
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # 输出头：512 → 6400
        self.model.embed_tokens.weight = self.lm_head.weight                                 # 权重共享：Embedding 和 lm_head 用同一个矩阵
        self.post_init()                                                                     # HF 的初始化收尾

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        # 1. 主体：(bsz, seq) → (bsz, seq, 512)
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # 2. 输出头：(bsz, seq, 512) → (bsz, seq, 6400)
        #    logits_to_keep=0 表示所有位置都算；生成时只需要最后一个位置，可以设成 1 省计算
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        # 3. loss：位置 i 的输出去预测第 i+1 个 token，所以错开一位
        loss = None
        if labels is not None:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()      # x 去掉最后一个位置，y 去掉第一个
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)  # label 为 -100 的位置不算
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)

    # ==================== generate：一个字一个字地生成 ====================
    # 作用：给一段开头（prompt），循环"预测下一个字 → 接到后面"，直到遇到结束符 eos 或达到最大长度
    # 每一轮：forward 得到最后一个位置的 6400 个分数 → temperature / top-k / top-p 调整 → 按概率抽一个字
    # 用 KV Cache 加速：第一轮输入整个 prompt（prefill），之后每轮只输入新生成的 1 个字（decode）
    @torch.inference_mode()   # 推理模式：不算梯度，更快更省内存
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50,
                 eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)  # 每条是否已经结束
        if streamer: streamer.put(input_ids.cpu())

        for _ in range(max_new_tokens):
            # 1. 前向：有缓存时只输入还没处理过的新 token
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None

            # 2. 只取最后一个位置的分数 (bsz, 6400)，除以 temperature
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]

            # 3. 重复惩罚：已经出现过的字，分数打折，减少复读
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]
                    logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)

            # 4. top-k：只保留分数最高的 k 个字，其余设成 -inf
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')

            # 5. top-p：按概率从高到低累加，超过 p 之后的字都去掉
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')

            # 6. 选下一个字：采样（按概率抽）或贪心（直接取最大）
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None:   # 已经结束的那条，后面一直补 eos
                next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)

            # 7. 接到后面，更新缓存
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())

            # 8. 所有条都遇到 eos 就停
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break

        if streamer: streamer.end()
        return input_ids
