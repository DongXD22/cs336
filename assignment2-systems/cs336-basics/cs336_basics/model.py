from __future__ import annotations

import json
import logging
import math
import os
import warnings

import einx
import torch
import torch.nn as nn
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

from cs336_basics.nn_utils import softmax

logger = logging.getLogger(__name__)


class Linear(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        """线性层。按输入和输出特征数（fan-in 和 fan-out）用截断正态分布初始化。

        Args:
            d_in: int
                输入特征数。
            d_out: int
                输出特征数。
        """

        super().__init__()
        std = math.sqrt(2 / (d_in + d_out))
        self.weight: Float[Tensor, " d_out d_in"] = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(d_out, d_in), std=std, a=-3 * std, b=3 * std), requires_grad=True
        )

    def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

    def extra_repr(self):
        return f"d_out={self.weight.shape[0]}, d_in={self.weight.shape[1]}"


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        std = 1.0
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(vocab_size, d_model), std=std, a=-3 * std, b=3 * std), requires_grad=True
        )

    def forward(self, token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... d_model"]:
        return self.weight[token_ids, :]

    def extra_repr(self):
        return f"vocab_size={self.weight.shape[0]}, d={self.weight.shape[1]}"


class RMSNorm(nn.Module):
    """
    实现 https://arxiv.org/abs/1910.07467 中公式 4 所描述的均方根层归一化（RMSNorm）。

    Args:
        hidden_size: int
            待归一化的输入维度。
        eps: float, 默认为 1e-5。
            为数值稳定性加在分母上的值。

    Returns:
        形状与输入相同的 FloatTensor。
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        device=None,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device))
        self.eps = eps

    def forward(self, x):
        """
        Args:
            x: 形状为 `(batch_size, *)` 的 FloatTensor。
                要应用均方根层归一化的输入。

        Returns:
            形状与输入相同的 FloatTensor。
        """
        # 注意：实际应用中，很多实现
        # 在这里先把输入升精度为 fp32，
        # 以免求平方时溢出。
        # https://github.com/pytorch/pytorch/issues/66707
        in_dtype = x.dtype

        x = x.to(torch.float32)
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * rms

        return (self.weight * x).to(in_dtype)

    def extra_repr(self):
        return f"hidden_size={self.weight.shape[0]}, eps={self.eps}"


class RotaryEmbedding(nn.Module):
    def __init__(self, context_length: int, dim: int, theta: float = 10000.0):
        super().__init__()
        self.register_buffer(
            "_freq_cis_cache", RotaryEmbedding._init_cache(context_length, dim, theta), persistent=False
        )
        self._freq_cis_cache: Float[Tensor, "2 context_length half_dim"]

    @staticmethod
    def _init_cache(context_length: int, dim: int, theta: float) -> Float[Tensor, " 2 context_length half_dim"]:
        assert dim % 2 == 0

        d = torch.arange(0, dim, 2) / dim
        freqs = torch.tensor(theta) ** -d
        t = torch.arange(context_length)

        freqs = einsum(t, freqs, "t, f -> t f")

        cos, sin = torch.cos(freqs), torch.sin(freqs)
        return torch.stack((cos, sin))

    def forward(
        self, x: Float[Tensor, " ... seq d"], pos_ids: Int[Tensor, " ... seq"] | None
    ) -> Float[Tensor, " ... seq d"]:
        x1, x2 = rearrange(x, "... (half_d xy) -> xy ... half_d", xy=2).unbind(0)

        # 常规写法
        # cos, sin = self._freq_cis_cache[:, pos_ids, :]

        # einx
        if pos_ids is not None:
            cos, sin = einx.get_at("cos_sin [pos] half_dim, ... -> cos_sin ... half_dim", self._freq_cis_cache, pos_ids)
        else:
            seq_len = x.size(-2)
            cos, sin = self._freq_cis_cache[:, :seq_len, :].unbind(0)

        # 对 x 中成对的元素应用二维旋转矩阵
        x1_rot = cos * x1 - sin * x2
        x2_rot = sin * x1 + cos * x2
        # result = einx.id("... x_half, ... x_half -> ... (x_half (1 + 1))", x1_rot, x2_rot).contiguous()
        result = torch.concat((x1_rot, x2_rot), dim=-1)
        return result

    def extra_repr(self):
        return f"context_length={self._freq_cis_cache.shape[0]}, dim/2={self._freq_cis_cache.shape[1]}"


class BasicsTransformerLM(nn.Module):
    """Transformer 语言模型。

    Args:
        vocab_size: int
            待预测的输出词表中的词元数。
        context_length: int
            一次最多可处理的词元数。
        d_model: int
            模型嵌入及各子层输出的维度。
        num_layers: int
            Transformer 层数。
        num_heads: int
            多头注意力的头数。`d_model` 必须能被 `num_heads` 整除。
        d_ff: int
            前馈层的内部维度（见第 3.3 节）。

    Returns:
        形状为 (batch size, sequence_length, vocab_size) 的 FloatTensor，
        包含每个位置的下一词元预测 logits。
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None = 10_000.0,
    ):
        # 保存模型配置，供序列化和反序列化使用
        self.config = {
            k: v for k, v in locals().items() if k != "self" and not (k.startswith("__") and k.endswith("__"))
        }
        super().__init__()
        self.context_length = context_length
        self.d_model = d_model
        self.token_embeddings = Embedding(vocab_size, d_model)
        d_head = d_model // num_heads
        self.positional_encoder = (
            RotaryEmbedding(context_length, d_head, rope_theta) if rope_theta is not None else None
        )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    positional_encoder=self.positional_encoder,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)
        # 共享权重。论文指出，两个嵌入层和
        # softmax 之前的线性变换共享同一权重矩阵。
        # self.lm_head.weight = self.token_embeddings.weight
        # 输出参数数量
        logger.info(f"number of non-embedding parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self) -> int:
        """
        返回模型的参数总数。
        默认统计非嵌入参数，扣除位置嵌入参数。由于参数共享，词元嵌入同时用作最终层的权重，
        因此词元嵌入仍计入参数总数。
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def forward(self, x: Int[Tensor, " ... sequence_length"]) -> Float[Tensor, " ... sequence_length vocab_size"]:
        """
        Args:
            x: 语言建模所用的输入 ID。

        Returns:
            形状为 (batch size, sequence_length, vocab_size) 的 FloatTensor，
            包含每个位置的下一词元预测 logits。
        """
        _, sequence_length = x.size()
        # (batch size, sequence_length, d_model)
        # 注意：论文提到嵌入层会把权重乘以
        # sqrt(d_model)，这里省去了这一步。
        embedded_tokens = self.token_embeddings(x)

        # (batch size, sequence_length, d_model)
        # x = self.positional_encoder(embedded_tokens, positions)
        x = embedded_tokens

        for layer in self.layers:
            # (batch size, sequence_length, d_model)
            x = layer(x)
        # (batch size, sequence_length, d_model)
        x = self.ln_final(x)
        # (batch size, sequence_length, vocab_size)
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ):
        """
        Args:
            x: 形状为 `(1, sequence_length,)` 或 `(sequence_length, )` 的 LongTensor。
                用作生成条件的输入 ID。
            max_new_tokens: int
                最多生成的词元数。
            temperature: float
                生成时使用的温度。
            top_k: int
                若提供，仅从概率最高的 `top_k` 个词元中采样。
            eos_token_id: int
                若提供，生成该 ID 时停止。

        Returns:
            形状为 (max_new_tokens,) 的 LongTensor，包含模型生成的输出。
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        original_sequence_length = x.size(-1)
        for _ in range(max_new_tokens):
            # 若输入超过模型的上下文长度，
            # 取最后 `context_length` 个词元。
            x = x[:, -self.context_length :] if x.size(1) > self.context_length else x
            # 获取模型的 logits
            logits = self.forward(x)
            # 取下一词元对应的 logits
            next_token_logits = logits[:, -1]
            # 进行温度缩放
            temperature_scaled_next_token_logits = next_token_logits / temperature
            # 若指定了 top-k，则保留分数最高的词元
            if top_k:
                topk_values, _ = torch.topk(
                    temperature_scaled_next_token_logits,
                    min(top_k, temperature_scaled_next_token_logits.size(-1)),
                )
                # 取保留结果中第 k 项的分数，屏蔽低于此分数的项。
                threshold = topk_values[:, -1]
                topk_mask = temperature_scaled_next_token_logits < threshold
                temperature_scaled_next_token_logits.masked_fill(topk_mask, float("-inf"))
            next_token_probabilities = softmax(temperature_scaled_next_token_logits, dim=-1)
            next_token_id = torch.multinomial(next_token_probabilities, 1)
            # 遇到 EOS 词元 ID 时结束生成
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
            x = torch.cat((x, next_token_id), dim=-1)
        new_token_ids = x[:, original_sequence_length:]
        return new_token_ids

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str):
        config_path = os.path.join(pretrained_model_path, "model_config.json")
        with open(config_path) as f:
            config = json.load(f)
        model = cls(**config)
        weights_path = os.path.join(pretrained_model_path, "model.pt")
        state_dict = torch.load(weights_path)

        # 移除序列化已编译模型时产生的 _orig_mod. 前缀
        unwanted_prefix = "_orig_mod."
        for k, _ in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        return model


class TransformerBlock(nn.Module):
    """Transformer 的单层实现，见论文第 3.1 节。

    Args:
        d_model: int
            模型嵌入及各子层输出的维度。
        num_heads: int
            多头注意力的头数。`d_model` 必须能被 `num_heads` 整除。
        d_ff: int
            前馈层的内部维度（见第 3.3 节）。

    Returns:
        形状为 `(batch_size, sequence_length, d_model)` 的 FloatTensor。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        positional_encoder: RotaryEmbedding | None,
    ):
        super().__init__()
        self.attn = CausalMultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            positional_encoder=positional_encoder,
        )
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff)
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: 形状为 `(batch_size, sequence_length, d_model)` 的 FloatTensor。
                传入 Transformer 块的输入。

        Returns:
            形状为 `(batch_size, sequence_length, d_model)` 的 FloatTensor。
        """
        # 注意：这里使用前置归一化的 Transformer，
        # 与论文中的原始描述不同。
        # 应用多头自注意力子层
        x_attn = self.attn(self.ln1(x))
        attn_sublayer_output = x + x_attn

        # 应用前馈子层
        x_ffn = self.ffn(self.ln2(attn_sublayer_output))
        ffn_sublayer_output = attn_sublayer_output + x_ffn
        return ffn_sublayer_output


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x):
        return self.w2(silu(self.w1(x)) * self.w3(x))


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """缩放点积注意力，实现 Transformer 论文中的公式 1。

    Args:
        Q: 查询张量，前导维度的数量不限。
        K: 键张量，前导维度与 Q 一致。
        V: 值张量，前导维度与 Q 和 K 一致。
        mask: 可选的掩码，形状为 (..., seq_len, seq_len)。
            掩码为 `False` 的位置会被屏蔽，其注意力分数不参与 softmax 后的概率分配。

    Returns:
        形状为 (..., seq_len, value_dimension) 的 torch.FloatTensor，
        包含对给定键、查询和值张量执行缩放点积注意力的输出。
    """

    d_k = K.shape[-1]
    attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    attention_weights = softmax(attention_scores, dim=-1)  # 沿键的维度计算 softmax

    return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


class CausalMultiHeadSelfAttention(nn.Module):
    """多头自注意力。

    实现 Transformer 论文第 3.2.2 节。将形状为 `(batch_size, sequence_length, d_model)`
    的输入张量投影为查询、键和值，再用它们计算因果多头注意力。

    Args:
        d_model: int
            模型嵌入及各子层输出的维度。
        num_heads: int
            多头注意力的头数。`d_model` 必须能被 `num_heads` 整除。

    Returns:
        形状为 `(batch_size, sequence_length, d_model)` 的张量。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        positional_encoder: RotaryEmbedding | None = None,
    ):
        super().__init__()
        if positional_encoder is None:
            warnings.warn("No positional encoder provided", stacklevel=2)
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads

        self.d_k = d_model // num_heads
        self.d_v = self.d_k

        self.q_proj = Linear(self.d_model, self.num_heads * self.d_k)
        self.k_proj = Linear(self.d_model, self.num_heads * self.d_k)
        self.v_proj = Linear(self.d_model, self.num_heads * self.d_v)

        self.output_proj = Linear(self.num_heads * self.d_v, self.d_model)

        self.positional_encoder: RotaryEmbedding | None = positional_encoder  # RoPE

    def forward(
        self, x: Float[Tensor, " ... seq d_k"], token_positions: Int[Tensor, " ... seq"] | None = None
    ) -> Float[Tensor, " ... seq d_v"]:
        """
        Args:
            x: 进行多头自注意力计算的输入。
            positional_ids: 输入嵌入沿序列维度的位置索引。

        Returns:
            自注意力的输出。
        """
        *batch_dims, sequence_length, d_model = x.size()
        assert d_model == self.d_model

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 沿 Q、K、V 的嵌入维度拆出各注意力头，得到形状 (..., num_heads, seq_len, d_k)。
        Q, K, V = (
            rearrange(X, "... seq (heads d) -> ... heads seq d", heads=self.num_heads)
            for X in (Q, K, V)
        )  # fmt: skip

        if self.positional_encoder is not None:  # 已启用 RoPE
            if token_positions is not None:  # 接收到了显式位置 ID
                # 将词元位置复制给各注意力头
                token_positions = rearrange(token_positions, "... seq -> ... 1 seq")

            Q = self.positional_encoder(Q, token_positions)
            K = self.positional_encoder(K, token_positions)

        # 构造因果掩码
        iota = torch.arange(sequence_length, device=x.device)
        qi = rearrange(iota, "query -> query 1")
        kj = rearrange(iota, "key   -> 1   key")
        causal_mask = qi >= kj  # (query, key)
        causal_mask = causal_mask.__getitem__((None,) * len(batch_dims) + (...,))  # 补上所需的前导维度

        # 形状：(..., num_heads, sequence_length, d_k)
        attn_output = scaled_dot_product_attention(K=K, Q=Q, V=V, mask=causal_mask)

        # 拼接所有头的注意力输出，得到形状
        # (..., sequence_length, num_heads * d_v).
        attn_output = rearrange(attn_output, "batch heads seq d_v -> batch seq (heads d_v)").contiguous()

        # 应用输出投影
        output = self.output_proj(attn_output)
        return output


def silu(x: torch.Tensor):
    return x * torch.sigmoid(x)
