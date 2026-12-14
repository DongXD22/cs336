from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO
from multiprocessing import Pool
from collections import Counter, defaultdict
import regex as re
import heapq
from dataclasses import dataclass
from functools import lru_cache
import math
from collections.abc import Callable, Iterable
from typing import Optional
from torch.optim.optimizer import ParamsT
from collections.abc import Callable
from typing import overload
import random


import numpy.typing as npt
import torch
import pickle
from jaxtyping import Bool, Float, Int
from torch import Tensor
from typing import Self
from tqdm import tqdm
import einops
from shape_extensions import static_jaxtyping
import numpy as np

type TokenPair = tuple[bytes, bytes]

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Linear(torch.nn.Module):

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None,
                 *,
                 init_std: float | None = None,
                 ) -> None:
        super().__init__()
        std = init_std if init_std is not None else (
            2/(in_features+out_features))**0.5
        self.weight = torch.nn.Parameter(
            torch.nn.init.trunc_normal_(
                torch.empty(out_features, in_features,
                            device=device, dtype=dtype),
                mean=0,
                std=std,
                a=-3*std,
                b=3*std
            ))

    def forward(self,
                in_features: Float[Tensor, "... d_in"]
                ) -> Float[Tensor, "... d_out"]:
        return in_features @ self.weight.T


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    给定 Linear 层的权重，对一批输入计算线性变换。

    Args:
        d_in (int): 输入张量最后一维的大小。
        d_out (int): 输出张量最后一维的大小。
        weights (Float[Tensor, "d_out d_in"]): 用于线性变换的权重。
        in_features (Float[Tensor, "... d_in"]): 要进行变换的张量。

    Returns:
        Float[Tensor, "... d_out"]: 线性层变换后的输出。
    """

    layer = Linear(d_in, d_out, weights.device, weights.dtype)
    layer.load_state_dict({"weight": weights})
    return layer.forward(in_features)


class Embedding(torch.nn.Module):

    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
                 ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.nn.init.trunc_normal_(torch.empty(
            num_embeddings,
            embedding_dim,
            device=device,
            dtype=dtype
        ),
            mean=0,
            std=1,
            a=-3,
            b=3
        ))

    def forward(self,
                token_ids: Int[Tensor, "..."]
                ) -> Float[Tensor, "... d_model"]:
        return self.weight[token_ids]


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    给定 Embedding 层的权重，为一批词元 ID 查找嵌入向量。

    Args:
        vocab_size (int): 词表中嵌入向量的数量。
        d_model (int): 嵌入维度。
        weights (Float[Tensor, "vocab_size d_model"]): 用于查找的嵌入矩阵。
        token_ids (Int[Tensor, "..."]): 要在 Embedding 层中查找的词元 ID。

    Returns:
        Float[Tensor, "... d_model"]: Embedding 层返回的一批嵌入向量。
    """

    layer = Embedding(vocab_size, d_model, weights.device, weights.dtype)
    layer.load_state_dict({"weight": weights})
    return layer.forward(token_ids)


@static_jaxtyping("d_ff d_model")
class SwiGLU(torch.nn.Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        result = self.w2(torch.sigmoid(self.w1(x)) * self.w1(x) * self.w3(x))
        return result


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """给定 SwiGLU 网络的权重，返回你的实现使用这些权重计算的输出。

    Args:
        d_model (int): 前馈层的输入和输出维度。
        d_ff (int): SwiGLU 内部向上投影的维度。
        w1_weight (Float[Tensor, "d_ff d_model"]): W1 的权重。
        w2_weight (Float[Tensor, "d_model d_ff"]): W2 的权重。
        w3_weight (Float[Tensor, "d_ff d_model"]): W3 的权重。
        in_features (Float[Tensor, "... d_model"]): 前馈层的输入嵌入。

    Returns:
        Float[Tensor, "... d_model"]: 形状与输入嵌入相同的输出嵌入。
    """
    # 示例：
    # 若状态字典的键与模块匹配，可使用 `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # 也可以手动设置权重
    swiglu = SwiGLU(d_model, d_ff, w1_weight.device, w1_weight.dtype)
    swiglu.load_state_dict({
        "w1.weight": w1_weight,
        "w2.weight": w2_weight,
        "w3.weight": w3_weight,
    })
    return swiglu.forward(in_features)


@static_jaxtyping("queries d_k keys d_v")
def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = Q.shape[-1]
    K_t = einops.rearrange(K, " ... keys d_k -> ... d_k keys")
    s = Q @ K_t / (d_k**0.5)
    if mask is not None:
        s = s.masked_fill(~mask, -torch.inf)
    return softmax(s, -1) @ V


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    给定键（K）、查询（Q）和值（V）张量，返回缩放点积注意力的计算结果。

    Args:
        Q (Float[Tensor, " ... queries d_k"]): 查询张量。
        K (Float[Tensor, " ... keys d_k"]): 键张量。
        V (Float[Tensor, " ... keys d_v"]): 值张量。
        mask (Bool[Tensor, " ... queries keys"] | None): 掩码张量。

    Returns:
        Float[Tensor, " ... queries d_v"]: 缩放点积注意力（SDPA）的输出。
    """
    return scaled_dot_product_attention(Q, K, V, mask)


@static_jaxtyping("sequence_length d_model d_k")
class MultiHeadSelfAttention(torch.nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        rope: RotaryPositionalEmbedding | None = None
    ) -> None:
        super().__init__()
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = rope
        self.num_heads = num_heads

    def forward(
        self,
        x: Float[Tensor, " ... sequence_length d_model"],
        pos: Int[Tensor, " ... sequence_length"] | None = None
    ) -> Float[Tensor, " ... sequence_length d_model"]:
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q_i = einops.rearrange(
            Q,
            "... sequence_length (num_heads d_k) -> ... num_heads sequence_length d_k",
            num_heads=self.num_heads
        )
        K_i = einops.rearrange(
            K,
            "... sequence_length (num_heads d_k) -> ... num_heads sequence_length d_k",
            num_heads=self.num_heads
        )
        V_i = einops.rearrange(
            V,
            "... sequence_length (num_heads d_k) -> ... num_heads sequence_length d_k",
            num_heads=self.num_heads
        )

        if self.rope is not None:
            if pos is None:
                pos = torch.arange(x.shape[-2], device=x.device)
            pos = pos.unsqueeze(-2)
            Q_i = self.rope(Q_i, pos)
            K_i = self.rope(K_i, pos)

        seq_len = Q.shape[-2]
        blocked = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=Q.device),
            diagonal=1,
        )
        mask = ~blocked
        result = scaled_dot_product_attention(Q_i, K_i, V_i, mask)

        result = einops.rearrange(
            result,
            "... num_heads sequence_length d_k->... sequence_length (num_heads d_k)  "
        )

        return self.output_proj(result)


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    给定朴素、逐头实现的多头注意力所使用的键、查询和值投影权重，返回批量实现的输出。
    对查询、键和值分别做一次批量矩阵乘法，每次同时计算所有注意力头对应的投影。
    此函数不使用 RoPE。参见 Vaswani 等人（2017）第 3.2.2 节。

    Args:
        d_model (int): 自注意力层的输入和输出维度。
        num_heads (int): 多头注意力的头数。
        q_proj_weight (Float[Tensor, "d_model d_model"]): Q 投影的权重。
        k_proj_weight (Float[Tensor, "d_model d_model"]): K 投影的权重。
        v_proj_weight (Float[Tensor, "d_model d_model"]): V 投影的权重。
        o_proj_weight (Float[Tensor, "d_model d_model"]): 输出投影的权重。
        in_features (Float[Tensor, "... sequence_length d_model"]): 实现要处理的输入张量。

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: 优化后的批量多头注意力实现
        使用给定 QKV 投影权重和输入特征计算出的输出张量。
    """
    layer = MultiHeadSelfAttention(
        d_model, num_heads, in_features.device, in_features.dtype)
    layer.load_state_dict({
        "q_proj.weight": q_proj_weight,
        "k_proj.weight": k_proj_weight,
        "v_proj.weight": v_proj_weight,
        "output_proj.weight": o_proj_weight,
    })
    return layer.forward(in_features)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    给定朴素、逐头实现的多头注意力所使用的键、查询和值投影权重，返回批量实现的输出。
    对查询、键和值分别做一次批量矩阵乘法，每次同时计算所有注意力头对应的投影。
    此版本的多头注意力应使用 RoPE。RoPE 嵌入维度必须等于单个注意力头的嵌入维度
    （d_model // num_heads）。参见 Vaswani 等人（2017）第 3.2.2 节。

    Args:
        d_model (int): 自注意力层的输入和输出维度。
        num_heads (int): 多头注意力的头数。
        max_seq_len (int): 若实现使用预缓存，则表示要预缓存的最大序列长度。
        theta (float): RoPE 参数。
        q_proj_weight (Float[Tensor, "d_model d_model"]): Q 投影的权重。
        k_proj_weight (Float[Tensor, "d_model d_model"]): K 投影的权重。
        v_proj_weight (Float[Tensor, "d_model d_model"]): V 投影的权重。
        o_proj_weight (Float[Tensor, "d_model d_model"]): 输出投影的权重。
        in_features (Float[Tensor, "... sequence_length d_model"]): 实现要处理的输入张量。
        token_positions (Int[Tensor, " ... sequence_length"] | None): 可选的词元位置张量。

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: 优化后的批量多头注意力实现
        使用给定 QKV 投影权重和输入特征计算出的输出张量。
    """
    d_k = d_model//num_heads
    device, dtype = in_features.device, in_features.dtype
    rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len, device)
    layer = MultiHeadSelfAttention(d_model, num_heads, device, dtype, rope)
    layer.load_state_dict({
        "q_proj.weight": q_proj_weight,
        "k_proj.weight": k_proj_weight,
        "v_proj.weight": v_proj_weight,
        "output_proj.weight": o_proj_weight,
    })
    return layer.forward(in_features, token_positions)


@static_jaxtyping("max_seq_len sequence_length pair_dim d_k")
class RotaryPositionalEmbedding(torch.nn.Module):

    cos_cache: Float[Tensor, "max_seq_len pair_dim"]
    sin_cache: Float[Tensor, "max_seq_len pair_dim"]

    def __init__(self,
                 theta: float,
                 d_k: int,
                 max_seq_len: int,
                 device: torch.device | None = None
                 ) -> None:
        super().__init__()
        cos_cache = torch.tensor([[math.cos(i/theta**((2*k)/d_k))
                                 for k in range(d_k//2)] for i in range(max_seq_len)], device=device)
        sin_cache = torch.tensor([[math.sin(i/theta**((2*k)/d_k))
                                 for k in range(d_k//2)] for i in range(max_seq_len)], device=device)
        self.register_buffer("cos_cache", cos_cache, False)
        self.register_buffer("sin_cache", sin_cache, False)

    def forward(
        self,
        x: Float[Tensor, " ... sequence_length d_k"],
        pos: Int[Tensor, " ... sequence_length"]
    ) -> Float[Tensor, " ... sequence_length d_k"]:
        x_dtype = x.dtype

        cos = self.cos_cache[pos]
        sin = self.sin_cache[pos]
        even = x[..., 0::2]
        odd = x[..., 1::2]

        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos

        pairs = torch.stack((rot_even, rot_odd), dim=-1)
        result = pairs.flatten(start_dim=-2)

        return result.to(x_dtype)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    对给定输入张量应用 RoPE。

    Args:
        d_k (int): 查询或键张量的嵌入维度。
        theta (float): RoPE 参数。
        max_seq_len (int): 若实现使用预缓存，则表示要预缓存的最大序列长度。
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): 要应用 RoPE 的输入张量。
        token_positions (Int[Tensor, "... sequence_length"]): 沿序列轴指定各词元的位置，
            可以带任意数量的前导批次维度。

    Returns:
        Float[Tensor, " ... sequence_length d_k"]: 应用 RoPE 后的张量。
    """
    layer = RotaryPositionalEmbedding(
        theta, d_k, max_seq_len, in_query_or_key.device)
    return layer.forward(in_query_or_key, token_positions)


ARCHITECTURES = ("baseline", "no_norm", "post_norm", "nope", "silu")


class TransformerBlock(torch.nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        architecture: str = "baseline",
    ):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"未知模型架构 {architecture!r}")
        self.architecture = architecture
        d_k = d_model//num_heads
        rope = None if architecture == "nope" else RotaryPositionalEmbedding(theta, d_k, max_seq_len, device)
        self.ln1 = torch.nn.Identity() if architecture == "no_norm" else RMSNorm(d_model, eps, device, dtype)
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, device, dtype, rope)
        self.ln2 = torch.nn.Identity() if architecture == "no_norm" else RMSNorm(d_model, eps, device, dtype)
        if architecture == "silu":
            self.ffn = torch.nn.Sequential(
                Linear(d_model, 4 * d_model, device, dtype),
                torch.nn.SiLU(),
                Linear(4 * d_model, d_model, device, dtype),
            )
        else:
            self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(
        self,
        x: Float[Tensor, " batch sequence_length d_model"]
    ) -> Float[Tensor, " batch sequence_length d_model"]:
        if self.architecture == "post_norm":
            h = self.ln1(x + self.attn(x))
            return self.ln2(h + self.ffn(h))
        h = x+self.attn(self.ln1(x))
        res = h+self.ffn(self.ln2(h))
        return res


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    给定采用前置归一化（pre-norm）的 Transformer 块的权重和输入特征，返回该块的输出。

    此函数应使用 RoPE。具体取决于你的实现，可能只需将相关参数传给 TransformerBlock
    构造函数，也可能需要自行初始化一个 RoPE 类的实例并传入。

    Args:
        d_model (int): Transformer 块的输入维度。
        num_heads (int): 多头注意力的头数。`d_model` 必须能被 `num_heads` 整除。
        d_ff (int): 前馈层的内部维度。
        max_seq_len (int): 若实现使用预缓存，则表示要预缓存的最大序列长度。
        theta (float): RoPE 参数。
        weights (dict[str, Tensor]):
            参考实现的状态字典。键如下。
            - `attn.q_proj.weight`
                所有 `num_heads` 个头的查询投影，形状为 (d_model, d_model)。
                行按形状为 (num_heads, d_k) 的矩阵排列，因此
                `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`。
            - `attn.k_proj.weight`
                所有 `num_heads` 个头的键投影，形状为 (d_model, d_model)。
                行按形状为 (num_heads, d_k) 的矩阵排列，因此
                `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`。
            - `attn.v_proj.weight`
                所有 `num_heads` 个头的值投影，形状为 (d_model, d_model)。
                行按形状为 (num_heads, d_v) 的矩阵排列，因此
                `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`。
            - `attn.output_proj.weight`
                多头自注意力输出投影的权重，形状为 (d_model, d_model)。
            - `ln1.weight`
                Transformer 块中第一个 RMSNorm 仿射变换的权重，形状为 (d_model,)。
            - `ffn.w1.weight`
                前馈网络中第一个线性变换的权重，形状为 (d_ff, d_model)。
            - `ffn.w2.weight`
                前馈网络中第二个线性变换的权重，形状为 (d_model, d_ff)。
            - `ffn.w3.weight`
                前馈网络中第三个线性变换的权重，形状为 (d_ff, d_model)。
            - `ln2.weight`
                Transformer 块中第二个 RMSNorm 仿射变换的权重，形状为 (d_model,)。
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            实现要处理的输入张量。

    Returns:
        Float[Tensor, "batch sequence_length d_model"]: 使用 RoPE 时 Transformer 块对输入特征的输出。
    """
    device, dtype = in_features.device, in_features.dtype
    layer = TransformerBlock(d_model, num_heads, d_ff,
                             max_seq_len, theta, 1e-5, device, dtype)
    layer.load_state_dict(weights)
    return layer.forward(in_features)


class TransformerLM(torch.nn.Module):

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        architecture: str = "baseline",
    ) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"未知模型架构 {architecture!r}")
        self.architecture = architecture
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = torch.nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff,
                             context_length, rope_theta, eps, device, dtype, architecture=architecture)
            for i in range(num_layers)
        ])
        self.ln_final = torch.nn.Identity() if architecture == "no_norm" else RMSNorm(d_model, eps, device, dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(
        self,
        x: Int[Tensor, " batch_size sequence_length"]
    ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """给定 Transformer 语言模型的权重和输入索引，返回对输入索引进行前向传播的结果。

    此函数应使用 RoPE。

    Args:
        vocab_size (int): 待预测的输出词表中的词元数。
        context_length (int): 一次最多可处理的词元数。
        d_model (int): 模型嵌入及各子层输出的维度。
        num_layers (int): Transformer 层数。
        num_heads (int): 多头注意力的头数。`d_model` 必须能被 `num_heads` 整除。
        d_ff (int): 前馈层的内部维度（见第 3.3 节）。
        rope_theta (float): RoPE 的 $\\Theta$ 参数。
        weights (dict[str, Tensor]):
            参考实现的状态字典。{num_layers} 表示 `0` 到 `num_layers - 1` 之间的层索引。
            键如下。
            - `token_embeddings.weight`
                词元嵌入矩阵，形状为 (vocab_size, d_model)。
            - `layers.{num_layers}.attn.q_proj.weight`
                所有 `num_heads` 个头的查询投影，形状为
                (num_heads * (d_model / num_heads), d_model)。
                行按形状为 (num_heads, d_k) 的矩阵排列，因此
                `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.k_proj.weight`
                所有 `num_heads` 个头的键投影，形状为
                (num_heads * (d_model / num_heads), d_model)。
                行按形状为 (num_heads, d_k) 的矩阵排列，因此
                `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.v_proj.weight`
                所有 `num_heads` 个头的值投影，形状为
                (num_heads * (d_model / num_heads), d_model)。
                行按形状为 (num_heads, d_v) 的矩阵排列，因此
                `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.output_proj.weight`
                多头自注意力输出投影的权重，形状为 ((d_model / num_heads) * num_heads, d_model)。
            - `layers.{num_layers}.ln1.weight`
                Transformer 块中第一个 RMSNorm 仿射变换的权重，形状为 (d_model,)。
            - `layers.{num_layers}.ffn.w1.weight`
                前馈网络中第一个线性变换的权重，形状为 (d_ff, d_model)。
            - `layers.{num_layers}.ffn.w2.weight`
                前馈网络中第二个线性变换的权重，形状为 (d_model, d_ff)。
            - `layers.{num_layers}.ffn.w3.weight`
                前馈网络中第三个线性变换的权重，形状为 (d_ff, d_model)。
            - `layers.{num_layers}.ln2.weight`
                Transformer 块中第二个 RMSNorm 仿射变换的权重，形状为 (d_model,)。
            - `ln_final.weight`
                作用于最后一个 Transformer 块输出的 RMSNorm 仿射变换权重，形状为 (d_model,)。
            - `lm_head.weight`
                语言模型输出嵌入的权重，形状为 (vocab_size, d_model)。
        in_indices (Int[Tensor, "batch_size sequence_length"]):
            输入语言模型的索引张量，形状为 (batch_size, sequence_length)，其中
            `sequence_length` 不超过 `context_length`。

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: 每个位置的下一词元预测 logits。
    """
    device, dtype = in_indices.device, weights["token_embeddings.weight"].dtype
    layer = TransformerLM(vocab_size, context_length, d_model,
                          num_layers, num_heads, d_ff, rope_theta, 1e-5, device, dtype)
    layer.load_state_dict(weights)
    return layer(in_indices)


class RMSNorm(torch.nn.Module):

    @static_jaxtyping("batch_size sequence_length d_model")
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.weight = torch.nn.Parameter(torch.ones(
            (d_model), device=device, dtype=dtype))
        self.eps = eps

    @static_jaxtyping("batch_size sequence_length d_model")
    def forward(
        self,
        x: Float[Tensor, "batch_size sequence_length d_model"]
    ) -> Float[Tensor, "batch_size sequence_length d_model"]:
        in_type = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(x.square().sum(-1, keepdim=True) /
                         self.d_model+self.eps)
        result = (x/rms)*self.weight
        return result.to(in_type)


@static_jaxtyping("batch_size sequence_length d_model")
def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """给定 RMSNorm 仿射变换的权重，返回对输入特征执行 RMSNorm 的结果。

    Args:
        d_model (int): RMSNorm 的输入维度。
        eps (float): 求均方根时加在均方值上的数值稳定常数。
        weights (Float[Tensor, "d_model"]): RMSNorm 的权重。
        in_features (Float[Tensor, "... d_model"]): 要进行 RMSNorm 的输入特征，前导维度任意。

    Returns:
        Float[Tensor,"... d_model"]: 对 `in_features` 应用 RMSNorm 后的张量，形状与 `in_features` 相同。
    """
    layer = RMSNorm(d_model, eps, weights.device, weights.dtype)
    layer.load_state_dict({"weight": weights})
    return layer.forward(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """对输入张量中的每个元素应用 SiLU，返回计算结果。

    Args:
        in_features (Float[Tensor, "..."]): 要应用 SiLU 的输入张量，形状任意。

    Returns:
        Float[Tensor,"..."]: 逐元素应用 SiLU 后的结果，形状与 `in_features` 相同。
    """
    return in_features*torch.sigmoid(in_features)


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    N = dataset.shape[0]
    start = np.random.randint(0, N-context_length, batch_size)
    offsets = np.arange(context_length)
    indice = start[:, None]+offsets[None, :]
    t1 = torch.from_numpy(dataset[indice])
    t1 = t1.to(device=device, dtype=torch.long)
    t2 = torch.from_numpy(dataset[indice+1])
    t2 = t2.to(device=device, dtype=torch.long)
    return (t1, t2)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    给定数据集（一维 NumPy 整数数组）、批大小和上下文长度，从中采样语言建模的
    输入序列和对应标签。

    Args:
        dataset (np.array): 存放数据集词元 ID 的一维 NumPy 整数数组。
        batch_size (int): 要采样的批大小。
        context_length (int): 每个采样样本的上下文长度。
        device (str): 用于放置采样得到的输入序列和标签的 PyTorch 设备字符串，例如 'cpu' 或 'cuda:0'。

    Returns:
        由两个形状为 (batch_size, context_length) 的 torch.LongTensor 组成的元组。
        第一项是采样得到的输入序列，第二项是对应的语言建模标签。
    """
    return get_batch(dataset, batch_size, context_length, device)


def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    # 公共平移量在 softmax 的梯度中抵消，避免编译后的低精度反向重算最大值。
    x_max = torch.amax(x.detach(), dim=dim, keepdim=True)
    x = x-x_max
    x_exp = x.exp()
    x_exp_sum = x_exp.sum(dim=dim, keepdim=True)
    return x_exp/x_exp_sum


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    对输入张量沿指定的 `dim` 计算 softmax，返回结果。

    Args:
        in_features (Float[Tensor, "..."]): 要进行 softmax 的输入特征，形状任意。
        dim (int): 在 `in_features` 上执行 softmax 的维度。

    Returns:
        Float[Tensor, "..."]: 沿指定 `dim` 做 softmax 归一化后得到的张量，形状与 `in_features` 相同。
    """
    return softmax(in_features, dim)


def cross_entropy(
    x: Float[Tensor, " batch_size vocab_size"], y: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    x_max = torch.amax(x, dim=-1, keepdim=True)
    x = x-x_max
    x_exp = x.exp()
    x_exp_sum = x_exp.sum(dim=-1, keepdim=True)
    target_logits = x.gather(dim=-1, index=y.unsqueeze(-1))
    l = x_exp_sum.log()-target_logits
    return l.mean()


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """给定输入与目标张量，计算各样本交叉熵损失的平均值。

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] 是第 i 个样本在第 j 个类别上的 logit。
        targets (Int[Tensor, "batch_size"]): 形状为 (batch_size,) 的正确类别索引张量。
            每个值必须在 0 到 `vocab_size - 1` 之间，包含两端。

    Returns:
        Float[Tensor, ""]: 各样本交叉熵损失的平均值。
    """
    return cross_entropy(inputs, targets)


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float
) -> float:

    ps = list(parameters)

    grad_sum = 0.0
    for p in ps:
        if p.grad is not None:
            grad_sum += p.grad.square().sum()

    grad_sum **= 0.5
    scale = max_l2_norm / (grad_sum + 1e-6)

    norm = float(grad_sum)
    if math.isfinite(norm) and norm > max_l2_norm:
        for p in ps:
            if p.grad is not None:
                p.grad.mul_(scale)
    return norm


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """裁剪给定参数的合并梯度，使其 L2 范数至多为 max_l2_norm。

    Args:
        parameters (Iterable[torch.nn.Parameter]): 可训练参数的集合。
        max_l2_norm (float): 最大 L2 范数，为正值。

    在原位修改各参数的梯度（parameter.grad）。
    """
    gradient_clipping(parameters, max_l2_norm)


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue

                state: dict[str, float | int] = self.state[param]
                step = state.get('step', 0) + 1
                m = state.get('m', torch.zeros_like(param))
                v = state.get('v', torch.zeros_like(param))

                lr, betas, eps, weight_decay = group['lr'], group['betas'], group['eps'], group['weight_decay']
                beta1, beta2 = betas
                lr_t = lr*math.sqrt((1-beta2**step))/(1-beta1**step)
                param.data -= lr*weight_decay*param
                m = beta1*m+(1-beta1)*grad
                v = beta2*v+(1-beta2)*grad**2
                param -= lr_t*m/(torch.sqrt(v)+eps)

                state['step'] = step
                state['m'] = m
                state['v'] = v

        return loss


def get_adamw_cls() -> Any:
    """
    返回实现 AdamW 的 torch.optim.Optimizer 子类。
    """
    return AdamW


def get_lr_cosine_schedule(
    t: int,
    alpha_max: float,
    alpha_min: float,
    tw: int,
    tc: int
) -> float:
    if t < tw:
        return t/tw*alpha_max
    elif tw <= t and t <= tc:
        return alpha_min+(1+math.cos(math.pi*(t-tw)/(tc-tw)))*(alpha_max-alpha_min)/2
    else:
        return alpha_min


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    给定带线性预热的余弦学习率衰减调度参数和迭代编号，返回该次迭代的学习率。

    Args:
        it (int): 要查询学习率的迭代编号。
        max_learning_rate (float): alpha_max，带预热的余弦调度中的最大学习率。
        min_learning_rate (float): alpha_min，带预热的余弦调度中的最低（最终）学习率。
        warmup_iters (int): T_w，线性预热的迭代次数。
        cosine_cycle_iters (int): T_c，余弦退火结束时的迭代步数。

    Returns:
        指定调度下对应迭代的学习率。
    """
    return get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
    *,
    save_numpy_rng: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    model_state = model.state_dict()
    opt_state = optimizer.state_dict()
    # 后归一化和 NoPE 的权重形状与基线相同，单靠形状无法识别错误的续训配置。
    if isinstance(model, TransformerLM):
        opt_state["model_architecture"] = model.architecture
    obj: tuple[Any, ...] = (model_state, opt_state, iteration)
    numpy_rng_state = None
    if save_numpy_rng:
        algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
        # 将键数组存成普通整数列表，使检查点可用 weights_only 模式加载。
        numpy_rng_state = (algorithm, keys.tolist(), position, has_gauss, cached_gaussian)
    scaler_state = scaler.state_dict() if scaler is not None else {}
    if scaler_state:
        obj = (*obj, numpy_rng_state, scaler_state)
    elif save_numpy_rng:
        obj = (*obj, numpy_rng_state)
    torch.save(obj, out)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    将模型、优化器和迭代编号序列化到磁盘。

    Args:
        model (torch.nn.Module): 要序列化状态的模型。
        optimizer (torch.optim.Optimizer): 要序列化状态的优化器。
        iteration (int): 已完成的训练迭代次数，需要一并保存。
        out (str | os.PathLike | BinaryIO | IO[bytes]): 用于写入检查点的路径或支持二进制写入的类文件对象。
    """
    save_checkpoint(model, optimizer, iteration, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    restore_numpy_rng: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | None = None,
) -> int:
    model_state, opt_state, iteration, *extra_states = torch.load(src, map_location=map_location)
    if isinstance(model, TransformerLM):
        saved_arch = opt_state.pop("model_architecture", "baseline")
        if saved_arch != model.architecture:
            raise ValueError(f"检查点架构 {saved_arch} 与当前架构 {model.architecture} 不匹配")
    model.load_state_dict(model_state)
    optimizer.load_state_dict(opt_state)
    if restore_numpy_rng and extra_states and extra_states[0] is not None:
        algorithm, keys, position, has_gauss, cached_gaussian = extra_states[0]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    if scaler is not None and scaler.is_enabled() and len(extra_states) > 1:
        scaler.load_state_dict(extra_states[1])
    return iteration


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    读取已序列化的检查点（路径或文件类对象），将其中的状态恢复到指定模型和优化器，
    并返回检查点中保存的迭代次数。

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): 检查点的路径或支持二进制读取的类文件对象。
        model (torch.nn.Module): 要恢复状态的模型。
        optimizer (torch.optim.Optimizer): 要恢复状态的优化器。

    Returns:
        int: 之前保存的迭代次数。
    """
    return load_checkpoint(src, model, optimizer)


class Tokenizer:

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[TokenPair],
        special_tokens: list[str] | None = None
    ) -> None:
        self.vocab = vocab
        self.merges = merges

        self.is_special_tokens = set(special_tokens or [])

        self.special_tokens = sorted(
            special_tokens, key=len, reverse=True
        ) if special_tokens is not None else None

        self.token_to_id = {
            token: token_id for token_id, token in vocab.items()
        }

        if self.special_tokens is not None:
            for special_token in self.special_tokens:
                if special_token.encode('utf-8') not in self.token_to_id:
                    self.vocab[len(self.vocab)] = special_token.encode('utf-8')
                    self.token_to_id[special_token.encode(
                        'utf-8')] = len(self.vocab)-1

        self.merges_rank: dict[TokenPair, int] = {
            pair: rank for rank, pair in enumerate(merges)
        }

        self._cached_encode_pretoken = lru_cache(maxsize=1024)(
            self._encode_pretoken
        )

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None
    ) -> Self:

        with open(vocab_filepath, 'rb') as vocab_file:
            vocab = pickle.load(vocab_file)

        with open(merges_filepath, 'rb') as merges_file:
            merges = pickle.load(merges_file)

        return cls(vocab, merges, special_tokens)

    def _encode_pretoken(
        self,
        text_segment: str
    ) -> list[int]:
        encoded_text = text_segment.encode('utf-8')
        tokens = [bytes([byte_value])
                  for byte_value in list(encoded_text)]

        while True:
            merge_pair: TokenPair | None = None
            rank = len(self.merges)
            for token1, token2 in zip(tokens, tokens[1:]):
                merge = (token1, token2)
                if merge in self.merges_rank and self.merges_rank[merge] < rank:
                    merge_pair = merge
                    rank = self.merges_rank[merge]

            if merge_pair is None:
                break

            merged_tokens: list[bytes] = []
            token_index: int = 0
            while token_index < len(tokens):

                if token_index+1 < len(tokens) \
                        and (tokens[token_index], tokens[token_index + 1]) == merge_pair:
                    merged_tokens.append(merge_pair[0] + merge_pair[1])
                    token_index += 1
                else:
                    merged_tokens.append(tokens[token_index])
                token_index += 1

            tokens = merged_tokens

        return [self.token_to_id[token] for token in tokens]

    def encode(
        self,
        text: str
    ) -> list[int]:

        pattern = '|'.join(re.escape(
            token) for token in self.special_tokens) if self.special_tokens is not None else ""
        pattern = f'({pattern})'
        if pattern != "()":
            text_segments = re.split(pattern, text)
        else:
            text_segments = [text]

        result: list[int] = []

        for segment in text_segments:
            if segment in self.is_special_tokens:
                result.append(self.token_to_id[segment.encode('utf-8')])
                continue

            matches = re.finditer(PAT, segment)
            for match in matches:
                text_segment = match.group(0)
                ids = self._cached_encode_pretoken(text_segment)
                result.extend(ids)

        return result

    def encode_iterable(
        self,
        iterable: Iterable[str]
    ) -> Iterable[int]:

        for text in iterable:
            tmp = self.encode(text)
            yield from tmp

    def decode(
        self,
        ids: list[int]
    ) -> str:
        return b"".join([self.vocab[x] for x in ids]).decode('utf-8', errors='replace')


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[TokenPair],
    special_tokens: list[str] | None = None,
) -> Any:
    """使用给定的词表、合并规则和特殊词元构造 BPE 分词器。

    Args:
        vocab (dict[int, bytes]): 分词器的词表，将 int（词表中的词元 ID）映射到 bytes（词元字节串）。
        merges (list[TokenPair]): BPE 合并规则。每项为字节串二元组 (<token1>, <token2>)，
            表示把 <token1> 与 <token2> 合并。规则按生成的先后顺序排列。
        special_tokens (list[str] | None): 分词器使用的特殊词元字符串列表。
            编码时每个字符串对应一个词元 ID。词表尚未包含的特殊词元会加入词表。

    Returns:
        使用给定词表、合并规则和特殊词元的 BPE 分词器。
    """
    return Tokenizer(vocab, merges, special_tokens)


def generate_text(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    context_length: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> str:
    """从给定文本前缀开始，逐个采样词元并生成续写。

    Args:
        model (TransformerLM): 已加载训练权重的语言模型。输入张量放在模型所在设备上。
        tokenizer (Tokenizer): 与模型训练时使用的词表一致的分词器，词表包含 `<|endoftext|>`。
        prompt (str): 用来引导生成的文本前缀。
        context_length (int): 模型单次接收的最大词元数，可从模型训练配置中读取。
            当已有词元超过此长度时，使用最近的 `context_length` 个词元预测下一词元。
        max_new_tokens (int): 最多生成的新词元数，为非负整数。取 0 时返回空字符串。
        temperature (float): 应用于下一词元 logits 的采样温度，为有限正数。
        top_p (float): 核采样的累计概率阈值，取值范围为 `(0, 1]`。取 1 时使用完整的采样分布。

    Returns:
        str: 从 `prompt` 之后生成的文本。采到 `<|endoftext|>` 或达到长度上限时结束，
            若采到结束词元，返回它之前的续写文本。
    """
    
    ids=tokenizer.encode(prompt)
    ids=ids[-context_length:]
    generated_ids=[]
    for i in range(max_new_tokens):
        ids_t=torch.tensor(ids)
        ids_t=ids_t.unsqueeze(0)
        logits=model(ids_t)[0,-1]/temperature
        probs=softmax(logits.float(),-1)
        if top_p == 1.0:
            next_id = torch.multinomial(probs, num_samples=1).item()
        else:
            sorted_probs, sorted_ids = probs.sort(descending=True)
            cumulative = sorted_probs.cumsum(dim=-1)

            keep = torch.ones_like(sorted_probs, dtype=torch.bool)
            keep[1:] = cumulative[:-1] < top_p

            weights = sorted_probs.masked_fill(~keep, 0.0)
            sampled_rank = torch.multinomial(weights, num_samples=1)
            next_id = sorted_ids[sampled_rank].item()
        if tokenizer.decode([next_id]) == '<|endoftext|>':
            break
        ids.append(next_id)
        generated_ids.append(next_id)
        if len(ids)>context_length:
            ids.pop(0)
    
    return tokenizer.decode(generated_ids)
    
    
        
        

@dataclass(frozen=True)
class HeapEntry:
    count: int
    pair: TokenPair

    def __lt__(self, other: "HeapEntry") -> bool:
        return (self.count, self.pair) > (other.count, other.pair)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_chunks: int = 256,
    num_workers: int = 2,
    **kwargs,
) -> tuple[dict[int, bytes], list[TokenPair]]:
    """给定输入语料路径，训练 BPE 分词器并返回其词表和合并规则。

    Args:
        input_path (str | os.PathLike): BPE 分词器训练数据的路径。
        vocab_size (int): 最终词表大小的上限，包含初始字节词元、合并所得词元和特殊词元。
        special_tokens (list[str]): 要加入分词器词表的特殊词元字符串列表。
            按这些字符串切分训练语料。它们不参与合并频次统计，合并不得跨越这些边界。
            编码时每个特殊词元保留为一个词元。
        num_chunks (int): 并行预切分时请求的文件分块数。
        num_workers (int): 并行预切分使用的工作进程数。

    Returns:
        tuple[dict[int, bytes], list[TokenPair]]:
            vocab:
                训练所得词表，将 int（词表中的词元 ID）映射到 bytes（词元字节串）。
            merges:
                BPE 合并规则。每项为字节串二元组 (<token1>, <token2>)，表示把 <token1> 与 <token2> 合并。
                规则按生成的先后顺序排列。
    """
    vocab: dict[int, bytes] = dict()
    merges: list[TokenPair] = list()
    special_token_pattern = '|'.join(
        [re.escape(token) for token in special_tokens])
    document_separator = r'<|endoftext|>'

    for token_id, special_token in enumerate(special_tokens):
        vocab[token_id] = special_token.encode('utf-8')

    for byte_value in range(256):
        vocab[byte_value + len(special_tokens)] = bytes([byte_value])

    pretoken_counts: Counter[str] = Counter()
    with open(input_path, 'rb') as corpus_file:
        boundaries = find_chunk_boundaries(
            corpus_file, num_chunks, document_separator.encode('utf-8'))
        num_boundaries = len(boundaries)
        with Pool(processes=max(1, min(num_workers, num_boundaries - 1))) as pool:
            chunk_tasks = [(input_path, chunk_start, chunk_end, special_token_pattern)
                           for chunk_start, chunk_end in zip(boundaries[:-1], boundaries[1:])]

            for chunk_counts in tqdm(
                pool.imap_unordered(get_cnt_by_tuple, chunk_tasks),
                total=len(chunk_tasks),
                desc="Pre-tokenizing",
                mininterval=5.0,
            ):

                pretoken_counts.update(chunk_counts)

    single_bytes = [bytes([b]) for b in range(256)]
    weighted_sequences: list[tuple[tuple[bytes, ...], int]] = list()
    for pretoken, frequency in pretoken_counts.items():
        sequence = tuple(
            single_bytes[byte_value] for byte_value in pretoken.encode('utf-8')
        )
        weighted_sequences.append((sequence, frequency))

    del pretoken_counts

    pair_counts: Counter[TokenPair] = Counter()
    sequence_indices_by_pair: defaultdict[TokenPair, set[int]] = defaultdict(
        set)

    for sequence_index, weighted_sequence in enumerate(weighted_sequences):
        sequence, frequency = weighted_sequence
        for left_token, right_token in zip(sequence, sequence[1:]):
            adjacent_pair = (left_token, right_token)
            pair_counts[adjacent_pair] += frequency
            sequence_indices_by_pair[adjacent_pair].add(sequence_index)

    count_heap: list[HeapEntry] = [
        HeapEntry(cnt, pair) for pair, cnt in pair_counts.items()]
    heapq.heapify(count_heap)

    with tqdm(
        total=max(0, vocab_size - len(vocab)),
        desc="BPE Merging",
        mininterval=5.0,
    ) as pbar:
        while len(vocab) < vocab_size:

            if len(pair_counts) <= 0:
                break

            merge_pair: TokenPair | None = None
            while count_heap:
                entry = heapq.heappop(count_heap)
                if entry.pair in pair_counts and entry.count == pair_counts[entry.pair]:
                    merge_pair = entry.pair
                    break
            if merge_pair is None:
                break

            new_token_id = len(vocab)
            merges.append(merge_pair)
            vocab[new_token_id] = merge_pair[0] + merge_pair[1]

            pair_changed_set: set[TokenPair] = set()

            for sequence_index in tuple(sequence_indices_by_pair[merge_pair]):
                merged_sequence: list[bytes] = list()

                sequence, frequency = weighted_sequences[sequence_index]
                token_index = 0
                while token_index < len(sequence):
                    if token_index + 1 < len(sequence) and sequence[token_index:token_index + 2] == merge_pair:
                        merged_sequence.append(merge_pair[0] + merge_pair[1])
                        token_index += 1
                    else:
                        merged_sequence.append(sequence[token_index])
                    token_index += 1

                old_pair_set: set[TokenPair] = set()
                new_pair_set: set[TokenPair] = set()

                for left_token, right_token in zip(sequence, sequence[1:]):
                    old_pair = (left_token, right_token)
                    old_pair_set.add(old_pair)
                    pair_counts[old_pair] -= frequency
                    if pair_counts[old_pair] == 0:
                        pair_counts.pop(old_pair)

                for left_token, right_token in zip(merged_sequence, merged_sequence[1:]):
                    new_pair = (left_token, right_token)
                    new_pair_set.add(new_pair)
                    pair_counts[new_pair] += frequency

                for old_pair in old_pair_set:
                    if old_pair not in new_pair_set:
                        sequence_indices_by_pair[old_pair].discard(
                            sequence_index)
                        if len(sequence_indices_by_pair[old_pair]) == 0:
                            sequence_indices_by_pair.pop(old_pair)

                for new_pair in new_pair_set:
                    if new_pair not in old_pair_set:
                        sequence_indices_by_pair[new_pair].add(sequence_index)

                weighted_sequences[sequence_index] = (
                    tuple(merged_sequence), frequency)
                pair_changed_set.update(old_pair_set)
                pair_changed_set.update(new_pair_set)

            for pair in pair_changed_set:
                if pair in pair_counts:
                    heapq.heappush(count_heap, HeapEntry(
                        pair_counts[pair], pair))

            pbar.update(1)
    return (vocab, merges)


def get_cnt_by_tuple(
    tmp: tuple[str | os.PathLike, int, int, str]
) -> Counter[str]:
    return get_cnt(tmp[0], tmp[1], tmp[2], tmp[3])


def get_cnt(
    input_path: str | os.PathLike,
    start: int,
    end: int,
    pattern: str
) -> Counter[str]:
    pretoken_counts: Counter[str] = Counter()
    with open(input_path, 'rb') as corpus_file:
        corpus_file.seek(start)
        chunk_text = corpus_file.read(
            end - start).decode('utf-8', errors="ignore")
        if pattern != "":
            text_segments = re.split(pattern, chunk_text)
        else:
            text_segments = [chunk_text]

        for segment in text_segments:
            matches = re.finditer(PAT, segment)
            for match in matches:
                pretoken_counts[match.group(0)] += 1
    return pretoken_counts


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    将文件分成可以独立计数的块。
    如果分块边界重合，返回的块数可能少于请求的块数。
    """
    assert isinstance(split_special_token,
                      bytes), "Must represent special token as a bytestring"

    # 获取文件总大小（字节）
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # 先估算一组等间隔的分块边界
    # 每个块从前一个边界开始，不含结束边界
    chunk_boundaries = [
        chunk_index * chunk_size for chunk_index in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    scan_block_size = 4096  # 每次向前读取 4 KB

    for boundary_index in range(1, len(chunk_boundaries) - 1):
        scan_position = chunk_boundaries[boundary_index]
        file.seek(scan_position)  # 从估算的边界开始查找
        while True:
            scan_block = file.read(scan_block_size)  # 读取一个小块

            # 若已到文件末尾，则把边界设在文件末尾
            if scan_block == b"":
                chunk_boundaries[boundary_index] = file_size
                break

            # 在小块中查找特殊词元
            separator_offset = scan_block.find(split_special_token)
            if separator_offset != -1:
                chunk_boundaries[boundary_index] = scan_position + \
                    separator_offset
                break
            scan_position += scan_block_size

    # 确保边界不重复，得到的块数可能少于 desired_num_chunks
    return sorted(set(chunk_boundaries))


