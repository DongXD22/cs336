from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO
from multiprocessing import Pool
from collections import Counter, defaultdict
import regex as re


import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    给定 Linear 层的权重，对一批输入计算线性变换。

    Args:
        in_dim (int): 输入维度的大小。
        out_dim (int): 输出维度的大小。
        weights (Float[Tensor, "d_out d_in"]): 用于线性变换的权重。
        in_features (Float[Tensor, "... d_in"]): 要进行变换的张量。

    Returns:
        Float[Tensor, "... d_out"]: 线性层变换后的输出。
    """

    raise NotImplementedError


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

    raise NotImplementedError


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
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    raise NotImplementedError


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
    raise NotImplementedError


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
    该实现应通过一次矩阵乘法同时计算所有注意力头的键、查询和值投影。
    此函数不使用 RoPE。参见 Vaswani 等人（2017）第 3.2.2 节。

    Args:
        d_model (int): 前馈层的输入和输出维度。
        num_heads (int): 多头注意力的头数。
        max_seq_len (int): 若实现使用预缓存，则表示要预缓存的最大序列长度。
        q_proj_weight (Float[Tensor, "d_model d_model"]): Q 投影的权重。
        k_proj_weight (Float[Tensor, "d_model d_model"]): K 投影的权重。
        v_proj_weight (Float[Tensor, "d_model d_model"]): V 投影的权重。
        o_proj_weight (Float[Tensor, "d_model d_model"]): 输出投影的权重。
        in_features (Float[Tensor, "... sequence_length d_model"]): 实现要处理的输入张量。

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: 优化后的批量多头注意力实现
        使用给定 QKV 投影权重和输入特征计算出的输出张量。
    """
    raise NotImplementedError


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
    该实现应通过一次矩阵乘法同时计算所有注意力头的键、查询和值投影。
    此版本的多头注意力应使用 RoPE。RoPE 嵌入维度必须等于单个注意力头的嵌入维度
    （d_model // num_heads）。参见 Vaswani 等人（2017）第 3.2.2 节。

    Args:
        d_model (int): 前馈层的输入和输出维度。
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
    raise NotImplementedError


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
        token_positions (Int[Tensor, "... sequence_length"]): 形状为
            (batch_size, sequence_length) 的词元位置张量。

    Returns:
        Float[Tensor, " ... sequence_length d_k"]: 应用 RoPE 后的张量。
    """
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """给定 RMSNorm 仿射变换的权重，返回对输入特征执行 RMSNorm 的结果。

    Args:
        d_model (int): RMSNorm 的输入维度。
        eps: (float): 为数值稳定性加在分母上的值。
        weights (Float[Tensor, "d_model"]): RMSNorm 的权重。
        in_features (Float[Tensor, "... d_model"]): 要进行 RMSNorm 的输入特征，前导维度任意。

    Returns:
        Float[Tensor,"... d_model"]: 对 `in_features` 应用 RMSNorm 后的张量，形状与 `in_features` 相同。
    """
    raise NotImplementedError


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """对输入张量中的每个元素应用 SiLU，返回计算结果。

    Args:
        in_features(Float[Tensor, "..."]): 要应用 SiLU 的输入特征，形状任意。

    Returns:
        Float[Tensor,"..."]: 逐元素应用 SiLU 后的结果，形状与 `in_features` 相同。
    """
    raise NotImplementedError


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
    raise NotImplementedError


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    对输入张量沿指定的 `dim` 计算 softmax，返回结果。

    Args:
        in_features (Float[Tensor, "..."]): 要进行 softmax 的输入特征，形状任意。
        dim (int): 在 `in_features` 上执行 softmax 的维度。

    Returns:
        Float[Tensor, "..."]: 沿指定 `dim` 做 softmax 归一化后得到的张量，形状与 `in_features` 相同。
    """
    raise NotImplementedError


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """给定输入与目标张量，计算各样本交叉熵损失的平均值。

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] 是第 i 个样本在第 j 个类别上的 logit。
        targets (Int[Tensor, "batch_size"]): 形状为 (batch_size,) 的正确类别索引张量。
            每个值必须在 0 到 `num_classes - 1` 之间。

    Returns:
        Float[Tensor, ""]: 各样本交叉熵损失的平均值。
    """
    raise NotImplementedError


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """裁剪给定参数的合并梯度，使其 L2 范数至多为 max_l2_norm。

    Args:
        parameters (Iterable[torch.nn.Parameter]): 可训练参数的集合。
        max_l2_norm (float): 最大 L2 范数，为正值。

    在原位修改各参数的梯度（parameter.grad）。
    """
    raise NotImplementedError


def get_adamw_cls() -> Any:
    """
    返回实现 AdamW 的 torch.optim.Optimizer。
    """
    raise NotImplementedError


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
        cosine_cycle_iters (int): T_c，余弦退火的迭代次数。

    Returns:
        指定调度下对应迭代的学习率。
    """
    raise NotImplementedError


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
        out (str | os.PathLike | BinaryIO | IO[bytes]): 用于写入模型、优化器和迭代次数的路径或文件类对象。
    """
    raise NotImplementedError


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    读取已序列化的检查点（路径或文件类对象），将其中的状态恢复到指定模型和优化器，
    并返回检查点中保存的迭代次数。

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): 已序列化检查点的路径或文件类对象。
        model (torch.nn.Module): 要恢复状态的模型。
        optimizer (torch.optim.Optimizer): 要恢复状态的优化器。

    Returns:
        int: 之前保存的迭代次数。
    """
    raise NotImplementedError


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, int],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """使用给定的词表、合并规则和特殊词元构造 BPE 分词器。

    Args:
        vocab (dict[int, bytes]): 分词器的词表，将 int（词表中的词元 ID）映射到 bytes（词元字节串）。
        merges (list[tuple[bytes, bytes]]): BPE 合并规则。每项为字节串二元组 (<token1>, <token2>)，
            表示把 <token1> 与 <token2> 合并。规则按生成的先后顺序排列。
        special_tokens (list[str] | None): 分词器使用的特殊词元字符串列表。
            这些字符串始终作为单个词元保留。

    Returns:
        使用给定词表、合并规则和特殊词元的 BPE 分词器。
    """
    raise NotImplementedError


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_chunks: int = 256,
    num_workers: int = 2,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """给定输入语料路径，训练 BPE 分词器并返回其词表和合并规则。

    Args:
        input_path (str | os.PathLike): BPE 分词器训练数据的路径。
        vocab_size (int): 分词器词表的词元总数，含特殊词元。
        special_tokens (list[str]): 要加入分词器词表的特殊词元字符串列表。
            这些字符串始终作为单个词元保留。如果训练数据 `input_path` 中出现这些字符串，
            则按普通字符串处理它们。

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                训练所得词表，将 int（词表中的词元 ID）映射到 bytes（词元字节串）。
            merges:
                BPE 合并规则。每项为字节串二元组 (<token1>, <token2>)，表示把 <token1> 与 <token2> 合并。
                规则按生成的先后顺序排列。
    """
    vocab: dict[int, bytes] = dict()
    merges: list[tuple[bytes, bytes]] = list()
    pattern = '|'.join([re.escape(token) for token in special_tokens])
    END = r'<|endoftext|>'

    for pos, token in enumerate(special_tokens):
        vocab[pos] = token.encode('utf-8')

    for pos in range(256):
        vocab[pos+len(special_tokens)] = bytes([pos])

    cnts: Counter[str] = Counter()
    with open(input_path, 'rb') as f:
        boundaries = find_chunk_boundaries(f, num_chunks, END.encode('utf-8'))
        N = len(boundaries)
        with Pool(processes=min(num_workers,N)) as pool:
            tasks = [(input_path, start, end, pattern)
                     for start, end in zip(boundaries[:-1], boundaries[1:])]
            res = pool.starmap(get_cnt, tasks)

            for cnt in res:
                cnts.update(cnt)

    word_cnts: list[tuple[tuple[bytes, ...], int]] = list()
    for word, cnt in cnts.items():
        word = tuple(
            bytes([value]) for value in word.encode('utf-8')
        )
        word_cnts.append((word, cnt))

    pair_cnts: Counter[tuple[bytes, bytes]] = Counter()
    pair_where: defaultdict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    for pos, it in enumerate(word_cnts):
        word, cnt = it
        for token1, token2 in zip(word, word[1:]):
            pair = (token1, token2)
            pair_cnts[pair] += cnt
            pair_where[pair].add(pos)

    while len(vocab) < vocab_size:

        if len(pair_cnts) <= 0:
            break

        pair, num = max(pair_cnts.items(), key=lambda x: (x[1], x[0]))
        if num <= 0:
            break

        new_index = len(vocab)
        merges.append(pair)
        vocab[new_index] = pair[0]+pair[1]

        for i in pair_where[pair]:
            new_word: list[bytes] = list()

            word, cnt = word_cnts[i]
            pos = 0
            while pos < len(word):
                if pos+1 < len(word) and word[pos:pos+2] == pair:
                    new_word.append(pair[0]+pair[1])
                    pos += 1
                else:
                    new_word.append(word[pos])
                pos += 1

            for token1, token2 in zip(word, word[1:]):
                pair_t = (token1, token2)
                pair_cnts[pair_t] -= cnt

            for token1, token2 in zip(new_word, new_word[1:]):
                pair_t = (token1, token2)
                pair_cnts[pair_t] += cnt
                pair_where[pair_t].add(i)

            word_cnts[i] = (tuple(new_word), cnt)

    return (vocab, merges)


def get_cnt(
    input_path: str | os.PathLike,
    start: int,
    end: int,
    pattern: str
) -> Counter[str]:
    cnt: Counter[str] = Counter()
    with open(input_path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end-start).decode('utf-8', errors="ignore")
        if pattern != "":
            splited = re.split(pattern, chunk)
        else:
            splited = [chunk]

        for text in splited:
            it = re.finditer(PAT, text)
            for word in it:
                cnt[word.group(0)] += 1
    return cnt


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
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # 每次向前读取 4 KB

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # 从估算的边界开始查找
        while True:
            mini_chunk = file.read(mini_chunk_size)  # 读取一个小块

            # 若已到文件末尾，则把边界设在文件末尾
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # 在小块中查找特殊词元
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # 确保边界不重复，得到的块数可能少于 desired_num_chunks
    return sorted(set(chunk_boundaries))
