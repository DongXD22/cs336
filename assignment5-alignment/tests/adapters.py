from __future__ import annotations

import os
from typing import Any, Callable, Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase



def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """对提示和输出字符串分词，并构建与标签对齐的掩码。应答词元对应的值为 1，
    其他词元（提示或填充）对应的值为 0。

    Args:
        prompt_strs: list[str]
            提示字符串列表。
        output_strs: list[str]
            输出字符串列表。
        tokenizer: PreTrainedTokenizer
            用于分词的分词器。

    Returns:
        dict[str, torch.Tensor]。
            设 prompt_and_output_lens 为各样本的提示和输出分词后拼接所得的长度列表。
            返回的字典包含以下键。

            input_ids
                形状为 (batch_size, max(prompt_and_output_lens) - 1) 的 torch.Tensor。
                各提示和输出分词并拼接后，去掉最后一个词元。
            labels
                形状为 (batch_size, max(prompt_and_output_lens) - 1) 的 torch.Tensor。
                将输入 ID 移位，即去掉第一个词元后的输入 ID。
            response_mask
                形状为 (batch_size, max(prompt_and_output_lens) - 1) 的 torch.Tensor。
                与 labels 对齐，表示标签词元是否属于应答。属于应答时为 1，否则为 0。
    """
    raise NotImplementedError


def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    """用因果语言模型计算每个词元在给定前序词元时的条件对数概率。也可返回模型下一词元分布的熵。

    Args:
        model: PreTrainedModel
            用于评分的 HuggingFace 模型，应放在正确的设备上。
            如果不需要计算梯度，则应使用推理模式。
        input_ids: torch.Tensor
            形状为 (batch_size, sequence_length)。分词方法得到的、由提示和应答拼接成的词元。
        labels: torch.Tensor
            形状为 (batch_size, sequence_length)。分词方法得到的标签。
        return_token_entropy: bool
            为 True 时也返回逐词元熵。

    Returns:
        dict[str, torch.Tensor]。
            "log_probs"
                形状为 (batch_size, sequence_length)，条件对数概率 log p_(theta)(x_t | x_(<t))。
            "token_entropy"
                可选，形状为 (batch_size, sequence_length)，每个位置的词元熵。
                仅在 return_token_entropy=True 时返回。
    """
    raise NotImplementedError


def run_compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算一组采样应答的奖励，并返回各奖励组成项的元数据。

    Args:
        reward_fn: Callable[[str, str], dict[str, float]]
            根据标准答案给采样应答打分，返回包含 "reward"、"format_reward" 和
            "answer_reward" 的字典。
        rollout_responses: list[str]
            策略生成的采样应答列表，长度为
            rollout_batch_size = n_prompts_per_rollout_batch * group_size。
        repeated_ground_truths: list[str]
            各样本的标准答案。每个样本的标准答案重复 group_size 次，因此
            列表长度为 rollout_batch_size。

    Returns:
        tuple[torch.Tensor, dict[str, float]]。
            raw_rewards
                形状为 (rollout_batch_size,)，各个采样应答未经归一化的奖励。
            metadata
                要记录的奖励统计量，至少包括采样批次的平均总奖励和平均格式奖励。
    """
    raise NotImplementedError


def run_compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """在每个组内应用指定的基线和归一化方式，计算优势值。

    Args:
        raw_rewards: torch.Tensor
            形状为 (rollout_batch_size,)，每个采样应答未经归一化的奖励。
            rollout_batch_size = n_prompts_per_rollout_batch * group_size。
        group_size: int
            每个问题（组）的应答数。
        baseline: Literal["mean", "none"]
            本题支持 mean，即减去组内平均奖励。后续的 none 表示不减基线。
        advantage_eps: float
            防止归一化时除以零的小常数。
        advantage_normalizer: Literal["std", "none", "mean"]
            本题支持 std，即除以组内标准差。后续的 none 表示不归一化，
            mean 表示除以组内平均奖励。

    Returns:
        tuple[torch.Tensor, dict[str, float]]。
            advantages
                形状为 (rollout_batch_size,)，每个采样应答经过组内归一化的奖励。
            metadata
                自选的其他需记录的统计量，例如奖励的均值、标准差、最大值或最小值。
    """
    raise NotImplementedError


def run_compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算每个词元的策略梯度损失。raw_rewards_or_advantages 可以是原始奖励，也可以是已归一化的优势值。

    Args:
        raw_rewards_or_advantages: torch.Tensor
            形状为 (batch_size,) 或 (batch_size, 1)，每个采样应答对应的标量奖励或优势值。
        policy_log_probs: torch.Tensor
            形状为 (batch_size, sequence_length)，每个词元的对数概率。
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none" 表示不做重要性重加权，"noclip" 表示重加权但不裁剪，
            "grpo" 表示使用 PPO/GRPO 式逐词元重加权与裁剪，
            "gspo" 表示使用 GSPO 式逐序列重加权与裁剪。
        old_log_probs: torch.Tensor | None
            当 importance_reweighting_method 不为 "none" 时必需。
            形状为 (batch_size, sequence_length)。
        cliprange: float | None = None
            裁剪参数 epsilon，当 importance_reweighting_method 为 "grpo" 或 "gspo" 时必需。
        response_mask: torch.Tensor | None = None
            可选的应答词元掩码，形状为 (batch_size, sequence_length)。
            如果 GSPO 实现仅在应答词元上计算序列级对数比率的均值，则此掩码必需。

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]。
            per_token_policy_gradient_loss
                形状为 (batch_size, sequence_length)，逐词元策略梯度损失。
                训练循环会沿批次和序列维度聚合。
            metadata
                底层损失函数返回的统计量，例如各类裁剪比例。
    """
    raise NotImplementedError


def run_aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """按应答掩码和损失归一化策略聚合逐词元策略梯度损失。

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            形状为 (batch_size, sequence_length)，逐词元策略梯度损失。
            训练循环会沿批次和序列维度聚合。
        mask
            形状为 (batch_size, sequence_length) 的 torch.Tensor，表明哪些位置计入损失。
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence" 先对各序列的损失取平均，再对序列取平均。
            "constant" 用常数对总损失进行归一化。
        normalization_constant: int | None = None
            用于除总损失的常数。当 loss_normalization = "constant" 时必需。

    Returns:
        loss: torch.Tensor
            包含平均损失的标量，后续必须能在该损失上调用 backward。
    """
    raise NotImplementedError


def run_grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """使用 gradient_accumulation_steps 个微批次执行前向传播和反向传播。

    Args:
        model: PreTrainedModel
            要训练的 HuggingFace 模型。
        tokenizer: PreTrainedTokenizer
            用于分词的分词器。
        optimizer: Optimizer
            模型的优化器。
        gradient_accumulation_steps: int
            每次优化器更新包含的微批次数。
        max_grad_norm: float | None
            若不为 None，则在调用 optimizer.step() 前将梯度范数裁剪到此上限。
        reward_fn: Callable[[str, str], dict[str, float]]
            根据标准答案给采样应答打分，返回包含 "reward"、"format_reward" 和
            "answer_reward" 的字典。
        repeated_prompts: list[str]
            样本的提示。每个提示重复 group_size 次，因此列表长度为 rollout_batch_size。
        rollout_responses: list[str]
            策略生成的采样应答，列表长度为
            rollout_batch_size = n_prompts_per_rollout_batch * group_size。
        repeated_ground_truths: list[str]
            样本的标准答案。每个答案重复 group_size 次，因此列表长度为 rollout_batch_size。
        group_size: int
            每个问题（组）的应答数。
        baseline: Literal["mean", "none"]
            为 mean 时减去组内平均奖励，为 none 时不减基线。
        advantage_eps: float
            防止归一化时除以零的小常数。
        advantage_normalizer: Literal["std", "none", "mean"]
            为 std 时除以组内标准差，为 none 时不归一化，为 mean 时除以组内平均奖励。
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none" 表示不做重要性重加权，"noclip" 表示重加权但不裁剪，
            "grpo" 表示使用 PPO/GRPO 式逐词元重加权与裁剪，
            "gspo" 表示使用 GSPO 式逐序列重加权与裁剪。
        old_log_probs: torch.Tensor | None
            当 importance_reweighting_method 不为 "none" 时必需。
            形状为 (batch_size, sequence_length)。
        cliprange: float | None = None
            裁剪参数 epsilon，当 importance_reweighting_method 为 "grpo" 或 "gspo" 时必需。
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence" 先对各序列的损失取平均，再对序列取平均。
            "constant" 用在整个训练过程中固定的常数对总损失进行归一化。
        normalization_constant: int | None = None
            用于除总损失的常数。当 loss_normalization = "constant" 时必需。

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]]。
            loss
                标量张量，按梯度累积调整后的批次损失。返回该值以便记录日志。
            metadata
                字典，包含底层损失函数的元数据、裁剪前的梯度范数，以及其他需要记录的统计量。
    """
    raise NotImplementedError


"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""


def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    给定分词器和包含指令微调样本的数据集路径，构造用于语言建模的 PyTorch Dataset。
    将文本打包为固定长度的样本，即所有序列的长度均为 `seq_length`。

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            用于对文本分词和编码的 Transformers 分词器。
        dataset_path: str
            含指令微调样本的文件路径。
        seq_length: int
            每个样本包含的词元数。
        shuffle: bool
            为 true 时，在打包为样本前打乱文档顺序。

    Returns:
        用于语言建模的 PyTorch Dataset。每个样本都是一个字典，键为 "input_ids" 和
        "labels"，二者都是形状为 (seq_length, ) 的张量。"input_ids" 包含语言建模的输入
        词元 ID，"labels" 包含标签词元 ID。
    """
    raise NotImplementedError


def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    给定 PyTorch Dataset，返回可遍历大小为 `batch_size` 的各批次的可迭代对象。
    完整遍历该对象会遍历数据集一轮。

    Args:
        dataset: Dataset
            要从中产生批次的数据集。
        batch_size: int
            每个批次的样本数。
        shuffle: bool
            为 true 时，在分批前打乱样本。

    Returns:
        可迭代的批次集合，每个批次大小为 `batch_size`。
    """
    raise NotImplementedError


def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    给定 MMLU 样本和模型输出，将模型输出解析为预测选项字母，即 'A'、'B'、'C' 或 'D'。
    无法解析出预测选项字母时，返回 None。

    mmlu_example: dict[str, Any]
        存放一个 MMLU 样本的字典，包含以下键。
        - "subject": str，题目所属领域。
        - "question": str，题目文本。
        - "options": list[str]，按顺序存放四个备选答案。
                     第一项对应字母 "A"，第二项对应 "B"，依此类推。
        - "answer": str，正确选项的字母，例如 "A"。
    model_output: str
        模型对该 MMLU 样本的输出。

    Returns:
        能解析预测选项时返回 str（"A"、"B"、"C" 或 "D"），否则返回 None。
    """
    raise NotImplementedError


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    从 GSM8K 的模型输出中取最后一个出现的数字，作为预测的数值答案。

    model_output: str
        模型对一条 GSM8K 样本的输出。

    Returns:
        能解析预测答案时返回包含该数值答案的 str，否则返回 None。
    """
    raise NotImplementedError


def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    给定语言模型（`lm`）及其参考模型 `lm_ref`、两者使用的分词器、DPO 超参数 beta、
    一个提示和与该提示对应的一对应答，计算此样本的 DPO 损失。

    lm: torch.nn.Module
        正在训练的语言模型。
    lm_ref: torch.nn.Module
        参考语言模型。
    tokenizer: PreTrainedTokenizerBase
        两个语言模型共同使用的分词器。
    beta: float
        DPO 的 beta 超参数。
    prompt: str
        此应答偏好对的提示。
    response_chosen: str
        对该提示更受偏好的应答。
    response_rejected: str
        对该提示较不受偏好的应答。

    Returns:
        包含此样本 DPO 损失的 torch.Tensor。
    """
    raise NotImplementedError
