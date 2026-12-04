from __future__ import annotations

import torch



def get_flashattention_autograd_function_pytorch() -> type:
    """
    返回实现 FlashAttention2 的 torch.autograd.Function 子类。
    该类应仅使用标准 PyTorch 运算实现 FlashAttention2，且不使用 Triton。

    Returns:
        类对象。
    """
    # 例如：return MyFlashAttnAutogradFunctionClass
    raise NotImplementedError


def get_flashattention_autograd_function_triton() -> type:
    """
    返回使用 Triton 内核实现 FlashAttention2 的 torch.autograd.Function 子类。
    该类执行的运算应与 get_flashattention_autograd_function_pytorch() 返回的类相同，
    并在前向和反向传播中调用自定义 Triton 内核。

    Returns:
        类对象。
    """
    # 例如：return MyTritonFlashAttentionAutogradFunctionClass
    raise NotImplementedError


def get_ddp(module: torch.nn.Module) -> torch.nn.Module:
    """
    返回用于分布式数据并行训练的 torch.nn.Module 容器，负责广播参数和同步梯度。

    为使通信与反向传播计算重叠，应在反向传播中异步传输已经就绪的梯度。
    每个参数张量的梯度单独通信。

    Args:
        module: torch.nn.Module
            要用 DDP 包装的底层模型。

    Returns:
        DDP 类的实例。
    """
    # 例如：return DDP(module)
    raise NotImplementedError


def ddp_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    在反向传播结束后、执行优化器更新之前运行的代码。

    Args:
        ddp_model: torch.nn.Module
            使用 DDP 包装的模型。
        optimizer: torch.optim.Optimizer
            与该模型配套使用的优化器。
    """
    # 例如：ddp_model.finish_gradient_synchronization()
    raise NotImplementedError


def get_fsdp(module: torch.nn.Module, compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """
    返回用于全分片数据并行训练的 torch.nn.Module 容器，包括权重分片、
    前向和反向传播所需的 all-gather，以及梯度的 reduce-scatter。

    Args:
        module: torch.nn.Module
            要用 FSDP 包装的底层模型。
        compute_dtype: 可选的 torch.dtype
            若提供，在通信和计算前将权重转换为该数据类型，以降低带宽开销。
            主权重仍保留为 fp32。

    Returns:
        FSDP 类的实例。
    """
    # 例如：return FSDP(module, compute_dtype=compute_dtype)
    raise NotImplementedError


def fsdp_on_after_backward(fsdp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """
    在反向传播结束后、执行优化器更新之前运行的代码。

    Args:
        fsdp_model: torch.nn.Module
            使用 FSDP 包装的模型。
        optimizer: torch.optim.Optimizer
            与该模型配套使用的优化器。
    """
    # 例如：fsdp_model.finish_gradient_synchronization()
    raise NotImplementedError


def fsdp_gather_full_params(fsdp_model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """
    对 FSDP 模型的分片参数执行 all-gather，重建完整参数张量。
    副本式参数直接原样返回。

    Args:
        fsdp_model: torch.nn.Module
            使用 FSDP 包装的模型。

    Returns:
        将参数名映射到完整（未分片）张量的状态字典。
    """
    raise NotImplementedError


def get_sharded_optimizer(params, optimizer_cls: type[torch.optim.Optimizer], **kwargs) -> torch.optim.Optimizer:
    """
    返回 torch.optim.Optimizer，在给定参数上对 optimizer_cls 的优化器状态进行分片。

    Arguments:
        params (``Iterable``): 包含 :class:`torch.Tensor` 或 :class:`dict` 的
            ``Iterable``，提供将在各个进程秩之间分片的全部参数。
        optimizer_class (:class:`torch.nn.Optimizer`): 每个进程使用的本地优化器类。
    Keyword arguments:
        kwargs: 转发给优化器构造函数的关键字参数。
    Returns:
        分片优化器的实例。
    """
    raise NotImplementedError
