import logging
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

from .adapters import (
    ddp_on_after_backward,
    get_ddp,
)
from .common import (
    FIXTURES_PATH,
    ToyModel,
    ToyModelWithTiedWeights,
    _cleanup_process_group,
    _setup_process_group,
    validate_ddp_net_equivalence,
)

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("model_class", [ToyModel, ToyModelWithTiedWeights])
def test_DistributedDataParallel(model_class):
    world_size = 2
    mp.spawn(
        _test_DistributedDataParallel,
        args=(world_size, model_class),
        nprocs=world_size,
        join=True,
    )


def _test_DistributedDataParallel(rank: int, world_size: int, model_class: type[torch.nn.Module]):
    # 在 CPU 上使用 gloo 后端
    device = _setup_process_group(rank=rank, world_size=world_size, backend="gloo")
    # 运行测试前等待 barrier，确认每个进程
    # 都已初始化完毕，避免后续测试被跳过并
    # 提前退出时引起偶发失败。
    dist.barrier()

    # 设置种子，使各 rank 使用不同的模型初始状态。
    torch.manual_seed(rank)

    # 创建一个小型示例模型，并移到相应设备上。
    # 这是非并行基线。
    non_parallel_model = model_class().to(device)

    # 创建 DDP 模型。这个模型的权重应
    # 与上面的非并行基线一致。
    ddp_base = deepcopy(non_parallel_model)
    ddp_model = get_ddp(ddp_base)

    # 在 rank 0 上，DDP 模型参数应与
    # 非并行基线完全一致，因为 rank 0 上的参数没有变。
    # 在其他 rank 上，DDP 模型应已同步
    # rank 0 的参数。因此，检查参数是否
    # 不同于本地的初始状态。
    for (non_parallel_param_name, non_parallel_model_parameter), (
        ddp_model_param_name,
        ddp_model_parameter,
    ) in zip(non_parallel_model.named_parameters(), ddp_model.named_parameters()):
        # 此参数初始值为 [2, 2]，预期保持不变。
        is_no_grad_fixed_param = "no_grad_fixed_param" in ddp_model_param_name or "no_grad_fixed_param" in non_parallel_param_name
        if rank == 0 or is_no_grad_fixed_param:
            assert torch.allclose(non_parallel_model_parameter, ddp_model_parameter)
        else:
            assert not torch.allclose(non_parallel_model_parameter, ddp_model_parameter)

    # 确认各 rank 的模型状态一致
    validate_ddp_net_equivalence(ddp_model)

    # 从磁盘加载数据集，确保各 rank 使用
    # 同一个全量数据集。
    # 形状：(20, 10)
    all_x = torch.load(FIXTURES_PATH / "ddp_test_data.pt")
    # 形状：(20, 10)
    all_y = torch.load(FIXTURES_PATH / "ddp_test_labels.pt")

    # 数据集共有 20 个样本，每个 rank 只处理其中 10 个
    assert all_x.size(0) % world_size == 0
    local_bs = int(all_y.size(0) / world_size)

    loss_fn = nn.MSELoss()

    # DDP 模型的优化器
    ddp_optimizer = optim.SGD(ddp_model.parameters(), lr=0.1)
    # 非并行模型的优化器
    non_parallel_optimizer = optim.SGD(non_parallel_model.parameters(), lr=0.1)

    for i in range(5):
        ddp_optimizer.zero_grad()
        non_parallel_optimizer.zero_grad()

        # 用非并行模型处理全量数据，并执行一次梯度更新
        non_parallel_data = all_x.to(device)
        non_parallel_labels = all_y.to(device)
        non_parallel_outputs = non_parallel_model(non_parallel_data)
        non_parallel_loss = loss_fn(non_parallel_outputs, non_parallel_labels)
        non_parallel_loss.backward()
        non_parallel_optimizer.step()

        # 此时，非并行模型的参数应与
        # DDP 模型的参数不同，因为梯度更新
        # 只应用到了非并行模型上。
        if rank == 0:
            for non_parallel_model_parameter, ddp_model_parameter in zip(non_parallel_model.parameters(), ddp_model.parameters()):
                if non_parallel_model_parameter.requires_grad and ddp_model_parameter.requires_grad:
                    # 只有 require_grad 为真的参数会改变
                    assert not torch.allclose(non_parallel_model_parameter, ddp_model_parameter)
                else:
                    # require_grad 为假的参数应保持不变
                    assert torch.allclose(non_parallel_model_parameter, ddp_model_parameter)

        # 非并行模型对全部 20 个样本执行前向传播，
        # DDP 的每个 rank 则只处理 10 个互不重叠的样本。
        # 最终结果应与对全部 20 个样本执行前向传播一致。
        offset = rank * local_bs
        ddp_data = all_x[offset : offset + local_bs, :].to(device)
        ddp_labels = all_y[offset : offset + local_bs, :].to(device)
        ddp_outputs = ddp_model(ddp_data)
        ddp_loss = loss_fn(ddp_outputs, ddp_labels)
        ddp_loss.backward()

        # 运行学生编写的反向传播后、优化器更新前的代码，
        # 例如等待所有 DDP rank 完成梯度同步。
        ddp_on_after_backward(ddp_model, ddp_optimizer)

        ddp_optimizer.step()

        # 此时，非并行模型的参数应与 DDP 模型完全一致
        if rank == 0:
            for non_parallel_model_parameter, ddp_model_parameter in zip(non_parallel_model.parameters(), ddp_model.parameters()):
                assert torch.allclose(non_parallel_model_parameter, ddp_model_parameter)

        # 打乱数据，使下次迭代时各 DDP rank 处理不同的输入。
        # 各 rank 打乱数据时使用相同的种子，确保分到的样本互不重叠。
        torch.manual_seed(42 + i)
        shuffle_idxs = torch.randperm(all_x.size(0))
        all_x = all_x[shuffle_idxs]
        all_y = all_y[shuffle_idxs]

    # 训练结束后，非并行基线和
    # DDP 训练所得模型的权重应一致。
    if rank == 0:
        for non_parallel_model_parameter, ddp_model_parameter in zip(non_parallel_model.parameters(), ddp_model.parameters()):
            assert torch.allclose(non_parallel_model_parameter, ddp_model_parameter)
    _cleanup_process_group()
