# CS336 2026 年春季作业 5 · 对齐

完整作业要求见[中文版作业讲义](./cs336_spring2026_assignment5_alignment.html)（[英文原版](./cs336_spring2026_assignment5_alignment.pdf)）。

另有一份完全自愿的[选做补充讲义中文版](./cs336_spring2026_assignment5_supplement_safety_rlhf.html)（[英文原版](./cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)），包括安全对齐、指令微调和基于人类反馈的强化学习（RLHF）。

如发现讲义或代码中的问题，欢迎在 GitHub 提交议题，或发起拉取请求提供修正。

## 配置

本次作业同样使用 `uv` 管理依赖。以下命令在当前作业目录中运行。

1. 先安装 `flash-attn` 以外的包，再安装全部包。`flash-attn` 的安装需要分两步处理。

   ```sh
   uv sync --no-install-package flash-attn
   uv sync
   ```

2. 运行必做部分的单元测试。

   ```sh
   uv run pytest tests/test_grpo.py
   ```

最初所有测试都会因为 `NotImplementedError` 而失败。请补全 [`./tests/adapters.py`](./tests/adapters.py) 中的函数，将自己的实现接入测试。
