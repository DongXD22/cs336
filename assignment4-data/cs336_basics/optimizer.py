from __future__ import annotations

import math


def get_cosine_lr(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """带预热的余弦学习率调度。"""
    # 先线性预热 warmup_iters 步。
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    # 若 it > cosine_cycle_iters，则返回最小学习率。
    if it > cosine_cycle_iters:
        return min_learning_rate
    # 否则按余弦衰减降至最小学习率。
    decay_ratio = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (max_learning_rate - min_learning_rate)
