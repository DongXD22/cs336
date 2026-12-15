"""Assignment 1 的训练配置、数据加载、日志和检查点辅助函数。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from importlib import import_module
from os import environ
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, get_type_hints
from uuid import uuid4

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

if TYPE_CHECKING:
    from torch import device, dtype
    from torch.amp import GradScaler
    from torch.nn import Module
    from torch.optim import Optimizer

    from tests.adapters import AdamW, TransformerLM


CONFIG_DIR = Path(__file__).resolve().with_name("configs")
DEFAULT_CONFIG_PATH = CONFIG_DIR / "tinystories.json"
QUEUE_PATH = CONFIG_DIR.parent / "queue.json"
METRICS_COLUMNS = ("step", "learning_rate", "elapsed_seconds", "train_loss", "val_loss")
AMP_DTYPES = ("auto", "bfloat16", "float16", "float32")


total_seconds = defaultdict(float)
call_counts = Counter()


@contextmanager
def timed(name: str, step_seconds: dict[str, float] | None = None) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        total_seconds[name] += elapsed
        call_counts[name] += 1
        if step_seconds is not None:
            step_seconds[name] = step_seconds.get(name, 0.0) + elapsed


@dataclass(frozen=True)
class TrainingConfig:
    vocab_size: int
    context_length: int
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    rope_theta: float
    norm_eps: float

    device: str
    seed: int
    token_dtype: str
    batch_size: int
    max_steps: int
    max_learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    beta1: float
    beta2: float
    adam_eps: float
    weight_decay: float
    max_grad_norm: float

    eval_interval: int
    eval_batches: int
    log_interval: int
    log_path: Path
    save_interval: int
    checkpoint_path: Path
    train_data: Path | None = None
    valid_data: Path | None = None
    resume_from: Path | None = None
    amp_dtype: str = "auto"
    compile_model: bool = True
    architecture: str = "baseline"
    gradient_accumulation_steps: int = 1


def _read_config(path: Path) -> dict[str, str | int | float | bool]:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{path} 的顶层必须是 JSON 对象")
    for name, value in config.items():
        if type(value) not in (str, int, float, bool):
            raise ValueError(f"{path} 中的 {name} 必须是字符串、数字或布尔值")
    return config


def load_config(path: Path = DEFAULT_CONFIG_PATH, *, independent_run: bool = False) -> TrainingConfig:
    """加载 JSON 配置，其他配置文件可覆盖默认 JSON 中的部分字段。"""
    raw = _read_config(DEFAULT_CONFIG_PATH)
    if path.resolve() != DEFAULT_CONFIG_PATH:
        overrides = _read_config(path)
        if independent_run:
            if (
                "vocab_size" in overrides
                and "vocab_size" in raw
                and int(str(overrides["vocab_size"])) != int(str(raw["vocab_size"]))
                and not {"train_data", "valid_data"}.issubset(overrides)
            ):
                raise ValueError("修改词表大小的配置需显式指定 train_data 和 valid_data")
            raw.pop("resume_from", None)
            for name in ("log_path", "checkpoint_path"):
                if name in raw and name not in overrides:
                    output_path = Path(str(raw[name]))
                    overrides[name] = str(output_path.with_stem(f"{output_path.stem}-{path.stem}"))
        raw.update(overrides)

    converters = get_type_hints(TrainingConfig)
    optional_paths = {"train_data", "valid_data", "resume_from"}
    for name in optional_paths:
        converters[name] = Path

    values = {}
    for name, value in raw.items():
        if name not in converters:
            raise ValueError(f"未知配置项 {name!r}")
        converter = converters[name]
        if converter is bool:
            if not isinstance(value, bool):
                raise ValueError(f"配置项 {name!r} 必须是 JSON 布尔值 true 或 false")
            values[name] = value
            continue
        if isinstance(value, bool):
            raise ValueError(f"配置项 {name!r} 不接受布尔值")
        try:
            converted = converter(str(value))
        except ValueError as exc:
            raise ValueError(f"配置项 {name!r} 的值无效：{value!r}") from exc
        if converter is int and name not in {"seed", "warmup_steps"} and converted <= 0:
            raise ValueError(f"配置项 {name!r} 必须是正整数")
        values[name] = converted

    defaults = optional_paths | {"warmup_steps", "amp_dtype", "compile_model", "architecture", "gradient_accumulation_steps"}
    missing = sorted(converters.keys() - values.keys() - defaults)
    if missing:
        raise ValueError(f"缺少配置项：{', '.join(missing)}")
    values.setdefault("warmup_steps", min(500, values["max_steps"] // 20))
    config = TrainingConfig(**values)
    from tests.adapters import ARCHITECTURES

    if config.architecture not in ARCHITECTURES:
        raise ValueError(f"architecture 必须是 {', '.join(ARCHITECTURES)} 之一")
    if config.architecture == "silu":
        config = replace(config, d_ff=4 * config.d_model)
    if config.amp_dtype not in AMP_DTYPES:
        raise ValueError(f"amp_dtype 必须是 {', '.join(AMP_DTYPES)} 之一")
    if (config.train_data is None) != (config.valid_data is None):
        raise ValueError("train_data 和 valid_data 必须同时指定")
    if config.d_model % config.num_heads or (config.d_model // config.num_heads) % 2:
        raise ValueError("d_model 必须是 num_heads 的倍数，且每个注意力头的维数必须是偶数")
    if not 0 <= config.warmup_steps < config.max_steps:
        raise ValueError("warmup_steps 必须大于等于 0 且小于 max_steps")
    if not 0 <= config.min_learning_rate <= config.max_learning_rate < float("inf"):
        raise ValueError(
            "学习率必须是有限值，并满足 0 ≤ min_learning_rate ≤ max_learning_rate")
    if not config.max_grad_norm >= 0:
        raise ValueError("max_grad_norm 必须大于等于 0")
    return config


def create_model(config: TrainingConfig) -> TransformerLM:
    """在配置指定的设备上初始化 Transformer 语言模型。"""
    import torch

    from tests.adapters import TransformerLM

    return TransformerLM(
        architecture=config.architecture,
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        d_model=config.d_model,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        rope_theta=config.rope_theta,
        eps=config.norm_eps,
        device=torch.device(config.device),
        dtype=torch.float32,
    )


def create_optimizer(config: TrainingConfig, model: Module) -> AdamW:
    """用训练配置中的超参数初始化模型的 AdamW 优化器。"""
    from tests.adapters import AdamW

    return AdamW(
        model.parameters(),
        lr=config.max_learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
    )


def resolve_amp_dtype(target_device: device, precision: str) -> dtype | None:
    """选择 autocast 的计算精度。返回 None 时使用 FP32。"""
    import torch

    if precision == "float32":
        return None
    if target_device.type == "cuda":
        if precision == "float16":
            return torch.float16
        with torch.cuda.device(target_device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.bfloat16
        if precision == "auto":
            return torch.float16
        raise ValueError(f"{target_device} 不支持原生 bfloat16，请选择 auto 或 float16")
    if precision == "auto":
        return None
    if target_device.type == "cpu" and precision == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"{target_device} 不支持此训练脚本的 {precision} 模式")


def update_learning_rate(config: TrainingConfig, optimizer: Optimizer, step: int) -> float:
    """设置下一批的学习率，step 是已经完成的训练步数（不含单独的微批）。"""
    from tests.adapters import get_lr_cosine_schedule

    if step < 0:
        raise ValueError("step 必须大于等于 0")
    learning_rate = get_lr_cosine_schedule(
        t=step,
        alpha_max=config.max_learning_rate,
        alpha_min=config.min_learning_rate,
        tw=config.warmup_steps,
        tc=config.max_steps,
    )
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return learning_rate


def load_token_dataset(path: Path, context_length: int, token_dtype: str = "uint16") -> npt.NDArray:
    """以只读方式映射一维 token ID 文件。裸二进制的 dtype 要与写入时一致。"""
    if path.suffix.lower() == ".npy":
        dataset = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        dtype = np.dtype(token_dtype)
        if dtype.kind not in ("i", "u"):
            raise ValueError("裸二进制的 token dtype 必须是整数类型")
        dataset = np.memmap(path, dtype=dtype, mode="r")

    if not isinstance(dataset, np.ndarray) or dataset.ndim != 1 or dataset.dtype.kind not in ("i", "u"):
        raise ValueError(f"{path} 必须是一维整数 token ID 数组")
    if dataset.size <= context_length:
        raise ValueError(
            f"{path} 至少需要 {context_length + 1} 个 token，实际有 {dataset.size} 个")
    return dataset


def append_metrics(
    path: Path,
    *,
    step: int,
    learning_rate: float,
    elapsed_seconds: float,
    train_loss: float | None = None,
    val_loss: float | None = None,
) -> None:
    """追加一条 CSV 记录。step 是已经完成的训练步数（不含单独的微批）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(METRICS_COLUMNS)
        writer.writerow((step, learning_rate, elapsed_seconds, train_loss, val_loss))


def prepare_metrics_log(path: Path, resume_step: int | None) -> float:
    """读取检查点步数对应的累计耗时，并准备可继续追加的 CSV。"""
    if not path.exists() or path.stat().st_size == 0:
        return 0.0

    retained_rows: list[dict[str, str]] = []
    elapsed_before_resume = 0.0
    if resume_step is not None:
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            columns = tuple(reader.fieldnames or ())
            rows = list(reader) if sorted(columns) == sorted(METRICS_COLUMNS) else []

        last_step = -1
        for row in rows:
            if len(row) != len(METRICS_COLUMNS) or any(value is None for value in row.values()):
                break
            try:
                step = int(row["step"])
                elapsed = float(row["elapsed_seconds"])
            except (TypeError, ValueError):
                break
            if not last_step < step <= resume_step or not elapsed_before_resume <= elapsed < math.inf:
                break
            retained_rows.append(row)
            last_step = step
            elapsed_before_resume = elapsed

        if last_step == resume_step:
            if len(retained_rows) == len(rows) and columns == METRICS_COLUMNS:
                return elapsed_before_resume
        else:
            retained_rows.clear()
            elapsed_before_resume = 0.0

    # 保留原日志，再将当前日志切回与检查点一致的进度。
    with TemporaryDirectory(prefix=".metrics-", dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        with temporary_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=METRICS_COLUMNS)
            writer.writeheader()
            writer.writerows(retained_rows)
        with NamedTemporaryFile(dir=path.parent, prefix=f"{path.stem}-", suffix=path.suffix, delete=False) as backup:
            with path.open("rb") as source:
                copyfileobj(source, backup)
        temporary_path.replace(path)
    print(f"已备份原日志到 {backup.name}")
    return elapsed_before_resume


def save_training_checkpoint(
    path: Path, model: Module, optimizer: Optimizer, step: int, *, scaler: GradScaler | None = None
) -> None:
    """保存优化器、模型、步数、NumPy 随机状态和启用时的梯度缩放状态。"""
    from tests.adapters import save_checkpoint

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        save_checkpoint(model, optimizer, step, temporary_path, save_numpy_rng=True, scaler=scaler)
        temporary_path.replace(path)


def restore_training_checkpoint(
    path: Path | None, model: Module, optimizer: Optimizer, *, scaler: GradScaler | None = None
) -> int:
    """恢复训练状态和已完成步数，检查点中带有 NumPy 随机状态时一并恢复。"""
    if path is None:
        return 0

    from tests.adapters import load_checkpoint

    return load_checkpoint(path, model, optimizer, restore_numpy_rng=True, scaler=scaler, map_location="cpu")


class DivergedError(FloatingPointError):
    """当前实验遇到非有限数值，停止更新并保留已有检查点。"""


def _last_log_diverged(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8", newline="") as file:
        last = next(reversed(list(csv.DictReader(file))), {})
    return any(
        (last.get(key) or "").strip().lower() in {"nan", "inf", "-inf"}
        for key in ("train_loss", "val_loss")
    )


def _train(config_path: Path, config: TrainingConfig, *, benchmark_warmup: int | None = None) -> dict | None:
    train_data = valid_data = None
    if config.train_data is not None and config.valid_data is not None:
        try:
            train_data = load_token_dataset(config.train_data, config.context_length, config.token_dtype)
            valid_data = load_token_dataset(config.valid_data, config.context_length, config.token_dtype)
        except (OSError, TypeError, ValueError) as exc:
            raise SystemExit(f"数据加载失败：{exc}") from exc
        print(f"训练集 {train_data.size:,} 个 token，验证集 {valid_data.size:,} 个 token")

    import torch

    device = torch.device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp_dtype)
    use_autocast = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed % 2**32)
    model = create_model(config)
    optimizer = create_optimizer(config, model)
    learning_rate = update_learning_rate(config, optimizer, step=0)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    accumulation = config.gradient_accumulation_steps
    effective_batch_size = config.batch_size * accumulation
    planned_tokens = effective_batch_size * config.context_length * config.max_steps
    print(f"配置 {config_path.name}，词表 {config.vocab_size:,}，上下文长度 {config.context_length}")
    print(f"已在 {config.device} 上创建模型，共 {num_parameters:,} 个参数")
    print(f"已创建 {type(optimizer).__name__}，第 0 步学习率 {learning_rate:g}")
    print(f"微批大小 {config.batch_size} × 累积 {accumulation} 次 = 有效批大小 {effective_batch_size}，"
          f"计划训练 {config.max_steps:,} 步，累计采样 {planned_tokens:,} 个 token")

    if train_data is None or valid_data is None:
        return

    from tests.adapters import cross_entropy, get_batch, gradient_clipping

    step = restore_training_checkpoint(config.resume_from, model, optimizer, scaler=scaler)
    if step >= config.max_steps:
        return
    compile_backend = "aot_eager" if device.type == "mps" else "inductor"
    backward_autocast = nullcontext()
    if config.compile_model:
        model.compile(backend=compile_backend)
        if use_autocast:
            # AOTAutograd 跟踪反向图时需要知道实际的 backward 在 autocast 外执行。
            from torch._functorch import config as functorch_config

            backward_autocast = functorch_config.patch(backward_pass_autocast="off")
    precision = str(amp_dtype or torch.float32).removeprefix("torch.")
    print(f"前向精度 {precision} | 梯度缩放 {'启用' if scaler.is_enabled() else '关闭'}"
          f" | 模型编译 {compile_backend if config.compile_model else '关闭'}", flush=True)
    benchmark = benchmark_warmup is not None
    elapsed_before_resume = 0.0 if benchmark else prepare_metrics_log(
        config.log_path, step if config.resume_from is not None else None
    )
    if config.resume_from is not None:
        print(f"从第 {step} 步续训，本次日志的起始累计耗时为 {elapsed_before_resume:.2f} 秒")
    total_seconds.clear()
    call_counts.clear()
    training_started_at = perf_counter()

    def stop_diverged(failed_step: int, reason: str, train_value: float, val_value: float | None = None) -> None:
        if benchmark:
            raise DivergedError(f"第 {failed_step} 步 {reason}")
        append_metrics(
            config.log_path, step=failed_step, learning_rate=learning_rate,
            elapsed_seconds=elapsed_before_resume + perf_counter() - training_started_at,
            train_loss=train_value, val_loss=val_value,
        )
        raise DivergedError(f"第 {failed_step} 步 {reason}，已停止当前任务，保留此前的检查点")

    measurement_start = 0.0
    utilization: list[int] = []
    sample_gpu = benchmark and device.type == "cuda"
    next_sample = 0.0
    progress_metrics: dict[str, str] = {}
    with tqdm(total=config.max_steps, initial=step, desc=config_path.stem, unit="步", dynamic_ncols=True, disable=True if benchmark else None) as progress:
        while step < config.max_steps:
            if step == benchmark_warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    # 预先初始化可选的 NVML 接口，避免首次导入进入计时。
                    try:
                        torch.cuda.utilization(device)
                    except (ImportError, RuntimeError, AttributeError, OSError):
                        sample_gpu = False
                measurement_start = perf_counter()
                next_sample = measurement_start + 0.5
            step_started_at = perf_counter()
            step_seconds: dict[str, float] = {}
            learning_rate = update_learning_rate(config, optimizer, step)
            optimizer.zero_grad()

            # 每个微批独立反传并释放计算图，只在完整的有效批次结束时裁剪和更新。
            train_loss = 0.0
            for micro_step in range(accumulation):
                with timed("get_batch", step_seconds):
                    x, y = get_batch(train_data, config.batch_size, config.context_length, config.device)

                with (
                    timed("forward", step_seconds),
                    backward_autocast,
                    torch.autocast(device.type, dtype=amp_dtype, enabled=use_autocast),
                ):
                    pred = model(x)

                with timed("loss", step_seconds):
                    loss = cross_entropy(pred.float(), y)
                    del pred
                    micro_loss = loss.item()
                    if not math.isfinite(micro_loss):
                        stop_diverged(step + 1, f"微批 {micro_step + 1}/{accumulation} 训练损失为 {micro_loss}", micro_loss)
                    train_loss += micro_loss / accumulation

                with timed("backward", step_seconds):
                    scaler.scale(loss / accumulation if accumulation > 1 else loss).backward()
                    del loss

            with timed("gradient_clipping", step_seconds):
                scaler.unscale_(optimizer)
                grad_norm = gradient_clipping(model.parameters(), config.max_grad_norm)
                # FP16 动态缩放会自行跳过溢出的更新并降低缩放因子。
                if math.isnan(grad_norm) or (not scaler.is_enabled() and math.isinf(grad_norm)):
                    stop_diverged(step + 1, f"梯度范数为 {grad_norm}，本步训练损失记为 NaN", math.nan)

            with timed("update", step_seconds):
                scaler.step(optimizer)
                scaler.update()
            step += 1

            if benchmark_warmup is not None:
                if sample_gpu and step > benchmark_warmup and perf_counter() >= next_sample:
                    try:
                        utilization.append(torch.cuda.utilization(device))
                    except (ImportError, RuntimeError, AttributeError, OSError):
                        sample_gpu = False
                    next_sample = perf_counter() + 0.5
                if step < config.max_steps:
                    continue
                cuda = device.type == "cuda"
                if cuda:
                    torch.cuda.synchronize(device)
                seconds = perf_counter() - measurement_start
                measured = step - benchmark_warmup
                tokens = measured * effective_batch_size * config.context_length
                return dict(
                    device=torch.cuda.get_device_name(device) if cuda else str(device),
                    precision=precision, warmup_steps=benchmark_warmup, steps=measured, tokens=tokens,
                    seconds=seconds, step_ms=1000 * seconds / measured, tokens_per_second=tokens / seconds,
                    gpu_utilization_pct=sum(utilization) / len(utilization) if utilization else None,
                    peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                    peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None,
                )

            final_step = step == config.max_steps
            should_save = final_step or step % config.save_interval == 0
            should_eval = final_step or step % config.eval_interval == 0
            should_log = should_save or should_eval or step % config.log_interval == 0

            val_loss = None
            if should_eval:
                with timed("eval", step_seconds), torch.no_grad():
                    model.eval()
                    validation_loss_sum = 0.0
                    for _ in range(config.eval_batches):
                        x_val, y_val = get_batch(valid_data, config.batch_size, config.context_length, config.device)
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
                            val_pred = model(x_val)
                        validation_loss_sum += cross_entropy(val_pred.float(), y_val).item()
                        del val_pred
                        if not math.isfinite(validation_loss_sum):
                            stop_diverged(step, f"验证损失为 {validation_loss_sum}", train_loss, validation_loss_sum)
                    val_loss = validation_loss_sum / config.eval_batches
                    model.train()

            log_message = None
            if should_log:
                elapsed_seconds = elapsed_before_resume + (perf_counter() - training_started_at)
                with timed("log_metrics", step_seconds):
                    append_metrics(
                        config.log_path,
                        step=step,
                        learning_rate=learning_rate,
                        elapsed_seconds=elapsed_seconds,
                        train_loss=train_loss,
                        val_loss=val_loss,
                    )
                progress_metrics["train_loss"] = f"{train_loss:.4f}"
                log_message = f"[{config_path.stem}] 第 {step} 步 | 累计 {elapsed_seconds:.2f} 秒 | 训练损失 {train_loss:.4f}"
                if val_loss is not None:
                    progress_metrics["val_loss"] = f"{val_loss:.4f}"
                    log_message += f" | 验证损失 {val_loss:.4f}"

            # 先写入对应步数的耗时，再发布可供续训的检查点。
            if should_save:
                with timed("checkpoint", step_seconds):
                    save_training_checkpoint(config.checkpoint_path, model, optimizer, step, scaler=scaler)

            step_ms = (perf_counter() - step_started_at) * 1000
            progress.set_postfix(lr=f"{learning_rate:.2e}", step_ms=f"{step_ms:.1f}", **progress_metrics, refresh=False)
            progress.update()
            if log_message is not None:
                step_timings = " | ".join(f"{name} {seconds * 1000:.2f} ms" for name, seconds in step_seconds.items())
                tqdm.write(f"{log_message}\n分段耗时 | {step_timings}")

    for name in sorted(total_seconds, key=total_seconds.__getitem__, reverse=True):
        total = total_seconds[name]
        count = call_counts[name]
        print(f"{name:<10} 总计 {total:.2f} s | {count} 次 | 平均 {total / count * 1000:.2f} ms")


def prepare_colab_release() -> bool:
    """检查自动释放能力。管理服务不可用时仍允许训练。"""
    try:
        if not environ.get("TBE_RUNTIME_ADDR"):
            path = Path("/content/.cs336-runtime-addr")
            if path.is_file():
                address = path.read_text(encoding="utf-8").strip()
                if address:
                    environ["TBE_RUNTIME_ADDR"] = address
        if not environ.get("TBE_RUNTIME_ADDR"):
            print("缺少 TBE_RUNTIME_ADDR，需由本地 colab_monitor.py 负责释放。", flush=True)
            return False
        import_module("google.colab.runtime")
        import_module("google.colab.drive")
    except (OSError, UnicodeError, ImportError) as exc:
        print(f"警告：无法准备 Colab 自动释放（{exc}）", flush=True)
        return False
    return True


STATUS_PATH = Path("/content/cs336-status/training_status.json")


def release_colab_runtime() -> None:
    """仅在云盘同步完成后调用。"""
    runtime = import_module("google.colab.runtime")
    try:
        runtime.unassign()
    except AttributeError as exc:
        # 用 python 启动时没有 Notebook 内核。Colab 在通知浏览器前已提交释放请求。
        if exc.name != "kernel" or exc.obj is not None:
            raise


@contextmanager
def track_queue(path: Path, release: bool) -> Iterator[None]:
    """每次队列执行生成独立 ID，只有云盘同步成功才允许外部释放。"""
    if not STATUS_PATH.parent.parent.is_dir():
        if release:
            print("当前环境没有 /content，无法使用 Colab 自动释放。", flush=True)
        yield
        return

    import fcntl

    folder = STATUS_PATH.parent
    folder.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex

    phase = "training"

    def publish(status: str, synced: bool = False, error: BaseException | None = None) -> None:
        record = dict(run_id=run_id, queue=path.name, status=status,
                      release_requested=release, drive_synced=synced)
        if error is not None:
            record.update(phase=phase, error=f"{type(error).__name__}: {str(error)[:400]}")
        with TemporaryDirectory(dir=folder) as tmp:
            out = Path(tmp) / STATUS_PATH.name
            out.write_text(json.dumps(record), encoding="utf-8")
            out.replace(STATUS_PATH)

    with (folder / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("已有训练队列运行中，无法共用同一实例的释放状态。") from exc
        publish("running")
        print(f"队列 {path.name} | run_id={run_id} | 自动释放={release}", flush=True)
        try:
            yield
            if not release:
                publish("completed")
                return
            phase = "prepare_release"
            native = prepare_colab_release()
            phase = "drive_sync"
            publish("syncing")
            print("正在同步并卸载 Google Drive", flush=True)
            # Colab SSH 不继承 Notebook 的 CLOUDSDK_CONFIG，Drive 的 _env() 依赖此变量。
            environ.setdefault("CLOUDSDK_CONFIG", "/content/.config")
            import_module("google.colab.drive").flush_and_unmount(timeout_ms=120_000)
            phase = "release"
            if native:
                try:
                    release_colab_runtime()
                except Exception as exc:
                    print(f"内置释放失败（{exc}），转交外部监控器。", flush=True)
                else:
                    publish("native_requested", True)
                    print("已提交 Colab 释放请求。", flush=True)
                    return
            publish("completed", True)
            print("云盘已同步，等待本地监控器释放。若未启动监控器，请手动释放。", flush=True)
        except BaseException as exc:
            publish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=exc)
            raise


@dataclass(frozen=True)
class TrainingQueue:
    tasks: tuple[str, ...]
    auto_resume: bool = False
    release_colab_on_finish: bool = False
    max_parallel: int = 1
    parallel_batch_limit: int | None = None
    capacity_tasks: tuple[str, ...] = ()
    experiment: dict | None = None
    release_test_only: bool = False


def load_queue(path: Path) -> TrainingQueue:
    """普通任务按队列调度，最后独占设备，从大到小尝试显存上限候选。"""
    queue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queue, dict) or queue.keys() - TrainingQueue.__annotations__.keys():
        raise ValueError(f"{path} 的队列格式或字段不正确")
    if "release_test_only" in queue:
        if (set(queue) != {"release_test_only", "release_colab_on_finish", "tasks"}
                or queue["release_test_only"] is not True
                or queue["release_colab_on_finish"] is not True or queue["tasks"] != []):
            raise ValueError("释放测试须显式启用两个释放开关，tasks 必须为空且不能混用其他配置")
        return TrainingQueue((), release_colab_on_finish=True, release_test_only=True)
    tasks = queue.get("tasks")
    candidates = queue.get("capacity_tasks", [])
    if not isinstance(tasks, list) or not tasks or not isinstance(candidates, list):
        raise ValueError(f"{path} 的 tasks 必须是非空数组，capacity_tasks 必须是数组")
    for key in ("max_parallel", "parallel_batch_limit"):
        if key in queue and (type(queue[key]) is not int or queue[key] < 1):
            raise ValueError(f"{key} 必须是正整数")
    names = []
    for task in tasks + candidates:
        if not isinstance(task, str) or not task.strip() or Path(task).name != task:
            raise ValueError(f"{path} 中的任务名无效 {task!r}")
        name = task.removesuffix(".json")
        if not name or name in names:
            raise ValueError(f"{path} 中的任务名为空或重复 {task!r}")
        names.append(name)
    auto_resume = queue.get("auto_resume", False)
    if not isinstance(auto_resume, bool):
        raise ValueError(f"{path} 中的 auto_resume 必须为 true 或 false")
    release = queue.get("release_colab_on_finish", False)
    if not isinstance(release, bool):
        raise ValueError(f"{path} 中的 release_colab_on_finish 必须为 true 或 false")
    experiment = queue.get("experiment")
    if experiment is not None and (
        not isinstance(experiment, dict) or len(tasks) != 1 or candidates
        or queue.get("max_parallel", 1) != 1 or "parallel_batch_limit" in queue
    ):
        raise ValueError("实验队列需要单个基准配置，且必须串行执行")
    return TrainingQueue(
        tuple(names[:len(tasks)]), auto_resume, release,
        queue.get("max_parallel", 1), queue.get("parallel_batch_limit"), tuple(names[len(tasks):]), experiment,
    )


Run = tuple[Path, TrainingConfig]


def _run_task(run: Run, capacity_trial: bool = False, auto_resume: bool = False) -> bool:
    import torch

    path, config = run
    if auto_resume and _last_log_diverged(config.log_path):
        print(f"{path.name} 上次运行已发散，跳过自动续训", flush=True)
        return False
    print(f"开始 {path.name} | {config.device} | 批大小 {config.batch_size} | {config.architecture}", flush=True)
    try:
        _train(path, config)
    except DivergedError as exc:
        print(f"{path.name} | {exc}", flush=True)
        return False
    except torch.cuda.OutOfMemoryError:
        if not capacity_trial or torch.device(config.device).type != "cuda":
            raise
        print(f"{path.name} 显存不足，尝试下一档", flush=True)
        return False
    return True


def _run_group(group: list[Run], workers: int, auto_resume: bool) -> bool:
    """用 spawn 隔离随机状态和 CUDA 上下文，整组结束后释放子进程显存。"""
    if not group:
        return True
    success = True
    with ProcessPoolExecutor(
        max_workers=min(workers, len(group)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(_run_task, run, False, auto_resume): run[0] for run in group}
        for future in as_completed(futures):
            try:
                success &= future.result()
            except (Exception, SystemExit) as exc:
                for other in futures:
                    other.cancel()
                raise RuntimeError(f"任务 {futures[future].name} 失败") from exc
    return success


def run_queue(runs: list[Run], queue: TrainingQueue) -> bool:
    success = True
    regular = runs[:len(runs) - len(queue.capacity_tasks)]
    candidates = runs[len(regular):]
    sizes = [config.batch_size for _, config in candidates]
    if sizes and (sizes != sorted(set(sizes), reverse=True) or sizes[-1] <= max(c.batch_size for _, c in regular)):
        raise ValueError("显存候选批大小须严格递减且大于所有普通任务")
    if queue.max_parallel == 1 and not candidates:
        for run in regular:
            success &= _run_task(run, auto_resume=queue.auto_resume)
        return success

    group: list[Run] = []
    for run in regular:
        if queue.parallel_batch_limit is not None and run[1].batch_size > queue.parallel_batch_limit:
            success &= _run_group(group, queue.max_parallel, queue.auto_resume)
            group.clear()
            success &= _run_group([run], 1, queue.auto_resume)
        else:
            group.append(run)
    success &= _run_group(group, queue.max_parallel, queue.auto_resume)

    # 每次试跑都在新进程中进行，避免 OOM 后残留的缓存影响下一档。
    for run in candidates:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            if pool.submit(_run_task, run, True, queue.auto_resume).result():
                print(f"最大成功候选批大小 {run[1].batch_size}", flush=True)
                break
    else:
        if candidates:
            print(f"额外候选均未成功，普通任务最大批大小 {max(c.batch_size for _, c in regular)}", flush=True)

    return success


def experiment_runs(base: TrainingConfig, spec: dict, prefix: str) -> list[Run]:
    """按有效批量对齐训练、验证和保存时机。每组使用独立输出。"""
    if base.train_data is None or base.valid_data is None:
        raise ValueError("实验需要训练集和验证集")
    mode = spec.get("mode")
    if mode not in ("throughput", "joint_search"):
        raise ValueError("未知实验类型")
    benchmark = mode == "throughput"
    required = {"warmup_steps", "measure_steps"} if benchmark else {"tokens_per_run", "eval_sequences"}
    if set(spec) != required | {"mode", "grid"} or not isinstance(spec["grid"], list) or not spec["grid"]:
        raise ValueError("实验参数或搜索网格无效")
    if any(type(spec[k]) is not int or spec[k] <= 0 for k in required):
        raise ValueError("实验步数、token 数和验证样本数必须为正整数")
    runs: list[Run] = []
    for row in spec["grid"]:
        keys = {"batch_size", "accumulation"}
        if not isinstance(row, dict) or set(row) != (keys if benchmark else keys | {"learning_rates"}):
            raise ValueError(f"网格行格式错误 {row}")
        if any(type(row[k]) is not int or row[k] < 1 for k in keys):
            raise ValueError("批次大小和累积次数必须为正整数")
        bs, acc = row["batch_size"], row["accumulation"]
        if benchmark:
            steps = spec["warmup_steps"] + spec["measure_steps"]
            # 固定较低学习率，避免大步长发散干扰性能测量。
            rates = [0.0003]
            eval_batches = 1
        else:
            steps, remainder = divmod(spec["tokens_per_run"], bs * acc * base.context_length)
            eval_batches, leftover = divmod(spec["eval_sequences"], bs)
            if remainder or leftover or steps % 20:
                raise ValueError("训练预算须能均分为 20 个验证周期，验证样本数须能整除微批大小")
            rates = row["learning_rates"]
        if not isinstance(rates, list) or not rates:
            raise ValueError("学习率列表不能为空")
        for lr in rates:
            if type(lr) not in (int, float) or not 0 < lr < math.inf:
                raise ValueError("学习率必须是有限正数")
            name = f"{prefix}_bs{bs}_acc{acc}" + ("" if benchmark else f"_lr{lr:g}")
            config = replace(
                base, batch_size=bs, gradient_accumulation_steps=acc, max_steps=steps,
                max_learning_rate=lr, min_learning_rate=lr / 10,
                warmup_steps=spec["warmup_steps"] if benchmark else steps // 20,
                eval_interval=max(1, steps // 20), eval_batches=eval_batches,
                log_interval=max(1, steps // 100), save_interval=max(1, steps // 2),
                log_path=base.log_path.with_stem(name), checkpoint_path=base.checkpoint_path.with_stem(name),
                resume_from=None,
            )
            runs.append((Path(name + ".json"), config))
    if len({c.log_path for _, c in runs}) != len(runs):
        raise ValueError("实验网格存在重复配置")
    return runs


def _measure_run(run: Run, warmup: int) -> dict:
    import torch

    try:
        result = _train(*run, benchmark_warmup=warmup)
        if result is None:
            raise RuntimeError("未得到吞吐量测试结果")
        return {"status": "ok", **result}
    except torch.cuda.OutOfMemoryError:
        return {"status": "oom"}
    except DivergedError:
        return {"status": "diverged"}


def _search_result(run: Run, auto_resume: bool) -> dict:
    path, config = run
    if auto_resume and config.checkpoint_path.is_file():
        config = replace(config, resume_from=config.checkpoint_path)
    if not _run_task((path, config), auto_resume=auto_resume):
        return {"status": "diverged"}
    with config.log_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    losses = [float(r["val_loss"]) for r in rows if r["val_loss"]]
    if not rows or int(rows[-1]["step"]) != config.max_steps or len(losses) != 20 or not all(map(math.isfinite, losses)):
        raise ValueError(f"{path.stem} 的验证记录不完整")
    seconds = float(rows[-1]["elapsed_seconds"])
    tokens = config.max_steps * config.batch_size * config.gradient_accumulation_steps * config.context_length
    return dict(status="ok", steps=config.max_steps, tokens=tokens, seconds=seconds,
                end_to_end_tokens_per_second=tokens / seconds, final_val_loss=losses[-1],
                best_val_loss=min(losses), last3_val_loss=sum(losses[-3:]) / 3)


def run_experiment(runs: list[Run], summary: Path, warmup: int | None, auto_resume: bool) -> bool:
    """逐组保存结果，防止长任务中断时丢失已完成的测量。"""
    results = []
    summary.parent.mkdir(parents=True, exist_ok=True)
    for i, run in enumerate(runs, 1):
        path, config = run
        print(f"实验 {i}/{len(runs)} | {path.stem}", flush=True)
        if warmup is not None:
            # 独立进程防止上一组的 CUDA 缓存和编译图影响峰值统计。
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                result = pool.submit(_measure_run, run, warmup).result()
        else:
            result = _search_result(run, auto_resume)
        bs, acc = config.batch_size, config.gradient_accumulation_steps
        results.append(dict(run=path.stem, batch_size=bs, accumulation=acc, effective_batch=bs * acc,
                            max_learning_rate=config.max_learning_rate, **result))
        print(result, flush=True)
        metric = "tokens_per_second" if warmup is not None else "last3_val_loss"
        ranked = sorted(results, key=lambda r: (metric not in r, r.get(metric, 0) * (-1 if warmup else 1)))
        fields = list(dict.fromkeys(k for row in results for k in row))
        with TemporaryDirectory(dir=summary.parent) as tmp:
            out = Path(tmp) / summary.name
            with out.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(ranked)
            out.replace(summary)
    print(f"实验汇总已保存至 {summary}", flush=True)
    return any(row["status"] == "ok" for row in results)


def main(config_path: Path | None = None, *other_config_paths: Path, queue_path: Path = QUEUE_PATH) -> None:
    """默认读取 queue.json，显式传入的配置路径优先。"""
    source = config_path or queue_path
    queue = TrainingQueue(())
    if config_path is None:
        try:
            queue = load_queue(queue_path)
            names = queue.tasks + queue.capacity_tasks
        except (OSError, ValueError) as exc:
            raise SystemExit(f"读取训练队列失败：{exc}") from exc
        if queue.release_test_only:
            print("Colab 自动释放测试：跳过训练，将实际释放当前运行时。", flush=True)
            if not STATUS_PATH.parent.parent.is_dir():
                raise SystemExit("释放测试仅支持 Colab 运行时。")
            with track_queue(source, True):
                pass
            return
        config_path = CONFIG_DIR / f"{names[0]}.json"
        other_config_paths = tuple(CONFIG_DIR / f"{name}.json" for name in names[1:])
    multiple_runs = bool(other_config_paths)
    runs: list[tuple[Path, TrainingConfig]] = []
    output_owners: dict[Path, Path] = {}
    for path in (config_path, *other_config_paths):
        try:
            config = load_config(path, independent_run=multiple_runs)
            if multiple_runs:
                if config.train_data is None or config.valid_data is None:
                    raise ValueError("多任务训练的每份配置都需要训练集和验证集")
                for data_path in (config.train_data, config.valid_data):
                    if not data_path.is_file():
                        raise FileNotFoundError(f"找不到数据文件 {data_path}")
                for output_path in (config.log_path, config.checkpoint_path):
                    target = output_path.resolve()
                    if target in output_owners:
                        raise ValueError(f"输出路径 {target} 已由配置 {output_owners[target]} 使用")
                    output_owners[target] = path
        except (OSError, ValueError) as exc:
            raise SystemExit(f"读取配置 {path} 失败：{exc}") from exc
        if queue.experiment is None and queue.auto_resume and config.resume_from is None and config.checkpoint_path.is_file():
            config = replace(config, resume_from=config.checkpoint_path)
        runs.append((path, config))

    release = queue.release_colab_on_finish and all(config.train_data is not None for _, config in runs)
    with track_queue(source, release):
        if queue.experiment is not None:
            base = runs[0][1]
            prefix = queue_path.stem.removeprefix("queue_")
            expanded = experiment_runs(base, queue.experiment, prefix)
            summary = base.log_path.with_stem(prefix + "_summary")
            success = run_experiment(expanded, summary, queue.experiment.get("warmup_steps"), queue.auto_resume)
        else:
            success = run_queue(runs, queue)
        if release and not success:
            raise SystemExit("普通任务发散或实验没有成功结果，跳过自动释放。")


if __name__ == "__main__":
    if not __package__:
        # 直接运行文件时，Python 从 tests/ 开始搜索模块。
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="按队列调度训练或串行运行指定配置")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--queue", type=Path, metavar="JSON", help="任务队列路径，默认 tests/queue.json")
    group.add_argument("--config", type=Path, nargs="+", metavar="JSON", help="直接运行一个或多个模型配置，跳过队列开关")
    args = parser.parse_args()
    if args.config:
        main(*args.config)
    else:
        main(queue_path=args.queue or QUEUE_PATH)
